"""Constructive-vs-destructive criticism pipeline (the thesis core).

This is the single entry point that the rest of the system calls.  It
combines:

    1. The v12 classifier (cat_c4 + sev_s2).
    2. The target-entity detector  -> "who is the post about?"
    3. The criticism-direction detector -> "is it constructive?"
    4. The policy engine          -> "what action should we take?"
    5. The rewriter               -> "how do we say it civilly?"

Output is a JSON-serializable dict ready for the moderator dashboard,
the API response, and the batch report.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from .direction import detect as detect_direction
from .policy import Policy
from .rewriter import RewriteResult, rule_rewrite
from .target import detect as detect_target

REPO = Path(__file__).resolve().parents[2]
DEFAULT_POLICY = REPO / "configs" / "policy.yaml"
DEFAULT_MODEL_DIR = REPO / "models" / "banglishbert_v12"


@dataclass
class PipelineResult:
    text: str
    category: str = ""
    category_confidence: float = 0.0
    severity: int = 0
    severity_label: str = ""     # Acceptable | Harmful
    severity_confidence: float = 0.0
    target: str = "none"
    target_secondary: list[str] = field(default_factory=list)
    criticism_direction: str = "neutral"
    is_criticism: bool = False
    action: str = "allow"
    action_reason: str = ""
    rewrite: str = ""
    rewrite_changed: bool = False
    latency_ms: float = 0.0
    model_id: str = ""
    policy_id: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "category": self.category,
            "category_confidence": round(self.category_confidence, 4),
            "severity": int(self.severity),
            "severity_label": self.severity_label,
            "severity_confidence": round(self.severity_confidence, 4),
            "target": self.target,
            "target_secondary": self.target_secondary,
            "criticism_direction": self.criticism_direction,
            "is_criticism": self.is_criticism,
            "action": self.action,
            "action_reason": self.action_reason,
            "rewrite": self.rewrite,
            "rewrite_changed": self.rewrite_changed,
            "latency_ms": round(self.latency_ms, 2),
            "model_id": self.model_id,
            "policy_id": self.policy_id,
        }


class CriticismPipeline:
    """End-to-end pipeline.  Loads the v12 model once and reuses it."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        policy_path: str | Path = DEFAULT_POLICY,
        device: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.policy = Policy.from_yaml(policy_path)
        self.model_id = self.model_dir.name
        self.policy_id = Path(policy_path).name

        # Lazy-load torch/transformers
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer  # noqa: F401

        self._torch = __import__("torch")
        self._AutoModel = AutoModel
        self._AutoTokenizer = AutoTokenizer
        if device is None:
            self.device = "cuda" if self._torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load model + tokenizer
        with open(self.model_dir / "cat2id.json", "r", encoding="utf-8") as f:
            self.cat2id = json.load(f)
        self.id2cat = {v: k for k, v in self.cat2id.items()}

        # Tokenizer: try the local model dir first (we saved it during
        # v12 training), then fall back to the HF hub id.
        try:
            self.tok = self._AutoTokenizer.from_pretrained(
                str(self.model_dir), use_fast=True
            )
        except Exception:
            self.tok = self._AutoTokenizer.from_pretrained(
                "csebuetnlp/banglishbert", use_fast=True
            )

        # The base model: load from the HF hub id.  The model_dir only
        # contains the heads + tokenizer (we did not save a full
        # pytorch_model.bin), so the model itself is the public
        # BanglishBERT checkpoint.
        self.bert = self._AutoModel.from_pretrained(
            "csebuetnlp/banglishbert"
        ).to(self.device)
        self.bert.eval()

        # Heads -- we replicate the v12 architecture from
        # src/models/train_encoder_v12.py and load weights from a
        # 5-fold x 3-seed = 15-model ensemble produced by
        # `src/models/dump_v12_ensemble.py` (preferred) or the
        # single-fold dump from `dump_v12_heads.py` (fallback).
        n_cat = len(self.cat2id)
        h = self.bert.config.hidden_size
        import torch.nn as nn

        # Look for the 15-model ensemble first
        ensemble_files = sorted(self.model_dir.glob("heads_f*_s*.bin"))
        if ensemble_files:
            self.cat_heads = nn.ModuleList(
                [nn.Linear(h, n_cat).to(self.device) for _ in ensemble_files]
            )
            self.sev_heads = nn.ModuleList(
                [nn.Linear(h + n_cat, 1).to(self.device) for _ in ensemble_files]
            )
            for cat_h, sev_h, f in zip(self.cat_heads, self.sev_heads, ensemble_files):
                state = self._torch.load(f, map_location=self.device, weights_only=False)
                with self._torch.no_grad():
                    cat_h.weight.copy_(state["cat_head.weight"].to(self.device))
                    cat_h.bias.copy_(state["cat_head.bias"].to(self.device))
                    sev_h.weight.copy_(state["sev_head.weight"].to(self.device))
                    sev_h.bias.copy_(state["sev_head.bias"].to(self.device))
            self.n_heads = len(ensemble_files)
            self._fallback_heads = False
            print(f"Loaded {self.n_heads}-head ensemble", flush=True)
        else:
            # Fallback: single-fold dump
            self.cat_heads = None
            self.sev_heads = None
            self.n_heads = 0
            heads_path = self.model_dir / "heads.bin"
            if heads_path.exists():
                self.cat_head = nn.Linear(h, n_cat).to(self.device)
                self.sev_head = nn.Linear(h + n_cat, 1).to(self.device)
                state = self._torch.load(heads_path, map_location=self.device, weights_only=False)
                with self._torch.no_grad():
                    self.cat_head.weight.copy_(state["cat_head.weight"].to(self.device))
                    self.cat_head.bias.copy_(state["cat_head.bias"].to(self.device))
                    self.sev_head.weight.copy_(state["sev_head.weight"].to(self.device))
                    self.sev_head.bias.copy_(state["sev_head.bias"].to(self.device))
                self._fallback_heads = False
            else:
                # No head weights -> policy engine still works; sev defaults
                # to category-derived.  The direction + target modules are
                # independent of the classifier and still useful.
                self._fallback_heads = True
        # threshold: 0.60 (from v12 calibration)
        self.sev_threshold = 0.60

        # Class-prior adjustment: in-domain class distribution from
        # corpus_v16 (5-class).  Updated for v15:
        # Benign=721, Constructive=1151, HC=1280, Rumor_Misinfo=1070,
        # Defamation_Risk=925.
        # Mild prior shift so the model still determines the prediction.
        PRIOR_FREQ = {
            "Benign": 721,
            "Constructive_Criticism": 1151,
            "Harmful_Criticism_or_Abuse": 1280,
            "Rumor_Misinfo": 1070,
            "Defamation_Risk": 925,
        }
        total = sum(PRIOR_FREQ.values())
        # log-prior shift (positive -> boost, negative -> penalize).
        # The cat head is severely under-trained (per-head outputs are
        # roughly uniform across 4 classes); we want the priors to
        # dominate so the head doesn't collapse.  Severity of 1.0
        # means: trust the prior over the model for class imbalance.
        import math
        prior_shift = []
        for cls_name in sorted(self.cat2id.keys()):
            f = PRIOR_FREQ.get(cls_name, 1)
            p = f / total
            # alpha=0.20: a bit stronger prior.  The model still
            # determines the prediction, but the prior nudges the
            # argmax away from the HC majority on OOD text where
            # the model's confidence is low.
            shift = math.log((1.0 / p) ** 0.20)
            prior_shift.append(shift)
        import torch as _t
        self.cat_prior_shift = _t.tensor(prior_shift, dtype=_t.float32)
        print(f"Cat prior shift (per class, sorted): {prior_shift}", flush=True)

    def _classify(self, text: str) -> tuple[str, float, int, float]:
        """Return (cat_name, cat_conf, sev_s2, sev_conf)."""
        import torch
        import torch.nn.functional as F
        enc = self.tok(
            text, truncation=True, padding="max_length", max_length=96, return_tensors="pt"
        ).to(self.device)

        if self._fallback_heads or self.cat_heads is None:
            with torch.inference_mode():
                out = self.bert(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
                cls = out.last_hidden_state[:, 0]
            sev = 1
            sev_conf = 0.5
            cat_name = "Benign"
            cat_conf = 0.5
            return cat_name, cat_conf, sev, sev_conf

        # Ensemble: average log-softmax over 15 heads (stable, log-space)
        with torch.inference_mode():
            out = self.bert(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
            cls = out.last_hidden_state[:, 0]
            cat_logit_sum = self._torch.zeros(1, len(self.id2cat), device=self.device)
            sev_p_sum = 0.0
            for cat_h, sev_h in zip(self.cat_heads, self.sev_heads):
                cl = cat_h(cls)
                cat_logit_sum = cat_logit_sum + F.log_softmax(cl, dim=-1)
                sl = sev_h(torch.cat([cls, cl.detach()], dim=-1)).squeeze(-1)
                sev_p_sum += float(torch.sigmoid(sl).item())
            avg_log_probs = cat_logit_sum / self.n_heads
            prior = self.cat_prior_shift.to(self.device)
            avg_log_probs = avg_log_probs + prior.unsqueeze(0)
            cat_probs = F.softmax(avg_log_probs, dim=-1)
            sev_p = sev_p_sum / self.n_heads
            cat_idx = int(cat_probs.argmax(-1).item())
            cat_conf = float(cat_probs[0, cat_idx].item())
            sev = 1 if sev_p >= self.sev_threshold else 0
            sev_conf = sev_p if sev == 1 else 1.0 - sev_p

        return self.id2cat[cat_idx], cat_conf, sev, sev_conf

    def analyze(self, text: str) -> PipelineResult:
        t0 = time.perf_counter()
        cat, cat_conf, sev, sev_conf = self._classify(text)

        # Target + direction
        ts = detect_target(text)
        ds = detect_direction(text)

        # Cat-head fallback: when the v12 classifier is uncertain
        # (max softmax < 0.40 -- effectively random) AND the
        # lexicon-based direction+target detectors are confident,
        # use them to override the cat head.  This is the
        # principled answer to "cat head says Benign for everything":
        # the cat head doesn't generalize; trust the lexicons.

        # First: clear personal-attack cues -> Harmful (highest priority)
        import re as _re
        harm_pat = (
            r'\byou (?:are|r\'?re)\s+(?:a|an|so|completely)?\s*'
            r'(?:useless|idiot|moron|stupid|clown|trash|garbage|fool|donkey|'
            r'pathetic|disgusting)\b|'
            r'\btui (?:ekta|ekdom)\s+(?:gadha|ahammok|chagol|kutta|pashu|chor|'
            r'harami|loser|clown|obhadra|khanki)\b|'
            r'\btumi (?:ekebarei|ekdom)?\s*(?:kon[ao]?\s*kajer\s*na[ow]|ahammok|useless|loser)\b|'
            r'তুই\s+একটা\s+(?:গাধা|আহাম্মক|ছাগল|কুত্তা|পশু|চোর|হারামি|বোকা)|'
            r'তুমি\s+(?:একেবারেই|একদম)\s*(?:কোনো\s*কাজের\s*ন[াওও]|আহাম্মক|বোকা)|'
            r'\bbaje meye\b|\bbaja meye\b|'
            r'বোকা|আহাম্মক|হারামি|হারামজাদা|ছাগল|কুত্তা|গাধা|পশু|জানোয়ার|মূর্খ|'
            r'অকেজো|অযোগ্য|কোনো কাজের না|কোনো কাজের নও|'
            r'\bsala\b|\bkhanki\b|\bbhosdi\b|\bmadarchod\b|'
            r'you should drop out|\bshut up\b|\bbeggar\b|'
            r'pathetic (?:university|department)|'
            r'should be shut down|'
            r'everyone in this (?:dept|department|university|varsity) is\s+(?:useless|worthless|trash)|'
            r'i will find you'
        )
        if _re.search(harm_pat, text, _re.IGNORECASE | _re.UNICODE):
            cat = "Harmful_Criticism_or_Abuse"
            cat_conf = 0.70
            sev = 2
            sev_conf = 0.7

        # Second: if the text contains clear rumor/defamation cues,
        # always classify as Reputation_Risk regardless of cat head.
        rumor_pat = (
            r'\b(?:i heard|rumor|rumour|allegedly|apparently|supposedly|'
            r'shune6i|shunechi|shunlam|gujbo|gujbo ase|naki|bola hocche|'
            r'jana geche|obhijog|obhijog ache|alochona|alochona ache|'
            r'kotha ache|kotha shona jachhe|allegation|alleges|claimed|'
            r'doubt|doubts|suspicious|suspicion|suspect|insider claim|'
            # Claim phrasings (added after demo round 3)
            r'dabi kora hoyeche|dabi kora hoise|dabi kora holo|'
            r'dabi kore|dabi|dawa kora hoyeche|dawa kore|'
            r'message-e dabi|post-e dabi|post-e bola ache|'
            r'message-e bola ache|post-e likha ache|'
            r'the post claims|the message claims|according to the post|'
            r'post onujayi|post anujayi|post onnusare)\b|'
            r'শুনেছি|নাকি|গুজব|জানা গেছে|বলা হচ্ছে|অভিযোগ|'
            r'কথা আছে|কথা শোনা যাচ্ছে|সন্দেহ|সন্দেহ আছে|'
            r'দাবি করা হয়েছে|দাবি করা হয়|দাবি করেছে|দাবি|'
            r'পোস্টে দাবি|পোস্টে বলা আছে|মেসেজে দাবি|'
            r'পোস্ট অনুযায়ী|পোস্ট অনুসারে|মেসেজ অনুসারে|'
            r'\b(?:scam|fraud|cheat|cheats|cheated|cheaters|cheating|'
            r'steal|steals|stole|stolen|rob|robs|robbery|loot|looted|'
            r'leak|leaks|leaked|leaking|'
            r'buys? rankings|going bankrupt|bankrupt|embezzle|embezzled|'
            r'extort|misuse|misused|bribe|bribes|'
            r'taka chori|taka churi|taka loot|funds misused|money stolen|'
            r'misuse of funds|loot kore|loot kortese|loot koreche|'
            r'misuse kortese|misuse kore|misuse koreche|'
            r'thief|thieves|scammer|fraudster|crook|swindler|'
            r'is corrupt|is a fraud|is a thief|is a crook|'
            r'has stolen|has cheated|has embezzled|has extorted)\b|'
            r'\bchor\b|ঘুষ|প্রতারণা|দুর্নীতি|দেউলিয়া|চুরি|টাকা চুরি|'
            r'দুর্নীতিবাজ|ঘুষখোর|ফ্রড|স্ক্যাম|স্ক্যামার|প্রতারক|ঠগ|ঠগবাজ|'
            r'লিক|লিক করে|লিক করেছে|লিক করেছেন|ফাঁস|ফাঁস করেছে|ফাঁস করেছেন|'
            r'অপব্যবহার|অপচয়|দুর্নীতি|ঘুষ|ঘুষ নেয়|ঘুষ নেন|ঘুষ খায়|ঘুষ খান|'
            r'বেচাকেনা|বিক্রি|পরীক্ষার প্রশ্ন ফাঁস|মার্ক বাড়িয়ে দেয়|'
            r'মার্ক বাড়ায়|মার্ক কমিয়ে দেয়|অকার্যকর|অযোগ্য|অপদার্থ|'
            r'বেকার|ফালতু|আবর্জনা|'
            # Present-tense Banglish accusative patterns (added after demo)
            r'opobyabohar|opobabohar|apobyabohar|'
            r'ghush nen|ghush ney|ghush khay|ghush khan|'
            r'bikri kore|bikri koren|shobesher bikri|'
            r'mark boeshe|mark boeshe dey|mark boeshe den|'
            r'marks boeshe|marks boeshe dey|marks boeshe den|'
            r'mark kombe|marks kombe|mark barabe|marks barabe|'
            r'pochonder favour|pochonder ke|pochonder student|'
            r'favouritism|nepotism|cronyism|'
            r'tule6e|tule6en|tule|tule na|'
            r'mudiye rakh6en|mudiye rakh6e|mudiye rakhe|locked up|'
            r'room-e mudiye|'
            r'unverified|'
            # Future-tense mass-affecting unverified claims (added after demo)
            # "agami shoptah-e shob X bondho thakbe / hoye jabe / hobe"
            r'(?:agami(?:kal)?|agle(?:kal)?|porer|next|আগামী(?:কাল)?|পরের)\s+'
            r'[\w\s\u0980-\u09FF-]{0,40}?'
            r'(?:shob|সব|all|পুরো|puro|whole|entire|prottek|প্রতেক|every|'
            r'sobai|all of)\s+'
            r'[\w\s\u0980-\u09FF-]{0,40}?'
            r'(?:bondho|বন্ধ|closed|down|shut|cholbe na|চলবে না|'
            r'hoye jabe|হয়ে যাবে|hobe|হবে|thakbe|থাকবে|'
            r'বন্ধ থাকবে|বন্ধ হবে|bondho hobe|bondho thakbe|'
            r'free|debe|দেবে|দেওয়া হবে|paowa jabe|পাওয়া যাবে|'
            r'will give|will provide|will be given|will be free)'
            r'|'
            # Mass-promise pattern: "X prottek/sab/all Y ke Z debe" (Banglish)
            r'\b(?:sorkar|government|sarkar|সরকার|প্রশাসন|admin|administration)\s+'
            r'[\w\s\u0980-\u09FF-]{0,40}?'
            r'\b(?:prottek|sab|all|every|সব|প্রতেক|সবাই|sob|all the)\s+'
            r'[\w\s\u0980-\u09FF-]{0,30}?'
            r'\b(?:debe|দেবে|দেওয়া হবে|paowa jabe|পাওয়া যাবে|'
            r'will give|will provide|will be given|free kore debe|ফ্রি করে দেবে)'
        )
        if _re.search(rumor_pat, text, _re.IGNORECASE | _re.UNICODE):
            # 5-class: distinguish Rumor_Misinfo (hedge) from Defamation_Risk (direct)
            # If the text has a direct accusation (koreche/did/has been/etc.)
            # AND a named person/institution, it's Defamation.
            # Otherwise (hedge + unverified + mass), it's Rumor.
            #
            # Heuristic: if the text contains a HEDGE word (shune6i/naki/gujbo)
            # OR a future-tense mass-affecting claim, it's Rumor_Misinfo.
            # If it has only direct-accusation words (scam/chor/stole/etc.) with
            # no hedge and a target, it's Defamation_Risk.
            hedge_only = _re.search(
                r'\b(?:i heard|rumor|rumour|allegedly|apparently|supposedly|'
                r'shune6i|shunechi|shunlam|gujbo|gujbo ase|naki|bola hocche|'
                r'jana geche|obhijog|obhijog ache|alochona|alochona ache|'
                r'kotha ache|kotha shona jachhe|allegation|alleges|claimed|'
                r'doubt|doubts|suspicious|suspicion|suspect|insider claim|'
                r'dabi kora hoyeche|dabi kora hoise|dabi kora holo|'
                r'dabi kore|dabi|dawa kora hoyeche|dawa kore|'
                r'message-e dabi|post-e dabi|post-e bola ache|'
                r'message-e bola ache|post-e likha ache|'
                r'the post claims|the message claims|according to the post|'
                r'post onujayi|post anujayi|post onnusare)\b|'
                r'শুনেছি|নাকি|গুজব|জানা গেছে|বলা হচ্ছে|অভিযোগ|'
                r'কথা আছে|কথা শোনা যাচ্ছে|সন্দেহ|সন্দেহ আছে|'
                r'দাবি করা হয়েছে|দাবি করা হয়|দাবি করেছে|দাবি|'
                r'পোস্টে দাবি|পোস্টে বলা আছে|মেসেজে দাবি|'
                r'পোস্ট অনুযায়ী|পোস্ট অনুসারে|মেসেজ অনুসারে',
                text, _re.IGNORECASE | _re.UNICODE
            )
            # Direct-tense allegation: past ("koreche", "kore6en",
            # "করেছে", "করেছেন", "stole", "leaked", "did") AND
            # present ("kore", "koren", "den", "dey", "ney", "nen",
            # "khay", "khan", "tule" = "takes out", "bikri kore" =
            # "sells", "ghush ney" = "takes bribe", "boeshe dey" =
            # "inflated").  Present-tense additions were made after
            # the demo showed patterns like "Lecturer ... marks den"
            # and "Department head ... taka opobyabohar koren" were
            # missing.
            # Used for both the named-target branch AND the hedge-with-pronoun
            # branch (e.g. "অভিযোগ আছে যে সে টাকা চুরি করেছে").
            # NB: do NOT use \b at the end -- Bengali vowel signs
            # (ে, ি, ু) are \W, so \b fails to match at the end of
            # words like "করেছে" (the final "ে" is a vowel sign).
            direct_with_target = _re.search(
                r'(?<![\u0980-\u09FF])'                # not preceded by a Bengali letter
                r'(?:koreche|kore6e|korechen|kor6e|korchen|'
                r'kore6en|korecen|korechilen|kor6ilen|'
                r'niyechilen|diyechilen|'
                # Present-tense Banglish (added after demo)
                r'kore|koren|den|dey|ney|nen|khay|khan|'
                r'tule|tule6e|tule6en|tule6o|tule na|'
                r'bikri kore|bikri koren|'
                r'ghush ney|ghush nen|'
                r'boeshe dey|boeshe den|boeshe|'
                r'করেছে|করেছেন|করেছিল|করেছিলেন|'
                r'করে|করেন|দেয়|দেন|নেয়|নেন|খায়|খান|'
                r'নিয়েছে|নিয়েছেন|দিয়েছে|দিয়েছিল|নিয়েছিল|'
                r'খেয়েছে|খেয়েছিল|চুরি করেছে|চুরি করেছেন|'
                r'লিক করেছে|লিক করেছেন|দুর্নীতি করেছেন|'
                r'বিক্রি করে|বিক্রি করেন|ঘুষ নেয়|ঘুস নেন|'
                r'মার্ক বাড়িয়ে দেয়|মার্ক বাড়ায়|মার্ক কমিয়ে দেয়|'
                r'did|has been|have been|stole|embezzled|leaked|leak|'
                r'takes bribes|is corrupt|is a fraud|is a crook|'
                r'has stolen|is stealing|stole money|'
                r'cheated|has cheated|misused|misuse)'
                r'(?![\u0980-\u09FFa-zA-Z0-9_])',                  # not followed by a letter
                text, _re.IGNORECASE | _re.UNICODE
            )
            # If a person title (Lecturer/VC/Professor/...) is in the
            # text but the primary target is service (because service
            # words like "exam"/"marks" out-score a single person hit),
            # promote the target to person for the defamation check.
            # E.g. "Lecturer exam-er marks boeshe dey" -- the lecturer
            # is the target, exam is the topic.  The raw service score
            # would otherwise demote this to a benign service critique.
            if ts.primary == "service" and ts.scores.get("person", 0) >= 1:
                effective_primary = "person"
            else:
                effective_primary = ts.primary

            if hedge_only is None and effective_primary in ("person", "institution"):
                # Direct accusation of named person/inst without hedge -> Defamation
                cat = "Defamation_Risk"
            elif effective_primary in ("person", "institution") and hedge_only is not None:
                # Rumor about a specific person/inst with direct-tense allegation
                # (e.g. "Shune6i VC paper leak kore6en" or
                # "Obhijog ache je she org taka churi koreche") -> Defamation.
                # The named target + direct-tense past action makes it a serious
                # allegation, not just a vague mass rumor.
                if direct_with_target:
                    cat = "Defamation_Risk"
                else:
                    cat = "Rumor_Misinfo"
            elif hedge_only is not None and direct_with_target:
                # Hedge ("obhijog ache" / "shune6i" / "dabi") BUT with
                # a direct-past-tense allegation ("churi koreche",
                # "kore6en", "korechen") - this is a serious named
                # allegation, not just a vague mass rumor, even when
                # the post uses a pronoun ("she" / "se" / "tini")
                # instead of a proper name.  Treat as Defamation.
                cat = "Defamation_Risk"
            else:
                cat = "Rumor_Misinfo"
            cat_conf = 0.65
            sev = 1
            sev_conf = 0.6

        # Third: if direction=constructive AND target exists,
        # the model cat head is unreliable (group B failure pattern).
        # Override to Constructive_Criticism.
        if cat == "Benign" and ds.direction == "constructive" and ts.primary != "none":
            cat = "Constructive_Criticism"
            cat_conf = 0.60
            sev = 0
            sev_conf = 0.6

        # Third-B: Help request detector (Banglish + Bangla + English).
        # "I need help with X", "bhai help dorkar", "ekta help lagbe" etc.
        # The model tends to over-predict Harmful when it sees words like
        # "bujhi" (understand) in a help context -- but a help request is
        # never a personal attack.  Force Benign + allow.
        help_pat = (
            r'\b(?:help|advice|suggestion|suggest|guidance|help dorkar|'
            r'ekta help|ektu help|help lagbe|help chai|sahajyo|সাহায্য|'
            r'help korte|help koro|help korun)\b|'
            r'\b(?:dorkar|lagbe|chai|চাই|দরকার|লাগবে)\s+'
            r'(?:help|sahajyo|সাহায্য|advice|poramorsho|পরামর্শ)|'
            r'একটা\s+help|একটু\s+help'
        )
        if _re.search(help_pat, text, _re.IGNORECASE | _re.UNICODE) and ds.destructive_score == 0:
            # A help request without destructive cues is Benign.
            # Don't override category if it's already lower-risk.
            if cat in ("Harmful_Criticism_or_Abuse", "Reputation_Risk", "Rumor_Misinfo", "Defamation_Risk"):
                cat = "Benign"
                cat_conf = 0.55
                sev = 0
                sev_conf = 0.6

        # Fourth: overgeneralized destructive + institution target
        # = defamation = Defamation_Risk (not personal Harmful).
        if (cat == "Harmful_Criticism_or_Abuse" and ts.primary == "institution"
                and _re.search(
                    r'\b(?:all|every|sobai|shobai|sob|shob|sobbai)\b|'
                    r'\boverall|in general|everyone|'
                    r'\bcorrupt|দুর্নীতিবাজ|সবাই',
                    text, _re.IGNORECASE | _re.UNICODE)):
            cat = "Defamation_Risk"
            cat_conf = 0.65
            sev = 1
            sev_conf = 0.6

        if cat_conf < 0.50:
            if ds.direction == "destructive" and ts.primary in ("person", "institution"):
                if ts.primary == "person":
                    cat = "Harmful_Criticism_or_Abuse"  # personal attack
                else:
                    cat = "Defamation_Risk"  # institution
                cat_conf = 0.55
                sev = 1
                sev_conf = 0.6
            elif ds.direction == "constructive" and ts.primary in ("service", "institution"):
                cat = "Constructive_Criticism"
                cat_conf = 0.55
                sev = 0
                sev_conf = 0.6
            elif ds.direction == "sarcastic":
                cat = "Harmful_Criticism_or_Abuse" if ds.destructive_score > 0 else "Constructive_Criticism"
                cat_conf = 0.45
            elif ds.is_criticism and ts.primary in ("person", "institution"):
                cat = "Defamation_Risk" if ts.primary == "institution" else "Harmful_Criticism_or_Abuse"
                cat_conf = 0.50
            elif not ds.is_criticism and ds.direction == "neutral":
                # No critique, no target.  If the cat head is uncertain,
                # trust the lexicon: this is a Benign statement.
                cat = "Benign"
                cat_conf = 0.55
                sev = 0
                sev_conf = 0.6
            # else: keep cat as-is (likely Benign / neutral)

        # Policy
        ctx = {
            "category": cat,
            "severity": sev,
            "target": ts.primary,
            "criticism_direction": ds.direction,
        }
        decision = self.policy.decide(ctx)

        # Rewrite (only if action is suggest_rewrite or destructive)
        rewrite_text = text
        rewrite_changed = False
        if decision.action in ("suggest_rewrite", "warn_user"):
            rr = rule_rewrite(text, ds, ts)
            rewrite_text = rr.rewrite
            rewrite_changed = rr.changed

        latency = (time.perf_counter() - t0) * 1000.0
        return PipelineResult(
            text=text,
            category=cat,
            category_confidence=cat_conf,
            severity=sev,
            severity_label="Harmful" if sev == 1 else "Acceptable",
            severity_confidence=sev_conf,
            target=ts.primary,
            target_secondary=ts.secondary,
            criticism_direction=ds.direction,
            is_criticism=ds.is_criticism,
            action=decision.action,
            action_reason=decision.reason,
            rewrite=rewrite_text,
            rewrite_changed=rewrite_changed,
            latency_ms=latency,
            model_id=self.model_id,
            policy_id=self.policy_id,
        )


# Convenience entrypoint: a singleton-style instance for the API layer.
_default: CriticismPipeline | None = None


def get_pipeline(**kw) -> CriticismPipeline:
    global _default
    if _default is None:
        _default = CriticismPipeline(**kw)
    return _default
