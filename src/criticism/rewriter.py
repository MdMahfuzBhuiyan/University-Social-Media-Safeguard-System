"""Constructive-rewrite module.

The brief lists "Suggest rewriting" as one of the six moderation
actions.  This module rewrites a destructive post into a constructive
version that keeps the same underlying complaint but drops the slurs,
insults, and personal attacks.

Two implementations:

1. **Rule-based** (always available, fast, auditable).  Strips
   destructive cues, replaces personal attacks with neutral referents,
   and re-frames the statement as a request for improvement.

2. **LLM-based** (optional, requires Qwen3-4B local).  Higher-quality
   rewrites but not deterministic.  Use only when the LLM weights are
   present (`models/qwen3_4b/`).

The rule-based version is what the thesis will ship: it is auditable
in a viva ("here is the exact rule that fired"), it runs in <5 ms on
CPU, and it does not require GPU at inference time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import lexicons as L
from .direction import CriticismSignal
from .target import TargetSignal


@dataclass
class RewriteResult:
    original: str
    rewrite: str
    method: str       # "rule" | "llm" | "no-rewrite-needed"
    changed: bool
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "rewrite_original": self.original,
            "rewrite_output": self.rewrite,
            "rewrite_method": self.method,
            "rewrite_changed": self.changed,
            "rewrite_note": self.note,
        }


# Order matters: more specific phrases first.
PHRASE_REPLACEMENTS: list[tuple[re.Pattern, str]] = [
    # personal attack imperatives -> "should resign" -> "could reconsider"
    (re.compile(r"\b(should|must|need to)\s+resign\b", re.I), "could reconsider their position"),
    (re.compile(r"\bresign\b", re.I), "step down"),
    (re.compile(r"\b(go to hell|get lost|fuck off)\b", re.I), "be open to feedback"),
    (re.compile(r"\b(should|must)\s+die\b", re.I), "should listen to feedback"),
    # overbroad verdicts
    (re.compile(r"\b(useless|incompetent)\b", re.I), "could be improved"),
    (re.compile(r"\b(the whole|all of them|every one|they all)\b", re.I), "the system"),
    (re.compile(r"\b(scam|fraud|thieves?)\b", re.I), "needs review"),
    # slur bucket (Banglish) -> neutral noun
    (re.compile(r"\b(boka|bokacoda|ahammok|gadha)\b", re.I), "[inappropriate]"),
    (re.compile(r"\b(harami|haramkhor|haramjada|chor|chorer baccha)\b", re.I), "[inappropriate]"),
    (re.compile(r"\b(kutta|kukur|chagol|suyor)\b", re.I), "[inappropriate]"),
    (re.compile(r"\b(idiot|moron|fool|dumb|scumbag)\b", re.I), "[inappropriate]"),
    (re.compile(r"\b(shit|shitty|asshole|bitch|bastard)\b", re.I), "[inappropriate]"),
]

# Template-based construction: a destructive claim about a person gets
# re-cast as a request for review.
PERSON_REWRITE_TEMPLATE = (
    "I am concerned about recent decisions in {ref}. "
    "Could the responsible authority review {ref}'s handling of this issue "
    "and share what steps are being taken to address it?"
)

INSTITUTION_REWRITE_TEMPLATE = (
    "I have concerns about how {topic} is being managed. "
    "Could the administration look into this and consider improvements?"
)

SERVICE_REWRITE_TEMPLATE = (
    "I think the {topic} could be improved. "
    "Could the responsible team look into this?"
)


def _strip_insults(s: str) -> str:
    out = s
    for pat, rep in PHRASE_REPLACEMENTS:
        out = pat.sub(rep, out)
    # collapse repeated whitespace
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _detect_topic(text: str, target: TargetSignal) -> str:
    if target.evidence.get("service"):
        return target.evidence["service"][0]
    if target.evidence.get("institution"):
        return target.evidence["institution"][0]
    if target.evidence.get("person_title"):
        return "this matter"
    return "this matter"


def rule_rewrite(
    text: str,
    direction: CriticismSignal,
    target: TargetSignal,
) -> RewriteResult:
    """Deterministic rule-based constructive rewrite."""
    # If the post is already constructive, no rewrite needed.
    if direction.direction == "constructive":
        return RewriteResult(
            original=text,
            rewrite=text,
            method="no-rewrite-needed",
            changed=False,
            note="Already constructive.",
        )

    cleaned = _strip_insults(text)
    if cleaned == text:
        # no destructive cues fired, nothing to strip
        return RewriteResult(
            original=text,
            rewrite=text,
            method="no-rewrite-needed",
            changed=False,
            note="No destructive cue to strip.",
        )

    topic = _detect_topic(text, target)
    if target.primary == "person":
        ref = target.evidence.get("person_title", ["the person"])[0]
        rewrite = PERSON_REWRITE_TEMPLATE.format(ref=ref)
    elif target.primary == "institution":
        rewrite = INSTITUTION_REWRITE_TEMPLATE.format(topic=topic)
    elif target.primary == "service":
        rewrite = SERVICE_REWRITE_TEMPLATE.format(topic=topic)
    else:
        rewrite = INSTITUTION_REWRITE_TEMPLATE.format(topic=topic)

    return RewriteResult(
        original=text,
        rewrite=rewrite,
        method="rule",
        changed=True,
        note="Destructive cues stripped; re-cast as a request for review.",
    )


# Optional LLM-based rewriter.  Loaded lazily; never required.
_LLM = None
_LLM_TOK = None


def _load_llm():
    global _LLM, _LLM_TOK
    if _LLM is not None:
        return
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("transformers/torch not available") from e
    model_path = "models/qwen3_4b"
    if not Path(model_path).exists():
        raise FileNotFoundError(f"LLM weights not found at {model_path}")
    _LLM_TOK = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    _LLM = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="auto"
    )


def llm_rewrite(text: str, *, max_new_tokens: int = 96) -> RewriteResult:
    """LLM-based rewrite (only used when Qwen3 weights are present)."""
    _load_llm()
    import torch
    prompt = (
        "You are a university moderation assistant. Rewrite the following "
        "social-media post so that it (a) keeps the same underlying "
        "complaint, (b) drops insults, slurs, and personal attacks, and "
        "(c) frames the issue as a constructive request for improvement. "
        "Reply with the rewritten post only, no preamble.\n\n"
        f"Post: {text}\n\nRewritten:"
    )
    inp = _LLM_TOK(prompt, return_tensors="pt").to(_LLM.device)
    with torch.inference_mode():
        out = _LLM.generate(
            **inp, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1
        )
    text_out = _LLM_TOK.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
    return RewriteResult(
        original=text,
        rewrite=text_out.strip(),
        method="llm",
        changed=text_out.strip() != text,
        note="LLM-based rewrite (Qwen3-4B).",
    )
