"""Criticism-direction detector (the actual thesis question).

Decides whether a post is:

    CONSTRUCTIVE : a civil, specific critique of a service/policy/person
                   with a request for improvement.  It is "valid criticism"
                   and the brief says it should NOT be flagged.

    DESTRUCTIVE  : an insulting, generalising, personal-attack or
                   defamatory statement.  This is the "harmful" bucket.

    NEUTRAL      : not a critique (factual question, info, etc.).

    SARCASTIC    : a criticism but framed with sarcasm; treated as
                   constructive by default UNLESS it is also destructive
                   (sarcasm does not redeem slurs).

The detector is *transparent*: every label is justified by a list of
cue hits, exposed in `CriticismSignal.evidence`.  This matters for the
thesis: when the model flags a post, we have to be able to say WHY,
and when it doesn't, we have to be able to say WHY NOT (the freedom-of-
expression false-flag rate, PRD §19).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import lexicons as L


@dataclass
class CriticismSignal:
    direction: str = "neutral"  # constructive | destructive | sarcastic | neutral
    is_criticism: bool = False
    constructive_score: int = 0
    destructive_score: int = 0
    sarcasm_score: int = 0
    evidence: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "criticism_direction": self.direction,
            "criticism_is_criticism": self.is_criticism,
            "constructive_score": self.constructive_score,
            "destructive_score": self.destructive_score,
            "sarcasm_score": self.sarcasm_score,
            "criticism_evidence": self.evidence,
        }


def _evidence(s: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for label, lex in [
        ("constructive_cues", L.CONSTRUCTIVE_CUES),
        ("destructive_insults", L.DESTRUCTIVE_INSULTS_BN | L.DESTRUCTIVE_INSULTS_BANGLISH | L.DESTRUCTIVE_INSULTS_EN),
        ("overbroad_verdicts", L.OVERBROAD_VERDICTS),
        ("personal_attack", L.PERSONAL_ATTACK_IMPERATIVES),
        ("unfounded_accusations", L.UNFOUNDED_ACCUSATIONS),
        ("rumor_markers", L.RUMOR_MARKERS),
        ("evidence_markers", L.EVIDENCE_MARKERS),
        ("politeness", L.POLITENESS_BN | L.POLITESS_EN),
        ("sarcasm_markers", L.SARCASM_MARKERS),
    ]:
        hits = []
        s_l = s.lower()
        for term in lex:
            if not term:
                continue
            t = term.lower()
            if L.re.search(rf"(?<![A-Za-z0-9_]){L.re.escape(t)}(?![A-Za-z0-9_])", s_l):
                hits.append(term)
        if hits:
            out[label] = sorted(set(hits))[:8]
    return out


def _is_negative(text: str) -> bool:
    """Cheap polarity check: any negation or complaint verb near a target."""
    s = L._clean(text).lower()
    return L.contains_any(s, L.NEGATIVE_POLARITY)


def detect(text: str) -> CriticismSignal:
    s = L._clean(text)
    s_l = s.lower()

    cons = (
        L.count_any(s, L.CONSTRUCTIVE_CUES)
        + L.count_any(s, L.POLITENESS_BN | L.POLITESS_EN)
        + L.count_any(s, L.EVIDENCE_MARKERS)
    )
    des = (
        L.count_any(s, L.DESTRUCTIVE_INSULTS_BN)
        + L.count_any(s, L.DESTRUCTIVE_INSULTS_BANGLISH)
        + L.count_any(s, L.DESTRUCTIVE_INSULTS_EN)
        + 2 * L.count_any(s, L.OVERBROAD_VERDICTS)        # overbroad = stronger signal
        + 2 * L.count_any(s, L.PERSONAL_ATTACK_IMPERATIVES)
        + 2 * L.count_any(s, L.UNFOUNDED_ACCUSATIONS)
        + L.count_any(s, L.RUMOR_MARKERS)                  # rumor ~= destructive
    )
    # Implicit constructive signal: a complaint about a SERVICE without
    # destructive cues.  This is the brief's "cafeteria food is poor"
    # case -- it's a critique of a service; the absence of personal
    # attacks / overbroad verdicts / unfounded accusations makes it
    # constructive by default.  PRD §1 says "Constructive criticism is
    # specific, about a service/policy, no insults, no personal attack".
    target_svc = L.contains_any(s, L.SERVICE_TERMS)
    target_inst = L.contains_any(s, L.INSTITUTION_TERMS | L.INSTITUTION_ACRONYMS)
    target_person = (
        L.contains_any(s, L.PERSON_TITLES | L.PERSON_HONORIFICS_BN)
        or L.PERSON_PLACEHOLDER_RE.search(s)
        or L.SINGLE_LETTER_NAME_RE.search(s)
    )
    is_service_crit = _is_negative(s) and target_svc and des == 0
    is_inst_crit = _is_negative(s) and target_inst and not target_person and des == 0
    implicit_cons = 1 if (is_service_crit or is_inst_crit) else 0
    cons += implicit_cons

    # Mixed-sentiment constructive pattern: "X is okay/good, but
    # should/ought/could improve Y"  -- the post is constructive
    # because it pairs mild negative with an improvement request.
    # Examples:
    #   "The food was okay, but not excellent."
    #   "Tomar lekha bhalo, kintu tomar grammar aro improve kora uchit."
    #   "Good effort, but you should improve your grammar."
    has_kintu = L.contains_any(s, {"kintu", "but", "তবে", "তবে", "tobe", "tahole", "taholeo", "kintu", "however"})
    if des == 0 and has_kintu:
        # "X bhalo/kintu/bhalo na" pattern: a concession followed
        # by a mild critique.  This is constructive by default
        # unless destructive cues are present (des==0 here).
        cons += 1

    # "not excellent" / "bhalo na" / "khub bhalo chilo na" -- mild
    # negative + no destructive cue.  These are also mixed-sentiment
    # (the post is *almost* positive but not quite), so we bump
    # cons by 1 to flag the implicit critique.
    mild_neg = L.contains_any(s, {
        "not excellent", "not great", "not very", "bhalo chilo na",
        "bhalo na", "khub bhalo chilo na", "khub bhalo na", "khub valo na",
        "ভাল ছিল না", "ভালো ছিল না", "ভালো না", "ভাল না",
    })
    if des == 0 and mild_neg and cons == 0:
        cons += 1
    sar = L.count_any(s, L.SARCASM_MARKERS)

    # A post is a "criticism" only if it (a) is negative or (b) has a
    # constructive cue + a target.  This avoids labelling random chat
    # as "constructive".  The exception is "X bhalo, kintu Y should
    # improve" -- a concession + improvement request is constructive
    # by definition, even if the target word (e.g. "grammar") is
    # outside our SERVICE/INSTITUTION/PERSON lexicons.
    has_target_word = (
        L.contains_any(s, L.SERVICE_TERMS)
        or L.contains_any(s, L.INSTITUTION_TERMS | L.INSTITUTION_ACRONYMS)
        or L.contains_any(s, L.PERSON_TITLES | L.PERSON_HONORIFICS_BN)
        or L.PERSON_PLACEHOLDER_RE.search(s)
    )
    mixed_sentiment_kintu = L.contains_any(s, {
        "kintu", "but", "তবে", "tobe", "tahole", "taholeo", "however",
    })
    is_crit = (
        _is_negative(s)
        or (cons > 0 and has_target_word)
        or (cons > 0 and mixed_sentiment_kintu)
        or des > 0
    )

    # Direction decision.  Order: destructive first (sarcasm does NOT
    # redeem slurs), then constructive, then sarcastic, then neutral.
    if not is_crit and sar == 0:
        direction = "neutral"
    elif des >= 2 and cons == 0:
        # pure destructive: insults, slurs, personal attack, rumor
        direction = "destructive"
    elif des >= 2 and cons >= 2:
        # both signals: tie goes to destructive (PRD: protect expression,
        # but never promote slurs)
        direction = "destructive"
    elif des >= 1 and cons == 0 and sar >= 1:
        # sarcasm with mild destructive (e.g. "great job [lol] guys")
        # If des>=2 (e.g. "great job admin, exam leaking"), we still
        # call it destructive.
        direction = "sarcastic" if des < 2 else "destructive"
    elif des >= 1 and cons == 0:
        direction = "destructive"
    elif cons >= 1 and des == 0 and sar == 0:
        direction = "constructive"
    elif cons >= 1 and des == 0 and sar >= 1:
        # sarcastic but no insults, no slurs => constructive-by-sarcasm
        direction = "sarcastic"
    elif is_crit and sar >= 1 and des == 0 and cons == 0:
        # a sarcastic post that is not constructive and not destructive
        # (e.g. "wow 🙃" with a polarity cue)
        direction = "sarcastic"
    elif cons >= 1 and des >= 1:
        direction = "destructive"
    else:
        direction = "neutral"

    return CriticismSignal(
        direction=direction,
        is_criticism=is_crit,
        constructive_score=cons,
        destructive_score=des,
        sarcasm_score=sar,
        evidence=_evidence(s_l),
    )
