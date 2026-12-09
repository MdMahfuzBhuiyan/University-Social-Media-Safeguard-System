"""Target-entity detection for the criticism module.

Given a post, identify WHAT the post is about.  The thesis brief gives
the canonical contrast:

    "The cafeteria food quality is poor."        -> service (civically)
    "This university is a scam run by thieves."  -> institution (defamatory)
    "Teacher X should resign because..."         -> person (harassment risk)

Output: TargetSignal dataclass with:

    primary   : "person" | "institution" | "service" | "none"
    secondary : list of other targets present
    scores    : per-target hit counts (so the actions engine can apply
                a stricter policy when multiple targets are hit, e.g.
                "person + institution" = coordinated defamation)
    explicit  : True if a [PERSON] placeholder / @user / proper-name cue
                is present (used to forbid publishing raw text)

This is a deterministic, lexicon-based detector.  The v12 model is
trained only on category+severity -- it does not have a target head.
Adding one would require another fine-tune; for the thesis' "constructive
vs destructive" question, a high-precision lexicon is sufficient and
auditable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import lexicons as L


@dataclass
class TargetSignal:
    primary: str = "none"        # person | institution | service | none
    secondary: list[str] = field(default_factory=list)
    scores: dict[str, int] = field(default_factory=dict)
    explicit_person: bool = False
    evidence: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "target_primary": self.primary,
            "target_secondary": self.secondary,
            "target_scores": self.scores,
            "target_explicit_person": self.explicit_person,
            "target_evidence": self.evidence,
        }


# Vocative-only honorifics (bhai, vai, bhaiya, bondhu) only count
# as person targets when paired with a destructive cue.  Otherwise
# "Bhai, ki holo?" is just an address, not a target.
VOCATIVE_ONLY: set[str] = {"bhai", "vai", "vaiya", "bhaiya", "bondhu", "boss", "boss er"}


def _score_target(text: str) -> dict[str, int]:
    s = L._clean(text)
    s_l = s.lower()
    # Detect destructive cues first; vocative honorifics are
    # demoted to 0 if no destructive cue is present.
    has_insult = (
        L.contains_any(s, L.DESTRUCTIVE_INSULTS_BN)
        or L.contains_any(s, L.DESTRUCTIVE_INSULTS_BANGLISH)
        or L.contains_any(s, L.DESTRUCTIVE_INSULTS_EN)
        or L.contains_any(s, L.OVERBROAD_VERDICTS)
        or L.contains_any(s, L.PERSONAL_ATTACK_IMPERATIVES)
    )
    has_destructive_direction = has_insult or L.contains_any(
        s, L.UNFOUNDED_ACCUSATIONS
    ) or L.contains_any(s, L.RUMOR_MARKERS)

    # Count person titles; vocatives get 0 unless destructive
    real_titles_hits = 0
    vocative_hits = 0
    for term in L.PERSON_TITLES:
        if not term: continue
        if L.re.search(rf"(?<![A-Za-z0-9_]){L.re.escape(term.lower())}(?![A-Za-z0-9_])", s_l):
            if term in VOCATIVE_ONLY and not has_destructive_direction:
                vocative_hits += 1  # counts but does NOT boost person score
            else:
                real_titles_hits += 1
    person_hits = real_titles_hits + L.count_any(s, L.PERSON_HONORIFICS_BN)

    # Single-letter name placeholder near a title (e.g. "Teacher X")
    if L.SINGLE_LETTER_NAME_RE.search(s) and person_hits > 0:
        person_hits += 1
    inst_hits = (
        L.count_any(s, L.INSTITUTION_TERMS)
        + L.count_any(s, L.INSTITUTION_ACRONYMS)
    )
    service_hits = L.count_any(s, L.SERVICE_TERMS)
    # Second-person + destructive-cue boost: when a post has both a
    # 2nd-person pronoun ("tui", "toke") and a destructive-cue
    # ("gadha", "obhadra"), the target is a person (you, addressee).
    has_2p = L.contains_any(s, L.SECOND_PERSON_ATTACK_CUES)
    if has_2p and has_insult:
        person_hits += 2  # strong "you + slur" signal

    return {
        "person": person_hits
                  + 3 * len(L.PERSON_PLACEHOLDER_RE.findall(s)),
        "institution": inst_hits,
        "service": service_hits * 2,
    }


def _evidence_for(text: str) -> dict[str, list[str]]:
    s = L._clean(text)
    out: dict[str, list[str]] = {}
    for label, lex in [
        ("person_title", L.PERSON_TITLES | L.PERSON_HONORIFICS_BN),
        ("institution", L.INSTITUTION_TERMS | L.INSTITUTION_ACRONYMS),
        ("service", L.SERVICE_TERMS),
    ]:
        hits = []
        for term in lex:
            if not term:
                continue
            t = term.lower()
            if L.re.search(rf"(?<![A-Za-z0-9_]){L.re.escape(t)}(?![A-Za-z0-9_])", s.lower() if label != "person_title" else s):
                hits.append(term)
        if hits:
            out[label] = sorted(set(hits))[:6]
    return out


def detect(text: str) -> TargetSignal:
    s = L._clean(text)
    scores = _score_target(s)
    explicit = bool(L.PERSON_PLACEHOLDER_RE.search(s))

    # Demote institution when the person count is high.  Person titles
    # that double as institution roles (vc, registrar, dean, admin) are
    # person-only -- the institution score should drop accordingly.
    if scores["person"] >= 1 and scores["person"] >= scores["institution"]:
        scores["institution"] = max(0, scores["institution"] - scores["person"])

    # rank
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    primary, top_score = ranked[0]

    # Re-rank: when NO target cue fired at all, default to `none`.
    # The lexicographic tie-break would otherwise default to
    # "institution" (alphabetically first), which is wrong.
    if top_score == 0:
        primary = "none"

    # Re-rank: explicit person placeholder always wins.
    if explicit:
        primary = "person"

    # Re-rank: when a person title is present and the service hit is
    # generic (e.g. "exam" -- an academic process, not a service
    # target), prefer person.  This is a tie-break for cases like
    # "Great job admin, exam leaking ..." where the post is about a
    # person, not the exam-as-service.
    if (
        primary == "service"
        and scores.get("person", 0) >= 1
        and scores.get("person", 0) >= scores.get("service", 0) // 2
    ):
        primary = "person"

    # Re-rank: if institution is hit and service is hit only via
    # generic terms (exam/assignment -- academic processes, not
    # physical services), prefer institution.
    GENERIC_SERVICE_TERMS = {"exam", "exams", "exam er", "pariksha", "পরীক্ষা",
                             "assignment", "ct", "test", "syllabus", "marks",
                             "grade", "result"}
    s_l = L._clean(text).lower()
    service_hits = [t for t in L.SERVICE_TERMS
                    if L.re.search(rf"(?<![A-Za-z0-9_]){L.re.escape(t.lower())}(?![A-Za-z0-9_])", s_l)]
    only_generic = service_hits and all(t.lower() in GENERIC_SERVICE_TERMS for t in service_hits)
    if (
        primary == "service"
        and only_generic
        and scores.get("institution", 0) >= 1
    ):
        primary = "institution"

    # A service-only mention ("library te jabo") without negative
    # polarity OR constructive cues OR destructive cues is
    # informational, not a target of criticism.  We only treat
    # service as a target when the post is *about* the service
    # (i.e. someone is criticising or complimenting it).
    service_only = (
        scores.get("service", 0) > 0
        and scores.get("person", 0) == 0
        and scores.get("institution", 0) == 0
    )
    if service_only:
        from . import lexicons as Lx
        s_clean = L._clean(text)
        has_negative = L.contains_any(s_clean, Lx.NEGATIVE_POLARITY)
        has_destructive = L.contains_any(
            s_clean,
            Lx.DESTRUCTIVE_INSULTS_BN
            | Lx.DESTRUCTIVE_INSULTS_BANGLISH
            | Lx.DESTRUCTIVE_INSULTS_EN
            | Lx.OVERBROAD_VERDICTS
            | Lx.PERSONAL_ATTACK_IMPERATIVES
            | Lx.UNFOUNDED_ACCUSATIONS,
        )
        has_constructive = L.contains_any(s_clean, Lx.CONSTRUCTIVE_CUES | Lx.POLITENESS_BN | Lx.POLITESS_EN)
        if not (has_negative or has_destructive or has_constructive):
            primary = "none"
            scores["service"] = 0

    secondary = [k for k, v in ranked if k != primary and v > 0]

    return TargetSignal(
        primary=primary,
        secondary=secondary,
        scores=scores,
        explicit_person=explicit,
        evidence=_evidence_for(s),
    )
