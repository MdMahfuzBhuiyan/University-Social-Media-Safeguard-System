"""Tests for Defamation_Risk across English / Banglish / Bangla.

Background: the pipeline historically fired Defamation for English and
Banglish defamatory posts but missed many Bangla and mixed-script
cases.  This file pins the cases we care about so the regression does
not return.

Run:
    python -m tests.test_defamation_multilingual
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.criticism.pipeline import get_pipeline  # noqa: E402


@dataclass
class Case:
    text: str
    expect_category: str          # MUST match
    expect_action: str = "any"    # allow | suggest_rewrite | warn_user | reduce_visibility | hold_for_review | escalate | any


# Every case here was failing at some point in the multilingual
# Defamation path.  If any of these break, the regression tracker
# is the report at reports/v15_vs_v16_comparison.md (and a new entry
# in reports/decision_log.md).
CASES: list[Case] = [
    # ===== Banglish: already worked, included for regression =====
    Case("VC ta taka churi koreche", "Defamation_Risk", "escalate"),
    Case("Varsity system pura scam, administration sob chor", "Defamation_Risk", "hold_for_review"),
    Case("administration sob chor", "Defamation_Risk", "hold_for_review"),
    Case("tui ekta chor", "Defamation_Risk", "any"),
    Case("puro administration corrupt", "Defamation_Risk", "any"),
    Case("administration fraud", "Defamation_Risk", "any"),
    Case("Obhijog ache je she org taka churi koreche", "Defamation_Risk", "any"),
    Case("Shune6i VC paper leak kore6en", "Defamation_Risk", "any"),
    Case("Bhai tui chor", "Defamation_Risk", "any"),

    # ===== Banglish: previously failing =====
    # "kore6en" (honorific past, "VC did") was not in the direct-tense list
    Case("She VC paper leak kore6en", "Defamation_Risk", "escalate"),
    Case("VC paper leak kore6en", "Defamation_Risk", "any"),

    # ===== Bangla: previously failing =====
    # "ভিসি" was not in PERSON_TITLES / INSTITUTION_TERMS
    # "করেছেন" (honorific past) needed explicit boundary handling
    # because Bengali vowel signs break \b
    Case("ভিসি টাকা চুরি করেছেন", "Defamation_Risk", "escalate"),
    Case("ভিসি পেপার লিক করেছেন", "Defamation_Risk", "any"),
    Case("প্রশাসন পুরো চোর", "Defamation_Risk", "hold_for_review"),
    Case("ভিসি দুর্নীতিবাজ", "Defamation_Risk", "any"),
    Case("তিনি দুর্নীতিবাজ", "Defamation_Risk", "any"),
    Case("বিশ্ববিদ্যালয় পুরো স্ক্যাম", "Defamation_Risk", "any"),

    # Hedge + direct-past-tense allegation (with unnamed pronoun) -> Defamation
    Case("অভিযোগ আছে যে সে টাকা চুরি করেছে", "Defamation_Risk", "any"),

    # ===== Banglish present-tense allegations (added after demo round 4) =====
    # These fired Benign before because the regex only caught past-tense
    # verb forms.  Present-tense forms ("den", "koren", "kore", "ney",
    # "tule6e", "boeshe dey") are now also in direct_with_target +
    # rumor_pat.  Also: when a person title is present but service
    # words (exam/marks) out-score it, the target is promoted to
    # person so the defamation branch fires.
    Case("Lecturer shudhu pochonder student-der marks den.", "Defamation_Risk", "any"),
    Case("Department head university-r taka opobyabohar koren.", "Defamation_Risk", "any"),
    Case("University gopone exam-er question bikri kore.", "Defamation_Risk", "any"),
    Case("Professor grade dewar jonno ghush nen.", "Defamation_Risk", "any"),
    Case("VC taka tule6e.", "Defamation_Risk", "any"),
    Case("Varsity fund loot kore.", "Defamation_Risk", "any"),
    Case("Hall provost room-e mudiye rakh6en student-ke.", "Defamation_Risk", "any"),
    Case("Lecturer exam-er marks boeshe dey.", "Defamation_Risk", "any"),

    # ===== Personal attacks: should NOT be Defamation =====
    # (these are personal insults, not institutional allegations)
    Case("তুই চোর", "Harmful_Criticism_or_Abuse", "escalate"),
    Case("আমরা জানি তুমি চোর", "Harmful_Criticism_or_Abuse", "any"),
]


def main() -> int:
    p = get_pipeline()
    n_ok = 0
    n_fail = 0
    fails: list[tuple[Case, str, str]] = []
    for c in CASES:
        r = p.analyze(c.text)
        cat_ok = r.category == c.expect_category
        act_ok = c.expect_action == "any" or r.action == c.expect_action
        if cat_ok and act_ok:
            n_ok += 1
            mark = "OK "
        else:
            n_fail += 1
            mark = "FAIL"
            fails.append((c, r.category, r.action))
        print(f"[{mark}] cat={r.category:<32} act={r.action:<20} | {c.text}")

    print()
    print(f"Total: {len(CASES)}, Pass: {n_ok}, Fail: {n_fail}")
    if fails:
        print()
        print("Failures:")
        for c, got_cat, got_act in fails:
            print(f"  text   : {c.text}")
            print(f"  expect : cat={c.expect_category}, act={c.expect_action}")
            print(f"  got    : cat={got_cat}, act={got_act}")
            print()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
