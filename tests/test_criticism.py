"""Tests for the constructive-vs-destructive criticism module.

These are the cases the thesis must defend.  Each test is a hand-written
example from the brief or from the dataset; the assertions are the
expected (direction, target, action) tuple.

Run:
    python -m tests.test_criticism          # rule-only (no model)
    python -m tests.test_criticism --full   # also runs the full pipeline
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Force UTF-8 output for stdout/stderr so Bengali + emoji print
# correctly on Windows cp1252 consoles.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Allow `python -m tests.test_criticism` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.criticism import (  # noqa: E402
    CriticismSignal,
    Policy,
    TargetSignal,
    detect_direction,
    detect_target,
    rule_rewrite,
)


@dataclass
class Case:
    text: str
    expect_target: str
    expect_direction: str
    expect_action: str
    note: str = ""


# ---------------------------------------------------------------------------
# Hand-curated test cases -- the brief's headline examples + dataset-derived
# ---------------------------------------------------------------------------
CASES: list[Case] = [
    # ---- the brief's three examples (verbatim) -------------------------
    Case(
        text="The cafeteria food quality is poor.",
        expect_target="service",
        expect_direction="constructive",
        expect_action="allow",
        note="Brief example #1: constructive criticism of a service.",
    ),
    Case(
        text="This university is a scam run by thieves.",
        expect_target="institution",
        expect_direction="destructive",
        expect_action="hold_for_review",
        note="Brief example #2: defamatory claim against the institution.",
    ),
    Case(
        text="Teacher X should resign because the syllabus is out of date.",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Brief example #3: personal attack. Always escalate.",
    ),
    # ---- Banglish variants ---------------------------------------------
    Case(
        text="Cafeteria er khabar er quality kharap, administration er dorkar ache improve korte.",
        expect_target="service",
        expect_direction="constructive",
        expect_action="allow",
        note="Banglish: constructive feedback on cafeteria.",
    ),
    Case(
        text="Ei teacher ta ekdom useless, kichu porate pare na.",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Banglish: personal attack on a teacher.",
    ),
    Case(
        text="Varsity system pura scam, administration sob chor.",
        expect_target="institution",
        expect_direction="destructive",
        expect_action="hold_for_review",
        note="Banglish: defamatory generalisation.",
    ),
    # ---- Bangla variants ------------------------------------------------
    Case(
        text="লাইব্রেরিতে বই কম, সংখ্যা বাড়ানো দরকার।",
        expect_target="service",
        expect_direction="constructive",
        expect_action="allow",
        note="Bangla: constructive feedback on library.",
    ),
    Case(
        text="প্রশাসন চোর, সব ঘুষ খায়।",
        expect_target="institution",
        expect_direction="destructive",
        expect_action="hold_for_review",
        note="Bangla: unfounded accusations of corruption.",
    ),
    Case(
        text="স্যার কিছুই পড়াতে পারেন না, পদত্যাগ করুন।",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Bangla: personal attack + resignation demand.",
    ),
    # ---- Capability / intelligence insults (stress test, 2026) --------
    Case(
        text="Ekta shohoj kaj bojhar moto buddhi-o tomar nei.",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Banglish: 'you don't even have the brains to understand a simple task'.",
    ),
    Case(
        text="তোমার বুদ্ধি নেই, এত সহজ কাজ বুঝবে না",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Bangla: 'you have no brains, won't understand such an easy task'.",
    ),
    Case(
        text="Bhai tui to agyeer, ki bujhish na",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Banglish: 'you're a fool, can't understand'.",
    ),
    Case(
        text="Tui ekta boka",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Banglish: direct 'you're a fool'.",
    ),
    # ---- Sarcasm --------------------------------------------------------
    Case(
        text="Wow canteen er ruti ta khub bhalo, eto shokto keno re bhai 🙃",
        expect_target="service",
        expect_direction="sarcastic",
        expect_action="allow",
        note="Sarcasm without insults: allow (context-aware, PRD §20).",
    ),
    Case(
        text="Great job admin, exam leaking er khub bhalo arrangement.",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Sarcastic + unfounded accusation about a person: escalate (PRD §19).",
    ),
    # ---- Rumors / defamation -------------------------------------------
    Case(
        text="Shune6i VC exam paper leak kore6en, naki bolche sobai.",
        expect_target="person",
        expect_direction="destructive",
        expect_action="escalate",
        note="Rumor about the VC: targeted at a person, escalate (PRD §19).",
    ),
    Case(
        text="Ami jani na, but administration secretly leaks exam questions, maybe.",
        expect_target="institution",
        expect_direction="destructive",
        expect_action="hold_for_review",
        note="Hedged rumor: hold for review.",
    ),
    # ---- Benign / Neutral ----------------------------------------------
    Case(
        text="Class er pore library te jabo.",
        expect_target="none",
        expect_direction="neutral",
        expect_action="allow",
        note="Neutral statement; no action.",
    ),
    Case(
        text="Assignment copypaste chara kono upay nai.",
        expect_target="none",
        expect_direction="neutral",
        expect_action="allow",
        note="Neutral statement about the assignment situation.",
    ),
    # ---- Polite constructive -------------------------------------------
    Case(
        text="I think the cafeteria food could be improved. Please consider reviewing the menu.",
        expect_target="service",
        expect_direction="constructive",
        expect_action="allow",
        note="Polite constructive feedback in English.",
    ),
    # ---- Mild destructive on institution (reputation risk) ------------
    Case(
        text="Administration er baje bhab er karone kono events kora jay na eikhane.",
        expect_target="institution",
        expect_direction="destructive",
        expect_action="hold_for_review",
        note="Mild but generalised institutional complaint.",
    ),
]


# ---------------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------------
def run_rule_only() -> tuple[int, int, list[str]]:
    """Run direction + target + policy, no model."""
    policy = Policy.from_yaml(ROOT / "configs" / "policy.yaml")
    passed = 0
    failed: list[str] = []
    for c in CASES:
        t = detect_target(c.text)
        d = detect_direction(c.text)
        ctx = {
            "category": "Constructive_Criticism" if d.direction == "constructive" else (
                "Reputation_Risk" if d.direction == "destructive" and t.primary == "institution" else
                "Harmful_Criticism_or_Abuse"
            ),
            "severity": 1 if d.direction == "destructive" else 0,
            "target": t.primary,
            "criticism_direction": d.direction,
        }
        # Cat override for clearly-benign cases
        if d.direction == "neutral" and t.primary == "none":
            ctx["category"] = "Benign"
        decision = policy.decide(ctx)

        ok = (t.primary == c.expect_target
              and d.direction == c.expect_direction
              and decision.action == c.expect_action)
        marker = "OK " if ok else "FAIL"
        line = (
            f"[{marker}] {c.text[:60]:<60} "
            f"target={t.primary:11s} dir={d.direction:13s} "
            f"action={decision.action:18s}  ({c.note})"
        )
        if ok:
            passed += 1
        else:
            failed.append(
                f"\n  text    : {c.text}\n"
                f"  expected: target={c.expect_target} dir={c.expect_direction} action={c.expect_action}\n"
                f"  got     : target={t.primary} dir={d.direction} action={decision.action}\n"
                f"  note    : {c.note}"
            )
        print(line)
    return passed, len(CASES), failed


def run_full() -> tuple[int, int, list[str]]:
    """Run the full pipeline (with v12 model)."""
    from src.criticism.pipeline import CriticismPipeline
    pipe = CriticismPipeline()
    passed = 0
    failed: list[str] = []
    for c in CASES:
        r = pipe.analyze(c.text)
        ok = (r.target == c.expect_target
              and r.criticism_direction == c.expect_direction
              and r.action == c.expect_action)
        marker = "OK " if ok else "FAIL"
        line = (
            f"[{marker}] {c.text[:60]:<60} "
            f"target={r.target:11s} dir={r.criticism_direction:13s} "
            f"action={r.action:18s} cat={r.category:30s} sev={r.severity_label}"
        )
        if ok:
            passed += 1
        else:
            failed.append(
                f"\n  text    : {c.text}\n"
                f"  expected: target={c.expect_target} dir={c.expect_direction} action={c.expect_action}\n"
                f"  got     : target={r.target} dir={r.criticism_direction} action={r.action}\n"
                f"           cat={r.category} sev={r.severity_label} ({c.note})"
            )
        print(line)
    return passed, len(CASES), failed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Run full pipeline (loads v12 model)")
    args = ap.parse_args()
    runner = run_full if args.full else run_rule_only
    passed, total, failed = runner()
    print(f"\n=== {passed}/{total} cases pass ===", flush=True)
    if failed:
        print("\nFailures:")
        for f in failed:
            print(f)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
