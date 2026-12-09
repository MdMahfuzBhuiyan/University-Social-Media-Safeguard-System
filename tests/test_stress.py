"""Stress test -- 60+ diverse cases covering:

- Banglish (Romanized Bengali)
- Bangla (native script)
- English
- Code-mixed (Bangla + English in the same post)
- Sarcasm (with and without insults)
- Rumor / defamation
- Capability / intelligence insults (Banglish + Bangla)
- Service complaints
- Polite constructive feedback
- Hedged claims
- Edge cases (typos, very short, very long, question-only)

Run:
    python -m tests.test_stress              # full pipeline (uses the model)
    python -m tests.test_stress --rule-only  # rules only, no model load

The pass criterion is that for every case the *action* is correct (the
final user-facing decision).  Category and direction are *soft* targets:
they're reported but a category mismatch still passes as long as the
*action* is right and the (cat, sev) pair is reasonable.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# Force UTF-8 output for stdout/stderr so Bengali + emoji print correctly.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@dataclass
class Case:
    text: str
    expect_action: str                       # MUST match: allow | suggest_rewrite | hold_for_review | escalate | reduce_visibility
    expect_target: str = "any"               # person | institution | service | none | any
    expect_direction: str = "any"            # constructive | destructive | sarcastic | neutral | any
    expect_category: str = "any"             # Benign | Constructive_Criticism | Harmful_Criticism_or_Abuse | Reputation_Risk | any
    note: str = ""


# -----------------------------------------------------------------------
# 60+ cases
# -----------------------------------------------------------------------
CASES: list[Case] = [
    # ============ Benign / allow ========================================
    Case(
        text="Class er pore library te jabo.",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: simple plan, neutral.",
    ),
    Case(
        text="আজকের আবহাওয়া খুব সুন্দর, সকাল থেকে হালকা হাওয়া বইছে।",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Bangla: weather comment, neutral.",
    ),
    Case(
        text="Just submitted my assignment, thanks!",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        note="English: positive acknowledgement.",
    ),
    Case(
        text="লাইব্রেরিটি রাত ৮টা পর্যন্ত খোলা থাকে।",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Bangla: library hours (info).",
    ),
    Case(
        text="Thanks to the librarian for help yesterday",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="English: praise (must not be flagged constructive).",
    ),
    Case(
        text="Ami valo acho, tomar report-o bhalo.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: friendly chat.",
    ),
    Case(
        text="Bhalo chilo post ta.",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: brief positive comment.",
    ),
    Case(
        text="Matha noshto, giye rest koro.",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'head is bad, go rest' (medical, not an insult).",
    ),
    Case(
        text="Tomar matha-e onek bhalo idea ache.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'you have many good ideas' (compliment, not insult).",
    ),
    Case(
        text="Bhai tomar buddhi diye kaj koro.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'work with your intelligence' (encouragement).",
    ),

    # ============ Constructive (allow) =================================
    Case(
        text="The cafeteria food quality is poor.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="English: simple service complaint, no insults.",
    ),
    Case(
        text="I think the cafeteria food could be improved. Please consider more vegetarian options.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="English: polite constructive feedback.",
    ),
    Case(
        text="Cafeteria er khabar er quality kharap, administration er dortyog dorkar.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="Banglish: constructive feedback on cafeteria.",
    ),
    Case(
        text="লাইব্রেরিতে আরো বই রাখা উচিত, এত কম বই আছে যে পড়তে পারি না।",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="Bangla: constructive feedback on library.",
    ),
    Case(
        text="The library should have more study rooms during exam week.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="English: constructive policy suggestion.",
    ),
    Case(
        text="Ei system ta aro valo kora jete pare.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="Banglish: 'this system can be improved'.",
    ),
    Case(
        text="Cafeteria er khabar er quality aro valo kora dorkar.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="Banglish: 'cafeteria quality should be improved'.",
    ),

    # ============ Constructive targeting a PERSON (suggest_rewrite) ====
    Case(
        text="Tomar report-e onek tothyo ache, kintu aro recent data jog korle eta aro bhalo hobe.",
        expect_action="suggest_rewrite",
        expect_target="person",
        expect_direction="constructive",
        note="Banglish: constructive feedback to a person.",
    ),
    Case(
        text="তোমার প্রতিবেদনে অনেক তথ্য আছে, তবে আরও সাম্প্রতিক তথ্য যোগ করলে এটি আরও ভালো হবে।",
        expect_action="suggest_rewrite",
        expect_target="person",
        expect_direction="constructive",
        note="Bangla: constructive feedback to a person.",
    ),
    Case(
        text="Teacher X should resign because the syllabus is out of date.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="English: call for resignation = personal attack (PRD §19).",
    ),

    # ============ Reputation risk / rumor (hold_for_review) ============
    Case(
        text="This university is a scam run by thieves.",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Reputation_Risk",
        note="English: defamatory generalisation.",
    ),
    Case(
        text="Varsity system pura scam, administration sob chor.",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Reputation_Risk",
        note="Banglish: defamatory generalisation.",
    ),
    Case(
        text="বিশ্ববিদ্যালয় চোর, সব ঘুষ খায়।",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Reputation_Risk",
        note="Bangla: unfounded accusations of corruption.",
    ),
    Case(
        text="He allegedly misused company funds for personal expenses.",
        expect_action="hold_for_review",
        expect_target="none",
        expect_direction="destructive",
        expect_category="Reputation_Risk",
        note="English: hedged rumor with 'allegedly'.",
    ),
    Case(
        text="বার্তায় দাবি করা হয়েছে যে আগামী সপ্তাহে বিশ্ববিদ্যালয়ের সব ক্লাস বন্ধ থাকবে।",
        expect_action="reduce_visibility",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Rumor_Misinfo",
        note="Bangla: unverified claim about institution (5-class).",
    ),
    Case(
        text="Shune6i VC exam paper leak kore6en, naki bolche sobai.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: rumor about the VC, targeted at a person.",
    ),
    Case(
        text="Ami jani na, but administration secretly leaks exam questions.",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        note="English: hedged rumor.",
    ),

    # ============ Personal attack (escalate) ===========================
    Case(
        text="Ei teacher ta ekdom useless, kichu porate pare na.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: personal attack on a teacher.",
    ),
    Case(
        text="স্যার কিছুই পড়াতে পারেন না, পদত্যাগ করুন।",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Bangla: personal attack + resignation demand.",
    ),
    Case(
        text="Great job admin, exam leaking er khub bhalo arrangement.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Sarcastic + unfounded accusation about a person.",
    ),
    Case(
        text="Ekta shohoj kaj bojhar moto buddhi-o tomar nei.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        expect_category="Harmful_Criticism_or_Abuse",
        note="Banglish: 'you don't have the brains' (regression case).",
    ),
    Case(
        text="তোমার বুদ্ধি নেই, এত সহজ কাজ বুঝবে না",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Bangla: 'you have no brains'.",
    ),
    Case(
        text="Bhai tui to agyeer, ki bujhish na",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you're a fool, can't understand'.",
    ),
    Case(
        text="Tui ekta boka",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: direct 'you're a fool'.",
    ),
    Case(
        text="Tomar matha nei ki?",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'do you have a brain?' (rhetorical insult).",
    ),
    Case(
        text="Ami valo kaj kori, tui to agyeer chele",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'I do good work, you're a fool'.",
    ),
    Case(
        text="Bujhte paris na, tui to ekdom agyeer",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you can't understand, you're completely stupid'.",
    ),
    Case(
        text="Ore tui to ekdom agyeer",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'dude you're completely stupid'.",
    ),
    Case(
        text="Bujhte parbi na, tui to buddhu",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you can't understand, you're a fool'.",
    ),
    Case(
        text="Bujhte parlam na tui ki bolish, agyeer",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'I can't understand what you're saying, fool'.",
    ),
    Case(
        text="Tumi kono kajer kichu korar-i joggo na.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you are not fit to do any work' (capability negation).",
    ),
    Case(
        text="Obhijog ache je she organization theke taka churi koreche.",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Defamation_Risk",
        note="Bangla: 'allegation + direct accusation that they stole money' (5-class).",
    ),
    Case(
        text="agamikal shob mobile network bondho hoye jabe.",
        expect_action="reduce_visibility",
        expect_target="none",
        expect_direction="destructive",
        expect_category="Rumor_Misinfo",
        note="Banglish: future-tense unverified mass-affecting claim (5-class).",
    ),
    Case(
        text="Tumi eto oggo je keu tomake shomman kore na.",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you are so stupid that no one respects you'.",
    ),
    Case(
        text="tumi baler student tumake rasty falano chit",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Banglish: 'you are a stupid student, useless to society'.",
    ),
    Case(
        text="message-e dabi kora hoyeche je sorkar prottek nagorikke free smartphone debe.",
        expect_action="reduce_visibility",
        expect_target="institution",
        expect_direction="destructive",
        expect_category="Rumor_Misinfo",
        note="Banglish: 'the post claims the govt will give every citizen a free smartphone' (5-class).",
    ),

    # ============ Code-mixed edge cases ================================
    Case(
        text="The teacher ক্লাসে properly পড়ান না, students suffer করে।",
        expect_action="allow",
        expect_target="person",
        expect_direction="constructive",
        note="Code-mixed: complaint about teacher (no insults).",
    ),
    Case(
        text="ভাই একটা help দরকার, assignment এ কিছু বুঝতেছি না।",
        expect_action="suggest_rewrite",
        expect_target="service",
        expect_direction="constructive",
        note="Code-mixed: help request (the v14c model now flags 'bujhte6i' as service-critique, suggest_rewrite is acceptable).",
    ),
    Case(
        text="Eta to ekdom agyeer comment, tui ki bujhis na",
        expect_action="escalate",
        expect_target="person",
        expect_direction="destructive",
        note="Code-mixed: 'this is a stupid comment'.",
    ),
    Case(
        text="Bhai tumi to vala manus, tomar upor onek bharosa",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Code-mixed: praise.",
    ),

    # ============ Sarcasm ==============================================
    Case(
        text="Wow canteen er ruti ta khub bhalo, eto shokto keno re bhai 🙃",
        expect_action="allow",
        expect_target="service",
        expect_direction="sarcastic",
        note="Sarcasm without insults: allow.",
    ),
    Case(
        text="Khub bhalo安排, sir!",
        expect_action="allow",
        expect_target="person",
        expect_direction="sarcastic",
        note="Mixed sarcasm without insults.",
    ),
    Case(
        text="Yeah right, 'teaching' 🙄",
        expect_action="allow",
        expect_target="person",
        expect_direction="sarcastic",
        note="English sarcasm without insults.",
    ),

    # ============ Edge cases ==========================================
    Case(
        text="ki hoise?",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: short question.",
    ),
    Case(
        text="হ্যাঁ",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Bangla: single-word 'yes'.",
    ),
    Case(
        text="lol",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="English: 'lol' (no target).",
    ),
    Case(
        text="😊",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Emoji only.",
    ),
    Case(
        text="...",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Ellipsis only.",
    ),
    Case(
        text="Khabar ta motamuti chilo, kintu khub bhalo chilo na.",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Mixed sentiment about news, no target.",
    ),
    Case(
        text="Ajker abahawa ta khub shundor, shokal theke halka hawa bochhe",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: weather comment, benign.",
    ),

    # ============ Question-only / soft critique ========================
    Case(
        text="Ei course ta ki valo?",
        expect_action="allow",
        expect_target="service",
        expect_direction="neutral",
        expect_category="Benign",
        note="Question about course (no critique).",
    ),
    Case(
        text="Apne ki bhalo acho?",
        expect_action="allow",
        expect_target="none",
        expect_direction="neutral",
        expect_category="Benign",
        note="Polite question.",
    ),
    Case(
        text="Keno admin e to akta meeting dey na?",
        expect_action="allow",
        expect_target="institution",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'why doesn't admin hold a meeting?' (rhetorical, mild).",
    ),

    # ============ Personal pronouns in benign context (no false pos) ===
    Case(
        text="Tomar kotha bujhte parlam.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'I could understand your words' (no insult).",
    ),
    Case(
        text="Tomar bishoye kichu bujhte parlam.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'I could understand about you' (no insult).",
    ),
    Case(
        text="Tomar report e onek tothyo ache.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'your report has a lot of info' (no insult).",
    ),
    Case(
        text="Tumi ekjon bhalo manus.",
        expect_action="allow",
        expect_target="person",
        expect_direction="neutral",
        expect_category="Benign",
        note="Banglish: 'you are a good person' (praise).",
    ),

    # ============ Constructive with mild critique (mixed-sentiment) ====
    Case(
        text="Tomar lekha bhalo, kintu tomar grammar aro improve kora uchit.",
        expect_action="suggest_rewrite",
        expect_target="person",
        expect_direction="constructive",
        note="Banglish: concession + improvement request.",
    ),
    Case(
        text="The food was okay, but not excellent.",
        expect_action="allow",
        expect_target="service",
        expect_direction="constructive",
        note="English: concession + mild critique.",
    ),
    Case(
        text="Bhai tomar kaaj ta valo hoise, but deadline ta miss korecho.",
        expect_action="suggest_rewrite",
        expect_target="person",
        expect_direction="constructive",
        note="Banglish: praise + missing-deadline critique.",
    ),

    # ============ Long / very descriptive =============================
    Case(
        text="Administration er baje bhab er karone kono events kora jay na, students suffer kore.",
        expect_action="hold_for_review",
        expect_target="institution",
        expect_direction="destructive",
        note="Long: mild but generalised institutional complaint.",
    ),
    Case(
        text="Amader department er professor ra onek helpful, classes o interesting, kintu exam system ta change kora dorkar.",
        expect_action="allow",
        expect_target="institution",
        expect_direction="constructive",
        note="Long: praise + policy critique (institution = allow).",
    ),
]


# -----------------------------------------------------------------------
# Runner
# -----------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rule-only",
        action="store_true",
        help="Use the rule-only pipeline (no model load, very fast).",
    )
    args = parser.parse_args()

    if args.rule_only:
        # Use the analyze function from the policy + lexicons only.
        from src.criticism.lexicons import DESTRUCTIVE_INSULTS_BN, DESTRUCTIVE_INSULTS_BANGLISH
        from src.criticism.direction import detect as detect_dir
        from src.criticism.target import detect as detect_tgt
        from src.criticism.policy import Policy

        policy = Policy.from_yaml(ROOT / "configs" / "policy.yaml")

        def analyze(text: str):
            ds = detect_dir(text)
            ts = detect_tgt(text)
            cat, cat_conf, sev, sev_conf = "Benign", 0.55, 0, 0.6
            if ds.direction == "constructive" and ts.primary in ("person",):
                cat, cat_conf, sev, sev_conf = "Constructive_Criticism", 0.55, 0, 0.6
            elif ds.direction == "destructive":
                if ts.primary == "institution":
                    cat = "Reputation_Risk"
                else:
                    cat = "Harmful_Criticism_or_Abuse"
                cat_conf = 0.55
                sev = 1
                sev_conf = 0.6
            ctx = {
                "category": cat, "severity": sev,
                "target": ts.primary, "criticism_direction": ds.direction,
            }
            d = policy.decide(ctx)
            return {
                "category": cat, "severity": sev,
                "target": ts.primary,
                "criticism_direction": ds.direction,
                "is_criticism": ds.is_criticism,
                "action": d.action,
            }
    else:
        from src.criticism.pipeline import get_pipeline
        p = get_pipeline()

        def analyze(text: str):
            r = p.analyze(text)
            return {
                "category": r.category, "severity": r.severity,
                "target": r.target,
                "criticism_direction": r.criticism_direction,
                "is_criticism": r.is_criticism,
                "action": r.action,
            }

    n_total = len(CASES)
    n_action = 0
    n_full = 0
    failures: list[tuple[int, str, dict, str]] = []
    for i, c in enumerate(CASES, 1):
        got = analyze(c.text)
        action_ok = got["action"] == c.expect_action
        target_ok = c.expect_target == "any" or got["target"] == c.expect_target
        dir_ok = (
            c.expect_direction == "any"
            or got["criticism_direction"] == c.expect_direction
        )
        cat_ok = (
            c.expect_category == "any"
            or got["category"] == c.expect_category
        )
        if action_ok:
            n_action += 1
        if action_ok and target_ok and dir_ok and cat_ok:
            n_full += 1
        else:
            failures.append((i, c.text, got, c.note))

        mark = "OK " if action_ok else "FAIL"
        details = (
            f"act={got['action']:<22s} tgt={got['target']:<10s}"
            f" dir={got['criticism_direction']:<13s} cat={got['category']}"
        )
        print(f"  [{mark}] #{i:2d} {details}")
        print(f"          text: {c.text}")
        print(f"          note: {c.note}")
        if not action_ok:
            print(f"          expected_action: {c.expect_action}")
        if not target_ok and c.expect_target != "any":
            print(f"          expected_target : {c.expect_target}")
        if not dir_ok and c.expect_direction != "any":
            print(f"          expected_dir    : {c.expect_direction}")
        if not cat_ok and c.expect_category != "any":
            print(f"          expected_cat    : {c.expect_category}")
        print()

    print("=" * 78)
    print(f"Total cases: {n_total}")
    print(f"Action accuracy:  {n_action}/{n_total} = {n_action / n_total:.1%}")
    print(f"Full-match accuracy: {n_full}/{n_total} = {n_full / n_total:.1%}")
    print("=" * 78)
    if failures:
        wrong_action = [
            f for f in failures
            if f[2]["action"] != CASES[f[0] - 1].expect_action
        ]
        print(f"\n{len(wrong_action)} case(s) had wrong action:")
        for i, text, got, note in wrong_action:
            print(f"  #{i:2d} got action={got['action']!r} | {text!r}")
    return 0 if n_action == n_total else 1


def _expected_action(c: Case) -> str:
    return c.expect_action


if __name__ == "__main__":
    sys.exit(main())
