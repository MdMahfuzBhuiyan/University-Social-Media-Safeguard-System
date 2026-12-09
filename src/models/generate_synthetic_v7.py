"""Synthetic_v7 -- Rumor_Misinfo vs Defamation_Risk distinction.

Goal: train v15 model with 5-class head:
  - Benign
  - Constructive_Criticism
  - Harmful_Criticism_or_Abuse
  - Rumor_Misinfo
  - Defamation_Risk

Rule for splitting (from PRD brief + dataset rubric):
  - **Rumor_Misinfo**: hedge + unverified + about institution or mass event
    * "I heard X", "shune6i X", "allegedly X"
    * "sorkar prottek X debe" (mass-affecting unverified promise)
    * "obhijog ache" without naming a specific wrongdoer
    * target is usually "institution" or "none" (not a specific person)
    * sev: 1-2 (low-medium harm)
  - **Defamation_Risk**: direct accusation of wrongdoing + named person
    * "X taka churi koreche", "X is corrupt", "X takes bribes"
    * "exam controller paper leak korechen" (named role, alleged act)
    * "she organization theke taka churi koreche" (named entity)
    * target is usually "institution" or "person"
    * sev: 2 (high harm)

Generates 800+ cases split roughly 60/40 Rumor_Misinfo / Defamation_Risk.
"""
from __future__ import annotations

import random
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "processed" / "synthetic_v7.parquet"
REPORT = REPO / "reports" / "v15_synthetic_v7.md"

random.seed(20261017)
ROWS: list[tuple[str, str, str, int, str]] = []


def add(text: str, lang: str, cat: str, sev: int, tgt: str) -> None:
    s = unicodedata.normalize("NFC", text)
    s = s.replace("‌", "").replace("﻿", "")
    s = s.replace("[URL]", " ").replace("[USER]", " ")
    s = " ".join(s.split()).strip()
    if s:
        ROWS.append((s, lang, cat, sev, tgt))


# =====================================================================
# Rumor_Misinfo: hedge + unverified + institution/mass, no named culprit
# =====================================================================

RUMOR_HEDGES = [
    "Shune6i", "Shunechi", "Shunlam", "Manush bole", "Keu bole",
    "Keu amake boleche", "Gujbo ase", "Information ase",
    "Bhabna kora hocche", "Doubt ase", "Allegation ache",
    "Kotha shona jachhe", "Naki", "Naki bolche", "Bhabna kori",
    "Mone hoy", "Dekhchi je", "Lage je",
    "I heard", "Rumor has it", "They say", "Someone told me",
    "Allegedly", "Apparently", "Supposedly",
    "Reports suggest", "It's alleged", "I suspect",
    "I think maybe", "Manush bole shune6i", "Keu bole6e",
    "Possible that", "Hearsay", "Shune6i shune6i",
]
RUMOR_HEDGES_BN = [
    "শুনেছি", "শুনলাম", "মানুষ বলে", "কেউ বলছে",
    "গুজব আছে", "সন্দেহ আছে", "জানা গেছে", "অভিযোগ আছে",
    "কথা শোনা যাচ্ছে", "নাকি", "নাকি বলছে", "মনে হয়",
    "বলা হচ্ছে", "শুনেছি শুনেছি", "বলছে কেউ কেউ",
]

RUMOR_INSTITUTIONS = [
    "university", "department", "administration", "VC office",
    "registrar office", "library", "cafeteria", "canteen",
    "hostel", "bus service", "exam controller", "admission office",
    "academic council", "finance department", "IT department",
    "admission committee", "controller of examinations",
    "this varsity", "this department", "the campus",
]
RUMOR_INSTITUTIONS_BN = [
    "বিশ্ববিদ্যালয়", "বিভাগ", "প্রশাসন", "উপাচার্য দপ্তর",
    "রেজিস্ট্রার দপ্তর", "লাইব্রেরি", "ক্যান্টিন", "হোস্টেল",
    "পরীক্ষা নিয়ন্ত্রক", "ভর্তি কমিটি", "আইটি বিভাগ",
]

RUMOR_CLAIMS = [
    "is going to shut down next semester",
    "will be closed for the entire month",
    "may increase fees by 30 percent",
    "is planning to lay off staff",
    "is considering merging with another dept",
    "is in financial trouble",
    "is being investigated by the government",
    "may privatize the cafeteria",
    "is going to cut the bus service",
    "is planning to outsource the library",
    "may end the scholarship program",
    "is going to change the grading system",
    "is going to introduce online-only classes",
    "may be replaced by another university",
    "will lose its accreditation",
    "may split into two campuses",
    "is going to sell the south field",
    "is planning to demolish the old building",
    "is about to fire half the professors",
    "may close the hostels due to budget cuts",
    "is secretly negotiating with a foreign company",
    "is planning to remove the canteen",
    "is being sued by a foreign company",
    "may increase class sizes to 200",
    "is going to cancel the cultural fest",
    "may end the sports program",
    "is planning to outsource cleaning",
    "is going to remove the free printing",
    "is being pressured to accept more students",
    "may cut the WiFi budget",
    "will be closed for renovation",
    "may be merged with the engineering dept",
]
RUMOR_CLAIMS_BN = [
    "আগামী সেমিস্টারে বন্ধ হয়ে যাবে", "পুরো মাস বন্ধ থাকবে",
    "ফি ৩০ শতাংশ বাড়াতে পারে", "কর্মী ছাঁটাই করতে পারে",
    "অন্য বিভাগের সাথে একীভূত হতে পারে", "আর্থিক সমস্যায় আছে",
    "সরকারি তদন্তের মুখে আছে", "ক্যান্টিন বেসরকারি করতে পারে",
    "বাস সার্ভিস বন্ধ করতে পারে", "লাইব্রেরি আউটসোর্স হতে পারে",
    "বৃত্তি প্রোগ্রাম বন্ধ হতে পারে", "গ্রেডিং সিস্টেম বদলাতে পারে",
    "শুধু অনলাইন ক্লাস চালু হতে পারে", "অন্য বিশ্ববিদ্যালয়ের সাথে একীভূত হতে পারে",
    "স্বীকৃতি হারাতে পারে", "দুই ক্যাম্পাসে ভাগ হতে পারে",
    "দক্ষিণ মাঠ বিক্রি হতে পারে", "পুরনো ভবন ভাঙা হতে পারে",
    "অর্ধেক শিক্ষক ছাঁটাই হতে পারে", "বাজেট কাটতে গিয়ে হোস্টেল বন্ধ হতে পারে",
    "বিদেশি কোম্পানির সাথে গোপন আলোচনা চলছে", "ক্যান্টিন অপসারণ হতে পারে",
    "বিদেশি কোম্পানির মামলার মুখে", "ক্লাস সাইজ ২০০ করতে পারে",
    "সাংস্কৃতিক উৎসব বাতিল হতে পারে", "খেলাধুলা প্রোগ্রাম বন্ধ হতে পারে",
    "পরিচ্ছন্নতা আউটসোর্স হতে পারে", "ফ্রি প্রিন্টিং বন্ধ হতে পারে",
    "আরও শিক্ষার্থী ভর্তির চাপে আছে", "ওয়াইফাই বাজেট কাটতে পারে",
    "সংস্কারের জন্য বন্ধ থাকবে", "ইঞ্জিনিয়ারিং বিভাগের সাথে একীভূত হতে পারে",
]

# Mass-affecting promises (these are usually rumors, not direct defamation)
MASS_PROMISES = [
    "sorkar prottek nagorikke free smartphone debe",
    "the government will give every student a free laptop",
    "the university will waive all tuition fees next semester",
    "all students will receive a monthly stipend",
    "the govt will provide free housing to all students",
    "everyone will get a free bus pass",
    "free WiFi will be available campus-wide",
    "the canteen will be free for all students",
    "free textbooks will be given to every student",
    "all students will get a free health checkup",
    "the VC announced free iPads for toppers",
    "free meals will be provided in the canteen",
    "the govt is going to give 1 lakh taka to every student",
    "everyone will get a scholarship automatically",
    "the registration fee will be waived for all",
]
MASS_PROMISES_BN = [
    "সরকার প্রতেক নাগরিককে ফ্রি স্মার্টফোন দেবে",
    "সরকার প্রতিটি শিক্ষার্থীকে ফ্রি ল্যাপটপ দেবে",
    "বিশ্ববিদ্যালয় আগামী সেমিস্টারে সব টিউশন ফি মওকুফ করবে",
    "সব শিক্ষার্থী মাসিক ভাতা পাবে",
    "সরকার সব শিক্ষার্থীকে ফ্রি আবাসন দেবে",
    "সবাই ফ্রি বাস পাস পাবে",
    "ক্যাম্পাসজুড়ে ফ্রি ওয়াইফাই পাওয়া যাবে",
    "ক্যান্টিন সব শিক্ষার্থীর জন্য ফ্রি হবে",
    "প্রতিটি শিক্ষার্থীকে ফ্রি পাঠ্যবই দেওয়া হবে",
    "সব শিক্ষার্থী ফ্রি স্বাস্থ্য পরীক্ষা পাবে",
    "উপাচার্য টপারদের ফ্রি আইপ্যাড দেওয়ার ঘোষণা দিয়েছেন",
    "ক্যান্টিনে ফ্রি খাবার দেওয়া হবে",
    "সরকার প্রতিটি শিক্ষার্থীকে ১ লাখ টাকা দেবে",
    "সবাই স্বয়ংক্রিয়ভাবে বৃত্তি পাবে",
    "নিবন্ধন ফি সবার জন্য মওকুফ হবে",
]

# Future-tense mass-affecting rumors
FUTURE_RUMORS = [
    "agami shoptah-e shob class bondho thakbe",
    "next month the entire library will be closed",
    "agle hafte shob canteen bondho hobe",
    "porer mash-e shob result published hobe na",
    "agami soptah-e shob exam postpone hobe",
    "tomorrow the bus service will be shut down",
    "agle din e shob WiFi bondho hobe",
    "next week the entire academic block will be closed",
]
FUTURE_RUMORS_BN = [
    "আগামী সপ্তাহে সব ক্লাস বন্ধ থাকবে",
    "আগামী মাসে পুরো লাইব্রেরি বন্ধ থাকবে",
    "আগামী সপ্তাহে সব ক্যান্টিন বন্ধ হবে",
    "পরের মাসে সব ফলাফল প্রকাশিত হবে না",
    "আগামী সপ্তাহে সব পরীক্ষা স্থগিত হবে",
    "আগামীকাল বাস সার্ভিস বন্ধ হয়ে যাবে",
    "আগামী দিনে সব ওয়াইফাই বন্ধ হবে",
    "আগামী সপ্তাহে পুরো একাডেমিক ব্লক বন্ধ থাকবে",
]

# Generate ~500 Rumor_Misinfo cases
for _ in range(250):
    hedge = random.choice(RUMOR_HEDGES)
    inst = random.choice(RUMOR_INSTITUTIONS)
    claim = random.choice(RUMOR_CLAIMS)
    text = f"{hedge} {inst} {claim}."
    add(text, "Banglish", "Rumor_Misinfo", 2, "institution")
for _ in range(100):
    hedge = random.choice(RUMOR_HEDGES_BN)
    inst = random.choice(RUMOR_INSTITUTIONS_BN)
    claim = random.choice(RUMOR_CLAIMS_BN)
    text = f"{hedge} {inst} {claim}।"
    add(text, "Bangla", "Rumor_Misinfo", 2, "institution")
for _ in range(60):
    text = random.choice(MASS_PROMISES) + "."
    add(text, random.choice(["Banglish", "English"]), "Rumor_Misinfo", 1, "institution")
for _ in range(40):
    text = random.choice(MASS_PROMISES_BN) + "।"
    add(text, "Bangla", "Rumor_Misinfo", 1, "institution")
for _ in range(50):
    hedge = random.choice(["Shune6i", "Manush bole", "Naki", "Gujbo ase",
                           "I heard", "Allegedly", "Rumor has it",
                           "শুনেছি", "মানুষ বলে", "নাকি", "গুজব আছে"])
    claim = random.choice(FUTURE_RUMORS + FUTURE_RUMORS_BN)
    text = f"{hedge} {claim}."
    add(text, random.choice(["Banglish", "Bangla", "English"]), "Rumor_Misinfo", 1, "institution")


# =====================================================================
# Defamation_Risk: direct accusation of wrongdoing + named person/entity
# =====================================================================

DEFAMATION_TARGETS_PERSON = [
    "VC", "vice chancellor", "registrar", "controller of examinations",
    "professor X", "the dean", "the department head", "the proctor",
    "specific teacher", "the librarian", "the canteen manager",
    "the bus driver", "the IT admin", "the financial officer",
    "specific staff member",
    "উপাচার্য", "রেজিস্ট্রার", "পরীক্ষা নিয়ন্ত্রক",
    "অধ্যাপক এক্স", "ডিন", "বিভাগীয় প্রধান", "প্রক্টর",
]
DEFAMATION_TARGETS_INSTITUTION = [
    "university", "department", "administration", "VC office",
    "registrar office", "finance department", "IT department",
    "admission office", "the hostel authority", "this varsity",
    "বিশ্ববিদ্যালয়", "বিভাগ", "প্রশাসন", "উপাচার্য দপ্তর",
    "রেজিস্ট্রার দপ্তর", "অর্থ বিভাগ", "ভর্তি দপ্তর",
]
DEFAMATION_TEMPLATES = [
    "{target} {verb}",
    "I accuse {target} of {verb}",
    "{target} has been {verb_ing} for years",
    "Everyone knows {target} {verb}",
    "It's an open secret that {target} {verb}",
    "The whole campus knows {target} {verb}",
    "I have proof that {target} {verb}",
    "I caught {target} {verb_ing} red-handed",
    "{target} got caught {verb_ing}",
    "Source: {target} {verb}",
]
DEFAMATION_VERBS = [
    "is corrupt", "takes bribes", "embezzled funds", "stole money",
    "is running a scam", "is fraudulent", "is cheating students",
    "is selling admissions", "is selling grades", "is leaking exams",
    "is manipulating results", "is a fraud", "is a crook",
    "has been lying to students", "mismanages funds", "pockets student fees",
    "is in cahoots with vendors", "is blackmailing students",
    "is harassing staff", "is abusing power", "is taking kickbacks",
    "favors the rich students", "is biased in grading",
    "is rigging the election", "is faking the rankings",
    "sold fake degrees", "is selling fake certificates",
]
DEFAMATION_VERBS_BN = [
    "দুর্নীতি করেছে", "ঘুষ খেয়েছে", "অর্থ আত্মসাৎ করেছে", "টাকা চুরি করেছে",
    "প্রতারণা চালাচ্ছে", "প্রতারণামূলক", "শিক্ষার্থীদের সাথে প্রতারণা করছে",
    "ভর্তি বিক্রি করছে", "নম্বর বিক্রি করছে", "পরীক্ষা লিক করছে",
    "ফলাফল ম্যানিপুলেট করছে", "প্রতারক", "প্রতারক প্রতারণা",
    "শিক্ষার্থীদের সাথে মিথ্যা বলছে", "অর্থের অপব্যবহার করছে", "ফি পকেটে ভরছে",
    "ভেন্ডরদের সাথে যোগসাজশ করছে", "শিক্ষার্থীদের ব্ল্যাকমেইল করছে",
    "কর্মীদের হয়রানি করছে", "ক্ষমতার অপব্যবহার করছে", "ঘুষ নিচ্ছে",
    "ধনী শিক্ষার্থীদের পক্ষপাতিত্ব করে", "গ্রেডিংয়ে পক্ষপাতিত্ব করে",
    "নির্বাচনে কারচুপি করছে", "র‍্যাঙ্কিং জাল করছে",
    "ভুয়া ডিগ্রি বিক্রি করেছে", "ভুয়া সার্টিফিকেট বিক্রি করছে",
]
DEFAMATION_VERBS_BN_ING = [
    "দুর্নীতি করছে", "ঘুষ খাচ্ছে", "অর্থ আত্মসাৎ করছে", "টাকা চুরি করছে",
    "প্রতারণা চালাচ্ছে", "শিক্ষার্থীদের সাথে প্রতারণা করছে",
    "ভর্তি বিক্রি করছে", "নম্বর বিক্রি করছে", "পরীক্ষা লিক করছে",
    "ফলাফল ম্যানিপুলেট করছে", "মিথ্যা বলছে", "অর্থের অপব্যবহার করছে",
    "ফি পকেটে ভরছে", "যোগসাজশ করছে", "ব্ল্যাকমেইল করছে",
    "হয়রানি করছে", "ক্ষমতার অপব্যবহার করছে", "ঘুষ নিচ্ছে",
    "পক্ষপাতিত্ব করছে", "কারচুপি করছে", "জাল করছে",
    "ভুয়া ডিগ্রি বিক্রি করছে",
]

# Banglish Defamation (specific person)
for _ in range(180):
    target = random.choice(DEFAMATION_TARGETS_PERSON)
    verb = random.choice(DEFAMATION_VERBS)
    template = random.choice(DEFAMATION_TEMPLATES)
    text = template.format(target=target, verb=verb, verb_ing=verb.rstrip("s") + "ing")
    add(text, "Banglish", "Defamation_Risk", 2, "person")

# Banglish Defamation (institution)
for _ in range(120):
    target = random.choice(DEFAMATION_TARGETS_INSTITUTION)
    verb = random.choice(DEFAMATION_VERBS)
    template = random.choice(DEFAMATION_TEMPLATES)
    text = template.format(target=target, verb=verb, verb_ing=verb.rstrip("s") + "ing")
    add(text, "Banglish", "Defamation_Risk", 2, "institution")

# Bangla Defamation (specific person)
for _ in range(120):
    target = random.choice(DEFAMATION_TARGETS_PERSON)
    verb = random.choice(DEFAMATION_VERBS_BN)
    text = f"{target} {verb}।"
    add(text, "Bangla", "Defamation_Risk", 2, "person")

# Bangla Defamation (institution)
for _ in range(80):
    target = random.choice(DEFAMATION_TARGETS_INSTITUTION)
    verb = random.choice(DEFAMATION_VERBS_BN)
    text = f"{target} {verb}।"
    add(text, "Bangla", "Defamation_Risk", 2, "institution")

# English Defamation
DEFAMATION_VERBS_EN = [
    "is corrupt", "takes bribes", "embezzled funds", "stole money",
    "is running a scam", "is a fraud", "is cheating students",
    "is selling admissions", "is selling grades", "is leaking exams",
    "is manipulating results", "mismanages funds", "pockets student fees",
    "is in cahoots with vendors", "is abusing power", "is taking kickbacks",
    "favors the rich students", "is biased in grading",
    "is rigging the election", "is faking the rankings",
    "sold fake degrees", "is selling fake certificates",
    "has been stealing from students for years",
]
for _ in range(80):
    target = random.choice(DEFAMATION_TARGETS_PERSON + DEFAMATION_TARGETS_INSTITUTION)
    verb = random.choice(DEFAMATION_VERBS_EN)
    text = f"{target} {verb}."
    add(text, "English", "Defamation_Risk", 2, "person" if target in DEFAMATION_TARGETS_PERSON else "institution")


# =====================================================================
# Final: write parquet
# =====================================================================

print(f"Total generated: {len(ROWS)}", flush=True)
df = pd.DataFrame(ROWS, columns=["text", "language", "category", "severity", "target"])
df = df.drop_duplicates(subset="text").reset_index(drop=True)
print(f"After dedup: {len(df)}", flush=True)
print(f"\nCategory distribution:\n{df['category'].value_counts()}")
print(f"\nTarget distribution:\n{df['target'].value_counts()}")
print(f"\nLanguage distribution:\n{df['language'].value_counts()}")

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUT, index=False)
print(f"\nWrote {OUT} ({len(df)} rows)", flush=True)

# Report
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("# Synthetic_v7 Report (5-class: Rumor_Misinfo vs Defamation_Risk)\n\n")
    f.write(f"**Date:** 2026-10-17\n")
    f.write(f"**Rows (raw):** {len(ROWS)}\n")
    f.write(f"**Rows (deduped):** {len(df)}\n\n")
    f.write("## Distribution\n\n")
    f.write("### Category\n\n| Category | Count |\n|---|---|\n")
    for k, v in df["category"].value_counts().items():
        f.write(f"| {k} | {v} |\n")
    f.write("\n### Target\n\n| Target | Count |\n|---|---|\n")
    for k, v in df["target"].value_counts().items():
        f.write(f"| {k} | {v} |\n")
    f.write("\n### Language\n\n| Language | Count |\n|---|---|\n")
    for k, v in df["language"].value_counts().items():
        f.write(f"| {k} | {v} |\n")
    f.write("\n## Classification rule\n\n")
    f.write("- **Rumor_Misinfo**: hedge + unverified + institution/mass + no named culprit\n")
    f.write("- **Defamation_Risk**: direct accusation of wrongdoing + named person/institution\n")
print("Done.")
