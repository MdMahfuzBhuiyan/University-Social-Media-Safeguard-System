"""Lexicons for the constructive-vs-destructive criticism module.

The full PRD (`docs/annotation_guideline.md`) defines 11 categories. This
module layers two extra signals on top of the v12 classifier output:

    1. Target entity: WHO is the post about?  (person / institution /
       service / none / multiple)
    2. Tone / direction:  HOW is the post framed?  (constructive /
       destructive / neutral / sarcastic)

The classifier already says WHAT (slang / hate / rumor / ...). This
module says WHO and HOW, which is the actual research question of the
thesis (constructive vs destructive criticism).

Lexicons are deliberately small and high-precision.  Each hit returns a
single token; downstream rules combine them.  Avoid adding every
synonym -- false positives on target-entity detection cascade into
wrong actions.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# ---------------------------------------------------------------------------
# Person titles (Bangla + English + Banglish). Matched as standalone tokens.
# ---------------------------------------------------------------------------
PERSON_TITLES: set[str] = {
    # English
    "sir", "madam", "ma'am", "mam", "teacher", "professor", "proff",
    "pro", "lecturer", "instructor", "vc", "proctor", "provost", "dean",
    "head", "chairman", "chairperson", "registrar", "principal",
    "admin", "adminstration",  # common misspelling in the dataset
    # 2nd-person pronouns (you/your/tomar) imply person target when
    # paired with constructive or destructive cues.
    "tomar", "tor", "tui", "toke", "apni", "apnar", "apnake",
    "your", "you", "ur", "tum", "tumhara", "aap", "aapka",
    # Banglish romanized
    "sir", "sir-er", "ma'am", "madam", "vai", "vaiya", "apu", "bhai",
    "bhaiya", "bondhu", "boss", "sir", "mam", "teacher", "professor",
    # Bangla
    "স্যার", "ম্যাডাম", "ম্যাম", "শিক্ষক", "অধ্যাপক", "লেকচারার",
    "উপাচার্য", "উপ-উপাচার্য", "ভিসি", "প্রক্টর", "ডিন", "রেজিস্ট্রার",
    "প্রিন্সিপাল", "ভাই", "ভাইয়া", "আপু", "বোন", "ভাই", "বন্ধু",
    "তোমার", "তোর", "তুই", "তুমি", "আপনি", "আপনার", "তোমাকে", "আপনাকে",
}

# Honorifics that almost always signal a person is the target
PERSON_HONORIFICS_BN: set[str] = {
    "স্যার", "ম্যাডাম", "ম্যাম", "সাহেব", "বড়ভাই", "আপা", "আপু", "দিদি",
}

# Person-name proxy: when a [PERSON] placeholder or @user mention appears
PERSON_PLACEHOLDER_RE = re.compile(r"\[PERSON\]|\[USER\]|@\w+")
# Single capital letter used as a name placeholder ("Teacher X", "Sir Y")
SINGLE_LETTER_NAME_RE = re.compile(r"\b[A-Z]\b")

# ---------------------------------------------------------------------------
# Institution entities (the university and its sub-units)
# ---------------------------------------------------------------------------
INSTITUTION_TERMS: set[str] = {
    # English
    "university", "uni", "varsity", "versity", "campus", "department",
    "dept", "faculty", "administration", "management", "authority",
    "authorities", "board", "committee", " syndicate", "academic council",
    "vc office", "proctor office", "registrar office",
    "system", "process", "policy", "policies",
    "organization", "organisation", "org", "company", "firm",
    # Banglish
    "university", "versity", "varsity", "campus", "uni", "university er",
    "varser adayapok", "vai", "adhidoptor", "adhidopoker", "kormoshtala",
    "administration", "managment", "porichalok", "poricalok", "proctor",
    "dept", "department", "system", "process", "policy", "policies",
    "shikkok", "shikkhok", "teachers", "teacher", "faculty", "staff",
    "sob shikkhok", "sobai shikkhok", "ora sob", "ora shob", "eder sob", "eder kichu",
    "ora", "shob teacher", "sobai teacher", "all teachers", "all students",
    "students", "students ra", "chhatro", "chhatra", "chhatrer", "shikkharthi",
    "organization", "organisation", "org", "company", "kompany", "company-r",
    # Bangla
    "বিশ্ববিদ্যালয়", "ভার্সিটি", "ভার্সিটির", "ক্যাম্পাস", "ক্যাম্পাসের",
    "উপাচার্য", "ভিসি", "উপাচার্যের", "ভিসির",
    "বিভাগ", "বিভাগের", "অনুষদ", "অনুষদের", "প্রশাসন", "প্রশাসনের",
    "প্রক্টর", "প্রক্টরের",
    "একাডেমিক কাউন্সিল", "হল", "হলের", "ক্যান্টিন", "ক্যান্টিনের",
    "সিস্টেম", "ব্যবস্থা", "নীতি", "নীতিমালা",
    "প্রতিষ্ঠান", "প্রতিষ্ঠানের", "সংস্থা", "সংস্থার",
}

INSTITUTION_ACRONYMS: set[str] = {
    "DU", "JU", "RU", "BUET", "AUST", "CUET", "KUET", "RUET",
    "SUST", "BRACU", "NSU", "IUT", "MIST", "IUB", "EWU",
    "ঢাবি", "ঢাকা বিশ্ববিদ্যালয়", "চবি", "রাবি", "জবি", "বুয়েট",
}

# ---------------------------------------------------------------------------
# Service / facility terms (things the university provides that can be
# criticised constructively)
# ---------------------------------------------------------------------------
SERVICE_TERMS: set[str] = {
    # English
    "food", "cafeteria", "canteen", "mess", "library", "wifi", "wi-fi",
    "internet", "bus", "transport", "classroom", "lab", "laboratory",
    "washroom", "toilet", "hostel", "hall", "dining", "water",
    "electricity", "power", "schedule", "timetable", "routine",
    "admission", "registration", "result", "grading", "marks",
    "syllabus", "curriculum", "course", "exam", "examination",
    "midterm", "final", "ct", "class test", "assignment",
    "fee", "tuition", "stipend", "scholarship",
    # Banglish
    "habar", "khabar", "daam", "dam", "ruti", "rice", "bhat", "vat",
    "library", "lib", "bus", "gari", "wifi", "net", "internet",
    "room", "class", "classroom", "exam", "pariksha", "ct", "test",
    "assignment", "homework", "hw", "viva", "lab", "mark", "marks",
    "result", "grade", "grading",
    # Bangla
    "খাবার", "খাবারের", "ক্যাফেটেরিয়া", "ক্যান্টিন", "হোটেল", "মেস",
    "লাইব্রেরি", "বাস", "ট্রান্সপোর্ট", "ক্লাসরুম", "ল্যাব", "ওয়াশরুম",
    "হোস্টেল", "হল", "ডাইনিং", "পানি", "বিদ্যুৎ", "রুটিন", "সিডিউল",
    "ভর্তি", "রেজিস্ট্রেশন", "ফলাফল", "নম্বর", "মার্ক", "সিলেবাস",
    "পাঠ্যক্রম", "কোর্স", "পরীক্ষা", "মিডটার্ম", "ফাইনাল", "সিটি",
    "ক্লাস টেস্ট", "অ্যাসাইনমেন্ট", "ফি", "টিউশন", "বেতন", "উপবৃত্তি",
    "বৃত্তি",
}

# ---------------------------------------------------------------------------
# Constructive-criticism cues (PRD: specific, evidence-based, civil)
# ---------------------------------------------------------------------------
CONSTRUCTIVE_CUES: set[str] = {
    # English
    "should", "could", "suggest", "suggestion", "request", "please",
    "hope", "improve", "improvement", "better", "consider", "need to",
    "needs to", "must be", "ought to", "would be better", "recommend",
    "recommendation", "propose", "demand", "appeal",
    # Banglish
    "lagbe", "dorkar", "dorkari", "chai", "chaichhi", "cahina", "cahini",
    "ucchit", "uchit", "kora uchit", "kora dorkar", "valo hoy",
    "improvement", "better kora", "request", "dabi", "dawa", "bolun",
    "bolo", "bolte chai", "propose", "nishedh", "nirdesh",
    # Bangla
    "উচিত", "দরকার", "দরকারি", "চাই", "চাইছি", "করা উচিত", "করা দরকার",
    "ভালো হতো", "উন্নতি", "উন্নত", "উন্নয়ন", "পরামর্শ", "প্রস্তাব",
    "আবেদন", "অনুরোধ", "প্রস্তাবনা", "আশা", "আশা করি", "হওয়া উচিত",
    "হওয়া দরকার", "উন্নতি করা উচিত", "আরও ভালো", "আরো ভালো",
    # more Banglish request verbs
    "dorkariyo", "dorkariye", "chaichi", "chaite", "lagbei", "lagbe",
    "kora ucit", "kora dorkar", "bolte chai", "dabi kortesi", "dabi kori",
    "kotha bolte chai", "request kori", "appeal kori",
    # improvement-suggestion patterns
    "you should", "you could", "you must", "you ought",
    "we should", "we could", "we must",
    "tumi should", "tumi korte paro", "tomar kora uchit",
    "apni korle bhalo hoy", "apni korte parle",
    "tui korte paris", "tui kora ucit",
    "aro valo", "aro valo kora", "improve kora", "improve korle",
    "better kora", "better korle", "আরো ভালো", "আরও ভালো", "উন্নতি করা",
    # common Banglish/Bangla constructive phrasings
    "bhalo hoy", "bhalo hobe", "valo hoy", "valo hobe", "val hoy",
    "add korle", "add kora", "add korun", "barano", "বাড়ানো", "করা",
    "change kora", "change korle", "পরিবর্তন", "পরিবর্তন করা",
    "fix kora", "m修繕", "মেরামত", "মেরামত করা",
    "aro valo hobe", "aro valo kora",
    "rakhle", "rakhte", "thakle", "hole",
    "বাড়ালে", "করলে", "হলে", "ভালো হবে", "ভালো হতো", "ভাল হবে",
}

# Polite politeness markers
POLITENESS_BN = {
    "ধন্যবাদ", "কৃতজ্ঞ", "শুভেচ্ছা", "আশা করি", "অনুগ্রহ", "দয়া করে",
    "অনুরোধ", "অনুরোধ করছি",
}
POLITESS_EN = {
    "please", "thanks", "thank you", "kindly", "grateful", "regards",
    "appreciate", "appreciated",
}

# Evidence / hedging markers (PRD §4.6) -- these signal measured critique
EVIDENCE_MARKERS: set[str] = {
    # English
    "i think", "i feel", "i believe", "in my opinion", "imo", "from my",
    "based on", "according to", "recently", "last week", "this semester",
    "this week", "for example", "e.g.", "for instance",
    # Banglish
    "ami mone kori", "ami chai", "ami bujhi", "mone hoy", "dekhechi",
    "shunechi", "porchi", "last week", "ekhane", "ekhon",
    # Bangla
    "আমি মনে করি", "আমি বিশ্বাস করি", "আমার মতে", "আমার মনে হয়",
    "দেখেছি", "শুনেছি", "গত সপ্তাহে", "এই সপ্তাহে", "এই সেমিস্টারে",
    "যেমন", "উদাহরণস্বরূপ", "উদাহরণ", "এই মুহূর্তে", "সম্প্রতি",
}

# ---------------------------------------------------------------------------
# Destructive-criticism cues (PRD: generalising insults, accusations
# without evidence, personal attacks)
# ---------------------------------------------------------------------------
DESTRUCTIVE_INSULTS_BN: set[str] = {
    # Bangla
    "বোকা", "বোকাচোদা", "হারামি", "হারামজাদা", "চোর", "চোরের বাচ্চা",
    "ছাগল", "কুত্তা", "কুকুর", "শূয়র", "গাধা", "আহাম্মক", "ধুরন্ধর",
    "নষ্ট", "বেয়াদব", "বেইমান", "ঠগ", "ঠগবাজ", "ধোখল", "ফেরেবাদ",
    "ফালতু", "বাজে", "নোংরা", "ঘৃণ্য", "নিচ", "নীচ", "পচা",
    "অভদ্র", "গবাদা", "জানোয়ার", "পশু", "হতভাগা", "নির্লজ্জ",
    "বেজন্মা", "কসাই", "খুনি", "পাগল", "ছাগল", "শয়তান", "শুয়োর",
    "খারাপ", "নষ্ট", "বদমাশ", "বদমাইশ", "মূর্খ", "মুর্খ",
    "কাজের না", "কোনো কাজের না", "একেবারে কোনো কাজের না", "কোনো কাজে না আসে",
    "কাজের নও", "কোনো কাজের নও", "একেবারেই কোনো কাজের নও", "কোনো কাজের নয়",
    "কোনো কাজে লাগে না", "কোনো কাজে আসে না", "কোনো উপকারে লাগে না",
    "অকেজো", "অচল", "অপদার্থ", "অযোগ্য", "অপদ", "অকর্মা", "অকর্মণ্য",
    # Intelligence / capability insults (added after stress test)
    "বুদ্ধি নেই", "বোঝার মতো বুদ্ধি নেই", "বোঝার ক্ষমতা নেই",
    "মাথা নেই", "মাথা নেই তোমার", "বুদ্ধিহীন", "বেকার",
    "বোঝে না", "বোঝে না কিছু", "আক্কেল নেই", "আকেল নেই",
    "বুদ্ধি কম", "বুদ্ধি শূন্য", "পেটে বুদ্ধি নেই", "মগজ নেই",
}

DESTRUCTIVE_INSULTS_BANGLISH: set[str] = {
    "boka", "bokacoda", "bokachoda", "gadha", "khagol",
    "harami", "haramjada", "haramkhor", "chor", "chorer baccha",
    "chagol", "kutta", "kukur", "suyor", "ahammok",
    "dhurondhor", "nost", "beyadob", "beiman", "thog", "thogbaj",
    "dhokhol", "ferebaj", "faltu", "baje", "nongra", "ghinno", "nich",
    "pacha", "tor baap", "tor maa", "tor baba", "maa ke", "baba ke",
    "magir", "magir pola", "mod", "khanki", "khankir pola",
    "gandu", "randi", "randa", "bessha", "beshya", "patita",
    "obhadra", "obhodra", "gadha", "goru", "pagol", "kukur", "sala",
    "shala", "salar baccha", "bessha", "hagu", "bainchod", "madarchod",
    "laura", "loda", "tatti", "hagne", "mara kha",
    "জানোয়ার", "পশু", "বেজন্মা", "মূর্খ",
    # Intelligence / capability insults (added after stress test)
    # Pattern A: "[insult] nei" — direct "you have no X"
    "buddhi nei", "buddhi nai", "buddhi-ro nei",
    "matha nei", "matha nai", "matha-ro nei",
    "bujhte paro na", "bujhte parbe na", "bujhte parish na",
    "bujhte parbi na", "bujhte paros na",
    "bojhar moto nei", "bojhar moto nai",
    "bujhe na", "bujhe naa", "bujhish na",
    # Pattern B: "[insult]-o [pronoun] nei" — "X too, you don't have"
    # (hyphenated form, e.g. "buddhi-o tomar nei", "matha-o tomar nei")
    "buddhi-o tomar", "buddhi-o tui", "buddhi-o tor",
    "matha-o tomar", "matha-o tui", "matha-o tor",
    "agyeer-o tomar", "agyeer-o tui", "agyeer-o tor",
    "budhuh-o tomar", "budhuh-o tui", "budhuh-o tor",
    # Single-word standalone insults
    "agyeer", "agyeer lok", "agyeer manus", "agyeer chele", "agyeer meye",
    "budhiman", "budhuh",
    "matha kharap", "matha thik nei", "matha-o kharap",
    "buddhi kharap",
    "matha-e ki ache", "matha-e kichu nei", "matha bhorti chhara",
    "ektu buddhi lagbe", "ektu matha lagbe", "matha chara",
    "matha chhara", "matha chara kichu korte parbe na",
    "buddhi chara", "buddhi chhara",
    "tomar buddhi nei", "tomar buddhi nai", "tor buddhi nei",
    "tomar matha nei", "tomar matha nai", "tor matha nei",
    "tui agyeer", "tui buddhu", "tui to boka", "tor to boka",
    "buddhi ghao", "buddhi ghora", "buddhi ghaoa",
    # Pattern C: capability / fitness negation (added after demo)
    # "you are not fit to do anything", "you can't do any work"
    "joggo na", "joggo-i na", "joggo nei", "joggo nai",
    "kajer kichu korte parbe na", "kajer kichu korar-i joggo na",
    "kajer na", "kajer-i na", "kaje lagbe na", "kaje lagbe-i na",
    "kaje lag6e na", "kaje kaaje lagbe na",
    "kono kaje-i lagbe na", "kono kaje kaaje lagbe na",
    "kono kaje kaaje nei", "kono kaje kaaje nai",
    "kaje-i na", "kaje kaaje na", "kaaje na",
    "kaje kaaje lag6e na", "kaje kaaje lag6ena",
    "kajer moto na", "kajer moto nei", "kajer moto nai",
    "যোগ্য না", "যোগ্য নেই", "কাজের না", "কাজে লাগে না",
    "কাজের কিছু করতে পারবে না", "কোনো কাজে লাগবে না",
    "কোনো কাজে কাজে নেই", "কোনো কাজে লাগে না",
    "কাজে লাগবে না", "কোনো কাজে লাগবে না", "কাজে না",
    # Pattern D: "oggo" / "baler" / "rasty" / "shomman kore na"  -- general
    # capability / value-negation predicates (added after demo round 3)
    "oggo", "noggo", "oggo manus", "oggo chele", "oggo meye", "oggo lok",
    "baler", "baler student", "baler chele", "baler meye", "baler lok",
    "rasty falano", "rasty falano chit", "rasty falano manus",
    "rasty falano chele", "rasty falano meye",
    "shomman kore na", "shomman hoy na", "kono manush shomman kore na",
    "keu shomman kore na", "keu-i shomman kore na", "keu tomar kotha shune na",
    "তোমাকে কেউ সম্মান করে না", "তুই এত অজ্ঞ", "তুমি এত বাল",
    "রাস্তায় ফেলানো ছিট", "রাস্তায় ফেলানো",
}

DESTRUCTIVE_INSULTS_EN: set[str] = {
    "idiot", "stupid", "moron", "fool", "dumb", "scumbag", "trash",
    "garbage", "worthless", "useless", "loser", "pathetic", "disgusting",
    "disgust", "horrible", "terrible", "shitty", "shit", "asshole",
    "bitch", "bastard", "motherfucker", "fucker", "cunt", "slut",
    "whore", "trash", "scum", "vermin", "parasite",
}

# Generalising / over-broad verdict words (no specific complaint)
OVERBROAD_VERDICTS: set[str] = {
    # English
    "all of them", "every one", "everyone is", "they all", "the whole",
    "all are", "no one", "nobody", "scam", "fraud", "thieves",
    "incompetent", "useless", "worst", "pathetic", "garbage",
    "garbage university", "garbage dept", "useless department",
    "fraud university", "scam university",
    # Banglish
    "sob", "shob", "sobbai", "shobai", "ora sob", "ora shob", "eder sob",
    "eder kichu", "eder kono", "thieves", "chor", "dhorshonkar",
    "faltu", "faltu university", "baj", "vaiya", "khoti", "chor",
    "baj uni", "vaiya", "baj dept", "faltu dept", "baj professor",
    "baj teacher", "baj admin", "baj system", "system kharap",
    # Bangla
    "সব", "সবাই", "সবাইকে", "সবাই এক", "তারা সব", "ওরা সব", "কেউ না",
    "কেউই না", "ফ্রড", "চোর", "অকার্যকর", "অযোগ্য", "বেকার", "ফালতু",
    "আবর্জনা", "আবর্জনা বিশ্ববিদ্যালয়", "আবর্জনা বিভাগ", "নষ্ট",
    "নষ্ট প্রশাসন", "ফ্রড বিশ্ববিদ্যালয়", "ঘৃণ্য বিশ্ববিদ্যালয়",
}

# Second-person pronouns used as a personal-attack cue.  When a
# destructive cue ("gadha", "obhadra", etc.) is paired with "tui"
# (informal "you") or "toke" ("to you"), the target is a person.
SECOND_PERSON_ATTACK_CUES: set[str] = {
    "tui", "toke", "tor", "tomar", "tui ki", "tui ekta", "toke diye",
    "তুই", "তোকে", "তোর", "তোমার", "তুমি", "তোমাকে", "আপনি", "আপনার",
    "u", "you", "your", "ur", "usko", "usne", "ussi", "ussi ka", "uss ko",
    "tum", "tumhe", "tumhara", "aap", "aapko",  # Hindi-Urdu 2nd person
    # Formal Banglish (added after demo)
    "tumi", "tumio", "tumi-o", "tumi ki", "tumi ekta", "tumi ekjon",
    "tumi ke", "tomake", "tomra", "tomader", "apni", "apnake", "apnar",
    "আপনাকে", "আপনারা", "তোমাদের", "তোমরা",
}

# Personal-attack imperative / resignation demand
PERSONAL_ATTACK_IMPERATIVES: set[str] = {
    "resign", "should resign", "must resign", "go to hell", "get lost",
    "get out", "fuck off", "drop out", "should die", "must die",
    "poddartyag", "poddartyag", "poddartag koro", "poddarttyag",
    "durno", "durno koro", "horko", "durno dao", "durno dao sir",
    "maro", "maro tomar", "giye mor", "moron", "iish hoye jao",
    "অপসারণ", "পদত্যাগ", "পদত্যাগ কর", "পদত্যাগ করুন", "মর", "মরে যাও",
    "গায়েব হও", "হারামজাদা", "শালা", "শালি", "মাগির", "মাগির পোলা",
}

# Accusation-without-evidence markers
UNFOUNDED_ACCUSATIONS: set[str] = {
    "scam", "fraud", "thieves", "thief", "secretly", "leaks",
    "leak", "leaking", "leaked", "cheat", "cheats", "cheated", "cheaters",
    "cheating", "steal", "steals", "stole", "stolen", "loot", "looted",
    "rob", "robs", "robbery", "embezzle", "embezzled", "extort",
    "going bankrupt", "bankrupt", "ব্যাংক্রাপ্ট", "দেউলিয়া",
    "corrupt", "corruption", "bribe", "bribes", "sell", "selling", "sold",
    "মাফিয়া", "চোর", "চুরি", "ফ্রড", "চিট", "প্রতারণা",
    "ঘুষ", "ঘুষখোর", "লিক", "লিক করে", "সিক্রেটলি", "গোপনে", "গোপন",
    "দুর্নীতি", "chor", "thief", "fraud", "scammer", "cheat",
    "leak kore", "leak kortese", "sell kortese", "kinche", "kinche na",
    "bribe", "bribe nise", "loot", "loot kortese", "leak korche",
    "leak koren", "leak kortices", "leak korechen", "leak kortese",
    "taka chori", "taka choray", "taka tule", "taka ney",
    "taka churi", "taka churi kore", "taka churi koreche",
    "taka chorbe", "taka chor", "taka chor6e", "taka tule6e",
    "dulada", "dulado", "duladoi", "chor", "chor kore",
    "money stolen", "funds misused", "misuse of funds",
    "taka loot", "taka loot kore", "taka loot koreche",
    "embezzle", "embezzled", "embezzlement",
    # Bangla script
    "অভিযোগ আছে", "অভিযোগ", "চুরি করেছে", "টাকা চুরি",
    "টাকা চুরি করেছে", "লুট করেছে", "হাতিয়ে নিয়েছে",
}

# Rumor markers
RUMOR_MARKERS: set[str] = {
    "i heard", "rumor", "rumour", "shunechi", "shune6i", "shunlam",
    "shune6i", "they say", "they said", "naki", "naki bolche",
    "maybe", "allegedly", "apparently", "supposedly", "manush bole",
    "manush bolche", "keu bole", "someone said", "কেউ বলছে", "শুনেছি",
    "শুনলাম", "নাকি", "নাকি বলছে", "সম্ভবত", "সম্ভবত", "জানি না",
    "জানিনা", "ami jani na", "janina",
    "unverified", "unconfirmed", "সোশ্যাল মিডিয়া পোস্ট অনুযায়ী",
    "according to a social media post", "social media post according to",
    "gossip", "gossiped", "hearsay", "rumour has it",
    "unverified source", "anonymous source", "insider claim",
    "পোস্ট অনুযায়ী", "খবর অনুযায়ী", "সূত্র মতে", "নাম প্রকাশে অনিচ্ছুক",
    # Allegation / claim hedges (added after demo)
    "obhijog ache", "obhijog", "alochona", "alochona ache",
    "কথা আছে", "কথা শোনা যাচ্ছে", "অভিযোগ", "অভিযোগ আছে",
    "allegation", "allegations", "alleges", "claimed", "claims",
    "doubt", "doubts", "suspicious", "suspicion", "suspect",
    "kotha ache", "kotha shona jachhe", "shova jachhe",
    # Mass-affecting claim phrasings (added after demo round 3)
    "dabi kora hoyeche", "dabi kora hoise", "dabi kora holo",
    "dabi kore", "dabi", "dawa kora hoyeche", "dawa kore",
    "message-e dabi", "post-e dabi", "post-e bola ache",
    "message-e bola ache", "post-e likha ache",
    "the post claims", "the message claims", "according to the post",
    "post onujayi", "post anujayi", "post onnusare",
    "দাবি করা হয়েছে", "দাবি করা হয়", "দাবি করেছে", "দাবি",
    "পোস্টে দাবি", "পোস্টে বলা আছে", "মেসেজে দাবি",
    "পোস্ট অনুযায়ী", "পোস্ট অনুসারে", "মেসেজ অনুসারে",
}

NEGATIVE_POLARITY: set[str] = {
    # English
    "poor", "bad", "worst", "terrible", "horrible", "awful", "useless",
    "pathetic", "garbage", "shitty", "low", "low quality", "low-quality",
    "expensive", "overpriced", "slow", "broken", "dirty", "unclean",
    "noisy", "boring", "unfair", "unjust", "not good", "no good",
    "weak", "inconvenient", "outdated", "old", "out of order",
    "not great", "not excellent", "not working", "doesn't work",
    "doe not work", "hoy na", "hoyni",
    # "nai" / "nei" removed -- too broad (false positives for "no other way",
    # "kono upay nai", etc. which are descriptive, not complaints).
    "vul", "vul hoy", "vul hoise", "vul kore", "vuler jonno", "vuler karone",
    "daittohinta", "daittoh", "bhrashto", "bhrashtachar", "khoti", "bhalobasha nei",
    # Banglish
    "kharap", "baje", "faltu", "nost", "baj", "khoti", "kom", "taka beshi",
    "dam beshi", "durbol", "moja nai", "moja nei", "ki kharap", "onek kharap",
    "darun baje", "shokal", "sobai kharap", "kharap chilo", "osundor",
    "shokto", "kathin", "kothin", "osukh", "onek kharap", "ekdom kharap",
    # Bangla
    "খারাপ", "বাজে", "ফালতু", "নষ্ট", "ভয়ানক", "খুব খারাপ", "অযোগ্য",
    "ধীর", "ভাঙা", "নোংরা", "অপরিষ্কার", "ব্যয়বহুল", "অন্যায়",
    "অবিচার", "বিরক্তিকর", "অসহ্য", "দুর্বল", "অসুবিধাজনক",
    "ভালো না", "ভালো ছিল না", "ভাল না", "খারাপ ছিল", "খারাপ হচ্ছে",
}

# Generic positive / good polarity (used to *suppress* the constructive
# label when a post is actually praising something).
POSITIVE_POLARITY: set[str] = {
    "good", "great", "excellent", "amazing", "wonderful", "best",
    "love", "loved", "perfect", "beautiful", "valo", "bhalo",
    "darun", "চমৎকার", "সুন্দর", "ভালো", "ভাল",
}

# Sarcasm markers (the brief explicitly mentions "context matters more
# than keywords" -- these are the cheap-but-effective cues)
SARCASM_MARKERS: set[str] = {
    "obviously", "of course", "yeah right", "sure", "wow", "amazing",
    "great job", "good job", "well done", "brilliant", "fantastic",
    "🙃", "🌚", "😅", "🤣", "🤡", "😏", "🙄",
    "lol", "lmao", "rofl", "haha", "hahaha", "hehe", "hehehe",
    "ki khub bhalo", "bhalo to", "darun", "darun cholche", "shundor",
    "বাহ", "দারুণ", "শুন্দর", "কী চমৎকার", "অবশ্যই", "নিশ্চয়ই",
    "হাহা", "হাহাহা", "লল", "ধুর", "ধুর ছাই", "আবার", "আবারো",
    "অবশ্যই", "হ্যাঁ ঠিক", "বাহ কী সুন্দর", "বাহ কী দারুণ",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ZW_DROP = "\u200B\uFEFF\u2060"
TOKEN_RE = re.compile(r"[A-Za-z\u0980-\u09FF]+|[0-9]+|[^\w\s]", flags=re.UNICODE)


def _clean(s: str) -> str:
    s = unicodedata.normalize("NFC", str(s))
    for ch in ZW_DROP:
        s = s.replace(ch, "")
    return s.strip()


@lru_cache(maxsize=2048)
def _lower_set(s: str) -> frozenset[str]:
    return frozenset(_clean(s).lower().split())


def tokenize(s: str) -> list[str]:
    s = _clean(s)
    return TOKEN_RE.findall(s)


def contains_any(s: str, lexicon: set[str]) -> bool:
    s_lower = _clean(s).lower()
    for term in lexicon:
        if not term:
            continue
        t = term.lower()
        # word-boundary match for short alphabetic terms
        if t in s_lower:
            # require boundary for terms without punctuation to avoid
            # matching "i" inside "idiot"
            if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", s_lower):
                return True
    return False


def count_any(s: str, lexicon: set[str]) -> int:
    s_lower = _clean(s).lower()
    n = 0
    for term in lexicon:
        if not term:
            continue
        t = term.lower()
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])", s_lower):
            n += 1
    return n
