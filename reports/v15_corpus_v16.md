# Corpus v16 (5-class: Rumor_Misinfo + Defamation_Risk)

**v15 (re-labeled Reputation_Risk):**  Defamation_Risk=367, Rumor_Misinfo=653
**v7 (synthetic 5-class):** 975 rows
**Merged + deduped:** 5146 rows

## Re-labeling rule

- Priority 1: Direct accusation + tense + named target -> Defamation_Risk
- Priority 2: Hedge + no direct accusation -> Rumor_Misinfo
- Priority 3: Direct accusation + person/inst target -> Defamation_Risk
- Default: Rumor_Misinfo

## Distribution

### Category

| Category | Count |
|---|---|
| Harmful_Criticism_or_Abuse | 1279 |
| Constructive_Criticism | 1151 |
| Rumor_Misinfo | 1070 |
| Defamation_Risk | 925 |
| Benign | 721 |

### Target

| Target | Count |
|---|---|
| institution | 1517 |
| unknown | 1358 |
| person | 1109 |
| service | 735 |
| none | 427 |

### Language

| Language | Count |
|---|---|
| Banglish | 2608 |
| Bangla | 1513 |
| English | 1025 |
