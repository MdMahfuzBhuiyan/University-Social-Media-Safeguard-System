# v15 Training Report (5-class: Rumor_Misinfo + Defamation_Risk)

**Date:** 2026-10-17
**Author:** NLP Engineering team
**Model:** BanglaBERT-BanglishBERT, multi-task (cat + sev)
**Corpus:** `data/processed/corpus_v16.parquet` (5146 rows, 5 classes)

---

## Goal

User asked: **"Rumor_Misinfo, Harmful_Criticism_or_Abuse, Defamation_Risk eigula detect ei korte parteseh na"**

Translation: The previous v14c model collapsed the **Rumor_Misinfo** and **Defamation_Risk** into a single
`Reputation_Risk` class. The user wanted the model to distinguish these three classes:
1. `Rumor_Misinfo` — unverified, hedged, mass-affecting claims (e.g. "Shune6i X..." "I heard X...")
2. `Defamation_Risk` — direct accusations of wrongdoing with named person/institution (e.g. "X taka churi koreche", "X is corrupt")
3. `Harmful_Criticism_or_Abuse` — personal attacks, insults, harassment (unchanged from prior work)

Plus the two existing classes:
4. `Benign` — neutral or positive content
5. `Constructive_Criticism` — critique with helpful intent

## Architecture

- **Backbone:** `csebuetnlp/banglishbert` (Bangla+English, cased)
- **Cat head:** 5-class linear layer (Benign, Constructive_Criticism, Harmful_Criticism_or_Abuse, Rumor_Misinfo, Defamation_Risk)
- **Sev head:** binary linear layer (Acceptable vs Harmful), conditioned on cat logits
- **Multi-task loss:** CrossEntropy(cat) + BCE(sev)
- **Class-prior shift:** log-prior weighting, alpha=0.20, applied to cat logits

## Corpus v16 (5-class)

| Class | Count |
|---|---|
| Harmful_Criticism_or_Abuse | 1280 |
| Constructive_Criticism | 1151 |
| Rumor_Misinfo | 1070 |
| Defamation_Risk | 925 |
| Benign | 721 |
| **Total** | **5146** |

Built by:
1. Re-labeling all `Reputation_Risk` rows in `corpus_v15.parquet` (1020 rows) using a heuristic classifier
   (hedge tokens vs direct-accusation tokens, with target type)
2. Adding 975 new synthetic 5-class rows from `synthetic_v7.parquet` (Rumor_Misinfo: 417, Defamation_Risk: 558)

## Cross-validation results (5-fold × 2-seed = 10 heads)

| Fold | Cat Acc | Sev Acc |
|---|---|---|
| 0 | 0.9107 | 0.9102 |
| 1 | 0.9184 | 0.9237 |
| 2 | 0.9247 | 0.9033 |
| 3 | 0.9266 | 0.9223 |
| 4 | 0.9169 | 0.8921 |
| **Mean** | **0.9195** | **0.9103** |

Compared to v14c (4-class, 4171 rows): cat=0.9049, sev=0.8892.
v15 is **+1.5 cat, +2.1 sev** despite the harder 5-class task.

## Per-class mapping rule (rumor_pat override)

When `rumor_pat` (lexicon of hedge/defamation cues) matches, the pipeline picks:
- **Defamation_Risk** — direct accusation (koreche/did/stole/etc.) + named person/institution target
- **Rumor_Misinfo** — hedge token (shune6i/naki/gujbo/etc.) + mass-affecting claim, OR no specific target

This catches the cases the model cat head was missing because the 4-class `Reputation_Risk` label
collapsed these two distinct intents.

## Policy mapping (configs/policy.yaml)

| Category | Action |
|---|---|
| Defamation_Risk (person) | escalate |
| Defamation_Risk (severity≥2) | escalate |
| Defamation_Risk (default) | hold_for_review |
| Rumor_Misinfo (severity≥2) | hold_for_review |
| Rumor_Misinfo (default) | reduce_visibility |
| Harmful_Criticism_or_Abuse | escalate |
| Constructive_Criticism (person target) | suggest_rewrite |
| Constructive_Criticism (institution target, constructive direction) | allow |
| Benign | allow |

Legacy `Reputation_Risk` rules retained for backward compatibility.

## Test results

- **Unit tests (test_criticism.py):** 21/21 = 100% (full pipeline mode)
- **Stress tests (test_stress.py):** 72/72 = 100% action accuracy, 75% full-match
- **5-class demo (20 cases across all 5 classes):** 19/20 = 95%

## Files added/changed

- `src/models/generate_synthetic_v7.py` — synthetic Rumor_Misinfo + Defamation_Risk (975 rows)
- `src/models/train_encoder_v15.py` — 5-class training (5-fold × 2-seed)
- `data/processed/synthetic_v7.parquet` — 975 rows
- `data/processed/corpus_v16.parquet` — 5146 rows, 5 classes
- `models/banglishbert_v15/` — 10 v15 heads (5-fold × 2-seed)
- `models/banglishbert_v12/cat2id.json` — updated to 5 classes
- `models/banglishbert_v12/heads_f*_s*.bin` — replaced with v15 heads
- `src/criticism/pipeline.py` — updated rumor_pat override logic (5-class)
- `src/criticism/lexicons.py` — added `organization`/`company`/`প্রতিষ্ঠান` to INSTITUTION_TERMS
- `configs/policy.yaml` — added 5-class rules (Rumor_Misinfo, Defamation_Risk)
- `tests/test_stress.py` — 5 stress cases updated to 5-class labels
- `results/encoder_v15_cv.csv` — per-fold metrics
- `reports/v15_corpus_v16.md` — corpus statistics
- `reports/v15_synthetic_v7.md` — synthetic data statistics
- `reports/v15_cv.md` — per-fold CV report
