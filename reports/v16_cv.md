# v16 Cross-Validation Report (5-class, cleaned labels)

**Date:** 2026-10-18
**Corpus:** corpus_v17.parquet (5146 rows, 5 classes)
**Folds:** 5 × 2 seeds = 10 heads
**Epochs:** 6, batch=16, lr=2e-05
**Device:** cuda

## Per-fold results

| Fold | Cat Acc | Sev Acc |
|---|---|---|
| 0 | 0.9194 | 0.9141 |
| 1 | 0.9291 | 0.9116 |
| 2 | 0.9193 | 0.8907 |
| 3 | 0.9125 | 0.9121 |
| 4 | 0.9334 | 0.9169 |
| **Mean** | **0.9228** | **0.9091** |

## Category distribution

| Category | Count |
|---|---|
| Harmful_Criticism_or_Abuse | 1279 |
| Constructive_Criticism | 1172 |
| Rumor_Misinfo | 1070 |
| Defamation_Risk | 925 |
| Benign | 700 |
