# v15 Cross-Validation Report (5-class)

**Date:** 2026-10-18
**Corpus:** corpus_v16.parquet (5146 rows, 5 classes)
**Folds:** 5 × 2 seeds = 10 heads
**Epochs:** 6, batch=16, lr=2e-05
**Device:** cuda

## Per-fold results

| Fold | Cat Acc | Sev Acc |
|---|---|---|
| 0 | 0.9107 | 0.9102 |
| 1 | 0.9184 | 0.9237 |
| 2 | 0.9247 | 0.9033 |
| 3 | 0.9266 | 0.9223 |
| 4 | 0.9169 | 0.8921 |
| **Mean** | **0.9195** | **0.9103** |

## Category distribution

| Category | Count |
|---|---|
| Harmful_Criticism_or_Abuse | 1279 |
| Constructive_Criticism | 1151 |
| Rumor_Misinfo | 1070 |
| Defamation_Risk | 925 |
| Benign | 721 |
