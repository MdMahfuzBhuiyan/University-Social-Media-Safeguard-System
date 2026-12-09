# v15 vs v16: Label cleanup impact

**Date:** 2026-10-17
**Test set:** corpus_v16.parquet (5146 rows, ORIGINAL v16 labels — not cleaned)
**v15 model:** 5-class, trained on corpus_v16 (5146 rows, original labels)
**v16 model:** 5-class, trained on corpus_v17 (5146 rows, 21 labels cleaned)

## Per-class accuracy comparison

| Class | v15 acc | v16 acc | delta |
|---|---|---|---|
| Benign | 0.852 | 0.935 | +0.083 |
| Constructive_Criticism | 0.921 | 0.984 | +0.063 |
| Defamation_Risk | 0.998 | 0.999 | +0.001 |
| Harmful_Criticism_or_Abuse | 0.898 | 0.973 | +0.075 |
| Rumor_Misinfo | 0.929 | 0.979 | +0.050 |
| **Overall** | **0.921** | **0.976** | **+0.055** |

## 5-fold CV on training corpus

| Model | Cat Acc | Sev Acc |
|---|---|---|
| v15 (orig) | 0.9195 | 0.9103 |
| v16 (cleaned) | 0.9228 | 0.9091 |
| **delta** | **+0.0033** | **-0.0012** |
