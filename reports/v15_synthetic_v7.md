# Synthetic_v7 Report (5-class: Rumor_Misinfo vs Defamation_Risk)

**Date:** 2026-10-17
**Rows (raw):** 1080
**Rows (deduped):** 975

## Distribution

### Category

| Category | Count |
|---|---|
| Defamation_Risk | 558 |
| Rumor_Misinfo | 417 |

### Target

| Target | Count |
|---|---|
| institution | 641 |
| person | 334 |

### Language

| Language | Count |
|---|---|
| Banglish | 563 |
| Bangla | 309 |
| English | 103 |

## Classification rule

- **Rumor_Misinfo**: hedge + unverified + institution/mass + no named culprit
- **Defamation_Risk**: direct accusation of wrongdoing + named person/institution
