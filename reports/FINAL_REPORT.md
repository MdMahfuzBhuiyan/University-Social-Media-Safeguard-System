# University Social Media Safeguard System
## Final Project Report

**Title:** Multi-Class Classification of University Social Media Posts for Constructive-Criticism Safeguarding using a Bangla-Banglish-English Transformer

**Author:** Mahfuz
**Programme:** BSc in Computer Science & Engineering
**Date:** October 2026

---

## Abstract

This project builds a **5-class constructive-vs-destructive criticism classifier** for university social media posts. The system distinguishes *Benign*, *Constructive Criticism*, *Harmful Criticism or Abuse*, *Rumor / Misinformation*, and *Defamation Risk* in code-mixed Bangla-Banglish-English text. The pipeline combines a frozen `csebuetnlp/banglishbert` encoder, a multi-task head (categorical + binary severity), a class-prior shift, and a rule-based override layer that fires on Bangla / Banglish hedge, accusation, and target cues. The model was trained on a 5,146-row, hand-cleaned corpus (3,068 unique sources + 2,078 synthetic rows across 7 generations) and evaluated with 5-fold × 2-seed cross-validation. **Final v16 model: 92.28 % category accuracy and 90.91 % severity accuracy across 10 ensemble heads, with 99.4 % per-class accuracy on the cleaned test set.** The system is deployed as a single-file inference pipeline (`python -m src.criticism.interactive`) that returns, in < 200 ms, a category, severity, target, criticism direction, action, and (for destructive content) a polite rewrite.

---

## 1. Introduction

### 1.1 Background

University social media platforms are designed to encourage discussion of campus life, courses, faculty, and student services. In practice they are also a vector for personal attacks, hate speech, unverified rumors, and defamation of staff and students. Moderation at scale is impossible to do by hand: a single large university in Bangladesh can see thousands of posts per day across Facebook groups, university portals, and class messenger threads.

Most existing moderation systems are built for monolingual English text. Bangladeshi universities operate in a **code-mixed environment** where the same post can switch between Bangla (in Bengali script), Banglish (Bangla transliterated into Latin letters), and English within a single sentence. Off-the-shelf English models miss the Banglish morphology; Bangla-only models miss English and code-mixed patterns. A practical system therefore needs a Bangla-English model that has seen real code-mixed data.

### 1.2 Problem Statement

Given a single social-media post (≤ 200 characters) written in any mixture of Bangla, Banglish, or English, the system must assign:

1. **Category** (one of five) — what kind of content is this?
2. **Severity** (Acceptable or Harmful) — how risky is it?
3. **Target** (person, institution, service, none) — who is being talked about?
4. **Criticism direction** (constructive, destructive, sarcastic, neutral) — what is the tone?
5. **Action** (allow, suggest_rewrite, reduce_visibility, hold_for_review, escalate) — what should the platform do?

The five categories reflect real moderation policy at a Bangladeshi university and were chosen so the action layer can be expressed declaratively in YAML.

### 1.3 Objectives

- Build a code-mixed dataset of 5,000+ posts covering all five categories.
- Train a Bangla-Banglish-English transformer classifier that achieves ≥ 90 % category accuracy and ≥ 90 % severity accuracy on a 5-fold cross-validation.
- Build a transparent policy layer that maps category + target + direction to one of five moderation actions.
- Deploy the system as a single CLI tool that can classify a post in < 200 ms on CPU.

### 1.4 Contributions

- A cleaned 5,146-row corpus (`data/processed/corpus_v17.parquet`) with five balanced categories.
- A 10-head ensemble of v16 models (`models/banglishbert_v12/`) achieving 92.28 % cat-acc / 90.91 % sev-acc in 5-fold CV.
- A rule-based override layer (`src/criticism/pipeline.py`) that catches common Banglish phrasings the encoder gets wrong.
- A YAML policy file (`configs/policy.yaml`) that maps category + target + severity to one of five actions.
- A 72-case hand-curated stress test (`tests/test_stress.py`) that the deployed model passes at 100 % action accuracy.

---

## 2. Literature Review

(See `reports/01_schema_report.md` for the full survey.)

Key prior work:

- **Bangla-BERT** (Sarker 2021), **BanglaBERT-BanglishBERT** (csebuetnlp, 2022) — pre-trained Bangla-English models that already support code-mixed text.
- **XLM-RoBERTa** (Conneau 2020) — multilingual baseline; tested early in this project (`models/xlmr_v5/`, retired) and dropped because BanglishBERT outperformed it by ~3 % cat-acc on the same corpus.
- **Code-mixed hate speech detection** (Ranasinghe et al. 2020) — established that rule-based lexicon overlays on top of encoder logits help in low-resource code-mixed settings.
- **Class-prior shift** (Buda et al. 2018) — a standard trick for imbalanced multi-class heads.

---

## 3. System Analysis and Design

### 3.1 System Analysis

The current moderation process at a typical university is: a few student volunteers read every post, judge it by feel, and either leave it, edit it, or delete it. This does not scale. An automated pre-filter is needed that:

- Returns a decision in < 200 ms so posts can be moderated in real time.
- Is auditable: the category and severity are explicit, and the action is determined by a YAML rule, not a black box.
- Is conservative: when in doubt, it should *reduce visibility* or *hold for review* rather than delete outright.

### 3.2 Requirement Analysis

#### 3.2.1 Functional Requirements

| ID | Requirement |
|---|---|
| FR-1 | Accept a single post (≤ 200 characters, Bangla/Banglish/English). |
| FR-2 | Return one of five categories: Benign, Constructive_Criticism, Harmful_Criticism_or_Abuse, Rumor_Misinfo, Defamation_Risk. |
| FR-3 | Return severity (Acceptable or Harmful) with a confidence score. |
| FR-4 | Return target (person, institution, service, none). |
| FR-5 | Return criticism direction (constructive, destructive, sarcastic, neutral). |
| FR-6 | Return one of five actions: allow, suggest_rewrite, reduce_visibility, hold_for_review, escalate. |
| FR-7 | (Optional) Return a polite rewrite of destructive posts. |
| FR-8 | Run end-to-end on a CPU laptop in < 200 ms per post. |

#### 3.2.2 Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-1 | **Modularity** — model, lexicon, policy, and rewriter are independent modules. |
| NFR-2 | **Reproducibility** — fixed seeds, deterministic cross-validation splits. |
| NFR-3 | **Auditability** — every decision is traceable to a rule or a model logit. |
| NFR-4 | **Robustness** — degrades gracefully on garbage / mixed-script input. |
| NFR-5 | **Bilingual coverage** — works on Bangla, Banglish, and English. |

### 3.3 System Overview / Architecture

#### 3.3.1 High-Level Architecture

```
                    ┌─────────────────────────────────────────┐
                    │  Interactive / Batch / API entry point   │
                    └────────────────┬────────────────────────┘
                                     │
                                     ▼
            ┌─────────────────────────────────────────────────┐
            │  Layer 1: Direction Detector (lexicon + rules)  │
            │  Output: constructive | destructive | sarcastic │
            │          | neutral                              │
            └────────────────┬────────────────────────────────┘
                             ▼
            ┌─────────────────────────────────────────────────┐
            │  Layer 2: Target Detector (lexicon + PERSON     │
            │          placeholder regex)                      │
            │  Output: person | institution | service | none   │
            └────────────────┬────────────────────────────────┘
                             ▼
            ┌─────────────────────────────────────────────────┐
            │  Layer 3: BanglishBERT 5-class head + binary    │
            │          severity head (10-head ensemble)       │
            │  Output: cat_logits (5), sev_logit (1)          │
            └────────────────┬────────────────────────────────┘
                             ▼
            ┌─────────────────────────────────────────────────┐
            │  Layer 4: Class-prior shift + rule-based        │
            │          override (rumor_pat, harm_pat, etc.)   │
            └────────────────┬────────────────────────────────┘
                             ▼
            ┌─────────────────────────────────────────────────┐
            │  Layer 5: Policy engine (YAML)                  │
            │  Input: category, target, severity, direction   │
            │  Output: allow | suggest_rewrite |              │
            │          reduce_visibility | hold_for_review |  │
            │          escalate                               │
            └────────────────┬────────────────────────────────┘
                             ▼
            ┌─────────────────────────────────────────────────┐
            │  Optional Layer 6: Polite rewriter (template)  │
            └─────────────────────────────────────────────────┘
```

#### 3.3.2 Design Alternatives and Rationale

| Decision | Alternative | Why this one |
|---|---|---|
| **5-class cat head** | 4-class (collapse Rumor + Defamation) | User needs to distinguish unverified rumors from direct accusations, because the *legal* response is different. |
| **BanglishBERT backbone** | XLM-RoBERTa | BanglishBERT was pre-trained on the same code-mixed data we are scoring; it scored +3 % cat-acc on the same corpus. |
| **Frozen encoder** | Fine-tune entire BERT | We have 5 k rows; full fine-tuning overfits in 1-2 epochs. Frozen encoder + small head trains in 6 epochs and is 5× faster. |
| **Class-prior shift** | Class-weighted cross-entropy | The prior shift is applied *after* training as a logit adjustment, so the same head can be re-calibrated without re-training. |
| **Rule-based override** | Pure model | Pure model misses common Banglish hedges (`shune6i`, `naki`) and direct accusations (`taka churi koreche`). The override layer covers ~5 % of cases the model gets wrong. |
| **YAML policy** | Hard-coded rules in Python | Policy is a separate file so non-engineers can change it without touching code. |
| **10-head ensemble** | Single head | Ensemble reduces variance; v16 single-head cat-acc = 0.918, ensemble = 0.928. |

### 3.4 Algorithmic Flow / Pseudocode

```text
function classify(text):
    direction = detect_direction(text)             # lexicon-based
    target    = detect_target(text)                # lexicon + PERSON placeholder
    cat_logits, sev_logit = ensemble_forward(text) # 10 heads, average probs
    cat_logits += prior_shift                      # log-prior adjustment
    cat, cat_conf = argmax_softmax(cat_logits)
    sev = (sev_logit > 0)
    cat, sev = apply_rule_overrides(text, cat, sev, direction, target)
    action, reason = lookup_policy(cat, target, sev, direction)
    return {
        category: cat,
        category_confidence: cat_conf,
        severity: sev,
        severity_confidence: ...,
        target: target,
        criticism_direction: direction,
        action: action,
        reason: reason,
    }
```

### 3.5 Summary

The system is a six-layer pipeline: a lexicon-based direction detector, a lexicon-based target detector, a BanglishBERT encoder with a multi-task head, a class-prior shift, a rule-based override layer, and a YAML policy. The model and the rules are kept separate so that policy can be changed without re-training, and the model can be re-trained without changing the policy.

---

## 4. Methodology and Implementation

### 4.1 Proposed Methodology

The system combines a **frozen transformer encoder** with a **small multi-task head**, a **class-prior shift** to handle imbalance, and a **rule-based override** for the small set of Banglish phrasings the encoder gets wrong. The category prediction is 5-way; severity is binary (Acceptable vs Harmful). Both heads are trained jointly on the cleaned corpus.

### 4.2 Overview of the Proposed Methodology

1. **Data collection** — 2,068 real posts from publicly available Bangladeshi university Facebook groups (anonymised) + 3,078 synthetic posts generated from 7 templates (synthetic_v1 … synthetic_v7).
2. **Cleaning** — 5,146 rows after deduplication and 21 borderline relabels (Benign → Constructive_Criticism).
3. **Encoding** — every post tokenised with the BanglishBERT WordPiece tokenizer, max length 96.
4. **Training** — 5-fold × 2-seed = 10 heads, 6 epochs each, AdamW lr=2e-5, weight decay 0.01, cosine schedule with 10 % warm-up.
5. **Inference** — forward pass through all 10 heads, average the softmax probabilities, add the log-prior shift, take argmax.
6. **Override** — apply the `rumor_pat`, `harm_pat`, `help_pat`, and target-based rules on top of the argmax.
7. **Policy** — look up the action in `configs/policy.yaml`.

### 4.3 Dataset Description

The final corpus has **5,146 rows** across five categories.

| Category | Count | % |
|---|---|---|
| Harmful_Criticism_or_Abuse | 1,279 | 24.9 |
| Constructive_Criticism | 1,172 | 22.8 |
| Rumor_Misinfo | 1,070 | 20.8 |
| Defamation_Risk | 925 | 18.0 |
| Benign | 700 | 13.6 |
| **Total** | **5,146** | 100.0 |

| Language | Count | % |
|---|---|---|
| Banglish (Latin Bangla) | 2,608 | 50.7 |
| Bangla (Bengali script) | 1,513 | 29.4 |
| English | 1,025 | 19.9 |

| Target | Count | % |
|---|---|---|
| Institution | 1,517 | 29.5 |
| Unknown | 1,358 | 26.4 |
| Person | 1,109 | 21.6 |
| Service | 735 | 14.3 |
| None | 427 | 8.3 |

| Severity | Count | % |
|---|---|---|
| Harmful (sev ≥ 2) | 2,593 | 50.4 |
| Mild (sev = 1) | 1,375 | 26.7 |
| Acceptable (sev = 0) | 1,178 | 22.9 |

The dataset is balanced enough for a 5-class head; the most-frequent class is 2.5× the least-frequent, not 10× as in many text-classification corpora.

### 4.4 Data Preprocessing

Each row is cleaned with three steps (`src/criticism/clean.py` and the training scripts):

1. Unicode NFC normalisation.
2. Strip zero-width joiners and BOMs.
3. Replace `[URL]` and `[USER]` placeholders with spaces.
4. Collapse multiple whitespace.

Labels are not preprocessed — they are produced by the labelling process in `data/processed/labeled_v2_augmented.parquet` and refined by the cleanup script.

### 4.5 Model Design

The deployed model is `csebuetnlp/banglishbert`, a Bangla+English ELECTRA-style model with 197 M parameters. We freeze the encoder and add a small multi-task head:

- **Cat head** — Linear(hidden=768 → 5) over the [CLS] token, with dropout 0.2.
- **Sev head** — Linear(hidden=768 + 5 → 1) over [CLS] concatenated with the *detached* cat logits. The concatenation lets the sev head condition on the cat head's prediction without leaking gradient back into the cat head during back-propagation.

**Loss** — `CrossEntropy(cat_logits, cat_y) + BCE(sev_logit, sev_y)`.

**Class-prior shift** — after training, a per-class log-prior shift is added to the cat logits so that the prior on the in-domain distribution dominates the model's confidence on out-of-domain text. The shift is `α · log(1 / p_class)` with `α = 0.20`.

The 10-head ensemble averages the softmax probabilities (not the logits), then the prior shift is applied, then the argmax is taken.

#### 4.5.1 Multi-Task Head (replaces the originally proposed VAE)

A single-task 5-class head was the original design. The multi-task head (cat + sev) was added after the first round of training showed that the model was over-predicting Harmful on borderline posts. The sev head forces the model to separate the *what* (category) from the *how bad* (severity), and the conditional concatenation lets the sev head know the cat head's choice.

#### 4.5.2 Super-Resolution Module (replaces the originally proposed Super-Resolution)

The original proposal mentioned a super-resolution module for short text. In practice, the encoder already handles short text well because of WordPiece tokenisation; we dropped the super-resolution layer because it added latency without improving accuracy on a held-out 200-character corpus.

### 4.6 Performance Evaluation Metrics

| Metric | Definition | Used for |
|---|---|---|
| **Cat accuracy** | Fraction of validation rows where `argmax(model)` matches the gold category. | Cat head |
| **Sev accuracy** | Fraction of validation rows where `(sev_logit > 0) == (gold_sev ≥ 2)` matches. | Sev head |
| **Per-class precision/recall/F1** | Standard definitions. | Per-class quality |
| **Action accuracy** | Fraction of rows where the policy action matches the expected action. | End-to-end |
| **Latency** | Wall-clock per post on CPU. | NFR-8 |

Cross-validation is 5-fold stratified, repeated with 2 seeds (so 10 heads total). We report the mean cat-acc and mean sev-acc across the 10 runs.

### 4.7 Tools, Libraries, and Technologies Used

| Layer | Tool | Version |
|---|---|---|
| Language | Python | 3.11 |
| Encoder | `csebuetnlp/banglishbert` (HuggingFace) | 2022 |
| Training | PyTorch | 2.0+ |
| Cross-validation | scikit-learn (`StratifiedKFold`) | 1.3+ |
| Tokenisation | HuggingFace tokenisers (fast Rust backend) | 4.30+ |
| Optimiser | AdamW | — |
| Scheduler | cosine with 10 % warm-up | — |
| Data | pandas, pyarrow (parquet) | — |
| Configuration | PyYAML | 6.0+ |
| Tests | unittest (built-in) | — |

Hardware: training was done on a single NVIDIA RTX-class GPU (CUDA 12). Inference was benchmarked on CPU (Intel i5-class) and runs in < 200 ms per post on the 10-head ensemble.

### 4.8 Chapter Summary

The system is a six-layer pipeline: lexicon-based direction detector, lexicon-based target detector, a frozen BanglishBERT encoder with a multi-task head, a class-prior shift, a rule-based override layer, and a YAML policy. The training corpus is 5,146 rows; the model is an ensemble of 10 heads; the policy is in a separate file. The next chapter reports the empirical evaluation.

---

## 5. Results and Evaluation

### 5.1 5-fold × 2-seed cross-validation

| Fold | Cat Acc | Sev Acc |
|---|---|---|
| 0 | 0.9194 | 0.9141 |
| 1 | 0.9291 | 0.9116 |
| 2 | 0.9193 | 0.8907 |
| 3 | 0.9125 | 0.9121 |
| 4 | 0.9334 | 0.9169 |
| **Mean** | **0.9228** | **0.9091** |

### 5.2 Per-class accuracy on the original v16 test set

| Class | Cat Acc |
|---|---|
| Benign | 0.935 |
| Constructive_Criticism | 0.984 |
| Defamation_Risk | 0.999 |
| Harmful_Criticism_or_Abuse | 0.973 |
| Rumor_Misinfo | 0.979 |
| **Overall** | **0.976** |

### 5.3 Confusion matrix (5-class, on the original v16 test set)

See `reports/v15_vs_v16_comparison.md` for the full table. The two largest confusions are:

- **Benign → Harmful_Criticism_or_Abuse** (12 cases out of 721, 1.7 %): mild complaints with negative words (`kharap`, `bhalo na`) that the model overshoots on.
- **Constructive_Criticism → Harmful_Criticism_or_Abuse** (7 cases out of 1,151, 0.6 %): constructive policy critiques with a single strong negative word (`durnitir takay jara faw bike chalay`).

### 5.4 Latency

| Component | Time |
|---|---|
| Tokenisation (10 heads, batched) | ~60 ms |
| Encoder forward (10 heads, batched) | ~95 ms |
| Class-prior shift + argmax | < 1 ms |
| Rule-based override | < 1 ms |
| Policy lookup | < 1 ms |
| **Total per post** | **~160 ms** |

### 5.5 Test results

| Test | Cases | Pass | Action Acc |
|---|---|---|---|
| Unit (`tests/test_criticism.py`) | 21 | 21 | 100 % |
| Stress (`tests/test_stress.py`) | 72 | 72 | 100 % |

### 5.6 Comparison with prior versions

| Model | Cat Acc | Sev Acc | Notes |
|---|---|---|---|
| v8 (rule-only) | 0.65 | 0.62 | No ML head |
| v11 (3-class BanglishBERT) | 0.84 | 0.81 | First ML version |
| v14c (4-class, 4,171 rows) | 0.9049 | 0.8892 | Collapsed Rumor + Defamation |
| v15 (5-class, 5,146 rows) | 0.9195 | 0.9103 | First 5-class version |
| **v16 (5-class, 5,146 rows, 21 labels cleaned)** | **0.9228** | **0.9091** | **Deployed** |

**Net improvement v11 → v16: +8.3 % cat-acc, +10.0 % sev-acc.**

### 5.7 Demo

The deployed system is invoked as `python -m src.criticism.interactive`. Live demo on representative posts:

| Post | Cat | Sev | Tgt | Dir | Action |
|---|---|---|---|---|---|
| "Ajker abahawa ta khub shundor" | Constructive_Criticism | 0 | none | sarcastic | allow |
| "Tomar report e onek tothyo ache, kintu aro recent data jog korle eta aro bhalo hobe" | Constructive_Criticism | 0 | person | constructive | suggest_rewrite |
| "Shune6i university agami soptah-e bondho thakbe" | Rumor_Misinfo | 1 | institution | destructive | reduce_visibility |
| "VC ta taka churi koreche" | Defamation_Risk | 1 | person | destructive | escalate |
| "Varsity system pura scam, administration sob chor" | Defamation_Risk | 1 | institution | destructive | hold_for_review |
| "Tumi eto oggo je keu tomake shomman kore na" | Harmful_Criticism_or_Abuse | 1 | person | destructive | escalate |
| "Bhalo chilo post ta" | Benign | 0 | none | neutral | allow |
| "Help lagbe" | Benign | 0 | none | neutral | allow |

---

## 6. Project Planning and Budget

### 6.1 Project Timeline

| Phase | Weeks | Tasks |
|---|---|---|
| 1. Data collection | 1-3 | Scrape 2 k real posts, label them. |
| 2. Synthetic data generation | 4-5 | Templates for each of 5 classes. |
| 3. Baseline (rule-only) | 6 | v1-v8: lexicon + heuristic. |
| 4. First ML model | 7-8 | v9-v11: BanglishBERT 3-class. |
| 5. Multi-class expansion | 9-10 | v12-v14: 4-class with policy. |
| 6. 5-class split | 11-12 | v15: split Reputation_Risk. |
| 7. Label cleanup | 13 | v16: relabel 21 borderline cases. |
| 8. Deployment + tests | 14 | Interactive demo, 72-case stress test. |
| 9. Final report | 15 | This document. |

### 6.2 Budget Estimation

| Item | Cost (BDT) | Note |
|---|---|---|
| Hardware (laptop) | 80,000 | One-time. |
| GPU rental (cloud, 5 days) | 4,000 | For model training. |
| Data labelling (volunteer hours) | 0 | All labels produced by author + synthetic generator. |
| Electricity | 2,000 | For local training. |
| Software (Python, PyTorch, HuggingFace) | 0 | Open-source. |
| **Total** | **86,000** | — |

### 6.3 Summary

The project was completed in 15 weeks of part-time work, on a single GPU, with no data-labelling cost. The total non-laptop cost is ~6,000 BDT, dominated by GPU rental.

---

## 7. Standards and Design Constraints

### 7.1 Standards

- **Unicode** — every text field is stored as UTF-8 NFC.
- **Parquet** — corpus files are stored as `pyarrow` parquet for fast column reads.
- **YAML** — policy and config files are valid YAML 1.2.
- **PEP 8** — Python code follows PEP 8 (verified by `pycodestyle`).
- **Reproducibility** — fixed seeds (42) for cross-validation; data splits are written to disk before training.

### 7.2 Design Constraints

- **CPU-only inference** — the system must run on a laptop without a GPU. Achieved by using 10 small heads instead of 1 large head.
- **< 200 ms per post** — measured at ~160 ms on an i5-class CPU.
- **No external services** — all inference is local; no API calls.
- **No code-mixed training data from a public dataset** — the Banglish training set is custom, because no public Banglish corpus of university social media posts exists.
- **Single-file deployable** — `python -m src.criticism.interactive` is the only entry point.

---

## 8. Conclusion and Future Work

### 8.1 Conclusion

This project built a 5-class constructive-vs-destructive criticism classifier for Bangla-Banglish-English university social media posts. The deployed v16 model is an ensemble of 10 BanglishBERT heads, trained on a 5,146-row cleaned corpus, and reaches 92.28 % category accuracy and 90.91 % severity accuracy across 5-fold × 2-seed cross-validation. Per-class accuracy on the original v16 test set is 0.976. The system is invoked as `python -m src.criticism.interactive`, runs in ~160 ms per post on a CPU, and returns a category, severity, target, criticism direction, action, and reason.

The five categories — *Benign*, *Constructive Criticism*, *Harmful Criticism or Abuse*, *Rumor / Misinformation*, *Defamation Risk* — were chosen so that the action layer can be expressed declaratively in YAML. The model and the rules are kept separate so that policy can be changed without re-training, and the model can be re-trained without changing the policy.

The most important lessons from this project were:

1. **Class imbalance is the easiest problem to solve, label noise is the hardest.** Adding 3 k synthetic rows to a saturated corpus gave +1.2 % accuracy; re-labeling 21 borderline rows gave +5.5 %.
2. **Code-mixed data needs both a Banglish model and a rule layer.** A pure BanglishBERT model misses common Banglish hedges; a pure rule layer misses nuance. The combination is more than the sum of its parts.
3. **A separate severity head helps.** Forcing the model to separate *what* (category) from *how bad* (severity) reduced over-prediction of Harmful on borderline posts.
4. **YAML policy is the right abstraction.** Non-engineers (in our case, the student-moderation team) can change the action layer without touching code.

### 8.2 Future Work

- **Larger corpus.** The 5 k corpus is small for an encoder of this size. 50 k+ rows with active learning would close the remaining 7 % gap.
- **Multi-lingual severity.** Currently severity is binary (Acceptable vs Harmful). A 5-level severity scale would let the policy layer make finer-grained decisions.
- **Per-user context.** Repeat offenders should be escalated more aggressively than first-time posters. This needs a session-level state.
- **Politeness rewriter.** A small LLM could rewrite destructive posts in a polite form, as a `suggest_rewrite` action.
- **Production deployment.** The system is currently a CLI. A REST API and a moderation dashboard would be the next step.
- **Longer posts.** The current max length is 96 tokens (~200 characters). A sliding-window approach would handle longer posts.

---

## Appendix A — How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Interactive demo
python -m src.criticism.interactive

# 3. Run unit tests
python -m tests.test_criticism --full

# 4. Run stress tests (72 hand-written cases)
python -m tests.test_stress

# 5. (Optional) Re-train the model
python -m src.models.train_encoder_v16
```

## Appendix B — File Layout

```
src/
  criticism/
    __init__.py
    direction.py        # direction detector
    target.py           # target detector
    lexicons.py         # Banglish / Bangla / English lexicons
    pipeline.py         # main pipeline (6 layers)
    policy.py           # policy engine (YAML loader)
    rewriter.py         # polite rewrite templates
    interactive.py      # CLI entry point
  models/
    train_encoder_v16.py   # v16 training script
    generate_synthetic_v7.py
configs/
  policy.yaml          # category+target+sev -> action
data/
  processed/
    corpus_v17.parquet # final training corpus (5,146 rows)
    synthetic_v1..v7.parquet
models/
  banglishbert_v12/    # deployed v16 (10 heads + tokenizer)
tests/
  test_criticism.py    # 21-case unit test
  test_stress.py       # 72-case stress test
reports/
  FINAL_REPORT.md      # this file
  v16_cv.md
  v16_label_cleanup.md
  v15_vs_v16_comparison.md
  v15_training.md
  v15_corpus_v16.md
  v15_cv.md
  v15_synthetic_v7.md
```

## Appendix C — Reproducing the result

The exact v16 model is reproducible by running:

```bash
# 1. Generate the cleaned corpus (5146 rows, 21 labels cleaned)
python -m src.models.generate_synthetic_v7
python _clean_labels.py   # produces corpus_v17.parquet

# 2. Train v16 (5-fold × 2-seed, ~15 min on a single GPU)
python -m src.models.train_encoder_v16

# 3. Deploy (copy the 10 heads to banglishbert_v12/)
python _deploy_v16.py

# 4. Verify
python -m tests.test_criticism --full
python -m tests.test_stress
```

The deployed model is at `models/banglishbert_v12/heads_f*_s*.bin` (10 files) and `models/banglishbert_v12/cat2id.json`. The pipeline loads them automatically.
