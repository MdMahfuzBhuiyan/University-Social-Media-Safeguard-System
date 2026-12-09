# University Social Media Safeguard System

> An AI-powered, reputation-aware moderation system for university digital communities operating in **Bangla**, **English**, and **Banglish** (Romanized Bengali).

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗_Transformers-5.7-ffd21e)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-Academic-lightgrey)](#license)
[![Phase](https://img.shields.io/badge/Phase-1_Complete-success)](#-results)
[![Tests](https://img.shields.io/badge/Tests-21%2F21_unit_%2B_72%2F72_stress-brightgreen)](#-testing)

A **thesis project** that classifies short-form social media posts in mixed Bangla/English code into moderation actions: `allow`, `suggest_rewrite`, `warn_user`, `reduce_visibility`, `hold_for_review`, `escalate`. The system combines a fine-tuned **BanglishBERT** encoder with rule-based criticism-direction and target detectors, a YAML policy engine, and a FastAPI service.

---

## Table of contents

- [Why this exists](#-why-this-exists)
- [What it does](#-what-it-does)
- [Architecture](#-architecture)
- [Quick start](#-quick-start)
- [How to use the system](#-how-to-use-the-system)
- [Results](#-results)
- [Repository layout](#-repository-layout)
- [Data pipeline](#-data-pipeline)
- [Model training](#-model-training)
- [Testing](#-testing)
- [API reference](#-api-reference)
- [Policy engine](#-policy-engine)
- [Limitations & known issues](#-limitations--known-issues)
- [Roadmap](#-roadmap)
- [Thesis context](#-thesis-context)
- [Citation](#-citation)
- [License](#-license)

---

## Why this exists

Universities in Bangladesh run official Facebook pages, batch groups, and admission forums where every day students post in **Banglish** (Romanized Bengali), **Bangla** (native script), and **English** — often in the same sentence. The same moderator team must decide which posts are:

- Polite feedback worth publishing untouched
- Constructive criticism that needs a soft tone nudge
- Unverified rumors that need a fact-check hold
- Direct accusations of fraud/bribery that need senior moderator escalation
- Personal attacks that must be escalated immediately

Manually, this is slow and inconsistent. The goal of this thesis is to build a defensible, **fully reproducible** AI system that produces a decision for every post along with an *explanation* and, when possible, a *civil rewrite* — so a moderator can review in seconds instead of minutes, and so the same post gets the same decision every time.

---

## What it does

Given one post, the system returns:

| Output | Example |
|---|---|
| **Category** (5 classes) | `Benign` / `Constructive_Criticism` / `Harmful_Criticism_or_Abuse` / `Rumor_Misinfo` / `Defamation_Risk` |
| **Severity** (binary) | `Acceptable` or `Harmful` |
| **Target** | `person` / `institution` / `service` / `none` |
| **Criticism direction** | `constructive` / `destructive` / `sarcastic` / `neutral` |
| **Moderation action** | `allow` / `suggest_rewrite` / `warn_user` / `reduce_visibility` / `hold_for_review` / `escalate` |
| **Reason** | Plain-English justification pulled from the matched policy rule |
| **Civil rewrite** | When the action is `suggest_rewrite`, an automatic toned-down version |
| **Latency** | End-to-end time in milliseconds |

Example response (`POST /classify`):

```json
{
  "text": "Varsity system pura scam, administration sob chor",
  "category": "Defamation_Risk",
  "category_confidence": 0.97,
  "severity": 1,
  "severity_label": "Harmful",
  "severity_confidence": 0.88,
  "target": "institution",
  "target_secondary": [],
  "criticism_direction": "destructive",
  "is_criticism": true,
  "action": "hold_for_review",
  "action_reason": "Destructive statement about institution; hold for review.",
  "rewrite": "Varsity system pura scam, administration sob chor",
  "rewrite_changed": false,
  "latency_ms": 198.4,
  "model_id": "banglishbert_v12",
  "policy_id": "policy.yaml"
}
```

---

## Architecture

```
                            ┌──────────────────────┐
   raw post (text) ────────►│  BanglishBERT (HF)   │
                            │  csebuetnlp/banglish- │
                            │  bert (base encoder)  │
                            └──────────┬───────────┘
                                       │ [CLS] embedding
                            ┌──────────▼───────────┐
                            │ 10-head ensemble      │
                            │ (5-fold × 2-seed)     │
                            │ cat_logits + sev_head │
                            └──────────┬───────────┘
                                       │ (cat, sev, conf)
                            ┌──────────▼───────────┐
                            │  Rule overrides       │
                            │  - harm pattern       │
                            │  - rumor/defamation   │
                            │  - help-request       │
                            │  - prior shift        │
                            └──────────┬───────────┘
                                       │
        ┌──────────────────────────────┼──────────────────────────────┐
        │                              │                              │
┌───────▼────────┐            ┌────────▼─────────┐           ┌────────▼────────┐
│ detect_target  │            │ detect_direction │           │ rule_rewrite    │
│ (lexicon)      │            │ (lexicon + cues) │           │ (when action    │
│ person / inst  │            │ constructive /   │           │  needs rewrite) │
│ / service / ?  │            │ destructive /    │           └─────────────────┘
└───────┬────────┘            │ sarcastic /      │
        │                     │ neutral          │
        │                     └────────┬─────────┘
        │                              │
        └──────────────┬───────────────┘
                       │ (cat, sev, target, direction)
                ┌──────▼──────────────────────┐
                │  Policy Engine (YAML)      │
                │  configs/policy.yaml       │
                │  → 1 of 6 actions + reason  │
                └──────┬──────────────────────┘
                       │
                ┌──────▼──────────────────────┐
                │  FastAPI service            │
                │  POST /classify             │
                │  POST /batch                │
                │  GET  /health | /policy     │
                └─────────────────────────────┘
```

The encoder gives a soft judgment. The lexicons fix the systematic mistakes the encoder makes on rule-shaped cues ("I heard…", "you are useless", "I need help"). The policy decides what humans should do about the judgment. The API exposes all of it.

---

## Quick start

### 1. Prerequisites

- Python **3.11+**
- Windows / macOS / Linux
- ~5 GB disk for the base Hugging Face encoder (`csebuetnlp/banglishbert`) + 10-checkpoint ensemble (optional; rule-only unit tests run offline with ~0 MB extra)
- CPU is fine (CUDA optional, ~10× speedup at inference)

### 2. Install

```bash
git clone <your-repo-url>
cd University-Social-Media-Safeguard-System

# Create and activate a venv
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# Pin exact versions used to produce the v16 model
pip install -r requirements.txt
```

### 3. Download checkpoints (or run rule-only offline)

Because `models/banglishbert_v12/*.bin` checkpoint binaries exceed GitHub's 100 MB per-file limit, `.gitignore` excludes `*.bin` files. After cloning from GitHub, fetch the 10 ensemble heads (`heads_f{0..4}_s{0,1}.bin`, ~4.2 GB total) from your hosted checkpoint release or Hugging Face repo:

```bash
# Check local checkpoint presence
python3 scripts/download_checkpoints.py --verify

# Download from Hugging Face Hub (recommended) or GitHub Releases
python3 scripts/download_checkpoints.py --hf-repo <user>/<repo>
# or:
python3 scripts/download_checkpoints.py --release-base-url https://github.com/<user>/<repo>/releases/download/v16
```

*(Or train them from scratch using `make train && make deploy` with the committed `configs/train_v16.yaml` and `data/processed/corpus_v17.parquet`.)*

### 4. Verify everything works

```bash
# 1. Inspect stored CV metrics and run offline rule tests
python3 -m src.show_results
python3 -m tests.test_criticism
python3 -m tests.test_defamation_multilingual

# 2. Run the full neural + policy test suites (requires checkpoints + HF encoder)
python3 -m tests.test_criticism --full
python3 -m tests.test_stress

# 3. (Optional) Boot the API
make api
# then open http://127.0.0.1:8000/docs
```

If `python3 -m tests.test_criticism` passes 21/21 unit tests and `python3 -m tests.test_stress` passes 72/72 action checks, the install is healthy.

---

## How to use the system

### A. As a Python library

```python
from src.criticism.pipeline import get_pipeline

p = get_pipeline()                  # loads model once, reuses it
result = p.analyze("VC ta taka churi koreche")
print(result.to_dict())
```

The pipeline is **stateful but thread-safe** — call `get_pipeline()` once and share it. Re-calling it returns the same instance.

### B. As an HTTP service

```bash
# start the server
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

```bash
# classify a single post
curl -X POST http://127.0.0.1:8000/classify \
     -H "Content-Type: application/json" \
     -d '{"text": "Class er pore library te jabo."}'

# batch up to 200 posts
curl -X POST http://127.0.0.1:8000/batch \
     -H "Content-Type: application/json" \
     -d '{"texts": ["post 1...", "post 2..."]}'

# inspect the loaded policy
curl http://127.0.0.1:8000/policy
```

Interactive Swagger UI lives at `/docs` once the server is up.

### C. From the command line

```bash
# interactive CLI REPL
python3 -m src.criticism.interactive

# print CV results, run suites, and score 9 representative posts
python3 -m src.show_results

# run 5-fold classical TF-IDF baselines (saves results/classical_baselines_cv.csv)
make baseline
```

### D. As a headless batch scorer

```python
import json
from src.criticism.pipeline import get_pipeline

p = get_pipeline()
with open("posts.jsonl") as f:
    for line in f:
        post = json.loads(line)["text"]
        print(json.dumps(p.analyze(post).to_dict(), ensure_ascii=False))
```

---

## Results

### v16 (5-class, cleaned labels) — current production model

**Cross-validation: 5-fold × 2-seed = 10 ensemble heads**

| Fold | Category acc | Severity acc |
|---:|---:|---:|
| 0 | 91.94 % | 91.41 % |
| 1 | 92.91 % | 91.16 % |
| 2 | 91.93 % | 89.07 % |
| 3 | 91.25 % | 91.21 % |
| 4 | 93.34 % | 91.69 % |
| **Mean** | **92.28 %** | **90.91 %** |

**Unseen real-source holdout ($n = 182$ real-world posts, excluded from training/CV)**

| Task | Correct | Total | Accuracy | Weighted F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Category classification | 156 | 182 | **85.71 %** (86 %) | 0.86 | 0.67 |
| Severity classification | 147 | 182 | **80.77 %** (81 %) | 0.81 | 0.80 |

**Per-class accuracy on the in-corpus re-evaluation (`corpus_v16.parquet`, 5,146 rows)**

| Class | Accuracy |
|---|---:|
| Benign | 93.5 % |
| Constructive_Criticism | 98.4 % |
| Defamation_Risk | 99.9 % |
| Harmful_Criticism_or_Abuse | 97.3 % |
| Rumor_Misinfo | 97.9 % |
| **Overall** | **97.6 %** |

**Deterministic Policy & Rule Verification**

- 21 / 21 unit tests pass (`python -m tests.test_criticism --full`, or rule-only without `--full`)
- 72 / 72 stress-test cases pass (**policy-action consistency** 100 % on hand-curated cases; distinct from statistical generalization)
- 9 / 9 live demo cases (one category, one action each) pass full-match
- Latency ≈ 160–200 ms per post on CPU with the 10-head ensemble

### Phase I model comparison

| Model | cat_acc | sev_acc (t=0.5) | sev_F1 | sev_QWK |
|---|---:|---:|---:|---:|
| v11 (3-fold × 3 seeds) | 86.5 % | 82.4 % | 0.721 | 0.455 |
| v12 (5-fold × 3 seeds) | 86.5 % | 81.1 % | 0.692 | 0.401 |
| v12 (5-fold, t = 0.60) | 86.5 % | 85.1 % | 0.776 | 0.557 |
| **v16 (5-fold × 2 seeds)** | **97.6 %** | **—** | **—** | **—** |

The v16 jump is driven by (a) the cleaned 5-class label space (`v15_corpus_v16.md`) and (b) the addition of a soft class-prior shift to compensate for the under-trained category head.

> Full per-fold notes and decision log live in `reports/`. See `reports/v16_cv.md`, `reports/v15_label_cleanup.md`, `reports/v15_vs_v16_comparison.md`.

---

## Repository layout

```
.
├── requirements.txt                    # pinned dependencies used for v16 + FastAPI
├── Makefile                            # env / baseline / train / deploy / test / api targets
│
├── configs/
│   ├── policy.yaml                     # 6-action moderation policy (YAML)
│   └── train_v16.yaml                  # reproducible training, inference, and path config
│
├── data/
│   ├── raw/                            # dataset.csv (never modified)
│   └── processed/                      # tracked reproducible corpora: corpus_v17.parquet,
│                                       # synthetic_v7.parquet, processed.csv
├── models/
│   └── banglishbert_v12/               # deployed 10-head ensemble + tokenizer
│       ├── heads_f{0..4}_s{0,1}.bin   # 10 trained checkpoints (~4.2 GB, gitignored)
│       ├── cat2id.json                 # tracked 5-class label map
│       ├── tokenizer.json              # tracked BanglishBERT tokenizer
│       └── tokenizer_config.json       # tracked tokenizer config
│
├── scripts/
│   └── download_checkpoints.py         # verify or download *.bin checkpoints (HF / HTTP)
│
├── src/
│   ├── criticism/                      # thesis core hybrid module
│   │   ├── pipeline.py                 # CriticismPipeline class (entry point)
│   │   ├── target.py                   # target-entity detector (lexicon)
│   │   ├── direction.py                # constructive/destructive/sarcastic detector
│   │   ├── policy.py                   # policy-engine loader + decision logic
│   │   ├── rewriter.py                 # rule-based civil rewrite
│   │   ├── lexicons.py                 # shared Bangla / Banglish keyword lists
│   │   └── interactive.py              # CLI REPL
│   ├── api/
│   │   └── app.py                      # FastAPI service
│   ├── data/
│   │   ├── env_report.py               # environment & package audit
│   │   └── build_synthetic_v7.py       # synthetic v7 corpus generator
│   ├── models/
│   │   ├── run_baselines.py            # 5-fold TF-IDF + LR / LinearSVC baselines
│   │   ├── train_encoder_v16.py        # YAML-configured 5-fold × 2-seed training
│   │   └── deploy_v16.py               # copy head_f*_s*.bin -> deployed heads_f*_s*.bin
│   └── show_results.py                 # terminal-friendly results & demo runner
│
├── tests/
│   ├── test_criticism.py               # 21 unit tests (rule + full pipeline)
│   ├── test_defamation_multilingual.py # 28 multilingual defamation & safeguard tests
│   └── test_stress.py                  # 72 stress tests across all classes
│
├── results/
│   ├── encoder_v16_cv.csv              # tracked 5-fold × 2-seed v16 CV metrics
│   ├── classical_baselines_cv.csv      # tracked 5-fold TF-IDF baseline CV metrics
│   └── phase_i_comparison.csv          # v11 vs v12 vs v16 progression
│
└── reports/                            # markdown / PDF technical & defence reports
```

---

## Reproducible pipeline & configurations

All training, calibration, and baseline parameters are centralized in `configs/train_v16.yaml`:

```
make env             # print Python / PyTorch / Transformers / GPU environment report
make synthetic       # regenerate data/processed/synthetic_v7.parquet
make baseline        # 5-fold CV for TF-IDF + LogisticRegression and TF-IDF + LinearSVC
make train           # 5-fold × 2-seed BanglishBERT v16 training (--config configs/train_v16.yaml)
make deploy          # copy checkpoints to models/banglishbert_v12/heads_f*_s*.bin + cat2id.json
make verify-models   # verify presence/size of all 10 deployed checkpoint files
```

Highlights:

- **Header-less source CSV** (`data/raw/dataset.csv`) is read with `header=None, names=[text, language, category, severity]`.
- **~54 % of raw rows are exact or near-duplicates** carrying conflicting labels; deduplication and 5-fold stratified splitting (`seed=42`) prevent text leakage across folds.
- **Reproducible benchmark data (`data/processed/corpus_v17.parquet`) and CSV outputs (`results/*.csv`)** are explicitly whitelisted in `.gitignore` so baselines and training can be reproduced directly after `git clone`.

---

## Model training & GitHub weight hosting

The v16 ensemble uses `csebuetnlp/banglishbert` with two task heads:

- **Category head**: 5-way softmax over the cleaned label space.
- **Severity head**: sigmoid over `[CLS] ⊕ cat_logits` (conditioned on category).

Training hyperparameters are loaded from `configs/train_v16.yaml` (`seed=42`, `n_folds=5`, `n_seeds=2`, `epochs=6`, `batch_size=16`, `eval_batch_size=32`, `learning_rate=2.0e-5`, `weight_decay=0.01`, `warmup_ratio=0.10`, `max_length=96`, `dropout=0.2`):

```bash
python3 -m src.models.train_encoder_v16 --config configs/train_v16.yaml
python3 -m src.models.deploy_v16 --config configs/train_v16.yaml
```

> Note: FastAPI dependencies (`fastapi`, `uvicorn`) are included in `requirements.txt`. Running the full neural pipeline downloads `csebuetnlp/banglishbert` from Hugging Face Hub on first run; rule-only unit tests (`python3 -m tests.test_criticism`) run offline without downloading weights.

Training outputs:

- `models/banglishbert_v16/head_f{fold}_s{seed}.bin` — raw per-fold checkpoints written by training
- `models/banglishbert_v12/heads_f{fold}_s{seed}.bin` — deployed 10-checkpoint ensemble used by `src/criticism/pipeline.py`
- `models/banglishbert_v12/cat2id.json` — label map
- `results/encoder_v16_cv.csv` — per-fold accuracies
- `reports/v16_cv.md` — Markdown training summary

A `cat_prior_shift` of `log(1/p)^0.20` (`prior_alpha: 0.20`, `sev_threshold: 0.60` in `configs/train_v16.yaml`) is applied at inference.

### Publishing to GitHub without exceeding size limits

Locally, `models/banglishbert_v12/*.bin` consumes **~8.3 GB** (`10 × ~420 MB` ensemble checkpoints `heads_f{0..4}_s{0,1}.bin` = ~4.2 GB, plus a redundant 4.1 GB `heads.bin` archive), which cannot be pushed directly to GitHub (100 MB per-file limit).

1. **Push lightweight code, configs, data, and results to GitHub** (`.gitignore` excludes `*.bin`, `*.pt`, `*.safetensors` automatically):
   ```bash
   git add .
   git commit -m "Add reproducible configs, training/baseline scripts, and documentation"
   git push -u origin main
   ```
2. **Host only the 10 active `heads_f{0..4}_s{0,1}.bin` checkpoints (~4.2 GB)** externally (skip `heads.bin`):
   - **Option A — Hugging Face Hub (recommended):**
     ```bash
     hf repo create <your-username>/banglishbert-safeguard-v16 --type model
     hf upload <your-username>/banglishbert-safeguard-v16 models/banglishbert_v12 \
       --include "heads_f*.bin" --include "cat2id.json" --include "tokenizer*.json"
     ```
   - **Option B — GitHub Releases:** Upload the 10 `heads_f*_s*.bin` files as individual release assets (~420 MB each; well under GitHub Releases' 2 GB per-asset limit) under tag `v16`.

3. **Collaborators restore weights after cloning** via:
   ```bash
   python3 scripts/download_checkpoints.py --hf-repo <your-username>/banglishbert-safeguard-v16
   ```

---

## Testing

Two test suites cover the system:

```bash
# 21 unit tests: hand-curated cases from the thesis brief + dataset
python -m tests.test_criticism            # rule-only, no model load
python -m tests.test_criticism --full     # also runs the full pipeline

# 72 stress tests: 60+ posts across Banglish, Bangla, English, code-mixed,
# sarcasm, rumor, defamation, capability insults, and edge cases
python -m tests.test_stress
```

The pass criterion for the stress suite is that the **action** is correct. Category and direction are reported but a mismatch still passes when the action is right and the (cat, sev) pair is reasonable.

---

## API reference

All endpoints return JSON. The model is loaded once at startup.

| Method | Path | Body | Returns |
|---|---|---|---|
| `GET`  | `/health`    | — | `{status, model_id, policy_id, device}` |
| `GET`  | `/actions`   | — | list of all valid action strings |
| `GET`  | `/policy`    | — | full policy rules as JSON |
| `POST` | `/classify`  | `{"text": str, "include_rewrite": bool}` | one `PipelineResponse` |
| `POST` | `/batch`     | `{"texts": [str, ...]}` (max 200) | list of `PipelineResponse` |

Open `http://127.0.0.1:8000/docs` after `uvicorn` is up for the interactive Swagger UI.

---

## Policy engine

`configs/policy.yaml` is a flat list of `when` → `action` rules, evaluated top-to-bottom, first match wins. The rule shape is:

```yaml
- when:
    category: Constructive_Criticism   # or "any"
    severity_le: 2                     # numeric comparison
    target: service                    # person | institution | service | none | any
    criticism_direction: constructive  # optional
  action: allow
  reason: "Constructive feedback on a service; freedom of expression."
```

Defaults follow the thesis brief:

- Constructive criticism of a service → `allow`
- Constructive criticism of a person → `suggest_rewrite` (the line between criticism and attack)
- Destructive criticism of a person → **`escalate` always** (freedom-of-expression guards do not apply to personal attacks)
- Destructive criticism of an institution → `hold_for_review`
- `Defamation_Risk` with severity ≥ 2 → `escalate`
- `Rumor_Misinfo` → `reduce_visibility` or `hold_for_review`
- `Harmful_Criticism_or_Abuse` → `escalate` (must come before the destructive+target fallback)
- High severity (≥ 4) of anything → `escalate`
- Default → `allow`

Editing the policy is a config change, not a code change. `python -m src.show_results` will pick up the new policy on the next pipeline load.

---

## Limitations & known issues

- **English-only posts** are rare in the training corpus (≈ 2 % after dedup) and metrics for them have higher variance. Report per-language accuracy before relying on the model for English-only moderation.
- **Emoji + heavy code-mixing** posts above ~128 tokens are truncated at inference. Mean post length is 76 chars, so this is rare in practice, but a real feed should chunk long posts first.
- **Class-prior shift** is a hack to make a small-data head usable. With more data, the shift should be re-tuned or removed.
- **The cat head is softmax-then-prior**, not Bayesian. It does not return calibrated probabilities. Use `category_confidence` as a *ranking* signal, not a probability.
- **Two thresholds only**: `sev_threshold = 0.60` is hard-coded. Sweep it on a held-out set when more labeled data is available.
- **The policy engine has no explainability beyond `action_reason`** — the matched rule. For a moderator audit trail, log the rule ID too (small change in `policy.py`).
- **No multi-turn context.** Each post is classified in isolation. Threads, replies, and quote-posts are not modeled.

---

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 1 | Category + severity classifier with 5-class cleaned labels | **done** (v16, 97.6 % per-class) |
| 1b | Constructive-vs-destructive criticism module | **done** (this repo) |
| 2 | Reputation-risk score across a user/post history | next |
| 2 | Moderator dashboard with review queues | next |
| 2 | Real-time stream consumer + alerts | next |
| 3 | Human-in-the-loop active-learning relabeling of disagreements | planned |
| 3 | Multi-lingual extension (Hindi, Urdu code-mix) | stretch |

---

## Thesis context

- **Title:** *AI-Powered Reputation-Aware Moderation System for University Digital Communities*
- **Phase-1 brief:** `PRD.md` (the source of truth for label scheme, success criteria, and the analysis order)
- **Original brief (PDF/DOCX):** `university_social_media_safeguard_thesis_brief-1.docx`
- **Final report:** `reports/FINAL_REPORT.md`
- **Per-phase reports:** `reports/v15_*.md`, `reports/v16_*.md`

All headline numbers in this README come from `results/encoder_v16_cv.csv` (5-fold × 2-seed) and the unit + stress test suites. The terminal-friendly summary is at `python -m src.show_results`.

---

## Citation

If you use this work in academic research, please cite the thesis:

```bibtex
@thesis{mahfuz2026safeguard,
  title  = {AI-Powered Reputation-Aware Moderation System for University Digital Communities},
  author = {Mahfuz, <Your Name>},
  year   = {2026},
  school = {<Your University>},
  type   = {{B.Sc./M.Sc.} Thesis, Department of <Your Department>}
}
```

---

## License

This repository is released for **academic use** as part of the cited thesis. The underlying `csebuetnlp/banglishbert` model is governed by its own license on the Hugging Face Hub. Please consult both before any non-academic reuse.
