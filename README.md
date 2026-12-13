# University Social Media Safeguard System

> A moderation-support research prototype for university-related posts in **Bangla**, **Banglish** (Romanized Bangla), and **English**.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-5.7-ffd21e)](https://huggingface.co/docs/transformers)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

This B.Sc. thesis project classifies university-related text posts and **recommends** one of six moderation actions: `allow`, `suggest_rewrite`, `warn_user`, `reduce_visibility`, `hold_for_review`, or `escalate`.

**The system does not apply those actions to a social-media platform.** An authorized human moderator should review the post and its context before any consequential decision.

---

## Table of contents

- [Why this exists](#why-this-exists)
- [What it does](#what-it-does)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [How to use the system](#how-to-use-the-system)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Data pipeline](#data-pipeline)
- [Model training](#model-training)
- [Testing](#testing)
- [API reference](#api-reference)
- [Policy engine](#policy-engine)
- [Limitations and known issues](#limitations-and-known-issues)
- [Roadmap](#roadmap)
- [Thesis context](#thesis-context)
- [Citation](#citation)
- [License and reuse](#license-and-reuse)

---

## Why this exists

University communities discuss teaching, services, administration, and campus life in Bangla, Banglish, English, and mixed-language text. A post may contain legitimate criticism, an insult, an unverified rumor, or an allegation about a person or institution. Short posts often lack the context needed to distinguish these reliably.

This project combines text classification and explicit rules to help moderators review such posts. It provides predicted attributes, an advisory action, and a reason. It cannot verify the truth of an allegation or replace a moderator's judgment.

---

## What it does

Given one text post, the pipeline returns:

| Output | Values or meaning |
|---|---|
| **Category** | `Benign`, `Constructive_Criticism`, `Harmful_Criticism_or_Abuse`, `Rumor_Misinfo`, or `Defamation_Risk` |
| **Binary severity** | 0 = **Non-harmful**; 1 = **Harmful** |
| **Target** | `person`, `institution`, `service`, or `none` |
| **Criticism direction** | `constructive`, `destructive`, `sarcastic`, or `neutral` |
| **Recommended action** | `allow`, `suggest_rewrite`, `warn_user`, `reduce_visibility`, `hold_for_review`, or `escalate` |
| **Reason** | Explanation returned by the policy engine |
| **Rewrite** | Optional rule-based suggestion |
| **Latency** | Processing time for that request, in milliseconds |

The current runtime and API display binary severity 0 as `Acceptable` for interface compatibility. In the **training labels**, severity 0 is more accurately called **Non-harmful** because it combines the original *Acceptable* and *Mild* annotations.

A rewrite is attempted only when the recommended action is `suggest_rewrite` or `warn_user`. The rewriter may return the original text when it finds no suitable change.

---

## Architecture

```text
Input post
    │
    ├──► Target detector ──────────────┐
    │                                  │
    ├──► Criticism-direction detector ─┤
    │                                  │
    └──► BanglishBERT encoder           │
              │                        │
              └──► 10 saved category   │
                   and severity head   │
                   pairs               │
                        │              │
                        ▼              │
                 Aggregated scores     │
                 + class-prior shift   │
                 + rule overrides ◄────┘
                        │
                        ▼
                YAML policy engine
                        │
                        ├──► Advisory action and reason
                        └──► Optional rule-based rewrite
```

**Training and runtime use different encoder arrangements.** The reported v16 cross-validation evaluates full fine-tuned checkpoints. The deployed pipeline loads one **public pretrained BanglishBERT encoder** and the task-head parameters from ten saved checkpoint files. It does not load the ten fine-tuned encoders for runtime inference. Therefore, the cross-validation accuracy below is **not** a direct accuracy measurement of the deployed assembly.

The local FastAPI wrapper exposes the pipeline. There is no direct Facebook or other social-media platform integration, automatic enforcement, persistent moderation database, or web-based moderator dashboard.

---

## Quick start

### 1. Prerequisites

- A Python environment compatible with [`requirements.txt`](requirements.txt)
- The public `csebuetnlp/banglishbert` model for neural inference
- Ten deployed checkpoint files for full neural inference
- Sufficient storage and memory for the model files

Some dependencies in `requirements.txt` have exact versions; others specify minimum versions. It is therefore not a fully locked environment.

### 2. Install

```bash
git clone https://github.com/MdMahfuzBhuiyan/University-Social-Media-Safeguard-System.git
cd University-Social-Media-Safeguard-System

python3 -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python3 -m pip install -r requirements.txt
```

### 3. Check the model files

The large `.bin` files are ignored by Git and are **not included in a normal clone**.

```bash
python3 scripts/download_checkpoints.py --verify
```

If you host the ten files in a Hugging Face model repository or as release assets, the repository includes a downloader:

```bash
python3 scripts/download_checkpoints.py --hf-repo YOUR_ORG/YOUR_MODEL_REPO

# Or:
python3 scripts/download_checkpoints.py \
  --release-base-url YOUR_RELEASE_ASSET_URL
```

This README does not claim that a verified public download URL for these project checkpoints is currently available.

The deployment directory is `models/banglishbert_v12/`. Its name is historical. The ten `heads_f*_s*.bin` files are copies of v16 checkpoint files; at runtime, the pipeline reads their **task-head parameters** and loads one shared public encoder separately.

### 4. Run the available checks

```bash
# Rule-only functional checks; no neural model load
python3 -m tests.test_criticism

# Full pipeline checks; requires model files and the public encoder
python3 -m tests.test_criticism --full
python3 -m tests.test_stress

# Additional multilingual regression cases
python3 -m tests.test_defamation_multilingual
```

---

## How to use the system

### A. As a Python library

```python
from src.criticism.pipeline import get_pipeline

pipeline = get_pipeline()
result = pipeline.analyze("Canteen er khabarer quality bhalo na")
print(result.to_dict())
```

`get_pipeline()` caches one pipeline instance within the process. The repository does not establish that sharing this instance across concurrent threads is safe for production.

### B. As a command-line application

```bash
python3 -m src.criticism.interactive
```

### C. As a local HTTP service

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs` for the interactive API documentation.

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Canteen er khabarer quality bhalo na"}'
```

The `/classify` request accepts 1–2,000 characters. `/batch` accepts up to 200 texts. The inference tokenizer truncates each text to **96 tokens**. The command-line interface does not enforce a 200-character limit.

### D. As a batch scorer in Python

```python
import json
from src.criticism.pipeline import get_pipeline

pipeline = get_pipeline()

with open("posts.jsonl", encoding="utf-8") as source:
    for line in source:
        text = json.loads(line)["text"]
        result = pipeline.analyze(text)
        print(json.dumps(result.to_dict(), ensure_ascii=False))
```

---

## Results

### v16 five-class cross-validation

The evaluated corpus contains **5,146 records** with mixed provenance. The saved v16 results are from **five stratified folds with two training seeds per fold**. Each fold value is the mean of its two checkpoint results.

| Fold | Category accuracy | Binary severity accuracy |
|---:|---:|---:|
| 0 | 91.94% | 91.41% |
| 1 | 92.91% | 91.16% |
| 2 | 91.93% | 89.07% |
| 3 | 91.25% | 91.21% |
| 4 | 93.34% | 91.69% |
| **Mean** | **92.28%** | **90.91%** |

Source: [`results/encoder_v16_cv.csv`](results/encoder_v16_cv.csv) and [`reports/v16_cv.md`](reports/v16_cv.md).

Checkpoint validation classifies severity with a **positive logit**, equivalent to a sigmoid probability **greater than 0.50**. The deployed pipeline instead averages its severity-head probabilities and uses **0.60**, a setting inherited from an earlier v12 holdout calibration. The 90.91% CV result is **not** a runtime accuracy result measured at 0.60.

### Retrospective raw-source holdout

A separate experiment excluded **182 raw-source comments** from training and used a different **frozen-encoder** setup.

| Task | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Category classification | 89 | 182 | **48.90%** |
| Binary severity classification | 111 | 182 | **60.99%** |

The labels were inherited from the prepared corpus rather than independently re-annotated. This is an internal retrospective holdout, **not** a newly collected external test dataset. Its model setup also differs from v16 checkpoint cross-validation, so the gap between these figures cannot be attributed to one cause.

### Other results that have different scopes

- A **97.6%** category score appears in the historical v15-versus-v16 comparison. It is a **same-text re-evaluation** using the earlier-label `corpus_v16.parquet`, not unseen-post accuracy.
- TF-IDF + Logistic Regression reached **85.74%** mean category accuracy and TF-IDF + LinearSVC reached **87.52%** in the saved five-fold classical baseline results on the 5,146-row corpus.
- There is no archived, same-split five-class result for a single-task BanglishBERT model or XLM-RoBERTa. This README makes no numerical superiority claim over either transformer baseline.
- The project summary reports approximately **160 ms per post on CPU**. A reproducible component-level timing record and latency distribution are not retained.

### Functional and moderation-action checks

- **21/21** hand-curated functional cases passed in the reported full-pipeline check.
- **72/72** hand-curated stress cases matched the expected **moderation action**.

The 72/72 pass rate measures expected actions on selected cases. It is **not** category accuracy, severity accuracy, or evidence of perfect generalization to new real-world posts.

---

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── Makefile
├── configs/
│   ├── policy.yaml
│   └── train_v16.yaml
├── data/
│   ├── raw/
│   │   └── dataset.csv
│   └── processed/
│       ├── corpus_v17.parquet
│       ├── synthetic_v7.parquet
│       └── processed.csv
├── models/
│   └── banglishbert_v12/
│       ├── cat2id.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── heads_f*_s*.bin          # large files; ignored by Git
├── scripts/
│   └── download_checkpoints.py
├── src/
│   ├── api/
│   │   └── app.py
│   ├── criticism/
│   │   ├── direction.py
│   │   ├── interactive.py
│   │   ├── lexicons.py
│   │   ├── pipeline.py
│   │   ├── policy.py
│   │   ├── rewriter.py
│   │   └── target.py
│   ├── models/
│   │   ├── deploy_v16.py
│   │   ├── generate_synthetic_v7.py
│   │   ├── run_baselines.py
│   │   └── train_encoder_v16.py
│   └── show_results.py
├── tests/
│   ├── test_criticism.py
│   ├── test_defamation_multilingual.py
│   └── test_stress.py
├── results/
│   ├── classical_baselines_cv.csv
│   ├── encoder_v16_cv.csv
│   └── phase_i_comparison.csv
└── reports/
    ├── v15_vs_v16_comparison.md
    ├── v16_cv.md
    ├── v16_label_cleanup.md
    └── ...
```

The diagram shows the main files, not every file in the repository. The `models/banglishbert_v12/*.bin` files exist in a configured local environment but are excluded from Git by `.gitignore`.

---

## Data pipeline

The project's initial collection contained **2,000** university-related social-media entries. The evaluated 5,146-record corpus contains:

| Subset | Records | Share | Interpretation |
|---|---:|---:|---|
| Raw texts retained from the initial collection | 1,358 | 26.4% | Collected text after cleaning and deduplication |
| Earlier curated or template-based records | 2,813 | 54.7% | Added during earlier preparation and augmentation |
| Reproducible v7 synthetic records | 975 | 18.9% | Generated from linguistic templates |
| **Total** | **5,146** | **100.0%** | Mixed-provenance evaluated corpus |

The 975 reproducible v7 records consist of **417 Rumor or Misinformation** and **558 Defamation Risk** examples. The final five-class counts are:

| Category | Records | Share |
|---|---:|---:|
| Harmful Criticism or Abuse | 1,279 | 24.85% |
| Constructive Criticism | 1,172 | 22.78% |
| Rumor or Misinformation | 1,070 | 20.79% |
| Defamation Risk | 925 | 17.98% |
| Benign | 700 | 13.60% |
| **Total** | **5,146** | **100.00%** |

The raw `data/raw/dataset.csv` is headerless. Read it with the column names `text`, `language`, `category`, and `severity`.

The original severity annotations have three groups: **Acceptable (0)**, **Mild (1)**, and **Harmful (2 or higher)**. Binary model training combines Acceptable and Mild into **Non-harmful (0)** and maps Harmful to **1**.

`src/models/generate_synthetic_v7.py` regenerates only the v7 synthetic subset. A standalone script that reconstructs the exact 5,146-row `corpus_v17.parquet` snapshot from every earlier source file is **not retained**. The tracked corpus and saved result CSVs support further analysis, but the original data preparation is not fully reproducible from a single command.

---

## Model training

The v16 experiment uses `csebuetnlp/banglishbert` with a five-class category head and a binary severity head. Its settings are in [`configs/train_v16.yaml`](configs/train_v16.yaml): five folds, two training seeds per fold, six epochs, batch size 16, maximum input length 96 tokens, and a learning rate of `2e-5`.

```bash
# Generate only the reproducible v7 synthetic subset
python3 -m src.models.generate_synthetic_v7

# Run the classical baselines
python3 -m src.models.run_baselines --config configs/train_v16.yaml

# Train v16 on the available corpus snapshot
python3 -m src.models.train_encoder_v16 --config configs/train_v16.yaml

# Copy checkpoint files to the inference directory
python3 -m src.models.deploy_v16 --config configs/train_v16.yaml
```

Training creates large checkpoint files that Git ignores. The deployment step copies ten checkpoint files to `models/banglishbert_v12/`. The runtime reads their task-head parameters and uses one shared public pretrained encoder.

The current Makefile's `env` and `synthetic` targets point to `src.data` modules that are not present in this repository. Use the direct v7 command above. The `baseline`, `train`, `deploy`, `test`, `test-full`, and `api` targets point to existing modules.

---

## Testing

```bash
# Functional cases without loading the neural model
python3 -m tests.test_criticism

# Functional cases with the complete pipeline
python3 -m tests.test_criticism --full

# Hand-curated moderation-action stress cases
python3 -m tests.test_stress

# Additional multilingual regression cases
python3 -m tests.test_defamation_multilingual
```

The stress-test pass criterion is the **expected moderation action**. An intermediate category prediction may differ while the action still matches. These tests are separate from the five-fold category and severity evaluation.

---

## API reference

The local FastAPI wrapper is in [`src/api/app.py`](src/api/app.py). It loads the pipeline for requests.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service, model, policy, and device status |
| `GET` | `/actions` | Available action names |
| `GET` | `/policy` | Loaded policy rules |
| `POST` | `/classify` | Classify one text |
| `POST` | `/batch` | Classify up to 200 texts |

Example:

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000

curl -X POST http://127.0.0.1:8000/classify \
  -H 'Content-Type: application/json' \
  -d '{"text":"Class er pore library te jabo."}'
```

`POST /classify` accepts a nonempty `text` of at most 2,000 characters and an optional `include_rewrite` flag. The batch endpoint accepts 1–200 nonempty texts. The model still truncates each text to 96 tokens.

The local API wrapper has not been established as a secure production moderation service. It has no built-in moderator authentication or platform enforcement.

---

## Policy engine

[`configs/policy.yaml`](configs/policy.yaml) stores ordered `when` → `action` rules. The first matching rule determines the **recommendation** and its reason.

```yaml
- when:
    category: Constructive_Criticism
    target: service
  action: allow
  reason: "Constructive feedback on a service; freedom of expression."
```

The actual result can depend on category, binary severity, target, criticism direction, and rule-based overrides. Do not assume that a category always maps to one fixed action. Editing the policy can change recommendations without retraining the classifier; changes should be tested before use.

---

## Limitations and known issues

- The evaluated corpus mixes collected raw text with curated, template-based, and synthetic records. Its cross-validation accuracy does not estimate accuracy on newly collected real posts.
- The separate 182-post raw-source holdout reported lower performance and used a different frozen-encoder setup.
- The saved full-checkpoint CV scores do not directly evaluate the deployed public-encoder-plus-heads assembly.
- Sarcasm, short or ambiguous text, inconsistent Banglish spelling, and missing conversation context can cause errors.
- Some classes rely heavily on curated or synthetic examples. Formal inter-annotator agreement was not measured.
- A 96-token limit can discard later parts of longer posts.
- `category_confidence` should not be treated as a calibrated probability.
- The runtime severity threshold is 0.60; v16 checkpoint CV used a 0.50-equivalent cut-off.
- The project does not verify factual allegations or determine legal liability.
- The local API has no built-in production authentication, moderation dashboard, or direct social-media integration.
- There is no archived same-split single-task BanglishBERT or XLM-RoBERTa result. The contribution of each model component cannot be inferred from an unrun comparison.

---

## Roadmap

| Goal | Status |
|---|---|
| Five-class category and binary severity prototype | Implemented |
| Target and criticism-direction detectors | Implemented |
| Advisory YAML policy and optional rule-based rewrite | Implemented |
| Independently collected, newly annotated real-world test set | Future work |
| Controlled single-task BanglishBERT and XLM-RoBERTa baselines | Future work |
| Authenticated moderator dashboard and review workflow | Future work |
| Direct platform integration | Future work |
| Broader context and longer-post handling | Future work |

“Implemented” describes available code. It does not imply production deployment or independently verified real-world accuracy.

---

## Thesis context

- **Project title:** *University Social Media Safeguard System*
- **Degree:** B.Sc. in Computer Science and Engineering
- **Institution:** University of Asia Pacific
- **Authors:** Mazida Hakim Anisha, Md. Mahfuz Bhuiyan, and Sathi Rani Das
- **Date:** December 2026

The LaTeX final report is the reference for the project's scope, evaluations, and limitations. Some older files in `reports/` document historical experiments with different datasets or model settings; their scores should not be compared as if they came from one common test.

---

## Citation

If you cite the project, use the actual thesis details:

```bibtex
@thesis{anisha2026universitysafeguard,
  title  = {University Social Media Safeguard System},
  author = {Anisha, Mazida Hakim and Bhuiyan, Md. Mahfuz and Das, Sathi Rani},
  year   = {2026},
  school = {University of Asia Pacific},
  type   = {B.Sc. Thesis, Department of Computer Science and Engineering}
}
```

---

## License and reuse

This repository does not currently contain a `LICENSE` file. Do not assume that the code, dataset, or model weights have an open-source license based on this README. The public BanglishBERT model and collected social-media content may have separate usage conditions.
