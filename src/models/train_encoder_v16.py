"""v16 model: 5-class head, trained on cleaned corpus_v17.parquet.
Same architecture as v15, but on cleaner labels.
Reads experimental configuration from configs/train_v16.yaml by default.
"""
from __future__ import annotations
import argparse
import sys
import time
from collections import Counter
from pathlib import Path
import yaml

try:
    sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO / "configs" / "train_v16.yaml"


def load_config(config_path: Path | str | None = None) -> dict:
    """Load training hyperparameters and paths from YAML config."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


_CFG = load_config()
CORPUS = REPO / _CFG.get("data", {}).get("corpus_path", "data/processed/corpus_v17.parquet")
MODELS = REPO / _CFG.get("outputs", {}).get("checkpoint_dir", "models/banglishbert_v16")
RES = REPO / _CFG.get("outputs", {}).get("cv_csv", "results/encoder_v16_cv.csv")
REPORT = REPO / _CFG.get("outputs", {}).get("cv_report", "reports/v16_cv.md")

MODEL_NAME = _CFG.get("model", {}).get("backbone", "csebuetnlp/banglishbert")
SEED = int(_CFG.get("experiment", {}).get("seed", 42))
N_FOLDS = int(_CFG.get("training", {}).get("n_folds", 5))
N_SEEDS = int(_CFG.get("training", {}).get("n_seeds", 2))
EPOCHS = int(_CFG.get("training", {}).get("epochs", 6))
LR = float(_CFG.get("training", {}).get("learning_rate", 2e-5))
WEIGHT_DECAY = float(_CFG.get("training", {}).get("weight_decay", 0.01))
WARMUP_RATIO = float(_CFG.get("training", {}).get("warmup_ratio", 0.1))
MAX_LEN = int(_CFG.get("model", {}).get("max_length", 96))
DROPOUT = float(_CFG.get("model", {}).get("dropout", 0.2))
BATCH_SIZE = int(_CFG.get("training", {}).get("batch_size", 16))
EVAL_BATCH = int(_CFG.get("training", {}).get("eval_batch_size", 32))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _clean(s: str) -> str:
    import unicodedata
    if not isinstance(s, str): return ""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("‌", "").replace("﻿", "")
    s = s.replace("[URL]", " ").replace("[USER]", " ")
    return " ".join(s.split()).strip()


class TxtDataset(Dataset):
    def __init__(self, texts, cat, sev, tok, max_len=96):
        self.texts, self.cat, self.sev, self.tok, self.max_len = texts, cat, sev, tok, max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(self.texts[i], truncation=True, padding="max_length",
                       max_length=self.max_len, return_tensors="pt")
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["cat"] = torch.tensor(int(self.cat[i]), dtype=torch.long)
        item["sev"] = torch.tensor(int(self.sev[i]), dtype=torch.float)
        return item


class MultiTaskModel(nn.Module):
    def __init__(self, name: str, n_cat: int, dropout: float = 0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(name)
        h = self.bert.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.cat_head = nn.Linear(h, n_cat)
        self.sev_head = nn.Linear(h + n_cat, 1)

    def forward(self, input_ids, attention_mask, token_type_ids=None, **kw):
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None: kw["token_type_ids"] = token_type_ids
        out = self.bert(**kw)
        cls = self.drop(out.last_hidden_state[:, 0])
        cat_l = self.cat_head(cls)
        sev_l = self.sev_head(torch.cat([cls, cat_l.detach()], dim=-1))
        return cat_l, sev_l.squeeze(-1)


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    RES.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(CORPUS).reset_index(drop=True)
    df["text"] = df["text"].astype(str).map(_clean)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    cat_col = "category"
    sev_col = "severity"
    cat2id = {c: i for i, c in enumerate(sorted(df[cat_col].unique()))}
    n_cat = len(cat2id)

    y_cat = df[cat_col].map(cat2id).astype(int).to_numpy()
    y_sev = (df[sev_col].clip(0, 2).astype(int) >= 2).astype(int).to_numpy()
    texts = df["text"].tolist()

    print(f"v16-CV: rows={len(df)}  cat2id={cat2id}", flush=True)
    print(f"sev dist: {Counter(y_sev.tolist())}", flush=True)
    print(f"cat dist: {Counter(y_cat.tolist())}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    fold_results = []
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(df)), y_cat)):
        print(f"\n=== fold {fold} ===", flush=True)
        tr_texts = [texts[i] for i in tr_idx]
        tr_cat = y_cat[tr_idx]
        tr_sev = y_sev[tr_idx]
        va_texts = [texts[i] for i in va_idx]
        va_cat = y_cat[va_idx]
        va_sev = y_sev[va_idx]

        tr_ds = TxtDataset(tr_texts, tr_cat, tr_sev, tok, MAX_LEN)
        va_ds = TxtDataset(va_texts, va_cat, va_sev, tok, MAX_LEN)
        tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        va_loader = DataLoader(va_ds, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)

        seed_cats, seed_sevs = [], []
        for seed in range(N_SEEDS):
            torch.manual_seed(SEED + fold * 10 + seed)
            np.random.seed(SEED + fold * 10 + seed)
            model = MultiTaskModel(MODEL_NAME, n_cat, dropout=DROPOUT).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            n_steps = len(tr_loader) * EPOCHS
            sch = get_cosine_schedule_with_warmup(opt, int(n_steps * WARMUP_RATIO), n_steps)
            ce = nn.CrossEntropyLoss()
            bce = nn.BCEWithLogitsLoss()

            best_cat, best_sev = 0.0, 0.0
            for ep in range(EPOCHS):
                model.train()
                t0 = time.perf_counter()
                for batch in tr_loader:
                    ids = batch["input_ids"].to(DEVICE)
                    am = batch["attention_mask"].to(DEVICE)
                    tt = batch.get("token_type_ids", None)
                    if tt is not None: tt = tt.to(DEVICE)
                    cat_y = batch["cat"].to(DEVICE)
                    sev_y = batch["sev"].long().to(DEVICE)
                    cat_l, sev_l = model(ids, am, tt)
                    loss = ce(cat_l, cat_y) + bce(sev_l, sev_y.float())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    sch.step()
                model.eval()
                preds_cat, preds_sev, gold_cat, gold_sev = [], [], [], []
                with torch.no_grad():
                    for batch in va_loader:
                        ids = batch["input_ids"].to(DEVICE)
                        am = batch["attention_mask"].to(DEVICE)
                        tt = batch.get("token_type_ids", None)
                        if tt is not None: tt = tt.to(DEVICE)
                        cat_l, sev_l = model(ids, am, tt)
                        preds_cat.extend(cat_l.argmax(-1).cpu().tolist())
                        preds_sev.extend((sev_l > 0).long().cpu().tolist())
                        gold_cat.extend(batch["cat"].tolist())
                        gold_sev.extend(batch["sev"].long().tolist())
                cat_a = accuracy_score(gold_cat, preds_cat)
                sev_a = accuracy_score(gold_sev, preds_sev)
                if cat_a + sev_a > best_cat + best_sev:
                    best_cat, best_sev = cat_a, sev_a
                    head_path = MODELS / f"head_f{fold}_s{seed}.bin"
                    torch.save(model.state_dict(), head_path)
                dt = time.perf_counter() - t0
                print(f"  f{fold} s{seed} e{ep+1}/{EPOCHS} ({dt:.0f}s) cat={cat_a:.3f} sev={sev_a:.3f}", flush=True)
            seed_cats.append(best_cat)
            seed_sevs.append(best_sev)
            print(f"  f{fold} s{seed} best: cat={best_cat:.3f} sev={best_sev:.3f}", flush=True)

        fold_cat = float(np.mean(seed_cats))
        fold_sev = float(np.mean(seed_sevs))
        fold_results.append((fold, fold_cat, fold_sev))
        print(f"  fold {fold} seed-mean: cat={fold_cat:.3f} sev={fold_sev:.3f}", flush=True)

    print(f"\n=== v16 CV SUMMARY ===", flush=True)
    print(f"fold,cat_acc,sev_acc", flush=True)
    for f, c, s in fold_results:
        print(f"{f},{c:.4f},{s:.4f}", flush=True)
    mean_cat = float(np.mean([c for _, c, _ in fold_results]))
    mean_sev = float(np.mean([s for _, _, s in fold_results]))
    print(f"MEAN,{mean_cat:.4f},{mean_sev:.4f}", flush=True)

    with open(RES, "w", encoding="utf-8") as f:
        f.write("fold,cat_acc,sev_acc\n")
        for fold, c, s in fold_results:
            f.write(f"{fold},{c:.4f},{s:.4f}\n")
        f.write(f"MEAN,{mean_cat:.4f},{mean_sev:.4f}\n")

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("# v16 Cross-Validation Report (5-class, cleaned labels)\n\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d')}\n")
        f.write(f"**Corpus:** corpus_v17.parquet ({len(df)} rows, {n_cat} classes)\n")
        f.write(f"**Folds:** {N_FOLDS} × {N_SEEDS} seeds = {N_FOLDS * N_SEEDS} heads\n")
        f.write(f"**Epochs:** {EPOCHS}, batch={BATCH_SIZE}, lr={LR}\n")
        f.write(f"**Device:** {DEVICE}\n\n")
        f.write("## Per-fold results\n\n")
        f.write("| Fold | Cat Acc | Sev Acc |\n|---|---|---|\n")
        for f_, c, s in fold_results:
            f.write(f"| {f_} | {c:.4f} | {s:.4f} |\n")
        f.write(f"| **Mean** | **{mean_cat:.4f}** | **{mean_sev:.4f}** |\n\n")
        f.write("## Category distribution\n\n")
        f.write("| Category | Count |\n|---|---|\n")
        for k, v in df[cat_col].value_counts().items():
            f.write(f"| {k} | {v} |\n")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train v16 BanglishBERT multi-task CV ensemble.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to YAML training config.")
    args = parser.parse_args()
    if args.config != str(DEFAULT_CONFIG):
        cfg = load_config(args.config)
        CORPUS = REPO / cfg.get("data", {}).get("corpus_path", "data/processed/corpus_v17.parquet")
        MODELS = REPO / cfg.get("outputs", {}).get("checkpoint_dir", "models/banglishbert_v16")
        RES = REPO / cfg.get("outputs", {}).get("cv_csv", "results/encoder_v16_cv.csv")
        REPORT = REPO / cfg.get("outputs", {}).get("cv_report", "reports/v16_cv.md")
        MODEL_NAME = cfg.get("model", {}).get("backbone", MODEL_NAME)
        SEED = int(cfg.get("experiment", {}).get("seed", SEED))
        N_FOLDS = int(cfg.get("training", {}).get("n_folds", N_FOLDS))
        N_SEEDS = int(cfg.get("training", {}).get("n_seeds", N_SEEDS))
        EPOCHS = int(cfg.get("training", {}).get("epochs", EPOCHS))
        LR = float(cfg.get("training", {}).get("learning_rate", LR))
        WEIGHT_DECAY = float(cfg.get("training", {}).get("weight_decay", WEIGHT_DECAY))
        WARMUP_RATIO = float(cfg.get("training", {}).get("warmup_ratio", WARMUP_RATIO))
        MAX_LEN = int(cfg.get("model", {}).get("max_length", MAX_LEN))
        DROPOUT = float(cfg.get("model", {}).get("dropout", DROPOUT))
        BATCH_SIZE = int(cfg.get("training", {}).get("batch_size", BATCH_SIZE))
        EVAL_BATCH = int(cfg.get("training", {}).get("eval_batch_size", EVAL_BATCH))
    sys.exit(main())
