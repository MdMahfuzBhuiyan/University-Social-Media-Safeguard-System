"""Run reproducible classical ML baselines (TF-IDF + LR / LinearSVC) with 5-fold CV."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "train_v16.yaml"


def load_config(config_path: Path) -> dict:
    """Load YAML experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_models(seed: int) -> dict[str, tuple]:
    """Construct baseline pipelines for category and severity classification."""
    def make_lr() -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])

    def make_svm() -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True)),
            ("clf", LinearSVC(random_state=seed)),
        ])

    return {
        "TF-IDF + LogisticRegression": make_lr,
        "TF-IDF + LinearSVC": make_svm,
    }


def evaluate_baselines(cfg: dict, output_csv: Path) -> pd.DataFrame:
    """Run stratified k-fold CV for all classical baselines and write results CSV."""
    corpus_path = REPO_ROOT / cfg["data"]["corpus_path"]
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    df = pd.read_parquet(corpus_path)
    cat_col = cfg["data"].get("category_column", "category")
    sev_col = cfg["data"].get("severity_column", "severity")
    sev_thresh = int(cfg["data"].get("severity_harmful_threshold", 2))

    texts = df["text"].astype(str).tolist()
    categories = sorted(df[cat_col].unique())
    cat2id = {c: i for i, c in enumerate(categories)}
    y_cat = np.array([cat2id[c] for c in df[cat_col]], dtype=np.int64)
    y_sev = (df[sev_col].astype(int).to_numpy() >= sev_thresh).astype(np.int64)

    seed = int(cfg["experiment"]["seed"])
    n_folds = int(cfg["training"]["n_folds"])
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    model_factories = build_models(seed)
    rows: list[dict] = []

    for model_name, factory in model_factories.items():
        for fold, (tr_idx, va_idx) in enumerate(skf.split(texts, y_cat)):
            x_tr = [texts[i] for i in tr_idx]
            x_va = [texts[i] for i in va_idx]

            cat_pipe = factory()
            cat_pipe.fit(x_tr, y_cat[tr_idx])
            pred_cat = cat_pipe.predict(x_va)

            sev_pipe = factory()
            sev_pipe.fit(x_tr, y_sev[tr_idx])
            pred_sev = sev_pipe.predict(x_va)

            rows.append({
                "model": model_name,
                "fold": fold,
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                "cat_acc": float(accuracy_score(y_cat[va_idx], pred_cat)),
                "cat_macro_f1": float(f1_score(y_cat[va_idx], pred_cat, average="macro")),
                "sev_acc": float(accuracy_score(y_sev[va_idx], pred_sev)),
                "sev_macro_f1": float(f1_score(y_sev[va_idx], pred_sev, average="macro")),
            })

    res_df = pd.DataFrame(rows)
    summary = (
        res_df.groupby("model", as_index=False)[["cat_acc", "cat_macro_f1", "sev_acc", "sev_macro_f1"]]
        .mean()
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(output_csv, index=False)

    print(f"Corpus: {corpus_path.relative_to(REPO_ROOT)} ({len(df)} samples, {n_folds}-fold CV, seed={seed})")
    print("-" * 78)
    for _, row in summary.iterrows():
        print(
            f"{row['model']:<30} | "
            f"Cat Acc: {row['cat_acc'] * 100:5.2f}% (F1: {row['cat_macro_f1']:.4f}) | "
            f"Sev Acc: {row['sev_acc'] * 100:5.2f}% (F1: {row['sev_macro_f1']:.4f})"
        )
    print("-" * 78)
    print(f"Saved per-fold CV metrics to {output_csv.relative_to(REPO_ROOT)}")
    return res_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Run classical TF-IDF baselines on corpus_v17")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML config")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "classical_baselines_cv.csv",
        help="Path to write per-fold CSV results",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    evaluate_baselines(cfg, args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
