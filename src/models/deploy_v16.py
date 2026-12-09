"""Deploy trained v16 head checkpoints into the inference directory (models/banglishbert_v12)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "train_v16.yaml"


def load_config(config_path: Path) -> dict:
    """Load YAML experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deploy_checkpoints(cfg: dict, dry_run: bool = False) -> int:
    """Copy head_f*_s*.bin from checkpoint_dir to deployed_dir as heads_f*_s*.bin and export cat2id.json."""
    src_dir = REPO_ROOT / cfg["outputs"]["checkpoint_dir"]
    dst_dir = REPO_ROOT / cfg["inference_calibration"]["deployed_dir"]
    corpus_path = REPO_ROOT / cfg["data"]["corpus_path"]

    if not src_dir.exists():
        print(f"Source checkpoint directory not found: {src_dir}", file=sys.stderr)
        print("Run `python -m src.models.train_encoder_v16` first.", file=sys.stderr)
        return 1

    src_ckpts = sorted(src_dir.glob("head_f*_s*.bin"))
    if not src_ckpts:
        print(f"No `head_f*_s*.bin` files found in {src_dir}", file=sys.stderr)
        return 1

    cat_col = cfg["data"].get("category_column", "category")
    if corpus_path.exists():
        df = pd.read_parquet(corpus_path, columns=[cat_col])
        categories = sorted(df[cat_col].unique())
        cat2id = {c: i for i, c in enumerate(categories)}
    else:
        cat2id = None

    print(f"Source:      {src_dir}")
    print(f"Destination: {dst_dir}")
    print(f"Checkpoints: {len(src_ckpts)} files")

    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)

    for ckpt in src_ckpts:
        # train_encoder_v16 saves `head_f{f}_s{s}.bin`; pipeline.py expects `heads_f{f}_s{s}.bin`
        target_name = ckpt.name.replace("head_", "heads_", 1)
        target_path = dst_dir / target_name
        print(f"  {ckpt.name} -> {target_path.relative_to(REPO_ROOT)}")
        if not dry_run:
            shutil.copy2(ckpt, target_path)

    if cat2id is not None:
        cat_file = dst_dir / "cat2id.json"
        print(f"  Exporting label map -> {cat_file.relative_to(REPO_ROOT)} ({len(cat2id)} classes)")
        if not dry_run:
            with open(cat_file, "w", encoding="utf-8") as f:
                json.dump(cat2id, f, indent=2, ensure_ascii=False)
                f.write("\n")

    if dry_run:
        print("Dry run complete; no files written.")
    else:
        print("Deployment complete.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy trained v16 head checkpoints for inference")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Print planned copies without writing files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    return deploy_checkpoints(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
