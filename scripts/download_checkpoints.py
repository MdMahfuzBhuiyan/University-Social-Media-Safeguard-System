"""Download or verify the 10 fine-tuned BanglishBERT v16 checkpoint weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "banglishbert_v12"

CHECKPOINT_FILES = [f"heads_f{fold}_s{seed}.bin" for fold in range(5) for seed in range(2)]
TOKENIZER_FILES = ["cat2id.json", "tokenizer.json", "tokenizer_config.json"]


def verify_local_checkpoints(model_dir: Path, strict: bool = False) -> int:
    """Report presence and file sizes of expected checkpoints in model_dir."""
    print(f"Checking model directory: {model_dir}")
    missing_ckpts = []
    total_bytes = 0

    for fname in CHECKPOINT_FILES:
        fpath = model_dir / fname
        if fpath.exists():
            size = fpath.stat().st_size
            total_bytes += size
            print(f"  [OK]      {fname:<22} ({size / (1024 * 1024):.1f} MB)")
        else:
            missing_ckpts.append(fname)
            print(f"  [MISSING] {fname}")

    missing_meta = []
    for fname in TOKENIZER_FILES:
        fpath = model_dir / fname
        if fpath.exists():
            print(f"  [OK]      {fname}")
        else:
            missing_meta.append(fname)
            print(f"  [MISSING] {fname}")

    present = len(CHECKPOINT_FILES) - len(missing_ckpts)
    print(
        f"\nSummary: {present}/{len(CHECKPOINT_FILES)} ensemble checkpoints present "
        f"({total_bytes / (1024 ** 3):.2f} GB), "
        f"{len(TOKENIZER_FILES) - len(missing_meta)}/{len(TOKENIZER_FILES)} metadata/tokenizer files present."
    )

    if strict and (missing_ckpts or missing_meta):
        return 1
    return 0


def download_from_hf(hf_repo: str, model_dir: Path, revision: str | None = None, force: bool = False) -> None:
    """Download checkpoint files from a Hugging Face Hub repository."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required for --hf-repo. Install with `pip install huggingface-hub`."
        ) from exc

    model_dir.mkdir(parents=True, exist_ok=True)
    for fname in CHECKPOINT_FILES + TOKENIZER_FILES:
        dest = model_dir / fname
        if dest.exists() and not force:
            print(f"[SKIP] {fname} already exists (use --force to overwrite)")
            continue
        print(f"[HF]   Downloading {fname} from {hf_repo}...")
        try:
            hf_hub_download(
                repo_id=hf_repo,
                filename=fname,
                revision=revision,
                local_dir=str(model_dir),
                force_download=force,
            )
        except Exception as err:
            if fname in TOKENIZER_FILES and dest.exists():
                continue
            print(f"[WARN] Failed to download {fname}: {err}", file=sys.stderr)


def download_from_url(base_url: str, model_dir: Path, force: bool = False) -> None:
    """Download checkpoint files from a base HTTP/HTTPS URL (e.g., GitHub Releases assets)."""
    base = base_url.rstrip("/")
    model_dir.mkdir(parents=True, exist_ok=True)
    for fname in CHECKPOINT_FILES:
        dest = model_dir / fname
        if dest.exists() and not force:
            print(f"[SKIP] {fname} already exists (use --force to overwrite)")
            continue
        url = f"{base}/{fname}"
        print(f"[HTTP] Downloading {url} -> {dest}...")
        urllib.request.urlretrieve(url, dest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download or verify the 10 BanglishBERT v16 fine-tuned checkpoints (~4.2 GB)."
    )
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Target model directory")
    parser.add_argument("--hf-repo", type=str, help="Hugging Face Hub repo ID (e.g. username/banglishbert-safeguard-v16)")
    parser.add_argument("--revision", type=str, default=None, help="Optional HF branch/tag/commit")
    parser.add_argument(
        "--release-base-url",
        type=str,
        help="Base URL hosting heads_f*_s*.bin assets (e.g. https://github.com/<user>/<repo>/releases/download/v16)",
    )
    parser.add_argument("--verify", action="store_true", help="Verify local checkpoint files")
    parser.add_argument("--strict", action="store_true", help="With --verify, exit non-zero if any file is missing")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    if args.hf_repo and args.release_base_url:
        print("Specify either --hf-repo or --release-base-url, not both.", file=sys.stderr)
        return 2

    if args.hf_repo:
        download_from_hf(args.hf_repo, args.model_dir, revision=args.revision, force=args.force)
        return verify_local_checkpoints(args.model_dir, strict=args.strict)

    if args.release_base_url:
        download_from_url(args.release_base_url, args.model_dir, force=args.force)
        return verify_local_checkpoints(args.model_dir, strict=args.strict)

    return verify_local_checkpoints(args.model_dir, strict=args.strict)


if __name__ == "__main__":
    sys.exit(main())
