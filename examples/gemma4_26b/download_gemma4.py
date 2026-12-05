"""High-speed downloader for Gemma-4-26B-A4B (UD-Q3_K_M) + mmproj-F16.gguf."""
from __future__ import annotations
import argparse
import os
import shutil
import time
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "unsloth/gemma-4-26B-A4B-it-GGUF"
FILES = [
    ("gemma-4-26B-A4B-it-UD-Q3_K_M.gguf", 11_000_000_000),
    ("mmproj-F16.gguf", 1_000_000_000),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Gemma-4-26B-A4B + mmproj-F16")
    ap.add_argument("--models-dir", type=Path, default=Path("./models/gemma4_26b"))
    args = ap.parse_args()

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    args.models_dir.mkdir(parents=True, exist_ok=True)

    for filename, min_bytes in FILES:
        target = args.models_dir / filename
        if target.exists() and target.stat().st_size >= min_bytes:
            print(f"[SKIP] {filename} ({target.stat().st_size / (1024**3):.3f} GiB)")
            continue
        print(f"[DOWNLOADING] {REPO_ID} :: {filename} ...")
        t0 = time.time()
        hf_hub_download(repo_id=REPO_ID, filename=filename, local_dir=args.models_dir)
        shutil.rmtree(args.models_dir / ".cache", ignore_errors=True)
        dt = max(0.1, time.time() - t0)
        print(f"[OK] {filename} ({target.stat().st_size / (1024**3):.3f} GiB) in {dt:.1f}s")


if __name__ == "__main__":
    main()
