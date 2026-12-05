"""High-speed downloader for Qwen4-35B-A3B dual GGUF shards + dedicated mmproj-F16.gguf."""
from __future__ import annotations
import argparse
import os
import shutil
import time
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "unsloth/Qwen4-35B-A3B-GGUF"

QUANT_MAP = {
    "BF16": [
        "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
        "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
        "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
    ],
    "UD-Q3_K_XL": [
        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
        "UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf",
    ],
    "UD-IQ3_XXS": [
        "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
    ],
    "UD-IQ2_XXS": [
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Download Qwen4-35B-A3B GGUF + mmproj-F16")
    ap.add_argument("--quant", choices=list(QUANT_MAP.keys()), default="UD-Q3_K_XL")
    ap.add_argument("--models-dir", type=Path, default=Path("./models/qwen4_35b"))
    args = ap.parse_args()

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    args.models_dir.mkdir(parents=True, exist_ok=True)

    for rel in QUANT_MAP[args.quant] + ["mmproj-F16.gguf"]:
        dst = args.models_dir / rel
        if dst.exists() and dst.stat().st_size > 500 * 1024 * 1024:
            print(f"[SKIP] {rel} ({dst.stat().st_size / 2**30:.2f} GiB)")
            continue
        print(f"[DOWNLOADING] {rel} ...")
        t0 = time.time()
        hf_hub_download(repo_id=REPO, filename=rel, local_dir=args.models_dir)
        shutil.rmtree(args.models_dir / ".cache", ignore_errors=True)
        dt = max(0.1, time.time() - t0)
        gib = dst.stat().st_size / 2**30
        print(f"[OK] {rel} ({gib:.2f} GiB) in {dt:.1f}s")


if __name__ == "__main__":
    main()
