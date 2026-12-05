"""Cross-platform launcher for Gemma-4-26B-A4B (`4g_15g` Golden & `3g_8g` Extreme profiles)."""
from __future__ import annotations
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
import psutil


def find_llama_server(bin_dir: Path) -> str:
    env_bin = os.environ.get("LOWERLLM_LLAMA_SERVER")
    if env_bin and Path(env_bin).exists():
        return env_bin
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    matches = list(bin_dir.rglob(exe_name)) if bin_dir.exists() else []
    if matches:
        return str(matches[0].resolve())
    which_bin = shutil.which(exe_name) or shutil.which("llama-server")
    if which_bin:
        return which_bin
    raise FileNotFoundError(f"Could not find {exe_name}. Place llama.cpp CUDA build (>= b10800) in {bin_dir} or PATH.")


def compute_cpu_threads() -> tuple[int, int]:
    phys = psutil.cpu_count(logical=False) or 8
    logical = psutil.cpu_count(logical=True) or phys
    decode_threads = max(4, min(phys, int(logical * 0.75)))
    batch_threads = max(decode_threads, int(logical * 0.90))
    return decode_threads, batch_threads


def main() -> None:
    ap = argparse.ArgumentParser(description="Start Gemma-4-26B-A4B Low-VRAM Multimodal Server")
    ap.add_argument("--profile", choices=["4g_15g", "3g_8g"], default="4g_15g")
    ap.add_argument("--bin-dir", type=Path, default=Path("./bin"))
    ap.add_argument("--models-dir", type=Path, default=Path("./models/gemma4_26b"))
    ap.add_argument("--slot-dir", type=Path, default=Path("./slot_cache_gemma4"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--alias", default="lowerllm-bot")
    args = ap.parse_args()

    server_bin = find_llama_server(args.bin_dir)
    model_path = (args.models_dir / "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf").resolve()
    mmproj_path = (args.models_dir / "mmproj-F16.gguf").resolve()
    if not model_path.exists() or not mmproj_path.exists():
        raise FileNotFoundError("Model files missing; run `python download_gemma4.py` first.")

    args.slot_dir.mkdir(parents=True, exist_ok=True)
    t_dec, t_bat = compute_cpu_threads()

    if args.profile == "4g_15g":
        ctx_size, batch_sz, ubatch_sz, kv_t = "40960", "4096", "2048", "q8_0"
        ot_rule = r"blk\.(0|1)\.(attn|ffn_(down|gate|up)\.).*=CPU"
        cache_ram = "2048"
    else:
        ctx_size, batch_sz, ubatch_sz, kv_t = "12288", "1024", "512", "q4_0"
        ot_rule = r"blk\.(0|1|2|3|4|6|7|8)\.(attn|ffn_(down|gate|up)\.).*=CPU"
        cache_ram = "1024"

    cmd = [
        server_bin,
        "--model", str(model_path),
        "--mmproj", str(mmproj_path),
        "--no-mmproj-offload",
        "--image-max-tokens", "512",
        "--alias", args.alias,
        "--host", args.host,
        "--port", str(args.port),
        "--ctx-size", ctx_size,
        "--flash-attn", "on",
        "-ctk", kv_t,
        "-ctv", kv_t,
        "--batch-size", batch_sz,
        "--ubatch-size", ubatch_sz,
        "--threads", str(t_dec),
        "--threads-batch", str(t_bat),
        "--parallel", "1",
        "-ngl", "99",
        "--cpu-moe",
        "-ot", ot_rule,
        "--load-mode", "mmap",
        "--fit", "off",
        "--slots",
        "--slot-save-path", str(args.slot_dir.resolve()),
        "--cache-ram", cache_ram,
        "--no-warmup",
        "--reasoning", "off",
    ]

    print(f"[LowerLLM] Starting Gemma-4-26B-A4B ({args.profile}) on http://{args.host}:{args.port}/v1")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
