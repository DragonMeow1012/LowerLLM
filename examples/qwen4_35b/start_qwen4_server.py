"""Cross-platform launcher for Qwen4-35B-A3B with 3-tier VRAM/RAM/SSD offloading & boot warmup."""
from __future__ import annotations
import argparse
import http.client
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import psutil


def find_server_bin(bin_dir: Path) -> str:
    env_bin = os.environ.get("LOWERLLM_LLAMA_SERVER")
    if env_bin and Path(env_bin).exists():
        return env_bin
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    matches = list(bin_dir.rglob(exe)) if bin_dir.exists() else []
    if matches:
        return str(matches[0].resolve())
    w = shutil.which(exe)
    if w:
        return w
    raise FileNotFoundError(f"Could not find {exe} in {bin_dir} or PATH. Run upgrade_llama_cpp.py first.")


def calc_threads() -> tuple[int, int]:
    phys = psutil.cpu_count(logical=False) or 6
    logical = psutil.cpu_count(logical=True) or 12
    t_dec = max(4, min(phys, int(logical * 0.70)))
    t_bat = max(t_dec, int(logical * 0.85))
    return t_dec, t_bat


def wait_and_warmup(host: str, port: int, alias: str) -> None:
    connect_host = "127.0.0.1" if host == "0.0.0.0" else host
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 180:
        try:
            c = http.client.HTTPConnection(connect_host, port, timeout=2)
            c.request("GET", "/health")
            r = c.getresponse()
            c.close()
            if r.status == 200:
                break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("Timed out waiting for llama-server /health")

    print(f"[LowerLLM] /health OK ({time.perf_counter()-t0:.1f}s); running initial mmap warmup...", flush=True)
    tw = time.perf_counter()
    req = {
        "model": alias,
        "messages": [{"role": "user", "content": "系統啟動預熱檢查，請簡短回覆「系統已就緒」。"}],
        "temperature": 0.0,
        "max_tokens": 12,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    c = http.client.HTTPConnection(connect_host, port, timeout=120)
    c.request("POST", "/v1/chat/completions", json.dumps(req, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
    res = c.getresponse()
    body = json.loads(res.read())
    c.close()
    reply = body["choices"][0]["message"]["content"].strip()
    print(f"[LowerLLM] Warmup complete in {time.perf_counter()-tw:.1f}s -> {reply!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Start Qwen4-35B-A3B Low-VRAM Multimodal Server")
    ap.add_argument("--profile", choices=["golden_q3", "golden_iq3", "extreme_iq2_lowvram", "extreme_iq2_fast"], default="golden_q3")
    ap.add_argument("--bin-dir", type=Path, default=Path("./bin_qwen4"))
    ap.add_argument("--models-dir", type=Path, default=Path("./models/qwen4_35b"))
    ap.add_argument("--slot-dir", type=Path, default=Path("./slot_cache_qwen4"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--alias", default="lowerllm-bot")
    args = ap.parse_args()

    srv = find_server_bin(args.bin_dir)
    mmproj = (args.models_dir / "mmproj-F16.gguf").resolve()
    args.slot_dir.mkdir(parents=True, exist_ok=True)
    t_dec, t_bat = calc_threads()

    if args.profile == "golden_q3":
        model = args.models_dir / "UD-Q3_K_XL" / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
        ctx, b_sz, ub_sz, kv_t = "32768", "2048", "1024", "q8_0"
        ot = r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU"
    elif args.profile == "golden_iq3":
        model = args.models_dir / "UD-IQ3_XXS" / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
        ctx, b_sz, ub_sz, kv_t = "24576", "2048", "1024", "q8_0"
        ot = r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU"
    elif args.profile == "extreme_iq2_fast":
        model = args.models_dir / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
        ctx, b_sz, ub_sz, kv_t = "16384", "4096", "2048", "q8_0"
        ot = r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"
    else:
        model = args.models_dir / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
        ctx, b_sz, ub_sz, kv_t = "16384", "1024", "512", "q4_0"
        ot = r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"

    if not model.exists() or not mmproj.exists():
        raise FileNotFoundError(f"Missing {model} or {mmproj}; run download_qwen4.py first.")

    cmd = [
        srv,
        "--model", str(model.resolve()),
        "--mmproj", str(mmproj),
        "--no-mmproj-offload",
        "--image-max-tokens", "512",
        "--alias", args.alias,
        "--host", args.host,
        "--port", str(args.port),
        "--ctx-size", ctx,
        "--flash-attn", "on",
        "-ctk", kv_t,
        "-ctv", kv_t,
        "--batch-size", b_sz,
        "--ubatch-size", ub_sz,
        "--threads", str(t_dec),
        "--threads-batch", str(t_bat),
        "--parallel", "1",
        "-ngl", "99",
        "--cpu-moe",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        "-ot", ot,
        "--fit", "off",
        "--slots",
        "--slot-save-path", str(args.slot_dir.resolve()),
        "--cache-ram", "2048",
        "--no-warmup",
        "--reasoning", "off",
        "--no-reasoning-preserve",
    ]

    print(f"[LowerLLM] Starting Qwen4-35B-A3B ({args.profile}) on http://{args.host}:{args.port}/v1")
    proc = subprocess.Popen(cmd)
    try:
        wait_and_warmup(args.host, args.port, args.alias)
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    main()
