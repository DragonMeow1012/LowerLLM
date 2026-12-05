"""Cross-machine Low-VRAM Benchmark Runner for Qwen4-35B-A3B.

Automatically detects host hardware specs (CPU, RAM, GPU PCIe, SSD) and whichever
quantizations (`UD-IQ2_XXS`, `UD-IQ3_XXS`, `UD-Q3_K_XL`) are present under `--models-dir`,
runs standardized 6.7K prefill + code/chat decode + 8-digit math checks, and prints
ready-to-paste Markdown table rows for README.md and docs/BENCHMARKS_ZH.md!
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import psutil

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from hardware_rig import ServerSupervisor, free_port, nvidia_smi_mib, stream_bench_call  # noqa: E402


def collect_machine_specs() -> dict:
    phys = psutil.cpu_count(logical=False) or 0
    logical = psutil.cpu_count(logical=True) or 0
    ram_gib = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    cpu_name = platform.processor()
    gpu_info = "Unknown GPU"
    try:
        gpu_info = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except Exception:
        pass
    if os.name == "nt":
        try:
            c_out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                capture_output=True, text=True, timeout=8,
            ).stdout.strip()
            if c_out:
                cpu_name = c_out
        except Exception:
            pass
    return {
        "cpu": f"{cpu_name} ({phys}C / {logical}T)",
        "ram_total_gib": f"{ram_gib} GiB",
        "gpu_pcie": gpu_info,
        "os": f"{platform.system()} {platform.release()}",
    }


def find_llama_server(explicit: Path | None) -> Path:
    if explicit and explicit.exists():
        return explicit.resolve()
    env_bin = os.environ.get("LOWERLLM_LLAMA_SERVER")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin).resolve()
    exe = "llama-server.exe" if os.name == "nt" else "llama-server"
    for folder in [ROOT / "bin_qwen4", ROOT / "bin", ROOT / "tools" / "llama.cpp"]:
        if folder.exists():
            hits = sorted(folder.rglob(exe))
            if hits:
                return hits[-1].resolve()
    w = shutil.which(exe)
    if w:
        return Path(w).resolve()
    raise FileNotFoundError(f"Cannot find {exe}. Run examples/qwen4_35b/upgrade_llama_cpp.py or pass --llama-server.")


def auto_threads() -> tuple[int, int]:
    phys = psutil.cpu_count(logical=False) or 6
    logical = psutil.cpu_count(logical=True) or 12
    t_dec = max(4, min(phys, int(logical * 0.75)))
    t_bat = max(t_dec, int(logical * 0.90))
    return t_dec, t_bat


def build_long_technical_prompt() -> str:
    sections = []
    for idx in range(1, 19):
        if idx == 6:
            sections.append(
                f"=== Section {idx}: L40s Multi-GPU Throughput Results ===\n"
                "On NVIDIA L40s GPUs running 70B-scale models at batch size 32:\n"
                "- Baseline BF16 (4 GPUs): 60.3 TPS/GPU (1.00x speedup)\n"
                "- Non-uniform 2.37-bit GSQ: 329.2 TPS/GPU (5.46x speedup)\n"
                "- Uniform 2.13-bit GSQ: 374.0 TPS/GPU (6.20x speedup)\n"
            )
        elif idx == 14:
            sections.append(
                f"=== Section {idx}: Memory Footprint Formula ===\n"
                "For a sparse index block with `N_blocks = 1,048,576` entries where each entry stores "
                "`16` bytes of quantized state plus a fixed header table of `8,192` bytes, "
                "total exact byte size is `1,048,576 * 16 + 8,192` bytes. "
                "In noise ablation (Appendix L.5), all noise distributions match variance `pi^2 / 6`.\n"
            )
        else:
            sections.append(
                f"=== Section {idx}: Background & Systems Notes ===\n"
                + (
                    "Modern hybrid Mixture-of-Experts architectures decouple parameter capacity from per-token FLOPs "
                    "by combining recurrent linear-attention states (such as Gated DeltaNet) with sparse global KV "
                    "indexers and SSD-backed n-gram lookup tables under memory-mapped virtual address spaces. " * 7
                )
            )
    doc = "\n\n".join(sections)
    return (
        f"{doc}\n\n"
        "請根據上方技術文件簡潔精確回答三個問題：\n"
        "1. Uniform 2.13-bit GSQ 在 L40s 上的 TPS/GPU 與加速倍率？\n"
        "2. 雜訊消融實驗對齊的變異數常數？\n"
        "3. Section 14 公式 `1,048,576 * 16 + 8,192` 的精確整數結果？"
    )


def build_configs(mdir: Path) -> list[tuple[str, Path, list[str]]]:
    iq2 = mdir / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
    iq3 = mdir / "UD-IQ3_XXS" / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
    q3 = mdir / "UD-Q3_K_XL" / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
    return [
        (
            "1_UltraFloor_IQ2 (退20層)",
            iq2,
            ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "1024", "-ub", "512", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|4|5|6|8|9|10|12|13|14|16|17|18|20|21|22|24|25|26|40)\..*)=CPU"],
        ),
        (
            "1A_Extreme_IQ2_ub512 (省顯存)",
            iq2,
            ["-c", "16384", "-ctk", "q4_0", "-ctv", "q4_0", "-b", "1024", "-ub", "512", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"],
        ),
        (
            "2_Extreme_IQ2_ub2048 (全速)",
            iq2,
            ["-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "4096", "-ub", "2048", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"],
        ),
        (
            "3_GoldenLite_IQ3_ub1024",
            iq3,
            ["-c", "24576", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "2048", "-ub", "1024", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU"],
        ),
        (
            "4_Golden_Q3_ub2048 (32K)",
            q3,
            ["-c", "32768", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "4096", "-ub", "2048", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU"],
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run standardized low-VRAM benchmarks & emit Markdown table rows")
    ap.add_argument("--llama-server", type=Path, default=None)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models" / "qwen4_35b")
    ap.add_argument("--out-json", type=Path, default=THIS_DIR / "results" / "local_machine_bench.json")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--threads-batch", type=int, default=0)
    args = ap.parse_args()

    specs = collect_machine_specs()
    srv = find_llama_server(args.llama_server)
    t_dec, t_bat = auto_threads()
    if args.threads > 0:
        t_dec = args.threads
    if args.threads_batch > 0:
        t_bat = args.threads_batch

    q_doc = build_long_technical_prompt()
    log_dir = THIS_DIR / "logs"
    summary: dict = {"machine_specs": specs, "threads": {"decode": t_dec, "batch": t_bat}, "tiers": {}}
    md_rows: list[str] = []

    active_cfgs = [(n, mp, ex) for (n, mp, ex) in build_configs(args.models_dir) if mp.exists()]
    if not active_cfgs:
        raise FileNotFoundError(f"No downloaded Qwen4 models found in {args.models_dir}!")

    print(f"[Host Specs] {specs}")
    print(f"[LowerLLM Bench] Server={srv} | Threads={t_dec}/{t_bat} | Found {len(active_cfgs)} testable tier(s)")
    for name, mp, extra in active_cfgs:
        _, base_used, _ = nvidia_smi_mib()
        port = free_port()
        cmd = [
            str(srv), "--model", str(mp), "--alias", "qwen4-35b",
            "--host", "127.0.0.1", "--port", str(port),
            "--flash-attn", "on",
            "--threads", str(t_dec), "--threads-batch", str(t_bat), "--parallel", "1",
            "-ngl", "99", "--cpu-moe", "--load-mode", "mmap", "--lazy-mode", "on",
            *extra, "--fit", "off", "--cache-ram", "2048", "--no-warmup", "--reasoning", "off", "--no-reasoning-preserve",
        ]
        safe_tag = name.split()[0]
        with ServerSupervisor(cmd, log_dir / f"bench_{safe_tag}.log") as sup:
            sup.wait_ready(port)
            _, boot_used, _ = nvidia_smi_mib()
            _ = stream_bench_call(sup, port, [{"role": "user", "content": "寫一個 Python 泡沫排序函式。"}], max_tokens=120)
            r_code = stream_bench_call(
                sup, port,
                [{"role": "user", "content": "請寫一個完整的 Python LRU Cache 類別（使用 OrderedDict，含 get 與 put 型別標註與範例）。"}],
                max_tokens=220, cache_prompt=False,
            )
            r_doc = stream_bench_call(sup, port, [{"role": "user", "content": q_doc}], max_tokens=260, cache_prompt=False)
            _, peak_used, _ = nvidia_smi_mib()
            pk = sup.sample()

        idle_mib = max(0, boot_used - base_used)
        peak_mib = max(idle_mib, peak_used - base_used)
        peak_gib = peak_mib / 1024
        math_ok = ("16,785,408" in r_doc["reply"]) or ("16785408" in r_doc["reply"])
        row = (
            f"| **{name}** | `{idle_mib} MiB` | **`{peak_mib} MiB` (`{peak_gib:.2f} GiB`)** | "
            f"`{pk['working_set_gib']:.2f} GiB` | **`{r_doc['prompt_tok_s']:.1f} tok/s`** (`{r_doc['ttft_s']:.2f}s`) | "
            f"**`{r_doc['decode_tok_s']:.1f} tok/s`** | `{r_code['decode_tok_s']:.1f} tok/s` | {'✅' if math_ok else '❌'} |"
        )
        md_rows.append(row)
        print(row, flush=True)
        summary["tiers"][name] = {
            "vram_idle_delta_mib": idle_mib,
            "vram_peak_delta_mib": peak_mib,
            "vram_peak_delta_gib": round(peak_gib, 3),
            "ws_ram_gib": pk["working_set_gib"],
            "private_commit_gib": pk["private_commit_gib"],
            "doc_6k": r_doc,
            "code_gen": r_code,
            "math_16785408_ok": math_ok,
        }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 主機規格摘要 ===")
    print(json.dumps(specs, ensure_ascii=False, indent=2))
    print("\n=== 可直接複製貼入 README.md / docs/BENCHMARKS_ZH.md 的 Markdown 表格列 ===")
    for r in md_rows:
        print(r)


if __name__ == "__main__":
    main()
