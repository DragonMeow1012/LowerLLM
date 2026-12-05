"""Clean, standalone low-VRAM throughput & accuracy benchmark for Qwen4-35B-A3B."""
from __future__ import annotations
import json
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from hardware_rig import ServerSupervisor, free_port, nvidia_smi_mib, stream_bench_call  # noqa: E402

SERVER = ROOT / "tools" / "llama.cpp" / "b12977-win-cuda-13.5-x64" / "llama-server.exe"
MDIR = ROOT / "models" / "qwen4_35b"
MODEL_IQ2 = MDIR / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
MODEL_Q3 = MDIR / "UD-Q3_K_XL" / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
LOG_DIR = THIS_DIR / "logs"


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


CONFIGS = [
    (
        "1_UltraFloor_IQ2",
        MODEL_IQ2,
        ["-c", "16384", "-b", "1024", "-ub", "512", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|4|5|6|8|9|10|12|13|14|16|17|18|20|21|22|24|25|26|40)\..*)=CPU"],
    ),
    (
        "2_Extreme_IQ2_ub2048",
        MODEL_IQ2,
        ["-c", "16384", "-b", "4096", "-ub", "2048", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU"],
    ),
    (
        "3_Golden_Q3_ub2048",
        MODEL_Q3,
        ["-c", "32768", "-b", "4096", "-ub", "2048", "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|40)\..*)=CPU"],
    ),
]


def main() -> None:
    q_doc = build_long_technical_prompt()
    summary = {}
    for name, mp, extra in CONFIGS:
        _, base_used, _ = nvidia_smi_mib()
        port = free_port()
        cmd = [
            str(SERVER), "--model", str(mp), "--alias", "qwen4-35b",
            "--host", "127.0.0.1", "--port", str(port),
            "--flash-attn", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "--threads", "20", "--threads-batch", "28", "--parallel", "1",
            "-ngl", "99", "--cpu-moe", "--load-mode", "mmap", "--lazy-mode", "on",
            *extra, "--fit", "off", "--cache-ram", "2048", "--no-warmup", "--reasoning", "off", "--no-reasoning-preserve",
        ]
        with ServerSupervisor(cmd, LOG_DIR / f"bench_{name}.log") as sup:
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
            peak_delta = max(0, peak_used - base_used)
            print(
                f"[{name:22s}] VRAM={peak_delta} MiB ({peak_delta/1024:.2f} GiB) | WS_RAM={pk['working_set_gib']:.2f}G | "
                f"Prefill={r_doc['prompt_tok_s']:6.1f} t/s | Decode={r_doc['decode_tok_s']:5.1f} t/s",
                flush=True,
            )
            summary[name] = {
                "vram_idle_delta_mib": max(0, boot_used - base_used),
                "vram_peak_delta_mib": peak_delta,
                "vram_peak_delta_gib": round(peak_delta / 1024, 3),
                "ws_ram_gib": pk["working_set_gib"],
                "private_commit_gib": pk["private_commit_gib"],
                "doc_6k": r_doc,
                "code_gen": r_code,
            }

    out_p = THIS_DIR / "results" / "qwen4_35b_lowvram_bench.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
