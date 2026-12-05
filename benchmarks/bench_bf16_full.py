"""Benchmark Complete Unquantized BF16 (105.06 GiB, 3 shards) Qwen4-35B-A3B on Local Desktop:
1. Inspect exact BF16 tensor byte breakdown across all 3 shards.
2. Mode A (`BF16_4080S_FullCard`): Use full RTX 4080 SUPER 16GB VRAM capacity (all 40 BF16 trunk layers +
   output.weight + partial BF16 experts on GPU, `--lazy-mode on` for 38.15 GiB BF16 Engram on NVMe).
3. Mode B (`BF16_LowVRAM_4G`): Constrain VRAM <= 4.0 GiB (`--cpu-moe` + DeltaNet offload) for a direct
   apple-to-apple comparison against `UD-Q3_K_XL` (3.65 GiB VRAM) on identical 6.7K doc + code prompts!
"""
from __future__ import annotations

from collections import defaultdict
import json
import sys
import time
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))

from hardware_rig import (  # noqa: E402
    GiB,
    MiB,
    ServerSupervisor,
    free_port,
    inspect_gguf_file,
    nvidia_smi_mib,
    stream_bench_call,
)
from run_lowvram_bench import auto_threads, build_long_technical_prompt, find_llama_server  # noqa: E402

BF16_DIR = ROOT / "models" / "qwen4_35b" / "BF16"
SHARD1 = BF16_DIR / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
SHARD2 = BF16_DIR / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
SHARD3 = BF16_DIR / "Qwen4-35B-A3B-BF16-00003-of-00003.gguf"
LOG_DIR = THIS_DIR / "logs"


def inspect_bf16_shards() -> dict:
    buckets = defaultdict(int)
    for sp in [SHARD1, SHARD2, SHARD3]:
        _, sized = inspect_gguf_file(sp)
        for name, _dims, _tname, sz in sized:
            if "per_layer" in name or "ple." in name:
                buckets["ple_engram_bf16"] += sz
            elif "_exps" in name:
                buckets["routed_experts_bf16"] += sz
            elif name.startswith("token_embd"):
                buckets["token_embd_bf16"] += sz
            elif name.startswith("output"):
                buckets["output_head_bf16"] += sz
            else:
                buckets["non_expert_trunk_bf16"] += sz
    out = {k: round(v / GiB, 3) for k, v in sorted(buckets.items(), key=lambda x: -x[1])}
    out["total_gib"] = round(sum(buckets.values()) / GiB, 3)
    print("[BF16 EXACT TENSOR BREAKDOWN GiB]:", out, flush=True)
    return out


def run_bf16_mode(name: str, srv: Path, extra_args: list[str], t_dec: int, t_bat: int, q_doc: str) -> dict:
    _, base_used, _ = nvidia_smi_mib()
    port = free_port()
    cmd = [
        str(srv),
        "--model", str(SHARD1),
        "--alias", "qwen4-35b-bf16",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--flash-attn", "on",
        "--threads", str(t_dec),
        "--threads-batch", str(t_bat),
        "--parallel", "1",
        "-ngl", "99",
        "--load-mode", "mmap",
        "--lazy-mode", "on",
        *extra_args,
        "--fit", "off",
        "--cache-ram", "2048",
        "--no-warmup",
        "--reasoning", "off",
        "--no-reasoning-preserve",
    ]
    print(f"\n=== RUNNING {name} ===", flush=True)
    t_boot0 = time.perf_counter()
    with ServerSupervisor(cmd, LOG_DIR / f"bf16_{name}.log", max_ded_vram_gib=16.5) as sup:
        boot_s = sup.wait_ready(port, timeout_s=300.0)
        _, boot_used, _ = nvidia_smi_mib()
        print(f"  [{name}] Ready in {boot_s:.2f}s (Idle VRAM delta={max(0, boot_used - base_used)} MiB)", flush=True)

        # 1. Cold first-load latency check (short prompt — measures real first-turn mmap page-in delay!)
        r_cold = stream_bench_call(
            sup, port,
            [{"role": "user", "content": "寫一個 Python 泡沫排序函式並加上簡短註解。"}],
            max_tokens=90, cache_prompt=False,
        )
        print(
            f"  [{name}] Cold Short Turn: TTFT={r_cold['ttft_s']}s | Decode={r_cold['decode_tok_s']} t/s | "
            f"NVMe_Read={r_cold['nvme_read_gib']} GiB ({r_cold['nvme_decode_mib_per_tok']} MiB/tok)",
            flush=True,
        )

        # 2. Warm Code Gen (120 tokens so BF16 SSD paging finishes in reasonable wall time)
        r_code = stream_bench_call(
            sup, port,
            [{"role": "user", "content": "請寫一個完整的 Python LRU Cache 類別（使用 OrderedDict，含 get 與 put 型別標註與範例）。"}],
            max_tokens=140, cache_prompt=False,
        )
        print(
            f"  [{name}] Code Gen Turn  : TTFT={r_code['ttft_s']}s | Decode={r_code['decode_tok_s']} t/s | "
            f"NVMe_Read={r_code['nvme_read_gib']} GiB ({r_code['nvme_decode_mib_per_tok']} MiB/tok)",
            flush=True,
        )

        # 3. Standardized 6.7K-token Long Technical Document Prefill + 8-Digit Math
        r_doc = stream_bench_call(
            sup, port,
            [{"role": "user", "content": q_doc}],
            max_tokens=140, cache_prompt=False,
        )
        _, peak_used, _ = nvidia_smi_mib()
        pk = sup.sample()

    idle_mib = max(0, boot_used - base_used)
    peak_mib = max(idle_mib, peak_used - base_used)
    math_ok = ("16,785,408" in r_doc["reply"]) or ("16785408" in r_doc["reply"])
    print(
        f"  [{name} SUMMARY] Boot={boot_s}s | VRAM={idle_mib}->{peak_mib} MiB ({peak_mib/1024:.2f} GiB) | "
        f"WS_RAM={pk['working_set_gib']}G (Commit={pk['private_commit_gib']}G) | "
        f"6.7K_Prefill={r_doc['prompt_tok_s']} t/s (TTFT={r_doc['ttft_s']}s) | "
        f"DocDecode={r_doc['decode_tok_s']} t/s | CodeDecode={r_code['decode_tok_s']} t/s | "
        f"NVMe/tok={r_doc['nvme_decode_mib_per_tok']} MiB | MathOK={math_ok}",
        flush=True,
    )
    return {
        "boot_ready_s": boot_s,
        "vram_idle_delta_mib": idle_mib,
        "vram_peak_delta_mib": peak_mib,
        "vram_peak_delta_gib": round(peak_mib / 1024, 3),
        "ws_ram_gib": pk["working_set_gib"],
        "private_commit_gib": pk["private_commit_gib"],
        "cold_short_turn": r_cold,
        "code_gen": r_code,
        "doc_6k": r_doc,
        "math_16785408_ok": math_ok,
    }


def main() -> None:
    srv = find_llama_server(None)
    t_dec, t_bat = auto_threads()
    q_doc = build_long_technical_prompt()

    tensor_info = inspect_bf16_shards()
    results = {"bf16_tensor_breakdown_gib": tensor_info, "modes": {}}

    # Mode 1: Full RTX 4080S Card Capacity (All 40 BF16 trunk layers + BF16 output_head on GPU + ubatch=2048 op_offload!)
    results["modes"]["BF16_FullCard_4080S"] = run_bf16_mode(
        "BF16_FullCard_4080S",
        srv,
        [
            "-c", "16384", "-ctk", "bf16", "-ctv", "bf16",
            "-b", "4096", "-ub", "2048",
            "--cpu-moe",
            "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.40\..*)=CPU",
        ],
        t_dec, t_bat, q_doc,
    )

    # Mode 2: Constrained <= 4.0 GiB Low-VRAM Mode (offload 16 DeltaNet layers + q8_0 KV so pure BF16 fits under 4G VRAM!)
    results["modes"]["BF16_LowVRAM_4G"] = run_bf16_mode(
        "BF16_LowVRAM_4G",
        srv,
        [
            "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
            "-b", "1024", "-ub", "512",
            "--cpu-moe",
            "-ot", r"(per_layer_token_embd.*|token_embd\.weight|blk\.(0|2|4|5|6|8|9|10|12|13|14|16|17|18|20|21|40)\..*)=CPU",
        ],
        t_dec, t_bat, q_doc,
    )

    out_p = THIS_DIR / "results" / "qwen4_35b_bf16_unquantized_bench.json"
    out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
