"""Inspect exact tensor buckets and layer types of Qwen4-35B-A3B (UD-Q3_K_XL & UD-IQ2_XXS & MTP)."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from hardware_rig import inspect_gguf_file, MiB, GiB

ROOT = Path(__file__).resolve().parents[1]
MDIR = ROOT / "models" / "qwen4_35b"


def summarize_gguf(label: str, path: Path) -> None:
    print(f"\n================ {label}: {path.name} ({path.stat().st_size / GiB:.3f} GiB) ================")
    kvs, sized = inspect_gguf_file(path)
    interesting = {
        k: v for k, v in kvs.items()
        if any(w in k for w in ["arch", "block", "head", "embd", "expert", "ssm", "ple", "nextn", "full_attention", "split"])
    }
    print("Metadata:", interesting)
    buckets = defaultdict(int)
    layer_non_exp = defaultdict(int)
    layer_kinds = {}

    for name, dims, tname, sz in sized:
        if "per_layer" in name or "ple." in name:
            buckets["ple_engram"] += sz
        elif "_exps" in name:
            buckets["routed_experts"] += sz
        elif name.startswith("token_embd"):
            buckets["token_embd"] += sz
        elif name.startswith("output"):
            buckets["output_head"] += sz
        else:
            buckets["non_expert_trunk"] += sz
            if name.startswith("blk."):
                lid = int(name.split(".")[1])
                layer_non_exp[lid] += sz
                if "ssm_" in name:
                    layer_kinds[lid] = "DeltaNet_Linear"
                elif "attn_q" in name or "indexer" in name:
                    layer_kinds[lid] = "QSA_SparseAttn"

    for k, v in sorted(buckets.items(), key=lambda x: -x[1]):
        print(f"  {k:22s}: {v / MiB:9.2f} MiB ({v / GiB:6.3f} GiB)")

    if layer_non_exp:
        qsa_layers = sorted(k for k, v in layer_kinds.items() if v == "QSA_SparseAttn")
        lin_layers = sorted(k for k, v in layer_kinds.items() if v == "DeltaNet_Linear")
        other_layers = sorted(set(layer_non_exp) - set(qsa_layers) - set(lin_layers))
        print(f"  Layers total={len(layer_non_exp)} | Linear(DeltaNet)={lin_layers} | QSA(SparseAttn)={qsa_layers} | Extra/MTP={other_layers}")
        for sample_l in sorted(set([0, 1, 2, 3, max(layer_non_exp)]))[:6]:
            if sample_l in layer_non_exp:
                print(f"    blk.{sample_l:2d} ({layer_kinds.get(sample_l, 'MTP/Other'):15s}) non-expert = {layer_non_exp[sample_l]/MiB:6.2f} MiB")


def main() -> None:
    targets = [
        ("Q3_SHARD1", MDIR / "UD-Q3_K_XL" / "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
        ("Q3_SHARD2", MDIR / "UD-Q3_K_XL" / "Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf"),
        ("IQ2_SHARD1", MDIR / "UD-IQ2_XXS" / "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"),
        ("MTP_Q8", MDIR / "MTP" / "mtp-Qwen4-35B-A3B-Q8_0.gguf"),
    ]
    for label, p in targets:
        if p.exists():
            summarize_gguf(label, p)


if __name__ == "__main__":
    main()
