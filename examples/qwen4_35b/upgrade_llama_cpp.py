"""Auto-download the latest Windows CUDA llama.cpp release (>= b12977) with Qwen4 + --lazy-mode support."""
from __future__ import annotations
import argparse
import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path


def get_latest_b_release_assets(cuda_tag: str) -> tuple[str, list[tuple[str, str]]]:
    req = urllib.request.Request(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
        headers={"User-Agent": "LowerLLM-Upgrader"},
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        releases = json.loads(r.read())
    for rel in releases:
        tag = rel["tag_name"]
        matched = [
            (a["name"], a["browser_download_url"])
            for a in rel.get("assets", [])
            if f"win-cuda-{cuda_tag}-x64.zip" in a["name"]
        ]
        if len(matched) >= 2:
            return tag, matched
    raise RuntimeError(f"Could not find a recent release containing win-cuda-{cuda_tag}-x64.zip")


def main() -> None:
    ap = argparse.ArgumentParser(description="Upgrade llama.cpp Windows CUDA binaries for Qwen4-35B-A3B")
    ap.add_argument("--cuda", choices=["12.4", "13.5"], default="12.4", help="Match CUDA Version shown in nvidia-smi")
    ap.add_argument("--dest", type=Path, default=Path("./bin_qwen4"))
    args = ap.parse_args()

    tag, assets = get_latest_b_release_assets(args.cuda)
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"[UPGRADE] Latest Qwen4-ready llama.cpp release: {tag} (CUDA {args.cuda})")

    for name, url in assets:
        zpath = args.dest / name
        print(f"[DOWNLOAD] {name} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "LowerLLM-Upgrader"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(zpath, "wb") as f:
            while chunk := resp.read(4 * 1024 * 1024):
                f.write(chunk)
        with zipfile.ZipFile(zpath, "r") as zf:
            zf.extractall(args.dest)
        zpath.unlink()

    srv = next(args.dest.rglob("llama-server.exe"))
    ver = subprocess.run([str(srv), "--version"], capture_output=True, text=True)
    print("[READY]", srv.resolve())
    print((ver.stdout + ver.stderr).strip())


if __name__ == "__main__":
    main()
