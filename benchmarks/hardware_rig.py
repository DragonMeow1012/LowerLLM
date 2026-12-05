"""Kernel-grade Hardware Balloon, WDDM VRAM + RAM + NVMe Disk I/O Supervisor,
GGUF Tensor Inspector, and SSE Streaming Benchmark Client for Qwen4-35B-A3B."""
from __future__ import annotations

from collections import defaultdict
import ctypes
from ctypes import wintypes
import gc
import http.client
import json
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
import psutil
import torch

GiB = 1024 ** 3
MiB = 1024 ** 2

# ---------------------------------------------------------------------------
# 1. Exact GGUF Header & Tensor Byte Reader (Zero RAM Load)
# ---------------------------------------------------------------------------
GGUF_VALUE_TYPES = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}
GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    29: "IQ1_M", 30: "BF16",
}


def _r_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _r_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _r_str(f) -> str:
    n = _r_u64(f)
    return f.read(n).decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int):
    if vtype == 8:
        s = _r_str(f)
        return s if len(s) < 256 else f"<str:{len(s)}>"
    if vtype == 9:
        atype = _r_u32(f)
        alen = _r_u64(f)
        if alen <= 64 and atype in GGUF_VALUE_TYPES:
            fmt, sz = GGUF_VALUE_TYPES[atype]
            return [struct.unpack("<" + fmt, f.read(sz))[0] for _ in range(alen)]
        for _ in range(alen):
            _skip_or_read_val(f, atype)
        return f"<arr:{alen}>"
    fmt, sz = GGUF_VALUE_TYPES[vtype]
    return struct.unpack("<" + fmt, f.read(sz))[0]


def inspect_gguf_file(path: Path) -> tuple[dict, list[tuple[str, list[int], str, int]]]:
    file_sz = path.stat().st_size
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"Not GGUF: {magic!r}"
        _ver = _r_u32(f)
        n_tensors = _r_u64(f)
        n_kv = _r_u64(f)
        kvs = {}
        for _ in range(n_kv):
            k = _r_str(f)
            vt = _r_u32(f)
            kvs[k] = _skip_or_read_val(f, vt)
        raw_t = []
        for _ in range(n_tensors):
            name = _r_str(f)
            nd = _r_u32(f)
            dims = [_r_u64(f) for _ in range(nd)]
            ttype = _r_u32(f)
            off = _r_u64(f)
            raw_t.append((name, dims, GGML_TYPE_NAMES.get(ttype, f"T{ttype}"), off))
        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_base = ((pos + align - 1) // align) * align

    raw_t_sorted = sorted(raw_t, key=lambda x: x[3])
    sized = []
    for idx, (name, dims, tname, off) in enumerate(raw_t_sorted):
        next_off = raw_t_sorted[idx + 1][3] if idx + 1 < len(raw_t_sorted) else (file_sz - data_base)
        sized.append((name, dims, tname, max(0, next_off - off)))
    return kvs, sized


# ---------------------------------------------------------------------------
# 2. Windows WDDM Per-Process Dedicated & Shared GPU Memory Query
# ---------------------------------------------------------------------------
class LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class D3DKMT_OPENADAPTERFROMLUID(ctypes.Structure):
    _fields_ = [("AdapterLuid", LUID), ("hAdapter", wintypes.UINT)]


class D3DKMT_CLOSEADAPTER(ctypes.Structure):
    _fields_ = [("hAdapter", wintypes.UINT)]


class D3DKMT_QUERYVIDEOMEMORYINFO(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hAdapter", wintypes.UINT),
        ("MemorySegmentGroup", ctypes.c_uint),
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("PhysicalAdapterIndex", wintypes.UINT),
    ]


def _find_nvidia_luid() -> LUID | None:
    try:
        dxgi = ctypes.windll.dxgi
        CreateDXGIFactory1 = dxgi.CreateDXGIFactory1
        IID_IDXGIFactory1 = (ctypes.c_byte * 16)(
            0x78, 0xAE, 0x0A, 0x77, 0x6F, 0xF2, 0xBA, 0x4D,
            0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87,
        )
        factory = ctypes.c_void_p()
        if CreateDXGIFactory1(ctypes.byref(IID_IDXGIFactory1), ctypes.byref(factory)) != 0:
            return None

        class DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", wintypes.UINT),
                ("DeviceId", wintypes.UINT),
                ("SubSysId", wintypes.UINT),
                ("Revision", wintypes.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", LUID),
                ("Flags", wintypes.UINT),
            ]

        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        EnumAdapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))(vtbl[12])
        idx = 0
        while True:
            adapter = ctypes.c_void_p()
            if EnumAdapters1(factory, idx, ctypes.byref(adapter)) != 0:
                break
            avtbl = ctypes.cast(ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            GetDesc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(avtbl[10])
            desc = DXGI_ADAPTER_DESC1()
            if GetDesc1(adapter, ctypes.byref(desc)) == 0 and desc.VendorId == 0x10DE:
                return desc.AdapterLuid
            idx += 1
    except Exception:
        return None
    return None


_NV_LUID = _find_nvidia_luid()


def query_pid_wddm_vram_gib(pid: int) -> tuple[float, float]:
    """Return (dedicated_vram_gib, shared_vram_gib) for `pid` via WDDM D3DKMT."""
    if _NV_LUID is None:
        return 0.0, 0.0
    gdi32 = ctypes.windll.gdi32
    kernel32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h_proc:
        return 0.0, 0.0
    try:
        oa = D3DKMT_OPENADAPTERFROMLUID(AdapterLuid=_NV_LUID, hAdapter=0)
        if gdi32.D3DKMTOpenAdapterFromLuid(ctypes.byref(oa)) != 0:
            return 0.0, 0.0
        try:
            ded_q = D3DKMT_QUERYVIDEOMEMORYINFO(hProcess=h_proc, hAdapter=oa.hAdapter, MemorySegmentGroup=0)
            shr_q = D3DKMT_QUERYVIDEOMEMORYINFO(hProcess=h_proc, hAdapter=oa.hAdapter, MemorySegmentGroup=1)
            gdi32.D3DKMTQueryVideoMemoryInfo(ctypes.byref(ded_q))
            gdi32.D3DKMTQueryVideoMemoryInfo(ctypes.byref(shr_q))
            return ded_q.CurrentUsage / GiB, shr_q.CurrentUsage / GiB
        finally:
            ca = D3DKMT_CLOSEADAPTER(hAdapter=oa.hAdapter)
            gdi32.D3DKMTCloseAdapter(ctypes.byref(ca))
    finally:
        kernel32.CloseHandle(h_proc)


def nvidia_smi_mib() -> tuple[int, int, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    t, u, f = [int(x.strip()) for x in out.split(",")]
    return t, u, f


# ---------------------------------------------------------------------------
# 3. Real Dual Hardware Balloon (Locks Free VRAM + Available Physical RAM)
# ---------------------------------------------------------------------------
class DualHardwareBalloon:
    """Occupies GPU VRAM + Incompressible Physical RAM so ONLY `(target_free_vram_gib, target_avail_ram_gib)` remain."""

    def __init__(self, target_free_vram_gib: float, target_avail_ram_gib: float):
        self.target_free_vram_gib = target_free_vram_gib
        self.target_avail_ram_gib = target_avail_ram_gib
        self._gpu_blocks: list[torch.Tensor] = []
        self._ram_blocks: list[bytearray] = []
        self.locked_info: dict = {}

    def __enter__(self) -> "DualHardwareBalloon":
        torch.cuda.init()
        # 1. Lock GPU VRAM
        for _ in range(8):
            total_m, used_m, free_m = nvidia_smi_mib()
            excess_mib = free_m - int(self.target_free_vram_gib * 1024)
            if excess_mib <= 48:
                break
            alloc_bytes = int((excess_mib - 24) * MiB)
            if alloc_bytes > 0:
                t = torch.empty((alloc_bytes,), dtype=torch.uint8, device="cuda:0")
                t.fill_(0x5A)
                torch.cuda.synchronize()
                self._gpu_blocks.append(t)

        # 2. Lock Physical Host RAM with incompressible pseudo-random bytes
        seed_chunk = bytearray(os.urandom(16 * MiB))
        while True:
            avail = psutil.virtual_memory().available
            excess = avail - int(self.target_avail_ram_gib * GiB)
            if excess <= 96 * MiB:
                break
            step = min(excess - 48 * MiB, 512 * MiB)
            if step <= 0:
                break
            reps = max(1, int(step // (16 * MiB)))
            blk = bytearray(reps * 16 * MiB)
            for r in range(reps):
                off = r * 16 * MiB
                blk[off : off + 16 * MiB] = seed_chunk
                blk[off] = (r + len(self._ram_blocks)) & 0xFF
            self._ram_blocks.append(blk)

        t_m, u_m, f_m = nvidia_smi_mib()
        vm = psutil.virtual_memory()
        self.locked_info = {
            "gpu_total_mib": t_m,
            "gpu_used_mib": u_m,
            "gpu_free_mib": f_m,
            "gpu_free_gib": round(f_m / 1024, 3),
            "ram_total_gib": round(vm.total / GiB, 2),
            "ram_avail_gib": round(vm.available / GiB, 2),
            "ram_balloon_gib": round(sum(len(b) for b in self._ram_blocks) / GiB, 2),
        }
        return self

    def status(self) -> dict:
        _, u_m, f_m = nvidia_smi_mib()
        vm = psutil.virtual_memory()
        return {
            "gpu_free_gib": round(f_m / 1024, 3),
            "gpu_used_gib": round(u_m / 1024, 3),
            "ram_avail_gib": round(vm.available / GiB, 2),
            "ram_used_pct": vm.percent,
        }

    def __exit__(self, *exc) -> None:
        self._gpu_blocks.clear()
        self._ram_blocks.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4. Process Supervisor & Streaming Benchmark Runner
# ---------------------------------------------------------------------------
class ServerSupervisor:
    def __init__(self, cmd: list[str], log_path: Path, max_ded_vram_gib: float = 16.0):
        self.cmd = cmd
        self.log_path = log_path
        self.max_ded_vram_gib = max_ded_vram_gib
        self.proc: subprocess.Popen | None = None
        self._lf = None
        self.peaks = {
            "pid_dedicated_gib": 0.0,
            "pid_shared_gib": 0.0,
            "working_set_gib": 0.0,
            "private_commit_gib": 0.0,
        }

    def __enter__(self) -> "ServerSupervisor":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lf = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=self._lf, stderr=self._lf)
        return self

    def sample(self) -> dict:
        if self.proc is None:
            return self.peaks
        rc = self.proc.poll()
        if rc is not None:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1800:]
            raise RuntimeError(f"llama-server exited early (rc={rc}):\n{tail}")
        try:
            p = psutil.Process(self.proc.pid)
            mi = p.memory_info()
            ws = mi.rss / GiB
            pc = getattr(mi, "private", mi.vms) / GiB
            ded, shr = query_pid_wddm_vram_gib(self.proc.pid)
            self.peaks["working_set_gib"] = max(self.peaks["working_set_gib"], round(ws, 3))
            self.peaks["private_commit_gib"] = max(self.peaks["private_commit_gib"], round(pc, 3))
            self.peaks["pid_dedicated_gib"] = max(self.peaks["pid_dedicated_gib"], round(ded, 3))
            self.peaks["pid_shared_gib"] = max(self.peaks["pid_shared_gib"], round(shr, 3))
            if ded > self.max_ded_vram_gib:
                raise RuntimeError(f"Dedicated VRAM {ded:.3f} GiB exceeded cap {self.max_ded_vram_gib:.3f} GiB!")
        except psutil.NoSuchProcess:
            pass
        return dict(self.peaks)

    def wait_ready(self, port: int, timeout_s: float = 180.0) -> float:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            self.sample()
            try:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                conn.request("GET", "/health")
                r = conn.getresponse()
                conn.close()
                if r.status == 200:
                    self.sample()
                    return round(time.perf_counter() - t0, 2)
            except Exception:
                pass
            time.sleep(0.25)
        raise TimeoutError("Timed out waiting for llama-server /health")

    def __exit__(self, *exc) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except Exception:
                self.proc.kill()
        if self._lf:
            self._lf.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stream_bench_call(
    sup: ServerSupervisor,
    port: int,
    messages: list[dict],
    *,
    max_tokens: int = 180,
    enable_thinking: bool = False,
    cache_prompt: bool = True,
) -> dict:
    sup.sample()
    d0 = psutil.disk_io_counters()
    req = {
        "model": "qwen4-35b",
        "messages": messages,
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": cache_prompt,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    t0 = time.perf_counter()
    ttft = None
    d_ttft = None
    chunks: list[str] = []
    reasoning: list[str] = []
    timings: dict = {}
    usage: dict = {}

    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(req, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}: {res.read(2048)!r}")
        tok_idx = 0
        for line in res:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            timings.update(ev.get("timings") or {})
            usage.update(ev.get("usage") or {})
            for ch in ev.get("choices", []):
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                if rc:
                    reasoning.append(rc)
                if cc or rc:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        d_ttft = psutil.disk_io_counters()
                    tok_idx += 1
                    if tok_idx % 12 == 0:
                        sup.sample()
                if cc:
                    chunks.append(cc)
    finally:
        conn.close()

    sup.sample()
    d1 = psutil.disk_io_counters()
    wall = time.perf_counter() - t0
    pred_n = timings.get("predicted_n") or usage.get("completion_tokens") or len(chunks)
    pred_ms = timings.get("predicted_ms") or 0.0
    dec_tps = (pred_n * 1000.0 / pred_ms) if pred_ms > 0 else 0.0
    nvme_tot_gib = (d1.read_bytes - d0.read_bytes) / GiB
    nvme_dec_mib = ((d1.read_bytes - d_ttft.read_bytes) / MiB) if d_ttft else 0.0
    return {
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n") or 0,
        "cached_tokens": timings.get("cache_n", 0),
        "completion_tokens": pred_n,
        "ttft_s": round(ttft or wall, 3),
        "wall_s": round(wall, 3),
        "prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 2),
        "decode_tok_s": round(dec_tps, 2),
        "nvme_read_gib": round(nvme_tot_gib, 3),
        "nvme_decode_mib_per_tok": round(nvme_dec_mib / max(1, pred_n), 2),
        "reasoning_len": len("".join(reasoning)),
        "reply": "".join(chunks).strip(),
    }
