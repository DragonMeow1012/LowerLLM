"""Simple OpenAI-compatible smoke test for verifying local low-VRAM LLM speed & multimodal OCR."""
from __future__ import annotations
import argparse
import base64
import http.client
import io
import json
import time
from PIL import Image, ImageDraw


def make_test_png_data_url() -> str:
    im = Image.new("RGB", (560, 160), color=(22, 26, 34))
    draw = ImageDraw.Draw(im)
    draw.text((28, 40), "LowerLLM Vision Smoke Test", fill=(255, 215, 80))
    draw.text((28, 95), "Verification Code: 398,777,770", fill=(110, 255, 150))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def run_chat(host: str, port: int, alias: str, content: str | list[dict], max_tokens: int = 160) -> dict:
    req = {
        "model": alias,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "timings_per_token": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    ttft = None
    chunks: list[str] = []
    timings: dict = {}

    conn = http.client.HTTPConnection(host, port, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(req, ensure_ascii=False).encode("utf-8"), {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}: {res.read(1024)!r}")
        for line in res:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            timings.update(ev.get("timings") or {})
            for ch in ev.get("choices", []):
                delta = (ch.get("delta") or {}).get("content") or ""
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(delta)
    finally:
        conn.close()

    pred_n = timings.get("predicted_n", len(chunks))
    pred_ms = timings.get("predicted_ms", 0.0)
    return {
        "ttft_s": round(ttft or (time.perf_counter() - t0), 3),
        "prompt_tok_s": round(timings.get("prompt_per_second", 0.0), 2),
        "decode_tok_s": round((pred_n * 1000.0 / pred_ms) if pred_ms > 0 else 0.0, 2),
        "reply": "".join(chunks).strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Smoke-test local low-VRAM llama-server throughput and vision")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--alias", default="lowerllm-bot")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()

    print("[1/2] Text generation throughput check ...", flush=True)
    r1 = run_chat(args.host, args.port, args.alias, "請用繁體中文簡短解釋為什麼稀疏 MoE 模型在低顯存電腦上比稠密模型更快（約 80 字）。")
    print(f"      TTFT={r1['ttft_s']}s | Prefill={r1['prompt_tok_s']} tok/s | Decode={r1['decode_tok_s']} tok/s")
    print(f"      Reply: {r1['reply']}\n")

    if not args.skip_vision:
        print("[2/2] Multimodal vision OCR check ...", flush=True)
        vis_content = [
            {"type": "image_url", "image_url": {"url": make_test_png_data_url()}},
            {"type": "text", "text": "請讀出這張圖片上的 Verification Code 數字。"},
        ]
        r2 = run_chat(args.host, args.port, args.alias, vis_content, max_tokens=80)
        print(f"      TTFT={r2['ttft_s']}s | Decode={r2['decode_tok_s']} tok/s")
        print(f"      Reply: {r2['reply']}")


if __name__ == "__main__":
    main()
