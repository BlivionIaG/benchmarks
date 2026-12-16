#!/usr/bin/env python3
"""Text, vision, and tool-call smoke test against a FLARE OpenAI-compatible endpoint."""
import argparse
import base64
import json
import struct
import time
import urllib.request
import zlib


def make_png(w: int, h: int, rgb: tuple[int, int, int]) -> bytes:
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t: bytes, d: bytes) -> bytes:
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def post_chat(base_url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    return {
        "seconds": round(time.perf_counter() - t0, 3),
        "text": msg.get("content"),
        "tool_calls": msg.get("tool_calls"),
        "finish_reason": d["choices"][0].get("finish_reason"),
        "usage": d.get("usage"),
        "timings": d.get("timings"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    img_red = "data:image/png;base64," + base64.b64encode(make_png(448, 448, (220, 20, 20))).decode()
    img_blue = "data:image/png;base64," + base64.b64encode(make_png(512, 512, (20, 60, 220))).decode()

    res = {
        "text": post_chat(
            a.base_url,
            {
                "model": a.model,
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
            },
        ),
        "vision_448_red": post_chat(
            a.base_url,
            {
                "model": a.model,
                "max_tokens": 128,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_red}},
                            {"type": "text", "text": "What single color fills this image? Answer in one word."},
                        ],
                    }
                ],
            },
        ),
        "vision_512_blue": post_chat(
            a.base_url,
            {
                "model": a.model,
                "max_tokens": 256,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img_blue}},
                            {"type": "text", "text": "What single color fills this image? Answer in one word."},
                        ],
                    }
                ],
            },
        ),
        "tool_call": post_chat(
            a.base_url,
            {
                "model": a.model,
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Get the current weather in Paris using the get_weather tool."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Return weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
            },
        ),
    }
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: {kk: v[kk] for kk in ("seconds", "text", "finish_reason") if kk in v} for k, v in res.items()}, indent=2))


if __name__ == "__main__":
    main()
