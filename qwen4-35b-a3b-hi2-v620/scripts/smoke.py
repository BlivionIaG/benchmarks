"""Text and vision smoke test against an OpenAI-compatible chat endpoint."""
import argparse, base64, json, struct, time, urllib.request, zlib


def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def chat(port, model, content, max_tokens=64):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
    return {"seconds": round(time.perf_counter() - t, 3), "text": d["choices"][0]["message"]["content"],
            "usage": d["usage"]}


ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
img = "data:image/png;base64," + base64.b64encode(png(448, 448, (220, 20, 20))).decode()
res = {
    "text": chat(a.port, a.model, "What is the capital of France? Answer in one word."),
    "vision": chat(a.port, a.model, [{"type": "image_url", "image_url": {"url": img}},
                                      {"type": "text", "text": "What single color fills this image? One word."}]),
}
json.dump(res, open(a.out, "w"), indent=2)
print(json.dumps(res, indent=2))
