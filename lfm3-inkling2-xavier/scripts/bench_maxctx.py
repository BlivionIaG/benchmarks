#!/usr/bin/env python3
"""Pure-stdlib concurrent context capacity probe over loopback HTTP for Xavier."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse


def system_snap() -> dict:
    out = subprocess.check_output(["sh", "-c", "free -m | awk '/Mem:/ {print $2, $3, $7}'"], text=True, timeout=4).strip().split()
    snap = {"total_mib": int(out[0]), "used_mib": int(out[1]), "avail_mib": int(out[2])}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("CmaFree:"):
                snap["cma_free_mib"] = round(int(line.split(":", 1)[1].strip().split()[0]) / 1024.0, 1)
    except Exception:
        pass
    return snap


def probe_concurrent_run(base_url: str, model: str, c: int, target_tokens: int) -> dict:
    u = urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 80
    prefix = u.path.rstrip("/")
    unit = "The quick scheduler balances experts across blocks while checking bounds.\n"
    prompt = f"[CTX_PROBE_c{c}_t{target_tokens}] " + (unit * max(1, (target_tokens - 80) // 13))

    def one(i: int) -> dict:
        conn = http.client.HTTPConnection(host, port, timeout=900)
        try:
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": f"[stream={i}] {prompt}\nReply DONE."}],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }).encode("utf-8")
            conn.request("POST", prefix + "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read().decode("utf-8", errors="replace")
            if r.status != 200:
                return {"ok": False, "status": r.status, "error": raw[:240]}
            d = json.loads(raw)
            usage = d.get("usage") or {}
            return {"ok": True, "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}
        except Exception as e:
            return {"ok": False, "status": 0, "error": repr(e)}
        finally:
            conn.close()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=c) as ex:
        res = list(ex.map(one, range(c)))
    wall = time.perf_counter() - t0
    ok = [x for x in res if x["ok"]]
    return {
        "c": c,
        "target_per_stream": target_tokens,
        "ok_count": len(ok),
        "wall_s": round(wall, 2),
        "prompt_tokens_avg": round(sum(x["prompt_tokens"] for x in ok) / len(ok), 1) if ok else 0,
        "aggregate_tokens": sum(x["prompt_tokens"] for x in ok),
        "errors": [x.get("error") for x in res if not x["ok"]][:2],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="bench")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--c1-tokens", default="32768,65536")
    ap.add_argument("--c4-tokens", default="16384,32768,65536")
    ap.add_argument("--c8-tokens", default="16384,32768")
    args = ap.parse_args()

    results = {"arm": args.arm, "idle_ram": system_snap(), "probes": []}
    plan = [
        (1, [int(x) for x in args.c1_tokens.split(",")]),
        (4, [int(x) for x in args.c4_tokens.split(",")]),
        (8, [int(x) for x in args.c8_tokens.split(",")]),
    ]
    for c, lengths in plan:
        for L in lengths:
            r = probe_concurrent_run(args.url, args.model, c, L)
            r["ram_after"] = system_snap()
            results["probes"].append(r)
            print(f"[maxctx] {args.arm} c={c} target={L}: ok={r['ok_count']}/{c} avg_toks={r['prompt_tokens_avg']} agg={r['aggregate_tokens']} ram_used={r['ram_after']['used_mib']}MiB", flush=True)
            if r["ok_count"] < c:
                break
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
