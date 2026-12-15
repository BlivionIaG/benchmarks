#!/usr/bin/env python3
"""Empirically measure & model maximum concurrent context tokens at c=1, 4, 8 on Spark 1 & Spark 2."""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path

import httpx


def remote_ram_mib(ssh_host: str) -> dict:
    if ssh_host in ("local", "localhost", "127.0.0.1"):
        out = subprocess.check_output(["sh", "-c", "free -m | awk '/Mem:/ {print $2, $3, $7}'"], text=True, timeout=4).strip().split()
        return {"total_mib": int(out[0]), "used_mib": int(out[1]), "avail_mib": int(out[2])}
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4",
        "-i", str(Path.home() / ".ssh/id_ed25519_ansible"), "-o", "IdentitiesOnly=yes",
        ssh_host, "free -m | awk '/Mem:/ {print $2, $3, $7}'"
    ]
    out = subprocess.check_output(cmd, text=True, timeout=6).strip().split()
    return {"total_mib": int(out[0]), "used_mib": int(out[1]), "avail_mib": int(out[2])}


async def probe_concurrent_run(url: str, model: str, c: int, target_tokens: int) -> dict:
    # Deterministic ~target_tokens prompt (approx 3.4 chars/tok; server reports exact prompt_tokens).
    # Repeat distinct lines so BPE merges cleanly near target length.
    unit = "The quick scheduler balances experts across blocks while checking bounds.\n"
    prompt = f"[CTX_PROBE_c{c}_t{target_tokens}] " + (unit * max(1, (target_tokens - 60) // 12))
    limits = httpx.Limits(max_connections=16)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0), limits=limits) as client:
        async def one(i: int):
            r = await client.post(
                f"{url}/v1/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"[stream={i}] {prompt}\nReply DONE."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            if r.status_code != 200:
                return {"ok": False, "status": r.status_code, "error": r.text[:240]}
            d = r.json()
            u = d.get("usage") or {}
            return {"ok": True, "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0)}

        t0 = time.perf_counter()
        res = await asyncio.gather(*(one(i) for i in range(c)))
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
    ap.add_argument("--ssh-host", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--c1-tokens", default="131072,200000,260000")
    ap.add_argument("--c4-tokens", default="32768,65536,100000,131072")
    ap.add_argument("--c8-tokens", default="16384,32768,48000,65536")
    args = ap.parse_args()

    results = {"arm": args.arm, "idle_ram": remote_ram_mib(args.ssh_host), "probes": []}
    plan = [
        (1, [int(x) for x in args.c1_tokens.split(",")]),
        (4, [int(x) for x in args.c4_tokens.split(",")]),
        (8, [int(x) for x in args.c8_tokens.split(",")]),
    ]
    for c, lengths in plan:
        for L in lengths:
            r = asyncio.run(probe_concurrent_run(args.url, args.model, c, L))
            r["ram_after"] = remote_ram_mib(args.ssh_host)
            results["probes"].append(r)
            print(f"[maxctx] {args.arm} c={c} target={L}: ok={r['ok_count']}/{c} avg_toks={r['prompt_tokens_avg']} agg={r['aggregate_tokens']} ram_used={r['ram_after']['used_mib']}MiB", flush=True)
            if r["ok_count"] < c:
                break
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
