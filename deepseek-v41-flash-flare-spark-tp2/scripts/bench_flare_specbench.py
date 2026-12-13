#!/usr/bin/env python3
"""FLARE SpecBench + Extended Concurrency / 1M-Context Prefill / Vision benchmark runner.

Runs against an OpenAI-compatible FLARE endpoint on loopback (http://127.0.0.1:8000) and
captures client-side timing plus FLARE's native server timings (draft_n, draft_n_accepted,
predicted_per_second, prompt_per_second, cached_tokens, reasoning_tokens).

Datasets:
  SpecBench frozen suites (`coding`, `livecodebench`, `knowledge_work`) from merveenoyan/specbench.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import math
import statistics
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    xs = sorted(vals)
    if len(xs) == 1:
        return xs[0]
    idx = (len(xs) - 1) * (p / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    return xs[lo] if lo == hi else xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def make_png(w: int, h: int, pattern: str) -> bytes:
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if pattern == "red":
                row.extend((220, 25, 25))
            elif pattern == "blue":
                row.extend((25, 65, 220))
            elif pattern == "checker":
                c = (240, 240, 240) if ((x // 32) + (y // 32)) % 2 == 0 else (20, 20, 20)
                row.extend(c)
            else:
                row.extend((int(255 * x / max(w - 1, 1)), int(255 * y / max(h - 1, 1)), 128))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(t: bytes, d: bytes) -> bytes:
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, level=1))
        + chunk(b"IEND", b"")
    )


def chat_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    seed: int | None = None,
    timeout: int = 1800,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    update_gaps_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason: str | None = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.startswith(b"data: "):
                continue
            payload = raw_line[6:].strip()
            if payload == b"[DONE]":
                break
            ev = json.loads(payload)
            choices = ev.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c_txt or r_txt:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        update_gaps_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]

    t_end = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    decode_wall_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    total_wall_s = t_end - t0
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")

    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    acc_rate = (draft_acc / draft_n) if (draft_n and draft_n > 0 and draft_acc is not None) else None

    client_decode_tps = (
        (completion_tokens - 1) / decode_wall_s
        if decode_wall_s > 0 and completion_tokens > 1
        else None
    )
    server_decode_tps = timings.get("predicted_per_second")
    server_prefill_tps = timings.get("prompt_per_second")
    client_prefill_tps = (prompt_tokens / ttft_s) if ttft_s > 0 and prompt_tokens > 0 else None

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    combined = full_reasoning + "\n<<<CONTENT>>>\n" + full_content if full_reasoning else full_content

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_s": ttft_s,
        "decode_wall_s": decode_wall_s,
        "total_wall_s": total_wall_s,
        "client_decode_tok_s": client_decode_tps,
        "server_decode_tok_s": float(server_decode_tps) if server_decode_tps is not None else None,
        "client_prefill_tok_s": client_prefill_tps,
        "server_prefill_tok_s": float(server_prefill_tps) if server_prefill_tps is not None else None,
        "update_gap_p50_ms": pct(update_gaps_ms, 50),
        "update_gap_p95_ms": pct(update_gaps_ms, 95),
        "update_gap_p99_ms": pct(update_gaps_ms, 99),
        "sse_updates": len(update_gaps_ms) + (1 if first_tok_t is not None else 0),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "acceptance_rate": acc_rate,
        "finish_reason": finish_reason,
        "output_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "output_preview": full_content[:240],
        "timings": timings,
    }


def warmup(base_url: str, model: str, seed_tag: str) -> None:
    r = chat_stream(
        base_url,
        model,
        [{"role": "user", "content": f"[warmup-{seed_tag}] Write 3 short bullet points about TCP congestion control."}],
        max_tokens=64,
        seed=42,
    )
    print(f"[warmup] ct={r['completion_tokens']} ttft={r['ttft_s']:.3f}s tps={r['client_decode_tok_s']}", flush=True)


def run_specbench(base_url: str, model: str, dataset: dict, max_tokens: int, salt_prefix: str) -> dict[str, Any]:
    suites_out: dict[str, list[dict[str, Any]]] = {}
    for suite_name in ("coding", "livecodebench", "knowledge_work"):
        samples = dataset["suites"][suite_name]
        rows = []
        for idx, s in enumerate(samples):
            msgs = json.loads(json.dumps(s["messages"]))
            # Cold-cache nonce on first user message
            tag = f"[cold-{salt_prefix}-{suite_name}-{idx}-{time.time_ns()}]\n"
            for m in msgs:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    m["content"] = tag + m["content"]
                    break
            r = chat_stream(base_url, model, msgs, max_tokens=max_tokens, seed=100 + idx)
            r["sample_id"] = s["sample_id"]
            r["suite"] = suite_name
            rows.append(r)
            acc_str = f"{r['acceptance_rate']*100:.1f}%" if r["acceptance_rate"] is not None else "n/a"
            tps_val = r["client_decode_tok_s"] or 0.0
            print(
                f"[specbench/{suite_name}] {idx+1}/{len(samples)} id={s['sample_id']} "
                f"pt={r['prompt_tokens']} cached={r['cached_tokens']} ct={r['completion_tokens']} "
                f"ttft={r['ttft_s']*1000:.0f}ms tps={tps_val:.1f} acc={acc_str}",
                flush=True,
            )
        suites_out[suite_name] = rows
    return suites_out


def run_concurrency_extended(
    base_url: str,
    model: str,
    prompts: list[dict[str, Any]],
    levels: list[int],
    max_tokens: int,
) -> list[dict[str, Any]]:
    results = []
    for c in levels:
        # At least max(16, 2*c) requests per level so all slots saturate cleanly
        n_req = max(16, c * 2) if c >= 4 else max(8, c * 4)
        batch = [prompts[i % len(prompts)] for i in range(n_req)]
        salt = time.time_ns()

        def _one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, sample = item
            msgs = json.loads(json.dumps(sample["messages"]))
            tag = f"[conc-c{c}-{salt}-{idx}]\n"
            for m in msgs:
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    m["content"] = tag + m["content"]
                    break
            r = chat_stream(base_url, model, msgs, max_tokens=max_tokens, seed=1000 + idx)
            r["sample_id"] = sample["sample_id"]
            r["slot_index"] = idx
            return r

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            rows = list(ex.map(_one, enumerate(batch)))
        wall_s = time.perf_counter() - t0
        tot_ct = sum(r["completion_tokens"] for r in rows)
        tot_pt = sum(r["prompt_tokens"] for r in rows)
        tps_vals = [r["client_decode_tok_s"] for r in rows if r["client_decode_tok_s"] is not None]
        ttft_ms = [r["ttft_s"] * 1000.0 for r in rows]
        cached_hits = sum(1 for r in rows if (r.get("cached_tokens") or 0) > 0)
        entry = {
            "concurrency": c,
            "requests": len(rows),
            "wall_s": wall_s,
            "total_prompt_tokens": tot_pt,
            "total_completion_tokens": tot_ct,
            "aggregate_decode_tok_s": tot_ct / wall_s if wall_s > 0 else 0.0,
            "per_stream_median_tok_s": statistics.median(tps_vals) if tps_vals else None,
            "per_stream_mean_tok_s": statistics.mean(tps_vals) if tps_vals else None,
            "ttft_p50_ms": pct(ttft_ms, 50),
            "ttft_p95_ms": pct(ttft_ms, 95),
            "ttft_p99_ms": pct(ttft_ms, 99),
            "cached_token_requests": cached_hits,
            "items": rows,
        }
        results.append(entry)
        print(
            f"[conc c={c:2d}] n={n_req} wall={wall_s:.2f}s agg={entry['aggregate_decode_tok_s']:.1f} tok/s "
            f"per_med={entry['per_stream_median_tok_s']:.1f} ttft_p50={entry['ttft_p50_ms']:.0f}ms cached={cached_hits}",
            flush=True,
        )
    return results


def run_long_context_needle(
    base_url: str,
    model: str,
    targets: list[int],
) -> list[dict[str, Any]]:
    filler_unit = (
        "The telemetry subsystem records per-link RDMA queue pair throughput, NVMe page-cache hit ratios, "
        "and tensor-parallel synchronization latency across dual-rail 200GbE ConnectX-7 interconnects. "
    )
    rows = []
    for target in targets:
        # ~45.1 DeepSeek tokens per filler_unit
        reps = max(1, int(target / 45.2))
        needle = f"NEEDLE-{target}-BRAVO-7391"
        half = reps // 2
        nonce = f"[longctx-{target}-{time.time_ns()}]\n"
        text = (
            nonce
            + (filler_unit * half)
            + f"\nIMPORTANT RECORDED CODE: {needle}\n"
            + (filler_unit * (reps - half))
            + "\n\nQuestion: What is the exact IMPORTANT RECORDED CODE in the text above? Reply with ONLY the code."
        )
        r = chat_stream(base_url, model, [{"role": "user", "content": text}], max_tokens=128, seed=7)
        recalled = needle in (r["output_preview"] or "")
        r["target_tokens"] = target
        r["needle"] = needle
        r["recalled"] = recalled
        rows.append(r)
        print(
            f"[longctx target={target:7d}] actual_pt={r['prompt_tokens']:7d} cached={r['cached_tokens']} "
            f"ttft={r['ttft_s']:.2f}s client_pp={r['client_prefill_tok_s']:.0f} tok/s "
            f"server_pp={r['server_prefill_tok_s'] or 0:.0f} tok/s needle={'PASS' if recalled else 'FAIL'}",
            flush=True,
        )
    return rows


def run_vision_suite(base_url: str, model: str) -> list[dict[str, Any]]:
    cases = [
        ("red_448", 448, 448, "red", "What single color fills this image? Reply in one word.", "red"),
        ("blue_512", 512, 512, "blue", "What single color fills this image? Reply in one word.", "blue"),
        ("red_1024", 1024, 1024, "red", "What single color fills this image? Reply in one word.", "red"),
        ("checker_512", 512, 512, "checker", "Describe the geometric pattern in this image in two words.", "checker"),
    ]
    rows = []
    for name, w, h, pat, q, expect in cases:
        b64 = base64.b64encode(make_png(w, h, pat)).decode()
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": f"[vis-{name}-{time.time_ns()}] {q}"},
                ],
            }
        ]
        r = chat_stream(base_url, model, msgs, max_tokens=128, seed=11)
        ans = (r["output_preview"] or "").lower()
        r["case"] = name
        r["resolution"] = f"{w}x{h}"
        r["expected_substr"] = expect
        r["passed"] = expect in ans
        rows.append(r)
        print(
            f"[vision {name:12s}] pt={r['prompt_tokens']} ct={r['completion_tokens']} "
            f"ttft={r['ttft_s']*1000:.0f}ms wall={r['total_wall_s']:.2f}s pass={r['passed']} ans={r['output_preview']!r}",
            flush=True,
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--mode", choices=["specbench", "extended", "all"], required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--conc-levels", default="1,2,4,8,12,16")
    ap.add_argument("--longctx-targets", default="4096,16384,65536,131072,262144,524288,993000")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    dataset = json.loads(a.dataset.read_text())
    out: dict[str, Any] = {
        "arm": a.arm,
        "model": a.model,
        "mode": a.mode,
        "max_tokens": a.max_tokens,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    warmup(a.base_url, a.model, f"{a.arm}-{a.mode}")

    if a.mode in ("specbench", "all"):
        out["specbench"] = run_specbench(a.base_url, a.model, dataset, a.max_tokens, a.arm)
    if a.mode in ("extended", "all"):
        levels = [int(x) for x in a.conc_levels.split(",") if x.strip()]
        targets = [int(x) for x in a.longctx_targets.split(",") if x.strip()]
        out["concurrency_extended"] = run_concurrency_extended(
            a.base_url, a.model, dataset["suites"]["coding"], levels, max_tokens=256
        )
        out["long_context_needle"] = run_long_context_needle(a.base_url, a.model, targets)
        out["vision"] = run_vision_suite(a.base_url, a.model)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
