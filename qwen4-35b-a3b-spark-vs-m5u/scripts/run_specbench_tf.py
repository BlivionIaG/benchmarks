#!/usr/bin/env python3
"""Benchmark runner for TensorFold OpenAI-compatible HTTP endpoints across specbench suites,
greedy parity checks, concurrency scaling (c=1, 4, 8), and cold prefill lengths (2K/8K/32K)."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    idx = (len(xs) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (idx - lo)


def fetch_metrics(base_url: str) -> str | None:
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=10) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def chat_stream(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    include_full: bool = False,
    timeout: int = 1800,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
    }
    if model is not None:
        body["model"] = model
    if temperature > 0:
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
    if seed is not None:
        body["seed"] = seed

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    chunk_itls_ms: list[float] = []
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tf_meta: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    spec: dict[str, Any] = {}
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
                        chunk_itls_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)
            if isinstance(ev.get("tensorfold"), dict):
                tf_meta.update(ev["tensorfold"])
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("speculative"), dict):
                spec = ev["speculative"]

    t_end = time.perf_counter()
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    decode_wall_s = (t_end - first_tok_t) if first_tok_t is not None else 0.0
    total_wall_s = t_end - t0
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    prefill_s = float(tf_meta.get("prefill_seconds") or 0.0)
    server_tps = tf_meta.get("tokens_per_second")
    client_tps = (
        (completion_tokens - 1) / decode_wall_s
        if decode_wall_s > 0 and completion_tokens > 1
        else None
    )
    prefill_tps = (prompt_tokens / prefill_s) if prefill_s > 0 and prompt_tokens > 0 else None
    client_prefill_tps = (
        (prompt_tokens / ttft_s) if ttft_s > 0 and prompt_tokens > 0 else None
    )
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_details.get("cached_tokens")

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    combined = full_reasoning + "\n<<<CONTENT>>>\n" + full_content if full_reasoning else full_content

    res: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": ttft_s,
        "decode_wall_s": decode_wall_s,
        "total_wall_s": total_wall_s,
        "prefill_seconds": prefill_s if prefill_s > 0 else None,
        "prefill_tok_s": prefill_tps,
        "client_prefill_tok_s": client_prefill_tps,
        "server_decode_tok_s": float(server_tps) if server_tps is not None else None,
        "client_decode_tok_s": client_tps,
        "itl_p50_ms": percentile(chunk_itls_ms, 50),
        "itl_p95_ms": percentile(chunk_itls_ms, 95),
        "itl_mean_ms": statistics.mean(chunk_itls_ms) if chunk_itls_ms else None,
        "tokens_per_round": spec.get("tokens_per_round"),
        "accepted": spec.get("accepted"),
        "drafted": spec.get("drafted"),
        "finish_reason": finish_reason,
        "output_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "output_chars": len(combined),
        "output_preview": combined[:300],
        "tensorfold": tf_meta,
    }
    if include_full:
        res["output_text"] = combined
    return res


def warmup(base_url: str, *, model: str | None = None) -> None:
    res = chat_stream(
        base_url,
        [{"role": "user", "content": "Reply with OK."}],
        model=model,
        max_tokens=16,
        temperature=0.0,
    )
    tps_show = res["server_decode_tok_s"] if res["server_decode_tok_s"] is not None else res["client_decode_tok_s"]
    print(
        f"[warmup] completion={res['completion_tokens']} ttft={res['ttft_s']:.3f}s "
        f"tps={tps_show}",
        flush=True,
    )


def run_samples(
    base_url: str,
    samples: list[dict[str, Any]],
    *,
    label: str,
    model: str | None = None,
    max_tokens: int,
    temperature: float,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    salt_prefill: bool = False,
    include_full: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for idx, s in enumerate(samples):
        msgs = json.loads(json.dumps(s["messages"]))
        if salt_prefill:
            tag = f"[cold-run-{time.time_ns()}-{idx}]\n"
            for m in msgs:
                if m.get("role") == "user":
                    if isinstance(m.get("content"), str):
                        m["content"] = tag + m["content"]
                    break
        r = chat_stream(
            base_url,
            msgs,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            include_full=include_full,
        )
        r["sample_id"] = s["sample_id"]
        r["suite"] = s.get("suite", label)
        r["run_label"] = label
        if "target_tokens_hint" in s:
            r["target_tokens_hint"] = s["target_tokens_hint"]
        rows.append(r)
        tps_show = r["server_decode_tok_s"] if r["server_decode_tok_s"] is not None else r["client_decode_tok_s"]
        print(
            f"[{label}] {idx+1}/{len(samples)} id={s['sample_id']} "
            f"pt={r['prompt_tokens']} ct={r['completion_tokens']} "
            f"ttft={r['ttft_s']:.3f}s tps={tps_show} "
            f"tpr={r['tokens_per_round']}",
            flush=True,
        )
    return rows


def run_concurrency(
    base_url: str,
    prompts: list[dict[str, Any]],
    levels: list[int],
    *,
    model: str | None = None,
    max_tokens: int = 512,
) -> list[dict[str, Any]]:
    results = []
    for c in levels:
        batch = [prompts[i % len(prompts)] for i in range(8)]

        def _one(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, sample = item
            r = chat_stream(
                base_url,
                sample["messages"],
                model=model,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            r["sample_id"] = sample["sample_id"]
            r["slot_index"] = idx
            return r

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            item_rows = list(ex.map(_one, enumerate(batch)))
        wall_s = time.perf_counter() - t0
        total_comp = sum(r["completion_tokens"] for r in item_rows)
        total_prompt = sum(r["prompt_tokens"] for r in item_rows)
        tps_vals = [
            r["server_decode_tok_s"] if r["server_decode_tok_s"] is not None else r["client_decode_tok_s"]
            for r in item_rows
            if (r["server_decode_tok_s"] is not None or r["client_decode_tok_s"] is not None)
        ]
        ttft_vals = [r["ttft_s"] for r in item_rows]
        tpr_vals = [r["tokens_per_round"] for r in item_rows if r["tokens_per_round"] is not None]
        agg = {
            "concurrency": c,
            "requests": len(item_rows),
            "wall_s": wall_s,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_comp,
            "aggregate_decode_tok_s": (total_comp / wall_s) if wall_s > 0 else None,
            "mean_per_stream_tok_s": statistics.mean(tps_vals) if tps_vals else None,
            "mean_ttft_s": statistics.mean(ttft_vals) if ttft_vals else None,
            "p95_ttft_s": percentile(ttft_vals, 95),
            "mean_tokens_per_round": statistics.mean(tpr_vals) if tpr_vals else None,
            "items": item_rows,
        }
        results.append(agg)
        per_show = f"{agg['mean_per_stream_tok_s']:.2f}" if agg["mean_per_stream_tok_s"] is not None else "None"
        print(
            f"[concurrency c={c}] wall={wall_s:.2f}s agg_tok_s={agg['aggregate_decode_tok_s']:.2f} "
            f"per_stream={per_show} ttft_mean={agg['mean_ttft_s']:.3f}s",
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8055")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--mode",
        default="all",
        choices=["all", "parity", "specbench-greedy", "specbench-card", "concurrency", "prefill"],
    )
    args = ap.parse_args()

    data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "arm": args.arm,
        "model": args.model,
        "url": args.url,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_meta": data.get("meta", {}),
        "metrics_before": fetch_metrics(args.url),
    }

    warmup(args.url, model=args.model)
    modes = (
        ["parity", "specbench-greedy", "specbench-card", "concurrency", "prefill"]
        if args.mode == "all"
        else [args.mode]
    )

    if "parity" in modes:
        out["parity"] = run_samples(
            args.url,
            data["parity"],
            label="parity",
            model=args.model,
            max_tokens=256,
            temperature=0.0,
            include_full=True,
        )

    if "specbench-greedy" in modes:
        greedy_rows = []
        for suite_name in ("coding", "livecodebench", "knowledge_work"):
            greedy_rows.extend(
                run_samples(
                    args.url,
                    data["suites"][suite_name],
                    label=f"specbench-greedy:{suite_name}",
                    model=args.model,
                    max_tokens=1024,
                    temperature=0.0,
                )
            )
        out["specbench_greedy"] = greedy_rows

    if "specbench-card" in modes:
        card_limits = {"coding": 6, "livecodebench": 6, "knowledge_work": 4}
        card_rows = []
        for suite_name, lim in card_limits.items():
            card_rows.extend(
                run_samples(
                    args.url,
                    data["suites"][suite_name][:lim],
                    label=f"specbench-card:{suite_name}",
                    model=args.model,
                    max_tokens=1024,
                    temperature=1.0,
                    top_p=0.95,
                    top_k=20,
                    seed=1234,
                )
            )
        out["specbench_card"] = card_rows

    if "concurrency" in modes:
        conc_prompts = data["suites"]["coding"][:4] + data["suites"]["livecodebench"][:4]
        out["concurrency"] = run_concurrency(
            args.url, conc_prompts, levels=[1, 4, 8], model=args.model, max_tokens=512
        )

    if "prefill" in modes:
        prefill_rows = []
        for pass_idx in (1, 2):
            rows = run_samples(
                args.url,
                data["prefill"],
                label=f"prefill-p{pass_idx}",
                model=args.model,
                max_tokens=128,
                temperature=0.0,
                salt_prefill=True,
            )
            for r in rows:
                r["pass"] = pass_idx
            prefill_rows.extend(rows)
        out["prefill"] = prefill_rows

    out["metrics_after"] = fetch_metrics(args.url)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
