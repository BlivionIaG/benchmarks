#!/usr/bin/env python3
"""Unified pure-stdlib OpenAI SSE benchmark driver for TensorFold on Jetson AGX Xavier."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def encode_img_b64(path: str) -> str:
    p = Path(path)
    if not p.exists():
        p = ROOT / "images" / p.name
    raw = p.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def system_snap() -> dict:
    snap: dict = {}
    try:
        out = subprocess.check_output(["sh", "-c", "free -m | awk '/Mem:/ {print $2, $3, $7}'"], text=True, timeout=4).strip().split()
        snap["total_mib"] = int(out[0])
        snap["used_mib"] = int(out[1])
        snap["avail_mib"] = int(out[2])
    except Exception:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("CmaFree:"):
                snap["cma_free_mib"] = round(int(line.split(":", 1)[1].strip().split()[0]) / 1024.0, 1)
    except Exception:
        pass
    try:
        m = 0
        therm_dir = Path("/sys/devices/virtual/thermal")
        if therm_dir.exists():
            for p in therm_dir.iterdir():
                if p.name.startswith("thermal_zone") and (p / "temp").exists():
                    try:
                        v = int((p / "temp").read_text().strip())
                        if v > m:
                            m = v
                    except Exception:
                        pass
        snap["max_temp_c"] = round(m / 1000.0, 1)
    except Exception:
        pass
    if snap.get("max_temp_c", 0.0) >= 75.0:
        raise RuntimeError(f"Thermal abort: {snap['max_temp_c']} C >= 75.0 C")
    return snap


def parse_host_port(base_url: str) -> tuple[str, int, str]:
    u = urlparse(base_url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    prefix = u.path.rstrip("/")
    return host, port, prefix


def flush_cache(base_url: str) -> None:
    host, port, prefix = parse_host_port(base_url)
    for ep in ("/flush_cache", "/v1/flush_cache"):
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("POST", prefix + ep, body=b"")
            r = conn.getresponse()
            r.read()
            if r.status in (200, 204):
                return
        except Exception:
            pass
        finally:
            if conn:
                conn.close()


def server_snapshot(base_url: str) -> dict:
    host, port, prefix = parse_host_port(base_url)
    snap = {}
    for ep in ("/health", "/get_server_info", "/v1/models"):
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=5)
            conn.request("GET", prefix + ep)
            r = conn.getresponse()
            raw = r.read().decode("utf-8", errors="replace")
            if r.status == 200:
                try:
                    snap[ep] = json.loads(raw)
                except Exception:
                    snap[ep] = raw[:300]
        except Exception:
            pass
        finally:
            if conn:
                conn.close()
    return snap


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    seed: int = 1234,
    thinking: bool = False,
    stream: bool = True,
    timeout_s: float = 900.0,
) -> dict:
    host, port, prefix = parse_host_port(base_url)
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    if temperature > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20

    payload_bytes = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    t0 = time.perf_counter()
    t_first: float | None = None
    chunk_times: list[float] = []
    chunks_text: list[str] = []
    reason_text: list[str] = []
    usage: dict = {}
    finish_reason = None

    try:
        conn.request(
            "POST",
            prefix + "/v1/chat/completions",
            body=payload_bytes,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream" if stream else "application/json"},
        )
        resp = conn.getresponse()
        if not stream:
            raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            if resp.status != 200:
                return {"ok": False, "status": resp.status, "error": raw[:400]}
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = data.get("usage") or {}
            comp_toks = int(usage.get("completion_tokens") or 0)
            prompt_toks = int(usage.get("prompt_tokens") or 0)
            cached_toks = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
            elapsed = max(t_end - t0, 1e-6)
            txt = msg.get("content") or ""
            return {
                "ok": True,
                "prompt_tokens": prompt_toks,
                "cached_tokens": cached_toks,
                "completion_tokens": comp_toks,
                "ttft_ms": elapsed * 1000.0,
                "wall_s": elapsed,
                "decode_tps": comp_toks / elapsed,
                "itls_ms": [],
                "text": txt,
                "text_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16],
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "finish_reason": choice.get("finish_reason"),
                "t0": t0,
                "t_first": t_end,
                "t_end": t_end,
            }

        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {"ok": False, "status": resp.status, "error": err_body[:400]}

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
            except Exception:
                continue
            now = time.perf_counter()
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content") or ""
                rsn = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt or rsn:
                    if t_first is None:
                        t_first = now
                    chunk_times.append(now)
                    if txt:
                        chunks_text.append(txt)
                    if rsn:
                        reason_text.append(rsn)
    except Exception as e:
        return {"ok": False, "status": 0, "error": repr(e)}
    finally:
        conn.close()

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    itls_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or len(chunk_times))
    cached_toks = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    ttft_s = max(t_first - t0, 1e-6)
    gen_s = max(t_end - t_first, 1e-6)
    wall_s = max(t_end - t0, 1e-6)
    decode_tokens = max(comp_toks - 1, 0) if len(chunk_times) > 1 else comp_toks
    full_txt = "".join(chunks_text)
    return {
        "ok": True,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "delta_events": len(chunk_times),
        "ttft_ms": ttft_s * 1000.0,
        "prefill_tps": prompt_toks / ttft_s if prompt_toks else 0.0,
        "decode_tps": decode_tokens / gen_s if comp_toks > 1 else comp_toks / wall_s,
        "e2e_tps": comp_toks / wall_s,
        "wall_s": wall_s,
        "itl_p50_ms": percentile(itls_ms, 50),
        "itl_p95_ms": percentile(itls_ms, 95),
        "itl_p99_ms": percentile(itls_ms, 99),
        "itl_mean_ms": statistics.mean(itls_ms) if itls_ms else 0.0,
        "itls_ms": itls_ms,
        "text": full_txt,
        "text_sha256": hashlib.sha256(full_txt.encode("utf-8")).hexdigest()[:16],
        "reasoning": "".join(reason_text),
        "finish_reason": finish_reason,
        "t0": t0,
        "t_first": t_first,
        "t_end": t_end,
    }


def gather_threads(fn_list) -> list[dict]:
    with ThreadPoolExecutor(max_workers=len(fn_list)) as ex:
        futs = [ex.submit(fn) for fn in fn_list]
        return [f.result() for f in futs]


def run_perf_matrix(base_url: str, model: str, perf_data: dict, conns: list[int], repeats: int, max_tokens: int) -> dict:
    out: dict = {}
    stream_chat(base_url, model, [{"role": "user", "content": "Say ok."}], 16, 0.0)
    for workload in ("code", "chat"):
        prompts = perf_data[workload]
        for temp in (0.0, 0.7):
            for c in conns:
                key = f"{workload}_T{temp}_c{c}"
                runs = []
                for rep in range(repeats):
                    t_batch0 = time.perf_counter()
                    fns = [
                        (lambda idx=i: stream_chat(
                            base_url,
                            model,
                            [{"role": "user", "content": f"[r{rep}:s{idx}] " + prompts[idx % len(prompts)]}],
                            max_tokens=max_tokens,
                            temperature=temp,
                            seed=1234 + rep * 16 + idx,
                        ))
                        for i in range(c)
                    ]
                    res = gather_threads(fns)
                    t_batch1 = time.perf_counter()
                    ok_res = [r for r in res if r.get("ok")]
                    if len(ok_res) != c:
                        runs.append({"ok": False, "errors": [r.get("error") for r in res if not r.get("ok")]})
                        continue
                    all_itls = [x for r in ok_res for x in r["itls_ms"]]
                    tot_comp = sum(r["completion_tokens"] for r in ok_res)
                    tot_gen_tokens = sum(max(r["completion_tokens"] - 1, 0) for r in ok_res)
                    min_first = min(r["t_first"] for r in ok_res)
                    max_end = max(r["t_end"] for r in ok_res)
                    agg_dec_tps = tot_gen_tokens / max(max_end - min_first, 1e-6)
                    agg_e2e_tps = tot_comp / max(t_batch1 - t_batch0, 1e-6)
                    runs.append({
                        "ok": True,
                        "wall_s": round(t_batch1 - t_batch0, 4),
                        "total_completion_tokens": tot_comp,
                        "agg_decode_tps": round(agg_dec_tps, 2),
                        "agg_e2e_tps": round(agg_e2e_tps, 2),
                        "stream_decode_tps_median": round(statistics.median(r["decode_tps"] for r in ok_res), 2),
                        "ttft_ms_median": round(statistics.median(r["ttft_ms"] for r in ok_res), 2),
                        "ttft_ms_max": round(max(r["ttft_ms"] for r in ok_res), 2),
                        "itl_p50_ms": round(percentile(all_itls, 50), 2),
                        "itl_p95_ms": round(percentile(all_itls, 95), 2),
                        "itl_p99_ms": round(percentile(all_itls, 99), 2),
                        "text_shas": [r["text_sha256"] for r in ok_res],
                    })
                good = [r for r in runs if r.get("ok")]
                summary = {
                    "key": key,
                    "workload": workload,
                    "temperature": temp,
                    "concurrency": c,
                    "runs": runs,
                    "agg_decode_tps_med": round(statistics.median(r["agg_decode_tps"] for r in good), 2) if good else 0,
                    "agg_e2e_tps_med": round(statistics.median(r["agg_e2e_tps"] for r in good), 2) if good else 0,
                    "stream_decode_tps_med": round(statistics.median(r["stream_decode_tps_median"] for r in good), 2) if good else 0,
                    "ttft_ms_med": round(statistics.median(r["ttft_ms_median"] for r in good), 2) if good else 0,
                    "itl_p50_ms_med": round(statistics.median(r["itl_p50_ms"] for r in good), 2) if good else 0,
                    "itl_p95_ms_med": round(statistics.median(r["itl_p95_ms"] for r in good), 2) if good else 0,
                    "itl_p99_ms_med": round(statistics.median(r["itl_p99_ms"] for r in good), 2) if good else 0,
                }
                out[key] = summary
                print(
                    f"[perf] {key}: agg_dec={summary['agg_decode_tps_med']} tok/s, stream={summary['stream_decode_tps_med']}, ttft={summary['ttft_ms_med']} ms, itl_p95={summary['itl_p95_ms_med']} ms",
                    flush=True,
                )
    out["ram_after_perf"] = system_snap()
    return out


def run_cold_prefill(base_url: str, model: str, perf_data: dict, repeats: int, max_size: int) -> dict:
    w_item = sorted(perf_data["cold_prefill"].items(), key=lambda kv: int(kv[0]))[0][1]
    stream_chat(base_url, model, [{"role": "user", "content": "[COLD_WARMUP] " + w_item["text"]}], max_tokens=16, temperature=0.0, seed=99)
    flush_cache(base_url)
    out = {}
    for size_str, item in sorted(perf_data["cold_prefill"].items(), key=lambda kv: int(kv[0])):
        if int(size_str) > max_size:
            continue
        rep_count = 1 if int(size_str) >= 32768 else repeats
        runs = []
        for rep in range(rep_count):
            flush_cache(base_url)
            salt = f"[COLD_RUN_{size_str}_{rep}] "
            r = stream_chat(
                base_url,
                model,
                [{"role": "user", "content": salt + item["text"]}],
                max_tokens=32,
                temperature=0.0,
                seed=100 + rep,
            )
            if not r.get("ok"):
                runs.append({"ok": False, "error": r.get("error")})
                print(f"[cold] {size_str} rep={rep} ERR: {str(r.get('error'))[:120]}", flush=True)
                continue
            runs.append({
                "ok": True,
                "prompt_tokens": r["prompt_tokens"],
                "cached_tokens": r["cached_tokens"],
                "ttft_ms": round(r["ttft_ms"], 2),
                "prefill_tps": round(r["prefill_tps"], 1),
                "decode_tps": round(r["decode_tps"], 2),
                "text_sha256": r["text_sha256"],
                "ram": system_snap(),
            })
        good = [x for x in runs if x.get("ok")]
        out[size_str] = {
            "target_tokens": int(size_str),
            "runs": runs,
            "prompt_tokens_med": int(statistics.median(x["prompt_tokens"] for x in good)) if good else 0,
            "ttft_ms_med": round(statistics.median(x["ttft_ms"] for x in good), 2) if good else 0,
            "prefill_tps_med": round(statistics.median(x["prefill_tps"] for x in good), 1) if good else 0,
            "decode_tps_med": round(statistics.median(x["decode_tps"] for x in good), 2) if good else 0,
        }
        print(f"[cold] {size_str}: prompt={out[size_str]['prompt_tokens_med']}, ttft={out[size_str]['ttft_ms_med']} ms, prefill={out[size_str]['prefill_tps_med']} tok/s", flush=True)
    return out


def run_agentic(base_url: str, model: str, sessions: list[dict], conns: list[int]) -> dict:
    out = {}
    for c in conns:
        flush_cache(base_url)
        hist = [[{"role": "user", "content": sessions[s]["turns"][0]["user"]}] for s in range(c)]
        turn_stats = []
        t_all0 = time.perf_counter()
        peak_used_mib = 0
        for t_idx in range(len(sessions[0]["turns"])):
            if t_idx > 0:
                for s in range(c):
                    hist[s].append({"role": "user", "content": sessions[s]["turns"][t_idx]["user"]})
            max_tok = sessions[0]["turns"][t_idx]["max_tokens"]
            t0 = time.perf_counter()
            res = gather_threads([
                (lambda s=s: stream_chat(base_url, model, hist[s], max_tokens=max_tok, temperature=0.0, seed=500 + s * 10 + t_idx))
                for s in range(c)
            ])
            t1 = time.perf_counter()
            ok = [r for r in res if r.get("ok")]
            ram = system_snap()
            if "used_mib" in ram:
                peak_used_mib = max(peak_used_mib, ram["used_mib"])
            if len(ok) != c:
                turn_stats.append({"turn": t_idx + 1, "ok": False, "errors": [r.get("error") for r in res if not r.get("ok")]})
                break
            for s in range(c):
                hist[s].append({"role": "assistant", "content": ok[s]["text"]})
            all_itls = [x for r in ok for x in r["itls_ms"]]
            tot_prompt = sum(r["prompt_tokens"] for r in ok)
            tot_cached = sum(r["cached_tokens"] for r in ok)
            tot_comp = sum(r["completion_tokens"] for r in ok)
            turn_stats.append({
                "turn": t_idx + 1,
                "ok": True,
                "wall_s": round(t1 - t0, 3),
                "avg_prompt_tokens": round(tot_prompt / c, 1),
                "avg_cached_tokens": round(tot_cached / c, 1),
                "cache_hit_pct": round(100.0 * tot_cached / max(tot_prompt, 1), 1),
                "ttft_ms_med": round(statistics.median(r["ttft_ms"] for r in ok), 1),
                "agg_decode_tps": round(sum(max(r["completion_tokens"] - 1, 0) for r in ok) / max(max(r["t_end"] for r in ok) - min(r["t_first"] for r in ok), 1e-6), 2),
                "itl_p95_ms": round(percentile(all_itls, 95), 2),
                "total_completion_tokens": tot_comp,
                "text_shas": [r["text_sha256"] for r in ok],
            })
        t_all1 = time.perf_counter()
        ok_turns = [t for t in turn_stats if t.get("ok")]
        out[f"c{c}"] = {
            "concurrency": c,
            "total_wall_s": round(t_all1 - t_all0, 2),
            "turns": turn_stats,
            "turn1_cold_ttft_ms": ok_turns[0]["ttft_ms_med"] if ok_turns else 0,
            "turns2_6_ttft_ms_med": round(statistics.median(t["ttft_ms_med"] for t in ok_turns[1:]), 1) if len(ok_turns) > 1 else 0,
            "turns2_6_cache_hit_pct": round(statistics.mean(t["cache_hit_pct"] for t in ok_turns[1:]), 1) if len(ok_turns) > 1 else 0,
            "final_ctx_per_stream": ok_turns[-1]["avg_prompt_tokens"] + ok_turns[-1]["total_completion_tokens"] / c if ok_turns else 0,
            "peak_used_mib": peak_used_mib,
        }
        print(
            f"[agentic] c={c}: wall={out[f'c{c}']['total_wall_s']}s cold_t1={out[f'c{c}']['turn1_cold_ttft_ms']}ms cached_t2_6={out[f'c{c}']['turns2_6_ttft_ms_med']}ms hit={out[f'c{c}']['turns2_6_cache_hit_pct']}% peak_ram={peak_used_mib}MiB",
            flush=True,
        )
    return out


def run_vision(base_url: str, model: str, vis_evals: list[dict], repeats: int) -> dict:
    out: dict = {"c1": [], "c4": {}}
    # Warmup vision tower once
    first_b64 = encode_img_b64(vis_evals[0]["images"][0])
    stream_chat(
        base_url,
        model,
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": first_b64}}, {"type": "text", "text": "Warmup."}]}],
        max_tokens=8,
        temperature=0.0,
        seed=899,
    )
    for item in vis_evals:
        img_parts = [{"type": "image_url", "image_url": {"url": encode_img_b64(p)}} for p in item["images"]]
        runs = []
        for rep in range(repeats):
            flush_cache(base_url)
            content = img_parts + [{"type": "text", "text": f"[v{rep}] " + item["prompt"]}]
            r = stream_chat(
                base_url,
                model,
                [{"role": "user", "content": content}],
                max_tokens=128,
                temperature=0.0,
                seed=900 + rep,
            )
            if not r.get("ok"):
                runs.append({"ok": False, "error": r.get("error")})
                continue
            txt_l = (r["text"] + "\n" + r["reasoning"]).lower()
            matched = sum(1 for sub in item["expected_substrings"] if sub.lower() in txt_l)
            runs.append({
                "ok": True,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "ttft_ms": round(r["ttft_ms"], 1),
                "decode_tps": round(r["decode_tps"], 2),
                "itl_p95_ms": round(r["itl_p95_ms"], 2),
                "score": matched,
                "total": len(item["expected_substrings"]),
                "text_sha256": r["text_sha256"],
                "sample_text": r["text"][:200],
            })
        good = [x for x in runs if x.get("ok")]
        entry = {
            "id": item["id"],
            "n_images": len(item["images"]),
            "resolution": f"{item['width']}x{item['height']}",
            "ok": bool(good),
            "runs": runs,
            "prompt_tokens": good[0]["prompt_tokens"] if good else 0,
            "ttft_ms_med": round(statistics.median(x["ttft_ms"] for x in good), 1) if good else 0,
            "decode_tps_med": round(statistics.median(x["decode_tps"] for x in good), 2) if good else 0,
            "accuracy_str": f"{good[0]['score']}/{good[0]['total']}" if good else "0/0",
            "passed": bool(good and good[0]["score"] == good[0]["total"]),
        }
        out["c1"].append(entry)
        print(
            f"[vision c=1] {item['id']}: ok={entry['ok']} ptoks={entry['prompt_tokens']} ttft={entry['ttft_ms_med']}ms dec={entry['decode_tps_med']} score={entry['accuracy_str']} sha={good[0]['text_sha256'] if good else ''}",
            flush=True,
        )

    item = vis_evals[2]  # 1920x1080
    b64 = encode_img_b64(item["images"][0])
    flush_cache(base_url)
    t0 = time.perf_counter()
    res = gather_threads([
        (lambda i=i: stream_chat(
            base_url,
            model,
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64}}, {"type": "text", "text": f"[c4:{i}] " + item["prompt"]}]}],
            max_tokens=128,
            temperature=0.0,
            seed=950 + i,
        ))
        for i in range(4)
    ])
    t1 = time.perf_counter()
    ok = [r for r in res if r.get("ok")]
    out["c4"] = {
        "id": item["id"],
        "concurrency": 4,
        "ok_count": len(ok),
        "wall_s": round(t1 - t0, 2),
        "ttft_ms_med": round(statistics.median(r["ttft_ms"] for r in ok), 1) if ok else 0,
        "agg_decode_tps": round(sum(max(r["completion_tokens"] - 1, 0) for r in ok) / max(max(r["t_end"] for r in ok) - min(r["t_first"] for r in ok), 1e-6), 2) if ok else 0,
        "text_shas": [r["text_sha256"] for r in ok],
        "errors": [r.get("error") for r in res if not r.get("ok")],
    }
    out["ram_after_vision"] = system_snap()
    print(f"[vision c=4] ok={len(ok)}/4 wall={out['c4']['wall_s']}s ttft={out['c4']['ttft_ms_med']}ms agg_dec={out['c4']['agg_decode_tps']}", flush=True)
    return out


def extract_answer(text: str, expected: str) -> bool:
    m = re.findall(r"FINAL_ANSWER:\s*([^\n]+)", text)
    cand = m[-1].strip().strip("`.* ") if m else text.strip().splitlines()[-1].strip() if text.strip() else ""
    if cand == expected or expected in cand:
        return True
    nums = re.findall(r"-?\d+(?:\.\d+)?", cand)
    if nums and nums[-1] == expected:
        return True
    return False


def run_tasks(base_url: str, model: str, tasks: list[dict], task_max_tokens: int) -> dict:
    def one(t):
        r = stream_chat(base_url, model, [{"role": "user", "content": t["prompt"]}], max_tokens=task_max_tokens, temperature=0.0, seed=42)
        if not r.get("ok"):
            return {"id": t["id"], "category": t["category"], "ok": False, "pass": False, "error": r.get("error")}
        passed = extract_answer(r["text"], t["answer"])
        return {
            "id": t["id"],
            "category": t["category"],
            "ok": True,
            "pass": passed,
            "expected": t["answer"],
            "text_sha256": r["text_sha256"],
            "got_tail": r["text"][-120:],
        }

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(one, tasks))
    by_cat: dict = {}
    for r in results:
        c = r["category"]
        by_cat.setdefault(c, [0, 0])
        by_cat[c][1] += 1
        by_cat[c][0] += int(r["pass"])
    tot_p = sum(r["pass"] for r in results)
    out = {
        "total": len(results),
        "passed": tot_p,
        "accuracy_pct": round(100.0 * tot_p / len(results), 2),
        "by_category": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)} for k, v in by_cat.items()},
        "items": results,
    }
    print(f"[tasks] {tot_p}/{len(results)} ({out['accuracy_pct']}%) {out['by_category']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--model", default="bench")
    ap.add_argument("--conns", default="1,4,8")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--cold-repeats", type=int, default=2)
    ap.add_argument("--cold-max", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--task-max-tokens", type=int, default=1024)
    ap.add_argument("--vision-repeats", type=int, default=2)
    ap.add_argument("--suites", default="perf,cold,agentic,vision,tasks")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    perf_data = json.loads((DATA / "prompts_perf.json").read_text())
    agentic_data = json.loads((DATA / "prompts_agentic.json").read_text())
    vis_data = json.loads((DATA / "eval_vision.json").read_text())
    tasks_data = json.loads((DATA / "eval_tasks.json").read_text())
    conns = [int(x) for x in args.conns.split(",")]
    suites = set(args.suites.split(","))

    info = server_snapshot(args.url)
    report: dict = {"arm": args.arm, "url": args.url, "server_info": info, "ram_initial": system_snap()}
    if "perf" in suites:
        report["perf"] = run_perf_matrix(args.url, args.model, perf_data, conns, args.repeats, args.max_tokens)
    if "cold" in suites:
        report["cold_prefill"] = run_cold_prefill(args.url, args.model, perf_data, args.cold_repeats, args.cold_max)
    if "agentic" in suites:
        report["agentic"] = run_agentic(args.url, args.model, agentic_data, conns)
    if "vision" in suites:
        report["vision"] = run_vision(args.url, args.model, vis_data, args.vision_repeats)
    if "tasks" in suites:
        report["tasks"] = run_tasks(args.url, args.model, tasks_data, args.task_max_tokens)

    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
