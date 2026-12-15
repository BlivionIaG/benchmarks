#!/usr/bin/env python3
"""SpecBench-frozen suite against a Strata server: decode speed + engine acceptance."""
import argparse, json, statistics, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"

def http(url, path, body=None, timeout=1800):
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")

def metrics(url):
    try:
        return http(url, "/metrics", None, 15)
    except Exception:
        return {}

def acceptance(m):
    for key in ("drafting", "drafter", "spec"):
        d = m.get(key)
        if isinstance(d, dict):
            return d
    return {k: m[k] for k in ("drafting_note", "draft_accept", "accept_rate") if k in m} or {}

def stream(url, model, messages, max_tokens):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except ValueError:
                continue
            if (j.get("choices") or [{}])[0].get("delta", {}).get("content"):
                if first is None:
                    first = time.time()
                n += 1
    t1 = time.time()
    dt = (t1 - first) if first else None
    return {"ttft": (first - t0) if first else None, "tokens": n,
            "decode_tok_s": (n - 1) / dt if dt and dt > 0 and n > 1 else None, "wall_s": t1 - t0}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18220")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--suites", default="coding,livecodebench,knowledge_work")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = json.loads((DATA / "specbench_frozen.json").read_text())
    model = http(a.url, "/v1/models", None, 30)["data"][0]["id"]
    before = metrics(a.url)
    rows = []
    for suite in a.suites.split(","):
        for s in ds["suites"].get(suite, []):
            r = stream(a.url, model, s["messages"], a.max_tokens)
            rows.append({"sample_id": s["sample_id"], "suite": suite, **r})
            print("%-16s %-10s ttft=%.2fs dec=%.1f" % (s["sample_id"][:16], suite,
                  r["ttft"] or -1, r["decode_tok_s"] or -1), flush=True)
    after = metrics(a.url)
    decs = [r["decode_tok_s"] for r in rows if r["decode_tok_s"]]
    by = {}
    for r in rows:
        by.setdefault(r["suite"], []).append(r["decode_tok_s"] or 0)
    out = {"arm": a.arm, "samples": len(rows), "max_tokens": a.max_tokens,
           "decode_tok_s_median": statistics.median(decs) if decs else None,
           "by_suite": {k: statistics.median([x for x in v if x]) for k, v in by.items() if any(v)},
           "acceptance_before": acceptance(before), "acceptance_after": acceptance(after),
           "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print("wrote", a.out)

if __name__ == "__main__":
    main()
