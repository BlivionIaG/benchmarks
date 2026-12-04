#!/usr/bin/env python3
"""Score PPL, top-1 agreement, and top-K truncated KLD across TensorFold HTTP & Hibana in-process."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


def score_tensorfold_http(url: str, model: str, corpus: list[dict], out_path: Path, top_k: int = 20) -> None:
    """Query nonstreamed /v1/completions with prompt_logprobs=20 and max_tokens=1 on identical chunks."""
    scored_docs = []
    with httpx.Client(timeout=300.0) as client:
        for doc in corpus:
            ids = doc["token_ids"]
            # Test whether raw token-ID prompt works; fall back to decoded text only if rejected.
            payload = {
                "model": model,
                "prompt": ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": top_k,
                "stream": False,
            }
            r = client.post(f"{url}/v1/completions", json=payload)
            if r.status_code == 400 and "prompt" in r.text:
                payload["prompt"] = doc["text"]
                r = client.post(f"{url}/v1/completions", json=payload)
            r.raise_for_status()
            data = r.json()
            pl = data["choices"][0]["prompt_logprobs"]
            if len(pl) != len(ids):
                raise RuntimeError(f"Expected {len(ids)} prompt_logprobs entries, got {len(pl)} for doc {doc['id']}")
            # Convert each entry from pos 1..len-1 into {tid, lp, rank, top_ids[K], top_lps[K]}
            positions = []
            for pos in range(1, len(pl)):
                entry = pl[pos]
                if not entry:
                    continue
                target_tid = int(ids[pos])
                target_key = str(target_tid)
                items = list(entry.items())
                if target_key in entry:
                    chosen_tid = target_tid
                    chosen_lp = float(entry[target_key]["logprob"])
                    chosen_rank = int(entry[target_key].get("rank", 0))
                else:
                    chosen_tid = int(items[0][0])
                    chosen_lp = float(items[0][1]["logprob"])
                    chosen_rank = int(items[0][1].get("rank", 0))
                # Sort by rank ascending (or logprob descending) and deduplicate token IDs
                seen: set[int] = set()
                by_rank = sorted(
                    ((int(tid), float(v["logprob"]), int(v.get("rank", 999))) for tid, v in items),
                    key=lambda x: (x[2], -x[1]),
                )
                top_ids: list[int] = []
                top_lps: list[float] = []
                for t, lp, _ in by_rank:
                    if t not in seen:
                        seen.add(t)
                        top_ids.append(t)
                        top_lps.append(lp)
                        if len(top_ids) >= top_k:
                            break
                positions.append({
                    "tid": chosen_tid,
                    "lp": chosen_lp,
                    "rank": chosen_rank,
                    "top_ids": top_ids,
                    "top_lps": top_lps,
                })
            nlls = [-p["lp"] for p in positions]
            scored_docs.append({
                "id": doc["id"],
                "domain": doc["domain"],
                "n_tokens": len(positions),
                "mean_nll": float(np.mean(nlls)),
                "ppl": float(math.exp(np.mean(nlls))),
                "positions": positions,
            })
            print(f"[tf ppl] {doc['domain']}: n={len(positions)} ppl={scored_docs[-1]['ppl']:.4f}", flush=True)
    all_nlls = [-p["lp"] for d in scored_docs for p in d["positions"]]
    out = {
        "overall_mean_nll": float(np.mean(all_nlls)),
        "overall_ppl": float(math.exp(np.mean(all_nlls))),
        "docs": scored_docs,
    }
    out_path.write_text(json.dumps(out))
    print(f"Wrote {out_path} overall_ppl={out['overall_ppl']:.4f}")


def compare_scores(paths: dict[str, Path], baseline_key: str, out_path: Path) -> None:
    loaded = {k: json.loads(p.read_text()) for k, p in paths.items()}
    base = loaded[baseline_key]
    summary = {"baseline": baseline_key, "arms": {}, "pairwise_vs_baseline": {}}

    for k, d in loaded.items():
        per_dom = {}
        for doc in d["docs"]:
            per_dom[doc["domain"]] = {"n": doc["n_tokens"], "mean_nll": round(doc["mean_nll"], 5), "ppl": round(doc["ppl"], 4)}
        summary["arms"][k] = {
            "overall_ppl": round(d["overall_ppl"], 4),
            "overall_nll": round(d["overall_mean_nll"], 5),
            "domains": per_dom,
        }

    for k, cand in loaded.items():
        if k == baseline_key:
            continue
        klds_fwd = []
        klds_rev = []
        top1_eq = 0
        top5_eq = 0
        total_pos = 0
        nll_diffs = []
        per_dom_cmp = {}
        for bdoc, cdoc in zip(base["docs"], cand["docs"]):
            dkf, dkr, deq1, deq5, dn = [], [], 0, 0, 0
            for bp, cp in zip(bdoc["positions"], cdoc["positions"]):
                if bp["tid"] != cp["tid"]:
                    continue
                total_pos += 1
                dn += 1
                nll_diffs.append((-cp["lp"]) - (-bp["lp"]))
                if bp["top_ids"][0] == cp["top_ids"][0]:
                    top1_eq += 1
                    deq1 += 1
                if len(set(bp["top_ids"][:5]) & set(cp["top_ids"][:5])) > 0 and (
                    bp["top_ids"][0] in cp["top_ids"][:5] and cp["top_ids"][0] in bp["top_ids"][:5]
                ):
                    top5_eq += 1
                    deq5 += 1
                # Tail-mass-aware truncated top-20 distribution over union + explicit <TAIL> bucket
                b_map = {tid: math.exp(lp) for tid, lp in zip(bp["top_ids"], bp["top_lps"])}
                c_map = {tid: math.exp(lp) for tid, lp in zip(cp["top_ids"], cp["top_lps"])}
                b_sum = sum(b_map.values())
                c_sum = sum(c_map.values())
                p_tail = max(1e-12, 1.0 - b_sum)
                q_tail = max(1e-12, 1.0 - c_sum)
                b_only = set(b_map) - set(c_map)
                c_only = set(c_map) - set(b_map)
                b_min = min(b_map.values()) if b_map else 1e-12
                c_min = min(c_map.values()) if c_map else 1e-12
                fill_b = min(b_min, p_tail / (len(c_only) + 1))
                fill_c = min(c_min, q_tail / (len(b_only) + 1))
                p_tail_rem = max(1e-12, p_tail - fill_b * len(c_only))
                q_tail_rem = max(1e-12, q_tail - fill_c * len(b_only))
                union = set(b_map) | set(c_map)
                b_vals = np.array([b_map.get(t, fill_b) for t in union] + [p_tail_rem], dtype=np.float64)
                c_vals = np.array([c_map.get(t, fill_c) for t in union] + [q_tail_rem], dtype=np.float64)
                b_vals /= b_vals.sum()
                c_vals /= c_vals.sum()
                fwd = float(np.sum(b_vals * (np.log(b_vals) - np.log(c_vals))))
                rev = float(np.sum(c_vals * (np.log(c_vals) - np.log(b_vals))))
                klds_fwd.append(fwd)
                klds_rev.append(rev)
                dkf.append(fwd)
                dkr.append(rev)
            per_dom_cmp[bdoc["domain"]] = {
                "positions": dn,
                "top1_agree_pct": round(100.0 * deq1 / max(dn, 1), 2),
                "top5_agree_pct": round(100.0 * deq5 / max(dn, 1), 2),
                "mean_kld_fwd": round(float(np.mean(dkf)), 6) if dkf else 0.0,
                "mean_kld_rev": round(float(np.mean(dkr)), 6) if dkr else 0.0,
            }
        summary["pairwise_vs_baseline"][k] = {
            "positions": total_pos,
            "ppl_delta": round(cand["overall_ppl"] - base["overall_ppl"], 4),
            "ppl_pct_change": round(100.0 * (cand["overall_ppl"] / base["overall_ppl"] - 1.0), 3),
            "mean_nll_delta": round(float(np.mean(nll_diffs)), 5) if nll_diffs else 0.0,
            "top1_agree_pct": round(100.0 * top1_eq / max(total_pos, 1), 2),
            "top5_agree_pct": round(100.0 * top5_eq / max(total_pos, 1), 2),
            "mean_kld_fwd_nats": round(float(np.mean(klds_fwd)), 6) if klds_fwd else 0.0,
            "p95_kld_fwd_nats": round(float(np.percentile(klds_fwd, 95)), 6) if klds_fwd else 0.0,
            "mean_kld_rev_nats": round(float(np.mean(klds_rev)), 6) if klds_rev else 0.0,
            "domains": per_dom_cmp,
        }
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_tf = sub.add_parser("score-tf")
    p_tf.add_argument("--url", required=True)
    p_tf.add_argument("--model", default="bench")
    p_tf.add_argument("--out", required=True)
    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--baseline", required=True)
    p_cmp.add_argument("--arm", action="append", required=True, help="key=path.json")
    p_cmp.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "score-tf":
        corpus = json.loads((DATA / "eval_corpus.json").read_text())
        score_tensorfold_http(args.url, args.model, corpus, Path(args.out))
    elif args.cmd == "compare":
        mapping = {}
        for item in args.arm:
            k, v = item.split("=", 1)
            mapping[k] = Path(v)
        compare_scores(mapping, args.baseline, Path(args.out))
