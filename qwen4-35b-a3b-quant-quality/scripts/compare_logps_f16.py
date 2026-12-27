#!/usr/bin/env python3
"""Exact HF-card metric comparison between two raw [18, 2047, 248320] FP16 log_softmax dumps.

Computes pooled and per-domain: PPL (BF16 & cand), PPL ratio, MeanKLD, MedKLD, JSD,
Top-1 agree/disagree & flip count, Top-5 agree, and Expected Acceptance Rate (ExpAcc).
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch

DOMAINS = ("wikitext2", "chat_reasoning", "agentic_coding", "tool_use", "deep_research", "long_tail")
SEQ_LEN = 2048
N_TOK_WIN = SEQ_LEN - 1
N_WIN = 18
N_VOCAB = 248320

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="BF16 teacher raw f16 [18, 2047, 248320] log_softmax")
    ap.add_argument("--cand", required=True, help="Candidate raw f16 [18, 2047, 248320] log_softmax")
    ap.add_argument("--windows", default="eval_windows_18x2048.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = torch.load(args.windows, weights_only=True)
    ids = meta["ids"]
    win_domains = meta["win_domains"]
    ref_mm = np.memmap(args.ref, dtype=np.float16, mode="r", shape=(N_WIN, N_TOK_WIN, N_VOCAB))
    cand_mm = np.memmap(args.cand, dtype=np.float16, mode="r", shape=(N_WIN, N_TOK_WIN, N_VOCAB))

    by_dom = {d: {"nll_ref": 0.0, "nll_q": 0.0, "kl": 0.0, "kl_vals": [], "jsd": 0.0, "t1_agree": 0, "t5_agree": 0, "ear": 0.0, "n": 0} for d in DOMAINS}
    all_kl_vals = []
    for i, dom in enumerate(win_domains):
        lp_r = torch.from_numpy(np.array(ref_mm[i], copy=True)).float()
        lp_q = torch.from_numpy(np.array(cand_mm[i], copy=True)).float()
        tgt = ids[i, 1:]
        p = lp_r.exp()
        q = lp_q.exp()
        m = 0.5 * (p + q)
        log_m = m.clamp_min(1e-30).log()
        kl_tok = (p * (lp_r - lp_q)).sum(-1)
        jsd_tok = 0.5 * (p * (lp_r - log_m)).sum(-1) + 0.5 * (q * (lp_q - log_m)).sum(-1)
        ear_tok = torch.minimum(p, q).sum(-1)
        r_top1 = lp_r.argmax(-1)
        q_top1 = lp_q.argmax(-1)
        t1_agree = int((r_top1 == q_top1).sum().item())
        q_top5 = lp_q.topk(5, dim=-1).indices
        t5_agree = int((q_top5 == r_top1[:, None]).any(dim=-1).sum().item())

        kl_np = kl_tok.numpy()
        d = by_dom[dom]
        d["nll_ref"] += -lp_r.gather(1, tgt[:, None]).sum().item()
        d["nll_q"] += -lp_q.gather(1, tgt[:, None]).sum().item()
        d["kl"] += float(kl_np.sum())
        d["kl_vals"].append(kl_np)
        all_kl_vals.append(kl_np)
        d["jsd"] += float(jsd_tok.sum().item())
        d["t1_agree"] += t1_agree
        d["t5_agree"] += t5_agree
        d["ear"] += float(ear_tok.sum().item())
        d["n"] += int(tgt.numel())

    out_dom = {}
    pool = {k: 0.0 for k in ("nll_ref", "nll_q", "kl", "jsd", "t1_agree", "t5_agree", "ear", "n")}
    for dom in DOMAINS:
        d = by_dom[dom]
        n = d["n"]
        for k in pool:
            pool[k] += d[k]
        pr, pq = math.exp(d["nll_ref"] / n), math.exp(d["nll_q"] / n)
        med_kl = float(np.median(np.concatenate(d["kl_vals"])))
        flips = int(n - d["t1_agree"])
        out_dom[dom] = {
            "tokens": n,
            "ppl_bf16": round(pr, 4),
            "ppl": round(pq, 4),
            "ppl_ratio": round(pq / pr, 5),
            "kld": round(d["kl"] / n, 6),
            "med_kld": round(med_kl, 6),
            "jsd": round(d["jsd"] / n, 6),
            "top1_agree_pct": round(100.0 * d["t1_agree"] / n, 3),
            "top1_disagree_pct": round(100.0 * flips / n, 3),
            "top1_flips": flips,
            "top5_agree_pct": round(100.0 * d["t5_agree"] / n, 3),
            "expected_accept_pct": round(100.0 * d["ear"] / n, 3),
        }
    n = int(pool["n"])
    pr, pq = math.exp(pool["nll_ref"] / n), math.exp(pool["nll_q"] / n)
    med_kl_all = float(np.median(np.concatenate(all_kl_vals)))
    flips_all = int(n - pool["t1_agree"])
    res = {
        "pooled": {
            "tokens": n,
            "windows": len(win_domains),
            "ppl_bf16": round(pr, 4),
            "ppl": round(pq, 4),
            "ppl_ratio": round(pq / pr, 5),
            "kld": round(pool["kl"] / n, 6),
            "med_kld": round(med_kl_all, 6),
            "jsd": round(pool["jsd"] / n, 6),
            "top1_agree_pct": round(100.0 * pool["t1_agree"] / n, 3),
            "top1_disagree_pct": round(100.0 * flips_all / n, 3),
            "top1_flips": flips_all,
            "top5_agree_pct": round(100.0 * pool["t5_agree"] / n, 3),
            "expected_accept_pct": round(100.0 * pool["ear"] / n, 3),
        },
        "by_domain": out_dom,
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res["pooled"], indent=2))

if __name__ == "__main__":
    main()
