#!/usr/bin/env python3
"""Remote-side Hibana exact PPL & top-20 logprobs scorer on eval_corpus.json using lossy_gate's exact scoring path."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def iter_logp_chunks(ex, model, ids: list[int], chunk: int, top_k: int):
    from hibana.engine.sampler import SamplingParams

    if chunk == 1:
        ex.flush_cache()
        forced, rows = iter(ids[1:]), []

        def force(logits, params, generators, masks=None):
            logp = torch.log_softmax(logits.float(), dim=-1)
            pos = len(rows)
            nxt = next(forced, ids[-1])
            tgt_lp = float(logp[0, ids[pos + 1]].item()) if pos + 1 < len(ids) else 0.0
            topv, topi = torch.topk(logp[0], top_k, dim=-1)
            rows.append((tgt_lp, topi.cpu().tolist(), topv.cpu().tolist()))
            return torch.tensor([nxt], dtype=torch.int64, device=logits.device)

        sample, ex.sampler.sample = ex.sampler.sample, force
        choose = ex.spec.depth_policy.choose if ex.spec is not None else None
        if ex.spec is not None:
            ex.spec.depth_policy.choose = lambda reqs: 0
        req = ex.admit(list(ids[:1]), SamplingParams(max_new_tokens=len(ids) - 1, ignore_eos=True, trace=False))
        try:
            while req.prefill_pos < req.prefill_len:
                ex.prefill(req)
            while not req.finished:
                ex.decode_step([req])
        finally:
            ex.sampler.sample = sample
            if choose is not None:
                ex.spec.depth_policy.choose = choose
            req.cacheable = False
            ex.release(req)
        for i, item in enumerate(rows):
            yield i, item
        return

    ex.flush_cache()
    req = ex.admit(list(ids), SamplingParams(max_new_tokens=1, trace=False))
    try:
        while req.prefill_pos < req.prefill_len:
            row = req.prefill_pos
            batch = ex._prepare_single_prefill(req, chunk)
            out = model.forward(batch.ids, batch.context)
            logp = torch.log_softmax(model.logits(out["norm"]).float(), dim=-1)
            topv, topi = torch.topk(logp, top_k, dim=-1)
            yield row, (logp.cpu(), topi.cpu(), topv.cpu())
            del logp
            ex._finish_single_prefill(batch, out)
    finally:
        req.cacheable = False
        ex.release(req)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    from hibana import target as targets
    from hibana.engine import config
    from hibana.engine.executor import Executor

    cfg = config.EngineConfig.from_env().replace(spec="0")
    config.install(cfg)
    served = targets.get(cfg.target)
    snap = served.snapshot_dir()
    t0 = time.perf_counter()
    model = targets.load_model(served, snap, log=print)
    ex = Executor(model, log=print, spec_config=None, max_context=args.max_context)
    ex.capture_graphs(log=print)
    load_s = time.perf_counter() - t0
    print(f"Loaded {cfg.describe()} in {load_s:.1f}s", flush=True)

    corpus = json.loads(Path(args.corpus).read_text())
    scored_docs = []
    all_nlls = []

    with torch.inference_mode():
        for doc in corpus:
            ids = list(doc["token_ids"])
            n = len(ids)
            positions = []
            for row, payload in iter_logp_chunks(ex, model, ids, args.chunk_size, args.top_k):
                if args.chunk_size == 1:
                    if row >= n - 1:
                        break
                    chosen_lp, top_ids, top_lps = payload
                    tgt = ids[row + 1]
                    all_nlls.append(-chosen_lp)
                    positions.append({
                        "tid": int(tgt),
                        "lp": chosen_lp,
                        "top_ids": top_ids,
                        "top_lps": top_lps,
                    })
                else:
                    logp, topi, topv = payload
                    for j in range(logp.shape[0]):
                        pos = row + j
                        if pos >= n - 1:
                            break
                        tgt = ids[pos + 1]
                        chosen_lp = float(logp[j, tgt].item())
                        all_nlls.append(-chosen_lp)
                        positions.append({
                            "tid": int(tgt),
                            "lp": chosen_lp,
                            "top_ids": [int(x) for x in topi[j].tolist()],
                            "top_lps": [float(x) for x in topv[j].tolist()],
                        })
            doc_nlls = [-p["lp"] for p in positions]
            scored_docs.append({
                "id": doc["id"],
                "domain": doc["domain"],
                "n_tokens": len(positions),
                "mean_nll": float(sum(doc_nlls) / len(doc_nlls)),
                "ppl": float(math.exp(sum(doc_nlls) / len(doc_nlls))),
                "positions": positions,
            })
            print(f"[hibana ppl] {doc['domain']}: n={len(positions)} ppl={scored_docs[-1]['ppl']:.4f}", flush=True)

    mean_nll = float(sum(all_nlls) / len(all_nlls))
    out = {
        "config": cfg.describe(),
        "w3_identity": getattr(model, "w3_identity", None),
        "chunk_size": args.chunk_size,
        "load_s": round(load_s, 1),
        "overall_mean_nll": mean_nll,
        "overall_ppl": float(math.exp(mean_nll)),
        "docs": scored_docs,
    }
    Path(args.out).write_text(json.dumps(out))
    print(f"Wrote {args.out} overall_ppl={out['overall_ppl']:.4f}")


if __name__ == "__main__":
    main()
