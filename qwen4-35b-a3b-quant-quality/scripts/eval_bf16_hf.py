#!/usr/bin/env python3
"""Exact HF Transformers BF16 full-vocab 18x2048 log_softmax evaluator on M5 Ultra."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from transformers import Qwen4MoeForConditionalGeneration

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/srv/bench/Models/Qwen4-35B-A3B")
    ap.add_argument("--windows", default="eval_windows_18x2048.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--win-limit", type=int, default=18)
    args = ap.parse_args()

    meta = torch.load(args.windows, weights_only=True)
    ids = meta["ids"]
    doms = meta["win_domains"]
    n_win = min(args.win_limit, ids.shape[0])
    print(f"Loading {args.model} in bfloat16 on {args.device}...", flush=True)
    t0 = time.monotonic()
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    if args.device == "mps":
        # Keep model text backbone only on mps if supported, or whole model
        model.to("mps")
    print(f"Loaded in {time.monotonic()-t0:.1f}s", flush=True)

    dev = torch.device(args.device)
    out_p = Path(args.out)
    nll_sum = 0.0
    nll_cnt = 0
    win_ppls = []
    with out_p.open("wb") as f, torch.no_grad():
        for wi in range(n_win):
            tw = time.monotonic()
            inp = ids[wi:wi+1].to(dev)
            out = model(input_ids=inp, use_cache=False)
            lg = out.logits[0, :-1].float()  # (2047, V)
            assert torch.isfinite(lg).all(), f"non-finite logits win {wi}"
            lp = torch.log_softmax(lg, dim=-1).cpu()
            tgt = ids[wi, 1:]
            w_nll = -lp.gather(1, tgt[:, None]).sum().item()
            w_ppl = math.exp(w_nll / tgt.numel())
            nll_sum += w_nll
            nll_cnt += int(tgt.numel())
            win_ppls.append(w_ppl)
            lp.to(torch.float16).numpy().tofile(f)
            print(f"  win {wi+1:2d}/{n_win} ({doms[wi]:14s}): win_ppl={w_ppl:.4f} (running_ppl={math.exp(nll_sum/nll_cnt):.4f}) [{time.monotonic()-tw:.1f}s]", flush=True)
    pooled = math.exp(nll_sum / nll_cnt)
    print(f"FINAL BF16 PPL={pooled:.4f} over {nll_cnt} tokens -> {out_p}", flush=True)
    out_json = out_p.with_suffix(".ppl.json")
    dom_order = ("wikitext2","chat_reasoning","agentic_coding","tool_use","deep_research","long_tail")
    by_dom = {}
    if n_win == 18:
        for i, d in enumerate(dom_order):
            by_dom[d] = round(math.exp(sum(math.log(p) for p in win_ppls[3*i:3*i+3]) / 3.0), 4)
    out_json.write_text(json.dumps({"pooled_ppl": round(pooled, 4), "by_domain_ppl": by_dom, "win_ppls": win_ppls}, indent=2))

if __name__ == "__main__":
    main()
