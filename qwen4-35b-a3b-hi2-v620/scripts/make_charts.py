"""Charts and summary_tables.json from results/betterbench_<arm>.json.

Reads only results/. Writes charts/*.png and results/summary_tables.json.
Re-running on unchanged results reproduces summary_tables.json byte for byte.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
PASSES = ["pass1", "pass2"]  # pass1: host busy (see REPORT); pass2: quiet host, charted
MAIN = os.environ.get("MAIN_PASS", "pass2")
RES = RESULTS / MAIN
CHARTS = Path(os.environ.get("CHARTS_DIR", ROOT / "charts"))
CHARTS.mkdir(parents=True, exist_ok=True)

ARMS_ORDER = ["tp1", "tp2", "tp4"]
LABEL = {"tp1": "TP=1 (1× V620)", "tp2": "TP=2 (2× V620)", "tp4": "TP=4 (4× V620)"}
COLOR = {"tp1": "#2F6DB5", "tp2": "#E07B00", "tp4": "#2E9E5B"}
CATS = ["code", "reasoning", "prose", "json", "file_edit", "summarization", "chat"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold", "xtick.labelsize": 10,
    "ytick.labelsize": 10, "legend.fontsize": 9.5, "figure.titlesize": 14.5, "figure.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


ARM_GPUS = {"tp1": {4}, "tp2": {4, 5}, "tp4": {4, 5, 6, 7}}


def load(base=None):
    data = {}
    for arm in ARMS_ORDER:
        p = (base or RES) / f"betterbench_{arm}.json"
        if p.exists():
            data[arm] = json.load(open(p))
    return data


def summarize(d):
    cfg = d["config"]
    w = cfg["weights"]
    per_cat, ok_n, fail_n, cached = {}, 0, 0, 0
    for c, runs in d["single_stream"].items():
        ok = [r for r in runs if r["ok"]]
        ok_n += len(ok)
        fail_n += len(runs) - len(ok)
        cached += sum(1 for r in runs if (r.get("cached_tokens") or 0) > 0)
        per_cat[c] = {
            "passes_ok": len(ok),
            "decode_tps_median": med([r["decode_tps"] for r in ok]),
            "ttft_ms_p50": med([r["ttft_ms"] for r in ok]),
            "ttft_ms_p99": pct([r["ttft_ms"] for r in ok], 99),
            "tokens_per_update": med([r["tokens_per_update"] for r in ok if r["tokens_per_update"]]),
            "truncated": sum(1 for r in ok if r["finish_reason"] == "length"),
        }
    wsum = sum(w[c] for c in w if c in per_cat)
    combined = sum(w[c] * per_cat[c]["decode_tps_median"] for c in w if c in per_cat) / wsum
    conc = []
    for lv in d["concurrency"]:
        cached += sum(1 for x in lv.get("cached_tokens", []) if (x or 0) > 0)
        conc.append({
            "level": lv["level"], "ok": lv["ok"], "requests": lv["requests"],
            "aggregate_tps": lv["aggregate_tps"], "ttft_ms_p50": med(lv["ttft_ms"]),
            "ttft_ms_p99": pct(lv["ttft_ms"], 99), "decode_tps_median": med(lv["decode_tps"]),
        })
    pre = []
    for dp in d["prefill"]:
        cached += sum(1 for x in dp.get("cached_tokens", []) if (x or 0) > 0)
        pre.append({
            "target_depth": dp["target_depth"], "prompt_tokens_median": med(dp["prompt_tokens"]),
            "ttft_ms_p50": med(dp["ttft_ms"]), "pp_tps_median": med(dp["pp_tps"]),
            "runs": len(dp["pp_tps"]),
        })
    return {
        "betterbench_version": d["betterbench_version"], "corpus_version": d["corpus_version"],
        "passes": cfg["runs_per_category"], "warmup": cfg["warmup"], "greedy": cfg["greedy"],
        "unique_nonce": cfg["unique_nonce"], "max_model_len": cfg.get("max_model_len"),
        "combined_decode_tps": combined, "single_stream_ok": ok_n, "single_stream_failed": fail_n,
        "cached_token_requests": cached, "per_category": per_cat, "concurrency": conc, "prefill": pre,
    }


def facts(base, arm):
    """Memory, KV, load-time and host-load facts from the serve log and GPU sampler."""
    import csv, re
    log = (base / f"serve_{arm}.log").read_text(errors="replace")
    first = lambda rx: (re.search(rx, log) or [None, None])[1]
    rows = list(csv.DictReader(open(base / f"gpu_samples_{arm}.csv")))
    load = sorted({r["ts"]: float(r["loadavg1"]) for r in rows}.values())
    target = ARM_GPUS[arm]
    foreign = [int(r["use_pct"]) for r in rows if int(r["gpu"]) in {4, 5, 6, 7} - target]
    host = [int(r["use_pct"]) for r in rows if int(r["gpu"]) < 4]
    return {
        "idle_cards_4_7_samples_over_5pct": sum(1 for u in foreign if u > 5),
        "idle_cards_4_7_samples": len(foreign),
        "cards_0_3_median_use_pct": sorted(host)[len(host) // 2],
        "weights_gib_per_gpu": float(first(r"Model loading took ([\d.]+) GiB")),
        "kv_cache_gib_per_gpu": float(first(r"Available KV cache memory: ([\d.]+) GiB")),
        "kv_cache_tokens": int(first(r"GPU KV cache size: ([\d,]+) tokens").replace(",", "")),
        "max_concurrency_64k": float(first(r"Maximum concurrency for 65,536 tokens per request: ([\d.]+)x")),
        "ready_after_s": int((base / f"cold_load_s_{arm}.txt").read_text()),
        "host_load1_median": load[len(load) // 2], "host_load1_p95": load[int(len(load) * 0.95)],
        "host_load1_max": load[-1],
    }


def round_tree(x, nd=3):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_tree(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_tree(v, nd) for v in x]
    return x


def annotate(ax, bars, fmt="{:.0f}", rot=0, size=8.5):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", rotation=rot, fontsize=size)


def save(fig, name):
    fig.savefig(CHARTS / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    allsum = {}
    for ps in PASSES:
        base = RESULTS / ps
        if base.exists():
            d = load(base)
            allsum[ps] = {a: {**summarize(d[a]), "facts": facts(base, a)} for a in ARMS_ORDER if a in d}
    extra = RESULTS / "pass2" / "betterbench_tp1m.json"
    if extra.exists():  # TP=1 with MAXBAT=2048, concurrency sweep only
        d = json.load(open(extra))
        allsum["extras"] = {"tp1_maxbat2048": {"concurrency": [{
            "level": lv["level"], "ok": lv["ok"], "requests": lv["requests"], "aggregate_tps": lv["aggregate_tps"],
            "ttft_ms_p50": med(lv["ttft_ms"]), "ttft_ms_p99": pct(lv["ttft_ms"], 99),
            "decode_tps_median": med(lv["decode_tps"])} for lv in d["concurrency"]],
            "cached_token_requests": sum(1 for lv in d["concurrency"] for x in lv["cached_tokens"] if (x or 0) > 0)}}
    (RESULTS / "summary_tables.json").write_text(json.dumps(round_tree(allsum), indent=1, sort_keys=True) + "\n")
    data = load()
    arms = [a for a in ARMS_ORDER if a in data]
    S = {a: allsum[MAIN][a] for a in arms}

    # --- headline: single-stream decode by category + aggregate decode vs concurrency
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    cats = [c for c in CATS if all(c in S[a]["per_category"] for a in arms)]
    groups = cats + ["combined"]
    x = np.arange(len(groups))
    wd = 0.8 / len(arms)
    for i, a in enumerate(arms):
        vals = [S[a]["per_category"][c]["decode_tps_median"] for c in cats] + [S[a]["combined_decode_tps"]]
        bars = a1.bar(x + (i - (len(arms) - 1) / 2) * wd, vals, wd, color=COLOR[a], label=LABEL[a])
        annotate(a1, bars, rot=90, size=8)
    a1.set_xticks(x, groups, rotation=35, ha="right", rotation_mode="anchor")
    a1.set_ylabel("Decode throughput, 1 stream (tok/s, higher is better)")
    a1.set_title("Single-stream decode by category")
    a1.margins(y=0.16)
    levels = sorted({lv["level"] for a in arms for lv in S[a]["concurrency"]})
    for a in arms:
        ys = [next(lv["aggregate_tps"] for lv in S[a]["concurrency"] if lv["level"] == l) for l in levels]
        a2.plot(levels, ys, "-o", color=COLOR[a], lw=2, ms=6, label=LABEL[a])
        for l, y in zip(levels, ys):
            dx, dy, ha = {"tp1": (0, -14, "center"), "tp2": (9, -13, "left"), "tp4": (0, 7, "center")}[a]
            a2.annotate(f"{y:.0f}", (l, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.5)
    a2.set_xscale("log", base=2)
    a2.set_xticks(levels, [str(l) for l in levels])
    a2.set_xlabel("Concurrent requests (c)")
    a2.set_ylabel("Aggregate decode (tok/s, higher is better)")
    a2.set_title("Aggregate decode vs concurrency")
    a2.margins(y=0.14)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(arms), frameon=False)
    fig.suptitle("Qwen4-35B-A3B HI2 on V620: TP=1, TP=2 and TP=4")
    save(fig, "headline.png")

    # --- prefill throughput and TTFT by depth
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6), layout="constrained")
    for a in arms:
        px = [p["prompt_tokens_median"] for p in S[a]["prefill"]]
        a1.plot(px, [p["pp_tps_median"] for p in S[a]["prefill"]], "-o", color=COLOR[a], lw=2, label=LABEL[a])
        a2.plot(px, [p["ttft_ms_p50"] / 1000 for p in S[a]["prefill"]], "-o", color=COLOR[a], lw=2)
        for p in S[a]["prefill"]:
            a1.annotate(f"{p['pp_tps_median']:.0f}", (p["prompt_tokens_median"], p["pp_tps_median"]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
            if p["prompt_tokens_median"] > 20000 and a != "tp2":  # label the extremes; the report table has all
                a2.annotate(f"{p['ttft_ms_p50'] / 1000:.1f}", (p["prompt_tokens_median"], p["ttft_ms_p50"] / 1000),
                            xytext=(0, 6 if a == "tp1" else -13), textcoords="offset points", ha="center", fontsize=8)
    for ax, yl, t in ((a1, "Prefill throughput (tok/s, higher is better)", "Cold prefill throughput by prompt length"),
                      (a2, "TTFT p50 (s, lower is better)", "Cold time to first token by prompt length")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Prompt tokens (actual, from usage)")
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.margins(y=0.14)
    if arms:
        ticks = [p["prompt_tokens_median"] for p in S[arms[0]]["prefill"]]
        for ax in (a1, a2):
            ax.set_xticks(ticks, [f"{t / 1000:.0f}K" for t in ticks])
            ax.minorticks_off()
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(arms), frameon=False)
    save(fig, "prefill_and_ttft.png")

    # --- per-request decode and TTFT under load
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6), layout="constrained")
    for a in arms:
        c = S[a]["concurrency"]
        a1.plot([x["level"] for x in c], [x["decode_tps_median"] for x in c], "-o", color=COLOR[a], lw=2, label=LABEL[a])
        a2.plot([x["level"] for x in c], [x["ttft_ms_p50"] for x in c], "-o", color=COLOR[a], lw=2)
        a2.plot([x["level"] for x in c], [x["ttft_ms_p99"] for x in c], "--s", color=COLOR[a], lw=1.4, ms=5, mfc="white")
        for x in c:
            a1.annotate(f"{x['decode_tps_median']:.0f}", (x["level"], x["decode_tps_median"]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8.5)
    for ax, yl, t in ((a1, "Per-request decode (tok/s, higher is better)", "Per-request decode vs concurrency"),
                      (a2, "TTFT (ms, lower is better)", "TTFT under load: p50 solid, p99 dashed")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(levels, [str(l) for l in levels])
        ax.minorticks_off()
        ax.set_xlabel("Concurrent requests (c)")
        ax.set_ylabel(yl)
        ax.set_title(t)
        ax.margins(y=0.14)
    a2.set_yscale("log")
    a2.set_ylabel("TTFT (ms, log scale, lower is better)")
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(arms), frameon=False)
    save(fig, "concurrency_latency.png")


if __name__ == "__main__":
    main()
