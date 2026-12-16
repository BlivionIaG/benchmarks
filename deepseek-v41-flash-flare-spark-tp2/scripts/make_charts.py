#!/usr/bin/env python3
"""Generate summary_tables.json and charts/*.png from sanitized results/.

Reads only results/. Writes results/summary_tables.json and charts/*.png.
Re-running on unchanged results reproduces summary_tables.json byte for byte.
"""
from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
CHARTS = Path(os.environ.get("CHARTS_DIR", ROOT / "charts"))
CHARTS.mkdir(parents=True, exist_ok=True)

CATS = ["code", "reasoning", "prose", "json", "file_edit", "summarization", "math", "chat"]
SUITES = ["coding", "livecodebench", "knowledge_work"]
SUITE_LABEL = {"coding": "Coding", "livecodebench": "LiveCodeBench", "knowledge_work": "Knowledge Work"}
SUITE_COLOR = {"coding": "#2F6DB5", "livecodebench": "#E07B00", "knowledge_work": "#2E9E5B"}

COLOR_BB = "#2F6DB5"
COLOR_EXT = "#E07B00"
COLOR_ADAPT = "#7C3AED"
COLOR_R0 = "#2F6DB5"
COLOR_R1 = "#2E9E5B"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def med(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else float("nan")


def mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def round_tree(x, nd: int = 3):
    if isinstance(x, float):
        return None if np.isnan(x) else round(x, nd)
    if isinstance(x, dict):
        return {k: round_tree(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_tree(v, nd) for v in x]
    return x


def save(fig, name: str, bg: str = "white") -> None:
    fig.savefig(CHARTS / name, dpi=180, bbox_inches="tight", facecolor=bg)
    plt.close(fig)


def summarize_betterbench(d: dict) -> dict:
    cfg = d["config"]
    w = cfg["weights"]
    per_cat, ok_n, fail_n, cached = {}, 0, 0, 0
    all_gaps = []
    all_ttft = []
    for c, runs in d["single_stream"].items():
        ok = [r for r in runs if r["ok"]]
        ok_n += len(ok)
        fail_n += len(runs) - len(ok)
        cached += sum(1 for r in runs if (r.get("cached_tokens") or 0) > 0)
        for r in ok:
            all_ttft.append(r["ttft_ms"])
            all_gaps.extend(r.get("update_gaps_ms") or [])
        per_cat[c] = {
            "passes_ok": len(ok),
            "decode_tps_median": med([r["decode_tps"] for r in ok]),
            "decode_tps_mean": mean([r["decode_tps"] for r in ok]),
            "ttft_ms_p50": med([r["ttft_ms"] for r in ok]),
            "ttft_ms_p99": pct([r["ttft_ms"] for r in ok], 99),
            "tokens_per_update": med([r["tokens_per_update"] for r in ok if r.get("tokens_per_update")]),
            "truncated": sum(1 for r in ok if r.get("finish_reason") == "length"),
            "truncated_in_reasoning": sum(1 for r in ok if r.get("truncated_in_reasoning")),
        }
    wsum = sum(w[c] for c in w if c in per_cat)
    combined = sum(w[c] * per_cat[c]["decode_tps_median"] for c in w if c in per_cat) / wsum
    conc = []
    for lv in d["concurrency"]:
        cached += sum(1 for x in lv.get("cached_tokens", []) if (x or 0) > 0)
        conc.append({
            "level": lv["level"],
            "ok": lv["ok"],
            "requests": lv["requests"],
            "aggregate_tps": lv["aggregate_tps"],
            "decode_tps_median": med(lv["decode_tps"]),
            "ttft_ms_p50": med(lv["ttft_ms"]),
            "ttft_ms_p99": pct(lv["ttft_ms"], 99),
        })
    pre = []
    for dp in d["prefill"]:
        cached += sum(1 for x in dp.get("cached_tokens", []) if (x or 0) > 0)
        pre.append({
            "target_depth": dp["target_depth"],
            "prompt_tokens_median": med(dp["prompt_tokens"]),
            "ttft_ms_p50": med(dp["ttft_ms"]),
            "pp_tps_median": med(dp["pp_tps"]),
            "runs": len(dp["pp_tps"]),
        })
    return {
        "betterbench_version": d["betterbench_version"],
        "corpus_version": d["corpus_version"],
        "passes": cfg["runs_per_category"],
        "warmup": cfg["warmup"],
        "greedy": cfg["greedy"],
        "unique_nonce": cfg["unique_nonce"],
        "max_model_len": cfg.get("max_model_len"),
        "combined_decode_tps": combined,
        "ttft_ms_p50_all": med(all_ttft),
        "update_gap_p99_ms": pct(all_gaps, 99) if all_gaps else None,
        "single_stream_ok": ok_n,
        "single_stream_failed": fail_n,
        "cached_token_requests": cached,
        "per_category": per_cat,
        "concurrency": conc,
        "prefill": pre,
    }


def summarize_specbench_arm(path: Path, draft_n: int, mode: str) -> dict:
    d = json.loads(path.read_text())
    by_suite = {}
    all_tps, all_acc, cached_hits = [], [], 0
    for s in SUITES:
        rows = d["specbench"][s]
        tps = [r["client_decode_tok_s"] for r in rows if r.get("client_decode_tok_s")]
        stps = [r["server_decode_tok_s"] for r in rows if r.get("server_decode_tok_s")]
        accs = [r["acceptance_rate"] * 100.0 for r in rows if r.get("acceptance_rate") is not None]
        ttfts = [r["ttft_s"] * 1000.0 for r in rows]
        d_n = sum(r.get("draft_n") or 0 for r in rows)
        d_a = sum(r.get("draft_n_accepted") or 0 for r in rows)
        cached_hits += sum(1 for r in rows if (r.get("cached_tokens") or 0) > 0)
        all_tps.extend(tps)
        all_acc.extend(accs)
        by_suite[s] = {
            "n": len(rows),
            "mean_decode_tok_s": mean(tps),
            "median_decode_tok_s": med(tps),
            "mean_server_tok_s": mean(stps),
            "ttft_p50_ms": med(ttfts),
            "draft_n_total": d_n,
            "draft_accepted_total": d_a,
            "acceptance_rate_pct": (100.0 * d_a / d_n) if d_n > 0 else None,
            "mean_acceptance_pct": mean(accs) if accs else None,
        }
    return {
        "arm": d["arm"],
        "draft_n": draft_n,
        "mode": mode,
        "overall_mean_tok_s": mean(all_tps),
        "overall_median_tok_s": med(all_tps),
        "cached_token_requests": cached_hits,
        "by_suite": by_suite,
    }


def summarize_telemetry(csv_path: Path) -> dict:
    rows = list(csv.DictReader(csv_path.open()))
    if not rows:
        return {}
    temps = [float(r["temp_c"]) for r in rows if r.get("temp_c")]
    pwrs = [float(r["power_w"]) for r in rows if r.get("power_w")]
    utils = [float(r["gpu_util_pct"]) for r in rows if r.get("gpu_util_pct")]
    loads = [float(r["loadavg1"]) for r in rows if r.get("loadavg1")]
    avails = [float(r["mem_avail_gib"]) for r in rows if r.get("mem_avail_gib")]
    return {
        "samples": len(rows),
        "gpu_util_median_pct": med(utils),
        "temp_median_c": med(temps),
        "temp_max_c": max(temps) if temps else None,
        "power_median_w": med(pwrs),
        "power_max_w": max(pwrs) if pwrs else None,
        "mem_avail_min_gib": min(avails) if avails else None,
        "load1_median": med(loads),
        "load1_max": max(loads) if loads else None,
    }


def parse_serve_facts(log_path: Path) -> dict:
    txt = log_path.read_text(errors="replace")
    def first(rx):
        m = re.search(rx, txt)
        return m.group(1) if m else None
    kv_toks = first(r"([\d]+) KV tokens")
    loaded = first(r"per GPU: ([\d.]+) GiB loaded")
    kv_gib = first(r"Allocate cache\.\s+([\d.]+) GiB") or first(r"([\d.]+) GiB cache budget")
    kv_pages = first(r"([\d]+) KV pages")
    return {
        "loaded_gib_per_gpu": float(loaded) if loaded else None,
        "kv_cache_gib_per_gpu": float(kv_gib) if kv_gib else None,
        "kv_pages": int(kv_pages) if kv_pages else None,
        "kv_tokens": int(kv_toks) if kv_toks else None,
    }


def main() -> None:
    summary: dict = {}

    bb_path = RESULTS / "betterbench_tp2_mtp7_adaptive.json"
    bb = summarize_betterbench(json.loads(bb_path.read_text())) if bb_path.exists() else None
    if bb:
        summary["betterbench"] = bb

    # Extended + SpecBench adaptive
    ext_path = RESULTS / "specbench_mtp7_adaptive.json"
    ext_raw = json.loads(ext_path.read_text()) if ext_path.exists() else None
    if ext_raw:
        if "concurrency_extended" in ext_raw:
            summary["concurrency_extended"] = [
                {k: v for k, v in row.items() if k != "items"}
                for row in ext_raw["concurrency_extended"]
            ]
        if "long_context_needle" in ext_raw:
            summary["long_context_needle"] = [
                {
                    "target_tokens": r["target_tokens"],
                    "prompt_tokens": r["prompt_tokens"],
                    "cached_tokens": r["cached_tokens"],
                    "ttft_s": r["ttft_s"],
                    "client_prefill_tok_s": r["client_prefill_tok_s"],
                    "server_prefill_tok_s": r["server_prefill_tok_s"],
                    "recalled": r["recalled"],
                }
                for r in ext_raw["long_context_needle"]
            ]
        if "vision" in ext_raw:
            summary["vision"] = [
                {
                    "case": r["case"],
                    "resolution": r["resolution"],
                    "prompt_tokens": r["prompt_tokens"],
                    "completion_tokens": r["completion_tokens"],
                    "ttft_ms": r["ttft_s"] * 1000.0,
                    "wall_s": r["total_wall_s"],
                    "passed": r["passed"],
                }
                for r in ext_raw["vision"]
            ]

    # SpecBench MTP sweep
    fixed_points = []
    for n in (0, 1, 2, 3, 4, 5, 7):
        p = RESULTS / f"specbench_mtp{n}_fixed.json"
        if p.exists():
            fixed_points.append(summarize_specbench_arm(p, n, "fixed"))
    adaptive_pt = summarize_specbench_arm(ext_path, 7, "adaptive") if ext_path.exists() else None

    if fixed_points:
        base_pt = fixed_points[0]
        base_n = base_pt["draft_n"]
        for pt in fixed_points + ([adaptive_pt] if adaptive_pt else []):
            pt["overall_speedup_vs_base"] = pt["overall_mean_tok_s"] / base_pt["overall_mean_tok_s"]
            for s in SUITES:
                pt["by_suite"][s]["speedup_vs_base"] = (
                    pt["by_suite"][s]["mean_decode_tok_s"] / base_pt["by_suite"][s]["mean_decode_tok_s"]
                )
        summary["specbench_mtp_sweep"] = {
            "baseline_draft_n": base_n,
            "fixed": fixed_points,
            "adaptive_default": adaptive_pt,
        }

    # Telemetry & serve facts
    tel = {}
    for label, fname in (("spark_2_rank0", "gpu_samples_betterbench_rank0.csv"), ("spark_1_rank1", "gpu_samples_betterbench_rank1.csv")):
        p = RESULTS / fname
        if p.exists():
            tel[label] = summarize_telemetry(p)
    if tel:
        summary["telemetry_betterbench"] = tel

    serve_log = RESULTS / "serve_rank0.log"
    if serve_log.exists():
        summary["serve_facts"] = parse_serve_facts(serve_log)
    lil_path = RESULTS / "lil_bench_standard.json"
    if lil_path.exists():
        ld = json.loads(lil_path.read_text())
        summary["lil_bench_standard"] = {
            "schema": ld.get("schema"),
            "standard": ld.get("standard"),
            "profile": ld.get("profile"),
            "status": ld.get("status"),
            "client_version": (ld.get("client") or {}).get("version"),
            "summary": ld.get("summary"),
        }
    lil_opt_path = RESULTS / "lil_bench_standard_opt.json"
    if lil_opt_path.exists():
        ldo = json.loads(lil_opt_path.read_text())
        summary["lil_bench_standard_opt"] = {
            "schema": ldo.get("schema"),
            "standard": ldo.get("standard"),
            "profile": ldo.get("profile"),
            "status": ldo.get("status"),
            "client_version": (ldo.get("client") or {}).get("version"),
            "summary": ldo.get("summary"),
        }
    sb_opt_path = RESULTS / "specbench_opt_n7.json"
    if sb_opt_path.exists():
        summary["specbench_opt_n7"] = summarize_specbench_arm(sb_opt_path, 7, "adaptive")

    (RESULTS / "summary_tables.json").write_text(json.dumps(round_tree(summary), indent=2, sort_keys=True) + "\n")

    # ------------------------------------------------------------------
    # Chart 1: headline.png (BetterBench single-stream + concurrency)
    # ------------------------------------------------------------------
    if bb:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.9), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
        cats = [c for c in CATS if c in bb["per_category"]]
        groups = cats + ["combined"]
        vals = [bb["per_category"][c]["decode_tps_median"] for c in cats] + [bb["combined_decode_tps"]]
        colors = [COLOR_BB] * len(cats) + [COLOR_EXT]
        x = np.arange(len(groups))
        bars = a1.bar(x, vals, width=0.68, color=colors)
        for b in bars:
            h = b.get_height()
            a1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        a1.set_xticks(x, groups, rotation=35, ha="right", rotation_mode="anchor")
        a1.set_ylabel("Median decode throughput (tok/s, higher is better)")
        a1.set_title("BetterBench single-stream decode (MTP N=7 adaptive)")
        a1.margins(y=0.16)

        bb_c = [row["level"] for row in bb["concurrency"]]
        bb_agg = [row["aggregate_tps"] for row in bb["concurrency"]]
        a2.plot(bb_c, bb_agg, "-o", color=COLOR_BB, lw=2.2, ms=6.5, label="BetterBench (48 req/level, c=1..8)")
        for l, y in zip(bb_c, bb_agg):
            a2.annotate(f"{y:.0f}", (l, y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8.5, color=COLOR_BB)

        if "concurrency_extended" in summary:
            ex_c = [row["concurrency"] for row in summary["concurrency_extended"]]
            ex_agg = [row["aggregate_decode_tok_s"] for row in summary["concurrency_extended"]]
            a2.plot(ex_c, ex_agg, "--s", color=COLOR_EXT, lw=2.0, ms=6, mfc="white", label="Extended coding sweep (c=1..16)")
            for l, y in zip(ex_c, ex_agg):
                if l in (12, 16) or l not in bb_c:
                    a2.annotate(f"{y:.0f}", (l, y), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=COLOR_EXT)

        all_levels = sorted(set(bb_c + ([r["concurrency"] for r in summary.get("concurrency_extended", [])])))
        a2.set_xscale("log", base=2)
        a2.set_xticks(all_levels, [str(l) for l in all_levels])
        a2.minorticks_off()
        a2.set_xlabel("Concurrent requests (c)")
        a2.set_ylabel("Aggregate decode (tok/s, higher is better)")
        a2.set_title("Aggregate decode vs concurrency")
        a2.margins(y=0.18)
        h, l = a2.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
        fig.suptitle("DeepSeek-V4.1-Flash TrellisMX 2.35 bpw on 2× DGX Spark (FLARE TP=2)")
        save(fig, "headline.png")

    # ------------------------------------------------------------------
    # Chart 2: specbench_mtp_sweep.png (SpecBench light-card aesthetic)
    # ------------------------------------------------------------------
    if "specbench_mtp_sweep" in summary:
        fixed = summary["specbench_mtp_sweep"]["fixed"]
        adapt = summary["specbench_mtp_sweep"]["adaptive_default"]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.2), layout="constrained")
        fig.set_facecolor("#F4F6FA")
        for ax in (a1, a2):
            ax.set_facecolor("#FFFFFF")
            for sp in ("top", "right", "bottom", "left"):
                ax.spines[sp].set_visible(True)
                ax.spines[sp].set_color("#E2E8F0")
        xs = [pt["draft_n"] for pt in fixed]
        for s in SUITES:
            ys = [pt["by_suite"][s]["mean_decode_tok_s"] for pt in fixed]
            a1.plot(xs, ys, "-o", color=SUITE_COLOR[s], lw=2.4, ms=6.5, label=SUITE_LABEL[s])
            a1.axhline(ys[0], color=SUITE_COLOR[s], ls=":", lw=1.0, alpha=0.55)
            # Peak marker
            pi = int(np.argmax(ys))
            a1.scatter([xs[pi]], [ys[pi]], s=140, facecolors="none", edgecolors=SUITE_COLOR[s], linewidths=1.8, zorder=6)
            spd = fixed[pi]["by_suite"][s]["speedup_vs_base"]
            peak_off = {"coding": (0, -17), "livecodebench": (0, 9), "knowledge_work": (-8, 9)}[s]
            a1.annotate(f"{ys[pi]:.1f} ({spd:.2f}×)", (xs[pi], ys[pi]), xytext=peak_off,
                        textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=SUITE_COLOR[s])
            if adapt:
                ay = adapt["by_suite"][s]["mean_decode_tok_s"]
                a1.scatter([7.6], [ay], marker="D", s=60, color=SUITE_COLOR[s], edgecolor="#1E293B", linewidth=1.0, zorder=7)
                a1.annotate(f"{ay:.1f}", (7.6, ay), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                            fontsize=8, color=SUITE_COLOR[s])

            # Acceptance rate panel (N >= 1)
            xs_acc = [pt["draft_n"] for pt in fixed if pt["draft_n"] > 0]
            ys_acc = [pt["by_suite"][s]["acceptance_rate_pct"] for pt in fixed if pt["draft_n"] > 0]
            a2.plot(xs_acc, ys_acc, "-o", color=SUITE_COLOR[s], lw=2.4, ms=6.5)
            for x_v, y_v in zip(xs_acc, ys_acc):
                if x_v in (1, 4, 7):
                    if s == "knowledge_work":
                        off = (0, 8)
                    elif s == "coding":
                        off = (0, -14)
                    else:
                        off = (14, 0) if x_v == 1 else (0, 8) if x_v == 7 else (0, 0)
                    if not (s == "livecodebench" and x_v in (4, 7)):
                        a2.annotate(f"{y_v:.0f}%", (x_v, y_v), xytext=off, textcoords="offset points",
                                    ha="center", fontsize=8, color=SUITE_COLOR[s])
            if adapt and adapt["by_suite"][s]["acceptance_rate_pct"] is not None:
                ay_acc = adapt["by_suite"][s]["acceptance_rate_pct"]
                a2.scatter([7.6], [ay_acc], marker="D", s=60,
                           color=SUITE_COLOR[s], edgecolor="#1E293B", linewidth=1.0, zorder=7)
                a2.annotate(f"{ay_acc:.0f}%", (7.6, ay_acc), xytext=(6, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=8, color=SUITE_COLOR[s])
        base_n = summary["specbench_mtp_sweep"]["baseline_draft_n"]
        a1.set_xticks(xs + ([7.6] if adapt else []), [str(x) for x in xs] + (["7\nadapt"] if adapt else []))
        a1.set_xlim(min(xs) - 0.45, 8.5 if adapt else max(xs) + 0.6)
        a1.set_xlabel(f"MTP draft tokens N (fixed; baseline N={base_n}; diamond = adaptive default)")
        a1.set_ylabel("Mean decode throughput (tok/s, higher is better)")
        a1.set_title("SpecBench throughput vs MTP draft depth")
        a1.margins(y=0.18)

        xs_pos = [x for x in xs if x > 0]
        a2.set_xticks(xs_pos + ([7.6] if adapt else []), [str(x) for x in xs_pos] + (["7\nadapt"] if adapt else []))
        a2.set_xlim(0.6, 8.3 if adapt else max(xs_pos) + 0.5)
        a2.set_ylim(0, 105)
        a2.set_xlabel("MTP draft tokens N (diamond = adaptive default)")
        a2.set_ylabel("Draft token acceptance rate (%, higher is better)")
        a2.set_title("MTP acceptance rate by suite")

        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle("SpecBench MTP Draft-Token Sweep (merveenoyan/specbench frozen suites)")
        save(fig, "specbench_mtp_sweep.png", bg="#F4F6FA")

    # ------------------------------------------------------------------
    # Chart 3: concurrency_latency.png
    # ------------------------------------------------------------------
    if bb:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.6), layout="constrained")
        bb_c = [r["level"] for r in bb["concurrency"]]
        a1.plot(bb_c, [r["decode_tps_median"] for r in bb["concurrency"]], "-o", color=COLOR_BB, lw=2.2, label="BetterBench (c=1..8)")
        for r in bb["concurrency"]:
            a1.annotate(f"{r['decode_tps_median']:.1f}", (r["level"], r["decode_tps_median"]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8.5, color=COLOR_BB)
        a2.plot(bb_c, [r["ttft_ms_p50"] for r in bb["concurrency"]], "-o", color=COLOR_BB, lw=2.2, label="BetterBench TTFT p50")
        a2.plot(bb_c, [r["ttft_ms_p99"] for r in bb["concurrency"]], "--s", color=COLOR_BB, lw=1.4, ms=5, mfc="white", label="BetterBench TTFT p99")

        if "concurrency_extended" in summary:
            ex = summary["concurrency_extended"]
            ex_c = [r["concurrency"] for r in ex]
            a1.plot(ex_c, [r["per_stream_median_tok_s"] for r in ex], "--s", color=COLOR_EXT, lw=2.0, ms=5.5, mfc="white", label="Extended coding (c=1..16)")
            for r in ex:
                if r["concurrency"] in (12, 16):
                    a1.annotate(f"{r['per_stream_median_tok_s']:.1f}", (r["concurrency"], r["per_stream_median_tok_s"]),
                                xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color=COLOR_EXT)
            a2.plot(ex_c, [r["ttft_p50_ms"] for r in ex], "-^", color=COLOR_EXT, lw=1.8, ms=5.5, label="Extended TTFT p50")
            a2.plot(ex_c, [r["ttft_p99_ms"] for r in ex], ":^", color=COLOR_EXT, lw=1.3, ms=5, mfc="white", label="Extended TTFT p99")

        all_levels = sorted(set(bb_c + ([r["concurrency"] for r in summary.get("concurrency_extended", [])])))
        for ax in (a1, a2):
            ax.set_xscale("log", base=2)
            ax.set_xticks(all_levels, [str(l) for l in all_levels])
            ax.minorticks_off()
            ax.set_xlabel("Concurrent requests (c)")
            ax.margins(y=0.16)
        a1.set_ylabel("Per-request median decode (tok/s, higher is better)")
        a1.set_title("Per-request decode vs concurrency")
        a1.legend(loc="upper right", frameon=False, fontsize=9)
        a2.set_yscale("log")
        a2.set_ylabel("TTFT (ms, log scale, lower is better)")
        a2.set_title("TTFT under load: p50 solid, p99 dashed")
        h2, l2 = a2.get_legend_handles_labels()
        fig.legend(h2, l2, loc="outside lower center", ncol=4, frameon=False)
        save(fig, "concurrency_latency.png")

    # ------------------------------------------------------------------
    # Chart 4: prefill_and_longctx.png
    # ------------------------------------------------------------------
    if bb or "long_context_needle" in summary:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")
        all_ticks = []
        if bb:
            bx = [p["prompt_tokens_median"] for p in bb["prefill"]]
            by = [p["pp_tps_median"] for p in bb["prefill"]]
            bt = [p["ttft_ms_p50"] / 1000.0 for p in bb["prefill"]]
            all_ticks.extend(bx)
            a1.plot(bx, by, "-o", color=COLOR_BB, lw=2.2, ms=6.5, label="BetterBench prefill (8 runs/depth)")
            a2.plot(bx, bt, "-o", color=COLOR_BB, lw=2.2, ms=6.5)
            for x_v, y_v in zip(bx, by):
                dy = -14 if x_v > 40000 else 7
                a1.annotate(f"{y_v:.0f}", (x_v, y_v), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=COLOR_BB)
        if "long_context_needle" in summary:
            lc = summary["long_context_needle"]
            lx = [r["prompt_tokens"] for r in lc]
            ly = [r["client_prefill_tok_s"] for r in lc]
            lt = [r["ttft_s"] for r in lc]
            all_ticks.extend(lx)
            a1.plot(lx, ly, "--s", color=COLOR_EXT, lw=2.0, ms=6, mfc="white", label="Extended 4K..945K needle (100% recall)")
            a2.plot(lx, lt, "--s", color=COLOR_EXT, lw=2.0, ms=6, mfc="white")
            for r in lc:
                if r["prompt_tokens"] >= 60000:
                    a1.annotate(f"{r['client_prefill_tok_s']:.0f}", (r["prompt_tokens"], r["client_prefill_tok_s"]),
                                xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=COLOR_EXT)
                    a2.annotate(f"{r['ttft_s']:.1f}s", (r["prompt_tokens"], r["ttft_s"]),
                                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=COLOR_EXT)

        tick_pts = [2000, 4000, 8000, 16000, 32000, 64000, 131072, 262144, 524288, 944757]
        tick_lbl = ["2K", "4K", "8K", "16K", "32K", "64K", "128K", "256K", "512K", "945K"]
        for ax in (a1, a2):
            ax.set_xscale("log", base=2)
            ax.set_xticks(tick_pts, tick_lbl, rotation=35, ha="right", rotation_mode="anchor")
            ax.minorticks_off()
            ax.set_xlabel("Actual prompt tokens (from usage)")
            ax.margins(y=0.20)
        a1.set_ylabel("Cold prefill throughput (tok/s, higher is better)")
        a1.set_title("Cold prefill throughput: 1.5K to 945K tokens")
        a2.set_yscale("log")
        a2.set_ylabel("Cold TTFT (s, log scale, lower is better)")
        a2.set_title("Cold time to first token: 1.5K to 945K tokens")
        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
        save(fig, "prefill_and_longctx.png")

    # ------------------------------------------------------------------
    # Chart 5: telemetry_and_footprint.png
    # ------------------------------------------------------------------
    r0_csv = RESULTS / "gpu_samples_betterbench_rank0.csv"
    r1_csv = RESULTS / "gpu_samples_betterbench_rank1.csv"
    if r0_csv.exists() and r1_csv.exists():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")
        for path, label, col in ((r0_csv, "spark-2 (rank 0)", COLOR_R0), (r1_csv, "spark-1 (rank 1)", COLOR_R1)):
            rows = list(csv.DictReader(path.open()))
            mins = [i * 5.0 / 60.0 for i in range(len(rows))]
            temps = [float(r["temp_c"]) if r.get("temp_c") else np.nan for r in rows]
            pwrs = [float(r["power_w"]) if r.get("power_w") else np.nan for r in rows]
            a1.plot(mins, temps, lw=1.6, color=col, label=label)
            a2.plot(mins, pwrs, lw=1.6, color=col, label=label)
        a1.set_xlabel("Elapsed BetterBench time (minutes)")
        a1.set_ylabel("GB10 GPU temperature (°C, lower is better)")
        a1.set_title("Dual-Spark thermal trace during BetterBench")
        a1.margins(y=0.15)
        a2.set_xlabel("Elapsed BetterBench time (minutes)")
        a2.set_ylabel("GB10 GPU power draw (W)")
        a2.set_title("Dual-Spark power draw during BetterBench")
        a2.margins(y=0.15)
        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
        save(fig, "telemetry_and_footprint.png")

    # ------------------------------------------------------------------
    # Chart 6: lil_bench_matrix.png (LIL Bench standard/1 concurrency x context)
    # ------------------------------------------------------------------
    if "lil_bench_standard" in summary:
        lsum = summary["lil_bench_standard"]["summary"]
        dec = lsum["decode"]
        ctxs = sorted({r["context"] for r in dec})
        concs = sorted({r["concurrency"] for r in dec})
        ctx_labels = ["0K" if c == 0 else f"{c // 1024}K" for c in ctxs]
        by_key = {(r["concurrency"], r["context"]): r for r in dec}

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")
        x = np.arange(len(ctxs))
        wd = 0.25
        c_colors = {1: "#2F6DB5", 8: "#E07B00", 16: "#2E9E5B"}
        for i, c in enumerate(concs):
            vals = [by_key[(c, ctx)]["tok_s"] for ctx in ctxs]
            bars = a1.bar(x + (i - (len(concs) - 1) / 2) * wd, vals, wd, color=c_colors.get(c, "#7C3AED"), label=f"C={c}")
            for b in bars:
                h = b.get_height()
                a1.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        a1.set_xticks(x, ctx_labels)
        a1.set_xlabel("Context length (prompt tokens)")
        a1.set_ylabel("Sustained aggregate decode (tok/s, higher is better)")
        a1.set_title("LIL Bench sustained aggregate decode (30 s/cell)")
        a1.margins(y=0.16)

        for i, c in enumerate(concs):
            pu = [by_key[(c, ctx)]["per_user_tok_s"] for ctx in ctxs]
            ac = [by_key[(c, ctx)]["spec_accept_length"] for ctx in ctxs]
            a2.plot(x, pu, "-o", color=c_colors.get(c, "#7C3AED"), lw=2.2, ms=6.5, label=f"C={c}")
            for xi, yv, av in zip(x, pu, ac):
                dy = 8 if c != 16 else -15
                a2.annotate(f"{yv:.1f} ({av:.2f}t/s)", (xi, yv), xytext=(0, dy),
                            textcoords="offset points", ha="center", fontsize=8, color=c_colors.get(c, "#7C3AED"))
        a2.set_xticks(x, ctx_labels)
        a2.set_xlim(-0.35, len(ctxs) - 0.65)
        a2.set_xlabel("Context length (prompt tokens)")
        a2.set_ylabel("Per-user decode (tok/s, higher is better)")
        a2.set_title("Per-user speed & accepted tokens/step (t/s)")
        a2.margins(y=0.22)

        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=len(concs), frameon=False)
        fig.suptitle("LIL Bench standard/1: Concurrency × Context Sustained Decode Matrix")
        save(fig, "lil_bench_matrix.png")

    # ------------------------------------------------------------------
    # Chart 7: optimization_ab.png (Baseline vs Optimized SM121 Core A/B)
    # ------------------------------------------------------------------
    if "lil_bench_standard" in summary and "lil_bench_standard_opt" in summary and "specbench_opt_n7" in summary:
        b_lil = summary["lil_bench_standard"]["summary"]
        o_lil = summary["lil_bench_standard_opt"]["summary"]
        b_map = {(r["concurrency"], r["context"]): r for r in b_lil["decode"]}
        o_map = {(r["concurrency"], r["context"]): r for r in o_lil["decode"]}

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.6, 4.9), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]})
        cells = [
            ("C1\n0K", (1, 0)),
            ("C1\n128K", (1, 131072)),
            ("C8\n0K", (8, 0)),
            ("C8\n128K", (8, 131072)),
            ("C16\n0K", (16, 0)),
            ("C16\n64K", (16, 65536)),
            ("C16\n128K", (16, 131072)),
        ]
        x = np.arange(len(cells))
        wd = 0.36
        b_vals = [b_map[k]["tok_s"] for _, k in cells]
        o_vals = [o_map[k]["tok_s"] for _, k in cells]
        a1.bar(x - wd / 2, b_vals, wd, color="#94A3B8", label="Baseline SM121 core")
        bars_o = a1.bar(x + wd / 2, o_vals, wd, color="#2E9E5B", label="Optimized SM121 core (PR #406 + #497)")
        for bi, bv, ov in zip(bars_o, b_vals, o_vals):
            pct = (ov - bv) / bv * 100.0
            a1.annotate(f"{ov:.1f}\n(+{pct:.1f}%)", (bi.get_x() + bi.get_width() / 2, ov),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#1E6B3E")
        a1.set_xticks(x, [lbl for lbl, _ in cells])
        a1.set_ylabel("LIL Bench sustained decode (tok/s, higher is better)")
        a1.set_title("LIL Bench standard/1 sustained decode A/B")
        a1.margins(y=0.22)

        b_sb = summary["specbench_mtp_sweep"]["adaptive_default"]
        o_sb = summary["specbench_opt_n7"]
        sb_labels = ["Coding", "LiveCode", "Knowledge", "Overall"]
        b_sb_vals = [b_sb["by_suite"][s]["mean_decode_tok_s"] for s in SUITES] + [b_sb["overall_mean_tok_s"]]
        o_sb_vals = [o_sb["by_suite"][s]["mean_decode_tok_s"] for s in SUITES] + [o_sb["overall_mean_tok_s"]]
        x2 = np.arange(len(sb_labels))
        a2.bar(x2 - wd / 2, b_sb_vals, wd, color="#94A3B8", label="Baseline SM121 core")
        bars_s = a2.bar(x2 + wd / 2, o_sb_vals, wd, color="#2E9E5B", label="Optimized SM121 core (PR #406 + #497)")
        for bi, bv, ov in zip(bars_s, b_sb_vals, o_sb_vals):
            pct = (ov - bv) / bv * 100.0
            a2.annotate(f"{ov:.1f}\n(+{pct:.1f}%)", (bi.get_x() + bi.get_width() / 2, ov),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.0, fontweight="bold", color="#1E6B3E")
        a2.set_xticks(x2, sb_labels)
        a2.set_ylabel("SpecBench N=7 adaptive mean decode (tok/s)")
        a2.set_title("SpecBench MTP N=7 adaptive single-stream A/B")
        a2.margins(y=0.22)

        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="outside lower center", ncol=2, frameon=False)
        fig.suptitle("SM121 Core Optimization A/B: PR #406 (Compressed Sparse MLA) + FlashInfer PR #497 (b12x MLA/mHC) + Resident Engram Scales")
        save(fig, "optimization_ab.png")

    print(f"Wrote {RESULTS / 'summary_tables.json'} and charts in {CHARTS}")


if __name__ == "__main__":
    main()
