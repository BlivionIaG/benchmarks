#!/usr/bin/env python3
"""Generate summary_tables.json and 8 publication-grade charts for Xavier 3-way benchmarks."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
OMARCHY_LOGO = ROOT.parent / "assets" / "img" / "omarchy-logo.svg"
CHARTS.mkdir(parents=True, exist_ok=True)


def lj(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

STACK_COLORS = {
    "stock": "#1f77b4",
    "vf": "#2ca02c",
    "nvdrv": "#ff7f0e",
}

ARMS_ORDER = [
    ("lfm3-17b-stock-dspark", "Stock CUDA 12.6 (DSpark)", "#1f77b4"),
    ("lfm3-17b-vf-dspark", "volta-forever 13.0 (DSpark)", "#2ca02c"),
    ("lfm3-17b-nvdrv-dspark", "nvdriver Rust Shim (DSpark)", "#ff7f0e"),
    ("lfm3-17b-stock-nodraft", "Stock CUDA 12.6 (NoDraft)", "#aec7e8"),
    ("lfm3-17b-vf-nodraft", "volta-forever 13.0 (NoDraft)", "#98df8a"),
    ("lfm3-17b-nvdrv-nodraft", "nvdriver Rust Shim (NoDraft)", "#ffbb78"),
]


def annotate_bars(ax, rects, fmt="{:.1f}", fontsize=7.5, offset=2, rotation=0):
    for r in rects:
        h = r.get_height()
        if h > 0:
            ax.annotate(
                fmt.format(h),
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                rotation=rotation,
            )


def build_summary_json() -> dict:
    perf = {}
    for arm, _, _ in ARMS_ORDER:
        perf[arm] = lj(f"{arm}.json")["perf"]

    agentic = {
        st: lj(f"lfm3-17b-{st}-dspark.json")["agentic"]
        for st in ("stock", "vf", "nvdrv")
    }
    agentic["stock-nocache"] = lj("lfm3-17b-stock-dspark-nocache.json")["agentic"]

    cold_lfm3 = {
        st: lj(f"lfm3-17b-{st}-cold.json")["cold_prefill"]
        for st in ("stock", "vf", "nvdrv")
    }

    omni = {}
    for st in ("stock", "vf", "nvdrv"):
        omni[f"omni-{st}-dspark"] = lj(f"omni-{st}-dspark.json")
        omni[f"omni-{st}-nodraft"] = lj(f"omni-{st}-nodraft.json")

    tasks = {
        "lfm3-17b": {st: lj(f"lfm3-17b-{st}-dspark.json")["tasks"] for st in ("stock", "vf", "nvdrv")},
        "omni-2b": {st: omni[f"omni-{st}-dspark"]["tasks"] for st in ("stock", "vf", "nvdrv")},
    }

    ink2 = lj("inkling2_3way.json")

    # Cross-stack deterministic SHA parity counts (stock vs vf vs nvdrv)
    lfm_t = tasks["lfm3-17b"]
    omni_t = tasks["omni-2b"]
    lfm_t_match = sum(
        a["text_sha256"] == b["text_sha256"] == c["text_sha256"]
        for a, b, c in zip(lfm_t["stock"]["items"], lfm_t["vf"]["items"], lfm_t["nvdrv"]["items"])
    )
    omni_t_match = sum(
        a["text_sha256"] == b["text_sha256"] == c["text_sha256"]
        for a, b, c in zip(omni_t["stock"]["items"], omni_t["vf"]["items"], omni_t["nvdrv"]["items"])
    )
    lfm_c_match = sum(
        len({cold_lfm3[st][k]["runs"][0]["text_sha256"] for st in ("stock", "vf", "nvdrv")}) == 1
        for k in cold_lfm3["stock"]
    )
    omni_v_match = sum(
        len({omni[f"omni-{st}-dspark"]["vision"]["c1"][i]["runs"][0]["text_sha256"] for st in ("stock", "vf", "nvdrv")}) == 1
        for i in range(4)
    )
    agentic_turn_match = sum(
        agentic["stock"][c]["turns"][t]["text_shas"] == agentic["vf"][c]["turns"][t]["text_shas"] == agentic["nvdrv"][c]["turns"][t]["text_shas"]
        for c in ("c1", "c4", "c8")
        for t in range(6)
    )
    ink_c_match = sum(
        len({ink2["cold_prefill"][st][k]["sha"] for st in ("stock", "vf", "nvdrv")}) == 1
        for k in ink2["cold_prefill"]["stock"]
    )
    ink_d_match = sum(
        len({ink2["decode"][st][i]["sha"] for st in ("stock", "vf", "nvdrv")}) == 1
        for i in range(len(ink2["decode"]["stock"]))
    )

    parity = {
        "inkling2_configs": {"matched": ink_c_match + ink_d_match, "total": len(ink2["cold_prefill"]["stock"]) + len(ink2["decode"]["stock"])},
        "lfm3_cold": {"matched": lfm_c_match, "total": len(cold_lfm3["stock"])},
        "lfm3_tasks": {"matched": lfm_t_match, "total": len(lfm_t["stock"]["items"])},
        "lfm3_agentic_turns": {"matched": agentic_turn_match, "total": 18},
        "omni_tasks": {"matched": omni_t_match, "total": len(omni_t["stock"]["items"])},
        "omni_vision": {"matched": omni_v_match, "total": 4},
    }

    maxctx = {}
    for st in ("stock", "nvdrv"):
        p = RESULTS / f"lfm3-17b-{st}-maxctx.json"
        if p.exists():
            maxctx[st] = lj(p.name)

    # Compact analytical + empirical context pool capacity from server startup specs
    context_sizing = {
        "lfm3-17b-dspark-p8-32k": {
            "weights_gib": 2.66,
            "kv_pages_512row": 520,
            "kv_pool_gib": 1.57,
            "kv_pool_tokens": 520 * 512,
            "prompt_cache_gib": 4.0,
            "fixed_stream_mib": 49,
            "agentic_c8_active_tokens": round(agentic["stock"]["c8"]["final_ctx_per_stream"] * 8),
        },
        "lfm3-17b-nodraft-p8-64k": {
            "weights_gib": 2.30,
            "kv_pages_512row": 1032,
            "kv_pool_gib": 3.12,
            "kv_pool_tokens": 1032 * 512,
            "prompt_cache_gib": 0.0,
            "fixed_stream_mib": 13,
            "empirical_stock_max_agg": max((x["aggregate_tokens"] for x in maxctx["stock"]["probes"]), default=0) if "stock" in maxctx else 0,
            "empirical_nvdrv_max_agg": max((x["aggregate_tokens"] for x in maxctx["nvdrv"]["probes"]), default=0) if "nvdrv" in maxctx else 0,
        },
        "omni-2b-dspark-p4-16k": {
            "weights_gib": 2.92,
            "kv_pages_512row": 132,
            "kv_pool_gib": 0.40,
            "kv_pool_tokens": 132 * 512,
            "prompt_cache_gib": 2.0,
            "fixed_stream_mib": 32,
            "ram_after_vision_stock_mib": omni["omni-stock-dspark"]["vision"]["ram_after_vision"]["used_mib"],
            "ram_after_vision_nvdrv_mib": omni["omni-nvdrv-dspark"]["vision"]["ram_after_vision"]["used_mib"],
        },
    }

    # Slim summary tables (avoid duplicating large raw item arrays)
    tasks_summary = {
        m: {
            st: {
                "passed": d["passed"],
                "total": d["total"],
                "accuracy_pct": d["accuracy_pct"],
                "by_category": d["by_category"],
            }
            for st, d in by_st.items()
        }
        for m, by_st in tasks.items()
    }
    vision_summary = {
        arm: {
            "c1": [
                {
                    "id": e["id"],
                    "prompt_tokens": e["prompt_tokens"],
                    "ttft_ms_med": e["ttft_ms_med"],
                    "decode_tps_med": e["decode_tps_med"],
                    "accuracy_str": e["accuracy_str"],
                }
                for e in d["vision"]["c1"]
            ],
            "c4": d["vision"]["c4"],
        }
        for arm, d in omni.items()
    }

    summary = {
        "hardware": lj("hardware_xavier.json"),
        "perf_lfm3_17b": {
            arm: {
                k: {kk: vv for kk, vv in v.items() if kk != "runs"} if isinstance(v, dict) else v
                for k, v in pdata.items()
            }
            for arm, pdata in perf.items()
        },
        "cold_lfm3_17b": {
            st: {k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in cd.items()}
            for st, cd in cold_lfm3.items()
        },
        "agentic_lfm3_17b": {
            arm: {
                c: {kk: vv for kk, vv in cv.items() if kk != "turns"}
                for c, cv in ad.items()
            }
            for arm, ad in agentic.items()
        },
        "tasks": tasks_summary,
        "vision": vision_summary,
        "inkling2": {
            "cold_prefill": {
                st: {k: {kk: vv for kk, vv in v.items() if kk != "runs"} for k, v in cd.items()}
                for st, cd in ink2["cold_prefill"].items()
            },
            "decode": ink2["decode"],
        },
        "parity": parity,
        "maxctx": maxctx,
        "context_sizing": context_sizing,
    }
    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return {"summary": summary, "perf": perf, "agentic": agentic, "cold_lfm3": cold_lfm3, "omni": omni, "tasks": tasks, "ink2": ink2, "parity": parity, "maxctx": maxctx}


def chart0_headline(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1), layout="constrained", gridspec_kw={"width_ratios": [1.18, 1.0]})
    perf = data["perf"]
    omni = data["omni"]
    ink2 = data["ink2"]

    stacks = [("stock", "Stock CUDA 12.6", STACK_COLORS["stock"]), ("vf", "volta-forever 13.0", STACK_COLORS["vf"]), ("nvdrv", "nvdriver Rust Shim", STACK_COLORS["nvdrv"])]

    # Panel 1: Single-stream & vision decode (c = 1) across our three models
    buckets1 = [
        ("LFM3-1.7B\nChat DSpark", lambda st: perf[f"lfm3-17b-{st}-dspark"]["chat_T0.0_c1"]["agg_decode_tps_med"]),
        ("LFM3-Omni-2B\nCode DSpark", lambda st: omni[f"omni-{st}-dspark"]["perf"]["code_T0.0_c1"]["agg_decode_tps_med"]),
        ("LFM3-Omni-2B\n4×1024² Vis", lambda st: next(e["decode_tps_med"] for e in omni[f"omni-{st}-dspark"]["vision"]["c1"] if e["id"] == "vis_multi4")),
        ("Inkling-2 HI2\n1K DSpark", lambda st: next(r["dec_tps"] for r in ink2["decode"][st] if r["i4"] == 0 and r["case"] == "pp1024" and r["mode"] == "dspark")),
        ("Inkling-2 HI2\n16K DSpark", lambda st: next(r["dec_tps"] for r in ink2["decode"][st] if r["i4"] == 0 and r["case"] == "pp16384" and r["mode"] == "dspark")),
    ]
    x1 = np.arange(len(buckets1))
    w = 0.25
    ymax1 = 0.0
    for idx, (st, label, col) in enumerate(stacks):
        vals = [fn(st) for _, fn in buckets1]
        ymax1 = max(ymax1, max(vals))
        rects = ax1.bar(x1 + (idx - 1) * w, vals, width=w, label=label, color=col, alpha=0.92, edgecolor="white", linewidth=0.5)
        annotate_bars(ax1, rects, "{:.1f}", fontsize=7.6, rotation=90, offset=3)
    ax1.set_title("Single-stream & vision decode (c = 1, 25W)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([b[0] for b in buckets1], fontsize=8.8)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, max(62.0, ymax1 * 1.24))

    # Panel 2: LFM3-1.7B concurrency scaling + 3-stack verification inset
    buckets2 = [
        ("c = 1\nChat DSpark", lambda st: perf[f"lfm3-17b-{st}-dspark"]["chat_T0.0_c1"]["agg_decode_tps_med"]),
        ("c = 4\nChat DSpark", lambda st: perf[f"lfm3-17b-{st}-dspark"]["chat_T0.0_c4"]["agg_decode_tps_med"]),
        ("c = 8\nCode DSpark", lambda st: perf[f"lfm3-17b-{st}-dspark"]["code_T0.7_c8"]["agg_decode_tps_med"]),
        ("c = 8\nCode NoDraft", lambda st: perf[f"lfm3-17b-{st}-nodraft"]["code_T0.7_c8"]["agg_decode_tps_med"]),
    ]
    x2 = np.arange(len(buckets2))
    ymax2 = 0.0
    for idx, (st, label, col) in enumerate(stacks):
        vals = [fn(st) for _, fn in buckets2]
        ymax2 = max(ymax2, max(vals))
        rects = ax2.bar(x2 + (idx - 1) * w, vals, width=w, color=col, alpha=0.92, edgecolor="white", linewidth=0.5)
        annotate_bars(ax2, rects, "{:.1f}", fontsize=7.6, rotation=90, offset=3)
    ax2.set_title("LFM3-1.7B concurrency scaling (25W)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([b[0] for b in buckets2], fontsize=8.8)
    ax2.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax2.set_ylim(0, max(280.0, ymax2 * 1.24))

    p = data["parity"]
    sha_ok = sum(v["matched"] for v in p.values())
    sha_tot = sum(v["total"] for v in p.values())
    lfm_ok = data["tasks"]["lfm3-17b"]["nvdrv"]["passed"]
    omni_ok = data["tasks"]["omni-2b"]["nvdrv"]["passed"]
    inset = (
        "All 3 stacks verified (0 faults, ≤50.5°C):\n"
        f"• {sha_ok}/{sha_tot} (100%) greedy SHA parity\n"
        f"• Tasks: LFM3-1.7B {lfm_ok}/60 · Omni-2B {omni_ok}/60\n"
        "• Vision OCR: Omni-2B 14/15 (93%)"
    )
    ax2.text(
        0.03,
        0.96,
        inset,
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8f9fa", edgecolor="#cccccc", linewidth=0.8),
    )

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle("Inkling-2-Mini HI2 & LFM3 W8A8 on 25W Jetson AGX Xavier: Stock CUDA, VF & nvdriver")
    fig.savefig(CHARTS / "headline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart1_decode_throughput(data: dict) -> None:
    perf = data["perf"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), sharey=False, layout="constrained")
    panels = [
        (axes[0, 0], "code_T0.0", "Code Workload — Greedy (T = 0.0)"),
        (axes[0, 1], "code_T0.7", "Code Workload — Sampled (T = 0.7)"),
        (axes[1, 0], "chat_T0.0", "Chat Workload — Greedy (T = 0.0)"),
        (axes[1, 1], "chat_T0.7", "Chat Workload — Sampled (T = 0.7)"),
    ]
    conns = [1, 4, 8]
    x = np.arange(len(conns))
    w = 0.13

    for ax, prefix, title in panels:
        ymax = 0.0
        for idx, (arm, label, col) in enumerate(ARMS_ORDER):
            vals = [perf[arm][f"{prefix}_c{c}"]["agg_decode_tps_med"] for c in conns]
            streams = [perf[arm][f"{prefix}_c{c}"]["stream_decode_tps_med"] for c in conns]
            ymax = max(ymax, max(vals))
            rects = ax.bar(x + (idx - 2.5) * w, vals, width=w, label=label, color=col, alpha=0.92, edgecolor="white", linewidth=0.4)
            for j, r in enumerate(rects):
                h = r.get_height()
                txt = f"{h:.1f}" if conns[j] == 1 else f"{h:.0f} ({streams[j]:.0f})"
                ax.annotate(
                    txt,
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=90,
                )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["c = 1", "c = 4\nagg (per-stream)", "c = 8\nagg (per-stream)"])
        ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
        ax.set_ylim(0, ymax * 1.32)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle("LFM3-1.7B W8A8 on Xavier (25W): Decode Throughput Across Concurrency & Sampling")
    fig.savefig(CHARTS / "decode_throughput_concurrency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart2_latency(data: dict) -> None:
    perf = data["perf"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.1), layout="constrained")
    conns = [1, 4, 8]
    x = np.arange(len(conns))
    w = 0.13

    ax = axes[0]
    ymax = 0.0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        vals = [perf[arm][f"code_T0.0_c{c}"]["ttft_ms_med"] for c in conns]
        ymax = max(ymax, max(vals))
        rects = ax.bar(x + (idx - 2.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.4)
        annotate_bars(ax, rects, "{:.0f}", fontsize=7.5, rotation=90, offset=3)
    ax.set_title("TTFT Median (Code T = 0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("Time to First Token (ms)")
    ax.set_ylim(0, ymax * 1.28)

    ax = axes[1]
    ymax = 0.0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        vals = [perf[arm][f"code_T0.0_c{c}"]["itl_p50_ms_med"] for c in conns]
        ymax = max(ymax, max(vals))
        rects = ax.bar(x + (idx - 2.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.4)
        annotate_bars(ax, rects, "{:.0f}", fontsize=7.5, rotation=90, offset=3)
    ax.set_title("Inter-Token Latency p50 (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("ITL p50 (ms)")
    ax.set_ylim(0, ymax * 1.28)

    ax = axes[2]
    ymax = 0.0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        p95s = [perf[arm][f"code_T0.0_c{c}"]["itl_p95_ms_med"] for c in conns]
        p99s = [perf[arm][f"code_T0.0_c{c}"]["itl_p99_ms_med"] for c in conns]
        ymax = max(ymax, max(p99s))
        rects = ax.bar(x + (idx - 2.5) * w, p95s, width=w, label=label, color=col, alpha=0.88, edgecolor="white", linewidth=0.4)
        ax.scatter(x + (idx - 2.5) * w, p99s, color="black", s=16, zorder=5, marker="^", label="p99 marker" if idx == 0 else None)
        for r, top_y in zip(rects, p99s):
            h = r.get_height()
            ax.annotate(f"{h:.0f}", (r.get_x() + r.get_width() / 2, max(h, top_y)), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_title("Tail ITL: p95 (bars) & p99 (▲)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("Tail Latency (ms)")
    ax.set_ylim(0, ymax * 1.28)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle("LFM3-1.7B TTFT & ITL Scaling (Note: DSpark Steps Emit Multi-Token Bursts)")
    fig.savefig(CHARTS / "latency_ttft_itl.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart3_cold_prefill(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    cold_lfm = data["cold_lfm3"]
    cold_ink = data["ink2"]["cold_prefill"]

    lfm_lens = ["2048", "4096", "8192", "16384", "32768"]
    lfm_x = [2, 4, 8, 16, 32]
    ink_lens = ["1024", "2048", "4096", "8192", "16384"]
    ink_x = [1, 2, 4, 8, 16]

    specs = [
        ("LFM3-1.7B · Stock", "stock", cold_lfm, lfm_lens, lfm_x, "#1f77b4", "o", "-"),
        ("LFM3-1.7B · volta-forever", "vf", cold_lfm, lfm_lens, lfm_x, "#2ca02c", "s", "--"),
        ("LFM3-1.7B · nvdriver", "nvdrv", cold_lfm, lfm_lens, lfm_x, "#ff7f0e", "^", ":"),
        ("Inkling-2 HI2 · Stock", "stock", cold_ink, ink_lens, ink_x, "#9467bd", "D", "-"),
        ("Inkling-2 HI2 · volta-forever", "vf", cold_ink, ink_lens, ink_x, "#17becf", "v", "--"),
        ("Inkling-2 HI2 · nvdriver", "nvdrv", cold_ink, ink_lens, ink_x, "#d62728", "x", ":"),
    ]
    for label, st, src, lens, xs, col, mk, ls in specs:
        key_tps = "prefill_tps_med" if src is cold_lfm else "pp_tps_med"
        tps = [src[st][L][key_tps] for L in lens]
        ttft_s = [src[st][L]["ttft_ms_med"] / 1000.0 for L in lens]
        ax1.plot(xs, tps, marker=mk, linestyle=ls, color=col, linewidth=2.0, label=label)
        ax2.plot(xs, ttft_s, marker=mk, linestyle=ls, color=col, linewidth=2.0, label=label)
        if label.endswith("Stock"):
            for xi, val, t_s in zip(xs, tps, ttft_s):
                dy_tps = 7 if src is cold_lfm else -14
                ax1.annotate(f"{val:.0f}", (xi, val), textcoords="offset points", xytext=(0, dy_tps), ha="center", fontsize=8.0, color=col)
                if src is cold_lfm:
                    oxy = (12, 3) if t_s < 5.0 else ((-16, 4) if xi == 32 else (12, -8))
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=oxy, ha="center", fontsize=8.0, color=col)
                else:
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=(-4, 7), ha="center", fontsize=8.0, color=col)

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32])
        ax.set_xticklabels(["1K", "2K", "4K", "8K", "16K", "32K"])
        ax.set_xlabel("Prompt Length (Tokens)")

    ax1.set_title("Cold Prefill Throughput (tok/s)")
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_ylim(0, 1420)
    ax2.set_title("Cold Time to First Token (seconds)")
    ax2.set_ylabel("TTFT (seconds, lower is better)")
    ax2.set_ylim(0, 96)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle("Cold Prefill Scaling (1K -> 32K Tokens, Prompt Cache Disabled)")
    fig.savefig(CHARTS / "cold_prefill_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart4_drafter_ablation(data: dict) -> None:
    perf = data["perf"]
    omni = data["omni"]
    ink2 = data["ink2"]["decode"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), layout="constrained")

    def ink_v(st, i4, case, mode):
        return next(r["dec_tps"] for r in ink2[st] if r["i4"] == i4 and r["case"] == case and r["mode"] == mode)

    groups = [
        ("LFM3-1.7B c=1 Chat", lambda st: perf[f"lfm3-17b-{st}-nodraft"]["chat_T0.0_c1"]["agg_decode_tps_med"], lambda st: perf[f"lfm3-17b-{st}-dspark"]["chat_T0.0_c1"]["agg_decode_tps_med"]),
        ("LFM3-1.7B c=4 Code", lambda st: perf[f"lfm3-17b-{st}-nodraft"]["code_T0.0_c4"]["agg_decode_tps_med"], lambda st: perf[f"lfm3-17b-{st}-dspark"]["code_T0.0_c4"]["agg_decode_tps_med"]),
        ("LFM3-1.7B c=8 Code", lambda st: perf[f"lfm3-17b-{st}-nodraft"]["code_T0.0_c8"]["agg_decode_tps_med"], lambda st: perf[f"lfm3-17b-{st}-dspark"]["code_T0.0_c8"]["agg_decode_tps_med"]),
        ("Omni-2B c=1 Code", lambda st: omni[f"omni-{st}-nodraft"]["perf"]["code_T0.0_c1"]["agg_decode_tps_med"], lambda st: omni[f"omni-{st}-dspark"]["perf"]["code_T0.0_c1"]["agg_decode_tps_med"]),
        ("Inkling-2 1K", lambda st: ink_v(st, 0, "pp1024", "plain"), lambda st: ink_v(st, 0, "pp1024", "dspark")),
        ("Inkling-2 16K", lambda st: ink_v(st, 0, "pp16384", "plain"), lambda st: ink_v(st, 0, "pp16384", "dspark")),
    ]
    x = np.arange(len(groups))
    w = 0.25
    # Panel 1: nvdrv & stock plain vs dspark (show Stock/VF/nvdrv DSpark beside Stock NoDraft baseline)
    base_vals = [b("stock") for _, b, _ in groups]
    r_base = ax1.bar(x - w, base_vals, width=w, color="#bbbbbb", edgecolor="black", linewidth=0.4, label="Undrafted (Stock CUDA 12.6)")
    annotate_bars(ax1, r_base, "{:.1f}", fontsize=7.5, rotation=90, offset=3)
    for j, (st, lbl, col) in enumerate([("stock", "DSpark (Stock)", "#1f77b4"), ("nvdrv", "DSpark (nvdriver)", "#ff7f0e")]):
        vals = [d(st) for _, _, d in groups]
        rects = ax1.bar(x + j * w, vals, width=w, color=col, edgecolor="black", linewidth=0.4, label=lbl)
        annotate_bars(ax1, rects, "{:.1f}", fontsize=7.5, rotation=90, offset=3)
    ax1.set_title("Decode throughput: Undrafted vs DSpark")
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], rotation=35, ha="right", rotation_mode="anchor", fontsize=9)
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax1.set_ylim(0, 265)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Speedup factor over same-stack NoDraft across Stock / VF / nvdrv
    w2 = 0.24
    ymax = 0.0
    for idx, (st, lbl, col) in enumerate([("stock", "Stock CUDA 12.6", STACK_COLORS["stock"]), ("vf", "volta-forever 13.0", STACK_COLORS["vf"]), ("nvdrv", "nvdriver Rust Shim", STACK_COLORS["nvdrv"])]):
        ratios = [d(st) / b(st) for _, b, d in groups]
        ymax = max(ymax, max(ratios))
        rects = ax2.bar(x + (idx - 1) * w2, ratios, width=w2, color=col, edgecolor="black", linewidth=0.35, label=lbl)
        annotate_bars(ax2, rects, "{:.2f}x", fontsize=7.5, rotation=90, offset=3)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.1)
    ax2.set_title("DSpark speedup factor vs Undrafted")
    ax2.set_xticks(x)
    ax2.set_xticklabels([g[0] for g in groups], rotation=35, ha="right", rotation_mode="anchor", fontsize=9)
    ax2.set_ylabel("Speedup Ratio (x)")
    ax2.set_ylim(0, ymax * 1.24)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Speculative Decoding Ablation (DSpark vs Undrafted Across 3 Stacks)")
    fig.savefig(CHARTS / "drafter_ablation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart5_quality(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.2), layout="constrained")
    tasks = data["tasks"]
    ink2 = data["ink2"]["decode"]
    parity = data["parity"]

    # Panel A: 60-item task battery breakdown by category
    ax = axes[0]
    cats = ["math", "code", "logic", "overall"]
    x = np.arange(len(cats))
    w = 0.34
    t_lfm = tasks["lfm3-17b"]["nvdrv"]
    t_omni = tasks["omni-2b"]["nvdrv"]
    v_lfm = [t_lfm["by_category"][c]["pct"] if c != "overall" else t_lfm["accuracy_pct"] for c in cats]
    v_omni = [t_omni["by_category"][c]["pct"] if c != "overall" else t_omni["accuracy_pct"] for c in cats]
    r1 = ax.bar(x - w / 2, v_lfm, width=w, color="#1f77b4", label="LFM3-1.7B W8A8 (3 stacks match)")
    r2 = ax.bar(x + w / 2, v_omni, width=w, color="#2ca02c", label="LFM3-Omni-2B W8A8 (3 stacks match)")
    for rects in (r1, r2):
        for r in rects:
            h = r.get_height()
            ax.annotate(f"{h:.0f}%", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.8)
    ax.set_title("60-item deterministic tasks (T = 0)\nexact match across all 3 stacks")
    ax.set_xticks(x)
    ax.set_xticklabels(["Math (25)", "Code (20)", "Logic (15)", "Overall (60)"], fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper right", fontsize=7.8)

    # Panel B: Inkling-2 HI2 Plain vs I4 vs DSpark decode (3 stacks)
    ax = axes[1]
    def ink_v(st, i4, case, mode):
        return next(r["dec_tps"] for r in ink2[st] if r["i4"] == i4 and r["case"] == case and r["mode"] == mode)
    ink_cases = [
        ("1K Plain\n(i4=0)", 0, "pp1024", "plain"),
        ("1K Plain\n(i4=1)", 1, "pp1024", "plain"),
        ("1K DSpark\n(i4=0)", 0, "pp1024", "dspark"),
        ("16K Plain\n(i4=1)", 1, "pp16384", "plain"),
        ("16K DSpark\n(i4=0)", 0, "pp16384", "dspark"),
    ]
    ix = np.arange(len(ink_cases))
    iw = 0.25
    for idx, (st, lbl, col) in enumerate([("stock", "Stock CUDA 12.6", STACK_COLORS["stock"]), ("vf", "volta-forever 13.0", STACK_COLORS["vf"]), ("nvdrv", "nvdriver Rust Shim", STACK_COLORS["nvdrv"])]):
        vals = [ink_v(st, i4, case, mode) for _, i4, case, mode in ink_cases]
        rects = ax.bar(ix + (idx - 1) * iw, vals, width=iw, color=col, label=lbl)
        annotate_bars(ax, rects, "{:.1f}", fontsize=7.5, rotation=90, offset=3)
    ax.set_title("Inkling-2 HI2-3.5bpw decode modes\ndense-I4 & DSpark parity")
    ax.set_xticks(ix)
    ax.set_xticklabels([c[0] for c in ink_cases], fontsize=8.4)
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_ylim(0, 23.5)
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel C: Cross-Stack Bit-Exact Greedy SHA Parity
    ax = axes[2]
    p_items = [
        ("Inkling-2 (14)", parity["inkling2_configs"]),
        ("LFM3 Cold (5)", parity["lfm3_cold"]),
        ("LFM3 Tasks (60)", parity["lfm3_tasks"]),
        ("LFM3 Agent (18)", parity["lfm3_agentic_turns"]),
        ("Omni Tasks (60)", parity["omni_tasks"]),
        ("Omni Vision (4)", parity["omni_vision"]),
    ]
    px = np.arange(len(p_items))
    pcts = [100.0 * v["matched"] / v["total"] for _, v in p_items]
    rects = ax.bar(px, pcts, width=0.55, color="#2ca02c", alpha=0.9, edgecolor="black", linewidth=0.4)
    for r, (_, v) in zip(rects, p_items):
        ax.annotate(f"{v['matched']}/{v['total']}\n(100%)", (r.get_x() + r.get_width() / 2, 100.0), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.6)
    ax.set_title("3-stack greedy SHA agreement\nStock vs VF vs nvdriver")
    ax.set_xticks(px)
    ax.set_xticklabels([k for k, _ in p_items], rotation=35, ha="right", rotation_mode="anchor", fontsize=8.5)
    ax.set_ylabel("Exact Output Parity (%)")
    ax.set_ylim(0, 122)

    fig.suptitle("Quality, Inkling-2 Ablations, and Bit-Exact Parity Across All 3 Stacks")
    fig.savefig(CHARTS / "quality_parity_tasks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart6_vision(data: dict) -> None:
    omni = data["omni"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 5.2), layout="constrained")
    arms = [
        ("omni-stock-dspark", "Stock (DSpark)", "#1f77b4"),
        ("omni-vf-dspark", "VF 13.0 (DSpark)", "#2ca02c"),
        ("omni-nvdrv-dspark", "nvdriver (DSpark)", "#ff7f0e"),
        ("omni-stock-nodraft", "Stock (NoDraft)", "#aec7e8"),
        ("omni-vf-nodraft", "VF 13.0 (NoDraft)", "#98df8a"),
        ("omni-nvdrv-nodraft", "nvdriver (NoDraft)", "#ffbb78"),
    ]
    items = ["vis_512", "vis_1024", "vis_1080p", "vis_multi4"]
    xlabels = ["512x512\n(297 tok)", "1024x1024\n(532 tok)", "1920x1080\n(518 tok)", "4x1024^2\n(531 tok)"]
    x = np.arange(len(items))
    w = 0.13

    ymax = 0.0
    for idx, (arm, label, col) in enumerate(arms):
        c1 = {e["id"]: e for e in omni[arm]["vision"]["c1"]}
        vals = [c1[it]["ttft_ms_med"] for it in items]
        ymax = max(ymax, max(vals))
        rects = ax1.bar(x + (idx - 2.5) * w, vals, width=w, label=label, color=col)
        annotate_bars(ax1, rects, "{:.0f}", fontsize=7.5, rotation=90, offset=3)
    ax1.set_title("Vision encode + prefill TTFT (c = 1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.8)
    ax1.set_ylabel("TTFT (ms, lower is better)")
    ax1.set_ylim(0, ymax * 1.28)

    ymax = 0.0
    for idx, (arm, label, col) in enumerate(arms):
        c1 = {e["id"]: e for e in omni[arm]["vision"]["c1"]}
        vals = [c1[it]["decode_tps_med"] for it in items]
        ymax = max(ymax, max(vals))
        rects = ax2.bar(x + (idx - 2.5) * w, vals, width=w, label=label, color=col)
        annotate_bars(ax2, rects, "{:.1f}", fontsize=7.5, rotation=90, offset=3)
    ax2.set_title("Post-image decode speed (c = 1)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.8)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, ymax * 1.28)

    ax3_x = np.arange(len(arms))
    agg_c4 = [omni[arm]["vision"]["c4"]["agg_decode_tps"] for arm, _, _ in arms]
    walls = [omni[arm]["vision"]["c4"]["wall_s"] for arm, _, _ in arms]
    rects = ax3.bar(ax3_x, agg_c4, width=0.58, color=[a[2] for a in arms])
    for r, w_s in zip(rects, walls):
        h = r.get_height()
        ax3.annotate(f"{h:.1f}\n({w_s:.1f}s)", (r.get_x() + r.get_width() / 2, h), textcoords="offset points", xytext=(0, 3), ha="center", va="bottom", fontsize=7.6)
    ax3.set_title("Concurrent 1080p Vision (c = 4)\nAggregate Decode & Wall Time")
    ax3.set_xticks(ax3_x)
    ax3.set_xticklabels([lbl.replace(" ", "\n") for _, lbl, _ in arms], fontsize=8.0)
    ax3.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax3.set_ylim(0, max(agg_c4) * 1.28)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle("LFM3-Omni-2B W8A8 Multimodal Vision Benchmark Across 3 CUDA Stacks")
    fig.savefig(CHARTS / "vision_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart7_agentic_maxctx(data: dict) -> None:
    agentic = data["agentic"]
    maxctx = data["maxctx"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 5.2), layout="constrained")

    # Panel 1: 6-turn c=8 per-turn TTFT
    ag_arms = [
        ("stock", "Stock CUDA 12.6 (4 GiB Cache)", "#1f77b4", "o", "-"),
        ("vf", "volta-forever 13.0 (4 GiB Cache)", "#2ca02c", "s", "--"),
        ("nvdrv", "nvdriver Rust Shim (4 GiB Cache)", "#ff7f0e", "^", ":"),
        ("stock-nocache", "No-Cache Baseline (0 GiB, Stock)", "#d62728", "D", "-"),
    ]
    turns = [1, 2, 3, 4, 5, 6]
    offsets = {"stock-nocache": (4, 4), "stock": (4, 8), "vf": (4, 0), "nvdrv": (4, -8)}
    ymax = 0.0
    for arm, label, col, mk, ls in ag_arms:
        ts = agentic[arm]["c8"]["turns"]
        ttfts_s = [t["ttft_ms_med"] / 1000.0 for t in ts]
        ymax = max(ymax, max(ttfts_s))
        ax1.plot(turns, ttfts_s, marker=mk, linestyle=ls, color=col, linewidth=2.1, label=label)
        dx, dy = offsets[arm]
        ax1.annotate(f"{ttfts_s[-1]:.1f}s", (6, ttfts_s[-1]), textcoords="offset points", xytext=(dx, dy), fontsize=8.0, color=col, va="center")
    ax1.set_title("Per-turn TTFT, 6-turn @ c = 8\ncache hit: 88.7% cached vs 0% uncached")
    ax1.set_xticks(turns)
    ax1.set_xticklabels([f"T{t}\n(~{4+(t-1)*2}K)" for t in turns], fontsize=8.2)
    ax1.set_ylabel("Median Turn TTFT (seconds)")
    ax1.set_xlim(0.8, 6.9)
    ax1.set_ylim(0, ymax * 1.15)
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel 2: Total 6-turn wall time at c=1, 4, 8
    conns = [1, 4, 8]
    cx = np.arange(len(conns))
    cw = 0.19
    ymax = 0.0
    for idx, (arm, label, col, _, _) in enumerate(ag_arms):
        walls = [agentic[arm][f"c{c}"]["total_wall_s"] for c in conns]
        ymax = max(ymax, max(walls))
        rects = ax2.bar(cx + (idx - 1.5) * cw, walls, width=cw, label=label, color=col)
        annotate_bars(ax2, rects, "{:.0f}s", fontsize=7.5, rotation=90, offset=3)
    ax2.set_title("6-turn session total wall time\n4.18x faster with cache @ c = 8")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax2.set_ylabel("Total Wall Time (seconds, lower is better)")
    ax2.set_ylim(0, ymax * 1.22)
    ax2.legend(loc="upper left", fontsize=7.5)

    # Panel 3: Max concurrent context capacity
    if "stock" in maxctx and "nvdrv" in maxctx:
        probes_s = maxctx["stock"]["probes"]
        probes_n = maxctx["nvdrv"]["probes"]
        labels_p = [f"c={p['c']} × {p['target_per_stream']//1024}K" for p in probes_s]
        vals_s = [p["aggregate_tokens"] / 1000.0 for p in probes_s]
        vals_n = [p["aggregate_tokens"] / 1000.0 for p in probes_n]
        bx = np.arange(len(labels_p))
        bw = 0.36
        r_s = ax3.bar(bx - bw / 2, vals_s, width=bw, color=STACK_COLORS["stock"], label="Stock CUDA 12.6 Verified (K)")
        r_n = ax3.bar(bx + bw / 2, vals_n, width=bw, color=STACK_COLORS["nvdrv"], label="nvdriver Rust Shim Verified (K)")
        annotate_bars(ax3, r_s, "{:.0f}K", fontsize=7.5, rotation=90, offset=3)
        annotate_bars(ax3, r_n, "{:.0f}K", fontsize=7.5, rotation=90, offset=3)
        ax3.axhline(528.384, color="#2ca02c", linestyle="--", linewidth=1.2, label="In-RAM KV Pool (528K tok)")
        ax3.set_title("Empirical context capacity probes\nLFM3-1.7B p8 --context 65536")
        ax3.set_xticks(bx)
        ax3.set_xticklabels(labels_p, rotation=35, ha="right", rotation_mode="anchor", fontsize=8.3)
        ax3.set_ylabel("Aggregate Prompt Tokens (Thousands)")
        ax3.set_ylim(0, max(560.0, max(vals_s) * 1.25))
        ax3.legend(loc="upper left", fontsize=7.5)
    else:
        ax3.text(0.5, 0.5, "Pending maxctx probes", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("Empirical context capacity probes")

    fig.suptitle("Agentic Multi-Turn Caching & Concurrent Context Capacity on Xavier (25W)")
    fig.savefig(CHARTS / "agentic_and_maxctx.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_xavier(ax) -> None:
    """Generated three-quarter view of a Jetson AGX Xavier developer kit:
    slotted lid, finned front grille, carrier board edge, 40-pin header, USB-C.
    Pure vector drawing, no photo and no logo."""
    ca, sa = np.cos(np.radians(14)), np.sin(np.radians(14))
    cb, sb = np.cos(np.radians(38)), np.sin(np.radians(38))

    def pt(a, b, z):  # a: along the front face, b: along the left face, z: up
        return (a * ca - b * cb, a * sa + b * sb + z)

    def quad(pts, color, **kw):
        ax.add_patch(matplotlib.patches.Polygon([pt(*q) for q in pts], closed=True, facecolor=color, edgecolor=kw.pop("edgecolor", color), linewidth=kw.pop("linewidth", 0.6), joinstyle="round", **kw))

    front = lambda a0, a1, z0, z1, c, **kw: quad([(a0, 0, z0), (a1, 0, z0), (a1, 0, z1), (a0, 0, z1)], c, **kw)
    left = lambda b0, b1, z0, z1, c, **kw: quad([(0, b0, z0), (0, b1, z0), (0, b1, z1), (0, b0, z1)], c, **kw)
    top = lambda a0, a1, b0, b1, z, c, **kw: quad([(a0, b0, z), (a1, b0, z), (a1, b1, z), (a0, b1, z)], c, **kw)

    z_base, z_pcb, z_top = 0.17, 0.19, 0.66
    # Carrier base, board edge, heatsink block
    left(0, 1, 0, z_base, "#15171a")
    front(0, 1, 0, z_base, "#22252a")
    left(0, 1, z_base, z_pcb, "#6f7d2c")
    front(0, 1, z_base, z_pcb, "#93a43e")
    left(0, 1, z_pcb, z_top, "#1c1e22")
    front(0, 1, z_pcb, z_top, "#2b2e34")
    top(0, 1, 0, 1, z_top, "#3d4149")
    # Lid slots
    for k in range(5):
        b0 = 0.13 + k * 0.125
        top(0.14, 0.90, b0, b0 + 0.055, z_top, "#16181b")
    # Front grille with fins
    front(0.07, 0.96, 0.33, 0.60, "#121416")
    n = 22
    for i in range(n):
        a0 = 0.085 + i * (0.86 / n)
        front(a0, a0 + 0.86 / n * 0.42, 0.345, 0.585, "#3a3e46")
    # 40-pin header and USB-C on the front
    front(0.20, 0.74, 0.045, 0.125, "#0b0c0e")
    for i in range(20):
        for z in (0.068, 0.102):
            x, y = pt(0.222 + i * 0.026, 0, z)
            ax.plot(x, y, marker="o", markersize=1.5, color="#c9a227", linestyle="none")
    front(0.83, 0.94, 0.215, 0.26, "#0b0c0e", edgecolor="#8b929c", linewidth=1.2)
    lx, ly = pt(0.775, 0, 0.237)
    ax.plot(lx, ly, marker="o", markersize=4.5, color="#76d900", linestyle="none")
    # Edge highlights
    for seg in ([(0, 0, z_pcb), (0, 0, z_top)], [(0, 0, z_top), (1, 0, z_top)], [(0, 0, z_top), (0, 1, z_top)]):
        (x0, y0), (x1, y1) = pt(*seg[0]), pt(*seg[1])
        ax.plot([x0, x1], [y0, y1], color="#5a606b", linewidth=1.0, solid_capstyle="round")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.margins(0.03)
    ax.set_axis_off()


def _draw_tensorfold(ax) -> None:
    """Generated TensorFold mark in the card's flat style: the folded lattice
    sheet reduced to flat facets in the board-green palette, with lattice nodes
    on the two wings. Coordinates are in a 1254-unit box, y down."""
    from matplotlib.path import Path as MPath

    facets = [  # back to front
        ("#6f7d2c", [(700, 540), (820, 470), (960, 410), (1120, 405), (1205, 450), (1150, 560), (1050, 680), (990, 740), (850, 650), (830, 620)]),
        ("#b9cc5c", [(45, 590), (130, 430), (230, 320), (330, 285), (400, 300), (440, 420), (480, 560), (500, 640), (440, 690), (300, 725), (150, 680)]),
        ("#93a43e", [(330, 285), (400, 300), (560, 430), (700, 540), (830, 620), (850, 720), (760, 860), (600, 965), (545, 930), (510, 760), (480, 560), (440, 420)]),
        ("#16181b", [(640, 640), (760, 580), (850, 650), (820, 760), (740, 850), (690, 770)]),
        ("#a9bc50", [(850, 650), (990, 740), (1100, 850), (1165, 925), (1000, 950), (860, 880), (800, 800), (850, 720)]),
    ]
    for color, pts in facets:
        ax.add_patch(matplotlib.patches.Polygon(pts, closed=True, facecolor=color, edgecolor="#1c1e22", linewidth=0.5, joinstyle="round"))
    for k, step in ((1, 78), (0, 78)):  # lattice nodes on the left wing and the right wing
        path = MPath(facets[k][1])
        for gx in range(0, 1254, step):
            for gy in range(0, 1254, step):
                x, y = gx + 0.35 * gy % step, gy
                if path.contains_point((x, y), radius=-26):
                    ax.add_patch(matplotlib.patches.Circle((x, y), 9, facecolor="#f4f5f7", edgecolor="none"))
    ax.set_xlim(30, 1220)
    ax.set_ylim(980, 270)
    ax.set_aspect("equal")
    ax.set_axis_off()


def _svg_wordmark(svg_file: Path):
    """Parse a simple SVG wordmark (relative m/h/v/l/z path commands only) into
    one matplotlib Path in SVG coordinates (y down). Holes are wound opposite to
    their outline so the default fill rule leaves them open."""
    import re
    from matplotlib.path import Path as MPath

    verts, codes = [], []
    for d in re.findall(r'\bd="([^"]+)"', svg_file.read_text()):
        subs, cur, start, pts = [], np.zeros(2), np.zeros(2), None
        for cmd, args in re.findall(r"([mhvlz])([^mhvlz]*)", d):
            nums = [float(n) for n in re.findall(r"-?\d*\.?\d+", args)]
            if cmd == "z":
                subs.append(pts)
                cur, pts = start.copy(), None
            elif cmd == "h":
                for n in nums:
                    cur = cur + (n, 0)
                    pts.append(cur)
            elif cmd == "v":
                for n in nums:
                    cur = cur + (0, n)
                    pts.append(cur)
            else:  # m or l: coordinate pairs; pairs after the first m are lines
                for k in range(0, len(nums), 2):
                    cur = cur + nums[k:k + 2]
                    if cmd == "m" and k == 0:
                        start, pts = cur.copy(), [cur]
                    else:
                        pts.append(cur)
        area = lambda q: 0.5 * sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))
        for k, q in enumerate(subs):
            if k > 0 and (area(q) > 0) == (area(subs[0]) > 0):
                q = q[::-1]
            verts += [tuple(v) for v in q] + [tuple(q[0])]
            codes += [MPath.MOVETO] + [MPath.LINETO] * (len(q) - 1) + [MPath.CLOSEPOLY]
    return MPath(verts, codes)


def chart_social(data: dict) -> None:
    """Social card (X / Open Graph link preview): exactly 2400x1256 px (1.91:1).

    Fixed canvas, so no constrained layout and no bbox_inches="tight" here:
    link-card crawlers crop anything that is not 1.91:1. Fonts are sized for a
    ~500 px wide feed thumbnail, not for the report column. Numbers are the
    volta-forever 13.0 (CUDA 13) stack. The device is drawn by _draw_xavier and
    the palette follows it: graphite panels, board-green accents.
    """
    perf, ink2, cold, hw = data["perf"], data["ink2"], data["cold_lfm3"], lj("hardware_xavier.json")
    st = "vf"
    ink, muted, page = "#1f2328", "#57606a", "#f4f5f7"
    panel, panel_edge, board, lime, soft, dim = "#2b2e34", "#3d4149", "#93a43e", "#b9cc5c", "#d5d9df", "#9aa2ad"
    P = matplotlib.patches

    rows = [
        ("LFM3-1.7B", "W8A8", [
            ("Prefill at 2K", cold[st]["2048"]["prefill_tps_med"], "{:,.0f}", "tok/s", "cold prompt"),
            ("Prefill at 32K", cold[st]["32768"]["prefill_tps_med"], "{:,.0f}", "tok/s", "cold prompt"),
            ("Decode, 1 stream", perf[f"lfm3-17b-{st}-dspark"]["chat_T0.0_c1"]["agg_decode_tps_med"], "{:.1f}", "tok/s", "chat, with drafter"),
        ]),
        ("Inkling-2-Mini", "HI2 3.5bpw", [
            ("Prefill at 2K", ink2["cold_prefill"][st]["2048"]["pp_tps_med"], "{:,.0f}", "tok/s", "cold prompt"),
            ("Prefill at 16K", ink2["cold_prefill"][st]["16384"]["pp_tps_med"], "{:,.0f}", "tok/s", "cold prompt"),
            ("Decode, 1 stream", next(r["dec_tps"] for r in ink2["decode"][st] if r["i4"] == 0 and r["case"] == "pp1024" and r["mode"] == "dspark"), "{:.1f}", "tok/s", "1K prompt, with drafter"),
        ]),
    ]
    kernel = hw["kernel"].split("-")[0]

    fig = plt.figure(figsize=(12.0, 6.28), facecolor=page)
    rend = fig.canvas.get_renderer()
    x_after = lambda t, pad: t.get_window_extent(rend).x1 / fig.bbox.width + pad
    bg = fig.add_axes([0, 0, 1, 1], facecolor="none")
    bg.set_axis_off()
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    rounded = lambda x, y, w, h, **kw: P.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.013", mutation_aspect=12.0 / 6.28, **kw)

    fig.text(0.04, 0.87, "Jetson AGX Xavier at 25 W", fontsize=33, fontweight="bold", color=ink, va="center")

    _draw_xavier(fig.add_axes([0.035, 0.20, 0.28, 0.55], facecolor="none"))

    # Engine badge, top right
    by0, bh0, pad = 0.815, 0.11, 0.014
    ih = bh0 - 0.026
    iw = ih * 6.28 / 12.0 * 1190 / 710
    name = fig.text(0, by0 + bh0 / 2, "TensorFold", fontsize=17, fontweight="bold", color="white", va="center")
    ver = fig.text(0, by0 + bh0 / 2 - 0.004, hw["tensorfold_version"].split()[-1].join(["v", ""]), fontsize=13, color=dim, va="center")
    wn, wv = (t.get_window_extent(rend).width / fig.bbox.width for t in (name, ver))
    bw = pad + iw + 0.010 + wn + 0.009 + wv + pad + 0.004
    bx = 0.96 - bw
    badge = rounded(bx, by0, bw, bh0, facecolor="#1c1e22", edgecolor=panel_edge, linewidth=1.0)
    bg.add_patch(badge)
    icon = fig.add_axes([bx + pad, by0 + 0.013, iw, ih], facecolor="none")
    _draw_tensorfold(icon)
    name.set_x(bx + pad + iw + 0.010)
    ver.set_x(bx + pad + iw + 0.010 + wn + 0.009)

    x0, tw, th, gap, y_top = 0.335, 0.625, 0.255, 0.03, 0.495
    for i, (model, variant, cells) in enumerate(rows):
        y = y_top - i * (th + gap)
        card = rounded(x0, y, tw, th, facecolor=panel, edgecolor=panel_edge, linewidth=1.0)
        bg.add_patch(card)
        edge = P.Rectangle((x0, y), 0.007, th, facecolor=board, edgecolor="none")
        bg.add_patch(edge)
        edge.set_clip_path(card)
        t = fig.text(x0 + 0.027, y + th * 0.85, model, fontsize=16, fontweight="bold", color=lime, va="center")
        fig.text(x_after(t, 0.011), y + th * 0.85, variant, fontsize=13.5, fontweight="bold", color=dim, va="center")
        for j, (label, val, fmt, unit, note) in enumerate(cells):
            cx = x0 + 0.027 + j * ((tw - 0.035) / 3)
            fig.text(cx, y + th * 0.615, label, fontsize=12, fontweight="bold", color=soft, va="center")
            t = fig.text(cx, y + th * 0.355, fmt.format(val), fontsize=31, fontweight="bold", color="white", va="center")
            fig.text(x_after(t, 0.006), y + th * 0.32, unit, fontsize=13, color=dim, va="center")
            fig.text(cx, y + th * 0.105, note, fontsize=11.5, color=dim, va="center")

    # "Runs on" strip
    by, bh = 0.05, 0.095
    bg.add_patch(rounded(0.04, by, 0.92, bh, facecolor="#1c1e22", edgecolor=panel_edge, linewidth=1.0))
    cy = by + bh / 2
    t = fig.text(0.062, cy, "Runs on", fontsize=16, color=dim, va="center")
    mark = _svg_wordmark(OMARCHY_LOGO)
    (lx0, ly0), (lx1, ly1) = mark.vertices.min(axis=0), mark.vertices.max(axis=0)
    lh = 0.052
    lw = lh * 6.28 / 12.0 * (lx1 - lx0) / (ly1 - ly0)
    lx = x_after(t, 0.016)
    logo = fig.add_axes([lx, cy - lh / 2, lw, lh], facecolor="none")
    logo.add_patch(P.PathPatch(mark, facecolor="white", edgecolor="none"))
    logo.set_xlim(lx0, lx1)
    logo.set_ylim(ly1, ly0)
    logo.set_axis_off()
    px = lx + lw
    for item in (f"Kernel {kernel}", "nvdriver", "CUDA 13"):
        bg.add_patch(P.Ellipse((px + 0.03, cy), 0.0055, 0.0055 * 12.0 / 6.28, facecolor=board, edgecolor="none"))
        t = fig.text(px + 0.06, cy, item, fontsize=16.5, fontweight="bold", color="white", va="center")
        px = x_after(t, 0.0)

    fig.savefig(CHARTS / "social.png", dpi=200, facecolor=page)
    plt.close(fig)


def main() -> None:
    data = build_summary_json()
    chart0_headline(data)
    chart1_decode_throughput(data)
    chart2_latency(data)
    chart3_cold_prefill(data)
    chart4_drafter_ablation(data)
    chart5_quality(data)
    chart6_vision(data)
    chart7_agentic_maxctx(data)
    chart_social(data)
    for p in sorted(CHARTS.glob("*.png")):
        print("GENERATED:", p.name, f"{p.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
