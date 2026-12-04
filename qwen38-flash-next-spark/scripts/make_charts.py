#!/usr/bin/env python3
"""Generate summary tables JSON and 7 publication-grade charts for Qwen3.8-Flash-Next TP=1 DGX Spark comparison."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def lj(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ARMS_ORDER = [
    ("hib-fast-mtp", "Hibana Fast (MTP)", "#1f77b4"),
    ("hib-fast-dflash2", "Hibana Fast (DFlash2)", "#17becf"),
    ("hib-exact-mtp", "Hibana Exact (MTP)", "#2ca02c"),
    ("tf-mlx4-mtp", "TensorFold v1.3.8 (MLX-4bit)", "#d62728"),
    ("tf-fp4-mtp", "TensorFold v1.3.8 (FP4-Local)", "#ff7f0e"),
]


def annotate_bars(ax, rects, fmt="{:.1f}", fontsize=7.5, offset=2):
    for r in rects:
        h = r.get_height()
        if h > 0:
            ax.annotate(
                fmt.format(h),
                xy=(r.get_x() + r.get_width() / 2, h),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center", va="bottom",
                fontsize=fontsize,
            )


def build_summary_json() -> dict:
    perf_files = {
        "tf-mlx4-mtp": "tf-mlx4-mtp-perf.json",
        "tf-mlx4-nodraft": "tf-mlx4-nodraft-perf.json",
        "tf-fp4-mtp": "tf-fp4-mtp-perf.json",
        "tf-fp4-nodraft": "tf-fp4-nodraft-perf.json",
        "hib-fast-mtp": "hib-fast-mtp-perf.json",
        "hib-fast-dflash2": "hib-fast-dflash2-perf.json",
        "hib-fast-nodraft": "hib-fast-nodraft-perf.json",
        "hib-exact-mtp": "hib-exact-mtp-perf.json",
        "hib-exact-dflash2": "hib-exact-dflash2-perf.json",
        "hib-exact-nodraft": "hib-exact-nodraft-perf.json",
    }
    perf = {k: lj(fn)["perf"] for k, fn in perf_files.items()}

    rest_files = {
        "tf-mlx4-mtp": "tf-mlx4-mtp-rest.json",
        "tf-fp4-mtp": "tf-fp4-mtp-rest.json",
        "hib-fast-mtp": "hib-fast-mtp-rest.json",
        "hib-fast-mtp-v2": "hib-fast-mtp-v2-rest.json",
        "hib-fast-dflash2": "hib-fast-dflash2-rest.json",
        "hib-exact-mtp": "hib-exact-mtp-rest.json",
    }
    rest = {k: lj(fn) for k, fn in rest_files.items()}

    spec_delta = {}
    for arm in ["hib-fast-mtp", "hib-fast-dflash2", "hib-exact-mtp", "hib-exact-dflash2"]:
        pre = lj(f"{arm}-info-pre.json")["spec_stats"]
        post = lj(f"{arm}-info-postperf.json")["spec_stats"]
        dr = post["rounds"] - pre["rounds"]
        dp = post["proposed"] - pre["proposed"]
        da = post["accepted"] - pre["accepted"]
        de = post["emitted"] - pre["emitted"]
        drel = post.get("relaxed_accepts", 0) - pre.get("relaxed_accepts", 0)
        spec_delta[arm] = {
            "rounds": dr,
            "proposed": dp,
            "accepted": da,
            "emitted": de,
            "accept_rate_pct": round(100.0 * da / max(dp, 1), 2),
            "tok_per_round": round(de / max(dr, 1), 2),
            "relaxed_accepts": drel,
            "relaxed_pct_of_emitted": round(100.0 * drel / max(de, 1), 2),
        }

    # Analytical & Empirical KV / Context Sizing
    # TensorFold FlashNext v1.3.8: 30.06 KiB/tok BF16 full-attn KV (7.52 MiB per 256-row page) with MTP+copies;
    # 27.75 KiB/tok (6.94 MiB/page) without drafts. Plus state pool fixed/paged.
    # Hibana Fast: NVFP4 KV pool = 1,695,983 pages (1 token/page? Check page size: 20.62 GiB / 1,695,983 = ~13.06 KiB/tok!)
    # Hibana Exact: FP8 KV pool = 499,052 pages (8.57 GiB / 499,052 = ~18.45 KiB/tok!)
    context_sizing = {
        "tf-mlx4-mtp_default_fixed": {
            "max_streams_at_262k": 3,
            "budget_left_gib": 24.38,
            "per_stream_262k_gib": 7.92,
            "max_c8_context_est": 98304,
            "note": "Default fixed window requires 63.34 GiB for --parallel 8 @ 262K; --kv-cache fp8 not supported for qwen4_exp CUDA.",
        },
        "tf-mlx4-mtp_paged": {
            "model_gib": 80.82,
            "pool_pages_256row": 1831,
            "pool_tokens_shared": 1831 * 256,
            "slot0_dedicated_tokens": 262144,
            "total_kv_tokens_capacity": 262144 + 1831 * 256,
            "empirical_c1": 259966,
            "empirical_c4_agg": 524152,
            "empirical_c8_agg": 524040,
            "peak_ram_c8_65k_mib": 105552,
        },
        "tf-fp4-mtp_paged": {
            "model_gib": 77.45,
            "pool_pages_256row": 1919,
            "pool_tokens_shared": 1919 * 256,
            "slot0_dedicated_tokens": 262144,
            "total_kv_tokens_capacity": 262144 + 1919 * 256,
            "empirical_c1": 259966,
            "empirical_c4_agg": 524152,
            "empirical_c8_agg": 524040,
            "peak_ram_c8_65k_mib": 105116,
        },
        "hib-exact-mtp": {
            "weights_gib": 69.75,
            "kv_pool_gib": 8.57,
            "state_pool_gib": 8.51,
            "kv_pages_ram": 499052,
            "state_slots_ram": 79,
            "ssd_tier_gib": 200.0,
            "empirical_c1": 259966,
            "empirical_c4_agg": 524152,
            "empirical_c8_agg": 524040,
            "peak_ram_c8_65k_mib": 109642,
        },
        "hib-fast-mtp": {
            "weights_gib": 53.88,
            "kv_pool_gib": 20.62,
            "state_pool_gib": 11.63,
            "kv_pages_ram": 1695983,
            "state_slots_ram": 108,
            "ssd_tier_gib": 200.0,
            "empirical_c1": 259966,
            "empirical_c4_agg": 524152,
            "empirical_c8_agg": 524040,
            "peak_ram_c8_65k_mib": 114646,
        },
    }

    summary = {
        "perf": perf,
        "spec_delta": spec_delta,
        "lossy_gate": lj("spark2-lossy-gate/2026-12-04-lossy-gate-fast-vs-exact/scorecard.json"),
        "ppl_vs_bf16": lj("ppl_kld_vs_bf16.json"),
        "ppl_vs_fp8": lj("ppl_kld_vs_fp8.json"),
        "context_sizing": context_sizing,
    }
    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2))
    return summary, perf, rest, spec_delta


def chart0_headline(perf: dict, rest: dict) -> None:
    """Single hero figure: throughput you gain vs accuracy you give up."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 5.1), gridspec_kw={"width_ratios": [1.5, 1]}
    )

    arms = [
        ("hib-fast-mtp", "Hibana Fast (MTP)", "#1f77b4"),
        ("hib-exact-mtp", "Hibana Exact (MTP)", "#2ca02c"),
        ("tf-fp4-mtp", "TensorFold v1.3.8 (FP4-Local)", "#ff7f0e"),
        ("tf-mlx4-mtp", "TensorFold v1.3.8 (MLX-4bit)", "#d62728"),
    ]
    conns = [1, 4, 8]
    x = np.arange(len(conns))
    w = 0.2
    for idx, (arm, label, col) in enumerate(arms):
        vals = [perf[arm][f"code_T0.0_c{c}"]["agg_decode_tps_med"] for c in conns]
        rects = ax1.bar(
            x + (idx - 1.5) * w, vals, width=w, label=label, color=col,
            alpha=0.92, edgecolor="white", linewidth=0.5,
        )
        annotate_bars(ax1, rects, "{:.0f}", fontsize=7.6)
    ax1.set_title("Decode throughput — code workload, greedy (T = 0)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1 stream", "4 concurrent", "8 concurrent"])
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax1.set_ylim(0, 390)
    ax1.legend(loc="upper left", frameon=True)

    task_arms = [
        ("hib-fast-mtp-v2", "Hibana Fast (MTP)", "#1f77b4"),
        ("hib-exact-mtp", "Hibana Exact (MTP)", "#2ca02c"),
        ("tf-fp4-mtp", "TensorFold (FP4-Local)", "#ff7f0e"),
        ("tf-mlx4-mtp", "TensorFold (MLX-4bit)", "#d62728"),
    ]
    y = np.arange(len(task_arms))[::-1]
    acc = [rest[a]["tasks"]["accuracy_pct"] for a, _, _ in task_arms]
    ax2.barh(y, acc, color=[c for _, _, c in task_arms], alpha=0.92, height=0.62)
    for yi, p in zip(y, acc):
        ax2.annotate(
            f"{round(p * 60 / 100)}/60  ({p:.0f}%)", (p, yi), xytext=(5, 0),
            textcoords="offset points", va="center", fontsize=8.4,
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([label for _, label, _ in task_arms], fontsize=8.6)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Deterministic 60-task battery — exact match (%)")
    ax2.set_title("Quality cost of the speed")
    ax2.grid(axis="y", visible=False)

    fig.suptitle("Qwen3.8-Flash-Next on 1× NVIDIA GB10 (TP = 1): speed vs quality at a glance")
    fig.tight_layout()
    fig.savefig(CHARTS / "headline.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart1_decode_throughput(perf: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharey=False)
    panels = [
        (axes[0, 0], "code_T0.0", "Code Workload — Greedy (T = 0.0)"),
        (axes[0, 1], "code_T0.7", "Code Workload — Sampled (T = 0.7, top_p=0.95, top_k=20)"),
        (axes[1, 0], "chat_T0.0", "Chat Workload — Greedy (T = 0.0)"),
        (axes[1, 1], "chat_T0.7", "Chat Workload — Sampled (T = 0.7, top_p=0.95, top_k=20)"),
    ]
    conns = [1, 4, 8]
    x = np.arange(len(conns))
    w = 0.15

    for ax, prefix, title in panels:
        ymax = 0
        for idx, (arm, label, col) in enumerate(ARMS_ORDER):
            vals = [perf[arm][f"{prefix}_c{c}"]["agg_decode_tps_med"] for c in conns]
            streams = [perf[arm][f"{prefix}_c{c}"]["stream_decode_tps_med"] for c in conns]
            ymax = max(ymax, max(vals))
            rects = ax.bar(x + (idx - 2) * w, vals, width=w, label=label, color=col, alpha=0.92, edgecolor="white", linewidth=0.5)
            for j, r in enumerate(rects):
                h = r.get_height()
                txt = f"{h:.0f}" if conns[j] == 1 else f"{h:.0f}\n({streams[j]:.0f})"
                ax.annotate(
                    txt,
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.8,
                )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(["c = 1", "c = 4\nagg (per-stream)", "c = 8\nagg (per-stream)"])
        ax.set_ylabel("Aggregate Decode Throughput (tok/s)")
        ax.set_ylim(0, ymax * 1.23)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.945), frameon=True)
    fig.suptitle("Qwen3.8-Flash-Next (TP=1 DGX Spark): Decode Throughput Across Concurrency & Sampling", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(CHARTS / "decode_throughput_concurrency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart2_latency(perf: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    conns = [1, 4, 8]
    x = np.arange(len(conns))
    w = 0.15

    # Panel 1: TTFT Code T=0.0
    ax = axes[0]
    ymax = 0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        vals = [perf[arm][f"code_T0.0_c{c}"]["ttft_ms_med"] for c in conns]
        ymax = max(ymax, max(vals))
        rects = ax.bar(x + (idx - 2) * w, vals, width=w, label=label, color=col)
        annotate_bars(ax, rects, "{:.0f}", fontsize=7)
    ax.set_title("TTFT Median (Code Greedy T=0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("Time to First Token (ms)")
    ax.set_ylim(0, ymax * 1.2)

    # Panel 2: ITL p50 Code T=0.0
    ax = axes[1]
    ymax = 0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        vals = [perf[arm][f"code_T0.0_c{c}"]["itl_p50_ms_med"] for c in conns]
        ymax = max(ymax, max(vals))
        rects = ax.bar(x + (idx - 2) * w, vals, width=w, label=label, color=col)
        annotate_bars(ax, rects, "{:.0f}", fontsize=7)
    ax.set_title("Inter-Token Latency p50 (SSE Step, ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("ITL p50 (ms)")
    ax.set_ylim(0, ymax * 1.2)

    # Panel 3: ITL p95 & p99 at c=1, c=4, c=8 (p95 bars, p99 markers)
    ax = axes[2]
    ymax = 0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        p95s = [perf[arm][f"code_T0.0_c{c}"]["itl_p95_ms_med"] for c in conns]
        p99s = [perf[arm][f"code_T0.0_c{c}"]["itl_p99_ms_med"] for c in conns]
        ymax = max(ymax, max(p99s))
        rects = ax.bar(x + (idx - 2) * w, p95s, width=w, label=label, color=col, alpha=0.85)
        ax.scatter(x + (idx - 2) * w, p99s, color="black", s=15, zorder=5, marker="^", label="p99 marker" if idx == 0 else None)
        for r in rects:
            h = r.get_height()
            ax.annotate(f"{h:.0f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_title("Tail ITL: p95 (bars) & p99 (triangles)")
    ax.set_xticks(x)
    ax.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax.set_ylabel("Tail Latency (ms)")
    ax.set_ylim(0, ymax * 1.18)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.92), frameon=True)
    fig.suptitle("TTFT & Inter-Token Latency (ITL) Scaling (Note: Drafted Rounds Emit Multi-Token Bursts)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(CHARTS / "latency_ttft_itl.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart3_cold_prefill(rest: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    lens = [2048, 8192, 32768, 65536, 131072]
    xlabels = ["2K", "8K", "32K", "64K", "128K"]
    arms_cold = [
        ("hib-fast-mtp-v2", "Hibana Fast (MTP, warm-JIT)", "#1f77b4", "o", "-"),
        ("hib-exact-mtp", "Hibana Exact (MTP)", "#2ca02c", "s", "-"),
        ("tf-fp4-mtp", "TensorFold v1.3.8 (FP4-Local)", "#ff7f0e", "^", "--"),
        ("tf-mlx4-mtp", "TensorFold v1.3.8 (MLX-4bit)", "#d62728", "D", "--"),
    ]
    x = np.arange(len(lens))
    for arm, label, col, mk, ls in arms_cold:
        cp = rest[arm]["cold_prefill"]
        tps = [cp[str(L)]["prefill_tps_med"] for L in lens]
        ttft_s = [cp[str(L)]["ttft_ms_med"] / 1000.0 for L in lens]
        ax1.plot(x, tps, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=label)
        ax2.plot(x, ttft_s, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=label)
        for xi, (val, t_s) in enumerate(zip(tps, ttft_s)):
            if arm == "hib-fast-mtp-v2":
                ax1.annotate(f"{val:.0f}", (xi, val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=col)
                dy_t = -13 if xi >= 2 else -11
                if xi == 0:
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=(10, 4), ha="left", fontsize=7.8, color=col)
                else:
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=(6, dy_t), ha="left", fontsize=7.8, color=col)
            elif arm == "tf-fp4-mtp":
                ax1.annotate(f"{val:.0f}", (xi, val), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=col)
                if xi == 0:
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=(-6, 8), ha="center", fontsize=7.8, color=col)
                else:
                    ax2.annotate(f"{t_s:.1f}s", (xi, t_s), textcoords="offset points", xytext=(-8, 8), ha="right", fontsize=7.8, color=col)

    ax1.set_title("Cold Prefill Throughput (tok/s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_xlabel("Prompt Length (Tokens)")
    ax1.set_ylabel("Prefill Throughput (tok/s)")
    ax1.set_ylim(0, 4400)

    ax2.set_title("Cold Time to First Token (TTFT, seconds)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_xlabel("Prompt Length (Tokens)")
    ax2.set_ylabel("TTFT (seconds)")
    ax2.set_ylim(0, 72)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.92), frameon=True)
    fig.suptitle("Cold Prefill Scaling (2K -> 128K Tokens, Flushed Prefix Cache)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(CHARTS / "cold_prefill_scaling.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart4_drafter_ablation(perf: dict, spec_delta: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Left: Code T=0.0 throughput at c=1, c=4, c=8 for Hibana Fast (MTP/DFlash2/None), Hibana Exact (MTP/DFlash2/None), TF MLX4 (MTP/None), TF FP4 (MTP/None)
    groups = [
        ("TF MLX4\nNoDraft", "tf-mlx4-nodraft", "#bbbbbb"),
        ("TF MLX4\n+MTP", "tf-mlx4-mtp", "#d62728"),
        ("TF FP4\nNoDraft", "tf-fp4-nodraft", "#d9d9d9"),
        ("TF FP4\n+MTP", "tf-fp4-mtp", "#ff7f0e"),
        ("Hib Exact\nNoDraft", "hib-exact-nodraft", "#b5d8b5"),
        ("Hib Exact\n+MTP", "hib-exact-mtp", "#2ca02c"),
        ("Hib Exact\n+DFlash2", "hib-exact-dflash2", "#66c2a5"),
        ("Hib Fast\nNoDraft", "hib-fast-nodraft", "#aec7e8"),
        ("Hib Fast\n+MTP", "hib-fast-mtp", "#1f77b4"),
        ("Hib Fast\n+DFlash2", "hib-fast-dflash2", "#17becf"),
    ]
    x = np.arange(len(groups))
    w = 0.26
    for j, c in enumerate([1, 4, 8]):
        vals = [perf[arm][f"code_T0.0_c{c}"]["agg_decode_tps_med"] for _, arm, _ in groups]
        colors = [col for _, _, col in groups]
        alpha = [0.55, 0.80, 1.0][j]
        rects = ax1.bar(x + (j - 1) * w, vals, width=w, label=f"c = {c}", color=colors, alpha=alpha, edgecolor="black", linewidth=0.35)
        for r in rects:
            h = r.get_height()
            ax1.annotate(f"{h:.0f}", (r.get_x() + r.get_width() / 2, h), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.5, rotation=90)
    ax1.set_title("Drafting Impact on Code Greedy Throughput (c = 1, 4, 8)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax1.set_ylim(0, 390)
    ax1.legend(loc="upper left", title="Concurrency (shading darkens c=1->8)")

    # Right: Speedup vs same-backend NoDraft at c=1,4,8 (Code T=0.0) + Hibana tokens/round callout
    pairs = [
        ("TF MLX4\nMTP / NoDraft", "tf-mlx4-mtp", "tf-mlx4-nodraft", "#d62728"),
        ("TF FP4\nMTP / NoDraft", "tf-fp4-mtp", "tf-fp4-nodraft", "#ff7f0e"),
        ("Hib Exact\nMTP / NoDraft", "hib-exact-mtp", "hib-exact-nodraft", "#2ca02c"),
        ("Hib Exact\nDFlash2 / NoDraft", "hib-exact-dflash2", "hib-exact-nodraft", "#66c2a5"),
        ("Hib Fast\nMTP / NoDraft", "hib-fast-mtp", "hib-fast-nodraft", "#1f77b4"),
        ("Hib Fast\nDFlash2 / NoDraft", "hib-fast-dflash2", "hib-fast-nodraft", "#17becf"),
    ]
    px = np.arange(len(pairs))
    pw = 0.25
    for j, c in enumerate([1, 4, 8]):
        ratios = [perf[d][f"code_T0.0_c{c}"]["agg_decode_tps_med"] / perf[b][f"code_T0.0_c{c}"]["agg_decode_tps_med"] for _, d, b, _ in pairs]
        rects = ax2.bar(px + (j - 1) * pw, ratios, width=pw, label=f"c = {c}", color=[p[3] for p in pairs], alpha=[0.55, 0.80, 1.0][j], edgecolor="black", linewidth=0.35)
        for r in rects:
            h = r.get_height()
            ax2.annotate(f"{h:.2f}x", (r.get_x() + r.get_width() / 2, h), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=6.5, rotation=90)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax2.set_title("Speculative Speedup Ratio vs Undrafted Baseline")
    ax2.set_xticks(px)
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=8)
    ax2.set_ylabel("Speedup Factor (x)")
    ax2.set_ylim(0, 3.0)

    # Add Hibana spec stats inset box
    note_lines = ["Hibana Batch-Aggregated Spec Stats (perf):"]
    for arm in ["hib-fast-mtp", "hib-fast-dflash2", "hib-exact-mtp", "hib-exact-dflash2"]:
        s = spec_delta[arm]
        note_lines.append(f"{arm}: {s['tok_per_round']:.2f} tok/rnd | {s['accept_rate_pct']:.1f}% acc")
    ax2.text(0.02, 0.97, "\n".join(note_lines), transform=ax2.transAxes, va="top", ha="left", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#cccccc"))

    fig.suptitle("Drafter Ablation: MTP vs DFlash2 vs Undrafted (--no-drafts / HIBANA_SPEC=0)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS / "drafter_ablation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart5_quality(summary: dict, rest: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    # Panel A: Hibana official lossy_gate Layer 1 per-domain KL vs floor & argmax
    lg = summary["lossy_gate"]["layer1"]
    doms = ["code", "math", "structured", "chat", "prose", "multilingual"]
    x = np.arange(len(doms))
    kls = [lg[d]["kl"] for d in doms]
    fls = [lg[d]["kl_floor"] for d in doms]
    arg = [lg[d]["argmax"] * 100.0 for d in doms]

    ax = axes[0]
    r1 = ax.bar(x - 0.18, kls, width=0.36, color="#1f77b4", label="Fast vs Exact KL")
    r2 = ax.bar(x + 0.18, fls, width=0.36, color="#aec7e8", label="Exact Self-Floor KL")
    annotate_bars(ax, r1, "{:.3f}", fontsize=7)
    annotate_bars(ax, r2, "{:.3f}", fontsize=7)
    for i, a in enumerate(arg):
        ax.annotate(f"{a:.1f}%", (x[i], max(kls[i], fls[i])), textcoords="offset points", xytext=(0, 14),
                    ha="center", fontsize=7.2, color="#333333", fontweight="bold")
    ax.set_title("Hibana Fast vs Exact (lossy_gate L1)\nTruncated KL & Top-1 Agree (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(doms, rotation=20, ha="right")
    ax.set_ylabel("Truncated KLD (nats)")
    ax.set_ylim(0, 0.165)
    ax.legend(loc="upper left")

    # Panel B: Decode-step corpus PPL across bf16 / fp8 / fast-decode
    pbf = summary["ppl_vs_bf16"]["arms"]
    pdoms = ["code", "docs", "math", "prose", "overall"]
    px = np.arange(len(pdoms))
    pw = 0.25
    ax = axes[1]
    arm_ppl = [
        ("hib-exact-bf16", "Exact (BF16 trunk)", "#2ca02c"),
        ("hib-exact-fp8", "Exact (FP8 trunk)", "#66c2a5"),
        ("hib-fast-decode", "Fast Decode (W3+NVFP4 KV)", "#1f77b4"),
    ]
    for idx, (ak, al, col) in enumerate(arm_ppl):
        vals = [pbf[ak]["domains"][d]["ppl"] if d != "overall" else pbf[ak]["overall_ppl"] for d in pdoms]
        rects = ax.bar(px + (idx - 1) * pw, vals, width=pw, label=al, color=col)
        annotate_bars(ax, rects, "{:.2f}", fontsize=6.8)
    ax.set_title("In-Process Corpus Perplexity (chunk=1)\nNote: Synthetic Eval Corpus")
    ax.set_xticks(px)
    ax.set_xticklabels(pdoms)
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_ylim(0, 2.3)
    ax.legend(loc="upper left")

    # Panel C: 60-item Task Battery & 15-pt Vision Accuracy across ALL 5 arms
    ax = axes[2]
    task_arms = [
        ("hib-exact-mtp", "Hib Exact\nMTP", rest["hib-exact-mtp"], "#2ca02c"),
        ("hib-fast-mtp-v2", "Hib Fast\nMTP", rest["hib-fast-mtp-v2"], "#1f77b4"),
        ("hib-fast-dflash2", "Hib Fast\nDFlash2", rest["hib-fast-dflash2"], "#17becf"),
        ("tf-fp4-mtp", "TF v1.3.8\nFP4-Local", rest["tf-fp4-mtp"], "#ff7f0e"),
        ("tf-mlx4-mtp", "TF v1.3.8\nMLX-4bit", rest["tf-mlx4-mtp"], "#d62728"),
    ]
    tx = np.arange(len(task_arms))
    t_acc = [r["tasks"]["accuracy_pct"] for _, _, r, _ in task_arms]
    # vision accuracy from hib-fast-mtp-rest for hib-fast-mtp since v2 didn't re-run vision
    v_acc = []
    for k, _, r, _ in task_arms:
        vr = rest["hib-fast-mtp"]["vision"]["c1"] if k == "hib-fast-mtp-v2" else r["vision"]["c1"]
        tot = sum(item["runs"][0]["total"] for item in vr)
        got = sum(item["runs"][0]["score"] for item in vr)
        v_acc.append(100.0 * got / tot)
    r_t = ax.bar(tx - 0.18, t_acc, width=0.35, color=[a[3] for a in task_arms], label="60-Item Text Tasks (%)")
    r_v = ax.bar(tx + 0.18, v_acc, width=0.35, color=[a[3] for a in task_arms], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.5, label="15-Check Vision OCR (%)")
    annotate_bars(ax, r_t, "{:.1f}%", fontsize=7.2)
    annotate_bars(ax, r_v, "{:.1f}%", fontsize=7.2)
    ax.set_title("Deterministic Task & Vision Accuracy\n(T=0, max_tokens=1536; TF logprobs unsupported)")
    ax.set_xticks(tx)
    ax.set_xticklabels([a[1] for a in task_arms], fontsize=8.2)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="lower right")

    fig.suptitle("Quality Analysis: Hibana Fast vs Exact Loss + Cross-Engine Task/Vision Accuracy", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(CHARTS / "quality_ppl_kld_tasks.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart6_vision(rest: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.3))
    items = ["vis_512", "vis_1024", "vis_1080p", "vis_multi4"]
    xlabels = ["512x512\n(295 tok)", "1024x1024\n(1070 tok)", "1920x1080\n(2074 tok)", "4x1024^2\n(4139 tok)"]
    x = np.arange(len(items))
    w = 0.15

    # Panel 1: c=1 Vision TTFT
    ymax = 0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        c1 = {e["id"]: e for e in rest[arm]["vision"]["c1"]}
        vals = [c1[it]["ttft_ms_med"] for it in items]
        ymax = max(ymax, max(vals))
        rects = ax1.bar(x + (idx - 2) * w, vals, width=w, label=label, color=col)
        for r in rects:
            h = r.get_height()
            ax1.annotate(f"{h:.0f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax1.set_title("Vision Prefill + Encode TTFT (c = 1)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("TTFT (ms)")
    ax1.set_ylim(0, ymax * 1.24)

    # Panel 2: c=1 Vision Decode tok/s
    ymax = 0
    for idx, (arm, label, col) in enumerate(ARMS_ORDER):
        c1 = {e["id"]: e for e in rest[arm]["vision"]["c1"]}
        vals = [c1[it]["decode_tps_med"] for it in items]
        ymax = max(ymax, max(vals))
        rects = ax2.bar(x + (idx - 2) * w, vals, width=w, label=label, color=col)
        for r in rects:
            h = r.get_height()
            ax2.annotate(f"{h:.0f}", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax2.set_title("Vision Post-Image Decode Speed (c = 1)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels)
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, ymax * 1.24)

    # Panel 3: c=4 1080p Aggregate Decode vs Wall Time
    ax3_x = np.arange(len(ARMS_ORDER))
    agg_c4 = [rest[arm]["vision"]["c4"]["agg_decode_tps"] for arm, _, _ in ARMS_ORDER]
    walls = [rest[arm]["vision"]["c4"]["wall_s"] for arm, _, _ in ARMS_ORDER]
    rects = ax3.bar(ax3_x, agg_c4, width=0.55, color=[a[2] for a in ARMS_ORDER])
    for i, r in enumerate(rects):
        h = r.get_height()
        ax3.annotate(f"{h:.1f} tok/s\n({walls[i]:.2f}s)", (r.get_x() + r.get_width() / 2, h),
                     textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7.6)
    ax3.set_title("Concurrent 1080p Vision (c = 4)\nAggregate Decode & Wall Time")
    ax3.set_xticks(ax3_x)
    short_labels = ["Hibana\nFast\n(MTP)", "Hibana\nFast\n(DFlash2)", "Hibana\nExact\n(MTP)", "TensorFold\nv1.3.8\n(MLX-4bit)", "TensorFold\nv1.3.8\n(FP4-Local)"]
    ax3.set_xticklabels(short_labels, fontsize=7.8)
    ax3.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax3.set_ylim(0, max(agg_c4) * 1.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.92), frameon=True)
    fig.suptitle("Multimodal Vision Benchmark: Native TensorFold v1.3.8 (--vision) vs Hibana (HIBANA_VISION=1)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(CHARTS / "vision_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart7_agentic_maxctx(rest: dict, summary: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 5.5))

    agentic_arms = [
        ("hib-fast-mtp", "Hibana Fast (MTP)", "#1f77b4", "o", "-"),
        ("hib-exact-mtp", "Hibana Exact (MTP)", "#2ca02c", "s", "-"),
        ("tf-mlx4-mtp", "TensorFold (MLX-4bit)", "#d62728", "D", "--"),
        ("tf-fp4-mtp", "TensorFold (FP4-Local)", "#ff7f0e", "^", "--"),
    ]

    # Panel 1: 6-turn c=8 agentic turn-by-turn TTFT (shows 79.8% prefix caching vs 0.0% re-prefill!)
    turns = [1, 2, 3, 4, 5, 6]
    end_offsets = {"tf-fp4-mtp": (4, 5), "tf-mlx4-mtp": (4, -6), "hib-exact-mtp": (4, 5), "hib-fast-mtp": (4, -6)}
    for arm, label, col, mk, ls in agentic_arms:
        ts = rest[arm]["agentic"]["c8"]["turns"]
        ttfts_s = [t["ttft_ms_med"] / 1000.0 for t in ts]
        ax1.plot(turns, ttfts_s, marker=mk, linestyle=ls, color=col, linewidth=2.2, label=label)
        dx, dy = end_offsets[arm]
        ax1.annotate(f"{ttfts_s[-1]:.1f}s", (6, ttfts_s[-1]), textcoords="offset points", xytext=(dx, dy), fontsize=7.8, color=col, va="center")
    ax1.set_title("6-Turn Coding Session @ c = 8 (to ~25.6K tok)\nTurn-by-Turn TTFT (Hibana 79.8% Hit vs TF 0%)")
    ax1.set_xticks(turns)
    ax1.set_xticklabels([f"T{t}\n(~{8 + (t-1)*3.5:.0f}K)" for t in turns], fontsize=8)
    ax1.set_ylabel("Median Turn TTFT (seconds)")
    ax1.set_xlim(0.8, 6.75)
    ax1.set_ylim(0, 95)
    ax1.legend(loc="upper left")

    # Panel 2: Total 6-Turn Agentic Session Wall Time (c=1, 4, 8)
    conns = [1, 4, 8]
    cx = np.arange(len(conns))
    cw = 0.19
    ymax = 0
    for idx, (arm, label, col, _, _) in enumerate(agentic_arms):
        walls = [rest[arm]["agentic"][f"c{c}"]["total_wall_s"] for c in conns]
        ymax = max(ymax, max(walls))
        rects = ax2.bar(cx + (idx - 1.5) * cw, walls, width=cw, label=label, color=col)
        for r in rects:
            h = r.get_height()
            ax2.annotate(f"{h:.0f}s", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax2.set_title("6-Turn Agentic Session Total Wall Time\n(Prefix Cache + SSD Tier vs No Prompt Cache)")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax2.set_ylabel("Total Wall Time (seconds, lower is better)")
    ax2.set_ylim(0, ymax * 1.2)

    # Panel 3: Context Capacity Comparison (Empirical Verified vs In-RAM KV Pool Ceiling)
    cs = summary["context_sizing"]
    bars_cfg = [
        ("Hibana Fast\n(NVFP4 KV+W3)", cs["hib-fast-mtp"]["kv_pages_ram"] / 1000.0, 524.2, "#1f77b4"),
        ("Hibana Exact\n(FP8 KV+SSD)", cs["hib-exact-mtp"]["kv_pages_ram"] / 1000.0, 524.2, "#2ca02c"),
        ("TensorFold\nFP4 (Paged)", cs["tf-fp4-mtp_paged"]["total_kv_tokens_capacity"] / 1000.0, 524.2, "#ff7f0e"),
        ("TensorFold\nMLX4 (Paged)", cs["tf-mlx4-mtp_paged"]["total_kv_tokens_capacity"] / 1000.0, 524.2, "#d62728"),
    ]
    bx = np.arange(len(bars_cfg))
    ram_k = [b[1] for b in bars_cfg]
    emp_k = [b[2] for b in bars_cfg]
    r_pool = ax3.bar(bx - 0.18, ram_k, width=0.35, color=[b[3] for b in bars_cfg], alpha=0.38, hatch="..", edgecolor="black", linewidth=0.5, label="In-RAM KV Pool Tokens (K)")
    r_emp = ax3.bar(bx + 0.18, emp_k, width=0.35, color=[b[3] for b in bars_cfg], label="Empirical c=4/c=8 Agg Verified (K)")
    annotate_bars(ax3, r_pool, "{:.0f}K", fontsize=7.5)
    annotate_bars(ax3, r_emp, "{:.0f}K", fontsize=7.5)
    ax3.set_title("Concurrent Context Capacity (RAM KV Pool)\n(Hibana Exact @ 524K Uses +200 GiB SSD Spillover)")
    ax3.set_xticks(bx)
    ax3.set_xticklabels([b[0] for b in bars_cfg], fontsize=8)
    ax3.set_ylabel("Aggregate Context Tokens (Thousands)")
    ax3.set_ylim(0, max(ram_k) * 1.18)
    ax3.legend(loc="upper right", fontsize=7.8)

    fig.suptitle("Long-Context Agentic Simulation & Concurrent Context Sizing (TP=1 DGX Spark)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(CHARTS / "agentic_and_maxctx.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    summary, perf, rest, spec_delta = build_summary_json()
    chart0_headline(perf, rest)
    chart1_decode_throughput(perf)
    chart2_latency(perf)
    chart3_cold_prefill(rest)
    chart4_drafter_ablation(perf, spec_delta)
    chart5_quality(summary, rest)
    chart6_vision(rest)
    chart7_agentic_maxctx(rest, summary)
    for p in sorted(CHARTS.glob("*.png")):
        print("GENERATED:", p.name, f"{p.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
