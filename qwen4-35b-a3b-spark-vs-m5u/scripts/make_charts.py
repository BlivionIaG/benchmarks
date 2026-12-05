#!/usr/bin/env python3
"""Compute summary_tables.json and generate 6 charts for Qwen4-35B-A3B Spark FP8 vs M5 Ultra oQ8e."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

ARMS_ORDER = [
    ("m5u-oq8-plain", "M5 Ultra · oQ8e Plain", "#2B6CB0"),
    ("m5u-oq8-mtp", "M5 Ultra · oQ8e MTP", "#0D9488"),
    ("m5u-oq8-dflash2", "M5 Ultra · oQ8e DFlash2", "#4F46E5"),
    ("spark-fp8-plain", "DGX Spark · FP8 Plain", "#D97706"),
    ("spark-fp8-mtp", "DGX Spark · FP8 MTP", "#EA580C"),
    ("spark-fp8-dflash2", "DGX Spark · FP8 DFlash2", "#DC2626"),
]

SUITES_ORDER = [
    ("coding", "Coding (n=12)"),
    ("livecodebench", "LiveCodeBench (n=12)"),
    ("knowledge_work", "Knowledge Work (n=8)"),
]

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.titlesize": 13.5,
    "figure.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_arm_data() -> dict[str, dict]:
    data = {}
    for arm_id, _, _ in ARMS_ORDER:
        p = RESULTS / f"{arm_id}.json"
        if p.exists():
            data[arm_id] = json.loads(p.read_text())
    return data


def mean(vals: list[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def median(vals: list[float]) -> float:
    return float(statistics.median(vals)) if vals else 0.0


def summarize_rows(rows: list[dict]) -> dict:
    if not rows:
        return {}
    comp_toks = sum(r["completion_tokens"] for r in rows)
    prompt_toks = sum(r["prompt_tokens"] for r in rows)
    decode_s = sum(r["decode_wall_s"] for r in rows)
    srv_decode_s = sum(r["tensorfold"]["seconds"] for r in rows if r.get("tensorfold") and r["tensorfold"].get("seconds"))
    drafted = sum(int(r.get("drafted") or 0) for r in rows)
    accepted = sum(int(r.get("accepted") or 0) for r in rows)
    tprs = [r["tokens_per_round"] for r in rows if r.get("tokens_per_round") is not None]
    srv_tps = [r["server_decode_tok_s"] for r in rows if r.get("server_decode_tok_s") is not None]
    cli_tps = [r["client_decode_tok_s"] for r in rows if r.get("client_decode_tok_s") is not None]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    itl_p50s = [r["itl_p50_ms"] for r in rows if r.get("itl_p50_ms") is not None]
    itl_p95s = [r["itl_p95_ms"] for r in rows if r.get("itl_p95_ms") is not None]
    return {
        "n": len(rows),
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
        "mean_server_decode_tok_s": round(mean(srv_tps), 3),
        "median_server_decode_tok_s": round(median(srv_tps), 3),
        "weighted_server_decode_tok_s": round(comp_toks / srv_decode_s, 3) if srv_decode_s > 0 else None,
        "mean_client_decode_tok_s": round(mean(cli_tps), 3),
        "weighted_client_decode_tok_s": round(comp_toks / decode_s, 3) if decode_s > 0 else None,
        "mean_ttft_s": round(mean(ttfts), 4),
        "median_ttft_s": round(median(ttfts), 4),
        "mean_itl_p50_ms": round(mean(itl_p50s), 2),
        "mean_itl_p95_ms": round(mean(itl_p95s), 2),
        "mean_tokens_per_round": round(mean(tprs), 3) if tprs else None,
        "total_drafted": drafted,
        "total_accepted": accepted,
        "acceptance_rate_pct": round(100.0 * accepted / drafted, 2) if drafted > 0 else None,
    }


def build_summary_tables(arms: dict[str, dict]) -> dict:
    summary: dict = {
        "arms_order": [
            {"id": arm_id, "label": label, "color": color}
            for arm_id, label, color in ARMS_ORDER
            if arm_id in arms
        ],
        "parity": {},
        "specbench_greedy": {},
        "specbench_card_matched": {},
        "concurrency": {},
        "prefill": {},
    }

    # 1. Parity exactness and cross-quant prefix comparison
    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        rows = arms[arm_id].get("parity", [])
        summary["parity"][arm_id] = [
            {
                "sample_id": r["sample_id"],
                "completion_tokens": r["completion_tokens"],
                "output_sha256": r["output_sha256"],
                "token_sha256": r.get("tensorfold", {}).get("token_sha256"),
                "server_decode_tok_s": round(r["server_decode_tok_s"], 2),
                "tokens_per_round": round(r["tokens_per_round"], 3) if r.get("tokens_per_round") is not None else None,
            }
            for r in rows
        ]

    for host_prefix, host_arms in [
        ("m5u", ["m5u-oq8-plain", "m5u-oq8-mtp", "m5u-oq8-dflash2"]),
        ("spark", ["spark-fp8-plain", "spark-fp8-mtp", "spark-fp8-dflash2"]),
    ]:
        present = [a for a in host_arms if a in arms]
        if len(present) >= 2:
            exact = {}
            base_rows = {r["sample_id"]: r for r in arms[present[0]]["parity"]}
            for sid, br in base_rows.items():
                shas = [
                    next(x for x in arms[a]["parity"] if x["sample_id"] == sid)["output_sha256"]
                    for a in present
                ]
                tshas = [
                    next(x for x in arms[a]["parity"] if x["sample_id"] == sid).get("tensorfold", {}).get("token_sha256")
                    for a in present
                ]
                exact[sid] = {
                    "all_output_sha_equal": len(set(shas)) == 1,
                    "all_token_sha_equal": len(set(tshas)) == 1 and None not in tshas,
                    "output_sha256": shas[0],
                    "token_sha256": tshas[0],
                }
            summary["parity"][f"{host_prefix}_three_way_exact"] = exact

    if "m5u-oq8-plain" in arms and "spark-fp8-plain" in arms:
        cross = {}
        m_rows = {r["sample_id"]: r for r in arms["m5u-oq8-plain"]["parity"]}
        s_rows = {r["sample_id"]: r for r in arms["spark-fp8-plain"]["parity"]}
        for sid, mr in m_rows.items():
            sr = s_rows[sid]
            mt, st = mr["output_text"], sr["output_text"]
            prefix = 0
            for a, b in zip(mt, st):
                if a == b:
                    prefix += 1
                else:
                    break
            cross[sid] = {
                "shared_prefix_chars": prefix,
                "m5u_chars": len(mt),
                "spark_chars": len(st),
                "m5u_sha256": mr["output_sha256"],
                "spark_sha256": sr["output_sha256"],
            }
        summary["parity"]["cross_quant_m5u_vs_spark"] = cross

    # 2. SpecBench greedy (32 prompts) & suites
    plain_baselines = {}
    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        rows = arms[arm_id]["specbench_greedy"]
        overall = summarize_rows(rows)
        by_suite = {}
        for suite_id, _ in SUITES_ORDER:
            s_rows = [r for r in rows if r["suite"] == suite_id]
            by_suite[suite_id] = summarize_rows(s_rows)
        summary["specbench_greedy"][arm_id] = {
            "overall": overall,
            "by_suite": by_suite,
        }
        if arm_id.endswith("-plain"):
            host = arm_id.split("-")[0]
            plain_baselines[host] = overall["mean_server_decode_tok_s"]

    for arm_id, d in summary["specbench_greedy"].items():
        host = arm_id.split("-")[0]
        base = plain_baselines.get(host)
        if base and base > 0:
            d["overall"]["speedup_vs_host_plain"] = round(d["overall"]["mean_server_decode_tok_s"] / base, 3)

    # 3. Matched 16-prompt greedy vs model-card sampling
    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        card_rows = arms[arm_id]["specbench_card"]
        card_ids = {(r["suite"], r["sample_id"]) for r in card_rows}
        matched_greedy = [r for r in arms[arm_id]["specbench_greedy"] if (r["suite"], r["sample_id"]) in card_ids]
        g_sum = summarize_rows(matched_greedy)
        c_sum = summarize_rows(card_rows)
        summary["specbench_card_matched"][arm_id] = {
            "greedy_16": g_sum,
            "card_16": c_sum,
            "card_vs_greedy_decode_ratio": round(
                c_sum["mean_server_decode_tok_s"] / g_sum["mean_server_decode_tok_s"], 3
            ) if g_sum["mean_server_decode_tok_s"] > 0 else None,
        }

    # 4. Concurrency scaling (c=1, 4, 8)
    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        conc_out = {}
        for c_row in arms[arm_id]["concurrency"]:
            c = str(c_row["concurrency"])
            tprs = [x["tokens_per_round"] for x in c_row["items"] if x.get("tokens_per_round") is not None]
            conc_out[c] = {
                "concurrency": c_row["concurrency"],
                "requests": c_row["requests"],
                "wall_s": round(c_row["wall_s"], 3),
                "total_completion_tokens": c_row["total_completion_tokens"],
                "aggregate_decode_tok_s": round(c_row["aggregate_decode_tok_s"], 2),
                "mean_per_stream_tok_s": round(c_row["mean_per_stream_tok_s"], 2),
                "mean_ttft_s": round(c_row["mean_ttft_s"], 4),
                "p95_ttft_s": round(c_row["p95_ttft_s"], 4),
                "mean_tokens_per_round": round(mean(tprs), 3) if tprs else None,
            }
        summary["concurrency"][arm_id] = conc_out

    # 5. Cold prefill (pass 1 and pass 2)
    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        p_out = {}
        for row in arms[arm_id]["prefill"]:
            key = f"p{row['pass']}_{row['target_tokens_hint']}"
            p_out[key] = {
                "pass": row["pass"],
                "target_tokens_hint": row["target_tokens_hint"],
                "prompt_tokens": row["prompt_tokens"],
                "completion_tokens": row["completion_tokens"],
                "prefill_seconds": round(row["prefill_seconds"], 3),
                "prefill_tok_s": round(row["prefill_tok_s"], 1),
                "ttft_s": round(row["ttft_s"], 3),
                "server_decode_tok_s": round(row["server_decode_tok_s"], 2),
                "tokens_per_round": round(row["tokens_per_round"], 3) if row.get("tokens_per_round") is not None else None,
            }
        summary["prefill"][arm_id] = p_out

    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def active_arms(arms: dict[str, dict]) -> list[tuple[str, str, str]]:
    return [(a, l, c) for a, l, c in ARMS_ORDER if a in arms]


def add_shared_legend(fig, arm_list: list[tuple[str, str, str]], ncol: int = 3):
    handles = [mpatches.Patch(color=c, label=l) for _, l, c in arm_list]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(ncol, len(handles)),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )


def chart_headline(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), layout="constrained")
    fig.suptitle("Qwen4-35B-A3B True 8-Bit SpecBench Throughput: M5 Ultra (oQ8e) vs DGX Spark (FP8)")

    # Left: Mean single-stream SpecBench greedy decode
    x = np.arange(len(arm_list))
    vals = [summary["specbench_greedy"][a]["overall"]["mean_server_decode_tok_s"] for a, _, _ in arm_list]
    speedups = [summary["specbench_greedy"][a]["overall"].get("speedup_vs_host_plain", 1.0) for a, _, _ in arm_list]
    colors = [c for _, _, c in arm_list]
    short_labels = [l.replace(" · ", "\n") for _, l, _ in arm_list]

    bars = ax1.bar(x, vals, color=colors, width=0.62, edgecolor="#1E293B", linewidth=0.6)
    ymax1 = max(vals) * 1.22
    ax1.set_ylim(0, ymax1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylabel("Mean server decode (tok/s)")
    ax1.set_title("Single-Stream SpecBench Greedy Decode (n=32)")
    for b, v, sp in zip(bars, vals, speedups):
        ax1.annotate(
            f"{v:.1f}\n({sp:.2f}x)",
            xy=(b.get_x() + b.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )

    # Right: Concurrency scaling c=1,4,8
    cs = [1, 4, 8]
    cx = np.arange(len(cs))
    max_c = 0.0
    for arm_id, label, color in arm_list:
        ys = [summary["concurrency"][arm_id][str(c)]["aggregate_decode_tok_s"] for c in cs]
        max_c = max(max_c, max(ys))
        ls = "--" if arm_id.startswith("spark") else "-"
        marker = "s" if arm_id.startswith("spark") else "o"
        ax2.plot(cx, ys, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6, label=label)
        # Annotate end point cleanly, offsetting close values at c=8
        y_off = 0
        if arm_id == "m5u-oq8-mtp":
            y_off = 5
        elif arm_id == "m5u-oq8-plain":
            y_off = -6
        ax2.annotate(
            f"{ys[-1]:.1f}",
            xy=(cx[-1], ys[-1]),
            xytext=(6, y_off),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.0,
            color=color,
            fontweight="bold",
        )

    ax2.set_xticks(cx)
    ax2.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax2.set_xlim(-0.15, 2.38)
    ax2.set_ylim(0, max_c * 1.16)
    ax2.set_ylabel("Aggregate decode throughput (tok/s)")
    ax2.set_title("Multi-Stream Concurrency Scaling (8 Coding Prompts)")

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "headline.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_specbench_suites(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, ax = plt.subplots(figsize=(12.8, 5.2), layout="constrained")
    fig.suptitle("SpecBench Greedy Decode Throughput by Task Suite (Server Decode tok/s)")

    n_suites = len(SUITES_ORDER)
    n_arms = len(arm_list)
    width = 0.80 / n_arms
    base_x = np.arange(n_suites)

    max_y = 0.0
    for i, (arm_id, label, color) in enumerate(arm_list):
        offset = (i - (n_arms - 1) / 2.0) * width
        ys = [
            summary["specbench_greedy"][arm_id]["by_suite"][sid]["mean_server_decode_tok_s"]
            for sid, _ in SUITES_ORDER
        ]
        max_y = max(max_y, max(ys))
        rects = ax.bar(base_x + offset, ys, width=width * 0.92, color=color, edgecolor="#1E293B", linewidth=0.5)
        for r, v in zip(rects, ys):
            ax.annotate(
                f"{v:.1f}",
                xy=(r.get_x() + r.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )

    ax.set_xticks(base_x)
    ax.set_xticklabels([sname for _, sname in SUITES_ORDER], fontsize=10.5)
    ax.set_ylabel("Mean server decode (tok/s)")
    ax.set_ylim(0, max_y * 1.18)

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "specbench_suites.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_speculation_acceptance(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    drafted_arms = [(a, l, c) for a, l, c in arm_list if not a.endswith("-plain")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), layout="constrained")
    fig.suptitle("Speculative Decoding Acceptance vs Effective Speedup (MTP vs DFlash2)")

    # Left: Mean tokens/round by suite for drafted arms
    base_x = np.arange(len(SUITES_ORDER))
    n_d = max(1, len(drafted_arms))
    width = 0.78 / n_d
    max_tpr = 1.0
    for i, (arm_id, label, color) in enumerate(drafted_arms):
        offset = (i - (n_d - 1) / 2.0) * width
        ys = [
            summary["specbench_greedy"][arm_id]["by_suite"][sid]["mean_tokens_per_round"] or 1.0
            for sid, _ in SUITES_ORDER
        ]
        max_tpr = max(max_tpr, max(ys))
        rects = ax1.bar(base_x + offset, ys, width=width * 0.92, color=color, edgecolor="#1E293B", linewidth=0.5)
        for r, v in zip(rects, ys):
            ax1.annotate(
                f"{v:.2f}",
                xy=(r.get_x() + r.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax1.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax1.set_xticks(base_x)
    ax1.set_xticklabels([s for _, s in SUITES_ORDER], fontsize=9.5)
    ax1.set_ylabel("Mean emitted tokens per round")
    ax1.set_ylim(0, max_tpr * 1.22)
    ax1.set_title("Acceptance Yield (Tokens / Forward Round)")

    # Right: Per-prompt scatter TPR vs decode speed across all 32 greedy prompts
    max_x, max_y = 1.2, 10.0
    for arm_id, label, color in arm_list:
        rows = arms[arm_id]["specbench_greedy"]
        xs = [r["tokens_per_round"] for r in rows]
        ys = [r["server_decode_tok_s"] for r in rows]
        max_x = max(max_x, max(xs))
        max_y = max(max_y, max(ys))
        marker = "s" if arm_id.startswith("spark") else "o"
        ax2.scatter(xs, ys, color=color, marker=marker, s=36, alpha=0.82, edgecolors="#1E293B", linewidths=0.4)

    ax2.set_xlim(0.92, max_x * 1.08)
    ax2.set_ylim(0, max_y * 1.14)
    ax2.set_xlabel("Tokens per round (emitted / server rounds)")
    ax2.set_ylabel("Server decode (tok/s)")
    ax2.set_title("Per-Prompt Decode vs Acceptance (All 32 Prompts)")

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "speculation_acceptance.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_concurrency_scaling(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.9), layout="constrained")
    fig.suptitle("Concurrency Sweep (c = 1, 4, 8): Throughput, Per-Stream Speed & Latency")

    cs = [1, 4, 8]
    cx = np.arange(len(cs))

    max_agg, max_per, max_ttft = 0.0, 0.0, 0.0
    for arm_id, label, color in arm_list:
        cd = summary["concurrency"][arm_id]
        aggs = [cd[str(c)]["aggregate_decode_tok_s"] for c in cs]
        pers = [cd[str(c)]["mean_per_stream_tok_s"] for c in cs]
        ttft_m = [cd[str(c)]["mean_ttft_s"] for c in cs]
        ttft_p95 = [cd[str(c)]["p95_ttft_s"] for c in cs]
        max_agg = max(max_agg, max(aggs))
        max_per = max(max_per, max(pers))
        max_ttft = max(max_ttft, max(ttft_p95))

        ls = "--" if arm_id.startswith("spark") else "-"
        marker = "s" if arm_id.startswith("spark") else "o"
        ax1.plot(cx, aggs, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5)
        ax2.plot(cx, pers, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5)
        ax3.plot(cx, ttft_m, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.5)
        ax3.plot(cx, ttft_p95, color=color, linestyle=":", marker="^", linewidth=1.3, markersize=4.5, alpha=0.75)

    for ax in (ax1, ax2, ax3):
        ax.set_xticks(cx)
        ax.set_xticklabels(["c=1", "c=4", "c=8"])

    ax1.set_ylim(0, max_agg * 1.15)
    ax1.set_ylabel("Aggregate decode (tok/s)")
    ax1.set_title("Aggregate Throughput")

    ax2.set_ylim(0, max_per * 1.15)
    ax2.set_ylabel("Mean per-stream decode (tok/s)")
    ax2.set_title("Per-Stream Decode Speed")

    ax3.set_ylim(0, max_ttft * 1.16)
    ax3.set_ylabel("TTFT (seconds)")
    ax3.set_title("Mean TTFT (solid) & P95 (dotted)")

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "concurrency_scaling.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_prefill_and_ttft(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), layout="constrained")
    fig.suptitle("Cold Prefill Scaling & Long-Context Decode Stability (Pass 2, Warm Kernels)")

    hints = [2048, 8192, 32768]
    labels = ["1,969 tok\n(2K bucket)", "7,334 tok\n(8K bucket)", "27,859 tok\n(32K bucket)"]
    bx = np.arange(len(hints))
    n_a = len(arm_list)
    width = 0.80 / n_a

    max_pf, max_dec = 0.0, 0.0
    for i, (arm_id, label, color) in enumerate(arm_list):
        offset = (i - (n_a - 1) / 2.0) * width
        pf_vals = [summary["prefill"][arm_id][f"p2_{h}"]["prefill_tok_s"] for h in hints]
        dec_vals = [summary["prefill"][arm_id][f"p2_{h}"]["server_decode_tok_s"] for h in hints]
        max_pf = max(max_pf, max(pf_vals))
        max_dec = max(max_dec, max(dec_vals))

        r1 = ax1.bar(bx + offset, pf_vals, width=width * 0.92, color=color, edgecolor="#1E293B", linewidth=0.5)
        for r, v in zip(r1, pf_vals):
            ax1.annotate(
                f"{v/1000:.1f}k",
                xy=(r.get_x() + r.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

        ls = "--" if arm_id.startswith("spark") else "-"
        marker = "s" if arm_id.startswith("spark") else "o"
        ax2.plot(bx, dec_vals, color=color, linestyle=ls, marker=marker, linewidth=2.1, markersize=6)

    ax1.set_xticks(bx)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("Prefill throughput (prompt tok/s)")
    ax1.set_ylim(0, max_pf * 1.18)
    ax1.set_title("Cold Prefill Speed (Pass 2)")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=9.5)
    ax2.set_ylabel("Post-prefill decode (tok/s)")
    ax2.set_ylim(0, max_dec * 1.18)
    ax2.set_title("Decode Speed After Cold Prefill (128 Output Tokens)")

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "prefill_and_ttft.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_sampling_greedy_vs_card(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    drafted_arms = [(a, l, c) for a, l, c in arm_list if not a.endswith("-plain")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), layout="constrained")
    fig.suptitle("Matched 16-Prompt Subset: Greedy (T=0) vs Model-Card Sampling (T=1.0, top_p=0.95)")

    x1 = np.arange(len(arm_list))
    w = 0.36
    g_dec = [summary["specbench_card_matched"][a]["greedy_16"]["mean_server_decode_tok_s"] for a, _, _ in arm_list]
    c_dec = [summary["specbench_card_matched"][a]["card_16"]["mean_server_decode_tok_s"] for a, _, _ in arm_list]
    colors1 = [c for _, _, c in arm_list]

    b1 = ax1.bar(x1 - w / 2, g_dec, width=w, color=colors1, edgecolor="#1E293B", linewidth=0.6)
    b2 = ax1.bar(x1 + w / 2, c_dec, width=w, color=colors1, edgecolor="#1E293B", linewidth=0.6, hatch="//", alpha=0.72)
    for b, v in list(zip(b1, g_dec)) + list(zip(b2, c_dec)):
        ax1.annotate(
            f"{v:.1f}",
            xy=(b.get_x() + b.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels([l.replace(" · ", "\n") for _, l, _ in arm_list], fontsize=8.3)
    ax1.set_ylabel("Mean server decode (tok/s)")
    ax1.set_ylim(0, max(g_dec + c_dec) * 1.18)
    ax1.set_title("Decode Throughput (Solid = Greedy, Hatched = T=1.0)")

    x2 = np.arange(len(drafted_arms))
    g_tpr = [summary["specbench_card_matched"][a]["greedy_16"]["mean_tokens_per_round"] for a, _, _ in drafted_arms]
    c_tpr = [summary["specbench_card_matched"][a]["card_16"]["mean_tokens_per_round"] for a, _, _ in drafted_arms]
    colors2 = [c for _, _, c in drafted_arms]

    d1 = ax2.bar(x2 - w / 2, g_tpr, width=w, color=colors2, edgecolor="#1E293B", linewidth=0.6)
    d2 = ax2.bar(x2 + w / 2, c_tpr, width=w, color=colors2, edgecolor="#1E293B", linewidth=0.6, hatch="//", alpha=0.72)
    for b, v in list(zip(d1, g_tpr)) + list(zip(d2, c_tpr)):
        ax2.annotate(
            f"{v:.2f}",
            xy=(b.get_x() + b.get_width() / 2, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l.replace(" · ", "\n") for _, l, _ in drafted_arms], fontsize=8.5)
    ax2.set_ylabel("Mean emitted tokens per round")
    ax2.set_ylim(0, max(g_tpr + c_tpr) * 1.20)
    ax2.set_title("Acceptance Yield Under Sampling vs Greedy")

    add_shared_legend(fig, arm_list, ncol=3)
    fig.savefig(CHARTS / "sampling_greedy_vs_card.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    arms = load_arm_data()
    if not arms:
        raise SystemExit("No arm result files found under results/")
    summary = build_summary_tables(arms)
    chart_headline(summary, arms)
    chart_specbench_suites(summary, arms)
    chart_speculation_acceptance(summary, arms)
    chart_concurrency_scaling(summary, arms)
    chart_prefill_and_ttft(summary, arms)
    chart_sampling_greedy_vs_card(summary, arms)
    print(f"Generated summary_tables.json and 6 charts for {len(arms)} arm(s): {[a for a, _, _ in active_arms(arms)]}")


if __name__ == "__main__":
    main()
