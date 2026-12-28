#!/usr/bin/env python3
"""Generate summary_tables.json and charts/*.png from sanitized results/.

Reads only results/. Writes results/summary_tables.json and charts/*.png.
Re-running on unchanged results reproduces summary_tables.json byte for byte.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "results"))
CHARTS = Path(os.environ.get("CHARTS_DIR", ROOT / "charts"))
CHARTS.mkdir(parents=True, exist_ok=True)

DOMAINS = ["wikitext2", "chat_reasoning", "agentic_coding", "tool_use", "deep_research", "long_tail"]
DOMAIN_LABEL = {
    "wikitext2": "WikiText-2",
    "chat_reasoning": "Chat / Reason",
    "agentic_coding": "Agentic Code",
    "tool_use": "Tool Use",
    "deep_research": "Deep Research",
    "long_tail": "Long Tail",
}
TASK_CATS = ["math", "code", "stem_mcq", "tool_calling", "long_context"]
TASK_LABEL = {
    "math": "Math (40)",
    "code": "Code (30)",
    "stem_mcq": "STEM MCQ (50)",
    "tool_calling": "Tool Call (30)",
    "long_context": "64K/128K (10)",
    "pooled": "Pooled (160)",
}
CODEC_ORDER = [
    "u24_tri_f1_k2p75_d4",
    "u24_tri_f1_k3_d3",
    "u24_p3sum_k3p25",
    "u24_p3sum_k3p5",
    "u24_p3sum_k3p75",
    "u24_tri_f2_k4_d2",
    "u24_tri_f2_k4p25_d1",
    "plain8",
]
CODEC_SHORT = {
    "u24_tri_f1_k2p75_d4": "u24_tri k2.75 (2.75)",
    "u24_tri_f1_k3_d3": "u24_tri k3 (3.00)",
    "u24_p3sum_k3p25": "u24_p3sum k3.25 (3.25)",
    "u24_p3sum_k3p5": "u24_p3sum k3.5 (3.50)",
    "u24_p3sum_k3p75": "u24_p3sum k3.75 (3.75)",
    "u24_tri_f2_k4_d2": "u24_tri k4 (4.00)",
    "u24_tri_f2_k4p25_d1": "u24_tri k4.25 (4.25)",
    "plain8": "plain8 (8.00)",
}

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


def round_tree(x, nd: int = 6):
    if isinstance(x, float):
        return None if np.isnan(x) else round(x, nd)
    if isinstance(x, dict):
        return {k: round_tree(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_tree(v, nd) for v in x]
    return x


def save(fig, name: str) -> None:
    fig.savefig(CHARTS / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_data() -> dict:
    meta = json.loads((RESULTS / "checkpoints_meta.json").read_text())
    arms = []
    for entry in meta["arms"]:
        a = dict(entry)
        if a.get("logit_file"):
            ld = json.loads((RESULTS / a["logit_file"]).read_text())
            a["pooled"] = ld["pooled"]
            a["by_domain"] = ld["by_domain"]
        else:
            a["pooled"] = a["ref_metrics"]
            a["by_domain"] = None
        if a.get("task_file"):
            td = json.loads((RESULTS / a["task_file"]).read_text())
            a["tasks"] = td
        else:
            a["tasks"] = None
        if a.get("qad_file"):
            qd = json.loads((RESULTS / a["qad_file"]).read_text())
            a["qad"] = qd
        else:
            a["qad"] = None
        arms.append(a)
    return {
        "bf16_teacher": meta["bf16_teacher"],
        "arms": arms,
        "runtime_eval_notes": meta["runtime_eval_notes"],
    }


def make_headline(data: dict) -> None:
    arms = [a for a in data["arms"] if a.get("plot_in_main", True)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1.12]})

    # Panel 1: Pareto scatter — Non-PLE transformer weights (GiB) vs Mean KLD (lower is better)
    # Separates the 128-shard PLE n-gram table (BF16 38.15 GiB, int8row 19.85 GiB, Q8_0 20.31 GiB).
    offsets = {
        "ud_q4_k_xl_ref": (0.7, -0.0022, "left", "center"),
        "ud_iq4_nl": (1.0, -0.0022, "left", "center"),
        "hi2_v6_pt_ref": (-1.0, -0.0022, "right", "top"),
        "hi2_v6_hix2": (1.0, 0.0040, "left", "bottom"),
        "fitq2_375": (-1.2, -0.0075, "right", "top"),
        "hi2_v7_375_kfc_pt_a8": (-1.2, -0.0014, "right", "center"),
        "hi2_v7_375_kfc": (-1.2, 0.0026, "right", "bottom"),
        "hi2_v7_350_kfc_pt_a8": (-1.1, 0.0004, "right", "center"),
        "hi2_v7_350_kfc": (0.9, 0.0018, "left", "bottom"),
    }
    base_names = {
        "ud_q4_k_xl_ref": "UD-Q4_K_XL (ref)",
        "ud_iq4_nl": "UD-IQ4_NL (llama.cpp)",
        "hi2_v6_pt_ref": "HI2 v6.0 (PT ref)",
        "hi2_v6_hix2": "HI2 v6.0 (hix2)",
        "fitq2_375": "FITQ 2.0 3.75 (hix2)",
        "hi2_v7_375_kfc_pt_a8": "HI2 v7.0 3.75 (PT W+A8)",
        "hi2_v7_375_kfc": "HI2 v7.0 3.75 (hix2 M4)",
        "hi2_v7_350_kfc_pt_a8": "HI2 v7.0 3.50 (PT W+A8)",
        "hi2_v7_350_kfc": "HI2 v7.0 3.50 (hix2 M4)",
    }
    for a in arms:
        x = a["non_ple_gib"]
        y = a["pooled"]["kld"]
        size = 110 if a["kind"] == "live" else 90
        ax1.scatter(x, y, s=size, c=a["color"], marker=a["marker"], edgecolor="white", linewidth=1.1, zorder=4)
        dx, dy, ha, va = offsets[a["id"]]
        ax1.annotate(
            f"{base_names[a['id']]}\n{x:.2f} GiB · {y:.4f}",
            xy=(x, y),
            xytext=(x + dx, y + dy),
            ha=ha,
            va=va,
            fontsize=7.2,
            color="#1E293B",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.8},
            zorder=5,
        )

    # Brackets highlighting hix2 vs PyTorch W+A8 offsets (identical weights)
    v6_pt = next(a for a in arms if a["id"] == "hi2_v6_pt_ref")
    v6_hx = next(a for a in arms if a["id"] == "hi2_v6_hix2")
    v6_delta = v6_hx["pooled"]["kld"] - v6_pt["pooled"]["kld"]
    v6_mid_y = (v6_pt["pooled"]["kld"] + v6_hx["pooled"]["kld"]) / 2.0
    v6_x = v6_pt["non_ple_gib"]
    ax1.plot([v6_x, v6_x], [v6_pt["pooled"]["kld"], v6_hx["pooled"]["kld"]], color="#475569", lw=1.1, ls="--", zorder=3)
    ax1.annotate(
        f"+{v6_delta:.4f}\n(v6 TP=2)",
        xy=(v6_x, v6_mid_y),
        xytext=(v6_x + 2.3, v6_mid_y),
        ha="center",
        va="center",
        fontsize=7.1,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#F8FAFC", "ec": "#CBD5E1", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 0.7},
    )
    v7_pt = next(a for a in arms if a["id"] == "hi2_v7_375_kfc_pt_a8")
    v7_hx = next(a for a in arms if a["id"] == "hi2_v7_375_kfc")
    v7_delta = v7_hx["pooled"]["kld"] - v7_pt["pooled"]["kld"]
    v7_mid_y = (v7_pt["pooled"]["kld"] + v7_hx["pooled"]["kld"]) / 2.0
    v7_x = v7_pt["non_ple_gib"]
    ax1.plot([v7_x, v7_x], [v7_pt["pooled"]["kld"], v7_hx["pooled"]["kld"]], color="#7C3AED", lw=1.1, ls="--", zorder=3)
    ax1.annotate(
        f"+{v7_delta:.4f}\n(v7 M4)",
        xy=(v7_x, v7_mid_y),
        xytext=(v7_x + 1.55, v7_mid_y + 0.0025),
        ha="left",
        va="center",
        fontsize=7.1,
        color="#4C1D95",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#F5F3FF", "ec": "#C4B5FD", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#7C3AED", "lw": 0.7},
    )

    ax1.set_xlim(11.9, 26.8)
    ax1.set_ylim(0.022, 0.075)
    ax1.set_xlabel("Non-PLE transformer weights (GiB, excluding PLE n-gram table)")
    ax1.set_ylabel("Mean KLD vs BF16 (nats/tok, lower is better)")
    ax1.set_title("Non-PLE weights vs logit divergence")
    ax1.text(
        0.015,
        0.02,
        "PLE n-gram table excluded: BF16 38.15 · Q8_0 20.31 · int8row 19.85 GiB",
        transform=ax1.transAxes,
        fontsize=7.0,
        color="#475569",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#F8FAFC", "ec": "#E2E8F0", "lw": 0.6},
    )

    # Legend for marker shapes
    h_live = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=8, label="In-engine dump (live)")
    h_ref = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#475569", markersize=7.2, label="PyTorch W+A8 / HF ref")
    ax1.legend(handles=[h_live, h_ref], loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    # Panel 2: Quality Retention (%) across live engines
    live = [a for a in arms if a["kind"] == "live"]
    x_pos = np.arange(len(live))
    w = 0.26
    top5 = [a["pooled"]["top5_agree_pct"] for a in live]
    exp_acc = [a["pooled"]["expected_accept_pct"] for a in live]
    task_acc = [a["tasks"]["overall"]["accuracy_pct"] if a["tasks"] else np.nan for a in live]

    b1 = ax2.bar(x_pos - w, top5, width=w, color="#2F6DB5", edgecolor="white", linewidth=0.7, label="Top-5 agreement (%)")
    b2 = ax2.bar(x_pos, exp_acc, width=w, color="#0D9488", edgecolor="white", linewidth=0.7, label="Expected acceptance (%)")
    task_vals = [v if not np.isnan(v) else 0.0 for v in task_acc]
    b3 = ax2.bar(x_pos + w, task_vals, width=w, color="#E07B00", edgecolor="white", linewidth=0.7, label="160-item greedy (%)")

    for i, bar in enumerate(b1):
        ax2.text(bar.get_x() + bar.get_width() / 2, top5[i] + 0.18, f"{top5[i]:.2f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    for i, bar in enumerate(b2):
        ax2.text(bar.get_x() + bar.get_width() / 2, exp_acc[i] + 0.18, f"{exp_acc[i]:.2f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    for i, bar in enumerate(b3):
        if np.isnan(task_acc[i]):
            bar.set_visible(False)
            ax2.text(bar.get_x() + bar.get_width() / 2, 88.5, "n/a", ha="center", va="bottom", fontsize=7.5, color="#64748B", rotation=90)
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, task_acc[i] + 0.18, f"{task_acc[i]:.1f}", ha="center", va="bottom", fontsize=7.6, rotation=90)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([a["short_label"] for a in live], fontsize=8.8)
    ax2.set_ylim(88.0, 102.6)
    ax2.set_ylabel("Retention / accuracy (%, higher is better)")
    ax2.set_title("Logit retention and 160-item accuracy")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)

    fig.suptitle("Qwen4-35B-A3B quantization quality: size vs fidelity vs task accuracy")
    save(fig, "headline.png")


def make_logit_overview(data: dict) -> None:
    arms = [a for a in data["arms"] if a.get("plot_in_main", True)]
    bf16_ppl = data["bf16_teacher"]["ppl"]
    x = np.arange(len(arms))
    labels = [a["tick_label"] for a in arms]
    colors = [a["color"] for a in arms]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), layout="constrained")
    ax_kld, ax_top1, ax_top5, ax_ppl = axes.ravel()

    # (0,0) Mean KLD and Median KLD
    w = 0.36
    mean_kld = [a["pooled"]["kld"] for a in arms]
    med_kld = [a["pooled"]["med_kld"] if a["pooled"]["med_kld"] is not None else np.nan for a in arms]
    b_mean = ax_kld.bar(x - w / 2, mean_kld, width=w, color=colors, edgecolor="white", linewidth=0.7, label="Mean KLD")
    b_med = ax_kld.bar(
        x + w / 2,
        [v if not np.isnan(v) else 0.0 for v in med_kld],
        width=w,
        color=colors,
        alpha=0.45,
        hatch="//",
        edgecolor="#334155",
        linewidth=0.5,
        label="Median KLD",
    )
    for i, bar in enumerate(b_mean):
        ax_kld.text(bar.get_x() + bar.get_width() / 2, mean_kld[i] + 0.0012, f"{mean_kld[i]:.4f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    for i, bar in enumerate(b_med):
        if np.isnan(med_kld[i]):
            bar.set_visible(False)
            ax_kld.text(bar.get_x() + bar.get_width() / 2, 0.002, "n/a", ha="center", va="bottom", fontsize=7.5, color="#64748B", rotation=90)
        else:
            ax_kld.text(bar.get_x() + bar.get_width() / 2, med_kld[i] + 0.0012, f"{med_kld[i]:.4f}", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax_kld.set_xticks(x)
    ax_kld.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=9)
    ax_kld.set_ylim(0, 0.082)
    ax_kld.set_ylabel("KL divergence (nats/tok, lower is better)")
    ax_kld.set_title("Mean and median KLD vs BF16")
    ax_kld.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, facecolor="#475569", edgecolor="white", label="Mean KLD"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#94A3B8", alpha=0.55, hatch="//", edgecolor="#334155", linewidth=0.6, label="Median KLD"),
        ],
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
    )

    # (0,1) Top-1 Disagreement (%)
    t1 = [a["pooled"]["top1_disagree_pct"] for a in arms]
    bars = ax_top1.bar(x, t1, width=0.58, color=colors, edgecolor="white", linewidth=0.7)
    for i, bar in enumerate(bars):
        flips = arms[i]["pooled"].get("top1_flips")
        txt = f"{t1[i]:.2f}%" if flips is None else f"{t1[i]:.2f}%\n({flips})"
        ax_top1.text(bar.get_x() + bar.get_width() / 2, t1[i] + 0.16, txt, ha="center", va="bottom", fontsize=7.6)
    ax_top1.set_xticks(x)
    ax_top1.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=9)
    ax_top1.set_ylim(0, 10.6)
    ax_top1.set_ylabel("Top-1 disagreement (%, lower is better)")
    ax_top1.set_title("Top-1 disagreement vs BF16 (flip count)")

    # (1,0) Top-5 Agreement (%)
    t5 = [a["pooled"]["top5_agree_pct"] for a in arms]
    bars = ax_top5.bar(x, t5, width=0.58, color=colors, edgecolor="white", linewidth=0.7)
    for i, bar in enumerate(bars):
        ax_top5.text(bar.get_x() + bar.get_width() / 2, t5[i] + 0.025, f"{t5[i]:.3f}%", ha="center", va="bottom", fontsize=7.6)
    ax_top5.set_xticks(x)
    ax_top5.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=9)
    ax_top5.set_ylim(99.30, 100.00)
    ax_top5.set_ylabel("Top-5 agreement (%, higher is better)")
    ax_top5.set_title("Top-5 token agreement vs BF16")

    # (1,1) Perplexity vs BF16
    ppls = [a["pooled"]["ppl"] for a in arms]
    ratios = [a["pooled"]["ppl_ratio"] for a in arms]
    bars = ax_ppl.bar(x, ppls, width=0.58, color=colors, edgecolor="white", linewidth=0.7)
    ax_ppl.axhline(bf16_ppl, color="#0F172A", ls="--", lw=1.2, label=f"BF16 teacher ({bf16_ppl:.4f})")
    for i, bar in enumerate(bars):
        ax_ppl.text(
            bar.get_x() + bar.get_width() / 2,
            ppls[i] + 0.006,
            f"{ppls[i]:.4f}\n({ratios[i]:.4f}x)",
            ha="center",
            va="bottom",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.82},
        )
    ax_ppl.set_xticks(x)
    ax_ppl.set_xticklabels(labels, rotation=28, ha="right", rotation_mode="anchor", fontsize=9)
    ax_ppl.set_ylim(3.70, 3.955)
    ax_ppl.set_ylabel("Perplexity (closer to BF16 is better)")
    ax_ppl.set_title("Pooled perplexity vs BF16 teacher")
    ax_ppl.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0")

    fig.suptitle("Full-vocab logit metrics on 18 x 2048 held-out windows (36,846 tokens, 248,320 vocab)")
    save(fig, "logit_metrics_overview.png")


def make_domain_breakdown(data: dict) -> None:
    live = [a for a in data["arms"] if a["by_domain"] is not None and a["kind"] == "live"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Per-domain Mean KLD grouped bars
    x = np.arange(len(DOMAINS))
    n = len(live)
    w = 0.78 / n
    for idx, a in enumerate(live):
        vals = [a["by_domain"][d]["kld"] for d in DOMAINS]
        pos = x + (idx - (n - 1) / 2.0) * w
        bars = ax1.bar(pos, vals, width=w * 0.94, color=a["color"], edgecolor="white", linewidth=0.5, label=a["tick_label"])
        for j, bar in enumerate(bars):
            ax1.text(bar.get_x() + bar.get_width() / 2, vals[j] + 0.0018, f"{vals[j]:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([DOMAIN_LABEL[d] for d in DOMAINS], rotation=22, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 0.128)
    ax1.set_ylabel("Mean KLD vs BF16 (nats/tok, lower is better)")
    ax1.set_title("Per-domain Mean KLD")

    # Right: Per-domain Top-5 Agreement heatmap
    mat = np.array([[a["by_domain"][d]["top5_agree_pct"] for a in live] for d in DOMAINS])
    im = ax2.imshow(mat, cmap="YlGn", vmin=99.05, vmax=100.00, aspect="auto")
    ax2.set_xticks(np.arange(len(live)))
    ax2.set_xticklabels([a["short_label"] for a in live], fontsize=8.5, rotation=20, ha="right", rotation_mode="anchor")
    ax2.set_yticks(np.arange(len(DOMAINS)))
    ax2.set_yticklabels([DOMAIN_LABEL[d] for d in DOMAINS])
    ax2.set_title("Per-domain Top-5 agreement (%)")
    ax2.grid(False)
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt_color = "white" if v >= 99.72 else "#0F172A"
            ax2.text(c, r, f"{v:.2f}%", ha="center", va="center", fontsize=8.4, color=txt_color, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Top-5 agreement (%)")

    fig.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=a["color"]) for a in live],
        labels=[a["tick_label"] for a in live],
        loc="outside lower center",
        ncol=len(live),
        frameon=False,
    )
    fig.suptitle("Six-domain breakdown across live-evaluated checkpoints (6,141 tokens per domain)")
    save(fig, "domain_breakdown.png")


def make_task_quality_and_footprint(data: dict) -> None:
    task_arms = [a for a in data["arms"] if a["tasks"] is not None]
    all_arms = [a for a in data["arms"] if a["kind"] in ("live", "ref") and a["id"] != "hi2_v6_pt_ref"]
    bf16 = data["bf16_teacher"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), layout="constrained", gridspec_kw={"width_ratios": [1.22, 1.0]})

    # Left: 160-item paired greedy accuracy by category
    cats = TASK_CATS + ["pooled"]
    x = np.arange(len(cats))
    n = len(task_arms)
    w = 0.78 / n
    for idx, a in enumerate(task_arms):
        vals = []
        fracs = []
        for c in cats:
            if c == "pooled":
                ov = a["tasks"]["overall"]
                vals.append(ov["accuracy_pct"])
                fracs.append(f"{ov['ok']}/{ov['total']}")
            else:
                cd = a["tasks"]["categories"][c]
                vals.append(cd["accuracy_pct"])
                fracs.append(f"{cd['ok']}/{cd['total']}")
        pos = x + (idx - (n - 1) / 2.0) * w
        bars = ax1.bar(pos, vals, width=w * 0.92, color=a["color"], edgecolor="white", linewidth=0.5, label=a["tick_label"])
        for j, bar in enumerate(bars):
            ax1.text(bar.get_x() + bar.get_width() / 2, vals[j] + 0.12, fracs[j], ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TASK_LABEL[c] for c in cats], rotation=22, ha="right", rotation_mode="anchor", fontsize=9.2)
    ax1.set_ylim(88.5, 102.2)
    ax1.set_ylabel("Greedy exact accuracy (%, higher is better)")
    ax1.set_title("160-item greedy accuracy by category")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3, ncol=2)

    # Right: Stacked horizontal footprint breakdown (GiB)
    fp_rows = [
        ("BF16 teacher\n(multimodal)", bf16["ple_gib"], bf16["text_gib"] - bf16["ple_gib"], 0.0, "BF16 PLE"),
    ]
    for a in sorted(all_arms, key=lambda d: d["text_gib"], reverse=True):
        if a["moe_gib"] is not None:
            fp_rows.append((a["tick_label"], a["ple_gib"], a["moe_gib"], a["dense_head_gib"], a["ple_format"]))
        else:
            fp_rows.append((a["tick_label"], a["ple_gib"], a["non_ple_gib"], 0.0, a["ple_format"]))

    y = np.arange(len(fp_rows))
    ple_vals = np.array([r[1] for r in fp_rows])
    moe_vals = np.array([r[2] for r in fp_rows])
    dense_vals = np.array([r[3] for r in fp_rows])
    tot_vals = ple_vals + moe_vals + dense_vals

    ax2.barh(y, ple_vals, color="#94A3B8", edgecolor="white", linewidth=0.7, label="PLE + embed table")
    ax2.barh(y, moe_vals, left=ple_vals, color="#2F6DB5", edgecolor="white", linewidth=0.7, label="MoE / non-PLE weights")
    ax2.barh(y, dense_vals, left=ple_vals + moe_vals, color="#0D9488", edgecolor="white", linewidth=0.7, label="Dense + head")

    for i, tot in enumerate(tot_vals):
        non_ple = moe_vals[i] + dense_vals[i]
        ax2.text(tot + 1.1, y[i], f"{tot:.1f} GiB ({non_ple:.1f} non-PLE)", va="center", ha="left", fontsize=7.6, color="#1E293B")
    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in fp_rows], fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 146)
    ax2.set_xlabel("Checkpoint size on disk (GiB, lower is better)")
    ax2.set_title("Text checkpoint footprint (PLE vs non-PLE)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    fig.suptitle("End-to-end greedy task scores and checkpoint storage breakdown")
    save(fig, "task_quality_160.png")


def make_hi2v7_codec_and_qad(data: dict) -> None:
    v7_375 = next(a for a in data["arms"] if a["id"] == "hi2_v7_375_kfc")
    v7_350 = next(a for a in data["arms"] if a["id"] == "hi2_v7_350_kfc")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.1), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Left: Codec byte share across 20,480 quantized MoE tensors
    map_375 = {c["name"]: c["pct_bytes"] for c in v7_375["codec_mix"]}
    map_350 = {c["name"]: c["pct_bytes"] for c in v7_350["codec_mix"]}
    y = np.arange(len(CODEC_ORDER))
    h = 0.37
    vals_375 = [map_375.get(k, 0.0) for k in CODEC_ORDER]
    vals_350 = [map_350.get(k, 0.0) for k in CODEC_ORDER]

    b1 = ax1.barh(y - h / 2, vals_375, height=h, color=v7_375["color"], edgecolor="white", linewidth=0.6, label="3.75bpw (3.75 avg)")
    b2 = ax1.barh(y + h / 2, vals_350, height=h, color=v7_350["color"], edgecolor="white", linewidth=0.6, label="3.50bpw (3.27 avg)")
    for i, bar in enumerate(b1):
        if vals_375[i] > 0:
            ax1.text(vals_375[i] + 0.6, bar.get_y() + bar.get_height() / 2, f"{vals_375[i]:.1f}%", va="center", ha="left", fontsize=7.6)
    for i, bar in enumerate(b2):
        if vals_350[i] > 0:
            ax1.text(vals_350[i] + 0.6, bar.get_y() + bar.get_height() / 2, f"{vals_350[i]:.1f}%", va="center", ha="left", fontsize=7.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels([CODEC_SHORT[k] for k in CODEC_ORDER], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 44.5)
    ax1.set_xlabel("Share of quantized MoE bytes (%)")
    ax1.set_title("HI2 v7.0 codec allocation (20,480 tensors)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.6)

    # Right: Layerwise QAD validation MSE reduction (%)
    max_drop = 30.0
    for a in (v7_375, v7_350):
        lr = a["qad"]["layer_reports"]
        layers = np.array([r["layer"] for r in lr])
        drops = np.array([
            (r["base_val_mse"] - r["post_val_mse"]) / r["base_val_mse"] * 100.0 if r["base_val_mse"] > 0 else 0.0
            for r in lr
        ])
        max_drop = max(max_drop, float(np.max(drops)))
        acc_mask = np.array([r["accepted"] for r in lr], dtype=bool)
        acc_mean = float(np.mean(drops[acc_mask])) if np.any(acc_mask) else 0.0
        lbl = f"{a['tick_label']} ({int(np.sum(acc_mask))}/40 acc, mean {acc_mean:.1f}%)"
        ax2.plot(layers, drops, color=a["color"], lw=1.7, marker="o", markersize=3.8, label=lbl, zorder=3)
        if np.any(~acc_mask):
            ax2.scatter(layers[~acc_mask], drops[~acc_mask], color=a["color"], marker="x", s=55, linewidths=1.8, zorder=4)

    ax2.axhline(0.0, color="#64748B", lw=0.9, ls="--")
    ax2.set_xlim(-0.8, 39.8)
    ax2.set_ylim(-2.0, max_drop + 4.5)
    ax2.set_xlabel("Transformer layer index (0 to 39)")
    ax2.set_ylabel("Validation MSE reduction (%, higher is better)")
    ax2.set_title("Layerwise QAD val-MSE reduction (x = rejected)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    fig.suptitle("HI2 v7.0 KFC codec allocation and layerwise QAD acceptance")
    save(fig, "hi2v7_codec_and_qad.png")


def build_summary(data: dict) -> dict:
    arms_out = {}
    for a in data["arms"]:
        qad_sum = None
        if a["qad"]:
            lr = a["qad"]["layer_reports"]
            acc = [r for r in lr if r["accepted"]]
            drops = [(r["base_val_mse"] - r["post_val_mse"]) / r["base_val_mse"] * 100.0 for r in acc if r["base_val_mse"] > 0]
            qad_sum = {
                "recipe": a["qad"]["recipe"],
                "accepted_layers": len(acc),
                "total_layers": len(lr),
                "mean_val_mse_drop_pct": float(np.mean(drops)) if drops else 0.0,
                "plain8_expert_pairs": sum(r["plain8"] for r in lr),
                "avg_layer_bpw": float(np.mean([r["bpw"] for r in lr])),
                "train_tokens": sum(a["qad"]["provenance"]["per_category_train_tokens"].values()),
                "eval_tokens": sum(a["qad"]["provenance"]["per_category_eval_tokens"].values()),
                "final_kl_applied": a["qad"]["final_kl"]["applied"] if "final_kl" in a["qad"] else False,
                "bundle_id": a["qad"]["provenance"]["bundle_id"],
                "corpus_sha256": a["qad"]["provenance"]["corpus_sha256"],
                "manifest_sha256": a["qad"]["provenance"]["manifest_sha256"],
            }
        task_sum = None
        if a["tasks"]:
            task_sum = {
                "overall": a["tasks"]["overall"],
                "categories": {c: a["tasks"]["categories"][c] for c in TASK_CATS},
                "sum_elapsed_s": sum(a["tasks"]["categories"][c]["total_elapsed_s"] for c in TASK_CATS),
                "load_s": a.get("load_s"),
            }
        arms_out[a["id"]] = {
            "label": a["label"],
            "engine": a["engine"],
            "hardware": a["hardware"],
            "text_gib": a["text_gib"],
            "pack_gib": a.get("pack_gib"),
            "ple_gib": a["ple_gib"],
            "ple_format": a["ple_format"],
            "non_ple_gib": a.get("non_ple_gib"),
            "dense_head_gib": a.get("dense_head_gib"),
            "moe_gib": a.get("moe_gib"),
            "moe_bpw": a.get("moe_bpw"),
            "pooled_logits": a["pooled"],
            "by_domain": a["by_domain"],
            "tasks_160": task_sum,
            "qad": qad_sum,
        }
    return round_tree({
        "bf16_teacher": data["bf16_teacher"],
        "runtime_eval_notes": data["runtime_eval_notes"],
        "arms": arms_out,
    }, 6)


def main() -> None:
    data = load_data()
    make_headline(data)
    make_logit_overview(data)
    make_domain_breakdown(data)
    make_task_quality_and_footprint(data)
    make_hi2v7_codec_and_qad(data)
    summary = build_summary(data)
    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote 5 charts and results/summary_tables.json")


if __name__ == "__main__":
    main()
