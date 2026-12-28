#!/usr/bin/env python3
"""Generate summary_tables.json and charts/*.png from results/compute_model_inputs.json.

Reads only results/. Writes results/summary_tables.json and charts/*.png.
Re-running on unchanged inputs reproduces summary_tables.json byte for byte.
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

VALU_COMPONENTS = [
    ("mul_u24", "v_mul_u32_u24 (1 cyc)", "#0D9488"),
    ("mul_lo_u32", "v_mul_lo_u32 (4 cyc)", "#DC2626"),
    ("shift_mask_add_xor", "Shift/mask/add/xor", "#475569"),
    ("perm_or_lut", "v_perm_b32 / LUT", "#2F6DB5"),
    ("bpermute_or_lds", "ds_bpermute / LDS", "#E07B00"),
    ("outlier_and_rescale", "Outlier / rescale", "#7C3AED"),
]


def round_tree(x, nd: int = 4):
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: round_tree(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [round_tree(v, nd) for v in x]
    return x


def save(fig, name: str) -> None:
    fig.savefig(CHARTS / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def total_bpw(fmt: dict) -> float:
    return fmt["code_bpw"] + fmt["scale_bpw"] + fmt["outlier_bpw"] + fmt["meta_bpw"]


def rdna_valu_cycles_per_wt(fmt: dict) -> float:
    return sum(fmt["rdna_valu_per4"].values()) / 4.0


def m5u_valu_cycles_per_wt(fmt: dict) -> float:
    return fmt["m5u_valu_per4"] / 4.0


def effective_tops_for_m(hw: dict, fmt: dict, m_tokens: int, two_pass: bool = False) -> float:
    """Analytical roofline (TOP/s) modeling shared-VALU contention on RDNA1/2/3."""
    bpw = total_bpw(fmt)
    bytes_per_wt = bpw / 8.0
    if two_pass:
        bw_bytes_per_wt = bytes_per_wt + (2.0 / max(1.0, float(m_tokens))) * fmt["twopass_write_bytes_per_wt"]
        mac_tax = fmt["epilogue_tax_frac"] * 0.55
        if m_tokens < 64:
            bw_bytes_per_wt *= 1.45
    else:
        bw_bytes_per_wt = bytes_per_wt
        mac_tax = fmt["epilogue_tax_frac"]

    bw_eff = hw["sustained_bw_gbs"] * (hw["decode_launch_overhead_factor"] if m_tokens <= 8 else 1.0)
    bw_ceiling_tops = (bw_eff * 2.0 * m_tokens) / max(1e-6, bw_bytes_per_wt) / 1000.0

    valu_cyc_per_wt = m5u_valu_cycles_per_wt(fmt) if hw["has_nax"] else rdna_valu_cycles_per_wt(fmt)
    mac_ceiling_tops = hw["sustained_i8_tops"] * hw["prefill_mac_eff"] * (1.0 - mac_tax)

    # Shared-pipe model: on RDNA1/2 (sdot4), decode VALU competes directly with MAC ops.
    # Tile size BM amortizes decode over BM rows per tile; RDNA3 WMMA / M5U NAX overlap partly.
    tile_bm = min(float(m_tokens), 32.0 if m_tokens >= 32 else float(m_tokens))
    mac_cyc_per_wt_per_tok = 0.25 if (not hw["has_wmma_i8"] and not hw["has_nax"]) else 0.12
    overlap_discount = 1.0 if (not hw["has_wmma_i8"] and not hw["has_nax"]) else 0.65

    if two_pass:
        # Decode runs once across all M tokens instead of once per BM tile.
        dequant_frac = (valu_cyc_per_wt * overlap_discount) / max(1e-6, (m_tokens * mac_cyc_per_wt_per_tok) + (valu_cyc_per_wt * overlap_discount))
        eff_compute_tops = mac_ceiling_tops * (1.0 - dequant_frac)
        return min(bw_ceiling_tops, eff_compute_tops)

    dequant_cyc = valu_cyc_per_wt * fmt["singlepass_extra_alu_factor"] * overlap_discount
    mac_cyc = tile_bm * mac_cyc_per_wt_per_tok
    dequant_share = dequant_cyc / max(1e-6, mac_cyc + dequant_cyc)
    eff_compute_tops = mac_ceiling_tops * (1.0 - dequant_share)
    return min(bw_ceiling_tops, eff_compute_tops)


def decode_bw_eff_pct(hw: dict, fmt: dict) -> float:
    """Analytical M=1 decode effective weight-byte bandwidth utilization (%)."""
    bpw = total_bpw(fmt)
    bytes_per_wt = bpw / 8.0
    valu_cyc_per_wt = m5u_valu_cycles_per_wt(fmt) if hw["has_nax"] else rdna_valu_cycles_per_wt(fmt)
    # Byte rate needed to saturate memory vs ALU decode rate.
    max_wt_rate_from_bw = (hw["sustained_bw_gbs"] * 1e9) / bytes_per_wt
    max_wt_rate_from_alu = (hw["cus"] * hw["clock_ghz"] * 1e9 * 64.0) / max(0.5, valu_cyc_per_wt)
    alu_ratio = min(1.0, max_wt_rate_from_alu / max_wt_rate_from_bw)
    # Model extra kernel launch / indirection / scale overhead at M=1.
    eff = hw["decode_launch_overhead_factor"] * alu_ratio * (1.0 - fmt["m1_extra_overhead_frac"])
    return min(98.0, max(10.0, eff * 100.0))


def make_headline(data: dict) -> None:
    fmts = data["formats"]
    hws = {h["id"]: h for h in data["hardware"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.2]})

    # Panel 1: Stacked VALU cycles per 4 weights on Wave32 RDNA1/2/3
    x = np.arange(len(fmts))
    bottom = np.zeros(len(fmts))
    for key, label, color in VALU_COMPONENTS:
        vals = np.array([f["rdna_valu_per4"][key] for f in fmts])
        if np.any(vals > 0):
            ax1.bar(x, vals, width=0.62, bottom=bottom, color=color, edgecolor="white", linewidth=0.6, label=label)
            bottom += vals
    for i, tot in enumerate(bottom):
        ax1.text(x[i], tot + 0.35, f"{tot:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f["short_label"] for f in fmts], fontsize=8.3, rotation=22, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 21.0)
    ax1.set_ylabel("VALU cycles per 4 weights (lower is better)")
    ax1.set_title("RDNA Wave32 decode ALU cost per 4 weights")
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2)

    # Panel 2: Analytical Roofline across M=1..2048 on RDNA2 V620 (175W)
    ms = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
    hw_r2 = hws["rdna2_v620"]
    sel = [
        ("hi2_v6_cid9", "HI2 v6.0 cid=9 (1-pass)", "-", "o"),
        ("hi2_v7_default", "HI2 v7.0 K_out=4 (1-pass)", "-", "s"),
        ("fitq2_fq4", "FITQ 2.0 fq4 (1-pass)", "--", "^"),
        ("iq4_nl", "IQ4_NL (1-pass)", ":", "D"),
    ]
    fmt_map = {f["id"]: f for f in fmts}
    for fid, lbl, ls, mk in sel:
        f = fmt_map[fid]
        ys = [effective_tops_for_m(hw_r2, f, int(m), two_pass=False) for m in ms]
        ax2.plot(ms, ys, label=lbl, color=f["color"], ls=ls, lw=1.9, marker=mk, markersize=4.2)

    # Overlay two-pass decode_to_i8 for HI2 v7.0 & FITQ 2.0 fq4 at M >= 64
    ms_tp = np.array([64, 128, 256, 512, 1024, 2048])
    for fid, lbl in [("hi2_v7_default", "HI2 v7.0 (2-pass i8)"), ("fitq2_fq4", "FITQ 2.0 fq4 (2-pass i8)")]:
        f = fmt_map[fid]
        ys_tp = [effective_tops_for_m(hw_r2, f, int(m), two_pass=True) for m in ms_tp]
        ax2.plot(ms_tp, ys_tp, label=lbl, color=f["color"], ls="-.", lw=1.4, alpha=0.8)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 4, 16, 64, 256, 1024, 2048])
    ax2.set_xticklabels(["1", "4", "16", "64", "256", "1024", "2048"])
    ax2.set_ylim(0, 27.5)
    ax2.axhline(hw_r2["sustained_i8_tops"] * hw_r2["prefill_mac_eff"], color="#0F172A", ls="--", lw=1.0, alpha=0.6)
    ax2.text(1.15, hw_r2["sustained_i8_tops"] * hw_r2["prefill_mac_eff"] + 0.5, "RDNA2 V620 sdot4 eff. ceiling (24.3 TOP/s)", fontsize=7.6, color="#334155")
    ax2.set_xlabel("Tokens M per matmul (log2 scale)")
    ax2.set_ylabel("Effective throughput (TOP/s, higher is better)")
    ax2.set_title("RDNA2 V620 (175W) roofline: 1-pass vs 2-pass")
    ax2.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=2)

    fig.suptitle("Quantization compute cost: Wave32 decode ALU vs RDNA2 roofline")
    save(fig, "headline.png")


def make_hardware_comparison(data: dict) -> None:
    hws = data["hardware"]
    fmts = [f for f in data["formats"] if f["id"] in ("hi2_v6_cid9", "hi2_v7_default", "fitq2_fq4", "iq4_nl")]
    x = np.arange(len(hws))
    n = len(fmts)
    w = 0.78 / n

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), layout="constrained")

    # Left: M=1 decode effective bandwidth utilization (%)
    for i, f in enumerate(fmts):
        vals = [decode_bw_eff_pct(hw, f) for hw in hws]
        pos = x + (i - (n - 1) / 2.0) * w
        bars = ax1.bar(pos, vals, width=w * 0.92, color=f["color"], edgecolor="white", linewidth=0.6, label=f["label"])
        for j, b in enumerate(bars):
            ax1.text(b.get_x() + b.get_width() / 2, vals[j] + 1.1, f"{vals[j]:.0f}%", ha="center", va="bottom", fontsize=7.6, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([h["label"] for h in hws], fontsize=9.0, rotation=16, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Effective weight BW utilization (%, higher is better)")
    ax1.set_title("M=1 decode bandwidth efficiency (est.)")

    # Right: M=2048 prefill effective TOP/s (single-pass bar + two-pass marker)
    for i, f in enumerate(fmts):
        sp = [effective_tops_for_m(hw, f, 2048, two_pass=False) for hw in hws]
        tp = [effective_tops_for_m(hw, f, 2048, two_pass=True) for hw in hws]
        pos = x + (i - (n - 1) / 2.0) * w
        bars = ax2.bar(pos, sp, width=w * 0.92, color=f["color"], edgecolor="white", linewidth=0.6, alpha=0.88)
        ax2.scatter(pos, tp, color="#0F172A", marker="_", s=110, linewidths=2.2, zorder=5)
        for j, b in enumerate(bars):
            ax2.text(b.get_x() + b.get_width() / 2, max(sp[j], tp[j]) + 2.5, f"{sp[j]:.0f}→{tp[j]:.0f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax2.set_xticks(x)
    ax2.set_xticklabels([h["label"] for h in hws], fontsize=9.0, rotation=16, ha="right", rotation_mode="anchor")
    ax2.set_ylim(0, 138)
    ax2.set_ylabel("Effective prefill throughput (TOP/s, higher is better)")
    ax2.set_title("M=2048 prefill: 1-pass bar vs 2-pass tick")

    handles = [plt.Rectangle((0, 0), 1, 1, color=f["color"]) for f in fmts] + [
        plt.Line2D([0], [0], color="#0F172A", marker="_", ls="None", markersize=10, markeredgewidth=2.2)
    ]
    labels = [f["label"] for f in fmts] + ["Two-pass decode_to_i8"]
    fig.legend(handles=handles, labels=labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Cross-architecture analytical comparison: RDNA1, RDNA2, RDNA3, and M5 Ultra")
    save(fig, "hardware_comparison.png")


def make_format_overhead_anatomy(data: dict) -> None:
    fmts = data["formats"]
    x = np.arange(len(fmts))
    k_ref = data["meta"]["k_reference"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), layout="constrained")

    # Left: Bit budget stack (code + scale + outlier + meta)
    code = np.array([f["code_bpw"] for f in fmts])
    scale = np.array([f["scale_bpw"] for f in fmts])
    outlier = np.array([f["outlier_bpw"] for f in fmts])
    meta = np.array([f["meta_bpw"] for f in fmts])
    tot = code + scale + outlier + meta

    ax1.bar(x, code, width=0.62, color="#2F6DB5", edgecolor="white", linewidth=0.6, label="Weight codes")
    ax1.bar(x, scale, width=0.62, bottom=code, color="#E07B00", edgecolor="white", linewidth=0.6, label="Scales (row/blk)")
    ax1.bar(x, outlier, width=0.62, bottom=code + scale, color="#7C3AED", edgecolor="white", linewidth=0.6, label="Outliers (K_out)")
    ax1.bar(x, meta, width=0.62, bottom=code + scale + outlier, color="#94A3B8", edgecolor="white", linewidth=0.6, label="Tile/table meta")

    for i, t in enumerate(tot):
        ax1.text(x[i], t + 0.12, f"{t:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f["short_label"] for f in fmts], fontsize=8.2, rotation=22, ha="right", rotation_mode="anchor")
    ax1.set_ylim(0, 7.0)
    ax1.set_ylabel("Effective bits per weight (bpw, lower is better)")
    ax1.set_title("Per-weight bit budget breakdown")
    ax1.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    # Right: Inner-K FP32 rescales per K=4096 row (log/capped bar)
    rescales = []
    for f in fmts:
        if f["blk_k"] > 0:
            rescales.append(k_ref / f["blk_k"])
        elif f["a8_block"] > 0:
            rescales.append(k_ref / f["a8_block"])
        else:
            rescales.append(1)
    colors = [f["color"] for f in fmts]
    bars = ax2.bar(x, rescales, width=0.62, color=colors, edgecolor="white", linewidth=0.6)
    for i, r in enumerate(rescales):
        note = "pure int32" if r == 1 else f"{int(r)}x"
        ax2.text(x[i], r * 1.12, note, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f["short_label"] for f in fmts], fontsize=8.2, rotation=22, ha="right", rotation_mode="anchor")
    ax2.set_ylim(0.7, 260)
    ax2.set_ylabel("FP32 rescales per K=4096 row (log, lower is better)")
    ax2.set_title("Inner-K FP32 rescale frequency (K=4096)")

    fig.suptitle("Format overhead anatomy: storage bits vs inner-loop rescale tax")
    save(fig, "format_overhead_anatomy.png")


def _plot_waterfall(ax, wf: dict) -> None:
    steps = wf["steps"]
    running = wf["baseline_ms"]
    bottoms = []
    heights = []
    colors = []
    labels = []
    for s in steps:
        labels.append(s["name"])
        if s["kind"] == "total":
            bottoms.append(0.0)
            heights.append(running)
            colors.append("#475569")
        elif s["kind"] == "end":
            bottoms.append(0.0)
            heights.append(running)
            colors.append("#2E9E5B")
        elif s["kind"] == "guard":
            bottoms.append(running)
            heights.append(0.0)
            colors.append("#94A3B8")
        else:
            delta = s["delta_ms"]
            new_val = running + delta
            bottoms.append(min(running, new_val))
            heights.append(abs(delta))
            colors.append("#0D9488" if delta < 0 else "#DC2626")
            running = new_val

    x = np.arange(len(steps))
    bars = ax.bar(x, heights, bottom=bottoms, width=0.62, color=colors, edgecolor="white", linewidth=0.7)
    for i, s in enumerate(steps):
        if s["kind"] in ("total", "end"):
            val = heights[i]
            ax.text(x[i], val + 2.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
        elif s["kind"] == "guard":
            ax.text(x[i], bottoms[i] + 2.5, "0.0\n(guard)", ha="center", va="bottom", fontsize=7.6, color="#475569")
        else:
            top = bottoms[i] + heights[i]
            ax.text(x[i], top + 1.8, f"{s['delta_ms']:+.1f}", ha="center", va="bottom", fontsize=7.9, color="#0F766E", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.9, rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, wf["baseline_ms"] + 16)
    ax.set_ylabel("Relative time per layer (index, baseline = 100)")
    ax.set_title(wf["label"].split("(")[0].strip() + " prefill waterfall (est.)")


def make_optimization_roadmap(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.1), layout="constrained")
    _plot_waterfall(ax1, data["optimization_waterfalls"]["hi2_v7_rdna2_prefill_ms"])
    _plot_waterfall(ax2, data["optimization_waterfalls"]["fitq2_rdna2_prefill_ms"])
    fig.suptitle("Analytical optimization waterfalls (RDNA2 V620 175W, M=2048, baseline = 100)")
    save(fig, "optimization_roadmap.png")


def build_summary(data: dict) -> dict:
    fmts_out = {}
    hws = {h["id"]: h for h in data["hardware"]}
    for f in data["formats"]:
        r_cyc4 = sum(f["rdna_valu_per4"].values())
        fmts_out[f["id"]] = {
            "label": f["label"],
            "total_bpw": total_bpw(f),
            "rdna_valu_cycles_per_4wt": r_cyc4,
            "rdna_valu_cycles_per_wt": r_cyc4 / 4.0,
            "m5u_valu_cycles_per_4wt": f["m5u_valu_per4"],
            "rescales_per_k4096": (data["meta"]["k_reference"] / f["blk_k"]) if f["blk_k"] > 0 else ((data["meta"]["k_reference"] / f["a8_block"]) if f["a8_block"] > 0 else 1),
            "rdna2_m2048_1pass_tops": effective_tops_for_m(hws["rdna2_v620"], f, 2048, False),
            "rdna2_m2048_2pass_tops": effective_tops_for_m(hws["rdna2_v620"], f, 2048, True),
            "rdna3_m2048_1pass_tops": effective_tops_for_m(hws["rdna3_7900xtx"], f, 2048, False),
            "rdna3_m2048_2pass_tops": effective_tops_for_m(hws["rdna3_7900xtx"], f, 2048, True),
            "m5u_m2048_1pass_tops": effective_tops_for_m(hws["apple_m5u"], f, 2048, False),
            "m5u_m2048_2pass_tops": effective_tops_for_m(hws["apple_m5u"], f, 2048, True),
        }
    return round_tree({
        "meta": data["meta"],
        "formats": fmts_out,
        "measured_anchors": data["measured_anchors"],
    }, 4)


def main() -> None:
    data = json.loads((RESULTS / "compute_model_inputs.json").read_text())
    make_headline(data)
    make_hardware_comparison(data)
    make_format_overhead_anatomy(data)
    make_optimization_roadmap(data)
    summary = build_summary(data)
    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote 4 charts and results/summary_tables.json")


if __name__ == "__main__":
    main()
