#!/usr/bin/env python3
"""Charts for Qwen3.8-Flash-Next UD-Q4_K_XL on 1x Radeon Pro W7800 (Strata RDNA3).

Every magnitude axis is pinned to zero: no truncated baselines anywhere.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.ticker import FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CH = ROOT / "charts"
CH.mkdir(exist_ok=True)

ARMS = ["base", "tuned", "spec0", "spec2", "spec4", "dflash2"]
LABEL = {"base": "base (MTP 4)", "tuned": "tuned (MTP 4)", "spec0": "no draft",
         "spec2": "MTP 2", "spec4": "MTP 4", "dflash2": "DFlash2"}
COLOR = {"base": "#94A3B8", "tuned": "#2563EB", "spec0": "#94A3B8",
         "spec2": "#0EA5E9", "spec4": "#1D4ED8", "dflash2": "#7C3AED"}
C_PRIMARY = ["base", "tuned", "spec0", "spec2", "spec4", "dflash2"]

INK = "#0F172A"
MUTED = "#64748B"
GRID = "#E7ECF3"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5, "axes.titlesize": 12.0, "axes.titleweight": "semibold",
    "axes.titlepad": 10, "axes.labelsize": 10.5, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0, "axes.labelpad": 6,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.fontsize": 9.0, "legend.frameon": True, "legend.framealpha": 0.95,
    "legend.edgecolor": GRID, "legend.fancybox": True, "legend.borderpad": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "figure.titlesize": 13.5, "savefig.dpi": 200,
})


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def http_arm(arm):
    return load(f"{arm}-http.json")


def spec_arm(arm):
    return load(f"{arm}-spec.json")


def save(fig, name):
    fig.savefig(CH / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", CH / name)


def perf_key(d, c, temp=0.0, workload="chat"):
    return (d.get("perf", {}) or {}).get(f"{workload}_T{temp}_c{c}")


def thousands(x, _pos=None):
    return f"{x:,.0f}"


def zero(ax, axis="y"):
    """Pin the magnitude axis to zero and keep a little headroom."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(0, hi * 1.12 if hi else 1)
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)


def label_bars(ax, bars, vals, fs=8.0, fmt="{:,.0f}"):
    for b, v in zip(bars, vals):
        if v:
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, v),
                        ha="center", va="bottom", fontsize=fs, color=INK,
                        xytext=(0, 2), textcoords="offset points")


def headline():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        print("headline: no http results")
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 4.8), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.05, 1.0]})
    concs = [1, 2, 4]
    w = 0.78 / max(1, len(arms))
    for i, arm in enumerate(arms):
        d = http_arm(arm)
        vals = []
        for c in concs:
            k = perf_key(d, c) or perf_key(d, c, workload="code")
            vals.append((k or {}).get("agg_decode_tps_med") or 0)
        xs = [c + (i - (len(arms) - 1) / 2) * w for c in concs]
        bars = a1.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm],
                      edgecolor="white", linewidth=0.8)
        label_bars(a1, bars, vals)
    a1.set_xticks(concs)
    a1.set_xticklabels([f"c={c}" for c in concs])
    a1.set_xlabel("concurrent streams")
    a1.set_ylabel("aggregate decode (tok/s)")
    a1.set_title("Decode throughput, 256-token replies")
    if len(arms) > 1:
        a1.legend(frameon=False, ncol=2, loc="upper right")
    zero(a1)

    d = http_arm(arms[0])
    cold = d.get("cold_prefill", {}) or {}
    sizes = sorted(int(k) for k in cold if str(k).isdigit())
    sizes = [s for s in sizes if s <= 40000][:5]
    if sizes:
        for i, arm in enumerate(arms):
            dd = http_arm(arm).get("cold_prefill", {}) or {}
            vals = [(dd.get(str(s)) or {}).get("prefill_tps_med", 0) for s in sizes]
            if not any(vals):
                continue
            a2.plot(sizes, vals, "-o", color=COLOR[arm], label=LABEL[arm],
                    markersize=5.5, linewidth=2.2, markeredgecolor="white", markeredgewidth=1.0)
            for s, v in zip(sizes, vals):
                if v:
                    a2.annotate(f"{v:,.0f}", (s, v), ha="center", va="bottom",
                                fontsize=7.5, color=INK, xytext=(0, 5), textcoords="offset points")
        a2.set_xscale("log")
        a2.xaxis.set_minor_locator(NullLocator())
        a2.set_xlim(sizes[0] * 0.78, sizes[-1] * 1.3)
        a2.set_xlabel("prompt tokens (log)")
        a2.set_ylabel("cold prefill (tok/s)")
        a2.set_title("Cold prefill, single request")
        a2.set_xticks(sizes)
        a2.set_xticklabels([f"{s // 1024}K" if s >= 1024 else str(s) for s in sizes])
        zero(a2)
    fig.suptitle("Qwen3.8-Flash-Next UD-Q4_K_XL on 1x Radeon PRO W7800 48 GB (Strata, gfx1100)",
                 fontweight="semibold", color=INK, x=0.012, ha="left")
    save(fig, "headline_w7800.png")


def decode_chart():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    concs = [1, 2, 4, 8]
    used = set()
    for arm in arms:
        d = http_arm(arm)
        xs, ys = [], []
        for c in concs:
            k = perf_key(d, c)
            if k:
                xs.append(c)
                ys.append(k.get("agg_decode_tps_med") or 0)
                used.add(c)
        if xs:
            ax.plot(xs, ys, "-o", color=COLOR[arm], label=LABEL[arm], markersize=6.5,
                    linewidth=2.4, markeredgecolor="white", markeredgewidth=1.1)
            ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), fontsize=8.5, color=COLOR[arm],
                        xytext=(7, 0), textcoords="offset points", va="center")
    grow = load("grow4-http.json")
    if grow:
        xs, ys = [], []
        for c in concs:
            k = perf_key(grow, c) or perf_key(grow, c, workload="code")
            if k:
                xs.append(c)
                ys.append(k.get("agg_decode_tps_med") or 0)
                used.add(c)
        if xs:
            ax.plot(xs, ys, "-o", color="#DC2626", label="4 slots (--kv-grow)", markersize=6.5,
                    linewidth=2.4, markeredgecolor="white", markeredgewidth=1.1)
            ax.annotate(f"{ys[-1]:,.2f}", (xs[-1], ys[-1]), fontsize=8.5, color="#B91C1C",
                        xytext=(7, 0), textcoords="offset points", va="center")
            ax.annotate("23 s TTFT at c=4", xy=(xs[-1] * 0.93, ys[-1] + 1), xytext=(xs[1] * 1.06, 26),
                        fontsize=8.5, color="#B91C1C", ha="left",
                        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "linewidth": 1.1,
                                    "connectionstyle": "arc3,rad=-0.18"})
    ticks = [c for c in concs if c in used]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"c={c}" for c in ticks])
    ax.set_xlim(ticks[0] * 0.75, ticks[-1] * 1.35)
    ax.set_xlabel("concurrent streams")
    ax.set_ylabel("aggregate decode (tok/s)")
    ax.set_title("Decode throughput versus concurrency")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    zero(ax)
    save(fig, "decode_vs_concurrency.png")


def prefill_chart():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        return
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    sizes_all = set()
    for arm in arms:
        sizes_all |= {int(k) for k in (http_arm(arm).get("cold_prefill", {}) or {}) if str(k).isdigit()}
    sizes = sorted(s for s in sizes_all if s <= 262144)
    if not sizes:
        return
    w = 0.78 / len(arms)
    for i, arm in enumerate(arms):
        d = http_arm(arm).get("cold_prefill", {}) or {}
        vals = [(d.get(str(s)) or {}).get("prefill_tps_med", 0) for s in sizes]
        xs = [x + (i - (len(arms) - 1) / 2) * w for x in range(len(sizes))]
        bars = ax.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm],
                      edgecolor="white", linewidth=0.8)
        label_bars(ax, bars, vals, fs=7.5)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{s // 1024}K" for s in sizes])
    ax.set_xlabel("prompt tokens")
    ax.set_ylabel("prefill (tok/s)")
    ax.set_title("Cold prefill scaling, single request")
    if len(arms) > 1:
        ax.legend(handles=[patches.Patch(facecolor=COLOR[a], edgecolor="white", label=LABEL[a]) for a in arms],
                  frameon=False, ncol=3, loc="lower right")
    zero(ax)
    save(fig, "cold_prefill_scaling.png")


def batching_chart():
    """One slot versus four slots: the c=1/2/4 aggregate throughput that decided it."""
    single = http_arm("tuned")
    grow = load("grow4-http.json")
    if not single or not grow:
        print("batching: results missing")
        return
    concs = [1, 2, 4]
    series = [("1 slot (shipped)", single, "#2563EB"),
              ("4 slots, --kv-grow", grow, "#DC2626")]
    fig, ax = plt.subplots(figsize=(8.6, 4.5), layout="constrained")
    w = 0.34
    for i, (name, d, col) in enumerate(series):
        vals = []
        for c in concs:
            k = perf_key(d, c) or perf_key(d, c, workload="code")
            vals.append((k or {}).get("agg_decode_tps_med") or 0)
        xs = [c + (i - 0.5) * w for c in concs]
        bars = ax.bar(xs, vals, width=w, color=col, label=name, edgecolor="white", linewidth=0.8)
        label_bars(ax, bars, vals, fs=8.5, fmt="{:,.1f}")
    ax.set_xticks(concs)
    ax.set_xticklabels([f"c={c}" for c in concs])
    ax.set_xlabel("concurrent streams")
    ax.set_ylabel("aggregate decode (tok/s)")
    ax.set_title("Four decode slots do not fit this card (T0.0, chat/code mix)")
    ax.set_xlim(0.55, 5.25)
    ax.annotate("0.43 tok/s\n23 s TTFT", xy=(4.62, 6.5), fontsize=8.5, color="#B91C1C",
                ha="left", va="bottom", linespacing=1.5)
    ax.legend(frameon=False, loc="upper right")
    zero(ax)
    save(fig, "batching_slots.png")


def spec_chart():
    rows = []
    for arm in ["spec0", "spec2", "spec4", "dflash2"]:
        s = spec_arm(arm)
        if s:
            rows.append((arm, s.get("decode_tok_s_median") or 0, s.get("by_suite") or {}))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.2, 4.6), layout="constrained")
    suites = sorted({k for _, _, by in rows for k in by})
    w = 0.78 / len(rows)
    for i, (arm, _, by) in enumerate(rows):
        vals = [by.get(s, 0) for s in suites]
        xs = [x + (i - (len(rows) - 1) / 2) * w for x in range(len(suites))]
        bars = ax.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm],
                      edgecolor="white", linewidth=0.8)
        label_bars(ax, bars, vals, fs=7.5)
    ax.set_xticks(range(len(suites)))
    ax.set_xticklabels(suites)
    ax.set_xlabel("SpecBench suite")
    ax.set_ylabel("decode (tok/s)")
    ax.set_title("Speculative decoding: drafter depth on the frozen SpecBench suite")
    ax.legend(frameon=False, ncol=4)
    zero(ax)
    save(fig, "spec_ablation.png")


def agentic_chart():
    """Agentic multi-turn sessions: decode rate and TTFT per turn at c=1/2/4."""
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        return
    ag = (http_arm(arms[0]) or {}).get("agentic") or {}
    if not ag:
        return
    concs = sorted((int(k[1:]), v) for k, v in ag.items() if k.startswith("c") and k[1:].isdigit())
    shades = ["#0EA5E9", "#2563EB", "#7C3AED", "#DB2777"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), layout="constrained")
    for (c, data), col in zip(concs, shades):
        turns = [t for t in (data.get("turns") or []) if t.get("ok")]
        xs = [t["turn"] for t in turns]
        dec = [t.get("agg_decode_tps") or 0 for t in turns]
        ttft = [(t.get("ttft_ms_med") or 0) / 1000.0 for t in turns]
        axes[0].plot(xs, dec, "-o", color=col, markersize=5.5, linewidth=2.2,
                     markeredgecolor="white", markeredgewidth=1.0,
                     label=f"c={c} ({data.get('total_wall_s'):.0f} s wall)")
        axes[1].plot(xs, ttft, "-o", color=col, markersize=5.5, linewidth=2.2,
                     markeredgecolor="white", markeredgewidth=1.0, label=f"c={c}")
    axes[0].set_xlabel("conversation turn")
    axes[0].set_ylabel("aggregate decode (tok/s)")
    axes[0].set_title("Decode rate through an agentic conversation")
    axes[0].legend(frameon=False, title="concurrency (wall)", title_fontsize=8.5, loc="upper right")
    axes[1].set_xlabel("conversation turn")
    axes[1].set_ylabel("TTFT (s)")
    axes[1].set_title("Time to first token per turn (prefix cache on)")
    axes[1].legend(frameon=False, title="concurrency", title_fontsize=8.5, loc="upper left")
    for ax in axes:
        ax.set_xticks(sorted({t["turn"] for t in turns}))
        zero(ax)
    fig.suptitle("Agentic multi-turn sessions: growing context, cached prefix",
                 x=0.012, ha="left", fontweight="semibold", color=INK)
    save(fig, "agentic_sessions.png")


def setup_diagram() -> None:
    """Where the weights live: one 48 GB card, 504 GB host RAM, the pack on NVMe."""
    d = ARMS_LATEST_HTTP()
    nctx = ((d or {}).get("server_info") or {}).get("n_ctx") or 262144
    fig, ax = plt.subplots(figsize=(12.6, 4.7), layout="constrained")
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)

    def box(x, y, w, h, title, lines, accent):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
                                            linewidth=1.4, edgecolor=accent, facecolor="#FFFFFF"))
        ax.add_patch(patches.FancyBboxPatch((x, y + h - 0.9), w, 0.9, boxstyle="round,pad=0.6,rounding_size=1.4",
                                            linewidth=0, facecolor=accent))
        ax.text(x + w / 2, y + h - 3.6, title, ha="center", va="center", fontsize=11.5,
                fontweight="semibold", color=INK)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 8.0 - i * 4.1, ln, ha="center", va="center",
                    fontsize=9.2, color=MUTED)

    box(3, 3, 42, 40, "Radeon PRO W7800 48 GB (gfx1100)",
        ["Strata engine, single GPU, MTP-4",
         f"KV cache int8, {nctx:,} token window",
         "expert cache: hot experts in VRAM",
         "dense + native weights: 1.5 GiB",
         "prefill: fused KQ GEMM, auto chunk"], "#2563EB")
    box(52, 25, 45, 18, "Host RAM (504 GB)",
        ["pinned expert arena, 71.7 GiB", "PLE n-gram table, mlocked"], "#0EA5E9")
    box(52, 3, 45, 18, "NVMe expert pack",
        ["experts.bin, O_DIRECT arena", "dense + native tensors: 1.5 GiB"], "#7C3AED")
    ax.annotate("", xy=(45.8, 30.5), xytext=(51.4, 33.5),
                arrowprops={"arrowstyle": "<->", "linewidth": 1.6, "color": "#2563EB"})
    ax.annotate("", xy=(45.8, 12.5), xytext=(51.4, 12.5),
                arrowprops={"arrowstyle": "<->", "linewidth": 1.6, "color": "#7C3AED"})
    ax.text(48.6, 36.8, "PCIe 4.0 x16", ha="center", fontsize=8.5, color=MUTED)
    ax.text(48.6, 9.0, "boot + pack build", ha="center", fontsize=8.5, color=MUTED)
    ax.set_title("Where the weights live on one W7800", loc="left", color=INK)
    save(fig, "setup_diagram.png")


def ARMS_LATEST_HTTP():
    for a in ARMS[::-1]:
        d = http_arm(a)
        if d:
            return d
    return None


def summary_tables():
    out = {}
    for arm in C_PRIMARY:
        h = http_arm(arm)
        if not h:
            continue
        cells = {}
        for c in (1, 2, 4, 8):
            k = perf_key(h, c)
            if k:
                cells[f"c{c}"] = {"agg_decode_tps": k.get("agg_decode_tps_med"),
                                  "ttft_ms": k.get("ttft_ms_med"),
                                  "itl_p95_ms": k.get("itl_p95_ms_med")}
        cold = {s: v.get("prefill_tps_med") for s, v in (h.get("cold_prefill", {}) or {}).items()}
        tasks = h.get("tasks") or {}
        out[arm] = {"decode": cells, "cold_prefill_tps": cold,
                    "tasks": {"passed": tasks.get("passed"), "total": tasks.get("total")}}
        sp = spec_arm(arm)
        if sp:
            out[arm]["spec"] = {"median_decode_tps": sp.get("decode_tok_s_median"),
                                "by_suite": sp.get("by_suite")}
    grow = load("grow4-http.json")
    if grow:
        out["grow4"] = {f"c{c}": {"agg_decode_tps": (perf_key(grow, c) or {}).get("agg_decode_tps_med"),
                                  "ttft_ms": (perf_key(grow, c) or {}).get("ttft_ms_med")}
                        for c in (1, 2, 4) if perf_key(grow, c)}
    (RES / "summary_tables.json").write_text(json.dumps(out, indent=2))
    print("wrote", RES / "summary_tables.json")


if __name__ == "__main__":
    headline()
    decode_chart()
    prefill_chart()
    batching_chart()
    spec_chart()
    agentic_chart()
    setup_diagram()
    summary_tables()
