#!/usr/bin/env python3
"""Charts for Qwen3.8-Flash-Next UD-Q4_K_XL on 1x Radeon Pro W7800 (Strata RDNA3)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CH = ROOT / "charts"
CH.mkdir(exist_ok=True)

ARMS = ["base", "tuned", "spec0", "spec2", "spec4", "dflash2"]
LABEL = {"base": "base (MTP 4)", "tuned": "tuned (MTP 4)", "spec0": "no draft",
         "spec2": "MTP 2", "spec4": "MTP 4", "dflash2": "DFlash2"}
COLOR = {"base": "#64748B", "tuned": "#2563EB", "spec0": "#94A3B8",
         "spec2": "#0EA5E9", "spec4": "#1D4ED8", "dflash2": "#7C3AED"}
C_PRIMARY = ["base", "tuned", "spec0", "spec2", "spec4", "dflash2"]

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "figure.titlesize": 14.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.8,
})

def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None

def http_arm(arm):
    return load(f"{arm}-http.json")

def spec_arm(arm):
    return load(f"{arm}-spec.json")

def save(fig, name):
    fig.savefig(CH / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", CH / name)

def perf_key(d, c, temp=0.0, workload="chat"):
    return d.get("perf", {}).get(f"{workload}_T{temp}_c{c}")

def headline():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        print("headline: no http results"); return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.6), layout="constrained")
    concs = [1, 2, 4]
    w = 0.8 / max(1, len(arms))
    for i, arm in enumerate(arms):
        d = http_arm(arm)
        vals = []
        for c in concs:
            k = perf_key(d, c) or perf_key(d, c, workload="code")
            vals.append((k or {}).get("agg_decode_tps_med") or (k or {}).get("stream_decode_tps_med") or 0)
        xs = [c + (i - (len(arms) - 1) / 2) * w for c in concs]
        bars = a1.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm])
        for b, v in zip(bars, vals):
            if v:
                a1.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7.5)
    a1.set_xticks(concs); a1.set_xticklabels([f"c={c}" for c in concs])
    a1.set_ylabel("aggregate decode (tok/s)"); a1.set_title("Decode throughput, 256-token replies")
    a1.legend(frameon=False, ncol=2)

    base_arm = arms[0]
    d = http_arm(base_arm)
    cold = d.get("cold_prefill", {})
    sizes = sorted(int(k) for k in cold if str(k).isdigit())
    sizes = [s for s in sizes if s <= 40000][:5]
    for i, arm in enumerate(arms):
        dd = http_arm(arm).get("cold_prefill", {})
        vals = [(dd.get(str(s)) or {}).get("prefill_tps_med", 0) for s in sizes]
        xs = [s + (i - (len(arms) - 1) / 2) * (sizes[1] * w if len(sizes) > 1 else w) for s in sizes]
        if not any(vals):
            continue
        a2.plot(xs, vals, "-o", color=COLOR[arm], label=LABEL[arm], markersize=4)
    a2.set_xscale("log"); a2.set_xlabel("prompt tokens (log)"); a2.set_ylabel("cold prefill (tok/s)")
    a2.set_title("Cold prefill, single request")
    a2.set_xticks(sizes); a2.set_xticklabels([f"{s//1024}K" if s >= 1024 else str(s) for s in sizes])
    fig.suptitle("Qwen3.8-Flash-Next UD-Q4_K_XL on 1x Radeon PRO W7800 48 GB (Strata, gfx1100)",
                 fontweight="bold")
    save(fig, "headline.png")

def decode_chart():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms: return
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    concs = [1, 2, 4, 8]
    for arm in arms:
        d = http_arm(arm)
        xs, ys = [], []
        for c in concs:
            k = perf_key(d, c)
            if k:
                xs.append(c); ys.append(k.get("agg_decode_tps_med") or 0)
        if xs:
            ax.plot(xs, ys, "-o", color=COLOR[arm], label=LABEL[arm], markersize=5)
    ax.set_xscale("log", base=2); ax.set_xticks(concs); ax.set_xticklabels([f"c={c}" for c in concs])
    ax.set_xlabel("concurrent streams"); ax.set_ylabel("aggregate decode (tok/s)")
    ax.set_title("Decode throughput versus concurrency"); ax.legend(frameon=False, ncol=3)
    save(fig, "decode_throughput_concurrency.png")

def prefill_chart():
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms: return
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    sizes_all = set()
    for arm in arms:
        sizes_all |= {int(k) for k in http_arm(arm).get("cold_prefill", {}) if str(k).isdigit()}
    sizes = sorted(s for s in sizes_all if s <= 262144)
    if not sizes: return
    w = 0.8 / len(arms)
    for i, arm in enumerate(arms):
        d = http_arm(arm).get("cold_prefill", {})
        vals = [(d.get(str(s)) or {}).get("prefill_tps_med", 0) for s in sizes]
        xs = list(range(len(sizes)))
        xs = [x + (i - (len(arms) - 1) / 2) * w for x in xs]
        bars = ax.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm])
        for b, v in zip(bars, vals):
            if v:
                ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                            fontsize=7.5, rotation=90)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{s//1024}K" for s in sizes])
    ax.set_xlabel("prompt tokens"); ax.set_ylabel("prefill (tok/s)")
    ax.set_title("Cold prefill scaling, single request"); ax.legend(frameon=False, ncol=3)
    save(fig, "cold_prefill_scaling.png")

def spec_chart():
    rows = []
    for arm in ["spec0", "spec2", "spec4", "dflash2"]:
        s = spec_arm(arm)
        if s:
            rows.append((arm, s.get("decode_tok_s_median") or 0, s.get("by_suite") or {}))
    if not rows: return
    fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
    suites = sorted({k for _, _, by in rows for k in by})
    w = 0.8 / len(rows)
    for i, (arm, _, by) in enumerate(rows):
        vals = [by.get(s, 0) for s in suites]
        xs = [x + (i - (len(rows) - 1) / 2) * w for x in range(len(suites))]
        bars = ax.bar(xs, vals, width=w, color=COLOR[arm], label=LABEL[arm])
        for b, v in zip(bars, vals):
            if v:
                ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(suites))); ax.set_xticklabels(suites)
    ax.set_xlabel("SpecBench suite"); ax.set_ylabel("decode (tok/s)")
    ax.set_title("Speculative decoding: drafter depth on the frozen SpecBench suite")
    ax.legend(frameon=False, ncol=4)
    save(fig, "spec_ablation.png")

def agentic_chart():
    """Agentic multi-turn sessions: decode rate and TTFT per turn at c=1/2/4."""
    arms = [a for a in C_PRIMARY if http_arm(a)]
    if not arms:
        return
    arm = arms[0]
    ag = (http_arm(arm) or {}).get("agentic") or {}
    if not ag:
        return
    concs = sorted((int(k[1:]), v) for k, v in ag.items() if k.startswith("c") and k[1:].isdigit())
    shades = ["#0EA5E9", "#2563EB", "#7C3AED", "#DB2777"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), layout="constrained")
    for (c, data), col in zip(concs, shades):
        turns = data.get("turns") or []
        xs = [t["turn"] for t in turns if t.get("ok")]
        dec = [t.get("agg_decode_tps") or 0 for t in turns if t.get("ok")]
        ttft = [(t.get("ttft_ms_med") or 0) / 1000.0 for t in turns if t.get("ok")]
        axes[0].plot(xs, dec, "-o", color=col, markersize=4, label=f"c={c} ({data.get('total_wall_s'):.0f}s)")
        axes[1].plot(xs, ttft, "-o", color=col, markersize=4, label=f"c={c}")
    axes[0].set_xlabel("conversation turn"); axes[0].set_ylabel("aggregate decode (tok/s)")
    axes[0].set_title("Decode rate through an agentic conversation")
    axes[0].legend(frameon=False, title="concurrency (wall)")
    axes[1].set_xlabel("conversation turn"); axes[1].set_ylabel("TTFT (s)")
    axes[1].set_title("Time to first token per turn (prefix cache on)")
    axes[1].legend(frameon=False, title="concurrency")
    fig.suptitle("Agentic multi-turn sessions: growing context, cached prefix", x=0.01, ha="left")
    save(fig, "agentic_sessions.png")


def setup_diagram() -> None:
    """Where the weights live: one 48 GB card, 504 GB host RAM, the pack on NVMe."""
    d = ARMS_LATEST_HTTP()
    nctx = 262144
    if d:
        nctx = ((d.get("server_info") or {}).get("n_ctx") or 262144)
    fig, ax = plt.subplots(figsize=(12.5, 4.6), layout="constrained")
    ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
    def box(x, y, w, h, title, lines, color="#F8FAFC"):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                            linewidth=1.2, edgecolor="#CBD5E1", facecolor=color))
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A")
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - 7.2 - i * 3.9, ln, ha="center", va="center", fontsize=9, color="#475569")
    box(4, 4, 40, 38, "Radeon Pro W7800 48 GB (gfx1100)",
        ["Strata engine, single GPU", "KV cache int8, %d tokens resident" % nctx,
         "expert cache: hot experts in VRAM", "MTP draft head (DFlash2/MTP), %d spec" % 4,
         "prefill: fused KQ GEMM, auto chunk"], color="#F8FAFC")
    box(52, 26, 44, 16, "Host RAM (504 GB)", ["PLE n-gram table, mlocked", "expert staging + page cache"], color="#F8FAFC")
    box(52, 4, 44, 16, "NVMe expert pack (71.7 GiB)", ["experts.bin, O_DIRECT arena", "dense + native tensors: 1.4 GiB"], color="#F8FAFC")
    ax.annotate("", xy=(44.5, 30), xytext=(52, 34), arrowprops={"arrowstyle": "<->", "linewidth": 1.4, "color": "#2563EB"})
    ax.annotate("", xy=(44.5, 12), xytext=(52, 12), arrowprops={"arrowstyle": "<->", "linewidth": 1.4, "color": "#2563EB"})
    ax.text(48.3, 37.4, "PCIe", ha="center", fontsize=8.5, color="#475569", rotation=0)
    ax.set_title("Qwen3.8-Flash-Next UD-Q4_K_XL on one W7800: where the weights live", loc="left")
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
        cold = {s: v.get("prefill_tps_med") for s, v in h.get("cold_prefill", {}).items()}
        tasks = h.get("tasks") or {}
        out[arm] = {"decode": cells, "cold_prefill_tps": cold,
                    "tasks": {"passed": tasks.get("passed"), "total": tasks.get("total")}}
        sp = spec_arm(arm)
        if sp:
            out[arm]["spec"] = {"median_decode_tps": sp.get("decode_tok_s_median"),
                                "by_suite": sp.get("by_suite")}
    (RES / "summary_tables.json").write_text(json.dumps(out, indent=2))
    print("wrote", RES / "summary_tables.json")

if __name__ == "__main__":
    headline(); decode_chart(); prefill_chart(); spec_chart(); agentic_chart(); setup_diagram(); summary_tables()
