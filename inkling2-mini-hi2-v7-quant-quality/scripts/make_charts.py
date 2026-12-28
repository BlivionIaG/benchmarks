#!/usr/bin/env python3
"""Generate publication-grade charts for Inkling-2-Mini HI2 v7.0 (3.75bpw) from results/*.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

BG = "#0f1117"
PANEL = "#161a23"
TEXT = "#e6e9ef"
MUTED = "#9aa4b2"
GRID = "#262c3a"
ACCENT = "#4f8cff"
GREEN = "#38d39f"
AMBER = "#f5a524"
CORAL = "#ff6b6b"
PURPLE = "#a78bfa"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.dpi": 160,
})

report = json.loads((RES / "hi2v7_report.json").read_text())
wonly = json.loads((RES / "inkling2_375_plain8_pt_wonly_vs_teacher.json").read_text())
a8 = json.loads((RES / "inkling2_375_plain8_pt_a8_vs_teacher.json").read_text())
qad = json.loads((RES / "qad.json").read_text())

DOMAINS = ["wikitext2", "chat_reasoning", "agentic_coding", "tool_use", "deep_research", "long_tail"]
DOM_LABELS = ["WikiText-2", "Chat\nReasoning", "Agentic\nCoding", "Tool\nUse", "Deep\nResearch", "Long\nTail"]

# 1. Headline summary figure (2 panels: KLD & agreement across domains + shard footprint)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.55, 1.0]})
x = np.arange(len(DOMAINS))
w = 0.36
kld_wo = [wonly["by_domain"][d]["kld"] for d in DOMAINS]
kld_a8 = [a8["by_domain"][d]["kld"] for d in DOMAINS]
b1 = ax1.bar(x - w/2, kld_wo, width=w, color=GREEN, label=f"W-only (pooled {wonly['pooled']['kld']:.5f})")
b2 = ax1.bar(x + w/2, kld_a8, width=w, color=ACCENT, label=f"W+A8 (pooled {a8['pooled']['kld']:.5f})")
ax1.axhline(a8["pooled"]["kld"], color=ACCENT, ls=":", lw=1.1, alpha=0.7)
for bar in b2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0004, f"{bar.get_height():.4f}",
             ha="center", va="bottom", fontsize=7.5, color=TEXT)
ax1.set_xticks(x)
ax1.set_xticklabels(DOM_LABELS)
ax1.set_ylabel("Mean KLD vs Teacher (nats/tok) — lower is better")
ax1.set_title("Per-Domain Full-Vocab KLD (V=200,058, 36,735 tok)")
ax1.set_ylim(0, max(kld_a8) * 1.25)
ax1.grid(axis="y")
ax1.legend(facecolor=PANEL, edgecolor=GRID, loc="upper left")

# Panel 2: Checkpoint footprint breakdown (GiB)
sb = report["shard_bytes"]
parts = ["MoE Experts\n(3.750 bpw)", "Static Text\n(121 plain8 + BF16)", "Vision\n(BF16 exact)", "DSpark/MTP\n(BF16 exact)"]
vals = [sb["layers_00_23"]/(1024**3), sb["static"]/(1024**3), sb["vision"]/(1024**3), sb["mtp"]/(1024**3)]
colors = [ACCENT, PURPLE, GREEN, AMBER]
y = np.arange(len(parts))
bars = ax2.barh(y, vals, color=colors, height=0.58)
for bar, v in zip(bars, vals):
    ax2.text(v + 0.18, bar.get_y() + bar.get_height()/2, f"{v:.2f} GiB", va="center", fontsize=9, color=TEXT, fontweight="bold")
ax2.set_yticks(y)
ax2.set_yticklabels(parts)
ax2.invert_yaxis()
ax2.set_xlabel("Disk size (GiB)")
ax2.set_xlim(0, max(vals) * 1.32)
ax2.set_title(f"HI2 v7.0 Footprint: {report['total_safetensors_gib']:.2f} GiB Total")
ax2.grid(axis="x")
fig.suptitle("Inkling-2-Mini HI2 v7.0 (3.75 bpw, plain8 dense/lm_head) — 95.98% Top-1 / 99.992% Top-5 / 96.52% ExpAcc (W+A8)",
             fontsize=12.5, fontweight="bold", y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(CHARTS / "headline.png", facecolor=BG)
plt.close(fig)

# 2. Layerwise QAD val-MSE chart (pre-loop, 3x looped core, post-loop)
layers = [r["layer"] for r in qad["layer_reports"]]
base_mse = [r["base_val_mse"] for r in qad["layer_reports"]]
post_mse = [r["post_val_mse"] for r in qad["layer_reports"]]
fig, ax = plt.subplots(figsize=(12.2, 4.6))
ax.axvspan(5.5, 17.5, color=ACCENT, alpha=0.10, label="Looped core (L6–L17, 3× pooled visits)")
ax.plot(layers, base_mse, "o--", color=AMBER, ms=5, lw=1.4, label="Pre-QAD val MSE (PTQ encode)")
ax.plot(layers, post_mse, "o-", color=GREEN, ms=5.5, lw=1.8, label="Post-QAD val MSE (accepted 24/24)")
ax.fill_between(layers, post_mse, base_mse, color=GREEN, alpha=0.16)
ax.set_xticks(layers)
ax.set_xticklabels([f"L{l}" for l in layers], fontsize=8.5)
ax.set_ylabel("Validation MSE (lower is better)")
ax.set_title("Inkling-2-Mini HI2 v7.0 Layerwise Frozen-Code QAD Validation MSE (24/24 Accepted, 0 Skipped)")
ax.grid(axis="y")
ax.legend(facecolor=PANEL, edgecolor=GRID, loc="upper left")
fig.tight_layout()
fig.savefig(CHARTS / "layerwise_qad.png", facecolor=BG)
plt.close(fig)

# 3. Codec allocation histogram (3,072 routed experts)
codec_order = [("17", "3.25\n(cid=17)"), ("38", "3.50\n(cid=38)"), ("18", "3.75\n(cid=18)"),
               ("9", "4.00\n(cid=9)"), ("10", "4.25\n(cid=10)"), ("23", "plain8 8.00\n(cid=23)")]
cc = report["expert_codec_counts_w13"]
c_labels = [lbl for _, lbl in codec_order]
c_vals = [cc.get(k, 0) for k, _ in codec_order]
c_colors = [MUTED, "#5fa8d3", ACCENT, PURPLE, GREEN, AMBER]
fig, ax = plt.subplots(figsize=(9.5, 4.4))
cx = np.arange(len(c_labels))
bars = ax.bar(cx, c_vals, color=c_colors, width=0.62)
total_e = sum(c_vals)
for bar, v in zip(bars, c_vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 22, f"{v}\n({100*v/total_e:.1f}%)",
            ha="center", va="bottom", fontsize=9, color=TEXT)
ax.set_xticks(cx)
ax.set_xticklabels(c_labels)
ax.set_ylabel("Routed experts (out of 3,072)")
ax.set_ylim(0, max(c_vals) * 1.22)
ax.set_title("LADDER_375 Knapsack Expert Codec Allocation (avg_layer_bpw = 3.7500, no 3.00 floor)")
ax.grid(axis="y")
fig.tight_layout()
fig.savefig(CHARTS / "codec_mix.png", facecolor=BG)
plt.close(fig)

# 4. Agreement & Expected Acceptance per domain (W+A8)
fig, ax = plt.subplots(figsize=(10.5, 4.4))
t1 = [a8["by_domain"][d]["top1_agree_pct"] for d in DOMAINS]
ear = [a8["by_domain"][d]["expected_accept_pct"] for d in DOMAINS]
t5 = [a8["by_domain"][d]["top5_agree_pct"] for d in DOMAINS]
w3 = 0.25
ax.bar(x - w3, t1, width=w3, color=ACCENT, label=f"Top-1 agree (pooled {a8['pooled']['top1_agree_pct']:.2f}%)")
ax.bar(x, ear, width=w3, color=GREEN, label=f"Expected accept (pooled {a8['pooled']['expected_accept_pct']:.2f}%)")
ax.bar(x + w3, t5, width=w3, color=PURPLE, label=f"Top-5 agree (pooled {a8['pooled']['top5_agree_pct']:.3f}%)")
ax.set_ylim(92, 100.8)
ax.set_xticks(x)
ax.set_xticklabels(DOM_LABELS)
ax.set_ylabel("Agreement / Acceptance (%)")
ax.set_title("Inkling-2-Mini HI2 v7.0 (W+A8) Distribution Retention vs Teacher")
ax.grid(axis="y")
ax.legend(facecolor=PANEL, edgecolor=GRID, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
fig.tight_layout()
fig.savefig(CHARTS / "agreement.png", facecolor=BG)
plt.close(fig)
print("Generated 4 charts in", CHARTS)
