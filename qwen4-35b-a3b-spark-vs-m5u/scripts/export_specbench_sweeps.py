#!/usr/bin/env python3
"""Export the three draft-token sweeps as merveenoyan/specbench summary rows and render them.

Reads `draft_sweeps` from results/summary_tables.json (written by scripts/make_charts.py, which does
all log parsing and alignment) and, for each sweep, writes results/specbench_sweep_<id>.json and
charts/specbench_sweep_<id>_{throughput,acceptance,dashboard}.png via
speculation_benchmark.visualize.generate_visualizations.

Each sweep has one model_quant and one spec_type, so specbench labels series by capability and draws
one peak-and-falloff curve per suite (Coding, LiveCodeBench, Knowledge Work), each with its own
N=0 baseline line, like the official throughput_speedup plots.

It also renders two cross-host overlays in specbench's light theme: charts/specbench_m5u_vs_spark_mtp.png
(oMLX MTP vs SGLang NEXTN) and charts/specbench_m5u_vs_spark_best.png (oMLX MTP vs SGLang DFlash2),
with the peak LiveCodeBench gap computed from the same summary values.

Run: uv run --project /tmp/specbench python scripts/export_specbench_sweeps.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"

SUITES = ["coding", "livecodebench", "knowledge_work"]

# summary sweep id -> (output stem, model_quant, spec_type, hardware, chart title)
SWEEP_EXPORTS = {
    "m5u_omlx_mtp": (
        "m5u_omlx", "oQ8e oMLX", "draft-mtp", "Apple M5 Ultra (Metal 4), oMLX v0.8.5",
        "Qwen4-35B-A3B oQ8e: oMLX v0.8.5 MTP depth sweep (M5 Ultra)",
    ),
    "spark_sglang_nextn": (
        "spark_sglang_mtp", "FP8 SGLang", "draft-mtp", "NVIDIA DGX Spark (GB10), SGLang PR #55182",
        "Qwen4-35B-A3B FP8: SGLang NEXTN MTP steps sweep (DGX Spark)",
    ),
    "spark_sglang_dflash2": (
        "spark_sglang_dflash2", "FP8 SGLang", "draft-dflash", "NVIDIA DGX Spark (GB10), SGLang PR #55182",
        "Qwen4-35B-A3B FP8: SGLang DFlash2 block-size sweep (DGX Spark)",
    ),
}


def gb_to_mib(gb: float | None) -> int | None:
    return int(round(gb * 1024)) if gb is not None else None


def build_rows(sweep_id: str, sweep: dict) -> list[dict]:
    _, mquant, spec_type, hardware, _ = SWEEP_EXPORTS[sweep_id]
    points = sweep["points"]
    plain_total = points[0]["weights"]["total_gb"]
    rows = []
    for suite in SUITES:  # suite-major order fixes series order and colors
        for pt in points:
            n = pt["draft_n"]
            s = pt["by_suite"][suite]
            w = pt["weights"]
            if n == 0:
                extra_gb = None
            elif "draft_gb" in w:  # SGLang logs the draft model's load separately
                extra_gb = w["draft_gb"]
            else:  # oMLX logs one total; the MTP head is the delta over the Plain load
                extra_gb = round(w["total_gb"] - plain_total, 2)
            acc = s["acceptance_rate_pct"]
            rows.append({
                "run_id": f"{sweep_id}:{pt['label']}:{suite}",
                "model_repo": "Qwen/Qwen4-35B-A3B",
                "model_quant": mquant,
                "capability": suite,
                "spec_type": "none" if n == 0 else spec_type,
                "draft_n_max": n,
                # Fixed-depth sweeps: the engine drafts exactly N per round, so no clamping.
                "effective_draft_n_max": n,
                "acceptance_rate": round(acc / 100.0, 4) if acc is not None and n > 0 else None,
                "mean_tps": s["mean_decode_tok_s"],
                "speedup_vs_baseline": s["speedup_vs_n0"],
                "mean_tokens_per_round": s["mean_tokens_per_round"],
                "samples_ok": s["n"],
                "acceptance_samples": s["n_acceptance_rows"],
                "gpu_memory_peak_mib": gb_to_mib(w.get("total_gb")),
                "speculator_extra_gpu_memory_mib": gb_to_mib(extra_gb) if extra_gb else None,
                "hardware": hardware,
                "llama_version": None,
                "point_label": pt["label"],
                "result_file": f"results/{pt['result_file']}",
                "serve_log": f"results/{pt['serve_log']}",
            })
    return rows


# Cross-host overlays: one card, M5 Ultra solid + filled dots, DGX Spark dashed + hollow dots, one
# color per suite (specbench light palette order). Every plotted value and every number in the
# callouts is read from draft_sweeps in results/summary_tables.json.
SUITE_LABELS = {"coding": "Coding", "livecodebench": "LiveCodeBench", "knowledge_work": "Knowledge Work"}

OVERLAYS = [
    {
        "out": "specbench_m5u_vs_spark_mtp.png",
        "m5u": "m5u_omlx_mtp",
        "spark": "spark_sglang_nextn",
        "title": "Speculative Decoding Benchmark — Qwen4-35B-A3B 8-Bit (MTP)",
        "subtitle": "Hardware: Apple M5 Ultra (oMLX v0.8.5, oQ8e)  vs  NVIDIA GB10 (DGX Spark, SGLang NEXTN FP8)"
                    "  ·  Suites: Coding, LiveCodeBench, Knowledge Work",
        "m5u_label": "M5 Ultra (oMLX MTP)",
        "spark_label": "DGX Spark (SGLang NEXTN)",
        "spark_point_name": lambda pt: f"N={pt['draft_n']}",
        # data-coordinate layout, tuned by eye on the rendered PNG
        "xlim": (-1.05, 7.35),
        "arrow_x": 2.55,
        "box_xy": (1.0, 120.0),
        "label_dx": 0.42,
    },
    {
        "out": "specbench_m5u_vs_spark_best.png",
        "m5u": "m5u_omlx_mtp",
        "spark": "spark_sglang_dflash2",
        "title": "Speculative Decoding Benchmark — Qwen4-35B-A3B 8-Bit (Peak Speculators)",
        "subtitle": "Hardware: Apple M5 Ultra (oMLX MTP, oQ8e)  vs  NVIDIA GB10 (DGX Spark, SGLang DFlash2 FP8)"
                    "  ·  Suites: Coding, LiveCodeBench, Knowledge Work",
        "m5u_label": "M5 Ultra (oMLX MTP)",
        "spark_label": "DGX Spark (SGLang DFlash2)",
        "spark_point_name": lambda pt: f"B={pt['draft_n'] + 1} / N={pt['draft_n']}",
        "xlim": (-1.05, 8.4),
        "arrow_x": 4.75,
        "box_xy": (1.3, 116.0),
        "label_dx": 0.42,
    },
]


def _suite_series(sweep: dict, suite: str) -> tuple[list[int], list[float], list[float]]:
    pts = sorted(sweep["points"], key=lambda p: p["draft_n"])
    return ([p["draft_n"] for p in pts],
            [p["by_suite"][suite]["mean_decode_tok_s"] for p in pts],
            [p["by_suite"][suite]["speedup_vs_n0"] for p in pts])


def render_overlay(sb_vis, sweeps: dict, cfg: dict) -> Path:
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    theme = sb_vis.THEMES["light"]
    sb_vis._configure_matplotlib(theme)
    colors = {s: theme.palette[i] for i, s in enumerate(SUITES)}
    hosts = [("m5u", sweeps[cfg["m5u"]]), ("spark", sweeps[cfg["spark"]])]

    fig = plt.figure(figsize=(13.0, 7.8))
    fig.set_facecolor(theme.canvas_bg)
    fig.text(0.032, 0.955, cfg["title"], fontsize=17, fontweight="bold", color=theme.text_primary,
             ha="left", va="top")
    fig.text(0.032, 0.905, cfg["subtitle"], fontsize=10.5, color=theme.text_muted, ha="left", va="top")

    suite_handles = [Line2D([], [], color=colors[s], lw=2.6, ls=(0, (2.2, 1.2)), marker="o", ms=6)
                     for s in SUITES]
    leg_l = fig.legend(suite_handles, [SUITE_LABELS[s] for s in SUITES], loc="upper left",
                       bbox_to_anchor=(0.028, 0.872), ncol=3, frameon=False, fontsize=11,
                       handlelength=2.6, columnspacing=1.8, labelcolor=theme.text_secondary)
    fig.add_artist(leg_l)
    host_handles = [
        Line2D([], [], color=theme.text_secondary, lw=2.6, ls="-", marker="o", ms=6.5),
        Line2D([], [], color=theme.text_secondary, lw=2.0, ls=(0, (3.2, 1.8)), marker="o", ms=6.5,
               mfc=theme.card_bg, mew=1.8),
    ]
    fig.legend(host_handles, [cfg["m5u_label"], cfg["spark_label"]], loc="upper right",
               bbox_to_anchor=(0.972, 0.872), ncol=2, frameon=False, fontsize=11, handlelength=3.0,
               columnspacing=1.8, labelcolor=theme.text_secondary)

    ax = sb_vis._create_card_panel(fig, (0.03, 0.035, 0.94, 0.765), theme,
                                   title="Decode Throughput & Speedup (Mean TPS)",
                                   inner_left=0.062, inner_right=0.02, inner_top=0.085, inner_bottom=0.1)
    sb_vis._style_card_axes(ax, theme)
    y_top = 262.0
    ax.set_xlim(*cfg["xlim"])
    ax.set_ylim(0, y_top)
    ax.set_yticks(range(0, 251, 50))
    ax.set_xlabel("Draft Tokens (0 = No-Speculation Baseline)", fontsize=11, labelpad=8)
    ax.set_ylabel("Mean Decode Speed (tokens / sec)", fontsize=11, labelpad=8)
    ax.tick_params(labelsize=10)
    halo = [pe.withStroke(linewidth=3.0, foreground=theme.card_bg)]

    all_x: set[int] = set()
    peaks = {}
    for host, sweep in hosts:
        solid = host == "m5u"
        base_tags = {}
        end_labels = []
        for s in SUITES:
            xs, ys, sp = _suite_series(sweep, s)
            all_x.update(xs)
            ax.plot(xs, ys, color=colors[s], lw=2.7 if solid else 2.2, ls="-" if solid else (0, (4.0, 2.2)),
                    marker="o", ms=6.5 if solid else 6.8, mfc=colors[s] if solid else theme.card_bg,
                    mec=colors[s], mew=1.8, zorder=5 if solid else 4, solid_capstyle="round")
            ax.hlines(ys[0], 0, xs[-1] + 0.1, colors=theme.baseline_line, linestyles=(0, (4, 3)),
                      lw=0.9, alpha=0.7, zorder=1)
            base_tags.setdefault(f"{ys[0]:.1f}", ys[0])
            end_labels.append((s, xs[-1], ys[-1], sp[-1]))
        # Baseline tags live left of x=0 (no data there); identical rounded values share one tag.
        vals = list(base_tags.values())
        tag_y = sb_vis._repel_y_positions(vals, 6.0, y_top - 6.0, 10.5)
        for v, ty in zip(vals, tag_y):
            ax.text(-0.14, ty, f"{v:.1f} base", fontsize=9.5, color=theme.text_muted, ha="right", va="center")
        # Endpoint labels "<tok/s> (<speedup>×)" with leader lines, repelled vertically.
        lab_y = sb_vis._repel_y_positions([e[2] for e in end_labels], 8.0, y_top - 8.0, 11.0)
        for (s, x_end, y_end, spd), ly in zip(end_labels, lab_y):
            lx = x_end + cfg["label_dx"]
            ax.plot([x_end + 0.08, lx - 0.06], [y_end, ly], color=colors[s], lw=0.9, alpha=0.85, zorder=3)
            ax.text(lx, ly, f"{y_end:.1f} ({spd:.2f}×)", fontsize=10, fontweight="bold", color=colors[s],
                    ha="left", va="center", path_effects=halo, zorder=6)
        # Peak = best LiveCodeBench point (the overall best suite point on every swept host).
        xs, ys, _ = _suite_series(sweep, "livecodebench")
        i = max(range(len(ys)), key=lambda k: ys[k])
        pt = sorted(sweep["points"], key=lambda p: p["draft_n"])[i]
        peaks[host] = (xs[i], ys[i], pt)

    ax.set_xticks(sorted(all_x))

    # Peak callout: rings, horizontal guides to a vertical <-> arrow, and a card with the diff.
    c = colors["livecodebench"]
    ax_x = cfg["arrow_x"]
    for host, (px, py, _) in peaks.items():
        ax.scatter([px], [py], s=150, facecolors="none", edgecolors=c, linewidths=1.8, zorder=7)
        ax.scatter([px], [py], s=430, facecolors="none", edgecolors=c, linewidths=1.3, alpha=0.55, zorder=7)
        ax.plot([px + (0.16 if ax_x > px else -0.16), ax_x], [py, py], color=theme.text_muted,
                lw=1.0, ls=(0, (2.5, 2.5)), zorder=2)
    (_, m_y, m_pt), (_, s_y, s_pt) = peaks["m5u"], peaks["spark"]
    ax.annotate("", xy=(ax_x, s_y), xytext=(ax_x, m_y), zorder=2,
                arrowprops=dict(arrowstyle="<->", color=theme.text_secondary, lw=1.5,
                                shrinkA=0, shrinkB=0, mutation_scale=14))
    diff = m_y - s_y
    spark_name = cfg["spark_point_name"](s_pt)
    where = f"N={m_pt['draft_n']}" if spark_name == f"N={m_pt['draft_n']}" else f"N={m_pt['draft_n']} vs {spark_name}"
    ax.text(*cfg["box_xy"],
            f"Peak diff: +{diff:.1f} tok/s  (+{100 * diff / s_y:.1f}% / {m_y / s_y:.2f}×)\n"
            f"{m_y:.1f} vs {s_y:.1f} tok/s" + ("\n" if len(where) > 8 else " ") + f"(LiveCodeBench, {where})",
            fontsize=10.5, fontweight="bold", color=theme.text_primary, ha="center", va="center",
            linespacing=1.55, zorder=8,
            bbox=dict(boxstyle="round,pad=0.6,rounding_size=0.35", fc=theme.pill_bg, ec=theme.pill_edge, lw=1.0))

    out = CHARTS / cfg["out"]
    fig.savefig(out, dpi=220, facecolor=theme.canvas_bg)
    plt.close(fig)
    return out


def main():
    summary = json.loads((RESULTS / "summary_tables.json").read_text())
    sweeps = summary["draft_sweeps"]["sweeps"]
    all_rows = {}
    for sweep_id, (stem, *_rest) in SWEEP_EXPORTS.items():
        rows = build_rows(sweep_id, sweeps[sweep_id])
        path = RESULTS / f"specbench_sweep_{stem}.json"
        path.write_text(json.dumps(rows, indent=2) + "\n")
        all_rows[sweep_id] = rows
        print(f"Wrote {path.relative_to(ROOT)} ({len(rows)} rows)")

    try:
        import matplotlib
        import matplotlib.patheffects as pe
        import speculation_benchmark.visualize as sb_vis
        from speculation_benchmark.visualize import generate_visualizations
    except ImportError as exc:
        print(f"Install/run via merveenoyan/specbench to render charts: {exc}", file=sys.stderr)
        raise SystemExit(1)

    # Same wrapper as export_specbench_dashboard.py: upstream standalone charts use a fixed canvas
    # with an in-figure legend; a tight bbox lets the canvas grow so legends never clip.
    _orig_single = sb_vis._save_single_chart

    def _save_single_chart_tight(*args, **kwargs):
        with matplotlib.rc_context({"savefig.bbox": "tight", "savefig.pad_inches": 0.3}):
            return _orig_single(*args, **kwargs)

    sb_vis._save_single_chart = _save_single_chart_tight

    # Sweeps have 5-6 N columns, so upstream's one-line "t/s · speedup" matrix cell text overflows into
    # neighbouring cells. Keep upstream's drawing and only break that line in two.
    _orig_matrix = sb_vis._draw_matrix_panel

    def _draw_matrix_panel_wrapped(ax, *args, **kwargs):
        out = _orig_matrix(ax, *args, **kwargs)
        for t in ax.texts:
            if " · " in t.get_text():
                t.set_text(t.get_text().replace(" · ", "\n"))
                t.set_fontsize(8.0)
        return out

    sb_vis._draw_matrix_panel = _draw_matrix_panel_wrapped

    # Upstream stacks the "<v> base" tags just above x=0, where three close baselines and the rising
    # suite curves overlap them. Every sweep's N=1 point is above its baseline in every suite, so the
    # band just below the lowest baseline, right of x=0, is empty: restack the tags there.
    _orig_tps = sb_vis._draw_throughput_panel

    def _draw_throughput_panel_restacked(ax, series_map, *args, **kwargs):
        out = _orig_tps(ax, series_map, *args, **kwargs)
        tags = [t for t in ax.texts if t.get_text().endswith(" base")]
        if tags:
            y_top = ax.get_ylim()[1]
            x0, x1 = ax.get_xlim()
            y = min(float(t.get_text().split()[0]) for t in tags) - 0.03 * y_top
            for t in sorted(tags, key=lambda t: -float(t.get_text().split()[0])):
                t.set_position((0.03 * (x1 - x0), y))
                t.set_horizontalalignment("left")
                t.set_verticalalignment("top")
                y -= 0.06 * y_top
        # End-of-curve "<v> (<x>×)" tags can sit on the dashed baselines; give them the white halo
        # upstream already uses for its other in-plot tags.
        for t in ax.texts:
            if t.get_text().endswith("×)"):
                t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
        return out

    sb_vis._draw_throughput_panel = _draw_throughput_panel_restacked

    tmp_out = CHARTS / "_specbench_sweep_tmp"
    for sweep_id, (stem, _, _, _, title) in SWEEP_EXPORTS.items():
        tmp_out.mkdir(parents=True, exist_ok=True)
        paths = generate_visualizations(all_rows[sweep_id], tmp_out, theme_name="light", fmt="png", title=title)
        for key, out_key in (("throughput_speedup", "throughput"), ("acceptance_rate", "acceptance"),
                             ("dashboard", "dashboard")):
            target = CHARTS / f"specbench_sweep_{stem}_{out_key}.png"
            target.write_bytes(Path(paths[key]).read_bytes())
            print(f"Rendered {target.relative_to(ROOT)} via merveenoyan/specbench visualize.py")
        for p in tmp_out.iterdir():
            p.unlink()
        tmp_out.rmdir()

    for cfg in OVERLAYS:
        out = render_overlay(sb_vis, sweeps, cfg)
        print(f"Rendered {out.relative_to(ROOT)} (specbench light theme overlay, {out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
