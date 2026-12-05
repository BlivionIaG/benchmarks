#!/usr/bin/env python3
"""Export the three draft-token sweeps as merveenoyan/specbench summary rows and render them.

Reads `draft_sweeps` from results/summary_tables.json (written by scripts/make_charts.py, which does
all log parsing and alignment) and, for each sweep, writes results/specbench_sweep_<id>.json and
charts/specbench_sweep_<id>_{throughput,acceptance,dashboard}.png via
speculation_benchmark.visualize.generate_visualizations.

Each sweep has one model_quant and one spec_type, so specbench labels series by capability and draws
one peak-and-falloff curve per suite (Coding, LiveCodeBench, Knowledge Work), each with its own
N=0 baseline line, like the official throughput_speedup plots.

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


if __name__ == "__main__":
    main()
