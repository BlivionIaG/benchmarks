#!/usr/bin/env python3
"""Export SpecBench summary schema and render charts/specbench_dashboard.png using merveenoyan/specbench."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)


def build_specbench_summary() -> list[dict]:
    st = json.loads((RESULTS / "summary_tables.json").read_text())
    greedy = st["specbench_greedy"]

    # Map each arm cleanly into merveenoyan/specbench summary rows.
    # For visualize.py compatibility, plain baselines are paired with each speculator family
    # via model_quant so speedups and baseline lines line up without key collisions.
    hw_both = "Apple M5 Ultra (Metal 4) / NVIDIA DGX Spark (GB10)"
    arm_specs = [
        # M5 Ultra TensorFold oQ8e
        ("m5u-oq8-plain", "M5U TF oQ8e · head", "none", 0, 59177, None, hw_both, None),
        ("m5u-oq8-mtp", "M5U TF oQ8e · head", "draft-mtp", 3, 59177, 0, hw_both, None),
        ("m5u-oq8-plain", "M5U TF oQ8e · ext", "none", 0, 59177, None, hw_both, None),
        ("m5u-oq8-dflash2", "M5U TF oQ8e · ext", "draft-dflash", 7, 59950, 773, hw_both, None),
        # M5 Ultra oMLX oQ8e
        ("m5u-omlx-oq8-plain", "M5U oMLX oQ8e", "none", 0, 59535, None, hw_both, None),
        ("m5u-omlx-oq8-mtp", "M5U oMLX oQ8e", "draft-mtp", 3, 59535, 0, hw_both, None),
        # DGX Spark TensorFold FP8
        ("spark-fp8-plain", "Spark TF FP8 · head", "none", 0, 57395, None, hw_both, None),
        ("spark-fp8-mtp", "Spark TF FP8 · head", "draft-mtp", 3, 57395, 0, hw_both, None),
        ("spark-fp8-plain", "Spark TF FP8 · ext", "none", 0, 57395, None, hw_both, None),
        ("spark-fp8-dflash2", "Spark TF FP8 · ext", "draft-dflash", 7, 58168, 773, hw_both, None),
        # DGX Spark SGLang FP8 (exact weight-loaded MiB from SGLang logs: 53.92 / 60.29 / 57.21 GiB)
        ("spark-sglang-fp8-plain", "Spark SGLang FP8 · head", "none", 0, 55214, None, hw_both, None),
        ("spark-sglang-fp8-mtp", "Spark SGLang FP8 · head", "draft-mtp", 3, 61737, 4332, hw_both, None),
        ("spark-sglang-fp8-plain", "Spark SGLang FP8 · ext", "none", 0, 55214, None, hw_both, None),
        ("spark-sglang-fp8-dflash2", "Spark SGLang FP8 · ext", "draft-dflash", 7, 58583, 1403, hw_both, None),
    ]

    plain_tps: dict[str, float] = {}
    for arm_id, mquant, _, draft_n, _, _, _, _ in arm_specs:
        if draft_n == 0 and arm_id in greedy:
            plain_tps[mquant] = greedy[arm_id]["overall"]["mean_decode_tok_s"]

    rows: list[dict] = []
    for arm_id, mquant, spec_type, draft_n, mem_mib, extra_mib, hw, _ in arm_specs:
        if arm_id not in greedy:
            continue
        s = greedy[arm_id]["overall"]
        tps = s["mean_decode_tok_s"]
        base_tps = plain_tps.get(mquant)
        speedup = round(tps / base_tps, 3) if base_tps and base_tps > 0 else 1.0
        acc_pct = s.get("acceptance_rate_pct")
        eff_n = round(s["mean_tokens_per_round"] - 1.0, 2) if s.get("mean_tokens_per_round") else None
        rows.append({
            "run_id": f"{arm_id}:{mquant}:overall",
            "model_repo": "Qwen/Qwen4-35B-A3B",
            "model_quant": mquant,
            "capability": "SpecBench (n=32)",
            "spec_type": spec_type,
            "draft_n_max": draft_n,
            "effective_draft_n_max": max(1, int(round(eff_n))) if eff_n and draft_n > 0 else draft_n,
            "acceptance_rate": round(acc_pct / 100.0, 4) if acc_pct is not None and draft_n > 0 else None,
            "mean_tps": tps,
            "speedup_vs_baseline": speedup,
            "gpu_memory_peak_mib": mem_mib,
            "speculator_extra_gpu_memory_mib": None,
            "hardware": hw,
            "llama_version": None,
        })

    summary_path = RESULTS / "specbench_summary.json"
    summary_path.write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main():
    rows = build_specbench_summary()
    summary_path = RESULTS / "specbench_summary.json"
    try:
        from speculation_benchmark.visualize import generate_visualizations
    except ImportError as exc:
        print(
            f"Wrote {summary_path} ({len(rows)} rows). Install/run via merveenoyan/specbench to render dashboard: {exc}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    tmp_out = CHARTS / "_specbench_tmp"
    tmp_out.mkdir(parents=True, exist_ok=True)
    paths = generate_visualizations(
        rows,
        tmp_out,
        theme_name="light",
        fmt="png",
        title="Qwen4-35B-A3B SpecBench Dashboard (M5 Ultra oQ8e vs DGX Spark FP8)",
    )
    dash = paths["dashboard"]
    target = CHARTS / "specbench_dashboard.png"
    target.write_bytes(dash.read_bytes())
    for p in tmp_out.iterdir():
        p.unlink()
    tmp_out.rmdir()
    print(f"Rendered {target} via merveenoyan/specbench visualize.py ({len(rows)} summary rows)")


if __name__ == "__main__":
    main()
