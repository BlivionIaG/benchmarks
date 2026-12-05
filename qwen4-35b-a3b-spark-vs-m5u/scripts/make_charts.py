#!/usr/bin/env python3
"""Compute summary_tables.json (incl. draft_sweeps) and generate 9 charts for Qwen4-35B-A3B M5 Ultra (TF vs oMLX) vs DGX Spark (TF vs SGLang)."""
from __future__ import annotations

import copy
import json
import re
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
    ("m5u-oq8-plain", "M5U · TF oQ8e Plain", "#2B6CB0"),
    ("m5u-oq8-mtp", "M5U · TF oQ8e MTP", "#0D9488"),
    ("m5u-oq8-dflash2", "M5U · TF oQ8e DFlash2", "#4F46E5"),
    ("m5u-omlx-oq8-plain", "M5U · oMLX oQ8e Plain", "#16A34A"),
    ("m5u-omlx-oq8-mtp", "M5U · oMLX oQ8e MTP", "#65A30D"),
    ("spark-fp8-plain", "Spark · TF FP8 Plain", "#D97706"),
    ("spark-fp8-mtp", "Spark · TF FP8 MTP", "#EA580C"),
    ("spark-fp8-dflash2", "Spark · TF FP8 DFlash2", "#DC2626"),
    ("spark-sglang-fp8-plain", "Spark · SGLang FP8 Plain", "#9333EA"),
    ("spark-sglang-fp8-mtp", "Spark · SGLang FP8 MTP", "#C026D3"),
    ("spark-sglang-fp8-dflash2", "Spark · SGLang FP8 DFlash2", "#DB2777"),
]

BASELINE_FOR_ARM = {
    "m5u-oq8-plain": "m5u-oq8-plain",
    "m5u-oq8-mtp": "m5u-oq8-plain",
    "m5u-oq8-dflash2": "m5u-oq8-plain",
    "m5u-omlx-oq8-plain": "m5u-omlx-oq8-plain",
    "m5u-omlx-oq8-mtp": "m5u-omlx-oq8-plain",
    "spark-fp8-plain": "spark-fp8-plain",
    "spark-fp8-mtp": "spark-fp8-plain",
    "spark-fp8-dflash2": "spark-fp8-plain",
    "spark-sglang-fp8-plain": "spark-sglang-fp8-plain",
    "spark-sglang-fp8-mtp": "spark-sglang-fp8-plain",
    "spark-sglang-fp8-dflash2": "spark-sglang-fp8-plain",
}

SUITES_ORDER = [
    ("coding", "Coding (n=12)"),
    ("livecodebench", "LiveCodeBench (n=12)"),
    ("knowledge_work", "Knowledge Work (n=8)"),
]

plt.rcParams.update({
    "font.size": 10.0,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.5,
    "figure.titlesize": 13.0,
    "figure.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def eff_decode_tps(r: dict) -> float | None:
    if r.get("server_decode_tok_s") is not None:
        return float(r["server_decode_tok_s"])
    if r.get("client_decode_tok_s") is not None:
        return float(r["client_decode_tok_s"])
    return None


def eff_prefill_tps(r: dict) -> float | None:
    if r.get("prefill_tok_s") is not None:
        return float(r["prefill_tok_s"])
    if r.get("client_prefill_tok_s") is not None:
        return float(r["client_prefill_tok_s"])
    ttft = r.get("ttft_s")
    pt = r.get("prompt_tokens")
    if ttft and pt and ttft > 0:
        return float(pt) / float(ttft)
    return None


def inject_omlx_mtp_stats(arm_data: dict) -> dict:
    """Populate tokens_per_round / accepted / drafted for m5u-omlx-oq8-mtp from serve log."""
    log_path = RESULTS / "serve_m5u-omlx-oq8-mtp.log"
    if not log_path.exists():
        return arm_data
    d = copy.deepcopy(arm_data)
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    by_uid: dict[int, list[tuple[int, float, int, int]]] = {}
    pat = re.compile(
        r"MTP\[(\d+)\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([0-9.]+) accept=(\d+)/(\d+)"
    )
    for m in pat.finditer(txt):
        uid = int(m.group(1))
        tok = int(m.group(2))
        tpr = float(m.group(4))
        acc = int(m.group(5))
        drf = int(m.group(6))
        by_uid.setdefault(uid, []).append((tok, tpr, acc, drf))

    # Sequential uid mapping verified 1-to-1: 1..4 parity, 5..36 greedy, 37..52 card
    for i, r in enumerate(d.get("parity", [])):
        entries = by_uid.get(1 + i, [])
        if len(entries) == 1:
            _, tpr, acc, drf = entries[0]
            r["tokens_per_round"] = tpr
            r["accepted"] = acc
            r["drafted"] = drf
    for i, r in enumerate(d.get("specbench_greedy", [])):
        entries = by_uid.get(5 + i, [])
        if len(entries) == 1 and entries[0][0] in (r["completion_tokens"], r["completion_tokens"] + 1):
            _, tpr, acc, drf = entries[0]
            r["tokens_per_round"] = tpr
            r["accepted"] = acc
            r["drafted"] = drf
    for i, r in enumerate(d.get("specbench_card", [])):
        entries = by_uid.get(37 + i, [])
        if len(entries) == 1 and entries[0][0] in (r["completion_tokens"], r["completion_tokens"] + 1):
            _, tpr, acc, drf = entries[0]
            r["tokens_per_round"] = tpr
            r["accepted"] = acc
            r["drafted"] = drf
    return d


def inject_sglang_spec_stats(arm_data: dict, arm_id: str, draft_max: int) -> dict:
    """Populate tokens_per_round / accepted / drafted for SGLang spec arms from serve logs."""
    log_path = RESULTS / f"serve_{arm_id}.log"
    if not log_path.exists():
        return arm_data
    d = copy.deepcopy(arm_data)
    seq_rows = d.get("parity", []) + d.get("specbench_greedy", []) + d.get("specbench_card", [])
    align_sglang_decode_snapshots(seq_rows, log_path, draft_max)
    return d


def align_sglang_decode_snapshots(seq_rows: list[dict], log_path: Path, draft_max: int) -> int:
    """Align SGLang `Prefill batch` groups 1-to-1 with request rows (in send order) and set
    tokens_per_round = mean `accept len` over that request's bs=1 `Decode batch` snapshots,
    drafted = rounds * draft_max, accepted = completion_tokens - rounds (rounds = ct / tpr).
    Mutates seq_rows in place; returns how many rows received stats."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")

    groups: list[dict] = []
    cur: dict | None = None
    pat_prefill = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+)")
    pat_decode = re.compile(
        r"Decode batch, #running-req: (\d+),[^\n]*accept len:\s*([0-9.]+),\s*accept rate:\s*([0-9.]+)"
    )
    for line in txt.splitlines():
        mp = pat_prefill.search(line)
        if mp:
            if cur is not None:
                groups.append(cur)
            cur = {"nseq": int(mp.group(1)), "ntok": int(mp.group(2)), "decodes": []}
        else:
            md = pat_decode.search(line)
            if md and cur is not None:
                cur["decodes"].append((int(md.group(1)), float(md.group(2)), float(md.group(3))))
    if cur is not None:
        groups.append(cur)

    if not seq_rows:
        return 0
    first_pt = seq_rows[0]["prompt_tokens"]
    start = next((i for i, g in enumerate(groups) if g["nseq"] == 1 and g["ntok"] == first_pt), None)
    if start is None:
        return 0

    n_set = 0
    for j, r in enumerate(seq_rows):
        if start + j >= len(groups):
            break
        g = groups[start + j]
        if g["nseq"] != 1 or g["ntok"] != r["prompt_tokens"]:
            continue
        lens = [x[1] for x in g["decodes"] if x[0] == 1]
        if not lens:
            continue
        tpr = sum(lens) / len(lens)
        ct = int(r["completion_tokens"])
        rounds = max(1, round(ct / tpr)) if tpr > 0 else ct
        r["tokens_per_round"] = round(tpr, 4)
        r["drafted"] = rounds * draft_max
        r["accepted"] = max(0, ct - rounds)
        n_set += 1

    return n_set


def load_arm_data() -> dict[str, dict]:
    data = {}
    for arm_id, _, _ in ARMS_ORDER:
        p = RESULTS / f"{arm_id}.json"
        if p.exists():
            raw = json.loads(p.read_text())
            if arm_id == "m5u-omlx-oq8-mtp":
                raw = inject_omlx_mtp_stats(raw)
            elif arm_id == "spark-sglang-fp8-mtp":
                raw = inject_sglang_spec_stats(raw, arm_id, 3)
            elif arm_id == "spark-sglang-fp8-dflash2":
                raw = inject_sglang_spec_stats(raw, arm_id, 7)
            data[arm_id] = raw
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
    eff_tps = [v for v in (eff_decode_tps(r) for r in rows) if v is not None]
    srv_tps = [r["server_decode_tok_s"] for r in rows if r.get("server_decode_tok_s") is not None]
    cli_tps = [r["client_decode_tok_s"] for r in rows if r.get("client_decode_tok_s") is not None]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    itl_p50s = [r["itl_p50_ms"] for r in rows if r.get("itl_p50_ms") is not None]
    itl_p95s = [r["itl_p95_ms"] for r in rows if r.get("itl_p95_ms") is not None]

    wtd_eff = (comp_toks / srv_decode_s) if srv_decode_s > 0 else ((comp_toks / decode_s) if decode_s > 0 else None)
    return {
        "n": len(rows),
        "total_prompt_tokens": prompt_toks,
        "total_completion_tokens": comp_toks,
        "mean_decode_tok_s": round(mean(eff_tps), 3),
        "median_decode_tok_s": round(median(eff_tps), 3),
        "weighted_decode_tok_s": round(wtd_eff, 3) if wtd_eff is not None else None,
        "mean_server_decode_tok_s": round(mean(srv_tps), 3) if srv_tps else None,
        "median_server_decode_tok_s": round(median(srv_tps), 3) if srv_tps else None,
        "weighted_server_decode_tok_s": round(comp_toks / srv_decode_s, 3) if srv_decode_s > 0 else None,
        "mean_client_decode_tok_s": round(mean(cli_tps), 3) if cli_tps else None,
        "weighted_client_decode_tok_s": round(comp_toks / decode_s, 3) if decode_s > 0 else None,
        "mean_ttft_s": round(mean(ttfts), 4),
        "median_ttft_s": round(median(ttfts), 4),
        "p95_ttft_s": round(float(np.percentile(ttfts, 95)), 4) if ttfts else None,
        "mean_itl_p50_ms": round(mean(itl_p50s), 2) if itl_p50s else None,
        "mean_itl_p95_ms": round(mean(itl_p95s), 2) if itl_p95s else None,
        "mean_tokens_per_round": round(mean(tprs), 3) if tprs else None,
        "total_drafted": drafted,
        "total_accepted": accepted,
        "acceptance_rate_pct": round(100.0 * accepted / drafted, 2) if drafted > 0 else None,
    }


# ---------------------------------------------------------------------------
# Draft-token sweeps: fixed draft depth, 32 greedy SpecBench prompts, c=1
# ---------------------------------------------------------------------------

SWEEP_SUITES = [sid for sid, _ in SUITES_ORDER]

# Point tuples: (draft_n, label, result stem in results/, serve log, kind)
#   kind "arm":    reuse the already-loaded main arm (SGLang arms already log-injected)
#   kind "omlx":   oMLX sweep run; MTP[0] is the warmup, MTP[1..32] are the 32 greedy prompts in order
#   kind "sglang": SGLang sweep run; per-request Prefill/Decode batch snapshots (align_sglang_decode_snapshots)
DRAFT_SWEEPS = [
    {
        "id": "m5u_omlx_mtp",
        "title": "M5 Ultra, oMLX v0.8.5 MTP at fixed depth N",
        "draft_n_meaning": "MTP draft depth N (tokens drafted per round)",
        "points": [
            (0, "Plain", "m5u-omlx-oq8-plain", "serve_m5u-omlx-oq8-plain.log", "arm"),
            (1, "N=1", "sweep_m5u-omlx-oq8-mtp-n1", "serve_sweep_m5u-omlx-oq8-mtp-n1.log", "omlx"),
            (2, "N=2", "sweep_m5u-omlx-oq8-mtp-n2", "serve_sweep_m5u-omlx-oq8-mtp-n2.log", "omlx"),
            (3, "N=3", "sweep_m5u-omlx-oq8-mtp-n3", "serve_sweep_m5u-omlx-oq8-mtp-n3.log", "omlx"),
            (4, "N=4", "sweep_m5u-omlx-oq8-mtp-n4", "serve_sweep_m5u-omlx-oq8-mtp-n4.log", "omlx"),
            (6, "N=6", "sweep_m5u-omlx-oq8-mtp-n6", "serve_sweep_m5u-omlx-oq8-mtp-n6.log", "omlx"),
        ],
        "failed": [],
    },
    {
        "id": "spark_sglang_nextn",
        "title": "DGX Spark, SGLang PR #55182 NEXTN MTP at N steps",
        "draft_n_meaning": "--speculative-num-steps N (N+1 draft tokens verified per round, topk=1)",
        "points": [
            (0, "Plain", "spark-sglang-fp8-plain", "serve_spark-sglang-fp8-plain.log", "arm"),
            (1, "N=1", "sweep_spark-sglang-fp8-mtp-n1", "serve_sweep_spark-sglang-fp8-mtp-n1.log", "sglang"),
            (2, "N=2", "sweep_spark-sglang-fp8-mtp-n2", "serve_sweep_spark-sglang-fp8-mtp-n2.log", "sglang"),
            (3, "N=3 (default)", "spark-sglang-fp8-mtp", "serve_spark-sglang-fp8-mtp.log", "arm"),
            (4, "N=4", "sweep_spark-sglang-fp8-mtp-n4", "serve_sweep_spark-sglang-fp8-mtp-n4.log", "sglang"),
            (6, "N=6", "sweep_spark-sglang-fp8-mtp-n6", "serve_sweep_spark-sglang-fp8-mtp-n6.log", "sglang"),
        ],
        "failed": [],
    },
    {
        "id": "spark_sglang_dflash2",
        "title": "DGX Spark, SGLang PR #55182 DFlash2 at block size B",
        "draft_n_meaning": "B-1 drafted tokens per round (--speculative-dflash-block-size B)",
        "points": [
            (0, "Plain (B=1)", "spark-sglang-fp8-plain", "serve_spark-sglang-fp8-plain.log", "arm"),
            (1, "B=2", "sweep_spark-sglang-fp8-dflash2-bs2", "serve_sweep_spark-sglang-fp8-dflash2-bs2.log", "sglang"),
            (3, "B=4", "sweep_spark-sglang-fp8-dflash2-bs4", "serve_sweep_spark-sglang-fp8-dflash2-bs4.log", "sglang"),
            (5, "B=6", "sweep_spark-sglang-fp8-dflash2-bs6", "serve_sweep_spark-sglang-fp8-dflash2-bs6.log", "sglang"),
            (7, "B=8 (default)", "spark-sglang-fp8-dflash2", "serve_spark-sglang-fp8-dflash2.log", "arm"),
        ],
        "failed": [
            (11, "B=12", "serve_sweep_spark-sglang-fp8-dflash2-bs12.log"),
            (15, "B=16", "serve_sweep_spark-sglang-fp8-dflash2-bs16.log"),
        ],
    },
]

SWEEP_ACCEPTANCE_DEFINITION = {
    "omlx": (
        "Per prompt from the serve log record MTP[i] (i=1..32; MTP[0] is the warmup): tokens_per_round = tok/cycle, "
        "accepted/drafted = accept=a/d. Record tokens must equal completion_tokens or completion_tokens+1 (stop token). "
        "acceptance_rate_pct = 100 * sum(accepted) / sum(drafted)."
    ),
    "sglang": (
        "Per prompt, the Prefill batch group for that request is aligned 1-to-1 in send order (new-token == prompt_tokens) "
        "and tokens_per_round = mean 'accept len' over its bs=1 Decode batch snapshots (2 s log interval, so very short "
        "replies have none). rounds = round(completion_tokens / tokens_per_round), drafted = rounds * draft_n, "
        "accepted = completion_tokens - rounds; acceptance_rate_pct = 100 * sum(accepted) / sum(drafted) over matched "
        "prompts. Identical to the method used for the spark-sglang-fp8-mtp and -dflash2 arms."
    ),
}

TF_DRAFT_DEPTH_NOTE = (
    "TensorFold v1.3.8 has no user-tunable draft depth: its MTP and DFlash2 controllers pick the depth adaptively. "
    "The Metal build accepts --mtp-drafts 2 without error but it is not in serve --help and the server reports the "
    "default 'drafts: MTP + copies' (results/tf_mtp_drafts_probe.txt); the CUDA build refuses the flag "
    "(cuda_refusal.zig). TensorFold points are therefore single adaptive reference values, not sweep curves."
)


def _sweep_subset(rows: list[dict]) -> dict:
    s = summarize_rows(rows)
    keep = {k: s[k] for k in (
        "n", "total_completion_tokens", "mean_decode_tok_s", "median_decode_tok_s", "weighted_decode_tok_s",
        "mean_ttft_s", "mean_tokens_per_round", "total_drafted", "total_accepted", "acceptance_rate_pct",
    )}
    keep["n_acceptance_rows"] = sum(1 for r in rows if r.get("tokens_per_round") is not None)
    return keep


def align_omlx_sweep_records(rows: list[dict], log_path: Path) -> int:
    """oMLX sweep logs: MTP[0] is the warmup request, MTP[1..32] the greedy prompts in send order.
    Fails loudly if any record is missing, duplicated, or off by more than one stop token.
    Returns the deepest draft position seen in depth[d1=..,dK=..]."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pat = re.compile(
        r"MTP\[(\d+)\] finish=\S+ tokens=(\d+) cycles=\d+ tok/cycle=([0-9.]+) accept=(\d+)/(\d+) \([0-9.]+%\) depth\[([^\]]*)\]"
    )
    by_uid: dict[int, list[tuple[int, float, int, int, int]]] = {}
    for m in pat.finditer(txt):
        depth = max((int(k) for k in re.findall(r"d(\d+)=", m.group(6))), default=0)
        by_uid.setdefault(int(m.group(1)), []).append(
            (int(m.group(2)), float(m.group(3)), int(m.group(4)), int(m.group(5)), depth)
        )
    max_depth = 0
    for i, r in enumerate(rows):
        entries = by_uid.get(1 + i, [])
        if len(entries) != 1 or not 0 <= entries[0][0] - int(r["completion_tokens"]) <= 1:
            raise SystemExit(f"{log_path.name}: MTP[{1 + i}] does not match prompt {i} ({r['sample_id']}): {entries}")
        _, tpr, acc, drf, depth = entries[0]
        r["tokens_per_round"] = tpr
        r["accepted"] = acc
        r["drafted"] = drf
        max_depth = max(max_depth, depth)
    return max_depth


def weights_from_log(log_path: Path) -> dict:
    """Loaded-weight footprint as the engine logs it (oMLX: 'actual' GB; SGLang: per-model 'mem usage' GB)."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"Loaded model: \S+ \(actual: ([0-9.]+)GB", txt)
    if m:
        return {"total_gb": float(m.group(1)), "source": "oMLX 'Loaded model ... actual'"}
    loads = re.findall(r"Load weight end\.[^\n]*?type=(\w+)[^\n]*?mem usage=([0-9.]+) GB", txt)
    if not loads:
        return {}
    out = {"target_gb": float(loads[0][1]), "source": "SGLang 'Load weight end ... mem usage'"}
    if len(loads) > 1:
        out["draft_model"] = loads[1][0]
        out["draft_gb"] = float(loads[1][1])
    out["total_gb"] = round(sum(float(x[1]) for x in loads), 2)
    return out


def sglang_spec_args(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    out = {}
    for key in ("speculative_algorithm", "speculative_num_steps", "speculative_num_draft_tokens",
                "speculative_dflash_block_size", "mem_fraction_static"):
        m = re.search(rf"'{key}': ('[^']*'|[^,}}]+)", txt)
        if m:
            v = m.group(1).strip("'")
            out[key] = None if v == "None" else (float(v) if "." in v else (int(v) if v.isdigit() else v))
    return out


def build_draft_sweeps(arms: dict[str, dict], summary: dict) -> dict:
    out: dict = {
        "acceptance_definition": SWEEP_ACCEPTANCE_DEFINITION,
        "tensorfold_draft_depth_note": TF_DRAFT_DEPTH_NOTE,
        "sweeps": {},
    }
    for sw in DRAFT_SWEEPS:
        points = []
        for draft_n, label, stem, log_name, kind in sw["points"]:
            log_path = RESULTS / log_name
            if kind == "arm":
                rows = arms[stem]["specbench_greedy"]
            else:
                rows = copy.deepcopy(json.loads((RESULTS / f"{stem}.json").read_text())["specbench_greedy"])
            pt: dict = {"draft_n": draft_n, "label": label, "status": "ok",
                        "result_file": f"{stem}.json", "serve_log": log_name}
            if kind == "omlx":
                pt["max_draft_depth_logged"] = align_omlx_sweep_records(rows, log_path)
            elif kind == "sglang":
                align_sglang_decode_snapshots(rows, log_path, draft_n)
            if "sglang" in stem:
                pt["engine_args"] = sglang_spec_args(log_path)
            pt["weights"] = weights_from_log(log_path)
            pt["overall"] = _sweep_subset(rows)
            pt["by_suite"] = {sid: _sweep_subset([r for r in rows if r["suite"] == sid]) for sid in SWEEP_SUITES}
            points.append(pt)
        base = points[0]
        for pt in points:
            for bucket, b_stats in [("overall", base["overall"])] + [(sid, base["by_suite"][sid]) for sid in SWEEP_SUITES]:
                tgt = pt["overall"] if bucket == "overall" else pt["by_suite"][bucket]
                tgt["speedup_vs_n0"] = round(tgt["mean_decode_tok_s"] / b_stats["mean_decode_tok_s"], 3)
        best = {}
        for bucket in ["overall"] + SWEEP_SUITES:
            def _val(p, bucket=bucket):
                return p["overall"]["mean_decode_tok_s"] if bucket == "overall" else p["by_suite"][bucket]["mean_decode_tok_s"]
            top = max(points, key=_val)
            best[bucket] = {"draft_n": top["draft_n"], "label": top["label"], "mean_decode_tok_s": _val(top)}
        failed = []
        for draft_n, label, log_name in sw["failed"]:
            txt = (RESULTS / log_name).read_text(encoding="utf-8", errors="replace")
            err = re.search(r"^ValueError: [^\n]+", txt, flags=re.M)
            failed.append({
                "draft_n": draft_n, "label": label, "status": "startup_failed", "serve_log": log_name,
                "engine_args": sglang_spec_args(RESULTS / log_name),
                "weights": weights_from_log(RESULTS / log_name),
                "error": err.group(0) if err else None,
            })
        out["sweeps"][sw["id"]] = {
            "title": sw["title"], "draft_n_meaning": sw["draft_n_meaning"],
            "points": points, "failed_points": failed, "best_by_bucket": best,
        }

    g = summary["specbench_greedy"]

    def ref(arm_id: str) -> dict:
        o = g[arm_id]["overall"]
        return {
            "arm": arm_id,
            "mean_decode_tok_s": o["mean_decode_tok_s"],
            "by_suite": {sid: g[arm_id]["by_suite"][sid]["mean_decode_tok_s"] for sid in SWEEP_SUITES},
            "mean_tokens_per_round": o.get("mean_tokens_per_round"),
            "acceptance_rate_pct": o.get("acceptance_rate_pct"),
        }

    out["adaptive_references"] = {
        "m5u": {
            "omlx_adaptive_mtp": ref("m5u-omlx-oq8-mtp"),
            "tf_metal_adaptive_mtp": ref("m5u-oq8-mtp"),
            "tf_metal_dflash2": ref("m5u-oq8-dflash2"),
        },
        "spark": {
            "tf_cuda_adaptive_mtp": ref("spark-fp8-mtp"),
            "tf_cuda_dflash2": ref("spark-fp8-dflash2"),
        },
    }
    return out


def _shared_prefix(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += 1
        else:
            break
    return n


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

    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        rows = arms[arm_id].get("parity", [])
        summary["parity"][arm_id] = [
            {
                "sample_id": r["sample_id"],
                "completion_tokens": r["completion_tokens"],
                "output_sha256": r["output_sha256"],
                "token_sha256": (r.get("tensorfold") or {}).get("token_sha256"),
                "decode_tok_s": round(eff_decode_tps(r) or 0.0, 2),
                "tokens_per_round": round(r["tokens_per_round"], 3) if r.get("tokens_per_round") is not None else None,
            }
            for r in rows
        ]

    for key_name, host_arms in [
        ("m5u_tf_three_way_exact", ["m5u-oq8-plain", "m5u-oq8-mtp", "m5u-oq8-dflash2"]),
        ("m5u_omlx_two_way_exact", ["m5u-omlx-oq8-plain", "m5u-omlx-oq8-mtp"]),
        ("spark_tf_three_way_exact", ["spark-fp8-plain", "spark-fp8-mtp", "spark-fp8-dflash2"]),
        ("spark_sglang_three_way_exact", ["spark-sglang-fp8-plain", "spark-sglang-fp8-mtp", "spark-sglang-fp8-dflash2"]),
    ]:
        if all(a in arms for a in host_arms):
            exact = {}
            for r0 in arms[host_arms[0]]["parity"]:
                sid = r0["sample_id"]
                shas = [next(x for x in arms[a]["parity"] if x["sample_id"] == sid)["output_sha256"] for a in host_arms]
                tshas = [next(x for x in arms[a]["parity"] if x["sample_id"] == sid).get("tensorfold", {}).get("token_sha256") for a in host_arms]
                exact[sid] = {
                    "all_output_sha_equal": len(set(shas)) == 1,
                    "all_token_sha_equal": len(set(tshas)) == 1 and None not in tshas,
                    "output_sha256": shas[0],
                    "token_sha256": tshas[0],
                }
            summary["parity"][key_name] = exact

    for cmp_name, arm_a, arm_b in [
        ("cross_quant_m5u_tf_vs_spark_tf", "m5u-oq8-plain", "spark-fp8-plain"),
        ("cross_engine_m5u_tf_vs_omlx", "m5u-oq8-plain", "m5u-omlx-oq8-plain"),
        ("cross_engine_spark_tf_vs_sglang", "spark-fp8-plain", "spark-sglang-fp8-plain"),
    ]:
        if arm_a in arms and arm_b in arms:
            cmp_out = {}
            ra = {r["sample_id"]: r for r in arms[arm_a]["parity"]}
            rb = {r["sample_id"]: r for r in arms[arm_b]["parity"]}
            for sid, r0 in ra.items():
                r1 = rb[sid]
                t0, t1 = r0["output_text"], r1["output_text"]
                cmp_out[sid] = {
                    "shared_prefix_chars": _shared_prefix(t0, t1),
                    "shared_prefix_lstrip_chars": _shared_prefix(t0.lstrip(), t1.lstrip()),
                    "a_chars": len(t0),
                    "b_chars": len(t1),
                    "a_sha256": r0["output_sha256"],
                    "b_sha256": r1["output_sha256"],
                }
            summary["parity"][cmp_name] = cmp_out

    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        rows = arms[arm_id]["specbench_greedy"]
        overall = summarize_rows(rows)
        by_suite = {sid: summarize_rows([r for r in rows if r["suite"] == sid]) for sid, _ in SUITES_ORDER}
        summary["specbench_greedy"][arm_id] = {"overall": overall, "by_suite": by_suite}

    for arm_id, d in summary["specbench_greedy"].items():
        base_id = BASELINE_FOR_ARM.get(arm_id)
        if base_id and base_id in summary["specbench_greedy"]:
            base_val = summary["specbench_greedy"][base_id]["overall"]["mean_decode_tok_s"]
            if base_val > 0:
                d["overall"]["speedup_vs_host_plain"] = round(d["overall"]["mean_decode_tok_s"] / base_val, 3)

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
                c_sum["mean_decode_tok_s"] / g_sum["mean_decode_tok_s"], 3
            ) if g_sum["mean_decode_tok_s"] > 0 else None,
        }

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
                "mean_per_stream_tok_s": round(c_row["mean_per_stream_tok_s"], 2) if c_row.get("mean_per_stream_tok_s") is not None else None,
                "mean_ttft_s": round(c_row["mean_ttft_s"], 4),
                "p95_ttft_s": round(c_row["p95_ttft_s"], 4),
                "mean_tokens_per_round": round(mean(tprs), 3) if tprs else None,
            }
        summary["concurrency"][arm_id] = conc_out

    for arm_id, _, _ in ARMS_ORDER:
        if arm_id not in arms:
            continue
        p_out = {}
        for row in arms[arm_id]["prefill"]:
            key = f"p{row['pass']}_{row['target_tokens_hint']}"
            pf_tps = eff_prefill_tps(row)
            dec_tps = eff_decode_tps(row)
            p_out[key] = {
                "pass": row["pass"],
                "target_tokens_hint": row["target_tokens_hint"],
                "prompt_tokens": row["prompt_tokens"],
                "cached_tokens": row.get("cached_tokens"),
                "completion_tokens": row["completion_tokens"],
                "prefill_seconds": round(row["prefill_seconds"], 3) if row.get("prefill_seconds") is not None else None,
                "prefill_tok_s": round(pf_tps, 1) if pf_tps is not None else None,
                "ttft_s": round(row["ttft_s"], 3),
                "decode_tok_s": round(dec_tps, 2) if dec_tps is not None else None,
                "tokens_per_round": round(row["tokens_per_round"], 3) if row.get("tokens_per_round") is not None else None,
            }
        summary["prefill"][arm_id] = p_out

    summary["draft_sweeps"] = build_draft_sweeps(arms, summary)

    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def active_arms(arms: dict[str, dict]) -> list[tuple[str, str, str]]:
    return [(a, l, c) for a, l, c in ARMS_ORDER if a in arms]


def line_style_for(arm_id: str) -> tuple[str, str]:
    ls = "--" if arm_id.startswith("spark") else "-"
    if "omlx" in arm_id:
        marker = "D"
    elif "sglang" in arm_id:
        marker = "^"
    elif arm_id.startswith("spark"):
        marker = "s"
    else:
        marker = "o"
    return ls, marker


def add_shared_legend(fig, arm_list: list[tuple[str, str, str]], ncol: int = 4):
    handles = [mpatches.Patch(color=c, label=l) for _, l, c in arm_list]
    return fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=min(ncol, len(handles)),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.3,
    )


def repel_positions(values: list[float], min_gap: float, lo: float) -> list[float]:
    if not values:
        return []
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    placed = [0.0] * len(values)
    last = lo - min_gap
    for idx, val in indexed:
        y = max(val, last + min_gap)
        placed[idx] = y
        last = y
    return placed


def chart_headline(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), layout="constrained")
    fig.suptitle("Qwen4-35B-A3B True 8-Bit SpecBench: M5 Ultra (TF vs oMLX) vs DGX Spark (TF vs SGLang)")

    # Left: Horizontal bars for crisp readability across up to 11 arms
    y = np.arange(len(arm_list))
    vals = [summary["specbench_greedy"][a]["overall"]["mean_decode_tok_s"] for a, _, _ in arm_list]
    speedups = [summary["specbench_greedy"][a]["overall"].get("speedup_vs_host_plain", 1.0) for a, _, _ in arm_list]
    colors = [c for _, _, c in arm_list]
    labels = [l for _, l, _ in arm_list]

    bars = ax1.barh(y, vals, color=colors, height=0.66, edgecolor="#1E293B", linewidth=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.28)
    ax1.set_xlabel("Mean single-stream decode (tok/s)")
    ax1.set_title("SpecBench Greedy Decode (n=32)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.grid(axis="y", visible=False)
    for b, v, sp in zip(bars, vals, speedups):
        ax1.annotate(
            f"{v:.1f} ({sp:.2f}x)",
            xy=(v, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
        )

    # Right: Concurrency scaling c=1,4,8 with repelled end labels
    cs = [1, 4, 8]
    cx = np.arange(len(cs))
    c8_vals = []
    max_c = 0.0
    for arm_id, label, color in arm_list:
        ys = [summary["concurrency"][arm_id][str(c)]["aggregate_decode_tok_s"] for c in cs]
        max_c = max(max_c, max(ys))
        ls, marker = line_style_for(arm_id)
        ax2.plot(cx, ys, color=color, linestyle=ls, marker=marker, linewidth=2.1, markersize=5.8)
        c8_vals.append((arm_id, color, ys[-1]))

    placed_y = repel_positions([v[2] for v in c8_vals], min_gap=max_c * 0.055, lo=max_c * 0.05)
    for (arm_id, color, orig_y), py in zip(c8_vals, placed_y):
        if abs(py - orig_y) > 2.0:
            ax2.plot([2.03, 2.08], [orig_y, py], color=color, linewidth=0.8, alpha=0.6)
        ax2.annotate(
            f"{orig_y:.1f}",
            xy=(2.0, py),
            xytext=(12, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=7.8,
            color=color,
            fontweight="bold",
        )

    ax2.set_xticks(cx)
    ax2.set_xticklabels(["c = 1", "c = 4", "c = 8"])
    ax2.set_xlim(-0.12, 2.42)
    ax2.set_ylim(0, max(max_c * 1.15, max(placed_y) * 1.08))
    ax2.set_ylabel("Aggregate decode throughput (tok/s)")
    ax2.set_title("Multi-Stream Concurrency Scaling (8 Coding Prompts)")

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "headline.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_specbench_suites(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.4), sharey=True, layout="constrained")
    fig.suptitle("SpecBench Greedy Decode Throughput by Task Suite (Mean Decode tok/s)")

    y = np.arange(len(arm_list))
    colors = [c for _, _, c in arm_list]
    labels = [l for _, l, _ in arm_list]

    for ax, (sid, sname) in zip(axes, SUITES_ORDER):
        vals = [summary["specbench_greedy"][a]["by_suite"][sid]["mean_decode_tok_s"] for a, _, _ in arm_list]
        bars = ax.barh(y, vals, color=colors, height=0.66, edgecolor="#1E293B", linewidth=0.5)
        ax.set_xlim(0, max(vals) * 1.24)
        ax.set_xlabel("Mean decode (tok/s)")
        ax.set_title(sname)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)
        for b, v in zip(bars, vals):
            ax.annotate(
                f"{v:.1f}",
                xy=(v, b.get_y() + b.get_height() / 2),
                xytext=(4, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.8,
            )

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    axes[0].invert_yaxis()

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "specbench_suites.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_speculation_acceptance(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    drafted_with_tpr = [
        (a, l, c)
        for a, l, c in arm_list
        if not a.endswith("-plain")
        and summary["specbench_greedy"][a]["overall"].get("mean_tokens_per_round") is not None
    ]
    scatter_arms = [
        (a, l, c)
        for a, l, c in arm_list
        if summary["specbench_greedy"][a]["overall"].get("mean_tokens_per_round") is not None
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), layout="constrained")
    fig.suptitle("Speculative Decoding Acceptance vs Effective Speedup (MTP & DFlash2)")

    base_x = np.arange(len(SUITES_ORDER))
    n_d = max(1, len(drafted_with_tpr))
    width = 0.80 / n_d
    max_tpr = 1.0
    for i, (arm_id, label, color) in enumerate(drafted_with_tpr):
        offset = (i - (n_d - 1) / 2.0) * width
        ys = [
            summary["specbench_greedy"][arm_id]["by_suite"][sid]["mean_tokens_per_round"] or 1.0
            for sid, _ in SUITES_ORDER
        ]
        max_tpr = max(max_tpr, max(ys))
        rects = ax1.bar(base_x + offset, ys, width=width * 0.90, color=color, edgecolor="#1E293B", linewidth=0.5)
        for r, v in zip(rects, ys):
            ax1.annotate(
                f"{v:.2f}",
                xy=(r.get_x() + r.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.6,
                rotation=90 if n_d >= 5 else 0,
            )

    ax1.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax1.set_xticks(base_x)
    ax1.set_xticklabels([s for _, s in SUITES_ORDER], fontsize=9.5)
    ax1.set_ylabel("Mean emitted tokens per round")
    ax1.set_ylim(0, max_tpr * (1.28 if n_d >= 5 else 1.22))
    ax1.set_title("Acceptance Yield (Tokens / Forward Round)")

    max_x, max_y = 1.2, 10.0
    for arm_id, label, color in scatter_arms:
        rows = [r for r in arms[arm_id]["specbench_greedy"] if r.get("tokens_per_round") is not None]
        if not rows:
            continue
        xs = [r["tokens_per_round"] for r in rows]
        ys = [eff_decode_tps(r) or 0.0 for r in rows]
        max_x = max(max_x, max(xs))
        max_y = max(max_y, max(ys))
        _, marker = line_style_for(arm_id)
        ax2.scatter(xs, ys, color=color, marker=marker, s=34, alpha=0.80, edgecolors="#1E293B", linewidths=0.4)

    ax2.set_xlim(0.92, max_x * 1.08)
    ax2.set_ylim(0, max_y * 1.14)
    ax2.set_xlabel("Tokens per round (emitted / rounds)")
    ax2.set_ylabel("Decode speed (tok/s)")
    ax2.set_title("Per-Prompt Decode vs Acceptance (32 Greedy Prompts)")

    add_shared_legend(fig, scatter_arms, ncol=4)
    fig.savefig(CHARTS / "speculation_acceptance.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_concurrency_scaling(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.4, 5.2), layout="constrained")
    fig.suptitle("Concurrency Sweep (c = 1, 4, 8): Throughput, Per-Stream Speed & Latency")

    cs = [1, 4, 8]
    cx = np.arange(len(cs))

    max_agg, max_per, max_ttft = 0.0, 0.0, 0.0
    for arm_id, label, color in arm_list:
        cd = summary["concurrency"][arm_id]
        aggs = [cd[str(c)]["aggregate_decode_tok_s"] for c in cs]
        pers = [cd[str(c)]["mean_per_stream_tok_s"] or 0.0 for c in cs]
        ttft_m = [cd[str(c)]["mean_ttft_s"] for c in cs]
        ttft_p95 = [cd[str(c)]["p95_ttft_s"] for c in cs]
        max_agg = max(max_agg, max(aggs))
        max_per = max(max_per, max(pers))
        max_ttft = max(max_ttft, max(ttft_p95))

        ls, marker = line_style_for(arm_id)
        ax1.plot(cx, aggs, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.2)
        ax2.plot(cx, pers, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.2)
        ax3.plot(cx, ttft_m, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.2)
        ax3.plot(cx, ttft_p95, color=color, linestyle=":", marker="^", linewidth=1.2, markersize=4.2, alpha=0.68)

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
    ax3.set_title("Mean TTFT (solid/dash) & P95 (dotted)")

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "concurrency_scaling.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_prefill_and_ttft(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6), layout="constrained")
    fig.suptitle("Cold Prefill Scaling & Long-Context Decode Stability (Pass 2, Warm Kernels)")

    hints = [2048, 8192, 32768]
    labels = ["1,969 tok\n(2K bucket)", "7,334 tok\n(8K bucket)", "27,859 tok\n(32K bucket)"]
    bx = np.arange(len(hints))
    n_a = len(arm_list)
    width = 0.84 / n_a

    max_pf, max_dec = 0.0, 0.0
    for i, (arm_id, label, color) in enumerate(arm_list):
        offset = (i - (n_a - 1) / 2.0) * width
        pf_vals = [summary["prefill"][arm_id][f"p2_{h}"]["prefill_tok_s"] or 0.0 for h in hints]
        dec_vals = [summary["prefill"][arm_id][f"p2_{h}"]["decode_tok_s"] or 0.0 for h in hints]
        max_pf = max(max_pf, max(pf_vals))
        max_dec = max(max_dec, max(dec_vals))

        r1 = ax1.bar(bx + offset, pf_vals, width=width * 0.90, color=color, edgecolor="#1E293B", linewidth=0.45)
        for r, v in zip(r1, pf_vals):
            ax1.annotate(
                f"{v/1000:.1f}k",
                xy=(r.get_x() + r.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

        ls, marker = line_style_for(arm_id)
        ax2.plot(bx, dec_vals, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=5.8)

    ax1.set_xticks(bx)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("Effective prefill throughput (prompt tok/s)")
    ax1.set_ylim(0, max_pf * 1.24)
    ax1.set_title("Cold Prefill Speed (Pass 2)")

    ax2.set_xticks(bx)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylabel("Post-prefill decode (tok/s)")
    ax2.set_ylim(0, max_dec * 1.16)
    ax2.set_title("Decode Speed After Cold Prefill (128 Output Tokens)")

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "prefill_and_ttft.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_sampling_greedy_vs_card(summary: dict, arms: dict[str, dict]):
    arm_list = active_arms(arms)
    drafted_arms = [
        (a, l, c)
        for a, l, c in arm_list
        if not a.endswith("-plain")
        and summary["specbench_card_matched"][a]["greedy_16"].get("mean_tokens_per_round") is not None
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), layout="constrained")
    fig.suptitle("Matched 16-Prompt Subset: Greedy (T=0) vs Model-Card Sampling (T=1.0, top_p=0.95)")

    y1 = np.arange(len(arm_list))
    h = 0.38
    g_dec = [summary["specbench_card_matched"][a]["greedy_16"]["mean_decode_tok_s"] for a, _, _ in arm_list]
    c_dec = [summary["specbench_card_matched"][a]["card_16"]["mean_decode_tok_s"] for a, _, _ in arm_list]
    colors1 = [c for _, _, c in arm_list]

    b1 = ax1.barh(y1 - h / 2, g_dec, height=h, color=colors1, edgecolor="#1E293B", linewidth=0.55)
    b2 = ax1.barh(y1 + h / 2, c_dec, height=h, color=colors1, edgecolor="#1E293B", linewidth=0.55, hatch="//", alpha=0.72)
    for b, v in list(zip(b1, g_dec)) + list(zip(b2, c_dec)):
        ax1.annotate(
            f"{v:.1f}",
            xy=(v, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.6,
        )
    ax1.set_yticks(y1)
    ax1.set_yticklabels([l for _, l, _ in arm_list], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean decode throughput (tok/s)")
    ax1.set_xlim(0, max(g_dec + c_dec) * 1.20)
    ax1.set_title("Decode Throughput (Solid = Greedy, Hatched = T=1.0)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.grid(axis="y", visible=False)

    y2 = np.arange(len(drafted_arms))
    g_tpr = [summary["specbench_card_matched"][a]["greedy_16"]["mean_tokens_per_round"] for a, _, _ in drafted_arms]
    c_tpr = [summary["specbench_card_matched"][a]["card_16"]["mean_tokens_per_round"] for a, _, _ in drafted_arms]
    colors2 = [c for _, _, c in drafted_arms]

    d1 = ax2.barh(y2 - h / 2, g_tpr, height=h, color=colors2, edgecolor="#1E293B", linewidth=0.55)
    d2 = ax2.barh(y2 + h / 2, c_tpr, height=h, color=colors2, edgecolor="#1E293B", linewidth=0.55, hatch="//", alpha=0.72)
    for b, v in list(zip(d1, g_tpr)) + list(zip(d2, c_tpr)):
        ax2.annotate(
            f"{v:.2f}",
            xy=(v, b.get_y() + b.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=7.8,
        )
    ax2.axvline(1.0, color="#64748B", linestyle=":", linewidth=1.2)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([l for _, l, _ in drafted_arms], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean emitted tokens per round")
    ax2.set_xlim(0, max(g_tpr + c_tpr) * 1.22)
    ax2.set_title("Acceptance Yield Under Sampling vs Greedy")
    ax2.grid(axis="x", alpha=0.25)
    ax2.grid(axis="y", visible=False)

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "sampling_greedy_vs_card.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_specbench_prompt_distribution(summary: dict, arms: dict[str, dict]):
    """Per-prompt decode tok/s distribution (32 greedy SpecBench prompts) by suite and arm."""
    arm_list = active_arms(arms)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 6.4), sharey=True, layout="constrained")
    fig.suptitle("SpecBench Greedy Per-Prompt Decode Throughput Distribution (tok/s, higher is better)")

    y = np.arange(len(arm_list))
    rng = np.random.default_rng(1234)  # fixed seed: jitter is reproducible
    for ax, (sid, sname) in zip(axes, SUITES_ORDER):
        per_arm = []
        for a, _, _ in arm_list:
            vals = [eff_decode_tps(r) for r in arms[a]["specbench_greedy"] if r["suite"] == sid]
            per_arm.append([v for v in vals if v is not None])
        xmax = max(max(v) for v in per_arm if v)
        for i, ((a, _, c), vals) in enumerate(zip(arm_list, per_arm)):
            if not vals:
                continue
            ax.boxplot(
                [vals],
                positions=[i],
                orientation="horizontal",
                widths=0.62,
                whis=(0, 100),
                showfliers=False,
                patch_artist=True,
                boxprops=dict(facecolor=c, alpha=0.28, edgecolor=c, linewidth=1.2),
                medianprops=dict(color=c, linewidth=2.4),
                whiskerprops=dict(color=c, linewidth=1.1),
                capprops=dict(color=c, linewidth=1.1),
            )
            jitter = rng.uniform(-0.2, 0.2, size=len(vals))
            ax.scatter(vals, i + jitter, s=11, color=c, edgecolor="white", linewidth=0.4, zorder=3)
            peak = max(vals)
            ax.annotate(
                f"{peak:.0f}",
                xy=(peak, i),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=7.8,
                color="#1E293B",
            )
        ax.set_xlim(0, xmax * 1.16)
        ax.set_xlabel("Per-prompt decode (tok/s)")
        ax.set_title(sname)
        ax.grid(axis="x", alpha=0.25)
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([l for _, l, _ in arm_list], fontsize=8.8)
    axes[0].invert_yaxis()
    leg = add_shared_legend(fig, arm_list, ncol=4)
    leg.set_title(
        "Box = IQR, thick line = median, whiskers = min to max, dots = individual prompts, number = prompt peak (tok/s)",
        prop={"size": 8.6},
    )
    fig.savefig(CHARTS / "specbench_prompt_distribution.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def chart_latency_ttft_itl(summary: dict, arms: dict[str, dict]):
    """Single-stream SpecBench TTFT (mean, p95) beside SSE ITL p50 and effective ms per token."""
    arm_list = active_arms(arms)
    g = summary["specbench_greedy"]
    fig, (ax_t, ax_i) = plt.subplots(1, 2, figsize=(13.0, 6.2), sharey=True, layout="constrained")
    fig.suptitle("Single-Stream SpecBench Latency (n=32 greedy prompts, c=1, lower is better)")

    y = np.arange(len(arm_list))
    h = 0.38
    colors = [c for _, _, c in arm_list]

    t_mean = [g[a]["overall"]["mean_ttft_s"] * 1000.0 for a, _, _ in arm_list]
    t_p95 = [g[a]["overall"]["p95_ttft_s"] * 1000.0 for a, _, _ in arm_list]
    ax_t.barh(y - h / 2, t_mean, height=h, color=colors, edgecolor="#1E293B", linewidth=0.5)
    ax_t.barh(y + h / 2, t_p95, height=h, color=colors, alpha=0.45, hatch="///", edgecolor="#1E293B", linewidth=0.5)
    for yy, v in zip(y - h / 2, t_mean):
        ax_t.annotate(f"{v:.0f}", xy=(v, yy), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7.8)
    for yy, v in zip(y + h / 2, t_p95):
        ax_t.annotate(f"{v:.0f}", xy=(v, yy), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7.8, color="#475569")
    ax_t.set_xlim(0, max(t_p95) * 1.15)
    ax_t.set_xlabel("Time to first token (ms)")
    ax_t.set_title("TTFT: mean (solid) and p95 (hatched)")
    ax_t.grid(axis="x", alpha=0.25)
    ax_t.grid(axis="y", visible=False)
    ax_t.legend(
        handles=[
            mpatches.Patch(facecolor="#94A3B8", edgecolor="#1E293B", label="Mean TTFT"),
            mpatches.Patch(facecolor="#94A3B8", alpha=0.45, hatch="///", edgecolor="#1E293B", label="p95 TTFT"),
        ],
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    itl = [g[a]["overall"]["mean_itl_p50_ms"] for a, _, _ in arm_list]
    per_tok = [1000.0 / g[a]["overall"]["mean_decode_tok_s"] for a, _, _ in arm_list]
    is_chunked = ["omlx" in a for a, _, _ in arm_list]
    bars = ax_i.barh(y - h / 2, itl, height=h, color=colors, edgecolor="#1E293B", linewidth=0.5)
    for b, chunked in zip(bars, is_chunked):
        if chunked:
            b.set_hatch("xx")
            b.set_alpha(0.55)
    ax_i.barh(y + h / 2, per_tok, height=h, color="#334155", alpha=0.75, edgecolor="#1E293B", linewidth=0.5)
    for yy, v, (a, _, _), chunked in zip(y - h / 2, itl, arm_list, is_chunked):
        label = f"{v:.1f}"
        if chunked:
            tok_per_flush = v * g[a]["overall"]["mean_decode_tok_s"] / 1000.0
            label += f"  SSE flush, ~{tok_per_flush:.0f} tok/chunk"
        ax_i.annotate(label, xy=(v, yy), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7.8)
    for yy, v in zip(y + h / 2, per_tok):
        ax_i.annotate(f"{v:.1f}", xy=(v, yy), xytext=(3, 0), textcoords="offset points", ha="left", va="center", fontsize=7.8, color="#334155")
    ax_i.set_xlim(0, max(itl) * 1.75)
    ax_i.set_xlabel("Milliseconds")
    ax_i.set_title("SSE ITL p50 vs effective ms per token")
    ax_i.grid(axis="x", alpha=0.25)
    ax_i.grid(axis="y", visible=False)
    ax_i.legend(
        handles=[
            mpatches.Patch(facecolor="#94A3B8", edgecolor="#1E293B", label="SSE ITL p50 (one round or chunk)"),
            mpatches.Patch(facecolor="#94A3B8", alpha=0.55, hatch="xx", edgecolor="#1E293B", label="oMLX: chunk flush cadence, not decode"),
            mpatches.Patch(facecolor="#334155", alpha=0.75, edgecolor="#1E293B", label="1000 / mean decode tok/s"),
        ],
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
    )

    ax_t.set_yticks(y)
    ax_t.set_yticklabels([l for _, l, _ in arm_list], fontsize=8.8)
    ax_t.invert_yaxis()

    add_shared_legend(fig, arm_list, ncol=4)
    fig.savefig(CHARTS / "latency_ttft_itl.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


ARM_COLOR = {arm_id: color for arm_id, _, color in ARMS_ORDER}


def chart_draft_token_sweep_comparison(summary: dict):
    ds = summary["draft_sweeps"]
    sw = ds["sweeps"]
    refs = ds["adaptive_references"]
    rc = {
        "font.size": 11.0, "axes.titlesize": 12.5, "axes.labelsize": 11.0,
        "xtick.labelsize": 10.0, "ytick.labelsize": 10.0, "legend.fontsize": 9.5, "figure.titlesize": 14.5,
    }
    with plt.rc_context(rc):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.5, 5.9), layout="constrained")
        fig.suptitle("Qwen4-35B-A3B draft-token sweep: mean decode, 32 SpecBench greedy prompts, c=1")

        def curve(ax, sweep_id, color, marker, ls, label, label_pos):
            pts = sw[sweep_id]["points"]
            xs = [p["draft_n"] for p in pts]
            ys = [p["overall"]["mean_decode_tok_s"] for p in pts]
            ax.plot(xs, ys, color=color, marker=marker, ls=ls, lw=2.4, ms=7.5, mec="white", mew=1.2,
                    zorder=4, label=label)
            for p, x, y in zip(pts, xs, ys):
                if x == 0:
                    continue
                dx, dy, ha, va = label_pos.get(x, (0, 8, "center", "bottom"))
                ax.annotate(f"{y:.1f}", xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=9.0, color=color, fontweight="bold", zorder=5)
            return xs, ys

        def ref_line(ax, y, color, text, x_text, ha, label):
            ax.axhline(y, color=color, ls="--", lw=1.5, alpha=0.9, zorder=2, label=label)
            ax.annotate(text, xy=(x_text, y), xytext=(0, 3), textcoords="offset points", ha=ha, va="bottom",
                        fontsize=9.0, color=color,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=3)

        # Left: M5 Ultra
        omlx = ARM_COLOR["m5u-omlx-oq8-mtp"]
        xs, ys = curve(ax_l, "m5u_omlx_mtp", omlx, "D", "-", "oMLX MTP, fixed depth N",
                       {1: (8, -4, "left", "top"), 3: (8, 2, "left", "bottom"), 4: (8, 0, "left", "center"),
                        6: (0, -9, "center", "top")})
        ax_l.annotate(f"Plain {ys[0]:.1f}", xy=(0, ys[0]), xytext=(8, -2), textcoords="offset points",
                      ha="left", va="top", fontsize=9.0, color="#334155")
        r = refs["m5u"]
        ref_line(ax_l, r["omlx_adaptive_mtp"]["mean_decode_tok_s"], "#3F6212",
                 f"oMLX adaptive MTP {r['omlx_adaptive_mtp']['mean_decode_tok_s']:.1f}", 6.9, "right",
                 "oMLX adaptive MTP (default)")
        ref_line(ax_l, r["tf_metal_adaptive_mtp"]["mean_decode_tok_s"], ARM_COLOR["m5u-oq8-mtp"],
                 f"TF Metal adaptive MTP {r['tf_metal_adaptive_mtp']['mean_decode_tok_s']:.1f}", -0.35, "left",
                 "TensorFold Metal adaptive MTP")
        ref_line(ax_l, r["tf_metal_dflash2"]["mean_decode_tok_s"], ARM_COLOR["m5u-oq8-dflash2"],
                 f"TF Metal DFlash2 {r['tf_metal_dflash2']['mean_decode_tok_s']:.1f}", -0.35, "left",
                 "TensorFold Metal DFlash2")
        ax_l.set_xlim(-0.45, 7.0)
        ax_l.set_ylim(100, 245)
        ax_l.set_xticks([0, 1, 2, 3, 4, 6])
        ax_l.set_xlabel("MTP draft depth N (0 = Plain)")
        ax_l.set_ylabel("Mean decode (tok/s, higher is better)")
        ax_l.set_title("M5 Ultra: oMLX v0.8.5 MTP depth sweep")

        # Right: DGX Spark
        nextn = ARM_COLOR["spark-sglang-fp8-mtp"]
        dfl = ARM_COLOR["spark-sglang-fp8-dflash2"]
        curve(ax_r, "spark_sglang_nextn", nextn, "^", "-", "SGLang NEXTN MTP, N steps",
              {1: (0, 8, "center", "bottom"), 2: (2, -9, "center", "top"), 3: (0, -9, "center", "top"),
               4: (0, -9, "center", "top"), 6: (0, 8, "center", "bottom")})
        xs_d, ys_d = curve(ax_r, "spark_sglang_dflash2", dfl, "s", "--", "SGLang DFlash2, B-1 drafts",
                           {1: (8, -3, "left", "top"), 3: (-6, 6, "right", "bottom"),
                            5: (0, -9, "center", "top"), 7: (0, -9, "center", "top")})
        ax_r.annotate(f"Plain {ys_d[0]:.1f}", xy=(0, ys_d[0]), xytext=(8, -2), textcoords="offset points",
                      ha="left", va="top", fontsize=9.0, color="#334155")
        r = refs["spark"]
        ref_line(ax_r, r["tf_cuda_dflash2"]["mean_decode_tok_s"], ARM_COLOR["spark-fp8-dflash2"],
                 f"TF CUDA DFlash2 {r['tf_cuda_dflash2']['mean_decode_tok_s']:.1f}", -0.35, "left",
                 "TensorFold CUDA DFlash2")
        ref_line(ax_r, r["tf_cuda_adaptive_mtp"]["mean_decode_tok_s"], ARM_COLOR["spark-fp8-mtp"],
                 f"TF CUDA adaptive MTP {r['tf_cuda_adaptive_mtp']['mean_decode_tok_s']:.1f}", -0.35, "left",
                 "TensorFold CUDA adaptive MTP")
        failed = ", ".join(f["label"] for f in sw["spark_sglang_dflash2"]["failed_points"])
        ax_r.text(0.98, 0.03, f"DFlash2 {failed}: startup failed\nat --mem-fraction-static 0.68",
                  transform=ax_r.transAxes, ha="right", va="bottom", fontsize=9.0, color="#475569",
                  bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#CBD5E1"))
        ax_r.set_xlim(-0.45, 7.6)
        ax_r.set_ylim(20, 82)
        ax_r.set_xticks(range(0, 8))
        ax_r.set_xlabel("Drafted tokens per round (NEXTN N, DFlash2 B-1)")
        ax_r.set_ylabel("Mean decode (tok/s, higher is better)")
        ax_r.set_title("DGX Spark: SGLang PR #55182 sweeps")

        for ax in (ax_l, ax_r):
            ax.grid(axis="x", visible=False)
        handles, labels = [], []
        for ax in (ax_l, ax_r):
            h, l = ax.get_legend_handles_labels()
            handles += h
            labels += l
        fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=True, facecolor="white",
                   edgecolor="#CBD5E1", title="TensorFold draft depth is adaptive and not user-tunable, so it "
                   "appears as dashed reference lines", title_fontsize=9.5)
        fig.savefig(CHARTS / "draft_token_sweep_comparison.png", dpi=180, bbox_inches="tight", facecolor="white")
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
    chart_specbench_prompt_distribution(summary, arms)
    chart_latency_ttft_itl(summary, arms)
    chart_draft_token_sweep_comparison(summary)
    print(f"Generated summary_tables.json and 9 charts for {len(arms)} arm(s): {[a for a, _, _ in active_arms(arms)]}")


if __name__ == "__main__":
    main()
