#!/usr/bin/env python3
"""Benchmark Inkling-2-Mini-HI2-3.5bpw across CUDA 12.6, volta-forever, and nvdriver via tensorfold run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

DEFAULT_MODEL = "/mnt/llm-models/Inkling-2-Mini-HI2-3.5bpw"
DEFAULT_BIN = "/srv/bench/TensorFold/zig-out/bin/tensorfold"


def max_temp_c() -> float:
    m = 0
    therm_dir = Path("/sys/devices/virtual/thermal")
    if therm_dir.exists():
        for p in therm_dir.iterdir():
            if p.name.startswith("thermal_zone") and (p / "temp").exists():
                try:
                    v = int((p / "temp").read_text().strip())
                    if v > m:
                        m = v
                except Exception:
                    pass
    return round(m / 1000.0, 1)


def make_env(stack: str, di4: int = 0) -> dict:
    e = os.environ.copy()
    for k in (
        "LD_AUDIT",
        "VF_CAPABILITY",
        "VF_CUBLAS_BF16_TC",
        "VF_CUBLAS_BF16_SKINNY",
        "NVDRIVER_CUDA_WC",
        "NVDRIVER_L1_MEMBAR",
    ):
        e.pop(k, None)
    if stack == "stock":
        e["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.6/lib64:/usr/lib/aarch64-linux-gnu/nvidia"
    elif stack == "vf":
        e["LD_LIBRARY_PATH"] = (
            "/opt/volta-forever/lib:/opt/volta-forever/forward/bf16tc:"
            "/opt/volta-forever/forward:/usr/local/cuda-12.6/lib64:"
            "/usr/lib/aarch64-linux-gnu/nvidia"
        )
        e["VF_CUBLAS_BF16_TC"] = "1"
        e["VF_CUBLAS_BF16_SKINNY"] = "1"
    elif stack == "nvdrv":
        e["LD_LIBRARY_PATH"] = "/opt/nvdriver-gv11b/cuda-shim"
    else:
        raise ValueError(f"Unknown stack: {stack}")
    e["TF_XAVIER_DENSE_I4"] = str(di4)
    return e


def make_prompts(model_dir: str, out_dir: Path) -> dict[str, tuple[Path, int]]:
    tok_data = json.loads((Path(model_dir) / "tokenizer.json").read_text())
    vocab = tok_data["model"]["vocab"]
    merges: dict[tuple[str, str], int] = {}
    for rank, m in enumerate(tok_data["model"]["merges"]):
        a, b = m.split(" ", 1) if isinstance(m, str) else (m[0], m[1])
        merges[(a, b)] = rank

    def bpe(piece: str) -> list[int]:
        syms = list(piece)
        while len(syms) > 1:
            best = None
            for i in range(len(syms) - 1):
                r = merges.get((syms[i], syms[i + 1]))
                if r is not None and (best is None or r < best[0]):
                    best = (r, syms[i], syms[i + 1])
            if best is None:
                break
            _, a, b = best
            out, i = [], 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            syms = out
        return [vocab[s] for s in syms if s in vocab]

    def encode(text: str) -> list[int]:
        toks: list[int] = []
        text = text.replace(" ", "\u0120").replace("\n", "\u010a")
        for ch in re.findall(r"\u0120?[^\u0120\u010a]+|\u010a+|\u0120+", text):
            toks.extend(bpe(ch))
        return toks

    base_text = (
        "Write a clean, well-structured explanation of how FlashAttention tiling "
        "reduces HBM traffic using online softmax rescaling, followed by a Python "
        "example of blockwise matrix multiplication.\n\n"
    )
    ha_text = (
        "```python\ndef fibonacci(n: int) -> list[int]:\n"
        '    """Return the first n Fibonacci numbers iteratively."""\n'
        "    out = []\n"
        "    a, b = 0, 1\n"
        "    for i in range(n):\n"
        "        out.append(a)\n"
        "        a, b = b, a + b\n"
        "    return out\n\n"
        'for i in range(1, 21):\n'
        '    print(f"fib({i}) = {fibonacci(i)}")\n\n'
        "# Now implement iterative merge_sort(arr: list[int]) -> list[int]:\n"
        "def merge_sort(arr: list[int]) -> list[int]:\n"
    )
    p1024 = encode(base_text * 35)[:1024]
    ha_ids = encode(ha_text)
    specs = {
        "pp1024": p1024,
        "pp2048": (p1024 * 2)[:2048],
        "pp4096": (p1024 * 4)[:4096],
        "pp8192": (p1024 * 8)[:8192],
        "pp16384": (p1024 * 16)[:16384],
        "ha": ha_ids,
    }
    paths: dict[str, tuple[Path, int]] = {}
    for name, arr in specs.items():
        p = out_dir / f"{name}.ids"
        p.write_text(json.dumps(arr))
        paths[name] = (p, len(arr))
    return paths


def run_cli(bin_path: str, model_dir: str, stack: str, di4: int, pfile: Path, max_tokens: int, nodrafts: bool, rpt: Path) -> dict:
    if max_temp_c() >= 75.0:
        raise RuntimeError(f"Thermal abort: {max_temp_c()} C >= 75.0 C")
    cmd = [
        bin_path,
        "run",
        model_dir,
        "--tokens-file",
        str(pfile),
        "--max-tokens",
        str(max_tokens),
        "--context",
        "262144",
        "--ignore-eos",
        "--temperature",
        "0",
        "--report",
        str(rpt),
    ]
    if nodrafts:
        cmd.append("--no-drafts")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=make_env(stack, di4), capture_output=True, text=True, timeout=600)
    wall = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"FAIL ink2 {stack} i4={di4} nodrafts={nodrafts} rc={p.returncode}:\n{p.stderr[-800:]}")
    d = json.loads(rpt.read_text())
    apr = (d["accepted"] / d["rounds"]) if d["rounds"] else 0.0
    return {
        "prompt_tokens": d["prompt_tokens"],
        "generated_tokens": d["generated_tokens"],
        "pp_tps": round(d["prompt_tokens_per_second"], 2),
        "dec_tps": round(d["decode_tokens_per_second"], 2),
        "itl_ms": round(d["itl_ms"], 2),
        "rounds": d["rounds"],
        "drafted": d["drafted"],
        "accepted": d["accepted"],
        "apr": round(apr, 2),
        "sha": d["token_sha256"],
        "wall_s": round(wall, 2),
        "temp_c": max_temp_c(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=DEFAULT_BIN)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--stacks", default="stock,vf,nvdrv")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stacks = args.stacks.split(",")
    work = Path(tempfile.mkdtemp(prefix="ink2_bench_"))
    try:
        paths = make_prompts(args.model, work)
        cold_sizes = ["pp1024", "pp2048", "pp4096", "pp8192", "pp16384"]
        decode_cases = [
            (0, "pp1024", "plain", True),
            (0, "pp1024", "dspark", False),
            (0, "ha", "plain", True),
            (0, "ha", "dspark", False),
            (0, "pp16384", "plain", True),
            (0, "pp16384", "dspark", False),
            (1, "pp1024", "plain", True),
            (1, "ha", "plain", True),
            (1, "pp16384", "plain", True),
        ]
        out: dict = {"model": "Inkling-2-Mini-HI2-3.5bpw", "cold_prefill": {}, "decode": {}, "ld_debug_nvdrv_libcuda": []}

        for s in stacks:
            out["cold_prefill"][s] = {}
            for cname in cold_sizes:
                reps = 1 if cname == "pp16384" else 2
                runs = []
                for rep in range(reps):
                    r = run_cli(args.bin, args.model, s, 0, paths[cname][0], 32, True, work / f"{s}_cold_{cname}_{rep}.json")
                    runs.append(r)
                toks = cname[2:]
                out["cold_prefill"][s][toks] = {
                    "target_tokens": int(toks),
                    "prompt_tokens": runs[0]["prompt_tokens"],
                    "pp_tps_med": round(statistics.median(x["pp_tps"] for x in runs), 2),
                    "ttft_ms_med": round(statistics.median(1000.0 * x["prompt_tokens"] / x["pp_tps"] for x in runs), 1),
                    "dec_tps_med": round(statistics.median(x["dec_tps"] for x in runs), 2),
                    "sha": runs[0]["sha"],
                    "runs": runs,
                }
                print(f"[ink2 cold] {s:5s} {toks:5s}: pp={out['cold_prefill'][s][toks]['pp_tps_med']:6.2f} ttft={out['cold_prefill'][s][toks]['ttft_ms_med']:7.1f}ms sha={runs[0]['sha'][:12]}", flush=True)

            out["decode"][s] = []
            for di4, case, mode, nodrafts in decode_cases:
                r = run_cli(args.bin, args.model, s, di4, paths[case][0], 128, nodrafts, work / f"{s}_i4{di4}_{case}_{mode}.json")
                r.update({"stack": s, "i4": di4, "case": case, "mode": mode})
                out["decode"][s].append(r)
                print(
                    f"[ink2 dec ] {s:5s} i4={di4} {case:7s} {mode:6s} | pp={r['pp_tps']:6.2f} dec={r['dec_tps']:5.2f} "
                    f"itl={r['itl_ms']:6.2f}ms acc={r['accepted']}/{r['drafted']} ({r['apr']:.2f}/rd) sha={r['sha'][:12]} {r['temp_c']}C",
                    flush=True,
                )

        if "nvdrv" in stacks:
            env = make_env("nvdrv", 0)
            env["LD_DEBUG"] = "libs"
            toks_file = work / "ld1.json"
            toks_file.write_text("[1, 2]\n")
            p = subprocess.run(
                [args.bin, "run", args.model, "--tokens-file", str(toks_file), "--max-tokens", "1", "--no-drafts", "--temperature", "0"],
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            lines = [l.strip() for l in p.stderr.splitlines() if "libcuda" in l.lower() or "libnvdriver" in l.lower()]
            out["ld_debug_nvdrv_libcuda"] = lines[:20]

        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"Wrote {args.out}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
