# DeepSeek-V4.1-Flash 2.35 bpw on 2x DGX Spark: baseline core vs tuned FLARE TP2

> **Model** `DeepSeek-V4.1-Flash-1017` TrellisMX 2.35 bpw · **Hardware** 2× NVIDIA DGX Spark (GB10, 128 GiB, dual-200GbE CX-7 RoCE) · **Engine** FLARE SM121 TP=2 · **Measured** 2026-12-13 / 2026-12-14

## TL;DR

[![Tuned SM121 FLARE TP2 reaches 58.3 tok/s SpecBench and 260.0 tok/s at c=16](charts/headline.png)](charts/headline.png)

- **Multi-user serving:** Tuned SM121 core reaches 260.0 tok/s at c=16 (128K context) and 10 to 13 GiB free RAM per Spark.
- **Single-stream coding:** Tuned MTP N=7 adaptive hits 58.3 tok/s on SpecBench (+11.4%), beating baseline single-stream N=4 fixed (55.2 tok/s).
- **Long documents:** Cold prefill peaks at 6,411 tok/s at 128K and holds 5,539 tok/s at 945K with 7/7 needle recall.

| Dimension | Config | Measured | Baseline | Delta |
|---|---|---|---|---|
| SpecBench mean (32 prompts) | Tuned core, MTP N=7 adaptive | **58.3 tok/s** | 52.3 tok/s | +11.4% |
| BetterBench combined (c=1) | Baseline core, MTP N=7 adaptive | 54.2 tok/s | — | — |
| LIL Bench decode, c=8 at 128K | Tuned core, MTP N=7 adaptive | **175.0 tok/s** | 155.1 tok/s | +12.8% |
| LIL Bench decode, c=16 at 128K | Tuned core, MTP N=7 adaptive | **260.0 tok/s** | 225.9 tok/s | +15.1% |
| LIL Bench prefill, 128K | Tuned core, MTP N=7 adaptive | **6,411 tok/s** | 6,034 tok/s | +6.2% |
| Needle recall, 945K tokens | Baseline core, MTP N=7 adaptive | 5,539 tok/s (7/7) | — | — |

---

## Contents

1. [Environment and artifacts](#1-environment-and-artifacts)
2. [Single stream decode](#2-single-stream-decode)
3. [Speculative draft depth sweep](#3-speculative-draft-depth-sweep)
4. [Concurrency and context matrix](#4-concurrency-and-context-matrix)
5. [Cold prefill and needle recall](#5-cold-prefill-and-needle-recall)
6. [SM121 core optimization comparison](#6-sm121-core-optimization-comparison)
7. [Gates, caveats, and dual Spark telemetry](#7-gates-caveats-and-dual-spark-telemetry)
8. [Reproducibility](#8-reproducibility)

---

## 1. Environment and artifacts

LocalInferenceLab published `DeepSeek-V4.1-Flash-1017` TrellisMX 2.35 bpw (`QAD-v5`) as an SM120 `gb202` core. We extracted its raw weights and re-exported native SM121 TP=2 cores with `ignition` (`--expert-scale-compression csf`, `--mla-compute-mode bf16`, `--max-concurrency 16`, `--prefill-chunk-size 8192`, `--mtp-draft-tokens 7`). Every HTTP benchmark ran on `spark-2` loopback (`127.0.0.1:8000`) to exclude LAN jitter. Data: `results/serve_rank0.log`, `results/flare_inspect.txt`.

| Parameter | Baseline core (2026-12-13) | Tuned core (2026-12-14) |
|---|---|---|
| Hardware | 2× NVIDIA DGX Spark (GB10, 119.63 GiB visible RAM) | Same |
| Interconnect | Switchless dual-rail 200GbE ConnectX-7 RoCE | Same |
| Loaded model per GPU | 93.61 GiB (112 CUDA graphs) | 102.03 GiB |
| Shared KV cache per GPU | 13.33 GiB (16,006,144 tokens) | 3.50 GiB (4,194,304 tokens) |
| Engram NVMe table (188.8 GiB) | 8 workers, 1 GiB row cache | 8 workers, 2.9 GiB RAM scales, 4 GiB row cache |
| Max context and concurrency | 1,048,576 tokens, 16 slots | 1,048,576 tokens, 16 slots |

<details markdown="1"><summary>Pinned commits, patches, export and serve commands, and smoke receipt</summary>

- Recipe repo: [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`549be50`).
- OS and driver: Ubuntu 24.04.4 LTS, Linux `6.17.0-1032-nvidia`, NVIDIA driver `580.173.02`.
- BetterBench: `v0.6.1` commit `f72bb9011a83` (same pin as `L80 1.4.1`), corpus `v1.0`, 3 warmup + 20 measured passes across 8 categories, concurrency `c=1,2,4,8` (48 req/level), prefill 2K to 64K (8 runs/depth).
- Export command (from [`results/flare_inspect.txt`](results/flare_inspect.txt)):
```bash
ignition export ds41-lil235-extracted --ranks 2 \
  --max-concurrency 16 --prefill-chunk-size 8192 \
  --mtp-draft-tokens 7 --speculative-token-capacity 128 --speculative-graph-budget 64 \
  --image-concurrency 4 --expert-scale-compression csf --mla-compute-mode bf16 \
  --autotune-effort default
```
- Tuned serve commands (rank 0 on `spark-2`, rank 1 on `spark-1`):
```bash
# Rank 0 (spark-2)
flare run "$CORE" --rank 0 --rendezvous "$CX7_IP:29800" --host 0.0.0.0 --port 8000 \
  --no-advertise --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --embedding-table-storage disk --embedding-table-workers 8 \
  --embedding-table-resident-scales --embedding-table-cache-size 4GiB \
  --kv-cache-limit 4194304
# Rank 1 (spark-1)
flare run --rank 1 --rendezvous "$CX7_IP:29800" \
  --embedding-table-storage disk --embedding-table-workers 8 \
  --embedding-table-resident-scales --embedding-table-cache-size 4GiB \
  --kv-cache-limit 4194304
```
- Pre-run smoke test ([`results/smoke_tp2.json`](results/smoke_tp2.json)): text `"Paris"` (0.703 s), vision 448×448 `"Red"` (0.735 s), vision 512×512 `"Blue"` (0.650 s), tool call `get_weather` (`finish_reason=tool_calls`, 1.088 s).

</details>

## 2. Single stream decode

BetterBench ran 20 measured passes after 3 warmups per category on the baseline core at default MTP N=7 adaptive (160/160 completed, zero errors). Combined score weights `code` 0.30, `reasoning` 0.20, `prose` 0.15, `json` 0.15, `file_edit` 0.10, and `summarization` 0.10. Data: [`results/betterbench_tp2_mtp7_adaptive.json`](results/betterbench_tp2_mtp7_adaptive.json), [`results/summary_tables.json`](results/summary_tables.json).

| Category | Decode med (tok/s) | Decode mean (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | Truncated (`max_tokens`) | Never reached answer | TTFA p50 (ms) |
|---|---|---|---|---|---|---|---|
| math | **65.8** | 65.5 | 281.9 | 320.1† | 9/20 | 5/20 | 2,360.3 |
| json | 65.7 | 66.0 | 304.0 | 316.7† | 9/20 | 5/20 | 1,728.8 |
| file_edit | 62.9 | 64.4 | 321.2 | 328.8† | 12/20 | 11/20 | 2,490.7 |
| summarization | 56.3 | 57.2 | 321.0 | 327.0† | 3/20 | 1/20 | 1,578.6 |
| code | 55.5 | 57.3 | 300.0 | 312.5† | 16/20 | 6/20 | 5,897.9 |
| chat | 45.5 | 46.3 | 317.3 | 334.0† | 20/20 | 18/20 | — |
| reasoning | 45.4 | 46.6 | 302.7 | 315.2† | 16/20 | 11/20 | 2,638.5 |
| prose | 44.4 | 44.8 | 296.5 | 313.8† | 16/20 | 15/20 | 5,169.3 |
| **combined** | **54.2** | — | 305.6 | — | 101/160 (63%) | 72/160 | — |

† BetterBench flags percentiles with fewer samples than `n · tail >= 5` at 20 passes.

Structured outputs (`math`, `json`, `file_edit`) decode 44 to 48% faster than free-form `prose` because predictable tokens accept more drafted steps. Short-prompt TTFT stays between 282 and 321 ms across categories (stream update p99 is 66.8 ms), and 101 of 160 runs hit `max_tokens` inside long reasoning blocks (details in [`results/betterbench_tp2_mtp7_adaptive.log`](results/betterbench_tp2_mtp7_adaptive.log)).

## 3. Speculative draft depth sweep

[![SpecBench throughput and acceptance across fixed N=1 to 7 and N=7 adaptive](charts/specbench_mtp_sweep.png)](charts/specbench_mtp_sweep.png)

We swept fixed draft depth `N = 1, 2, 3, 4, 5, 7` (`--max-concurrency 1 --mtp-draft-tokens N --no-mtp-adaptive-verification`) plus default `N=7` adaptive (`--max-concurrency 16`) on the baseline core across [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json): 12 coding, 12 LiveCodeBench, and 8 Knowledge Work prompts (`max_tokens=512`, `cached_tokens=0` on every request). Data: `results/specbench_mtp*.json`, [`results/summary_tables.json`](results/summary_tables.json).

| Arm | Overall mean (tok/s) | Ratio vs N=1 | Coding (tok/s / acc) | LiveCodeBench (tok/s / acc) | Knowledge Work (tok/s / acc) |
|---|---|---|---|---|---|
| `mtp1_fixed` (N=1) | 41.35 | 1.00× | 40.68 / 73.9% | 42.03 / 79.9% | 41.32 / 80.0% |
| `mtp2_fixed` (N=2) | 48.95 | 1.18× | 48.13 / 62.2% | 49.90 / 67.4% | 48.76 / 68.2% |
| `mtp3_fixed` (N=3) | 54.07 | 1.31× | 53.43 / 53.3% | 54.28 / 56.9% | **54.73** / 61.1% |
| `mtp4_fixed` (N=4) | **55.18** | 1.33× | 55.31 / 57.1% | 56.05 / 58.3% | 53.68 / 58.9% |
| `mtp5_fixed` (N=5) | 53.19 | 1.29× | 51.77 / 50.9% | 54.23 / 51.7% | 53.75 / 60.3% |
| `mtp7_fixed` (N=7) | 54.20 | 1.31× | 53.69 / 54.0% | 54.58 / 54.5% | 54.40 / 60.2% |
| `mtp7_adaptive` (c<=16) | 52.32 | 1.27× | 50.46 / 48.5% | 54.12 / 45.1% | 52.41 / 52.2% |

Single-stream speed peaks at fixed N=4 on coding and LiveCodeBench (+33.4% over N=1) and at N=3 on Knowledge Work. Beyond N=4, lower acceptance and wider verification steps cut net speed, while default `mtp7_adaptive` trades 5.2% single-stream speed to keep 16 concurrent slots active.

## 4. Concurrency and context matrix

[![LIL Bench sustained decode across 0K, 64K, and 128K context at C=1, C=8, and C=16](charts/lil_bench_matrix.png)](charts/lil_bench_matrix.png)

LIL Bench `1.7.1` (`standard/1`, commit `13ffdf5`) measured 30 s sustained decode cells (`max_tokens=2048`, loop guard enabled) on the baseline core across `C = 1, 8, 16` and `0K, 64K, 128K` context, plus sustained cold prefill (5,964 tok/s at 32K and 6,034 tok/s at 128K). All 11 cells passed with `throttle_verdict: ok` and zero PCIe replays. Data: [`results/lil_bench_standard.json`](results/lil_bench_standard.json).

| Context | C=1 agg / user (tok/s) | C=1 acc len | C=8 agg / user (tok/s) | C=8 acc len | C=16 agg / user (tok/s) | C=16 acc len |
|---|---|---|---|---|---|---|
| 0K | 40.3 / 40.3 | 2.00 | 149.6 / 18.7 | 2.18 | 221.1 / 13.8 | 2.23 |
| 64K | 43.7 / 43.7 | 2.18 | **155.3** / 19.4 | 2.28 | **232.8** / 14.6 | 2.32 |
| 128K | **44.8** / 44.8 | 2.26 | 155.1 / 19.4 | 2.17 | 225.9 / 14.1 | 2.41 |

Sustained decode does not drop between 0K and 128K context. Longer prompts coincide with higher accepted tokens per step (2.00 to 2.23 at 0K vs 2.26 to 2.41 at 128K), which may explain the slight throughput rise at 64K and 128K.

[![Per-request decode and TTFT latency across concurrency c=1 to c=16](charts/concurrency_latency.png)](charts/concurrency_latency.png)

Short-burst concurrency sweeps (BetterBench 48 req/level `c=1..8` and an extended `max_tokens=256` coding sweep `c=1..16`, `cached_tokens=0`) show queuing TTFT alongside aggregate scaling. Data: [`results/summary_tables.json`](results/summary_tables.json).

| Concurrency | BB agg (tok/s) | BB per-req med | BB TTFT p50 / p99 (ms) | Ext agg (tok/s) | Ext per-req med | Ext TTFT p50 / p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 52.3 | 59.2 | 289 / 571† | 49.3 | 54.7 | 337 / 413 |
| 2 | 73.4 | 43.8 | 446 / 915† | 63.8 | 35.8 | 545 / 766 |
| 4 | 97.9 | 30.7 | 601 / 1,729† | 87.4 | 24.6 | 866 / 2,177 |
| 8 | **125.0** | 21.9 | 760 / 4,438† | 105.8 | 21.5 | 1,692 / 5,223 |
| 12 | — | — | — | 127.9 | 15.6 | 2,621 / 5,433 |
| 16 | — | — | — | **150.3** | 13.2 | 3,240 / 5,788 |

Aggregate burst decode climbs monotonically to 150.3 tok/s at c=16 (3.05× c=1) with zero timeouts. Longer sustained generations in LIL Bench reach higher aggregate throughput (221.1 to 232.8 tok/s at c=16) because prompt prefill takes a smaller share of wall time.

## 5. Cold prefill and needle recall

[![Cold prefill throughput and TTFT from 1.5K to 945K tokens](charts/prefill_and_longctx.png)](charts/prefill_and_longctx.png)

BetterBench measured 8 cold runs per depth from 1.5K to 47.2K actual tokens, and the extended needle suite measured unique cold prompts (`NEEDLE-${target}-BRAVO-7391`) from 4.0K to 944.8K actual tokens on the baseline core. Data: [`results/summary_tables.json`](results/summary_tables.json).

| Actual prompt tokens | Suite | Cold prefill (tok/s) | Cold TTFT (s) | Needle recall |
|---|---|---|---|---|
| 1,528 | BetterBench (n=8) | 2,687 | 0.57 | — |
| 3,960 | Extended needle | 4,306 | 0.92 | PASS |
| 5,926 | BetterBench (n=8) | 4,318 | 1.37 | — |
| 11,827 | BetterBench (n=8) | 4,752 | 2.49 | — |
| 15,656 | Extended needle | 5,720 | 2.74 | PASS |
| 23,563 | BetterBench (n=8) | 5,313 | 4.45 | — |
| 47,158 | BetterBench (n=8) | 5,632 | 8.37 | — |
| 62,397 | Extended needle | 6,050 | 10.31 | PASS |
| 124,747 | Extended needle | **6,096** | 20.46 | PASS |
| 249,447 | Extended needle | 6,008 | 41.52 | PASS |
| 498,847 | Extended needle | 5,852 | 85.24 | PASS |
| 944,757 | Extended needle | 5,539 | 170.57 | PASS |

Prefill throughput rises above 16K tokens as 8,192-token chunks amortize fixed step overhead, peaks at 6,096 tok/s at 125K, and holds 5,539 tok/s (90.9% of peak) at 945K with 7/7 verbatim needle recall. Native vision passed 4/4 synthetic checks (`red_448`, `blue_512`, `red_1024`, `checker_512`) in 0.67 to 2.54 s wall time ([`results/specbench_mtp7_adaptive.json`](results/specbench_mtp7_adaptive.json)).

## 6. SM121 core optimization comparison

[![Baseline vs tuned SM121 core across LIL Bench decode and SpecBench N=7](charts/optimization_ab.png)](charts/optimization_ab.png)

On 2026-12-14 we re-exported the SM121 TP=2 core (`gb10-tp2-202612140320`) with `hyperflare-recipes` PR #406 (compressed sparse MLA `extend` mode for verify/decode and fused MXFP8 `WO` epilogue), `flashinfer` PR #497 (`b12x` compressed sparse MLA prefill planning and split-lagged mHC norm), and runtime Engram tuning (`--embedding-table-resident-scales`, `--embedding-table-cache-size 4GiB`, `--kv-cache-limit 4194304`). The tuned runtime kept 10 to 13 GiB available RAM per Spark under load. Because all three changes landed together without per-feature profiling, the individual share of each optimization is not isolated. Data: [`results/lil_bench_standard_opt.json`](results/lil_bench_standard_opt.json), [`results/specbench_opt_n7.json`](results/specbench_opt_n7.json).

### LIL Bench sustained prefill

| Prompt length | Baseline (tok/s) | Tuned (tok/s) | Speedup | Baseline TTFT (s) | Tuned TTFT (s) |
|---|---:|---:|---:|---:|---:|
| 32K | 5,964 | 6,321 | +6.0% | 5.49 | 5.18 |
| 128K | 6,034 | **6,411** | +6.2% | 21.72 | 20.44 |

### LIL Bench sustained decode

| Concurrency | Context | Baseline agg (tok/s) | Tuned agg (tok/s) | Speedup | Baseline TTFT p50 (ms) | Tuned TTFT p50 (ms) |
|---|---|---:|---:|---:|---:|---:|
| C=1 | 0K | 40.3 | 46.0 | +14.2% | 273 | 274 |
| C=1 | 64K | 43.7 | 45.6 | +4.1% | 92 | 87 |
| C=1 | 128K | 44.8 | 46.7 | +4.2% | 104 | 100 |
| C=8 | 0K | 149.6 | 170.5 | +14.0% | 2,083 | 219 |
| C=8 | 64K | 155.3 | 171.1 | +10.2% | 456 | 450 |
| C=8 | 128K | 155.1 | 175.0 | +12.8% | 722 | 653 |
| C=16 | 0K | 221.1 | 246.5 | +11.5% | 830 | 234 |
| C=16 | 64K | 232.8 | 256.0 | +10.0% | 876 | 422 |
| C=16 | 128K | 225.9 | **260.0** | **+15.1%** | 1,076 | 683 |

### SpecBench MTP N=7 adaptive (32 prompts)

| Suite | Prompts | Baseline mean (tok/s) | Tuned mean (tok/s) | Speedup | Baseline TTFT p50 (ms) | Tuned TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Coding | 12 | 50.5 | 58.0 | +15.0% | 375 | 354 |
| LiveCodeBench | 12 | 54.1 | **59.0** | +9.0% | 359 | 342 |
| Knowledge Work | 8 | 52.4 | 57.5 | +9.6% | 967 | 877 |
| Overall mean | 32 | 52.3 | 58.3 | +11.4% | — | — |

Every measured cell improved on the tuned core, with zero PCIe replays, zero failed cells, and `throttle_verdict: ok`. Multi-user TTFT p50 at 0K dropped from 2,083 ms to 219 ms at C=8 and from 830 ms to 234 ms at C=16.

### Follow-up experiments not adopted (2026-12-15)

A re-export with `hyperflare-recipes` PR #414, FlashInfer `9c1dd0ac`, and default autotune effort scored 57.3 tok/s on SpecBench N=7 adaptive against 58.3 on the 2026-12-14 core. Its LIL Bench prefill dropped to 5,968 and 5,942 tok/s from 6,321 and 6,411, and decode was mixed. Passing `--mtp-adaptive-verification-alpha 0.7` on the 2026-12-14 core lifted SpecBench to 61.0 tok/s, but LIL Bench requests using the 8,192-token prefill chunk failed twice with `tensor-parallel graph completion deadline expired` and forced a service restart. Both changes were reverted; the 2026-12-14 core remains deployed.

## 7. Gates, caveats, and dual Spark telemetry

The unmodified BetterBench run was published to Launch80 ([launch80.com/a/01215c38-6b3b-450e-8f72-f7044c99d799](https://launch80.com/a/01215c38-6b3b-450e-8f72-f7044c99d799)) using `L80 1.4.1`. `L80 verify check` returned `not verifiable yet: fix the failed checks and publish a new run` ([`results/l80_verify_check.log`](results/l80_verify_check.log)).

- Launch80 `cold_cache` returned `FAIL` because FLARE's prefix tree matched `cached_tokens=1` (BOS token 0) on all 392 requests. `run_class`, `phases`, `requests`, `version`, `notes`, and `provenance` passed; `truncation` and `sample_gate` warned.
- Exported cores fix `temperature=1`, `top_p=1`, and `top_k=-1` while honoring request `seed`; BetterBench sampling flags return HTTP 200.
- Non-speculative `N=0` decode graphs are not captured unless exported with `--include-no-mtp`, so the sweep baselines against fixed `N=1`.
- FLARE commits multiple speculated tokens per SSE event, so 14 of 160 BetterBench runs triggered `chunk_token_mismatch` and stream latency reflects update gaps rather than per-token ITL.

[![Dual-Spark GB10 temperature and power during 42-minute BetterBench run](charts/telemetry_and_footprint.png)](charts/telemetry_and_footprint.png)

Both Sparks were polled every 5 s across the 42-minute BetterBench run (502 samples/node, [`results/gpu_samples_betterbench_rank0.csv`](results/gpu_samples_betterbench_rank0.csv) and [`results/gpu_samples_betterbench_rank1.csv`](results/gpu_samples_betterbench_rank1.csv)).

| Node | Role | GPU util med | Temp med / max (°C) | Power med / max (W) | Min MemAvailable (GiB) | Host load1 med / max |
|---|---|---|---|---|---|---|
| `spark-2` | Rank 0 (HTTP + CX7) | 96.0% | 79.0 / 86.0 | 63.6 / 82.4 | 7.17 | 3.82 / 4.64 |
| `spark-1` | Rank 1 (peer) | 96.0% | 85.0 / 89.0 | 67.4 / 82.6 | 9.46 | 3.75 / 4.91 |

Both GB10s ran at 96.0% median GPU utilization, 63.6 W and 67.4 W median power, and peaked below 90 °C with at least 7.17 GiB `MemAvailable`.

## 8. Reproducibility

- Build and deploy stack: [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`scripts/spark-flare.sh`, `scripts/extract.py`, `patches/`).
- Smoke check: [`scripts/smoke.py`](scripts/smoke.py).
- BetterBench: `uvx --from git+https://github.com/GGZ14/BetterBench@f72bb9011a83 betterbench run --endpoint http://127.0.0.1:8000/v1 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --max-model-len 1048576` with [`scripts/gpu_sampler.py`](scripts/gpu_sampler.py).
- SpecBench sweep: [`scripts/run_mtp_sweep.sh`](scripts/run_mtp_sweep.sh) and [`scripts/bench_flare_specbench.py`](scripts/bench_flare_specbench.py) on [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) ([`merveenoyan/specbench`](https://github.com/merveenoyan/specbench)).
- LIL Bench: `python3 -m lil_bench run --profile standard --url http://127.0.0.1:8000 --server-log <startup.log> --no-upload --no-p2pmark` ([`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench), `13ffdf5`).
- Sanitize and render: [`scripts/sanitize_results.py`](scripts/sanitize_results.py), then `uv run --with matplotlib --with numpy python scripts/make_charts.py` to regenerate [`results/summary_tables.json`](results/summary_tables.json) and all seven PNGs in [`charts/`](charts/headline.png).
- Licensing: scripts MIT; reports, datasets, charts, and results CC BY 4.0 ([repository index](../README.md)).
