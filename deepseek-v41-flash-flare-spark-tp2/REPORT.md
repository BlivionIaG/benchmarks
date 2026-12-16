# DeepSeek-V4.1-Flash 2.35 bpw on 2x DGX Spark: baseline core vs tuned FLARE TP2

> **Model** `DeepSeek-V4.1-Flash-1017` TrellisMX 2.35 bpw · **Hardware** 2× NVIDIA DGX Spark (GB10, 128 GiB, dual-200GbE CX-7 RoCE) · **Engine** FLARE SM121 TP=2 · **Measured** 2026-12-13 baseline / 2026-12-16 tuned

## TL;DR

[![Tuned SM121 FLARE TP2 reaches 59.8 tok/s SpecBench and 268.9 tok/s at c=16](charts/headline.png)](charts/headline.png)

- **Multi-user serving:** Tuned SM121 core reaches 268.9 tok/s at c=16 (128K context) and at least 12.3 GiB available RAM per Spark.
- **Single-stream coding:** Tuned MTP N=7 adaptive hits 59.8 tok/s on SpecBench (+14.4%), beating baseline single-stream N=4 fixed (55.2 tok/s).
- **Long documents:** Tuned LIL Bench cold prefill peaks at 6,262 tok/s at 128K; baseline extended needle holds 5,539 tok/s at 945K with 7/7 recall.

| Dimension | Config | Measured | Baseline | Delta |
|---|---|---|---|---|
| SpecBench mean (32 prompts) | Tuned core, MTP N=7 adaptive | **59.8 tok/s** | 52.3 tok/s | +14.4% |
| BetterBench combined (c=1) | Tuned core, MTP N=7 adaptive | **61.0 tok/s** | 54.2 tok/s | +12.6% |
| LIL Bench decode, c=8 at 128K | Tuned core, MTP N=7 adaptive | **175.2 tok/s** | 155.1 tok/s | +12.9% |
| LIL Bench decode, c=16 at 128K | Tuned core, MTP N=7 adaptive | **268.9 tok/s** | 225.9 tok/s | +19.0% |
| LIL Bench prefill, 128K | Tuned core, MTP N=7 adaptive | **6,262 tok/s** | 6,034 tok/s | +3.8% |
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

LocalInferenceLab published `DeepSeek-V4.1-Flash-1017` TrellisMX 2.35 bpw (`QAD-v5`) as an SM120 `gb202` core. We extracted its raw weights and re-exported native SM121 TP=2 cores with `ignition` (`--expert-scale-compression csf`, `--mla-compute-mode bf16`, `--max-concurrency 16`, `--prefill-chunk-size 8192`, `--mtp-draft-tokens 7`). Every HTTP benchmark ran on `spark-2` loopback (`127.0.0.1:8000`) to exclude LAN jitter. Baseline measurements are from 2026-12-13; tuned measurements were repeated on 2026-12-16 after host recovery with the same core and flags. Data: `results/serve_rank0.log`, `results/flare_inspect.txt`.

| Parameter | Baseline core (2026-12-13) | Tuned core (2026-12-16) |
|---|---|---|
| Hardware | 2× NVIDIA DGX Spark (GB10, 119.63 GiB visible RAM) | Same |
| Interconnect | Switchless dual-rail 200GbE ConnectX-7 RoCE | Same |
| Loaded model per GPU | 93.61 GiB (112 CUDA graphs) | 99.95 GiB |
| Shared KV cache per GPU | 13.33 GiB (16,006,144 tokens) | 3.50 GiB (4,194,304 tokens) |
| Engram NVMe table (188.8 GiB) | 8 workers, 1 GiB row cache | 8 workers, 2.9 GiB RAM scales, 4 GiB row cache |
| Max context and concurrency | 1,048,576 tokens, 16 slots | 1,048,576 tokens, 16 slots |

<details markdown="1"><summary>Pinned commits, patches, export and serve commands, and smoke receipt</summary>

- Recipe repo: [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`549be50`).
- OS and driver: Ubuntu 24.04.4 LTS, Linux `7.0.0-1027-nvidia`, NVIDIA driver `580.196.07`.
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
- Pre-run smoke test ([`results/smoke_tp2.json`](results/smoke_tp2.json)): text `"Paris"` (0.531 s), vision 448×448 `"Red"` (0.809 s), vision 512×512 `"Blue"` (0.588 s), tool call `get_weather` (`finish_reason=tool_calls`, 0.977 s).

</details>

## 2. Single stream decode

BetterBench ran 20 measured passes after 3 warmups per category on the tuned core at default MTP N=7 adaptive (160/160 completed, zero errors). Combined score weights `code` 0.30, `reasoning` 0.20, `prose` 0.15, `json` 0.15, `file_edit` 0.10, and `summarization` 0.10. The 2026-12-13 baseline run is preserved in [`results/betterbench_baseline_tp2_mtp7_adaptive.json`](results/betterbench_baseline_tp2_mtp7_adaptive.json). Data: [`results/betterbench_tp2_mtp7_adaptive.json`](results/betterbench_tp2_mtp7_adaptive.json), [`results/summary_tables.json`](results/summary_tables.json).

| Category | Decode med (tok/s) | Decode mean (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | Truncated (`max_tokens`) | Never reached answer | TTFA p50 (ms) |
|---|---|---|---|---|---|---|---|
| json | **77.7** | 77.6 | 277.9 | 286.4† | 10/20 | 5/20 | 1,433.5 |
| math | 75.9 | 74.5 | 260.4 | 292.6† | 5/20 | 5/20 | 1,909.4 |
| file_edit | 68.4 | 71.1 | 295.4 | 304.4† | 13/20 | 13/20 | 2,120.4 |
| summarization | 65.4 | 65.6 | 296.3 | 302.8† | 7/20 | 2/20 | 1,509.8 |
| code | 62.4 | 64.9 | 274.6 | 283.5† | 15/20 | 9/20 | 5,553.7 |
| chat | 51.5 | 51.4 | 289.6 | 411.8† | 20/20 | 20/20 | — |
| reasoning | 50.2 | 49.6 | 276.7 | 298.8† | 15/20 | 11/20 | 1,262.9 |
| prose | 47.8 | 49.0 | 274.0 | 291.9† | 15/20 | 14/20 | 3,331.9 |
| **combined** | **61.0** | — | 281.1 | — | 100/160 (63%) | 79/160 | — |

† BetterBench flags percentiles with fewer samples than `n · tail >= 5` at 20 passes.

Structured outputs (`json`, `math`, `file_edit`) decode 43 to 63% faster than free-form `prose` because predictable tokens accept more drafted steps. Short-prompt TTFT stays between 260 and 296 ms across categories (stream update p99 is 61.2 ms), and 100 of 160 runs hit `max_tokens` inside long reasoning blocks; 79 never reached an answer (details in [`results/betterbench_tp2_mtp7_adaptive.log`](results/betterbench_tp2_mtp7_adaptive.log)).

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

LIL Bench `1.7.1` (`standard/1`, commit `13ffdf5`) measured 30 s sustained decode cells (`max_tokens=2048`, loop guard enabled) on the tuned core across `C = 1, 8, 16` and `0K, 64K, 128K` context, plus sustained cold prefill (6,230 tok/s at 32K and 6,262 tok/s at 128K). All 11 cells passed with `throttle_verdict: ok` and zero PCIe replays. Data: [`results/lil_bench_standard_opt.json`](results/lil_bench_standard_opt.json); baseline: [`results/lil_bench_standard.json`](results/lil_bench_standard.json).

| Context | C=1 agg / user (tok/s) | C=1 acc len | C=8 agg / user (tok/s) | C=8 acc len | C=16 agg / user (tok/s) | C=16 acc len |
|---|---|---|---|---|---|---|
| 0K | 47.8 / 47.8 | 2.21 | 169.7 / 21.2 | 2.20 | 257.1 / 16.1 | 2.30 |
| 64K | 43.9 / 43.9 | 2.04 | 180.4 / 22.5 | 2.15 | 264.6 / 16.5 | 2.24 |
| 128K | **50.0** / 50.0 | 2.37 | 175.2 / 21.9 | 2.18 | **268.9** / 16.8 | 2.21 |

Sustained decode holds 47.8 to 50.0 tok/s at C=1 and 169.7 to 268.9 aggregate tok/s at C=8 to C=16 across contexts. Accepted tokens per step vary from 2.04 to 2.37 without a monotonic trend across context.

[![Per-request decode and TTFT latency across concurrency c=1 to c=16](charts/concurrency_latency.png)](charts/concurrency_latency.png)

Short-burst concurrency sweeps (BetterBench 48 req/level `c=1..8` on the tuned core and an extended `max_tokens=256` coding sweep `c=1..16`, `cached_tokens=0`, from the 2026-12-13 baseline) show queuing TTFT alongside aggregate scaling. Data: [`results/summary_tables.json`](results/summary_tables.json).

| Concurrency | BB agg (tok/s) | BB per-req med | BB TTFT p50 / p99 (ms) | Ext agg (tok/s) | Ext per-req med | Ext TTFT p50 / p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 57.8 | 65.2 | 276 / 438† | 49.3 | 54.7 | 337 / 413 |
| 2 | 83.4 | 49.2 | 426 / 554† | 63.8 | 35.8 | 545 / 766 |
| 4 | 110.8 | 36.5 | 562 / 1,130† | 87.4 | 24.6 | 866 / 2,177 |
| 8 | **143.2** | 23.6 | 747 / 2,931† | 105.8 | 21.5 | 1,692 / 5,223 |
| 12 | — | — | — | 127.9 | 15.6 | 2,621 / 5,433 |
| 16 | — | — | — | **150.3** | 13.2 | 3,240 / 5,788 |

BetterBench burst aggregate decode climbs from 57.8 tok/s at c=1 to 143.2 tok/s at c=8 (2.48× c=1) with zero timeouts; the baseline extended sweep reaches 150.3 tok/s at c=16 (3.05× c=1). Longer sustained generations in LIL Bench reach higher aggregate throughput (257.1 to 268.9 tok/s at c=16) because prompt prefill takes a smaller share of wall time.

## 5. Cold prefill and needle recall

[![Cold prefill throughput and TTFT from 1.5K to 945K tokens](charts/prefill_and_longctx.png)](charts/prefill_and_longctx.png)

BetterBench measured 8 cold runs per depth from 1.5K to 47.0K actual tokens on the tuned core, and the baseline-core extended needle suite measured unique cold prompts (`NEEDLE-${target}-BRAVO-7391`) from 4.0K to 944.8K actual tokens. Data: [`results/summary_tables.json`](results/summary_tables.json).

| Actual prompt tokens | Suite | Cold prefill (tok/s) | Cold TTFT (s) | Needle recall |
|---|---|---|---|---|
| 1,526 | BetterBench tuned (n=8) | 2,654 | 0.57 | — |
| 3,960 | Extended needle baseline | 4,306 | 0.92 | PASS |
| 5,944 | BetterBench tuned (n=8) | 4,451 | 1.33 | — |
| 11,838 | BetterBench tuned (n=8) | 5,057 | 2.34 | — |
| 15,656 | Extended needle baseline | 5,720 | 2.74 | PASS |
| 23,579 | BetterBench tuned (n=8) | 5,687 | 4.15 | — |
| 47,016 | BetterBench tuned (n=8) | 6,143 | 7.65 | — |
| 62,397 | Extended needle baseline | 6,050 | 10.31 | PASS |
| 124,747 | Extended needle baseline | **6,096** | 20.46 | PASS |
| 249,447 | Extended needle baseline | 6,008 | 41.52 | PASS |
| 498,847 | Extended needle baseline | 5,852 | 85.24 | PASS |
| 944,757 | Extended needle baseline | 5,539 | 170.57 | PASS |

Tuned BetterBench prefill rises from 2,654 tok/s at 1.5K to 6,143 tok/s at 47K; LIL Bench sustains 6,230 and 6,262 tok/s at 32K and 128K. The 2026-12-13 baseline extended needle suite peaks at 6,096 tok/s at 125K and holds 5,539 tok/s (90.9% of peak) at 945K with 7/7 verbatim needle recall. Native vision passed 4/4 synthetic checks (`red_448`, `blue_512`, `red_1024`, `checker_512`) in 0.67 to 2.54 s wall time ([`results/specbench_mtp7_adaptive.json`](results/specbench_mtp7_adaptive.json)).

## 6. SM121 core optimization comparison

[![Baseline vs tuned SM121 core across LIL Bench decode and SpecBench N=7](charts/optimization_ab.png)](charts/optimization_ab.png)

The tuned SM121 TP=2 core (`gb10-tp2-202612140320`) was re-exported on 2026-12-14 with `hyperflare-recipes` PR #406 (compressed sparse MLA `extend` mode for verify/decode and fused MXFP8 `WO` epilogue), `flashinfer` PR #497 (`b12x` compressed sparse MLA prefill planning and split-lagged mHC norm), and runtime Engram tuning (`--embedding-table-resident-scales`, `--embedding-table-cache-size 4GiB`, `--kv-cache-limit 4194304`). The tuned measurements below were repeated on 2026-12-16 after host recovery with the same core and serve flags. Because all three changes landed together without per-feature profiling, the individual share of each optimization is not isolated. Data: [`results/lil_bench_standard_opt.json`](results/lil_bench_standard_opt.json), [`results/specbench_opt_n7.json`](results/specbench_opt_n7.json).

### LIL Bench sustained prefill

| Prompt length | Baseline (tok/s) | Tuned (tok/s) | Speedup | Baseline TTFT (s) | Tuned TTFT (s) |
|---|---:|---:|---:|---:|---:|
| 32K | 5,964 | 6,230 | +4.5% | 5.49 | 5.26 |
| 128K | 6,034 | **6,262** | +3.8% | 21.72 | 20.93 |

### LIL Bench sustained decode

| Concurrency | Context | Baseline agg (tok/s) | Tuned agg (tok/s) | Speedup | Baseline TTFT p50 (ms) | Tuned TTFT p50 (ms) |
|---|---|---:|---:|---:|---:|---:|
| C=1 | 0K | 40.3 | 47.8 | +18.6% | 273 | 264 |
| C=1 | 64K | 43.7 | 43.9 | +0.3% | 92 | 94 |
| C=1 | 128K | 44.8 | 50.0 | +11.7% | 104 | 103 |
| C=8 | 0K | 149.6 | 169.7 | +13.4% | 2,083 | 222 |
| C=8 | 64K | 155.3 | 180.4 | +16.1% | 456 | 379 |
| C=8 | 128K | 155.1 | 175.2 | +12.9% | 722 | 604 |
| C=16 | 0K | 221.1 | 257.1 | +16.3% | 830 | 241 |
| C=16 | 64K | 232.8 | 264.6 | +13.7% | 876 | 613 |
| C=16 | 128K | 225.9 | **268.9** | **+19.0%** | 1,076 | 633 |

### SpecBench MTP N=7 adaptive (32 prompts)

| Suite | Prompts | Baseline mean (tok/s) | Tuned mean (tok/s) | Speedup | Baseline TTFT p50 (ms) | Tuned TTFT p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Coding | 12 | 50.5 | 57.1 | +13.2% | 375 | 356 |
| LiveCodeBench | 12 | 54.1 | **63.0** | +16.5% | 359 | 351 |
| Knowledge Work | 8 | 52.4 | 59.1 | +12.8% | 967 | 888 |
| Overall mean | 32 | 52.3 | 59.8 | +14.4% | — | — |

Every measured cell improved on the tuned core, with zero PCIe replays, zero failed cells, and `throttle_verdict: ok`. Multi-user TTFT p50 at 0K dropped from 2,083 ms to 222 ms at C=8 and from 830 ms to 241 ms at C=16.

### Follow-up experiments not adopted (2026-12-15)

A re-export with `hyperflare-recipes` PR #414, FlashInfer `9c1dd0ac`, and default autotune effort scored 57.3 tok/s on SpecBench N=7 adaptive against 59.8 in the 2026-12-16 rerun. Its LIL Bench prefill dropped to 5,968 and 5,942 tok/s against 6,230 and 6,262 in this report, and decode was mixed. Passing `--mtp-adaptive-verification-alpha 0.7` on the 2026-12-14 core lifted SpecBench to 61.0 tok/s, but LIL Bench requests using the 8,192-token prefill chunk failed twice with `tensor-parallel graph completion deadline expired` and forced a service restart. Both changes were reverted; the 2026-12-14 core remains deployed.

## 7. Gates, caveats, and dual Spark telemetry

The unmodified BetterBench run was published to Launch80 ([launch80.com/a/71546ee8-2436-4ea7-8f28-27987cfd17ac](https://launch80.com/a/71546ee8-2436-4ea7-8f28-27987cfd17ac)) using `L80 1.4.1`. `L80 verify check` returned `not verifiable yet: fix the failed checks and publish a new run` ([`results/l80_verify_check.log`](results/l80_verify_check.log)).

- Launch80 `cold_cache` returned `FAIL` because FLARE's prefix tree matched `cached_tokens=1` (BOS token 0) on 216 requests. `run_class`, `phases`, `requests`, `version`, `notes`, and `provenance` passed; `truncation` and `sample_gate` warned.
- Exported cores fix `temperature=1`, `top_p=1`, and `top_k=-1` while honoring request `seed`; BetterBench sampling flags return HTTP 200.
- Non-speculative `N=0` decode graphs are not captured unless exported with `--include-no-mtp`, so the sweep baselines against fixed `N=1`.
- FLARE commits multiple speculated tokens per SSE event, so 13 of 160 BetterBench runs triggered `chunk_token_mismatch` and stream latency reflects update gaps rather than per-token ITL.
- Two sampler-instrumented BetterBench attempts hit a RoCE collective timeout in the 64K prefill phase after single-stream; systemd restarted both units.
- Reported scores come from a clean run without concurrent GPU sampling; telemetry below covers the 22.8-minute single-stream/prefill load of an instrumented attempt.

[![Dual-Spark GB10 temperature and power during 22.8-minute BetterBench load](charts/telemetry_and_footprint.png)](charts/telemetry_and_footprint.png)

Both Sparks were polled every 5 s across the 22.8-minute single-stream/prefill load of a sampler-instrumented BetterBench attempt (271 samples/node, [`results/gpu_samples_betterbench_rank0.csv`](results/gpu_samples_betterbench_rank0.csv) and [`results/gpu_samples_betterbench_rank1.csv`](results/gpu_samples_betterbench_rank1.csv)).

| Node | Role | GPU util med | Temp med / max (°C) | Power med / max (W) | Min MemAvailable (GiB) | Host load1 med / max |
|---|---|---|---|---|---|---|
| `spark-2` | Rank 0 (HTTP + CX7) | 96.0% | 79.0 / 87.0 | 64.4 / 82.3 | 12.32 | 3.66 / 4.80 |
| `spark-1` | Rank 1 (peer) | 96.0% | 85.0 / 88.0 | 69.1 / 80.5 | 13.13 | 3.79 / 4.66 |

Both GB10s ran at 96.0% median GPU utilization, 64.4 W and 69.1 W median power, and peaked below 90 °C with at least 12.32 GiB `MemAvailable`.

## 8. Reproducibility

- Build and deploy stack: [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`scripts/spark-flare.sh`, `scripts/extract.py`, `patches/`).
- Smoke check: [`scripts/smoke.py`](scripts/smoke.py).
- BetterBench: `uvx --from git+https://github.com/GGZ14/BetterBench@f72bb9011a83 betterbench run --endpoint http://127.0.0.1:8000/v1 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --max-model-len 1048576 --no-html` (reported run without concurrent GPU sampling; [`scripts/gpu_sampler.py`](scripts/gpu_sampler.py) was used for the instrumented telemetry attempt in §7).
- SpecBench sweep: [`scripts/run_mtp_sweep.sh`](scripts/run_mtp_sweep.sh) and [`scripts/bench_flare_specbench.py`](scripts/bench_flare_specbench.py) on [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) ([`merveenoyan/specbench`](https://github.com/merveenoyan/specbench)).
- LIL Bench: `python3 -m lil_bench run --profile standard --url http://127.0.0.1:8000 --server-log <startup.log> --no-upload --no-p2pmark` ([`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench), `13ffdf5`).
- Sanitize and render: [`scripts/sanitize_results.py`](scripts/sanitize_results.py), then `uv run --with matplotlib --with numpy python scripts/make_charts.py` to regenerate [`results/summary_tables.json`](results/summary_tables.json) and all seven PNGs in [`charts/`](charts/headline.png).
- Licensing: scripts MIT; reports, datasets, charts, and results CC BY 4.0 ([repository index](../README.md)).
