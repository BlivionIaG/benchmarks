# DeepSeek-V4.1-Flash TrellisMX 2.35 bpw on Two DGX Sparks with FLARE TP2

> **Model** `DeepSeek-V4.1-Flash-1017` LIL TrellisMX 2.35 bpw (QAD-v5) · **Hardware** 2× NVIDIA DGX Spark (GB10, 128 GiB, dual-200GbE ConnectX-7 RoCE) · **Engine** FLARE SM121 TP=2 · **Harnesses** BetterBench 0.6.1, SpecBench, LIL Bench 1.7.1 · **Measured** 2026-12-13 (baseline) / 2026-12-14 (optimized core)

## TL;DR

[![DeepSeek-V4.1-Flash TrellisMX 2.35 bpw on 2x DGX Spark: 54.2 tok/s BetterBench combined decode, 125.0 tok/s at c=8, 150.3 tok/s at c=16](charts/headline.png)](charts/headline.png)

- **Optimized SM121 core (2026-12-14, section 10):** Applying `hyperflare-recipes` PR #406 (compressed sparse MLA `extend` verify/decode mode + fused MXFP8 WO epilogue), `flashinfer` PR #497 (`b12x` compressed sparse MLA planning + split-lagged mHC norm), and `--embedding-table-resident-scales` (`4 GiB` row cache, `4.19M` KV tokens) raises **SpecBench N=7 adaptive to 58.3 tok/s (+11.4%)**, **LIL Bench C=16 @ 128K to 260.0 tok/s (+15.1%)**, and **128K prefill to 6,411 tok/s (+6.2%)**, while cutting C=8 @ 0K TTFT p50 from 2,083 ms to 219 ms (-89.5%) and keeping 10–13 GiB free RAM.
- **Baseline multi-user serving (2026-12-13):** Default MTP N=7 adaptive (`max-concurrency=16`, 16.0M KV tokens) delivers 54.2 tok/s BetterBench combined, 232.8 tok/s LIL Bench sustained at c=16 (64K ctx), and 55.2 tok/s single-stream SpecBench at fixed MTP N=4.
- **Need long-document prefill?** Cold prefill peaks at 6,411 tok/s at 128K (optimized LIL Bench) / 6,096 tok/s at 125K (baseline) and sustains 5,539 tok/s at 945K tokens (170.6 s TTFT) with 7/7 needle recall.
- **Need multimodal or tool use?** Native vision passes 4/4 synthetic checks (0.67–2.54 s wall) and OpenAI tool calling returns structured `tool_calls` in 1.09 s.

| Dimension | Configuration | Measured | Comparison |
|---|---|---|---|
| SpecBench single-stream mean (3 suites) | Optimized core, MTP N=7 adaptive | **58.3 tok/s** (+11.4% vs baseline N=7) | Baseline N=4 fixed: 55.2; N=7 adaptive: 52.3 |
| BetterBench single-stream combined | Baseline core, MTP N=7 adaptive | 54.2 tok/s | Peak cat: math 65.8, json 65.7 |
| Concurrency aggregate, c=8 (LIL Bench) | Optimized core, MTP N=7 adaptive | **175.0 tok/s** (128K, 21.9/user) | Baseline 128K: 155.1 (+12.8%); C8 @ 0K TTFT -89.5% |
| Concurrency aggregate, c=16 (LIL Bench 30 s) | Optimized core, MTP N=7 adaptive | **260.0 tok/s** (128K, 16.2/user) | Baseline 128K: 225.9 (+15.1%); 64K: 256.0; 0K: 246.5 |
| Cold prefill, 32K / 128K (LIL Bench) | Optimized core, MTP N=7 adaptive | **6,321 / 6,411 tok/s** (+6.0% / +6.2%) | Baseline: 5,964 / 6,034 tok/s |
| Cold prefill + needle, 945K tokens | Baseline core, MTP N=7 adaptive | 5,539 tok/s (170.6 s, 7/7 pass) | Peak at 125K: 6,096 tok/s (20.5 s) |
| Shared KV cache capacity | Optimized / Baseline | 4.19M tokens (3.5 GiB, 10–13 GiB RAM free) | Baseline: 16.0M tokens (13.3 GiB) |
| Launch80 verification check | Self-reported page | `FAIL cold_cache` (1 BOS token) | All other gates `ok` |

---

## Contents

1. [Bottom line](#1-bottom-line)
2. [Environment and pinned artifacts](#2-environment-and-pinned-artifacts)
3. [BetterBench single stream decode](#3-betterbench-single-stream-decode)
4. [SpecBench MTP draft token sweep](#4-specbench-mtp-draft-token-sweep)
5. [LIL Bench sustained concurrency and context matrix](#5-lil-bench-sustained-concurrency-and-context-matrix)
6. [Concurrency scaling](#6-concurrency-scaling)
7. [Cold prefill and long context needle recall](#7-cold-prefill-and-long-context-needle-recall)
8. [Dual Spark telemetry and memory footprint](#8-dual-spark-telemetry-and-memory-footprint)
9. [Launch80 page and verification](#9-launch80-page-and-verification)
10. [SM121 core optimization A/B](#10-sm121-core-optimization-ab)
11. [Reproducibility](#11-reproducibility)

---

## 1. Bottom line

- **A 2.35 bpw frontier MoE fits two 128 GiB unified-memory hosts with 1M context.** Offloading the 188.8 GiB Engram table to local NVMe (8 disk workers, 1 GiB row cache, lookahead prefetch) holds resident model allocations to 93.61 GiB per GPU and leaves 13.33 GiB per GPU for 16,006,144 latent KV tokens.
- **Fixed MTP N=4 beats default N=7 adaptive by 5.5% on single-stream SpecBench** (55.2 vs 52.3 tok/s overall mean across 32 prompts), while N=3 leads Knowledge Work (54.7 tok/s). Going beyond N=4 adds verification cost faster than accepted tokens grow.
- **Sustained multi-user decode holds flat from 0K to 128K context.** Under LIL Bench `standard/1` (30 s sustained cells, `max_tokens=2048`), aggregate throughput peaks at 232.8 tok/s at c=16 and 64K context (225.9 tok/s at 128K, 14.1–14.6 tok/s per user), with zero loop-guard failures, zero PCIe replays, and `throttle_verdict: ok`.
- **Cold prefill stays nearly flat across two orders of magnitude.** Throughput peaks at 6,096 tok/s at 125K tokens (6,034 tok/s under LIL Bench 128K) and retains 90.9% of peak at 945K tokens (5,539 tok/s), proving MLA + NVMe Engram scales cleanly to 1M context.
- **Launch80 `cold_cache` fails strictly on a single cached token.** FLARE's prefix tree matched `cached_tokens=1` on all 392 BetterBench requests (1 shared prefix token out of 104 to 47,260 prompt tokens), causing `L80 verify check` to emit `FAIL cold_cache` while passing `run_class`, `phases`, `requests`, `version`, `notes`, and `provenance` (section 9).

## 2. Environment and pinned artifacts

LocalInferenceLab's `DeepSeek-V4.1-Flash-1017` TrellisMX 2.35 bpw (`QAD-v5`, originally published as an SM120 `gb202` core) was extracted into raw checkpoint shards and re-exported with `ignition` for SM121 (`NVIDIA GB10`) TP=2 with `--expert-scale-compression csf`, `--mla-compute-mode bf16`, `--max-concurrency 16`, `--prefill-chunk-size 8192`, and `--mtp-draft-tokens 7`. All HTTP benchmark clients ran on `spark-2` loopback (`127.0.0.1:8000`) to avoid LAN jitter.

| Parameter | Value | Source |
|---|---|---|
| Hardware | 2× NVIDIA DGX Spark (`GB10`, SM121, 119.63 GiB visible RAM each) | `results/gpu_samples_betterbench_rank0.csv` |
| Interconnect | Dual-rail 200GbE ConnectX-7 RoCE (`rocep1s0f1,roceP2p1s0f1`), switchless | `results/serve_rank0.log` |
| Loaded model per GPU | 93.61 GiB (88.27 GiB device alloc + runtime; 112 CUDA graphs) | `results/serve_rank0.log`, `results/flare_inspect.txt` |
| KV cache per GPU | 13.33 GiB (125,048 KV pages; 16,006,144 shared KV tokens; 3,788 snapshot slots) | `results/serve_rank0.log` |
| Engram table | 188.8 GiB NVMe disk-backed, 8 workers, 1,024 MiB row cache, lookahead prefetch | `results/serve_rank0.log` |
| Context & concurrency | 1,048,576 tokens max context, 16 max concurrent requests, 8,192 prefill chunk | `results/flare_inspect.txt` |
| Captured speculation | MTP widths 1..8 (draft tokens N=1..7; N=0 not captured without `--include-no-mtp`) | `results/flare_inspect.txt` |

- **Fixed sampling parameters in core.** `flare inspect` reports `temperature=1`, `top_p=1`, `top_k=-1` as fixed by the exported core (request `seed` is honored). BetterBench's default `temperature=0.7, top_p=0.95, top_k=20` is accepted with HTTP 200.
- **No non-speculative (`N=0`) decode graphs.** Passing `--mtp-draft-tokens 0` exits during core verification (`does not include non-speculative decode graphs (re-export with --include-no-mtp)`). Fixed-N single-stream sweeps therefore baseline against `N=1` fixed (`--max-concurrency 1 --mtp-draft-tokens N --no-mtp-adaptive-verification`).
- **Update gap vs ITL.** Because FLARE commits multiple speculated tokens per forward step, BetterBench reports stream `update p99` (66.8 ms overall) rather than per-token ITL; 14 of 160 single-stream runs triggered `chunk_token_mismatch`.

<details markdown="1"><summary>Pinned commits, OS/driver versions, full launch lines, and smoke receipt</summary>

- **Recipe repo:** [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`a7ef7b1`).
- **Runtime & driver:** Ubuntu 24.04.4 LTS, Linux `6.17.0-1032-nvidia`, NVIDIA driver `580.173.02`, FLARE SM121 TP=2 (`hyperflare-inference` fork with SM121 + CSF TrellisMX support).
- **BetterBench:** `v0.6.1` pinned commit `f72bb9011a83` (same commit pinned by `L80 1.4.1`), corpus `v1.0`, 3 warmup + 20 measured passes across 8 categories, concurrency `c=1,2,4,8` (48 req/level), prefill targets 2K..64K (8 runs/depth).
- **Export command** (from [`results/flare_inspect.txt`](results/flare_inspect.txt)):
```bash
ignition export ds41-lil235-extracted --ranks 2 \
  --max-concurrency 16 --prefill-chunk-size 8192 \
  --mtp-draft-tokens 7 --speculative-token-capacity 128 --speculative-graph-budget 64 \
  --image-concurrency 4 --expert-scale-compression csf --mla-compute-mode bf16 \
  --autotune-effort default
```
- **Production serve commands** (rank 0 on `spark-2`, rank 1 on `spark-1`):
```bash
# Rank 0 (spark-2)
flare run "$CORE" --rank 0 --rendezvous "$CX7_IP:29800" --host 0.0.0.0 --port 8000 \
  --no-advertise --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --embedding-table-storage disk --embedding-table-workers 8 --kv-cache-limit memory
# Rank 1 (spark-1)
flare run --rank 1 --rendezvous "$CX7_IP:29800" \
  --embedding-table-storage disk --embedding-table-workers 8 --kv-cache-limit memory
```
- **Pre-run smoke test** ([`results/smoke_tp2.json`](results/smoke_tp2.json)): text `"Paris"` (0.703 s), vision 448×448 `"Red"` (0.735 s), vision 512×512 `"Blue"` (0.650 s), tool call `get_weather` (`finish_reason=tool_calls`, 1.088 s).

</details>

## 3. BetterBench single stream decode

20 measured passes after 3 warmups per category on default MTP `N=7` adaptive (`160/160` completed, zero errors). Combined score weights `code` 0.30, `reasoning` 0.20, `prose` 0.15, `json` 0.15, `file_edit` 0.10, `summarization` 0.10 (`math` and `chat` unweighted). Source: [`results/betterbench_tp2_mtp7_adaptive.json`](results/betterbench_tp2_mtp7_adaptive.json) via [`results/summary_tables.json`](results/summary_tables.json).

| Category | Decode med (tok/s) | Decode mean (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | Truncated (`max_tokens`) | Never reached answer | TTFA p50 (ms) |
|---|---|---|---|---|---|---|---|
| math | 65.8 | 65.5 | 281.9 | 320.1† | 9/20 | 5/20 | 2,360.3 |
| json | 65.7 | 66.0 | 304.0 | 316.7† | 9/20 | 5/20 | 1,728.8 |
| file_edit | 62.9 | 64.4 | 321.2 | 328.8† | 12/20 | 11/20 | 2,490.7 |
| summarization | 56.3 | 57.2 | 321.0 | 327.0† | 3/20 | 1/20 | 1,578.6 |
| code | 55.5 | 57.3 | 300.0 | 312.5† | 16/20 | 6/20 | 5,897.9 |
| chat | 45.5 | 46.3 | 317.3 | 334.0† | 20/20 | 18/20 | — |
| reasoning | 45.4 | 46.6 | 302.7 | 315.2† | 16/20 | 11/20 | 2,638.5 |
| prose | 44.4 | 44.8 | 296.5 | 313.8† | 16/20 | 15/20 | 5,169.3 |
| **combined** | **54.2** | — | **305.6** | — | **101/160 (63%)** | **72/160** | — |

† Percentile rests on fewer samples than `n · tail ≥ 5` (20 passes); BetterBench marks these cells with `†`.

- **Structured outputs decode 44–48% faster than free-form prose.** MTP acceptance is highest on predictable syntax (`math` 65.8, `json` 65.7, `file_edit` 62.9 tok/s) and lowest on open-ended `prose` (44.4 tok/s) and `reasoning` (45.4 tok/s).
- **Short-prompt TTFT is flat at 282–321 ms** across all eight categories; update p99 is 66.8 ms across the 160 runs.
- **DeepSeek-V4.1-Flash thinks extensively before answering:** 101/160 runs hit `max_tokens`, and 18/20 `chat` plus 15/20 `prose` runs exhausted their token budget inside the reasoning block (matching BetterBench's TTFA split table in [`results/betterbench_tp2_mtp7_adaptive.log`](results/betterbench_tp2_mtp7_adaptive.log)).

## 4. SpecBench MTP draft token sweep

[![SpecBench throughput and MTP acceptance rate across fixed N=1..7 and N=7 adaptive default](charts/specbench_mtp_sweep.png)](charts/specbench_mtp_sweep.png)

Evaluated on the frozen [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench) subset in [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json): `coding` (12 prompts), `livecodebench` (12 prompts), and `knowledge_work` (8 prompts), `max_tokens=512`, cold-salted (`cached_tokens=0` on every single prompt across all 7 arms). Fixed-N arms ran with `--max-concurrency 1 --mtp-draft-tokens N --no-mtp-adaptive-verification`; the adaptive arm is the live production default (`--max-concurrency 16`, MTP N=7 adaptive). Source: `results/specbench_mtp*.json` via [`results/summary_tables.json`](results/summary_tables.json).

| Arm | Overall mean (tok/s) | Speedup vs N=1 | Coding (tok/s / acc) | LiveCodeBench (tok/s / acc) | Knowledge Work (tok/s / acc) |
|---|---|---|---|---|---|
| `mtp1_fixed` (N=1) | 41.35 | 1.00× | 40.68 / 73.9% | 42.03 / 79.9% | 41.32 / 80.0% |
| `mtp2_fixed` (N=2) | 48.95 | 1.18× | 48.13 / 62.2% | 49.90 / 67.4% | 48.76 / 68.2% |
| `mtp3_fixed` (N=3) | 54.07 | 1.31× | 53.43 / 53.3% | 54.28 / 56.9% | **54.73** / 61.1% |
| **`mtp4_fixed` (N=4)** | **55.18** | **1.33×** | **55.31** / 57.1% | **56.05** / 58.3% | 53.68 / 58.9% |
| `mtp5_fixed` (N=5) | 53.19 | 1.29× | 51.77 / 50.9% | 54.23 / 51.7% | 53.75 / 60.3% |
| `mtp7_fixed` (N=7) | 54.20 | 1.31× | 53.69 / 54.0% | 54.58 / 54.5% | 54.40 / 60.2% |
| `mtp7_adaptive` (default, c≤16) | 52.32 | 1.27× | 50.46 / 48.5% | 54.12 / 45.1% | 52.41 / 52.2% |

- **Peak-and-plateau occurs at N=3..4.** Moving from N=1 to N=4 lifts overall mean decode by +33.4% (41.35 to 55.18 tok/s), peaking on LiveCodeBench at 56.05 tok/s (individual prompts reach 73.0 tok/s at 75.7% acceptance) and Coding at 55.31 tok/s.
- **Beyond N=4, deeper fixed speculation does not pay off on single-stream GB10.** Acceptance drops from 74–80% at N=1 to 51–60% at N=5..7 while verification width widens, pulling N=5 down to 53.19 tok/s and N=7 fixed to 54.20 tok/s.
- **Default `mtp7_adaptive` pays a 5.2% single-stream penalty** relative to `mtp4_fixed` (52.32 vs 55.18 tok/s) in exchange for packed multi-batch verification graphs supporting up to 16 concurrent streams.

## 5. LIL Bench sustained concurrency and context matrix

[![LIL Bench standard/1 sustained aggregate and per-user decode across 0K, 64K, and 128K context at C=1, C=8, and C=16](charts/lil_bench_matrix.png)](charts/lil_bench_matrix.png)

Measured with [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) (`lil-bench 1.7.1`, `standard/1`, commit `13ffdf5`) on `spark-2` loopback with NVML telemetry and loop detection enabled: 30 s sustained decode per cell (`max_tokens=2048`) across `C = 1, 8, 16` and `ctx = 0K, 64K, 128K`, plus 20 s sustained cold prefill at 32K and 128K. Source: [`results/lil_bench_standard.json`](results/lil_bench_standard.json) via [`results/summary_tables.json`](results/summary_tables.json).

| Context | C=1 agg / per-user (tok/s) | C=1 accept len | C=8 agg / per-user (tok/s) | C=8 accept len | C=16 agg / per-user (tok/s) | C=16 accept len |
|---|---|---|---|---|---|---|
| 0K | 40.3 / 40.3 | 2.00 | 149.6 / 18.7 | 2.18 | 221.1 / 13.8 | 2.23 |
| 64K | 43.7 / 43.7 | 2.18 | **155.3** / 19.4 | 2.28 | **232.8** / 14.6 | 2.32 |
| 128K | **44.8** / 44.8 | 2.26 | 155.1 / 19.4 | 2.17 | 225.9 / 14.1 | 2.41 |

- **Sustained prefill matches the extended curve:** LIL Bench records 5,964 tok/s at 32K (5.494 s TTFT, 4 samples) and 6,034 tok/s at 128K (21.722 s TTFT).
- **Long-context decode does not degrade at 64K–128K:** latent MLA KV keeps decode bandwidth nearly constant, and longer prompt context actually raises MTP accepted tokens per step from 2.00–2.23 at 0K to 2.26–2.41 at 128K, lifting C=16 aggregate throughput from 221.1 to 232.8 tok/s (64K) and 225.9 tok/s (128K).
- **Hardware integrity checks passed cleanly:** NVML `throttle_verdict: ok`, zero PCIe replays/correctable errors, zero capacity-limited cells, and zero decode loop failures across all 11 measurements ([`results/lil_bench_standard.log`](results/lil_bench_standard.log)).

## 6. Concurrency scaling

[![Per-request median decode and TTFT p50/p99 across concurrency levels c=1 to c=16](charts/concurrency_latency.png)](charts/concurrency_latency.png)

Two concurrency sweeps ran on default MTP N=7 adaptive: BetterBench's 48-request sweep (`c=1,2,4,8`) and an extended coding sweep (`c=1,2,4,8,12,16`, `max_tokens=256`, `cached_tokens=0` on all 104 requests) pushing all 16 core slots. Source: [`results/summary_tables.json`](results/summary_tables.json).

| Concurrency (c) | BetterBench agg (tok/s) | BetterBench per-req med | BetterBench TTFT p50 / p99 (ms) | Extended agg (tok/s) | Extended per-req med | Extended TTFT p50 / p99 (ms) |
|---|---|---|---|---|---|---|
| 1 | 52.3 | 59.2 | 289 / 571† | 49.3 | 54.7 | 337 / 413 |
| 2 | 73.4 | 43.8 | 446 / 915† | 63.8 | 35.8 | 545 / 766 |
| 4 | 97.9 | 30.7 | 601 / 1,729† | 87.4 | 24.6 | 866 / 2,177 |
| 8 | 125.0 | 21.9 | 760 / 4,438† | 105.8 | 21.5 | 1,692 / 5,223 |
| 12 | — | — | — | 127.9 | 15.6 | 2,621 / 5,433 |
| 16 | — | — | — | **150.3** | 13.2 | 3,240 / 5,788 |

- **No hard saturation wall up to all 16 slots.** Aggregate decode climbs monotonically from 49.3 tok/s at c=1 to 150.3 tok/s at c=16 (3.05×), keeping per-stream speed above 13 tok/s (comfortable reading speed) at full slot utilization.
- **TTFT queuing grows smoothly with active slots:** BetterBench p50 rises from 289 ms (c=1) to 760 ms (c=8); the longer-prompt coding sweep reaches 3.24 s p50 and 5.79 s p99 at c=16 with zero timeouts or errors.

## 7. Cold prefill and long context needle recall

[![Cold prefill throughput and TTFT from 1.5K to 945K actual prompt tokens](charts/prefill_and_longctx.png)](charts/prefill_and_longctx.png)

BetterBench measures 8 runs per target depth from 2K to 64K (actual prompt tokens 1,528 to 47,158). The extended sweep continues with cold unique filler + mid-context needle recall (`NEEDLE-${target}-BRAVO-7391`) from 3,960 to 944,757 actual tokens. Source: [`results/summary_tables.json`](results/summary_tables.json).

| Actual prompt tokens | Suite | Cold prefill (tok/s, higher is better) | Cold TTFT (s, lower is better) | Needle recall |
|---|---|---|---|---|
| 1,528 (target 2K) | BetterBench (n=8) | 2,687 | 0.57 | — |
| 3,960 (target 4K) | Extended needle | 4,306 | 0.92 | PASS |
| 5,926 (target 8K) | BetterBench (n=8) | 4,318 | 1.37 | — |
| 11,827 (target 16K) | BetterBench (n=8) | 4,752 | 2.49 | — |
| 15,656 (target 16K) | Extended needle | 5,720 | 2.74 | PASS |
| 23,563 (target 32K) | BetterBench (n=8) | 5,313 | 4.45 | — |
| 47,158 (target 64K) | BetterBench (n=8) | 5,632 | 8.37 | — |
| 62,397 (target 64K) | Extended needle | 6,050 | 10.31 | PASS |
| 124,747 (target 128K) | Extended needle | **6,096** | 20.46 | PASS |
| 249,447 (target 256K) | Extended needle | 6,008 | 41.52 | PASS |
| 498,847 (target 512K) | Extended needle | 5,852 | 85.24 | PASS |
| 944,757 (target 993K) | Extended needle | 5,539 | 170.57 | PASS |

- **8,192-token chunked prefill amortizes fixed overhead above ~16K tokens.** Prefill throughput doubles from 2,687 tok/s at 1.5K to 5,632 tok/s at 47.2K (BetterBench) and peaks at 6,096 tok/s at 125K.
- **90.9% of peak prefill throughput survives to 945K tokens.** At 944,757 tokens, cold prefill finishes in 170.6 s (5,539 tok/s client-measured; 5,543 tok/s server-reported) and recalls the embedded mid-context needle verbatim (7/7 = 100%).
- **Vision suite (`4/4` PASS, [`results/specbench_mtp7_adaptive.json`](results/specbench_mtp7_adaptive.json)):** `red_448` (241 prompt tok, 333 ms TTFT, 0.98 s wall), `blue_512` (241 tok, 334 ms, 0.67 s), `red_1024` (710 tok, 640 ms, 1.21 s), and `checker_512` (241 tok, 345 ms, 2.54 s, `"Checkerboard pattern"`).

## 8. Dual Spark telemetry and memory footprint

[![Dual-Spark GB10 GPU temperature and power draw traces during the 42-minute BetterBench run](charts/telemetry_and_footprint.png)](charts/telemetry_and_footprint.png)

Both nodes were sampled every 5 seconds during the full 42-minute BetterBench run (502 samples per node, [`results/gpu_samples_betterbench_rank0.csv`](results/gpu_samples_betterbench_rank0.csv) and [`results/gpu_samples_betterbench_rank1.csv`](results/gpu_samples_betterbench_rank1.csv)).

| Node | Role | GPU util med | Temp med / max (°C) | Power med / max (W) | Min MemAvailable (GiB) | Host load1 med / max |
|---|---|---|---|---|---|---|
| `spark-2` | Rank 0 (HTTP + CX7) | 96.0% | 79.0 / 86.0 | 63.6 / 82.4 | 7.17 | 3.82 / 4.64 |
| `spark-1` | Rank 1 (peer) | 96.0% | 85.0 / 89.0 | 67.4 / 82.6 | 9.46 | 3.75 / 4.91 |

- **Balanced TP=2 execution across ConnectX-7:** both GB10s sustain identical 96.0% median utilization and track power draw in lockstep (63–67 W during decode, peaking at 82.4–82.6 W during 47K prefill and c=8 bursts).
- **Zero thermal throttling or memory pressure:** peak temperatures stay below 90 °C (86 °C on `spark-2`, 89 °C on `spark-1`), `MemAvailable` never drops below 7.17 GiB, and 1-minute host load stays under 5 on both 20-core nodes.

## 9. Launch80 page and verification

Published with `L80 1.4.1` directly from the unmodified BetterBench JSON ([`results/l80_publish.log`](results/l80_publish.log), [`results/l80_verify_check.log`](results/l80_verify_check.log)):

| Arm | Launch80 page | `L80 verify check` verdict |
|---|---|---|
| TP=2 MTP N=7 adaptive | [launch80.com/a/01215c38-6b3b-450e-8f72-f7044c99d799](https://launch80.com/a/01215c38-6b3b-450e-8f72-f7044c99d799) | `not verifiable yet: fix the failed checks and publish a new run` |

- **Passed (`ok`):** `run_class` (20 passes after 3 warmup), `phases` (single-stream, prefill, concurrency), `requests` (392/392 completed), `version` (BetterBench 0.6.1), `notes` (`engine="flare-sm121"`, `hardware=2x-dgx-spark-gb10-cx7`), and `provenance`.
- **Warned (`warn`):** `truncation` (101 of 160 runs stopped at `max_tokens`) and `sample_gate` (17 percentiles marked `†`).
- **Failed (`FAIL`):** `cold_cache` — `392 request(s) were served from the server's prefix cache; the timings include cache lookups`. Inspecting `results/betterbench_tp2_mtp7_adaptive.json` shows `cached_tokens` is **identically `1` (min=1, max=1)** on all 392 requests: FLARE's token-level prefix tree reuses the single leading shared prefix token (`<|begin_of_sentence|>` / `[bb:` before BetterBench's hex nonce, 1 of 47,158 tokens = 0.002% at 64K), and FLARE currently has no flag to disable GPU prefix matching for token 0. Because the gate emitted `FAIL`, verification was not requested and this report keeps the page as self-reported.

## 10. SM121 core optimization A/B

On 2026-12-14, the SM121 TP=2 core was re-exported (`gb10-tp2-202612140320`, 102.03 GiB loaded / GPU) with three upstream/local optimizations over the 2026-12-13 baseline:

1. **`local-inference-lab/hyperflare-recipes` PR #406** (`patches/hyperflare-recipes-pr406.patch`): compressed sparse MLA mode selection (`extend` for verify/decode) and fused MXFP8 `WO` epilogue in `deepseek41/attention.py`.
2. **`local-inference-lab/flashinfer` PR #497** (`patches/flashinfer-pr497.patch`): `b12x` compressed sparse MLA prefill/extend planning (`planned_q_rows`) and split-lagged mHC norm (`_split_lagged.py`).
3. **Runtime memory/Engram tuning:** `--embedding-table-resident-scales` (`2.9 GiB` pinned RAM scales), `--embedding-table-cache-size 4GiB`, and `--kv-cache-limit 4194304` (`3.5 GiB` KV cache, `992` snapshot slots) — leaving `10–13 GiB` free unified RAM per Spark under sustained load (preventing swap pressure and PCIe/SMMU DMA contention).

[![SM121 Core Optimization A/B: LIL Bench sustained decode and SpecBench MTP N=7 adaptive](charts/optimization_ab.png)](charts/optimization_ab.png)

| Benchmark | Cell | Baseline (2026-12-13) | Optimized (2026-12-14) | Speedup | TTFT p50 (Base → Opt) |
|---|---|---:|---:|---:|---|
| LIL Bench Prefill | 32K | 5,964 tok/s | **6,321 tok/s** | **+6.0%** | 5.49 s → **5.18 s** |
| LIL Bench Prefill | 128K | 6,034 tok/s | **6,411 tok/s** | **+6.2%** | 21.72 s → **20.44 s** |
| LIL Bench Decode | C=1 @ 0K | 40.3 tok/s | **46.0 tok/s** | **+14.2%** | 273 ms → 274 ms |
| LIL Bench Decode | C=1 @ 64K | 43.7 tok/s | **45.6 tok/s** | **+4.1%** | 92 ms → **87 ms** |
| LIL Bench Decode | C=1 @ 128K | 44.8 tok/s | **46.7 tok/s** | **+4.2%** | 104 ms → **100 ms** |
| LIL Bench Decode | C=8 @ 0K | 149.6 tok/s (18.7/u) | **170.5 tok/s** (21.3/u) | **+14.0%** | 2,083 ms → **219 ms (-89.5%)** |
| LIL Bench Decode | C=8 @ 64K | 155.3 tok/s (19.4/u) | **171.1 tok/s** (21.4/u) | **+10.2%** | 456 ms → **450 ms** |
| LIL Bench Decode | C=8 @ 128K | 155.1 tok/s (19.4/u) | **175.0 tok/s** (21.9/u) | **+12.8%** | 722 ms → **653 ms** |
| LIL Bench Decode | C=16 @ 0K | 221.1 tok/s (13.8/u) | **246.5 tok/s** (15.4/u) | **+11.5%** | 830 ms → **234 ms (-71.8%)** |
| LIL Bench Decode | C=16 @ 64K | 232.8 tok/s (14.6/u) | **256.0 tok/s** (16.0/u) | **+10.0%** | 876 ms → **422 ms (-51.8%)** |
| LIL Bench Decode | C=16 @ 128K | 225.9 tok/s (14.1/u) | **260.0 tok/s** (16.2/u) | **+15.1%** | 1,076 ms → **683 ms (-36.5%)** |
| SpecBench N=7 adaptive | Coding (12) | 50.5 tok/s | **58.0 tok/s** | **+15.0%** | 375 ms → **354 ms** |
| SpecBench N=7 adaptive | LiveCodeBench (12) | 54.1 tok/s | **59.0 tok/s** | **+9.0%** | 359 ms → **342 ms** |
| SpecBench N=7 adaptive | Knowledge Work (8) | 52.4 tok/s | **57.5 tok/s** | **+9.6%** | 967 ms → **877 ms** |
| SpecBench N=7 adaptive | **Overall Mean (32)** | **52.3 tok/s** | **58.3 tok/s** | **+11.4%** | — |

Sources: [`results/lil_bench_standard_opt.json`](results/lil_bench_standard_opt.json) (`throttle_verdict: ok`, 0 PCIe replays, 0 failed cells) and [`results/specbench_opt_n7.json`](results/specbench_opt_n7.json).

## 11. Reproducibility

- **Build & deploy stack:** [`BlivionIaG/flare-ds41-trellismx-gb10`](https://github.com/BlivionIaG/flare-ds41-trellismx-gb10) (`scripts/spark-flare.sh`, `scripts/extract.py`, `patches/hyperflare-recipes-pr406.patch`, `patches/flashinfer-pr497.patch`).
- **Run benchmarks:**
  1. [`scripts/smoke.py`](scripts/smoke.py) for text/vision/tool-call smoke proof.
  2. `uvx --from git+https://github.com/GGZ14/BetterBench@f72bb9011a83 betterbench run --endpoint http://127.0.0.1:8000/v1 --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --max-model-len 1048576` alongside [`scripts/gpu_sampler.py`](scripts/gpu_sampler.py) on both nodes.
  3. [`scripts/run_mtp_sweep.sh`](scripts/run_mtp_sweep.sh) invoking [`scripts/bench_flare_specbench.py`](scripts/bench_flare_specbench.py) against [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) for the default `mtp7_adaptive` + extended suite and fixed `N=1,2,3,4,5,7` arms.
  4. `python3 -m lil_bench run --profile standard --url http://127.0.0.1:8000 --server-log <startup.log> --no-upload --no-p2pmark` from [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench) (`13ffdf5`, `lil-bench 1.7.1`).
- **Sanitize raw outputs:** [`scripts/sanitize_results.py`](scripts/sanitize_results.py) strips `env.host`, `env.endpoint`, `server.environment`, and GPU `uuid_hash`, and rewrites hostnames, usernames, home paths, and LAN/CX-7 IPs without altering measurements.
- **Regenerate tables and charts:** `uv run --with matplotlib --with numpy python scripts/make_charts.py` reads only [`results/`](results/summary_tables.json) and deterministically reproduces [`results/summary_tables.json`](results/summary_tables.json) and all seven PNGs under [`charts/`](charts/headline.png).
- **Licensing:** scripts MIT, reports, datasets, charts, and raw results CC BY 4.0, per the [repository index](../README.md). SpecBench prompt suites credited to [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench); LIL Bench credited to [`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench).
