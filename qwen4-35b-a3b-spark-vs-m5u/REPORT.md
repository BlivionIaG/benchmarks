# Qwen4-35B-A3B True 8-Bit SpecBench: M5 Ultra vs DGX Spark

> **Model** `Qwen4-35B-A3B` (`oQ8e` 8-bit g64 on M5 Ultra, `FP8` block-128 on Spark) · **Hardware** Apple M5 Ultra (256 GiB, Metal 4) vs 1× DGX Spark (GB10, 121.6 GiB, CUDA 13.0) · **Engines** TensorFold `v1.3.8`, oMLX `v0.8.5`, SGLang `PR #55182` · **Suites** [merveenoyan/specbench](https://github.com/merveenoyan/specbench) · **Measured** 2026-12-05

## TL;DR

[![Single-stream decode on 32 SpecBench prompts and aggregate decode at 8 streams for all 11 arms: M5 Ultra oMLX leads both, TensorFold DFlash2 and MTP lead on DGX Spark](charts/headline.png)](charts/headline.png)

- **Need single-stream speed?** M5U oMLX MTP fixed at N=2: 222.9 tok/s at c=1, 1.25× oMLX Plain (178.1). Default adaptive MTP gives 212.4 tok/s.
- **Need multi-stream or prefill?** M5U oMLX Plain: 386.7 tok/s at c=8, and 9,686 tok/s cold prefill at 28K tokens (2.88 s TTFT).
- **On DGX Spark?** TensorFold: DFlash2 73.4 tok/s at c=1, MTP 159.1 tok/s at c=8. SGLang leads LiveCodeBench (96.3 tok/s, DFlash2 B=8) and 28K prefill (4,707 tok/s).
- **Need exact greedy output?** TensorFold (3/3 per host) and oMLX (2/2) match Plain bit for bit with speculation on. SGLang matches 0/4.

| Dimension | Best | Measured | Runner-up |
|---|---|---|---|
| Decode, 1 stream, 32 prompts | M5U oMLX MTP, N=2 | 222.9 tok/s | oMLX adaptive MTP — 212.4 |
| Decode, 8 streams aggregate | M5U oMLX Plain | 386.7 tok/s | oMLX MTP — 348.8 |
| Cold prefill, 28K tokens | M5U oMLX Plain | 9,686 tok/s (2.88 s) | oMLX MTP — 9,350 |
| Spark decode, 1 stream | Spark TF DFlash2 | 73.4 tok/s | SGLang DFlash2 B=8 — 71.9 |
| Spark LiveCodeBench, 1 stream | Spark SGLang DFlash2 B=8 | 96.3 tok/s (146.5 peak prompt) | TF DFlash2 — 87.4 |
| Spark decode, 8 streams aggregate | Spark TF MTP | 159.1 tok/s | SGLang MTP — 147.7 |
| Spark cold prefill, 28K tokens | Spark SGLang Plain | 4,707 tok/s (5.92 s) | SGLang DFlash2 — 4,662 |
| Greedy parity, speculative vs Plain | TensorFold, oMLX | 3/3 M5U, 3/3 Spark, 2/2 oMLX | SGLang — 0/4 |

---

## Contents

1. [Setup and engine constraints](#1-setup-and-engine-constraints)
2. [Single-stream SpecBench throughput](#2-single-stream-specbench-throughput)
3. [Draft-token sweep across suites](#3-draft-token-sweep-across-suites)
4. [Speculation economics and latency](#4-speculation-economics-and-latency)
5. [Multi-stream concurrency scaling](#5-multi-stream-concurrency-scaling)
6. [Cold prefill and long-context decode](#6-cold-prefill-and-long-context-decode)
7. [Greedy vs model-card sampling](#7-greedy-vs-model-card-sampling)
8. [Greedy parity verification](#8-greedy-parity-verification)
9. [Reproducibility and artifacts](#9-reproducibility-and-artifacts)

---

## 1. Setup and engine constraints

Qwen4-35B-A3B (`qwen4_moe`, 40 layers, `hidden_size=2048`, 256 routed experts with top-k 8 plus 1 shared expert, native 1M context) at true 8-bit precision. Prompts come from [merveenoyan/specbench](https://github.com/merveenoyan/specbench): 32 greedy prompts across coding, LiveCodeBench, and knowledge work, 16 matched T=1.0 sampling prompts, 4 parity prompts, c=1/4/8 concurrency, and two-pass cold prefill at 1,969 / 7,334 / 27,859 tokens.

| Arm ID | Host · Engine | Checkpoint and KV format | Speculative mode | Memory | Cold load |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (8-bit, g64) | Off (`--no-drafts`) | 57.79 GiB weights | 25.0 s |
| `m5u-oq8-mtp` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (8-bit, g64) | Built-in MTP (N ≤ 3) | 57.79 GiB weights | 8.5 s |
| `m5u-oq8-dflash2` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (8-bit, g64) | `Qwen4-35B-A3B-Dflash2` (N ≤ 7) | 57.79 GiB + draft KV | 11.4 s |
| `m5u-omlx-oq8-plain` | M5 Ultra · oMLX `v0.8.5` | `Qwen4-35B-A3B-oQ8e-mtp` (8-bit, g64) | Off (`no_spec`) | 57.31 GB loaded | 8.1 s |
| `m5u-omlx-oq8-mtp` | M5 Ultra · oMLX `v0.8.5` | `Qwen4-35B-A3B-oQ8e-mtp` (8-bit, g64) | Lightning MTP (N ≤ 3, adaptive) | 58.14 GB loaded | 6.4 s |
| `spark-fp8-plain` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | Off (`--no-drafts`) | 56.05 GiB weights | 70.7 s |
| `spark-fp8-mtp` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | Built-in MTP (N ≤ 3) | 56.05 GiB + draft KV | 77.7 s |
| `spark-fp8-dflash2` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | `Qwen4-35B-A3B-Dflash2` (N ≤ 7) | 56.05 GiB + draft KV | 78.2 s |
| `spark-sglang-fp8-plain` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV (`fp4_e4m3_block16`) | Off | 53.92 GiB weights | 215.2 s + CUDA graphs |
| `spark-sglang-fp8-mtp` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV | `NEXTN` (steps 3, topk 1, draft 4) | 56.06 + 4.23 GiB weights | 212.5 s + CUDA graphs |
| `spark-sglang-fp8-dflash2` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV | `DFLASH` (`Qwen4-35B-A3B-Dflash2`, B=8) | 55.84 + 1.37 GiB weights | 201.6 s + CUDA graphs |

oMLX memory is its own `Loaded model ... actual` log line; the MTP head adds about 0.83 GB.

- **No oMLX DFlash2 arm.** oMLX `v0.8.5` runs `qwen4_exp` through `VLMBatchedEngine`, which has no DFlash2 support.
- **SGLang defaults to FP4 KV** (`torch.float4_e2m1fn_x2`) and PLE offload. Speculative arms need `--mem-fraction-static 0.68`; 0.60 fails with "no GPU memory for the KV cache".
- **Spark FP8 on TensorFold needs Patch 0008** ([`scripts/0008-flashnext-cuda-fp8-block128.patch`](scripts/0008-flashnext-cuda-fp8-block128.patch)) for block-128 expert scales and FP8 PLE.
- **Timing.** TensorFold reports server-side decode (`server_decode_tok_s`, within 0.03 tok/s of client timing). oMLX and SGLang use client SSE timing: (completion tokens − 1) / post-TTFT window. Prefill is prompt tokens / TTFT with `cached_tokens == 0`.

<details><summary>Pinned SHAs and exact launch flags</summary>

- **M5 Ultra:** 30-core CPU, 64-core GPU, Metal 4, 256 GiB unified memory, macOS 27.0 build 26A428. Checkpoint `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` @ `29cb24835d3c523ee1a1ebc70e29a33d450f61c0` (8-bit, group 64, 57.79 GiB weights).
- **DGX Spark:** GB10, 121.63 GiB unified memory, driver 580.173.02, CUDA 13.0, Ubuntu 24.04.4 LTS. Checkpoint `Qwen/Qwen4-35B-A3B-FP8` @ `4d35041fcd017a5608bd83bb65388757919d029c` (BF16 trunk, `F8_E4M3` routed experts with 128×128 block `F32` `weight_scale_inv`, FP8 PLE).
- **Tokenizer:** neither checkpoint ships `tokenizer.json` or `chat_template.jinja`, so every engine uses the files from `mlx-community/Qwen4-35B-A3B-6bit` @ `019909c`.
- **TensorFold `v1.3.8`:** Metal 4 build on M5 Ultra; ReleaseFast `-Dsm=121 -Dflashnext-shape=a3b` plus Patch `0008` on DGX Spark.
- **oMLX `v0.8.5`:** all five custom Metal kernels compiled (`attention`, `lowbit`, `oqh`, `quant_matmul`, `sparse_index`, each `available: true` in [`results/m5u_omlx_env.json`](results/m5u_omlx_env.json)), `--no-cache --hot-cache-max-size 0`, `xgrammar 0.2.9`, `mlx 0.32.5`, `mlx-lm 0.32.3.dev8`.
- **SGLang `PR #55182`:** image `lmsysorg/sglang:qwen4`, checkout `b69214f3`, `0.5.24.dev1+gcd1dc28` (`qwen4_exp_has_capture: true`), `torch 2.14.1+cu130`, `flashinfer 0.7.4`, `sgl_kernel 0.4.11`. Flags: `--disable-radix-cache --context-length 65536 --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16`, plus `--mem-fraction-static 0.68` for speculative arms. Defaults: `kv_cache_dtype="fp4_e4m3_block16"`, `ple_offload_embedding=True`. With 0.60, loading the target plus the 4.23 GiB MTP head into 112.2 GiB available memory failed with `ValueError: Loaded weights leave no GPU memory for the KV cache`.

</details>

---

## 2. Single-stream SpecBench throughput

32 frozen greedy prompts at c=1 (31,776 input tokens; 27,409 output tokens on M5U TF, 26,773 on M5U oMLX, 26,569 on Spark TF, 26,534–27,542 on Spark SGLang). Decode in tok/s, higher is better. Speedup is against the same host and engine's Plain arm.

| Arm | Mean decode | Weighted decode | Median decode | Speedup | Coding (n=12) | LiveCodeBench (n=12) | Knowledge Work (n=8) | Mean TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 91.67 tok/s | 91.56 tok/s | 92.36 tok/s | 1.00× | 89.43 tok/s | 92.86 tok/s | 93.24 tok/s | 0.661 s |
| `m5u-oq8-mtp` | 141.94 tok/s | 140.01 tok/s | 140.04 tok/s | 1.55× | 138.39 tok/s | 146.30 tok/s | 140.75 tok/s | 0.372 s |
| `m5u-oq8-dflash2` | 119.76 tok/s | 114.32 tok/s | 119.63 tok/s | 1.31× | 103.47 tok/s | 132.38 tok/s | 125.28 tok/s | 0.662 s |
| `m5u-omlx-oq8-plain` | 178.08 tok/s | 178.01 tok/s | 183.13 tok/s | 1.00× | 183.42 tok/s | 178.84 tok/s | 168.95 tok/s | 0.280 s |
| `m5u-omlx-oq8-mtp` | **212.44 tok/s** | **210.33 tok/s** | **209.69 tok/s** | **1.19×** | **211.62 tok/s** | **221.56 tok/s** | **199.97 tok/s** | **0.155 s** |
| `spark-fp8-plain` | 31.20 tok/s | 31.21 tok/s | 31.20 tok/s | 1.00× | 31.27 tok/s | 31.29 tok/s | 30.95 tok/s | **0.312 s** |
| `spark-fp8-mtp` | 61.43 tok/s | 60.00 tok/s | 60.98 tok/s | 1.97× | 58.27 tok/s | 64.59 tok/s | 61.42 tok/s | 0.319 s |
| `spark-fp8-dflash2` | **73.38 tok/s** | **68.06 tok/s** | **67.84 tok/s** | **2.35×** | **62.06 tok/s** | 87.38 tok/s | **69.36 tok/s** | 0.330 s |
| `spark-sglang-fp8-plain` | 32.17 tok/s | 32.15 tok/s | 32.31 tok/s | 1.00× | 32.34 tok/s | 32.34 tok/s | 31.66 tok/s | 0.340 s |
| `spark-sglang-fp8-mtp` | 45.57 tok/s | 44.11 tok/s | 44.60 tok/s | 1.42× | 43.58 tok/s | 47.98 tok/s | 44.93 tok/s | 0.694 s |
| `spark-sglang-fp8-dflash2` | 71.86 tok/s | 61.21 tok/s | 59.96 tok/s | 2.23× | 55.12 tok/s | **96.27 tok/s** | 60.34 tok/s | 0.350 s |

Bold marks the best value per host.

[![Mean decode by suite for all 11 arms on Coding, LiveCodeBench, and Knowledge Work](charts/specbench_suites.png)](charts/specbench_suites.png)

- **oMLX's custom Metal kernels roughly double TensorFold on M5 Ultra:** Plain is 1.94× TensorFold Plain (178.08 vs 91.67 tok/s). MTP reaches 221.56 tok/s on LiveCodeBench, with a 245.8 tok/s peak prompt.
- **On Spark, TensorFold DFlash2 wins mean, median, and weighted decode** by leading Coding (62.06 vs 55.12) and Knowledge Work (69.36 vs 60.34). SGLang DFlash2 wins LiveCodeBench, 96.27 vs 87.38 tok/s; its peak prompts are `abc388_a` at 146.5 and `abc387_a` at 133.9 tok/s.
- **TensorFold MTP is 1.35× SGLang MTP on Spark** (61.43 vs 45.57 tok/s) despite fewer tokens per round (2.37 vs 2.48). SGLang `NEXTN` adds about 29 ms of verify overhead per round (Section 4).

Per-prompt spread (one dot per prompt, decode tok/s, higher is better): Plain arms stay tight. Spark TF and SGLang Plain vary by 0.5 tok/s or less within each suite, and M5U TF Plain by 8.4. The widest Plain spread is oMLX on LiveCodeBench, 162.5–183.5 tok/s. On LiveCodeBench, Spark SGLang DFlash2 ranges from 59.1 to 146.5 tok/s and Spark TF DFlash2 from 65.0 to 114.1. Per-prompt rows are in `results/<arm>.json`.

[![Per-prompt decode throughput by suite and arm across the 32 greedy prompts](charts/specbench_prompt_distribution.png)](charts/specbench_prompt_distribution.png)

The 4-panel dashboard below is rendered by [merveenoyan/specbench](https://github.com/merveenoyan/specbench) (`speculation_benchmark.visualize.generate_visualizations`) from [`results/specbench_summary.json`](results/specbench_summary.json) via [`scripts/export_specbench_dashboard.py`](scripts/export_specbench_dashboard.py). Each speculative arm is paired with its host and engine Plain baseline, pooled over the 32 greedy prompts.

[![SpecBench 4-panel dashboard rendered by merveenoyan/specbench](charts/specbench_dashboard.png)](charts/specbench_dashboard.png)

<details><summary>Standalone pooled SpecBench panels (merveenoyan/specbench)</summary>

The same `generate_visualizations` call writes these three panels from the same rows. Decode is in tok/s (higher is better), acceptance in % of drafted tokens, and memory in GiB (lower is better). Memory bars use the Section 1 footprints.

[![Decode throughput and speedup vs draft tokens, rendered by merveenoyan/specbench](charts/specbench_throughput_speedup.png)](charts/specbench_throughput_speedup.png)

[![Token acceptance rate vs requested draft tokens, rendered by merveenoyan/specbench](charts/specbench_acceptance_rate.png)](charts/specbench_acceptance_rate.png)

[![Peak memory per arm and speculator overhead, rendered by merveenoyan/specbench](charts/specbench_memory_overhead.png)](charts/specbench_memory_overhead.png)

</details>

---

## 3. Draft-token sweep across suites

The arms above run at each engine's default draft depth. Here, depth is fixed and swept on the same 32 greedy prompts at c=1. Values come from `draft_sweeps` in [`results/summary_tables.json`](results/summary_tables.json). N=0 is the engine's own Plain arm, and the default points (SGLang N=3 and B=8) reuse the Section 2 runs. Decode is in tok/s, higher is better; bold is the best value in each column.

[![Mean decode vs draft tokens: oMLX MTP peaks at N=2 with 222.9 tok/s on M5 Ultra; on DGX Spark SGLang NEXTN peaks at N=2 with 48.7 tok/s and DFlash2 climbs to 71.9 tok/s at B=8](charts/draft_token_sweep_comparison.png)](charts/draft_token_sweep_comparison.png)

**M5 Ultra vs DGX Spark, same axes.** Both overlays put the oMLX MTP sweep (solid, filled dots) beside one Spark sweep (dashed, hollow dots), one color per suite, rendered in merveenoyan/specbench's light theme and card layout by [`scripts/export_specbench_sweeps.py`](scripts/export_specbench_sweeps.py). Endpoint labels give decode and speedup vs N=0 at the deepest setting. The peak callout compares each host's best LiveCodeBench point:

- **Each host's best swept speculator:** 233.4 tok/s (oMLX MTP, N=2) vs 96.3 tok/s (SGLang DFlash2, B=8), so +137.1 tok/s or 2.42× on LiveCodeBench.
- **MTP vs MTP:** 233.4 tok/s (oMLX, N=2) vs 50.8 tok/s (SGLang NEXTN, N=2), so +182.6 tok/s or 4.60× on LiveCodeBench at N=2.

[![M5 Ultra oMLX MTP vs DGX Spark SGLang DFlash2 decode by suite vs draft tokens: LiveCodeBench peak 233.4 tok/s at N=2 vs 96.3 tok/s at B=8 (2.42x)](charts/specbench_m5u_vs_spark_best.png)](charts/specbench_m5u_vs_spark_best.png)

[![M5 Ultra oMLX MTP vs DGX Spark SGLang NEXTN decode by suite vs draft tokens: LiveCodeBench peaks at N=2 on both, 233.4 vs 50.8 tok/s (4.60x)](charts/specbench_m5u_vs_spark_mtp.png)](charts/specbench_m5u_vs_spark_mtp.png)

TensorFold `v1.3.8` sets its MTP and DFlash2 depth adaptively and cannot be swept, so it appears only as dashed reference lines. On Metal, `tensorfold-native serve --mtp-drafts 2` starts but keeps the default `drafts: MTP + copies` ([`results/tf_mtp_drafts_probe.txt`](results/tf_mtp_drafts_probe.txt)). The CUDA build refuses `--mtp-drafts` (`cuda_refusal.zig`); no Spark probe log is committed.

### 3.1 M5 Ultra oMLX MTP depth

Sources: [`results/m5u-omlx-oq8-plain.json`](results/m5u-omlx-oq8-plain.json) for N=0, and `results/sweep_m5u-omlx-oq8-mtp-n{1,2,3,4,6}.json` with matching `results/serve_sweep_*.log` files. All five depths produce the same 26,773 output tokens. All 160 `MTP[1..32]` log records match the JSON within one stop token, and the deepest logged draft position equals N in every run.

| Setting | Mean decode | Coding (n=12) | LiveCodeBench (n=12) | Knowledge Work (n=8) | Speedup vs N=0 | Acceptance | Tokens per round |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plain | 178.08 tok/s | 183.42 tok/s | 178.84 tok/s | 168.95 tok/s | 1.00× | — | — |
| N=1 | 208.80 tok/s | 210.48 tok/s | 213.71 tok/s | 198.90 tok/s | 1.17× | 81.2% | 1.88 |
| N=2 | **222.94 tok/s** | **221.23 tok/s** | **233.36 tok/s** | **209.89 tok/s** | 1.25× | 69.2% | 2.36 |
| N=3 | 201.15 tok/s | 197.35 tok/s | 213.84 tok/s | 187.80 tok/s | 1.13× | 62.1% | 2.53 |
| N=4 | 167.58 tok/s | 162.80 tok/s | 178.28 tok/s | 158.69 tok/s | 0.94× | 59.6% | 2.56 |
| N=6 | 132.73 tok/s | 128.60 tok/s | 142.51 tok/s | 124.27 tok/s | 0.74× | 58.9% | 2.57 |
| Adaptive MTP (default) | 212.44 tok/s | 211.62 tok/s | 221.56 tok/s | 199.97 tok/s | 1.19× | 70.8% | 2.24 |

- **N=2 wins every suite:** 222.94 tok/s mean, 4.9% above the adaptive default. Past N=2, tokens per round grow only to 2.57 while decode falls below Plain at N=4 and N=6.
- **Every depth from N=1 to N=4 beats TensorFold's adaptive Metal MTP** (141.94 tok/s). Loaded memory is 58.14 GB at every N ≥ 1 (58.15 GB at N=4).

### 3.2 DGX Spark SGLang NEXTN steps

Sources: [`results/spark-sglang-fp8-plain.json`](results/spark-sglang-fp8-plain.json) for N=0, [`results/spark-sglang-fp8-mtp.json`](results/spark-sglang-fp8-mtp.json) with [`results/serve_spark-sglang-fp8-mtp.log`](results/serve_spark-sglang-fp8-mtp.log) for N=3, and `results/sweep_spark-sglang-fp8-mtp-n{1,2,4,6}.json` with matching serve logs. N is `--speculative-num-steps` with `topk=1`, so each round verifies N+1 tokens (SGLang logs it as `EAGLE`).

| Setting | Mean decode | Coding (n=12) | LiveCodeBench (n=12) | Knowledge Work (n=8) | Speedup vs N=0 | Acceptance | Tokens per round |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plain | 32.17 tok/s | 32.34 tok/s | 32.34 tok/s | 31.66 tok/s | 1.00× | — | — |
| N=1 | 48.08 tok/s | **48.18 tok/s** | 48.86 tok/s | 46.77 tok/s | 1.50× | 82.9% (28/32) | 1.84 |
| N=2 | **48.74 tok/s** | 46.96 tok/s | **50.77 tok/s** | **48.37 tok/s** | 1.51× | 64.2% (30/32) | 2.31 |
| N=3 (default) | 45.57 tok/s | 43.58 tok/s | 47.98 tok/s | 44.93 tok/s | 1.42× | 48.4% (30/32) | 2.48 |
| N=4 | 38.75 tok/s | 37.08 tok/s | 41.62 tok/s | 36.95 tok/s | 1.21× | 36.1% (31/32) | 2.47 |
| N=6 | 31.45 tok/s | 30.12 tok/s | 33.37 tok/s | 30.60 tok/s | 0.98× | 25.1% (31/32) | 2.54 |

- **N=2 is 7.0% above the N=3 default** (48.74 vs 45.57 tok/s); Coding peaks at N=1. N=6 falls below Plain, at 0.98×.
- **Even the best SGLang depth stays below TensorFold's adaptive CUDA MTP** (48.74 vs 61.43 tok/s).

### 3.3 DGX Spark SGLang DFlash2 block size

Sources: [`results/spark-sglang-fp8-plain.json`](results/spark-sglang-fp8-plain.json) for B=1, [`results/spark-sglang-fp8-dflash2.json`](results/spark-sglang-fp8-dflash2.json) with [`results/serve_spark-sglang-fp8-dflash2.log`](results/serve_spark-sglang-fp8-dflash2.log) for B=8, and `results/sweep_spark-sglang-fp8-dflash2-bs{2,4,6}.json` with matching serve logs. A block of B tokens carries B−1 drafts (0, 1, 3, 5, 7 on the chart).

| Setting | Mean decode | Coding (n=12) | LiveCodeBench (n=12) | Knowledge Work (n=8) | Speedup vs N=0 | Acceptance | Tokens per round |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plain (B=1) | 32.17 tok/s | 32.34 tok/s | 32.34 tok/s | 31.66 tok/s | 1.00× | — | — |
| B=2 | 43.58 tok/s | 42.35 tok/s | 45.38 tok/s | 42.73 tok/s | 1.35× | 77.6% (30/32) | 1.78 |
| B=4 | 63.81 tok/s | **57.63 tok/s** | 72.04 tok/s | 60.72 tok/s | 1.98× | 56.5% (30/32) | 2.77 |
| B=6 | 68.13 tok/s | 56.55 tok/s | 84.25 tok/s | **61.30 tok/s** | 2.12× | 41.6% (29/32) | 3.17 |
| B=8 (default) | **71.86 tok/s** | 55.12 tok/s | **96.27 tok/s** | 60.34 tok/s | 2.23× | 31.9% (29/32) | 3.42 |
| B=12 | startup failed | — | — | — | — | — | — |
| B=16 | startup failed | — | — | — | — | — | — |

- **Each suite peaks at a different block size:** Coding at B=4, Knowledge Work at B=6, LiveCodeBench at B=8. The mean peaks at B=8 only because LiveCodeBench keeps climbing. From B=4 to B=8, Coding drops 2.51 tok/s and Knowledge Work moves by less than 1 tok/s. TensorFold's adaptive DFlash2 (73.38 tok/s) still edges out SGLang's best B.
- **B=12 and B=16 never served a request.** Both loaded the target and draft (1.38 GB at B=12, 1.33 GB at B=16), then SGLang's verdict was `ValueError: Loaded weights leave no GPU memory for the KV cache under --mem-fraction-static=0.68` ([bs12 log](results/serve_sweep_spark-sglang-fp8-dflash2-bs12.log), [bs16 log](results/serve_sweep_spark-sglang-fp8-dflash2-bs16.log)). The logs suggest minimums of 0.516 and 0.524, both below 0.68, so they don't show which allocation ran out. These runs were not retried.

<details><summary>How sweep acceptance is counted</summary>

- **oMLX:** each prompt's `MTP[i]` record gives `tok/cycle` (tokens per round) and `accept=a/d`. In each sweep log, `MTP[0]` is warmup and `MTP[1..32]` are the prompts in order (Coding 1–12, LiveCodeBench 13–24, Knowledge Work 25–32). Acceptance is total accepted / total drafted.
- **SGLang:** each request's `Prefill batch` group is matched in send order to its JSON row (new-token count = `prompt_tokens`). Tokens per round is the mean `accept len` over that request's single-request `Decode batch` snapshots. Then rounds = completion tokens / tokens per round, drafted = rounds × draft count, accepted = completion tokens − rounds. Re-running this on the N=3 log reproduces Section 4's 2.48 overall and 2.37 / 2.55 / 2.56 per suite. Snapshots come every 2 s, so short replies have none; the fraction in the Acceptance column counts prompts with snapshots. Decode always covers all 32.

</details>

### 3.4 SpecBench sweep charts

[merveenoyan/specbench](https://github.com/merveenoyan/specbench) (`speculation_benchmark.visualize.generate_visualizations`) renders these from [`results/specbench_sweep_m5u_omlx.json`](results/specbench_sweep_m5u_omlx.json), [`results/specbench_sweep_spark_sglang_mtp.json`](results/specbench_sweep_spark_sglang_mtp.json), and [`results/specbench_sweep_spark_sglang_dflash2.json`](results/specbench_sweep_spark_sglang_dflash2.json) via [`scripts/export_specbench_sweeps.py`](scripts/export_specbench_sweeps.py). Each suite is a series with its own dashed N=0 baseline. SGLang's Coding and LiveCodeBench baselines coincide at 32.34 tok/s, so they share one line. The only change from upstream is layout: matrix cell text is split onto three lines and baseline tags move below the lines so they don't cover the curves. The data and series are unchanged.

**M5 Ultra, oMLX MTP depth**

[![oMLX MTP decode throughput by suite vs depth N, rendered by merveenoyan/specbench](charts/specbench_sweep_m5u_omlx_throughput.png)](charts/specbench_sweep_m5u_omlx_throughput.png)

<details><summary>Full dashboard and acceptance chart</summary>

[![oMLX MTP depth sweep dashboard rendered by merveenoyan/specbench](charts/specbench_sweep_m5u_omlx_dashboard.png)](charts/specbench_sweep_m5u_omlx_dashboard.png)

[![oMLX MTP acceptance by suite vs depth N, rendered by merveenoyan/specbench](charts/specbench_sweep_m5u_omlx_acceptance.png)](charts/specbench_sweep_m5u_omlx_acceptance.png)

</details>

**DGX Spark, SGLang NEXTN steps**

[![SGLang NEXTN decode throughput by suite vs steps N, rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_mtp_throughput.png)](charts/specbench_sweep_spark_sglang_mtp_throughput.png)

<details><summary>Full dashboard and acceptance chart</summary>

[![SGLang NEXTN steps sweep dashboard rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_mtp_dashboard.png)](charts/specbench_sweep_spark_sglang_mtp_dashboard.png)

[![SGLang NEXTN acceptance by suite vs steps N, rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_mtp_acceptance.png)](charts/specbench_sweep_spark_sglang_mtp_acceptance.png)

</details>

**DGX Spark, SGLang DFlash2 block size**

[![SGLang DFlash2 decode throughput by suite vs drafted tokens B-1, rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_dflash2_throughput.png)](charts/specbench_sweep_spark_sglang_dflash2_throughput.png)

<details><summary>Full dashboard and acceptance chart</summary>

[![SGLang DFlash2 block-size sweep dashboard rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_dflash2_dashboard.png)](charts/specbench_sweep_spark_sglang_dflash2_dashboard.png)

[![SGLang DFlash2 acceptance by suite vs drafted tokens B-1, rendered by merveenoyan/specbench](charts/specbench_sweep_spark_sglang_dflash2_acceptance.png)](charts/specbench_sweep_spark_sglang_dflash2_acceptance.png)

</details>

Dashboard memory bars are loaded-weight footprints from the serve logs. For SGLang, the "Extra Speculator" bar is the draft model's own `mem usage` line. It varies from 1.12 to 4.23 GB for the same MTP head across runs, so treat it as approximate.

---

## 4. Speculation economics and latency

Acceptance comes from SSE speculative metadata on TensorFold (n=32), `MTP[uid]` log records on oMLX (n=32), and aligned single-request `Decode batch` log snapshots on SGLang (30/32 prompts for MTP, 29/32 for DFlash2; replies under 32 tokens finish between 2 s log ticks).

| Arm | Drafted tokens | Accepted tokens | Acceptance (accepted / drafted) | Tokens per round, Coding / LCB / KW | Mean tokens per round | Stream ITL p50 | Timing note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 10.84 ms | 1 token per step |
| `m5u-oq8-mtp` | 26,034 | 15,022 | 57.70% | 2.20 / 2.23 / 2.36 | 2.250 | 14.94 ms | +4.10 ms per round vs Plain |
| `m5u-oq8-dflash2` | 28,208 | 15,677 | 55.58% | 2.14 / 2.71 / 2.70 | 2.494 | 20.01 ms | +9.17 ms per round vs Plain |
| `m5u-omlx-oq8-plain` | 0 | 0 | — | — | — | 103.70 ms | SSE chunked, about 18 tokens per flush |
| `m5u-omlx-oq8-mtp` | 19,462 | 13,781 | **70.81%** | 2.04 / 2.31 / 2.44 | 2.239 | 101.91 ms | SSE chunked; exact `MTP[uid]` counts |
| `spark-fp8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 31.92 ms | 1 token per step |
| `spark-fp8-mtp` | 23,926 | 14,847 | 62.05% | 2.18 / 2.51 / 2.43 | 2.366 | 37.43 ms | +5.51 ms per round vs Plain |
| `spark-fp8-dflash2` | 40,764 | 17,342 | 42.54% | 2.58 / 3.76 / 3.12 | 3.154 | 41.99 ms | +10.07 ms per round vs Plain |
| `spark-sglang-fp8-plain` | 0 | 0 | — | — | — | 31.09 ms | FlashInfer verify/decode |
| `spark-sglang-fp8-mtp` | 32,409 | 15,682 | 48.39% | 2.37 / 2.55 / 2.56 | 2.483 | 55.53 ms | 3 steps per round (1+3 tokens) |
| `spark-sglang-fp8-dflash2` | 57,729 | 18,444 | 31.95% | 2.87 / **4.09** / 3.35 | **3.422** | 52.63 ms | B=8 (1+7 tokens) |

[![Speculation acceptance yield vs decode speed across all SpecBench greedy prompts](charts/speculation_acceptance.png)](charts/speculation_acceptance.png)

- **On M5 Ultra, round cost decides.** TensorFold Plain steps in 10.84 ms, so DFlash2's +9.17 ms (+84.6%) outweighs its higher yield (2.494 vs 2.250) and MTP wins, 141.9 vs 119.8 tok/s. oMLX MTP's 70.81% acceptance (2.239 tokens per round) lifts its 178.1 tok/s Plain (about 5.6 ms per token) by 19.3%, to 212.4 tok/s.
- **On Spark, the ratio flips.** A 31–32 ms Plain step makes TensorFold DFlash2's +10.07 ms (+31.5%) cheap for 3.154 tokens per round, giving 2.35×. SGLang DFlash2 averages 3.422 (4.086 on LiveCodeBench), while SGLang `NEXTN` spends about 55.5 ms per round against TensorFold MTP's 37.4 ms.
- **oMLX ITL measures HTTP flushes, not decode steps.** oMLX sends about 18–21 tokens per SSE flush (102–104 ms per chunk), so its ITL bars are hatched on the chart below.

Latency at c=1 over the same 32 prompts, from `specbench_greedy.<arm>.overall` in [`results/summary_tables.json`](results/summary_tables.json): TTFT mean and p95, SSE ITL p50, and effective time per token (1000 / mean decode), all in ms, lower is better. ITL p50 × mean decode gives about 18 tokens per flush on oMLX Plain and about 22 on oMLX MTP; their effective per-token times are 5.6 ms and 4.7 ms. The widest TTFT tail is Spark SGLang MTP: 694 ms mean, 2,823 ms p95.

[![Single-stream TTFT mean and p95 beside SSE ITL p50 and effective ms per token, with oMLX chunk-flush cadence marked](charts/latency_ttft_itl.png)](charts/latency_ttft_itl.png)

---

## 5. Multi-stream concurrency scaling

Eight coding prompts at c=1, 4, and 8 (3,620–3,640 output tokens on TensorFold; 3,055–3,624 on oMLX and SGLang, where early EOS on some coding prompts changes lengths). Throughput in tok/s (higher is better), TTFT in s (lower is better).

| Arm | c=1 agg / per-stream | c=4 agg / per-stream | c=8 agg / per-stream | c=1 TTFT mean / p95 | c=4 TTFT mean / p95 | c=8 TTFT mean / p95 |
| --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 96.26 / 98.93 | 208.59 / 58.83 | 216.51 / 30.17 | 0.137 / 0.163 | 0.365 / 0.617 | 0.731 / 1.260 |
| `m5u-oq8-mtp` | 140.24 / 149.26 | 184.66 / 55.06 | 218.89 / 32.82 | 0.143 / 0.169 | 0.348 / 0.663 | 0.769 / 1.336 |
| `m5u-oq8-dflash2` | 125.86 / 138.18 | 174.12 / 52.16 | 185.59 / 28.74 | 0.154 / 0.183 | **0.325** / 0.714 | 0.830 / 1.461 |
| `m5u-omlx-oq8-plain` | 177.19 / 182.94 | **284.84 / 95.54** | **386.66 / 60.39** | 0.093 / 0.100 | 0.584 / 1.428 | 0.774 / 1.462 |
| `m5u-omlx-oq8-mtp` | **210.13 / 219.54** | 258.51 / 87.71 | 348.79 / 50.77 | **0.091 / 0.099** | 0.553 / 1.293 | **0.553 / 0.882** |
| `spark-fp8-plain` | 31.43 / 31.75 | 78.00 / 21.84 | 110.64 / 15.58 | 0.181 / 0.194 | 0.461 / 0.724 | 0.941 / 1.442 |
| `spark-fp8-mtp` | 57.96 / 60.38 | 116.97 / 36.02 | **159.14** / 24.07 | 0.190 / 0.207 | 0.439 / 0.808 | 1.027 / 1.604 |
| `spark-fp8-dflash2` | **65.93 / 74.18** | **124.99 / 43.05** | 139.95 / 24.86 | 0.202 / 0.220 | 0.470 / 0.866 | 1.084 / 1.699 |
| `spark-sglang-fp8-plain` | 32.16 / 32.51 | 85.28 / 24.89 | 124.89 / 18.20 | 0.176 / 0.200 | **0.353 / 0.447** | 0.679 / 0.704 |
| `spark-sglang-fp8-mtp` | 43.53 / 45.70 | 96.29 / 31.96 | 147.70 / 23.10 | 0.214 / 0.262 | 0.494 / 0.665 | 0.647 / **0.697** |
| `spark-sglang-fp8-dflash2` | 60.74 / 74.14 | 106.91 / 44.49 | 145.35 / **30.99** | 0.206 / 0.234 | 0.384 / 0.457 | **0.640** / 0.702 |

[![Multi-stream concurrency scaling: aggregate throughput, per-stream decode, and TTFT](charts/concurrency_scaling.png)](charts/concurrency_scaling.png)

- **On M5 Ultra, Plain overtakes MTP by c=4 on both engines:** oMLX 284.84 vs 258.51 tok/s, TensorFold 208.59 vs 184.66. oMLX Plain reaches 386.66 tok/s aggregate at c=8 (60.39 per stream).
- **On Spark at c=8, TensorFold MTP has the top aggregate (159.14 tok/s).** SGLang wins Plain (124.89 vs 110.64), DFlash2 (145.35 vs 139.95 aggregate, 30.99 vs 24.86 per stream), and p95 TTFT (about 0.70 s on all three arms vs 1.44–1.70 s).

---

## 6. Cold prefill and long-context decode

Two passes (pass 1 warms kernels, pass 2 is steady) at 1,969, 7,334, and 27,859 input tokens, 128 output tokens, prompt cache off, `cached_tokens == 0`. Each cell is TTFT / prefill rate; higher tok/s is better.

| Arm | Pass 2, 1,969 tok | Pass 2, 7,334 tok | Pass 2, 27,859 tok | Post-prefill decode at 2K / 8K / 28K | Pass 1, 27,859 tok |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 0.645 s / 3,058.0 tok/s | 2.499 s / 2,937.5 tok/s | 9.725 s / 2,866.7 tok/s | 95.05 / 94.72 / 94.72 tok/s | 12.269 s / 2,271.8 tok/s |
| `m5u-oq8-mtp` | 0.662 s / 2,979.4 tok/s | 2.554 s / 2,874.2 tok/s | 9.894 s / 2,817.4 tok/s | 154.10 / 137.03 / 136.13 tok/s | 9.979 s / 2,793.7 tok/s |
| `m5u-oq8-dflash2` | 0.727 s / 2,711.9 tok/s | 2.635 s / 2,785.1 tok/s | 9.864 s / 2,826.0 tok/s | 124.84 / 107.86 / 114.40 tok/s | 11.825 s / 2,357.2 tok/s |
| `m5u-omlx-oq8-plain` | **0.232 s / 8,502.4 tok/s** | **0.756 s / 9,706.4 tok/s** | **2.876 s / 9,685.9 tok/s** | 176.77 / 167.79 / 160.02 tok/s | 3.229 s / 8,628.8 tok/s |
| `m5u-omlx-oq8-mtp` | 0.233 s / 8,448.1 tok/s | 0.777 s / 9,434.3 tok/s | 2.980 s / 9,350.0 tok/s | **212.07 / 170.14 / 179.66 tok/s** | **3.084 s / 9,034.2 tok/s** |
| `spark-fp8-plain` | **0.485 s / 4,083.6 tok/s** | 1.625 s / 4,530.4 tok/s | 6.348 s / 4,398.4 tok/s | 31.07 / 31.07 / 30.79 tok/s | 6.406 s / 4,357.9 tok/s |
| `spark-fp8-mtp` | 0.499 s / 3,982.3 tok/s | 1.653 s / 4,448.5 tok/s | 6.688 s / 4,173.9 tok/s | 58.51 / 57.13 / 59.94 tok/s | 6.703 s / 4,164.7 tok/s |
| `spark-fp8-dflash2` | 0.511 s / 3,879.1 tok/s | 1.707 s / 4,310.4 tok/s | 6.789 s / 4,111.7 tok/s | 61.82 / 59.35 / **69.08 tok/s** | 6.998 s / 3,988.9 tok/s |
| `spark-sglang-fp8-plain` | 0.494 s / 3,987.4 tok/s | **1.567 s / 4,681.3 tok/s** | **5.918 s / 4,707.4 tok/s** | 31.71 / 31.64 / 31.53 tok/s | 6.790 s / 4,102.7 tok/s |
| `spark-sglang-fp8-mtp` | 0.512 s / 3,845.6 tok/s | 1.694 s / 4,329.6 tok/s | 6.207 s / 4,488.5 tok/s | 43.24 / 48.69 / 42.90 tok/s | 7.956 s / 3,501.4 tok/s |
| `spark-sglang-fp8-dflash2` | 0.552 s / 3,564.2 tok/s | 1.666 s / 4,402.8 tok/s | 5.975 s / 4,662.4 tok/s | **73.95** / 46.53 / 56.81 tok/s | **6.393 s / 4,357.8 tok/s** |

[![Cold prefill throughput and post-prefill long-context decode](charts/prefill_and_ttft.png)](charts/prefill_and_ttft.png)

- **oMLX makes M5 Ultra the prefill leader:** 9,685.9 tok/s at 27,859 tokens is 2.06× Spark SGLang (4,707.4), 2.20× Spark TensorFold (4,398.4), and 3.38× TensorFold on the same M5 Ultra (2,866.7). At 27,859 tokens, SGLang is about 7% faster than TensorFold on Spark (5.92–6.21 s vs 6.35–6.79 s), using FlashInfer GDN prefill and FP4 KV.
- **Decode holds up at 28K context:** oMLX MTP 179.66 tok/s (Plain 160.02), Spark TF DFlash2 69.08, Spark SGLang DFlash2 56.81.

---

## 7. Greedy vs model-card sampling

Matched 16-prompt subset (6 coding, 6 LiveCodeBench, 4 knowledge work), greedy (T=0) vs the model card (`temperature=1.0, top_p=0.95, top_k=20, seed=1234`).

| Arm | Greedy decode (n=16) | Card sampling decode (n=16) | Card / Greedy | Greedy tokens per round | Card tokens per round |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 90.75 tok/s | 90.90 tok/s | 1.002× | 1.005 | 1.006 |
| `m5u-oq8-mtp` | 144.29 tok/s | 134.54 tok/s | 0.932× | 2.296 | 2.194 |
| `m5u-oq8-dflash2` | 119.66 tok/s | 121.20 tok/s | 1.013× | 2.512 | 2.453 |
| `m5u-omlx-oq8-plain` | 178.16 tok/s | 178.75 tok/s | 1.003× | — | — |
| `m5u-omlx-oq8-mtp` | **214.39 tok/s** | **198.24 tok/s** | 0.925× | 2.282 | 2.124 |
| `spark-fp8-plain` | 31.17 tok/s | 31.33 tok/s | 1.005× | 1.005 | 1.010 |
| `spark-fp8-mtp` | 61.96 tok/s | 58.67 tok/s | 0.947× | 2.405 | 2.250 |
| `spark-fp8-dflash2` | 74.11 tok/s | 69.99 tok/s | 0.944× | 3.189 | 2.997 |
| `spark-sglang-fp8-plain` | 32.20 tok/s | 28.09 tok/s | 0.872× | — | — |
| `spark-sglang-fp8-mtp` | 46.13 tok/s | 42.28 tok/s | 0.917× | 2.494 | 2.294 |
| `spark-sglang-fp8-dflash2` | **76.21 tok/s** | **73.01 tok/s** | 0.958× | **3.521** | **3.373** |

[![Matched 16-prompt greedy vs model-card sampling throughput and acceptance](charts/sampling_greedy_vs_card.png)](charts/sampling_greedy_vs_card.png)

Card sampling trims 0.06–0.20 tokens per round, costing 4.2–8.3% decode on most speculative arms, and SGLang Plain loses 12.8% to sampler overhead (28.09 vs 32.20 tok/s). On this 16-prompt subset, SGLang DFlash2 edges out TensorFold DFlash2 under both modes (76.21 → 73.01 vs 74.11 → 69.99 tok/s) because it keeps 3.373 tokens per round even at T=1.0.

---

## 8. Greedy parity verification

Four deterministic 256-token prompts (`temperature=0`, `seed=1234`), checked by `output_sha256` against each engine's Plain run. Hash prefixes shown; SGLang lists Plain / MTP / DFlash2.

| Prompt | M5U TF exact (3/3) | M5U oMLX exact (2/2) | Spark TF exact (3/3) | Spark SGLang exact | SGLang shared prefix, P vs M / P vs D | M5U TF vs oMLX prefix | Spark TF vs SGLang prefix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `parity-rust-csv` | Yes (`96b7be33`) | Yes (`5fbbe8bb`) | Yes (`d1a24dc6`) | **No** (`6fc8f92d` / `14cfd8ce` / `87be1a48`) | 154 / 154 chars | 382 chars (lstrip) | 125 chars |
| `parity-dp-paths` | Yes (`6cdbf61c`) | Yes (`0715d625`) | Yes (`965bd28c`) | **No** (`386c3e6d` / `e4dd2144` / `d4835fd3`) | 231 / 231 chars | 150 chars (lstrip) | 150 chars |
| `parity-sql-cte` | Yes (`5cf4a221`) | Yes (`21533fac`) | Yes (`dc80f83b`) | **No** (`3f2fa19a` / `b8f68224` / `99ddbf95`) | 10 / 145 chars | 414 chars (lstrip) | 137 chars |
| `parity-essay` | Yes (`f5a013a7`) | Yes (`efd7b935`) | Yes (`a1a32e6f`) | **No** (`c09a72b7` / `808a73ca` / `d6c79c41`) | 114 / 114 chars | 114 chars (lstrip) | 204 chars |

- **TensorFold and oMLX keep exact token identity with speculation on** for every prompt. oMLX drops the leading blank line TensorFold emits, so cross-engine prefixes are compared after lstrip (114–414 chars).
- **SGLang `PR #55182` matches 0/4.** Outputs share 114–231 characters before an FP8/FP4-KV accumulation-order difference between single-token decode and batched verify (4 or 8 tokens) flips a near-tied argmax. The exception is `parity-sql-cte` Plain vs MTP, which splits after 10 characters ("We need a recursive CTE..." vs "We need a PostgreSQL query...").

---

## 9. Reproducibility and artifacts

- **Credit:** prompt suites (coding, LiveCodeBench, knowledge work), the 4-panel dashboard, its three standalone panels, and the nine sweep charts are sourced from and rendered with [merveenoyan/specbench](https://github.com/merveenoyan/specbench) (`speculation_benchmark.visualize.generate_visualizations`); the two cross-host overlays reuse merveenoyan/specbench's light theme and card helpers.
- **Frozen inputs:** [`scripts/freeze_specbench.py`](scripts/freeze_specbench.py) writes [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) from merveenoyan/specbench.
- **Harness:** [`scripts/run_specbench_tf.py`](scripts/run_specbench_tf.py) streams `/v1/chat/completions` with `seed=1234` and records decode, TTFT, `cached_tokens`, ITL percentiles, speculative counters, c=1/4/8 concurrency, and two-pass cold prefill.
- **Spark patch:** [`scripts/0008-flashnext-cuda-fp8-block128.patch`](scripts/0008-flashnext-cuda-fp8-block128.patch) adds `.fp8` (`"fp8-block128"`) expert and scale loading, `f32`/`bf16` scale-inverse probing, and memory-floor estimation to `tensorfold-native 1.3.8`.
- **Raw results:** [`results/`](results/) holds per-arm JSON and serve logs. Derived files: [`results/summary_tables.json`](results/summary_tables.json), [`results/specbench_summary.json`](results/specbench_summary.json), and `results/specbench_sweep_*.json`.
- **Charts:** all in [`charts/`](charts/).
  - [`scripts/make_charts.py`](scripts/make_charts.py) writes `summary_tables.json` and 9 charts: headline, specbench_suites, specbench_prompt_distribution, draft_token_sweep_comparison, speculation_acceptance, latency_ttft_itl, concurrency_scaling, prefill_and_ttft, sampling_greedy_vs_card.
  - [`scripts/export_specbench_dashboard.py`](scripts/export_specbench_dashboard.py) writes `specbench_summary.json` and 4 charts: specbench_dashboard, specbench_throughput_speedup, specbench_acceptance_rate, specbench_memory_overhead.
  - [`scripts/export_specbench_sweeps.py`](scripts/export_specbench_sweeps.py) reads `draft_sweeps` and writes the three sweep JSON files and 9 charts: `charts/specbench_sweep_{m5u_omlx,spark_sglang_mtp,spark_sglang_dflash2}_{throughput,acceptance,dashboard}.png`. It also writes 2 cross-host overlays: [`charts/specbench_m5u_vs_spark_mtp.png`](charts/specbench_m5u_vs_spark_mtp.png) (oMLX MTP vs SGLang NEXTN) and [`charts/specbench_m5u_vs_spark_best.png`](charts/specbench_m5u_vs_spark_best.png) (oMLX MTP vs SGLang DFlash2).
- **Run order:** `uv run --project <specbench checkout> python scripts/make_charts.py`, then `export_specbench_dashboard.py` and `export_specbench_sweeps.py` in the same environment. Re-running `make_charts.py` on unchanged results reproduces `summary_tables.json` byte for byte.
