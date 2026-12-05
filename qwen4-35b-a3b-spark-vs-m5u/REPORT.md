# Qwen4-35B-A3B True 8-Bit SpecBench: M5 Ultra (TensorFold vs oMLX) vs DGX Spark (TensorFold vs SGLang)

> **Benchmark scope & credit:** Controlled 11-arm comparison of **Qwen4-35B-A3B** (`qwen4_moe`, 40 layers, `hidden_size=2048`, 256 routed experts `top_k=8` + 1 shared expert, native 1M context) at true 8-bit precision across **Apple M5 Ultra** (30-core CPU, 64-core GPU, Metal 4, 256 GiB unified memory, macOS 27.0 build 26A428) running `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` (`29cb24835d3c523ee1a1ebc70e29a33d450f61c0`, `8-bit, group 64`, 57.79 GiB weights) and **NVIDIA DGX Spark** (GB10, 121.63 GiB unified memory, driver 580.173.02, CUDA 13.0, Ubuntu 24.04.4 LTS) running `Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`, BF16 trunk + FP8 block-128 experts + FP8 PLE). Engines compared: **TensorFold `v1.3.8`** (Metal 4 on M5 Ultra; ReleaseFast SM121 + Patch `0008` on DGX Spark), **oMLX `v0.8.5`** (compiled custom Metal kernels on M5 Ultra), and **SGLang `PR #55182`** (`lmsysorg/sglang:qwen4`, `0.5.24.dev1+gcd1dc28` on DGX Spark). Prompt suites and [`charts/specbench_dashboard.png`](charts/specbench_dashboard.png) are powered by **[`merveenoyan/specbench`](https://github.com/merveenoyan/specbench)** (32 greedy prompts across `coding`, `livecodebench`, and `knowledge_work`, 16 matched `T=1.0` sampling prompts, 4 parity prompts, concurrency `c=1/4/8`, and two-pass cold prefill at `1,969 / 7,334 / 27,859` tokens). Raw artifacts live in [`results/`](./results/).

## TL;DR

- **Apple M5 Ultra `oMLX v0.8.5` with compiled custom Metal kernels is the fastest overall stack by a wide margin:** **178.1 tok/s Plain** (1.94x TensorFold `oQ8e` Plain's 91.7 tok/s) and **212.4 tok/s Lightning MTP** (1.19x oMLX Plain, peaking at **221.6 tok/s** on LiveCodeBench), scaling to **386.7 tok/s aggregate at `c=8`** and **9,686 tok/s** (`2.88 s` TTFT) on a cold `27,859`-token prefill (`3.38x` TensorFold's `2,867 tok/s`). *Note: `oMLX v0.8.5` does not support DFlash2 on `qwen4_exp`, so only Plain and Lightning MTP arms exist.*
- **Within TensorFold `v1.3.8`, M5 Ultra leads decode across all concurrency levels (`141.9 tok/s` MTP at `c=1`, `218.9 tok/s` at `c=8`), while DGX Spark leads TF prefill (`4,530 tok/s` vs `3,058 tok/s`).**
- **On NVIDIA DGX Spark (`FP8`), TensorFold + Patch `0008` and SGLang `PR #55182` tie closely on Plain (`31.2` vs `32.2 tok/s`) and DFlash2 single-stream (`73.4` vs `71.9 tok/s`), while diverging by drafter and suite:** SGLang DFlash2 (`bs=8`) hits **96.3 tok/s** mean (**146.5 tok/s** prompt peak) on LiveCodeBench vs TensorFold DFlash2's **87.4 tok/s** (`114.1` peak), whereas TensorFold MTP beats SGLang MTP cleanly (**61.4** vs **45.6 tok/s** at `c=1`, **159.1** vs **147.7 tok/s** at `c=8`). SGLang `PR #55182` defaults to FP4 KV cache (`torch.float4_e2m1fn_x2`) and leads Spark prefill at **4,707 tok/s** (`5.92 s` on `27,859` tokens).
- **Greedy parity (`4/4` prompts):** TensorFold (`3/3` on M5 Ultra, `3/3` on Spark) and oMLX (`2/2` on M5 Ultra) produce bit-for-bit identical `output_sha256` hashes between Plain and speculative decoding. SGLang `PR #55182` shows `0/4` exact SHA-256 matches across Plain, MTP, and DFlash2 (`10–231` shared leading characters before floating-point tie-breaks diverge across single-token decode vs batched target verify).

![Headline 11-arm Qwen4-35B-A3B throughput comparison](charts/headline.png)

## Contents

1. [Benchmark Matrix & Engine Constraints](#1-benchmark-matrix--engine-constraints)
2. [Official `merveenoyan/specbench` Dashboard](#2-official-merveenoyanspecbench-dashboard)
3. [Greedy Parity & Cross-Engine Verification](#3-greedy-parity--cross-engine-verification)
4. [Single-Stream SpecBench Throughput](#4-single-stream-specbench-throughput)
5. [Speculation Economics: Acceptance Yield vs Round Latency](#5-speculation-economics-acceptance-yield-vs-round-latency)
6. [Multi-Stream Concurrency Scaling (`c = 1, 4, 8`)](#6-multi-stream-concurrency-scaling-c--1-4-8)
7. [Cold Prefill Scaling & Long-Context Decode](#7-cold-prefill-scaling--long-context-decode)
8. [Greedy vs Model-Card Sampling (`T=1.0`, `top_p=0.95`)](#8-greedy-vs-model-card-sampling-t10-top_p095)
9. [Reproducibility, Credit & Artifacts](#9-reproducibility-credit--artifacts)

---

## 1. Benchmark Matrix & Engine Constraints

| Arm ID | Host / Engine | Weight Checkpoint & KV Format | Speculative Mode | Weight Footprint | Cold Load / Startup |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, g64`) | Off (`--no-drafts`) | 57.79 GiB | 25.0 s |
| `m5u-oq8-mtp` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, g64`) | Built-in MTP (`N<=3`) | 57.79 GiB | 8.5 s |
| `m5u-oq8-dflash2` | M5 Ultra · TensorFold `v1.3.8` | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, g64`) | `Qwen4-35B-A3B-Dflash2` (`N<=7`) | 57.79 GiB + draft KV | 11.4 s |
| `m5u-omlx-oq8-plain` | M5 Ultra · oMLX `v0.8.5` | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, g64`) | Off (`no_spec`) | 58.14 GiB (RSS) | 8.1 s |
| `m5u-omlx-oq8-mtp` | M5 Ultra · oMLX `v0.8.5` | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, g64`) | Lightning MTP (`N<=3`) | 58.14 GiB (RSS) | 6.4 s |
| `spark-fp8-plain` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | Off (`--no-drafts`) | 56.05 GiB | 70.7 s |
| `spark-fp8-mtp` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | Built-in MTP (`N<=3`) | 56.05 GiB + draft KV | 77.7 s |
| `spark-fp8-dflash2` | DGX Spark · TensorFold `v1.3.8` + P0008 | `Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 b128) | `Qwen4-35B-A3B-Dflash2` (`N<=7`) | 56.05 GiB + draft KV | 78.2 s |
| `spark-sglang-fp8-plain` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV default (`fp4_e4m3_block16`) | Off | 53.92 GiB weights | 215.2 s weights (+CUDA graphs) |
| `spark-sglang-fp8-mtp` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV default | `NEXTN` (`steps=3, topk=1, draft=4`) | 56.06 + 4.23 GiB weights | 212.5 s weights (+CUDA graphs) |
| `spark-sglang-fp8-dflash2` | DGX Spark · SGLang `PR #55182` | `Qwen4-35B-A3B-FP8`, FP4 KV default | `DFLASH` (`Qwen4-35B-A3B-Dflash2`, `bs=8`) | 55.84 + 1.37 GiB weights | 201.6 s weights (+CUDA graphs) |

Key configuration and methodology notes:

1. **Quantization formats & shared tokenizer:** M5 Ultra runs `oQ8e` (`8-bit`, group 64 with oMLX overrides), while DGX Spark runs `Qwen/Qwen4-35B-A3B-FP8` (`F8_E4M3` with `128x128` block `F32` `weight_scale_inv` for routed experts and FP8 PLE, added to TensorFold via [`scripts/0008-flashnext-cuda-fp8-block128.patch`](scripts/0008-flashnext-cuda-fp8-block128.patch)). Both checkpoints omit `tokenizer.json` / `chat_template.jinja`, so every engine uses the tokenizer files from `mlx-community/Qwen4-35B-A3B-6bit` (`019909c`).
2. **oMLX `v0.8.5` custom Metal kernels & DFlash2 exclusion:** `m5u-omlx` ran with all five custom Metal kernels compiled (`attention`, `lowbit`, `oqh`, `quant_matmul`, `sparse_index` verified `available: true` in [`results/m5u_omlx_env.json`](results/m5u_omlx_env.json)), prompt caching disabled (`--no-cache --hot-cache-max-size 0`), `xgrammar 0.2.9`, `mlx 0.32.5`, and `mlx-lm 0.32.3.dev8`. Because `oMLX v0.8.5` runs `qwen4_exp` through `VLMBatchedEngine` without DFlash2 support, no `m5u-omlx-oq8-dflash2` arm exists.
3. **SGLang `PR #55182` KV default & memory budget:** SGLang ran inside `lmsysorg/sglang:qwen4` checked out at `b69214f3` (`qwen4_exp_has_capture: true`, `torch 2.14.1+cu130`, `flashinfer 0.7.4`, `sgl_kernel 0.4.11`) with `--disable-radix-cache --context-length 65536 --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer --mamba-ssm-dtype bfloat16`. SGLang `PR #55182` enables `kv_cache_dtype="fp4_e4m3_block16"` (`torch.float4_e2m1fn_x2`) and `ple_offload_embedding=True` by default, and speculative runs require `--mem-fraction-static 0.68` (initial `--mem-fraction-static 0.60` failed with `ValueError: Loaded weights leave no GPU memory for the KV cache` when loading target + 4.23 GiB MTP head inside 112.2 GiB available memory).
4. **Timing definition:** TensorFold reports server-side decode timing in SSE metadata (`server_decode_tok_s`), matching client streaming within `<= 0.03 tok/s`. `oMLX` and `SGLang` do not emit per-request TensorFold decode-timing trailers, so their single-stream speeds use SSE client decode timing (`completion_tokens - 1` tokens / post-TTFT streaming window), matching TensorFold's client measurement path (`prefill_tok_s = prompt_tokens / ttft_s`, confirmed `cached_tokens == 0`).

---

## 2. Official `merveenoyan/specbench` Dashboard

Below is the 4-panel dashboard generated directly by [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench) (`speculation_benchmark.visualize.generate_visualizations`) from [`results/specbench_summary.json`](results/specbench_summary.json) via [`scripts/export_specbench_dashboard.py`](scripts/export_specbench_dashboard.py):

![Official SpecBench dashboard rendered by merveenoyan/specbench](charts/specbench_dashboard.png)

*(Chart rendered by `speculation_benchmark.visualize` from [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench); speculative rows are paired with their host/engine Plain baseline and pooled over the `n=32` greedy SpecBench sweep.)*

The same `generate_visualizations` call also writes three standalone panels, kept here at full width. All three are rendered by [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench) from the same [`results/specbench_summary.json`](results/specbench_summary.json) rows:

[![Decode throughput and speedup vs draft tokens, rendered by merveenoyan/specbench](charts/specbench_throughput_speedup.png)](charts/specbench_throughput_speedup.png)

[![Token acceptance rate vs requested draft tokens, rendered by merveenoyan/specbench](charts/specbench_acceptance_rate.png)](charts/specbench_acceptance_rate.png)

[![Peak memory per arm and speculator overhead, rendered by merveenoyan/specbench](charts/specbench_memory_overhead.png)](charts/specbench_memory_overhead.png)

*(Standalone charts rendered by `speculation_benchmark.visualize` from [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench). Mean decode is in tok/s (higher is better), acceptance in % of drafted tokens, and memory in GiB (lower is better). Memory bars are weight-loaded or RSS footprints, as listed in Section 1.)*

---

## 3. Greedy Parity & Cross-Engine Verification

Four deterministic 256-token prompts (`temperature=0`, `seed=1234`) verify whether enabling speculative decoding preserves exact token outputs against each engine's Plain baseline:

| Prompt ID | M5U TF Exact (3/3) | M5U oMLX Exact (2/2) | Spark TF Exact (3/3) | Spark SGLang Exact (P=M=D) | SGLang P vs M / P vs D Prefix | M5U TF vs oMLX Prefix | Spark TF vs SGLang Prefix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `parity-rust-csv` | Yes (`96b7be33`) | Yes (`5fbbe8bb`) | Yes (`d1a24dc6`) | **No** (`6fc8f92d` / `14cfd8ce` / `87be1a48`) | 154 / 154 chars | 382 chars (lstrip) | 125 chars |
| `parity-dp-paths` | Yes (`6cdbf61c`) | Yes (`0715d625`) | Yes (`965bd28c`) | **No** (`386c3e6d` / `e4dd2144` / `d4835fd3`) | 231 / 231 chars | 150 chars (lstrip) | 150 chars |
| `parity-sql-cte` | Yes (`5cf4a221`) | Yes (`21533fac`) | Yes (`dc80f83b`) | **No** (`3f2fa19a` / `b8f68224` / `99ddbf95`) | 10 / 145 chars | 414 chars (lstrip) | 137 chars |
| `parity-essay` | Yes (`f5a013a7`) | Yes (`efd7b935`) | Yes (`a1a32e6f`) | **No** (`c09a72b7` / `808a73ca` / `d6c79c41`) | 114 / 114 chars | 114 chars (lstrip) | 204 chars |

- **TensorFold & oMLX maintain 100% intra-engine token identity** across speculative runs on every parity prompt (`M5U TF 3/3`, `M5U oMLX 2/2`, `Spark TF 3/3`). Note that oMLX strips the leading blank newline that TensorFold emits (`shared_prefix_lstrip_chars`: `114–414` chars).
- **SGLang `PR #55182` does not preserve bitwise greedy determinism between Plain (`num_tokens=1`) and batched target-verify (`num_tokens=4` or `8`):** all three arms generate fluent, identical prefixes for `114–231` characters (save `10` chars on `parity-sql-cte` Plain vs MTP: `"We need a recursive CTE..."` vs `"We need a PostgreSQL query..."`) before FP8/FP4-KV CUDA kernel accumulation order flips a near-tied argmax.

---

## 4. Single-Stream SpecBench Throughput

Across the 32 frozen `merveenoyan/specbench` greedy prompts (`31,776` total input tokens; `27,409` output tokens on M5U TF, `26,773` on M5U oMLX, `26,569` on Spark TF, and `26,534–27,542` on Spark SGLang):

| Arm | Mean Decode | Weighted Decode | Median Decode | Speedup vs Host Engine Plain | Coding (`n=12`) | LiveCodeBench (`n=12`) | Knowledge Work (`n=8`) | Mean TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 91.67 tok/s | 91.56 tok/s | 92.36 tok/s | 1.00x | 89.43 tok/s | 92.86 tok/s | 93.24 tok/s | 0.661 s |
| `m5u-oq8-mtp` | 141.94 tok/s | 140.01 tok/s | 140.04 tok/s | 1.55x | 138.39 tok/s | 146.30 tok/s | 140.75 tok/s | 0.372 s |
| `m5u-oq8-dflash2` | 119.76 tok/s | 114.32 tok/s | 119.63 tok/s | 1.31x | 103.47 tok/s | 132.38 tok/s | 125.28 tok/s | 0.662 s |
| `m5u-omlx-oq8-plain` | 178.08 tok/s | 178.01 tok/s | 183.13 tok/s | 1.00x | 183.42 tok/s | 178.84 tok/s | 168.95 tok/s | 0.280 s |
| `m5u-omlx-oq8-mtp` | **212.44 tok/s** | **210.33 tok/s** | **209.69 tok/s** | **1.19x** | **211.62 tok/s** | **221.56 tok/s** | **199.97 tok/s** | **0.155 s** |
| `spark-fp8-plain` | 31.20 tok/s | 31.21 tok/s | 31.20 tok/s | 1.00x | 31.27 tok/s | 31.29 tok/s | 30.95 tok/s | **0.312 s** |
| `spark-fp8-mtp` | 61.43 tok/s | 60.00 tok/s | 60.98 tok/s | 1.97x | 58.27 tok/s | 64.59 tok/s | 61.42 tok/s | 0.319 s |
| `spark-fp8-dflash2` | **73.38 tok/s** | **68.06 tok/s** | **67.84 tok/s** | **2.35x** | **62.06 tok/s** | 87.38 tok/s | **69.36 tok/s** | 0.330 s |
| `spark-sglang-fp8-plain` | 32.17 tok/s | 32.15 tok/s | 32.31 tok/s | 1.00x | 32.34 tok/s | 32.34 tok/s | 31.66 tok/s | 0.340 s |
| `spark-sglang-fp8-mtp` | 45.57 tok/s | 44.11 tok/s | 44.60 tok/s | 1.42x | 43.58 tok/s | 47.98 tok/s | 44.93 tok/s | 0.694 s |
| `spark-sglang-fp8-dflash2` | 71.86 tok/s | 61.21 tok/s | 59.96 tok/s | 2.23x | 55.12 tok/s | **96.27 tok/s** | 60.34 tok/s | 0.350 s |

![SpecBench greedy decode throughput across Coding, LiveCodeBench, and Knowledge Work](charts/specbench_suites.png)

Four clear engine behaviors jump out:

- **oMLX `v0.8.5` custom Metal NAX kernels nearly double TensorFold on M5 Ultra:** oMLX Plain hits **178.08 tok/s** (`1.94x` TensorFold Plain's `91.67 tok/s`) and **183.42 tok/s** on Coding alone, while Lightning MTP lifts overall mean decode to **212.44 tok/s** (and **221.56 tok/s** on LiveCodeBench, peaking at `248.3 tok/s`).
- **On DGX Spark, TensorFold `v1.3.8` wins Coding, Knowledge Work, weighted decode, and MTP; SGLang `PR #55182` wins Plain slightly and spikes highest on LiveCodeBench DFlash2:**
  - `spark-fp8-dflash2` leads overall mean (`73.38` vs `71.86 tok/s`), median (`67.84` vs `59.96 tok/s`), and weighted decode (`68.06` vs `61.21 tok/s`) because TensorFold outperforms SGLang on Coding (`62.06` vs `55.12 tok/s`) and Knowledge Work (`69.36` vs `60.34 tok/s`).
  - Conversely, `spark-sglang-fp8-dflash2` hits **96.27 tok/s** mean on LiveCodeBench (peaking at **146.5 tok/s** on `abc388_a` and `133.9 tok/s` on `abc387_a`, averaging `4.09` tokens/round!) vs TensorFold's `87.38 tok/s`.
  - Under **MTP**, TensorFold beats SGLang by **1.35x** (`61.43` vs `45.57 tok/s`), despite SGLang logging higher tokens/round (`2.48` vs `2.37`), because SGLang `NEXTN` runs 3 separate draft-decode steps plus a `29 ms` verify/overhead cadence (`55.53 ms` SSE ITL vs TensorFold's `37.43 ms`).

The mean hides how spread out each arm is. The per-prompt view below plots all 32 greedy prompts, one dot each, by suite (decode tok/s, higher is better). Plain arms stay tight: Spark TF and SGLang Plain stay within 0.5 tok/s per suite and M5U TF Plain within 8.4 tok/s; the widest is oMLX Plain on LiveCodeBench, at 162.5 to 183.5 tok/s. Speculative arms spread out with acceptance: in LiveCodeBench, Spark SGLang DFlash2 ranges from 59.1 to 146.5 tok/s and Spark TF DFlash2 from 65.0 to 114.1 tok/s. Medians and peaks for every arm and suite come from the per-prompt rows in `results/<arm>.json`:

[![Per-prompt decode throughput distribution by suite and arm across 32 SpecBench greedy prompts](charts/specbench_prompt_distribution.png)](charts/specbench_prompt_distribution.png)

---

## 5. Speculation Economics: Acceptance Yield vs Round Latency

Acceptance metrics below come directly from SSE speculative metadata on TensorFold (`n=32`), 1-to-1 `MTP[uid]` log records on `oMLX` (`n=32`), and 1-to-1 aligned `bs=1` `Decode batch` log snapshots on `SGLang` (`30/32` greedy prompts for MTP, `29/32` for DFlash2; fast `<32`-token replies finished between 2-second log ticks):

| Arm | Drafted Tokens | Accepted Tokens | Token Acceptance (`accepted / drafted`) | Suite Tokens / Round (`coding / LCB / KW`) | Overall Mean Tokens / Round | Stream `itl_p50` | Timing Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 10.84 ms | 1 token per step |
| `m5u-oq8-mtp` | 26,034 | 15,022 | 57.70% | 2.20 / 2.23 / 2.36 | 2.250 | 14.94 ms | `+4.10 ms` round overhead vs Plain |
| `m5u-oq8-dflash2` | 28,208 | 15,677 | 55.58% | 2.14 / 2.71 / 2.70 | 2.494 | 20.01 ms | `+9.17 ms` round overhead vs Plain |
| `m5u-omlx-oq8-plain` | 0 | 0 | — | — | — | 103.70 ms | SSE chunked (~18 tok / flush) |
| `m5u-omlx-oq8-mtp` | 19,462 | 13,781 | **70.81%** | 2.04 / 2.31 / 2.44 | 2.239 | 101.91 ms | SSE chunked; `MTP[uid]` exact counts |
| `spark-fp8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 31.92 ms | 1 token per step |
| `spark-fp8-mtp` | 23,926 | 14,847 | 62.05% | 2.18 / 2.51 / 2.43 | 2.366 | 37.43 ms | `+5.51 ms` round overhead vs Plain |
| `spark-fp8-dflash2` | 40,764 | 17,342 | 42.54% | 2.58 / 3.76 / 3.12 | 3.154 | 41.99 ms | `+10.07 ms` round overhead vs Plain |
| `spark-sglang-fp8-plain` | 0 | 0 | — | — | — | 31.09 ms | FlashInfer verify/decode |
| `spark-sglang-fp8-mtp` | 32,409 | 15,682 | 48.39% | 2.37 / 2.55 / 2.56 | 2.483 | 55.53 ms | `steps=3` fixed per round (`1+3` tokens) |
| `spark-sglang-fp8-dflash2` | 57,729 | 18,444 | 31.95% | 2.87 / **4.09** / 3.35 | **3.422** | 52.63 ms | `block_size=8` (`1+7` tokens) |

![Speculation acceptance yield vs decode speed scatter across all SpecBench greedy prompts](charts/speculation_acceptance.png)

Why each engine lands where it does on the scatter plot:

1. **Draft cost vs base step time:** On M5 Ultra Metal, TensorFold's base round takes `10.84 ms`, so DFlash2's `+9.17 ms` round overhead (`+84.6%`) outpaces its higher yield (`2.494` vs `2.250`), letting MTP win easily (`141.9` vs `119.8 tok/s`). In `oMLX v0.8.5`, even faster custom Metal kernels push Plain to `178.1 tok/s` (`~5.6 ms` effective token latency) and Lightning MTP achieves a `70.81%` token hit rate (`2.239` tok/cycle), giving a clean `+19.3%` boost to `212.4 tok/s`.
2. **DGX Spark CUDA inversion + SGLang MTP vs DFlash2 split:** On DGX Spark (`~31–32 ms` Plain step), TensorFold DFlash2 adds only `+10.07 ms` (`+31.5%`) to harvest `3.154` tokens/round, jumping `2.35x` to `73.4 tok/s`. SGLang `DFLASH` drafts full 7-token blocks every step (`3.422` tokens/round across matched decode snapshots, **`4.086` on LiveCodeBench**), turning block verification into `96.27 tok/s` on LiveCodeBench even though heavier `Coding` misses lower `mean` slightly (`71.86` vs `73.38 tok/s`). Conversely, SGLang's `NEXTN` MTP loop incurs ~`55.5 ms` per 3-step round vs TensorFold's `37.4 ms` adaptive MTP loop, explaining why TensorFold MTP (`61.4 tok/s`) outperforms SGLang MTP (`45.6 tok/s`).
3. **Note on SSE `itl_p50`:** oMLX batches ~18–21 tokens per SSE flush (`~102–104 ms` per HTTP chunk) rather than flushing per verify cycle, so `itl_p50` reflects chunk flush cadence rather than decode latency.

The latency chart below puts single-stream TTFT (mean and p95, ms, lower is better) next to SSE ITL p50 and effective time per token (1000 / mean decode tok/s, ms, lower is better). It covers the same 32 greedy prompts at c=1, with values from [`results/summary_tables.json`](results/summary_tables.json) (`specbench_greedy.<arm>.overall`: `mean_ttft_s`, `p95_ttft_s`, `mean_itl_p50_ms`, `mean_decode_tok_s`). The oMLX ITL bars are hatched because they measure HTTP chunk flushes, not decode steps. Multiplying ITL p50 by mean decode gives about 18 tokens per flush on oMLX Plain and about 22 on oMLX MTP, while effective per-token time is 5.6 ms and 4.7 ms. The widest TTFT tail is Spark SGLang MTP: 694 ms mean, 2,823 ms p95.

[![Single-stream TTFT mean and p95 beside SSE ITL p50 and effective ms per token, with oMLX chunk-flush cadence marked](charts/latency_ttft_itl.png)](charts/latency_ttft_itl.png)

---

## 6. Multi-Stream Concurrency Scaling (`c = 1, 4, 8`)

Eight coding prompts ran concurrently at `c = 1`, `c = 4`, and `c = 8` (`3,620–3,640` output tokens on TensorFold; `3,055–3,624` output tokens across oMLX and SGLang where minor coding early-EOS lengths differed):

| Arm | `c=1` Agg / Per-Stream | `c=4` Agg / Per-Stream | `c=8` Agg / Per-Stream | `c=1` Mean / P95 TTFT | `c=4` Mean / P95 TTFT | `c=8` Mean / P95 TTFT |
| --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 96.26 / 98.93 tok/s | 208.59 / 58.83 tok/s | 216.51 / 30.17 tok/s | 0.137 / 0.163 s | 0.365 / 0.617 s | 0.731 / 1.260 s |
| `m5u-oq8-mtp` | 140.24 / 149.26 tok/s | 184.66 / 55.06 tok/s | 218.89 / 32.82 tok/s | 0.143 / 0.169 s | 0.348 / 0.663 s | 0.769 / 1.336 s |
| `m5u-oq8-dflash2` | 125.86 / 138.18 tok/s | 174.12 / 52.16 tok/s | 185.59 / 28.74 tok/s | 0.154 / 0.183 s | **0.325** / 0.714 s | 0.830 / 1.461 s |
| `m5u-omlx-oq8-plain` | 177.19 / 182.94 tok/s | **284.84 / 95.54 tok/s** | **386.66 / 60.39 tok/s** | 0.093 / 0.100 s | 0.584 / 1.428 s | 0.774 / 1.462 s |
| `m5u-omlx-oq8-mtp` | **210.13 / 219.54 tok/s** | 258.51 / 87.71 tok/s | 348.79 / 50.77 tok/s | **0.091 / 0.099 s** | 0.553 / 1.293 s | **0.553 / 0.882 s** |
| `spark-fp8-plain` | 31.43 / 31.75 tok/s | 78.00 / 21.84 tok/s | 110.64 / 15.58 tok/s | 0.181 / 0.194 s | 0.461 / 0.724 s | 0.941 / 1.442 s |
| `spark-fp8-mtp` | 57.96 / 60.38 tok/s | 116.97 / 36.02 tok/s | **159.14** / 24.07 tok/s | 0.190 / 0.207 s | 0.439 / 0.808 s | 1.027 / 1.604 s |
| `spark-fp8-dflash2` | **65.93 / 74.18 tok/s** | **124.99 / 43.05 tok/s** | 139.95 / 24.86 tok/s | 0.202 / 0.220 s | 0.470 / 0.866 s | 1.084 / 1.699 s |
| `spark-sglang-fp8-plain` | 32.16 / 32.51 tok/s | 85.28 / 24.89 tok/s | 124.89 / 18.20 tok/s | 0.176 / 0.200 s | **0.353 / 0.447 s** | 0.679 / 0.704 s |
| `spark-sglang-fp8-mtp` | 43.53 / 45.70 tok/s | 96.29 / 31.96 tok/s | 147.70 / 23.10 tok/s | 0.214 / 0.262 s | 0.494 / 0.665 s | 0.647 / **0.697 s** |
| `spark-sglang-fp8-dflash2` | 60.74 / 74.14 tok/s | 106.91 / 44.49 tok/s | 145.35 / **30.99 tok/s** | 0.206 / 0.234 s | 0.384 / 0.457 s | **0.640** / 0.702 s |

![Multi-stream concurrency scaling across aggregate throughput, per-stream decode, and TTFT](charts/concurrency_scaling.png)

- **oMLX Plain overtakes MTP by `c=4` and dominates `c=8` at `386.66 tok/s`:** Just as TensorFold M5U Plain surpasses TensorFold MTP at `c=4` (`208.59` vs `184.66`), `m5u-omlx-oq8-plain` pulls ahead of `m5u-omlx-oq8-mtp` cleanly at `c=4` (`284.84` vs `258.51 tok/s`) and climbs to **386.66 tok/s** aggregate (**60.39 tok/s** per stream) at `c=8` without draft-verification contention.
- **On DGX Spark `c=8`, TensorFold wins absolute aggregate (`159.14 tok/s` MTP), while SGLang wins Plain (`124.89` vs `110.64`), DFlash2 per-stream (`30.99 tok/s`), and tail TTFT (`0.70 s` P95 vs `1.44–1.70 s`):** Notice also that `spark-sglang-fp8-dflash2` matches `spark-fp8-dflash2` almost identically at `c=1` (`74.14` vs `74.18` per-stream) and surpasses it at `c=8` (`145.35` vs `139.95` agg, `30.99` vs `24.86` per-stream), while SGLang's continuous batching holds `c=8` P95 TTFT flat near `0.70 s` across all three SGLang arms.

---

## 7. Cold Prefill Scaling & Long-Context Decode

Two passes (`Pass 1` kernel warmup + `Pass 2` steady warm-kernel run) at `1,969`, `7,334`, and `27,859` input tokens (`128` output tokens, prompt cache disabled, verified `cached_tokens == 0`):

| Arm | Pass 2 `1,969` tok Prefill | Pass 2 `7,334` tok Prefill | Pass 2 `27,859` tok Prefill | Post-Prefill Decode `2K / 8K / 28K` | Pass 1 `27,859` tok Prefill |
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

![Cold prefill throughput and post-prefill long-context decode stability](charts/prefill_and_ttft.png)

- **oMLX `v0.8.5` flips the prefill crown back to M5 Ultra:** With custom Metal `quant_matmul` / NAX kernels, `oMLX` sustains **8,448–9,706 tok/s** prefill (**2.88 s** on `27,859` tokens), **2.06x** DGX Spark SGLang (`4,707 tok/s`, `5.92 s`), **2.20x** DGX Spark TensorFold (`4,398 tok/s`, `6.35 s`), and **3.38x** TensorFold on the very same M5 Ultra (`2,867 tok/s`, `9.73 s`).
- **On DGX Spark long prefill (`27,859` tokens), SGLang beats TensorFold by 7% (`5.92–6.21 s` vs `6.35–6.79 s`),** powered by FlashInfer GDN prefill and FP4 KV allocation.
- **Long-context decode holds up cleanly across all engines:** Even at `27,859` tokens, `m5u-omlx-oq8-mtp` still emits **179.66 tok/s** (`160.02 tok/s` Plain), `spark-fp8-dflash2` hits **69.08 tok/s**, and `spark-sglang-fp8-dflash2` sustains **56.81 tok/s**.

---

## 8. Greedy vs Model-Card Sampling (`T=1.0`, `top_p=0.95`)

Running the matched 16-prompt subset (`6 coding + 6 livecodebench + 4 knowledge_work`) under greedy decoding (`T=0`) vs the Qwen4 model card (`temperature=1.0, top_p=0.95, top_k=20, seed=1234`):

| Arm | Greedy (n=16) Decode | Card Sampling (n=16) Decode | Ratio (`Card / Greedy`) | Greedy Tokens/Round | Card Tokens/Round |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 90.75 tok/s | 90.90 tok/s | 1.002x | 1.005 | 1.006 |
| `m5u-oq8-mtp` | 144.29 tok/s | 134.54 tok/s | 0.932x | 2.296 | 2.194 |
| `m5u-oq8-dflash2` | 119.66 tok/s | 121.20 tok/s | 1.013x | 2.512 | 2.453 |
| `m5u-omlx-oq8-plain` | 178.16 tok/s | 178.75 tok/s | 1.003x | — | — |
| `m5u-omlx-oq8-mtp` | **214.39 tok/s** | **198.24 tok/s** | 0.925x | 2.282 | 2.124 |
| `spark-fp8-plain` | 31.17 tok/s | 31.33 tok/s | 1.005x | 1.005 | 1.010 |
| `spark-fp8-mtp` | 61.96 tok/s | 58.67 tok/s | 0.947x | 2.405 | 2.250 |
| `spark-fp8-dflash2` | 74.11 tok/s | 69.99 tok/s | 0.944x | 3.189 | 2.997 |
| `spark-sglang-fp8-plain` | 32.20 tok/s | 28.09 tok/s | 0.872x | — | — |
| `spark-sglang-fp8-mtp` | 46.13 tok/s | 42.28 tok/s | 0.917x | 2.494 | 2.294 |
| `spark-sglang-fp8-dflash2` | **76.21 tok/s** | **73.01 tok/s** | 0.958x | **3.521** | **3.373** |

![Matched 16-prompt Greedy vs Model-Card Sampling throughput and acceptance comparison](charts/sampling_greedy_vs_card.png)

Stochastic sampling (`T=1.0`, `top_p=0.95`, `top_k=20`) trims speculative acceptance modestly by `0.06–0.20` tokens/round (`-4.2%` to `-8.3%` decode across speculative arms), while `spark-sglang-fp8-plain` also shows a `-12.8%` sampler overhead on Spark (`28.09` vs `32.20 tok/s`). Crucially, `spark-sglang-fp8-dflash2` edges out `spark-fp8-dflash2` on the 16-prompt subset (`76.21 -> 73.01 tok/s` vs `74.11 -> 69.99 tok/s`) because SGLang DFlash2 sustains `3.373` tokens/round even under `T=1.0`.

---

## 9. Reproducibility, Credit & Artifacts

- **SpecBench credit:** Prompt suites (`coding`, `livecodebench`, `knowledge_work`), the official 4-panel dashboard [`charts/specbench_dashboard.png`](charts/specbench_dashboard.png), and its three standalone panels [`charts/specbench_throughput_speedup.png`](charts/specbench_throughput_speedup.png), [`charts/specbench_acceptance_rate.png`](charts/specbench_acceptance_rate.png), and [`charts/specbench_memory_overhead.png`](charts/specbench_memory_overhead.png) are sourced from and rendered using **[`merveenoyan/specbench`](https://github.com/merveenoyan/specbench)** (`speculation_benchmark.visualize.generate_visualizations`).
- **Dataset freezing & frozen inputs:** [`scripts/freeze_specbench.py`](scripts/freeze_specbench.py) generated [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) from `merveenoyan/specbench`.
- **Spark FP8 block-128 CUDA patch:** [`scripts/0008-flashnext-cuda-fp8-block128.patch`](scripts/0008-flashnext-cuda-fp8-block128.patch) adds `.fp8` (`"fp8-block128"`) expert/scale loading, `f32`/`bf16` scale-inverse probing, and memory-floor estimation on top of `tensorfold-native 1.3.8` (`-Dsm=121 -Dflashnext-shape=a3b`).
- **Benchmark harness:** [`scripts/run_specbench_tf.py`](scripts/run_specbench_tf.py) drives `/v1/chat/completions` streaming with `seed=1234`, measuring decode throughput, TTFT, `cached_tokens`, ITL percentiles, speculative acceptance counters, concurrency `c=1/4/8`, and two-pass cold prefill.
- **Summary tables & charts:** [`scripts/make_charts.py`](scripts/make_charts.py) and [`scripts/export_specbench_dashboard.py`](scripts/export_specbench_dashboard.py) regenerate [`results/summary_tables.json`](results/summary_tables.json), [`results/specbench_summary.json`](results/specbench_summary.json), and all 12 PNG charts from [`results/`](results/):
  - From [`scripts/make_charts.py`](scripts/make_charts.py) (8): [`charts/headline.png`](charts/headline.png), [`charts/specbench_suites.png`](charts/specbench_suites.png), [`charts/specbench_prompt_distribution.png`](charts/specbench_prompt_distribution.png), [`charts/speculation_acceptance.png`](charts/speculation_acceptance.png), [`charts/latency_ttft_itl.png`](charts/latency_ttft_itl.png), [`charts/concurrency_scaling.png`](charts/concurrency_scaling.png), [`charts/prefill_and_ttft.png`](charts/prefill_and_ttft.png), [`charts/sampling_greedy_vs_card.png`](charts/sampling_greedy_vs_card.png).
  - From [`scripts/export_specbench_dashboard.py`](scripts/export_specbench_dashboard.py) via `merveenoyan/specbench` (4): [`charts/specbench_dashboard.png`](charts/specbench_dashboard.png), [`charts/specbench_throughput_speedup.png`](charts/specbench_throughput_speedup.png), [`charts/specbench_acceptance_rate.png`](charts/specbench_acceptance_rate.png), [`charts/specbench_memory_overhead.png`](charts/specbench_memory_overhead.png).
