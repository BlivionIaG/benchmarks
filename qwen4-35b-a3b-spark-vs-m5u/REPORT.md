# Qwen4-35B-A3B True 8-Bit SpecBench: Apple M5 Ultra (oQ8e) vs NVIDIA DGX Spark (FP8)

> **Benchmark scope & provenance.** Controlled 6-arm comparison of **Qwen4-35B-A3B** (`qwen4_moe`, 40 layers, 256 experts, top-8 routing) at true 8-bit precision across **Apple M5 Ultra** (30-core CPU, 64-core GPU, Metal 4, 256 GiB unified memory, macOS 27.0 build 26A428) running `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` (`29cb24835d3c523ee1a1ebc70e29a33d450f61c0`, `8-bit, group 64`, 57.79 GiB weights) and **NVIDIA DGX Spark** (GB10, 121.63 GiB unified memory, driver 580.173.02, CUDA 13.0, Ubuntu 24.04.4 LTS) running `Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`, BF16 trunk + FP8 block-128 experts + FP8 PLE, 56.05 GiB weights). Both hosts ran **TensorFold `tensorfold-native 1.3.8`** with `--context 65536 --prompt-cache-gib 0`, tokenizer files from `mlx-community/Qwen4-35B-A3B-6bit` (`019909c5435af1b764de1d342cfd710d1e90fbcb`), and `RadixArk/Qwen4-35B-A3B-Dflash2` (`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`) for DFlash2 arms. DGX Spark used ReleaseFast SM121 with Patch `0008` (`scripts/0008-flashnext-cuda-fp8-block128.patch`) plus `TF_FLASHNEXT_CHUNK_SOLO=16384` (and `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` on MTP). Workload: frozen subset of `merveenoyan/specbench` (32 greedy prompts across `coding`, `livecodebench`, and `knowledge_work`, 16 matched `T=1.0` sampling prompts, 4 parity prompts, concurrency `c=1/4/8`, and cold prefill at `1,969 / 7,334 / 27,859` tokens). Raw artifacts live in [`results/`](./results/).

## TL;DR

- **Apple M5 Ultra leads decode across every concurrency level, peaking with MTP at 141.9 tok/s single-stream (1.55x over Plain) and 218.9 tok/s aggregate at `c=8`.** Baseline `oQ8e` Plain already runs at 91.7 tok/s mean greedy decode (3x DGX Spark Plain's 31.2 tok/s).
- **NVIDIA DGX Spark leads prompt prefill throughput at 4,084–4,530 tok/s (pass 2) vs 2,712–3,058 tok/s on M5 Ultra (1.33x–1.55x faster)**, cutting `27,859`-token time-to-first-token from 9.73–9.89 s down to 6.35–6.79 s.
- **Speculative drafter winner inverts across architectures:** on M5 Ultra Metal, **MTP wins** single-stream (141.9 vs DFlash2's 119.8 tok/s) because DFlash2's `+9.17 ms` median round overhead outweighs its higher acceptance yield (`2.49` vs `2.25` tokens/round). On DGX Spark CUDA, **DFlash2 wins** single-stream (73.4 tok/s, **2.35x** vs Plain, peaking at 114.1 tok/s on LiveCodeBench) and `c=4` concurrency (`125.0` vs `117.0` agg tok/s), before **MTP retakes the lead at `c=8`** (`159.1` vs `139.9` agg tok/s).
- **Exact intra-host parity across all three arms:** `Plain`, `MTP`, and `DFlash2` produced bit-for-bit identical `output_sha256` and server `token_sha256` across all 4 greedy parity prompts on M5 Ultra (4/4) and all 4 greedy parity prompts on DGX Spark (4/4).

![Headline Qwen4-35B-A3B M5 Ultra vs DGX Spark throughput](charts/headline.png)

## Contents

1. [Benchmark Matrix & Quantization Architecture](#1-benchmark-matrix--quantization-architecture)
2. [Greedy Parity & Cross-Quant Verification](#2-greedy-parity--cross-quant-verification)
3. [Single-Stream SpecBench Throughput](#3-single-stream-specbench-throughput)
4. [Speculation Economics: Acceptance Yield vs Round Latency](#4-speculation-economics-acceptance-yield-vs-round-latency)
5. [Multi-Stream Concurrency Scaling (`c = 1, 4, 8`)](#5-multi-stream-concurrency-scaling-c--1-4-8)
6. [Cold Prefill Scaling & Long-Context Decode](#6-cold-prefill-scaling--long-context-decode)
7. [Greedy vs Model-Card Sampling (`T=1.0`, `top_p=0.95`)](#7-greedy-vs-model-card-sampling-t10-top_p095)
8. [Reproducibility & Artifacts](#8-reproducibility--artifacts)

---

## 1. Benchmark Matrix & Quantization Architecture

| Arm ID | Host / Backend | Checkpoint & Weight Format | Draft Head / Model | Measured Weights | Startup Load Time |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | Apple M5 Ultra · Metal 4 | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, group 64`) | Off (`--no-drafts`) | 57.79 GiB | 25.0 s |
| `m5u-oq8-mtp` | Apple M5 Ultra · Metal 4 | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, group 64`) | Built-in MTP (`bf16`) | 57.79 GiB | 8.5 s |
| `m5u-oq8-dflash2` | Apple M5 Ultra · Metal 4 | `Qwen4-35B-A3B-oQ8e-mtp` (`8-bit, group 64`) | `RadixArk/Qwen4-35B-A3B-Dflash2` | 57.79 GiB + draft KV | 11.4 s |
| `spark-fp8-plain` | NVIDIA DGX Spark · CUDA 13.0 | `Qwen/Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 block128 experts/PLE) | Off (`--no-drafts`) | 56.05 GiB | 70.7 s |
| `spark-fp8-mtp` | NVIDIA DGX Spark · CUDA 13.0 | `Qwen/Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 block128 experts/PLE) | Built-in MTP (`bf16`) | 56.05 GiB + draft KV | 77.7 s |
| `spark-fp8-dflash2` | NVIDIA DGX Spark · CUDA 13.0 | `Qwen/Qwen4-35B-A3B-FP8` (BF16 trunk + FP8 block128 experts/PLE) | `RadixArk/Qwen4-35B-A3B-Dflash2` | 56.05 GiB + draft KV | 78.2 s |

Two engineering constraints shaped this matrix:

1. **8-bit routed weight representation differences:** Apple M5 Ultra runs `oQ8e` (8-bit affine quantization, group size 64 with oMLX overrides), whereas DGX Spark runs `Qwen/Qwen4-35B-A3B-FP8` natively in `F8_E4M3` with `128x128` block `F32` `weight_scale_inv` scales for routed experts and FP8 per-layer embeddings (PLE), enabled on FlashNext CUDA via Patch `0008` (`scripts/0008-flashnext-cuda-fp8-block128.patch`). Both keep weights at ~56–58 GiB inside 121.63 GiB (Spark) and 256 GiB (M5 Ultra) unified memory without host offloading.
2. **Shared external tokenizer:** Neither `oQ8e-mtp` nor `Qwen4-35B-A3B-FP8` ships `tokenizer.json` / `chat_template.jinja` in the hub snapshot; both hosts symlinked the exact tokenizer files from `mlx-community/Qwen4-35B-A3B-6bit` (`019909c`). Note also that `serve_m5u-oq8-dflash2.log` logs the string `MTP + copies, draft KV 10567680 bytes` when loading the external DFlash2 drafter on the Metal v1.1 binary, while DGX Spark explicitly prints `DFlash2 (<models>/Qwen4-35B-A3B-Dflash2) + copies, draft KV 10567680 bytes`.

---

## 2. Greedy Parity & Cross-Quant Verification

Four deterministic 256-token prompts (`temperature=0`, `seed=1234`) verify that enabling MTP or DFlash2 never alters token outputs relative to Plain decoding on the same checkpoint:

| Prompt ID | M5 Ultra Exact (Plain = MTP = DFlash2) | M5U `output_sha256` (prefix) | M5U `token_sha256` (prefix) | DGX Spark Exact (Plain = MTP = DFlash2) | Spark `output_sha256` (prefix) | Spark `token_sha256` (prefix) | Cross-Quant Shared Text Prefix |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `parity-rust-csv` | Yes (3/3) | `96b7be33b19c` | `cd2454f748ee` | Yes (3/3) | `d1a24dc6fe05` | `8367cb155a11` | 125 / 1,072 chars |
| `parity-dp-paths` | Yes (3/3) | `6cdbf61ce2b5` | `d8ff7993a809` | Yes (3/3) | `965bd28cbd05` | `2ce069bebb7b` | 206 / 1,037 chars |
| `parity-sql-cte` | Yes (3/3) | `5cf4a2219bf2` | `6f6384625701` | Yes (3/3) | `dc80f83b61ed` | `b39aa10f34ae` | 137 / 986 chars |
| `parity-essay` | Yes (3/3) | `f5a013a71292` | `44825e0c1d98` | Yes (3/3) | `a1a32e6f08c3` | `9b94a6fa132a` | 339 / 1,317 chars |

Cross-host outputs diverge solely after 125–339 identical leading characters due to expected numerical differences between group-64 affine 8-bit (`oQ8e`) and block-128 `F8_E4M3` (`FP8`) matrix kernels. Within each host, speculative verification guarantees 100% token identity across all three arms.

---

## 3. Single-Stream SpecBench Throughput

Across all 32 frozen `merveenoyan/specbench` greedy prompts (`31,776` total input tokens; `27,409` generated tokens on M5 Ultra `oQ8e`; `26,569` generated tokens on DGX Spark `FP8`):

| Arm | Overall Mean Decode | Overall Weighted Decode | Median Decode | Speedup vs Host Plain | Coding (`n=12`) | LiveCodeBench (`n=12`) | Knowledge Work (`n=8`) | Overall Mean TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 91.67 tok/s | 91.56 tok/s | 92.36 tok/s | 1.00x | 89.43 tok/s | 92.86 tok/s | 93.24 tok/s | 0.661 s |
| `m5u-oq8-mtp` | **141.94 tok/s** | **140.01 tok/s** | **140.04 tok/s** | **1.55x** | **138.39 tok/s** | **146.30 tok/s** | **140.75 tok/s** | 0.372 s |
| `m5u-oq8-dflash2` | 119.76 tok/s | 114.32 tok/s | 119.63 tok/s | 1.31x | 103.47 tok/s | 132.38 tok/s | 125.28 tok/s | 0.662 s |
| `spark-fp8-plain` | 31.20 tok/s | 31.21 tok/s | 31.20 tok/s | 1.00x | 31.27 tok/s | 31.29 tok/s | 30.95 tok/s | **0.312 s** |
| `spark-fp8-mtp` | 61.43 tok/s | 60.00 tok/s | 60.98 tok/s | 1.97x | 58.27 tok/s | 64.59 tok/s | 61.42 tok/s | 0.319 s |
| `spark-fp8-dflash2` | **73.38 tok/s** | **68.06 tok/s** | **67.84 tok/s** | **2.35x** | **62.06 tok/s** | **87.38 tok/s** | **69.36 tok/s** | 0.330 s |

![SpecBench greedy decode by task suite](charts/specbench_suites.png)

Key takeaways from the 3-suite breakdown:

- **Unified memory bandwidth governs Plain decode:** M5 Ultra's higher memory bandwidth drives baseline Plain decoding at 89.4–93.2 tok/s across suites vs DGX Spark's tightly clustered 31.0–31.3 tok/s (2.94x ratio on `oQ8e` vs `FP8`).
- **LiveCodeBench unlocks peak speculative gains on both hosts:** Competitive programming syntax yields higher structured lookahead acceptance, pushing `m5u-oq8-mtp` to 146.30 tok/s (peaking past 160 tok/s on individual prompts) and `spark-fp8-dflash2` to 87.38 tok/s mean (2.79x over Spark Plain, peaking at 114.07 tok/s on `abc387_a`).
- **Agentic Coding prompts throttle DFlash2 on Metal more than CUDA:** Tool-use / multi-step coding (`coding`, `n=12`) lowers `m5u-oq8-dflash2` to 103.47 tok/s (1.16x vs Plain), while `spark-fp8-dflash2` still doubles Spark Plain at 62.06 tok/s (1.98x).

---

## 4. Speculation Economics: Acceptance Yield vs Round Latency

Why does **MTP win on Apple M5 Ultra** while **DFlash2 wins on NVIDIA DGX Spark** even though DFlash2 achieves higher tokens-per-round on *both* systems? Inter-token / per-round latency (`itl_p50_ms`) explains the inversion directly:

| Arm | Total Drafted | Total Accepted | Token Acceptance Rate (`accepted / drafted`) | Mean Tokens / Round (`coding / LCB / KW`) | Overall Mean Tokens / Round | Mean Round `itl_p50` | Round Cost Overhead vs Plain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 10.84 ms | baseline |
| `m5u-oq8-mtp` | 26,034 | 15,022 | 57.70% | 2.20 / 2.23 / 2.36 | 2.250 | 14.94 ms | +4.10 ms (+37.8%) |
| `m5u-oq8-dflash2` | 28,208 | 15,677 | 55.58% | 2.14 / 2.71 / 2.70 | 2.494 | 20.01 ms | +9.17 ms (+84.6%) |
| `spark-fp8-plain` | 0 | 0 | — | 1.00 / 1.01 / 1.00 | 1.004 | 31.92 ms | baseline |
| `spark-fp8-mtp` | 23,926 | 14,847 | 62.05% | 2.18 / 2.51 / 2.43 | 2.366 | 37.43 ms | +5.51 ms (+17.3%) |
| `spark-fp8-dflash2` | 40,764 | 17,342 | 42.54% | 2.58 / 3.76 / 3.12 | **3.154** | 41.99 ms | +10.07 ms (+31.5%) |

![Speculation acceptance yield vs decode speed scatter](charts/speculation_acceptance.png)

Notice two structural effects in the scatter and table:

1. **Draft cost vs target step duration:** DFlash2 adds roughly `9.2–10.1 ms` per round on both GPUs (`+9.17 ms` on Metal, `+10.07 ms` on CUDA), while the lightweight MTP head adds `4.10–5.51 ms`. Because M5 Ultra's target verify step is only `10.84 ms`, an extra `9.17 ms` nearly doubles round time (`+84.6%`), requiring well above ~2.7–3.0 tokens/round just to break even with MTP's `14.94 ms` loop. On DGX Spark (`31.92 ms` base round), `+10.07 ms` is only a `+31.5%` surcharge relative to Plain and `+12.2%` relative to MTP (`37.43 ms`), which DFlash2's `+33.3%` higher yield (`3.154` vs `2.366` tokens/round) readily overcomes.
2. **Longer block drafting on Spark DFlash2 (`40,764` drafted tokens):** Notice Spark DFlash2 proposed `40,764` tokens across `26,569` outputs (`42.54%` token-level hit rate) while hitting `3.756` tokens/round on LiveCodeBench (`4.79` tokens/round on `abc387_a`), capturing larger contiguous code spans than M5 Ultra's DFlash2 schedule (`28,208` drafted, `2.494` tokens/round).

---

## 5. Multi-Stream Concurrency Scaling (`c = 1, 4, 8`)

Eight coding prompts (3,640 generated tokens on M5 Ultra; 3,620 on DGX Spark) were executed at `c = 1`, `c = 4`, and `c = 8` concurrent requests:

| Arm | `c=1` Agg / Per-Stream | `c=4` Agg / Per-Stream | `c=8` Agg / Per-Stream | `c=1` Mean / P95 TTFT | `c=4` Mean / P95 TTFT | `c=8` Mean / P95 TTFT | Mean Tokens/Round (`c=1 / 4 / 8`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 96.26 / 98.93 tok/s | **208.59 / 58.83 tok/s** | 216.51 / 30.17 tok/s | 0.137 / 0.163 s | 0.365 / 0.617 s | **0.731 / 1.260 s** | 1.00 / 1.00 / 1.00 |
| `m5u-oq8-mtp` | **140.24 / 149.26 tok/s** | 184.66 / 55.06 tok/s | **218.89 / 32.82 tok/s** | 0.143 / 0.169 s | 0.348 / 0.663 s | 0.769 / 1.336 s | 2.32 / 1.46 / 1.90 |
| `m5u-oq8-dflash2` | 125.86 / 138.18 tok/s | 174.12 / 52.16 tok/s | 185.59 / 28.74 tok/s | 0.154 / 0.183 s | **0.325 / 0.714 s** | 0.830 / 1.461 s | 2.72 / 1.49 / 1.49 |
| `spark-fp8-plain` | 31.43 / 31.75 tok/s | 78.00 / 21.84 tok/s | 110.64 / 15.58 tok/s | 0.181 / 0.194 s | 0.461 / 0.724 s | 0.941 / 1.442 s | 1.00 / 1.00 / 1.00 |
| `spark-fp8-mtp` | 57.96 / 60.38 tok/s | 116.97 / 36.02 tok/s | **159.14 / 24.07 tok/s** | 0.190 / 0.207 s | 0.439 / 0.808 s | 1.027 / 1.604 s | 2.28 / 2.28 / 2.28 |
| `spark-fp8-dflash2` | **65.93 / 74.18 tok/s** | **124.99 / 43.05 tok/s** | 139.95 / 24.86 tok/s | 0.202 / 0.220 s | 0.470 / 0.866 s | 1.084 / 1.699 s | 3.09 / 2.82 / 2.06 |

![Multi-stream concurrency scaling c=1,4,8](charts/concurrency_scaling.png)

Concurrency reveals three distinct scaling behaviors:

- **DGX Spark keeps scaling smoothly from `c=1` to `c=8`:** Because a 3B-active MoE (`top_k=8` out of 256 experts) leaves Tensor Core capacity under-utilized at `c=1`, `spark-fp8-plain` scales **3.52x** from `c=1` (31.43 tok/s) to `c=8` (110.64 tok/s). Speculation multiplies that further, with `spark-fp8-mtp` sustaining **2.28 tokens/round** cleanly across `c=1`, `c=4`, and `c=8` to reach **159.14 agg tok/s** (`1.44x` Spark Plain at `c=8`). By contrast, `spark-fp8-dflash2` drops from 3.09 to 2.06 tokens/round at `c=8`, falling behind MTP (`139.95` vs `159.14 tok/s`).
- **M5 Ultra Plain catches drafted arms at `c=4`:** At `c=4`, `m5u-oq8-plain` hits **208.59 agg tok/s** cleanly without speculation verify batches (`208.59` vs MTP's `184.66` where batch-4 `TPR` dips to `1.457`), while at `c=8` `m5u-oq8-mtp` edges back ahead slightly (`218.89` vs `216.51` tok/s, `32.82` vs `30.17` per-stream).
- **Sub-second mean TTFT even at `c=8` on M5 Ultra:** Mean TTFT stays under 0.83 s on M5 Ultra at `c=8` (`0.73–0.83 s`, P95 `1.26–1.46 s`), vs `0.94–1.08 s` mean (`1.44–1.70 s` P95) on DGX Spark.

---

## 6. Cold Prefill Scaling & Long-Context Decode

Each cold-prefill payload (`1,969`, `7,334`, and `27,859` tokens, 128 output tokens) ran twice (`Pass 1` cold kernel warmup + `Pass 2` warm kernels) with prompt cache disabled (`--prompt-cache-gib 0`):

| Arm | Pass 2 `1,969` tok Prefill (s / tok/s) | Pass 2 `7,334` tok Prefill (s / tok/s) | Pass 2 `27,859` tok Prefill (s / tok/s) | Post-Prefill Decode `2K / 8K / 28K` | Pass 1 `27,859` tok Prefill (s / tok/s) |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 0.644 s / 3,058.0 tok/s | 2.497 s / 2,937.5 tok/s | 9.718 s / 2,866.7 tok/s | 95.05 / 94.72 / 94.72 tok/s | 12.263 s / 2,271.8 tok/s |
| `m5u-oq8-mtp` | 0.661 s / 2,979.4 tok/s | 2.552 s / 2,874.2 tok/s | 9.888 s / 2,817.4 tok/s | **154.10 / 137.03 / 136.13 tok/s** | 9.972 s / 2,793.7 tok/s |
| `m5u-oq8-dflash2` | 0.726 s / 2,711.9 tok/s | 2.633 s / 2,785.1 tok/s | 9.858 s / 2,826.0 tok/s | 124.84 / 107.86 / 114.40 tok/s | 11.819 s / 2,357.2 tok/s |
| `spark-fp8-plain` | **0.482 s / 4,083.6 tok/s** | **1.619 s / 4,530.4 tok/s** | **6.334 s / 4,398.4 tok/s** | 31.07 / 31.07 / 30.79 tok/s | **6.393 s / 4,357.9 tok/s** |
| `spark-fp8-mtp` | 0.494 s / 3,982.3 tok/s | 1.649 s / 4,448.5 tok/s | 6.675 s / 4,173.9 tok/s | 58.51 / 57.13 / 59.94 tok/s | 6.689 s / 4,164.7 tok/s |
| `spark-fp8-dflash2` | 0.508 s / 3,879.1 tok/s | 1.701 s / 4,310.4 tok/s | 6.775 s / 4,111.7 tok/s | 61.82 / 59.35 / 69.08 tok/s | 6.984 s / 3,988.9 tok/s |

![Cold prefill throughput and post-prefill decode speed](charts/prefill_and_ttft.png)

- **CUDA compute dominates prefill:** DGX Spark sustains `4,112–4,530 tok/s` across `7.3K–27.9K` contexts on Pass 2 (**1.54x** faster than M5 Ultra at `7,334` tokens and **1.53x** faster at `27,859` tokens on Plain), and hits steady speed immediately on Pass 1 (`4,358 tok/s` vs `4,398 tok/s` at `28K`).
- **Context length barely touches decode speed:** From `1,969` to `27,859` tokens, `m5u-oq8-plain` stays completely flat (`95.05` -> `94.72` tok/s), `spark-fp8-plain` stays flat (`31.07` -> `30.79` tok/s), and `spark-fp8-dflash2` reaches `69.08` tok/s at `28K` context (`3.122` tokens/round).

---

## 7. Greedy vs Model-Card Sampling (`T=1.0`, `top_p=0.95`)

Running the matched 16-prompt subset (`6 coding + 6 livecodebench + 4 knowledge_work`) under greedy decoding (`T=0`) vs the Qwen4 model card (`temperature=1.0, top_p=0.95, top_k=20, seed=1234`):

| Arm | Greedy (n=16) Decode | Card Sampling (n=16) Decode | Ratio (`Card / Greedy`) | Greedy Tokens/Round | Card Tokens/Round |
| --- | --- | --- | --- | --- | --- |
| `m5u-oq8-plain` | 90.75 tok/s | 90.90 tok/s | 1.002x | 1.005 | 1.006 |
| `m5u-oq8-mtp` | 144.29 tok/s | 134.54 tok/s | 0.932x | 2.296 | 2.194 |
| `m5u-oq8-dflash2` | 119.66 tok/s | 121.20 tok/s | 1.013x | 2.512 | 2.453 |
| `spark-fp8-plain` | 31.17 tok/s | 31.33 tok/s | 1.005x | 1.005 | 1.010 |
| `spark-fp8-mtp` | 61.96 tok/s | 58.67 tok/s | 0.947x | 2.405 | 2.250 |
| `spark-fp8-dflash2` | 74.11 tok/s | 69.99 tok/s | 0.944x | 3.189 | 2.997 |

![Matched 16-prompt Greedy vs Model-Card Sampling](charts/sampling_greedy_vs_card.png)

Non-greedy stochastic sampling slightly reduces speculative acceptance by `0.06–0.19` tokens/round (`-5.3%` to `-6.8%` decode on Spark MTP/DFlash2 and M5U MTP), while leaving Plain arms completely unaffected (`1.002x–1.005x`). Every arm preserves its hardware ranking under realistic sampling.

---

## 8. Reproducibility & Artifacts

- **Dataset freezing & frozen inputs:** [`scripts/freeze_specbench.py`](scripts/freeze_specbench.py) generated [`datasets/specbench_frozen.json`](datasets/specbench_frozen.json) from `merveenoyan/specbench`.
- **Spark FP8 block-128 CUDA patch:** [`scripts/0008-flashnext-cuda-fp8-block128.patch`](scripts/0008-flashnext-cuda-fp8-block128.patch) adds `.fp8` (`"fp8-block128"`) expert/scale loading, `f32`/`bf16` scale-inverse probing, and memory-floor estimation on top of the 7-patch FlashNext 35B CUDA stack (`tensorfold-native 1.3.8`, `-Dsm=121 -Dflashnext-shape=a3b`).
- **Benchmark harness:** [`scripts/run_specbench_tf.py`](scripts/run_specbench_tf.py) drives `/v1/chat/completions` streaming with `seed=1234`, measuring server-side and client-side decode rates, TTFT, ITL percentiles, acceptance counters, concurrency `c=1/4/8`, and two-pass cold prefill.
- **Summary tables & charts:** [`scripts/make_charts.py`](scripts/make_charts.py) regenerates [`results/summary_tables.json`](results/summary_tables.json) and all six PNG charts from the raw arm JSON files in [`results/`](results/).
