# Inkling-2-Mini HI2 and LFM3 W8A8 on Jetson AGX Xavier: Stock CUDA, volta-forever, and nvdriver

> **Models** `LFM3-1.7B`, `LFM3-Omni-2B`, `Inkling-2-Mini-HI2-3.5bpw` · **Hardware** 1× NVIDIA Jetson AGX Xavier (GV11B `sm_72`, 30.4 GiB unified memory, `25w-perf`) · **Stacks** Stock CUDA `12.6` vs `volta-forever` `13.0` vs open `nvdriver` Rust shim (`TensorFold` `v1.3.7` @ `c83585fa0`) · **Measured** 2026-12-04

## TL;DR

[![Inkling-2-Mini HI2 and LFM3 W8A8 single-stream, vision, and concurrency performance across three CUDA stacks on 25W Jetson AGX Xavier](charts/headline.png)](charts/headline.png)

- **`LFM3-1.7B` W8A8 thrives at 25W:** hits 50.5 tok/s single-stream decode (`DSpark` c=1 chat greedy, 1.30×–1.32× faster than undrafted), 1,203 tok/s cold prefill at 2K tokens (597 tok/s at 32K), 224.2 tok/s aggregate decode at c=8 (`--no-drafts`), and 39/60 (65%) deterministic task accuracy. With `--prompt-cache-gib 4`, 6-turn c=8 agentic wall time drops 4.18× (580.78 s down to 138.92–139.72 s at 88.7% cache hit), and verified in-RAM context scales up to 221,664 concurrent tokens (`4×64K`).
- **`LFM3-Omni-2B` W8A8 brings fast multimodal vision:** reaches 50.5 tok/s text decode (`DSpark` c=1 code), 47.9–48.3 tok/s on four interleaved 1024×1024 images (1.05–1.07 s TTFT), 32.3 tok/s aggregate on 4-way concurrent 1080p vision (7.76–8.07 s total wall), 37/60 (62%) deterministic tasks, and 14/15 (93%) strict vision OCR accuracy.
- **`Inkling-2-Mini-HI2-3.5bpw` & 100% open `nvdriver` parity:** delivers 18.5 tok/s at 1K context with `DSpark` (1.83×–1.85× over undrafted; 15.7 tok/s at 16K; +5.9% to +8.0% with dense-I4 enabled), while the open-source `nvdriver` Rust shim matches Stock CUDA 12.6 and `volta-forever` 13.0 with 161/161 (100%) bit-exact greedy SHA parity, zero proprietary `libcuda.so.1`, and zero kernel faults.

| Workload | Best Config / Stack | Measured | Other Stacks / Notes |
|---|---|---|---|
| `LFM3-1.7B` c=1 chat greedy | `DSpark` (`volta-forever` `13.0`) | 50.5 tok/s (1.32×) | `nvdriver` 50.3 tok/s · Stock 49.3 tok/s |
| `LFM3-1.7B` c=8 code T=0.7 | `NoDraft` (`volta-forever` `13.0`) | 224.2 tok/s | `nvdriver` 222.9 tok/s · Stock 215.6 tok/s |
| `LFM3-1.7B` cold prefill (2K / 32K) | `volta-forever` `13.0` | 1,203 / 597 tok/s | Stock & `nvdriver` 1,198 / 596 tok/s |
| `LFM3-1.7B` 6-turn agentic c=8 | `--prompt-cache-gib 4` | 138.9–139.7 s (88.7% hit) | 4.16×–4.18× faster vs 580.8 s uncached |
| `LFM3-1.7B` max concurrent context | Stock / `nvdriver` tie | 221,664 tok (4×64K) | 221,480 tok (8×32K, 528K RAM KV pool) |
| `LFM3-Omni-2B` c=1 code & 4×1024² vision | `DSpark` (`volta-forever` / Stock) | 50.5 / 48.3 tok/s | `nvdriver` 49.9 / 47.9 tok/s (1.05–1.07 s TTFT) |
| `LFM3-Omni-2B` c=4 1080p vision | `DSpark` (Stock) | 32.3 tok/s (7.76 s wall) | `nvdriver` 31.3 tok/s · 14/15 (93%) OCR |
| `Inkling-2-Mini-HI2` 1K / 16K decode | `DSpark` (`nvdriver` / `volta-forever`) | 18.5 / 15.7 tok/s | Stock 17.5 / 15.1 tok/s · +5.9%–+8.0% dense-I4 |
| Deterministic tasks (`LFM3-1.7B` / `Omni-2B`) | All 3 stacks (exact tie) | 39/60 (65%) / 37/60 (62%) | 161/161 (100%) greedy output SHA match |

---

## Contents

1. [Bottom line](#1-bottom-line)
2. [Environment and pinned artifacts](#2-environment-and-pinned-artifacts)
3. [Tuning and configuration traps](#3-tuning-and-configuration-traps)
4. [Decode throughput and latency](#4-decode-throughput-and-latency)
5. [Cold prefill scaling](#5-cold-prefill-scaling)
6. [Drafter and dense-I4 ablation](#6-drafter-and-dense-i4-ablation)
7. [Quality and cross-stack parity](#7-quality-and-cross-stack-parity)
8. [Vision](#8-vision)
9. [Agentic sessions and context capacity](#9-agentic-sessions-and-context-capacity)
10. [Reproducibility](#10-reproducibility)

---

## 1. Bottom line

- **Open-source userspace `nvdriver` achieves functional and performance parity with Stock CUDA `12.6` across every tested Xavier workload:** Across 161 deterministic greedy comparisons (`Inkling-2-Mini-HI2` CLI, `LFM3-1.7B` cold prefill, 60 task prompts, 18 concurrent agent turns, `LFM3-Omni-2B` tasks, and 4 vision prompts), `nvdriver` produced 161/161 (100%) identical SHA-256 outputs to both Stock CUDA `12.6` and `volta-forever` `13.0`, with zero proprietary `libcuda.so.1` mappings and zero `dmesg` GPU/SKED/MMU faults.
- **Keep kernel vs userspace `nvdriver` distinct:** This benchmark evaluates the userspace `nvdriver` Rust CUDA Driver API shim (`/opt/nvdriver-gv11b/cuda-shim/libnvdriver_cuda.so`, symlinked as `libcuda.so.1`), which replaces NVIDIA's closed userspace `libcuda.so.1` and drives Linux `7.3.6-xavier1-gpu` `/dev/nvgpu/igpu0/*` + `/dev/nvmap` directly via Volta QMDs, `VOLTA_DMA_COPY_A` (`0xc3b5`) Copy Engine transfers, and `VOLTA_USERMODE_A` (`0xc361`) doorbells. The separate bare-metal `nvidia_rs.ko` kernel driver track (`tegra_gv11b=1`, hardware bring-up Stages 0–5) was not swapped in for these inference runs.
- **Know when to draft on `LFM3` vs `Inkling-2`:** On `LFM3-1.7B`, DSpark accelerates single-stream (c=1) chat greedy decode by 1.30×–1.32× (49.3–50.5 tok/s vs 37.4–38.7 tok/s) and code greedy by 1.04×–1.06× (40.2–41.0 tok/s vs 38.3–38.7 tok/s); on `LFM3-Omni-2B` c=1 code greedy it yields 1.30×–1.31× (49.9–50.5 tok/s vs 38.3–38.6 tok/s). At higher concurrency on `LFM3-1.7B`, DSpark crosses below parity at c=4 (0.96× code T=0) and trails undrafted serving at c=8 (0.79×–0.81×, 170.1–180.5 tok/s vs 215.8–221.7 tok/s code T=0) as 8-stream verification saturates Volta compute. On 13.66 GiB `Inkling-2-Mini-HI2-3.5bpw` (c=1), where plain decode is strictly LPDDR4x-bandwidth-bound at 9.3–10.4 tok/s, DSpark (5.05 tok/round at 1K/16K) lifts throughput by 1.62×–1.85× (15.1–18.5 tok/s).

---

## 2. Environment and pinned artifacts

**Methodology:** All HTTP suites ran directly against `tensorfold-native serve` over `127.0.0.1` loopback on a single dedicated Jetson AGX Xavier (`xavier-1`) under `25w-perf --allow-over-15w`, with thermal abort protection at 75.0 °C and automatic restoration to `15w-stock` (`max_freq` = 675,750,000 Hz) plus `dmesg` audit after every phase (0 faults observed across all phases, peak temperature 50.5 °C). Numbers trace directly to [`results/summary_tables.json`](results/summary_tables.json) and raw files in [`results/`](results).

### Hardware and OS

| Property | Value (`results/hardware_xavier.json`) |
|---|---|
| Board alias | `xavier-1` (NVIDIA Jetson AGX Xavier Developer Kit) |
| GPU / architecture | Volta GV11B (`sm_72`, 512 CUDA cores, 64 Tensor Cores) |
| Clocks (`25w-perf` benchmark) | GPU max 828,750,000 Hz, EMC 2,133,000,000 Hz |
| Clocks (`15w-stock` idle/restored) | GPU max 675,750,000 Hz |
| CPU | 8× Carmel ARMv8.2 cores (`aarch64`, 100% scaling during bench) |
| Unified memory / idle available | 31,866,492 kB (30.4 GiB) / 25,471,284 kB (24.3 GiB, 424 MiB CmaFree) |
| Swap | 31,865,852 kB |
| OS / kernel | Arch Linux ARM (Omarchy) on mainline `7.3.6-xavier1-gpu` |
| Storage direct read | NVMe 1.0 GiB (`dd iflag=direct`): 1.9 GB/s (0.561 s) |

### Pinned software and weight checkpoints

- **Inference engine:** `TensorFold` `v1.3.7` (`c83585fa0`), `tensorfold-native 1.3.7` (HTTP OpenAI serving for `LFM3`) and `tensorfold` CLI (direct `run` for `Inkling-2-Mini-HI2-3.5bpw`).
- **CUDA stacks compared:**
  - Stock CUDA `12.6`: `nvcc` `cuda_12.6.r12.6/compiler.35059454_0`, proprietary `libcuda.so.1.1`.
  - `volta-forever` `13.0`: `/opt/volta-forever/forward` with `VF_CUBLAS_BF16_TC=1` and `VF_CUBLAS_BF16_SKINNY=1`.
  - `nvdriver` Rust shim: `libnvdriver_cuda.so` (`sha256` prefix `9b0e26fcc7388b09`), `/opt/nvdriver-gv11b/cuda-shim`.
- **Checkpoints (`results/hardware_xavier.json`):**
  - `LFM3-1.7B` (3.24 GiB on disk, 2.30 GiB CUDA W8A8 resident, `TF_LFM3_MODE=int8` via `IMMA.8816 + IDP.4A`).
  - `LFM3-1.7B-DSpark` (0.59 GiB on disk, depth=8, block=8, W8A8 INT8).
  - `LFM3-Omni-2B` (4.05 GiB on disk, 2.92 GiB CUDA W8A8 + vision tower + DSpark resident).
  - `Inkling-2-Mini-HI2-3.5bpw` (13.66 GiB on disk, `inkling2_loop`).

---

## 3. Tuning and configuration traps

1. **GV11B `SKEDCHECK18_L1_CONFIG_TOO_SMALL` on `> 48 KiB` dynamic shared memory (`Inkling-2` 16K prefill):**
   - `tf_ink2_attn_prompt` requests 98,304 B (96 KiB) dynamic shared memory, which tripped `gm20b_gr_intr_check_gr_sked_exception: esr 0x02000000` on early `nvdriver` runs.
   - Emitting `VOLTA_COMPUTE_A` method `NVC3C0_SET_SKEDCHECK = 0x023c` with value `1` once during channel initialization cleared bit 25 cleanly, unlocking 1K–16K prefill and 16K DSpark on `nvdriver` with zero `dmesg` faults.
2. **Unified-memory `0x805` GPU L2 cache coherence across CPU and GPU:**
   - Mainline Xavier mappings using `0x805` write-back GPU L2 caching leave CPU `dc civac` out of sync with dirty L2 lines; routing `HtoD`, `DtoH`, `DtoD`, and `cuModuleLoadData` through `VOLTA_DMA_COPY_A` (`0xc3b5`) Copy Engine bounce staging keeps device/host memory coherent and matches Stock `token_sha256` bit-for-bit.
3. **`Inkling-2-Mini-HI2-3.5bpw` HTTP `serve` admission vs CLI `run`:**
   - Calling `tensorfold-native serve` on `Inkling-2-Mini-HI2-3.5bpw` exits with `cannot estimate checkpoint weight files (FileNotFound); refusing CUDA admission` because `model.safetensors.index.json` references `model-vision.safetensors` which is not shipped in the checkpoint directory. `tensorfold run` bypasses that pre-check cleanly, so all `Inkling-2` tests ran via `tensorfold run --tokens-file` (`--context 262144`).
4. **`LFM3` native reasoning switch and capabilities (`/v1/models`):**
   - Both `LFM3-1.7B` and `LFM3-Omni-2B` report `"reasoning": {"default_enabled": true}`, `"prompt_cache": true`, `"logprobs": false`, and `"prompt_logprobs": false` in `/v1/models` (`results/*-dspark.json`). We served with `--no-thinking` and `"chat_template_kwargs": {"enable_thinking": false}` so `max_tokens=128` budgets apply strictly to final responses.

---

## 4. Decode throughput and latency

All `LFM3-1.7B` HTTP decode matrices served `--context 32768 --parallel 8 --prompt-cache-gib 4` with `max_tokens=128`, repeating twice per `(workload, temperature, concurrency)` cell (T=0.7 uses `top_p=0.95`, `top_k=20`). Because DSpark emits verified multi-token bursts per round, SSE-chunk ITL (`itl_p50` / `itl_p95` / `itl_p99`) reflects verified step intervals rather than single-token cadence.

[![LFM3-1.7B decode throughput across concurrency and sampling](charts/decode_throughput_concurrency.png)](charts/decode_throughput_concurrency.png)

### Code workload: aggregate decode tok/s (per-stream median), TTFT and ITL in ms

| Arm (`results/summary_tables.json`) | T=0 c=1 tok/s (TTFT / p50 / p95 / p99) | T=0 c=4 agg (stream) | T=0 c=8 agg (stream) | T=0.7 c=1 tok/s | T=0.7 c=4 agg (stream) | T=0.7 c=8 agg (stream) |
|---|---|---|---|---|---|---|
| Stock CUDA 12.6 (DSpark) | 40.2 (86.1 / 38.9 / 39.9 / 40.5) | 110.8 (30.2) | 170.1 (23.8) | 38.2 | 114.7 (30.0) | 175.4 (24.8) |
| `volta-forever` 13.0 (DSpark) | **41.0** (83.8 / 38.1 / 39.2 / 39.7) | 112.5 (30.8) | 180.5 (25.1) | **40.3** | 117.5 (30.6) | 187.7 (26.6) |
| `nvdriver` Rust Shim (DSpark) | 40.6 (85.3 / 38.4 / 39.6 / 40.3) | 111.4 (30.5) | 179.6 (24.7) | 40.1 | 115.8 (30.2) | 185.8 (26.4) |
| Stock CUDA 12.6 (NoDraft) | 38.4 (77.5 / 26.0 / 26.2 / 26.2) | 115.9 (29.8) | 215.8 (27.8) | 37.0 | 118.5 (30.0) | 215.6 (27.6) |
| `volta-forever` 13.0 (NoDraft) | 38.7 (76.6 / 25.8 / 26.0 / 26.1) | **117.7** (30.1) | **221.7** (28.6) | 38.5 | **119.1** (30.1) | **224.2** (28.8) |
| `nvdriver` Rust Shim (NoDraft) | 38.3 (78.8 / 26.1 / 26.2 / 26.3) | 115.6 (29.8) | 221.3 (28.5) | 38.2 | 115.7 (29.3) | 222.9 (28.6) |

### Chat workload: aggregate decode tok/s (per-stream median), TTFT and ITL in ms

| Arm (`results/summary_tables.json`) | T=0 c=1 tok/s (TTFT / p50 / p95 / p99) | T=0 c=4 agg (stream) | T=0 c=8 agg (stream) | T=0.7 c=1 tok/s | T=0.7 c=4 agg (stream) | T=0.7 c=8 agg (stream) |
|---|---|---|---|---|---|---|
| Stock CUDA 12.6 (DSpark) | 49.3 (86.3 / 39.6 / 40.7 / 42.3) | 117.9 (34.5) | 173.8 (25.9) | 36.2 | 112.0 (31.2) | 173.0 (24.6) |
| `volta-forever` 13.0 (DSpark) | **50.5** (83.4 / 38.5 / 39.8 / 41.1) | **119.9** (34.9) | 177.3 (26.3) | 37.1 | 114.7 (32.1) | 174.8 (24.9) |
| `nvdriver` Rust Shim (DSpark) | 50.3 (84.3 / 38.6 / 40.0 / 41.3) | 119.5 (34.6) | 176.3 (26.0) | 36.6 | 113.8 (31.8) | 174.1 (24.9) |
| Stock CUDA 12.6 (NoDraft) | 37.4 (82.8 / 26.8 / 28.9 / 30.1) | 116.9 (29.8) | 219.2 (28.3) | 38.4 | 118.0 (29.8) | 220.2 (28.2) |
| `volta-forever` 13.0 (NoDraft) | 38.7 (75.6 / 25.8 / 26.0 / 26.0) | 117.7 (30.2) | **221.9** (28.6) | **38.5** | **118.7** (30.0) | **223.0** (28.6) |
| `nvdriver` Rust Shim (NoDraft) | 38.4 (76.3 / 26.0 / 26.2 / 26.3) | 116.1 (29.8) | 219.9 (28.4) | 38.2 | 117.4 (29.7) | 221.2 (28.4) |

[![TTFT and ITL scaling across concurrency](charts/latency_ttft_itl.png)](charts/latency_ttft_itl.png)

- Across all 24 `LFM3-1.7B` cells, `nvdriver` runs within −0.2% to −2.8% of `volta-forever` `13.0` and −2.3% to +6.0% of Stock CUDA `12.6` (leading Stock at c=8 code: 221.3 vs 215.8 tok/s NoDraft T=0, and 179.6 vs 170.1 tok/s DSpark T=0).
- Undrafted (`--no-drafts`) serving maintains tighter tail latency (p95 = 26.0–39.3 ms) across c=1..8 and scales from 38.7 tok/s at c=1 to 224.2 tok/s at c=8 (5.8× batch scaling).

---

## 5. Cold prefill scaling

Cold prefill runs disabled prefix caching (`--prompt-cache-gib 0 --no-drafts`) and salted each prompt (2K–32K on `LFM3-1.7B`; 1K–16K on `Inkling-2-Mini-HI2-3.5bpw`), warming kernels once before timed passes.

[![Cold prefill scaling across 1K to 32K tokens](charts/cold_prefill_scaling.png)](charts/cold_prefill_scaling.png)

| Model and Stack (`results/summary_tables.json`) | 1K tok/s (TTFT) | 2K tok/s (TTFT) | 4K tok/s (TTFT) | 8K tok/s (TTFT) | 16K tok/s (TTFT) | 32K tok/s (TTFT) |
|---|---|---|---|---|---|---|
| `LFM3-1.7B` Stock CUDA 12.6 | — | 1,198.4 (1.69 s) | 1,135.7 (3.59 s) | 1,007.6 (8.11 s) | 820.6 (19.94 s) | 595.9 (54.96 s) |
| `LFM3-1.7B` `volta-forever` 13.0 | — | **1,202.8** (1.69 s) | **1,136.3** (3.59 s) | **1,009.3** (8.10 s) | **821.1** (19.93 s) | **596.6** (54.89 s) |
| `LFM3-1.7B` `nvdriver` Rust Shim | — | 1,198.4 (1.69 s) | 1,135.7 (3.59 s) | 1,008.5 (8.10 s) | 820.0 (19.96 s) | 595.9 (54.96 s) |
| `Inkling-2-HI2` Stock CUDA 12.6 | **230.7** (4.44 s) | 235.4 (8.70 s) | 224.9 (18.21 s) | 212.4 (38.57 s) | 193.7 (84.58 s) | — |
| `Inkling-2-HI2` `volta-forever` 13.0 | 229.9 (4.45 s) | **236.0** (8.68 s) | **225.7** (18.15 s) | 212.5 (38.55 s) | 193.5 (84.68 s) | — |
| `Inkling-2-HI2` `nvdriver` Rust Shim | 229.4 (4.46 s) | 235.1 (8.71 s) | 225.3 (18.18 s) | **213.0** (38.46 s) | **193.8** (84.54 s) | — |

At 32K tokens (32,750 actual prompt tokens), `nvdriver` finishes prefill in 54.959 s vs 54.957 s on Stock CUDA `12.6` (2 ms difference over 55 seconds) with bit-exact greedy output (`3e7210bba0490e35`).

---

## 6. Drafter and dense-I4 ablation

[![DSpark speculative decoding ablation across models and stacks](charts/drafter_ablation.png)](charts/drafter_ablation.png)

### Cross-model DSpark vs undrafted summary (`T=0.0`, `results/summary_tables.json`)

| Model and Bucket | Undrafted Stock / VF / nvdrv (tok/s) | DSpark Stock / VF / nvdrv (tok/s) | Speedup (Stock / VF / nvdrv) | Accepted/Drafted (`Inkling-2`) |
|---|---|---|---|---|
| `LFM3-1.7B` c=1 Chat | 37.4 / 38.7 / 38.4 | 49.3 / **50.5** / 50.3 | 1.32× / 1.30× / 1.31× | — |
| `LFM3-1.7B` c=4 Code | 115.9 / **117.7** / 115.6 | 110.8 / 112.5 / 111.4 | 0.96× / 0.96× / 0.96× | — |
| `LFM3-1.7B` c=8 Code | 215.8 / **221.7** / 221.3 | 170.1 / 180.5 / 179.6 | 0.79× / 0.81× / 0.81× | — |
| `LFM3-Omni-2B` c=1 Code | 38.6 / 38.6 / 38.3 | 50.3 / **50.5** / 49.9 | 1.30× / 1.31× / 1.30× | — |
| `Inkling-2` 1K (i4=0) | 10.1 / 10.1 / 10.0 | 17.5 / 18.5 / **18.5** | 1.73× / 1.83× / 1.85× | 106/107 (5.05 tok/rd) |
| `Inkling-2` ha (i4=0) | 10.4 / 10.4 / 10.3 | 14.4 / **14.5** / 14.4 | 1.39× / 1.39× / 1.40× | 88/125 (2.20 tok/rd) |
| `Inkling-2` 16K (i4=0) | 9.3 / 9.4 / 9.3 | 15.1 / **15.7** / 15.6 | 1.62× / 1.67× / 1.68× | 106/109 (5.05 tok/rd) |

### `Inkling-2-Mini-HI2-3.5bpw` `TF_XAVIER_DENSE_I4=1` plain-decode ablation (`results/inkling2_3way.json`)

| Prompt | Plain i4=0 Stock / VF / nvdrv (tok/s) | Plain i4=1 Stock / VF / nvdrv (tok/s) | I4=1 Gain | Notes |
|---|---|---|---|---|
| `pp1024` (1,024 tok) | 10.07 / 10.10 / 10.00 | 10.84 / **10.85** / 10.71 | +7.1% to +7.6% | Same SHA `8dfadde39023` |
| `ha` (155 tok) | 10.39 / 10.39 / 10.31 | 11.21 / **11.22** / 11.05 | +7.2% to +8.0% | Dense-I4 path shifts greedy SHA to `07b4991e8090` across all 3 stacks |
| `pp16384` (16,384 tok) | 9.34 / 9.35 / 9.27 | **10.00** / 9.99 / 9.82 | +5.9% to +7.1% | Same SHA `8dfadde39023` |

---

## 7. Quality and cross-stack parity

Because `TensorFold` `v1.3.7` explicitly reports `"logprobs": false` and `"prompt_logprobs": false` in `/v1/models`, quality and numerical equivalence were evaluated across all three stacks using the frozen 60-item deterministic task battery (`max_tokens=1024`, greedy T=0, `seed=42`), the 15-check vision OCR suite, and bitwise SHA-256 comparison across every greedy workload.

[![60-item tasks, Inkling-2 ablations, and 100% cross-stack SHA parity](charts/quality_parity_tasks.png)](charts/quality_parity_tasks.png)

### Deterministic 60-item task battery and 15-check Vision OCR (`results/summary_tables.json`)

| Model | Overall (60) | Math (25) | Code (20) | Logic (15) | Vision OCR (15) | 3-Stack Exact SHA Match |
|---|---|---|---|---|---|---|
| `LFM3-1.7B` W8A8 (Stock / VF / nvdrv) | 39/60 (65.0%) | 25/25 (100%) | 0/20 (0%) | 14/15 (93.3%) | — | **60/60 (100%)** |
| `LFM3-Omni-2B` W8A8 (Stock / VF / nvdrv) | 37/60 (61.7%) | 24/25 (96.0%) | 0/20 (0%) | 13/15 (86.7%) | 14/15 (93.3%) | **60/60 tasks + 4/4 vision (100%)** |

All 0/20 scores on `code` stemmed from the 1.7B–2B models exhausting the 1,024-token budget on binary XOR step-by-step expansions under `--no-thinking`; every generated output was bit-identical across Stock CUDA `12.6`, `volta-forever`, and `nvdriver`. On `Inkling-2-Mini-HI2-3.5bpw`, all 14/14 cold prefill and decode ablation configs produced identical SHA-256 hashes across all three stacks (`results/inkling2_3way.json`). Across all 161 greedy comparisons (14 + 5 + 60 + 18 + 60 + 4), 3-stack exact agreement is **161/161 (100%)**.

---

## 8. Vision

`LFM3-Omni-2B` was served with `--no-thinking --vision --vision-image-tokens 512 --context 16384 --parallel 4 --prompt-cache-gib 2` (W8A8 INT8 vision tower resident in 2.56 GiB undrafted / 2.92 GiB with DSpark) and tested on all four synthetic PNG suites (`images/`) plus c=4 concurrent 1080p. All six arms scored an identical 14/15 (`vis_512` 4/4, `vis_1024` 3/3, `vis_1080p` 3/4, `vis_multi4` 4/4; on `vis_1080p`, the 2B model transcribed `allocator.py`, `42`, and `ZeroDivisionError` accurately and only misread the hyphen in `ERR-9042` as `ERR=9042`).

[![LFM3-Omni-2B Vision TTFT, decode speed, and concurrent 1080p throughput](charts/vision_benchmark.png)](charts/vision_benchmark.png)

| Arm (`results/summary_tables.json`) | 512² TTFT / Dec (297 tok) | 1024² TTFT / Dec (532 tok) | 1080p TTFT / Dec (518 tok) | 4×1024² TTFT / Dec (531 tok) | c=4 1080p Wall / TTFT / Agg Dec |
|---|---|---|---|---|---|
| Stock CUDA 12.6 (DSpark) | 641.5 ms / 40.9 | 1,624.6 ms / **41.8** | 1,595.9 ms / **43.0** | 1,068.8 ms / **48.3** | **7.76 s** / 3,924.3 ms / **32.3 tok/s** |
| `volta-forever` 13.0 (DSpark) | 637.0 ms / 40.8 | 1,610.3 ms / 41.7 | 1,594.2 ms / 42.9 | 1,061.9 ms / 48.2 | 7.97 s / 3,927.9 ms / 31.2 tok/s |
| `nvdriver` Rust Shim (DSpark) | 639.8 ms / 40.6 | 1,616.2 ms / 41.3 | 1,607.5 ms / 42.4 | 1,070.0 ms / 47.9 | 8.07 s / 3,973.8 ms / 30.8 tok/s |
| Stock CUDA 12.6 (NoDraft) | **623.8 ms** / 38.2 | 1,597.2 ms / 38.0 | 1,581.5 ms / 38.0 | **1,050.2 ms** / 38.0 | 7.88 s / **3,851.4 ms** / 31.6 tok/s |
| `volta-forever` 13.0 (NoDraft) | 624.0 ms / 38.2 | **1,594.7 ms** / 38.0 | **1,575.0 ms** / 38.0 | 1,050.3 ms / 38.0 | 7.83 s / 3,851.7 ms / 31.9 tok/s |
| `nvdriver` Rust Shim (NoDraft) | 629.4 ms / 37.9 | 1,606.2 ms / 37.8 | 1,583.1 ms / 37.8 | 1,055.2 ms / 37.8 | 8.07 s / 3,899.6 ms / 30.8 tok/s |

---

## 9. Agentic sessions and context capacity

[![Agentic 6-turn caching speedups and concurrent context probes](charts/agentic_and_maxctx.png)](charts/agentic_and_maxctx.png)

### 9.1 Six-turn coding agent simulation (`LFM3-1.7B` DSpark, 4K to 14.7K tokens/stream)

| Arm (`results/summary_tables.json`) | c=1 Wall (T1 / T2–6 TTFT / Hit%) | c=4 Wall (T1 / T2–6 TTFT / Hit%) | c=8 Wall (T1 / T2–6 TTFT / Hit%) | c=8 T6 TTFT | Peak RAM (c=8) |
|---|---|---|---|---:|---:|
| Stock CUDA 12.6 (4 GiB cache) | 39.67 s (3.54 s / 3.03 s / 77.3%) | 98.15 s (6.15 s / 5.50 s / 83.0%) | **138.92 s** (2.38 s / **2.97 s** / **88.7%**) | 5.95 s | 16,965 MiB |
| `volta-forever` 13.0 (4 GiB cache) | **39.31 s** (3.52 s / 3.03 s / 77.3%) | **97.55 s** (6.13 s / 5.50 s / 83.0%) | 138.95 s (2.41 s / 3.01 s / **88.7%**) | **5.88 s** | 17,139 MiB |
| `nvdriver` Rust Shim (4 GiB cache) | 39.47 s (3.53 s / 3.03 s / 77.3%) | 98.16 s (6.14 s / 5.52 s / 83.0%) | 139.72 s (2.40 s / 3.05 s / **88.7%**) | 5.97 s | 14,207 MiB |
| No-cache baseline (Stock CUDA, `--prompt-cache-gib 0`) | 84.56 s (3.52 s / 11.44 s / 0.0%) | 299.99 s (10.45 s / 37.23 s / 0.0%) | 580.78 s (24.70 s / 89.56 s / 0.0%) | 135.22 s | 10,293 MiB |

Stock CUDA 12.6 ran the full cached 4 GiB sweep identically to `volta-forever` and `nvdriver` (row 1 above); row 4 isolates `--prompt-cache-gib 0` as the single shared cache-off control baseline. With `--prompt-cache-gib 4`, `nvdriver` matches Stock CUDA `12.6` and `volta-forever` turn-for-turn (T1–T6 output SHAs identical across all 18 concurrent rounds at c=1, 4, 8), holding Turn-6 median TTFT at 5.88–5.97 s vs 135.22 s uncached (22.7×–23.0× lower Turn-6 TTFT) and delivering 4.16×–4.18× faster c=8 session wall time (138.92–139.72 s vs 580.78 s). Note that `tensorfold-native` does not expose `/flush_cache`, so consecutive c=1 to c=4 to c=8 runs on the same server reuse the persistent 4 GiB prompt cache (yielding 25.0% warm Turn-1 hits on session 0 at c=4 and 50.0% across sessions 0–3 at c=8, explaining why Turn-1 TTFT drops from 6.13–6.15 s at c=4 to 2.38–2.41 s at c=8), while Turns 2–6 measure steady-state multi-turn prefix reuse (88.7% cache hit rate at c=8).

### 9.2 Empirical and analytical concurrent context capacity

Probed via [`scripts/bench_maxctx.py`](scripts/bench_maxctx.py) on `LFM3-1.7B` (`--parallel 8 --context 65536 --prompt-cache-gib 0 --no-drafts`):

| Configuration | Resident Model | In-RAM KV Pool | Fixed Stream Overhead | Verified c=1 / c=4 / c=8 Probes | Used RAM at Max Probe |
|---|---|---|---|---|---|
| `LFM3-1.7B` Stock (`maxctx`) | 2.30 GiB | 3.12 GiB (1,032 × 512-row pages = 528,384 tok) | 13 MiB × 8 | 55,416 (64K) / 221,664 (4×64K) / 221,480 (8×32K) | 9,507 MiB / 31,119 MiB |
| `LFM3-1.7B` `nvdriver` (`maxctx`) | 2.30 GiB | 3.12 GiB (1,032 × 512-row pages = 528,384 tok) | 13 MiB × 8 | 55,416 (64K) / 221,664 (4×64K) / 221,480 (8×32K) | **9,494 MiB** / 31,119 MiB |
| `LFM3-1.7B` DSpark (4 GiB cache) | 2.66 GiB | 1.57 GiB (520 × 512-row pages = 266,240 tok) | 49 MiB × 8 + 4.0 GiB cache | c=8 × 14.6K agentic (116,950 tok active) | 14,207–17,139 MiB |
| `LFM3-Omni-2B` Vision + DSpark | 2.92 GiB | 0.40 GiB (132 × 512-row pages = 67,584 tok) | 32 MiB × 4 + 2.0 GiB cache | c=4 1080p concurrent (4/4 pass) | 11,217–11,223 MiB / 31,119 MiB |

Both Stock CUDA `12.6` and open-source `nvdriver` passed every context probe identically up to 221,664 aggregate tokens (4 × 55,416) and 221,480 aggregate tokens (8 × 27,685), leaving over 21 GiB of unified memory available for larger KV pools.

---

## 10. Reproducibility

- **Workspace:** `lfm3-inkling2-xavier/` in this repository
  - **Dataset and image generator:** [`make_datasets.py`](scripts/make_datasets.py) (uses frozen prompts in [`datasets/`](datasets) and synthetic PNGs in [`images/`](images); regenerate `tokenizer.json` from `LFM3-1.7B` before re-running `make_datasets.py`)
  - **Benchmark runners:** [`bench_http.py`](scripts/bench_http.py), [`bench_maxctx.py`](scripts/bench_maxctx.py), [`bench_inkling2.py`](scripts/bench_inkling2.py), [`run_xavier_suite.py`](scripts/run_xavier_suite.py)
  - **Chart generator:** [`make_charts.py`](scripts/make_charts.py) (verified deterministic: consecutive runs produce identical SHA-256 `ac8f4f92` for [`summary_tables.json`](results/summary_tables.json))
  - **Raw results and startup receipts:** [`results/`](results) ([`hardware_xavier.json`](results/hardware_xavier.json), [`summary_tables.json`](results/summary_tables.json), [`inkling2_3way.json`](results/inkling2_3way.json), `lfm3-17b-*.json`, `omni-*.json`, and `*-startup.log`)
  - **Charts:** [`charts/`](charts) (`headline.png`, `decode_throughput_concurrency.png`, `latency_ttft_itl.png`, `cold_prefill_scaling.png`, `drafter_ablation.png`, `quality_parity_tasks.png`, `vision_benchmark.png`, `agentic_and_maxctx.png`)
