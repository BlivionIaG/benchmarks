# Qwen3.8-Flash-Next (TP=1 DGX Spark / NVIDIA GB10) Benchmark & Quality Report: TensorFold `v1.3.8` vs Hibana `main` (`1e8234f7`)

**Date:** December 4, 2026  
**Target Model:** `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`, 48 layers: 36 Gated DeltaNet + 12 sparse attention, 512 routed experts / top-10, 262,144 max context, BF16 vision tower)  
**Test Methodology:** Single-Spark (`TP=1`) dedicated runs on two identically equipped NVIDIA GB10 (`sm_121`) systems with the co-located production inference service stopped during benchmarking (restored and verified `200 OK` afterwards). All HTTP suites executed directly over host loopback (`127.0.0.1`) to avoid remote client LAN/tunnel latency (`125–176 ms` measured ping RTT).

---

## 1. Executive Verdict & Recommendations

| Winner by Dimension | Winning Configuration | Measured Result | Runner-Up / Comparison |
|---|---|---|---|
| **Overall Speed (`c=1,4,8` decode & prefill)** | **Hibana `--fast` (`MTP`)** | `112.4–122.1 tok/s` (`c=1`), `248.3–263.9` (`c=4`), `309.0–328.0` (`c=8`); `3,745 tok/s` prefill | Hibana `--fast` (`DFlash2`): `305.1` (`c=8`); TensorFold `MLX-4bit`: `141.3` (`c=8`) |
| **Lossless / Exact Quality + Speed** | **Hibana `--exact` (`MTP` / `DFlash2`)** vs **TensorFold `FP4-Local`** | Hibana Exact (`MTP`): `54.9 / 130.8 / 179.4 tok/s` (`c=1,4,8`), `44/60` (`73.3%`) tasks, `3,593 tok/s` prefill | TensorFold `FP4-Local`: `52.5 / 122.9 / 143.2 tok/s`, **`45/60` (`75.0%`) tasks**, `2,154 tok/s` prefill |
| **TensorFold `v1.3.8` Best Weight Choice** | **`FP4-Local` (quality & `c=8`) / `MLX-4bit-MTP` (`c=1` speed)** | `MLX-4bit-MTP`: `69.6 tok/s` (`c=1`), `39/60` (`65.0%`) tasks; `FP4-Local`: `52.5` (`c=1`), `143.2` (`c=8`), **`45/60` (`75.0%`) tasks** | `MLX-4bit-MTP` loads in `222–235s` vs `FP4-Local` `75.8s`; `MLX-4bit` lost 5 code tracing tasks |
| **Best Drafter Config** | **Hibana: `MTP` (`SPEC=8`, `w2` head)** (or **`DFlash2`** on sampled/vision); **TensorFold: `MTP + copies`** | Hibana `MTP` adds **2.52×–2.78×** (`c=1`), **2.38×–2.53×** (`c=4`), **2.05×–2.21×** (`c=8`) vs `SPEC=0`; TensorFold `MTP` adds **2.17×–2.26×** (`c=1`), **1.76×–1.93×** (`c=4`) | Hibana `DFlash2` excels on vision (`182–211 tok/s` `c=1`) & preserves `44/60` tasks (`2:1.0` accept) |
| **Long-Context Agentic Coding** | **Hibana (`HIBANA_SSD=1` + prefix cache)** | **`79.8%` prefix cache hit** -> `c=8` 6-turn (~25.6K tok) session in **`71.7s`** (`fast`) / **`92.8s`** (`exact`) | TensorFold `v1.3.8` (`prompt_cache: false` on `qwen4_exp` CUDA): `0.0%` hit -> **`410.0s`–`415.0s`** (`5.7×` slower) |
| **Multimodal Vision (`c=1` & `c=4`)** | **Hibana `--fast` (`DFlash2` `c=1` / `MTP` `c=4`)** | `c=1`: `182–211 tok/s` (`DFlash2`), `256 ms` TTFT (`512²`); `c=4 1080p`: `170.1 tok/s` (`2.23s` wall, `MTP`) | TensorFold `v1.3.8 --vision`: `70–119 tok/s` `c=1`; `22.7–23.1 tok/s` (`17.0s` wall) at `c=4 1080p` |
| **Concurrent Context Capacity (`TP=1`)** | **Hibana `--fast` (NVFP4 KV + W3 + SSD)** | **`1,695,983` KV pages (~`1.70M` tok RAM)** + `108` state slots + `200 GiB` SSD; verified `260K` `c=1`, `524K` agg `c=4`/`c=8` | TensorFold `v1.3.8` requires `TF_FLASHNEXT_KV_PAGES=256` (`~731K–753K` tok capacity) to run `--parallel 8` at `262K` |

**Bottom Line:**
- **Use Hibana `--fast` (`MTP`, `HIBANA_MAX_BATCH=8`, `HIBANA_VISION=1`, `HIBANA_SSD=1`)** for maximum TP=1 DGX Spark throughput (`2.1×` over Hibana Exact, `2.3×` over TensorFold `v1.3.8` at `c=8`), fastest prefill (`3,745 tok/s`), vision concurrency, and `5.7×` faster multi-turn agentic coding. Expect a measured **quality trade-off**: `0.0673 nats` truncated KLD vs Exact (`+0.0541` excess over `0.0132` floor), `92.08%` argmax agreement (`96.5–97.2%` on code/math/structured, `86.4–89.0%` on multilingual/prose), and `42/60` (`70.0%`) vs `44/60` (`73.3%`) on deterministic reasoning tasks (`hib-fast-dflash2` recovers `44/60` via stricter `2:1.0` accept rule).
- **Use Hibana `--exact` (`MTP`, `HIBANA_MAX_BATCH=8`)** when you want **zero quality loss** (`NVFP4` experts + `FP8` trunk/KV, exact verification), `3.6K tok/s` prefill, prefix caching + `200 GiB` SSD spillover, and `179 tok/s` (`c=8`) decode — or **TensorFold `v1.3.8` with `nvidia/Qwen3.8-Flash-Next-FP4-Local` + `TF_FLASHNEXT_KV_PAGES=256`** when exact TensorFold `stable` semantics and peak deterministic task accuracy (`45/60 = 75.0%`, `59/60` agreement with Hibana Exact) matter over prefill/prefix-cache speed (`2.1K tok/s` prefill, no prefix cache on `qwen4_exp` CUDA in `v1.3.8`).

---

## 2. Environment, Hardware & Pinned Artifact Receipts

### Hardware Comparison (Spark 1 vs Spark 2)

| Property | Spark 1 (`spark-1`) | Spark 2 (`spark-2`) |
|---|---|---|
| **Engine Tested** | TensorFold `v1.3.8` (`tensorfold-native 1.3.8`) | Hibana `main` (`1e8234f776807c1eb0f17f34afe39fe7017c1543`) |
| **GPU / Driver / Max SM Clock** | NVIDIA GB10 (`sm_121`), `580.173.02`, `3003 MHz` | NVIDIA GB10 (`sm_121`), `580.173.02`, `3003 MHz` |
| **CPU** | 20 ARM cores (`10× Cortex-X925` + `10× Cortex-A725`) | 20 ARM cores (`10× Cortex-X925` + `10× Cortex-A725`) |
| **Unified Memory (Total / Idle Avail)** | `121.6 GiB` (`130,596,184,064 B`) / `113.5 GiB` | `119.6 GiB` (`128,453,017,600 B`) / `114.2 GiB` |
| **OS / Kernel** | Ubuntu `24.04.4 LTS`, `6.17.0-1031-nvidia` | Ubuntu, `6.17.0-1032-nvidia` |
| **Storage & Measured NVMe Read** | `916G` NVMe ext4 (`4.2 GB/s` `iflag=direct` 2 GiB read) | `3.6T` NVMe ext4 (`4.2 GB/s` `iflag=direct` 2 GiB read) |
| **OS Memory Guard** | `memory-guard` (`2 GiB` free floor) | `memory-guard` (`2 GiB` free floor) |

### Pinned Software & Weight Checkpoints

- **TensorFold (`v1.3.8`):** `tensorfold-1.3.8-linux-aarch64.tar.gz` (`sha256sum` verified), `engine: zig`, `version: 1.3.8`, `chip: nvidia-sm121`. Family capabilities (`results/tf_capabilities.json`): `qwen4_exp: ["mlx-q4g32", "modelopt-mixed", "tfq3"]`.
  - **`TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP`** (`sha=2b170fa6309d`, `106 GiB` on disk, `qwen4_exp`, `4-bit g32 affine` + MTP + vision tower).
  - **`nvidia/Qwen3.8-Flash-Next-FP4-Local`** (`sha=b9ce18a6887e`, `95.2 GiB` on disk, `qwen4_exp`, `modelopt MIXED_PRECISION`: `NVFP4` CSF experts + `W4A16_NVFP4` vision + BF16/FP8 unquantized/mixed attention/MTP).
- **Hibana (`main` @ `1e8234f776807c1eb0f17f34afe39fe7017c1543`, `eval` group `sharar-eval@d6e559d`):**
  - **`RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225242aacd3dbd3f9407468c2ee9a9d2594`** (`126 GiB`, `modelopt NVFP4` experts + `FP8`/`BF16` trunk + vision tower).
  - **`yemara/Qwen3.8-Flash-Next-NVFP4-sharar-w3-qad@5c4c62a62853caebea8cedda7fbed952efa1effe`** (`47.4 GiB`, 3-bit GPTQ routed experts + 231 QAD calibrated trunk matrices, fetched cleanly into `w3-checkpoints/flashnext-5c4c62a62853`).
  - **`incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744e85c17364dcc54a6a420af7135d4c7f6`** (`1.12 GiB`, block drafter).

---

## 3. Recommended Tuning, Default Traps & Configuration Verification

### Critical Configuration Findings (Double-Checked Live)

1. **TensorFold `v1.3.8` Default Memory Trap (`--parallel 8 --context 262144`):**
   - Out-of-the-box without paged KV, TensorFold allocates a dedicated 262K window per stream (`~7.92 GiB/stream`), failing `--parallel 8`:
     > `tensorfold: --parallel 8 needs 63.34 GiB for its streams at a 262144-token window, and the CUDA memory budget leaves 24.38 GiB: serve --parallel 3, or lower --context`
   - `--kv-cache fp8` is also unsupported on `qwen4_exp` CUDA (`tensorfold: --kv-cache fp8: this CUDA family keeps bf16 caches; serve without it`).
   - **Solution (`PAGED_KV_OK`):** Setting **`TF_FLASHNEXT_KV_PAGES=256 TF_FLASHNEXT_KV_PAGES_ALL=1`** enabled `--parallel 8 --context 262144 --vision` cleanly in a shared `256`-row paged KV pool (`1,831` pages = `13.44 GiB` on `MLX-4bit-MTP`; `1,919` pages = `14.08 GiB` on `FP4-Local`) leaving `~27–32 GiB` available RAM!
2. **TensorFold `v1.3.8` Tuned TP=1 Env Verification (`tf-mlx4-default-smoke.json` vs `tf-mlx4-tuned-smoke.json`):**
   - Applying `TF_FLASHNEXT_ATTN_LANES=1`, `TF_FLASHNEXT_GATHER_EARLY=1`, `TF_FLASHNEXT_WINDOW_CHECK=1`, `TF_FLASHNEXT_GRAPH_TAIL=1`, `TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1`, `TF_FLASHNEXT_DRAFTS_GREEDY=8`, `TF_FLASHNEXT_DRAFTS=6`, `TF_FLASHNEXT_CONFIDENCE=-0.4`, `TF_FLASHNEXT_GREEDY_WIDE=4`, and `TF_FLASHNEXT_CHUNK_SOLO=8192` improved **all 8 smoke cells** (`c=1` & `c=4`, code & chat, `T=0` & `T=0.7`) by **+0.6% to +3.2%** (`code_T0.0_c4: 123.69 -> 126.30 tok/s`, `chat_T0.7_c4: 108.45 -> 111.97 tok/s`), passed the `1176/1176` byte-equal window self-check (`48`-row copy windows), and raised solo prefill chunks from `3072` to `8192` rows.
3. **TensorFold `v1.3.8` `qwen4_exp` CUDA Capability Limits Found:**
   - `/v1/models` explicitly reports `"vision": true`, `"logprobs": false`, `"prompt_logprobs": false`, `"prompt_cache": false`. Both `/v1/completions` (`prompt_logprobs: 20`) and `/v1/chat/completions` (`logprobs: true`) return HTTP `400: "... not supported by this model or backend"`.
4. **Hibana `main` Tuning (`HIBANA_MAX_BATCH=8`, `HIBANA_VISION=1`, `HIBANA_SSD=1`):**
   - Hibana's `--fast` and `--exact` profiles default `HIBANA_MAX_BATCH=4` (`settings.py`), which queues `c=8` requests 4-at-a-time unless overridden with **`HIBANA_MAX_BATCH=8`** (`--max-batch 8`).
   - With `HIBANA_MAX_BATCH=8` on `flashnext --fast` (`mtp`), `speculative.depths_by_batch` resolved to `{"1": 8, "2": 7, "4": 6, "8": 8}` (`adaptive_step_cost=0.14`, `w2` draft head, `accept_default=3:2.0`, `accept_soft=0.5`, `moe_keep=4`, `moe_budget=12:64`, `kv_format=nvfp4`, `qsa_prefill_backend=auto`). With `dflash2`: `{"1": 9, "2": 7, "4": 7, "8": 9}`, `fp8` draft precision, `accept_default=2:1.0`, `accept_soft=0.5`.

---

## 4. Decode Throughput, TTFT & Inter-Token Latency (`c = 1, 4, 8`)

All HTTP benchmarks used `chat_template_kwargs.enable_thinking = false` and `max_tokens = 256` (`3` repeats on primary arms, `2` repeats on undrafted/ablation arms; `T=0.7` uses `top_p=0.95, top_k=20`). Note that speculative decoding emits multi-token verified bursts per round, so SSE-chunk `ITL` (`itl_p50` / `itl_p95` / `itl_p99`) reflects step interval rather than `1000 / tok/s`.

![Decode Throughput Across Concurrency & Sampling](charts/decode_throughput_concurrency.png)

### Code Workload — Decode Throughput (`agg_decode_tps` / `per-stream median`), TTFT & ITL (`ms`)

| Arm | `T=0 c=1` tok/s (TTFT / p50 / p95 / p99) | `T=0 c=4` agg (stream) | `T=0 c=8` agg (stream) | `T=0.7 c=1` tok/s | `T=0.7 c=4` agg (stream) | `T=0.7 c=8` agg (stream) |
|---|---|---|---|---|---|---|
| **Hibana Fast (`MTP`)** | **112.4** (`95.4` / `34.9` / `40.5` / `42.9`) | **263.9** (`77.4`) | **328.0** (`52.9`) | 94.0 | 211.9 (`71.4`) | **293.4** (`44.0`) |
| **Hibana Fast (`DFlash2`)** | 111.7 (`95.1` / `33.0` / `35.1` / `36.3`) | 247.6 (`68.4`) | 305.1 (`43.7`) | **94.1** | **213.1** (`62.8`) | 291.0 (`42.6`) |
| **Hibana Exact (`MTP`)** | 54.9 (`128.4` / `56.5` / `60.8` / `62.0`) | 130.8 (`35.5`) | 179.4 (`25.0`) | 51.8 | 109.4 (`33.4`) | 166.6 (`25.3`) |
| **Hibana Exact (`DFlash2`)** | 55.2 (`131.8` / `65.4` / `69.2` / `70.2`) | 113.6 (`33.3`) | 183.2 (`25.6`) | 46.9 | 112.3 (`30.7`) | 169.2 (`26.4`) |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | 69.6 (`125.4` / `40.8` / `61.3` / `76.1`) | 133.8 (`39.5`) | 141.3 (`26.6`) | 61.8 | 120.7 (`36.2`) | 140.4 (`24.6`) |
| **TensorFold `v1.3.8` (`FP4-Local`)** | 52.5 (`137.4` / `56.5` / `77.3` / `81.7`) | 122.9 (`36.3`) | 143.2 (`26.2`) | 51.5 | 115.4 (`34.5`) | 136.3 (`25.7`) |

### Chat Workload — Decode Throughput (`agg_decode_tps` / `per-stream median`), TTFT & ITL (`ms`)

| Arm | `T=0 c=1` tok/s (TTFT / p50 / p95 / p99) | `T=0 c=4` agg (stream) | `T=0 c=8` agg (stream) | `T=0.7 c=1` tok/s | `T=0.7 c=4` agg (stream) | `T=0.7 c=8` agg (stream) |
|---|---|---|---|---|---|---|
| **Hibana Fast (`MTP`)** | **122.1** (`102.4` / `35.0` / `40.7` / `42.7`) | **248.3** (`64.8`) | **309.0** (`42.2`) | 94.6 | **203.5** (`52.5`) | 250.5 (`34.1`) |
| **Hibana Fast (`DFlash2`)** | 108.2 (`106.5` / `33.1` / `34.6` / `36.8`) | 200.6 (`53.4`) | 259.5 (`34.9`) | **101.4** | 196.0 (`53.7`) | **252.1** (`33.9`) |
| **Hibana Exact (`MTP`)** | 49.5 (`136.4` / `56.8` / `60.6` / `62.5`) | 107.1 (`27.7`) | 154.1 (`20.7`) | 45.1 | 101.9 (`27.7`) | 148.5 (`19.5`) |
| **Hibana Exact (`DFlash2`)** | 47.3 (`144.2` / `67.2` / `71.3` / `73.5`) | 97.3 (`25.2`) | 135.5 (`18.5`) | 49.9 | 91.4 (`24.6`) | 133.6 (`18.2`) |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | 66.7 (`140.1` / `38.1` / `58.5` / `71.2`) | 114.5 (`31.3`) | 130.7 (`22.0`) | 62.4 | 114.6 (`30.9`) | 128.2 (`21.8`) |
| **TensorFold `v1.3.8` (`FP4-Local`)** | 51.9 (`148.2` / `55.9` / `72.9` / `84.8`) | 104.9 (`27.5`) | 122.1 (`20.4`) | 50.4 | 101.5 (`26.5`) | 114.7 (`20.1`) |

![TTFT & Inter-Token Latency Scaling](charts/latency_ttft_itl.png)

**Key Takeaways:**
- At **`c=1`**, `Hibana Fast (MTP)` hits **`122.1 tok/s` chat / `112.4 tok/s` code** — **`1.83×` (`chat`) / `1.62×` (`code`)** faster than `TensorFold MLX-4bit` (`66.7 / 69.6 tok/s`), and **`2.46×` / `2.05×`** faster than `Hibana Exact (MTP)` (`49.5 / 54.9 tok/s`).
- At **`c=4` & `c=8`**, `Hibana Fast` continues scaling strongly (**`328.0 tok/s` code, `309.0 tok/s` chat** at `c=8`), whereas `TensorFold` plateaus around **`131–143 tok/s`** at `c=8` because its routed MoE/verify path saturates earlier (`c=4->8` gains only ~`+6–16%` in TensorFold vs `+24–25%` in Hibana Fast and `+37–44%` in Hibana Exact).
- Even **`Hibana Exact (MTP)`** overtakes both TensorFold `MLX-4bit` and `FP4-Local` at `c=8` (**`179.4 tok/s` code / `154.1` chat** vs **`141.3 / 143.2`** code and **`130.7 / 122.1`** chat).
- Under **sampled generation (`T=0.7`)**, `Hibana Fast` maintains `250.5–293.4 tok/s` (`c=8`), with **`DFlash2` (`101.4` `c=1` chat, `252.1` `c=8` chat)** slightly edging out `MTP` (`94.6`, `250.5`) on sampled chat!

---

## 5. Cold Prefill Scaling (`2K -> 128K`)

Each length flushed the prefix cache (`POST /flush_cache` where supported) and salted each prompt uniquely. Note on `2K` JIT warmup: on Hibana's initial `hib-fast-mtp-rest.json`, Run 0 at `2048` hit first-use QSA/Triton compilation (`5,417 ms`) while Run 1 measured `605.8 ms` (`3,397 tok/s`); re-running with an untimed 2K warmup (`hib-fast-mtp-v2-rest.json`) measured clean warm-kernel steady state across all buckets (`3,157–3,745 tok/s`).

![Cold Prefill Scaling 2K to 128K](charts/cold_prefill_scaling.png)

| Arm | `2K` tok/s (TTFT) | `8K` tok/s (TTFT) | `32K` tok/s (TTFT) | `64K` tok/s (TTFT) | `128K` tok/s (TTFT) |
|---|---|---|---|---|---|
| **Hibana Fast (`MTP`, warm-JIT `v2`)** | **`3,157`** (`0.66 s`) | **`3,518`** (`2.38 s`) | **`3,722`** (`8.84 s`) | **`3,745`** (`17.52 s`) | **`3,620`** (`36.21 s`) |
| **Hibana Exact (`MTP`)** | `2,237` (`1.00 s`) | `3,409` (`2.41 s`) | `3,593` (`9.12 s`) | `3,478` (`18.85 s`) | `3,371` (`38.89 s`) |
| **TensorFold `v1.3.8` (`FP4-Local`)** | `2,077` (`0.99 s`) | `2,027` (`4.05 s`) | `2,119` (`15.48 s`) | `2,154` (`30.43 s`) | `2,077` (`63.10 s`) |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | `1,977` (`1.04 s`) | `1,977` (`4.15 s`) | `2,007` (`16.35 s`) | `2,091` (`31.35 s`) | `2,022` (`64.81 s`) |

Hibana sustains **`3.4K–3.75K tok/s`** from `8K` all the way through `128K` (cutting a `128K` cold prompt TTFT from **`63.1–64.8 s`** on TensorFold to **`36.2–38.9 s`**, a **`1.74×–1.79×`** prefill speedup).

---

## 6. Drafter Deep-Dive (`MTP` vs `DFlash2` vs Undrafted Baseline)

![Drafter Ablation](charts/drafter_ablation.png)

### Code Greedy Throughput & Exact Speedup Ratios

| Backend & Mode | Undrafted `c=1/4/8` | `MTP` `c=1/4/8` | `MTP` Speedup (`c=1/4/8`) | `DFlash2` `c=1/4/8` | `DFlash2` Speedup (`c=1/4/8`) |
|---|---|---|---|---|---|
| **Hibana Fast (`W3`+`NVFP4 KV`)** | `44.7 / 104.1 / 148.4` | **`112.4 / 263.9 / 328.0`** | **2.52× / 2.53× / 2.21×** | `111.7 / 247.6 / 305.1` | 2.50× / 2.38× / 2.06× |
| **Hibana Exact (`NVFP4`+`FP8`)** | `30.0 / 72.6 / 104.0` | `54.9 / 130.8 / 179.4` | 1.83× / 1.80× / 1.73× | `55.2 / 113.6 / 183.2` | 1.84× / 1.57× / 1.76× |
| **TensorFold `MLX-4bit-MTP`** | `32.0 / 76.0 / 78.3` | `69.6 / 133.8 / 141.3` | **2.17× / 1.76× / 1.81×** | *N/A (MTP built-in)* | *N/A* |
| **TensorFold `FP4-Local`** | `23.2 / 63.8 / 65.2` | `52.5 / 122.9 / 143.2` | **2.26× / 1.93× / 2.20×** | *N/A (MTP built-in)* | *N/A* |

### Hibana `perf` Batch-Aggregated `spec_stats` (`postperf - pre`)

| Arm | Rounds | Proposed | Accepted | Emitted | Accept Rate | Tokens / Round | Relaxed Accepts (% emitted) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`hib-fast-mtp`** | `2,623` | `63,558` | `30,217` | `39,450` | **`47.54%`** | **`15.04`** (batch agg) | `2,778` (`7.04%`) |
| **`hib-fast-dflash2`** | `2,952` | `93,143` | `28,767` | `39,622` | `30.88%` | `13.42` (batch agg) | `1,688` (`4.26%`) |
| **`hib-exact-mtp`** | `3,320` | `50,892` | `26,641` | `39,141` | **`52.35%`** | `11.79` (batch agg) | `0` (`0.00%`) |
| **`hib-exact-dflash2`** | `2,046` | `54,761` | `18,966` | `26,521` | `34.63%` | `12.96` (batch agg) | `0` (`0.00%`) |

*(Note: Hibana `spec_stats` reports totals summed across concurrent batch steps during `c=1,4,8`; single-stream paired `lossy_gate` L2 measured `3.127 -> 4.019 tok/round` for `exact -> fast` MTP, `round_ms × 0.6322`.)*

**Verdict on Drafters:**
- **For Hibana:** **`MTP` (`HIBANA_PROPOSER=mtp`, `--fast` `SPEC=8`, `STEP_COST=0.14`, `DEPTHS=2:7,4:6`, `w2` head)** is the highest-throughput overall drafter (winning greedy code/chat across `c=1,4,8`, using only native checkpoint weights + `15.04` agg tokens/round). **`DFlash2` (`incoai/Qwen3.8-Flash-Next-DFlash2`)** is an attractive secondary choice if prioritizing **sampled chat (`T=0.7`)**, **vision `c=1` decode (`182–211 tok/s`)**, or **preserving exact-grade reasoning (`44/60 = 73.3%`) inside `--fast` mode** due to its tighter default acceptance threshold (`2:1.0`).
- **For TensorFold:** **`MTP + copies`** (`TF_FLASHNEXT_DRAFTS_GREEDY=8`, `TF_FLASHNEXT_DRAFTS=6`, `TF_FLASHNEXT_CONFIDENCE=-0.4`, `TF_FLASHNEXT_GREEDY_WIDE=4`, `TF_FLASHNEXT_WINDOW_CHECK=1`, `TF_FLASHNEXT_GRAPH_TAIL=1`, `TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1`) is mandatory — turning off drafts (`--no-drafts`) drops throughput more than `2×` (`69.6 -> 32.0` on MLX-4bit; `52.5 -> 23.2` on FP4-Local).

---

## 7. Quality & Hibana `fast` vs `exact` Loss Analysis

![Quality Analysis: Lossy Gate, Perplexity, Tasks & Vision](charts/quality_ppl_kld_tasks.png)

### 7.1 TensorFold `v1.3.8` Logprobs / PPL Disclosure
TensorFold `v1.3.8` (`tensorfold-native 1.3.8`) explicitly reports `"logprobs": false, "prompt_logprobs": false` in `GET /v1/models` for `qwen4_exp` CUDA, and returns HTTP `400: "prompt_logprobs are not supported by this model or backend"` (and similarly `logprobs` on `/v1/chat/completions`). Therefore, **PPL & KLD scoring** (`hibana_score_corpus.py --chunk-size 1` and `tools/lossy_gate.py --through inprocess`) ran in-process on Hibana (`bf16` trunk reference, `exact` FP8 trunk, and `fast` W3+NVFP4-KV decode), while **cross-engine quality** across all 5 TensorFold and Hibana arms was evaluated via the **60-item deterministic task battery** (`max_tokens=1536`, greedy `T=0`, `seed=42`) and **15-check vision OCR suite**.

### 7.2 Hibana Official `lossy_gate.py` (`fast` vs `exact`, 28 Prompts / 13,222 Positions)

Run via `tools/lossy_gate.py --target flashnext --name fast-vs-exact --profile fast --baseline-profile exact --through inprocess` (Layer 1: 64-row decode-path forward against 32-row exact self-floor; Layer 2: single-stream greedy speculation):

| Domain | Positions | Fast vs Exact KL | Exact Floor KL | Excess KL `[95% CI]` | Fast Argmax | Floor Argmax | Layer-2 `tok/s` Gain / `tok/rnd` |
|---|---:|---:|---:|---|---:|---:|---|
| **`math`** | `2,048` | `0.0181` | `0.0046` | `+0.0135 [+0.0102, +0.0171]` | `97.22%` | `98.58%` | `math`: **+57.6%** speed |
| **`structured`** | `1,024` | `0.0233` | `0.0069` | `+0.0164 [+0.0113, +0.0219]` | `96.68%` | `97.66%` | `structured`: **+54.3%** |
| **`code`** | `3,072` | `0.0242` | `0.0064` | `+0.0178 [+0.0147, +0.0209]` | `96.52%` | `98.24%` | `code`: **+51.1%** |
| **`chat`** | `934` | `0.0483` | `0.0129` | `+0.0354 [+0.0268, +0.0451]` | `93.15%` | `95.93%` | `chat`: **+22.3%** |
| **`prose`** | `2,048` | `0.0801` | `0.0193` | `+0.0608 [+0.0540, +0.0683]` | `88.96%` | `94.53%` | `prose`: **+18.9%** |
| **`multilingual`** | `4,096` | `0.1331` | `0.0211` | `+0.1120 [+0.1018, +0.1222]` | `86.35%` | `93.82%` | `multilingual`: **+19.5%** |
| **ALL** | **13,222** | **0.0673** | **0.0132** | **`+0.0541 [+0.0472, +0.0609]`** | **92.08%** | **96.14%** | **`×2.111` (`3.127 -> 4.019` tok/rnd)** |

**Interpretation of Hibana `fast` Quality Loss:**
1. **`fast` (`W3` QAD trunk + 3-bit experts + `MoE keep=4, 12:64` + `NVFP4 KV` + relaxed acceptance `3:2.0` / `s=0.5`)** achieves **`2.111×` single-stream speed** (`[2.034×, 2.193×]`), emitting `7.0–7.3%` relaxed accepts in greedy decode.
2. **Quality loss is strongly bimodal by domain:** in low-entropy coding/math/JSON (`math`, `structured`, `code`), argmax agreement stays **`96.5%–97.2%`** (only `1.0–1.7 pp` below exact's `32`-vs-`64`-row floating-point floor `97.7–98.6%`, excess KL `+0.014–0.018 nats`). In higher-entropy free-text (`prose` `89.0%`, `multilingual` `86.4%`), excess KL reaches `+0.061–0.112 nats` (`~5.6–7.5 pp` argmax shift).

### 7.3 Decode-Step Forced Corpus PPL & Top-20 KLD vs `BF16` Trunk (`eval_corpus.json`, `chunk=1`)

Measured via `hibana_score_corpus.py --chunk-size 1` (`4,092` tokens across `code`, `docs`, `math`, `prose`; `spec=0` to isolate weight/KV/MoE numerics from relaxed drafting):

| Variant | Weights / KV Stack | Overall PPL | `code` PPL | `docs` PPL | `math` PPL | `prose` PPL | Top-1 / Top-5 Agree vs `BF16` | Fwd KLD vs `BF16` (nats) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`hib-exact-bf16`** | NVFP4 experts, **BF16 trunk**, FP8 KV | `1.3908` | `1.1682` | `1.3512` | `1.5272` | `1.5522` | `100.0% / 100.0%` | `0.000` |
| **`hib-exact-fp8`** | NVFP4 experts, **FP8 trunk**, FP8 KV | `1.4581` | `1.1725` | `1.3486` | `1.4790` | `1.9326` | `95.50% / 97.70%` | `0.169` |
| **`hib-fast-decode`** | **3-bit experts, W3-QAD trunk, `MoE keep=4`, NVFP4 KV** | `1.2990` | `1.1576` | `1.3276` | `1.3441` | `1.3784` | `96.41% / 98.36%` (`95.33%` vs `fp8`) | `0.218` (`0.320` vs `fp8`) |

*(Note: `eval_corpus.json` uses repeating synthetic technical/narrative passages, explaining the ~1.3–1.5 PPL floor; on `code` and `docs`, all three agree at **`98.1%–98.8%`** Top-1.)*

### 7.4 60-Item Deterministic Task Battery & Cross-Engine Agreement (`max_tokens=1536`, `T=0`)

| Arm | Overall Pass | `math` (25) | `code` (20) | `logic` (15) | Paired Pass/Fail Agree vs `hib-exact-mtp` | `Vision OCR` (15 checks) |
|---|---:|---:|---:|---:|---|---:|
| **TensorFold `v1.3.8` (`FP4-Local`)** | **`45 / 60` (`75.0%`)** | `25/25` (`100%`) | **`6/20` (`30%`)** | `14/15` (`93.3%`) | **`59 / 60` (`98.3%`)** (`both=44, +1/-0`) | `14/15` (`93.3%`) |
| **Hibana Exact (`MTP`)** | `44 / 60` (`73.3%`) | `25/25` (`100%`) | `5/20` (`25%`) | `14/15` (`93.3%`) | `60 / 60` (`baseline`) | `14/15` (`93.3%`) |
| **Hibana Fast (`DFlash2`)** | `44 / 60` (`73.3%`) | `25/25` (`100%`) | `5/20` (`25%`) | `14/15` (`93.3%`) | `56 / 60` (`both=42, +2/-2`) | `14/15` (`93.3%`) |
| **Hibana Fast (`MTP`)** | `42 / 60` (`70.0%`) | `25/25` (`100%`) | `3/20` (`15%`) | `14/15` (`93.3%`) | `52 / 60` (`both=39, +3/-5`) | `14/15` (`93.3%`) |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | **`39 / 60` (`65.0%`)** | `25/25` (`100%`) | **`0/20` (`0%`)** | `14/15` (`93.3%`) | `55 / 60` (`both=39, +0/-5`) | `14/15` (`93.3%`) |

*(Note on `Vision OCR 14/15`: all 5 arms scored identical `14/15` — matching all text/chart/stack-trace checks cleanly and only missing `"circle"` on `vis_512` because the generated PNG rendered `"STATUS: NOMINAL"` alongside the blue geometric circle rather than the literal string `"circle"`.)*

- **`FP4-Local` (`45/60`, `98.3%` agreement with `Hibana Exact`)** clearly dominates **`MLX-4bit-MTP` (`39/60`)** on multi-step state-tracking code problems (`6/20` vs `0/20`).
- **Hibana `fast (MTP)` (`42/60`, `-3.3 pp` vs `exact`)** loses two net items (`5` regressions, `3` wins) under `W3` + `MoE 4/12:64` + `3:2.0` relaxed accept, while **Hibana `fast (DFlash2)` (`44/60`)** matches `exact`'s overall score.

---

## 8. Vision Benchmark (`512²`, `1024²`, `1080p`, `4×1024²` at `c=1` & `c=4`)

![Multimodal Vision Benchmark](charts/vision_benchmark.png)

Both engines loaded the model's native BF16 vision tower (`TensorFold --vision` added `0.79 GiB` on `MLX-4bit-MTP`; Hibana `HIBANA_VISION=1` added `~0.92 GiB`). Image prompts produced identical vision token counts across both engines (`295`, `1070`, `2074`, `4139` prompt tokens).

| Arm | `512²` TTFT / Dec | `1024²` TTFT / Dec | `1080p` TTFT / Dec | `4×1024²` TTFT / Dec | `c=4 1080p` Wall / TTFT / Agg Dec |
|---|---|---|---|---|---|
| **Hibana Fast (`DFlash2`)** | `258 ms` / **`210.5 tok/s`** | `623 ms` / **`182.5 tok/s`** | **`953 ms`** / **`184.5 tok/s`** | `1,714 ms` / **`184.7 tok/s`** | `2.55 s` / **`1,035 ms`** / `142.4 tok/s` |
| **Hibana Fast (`MTP`)** | **`256 ms`** / `172.6 tok/s` | **`516 ms`** / `150.3 tok/s` | `1,151 ms` / `142.0 tok/s` | **`1,461 ms`** / `147.4 tok/s` | **`2.23 s`** / `1,633 ms` / **`170.1 tok/s`** |
| **Hibana Exact (`MTP`)** | `496 ms` / `68.4 tok/s` | `838 ms` / `54.9 tok/s` | `1,688 ms` / `48.9 tok/s` | `1,724 ms` / `72.8 tok/s` | `3.50 s` / `1,646 ms` / `119.9 tok/s` |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | `403 ms` / `119.2 tok/s` | `1,440 ms` / `88.7 tok/s` | `3,771 ms` / `87.2 tok/s` | `5,033 ms` / `107.3 tok/s` | `16.98 s` / `9,425 ms` / `22.7 tok/s` |
| **TensorFold `v1.3.8` (`FP4-Local`)** | `392 ms` / `89.8 tok/s` | `1,408 ms` / `84.8 tok/s` | `3,734 ms` / `70.4 tok/s` | `4,933 ms` / `91.0 tok/s` | `17.09 s` / `9,358 ms` / `23.1 tok/s` |

- At **`4×1024²` (`4,139` tokens)**, Hibana Fast (`MTP`) encodes & prefills in **`1.46 s`** (`3.4×` faster than TensorFold's `4.93–5.03 s`), and `DFlash2` decodes at **`184.7 tok/s`**.
- Under **`c=4` concurrent `1080p` requests**, Hibana executes vision requests cleanly in `2.23–3.50 s` (`120–170 tok/s` agg), whereas TensorFold serializes vision/prefill passes and drops to **`22.7–23.1 tok/s` agg (`17.0 s` wall, `7.6×` slower wall time)**.

---

## 9. Long-Context Agentic Simulation & Concurrent Max Context Sizing

![Agentic Simulation & Concurrent Context Capacity](charts/agentic_and_maxctx.png)

### 9.1 6-Turn Coding Agent Simulation (`~7.8K -> ~25.6K` Tokens/Stream at `c = 1, 4, 8`)

| Arm | `c=1` Wall (T1 / T2–6 TTFT / Hit%) | `c=4` Wall (T1 / T2–6 TTFT / Hit%) | `c=8` Wall (T1 / T2–6 TTFT / Hit%) | `c=8` T6 Median TTFT | Peak RAM (`c=8`) |
|---|---|---|---|---:|---:|
| **Hibana Fast (`MTP`)** | **`13.77 s`** (`2.06 s` / `1.01 s` / **`79.8%`**) | **`38.07 s`** (`5.44 s` / `2.91 s` / **`79.8%`**) | **`71.71 s`** (`13.50 s` / `5.41 s` / **`79.8%`**) | **`5.46 s`** | `114,543 MiB` |
| **Hibana Exact (`MTP`)** | `21.00 s` (`2.13 s` / `1.13 s` / `79.8%`) | `54.19 s` (`5.96 s` / `3.26 s` / `79.8%`) | `92.81 s` (`15.32 s` / `5.99 s` / `79.7%`) | `6.04 s` | `109,096 MiB` |
| **TensorFold `v1.3.8` (`MLX-4bit`)** | `52.11 s` (`3.62 s` / `8.67 s` / `0.0%`) | `205.19 s` (`9.63 s` / `26.49 s` / `0.0%`) | `409.96 s` (`21.73 s` / `55.56 s` / `0.0%`) | **`80.42 s`** | `99,970 MiB` |
| **TensorFold `v1.3.8` (`FP4-Local`)** | `55.22 s` (`3.39 s` / `8.33 s` / `0.0%`) | `211.70 s` (`9.24 s` / `22.58 s` / `0.0%`) | `415.00 s` (`19.56 s` / `54.12 s` / `0.0%`) | **`81.30 s`** | `101,280 MiB` |

Because Hibana caches the `64`-token prefix snapshots in GPU RAM + `200 GiB` NVMe SSD (`86.5%` cache hit by Turn 6), Turn-6 TTFT at `c=8` stays flat at **`5.46–6.04 s`**, while TensorFold `v1.3.8` (`prompt_cache: false` on `qwen4_exp`) re-prefills all `25.6K × 8 = 205K` tokens every turn, climbing to **`80.4–81.3 s` TTFT on Turn 6** and taking **`5.7×` longer wall time (`410–415 s` vs `71.7 s`)**.

### 9.2 Empirical & Analytical Max Concurrent Context Tokens (`c = 1, 4, 8`)

All four primary configs cleared every empirical target up to **`260K` (`c=1`)**, **`524K` aggregate (`4 × 131K`)**, and **`524K` aggregate (`8 × 65K`)** in `bench_maxctx.py`. Below is the complete memory-ledger and capacity model from server startup receipts:

| Configuration | Resident Weights + Proposer + Graphs | In-RAM KV Pool | State Slots | Empirical Tested `c=1` / `c=4` / `c=8` | Max Total Concurrent Tokens (In-RAM Pool / Estimated Max at `c=8`) |
|---|---|---|---|---|---|
| **Hibana Fast (`MTP`)** | `53.88` + `6.43` + `2.82 GiB` | **`20.62 GiB` (`1,695,983` NVFP4 pages)** | `108` (`11.63 GiB`) | `260K` / `4×131K (524K)` / `8×65K (524K)` | **`~1.70M` tok RAM** (`~212K/stream` @ `c=8`, plus `200 GiB` SSD spillover) |
| **Hibana Fast (`DFlash2`)** | `53.88` + `1.47` + `0.93 GiB` | **`23.38 GiB` (`1,922,800` NVFP4 pages)** | `118` (`12.71 GiB`) | *(same architecture, +13% pool)* | **`~1.92M` tok RAM** (`~240K/stream` @ `c=8` + `200 GiB` SSD) |
| **Hibana Exact (`MTP`)** | `69.75` + `4.05` + `0.78 GiB` | `8.57 GiB` (`499,052` FP8 pages) | `79` (`8.51 GiB`) | `260K` / `4×131K (524K)` / `8×65K (524K)` | **`~499K` tok RAM** (`~62K/stream` @ `c=8` in RAM; `524K+` served via `200 GiB` SSD spillover) |
| **TensorFold `FP4-Local` (Paged)** | `77.45 GiB` (`8.04 GiB` slot0 window included) | `14.08 GiB` (`1,919` × `256`-row BF16 pages) + `262K` slot0 | `8` streams (`24 MiB` fixed + `513 MiB` run) | `260K` / `4×131K (524K)` / `8×65K (524K)` | **`~753K` tok total (`262K + 491K`)** (`~94K/stream` equal split @ `c=8`; **no SSD spillover**) |
| **TensorFold `MLX-4bit` (Paged)** | `80.82 GiB` (`8.04 GiB` slot0 window included) | `13.44 GiB` (`1,831` × `256`-row BF16 pages) + `262K` slot0 | `8` streams (`24 MiB` fixed + `513 MiB` run) | `260K` / `4×131K (524K)` / `8×65K (524K)` | **`~731K` tok total (`262K + 469K`)** (`~91K/stream` equal split @ `c=8`; **no SSD spillover**) |
| **TensorFold `MLX-4bit` (Default Unpaged)** | `78.19–80.82 GiB` | Fixed per-stream window (`~7.92 GiB` per `262K` stream) | Max **3 streams** @ `262K` | Fails `--parallel 8 @ 262K` (`needs 63.34 GiB`, `24.38 GiB` free) | **`~786K` (`3×262K`)** or `~8×96K` if lowering `--context` manually |

**Vision Token Impact on Concurrent Context:** A `1024×1024` image consumes **`1,070` tokens** (`~14–32 MiB` KV depending on engine KV format) and a `1920×1080` image consumes **`2,074` tokens** (`~26–62 MiB` KV), plus `~0.8–0.9 GiB` static weights for the vision encoder — easily allowing dozens of concurrent high-res images within the `~500K–1.7M` KV token budgets above.

---

## 10. Reproducibility & Artifacts

- **Workspace:** this directory (`qwen38-flash-next-spark/` in the benchmarks repo)
  - Scripts: [`make_datasets.py`](scripts/make_datasets.py), [`bench_http.py`](scripts/bench_http.py), [`bench_maxctx.py`](scripts/bench_maxctx.py), [`bench_ppl_kld.py`](scripts/bench_ppl_kld.py), [`hibana_score_corpus.py`](scripts/hibana_score_corpus.py), [`make_charts.py`](scripts/make_charts.py)
  - Consolidated JSON & Official Scorecard: [`summary_tables.json`](results/summary_tables.json), [`lossy_gate SUMMARY.md`](results/spark2-lossy-gate/2026-12-04-lossy-gate-fast-vs-exact/SUMMARY.md), [`ppl_kld_vs_bf16.json`](results/ppl_kld_vs_bf16.json), [`hardware_sparks.json`](results/hardware_sparks.json)
  - Charts: [`charts/`](charts) (`decode_throughput_concurrency.png`, `latency_ttft_itl.png`, `cold_prefill_scaling.png`, `drafter_ablation.png`, `quality_ppl_kld_tasks.png`, `vision_benchmark.png`, `agentic_and_maxctx.png`)
- **Production Restoration Verified:** All benchmark server processes stopped on both Sparks; `sudo systemctl start <service>` executed on `spark-1`; `docker ps` confirmed the service running on both `spark-1` and `spark-2`, and `curl -i http://<spark-1>:8889/health` returned `HTTP/1.1 200 OK`.
