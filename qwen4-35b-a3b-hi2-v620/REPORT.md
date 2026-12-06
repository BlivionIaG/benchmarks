# Qwen4-35B-A3B HI2 on Radeon Pro V620: 1, 2 and 4 GPUs with vllm-rdna

> **Model** `Qwen4-35B-A3B` HI2 v5.0 4 bpw · **Hardware** 1, 2 and 4× Radeon Pro V620 (gfx1030, 32 GB) · **Engine** vllm-rdna `rdna_extras` `6f64da6d99` · **Harness** BetterBench 0.6.1 · **Measured** 2026-12-06

## TL;DR

[![TP=4 leads every metric: 155.5 tok/s single-stream and 459.0 tok/s at 8 streams; TP=1 saturates near 165 tok/s](charts/headline.png)](charts/headline.png)

- **Need the fastest single stream?** TP=4: 155.5 tok/s combined decode, 1.54× TP=1 (100.9) and 1.19× TP=2 (131.1). It costs four cards.
- **Need throughput at 8 streams?** TP=4: 459.0 tok/s aggregate at c=8, 2.78× TP=1 (164.9). TP=2 gets 326.7 tok/s, 1.98× TP=1.
- **Need one card?** `qwen4-35b-hi2-tp1` gives 100.9 tok/s single-stream, but c=8 queues: TTFT p50 4,521 ms. `MAXBAT=2048` cuts that to 1,628 ms and lifts c=8 to 178.8 tok/s.
- **Need long prompts?** TP=4 prefills a 47K-token prompt in 11.0 s (4,300 tok/s) against 18.3 s (2,575 tok/s) on TP=1.

| Dimension | Best | Measured | Runner-up |
|---|---|---|---|
| Decode, 1 stream, combined | TP=4 | 155.5 tok/s | TP=2: 131.1 |
| Decode, 8 streams aggregate | TP=4 | 459.0 tok/s | TP=2: 326.7 |
| TTFT p50 at c=8 | TP=4 | 176 ms | TP=2: 218 |
| Cold prefill, 1.5K tokens | TP=4 | 4,445 tok/s | TP=2: 3,800 |
| Cold prefill, 47K tokens | TP=4 | 4,300 tok/s (11.0 s TTFT) | TP=2: 3,804 (12.4 s) |
| KV cache capacity | TP=4 | 1,134,174 tokens | TP=2: 833,243 |
| Decode per card, 8 streams | TP=1 | 164.9 tok/s per card | TP=2: 163.4 |

---

## Contents

1. [Bottom line](#1-bottom-line)
2. [Environment and pinned artifacts](#2-environment-and-pinned-artifacts)
3. [Single-stream decode](#3-single-stream-decode)
4. [Concurrency scaling](#4-concurrency-scaling)
5. [Cold prefill](#5-cold-prefill)
6. [Repeatability and host contention](#6-repeatability-and-host-contention)
7. [Launch80 pages and verification](#7-launch80-pages-and-verification)
8. [Reproducibility](#8-reproducibility)

---

## 1. Bottom line

- **Scaling is sublinear in cards.** Single-stream decode gains 1.30× going from 1 to 2 cards and 1.19× from 2 to 4. At c=8 the gains are 1.98× and 1.40×.
- **Per card, TP=2 matches TP=1 at c=8** (163.4 against 164.9 tok/s per card), while TP=4 drops to 114.8. [INFERENCE] Two independent TP=1 replicas would therefore match TP=2 on aggregate throughput, at the price of 4.5 s queueing per replica at c=8. Not measured here.
- **Prefill scales the same way:** 2,767, 3,800 and 4,445 tok/s at 1.5K prompt tokens for TP=1, 2 and 4.
- **TP=4 is not a shipped recipe.** Only `qwen4-35b-hi2-tp1` and `qwen4-35b-hi2-tp2` exist. The TP=4 arm launches `qwen4-35b-hi2-tp2` with `TP=4` (EP=4) and completed a full run with zero failed requests; it is an override, not a qualified recipe.
- **All three arms pass every `L80 verify check` gate** that decides eligibility (`run_class`, `phases`, `cold_cache`, `requests`, `version`, `notes`). The only warnings are `truncation` and `sample_gate` (section 7).

## 2. Environment and pinned artifacts

Qwen4-35B-A3B (40 layers, 256 routed experts, top-8) quantized with HI2 v5.0 to about 4 bpw, served with MTP=2 speculative decoding and the vision stack on (native gfx1030 HIP ViT, `VLLM_RDNA_VIT_HIP=1`). The prefix cache is on, as in the recipes. Every arm used the recipe defaults with one addition: `--enable-prompt-tokens-details`, so each response reports `cached_tokens` and BetterBench can prove the run was cold.

| Arm | Cards | Launch | Weights per GPU | KV cache per GPU | KV tokens | Max concurrency at 64K |
|---|---|---|---|---|---|---|
| TP=1 | 1 | `RECIPE=qwen4-35b-hi2-tp1` | 21.23 GiB | 5.24 GiB | 124,384 | 1.90× |
| TP=2 | 2 | `RECIPE=qwen4-35b-hi2-tp2` | 11.30 GiB | 14.76 GiB | 833,243 | 12.71× |
| TP=4 | 4 | `RECIPE=qwen4-35b-hi2-tp2 TP=4` | 6.34 GiB | 19.89 GiB | 1,134,174 | 17.31× |

Memory figures are the server's own `Model loading took` and `GPU KV cache size` log lines, tabulated in [`results/summary_tables.json`](results/summary_tables.json). The PLE n-gram table stays pinned in host RAM: 19.07 GiB for TP=1, 9.54 GiB per rank for TP=2 and 4.77 GiB per rank for TP=4.

- **No docker.** `serve_rdna.sh` ran from a native checkout. When the runs started, the published `ghcr.io/opengfx1030/vllm-rdna:nightly` image still carried commit `ef865a0f71` (no vision commit), and the image for `6f64da6d99` had not been published.
- **Tree check.** The checkout has no git metadata. `rsync -rc` of `tools/rdna`, `vllm`, `csrc` and `tuned-moe` against `origin/rdna_extras` at `6f64da6d99` found zero differing files. The runtime prints version `0.20.1.dev99` from the venv's stale editable metadata; ignore it.
- **Cards.** Each arm used a nested set on one PCIe domain (card 4; cards 4,5; cards 4 to 7). Other jobs ran on cards 0 to 3; [`scripts/run_arm.sh`](scripts/run_arm.sh) refuses to start if a target card holds more than 1 GiB or reports load, and [`results/pass2/gpu_samples_tp4.csv`](results/pass2/gpu_samples_tp4.csv) (one file per arm) records all eight cards every 10 s.
- **BetterBench 0.6.1** (pinned `f72bb9011a83` by L80 1.4.1), corpus v1.0: 8 categories, 3 warmup plus 20 measured passes each, sampling at the BetterBench default (T=0.7, top-p 0.95, top-k 20), unique nonce per prompt, concurrency levels 1, 2, 4, 8 with 48 requests each, prefill depths targeted at 2K to 64K with 8 runs each.
- **Prefill depths are actual tokens.** BetterBench sizes prompts at about 4 characters per token; this tokenizer counts fewer, so the 64K target is 47,122 prompt tokens. Every prefill figure below is labelled with `usage.prompt_tokens`.
- **Truncation.** 122, 126 and 125 of 160 single-stream runs (TP=1, 2, 4) stopped at `max_tokens`. Qwen4 thinks before answering, so most categories measure the thinking phase.
- **Update p99, not ITL.** MTP=2 delivers 1.9 to 2.5 tokens per stream update, so BetterBench reports update gaps instead of per-token latency and the two are not comparable across engines.

<details><summary>Pinned versions and full launch lines</summary>

- **Source:** `opengfx1030/vllm-rdna` branch `rdna_extras`, commit `6f64da6d9979c1840f4d45e78a1f5ff831642b5c` (feat(rdna2): native HIP Qwen4 vision support and TP=1/TP=2 HI2 v5.0 vision recipes, #266).
- **Stack:** ROCm 7.14 SDK, torch `2.12.0+rocm7.14.0`, Python 3.12 venv for the server; Fedora 43, Linux 7.1.7.
- **Checkpoint:** local `Qwen4-35B-A3B-hi2-4bpw` (40 GB, 11 safetensors shards, `tokenizer-compat/` for the HF-compatible tokenizer).
- **Command per arm** (resolved plans in [`results/pass2/serve_plan_tp1.txt`](results/pass2/serve_plan_tp1.txt), `serve_plan_tp2.txt`, `serve_plan_tp4.txt`):

```bash
bash tools/rdna/serve_rdna.sh RECIPE=qwen4-35b-hi2-tp1 MODEL=$MODEL VENV=$VENV \
  HIP_VISIBLE_DEVICES=4 HOST=127.0.0.1 PORT=18120 \
  EXTRA_ARGS="--tokenizer $MODEL/tokenizer-compat --enable-prompt-tokens-details"
# tp2: RECIPE=qwen4-35b-hi2-tp2 HIP_VISIBLE_DEVICES=4,5
# tp4: RECIPE=qwen4-35b-hi2-tp2 TP=4 HIP_VISIBLE_DEVICES=4,5,6,7
```

- **Smoke test per arm:** [`results/pass2/smoke_tp1.json`](results/pass2/smoke_tp1.json) and siblings. Every arm answered a text question ("Paris") and a vision question on a synthetic 448×448 red image (230 prompt tokens) with "red", in 0.57 to 0.85 s.
- **Recipe headers** quote 116.39 tok/s (TP=1) and 154.35 tok/s (TP=2) for a fixed 1k/512 prompt. BetterBench uses sampled, mixed categories, so those figures are a different workload and are not directly comparable.

</details>

## 3. Single-stream decode

Median decode throughput per category, one request at a time, tok/s (higher is better). Combined is the BetterBench weighted score (code 0.3, reasoning 0.2, prose 0.15, json 0.15, file_edit 0.1, summarization 0.1; math and chat are reported but unweighted). Source: [`results/pass2/betterbench_tp1.json`](results/pass2/betterbench_tp1.json) and siblings, via [`results/summary_tables.json`](results/summary_tables.json).

| Category | TP=1 | TP=2 | TP=4 |
|---|---|---|---|
| code | 103.4 | 137.3 | 161.4 |
| reasoning | 94.7 | 116.9 | 144.8 |
| prose | 87.3 | 114.6 | 133.0 |
| json | 110.6 | 147.1 | 173.4 |
| file_edit | 106.8 | 138.1 | 164.8 |
| summarization | 106.1 | 134.7 | 157.1 |
| math | 108.8 | 143.1 | 167.8 |
| chat | 92.1 | 122.0 | 145.6 |
| **combined** | **100.9** | **131.1** | **155.5** |
| update p99 (ms, lower is better) | 23.3 | 17.5 | 15.0 |
| TTFT p50 (ms, lower is better) | 137 | 136 | 133 |

- TTFT p50 is flat across arms (133 to 137 ms): short prompts are dominated by fixed per-request overhead, not prefill.
- Every category keeps the same ordering TP=4 > TP=2 > TP=1. Prose is the slowest category on every arm (87.3 to 133.0 tok/s) and json the fastest.
- Speed-ups over TP=1 on the combined score: 1.30× (TP=2) and 1.54× (TP=4).

## 4. Concurrency scaling

[![Per-request decode and TTFT against concurrency for TP=1, TP=2 and TP=4](charts/concurrency_latency.png)](charts/concurrency_latency.png)

48 requests per level, no failures. Aggregate is output tokens per wall second across all streams (higher is better); TTFT in ms (lower is better). Source: `concurrency` blocks of the same result files.

| c | TP=1 aggregate | TP=2 aggregate | TP=4 aggregate | TP=1 TTFT p50 / p99 | TP=2 TTFT p50 / p99 | TP=4 TTFT p50 / p99 |
|---|---|---|---|---|---|---|
| 1 | 97.3 | 125.4 | 145.2 | 136 / 164 | 138 / 166 | 135 / 158 |
| 2 | 141.7 | 195.2 | 236.8 | 174 / 246 | 151 / 223 | 146 / 167 |
| 4 | 162.1 | 250.7 | 312.4 | 244 / 301 | 170 / 281 | 158 / 285 |
| 8 | 164.9 | 326.7 | 459.0 | 4,521 / 10,438 | 218 / 377 | 176 / 359 |

- **TP=1 saturates at c=4.** Aggregate decode is 162.1 tok/s at c=4 and 164.9 at c=8, while TTFT p50 jumps from 244 ms to 4,521 ms: eight simultaneous 1.5K-token prompts queue behind a 2,767 tok/s prefill.
- **`MAXBAT=2048` helps the one-card arm at c=8.** A concurrency-only rerun with that override (the launcher's own tip, [`results/pass2/betterbench_tp1m.json`](results/pass2/betterbench_tp1m.json)) gives 178.8 tok/s (+8.4%), TTFT p50 1,628 ms and p99 7,387 ms. It is not a full run, so it has no Launch80 page and the headline keeps the default recipe.
- **Per-request decode at c=8:** 30.5, 47.9 and 68.2 tok/s for TP=1, 2, 4.

## 5. Cold prefill

[![Cold prefill throughput and TTFT against actual prompt tokens for TP=1, TP=2 and TP=4](charts/prefill_and_ttft.png)](charts/prefill_and_ttft.png)

Unique prompts, cold prefix cache (`cached_tokens` was 0 on every request), tiny decode, 8 runs per depth. Throughput is prompt tokens divided by TTFT, tok/s (higher is better).

| Prompt tokens (actual, rounded) | TP=1 tok/s | TP=1 TTFT | TP=2 tok/s | TP=2 TTFT | TP=4 tok/s | TP=4 TTFT |
|---|---|---|---|---|---|---|
| 1.5K (target 2K) | 2,767 | 547 ms | 3,800 | 402 ms | 4,445 | 343 ms |
| 5.9K (target 8K) | 2,727 | 2.18 s | 4,001 | 1.48 s | 4,595 | 1.29 s |
| 11.8K (target 16K) | 2,704 | 4.37 s | 3,982 | 2.96 s | 4,568 | 2.58 s |
| 23.6K (target 32K) | 2,640 | 8.94 s | 3,927 | 6.02 s | 4,463 | 5.27 s |
| 47.1K (target 64K) | 2,575 | 18.29 s | 3,804 | 12.37 s | 4,300 | 10.97 s |

Prefill is nearly flat in depth (TP=1 loses 7% from 1.5K to 47K tokens, TP=4 loses 3%) and scales 1.37× and 1.61× from TP=1 to TP=2 and TP=4 at 1.5K tokens. Actual medians differ by a few tokens per arm; the exact values are in the summary file.

## 6. Repeatability and host contention

The host is shared. The first pass (`pass1`) ran while an unrelated job used cards 0 to 3 and CPU-heavy jobs of unidentified origin pushed 1-minute load to about 100 during the TP=1 tail and most of TP=2. The second pass (`pass2`) repeated all three arms with the host quiet: [`scripts/run_arm.sh`](scripts/run_arm.sh) waited for load1 under 25 and then logged it. All headline figures above are `pass2`.

| Arm | Host load1 median pass1 / pass2 | Combined decode pass1 / pass2 | c=8 aggregate pass1 / pass2 | 47K prefill pass1 / pass2 |
|---|---|---|---|---|
| TP=1 | 26.1 / 5.1 | 101.5 / 100.9 (−0.6%) | 166.6 / 164.9 (−1.0%) | 2,567 / 2,575 (+0.3%) |
| TP=2 | 101.5 / 6.3 | 131.5 / 131.1 (−0.3%) | 329.4 / 326.7 (−0.8%) | 3,726 / 3,804 (+2.1%) |
| TP=4 | 13.0 / 10.4 | 152.3 / 155.5 (+2.1%) | 445.3 / 459.0 (+3.1%) | 4,296 / 4,300 (+0.1%) |

- Two passes agree within 3.1% on every figure, including TP=2 measured at a load of 100 on a 96-thread host. Take run-to-run noise as about 3%.
- During `pass1` TP=1, a foreign job touched card 6 and cards 5 to 7 saw brief load in `pass2` TP=1 (4 of 522 samples over 5% use). TP=1 agrees within 1.0% across the two passes.
- `pass1` raw files are kept in [`results/pass1/`](results/pass1/); its Launch80 pages are unlisted (section 7).

## 7. Launch80 pages and verification

Each `pass2` arm is a separate BetterBench page. Status read from `L80 verify status` on 2026-12-06: **pending** (verification requested, not yet decided).

| Arm | Page | `L80 verify check` |
|---|---|---|
| TP=1 | [launch80.com/a/ba53a4ce-7373-4e3e-8d59-c7edc708d884](https://launch80.com/a/ba53a4ce-7373-4e3e-8d59-c7edc708d884) | ready to request verification |
| TP=2 | [launch80.com/a/94a6cb00-bc6e-4282-affd-72e1ae434404](https://launch80.com/a/94a6cb00-bc6e-4282-affd-72e1ae434404) | ready to request verification |
| TP=4 | [launch80.com/a/bc6ebf53-a90d-46f3-b059-8a6f35dd5a3d](https://launch80.com/a/bc6ebf53-a90d-46f3-b059-8a6f35dd5a3d) | ready to request verification |

- **Passed (`ok`):** `run_class` (full run: 20 passes after 3 warmup), `phases`, `cold_cache` (every request reported `cached_tokens`, none served from cache), `requests`, `version` (BetterBench 0.6.1) and `notes` (engine and hardware recorded).
- **Warned:** `truncation` (122, 126 and 125 of 160 runs hit `max_tokens`) and `sample_gate` (17 percentiles rest on fewer samples than the n·tail ≥ 5 rule; the pages mark them with †).
- A verifier stamps these pages; this report does not claim a "Verified" badge until that happens. Pages are immutable, so the verdict is read from the page itself.
- The `pass1` pages (`e5bf0b74-…`, `d1e4d312-…`, `88602870-…`) carry the same figures within the noise above, were taken on the busier host, and were unlisted after `pass2` replaced them. Their verification requests were already open and are not withdrawn.

## 8. Reproducibility

- **Run an arm:** [`scripts/run_arm.sh`](scripts/run_arm.sh) (`tp1`, `tp2`, `tp4`, or `tp1m` for the `MAXBAT=2048` concurrency sweep) starts `serve_rdna.sh`, runs [`scripts/smoke.py`](scripts/smoke.py), then `L80 betterbench --dry-run`; [`scripts/run_all.sh`](scripts/run_all.sh) chains arms; [`scripts/gpu_sampler.py`](scripts/gpu_sampler.py) logs card load.
- **Publish:** `L80 betterbench --results betterbench_tp1.json --title … --summary …`, then `L80 verify request <page url>`. L80 strips `env.host` and `env.endpoint` before upload.
- **Sanitize raw files** with [`scripts/sanitize_results.py`](scripts/sanitize_results.py) (drops host, endpoint and device GUID; rewrites home paths and addresses; measurements untouched).
- **Charts and tables:** `uv run --with matplotlib --with numpy python scripts/make_charts.py` reads only `results/pass1` and `results/pass2` and writes [`results/summary_tables.json`](results/summary_tables.json) and [`charts/`](charts/headline.png); unchanged inputs reproduce the JSON byte for byte.
- **Raw results:** [`results/pass2/`](results/pass2/betterbench_tp4.json) (headline) and [`results/pass1/`](results/pass1/betterbench_tp4.json) (first pass), each with serve logs, resolved launch plans, smoke tests and GPU samples.
- **Licensing:** scripts MIT, reports, charts and results CC BY 4.0, per the [repository index](../README.md).
