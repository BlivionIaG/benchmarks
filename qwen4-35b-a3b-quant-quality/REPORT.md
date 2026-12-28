# Qwen4-35B-A3B quantization quality: HI2 v7 KFC vs HI2 v6, FITQ 2.0, and GGUF

> **Model** `Qwen/Qwen4-35B-A3B` · **Formats** `HI2 v7.0`, `HI2 v6.0`, `FITQ 2.0`, `UD-IQ4_NL`, `UD-Q4_K_XL` · **Runtimes** `hix2`, `llama.cpp`, PyTorch · **Measured** 2026-12-28

## TL;DR

[![Non-PLE weight size vs logit divergence and retention across Qwen4-35B-A3B quantizations](charts/headline.png)](charts/headline.png)

- **Compact 3.75bpw checkpoint:** `HI2 v7.0 3.75 KFC` uses 16.72 GiB non-PLE (36.57 GiB text) with 0.046788 PT `W+A8` and 0.049260 `hix2` KLD.
- **Smallest non-PLE footprint:** `FITQ 2.0 3.75` uses 16.47 GiB non-PLE; its 54.62 GiB total comes from keeping PLE in BF16 (38.15 GiB).
- **Lowest live logit loss:** `UD-IQ4_NL` scores 0.032699 Mean KLD on `llama.cpp` at 20.06 GiB non-PLE (40.37 GiB text) and 159/160 greedy accuracy.
- **Exact runtime offsets measured:** `hix2` adds 0.002472 Mean KLD on `HI2 v7.0 3.75` Metal 4 and 0.007231 on `HI2 v6.0` TP=2.

| Dimension | Best | Measured | Runner-up |
| --- | --- | --- | --- |
| Non-PLE weights (excl. PLE n-gram) | `FITQ 2.0 3.75` | **16.47 GiB** | `HI2 v7.0 3.50 KFC` (16.70 GiB, 14.98 pack) |
| Total text size on disk (incl. PLE) | `HI2 v7.0 3.50 KFC` | **36.55 GiB** (34.83 pack) | `HI2 v7.0 3.75 KFC` (36.57 GiB) |
| Mean KLD vs BF16 (PyTorch `W+A8`) | `HI2 v6.0 4bpw` (ref) | **0.035941** nats/tok | `HI2 v7.0 3.75 KFC` (0.046788) |
| Top-5 agreement (live dump) | `UD-IQ4_NL` (`llama.cpp`) | **99.813%** | `HI2 v6.0` (`hix2`, 99.723%) |
| Expected acceptance (live dump) | `UD-IQ4_NL` (`llama.cpp`) | **94.403%** | `HI2 v6.0` (`hix2`, 93.736%) |
| Pooled PPL ratio vs BF16 | `HI2 v7.0 3.50 KFC` | **0.99973** (3.8666) | `UD-IQ4_NL` (0.99877, 3.8629) |
| Greedy 160-item task accuracy | `HI2 v6.0` / `FITQ 2.0 3.75` | **160/160 (100%)** | `UD-IQ4_NL` (159/160, 99.38%) |
| Long-context recall (64K/128K) | `HI2 v6.0` / `FITQ 2.0` / `UD-IQ4_NL` | **10/10 (100%)** | `HI2 v7.0 3.75 KFC` (9/10, 90.0%) |

---

## Contents

1. [How we measure quantization quality](#1-how-we-measure-quantization-quality)
2. [Environment and evaluated checkpoints](#2-environment-and-evaluated-checkpoints)
3. [Full vocab logit divergence](#3-full-vocab-logit-divergence)
4. [Per domain breakdown](#4-per-domain-breakdown)
5. [Paired greedy task quality and footprint](#5-paired-greedy-task-quality-and-footprint)
6. [HI2 v7 codec allocation and layerwise QAD](#6-hi2-v7-codec-allocation-and-layerwise-qad)
7. [Methodology caveats and open issues](#7-methodology-caveats-and-open-issues)
8. [Reproducibility](#8-reproducibility)

---

## 1. How we measure quantization quality

Perplexity alone is an unreliable quantization gate. On this benchmark, `FITQ 2.0 3.75` achieves the lowest raw perplexity (3.7747 vs BF16 teacher 3.8676), yet it has higher KL divergence (0.045207) and more Top-1 flips (2,751) than `HI2 v6.0` in the same `hix2` engine (0.043172 KLD, 2,574 flips). Higher output entropy (0.9752 vs BF16 0.9277 nats) lowers teacher-forced negative log-likelihood while drifting further from the teacher distribution.

To catch both distributional drift and real task regressions, this suite pairs two orthogonal pillars with a runtime parity control.

### Pillar 1: full-vocab teacher logit divergence

Every candidate runs teacher-forced forward passes over the exact same frozen 18 windows of 2,048 tokens (`datasets/eval_windows_18x2048.json`, 36,846 predicted token positions, 6 domains, 3 windows per domain). Each engine dumps raw FP16 `log_softmax` distributions of shape `[18, 2047, 248320]` (17.04 GiB per dump), scored against true Hugging Face BF16 teacher logits by `scripts/compare_logps_f16.py`.

| Metric | Direction | What it measures | Why we include it |
| --- | --- | --- | --- |
| PPL | Closer to BF16 | Exponential of mean token NLL | Sanity-checks tokenization, teacher loading, and calibration |
| PPL ratio | Closer to 1.0 | Candidate PPL divided by BF16 PPL | Normalizes across domain difficulty |
| Mean KLD (nats/tok) | Lower is better | Forward `KL(P_bf16 \|\| P_cand)` over all 248,320 logits | Primary sensitivity metric for tail probability drift |
| Med KLD (nats/tok) | Lower is better | Median per-token forward KL | Separates uniform noise from rare spike tokens |
| JSD (nats/tok) | Lower is better | Symmetric Jensen-Shannon divergence | Bounded metric less skewed by near-zero tail ratios |
| Top-1 disagreement (%) | Lower is better | Share of positions where argmax token differs from BF16 | Direct proxy for greedy decoding divergence |
| Top-5 agreement (%) | Higher is better | Share where BF16 argmax lands in candidate top 5 | Flags severe rank collapse that hurts sampling |
| Expected acceptance (%) | Higher is better | Mean `sum(min(p_bf16, p_cand))` per position | Exact expected acceptance rate under speculative decoding |

<details markdown="1"><summary>Exact formulas, logit dumpers, and teacher sanity check</summary>

At each position `t` with full vocabulary `V = 248,320`, `p` is the BF16 teacher probability vector and `q` is the candidate probability vector (computed from FP32 `exp(log_p)`):

- `KL(p || q) = sum_i p_i * (log p_i - log q_i)` (reported in nats/tok; both mean and median across tokens).
- `JSD(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)` where `m = 0.5 * (p + q)`.
- `Expected acceptance = sum_i min(p_i, q_i)` (total variation complement `1 - TV(p, q)`).
- `Top-5 agreement = 1[argmax(p) in top5(q)]` averaged over all 36,846 predicted positions.

Dumpers used in this study:

- **BF16 teacher:** `scripts/eval_bf16_hf.py` running `Qwen4MoeForConditionalGeneration` in `torch.bfloat16` (`transformers 5.27.1`) on Apple M5 Ultra CPU (`PPL = 3.8676`).
- **GGUF (`UD-IQ4_NL`):** `scripts/dump_gguf_logits.cpp` linked directly against `libllama.so`.
- **`hix2` (`HI2 v6.0`, `FITQ 2.0 3.75`, `HI2 v7.0`):** built-in env-gated `dumpExactEvalLogits` saving FP32-accumulated `log_softmax` as raw FP16.

Running a true HF BF16 teacher caught a bug in an earlier standalone `hi2-zig eval-qwen4` evaluator, which reported BF16 PPL 6.6671 instead of 3.8676. Always verify the teacher PPL matches the model card before trusting candidate KLD numbers.

</details>

### Pillar 2: paired deterministic greedy task suite

Distributional metrics do not tell you if a quantization breaks arithmetic, Python syntax, JSON tool calls, or long-context recall. `scripts/quality_bench.py` and `scripts/quality_tasks.py` run 160 deterministic items over loopback `/v1/completions` using byte-identical Qwen4 `enable_thinking=False` chat templates so every engine receives the exact same raw prompt string.

Decoding is fixed at `temperature=0`, `top_p=1`, `n=1`, `seed=0`. Any item ending with `finish_reason == "length"` is recorded separately as `truncated`, excluded from accuracy, and retried on resume; any category exceeding 5% truncation marks the run unreliable. Every category uses an exact programmatic scorer with zero LLM-judge noise:

| Category | Items | `max_tokens` | Exact scorer |
| --- | ---: | ---: | --- |
| `math` | 40 | 1,536 | Exact numeric match against parsed final answer |
| `code` | 30 | 2,048 | Isolated subprocess (`python3 -I -S`) execution with resource limits and timeouts |
| `stem_mcq` | 50 | 1,024 | Exact option letter match (`A` to `E`) |
| `tool_calling` | 30 | 768 | Strict JSON schema, function name, argument keys, types (`bool != int`), and values |
| `long_context` | 10 | 1,024 | Exact secret code recall and distractor exclusion across 64K and 128K token prompts |

The `compare` subcommand computes paired flip tables and exact McNemar p-values on `(id, prompt_sha256)` pairs across checkpoints.

### Runtime parity control

Comparing a quantized `hix2` dump directly against a PyTorch reference confounds weight quantization error with engine kernel precision (FP16 intermediates and INT8 `sdot4` matmuls vs FP32/BF16). To isolate that offset, we evaluated identical weights on both PyTorch and `hix2` for `HI2 v6.0 4bpw+QAD`, `HI2 v7.0 3.75 KFC`, and `HI2 v7.0 3.50 KFC`. Both `HI2 v7.0` PyTorch evaluations decoded every routed MoE tensor with `BlivionIaG/hi2`'s canonical `zig/src/loader/hi2_v7.zig` dequantizer (and all 251 `plain8` dense/`lm_head` linears on `3.75 KFC`) and ran both `W+A8` (`pertok_sym_int8`) and `W-only` over the frozen 18 windows on Apple M5 Ultra MPS.

---

## 2. Environment and evaluated checkpoints

All nine live logit dumps used the frozen token array `eval_windows_18x2048.pt` (`ids_sha256` prefix `3c4575cbbb04453a`). Two HF-card reference rows (`UD-Q4_K_XL` and `HI2 v6.0` PyTorch) are included on the same 18 windows for context. Data: `results/checkpoints_meta.json`, `results/summary_tables.json`.

| Checkpoint | Format | Engine and hardware | Text total (GiB) | Non-PLE (GiB) | PLE n-gram (GiB) | Routed MoE bpw |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `Qwen/Qwen4-35B-A3B` | BF16 multimodal | HF `transformers 5.27.1`, M5U CPU | 105.84 | 67.69 | BF16 (38.15) | 16.00 |
| `UD-Q4_K_XL` (ref) | GGUF text-only | `llama.cpp` ref | 43.28 | 22.97 | `Q8_0` (20.31) | Mixed |
| `UD-IQ4_NL` | GGUF text-only | `libllama.so`, 2× V620 `gfx1030` | 40.37 | 20.06 | `Q8_0` (20.31) | Mixed |
| `HI2 v6.0 4bpw` (PT ref) | HI2 v6.0 + QAD | PyTorch ref | 39.72 | 19.87 | `int8row` (19.85) | 4.4109 |
| `HI2 v6.0 4bpw` (`hix2`) | HI2 v6.0 + QAD | `hix2` TP=2, 2× V620 `gfx1030` | 39.72 | 19.87 | `int8row` (19.85) | 4.4109 |
| `FITQ 2.0 3.75` | FITQ 2.0 text-only | `hix2` TP=2, 2× V620 `gfx1030` | 54.62 | 16.47 | BF16 (38.15) | Mixed |
| `HI2 v7.0 3.75 KFC` | HI2 v7.0 safetensors | PyTorch `W+A8` / `W-only`, M5U MPS | 36.57 (39.00 full) | 16.72 | `int8row` (19.85) | 3.7500 |
| `HI2 v7.0 3.75 KFC` | HI2 v7.0 text-only | `hix2` Metal 4 TP=1, M5 Ultra | 36.57 (36.62 pack) | 16.72 | `int8row` (19.85) | 3.7500 |
| `HI2 v7.0 3.50 KFC` | HI2 v7.0 text-only | PyTorch `W+A8` / `W-only`, M5U MPS | 36.55 (34.83 pack) | 16.70 | `int8row` (19.85) | 3.2695 |
| `HI2 v7.0 3.50 KFC` | HI2 v7.0 text-only | `hix2` Metal 4 TP=1, M5 Ultra | 36.55 (34.83 pack) | 16.70 | `int8row` (19.85) | 3.2695 |

<details markdown="1"><summary>Exact provenance hashes, dataset splits, and checkpoint notes</summary>

- Evaluation windows: `datasets/eval_windows_18x2048.json` (`ids_sha256`: `3c4575cbbb04453ade1cad854cdd7fe084d1c112fd90e3aa2d2cbe2ba3bba4bf`, 18 × 2,048 tokens = 36,846 predicted tokens).
- `HI2 v6.0` text size is 39.72 GiB (40.55 GiB including the vision tower on the full multimodal HF release).
- `HI2 v7.0 3.75 KFC` is published at `BlivionIaG/Qwen4-35B-A3B-HI2-v7-3.75bpw` (safetensors only, `44` shards, `39.002 GiB` full = `36.571 GiB` text + `851.80 MiB` BF16 `vision.safetensors` `333` tensors + `1,637.70 MiB` BF16 `mtp.safetensors` `31` tensors, `251` `plain8` dense/`lm_head` linears, sensitive tensors BF16, `quantization_config`, `model.safetensors.index.json`, `tensor_sha256_manifest.json` `94,177` tensors, and `hi2v7_report.json`). `3.50 KFC` remains text-only (`42` shards).
- `HI2 v7.0` calibration bundle (`results/qad_375_kfc.json`, `results/qad_350_kfc.json`): `hi2-v7-curated-real-v1`, 1,048,576 train + 16,384 eval real-text tokens across 15 categories, `synthetic_tokens: 0`, `corpus_verified: true`, `disjoint_verified: true`.
- `corpus_sha256`: `ce3bbea8e0b2db9bad1e6b46a5de57bf3e2a48e981ac901146f7d55e9eb4dd3e`.
- `manifest_sha256`: `71040917f93b83661cf380b374d5665408c5412598661e1942b034be7f4dbaca`.

</details>

---

## 3. Full vocab logit divergence

[![Full-vocab KLD, Top-1 disagreement, Top-5 agreement, and perplexity vs BF16](charts/logit_metrics_overview.png)](charts/logit_metrics_overview.png)

Across all 36,846 predicted tokens against the HF BF16 teacher (`PPL = 3.8676`), every checkpoint preserves above 99.58% Top-5 agreement and above 92.0% expected acceptance. Data: `results/*_vs_bf16.json`, `results/summary_tables.json`.

| Checkpoint | Engine | KLD vs BF16 | Med KLD | JSD | Top-1 dis (flips) | Top-5 agree | ExpAcc | PPL (ratio) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen4-35B-A3B` | HF BF16 | 0.000000 | 0.000000 | 0.000000 | 0.000% (0) | 100.000% | 100.000% | 3.8676 (1.00000) |
| `UD-Q4_K_XL` (ref)* | `llama.cpp` | 0.028380 | — | 0.006433 | 5.892% | 99.832% | 94.852% | 3.8672 (0.99819) |
| `UD-IQ4_NL` | `libllama.so` | **0.032699** | 0.007350 | 0.007581 | 6.443% (2,374) | **99.813%** | 94.403% | 3.8629 (0.99877) |
| `HI2 v6.0 4bpw` (ref)* | PyTorch | 0.035941 | — | 0.007883 | 6.153% | 99.753% | 94.380% | 3.8400 (0.99115) |
| `HI2 v6.0 4bpw` | `hix2` TP=2 | 0.043172 | 0.008993 | 0.009399 | 6.986% (2,574) | 99.723% | 93.736% | 3.8207 (0.98787) |
| `FITQ 2.0 3.75` | `hix2` TP=2 | 0.045207 | 0.010270 | 0.010151 | 7.466% (2,751) | 99.701% | 93.397% | 3.7747 (0.97597) |
| `HI2 v7.0 3.75 KFC` | PyTorch `W-only` | 0.045067 | 0.009933 | 0.009837 | 7.184% (2,647) | 99.682% | 93.483% | 3.8505 (0.99556) |
| `HI2 v7.0 3.75 KFC` | PyTorch `W+A8` | 0.046788 | 0.010223 | 0.010086 | 7.366% (2,714) | 99.737% | 93.407% | 3.8576 (0.99741) |
| `HI2 v7.0 3.75 KFC` | `hix2` M4 | 0.049260 | 0.010843 | 0.010581 | 7.656% (2,821) | 99.688% | 93.239% | 3.8411 (0.99315) |
| `HI2 v7.0 3.50 KFC` | PyTorch `W-only` | 0.060364 | 0.014867 | 0.013083 | 8.587% (3,164) | 99.623% | 92.261% | 3.8777 (1.00260) |
| `HI2 v7.0 3.50 KFC` | PyTorch `W+A8` | 0.059694 | 0.014832 | 0.012982 | 8.500% (3,132) | 99.658% | 92.279% | 3.8750 (1.00191) |
| `HI2 v7.0 3.50 KFC` | `hix2` M4 | 0.064691 | 0.015524 | 0.013905 | 8.848% (3,260) | 99.585% | 92.038% | **3.8666** (0.99973) |

\*HF-card reference rows used HF-card BF16 teacher `PPL = 3.8742`. Bold marks the best live-measured engine row per column.

On identical `HI2 v6.0 4bpw` weights, `hix2` TP=2 measures 0.007231 higher Mean KLD than PyTorch (`0.043172` vs `0.035941`). Direct PyTorch `W+A8` measurements on `HI2 v7.0` show smaller `hix2` Metal 4 runtime offsets: 0.002472 on `3.75 KFC` (`0.049260` vs `0.046788`) and 0.004997 on `3.50 KFC` (`0.064691` vs `0.059694`). On `3.75 KFC`, `pertok_sym_int8` activation quantization adds 0.001721 Mean KLD relative to `W-only` (`0.046788` vs `0.045067`), while on `3.50 KFC` it shifts Mean KLD by -0.000670 (`0.059694` vs `0.060364`).

---

## 4. Per domain breakdown

[![Per-domain Mean KLD bars and Top-5 agreement heatmap across six domains](charts/domain_breakdown.png)](charts/domain_breakdown.png)

`chat_reasoning` and `tool_use` retain the tightest distributions across every engine (Top-5 agreement 99.67% to 100.00%). `wikitext2` and `deep_research` drive the largest divergence gaps. Data: `results/*_vs_bf16.json`.

### HI2 v7.0 3.75 KFC per domain

| Domain | Tokens | BF16 PPL | Cand PPL | PPL ratio | Mean KLD | Med KLD | JSD | Top-1 dis (flips) | Top-5 agree | ExpAcc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | 6,141 | 7.4833 | 7.4789 | 0.99942 | 0.078408 | 0.024152 | 0.016698 | 11.383% (699) | 99.170% | 90.448% |
| `chat_reasoning` | 6,141 | 3.8800 | 3.8491 | 0.99201 | 0.026716 | 0.011409 | 0.006187 | 6.514% (400) | 99.919% | 94.188% |
| `agentic_coding` | 6,141 | 2.0731 | 2.0609 | 0.99410 | 0.060992 | 0.000349 | 0.011096 | 4.739% (291) | 99.577% | 95.304% |
| `tool_use` | 6,141 | 3.1353 | 3.1473 | 1.00384 | 0.029038 | 0.006641 | 0.006666 | 5.976% (367) | 99.886% | 94.678% |
| `deep_research` | 6,141 | 4.5685 | 4.4771 | 0.97998 | 0.068099 | 0.018611 | 0.015260 | 9.542% (586) | 99.609% | 91.318% |
| `long_tail` | 6,141 | 3.8821 | 3.8421 | 0.98970 | 0.032310 | 0.012506 | 0.007582 | 7.784% (478) | 99.967% | 93.498% |
| **Pooled** | **36,846** | **3.8676** | **3.8411** | **0.99315** | **0.049260** | **0.010843** | **0.010581** | **7.656% (2,821)** | **99.688%** | **93.239%** |

### HI2 v7.0 3.50 KFC per domain

| Domain | Tokens | BF16 PPL | Cand PPL | PPL ratio | Mean KLD | Med KLD | JSD | Top-1 dis (flips) | Top-5 agree | ExpAcc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | 6,141 | 7.4833 | 7.5081 | 1.00332 | 0.106067 | 0.035552 | 0.022328 | 12.848% (789) | 99.153% | 88.671% |
| `chat_reasoning` | 6,141 | 3.8800 | 3.8801 | 1.00002 | 0.034186 | 0.016239 | 0.008080 | 7.800% (479) | 99.902% | 93.131% |
| `agentic_coding` | 6,141 | 2.0731 | 2.0745 | 1.00070 | 0.074424 | 0.000482 | 0.013981 | 5.471% (336) | 99.511% | 94.560% |
| `tool_use` | 6,141 | 3.1353 | 3.1689 | 1.01072 | 0.041115 | 0.009279 | 0.009176 | 7.002% (430) | 99.674% | 93.689% |
| `deep_research` | 6,141 | 4.5685 | 4.4965 | 0.98424 | 0.082851 | 0.023947 | 0.018245 | 10.291% (632) | 99.463% | 90.366% |
| `long_tail` | 6,141 | 3.8821 | 3.8804 | 0.99955 | 0.049505 | 0.020434 | 0.011620 | 9.673% (594) | 99.805% | 91.809% |
| **Pooled** | **36,846** | **3.8676** | **3.8666** | **0.99973** | **0.064691** | **0.015524** | **0.013905** | **8.848% (3,260)** | **99.585%** | **92.038%** |

<details markdown="1"><summary>Per-domain Mean KLD and Top-5 agreement across all five live checkpoints</summary>

Mean KLD vs HF BF16 (nats/tok, lower is better):

| Domain | `UD-IQ4_NL` | `HI2 v6.0` (`hix2`) | `FITQ 2.0 3.75` | `HI2 v7.0 3.75 KFC` | `HI2 v7.0 3.50 KFC` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | 0.051822 | 0.063539 | 0.074462 | 0.078408 | 0.106067 |
| `chat_reasoning` | 0.016471 | 0.020057 | 0.019645 | 0.026716 | 0.034186 |
| `agentic_coding` | 0.044853 | 0.059518 | 0.057388 | 0.060992 | 0.074424 |
| `tool_use` | 0.020595 | 0.024746 | 0.026109 | 0.029038 | 0.041115 |
| `deep_research` | 0.040049 | 0.063924 | 0.062545 | 0.068099 | 0.082851 |
| `long_tail` | 0.022406 | 0.027247 | 0.031093 | 0.032310 | 0.049505 |

Top-5 agreement vs HF BF16 (%, higher is better):

| Domain | `UD-IQ4_NL` | `HI2 v6.0` (`hix2`) | `FITQ 2.0 3.75` | `HI2 v7.0 3.75 KFC` | `HI2 v7.0 3.50 KFC` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wikitext2` | 99.707% | 99.479% | 99.267% | 99.170% | 99.153% |
| `chat_reasoning` | 99.935% | 99.984% | 100.000% | 99.919% | 99.902% |
| `agentic_coding` | 99.609% | 99.560% | 99.609% | 99.577% | 99.511% |
| `tool_use` | 99.870% | 99.902% | 99.853% | 99.886% | 99.674% |
| `deep_research` | 99.772% | 99.430% | 99.528% | 99.609% | 99.463% |
| `long_tail` | 99.984% | 99.984% | 99.951% | 99.967% | 99.805% |

</details>

---

## 5. Paired greedy task quality and footprint

[![160-item paired greedy accuracy and stacked text checkpoint footprint](charts/task_quality_160.png)](charts/task_quality_160.png)

All four tested engines completed 160/160 items with zero truncations (`finish_reason == "length"`) and zero errors (`unreliable_categories: []`). Across 640 total item executions, four answers missed: `UD-IQ4_NL` missed `m34`, giving hypotenuse 21 instead of 29 for a 20-21 right triangle; `HI2 v7.0 3.75 KFC` missed `c24` on `parse_csv_line('a,"b,c","d""e",f')`, `s46` by choosing `B` instead of `D` (`81 - 79 = 2` vs `81 - 77 = 4`), and `lc_128k_d50_single` via a false prompt-injection safety refusal triggered by a `[SECURITY BULLETIN]` block, emitting literal `Answer: <passkey_redacted>`. Data: `results/results_*.summary.json`.

| Category (n) | `HI2 v6.0` (`hix2` V620×2) | `FITQ 2.0 3.75` (`hix2` V620×2) | `UD-IQ4_NL` (`llama.cpp` V620×2) | `HI2 v7.0 3.75 KFC` (`hix2` M5U) |
| --- | ---: | ---: | ---: | ---: |
| `math` (40) | 40/40 (100.0%) | 40/40 (100.0%) | 39/40 (97.5%) | 40/40 (100.0%) |
| `code` (30) | 30/30 (100.0%) | 30/30 (100.0%) | 30/30 (100.0%) | 29/30 (96.67%) |
| `stem_mcq` (50) | 50/50 (100.0%) | 50/50 (100.0%) | 50/50 (100.0%) | 49/50 (98.0%) |
| `tool_calling` (30) | 30/30 (100.0%) | 30/30 (100.0%) | 30/30 (100.0%) | 30/30 (100.0%) |
| `long_context` 64K/128K (10) | 10/10 (100.0%) | 10/10 (100.0%) | 10/10 (100.0%) | 9/10 (90.0%) |
| **Pooled (160)** | **160/160 (100.0%)** | **160/160 (100.0%)** | **159/160 (99.38%)** | **157/160 (98.12%)** |
| Sum elapsed / load (s) | 574.0 / 20.0 | 1,030.6 / 249.0 | 1,865.0 / 5.5 | 5,990.4 / 5.5 |

To compare transformer quantization fairly, separate the 128-shard PLE n-gram embedding table from the non-PLE weights (routed MoE + dense + `lm_head`). `FITQ 2.0 3.75` keeps PLE in BF16 (38.15 GiB, 54.62 GiB total), whereas `HI2 v7.0` and `HI2 v6.0` store `int8row` PLE + embeddings (19.85 GiB) and GGUF uses `Q8_0` (20.31 GiB). Excluding PLE, `FITQ 2.0 3.75` uses 16.47 GiB, slightly smaller than `HI2 v7.0 3.75 KFC` (16.72 GiB, including 2.537 GiB `plain8` dense + `lm_head`) and `HI2 v7.0 3.50 KFC` (16.70 GiB safetensors, 14.98 GiB packed `.hix2pack` after removing BF16 dense headroom), while `HI2 v7.0 3.75 KFC` saves 3.15 GiB non-PLE vs `HI2 v6.0` (19.87 GiB) and 3.34 GiB vs `UD-IQ4_NL` (20.06 GiB). On disk including PLE, `HI2 v7.0 3.75 KFC` totals 36.57 GiB text (36.62 GiB packed `.hix2pack`), 18.05 GiB smaller than `FITQ 2.0 3.75`.

---

## 6. HI2 v7 codec allocation and layerwise QAD

[![HI2 v7.0 routed-MoE codec byte share and layerwise QAD validation MSE reduction](charts/hi2v7_codec_and_qad.png)](charts/hi2v7_codec_and_qad.png)

Both `HI2 v7.0` KFC checkpoints quantize all 20,480 routed-MoE tensors (`40` layers × `256` experts × `{w13, w2}`) with `K_out = 4` Tier-1 outlier stripping on every `w13` tensor (10,240 tensors) and `K_out = 0` on `w2`. On `3.75bpw`, all 251 safe dense + `lm_head` linears are exported as `hi2v7` `plain8` (`2.537 GiB`) while sensitive tensors remain BF16; on `3.50bpw`, dense and `head.safetensors` remain BF16. Data: `results/qad_375_kfc.json`, `results/qad_350_kfc.json`, `results/checkpoints_meta.json`.

| `code_id` | Codec | Nominal bpw | `3.75bpw` tensors / codes GiB (share) | `3.50bpw` tensors / GiB (share) |
| ---: | --- | ---: | ---: | ---: |
| 5 | `u24_tri_f1_k2p75_d4` | 2.75 | — | 8,686 / 4.423 GiB (35.74%) |
| 6 | `u24_tri_f1_k3_d3` | 3.00 | — | 1,842 / 1.022 GiB (8.26%) |
| 17 | `u24_p3sum_k3p25` | 3.25 | 8,676 / 5.163 GiB (36.71%) | 2,118 / 1.273 GiB (10.28%) |
| 38 | `u24_p3sum_k3p5` | 3.50 | 2,164 / 1.387 GiB (9.86%) | 1,960 / 1.267 GiB (10.24%) |
| 18 | `u24_p3sum_k3p75` | 3.75 | 2,288 / 1.571 GiB (11.17%) | 5,456 / 3.778 GiB (30.52%) |
| 9 | `u24_tri_f2_k4_d2` | 4.00 | 2,388 / 1.749 GiB (12.44%) | — |
| 10 | `u24_tri_f2_k4p25_d1` | 4.25 | 4,484 / 3.489 GiB (24.81%) | — |
| 23 | `plain8` | 8.00 | 480 / 0.703 GiB (5.00%) | 418 / 0.615 GiB (4.97%) |
| **Total** | | | **20,480 / 14.062 GiB** (3.7500 avg) | **20,480 / 12.378 GiB** (3.2695 avg) |

On `3.75bpw`, Full-KFC reverse-mode KL Fisher covers `8,192 / 10,240` experts, eliminates `u24_tri_f1_k3_d3` (`3.00 bpw`), and promotes `480` MoE tensors (`240` expert pairs, `5.00%` of packed MoE code bytes) to `plain8` while placing `24.81%` in `4.25 bpw` trellis (`u24_tri_f2_k4p25_d1`). Layerwise QAD (`200` steps, `batch=4`, `seq_len=2048`, `rfs_a=0.060`, `l2_reg=1e-2`, `final_kl` not applied: `final_kl_enabled=false` on `3.75bpw`, `final_kl.applied=false` on `3.50bpw`) improved 38/40 layers on `3.75bpw` (mean validation MSE reduction 8.78%) and 36/40 layers on `3.50bpw` (mean 11.53%). Rejected layers kept their PTQ weights (`3.75bpw`: L30, L31; `3.50bpw`: L6, L24, L30, L31).

---

## 7. Methodology caveats and open issues

Runtime arithmetic offset: identical `HI2 v6.0` weights score 0.043172 Mean KLD in `hix2` TP=2 versus 0.035941 in PyTorch (+0.007231), while identical `HI2 v7.0` weights score +0.002472 (`3.75 KFC`) and +0.004997 (`3.50 KFC`) higher in `hix2` Metal 4 than in PyTorch `W+A8`. Comparing a `hix2` dump directly against a PyTorch or `llama.cpp` reference mixes weight quantization error with engine kernel precision (`FP16`/`INT8` vs `FP32`/`BF16`).

Entropy-driven PPL inversion: `FITQ 2.0 3.75` produces higher mean output entropy (0.9752 nats, top-1 prob 0.7381) than BF16 (0.9277 nats, 0.7482), `HI2 v6.0` (0.9325 nats), and `UD-IQ4_NL` (0.9459 nats). That lowers raw PPL (3.7747) while worsening KLD (0.045207) and Top-1 flips (2,751).

Standalone Zig evaluator bug: an earlier `hi2-zig eval-qwen4` run reported BF16 PPL 6.6671 versus true HF `transformers` 3.8676 on the same token windows. All numbers in this report use true HF `transformers` BF16 logits and `hix2`, `libllama.so`, or `hi2_v7.zig`-decoded PyTorch dumps.

RDNA2 serving status: an earlier Radeon PRO V620 single-GPU receipt (`results/v620_hi2v7_375_serving_receipt.json`) confirmed `TP=1` loading at `max_seq_len = 262,144` (`kv = int8_per32`, `ple_storage = ram`, `evicted_ms = 0`, `zero_rocm_maps = true`). That receipt predated `plain8` dense passthrough packing, `format_version: "7.0"` loading, and vision/MTP packing. `TP > 1` sharding and HIP kernels for Qwen4 HI2 v7 MoE layers are tracked separately, and `HI2 v7.0 3.50 KFC` has not yet been run through `plan_160`.

160-item ceiling effect: with scores from 157/160 to 160/160 across tested engines, the greedy suite separates catastrophic bugs from clean checkpoints rather than ranking small 0.01 KLD differences. Larger, harder evaluation sets may better separate future 3.5 bpw versus 4.4 bpw candidates.

---

## 8. Reproducibility

All chart inputs live under `results/` and regenerate `results/summary_tables.json` byte for byte on unchanged inputs. Run from this directory:

```bash
# 1. Regenerate all 5 charts and results/summary_tables.json
uv run --with matplotlib --with numpy python3 scripts/make_charts.py

# 2. Score raw [18, 2047, 248320] FP16 log_softmax dumps vs HF BF16 teacher
python3 scripts/eval_bf16_hf.py --model /srv/bench/models/Qwen4-35B-A3B \
  --windows eval_windows_18x2048.pt --out logps_bf16_18x2047.f16 --device cpu
python3 scripts/compare_logps_f16.py --ref logps_bf16_18x2047.f16 \
  --cand logps_cand_18x2047.f16 --out cand_vs_bf16.json

# 3. Run the 160-item paired greedy benchmark against any OpenAI-compatible loopback server
python3 scripts/quality_bench.py run --label cand \
  --url http://127.0.0.1:18200 --model cand --out results_cand.jsonl
```

Key files:

- Scripts: [`scripts/make_charts.py`](scripts/make_charts.py), [`scripts/eval_bf16_hf.py`](scripts/eval_bf16_hf.py), [`scripts/compare_logps_f16.py`](scripts/compare_logps_f16.py), [`scripts/dump_gguf_logits.cpp`](scripts/dump_gguf_logits.cpp), [`scripts/quality_bench.py`](scripts/quality_bench.py), [`scripts/quality_tasks.py`](scripts/quality_tasks.py)
- Frozen windows: [`datasets/eval_windows_18x2048.json`](datasets/eval_windows_18x2048.json) (`plan_160.jsonl` is generated deterministically by `scripts/quality_tasks.py` and omitted to stay under the 5 MB file limit)
- Summary & receipts: [`results/summary_tables.json`](results/summary_tables.json), [`results/checkpoints_meta.json`](results/checkpoints_meta.json), [`results/qwen4_375_kfc_pt_a8_vs_bf16.json`](results/qwen4_375_kfc_pt_a8_vs_bf16.json), [`results/qwen4_375_kfc_pt_wonly_vs_bf16.json`](results/qwen4_375_kfc_pt_wonly_vs_bf16.json), [`results/qwen4_375_kfc_vs_bf16.json`](results/qwen4_375_kfc_vs_bf16.json), [`results/results_qwen4_375_kfc.summary.json`](results/results_qwen4_375_kfc.summary.json), [`results/qad_375_kfc.json`](results/qad_375_kfc.json), [`results/qwen4_350_kfc_pt_a8_vs_bf16.json`](results/qwen4_350_kfc_pt_a8_vs_bf16.json), [`results/qwen4_350_kfc_pt_wonly_vs_bf16.json`](results/qwen4_350_kfc_pt_wonly_vs_bf16.json), [`results/qwen4_350_kfc_vs_bf16.json`](results/qwen4_350_kfc_vs_bf16.json), [`results/hi2_v6_qad_hix2_vs_bf16.json`](results/hi2_v6_qad_hix2_vs_bf16.json), [`results/fitq2_375_vs_bf16.json`](results/fitq2_375_vs_bf16.json), [`results/ud_iq4_nl_vs_bf16.json`](results/ud_iq4_nl_vs_bf16.json), [`results/qad_350_kfc.json`](results/qad_350_kfc.json), [`results/v620_hi2v7_375_serving_receipt.json`](results/v620_hi2v7_375_serving_receipt.json)
- Charts: [`charts/headline.png`](charts/headline.png), [`charts/logit_metrics_overview.png`](charts/logit_metrics_overview.png), [`charts/domain_breakdown.png`](charts/domain_breakdown.png), [`charts/task_quality_160.png`](charts/task_quality_160.png), [`charts/hi2v7_codec_and_qad.png`](charts/hi2v7_codec_and_qad.png)

## References

- **Source model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0).
- **Quantizer & prior-art citations:** [BlivionIaG/hi2](https://github.com/BlivionIaG/hi2) and full prior-art citations in [`REFERENCES.md`](https://github.com/BlivionIaG/hi2/blob/main/REFERENCES.md): `QTIP`, `QuIP#`, `LDLQ`, `K-FAC`/`YAQA`/`KronQ`, and `RFS-Act` (`arXiv:2612.00568`).
- **Comparison baselines:** [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) (`FITQ 2.0`), [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), and Unsloth (`UD-IQ4_NL` / `UD-Q4_K_XL`).
- **Calibration provenance disclosure:** `hi2-v7-curated-real-v1` includes `HuggingFaceH4/no_robots` (`CC BY-NC 4.0`) plus local non-public slices (full list in [`REFERENCES.md`](https://github.com/BlivionIaG/hi2/blob/main/REFERENCES.md)).
