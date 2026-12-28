# Inference Benchmarks

Measured, reproducible LLM inference benchmarks on single nodes: decode throughput under concurrency, cold prefill, speculative-decoding ablations, quality loss, vision, long-context capacity, and agentic multi-turn sessions.

Each benchmark ships with the scripts, frozen datasets, and raw JSON results behind every number, so you can audit or re-run it.

## Latest

**[Inkling-2-Mini quantization quality: HI2 v7.0 (3.75 bpw, plain8 dense/lm_head)](inkling2-mini-hi2-v7-quant-quality/REPORT.md)** · 2026-12-28

[![Inkling-2-Mini HI2 v7.0 per-domain KLD and footprint](inkling2-mini-hi2-v7-quant-quality/charts/headline.png)](inkling2-mini-hi2-v7-quant-quality/REPORT.md)

## All benchmarks

| Date | Model | Hardware | Engines | Headline | Report |
| --- | --- | --- | --- | --- | --- |
| 2026-12-28 | `Inkling-2-Mini` (`HI2 v7.0 3.75bpw`, `plain8` dense/`lm_head`, BF16 vision+MTP) | Apple M5 Ultra (256 GiB, MPS) | PyTorch `W-only` / `W+A8`, `hi2_v7.zig` C-ABI | 13.92 GiB (27 shards, 29,012 tensors, byte-exact vision+MTP): 18-window V=200,058 exact eval (36,735 tok) — `W+A8` **0.010391 KLD**, 95.977% Top-1, **99.992% Top-5**, **96.515% ExpAcc**, PPL 3.8948 vs teacher 3.8744 (1.00525×) | [Read](inkling2-mini-hi2-v7-quant-quality/REPORT.md) |
| 2026-12-28 | `Qwen4-35B-A3B` (`HI2 v6.0`, `HI2 v7.0`, `FITQ 2.0`, `IQ4_NL`) | RDNA1 V520, RDNA2 V620 (175 W), RDNA3 7900 XTX, Apple M5 Ultra | `hix2`, `libllama.so` | Analytical compute/roofline + measured anchors: `HI2 v6.0` `cid=9` 7.0 VALU cyc/4 wts vs `HI2 v7.0` 10.5 vs `FITQ 2.0` `fq4` 11.3 / `fq6` 17.3; prioritized 1.49× `HI2 v7.0` and 1.72× `FITQ 2.0` prefill waterfalls | [Read](quant-compute-cost-hi2-fitq2-iq4/REPORT.md) |
| 2026-12-28 | `Qwen4-35B-A3B` (`HI2 v7.0 KFC`, `HI2 v6.0`, `FITQ 2.0`, `UD-IQ4_NL`, `UD-Q4_K_XL`) | 2× Radeon Pro V620 (gfx1030) and Apple M5 Ultra | `hix2`, `libllama.so`, HF `transformers 5.27.1` | Full-vocab 18×2048 logits + 160-item greedy suite: `HI2 v7.0 3.75 KFC` 36.57 GiB text (`plain8` dense/`lm_head`), PyTorch `W-only` 0.045067 / `hix2` M4 0.049260 KLD, 157/160 (9/10 64K/128K); `UD-IQ4_NL` 0.032699 KLD, 99.813% Top-5 | [Read](qwen4-35b-a3b-quant-quality/REPORT.md) |
| 2026-12-16 | `DeepSeek-V4.1-Flash-1017` LIL TrellisMX 2.35 bpw | 2× NVIDIA DGX Spark (`GB10`, 128 GiB, dual-200GbE CX-7 RoCE), `TP=2` | FLARE SM121 (`PR #406` + `PR #497`), BetterBench 0.6.1, SpecBench, LIL Bench 1.7.1 | 59.8 tok/s SpecBench N=7 adaptive (+14.4%); BetterBench combined 61.0; 268.9 tok/s LIL sustained c=16 @ 128K (+19.0%); 6,262 tok/s 128K prefill; 945K cold prefill 5,539 tok/s (7/7 needle, baseline core) | [Read](deepseek-v41-flash-flare-spark-tp2/REPORT.md) |
| 2026-12-14 | `Qwen3.8-Flash-Next` UD-Q4_K_XL | 1× Radeon Pro W7800 48GB (gfx1100) | Strata RDNA3 (single GPU, MTP-4, one decode slot), BetterBench 0.6.1 | 83.8 tok/s decode c=1, BetterBench weighted 76.9; 2,071 tok/s prefill at 32K; 259,966-token prompt accepted, 8×47,973 concurrently; tasks 44/60 | [Read](qwen38-flash-next-w7800/REPORT.md) |
| 2026-12-06 | `Qwen4-35B-A3B` HI2 v5.0 4 bpw | 1, 2 and 4× Radeon Pro V620 (gfx1030, 32 GB), ROCm 7.14 | vllm-rdna `rdna_extras` `6f64da6d99`, BetterBench 0.6.1 | TP=4 155.5 tok/s at c=1 and 459.0 tok/s at c=8 (2.78× TP=1); 47K prefill 4,300 tok/s; Launch80 verification pending | [Read](qwen4-35b-a3b-hi2-v620/REPORT.md) |
| 2026-12-05 | `Qwen4-35B-A3B` (`oQ8e` / `FP8`) | Apple M5 Ultra (256 GiB, Metal 4) vs 1× DGX Spark (`GB10`, 121.6 GiB, CUDA 13.0) | TensorFold `v1.3.8`, oMLX `v0.8.5`, SGLang `PR #55182` | M5U oMLX MTP 222.9 tok/s at c=1 (N=2), Plain 386.7 tok/s at c=8 and 9,686 tok/s prefill at 28K; Spark TF DFlash2 73.4 tok/s, SGLang DFlash2 96.3 tok/s on LiveCodeBench | [Read](qwen4-35b-a3b-spark-vs-m5u/REPORT.md) |
| 2026-12-04 | `LFM3-1.7B`, `LFM3-Omni-2B`, `Inkling-2-Mini-HI2` | 1× Jetson AGX Xavier (`sm_72`, 30.4 GiB, 25W) | Stock CUDA `12.6` vs `volta-forever` `13.0` vs open `nvdriver` (`TensorFold` `v1.3.7`) | `LFM3-1.7B` 50.5 tok/s c=1 & 224.2 tok/s c=8 · `Omni-2B` 48.3 tok/s 4-img vision · `Inkling-2-Mini-HI2` 18.5 tok/s (`nvdriver` 100% SHA parity) | [Read](lfm3-inkling2-xavier/REPORT.md) |
| 2026-12-04 | Qwen3.8-Flash-Next | 1× NVIDIA GB10 (DGX Spark), `TP=1` | TensorFold `v1.3.8` vs Hibana `1e8234f7` | Hibana Fast 328 tok/s at c=8 (2.3× TensorFold); TensorFold FP4 best accuracy, 45/60 | [Read](qwen38-flash-next-spark/REPORT.md) |

## What's in a benchmark

```
<model>-<hardware>/
  REPORT.md   # verdict up front, then setup and the full sweeps
  charts/     # PNGs generated from results/ by scripts/make_charts.py
  results/    # raw JSON and logs: the source of truth for every table
  scripts/    # dataset generation, load drivers, scoring, charts
  datasets/   # frozen prompts and corpora, so runs stay comparable
  images/     # synthetic inputs for vision evals
```

Scripts assume the engine under test is already serving on `127.0.0.1`. `datasets/tokenizer.json` is not committed (regenerable, 12.8 MB): put the model's tokenizer next to `tokenizer_config.json` before re-running `scripts/make_datasets.py`. Committed datasets already contain token IDs, so scoring needs nothing extra.

Contributor conventions (report structure, chart rules, sanitization, publishing checks) are in [`AGENTS.md`](https://github.com/BlivionIaG/benchmarks/blob/main/AGENTS.md).

## License

| Scope | License |
|---|---|
| Benchmark code (`*/scripts/`) | [MIT](LICENSE) |
| Reports, charts, datasets, results | [CC BY 4.0](LICENSE-CC-BY-4.0) |

Reusing a report or chart? Attribute as **BlivionIaG — Inference Benchmarks** and link the source page.
