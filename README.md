# Inference Benchmarks

Measured, reproducible LLM inference benchmarks on single nodes: decode throughput under concurrency, cold prefill, speculative-decoding ablations, quality loss, vision, long-context capacity, and agentic multi-turn sessions.

Each benchmark ships with the scripts, frozen datasets, and raw JSON results behind every number, so you can audit or re-run it.

## Latest

**[Qwen4-35B-A3B True 8-Bit SpecBench: M5 Ultra (TensorFold vs oMLX) vs DGX Spark (TensorFold vs SGLang)](qwen4-35b-a3b-spark-vs-m5u/REPORT.md)** · 2026-12-05

[![Qwen4-35B-A3B 11-arm M5 Ultra vs DGX Spark SpecBench and concurrency throughput](qwen4-35b-a3b-spark-vs-m5u/charts/headline.png)](qwen4-35b-a3b-spark-vs-m5u/REPORT.md)

## All benchmarks

| Date | Model | Hardware | Engines | Headline | Report |
|---|---|---|---|---|---|
| 2026-12-05 | `Qwen4-35B-A3B` (`oQ8e` / `FP8`) | Apple M5 Ultra (256 GiB, Metal 4) vs 1× DGX Spark (`GB10`, 121.6 GiB, CUDA 13.0) | TensorFold `v1.3.8`, oMLX `v0.8.5`, SGLang `PR #55182` | M5U oMLX leads overall (`178.1 tok/s` Plain, `212.4 tok/s` MTP, `386.7 tok/s` c=8, `9,686 tok/s` prefill); Spark flips to DFlash2 (`73.4 tok/s` TF, `71.9 tok/s` & `96.3 tok/s` LCB on SGLang) | [Read](qwen4-35b-a3b-spark-vs-m5u/REPORT.md) |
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
