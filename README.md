# Inference Benchmarks

Measured, reproducible LLM inference benchmarks on single nodes: decode throughput under concurrency, cold prefill, speculative-decoding ablations, quality loss, vision, long-context capacity, and agentic multi-turn sessions.

Each benchmark ships with the scripts, frozen datasets, and raw JSON results behind every number, so you can audit or re-run it.

## Latest

**[LFM3 and Inkling-2 on Jetson AGX Xavier: CUDA 12.6 vs volta-forever vs nvdriver](lfm3-inkling2-xavier/REPORT.md)** · 2026-12-04

[![Decode throughput across CUDA stacks and 100% bit-exact cross-stack parity on Jetson AGX Xavier](lfm3-inkling2-xavier/charts/headline.png)](lfm3-inkling2-xavier/REPORT.md)

## All benchmarks

| Date | Model | Hardware | Engines | Headline | Report |
|---|---|---|---|---|---|
| 2026-12-04 | `LFM3-1.7B`, `LFM3-Omni-2B`, `Inkling-2-Mini-HI2` | 1× Jetson AGX Xavier (`sm_72`, 30.4 GiB, 25W) | Stock CUDA `12.6` vs `volta-forever` `13.0` vs open `nvdriver` (`TensorFold` `v1.3.7`) | 224.2 tok/s @ c=8 (`nvdriver` 222.9 tok/s); 18.5 tok/s Inkling-2 DSpark; 161/161 (100%) bit-exact SHA parity | [Read](lfm3-inkling2-xavier/REPORT.md) |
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
