# Inference Benchmarks

Reproducible, single-node LLM inference benchmarks: decode throughput and prefill under concurrency, speculative-decoding ablation, quality (forced-corpus PPL / KLD vs BF16, deterministic task suites, vision), long-context capacity, and agentic multi-turn behaviour.

Every benchmark directory is self-contained — frozen datasets, the scripts that produced the numbers, raw JSON receipts, charts, and a written report. Numbers here are measured, not quoted from vendor slides.

**Live site:** <https://blivioniag.github.io/benchmarks/>

## Index

| Date | Model | Hardware | Engines compared | Report |
|---|---|---|---|---|
| 2026-12-04 | `Qwen3.8-Flash-Next` | 1× NVIDIA GB10 (DGX Spark, `TP=1`) | TensorFold `v1.3.8` · Hibana `main` (`1e8234f7`) | [Report](qwen38-flash-next-spark/REPORT.md) |

## Reading a report

Each `REPORT.md` opens with an executive verdict table (winner per dimension, with the measured numbers), then environment receipts, then the raw sweeps. Charts live in that benchmark's `charts/` and are referenced with relative paths, so the same file renders identically on GitHub and on the published site.

Raw results are kept verbatim — `results/*.json` and `results/*.log` are the source of truth behind every table and chart.

## Layout

```
<benchmark-slug>/
  REPORT.md      # the write-up
  scripts/       # datagen, driver, scoring, chart rendering
  datasets/      # frozen prompts / corpora (committed, so runs are comparable)
  images/        # synthetic vision eval inputs
  charts/        # generated PNGs referenced by REPORT.md
  results/       # raw JSON + logs, one dir per dated sub-study where needed
```

`<benchmark-slug>` is `<model>-<hardware>` (e.g. `qwen38-flash-next-spark`). Reproduce a run with the scripts in that directory; they assume the engine is already serving on `127.0.0.1`.

## Adding a benchmark

1. `mkdir <model>-<hardware>` and follow the layout above.
2. Write `REPORT.md` with relative asset paths (`charts/x.png`, `results/y.json`) — never absolute paths.
3. Add one row to the Index table above.

No build step: GitHub renders the Markdown directly, and GitHub Pages renders the same files through Jekyll (`jekyll-optional-front-matter` + `jekyll-default-layout` + `jekyll-relative-links`), so `.md` links become `.html` links automatically.

## Notes

- `datasets/tokenizer.json` is not committed (12.8 MB, regenerable). Drop the model's `tokenizer.json` next to `tokenizer_config.json` before re-running `scripts/make_datasets.py`; the committed dataset JSONs already contain token IDs, so scoring runs need nothing extra.
- Chart PNGs are committed so reports stay readable without a Python environment.

## License

| Scope | License |
|---|---|
| Benchmark code (`*/scripts/`: datagen, drivers, scoring, chart rendering) | [MIT](LICENSE) |
| Reports, charts, datasets, and result artifacts | [CC BY 4.0](LICENSE-CC-BY-4.0) |

Reusing a report or chart? Attribute as **BlivionIaG — Inference Benchmarks** and link the source page.
