# AGENTS.md: writing benchmarks for this repo

This repo publishes inference benchmarks that must read well in **two places from the same files**: GitHub's Markdown view and GitHub Pages (Jekyll, `jekyll-theme-primer`, custom `_layouts/default.html`). There is no build step and no per-target copy. Follow these rules for every new or updated benchmark.

## 1. Layout

```
<model>-<hardware>/          # slug: lowercase, dashes, e.g. qwen38-flash-next-spark
  REPORT.md
  charts/                    # generated only, never hand-edited
  results/                   # raw JSON/logs, verbatim from runs (after sanitization)
  scripts/                   # make_datasets.py, bench_*.py, make_charts.py
  datasets/                  # frozen inputs; tokenizer.json is gitignored
  images/                    # synthetic vision inputs
```

When a benchmark is added, update **both** the `## Latest` block and the `## All benchmarks` table in the root `README.md`. Latest shows the new benchmark's `headline.png`, linked to its report.

### Standard benchmark harnesses

New serving benchmarks should run all three standard harnesses on loopback (`127.0.0.1`) against the quiet target server, unless an engine lacks support (state why if skipped):

1. **L80 BetterBench** (`L80 betterbench` / pinned `GGZ14/BetterBench`): 8-category single-stream decode (3 warmup + 20 passes), `c=1..8` concurrency (48 req/level), and `2K..64K` cold prefill. Publish to Launch80 and report the exact `L80 verify check` verdict verbatim.
2. **SpecBench** ([`merveenoyan/specbench`](https://github.com/merveenoyan/specbench) frozen `coding`, `livecodebench`, `knowledge_work` suites): single-stream speculative decoding draft-depth sweep (all engine-supported `N` plus adaptive/default), reporting decode tok/s and acceptance rate per suite.
3. **LIL Bench** ([`local-inference-lab/llm-inference-bench`](https://github.com/local-inference-lab/llm-inference-bench), `python3 -m lil_bench run --profile standard --no-upload`): sustained `concurrency × context` throughput matrix (`c = 1, 8, 16` × `0K, 64K, 128K`, 30 s/cell, loop guard on), `32K`/`128K` sustained cold prefill with server Prometheus validation, and NVML clock/throttle telemetry.

## 2. Report structure (in this order)

1. **H1**: `<Model> on <Hardware>: <Engine A> vs <Engine B>`. Plain text only: no versions, SHAs, or backticks.
2. **Setup line**: one concise line (≤ 40 words) with model, hardware, engine short versions, and date:
   `> **Model** … · **Hardware** … · **Engines** … · **Measured** YYYY-MM-DD`
   Never pack 40-char SHAs, OS build strings, or layer counts into this line; put pinned SHAs and full launch flags inside `<details>` in the setup section. Do not use a table with an empty header row; it renders as a blank bar.
3. **`## TL;DR`**:
   - The headline chart, as a link to itself: `[![<takeaway as alt text>](charts/headline.png)](charts/headline.png)`
   - 2–4 one-sentence bullets (≤ 25 words each) in the form **Need X?** → config, the number that matters, and its cost. Include any tuned sweep winner (e.g., `N=2`) if it beats the default arm.
   - One at-a-glance table, at most 10 rows: `Dimension | Best | Measured | Runner-up`.
4. **`## Contents`**: a numbered list of anchor links to the numbered sections.
5. **Numbered sections** (`## 1. Bottom line`, `## 2. Environment and pinned artifacts`, …). Put setup and methodology in section 2, not above the TL;DR.
6. **Last section: `## N. Reproducibility`**, linking scripts, `results/summary_tables.json`, and `charts/` with relative paths.

## 3. Writing rules

- **Numbers are plain text**: `328 tok/s`, `45/60 (75%)`, `2.3×`, `c=8`. Use backticks **only** for identifiers you could paste into a terminal or config: flags (`--fast`), env vars (`HIBANA_SSD=1`), versions (`v1.3.8`), SHAs, model repo IDs, file names. Boxing every number makes tables unreadable.
- **Always give units.** Say which direction is better whenever it isn't obvious ("lower is better").
- **Scope every claim to the bucket it came from.** A speedup or throughput number belongs to one concurrency level, prompt length, or profile: write "2.3× at c=8", "3,745 tok/s at 64K", "2.05× at c=1". Never attach a single multiplier to a range, and never carry a peak value into a row labeled with a different bucket.
- **Headings are plain words.** No backticks, `&`, `->`, `×`, or parentheses with symbols. Anchors are generated the same way on GitHub and kramdown-GFM only for plain words: `## 4. Decode throughput and latency` → `#4-decode-throughput-and-latency`.
- **Every number traces to `results/`.** If a figure comes from a derived file, name the file next to the table.
- **Quote the tool's own verdict label when one exists.** If a gate, scorer, or harness emits `pass` / `fail` / `undecided`, say so in the report, even when your reading differs. Never replace a tool's verdict with a softer word of your own.
- **No duplicate tables.** The TL;DR table summarizes; the sections hold the full sweeps. Don't repeat a full table elsewhere.
- **Keep prose tight (enforced by `scripts/lint_report.py`).** Let tables and charts carry the numbers; write plain paragraphs instead of bold-label bullet walls.
  - TL;DR bullets: ≤ 25 words, one sentence, one primary number.
  - Body bullets: ≤ 35 words; use bullets for recommendations and caveats only (≤ 4 bold-label bullets outside TL;DR). If deleting a bullet loses no recommendation, caveat, or mechanism, cut it — never echo table rows.
  - No bold numbers in prose (`58.3 tok/s`, not `**58.3 tok/s**`), no em dashes (` — `), no nested parentheses, no semicolons inside table cells, and at most one bold winner per table column.
  - Never mix incomparable metric families (e.g. prefill %, decode %, TTFT %) in one delta column; split A/B tables by metric family.
  - Ban filler/verdict words (`proving`, `highlighting`, `underscoring`, `cleanly`, `seamless`, `robust`, `dramatic`, `not just X, but Y`).
  - **Separate observed fact from hypothesis.** State mechanisms as `may` or `[INFERENCE]` unless a profiler or controlled ablation proved them.
- **State caveats once.** Explain an engine quirk (e.g., SSE chunking, non-tunable draft depth) once in the section where it matters instead of repeating it.
- **Tuck secondary detail into `<details markdown="1">`.** Put full CLI flags, pinned 40-char SHAs, raw counting formulas, and secondary/duplicate chart panels inside `<details markdown="1"><summary>…</summary></details>` so the main scroll stays crisp. Never leave unescaped `<placeholder>` angle brackets inside `<details>` (Kramdown treats them as unclosed HTML tags and swallows everything after `</details>`).
- **Match labels to the actual counter.** Never label loaded-weight memory as `RSS` (or vice versa); quote the exact log or API metric name.
- **Links are relative** (`charts/x.png`, `results/y.json`, `../other-bench/REPORT.md`). Never use `file://`, absolute paths, or `github.com/.../blob/...` links to files in this repo. Pages rewrites `.md` → `.html` automatically.

## 4. Charts

All charts come from `scripts/make_charts.py` (plus optional companion scripts such as `scripts/export_specbench_*.py` when rendering with `merveenoyan/specbench`), reading only `results/` and writing `charts/*.png` plus `results/summary_tables.json`. Re-running `make_charts.py` on unchanged results must reproduce `summary_tables.json` byte for byte; list any companion script's exact run order in the Reproducibility section.

**Never stack duplicate charts inline.** Do not embed both a multi-panel dashboard and its constituent standalone panels back-to-back in the main flow; keep one primary view inline and place secondary views in `<details>`.

### Speculative decoding & cross-host overlay charts

- When engines expose a draft-token or block-size knob, run a multi-point sweep (e.g., `N = 0, 1, 2, 3, 4, 6`) so the true peak-and-falloff curve is visible; credit [`merveenoyan/specbench`](https://github.com/merveenoyan/specbench) whenever its suites or `speculation_benchmark.visualize` are used. Note: wrap upstream `_save_single_chart` with `bbox_inches="tight"` when wide legends clip the fixed canvas.
- For cross-host or cross-engine sweep comparisons, generate a **single-panel overlay chart** on shared axes (reference: `qwen4-35b-a3b-spark-vs-m5u/scripts/export_specbench_sweeps.py`) using SpecBench's light card aesthetic (`#F4F6FA` canvas, `#FFFFFF` card, `#E2E8F0` border): color = suite, solid + filled circles vs dashed + hollow rings = host/engine (comparing each host's best swept speculator, plus matched-drafter if informative), dashed `N=0` baselines with repelled `base` tags, right-side endpoint `val (×)` labels, concentric rings on both peaks, and a vertical double-headed arrow with a callout pill (`Peak diff: +X tok/s (+Y% / Z×)`).

**Required:** `charts/headline.png`. One figure with at most two panels that answers the benchmark's main question at a glance (for example, decode throughput at 1/4/8 streams beside the quality score). The TL;DR embeds it, and the index shows it.

**Optional:** `charts/social.png`, the link-preview card for X and Open Graph. Exactly 2400×1256 px (`figsize=(12.0, 6.28)`, `dpi=200`, no `bbox_inches="tight"`), at most six big numbers, each labeled with its bucket, fonts ≥ 11.5 pt. It may use a light non-white page and dark panels, and third-party marks only from `assets/img/`. Register it under `defaults:` in `_config.yml` (and point the `README.md` entry at the latest benchmark's card). It is not embedded in the report.

Matplotlib rules (the reference implementation is `qwen38-flash-next-spark/scripts/make_charts.py`):

| Rule | Value | Why |
|---|---|---|
| Layout engine | `plt.subplots(..., layout="constrained")`; no `tight_layout` or manual `rect` | Removes dead space and prevents overlaps |
| Figure width | ≤ 13.5 in (headline ≈ 12.5 in) | The site column is about 1150 px; wider figures shrink text below legibility |
| DPI | `savefig(..., dpi=180, bbox_inches="tight")` | Sharp on HiDPI, files stay under 300 KiB |
| Base fonts | `font.size` 11, titles 12.5 bold, ticks 10, legend 9.5, suptitle 14.5 | Readable at the rendered width |
| Annotation fonts | ≥ 7.5 pt; rotate 90° on dense bars | Below 7.5 pt the numbers are unreadable on the page |
| Shared legend | `fig.legend(..., loc="outside lower center")` | `outside upper center` collides with `suptitle` |
| Panel titles | ≤ about 40 characters per line, at most 2 lines | Longer titles collide with neighbouring panels |
| Crowded x labels | `rotation=35, ha="right", rotation_mode="anchor"` and single-line labels | Two-line labels overlap at 6+ groups |
| Colors and order | Define once (`ARMS_ORDER`) and reuse; the same config gets the same color in every chart | Readers learn the palette once |
| Values | Annotate bar values; put units on every axis label | Charts must stand alone when shared |
| Background | White, no dark themes | Pages and GitHub both render on white |

**Verify every chart before committing.** Open each PNG and check for overlapping text, clipped labels, legends covering data, and titles hitting each other. Fix the code, not the PNG.

## 5. Sanitization (public repo)

Before committing, `results/`, logs, and reports must not contain:

- LAN or VPN IPs, hostnames, or MAC/serial numbers. Use the aliases `spark-1`, `spark-2`, ….
- Usernames or home paths (`/home/<user>`, `/Users/<user>`). Use `/srv/bench/...`.
- Internal service, product, or tool names that are not part of the comparison. Use `<service>`, or describe them generically.
- Tokens, keys, or auth headers.

Check with:

```bash
rg -n -g '!*.png' -g '!**/tokenizer.json' \
  '192\.168\.|10\.[0-9]+\.[0-9]+\.|172\.(1[6-9]|2[0-9]|3[01])\.|/home/|/Users/|hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{16,}|ghp_|BEGIN [A-Z ]*PRIVATE KEY' .
```

Zero hits is the bar. Sanitizing must not change measurements or hashes: rewrite paths and names only, and re-validate JSON with `jq empty`.

## 6. Publishing checklist

1. `python scripts/make_charts.py` (and any companion `export_specbench_*.py`), then open every PNG to verify zero overlaps or clipping.
2. Run `python3 scripts/lint_report.py <slug>/REPORT.md` (zero issues) and check that every relative link and `#N-plain-words` H2 anchor in `REPORT.md` resolves cleanly, with no backticks around plain numbers and no duplicate inline chart stacks.
3. Run `jq empty` on every file in `results/*.json`, and run the sanitization grep: zero hits outside `AGENTS.md`.
4. Update the root `README.md` (Latest + table row).
5. Commit: one commit per benchmark, never `.venv/`, no files > 5 MB (raw logs > 5 MB get trimmed or summarized).
6. Push, then confirm the Pages build is `built` for your commit:
   `gh api repos/BlivionIaG/benchmarks/pages/builds/latest --jq '{status,commit}'`
7. Open the live report and look at the first screen: title, setup line, headline chart, and TL;DR must all be visible without scrolling past anything else.

## 7. Licensing

Code under `*/scripts/` is MIT (`LICENSE`). Reports, charts, datasets, and results are CC BY 4.0 (`LICENSE-CC-BY-4.0`). Keep `LICENSE` as the canonical MIT text so GitHub keeps detecting it. Scope notes belong in `README.md`, not in `LICENSE`.
