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

## 2. Report structure (in this order)

1. **H1**: `<Model> on <Hardware>: <Engine A> vs <Engine B>`. Plain text only: no versions, SHAs, or backticks.
2. **Setup line**: one blockquote with model, hardware, engine versions/SHAs, and date:
   `> **Model** … · **Hardware** … · **Engines** … · **Measured** YYYY-MM-DD`
   Do not use a table with an empty header row; it renders as a blank bar.
3. **`## TL;DR`**:
   - The headline chart, as a link to itself: `[![<takeaway as alt text>](charts/headline.png)](charts/headline.png)`
   - 2–4 bullets in the form **Need X?** → config, the number that matters, and its cost.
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
- **Links are relative** (`charts/x.png`, `results/y.json`, `../other-bench/REPORT.md`). Never use `file://`, absolute paths, or `github.com/.../blob/...` links to files in this repo. Pages rewrites `.md` → `.html` automatically.

## 4. Charts

All charts come from one script, `scripts/make_charts.py`, reading only `results/` and writing `charts/*.png` plus `results/summary_tables.json`. Re-running it on unchanged results must reproduce `summary_tables.json` byte for byte.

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

1. `python scripts/make_charts.py`, then open every PNG.
2. Check that every relative link in `REPORT.md` resolves to an existing file.
3. Run the sanitization grep: zero hits.
4. Update the root `README.md` (Latest + table row).
5. Commit: one commit per benchmark, never `.venv/`, no files > 5 MB (raw logs > 5 MB get trimmed or summarized).
6. Push, then confirm the Pages build is `built` for your commit:
   `gh api repos/BlivionIaG/benchmarks/pages/builds/latest --jq '{status,commit}'`
7. Open the live report and look at the first screen: title, setup line, headline chart, and TL;DR must all be visible without scrolling past anything else.

## 7. Licensing

Code under `*/scripts/` is MIT (`LICENSE`). Reports, charts, datasets, and results are CC BY 4.0 (`LICENSE-CC-BY-4.0`). Keep `LICENSE` as the canonical MIT text so GitHub keeps detecting it. Scope notes belong in `README.md`, not in `LICENSE`.
