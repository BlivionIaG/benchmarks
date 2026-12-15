# Qwen3.8-Flash-Next UD-Q4_K_XL on one W7800 48GB: Strata RDNA3 at MTP-4

> Model `unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q4_K_XL (176.9B MoE) · Hardware 1× Radeon Pro W7800 48GB (gfx1100), EPYC 7K62, 504GB RAM · Engine Strata RDNA3, single GPU, MTP-4, int8 KV, 262,144-token window · Measured 2026-12-14 on par1-cs25

## TL;DR

[![headline](charts/headline.png)](charts/headline.png)

- 83.8 tok/s decode at c=1 on 1K prompts, ITL p95 34 ms throughout; BetterBench 0.6.1 weighted combined decode 76.9 tok/s.
- Cold prefill holds 2,071 tok/s at 32K and 2,025 tok/s at 128K, so a 128K prompt reaches first token in 64.7 s.
- 259,966-token prompt accepted at c=1, and 8 x 47,973 tokens accepted concurrently, every cell clean.
- Task suite 44/60. Every c>1 row queues behind one decode slot; four slots were tested and do not fit this card.

## Contents

1. [Bottom line](#1-bottom-line)
2. [Environment and pinned artifacts](#2-environment-and-pinned-artifacts)
3. [Decode throughput and latency](#3-decode-throughput-and-latency)
4. [Cold prefill scaling](#4-cold-prefill-scaling)
5. [Long context](#5-long-context)
6. [Agentic multi-turn sessions](#6-agentic-multi-turn-sessions)
7. [Vision and task quality](#7-vision-and-task-quality)
8. [Not measured in this entry](#8-not-measured-in-this-entry)
9. [Reproducibility](#9-reproducibility)

## 1. Bottom line

One 48GB RDNA3 card serves a 176.9B-parameter MoE model at 68 to 89 tok/s decode, weighted across BetterBench's eight categories at 76.9 tok/s, with a 128K prompt inside the 34 ms ITL band that interactive use needs. Prefill is the constraint, not decode: 2,071 tok/s at 32K and 2,025 tok/s at 128K put a 32K agentic session at 15.8 s to first token and a 128K one at 64.7 s. Aggregate throughput does not rise with concurrency, and that is a memory-budget fact on this card: no batching was enabled in the matrix, and the four-slot configurations that were then tested collapse because each slot needs its own session and verify VRAM.

| Dimension | Value | Cell |
|---|---:|---|
| Peak decode, per stream | 90.9 tok/s | code, T0.0, c=4 |
| Decode at c=1 | 83.8 tok/s | chat, T0.0 |
| BetterBench weighted decode | 76.9 tok/s | 8 categories, 20 runs each |
| BetterBench prefill | 2,110 tok/s | 47,092-token prompt |
| Prefill at 128K | 2,025 tok/s | cold, unique prompt |
| Longest accepted prompt | 259,966 tokens | c=1 |
| Largest concurrent prompt batch | 8 x 47,973 tokens | c=8 |
| Task suite | 44/60 | math, logic, code |

## 2. Environment and pinned artifacts

| Component | Pin |
|---|---|
| Model | `unsloth/Qwen3.8-Flash-Next-GGUF`, revision `39e6e4a8`, UD-Q4_K_XL 4 shards, 111.33 GB |
| Shard hashes | `44481862` (1), `3f342f1c` (2), `56758f40` (3), `753bda48` (4) |
| Engine | Strata RDNA3, `setup.sh --build` pin, TheRock 7.10 wheels, gfx110X target |
| Expert pack | `experts.bin` 71.73 GiB, `dense.bin` 1.39 GiB, 48 layers |
| Draft head | MTP from `Qwen/Qwen3.8-Flash-Next` revision `de4b8e4d`, packed to `mtp/rt` |
| Launch | `--ple-io ram --prefill auto:32768 --kv int8 --kv-resident 262144 --spec 4 --conversation-cache-mib 8192 --vision` |
| Card | HIP 8, PCI `03:00.0`, 48GB, 90.3 % expert-cache hit reported at smoke |

![where the weights live](charts/setup_diagram.png)

## 3. Decode throughput and latency

256 output tokens per request, three repeats, medians. Prompts are salted per repeat so the prefix cache does not flatter TTFT.

| Cell | Aggregate tok/s | Per stream tok/s | TTFT ms | ITL p95 ms |
|---|---:|---:|---:|---:|
| chat T0.0 c=1 | 83.8 | 83.8 | 464 | 34.2 |
| chat T0.0 c=2 | 78.7 | 85.0 | 1,840 | 33.7 |
| chat T0.0 c=4 | 74.2 | 81.5 | 5,007 | 33.9 |
| chat T0.7 c=1 | 80.0 | 80.0 | 125 | 34.0 |
| chat T0.7 c=2 | 77.5 | 80.7 | 1,829 | 33.9 |
| chat T0.7 c=4 | 70.4 | 76.8 | 5,435 | 34.0 |
| code T0.0 c=1 | 82.5 | 82.5 | 405 | 33.4 |
| code T0.0 c=2 | 80.0 | 84.8 | 1,865 | 34.2 |
| code T0.0 c=4 | 82.5 | 90.9 | 5,046 | 34.7 |
| code T0.7 c=1 | 75.4 | 75.4 | 124 | 34.1 |
| code T0.7 c=2 | 78.4 | 80.1 | 1,903 | 34.1 |
| code T0.7 c=4 | 78.8 | 88.2 | 5,408 | 35.1 |

![decode by concurrency](charts/decode_throughput_concurrency.png)

The table above is the salted-prompt matrix. BetterBench 0.6.1, 3 warmup plus 20 measured runs per category, reproduces the order of magnitude and adds the categories the matrix does not cover:

| Category | Decode tok/s | TTFT ms |
|---|---:|---:|
| chat | 68.6 | 547 |
| code | 74.2 | 539 |
| file_edit | 83.0 | 573 |
| json | 89.0 | 537 |
| math | 86.8 | 523 |
| prose | 70.8 | 499 |
| reasoning | 68.4 | 523 |
| summarization | 86.9 | 557 |

Weighted combined (code 0.30, reasoning 0.20, prose 0.15, json 0.15, file_edit 0.10, summarization 0.10): 76.9 tok/s.

Concurrency, measured with BetterBench's 48-request ladder and with bench_http's salted prompts, does not scale on this configuration:

| Parallel requests | Aggregate tok/s | Requests ok | Wall s |
|---:|---:|---:|---:|
| 1 | 69.3 | 48/48 | 277.6 |
| 2 | 68.6 | 48/48 | 274.5 |
| 4 | 68.7 | 48/48 | 280.3 |
| 8 | 68.1 | 48/48 | 285.5 |

A flat curve at this shape is diagnostic: the engine was started without `--batch`/`--slots` (server `--parallel` unset), so one decode slot serves all requests and the rest queue. The 74.2 tok/s "c=4 aggregate" row in the matrix is therefore the same single slot under load, not four streams sharing the card.

Four slots were then tested directly, twice, and they do not fit this card. With `--parallel 4 --batch-mtp` and full KV residency the engine ran out of VRAM at load (330 MiB free) and collapsed at c=4. With `--kv-grow`, which allocates K/V only for the cells requests reach, the c=4 cells still collapse:

| Cell, grow mode | Aggregate tok/s | Per stream | TTFT |
|---|---:|---:|---:|
| chat c=1 / c=2 / c=4 | 73.0 / 69.1 / 0.4 | 73.0 / 36.9 / 0.1 | 0.66 s / 0.58 s / 23.1 s |
| code c=1 / c=2 / c=4 | 68.9 / 71.4 / 0.3 | 68.9 / 38.5 / 0.1 | 0.66 s / 0.53 s / 23.0 s |

![one slot versus four slots](charts/batching_slots.png)

The mechanism is in the engine's own flags: each batch slot keeps "VRAM like the main one" and `--batch-mtp` needs VRAM per slot for its verify window, while a 262,144-cell context with `--kv-resident` at the maximum is explicitly not streamed. Grow mode moves the K/V cost to request time, and two of its c=1 cells show the bill: 22.1 s and 22.0 s TTFT where the single-slot engine answers in 0.5 s. Two slots do batch honestly (per-stream halves, aggregate holds at about 70 tok/s), but that is latency isolation, not more throughput. One slot stays the right serving shape for this card, and the flat curve above is a memory-budget fact rather than a configuration oversight.

## 4. Cold prefill scaling

Unique prompt per repeat, so every TTFT is a full prefill of the stated length. BetterBench's ladder, on a different corpus and without retained prompt state, lands on the same rates and is the second independent measurement of the slope.

| Prompt tokens | TTFT s | Prefill tok/s |
|---:|---:|---:|
| 2,059 | 1.96 | 1,052 |
| 8,203 | 4.23 | 1,940 |
| 32,780 | 15.83 | 2,071 |
| 65,547 | 31.52 | 2,080 |
| 131,084 | 64.74 | 2,025 |

The 2K row carries one-time kernel warmup and is not a steady-state rate. Between 8K and 128K the rate moves less than 7 %, so prefill scales linearly with prompt length. BetterBench, same box, five rungs:

| Prompt tokens | TTFT s | Prefill tok/s |
|---:|---:|---:|
| 1,562 | 1.44 | 1,084 |
| 5,954 | 3.78 | 1,573 |
| 11,844 | 5.82 | 2,037 |
| 23,635 | 11.32 | 2,090 |
| 47,092 | 22.31 | 2,110 |

![cold prefill](charts/cold_prefill_scaling.png)

## 5. Long context

The checkpoint trains at 262,144 tokens and the engine was launched with that window and `--kv-resident 262144`, so the whole int8 KV cache (about 6.2 GiB) stays in VRAM.

Every row below is from `results/tuned-maxctx.json`, one probe per row, no errors recorded.

| Concurrency | Target per stream | Accepted per stream | Aggregate tokens | Wall s | Aggregate tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 131,072 | 131,038 | 131,038 | 59.9 | 2,187 |
| 1 | 200,000 | 199,966 | 199,966 | 101.0 | 1,980 |
| 1 | 260,000 | 259,966 | 259,966 | 135.7 | 1,915 |
| 4 | 65,536 | 65,505 | 262,020 | 127.2 | 2,060 |
| 4 | 100,000 | 99,970 | 399,880 | 192.9 | 2,072 |
| 8 | 32,768 | 32,733 | 261,864 | 125.4 | 2,088 |
| 8 | 48,000 | 47,973 | 383,784 | 182.5 | 2,103 |

Two readings matter here. The single-request window is effectively the whole 262,144-token cache: 259,966 tokens is 99.2 % of it. And throughput at 384K prompt tokens in flight is the same as at 131K, which is the single-slot signature again, since the prompts are prefilled one at a time behind the same port. RAM stayed flat at 153 to 162 GiB used across all seven probes.

## 6. Agentic multi-turn sessions

Six turns of a growing conversation per request, prefix cache on, temperature 0.

| Concurrency | Wall s | Turn-1 TTFT ms | Turn-1 cache hit | Aggregate decode tok/s |
|---:|---:|---:|---:|---:|
| 1 | 28.0 | 6,546 | 0 % | 90.8 |
| 2 | 47.6 | 3,571 | 50 % | 32.9 |
| 4 | 91.3 | 4,938 | 50 % | 32.2 |

Turn 1 is a cold prefill of the system and task text; later turns reuse the prefix, which is why per-request decode falls as four sessions share the card.

![agentic sessions](charts/agentic_sessions.png)

## 7. Vision and task quality

| Suite | Result |
|---|---|
| Vision, 4 probes | all pass, 68.4 tok/s on the 512px probe |
| Tasks, math | 25/25 |
| Tasks, logic | 14/15 |
| Tasks, code | 5/20 |
| Tasks, total | 44/60 |

Code tasks reason inside the thinking channel and several exhaust the 1,536-token budget before emitting an answer, so the code score understates arithmetic ability and should not be read as a coding benchmark.

## 8. Not measured in this entry

- Drafter depth (no draft, MTP-2, MTP-4): out of scope by decision, so MTP-4 is the only draft setting measured.
- Batched serving beyond two slots: measured and rejected. Four slots collapse at c=4 under both full residency and `--kv-grow`, with 23 s TTFT, so no batched throughput number is claimed as an improvement.
- Cold-start time to first token after a reboot, and expert-cache behaviour at 262K resident KV.
- Official BetterBench publication: the run was taken with `--dry-run`, so `results/tuned-betterbench.json` and its payload exist locally and were not published.

## 9. Reproducibility

Install and pack:

```bash
cd ~/strata/Strata-rdna3
./setup.sh --setup --build --family unsloth --model UD-Q4_K_XL \
    --data-dir ~/strata/Strata-data --vision cpu
tools/iq_pack.py --experts-bin --gguf ~/strata/Strata-data/models/unsloth-UD-Q4_K_XL \
    --out ~/strata/Strata-data/packs/unsloth-ud-q4_k_xl
```

Serve, through the `strata` launcher that pins the gfx1100 card by KFD topology:

```bash
strata                                   # alias -> ~/strata/strata, port 18220
```

Measurements:

```bash
cd ~/bench-w7800
.venv/bin/python scripts/bench_http.py --url http://127.0.0.1:18220 \
  --arm tuned --model qwen-flash-q4 --conns 1,2,4 --repeats 3 \
  --cold-repeats 2 --suites perf,cold,agentic,vision,tasks \
  --out results/tuned-http.json --ssh-host localhost
.venv/bin/python scripts/bench_maxctx.py --url http://127.0.0.1:18220 \
  --model qwen-flash-q4 --arm tuned --out results/tuned-maxctx.json \
  --c1-tokens 131072,200000,260000
```

BetterBench, pinned 0.6.1, dry-run so nothing was published:

```bash
L80 betterbench --endpoint http://127.0.0.1:18220/v1 --model qwen-flash-q4 \
  --note engine=strata-rdna3 --note hardware="1x W7800 48GB" --note quant=UD-Q4_K_XL \
  --out results/tuned-betterbench.json --payload-out results/tuned-betterbench-payload.json --dry-run
```

Charts come from `scripts/make_charts.py`, which reads `results/*.json` and writes `charts/*.png` plus `results/summary_tables.json`. Raw results: `results/tuned-http.json`, `results/tuned-betterbench.json`, `results/tuned-maxctx.json`.
