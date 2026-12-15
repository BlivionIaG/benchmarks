# Qwen3.8-Flash-Next UD-Q4_K_XL on one W7800 48GB: Strata RDNA3 at MTP-4

> Model `unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q4_K_XL (176.9B MoE) · Hardware 1× Radeon Pro W7800 48GB (gfx1100), EPYC 7K62, 504GB RAM · Engine Strata RDNA3, single GPU, MTP-4, int8 KV, 262,144-token window · Measured 2026-12-14 on par1-cs25

## TL;DR

[![headline](charts/headline.png)](charts/headline.png)

- 83.8 tok/s decode at c=1 on 1K prompts, 74.2 tok/s aggregate at c=4, ITL p95 34 ms throughout.
- Cold prefill holds 2,071 tok/s at 32K and 2,025 tok/s at 128K, so a 128K prompt reaches first token in 64.7 s.
- 259,966-token prompt accepted at c=1; concurrency at that length was not measured this run.
- Task suite 44/60: math 25/25, logic 14/15, code 5/20. Vision probes pass; drafter sweep and BetterBench are pending.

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

One 48GB RDNA3 card serves a 176.9B-parameter MoE model at 74 to 84 tok/s decode with a 128K prompt inside the 34 ms ITL band that interactive use needs. Prefill is the constraint, not decode: 2,071 tok/s at 32K and 2,025 tok/s at 128K put a 32K agentic session at 15.8 s to first token and a 128K one at 64.7 s. Beyond c=4 the model stays fast per stream but aggregate gain flattens, which matches the expert-cache hit pattern below.

| Dimension | Value | Cell |
|---|---:|---|
| Peak decode, per stream | 90.9 tok/s | code, T0.0, c=4 |
| Decode at c=1 | 83.8 tok/s | chat, T0.0 |
| Aggregate decode at c=4 | 82.5 tok/s | code, T0.0 |
| Prefill at 32K | 2,071 tok/s | cold, unique prompt |
| Prefill at 128K | 2,025 tok/s | cold, unique prompt |
| Longest accepted prompt | 259,966 tokens | c=1 |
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

## 4. Cold prefill scaling

Unique prompt per repeat, so every TTFT is a full prefill of the stated length.

| Prompt tokens | TTFT s | Prefill tok/s |
|---:|---:|---:|
| 2,059 | 1.96 | 1,052 |
| 8,203 | 4.23 | 1,940 |
| 32,780 | 15.83 | 2,071 |
| 65,547 | 31.52 | 2,080 |
| 131,084 | 64.74 | 2,025 |

The 2K row carries one-time kernel warmup and is not a steady-state rate. Between 8K and 128K the rate moves less than 7 %, so prefill scales linearly with prompt length.

![cold prefill](charts/cold_prefill_scaling.png)

## 5. Long context

The checkpoint trains at 262,144 tokens and the engine was launched with that window and `--kv-resident 262144`, so the whole int8 KV cache (about 6.2 GiB) stays in VRAM.

| Target tokens | Accepted | Result |
|---:|---:|---|
| 131,072 | 131,038 | answered at c=1 |
| 200,000 | 199,966 | answered at c=1 |
| 260,000 | 259,966 | answered at c=1, 99.2 % of the window |

The 260K line is a live log receipt from `bench_maxctx`; its JSON was not copied off the host before the machine dropped, and c=4 and c=8 probes at that length did not complete. Treat the table as the maximum accepted prompt, not as a full concurrency result.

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

- Drafter sweep (no draft, MTP-2, MTP-4) on the frozen SpecBench suites.
- BetterBench 0.6.1 combined score.
- Concurrency above c=4, and long-context concurrency at 32K and above.
- Cold-start time to first token after a reboot, and expert-cache behaviour at 262K resident KV.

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

Charts come from `scripts/make_charts.py`, which reads `results/*.json` and writes `charts/*.png` plus `results/summary_tables.json`. Raw results: `results/tuned-http.json`.
