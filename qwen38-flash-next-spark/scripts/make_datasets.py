#!/usr/bin/env python3
"""Generate frozen text, long-context, agentic, PPL/KLD, task, and vision datasets."""
from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"
IMGS = ROOT / "images"
TOK = Tokenizer.from_file(str(DATA / "tokenizer.json"))


def rel(path: Path) -> str:
    """Repo-relative path so committed datasets stay portable across checkouts."""
    return path.relative_to(ROOT).as_posix()


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def enc(text: str) -> list[int]:
    return TOK.encode(text, add_special_tokens=False).ids


def dec(ids: list[int]) -> str:
    return TOK.decode(ids, skip_special_tokens=False)


def build_exact_token_text(seed_idx: int, target_tokens: int) -> tuple[str, list[int]]:
    rng = random.Random(10_000 + seed_idx)
    topics = [
        "def dispatch_block(tile_id: int, rank: int, stride: int) -> int:\n    acc = (tile_id * 131 + rank) ^ stride\n    for step in range(16):\n        acc = (acc * 33 + step) & 0xFFFFFFFF\n    return acc\n",
        "In heterogeneous cluster scheduling, prefill passes amortize weight reads across wider batches while decode loops remain bandwidth-bound across expert shards.\n",
        "Check invariant sigma_k = sum_{j=0}^{k-1} w_{k,j} * h_j + beta_k ensuring bounded spectral radius below 0.995 under mixed precision.\n",
        "SELECT node_id, AVG(ttft_ms), PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY itl_ms) FROM spark_runs WHERE concurrency = 8 GROUP BY node_id;\n",
    ]
    header = f"[SESSION_SALT_{seed_idx:04d}_{rng.randrange(10**9):09d}] Technical analysis log:\n"
    chunks = [header]
    approx_toks = len(enc(header))
    seg_idx = 1
    while approx_toks < target_tokens + 128:
        seg = f"## Segment {seg_idx} (key={rng.randrange(10**6):06d})\n" + rng.choice(topics)
        chunks.append(seg)
        approx_toks += len(enc(seg))
        seg_idx += 1
    ids = enc("".join(chunks))[:target_tokens]
    text = dec(ids)
    return text, enc(text)


def generate_images() -> list[dict]:
    IMGS.mkdir(parents=True, exist_ok=True)
    evals = []

    # 1. 512x512 OCR + colors + shapes
    im = Image.new("RGB", (512, 512), (248, 250, 252))
    d = ImageDraw.Draw(im)
    f_big = load_font(28)
    f_med = load_font(22)
    d.rectangle([24, 24, 488, 92], fill=(22, 48, 86))
    d.text((40, 42), "BENCHMARK PANEL 512", fill=(255, 255, 255), font=f_big)
    d.rectangle([32, 120, 232, 230], fill=(210, 48, 48))
    d.text((48, 160), "ALPHA-74", fill=(255, 255, 255), font=f_big)
    d.rectangle([280, 120, 480, 230], fill=(32, 120, 68))
    d.text((296, 160), "BETA-29", fill=(255, 255, 255), font=f_big)
    d.ellipse([60, 270, 200, 410], fill=(37, 99, 235), outline=(15, 23, 42), width=4)
    d.polygon([(380, 270), (290, 410), (470, 410)], fill=(234, 179, 8), outline=(15, 23, 42))
    d.text((40, 445), "CODE: GAMMA-83  |  STATUS: NOMINAL", fill=(15, 23, 42), font=f_med)
    p512 = IMGS / "img_512.png"
    im.save(p512, format="PNG")
    evals.append({
        "id": "vis_512",
        "images": [rel(p512)],
        "width": 512,
        "height": 512,
        "prompt": "Read every code in this image and reply ONLY in JSON with keys red_box, green_box, footer_code, blue_shape.",
        "expected_substrings": ["ALPHA-74", "BETA-29", "GAMMA-83", "circle"],
    })

    # 2. 1024x1024 Bar Chart
    im = Image.new("RGB", (1024, 1024), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f_title = load_font(38)
    f_lbl = load_font(30)
    d.text((80, 50), "Quarterly Throughput Report (Tokens/s)", fill=(15, 23, 42), font=f_title)
    d.line([(120, 860), (940, 860)], fill=(30, 41, 59), width=4)
    d.line([(120, 150), (120, 860)], fill=(30, 41, 59), width=4)
    bars = [("Q1", 142, (59, 130, 246)), ("Q2", 289, (16, 185, 129)), ("Q3", 194, (245, 158, 11)), ("Q4", 356, (239, 68, 68))]
    for idx, (label, val, col) in enumerate(bars):
        x0 = 180 + idx * 185
        x1 = x0 + 120
        top = 860 - int(val * 1.7)
        d.rectangle([x0, top, x1, 860], fill=col, outline=(15, 23, 42), width=3)
        d.text((x0 + 25, top - 45), str(val), fill=(15, 23, 42), font=f_lbl)
        d.text((x0 + 35, 885), label, fill=(15, 23, 42), font=f_lbl)
    p1024 = IMGS / "img_1024.png"
    im.save(p1024, format="PNG")
    evals.append({
        "id": "vis_1024",
        "images": [rel(p1024)],
        "width": 1024,
        "height": 1024,
        "prompt": "Look at the bar chart. What are the exact values of Q1 and Q4, and what is Q4 minus Q1? Answer with exact numbers.",
        "expected_substrings": ["142", "356", "214"],
    })

    # 3. 1920x1080 Code & Terminal Screenshot
    im = Image.new("RGB", (1920, 1080), (17, 24, 39))
    d = ImageDraw.Draw(im)
    f_hdr = load_font(34)
    f_code = load_font(28)
    d.rectangle([0, 0, 1920, 72], fill=(31, 41, 55))
    d.text((36, 18), "allocator.py - Traceback Inspector", fill=(243, 244, 246), font=f_hdr)
    lines = [
        "  38 | def compute_pages(total_bytes: int, page_bytes: int) -> int:",
        "  39 |     if page_bytes < 0:",
        "  40 |         raise ValueError('negative page size')",
        "  41 |     # Bug below when page_bytes == 0",
        "  42 |     return total_bytes // page_bytes",
        "",
        "--- Terminal Output ---",
        "Traceback (most recent call last):",
        '  File "/srv/engine/allocator.py", line 42, in compute_pages',
        "    return total_bytes // page_bytes",
        "ZeroDivisionError: integer division or modulo by zero (divisor=0)",
        "EXIT_CODE=137   TRACE_ID=ERR-9042",
    ]
    for i, line in enumerate(lines):
        col = (248, 113, 113) if ("ZeroDivisionError" in line or "EXIT_CODE" in line) else (209, 213, 219)
        d.text((56, 120 + i * 62), line, fill=col, font=f_code)
    p1080 = IMGS / "img_1920x1080.png"
    im.save(p1080, format="PNG")
    evals.append({
        "id": "vis_1080p",
        "images": [rel(p1080)],
        "width": 1920,
        "height": 1080,
        "prompt": "Read this terminal screenshot. Give the exact filename, line number, exception type, and TRACE_ID.",
        "expected_substrings": ["allocator.py", "42", "ZeroDivisionError", "ERR-9042"],
    })

    # 4. 4 x 1024x1024 Multi-Image Panel QA
    codes = [("Panel 1", "K7-904", (30, 64, 175)), ("Panel 2", "M3-218", (6, 95, 70)),
             ("Panel 3", "P9-551", (146, 64, 14)), ("Panel 4", "R2-670", (107, 33, 168))]
    multi_paths = []
    f_huge = load_font(64)
    for idx, (title, code, bg) in enumerate(codes, 1):
        im = Image.new("RGB", (1024, 1024), bg)
        d = ImageDraw.Draw(im)
        d.rectangle([80, 80, 944, 944], fill=(248, 250, 252), outline=(15, 23, 42), width=8)
        d.text((150, 200), title, fill=(15, 23, 42), font=f_huge)
        d.text((150, 420), f"VERIFY CODE: {code}", fill=bg, font=f_huge)
        d.text((150, 620), f"RECORD INDEX #{idx * 11}", fill=(51, 65, 85), font=f_lbl)
        pm = IMGS / f"img_multi_{idx}.png"
        im.save(pm, format="PNG")
        multi_paths.append(rel(pm))
    evals.append({
        "id": "vis_multi4",
        "images": multi_paths,
        "width": 1024,
        "height": 1024,
        "prompt": "List the exact VERIFY CODE for Panel 1, Panel 2, Panel 3, and Panel 4.",
        "expected_substrings": ["K7-904", "M3-218", "P9-551", "R2-670"],
    })
    return evals


def generate_perf_prompts() -> dict:
    # Base prompts per category (8 distinct prompts so c=8 gets non-identical requests).
    code_prompts = [
        "Write a self-contained Python implementation of a lock-free ring buffer using mmap or bytearray with wrap-around slicing, comprehensive unit tests, and edge-case checks.",
        "Implement a Zig allocator-backed B-tree map supporting insert, range lookup, deletion, and invariant verification without recursion.",
        "Write a FastAPI service in Python with streaming NDJSON responses, token-bucket rate limiting per client key, and graceful shutdown draining.",
        "Implement a CUDA C++ fused RMSNorm + residual addition kernel template supporting vectorized float4 loads, warp shuffle reductions, and bf16 outputs.",
        "Write a multi-threaded Python log aggregator that tails rotated files via inode tracking, parses structured JSON lines, and computes HDR histogram percentiles.",
        "Implement an A* pathfinder on a weighted 2D hex grid in Python with custom heuristic admissibility proof and path reconstruction tests.",
        "Write a pure-Python HTTP/1.1 chunked transfer-encoding parser state machine handling pipelining, trailers, and malformed size errors.",
        "Implement a deterministic Merkle DAG store in Python with content-addressed chunks, diff computation between snapshots, and serialization round-trip tests.",
    ]
    chat_prompts = [
        "Explain the practical differences between Mamba-2/Gated DeltaNet hybrid layers and dense grouped-query attention when serving 128K-token agent sessions on unified memory hardware.",
        "Compare pipeline parallelism vs tensor parallelism over 200 GbE RoCE links for mixture-of-experts models, focusing on collective traffic per prefill vs decode step.",
        "Describe why post-training quantization noise differs between uniform integer groups and 2D trellis / lattice vector quantization on outlier activations.",
        "Walk through the failure modes of prefix caches in tool-calling coding agents when timestamps or dynamic line numbers invalidate early cache blocks.",
        "Summarize best practices for designing reproducible LLM inference benchmarks covering TTFT, ITL percentiles, speculative acceptance, and quality-retention gates.",
        "Explain how speculative decoding verification costs scale from batch size 1 to batch size 8 on memory-bandwidth-bound MoE models.",
        "Contrast BF16 vs FP8 KV caches for long-horizon coding agents with needle-in-a-haystack retrieval past 64K tokens.",
        "Explain how Linux hugepages and NVM Express page-cache prefetching interact when streaming multi-gigabyte lookup tables during prefill.",
    ]
    cold_sizes = [2048, 8192, 32768, 65536, 131072]
    cold_prompts = {}
    for target in cold_sizes:
        text, ids = build_exact_token_text(target, target - 40)  # leave slack for chat template wrapper
        cold_prompts[str(target)] = {
            "target_tokens": target,
            "raw_tokens": len(ids),
            "text": f"Summarize the recurring constants and segment keys present in the following log and give 5 bullet points:\n\n{text}",
        }
    return {"code": code_prompts, "chat": chat_prompts, "cold_prefill": cold_prompts}


def generate_agentic_prompts() -> list[dict]:
    # 8 distinct 6-turn sessions: turn 1 ~8000 raw tokens (system+repo); turns 2..6 append ~3500 tokens of tool output.
    sessions = []
    for s_idx in range(8):
        base_code, _ = build_exact_token_text(200 + s_idx, 7800)
        turns = []
        turns.append({
            "turn": 1,
            "user": (
                f"You are debugging workspace {s_idx}. Review this codebase snapshot carefully and list the top 3 suspicious concurrency issues.\n\n"
                + base_code
            ),
            "max_tokens": 128,
        })
        for t_idx in range(2, 7):
            tool_chunk, _ = build_exact_token_text(300 + s_idx * 10 + t_idx, 3400)
            turns.append({
                "turn": t_idx,
                "user": (
                    f"[tool_output step={t_idx} session={s_idx} exit=0]\n"
                    + tool_chunk
                    + f"\nBased on tool output step {t_idx}, state the exact next diagnostic command and why in <= 80 words."
                ),
                "max_tokens": 128,
            })
        sessions.append({"session_id": s_idx, "turns": turns})
    return sessions


def generate_eval_corpus() -> list[dict]:
    # 4 domains x ~1024 tokens = ~4096 total tokens for exact PPL & KLD scoring.
    seeds = {
        "prose": (
            "In the autumn of 1887, the maritime observatory along the northern estuary published its decadal ledger of tidal anomalies, "
            "noting how barometric troughs preceded spring surges by nearly eleven hours. Harbour pilots relied on the brass tide gauges "
            "mounted beneath the stone breakwater, recording both crest height and slack-water drift in linen-bound notebooks.\n\n"
        ),
        "code": (
            "def sparse_block_select(scores: list[float], block_size: int, keep_blocks: int) -> list[int]:\n"
            "    blocks = []\n"
            "    for start in range(0, len(scores), block_size):\n"
            "        chunk = scores[start:start + block_size]\n"
            "        blocks.append((max(chunk), start // block_size))\n"
            "    blocks.sort(key=lambda item: (-item[0], item[1]))\n"
            "    return sorted(idx for _, idx in blocks[:keep_blocks])\n\n"
        ),
        "math": (
            "Let x in R^d be normalized by RMSNorm: y_i = w_i * x_i / sqrt((1/d) sum_{j=1}^d x_j^2 + eps). "
            "For any two adjacent quantization cells separated by step Delta = 2^e * h, the expected squared rounding error "
            "under uniform dither is Delta^2 / 12, yielding SNR = 10 log10(12 * var(x) / Delta^2) decibels.\n\n"
        ),
        "docs": (
            "Server configuration reference: --context sets the maximum sequence capacity per active lane, whereas --parallel reserves "
            "independent decode slots and recurrent state arenas up front. Enabling prefix caching pins completed 64-token blocks in "
            "device memory before spilling cold blocks to the local NVMe store.\n\n"
        ),
    }
    docs = []
    for i, (domain, unit) in enumerate(seeds.items()):
        text_parts = [f"### Domain: {domain}\n"]
        k = 0
        while len(enc("".join(text_parts))) < 1050:
            text_parts.append(f"[{domain}:{k}] " + unit)
            k += 1
        ids = enc("".join(text_parts))[:1024]
        text = dec(ids)
        ids = enc(text)[:1024]
        text = dec(ids)
        docs.append({"id": f"ppl_{domain}", "domain": domain, "text": text, "token_ids": enc(text)})
    return docs


def generate_eval_tasks() -> list[dict]:
    tasks = []
    # 25 deterministic math problems
    rng = random.Random(20261204)
    for i in range(25):
        a = rng.randint(17, 199)
        b = rng.randint(13, 97)
        c = rng.randint(5, 49)
        mode = i % 3
        if mode == 0:
            ans = a * b + c
            q = f"Compute ({a} * {b}) + {c}. End your answer with 'FINAL_ANSWER: <number>'."
        elif mode == 1:
            ans = a * b - c * 3
            q = f"A warehouse has {a} crates with {b} widgets each, and ships {c} packs of 3 widgets. How many widgets remain? End with 'FINAL_ANSWER: <number>'."
        else:
            ans = (a + b) * c
            q = f"Compute ({a} + {b}) * {c}. End your answer with 'FINAL_ANSWER: <number>'."
        tasks.append({"id": f"math_{i:02d}", "category": "math", "prompt": q, "answer": str(ans)})

    # 20 deterministic code/trace evaluation tasks
    for i in range(20):
        x0 = rng.randint(2, 15)
        n_iters = rng.randint(4, 9)
        val = x0
        for step in range(n_iters):
            val = (val * 3 + (step % 4)) ^ 7
        code = (
            f"val = {x0}\n"
            f"for step in range({n_iters}):\n"
            f"    val = (val * 3 + (step % 4)) ^ 7\n"
        )
        tasks.append({
            "id": f"code_{i:02d}",
            "category": "code",
            "prompt": f"Execute this Python snippet mentally and give the exact final integer value of `val`.\n```python\n{code}```\nEnd with 'FINAL_ANSWER: <number>'.",
            "answer": str(val),
        })

    # 15 deterministic structured/logic tasks
    items = [
        ("Sort the integers [41, 7, 92, 18, 7, 53] in strictly descending order (deduplicated). End with 'FINAL_ANSWER: [..]'.", "[92, 53, 41, 18, 7]"),
        ("What is the 12th Fibonacci number starting with F(1)=1, F(2)=1? End with 'FINAL_ANSWER: <number>'.", "144"),
        ("Convert decimal 245 to uppercase hexadecimal without 0x prefix. End with 'FINAL_ANSWER: <hex>'.", "F5"),
        ("In a binary tree of height 4 (root at height 0), what is the maximum number of leaf nodes? End with 'FINAL_ANSWER: <number>'.", "16"),
        ("Evaluate boolean expression: (True and not False) or (False and True). Answer True or False after 'FINAL_ANSWER: '.", "True"),
        ("How many prime numbers lie strictly between 20 and 50? End with 'FINAL_ANSWER: <number>'.", "7"),
        ("If a KV block holds 28 KiB per token and 1000 tokens are active, how many KiB is that? End with 'FINAL_ANSWER: <number>'.", "28000"),
        ("Compute 1024 // 17 + (1024 % 17). End with 'FINAL_ANSWER: <number>'.", "64"),
        ("What is the GCD of 252 and 198? End with 'FINAL_ANSWER: <number>'.", "18"),
        ("Reverse the word 'SPECULATIVE' and give only uppercase letters after 'FINAL_ANSWER: '.", "EVITALUCEPS"),
        ("If 8 workers take 6 hours at constant rate, how many hours do 3 workers take? End with 'FINAL_ANSWER: <number>'.", "16"),
        ("Find the remainder when 7^3 is divided by 11. End with 'FINAL_ANSWER: <number>'.", "2"),
        ("How many edges does a complete undirected graph K_9 have? End with 'FINAL_ANSWER: <number>'.", "36"),
        ("Sum the first 15 positive odd integers. End with 'FINAL_ANSWER: <number>'.", "225"),
        ("In IEEE-754 binary32 (float32), how many explicit fraction/mantissa bits exist (not counting implicit leading 1)? End with 'FINAL_ANSWER: <number>'.", "23"),
    ]
    for i, (prompt, ans) in enumerate(items):
        tasks.append({"id": f"logic_{i:02d}", "category": "logic", "prompt": prompt, "answer": ans})
    return tasks


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    vis = generate_images()
    perf = generate_perf_prompts()
    agentic = generate_agentic_prompts()
    corpus = generate_eval_corpus()
    tasks = generate_eval_tasks()

    (DATA / "eval_vision.json").write_text(json.dumps(vis, indent=2))
    (DATA / "prompts_perf.json").write_text(json.dumps(perf, indent=2))
    (DATA / "prompts_agentic.json").write_text(json.dumps(agentic, indent=2))
    (DATA / "eval_corpus.json").write_text(json.dumps(corpus, indent=2))
    (DATA / "eval_tasks.json").write_text(json.dumps(tasks, indent=2))
    print(f"Generated datasets: vision={len(vis)}, cold={list(perf['cold_prefill'].keys())}, agentic={len(agentic)}, corpus_tokens={sum(len(d['token_ids']) for d in corpus)}, tasks={len(tasks)}")


if __name__ == "__main__":
    main()
