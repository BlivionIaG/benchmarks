#!/usr/bin/env python3
"""Freeze deterministic subsets of merveenoyan/specbench suites + parity & cold-prefill payloads."""
from __future__ import annotations

import inspect
import json
import pathlib
import argparse
import textwrap
from pathlib import Path

from speculation_benchmark.config import SuiteSpec
from speculation_benchmark.suites.loaders import load_suite


def make_prefill_payload(target_chars: int, target_tokens_hint: int, sid: str) -> dict:
    # Deterministic concatenation of Python stdlib sources truncated at exact character budget
    chunks = [
        inspect.getsource(textwrap),
        inspect.getsource(argparse),
        inspect.getsource(json),
        inspect.getsource(pathlib),
    ]
    pool = ("\n\n# --- module boundary ---\n\n".join(chunks) * 6)[:target_chars]
    return {
        "sample_id": sid,
        "suite": "prefill",
        "target_tokens_hint": target_tokens_hint,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Summarize the core responsibilities, public APIs, and edge cases handled in "
                    "the following Python standard-library excerpt in five concise bullet points.\n\n"
                    + pool
                ),
            }
        ],
    }


def main() -> None:
    out_path = (
        Path(__file__).resolve().parents[1] / "datasets" / "specbench_frozen.json"
    )

    # Pull deterministic samples using specbench's official suite loaders
    coding_all = load_suite(
        SuiteSpec(name="coding", capability="coding", source="preset:coding", limit=40)
    )
    lcb_all = load_suite(
        SuiteSpec(name="livecodebench", capability="livecodebench", source="preset:livecodebench", limit=40)
    )
    kw_all = load_suite(
        SuiteSpec(name="knowledge-work", capability="knowledge_work", source="preset:knowledge-work", limit=24)
    )

    def _serialize(samples, suite_label, limit, max_chars=96000):
        chosen = []
        for s in sorted(samples, key=lambda x: str(x.sample_id)):
            total_chars = sum(len(str(m.get("content", ""))) for m in s.messages)
            if total_chars > max_chars:
                continue
            chosen.append(
                {
                    "sample_id": s.sample_id,
                    "suite": suite_label,
                    "source_dataset": s.source_dataset,
                    "messages": s.messages,
                    "metadata": s.metadata,
                }
            )
            if len(chosen) >= limit:
                break
        return chosen

    suites = {
        "coding": _serialize(coding_all, "coding", 12),
        "livecodebench": _serialize(lcb_all, "livecodebench", 12),
        "knowledge_work": _serialize(kw_all, "knowledge_work", 8),
    }

    parity = [
        {
            "sample_id": "parity-rust-csv",
            "suite": "parity",
            "messages": [
                {
                    "role": "user",
                    "content": "Write a Rust function that parses a CSV line with quoted fields into a Vec<String>, with unit tests.",
                }
            ],
        },
        {
            "sample_id": "parity-dp-paths",
            "suite": "parity",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain cleanly why dynamic programming solves unique grid paths with obstacles, then write a concise Python implementation.",
                }
            ],
        },
        {
            "sample_id": "parity-sql-cte",
            "suite": "parity",
            "messages": [
                {
                    "role": "user",
                    "content": "Write a PostgreSQL query using a recursive CTE to find the depth of every node in a tree table nodes(id, parent_id).",
                }
            ],
        },
        {
            "sample_id": "parity-essay",
            "suite": "parity",
            "messages": [
                {
                    "role": "user",
                    "content": "Write a 200-word essay on why public libraries matter in modern cities.",
                }
            ],
        },
    ]

    prefill = [
        make_prefill_payload(7500, 2048, "prefill-2k"),
        make_prefill_payload(31000, 8192, "prefill-8k"),
        make_prefill_payload(126000, 32768, "prefill-32k"),
    ]

    bundle = {
        "meta": {
            "source_harness": "merveenoyan/specbench",
            "suites": {k: len(v) for k, v in suites.items()},
            "parity_count": len(parity),
            "prefill_targets": [p["target_tokens_hint"] for p in prefill],
        },
        "parity": parity,
        "suites": suites,
        "prefill": prefill,
    }
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.2f} MiB): {bundle['meta']}")


if __name__ == "__main__":
    main()
