#!/usr/bin/env python3
"""Deterministic anti-slop & prose-budget linter for benchmark REPORT.md files.

Enforces benchmarks/AGENTS.md §2-§3 so benchmark reports stay concise,
scannable, and free of AI-writing boilerplate.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

BANNED_WORDS_RE = re.compile(
    r"\b(?:proving|highlighting|underscoring|demonstrating|showcasing|"
    r"reflecting|validating|cleanly|seamless|seamlessly|robust|comfortable|"
    r"substantial|substantially|dramatic|dramatically|pivotal|enduring|"
    r"notably|importantly|moreover|furthermore)\b",
    re.IGNORECASE,
)
BANNED_PHRASES_RE = re.compile(
    r"(?:not\s+(?:just|only)\b.{1,60}\bbut\b|rather\s+than\s+simply\b|"
    r"it\s+isn'?t\s+.{1,40},\s+it'?s\b|the\s+data\s+(?:tells|shows)\s+us\b)",
    re.IGNORECASE,
)
BOLD_NUM_RE = re.compile(r"\*\*[+\-]?[\d,.]+(?:\s*(?:tok/s|ms|s|GiB|GB|%|×|x|K|M))?\*\*")
EM_DASH_PROSE_RE = re.compile(r"\s—\s")
BOLD_LABEL_BULLET_RE = re.compile(r"^- \*\*[^*]+\*\*[:.]?\s+")
SOURCE_VIA_RE = re.compile(r"Source:\s+`[^`]+`\s+via\s+`[^`]+`")


def strip_code_and_details(lines: list[str]) -> list[tuple[int, str, str]]:
    """Return (lineno, section_h2, line) skipping fenced code blocks and <details>."""
    out: list[tuple[int, str, str]] = []
    in_code = False
    in_details = False
    section = ""
    for idx, raw in enumerate(lines, 1):
        s = raw.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if s.startswith("<details"):
            in_details = True
            continue
        if s.startswith("</details"):
            in_details = False
            continue
        if in_details:
            continue
        if s.startswith("## "):
            section = s[3:].strip()
        out.append((idx, section, raw))
    return out


def word_count(text: str) -> int:
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    clean = re.sub(r"[`*_]", "", clean)
    return len(re.findall(r"\S+", clean))


def has_nested_parens(text: str) -> bool:
    # Strip markdown links [label](url) first
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    depth = 0
    for ch in clean:
        if ch == "(":
            depth += 1
            if depth >= 2:
                return True
        elif ch == ")":
            depth = max(0, depth - 1)
    return False


def lint_file(path: Path) -> list[str]:
    issues: list[str] = []
    lines = path.read_text().splitlines()
    visible = strip_code_and_details(lines)

    bold_label_bullets = 0
    non_tldr_bold_label_bullets = 0
    source_via_count = 0
    prose_words = 0
    prose_bold_spans = 0

    for idx, section, raw in visible:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("[![") or s == "---" or s.startswith("> "):
            continue

        is_table = s.startswith("|")
        is_bullet = s.startswith("- ")

        if is_table:
            if set(s.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                continue
            cells = [c.strip() for c in s.strip("|").split("|")]
            for c in cells:
                if ";" in c:
                    issues.append(f"{path}:{idx}: semicolon inside table cell (split into columns/rows): {c[:70]}")
            bold_cells = sum(1 for c in cells if "**" in c)
            if len(cells) >= 3 and bold_cells >= 3 and not s.startswith("| **"):
                issues.append(f"{path}:{idx}: bold inflation in table row ({bold_cells}/{len(cells)} cells bold)")
            continue

        # Prose & bullet checks
        if SOURCE_VIA_RE.search(s):
            source_via_count += 1

        if BANNED_WORDS_RE.search(s):
            hits = sorted({m.group(0) for m in BANNED_WORDS_RE.finditer(s)})
            issues.append(f"{path}:{idx}: banned filler/verdict word(s) {hits}")

        if BANNED_PHRASES_RE.search(s):
            issues.append(f"{path}:{idx}: banned rhetorical pattern: {s[:80]}")

        if BOLD_NUM_RE.search(s):
            issues.append(f"{path}:{idx}: bold number in prose (use plain text): {BOLD_NUM_RE.search(s).group(0)}")

        if EM_DASH_PROSE_RE.search(s):
            issues.append(f"{path}:{idx}: em dash in prose (use comma, colon, or two sentences)")

        if has_nested_parens(s):
            issues.append(f"{path}:{idx}: nested parentheses in prose: {s[:80]}")

        wc = word_count(s)
        prose_words += wc
        prose_bold_spans += len(re.findall(r"\*\*[^*]+\*\*", s))

        if is_bullet:
            if section.lower() == "tl;dr" and wc > 28:
                issues.append(f"{path}:{idx}: TL;DR bullet is {wc} words (limit <= 25)")
            elif wc > 40:
                issues.append(f"{path}:{idx}: bullet is {wc} words (limit <= 35; use a paragraph)")
            if BOLD_LABEL_BULLET_RE.match(s):
                bold_label_bullets += 1
                if section.lower() != "tl;dr":
                    non_tldr_bold_label_bullets += 1

    if non_tldr_bold_label_bullets > 4:
        issues.append(
            f"{path}: {non_tldr_bold_label_bullets} bold-label bullets outside TL;DR "
            f"(limit <= 4; convert narrative facts to plain paragraphs)"
        )
    if source_via_count > 1:
        issues.append(f"{path}: repeated 'Source: X via Y' boilerplate ({source_via_count} times; cite Data once per section)")
    if prose_words > 200 and prose_bold_spans > max(6, prose_words // 120):
        issues.append(
            f"{path}: high bold density in prose ({prose_bold_spans} bold spans across {prose_words} words)"
        )

    return issues


def main() -> int:
    targets = [Path(a) for a in sys.argv[1:]]
    if not targets:
        root = Path(__file__).resolve().parent.parent
        targets = sorted(root.glob("*/REPORT.md"))
    all_issues: list[str] = []
    for p in targets:
        issues = lint_file(p)
        for line in issues:
            print(line)
        all_issues.extend(issues)
    if all_issues:
        print(f"\nlint_report: FAIL ({len(all_issues)} issues across {len(targets)} file(s))", file=sys.stderr)
        return 1
    print(f"lint_report: OK ({len(targets)} file(s) clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
