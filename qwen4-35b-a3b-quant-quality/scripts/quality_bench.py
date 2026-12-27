#!/usr/bin/env python3
"""Paired Greedy Task-Quality Benchmark for Qwen4-35B-A3B Quantization Comparison.

Features:
  - Uses exact Qwen4 rendered chat template (`enable_thinking=False`) sent to `/v1/completions`
    so every backend (`hix2 serve`, `llama-server`) sees byte-for-byte identical prompts.
  - Greedy decoding (`temperature=0`, `top_p=1`, `n=1`, `seed=0`).
  - Tracks `finish_reason == "length"` separately as `truncated` (excluded from accuracy,
    retried on resume; >5% truncated in any category flags run UNRELIABLE).
  - Exact deterministic scoring (zero LLM-judge noise):
      * math: exact numeric match (Answer: <num> / \\boxed{} / #### / last number)
      * code: isolated subprocess execution (`python3 -I -S`, limits, timeout, killpg)
      * stem_mcq: exact letter match (A-E)
      * tool_calling: exact JSON schema, function name, argument keys, types (bool!=int), values
      * long_context: exact secret code recall + distractor exclusion check (64K & 128K)
  - Resumable per-checkpoint JSONL (`results_<label>.jsonl`), keyed by `(id, prompt_sha256)`.
  - Paired comparison subcommand (`compare`) with exact McNemar p and flip counts.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from quality_tasks import build_all_tasks, materialize_long_context_prompt


def render_qwen4_prompt(user_text: str, tok=None) -> str:
    """Byte-identical Qwen4 no-think prompt matching tokenizer.apply_chat_template(enable_thinking=False)."""
    if tok is not None:
        return tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


def strip_thinking(text: str) -> str:
    """Drop `<think>...</think>` blocks if a model emits them anyway; strip trailing stop markers."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # If unclosed <think>, keep empty or text after tag only if answer present
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0]
    for tok in ("<|im_end|>", "<|endoftext|>", "<|end|>"):
        cleaned = cleaned.replace(tok, "")
    return cleaned.strip()


# ---------------- Scorers ----------------

def _parse_num(s: str) -> float | None:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if s.endswith("."):
        s = s[:-1]
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def score_math(text: str, expected: int | float) -> tuple[bool, dict[str, Any]]:
    ans_text = strip_thinking(text)
    extracted: str | None = None
    # Priority 1: Answer: <num>
    m_list = list(re.finditer(r"(?i)(?:final\s+)?answer\s*[:=]\s*\$?(-?\d[\d,]*(?:\.\d+)?)", ans_text))
    if m_list:
        extracted = m_list[-1].group(1)
    # Priority 2: \boxed{...}
    if extracted is None:
        bx = list(re.finditer(r"\\boxed\{\s*\$?(-?\d[\d,]*(?:\.\d+)?)", ans_text))
        if bx:
            extracted = bx[-1].group(1)
    # Priority 3: #### <num>
    if extracted is None:
        hs = list(re.finditer(r"####\s*\$?(-?\d[\d,]*(?:\.\d+)?)", ans_text))
        if hs:
            extracted = hs[-1].group(1)
    # Priority 4: last number on last non-empty line
    if extracted is None:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", ans_text)
        if nums:
            extracted = nums[-1]
    val = _parse_num(extracted) if extracted is not None else None
    ok = val is not None and abs(val - float(expected)) <= 1e-6
    return ok, {"extracted": extracted, "parsed": val, "expected": expected}


def score_stem_mcq(text: str, expected: str) -> tuple[bool, dict[str, Any]]:
    ans_text = strip_thinking(text)
    extracted: str | None = None
    m_list = list(re.finditer(r"(?i)(?:final\s+)?answer\s*[:=]\s*(?:\*\*|\()?([A-E])(?:\*\*|\)|\b)", ans_text))
    if m_list:
        extracted = m_list[-1].group(1).upper()
    if extracted is None:
        bx = list(re.finditer(r"\\boxed\{\s*(?:\\text\{)?([A-E])\}?\s*\}", ans_text))
        if bx:
            extracted = bx[-1].group(1).upper()
    if extracted is None:
        lines = [ln.strip() for ln in ans_text.splitlines() if ln.strip()]
        if lines:
            m = re.fullmatch(r"[\(\*`]*([A-E])[\)\*`\.]*", lines[-1])
            if m:
                extracted = m.group(1).upper()
    ok = extracted == expected.upper()
    return ok, {"extracted": extracted, "expected": expected}


def _extract_python_code(text: str) -> str:
    ans_text = strip_thinking(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", ans_text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1]
    # Fallback: if model wrote raw def ... without fence
    if "def " in ans_text:
        idx = ans_text.find("def ")
        return ans_text[idx:]
    return ans_text


def _limit_child() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    except Exception:
        pass
    os.setsid()


def score_code(text: str, tests: str, timeout_s: float = 10.0) -> tuple[bool, dict[str, Any]]:
    code = _extract_python_code(text)
    if not code.strip():
        return False, {"error": "empty_code"}
    script = code + "\n\n" + tests + "\nprint('__HIX2_OK__')\n"
    tmpdir = tempfile.mkdtemp(prefix="qwen4_code_eval_")
    try:
        script_path = Path(tmpdir) / "sol.py"
        script_path.write_text(script, encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-I", "-S", str(script_path)],
            cwd=tmpdir,
            env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            preexec_fn=_limit_child,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.communicate()
            return False, {"error": "timeout"}
        ok = proc.returncode == 0 and "__HIX2_OK__" in stdout
        return ok, {
            "returncode": proc.returncode,
            "stdout_tail": stdout[-200:],
            "stderr_tail": stderr[-300:],
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 1e-9
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_eq(a[k], b[k]) for k in a)
    return a == b


def _extract_json_obj(text: str) -> Any | None:
    ans_text = strip_thinking(text)
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", ans_text, flags=re.DOTALL | re.IGNORECASE)
    candidates = list(reversed(blocks)) + [ans_text]
    for cand in candidates:
        c = cand.strip()
        try:
            return json.loads(c)
        except json.JSONDecodeError:
            pass
        # Try first balanced {...}
        start = c.find("{")
        end = c.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(c[start : end + 1])
            except json.JSONDecodeError:
                pass
    return None


def score_tool_calling(text: str, expected: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    obj = _extract_json_obj(text)
    if not isinstance(obj, dict):
        return False, {"error": "invalid_json", "expected": expected}
    if set(obj.keys()) != {"name", "arguments"}:
        return False, {"error": "bad_top_keys", "got_keys": sorted(obj.keys()), "expected": expected}
    if obj.get("name") != expected["name"]:
        return False, {"error": "wrong_name", "got": obj.get("name"), "expected": expected["name"]}
    if not isinstance(obj.get("arguments"), dict):
        return False, {"error": "args_not_dict", "got": type(obj.get("arguments")).__name__}
    ok = _strict_eq(obj["arguments"], expected["arguments"])
    return ok, {"got": obj, "expected": expected}


def score_long_context(text: str, expected: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    ans_text = strip_thinking(text)
    # Score strictly on the final Answer: line if present, else whole cleaned answer
    m_list = list(re.finditer(r"(?im)^answer\s*:\s*(.+)$", ans_text))
    scope = m_list[-1].group(1) if m_list else ans_text
    scope_u = scope.upper()
    hits = [c for c in expected["must_include"] if c.upper() in scope_u]
    misses = [c for c in expected["must_include"] if c.upper() not in scope_u]
    bad_hits = [c for c in expected["must_exclude"] if c.upper() in scope_u]
    ok = (len(misses) == 0) and (len(bad_hits) == 0)
    return ok, {"hits": hits, "misses": misses, "distractor_hits": bad_hits, "scope": scope[:200]}


def score_item(task: dict[str, Any], text: str) -> tuple[bool, dict[str, Any]]:
    cat = task["category"]
    if cat == "math":
        return score_math(text, task["answer"])
    if cat == "stem_mcq":
        return score_stem_mcq(text, task["answer"])
    if cat == "code":
        return score_code(text, task["tests"])
    if cat == "tool_calling":
        return score_tool_calling(text, task["expected"])
    if cat == "long_context":
        return score_long_context(text, task["expected"])
    raise ValueError(f"Unknown category: {cat}")


# ---------------- HTTP Client ----------------

def query_completions(
    url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    endpoint = url.rstrip("/") + "/v1/completions"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "seed": 0,
        "stop": ["<|im_end|>", "<|endoftext|>"],
        "skip_special_tokens": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    choice = body["choices"][0]
    usage = body.get("usage", {})
    return {
        "text": choice.get("text", ""),
        "finish_reason": choice.get("finish_reason", "unknown"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "elapsed_s": round(elapsed, 3),
    }


def probe_model_name(url: str) -> str:
    req = urllib.request.Request(url.rstrip("/") + "/v1/models", method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    models = body.get("data") or body.get("models") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}/v1/models: {body}")
    m = models[0]
    return m.get("id") or m.get("name") or "default"


def load_existing_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            # Tolerate torn final line
            continue
        if "id" in rec:
            records[rec["id"]] = rec
    return records


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "total": 0, "scored": 0, "ok": 0, "wrong": 0, "truncated": 0, "error": 0,
        "completion_tokens_sum": 0, "prompt_tokens_sum": 0, "elapsed_s_sum": 0.0,
    })
    for r in records:
        c = by_cat[r["category"]]
        c["total"] += 1
        st = r["status"]
        if st == "error":
            c["error"] += 1
        elif st == "truncated":
            c["truncated"] += 1
        else:
            c["scored"] += 1
            if r.get("ok"):
                c["ok"] += 1
            else:
                c["wrong"] += 1
        if r.get("completion_tokens") is not None:
            c["completion_tokens_sum"] += r["completion_tokens"]
        if r.get("prompt_tokens") is not None:
            c["prompt_tokens_sum"] += r["prompt_tokens"]
        c["elapsed_s_sum"] += r.get("elapsed_s", 0.0)

    out_cats = {}
    tot_all = {"total": 0, "scored": 0, "ok": 0, "wrong": 0, "truncated": 0, "error": 0}
    unreliable = []
    for cat in ("math", "code", "stem_mcq", "tool_calling", "long_context"):
        if cat not in by_cat:
            continue
        c = by_cat[cat]
        acc = (c["ok"] / c["scored"]) if c["scored"] > 0 else None
        trunc_pct = (100.0 * c["truncated"] / c["total"]) if c["total"] > 0 else 0.0
        if trunc_pct > 5.0:
            unreliable.append(cat)
        out_cats[cat] = {
            "total": c["total"],
            "scored": c["scored"],
            "ok": c["ok"],
            "wrong": c["wrong"],
            "truncated": c["truncated"],
            "error": c["error"],
            "accuracy_pct": round(100.0 * acc, 2) if acc is not None else None,
            "trunc_pct": round(trunc_pct, 2),
            "avg_completion_tok": round(c["completion_tokens_sum"] / c["total"], 1) if c["total"] else 0.0,
            "total_elapsed_s": round(c["elapsed_s_sum"], 1),
        }
        for k in tot_all:
            tot_all[k] += c[k]
    overall_acc = (tot_all["ok"] / tot_all["scored"]) if tot_all["scored"] > 0 else None
    overall_trunc = (100.0 * tot_all["truncated"] / tot_all["total"]) if tot_all["total"] > 0 else 0.0
    return {
        "categories": out_cats,
        "overall": {
            **tot_all,
            "accuracy_pct": round(100.0 * overall_acc, 2) if overall_acc is not None else None,
            "trunc_pct": round(overall_trunc, 2),
            "unreliable_categories": unreliable,
        },
    }


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def cmd_plan(args: argparse.Namespace) -> None:
    tok = None
    if args.tokenizer_dir:
        sys.path.insert(0, args.tokenizer_dir)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)
    tasks = build_all_tasks()
    materialized = []
    for t in tasks:
        if t["category"] == "long_context":
            raw_prompt, actual_toks = materialize_long_context_prompt(t, tok=tok)
            t = {**t, "prompt": raw_prompt, "actual_raw_tokens": actual_toks}
        rendered = render_qwen4_prompt(t["prompt"], tok=tok)
        p_sha = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
        rec = {
            "id": t["id"],
            "category": t["category"],
            "max_tokens": t["max_tokens"],
            "prompt": rendered,
            "prompt_sha256": p_sha,
        }
        if t["category"] == "long_context":
            rec["tier"] = t["tier"]
            rec["depth"] = t["depth"]
            rec["actual_raw_tokens"] = t["actual_raw_tokens"]
            rec["expected"] = t["expected"]
        elif t["category"] == "code":
            rec["tests"] = t["tests"]
        elif t["category"] == "tool_calling":
            rec["expected"] = t["expected"]
        else:
            rec["answer"] = t["answer"]
        materialized.append(rec)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in materialized:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lc_info = [(r["id"], r["actual_raw_tokens"]) for r in materialized if r["category"] == "long_context"]
    print(f"Wrote {len(materialized)} materialized items to {out}")
    print("Long-context token counts:", lc_info)


def cmd_run(args: argparse.Namespace) -> None:
    plan_path = Path(args.plan)
    items = [json.loads(ln) for ln in plan_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.categories:
        keep = set(args.categories.split(","))
        items = [x for x in items if x["category"] in keep]
    if args.max_tier_64k:
        items = [x for x in items if not (x["category"] == "long_context" and x.get("tier") == "128k")]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing_jsonl(out_path)
    model_name = args.model_name or probe_model_name(args.url)
    print(f"[{args.label}] url={args.url} model={model_name} total_items={len(items)} existing={len(existing)}", flush=True)

    todo = []
    for it in items:
        prev = existing.get(it["id"])
        if prev is not None and prev.get("prompt_sha256") == it["prompt_sha256"] and prev.get("status") in ("ok", "wrong"):
            continue
        todo.append(it)
    print(f"[{args.label}] todo={len(todo)} (skipping {len(items) - len(todo)} completed)", flush=True)

    lock = threading.Lock()
    done_count = 0

    def run_one(it: dict[str, Any]) -> dict[str, Any]:
        nonlocal done_count
        try:
            resp = query_completions(
                args.url,
                model_name,
                it["prompt"],
                it["max_tokens"],
                timeout_s=args.timeout_s,
            )
            if resp["finish_reason"] == "length":
                status = "truncated"
                ok = False
                detail = {"finish_reason": "length"}
            else:
                ok, detail = score_item(it, resp["text"])
                status = "ok" if ok else "wrong"
            rec = {
                "id": it["id"],
                "category": it["category"],
                "tier": it.get("tier"),
                "depth": it.get("depth"),
                "label": args.label,
                "model_name": model_name,
                "prompt_sha256": it["prompt_sha256"],
                "max_tokens": it["max_tokens"],
                "status": status,
                "ok": ok,
                "finish_reason": resp["finish_reason"],
                "prompt_tokens": resp["prompt_tokens"],
                "completion_tokens": resp["completion_tokens"],
                "elapsed_s": resp["elapsed_s"],
                "detail": detail,
                "completion": resp["text"],
            }
        except Exception as e:
            rec = {
                "id": it["id"],
                "category": it["category"],
                "tier": it.get("tier"),
                "depth": it.get("depth"),
                "label": args.label,
                "model_name": model_name,
                "prompt_sha256": it["prompt_sha256"],
                "max_tokens": it["max_tokens"],
                "status": "error",
                "ok": False,
                "finish_reason": "error",
                "prompt_tokens": None,
                "completion_tokens": None,
                "elapsed_s": 0.0,
                "detail": {"error": f"{type(e).__name__}: {e}"},
                "completion": "",
            }
        with lock:
            existing[it["id"]] = rec
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_count += 1
            if done_count % 10 == 0 or it["category"] == "long_context" or done_count == len(todo):
                print(
                    f"[{args.label}] {done_count}/{len(todo)} {it['id']} ({it['category']}) -> {rec['status']} "
                    f"(ptok={rec['prompt_tokens']}, ctok={rec['completion_tokens']}, {rec['elapsed_s']}s)",
                    flush=True,
                )
        return rec

    # Run short tasks with requested workers; run long_context strictly serialized (workers=1)
    short_todo = [x for x in todo if x["category"] != "long_context"]
    long_todo = [x for x in todo if x["category"] == "long_context"]

    if short_todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            list(ex.map(run_one, short_todo))
    for it in long_todo:
        run_one(it)

    # Deduplicate to latest per id on disk for cleanliness
    latest = [existing[it["id"]] for it in items if it["id"] in existing]
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for r in latest:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)

    summary = summarize_records(latest)
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps({"label": args.label, "model_name": model_name, "url": args.url, **summary}, indent=2))
    print(f"=== SUMMARY [{args.label}] ===")
    print(json.dumps(summary, indent=2))


def cmd_compare(args: argparse.Namespace) -> None:
    loaded = {}
    for spec in args.inputs:
        lbl, p = spec.split("=", 1)
        loaded[lbl] = load_existing_jsonl(Path(p))
    labels = list(loaded.keys())
    print("=== INDIVIDUAL SUMMARIES ===")
    for lbl in labels:
        s = summarize_records(list(loaded[lbl].values()))
        print(f"\n[{lbl}] overall: {s['overall']}")
        for cat, d in s["categories"].items():
            print(f"  {cat:14s}: {d['ok']:2d}/{d['scored']:2d} ({d['accuracy_pct']}%)  trunc={d['truncated']} ({d['trunc_pct']}%)  err={d['error']}  avg_ctok={d['avg_completion_tok']}  time={d['total_elapsed_s']}s")

    if len(labels) >= 2:
        print("\n=== PAIRED COMPARISONS (non-truncated both) ===")
        ref_lbl = labels[0]
        ref = loaded[ref_lbl]
        for cand_lbl in labels[1:]:
            cand = loaded[cand_lbl]
            print(f"\n--- {cand_lbl} vs {ref_lbl} ---")
            all_ids = sorted(set(ref.keys()) & set(cand.keys()))
            for cat in ("math", "code", "stem_mcq", "tool_calling", "long_context", "ALL"):
                b = c = both_ok = both_bad = 0
                for iid in all_ids:
                    r, d = ref[iid], cand[iid]
                    if cat != "ALL" and r["category"] != cat:
                        continue
                    if r["status"] not in ("ok", "wrong") or d["status"] not in ("ok", "wrong"):
                        continue
                    ro, do = bool(r["ok"]), bool(d["ok"])
                    if ro and do:
                        both_ok += 1
                    elif not ro and not do:
                        both_bad += 1
                    elif ro and not do:
                        b += 1  # ref right, cand wrong
                    else:
                        c += 1  # cand right, ref wrong
                n = b + c + both_ok + both_bad
                if n == 0:
                    continue
                r_acc = 100.0 * (both_ok + b) / n
                c_acc = 100.0 * (both_ok + c) / n
                pval = _mcnemar_exact_p(b, c)
                print(f"  {cat:14s}: n={n:3d}  {ref_lbl}={r_acc:5.1f}%  {cand_lbl}={c_acc:5.1f}%  delta={c_acc-r_acc:+5.1f}pp  flips(-/+)=-{b}/+{c}  mcnemar_p={pval:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--out", required=True)
    p_plan.add_argument("--tokenizer-dir", default=None)
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run")
    p_run.add_argument("--plan", required=True)
    p_run.add_argument("--url", required=True)
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--model-name", default=None)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--timeout-s", type=float, default=900.0)
    p_run.add_argument("--categories", default=None)
    p_run.add_argument("--max-tier-64k", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--inputs", nargs="+", required=True, help="label=path.jsonl ...")
    p_cmp.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
