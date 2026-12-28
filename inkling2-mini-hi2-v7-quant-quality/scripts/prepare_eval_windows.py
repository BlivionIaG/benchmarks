#!/usr/bin/env python3
"""Re-tokenizes the frozen 18-window 6-domain benchmark with Inkling-2-Mini tokenizer (no padding)."""
import hashlib, json, os
from pathlib import Path
import torch
from tokenizers import Tokenizer

SRC_EW = Path(os.path.expanduser("~/w4a8_runs/qwen4_375_comparison/eval_windows_18x2048.json"))
QWEN_TOK = Path(os.path.expanduser("~/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json"))
INK_TOK = Path(os.path.expanduser("~/models/Inkling-2-Mini/tokenizer.json"))
OUT_DIR = Path(os.path.expanduser("~/w4a8_runs/inkling2_eval"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

ew = json.loads(SRC_EW.read_text())
qtok = Tokenizer.from_file(str(QWEN_TOK))
itok = Tokenizer.from_file(str(INK_TOK))

ids_list = []
lens = []
for dom, qids in zip(ew["win_domains"], ew["ids"]):
    txt = qtok.decode(qids)
    iids = itok.encode(txt).ids[:2048]
    ids_list.append(iids)
    lens.append(len(iids))

pred_tokens = sum(l - 1 for l in lens)
sha = hashlib.sha256(json.dumps(ids_list, separators=(",", ":")).encode()).hexdigest()
out = {
    "source_windows": str(SRC_EW),
    "source_ids_sha256": ew["ids_sha256"],
    "tokenizer_source": "thinkingmachines/Inkling-2-Mini/tokenizer.json",
    "domains": ew["domains"],
    "win_domains": ew["win_domains"],
    "seqs_per_domain": ew["seqs_per_domain"],
    "max_seq_len": 2048,
    "lengths": lens,
    "total_eval_tokens": pred_tokens,
    "ids_sha256": sha,
    "ids": ids_list,
}
(OUT_DIR / "eval_windows_inkling2_18.json").write_text(json.dumps(out))
torch.save({
    "ids": [torch.tensor(x, dtype=torch.long) for x in ids_list],
    "win_domains": ew["win_domains"],
    "domains": ew["domains"],
    "lengths": lens,
    "total_eval_tokens": pred_tokens,
    "ids_sha256": sha,
}, OUT_DIR / "eval_windows_inkling2_18.pt")
print(f"Wrote 18 windows: min_len={min(lens)} max_len={max(lens)} total_pred_tokens={pred_tokens} sha256={sha}")
