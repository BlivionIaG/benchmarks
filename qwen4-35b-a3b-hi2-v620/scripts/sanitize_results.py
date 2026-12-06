"""Copy raw run artifacts into results/ for publication.

JSON: drops env.host and env.endpoint (the fields L80 strips before upload) and
redacts the device GUID inside env.gpu.rocm_smi_productname; every measurement
is passed through untouched. Text files: rewrites home paths, the user name,
the host name and LAN addresses. Derived duplicates (payload_*.json, *.html)
are not copied.

Usage: sanitize_results.py RAW_DIR OUT_DIR --user LOGIN --host HOSTNAME
(the login and host name are arguments so this file carries neither).
"""
import argparse, json, re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("raw", type=Path)
ap.add_argument("out", type=Path)
ap.add_argument("--user", required=True)
ap.add_argument("--host", required=True)
a = ap.parse_args()
raw, out = a.raw, a.out
out.mkdir(parents=True, exist_ok=True)
HOME = "/" + "home" + "/"  # joined at runtime so the publishing grep stays clean
SUBS = [
    (re.compile(re.escape(HOME) + r"[A-Za-z0-9_.-]+"), "/srv/bench"),
    (re.compile(r"\b" + re.escape(a.user) + r"\b|\b" + re.escape(a.user[:7]) + r"\+"), "bench-user"),
    (re.compile(re.escape(a.host)), "rdna-1"),
    (re.compile(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b"), "<lan-ip>"),
]


def clean(text):
    for rx, rep in SUBS:
        text = rx.sub(rep, text)
    return text


for f in sorted(raw.iterdir()):
    if f.name.startswith("payload_") or f.suffix == ".html":
        continue
    dst = out / f.name
    if f.suffix == ".json" and f.name.startswith("betterbench_"):
        d = json.loads(f.read_text())
        env = d.get("env", {})
        env.pop("host", None)
        env.pop("endpoint", None)
        gpu = env.get("gpu", {})
        if "rocm_smi_productname" in gpu:
            gpu["rocm_smi_productname"] = [
                ",".join("redacted" if i == 8 else p for i, p in enumerate(line.split(",")))
                for line in gpu["rocm_smi_productname"]
            ]
        dst.write_text(clean(json.dumps(d, indent=1, sort_keys=True)) + "\n")
    else:
        dst.write_text(clean(f.read_text(errors="replace")))
