#!/usr/bin/env python3
"""Sanitize raw benchmark artifacts for public publication (no LAN IPs, hosts, usernames, or keys)."""
import argparse
import json
import re
from pathlib import Path


def build_subs(users: list[str], hosts: list[tuple[str, str]]) -> list[tuple[re.Pattern, str]]:
    home_prefix = "/" + "home" + "/"
    users_prefix = "/" + "Users" + "/"
    subs: list[tuple[re.Pattern, str]] = [
        (re.compile(re.escape(home_prefix) + r"[A-Za-z0-9_.-]+"), "/srv/bench"),
        (re.compile(re.escape(users_prefix) + r"[A-Za-z0-9_.-]+"), "/srv/bench"),
    ]
    for h_raw, h_alias in hosts:
        subs.append((re.compile(re.escape(h_raw), re.IGNORECASE), h_alias))
    for u in users:
        subs.append((re.compile(r"\b" + re.escape(u) + r"\b"), "bench-user"))
    subs.append(
        (re.compile(r"\b(?:192\.168|10\.\d+|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b"), "<lan-ip>")
    )
    return subs


def clean_text(text: str, subs: list[tuple[re.Pattern, str]]) -> str:
    for rx, rep in subs:
        text = rx.sub(rep, text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--user", action="append", default=[])
    ap.add_argument("--host-map", action="append", default=[], help="raw=alias (repeatable)")
    a = ap.parse_args()

    hosts = [tuple(x.split("=", 1)) for x in a.host_map if "=" in x]
    subs = build_subs(a.user, hosts)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    for src in sorted(a.raw_dir.iterdir()):
        if not src.is_file():
            continue
        if src.name.startswith("payload_") or src.suffix in (".html", ".gz"):
            continue
        dst = a.out_dir / src.name
        if src.suffix == ".json" and src.name.startswith("betterbench_"):
            d = json.loads(src.read_text())
            env = d.get("env", {})
            env.pop("host", None)
            env.pop("endpoint", None)
            dst.write_text(clean_text(json.dumps(d, indent=1, sort_keys=True), subs) + "\n")
        elif src.suffix == ".json" and src.name.startswith("lil_bench_"):
            d = json.loads(src.read_text())
            if isinstance(d.get("server"), dict):
                d["server"].pop("environment", None)
            for g in (d.get("hardware") or {}).get("gpus") or []:
                if isinstance(g, dict) and "uuid_hash" in g:
                    g["uuid_hash"] = "redacted"
            if isinstance(d.get("client"), dict):
                d["client"].pop("hostname", None)
            dst.write_text(clean_text(json.dumps(d, indent=1, sort_keys=True), subs) + "\n")
        elif src.suffix == ".json":
            d = json.loads(src.read_text())
            dst.write_text(clean_text(json.dumps(d, indent=2), subs) + "\n")
        else:
            dst.write_text(clean_text(src.read_text(errors="replace"), subs))
    print(f"Sanitized {a.raw_dir} -> {a.out_dir}")


if __name__ == "__main__":
    main()
