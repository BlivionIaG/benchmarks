#!/usr/bin/env python3
"""Sample GB10 GPU telemetry, system memory, and host loadavg to CSV."""
import argparse
import csv
import signal
import subprocess
import time
from datetime import datetime, timezone

STOP = False


def _stop(_sig, _frame):
    global STOP
    STOP = True


def read_mem_gib() -> tuple[float, float]:
    total = avail = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                total = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail = int(line.split()[1])
    return round(total / 1048576.0, 2), round(avail / 1048576.0, 2)


def sample_gpu() -> tuple[str, str, str, str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.gr",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    while len(parts) < 4:
        parts.append("")
    return parts[0], parts[1], parts[2], parts[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--node", default="spark-2")
    ap.add_argument("--interval", type=float, default=5.0)
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ts", "node", "gpu_util_pct", "temp_c", "power_w", "sm_clock_mhz", "mem_total_gib", "mem_avail_gib", "loadavg1"])
        f.flush()
        while not STOP:
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            load1 = open("/proc/loadavg").read().split()[0]
            mem_tot, mem_av = read_mem_gib()
            try:
                util, temp, pwr, clk = sample_gpu()
            except Exception:
                util = temp = pwr = clk = ""
            w.writerow([ts, a.node, util, temp, pwr, clk, mem_tot, mem_av, load1])
            f.flush()
            for _ in range(int(a.interval * 5)):
                if STOP:
                    break
                time.sleep(0.2)


if __name__ == "__main__":
    main()
