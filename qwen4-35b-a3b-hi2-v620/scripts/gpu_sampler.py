"""Sample per-card VRAM and load plus host loadavg every N seconds as CSV on stdout."""
import json, subprocess, sys, time

period = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
print("ts,gpu,vram_used_b,use_pct,loadavg1", flush=True)
while True:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    la = open("/proc/loadavg").read().split()[0]
    try:
        d = json.loads(subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--showuse", "--json"],
                                      capture_output=True, text=True, timeout=20).stdout)
        for k, v in sorted(d.items()):
            print(f"{ts},{k.removeprefix('card')},{v['VRAM Total Used Memory (B)']},{v['GPU use (%)']},{la}", flush=True)
    except Exception:
        pass
    time.sleep(period)
