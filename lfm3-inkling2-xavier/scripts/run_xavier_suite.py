#!/usr/bin/env python3
"""Master orchestrator for the Jetson AGX Xavier 3-way (CUDA 12.6 / volta-forever / nvdriver) suite."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

TENSORFOLD_ROOT = os.environ.get("TENSORFOLD_ROOT", "/srv/bench/TensorFold")
TF_NATIVE = f"{TENSORFOLD_ROOT}/zig-out/native/bin/tensorfold-native"
TF_CLI = f"{TENSORFOLD_ROOT}/zig-out/bin/tensorfold"
MODELS = {
    "LFM3-1.7B": "/mnt/llm-models/LFM3-1.7B",
    "LFM3-1.7B-DSpark": "/mnt/llm-models/LFM3-1.7B-DSpark",
    "LFM3-Omni-2B": "/mnt/llm-models/LFM3-Omni-2B",
    "Inkling-2-Mini-HI2-3.5bpw": "/mnt/llm-models/Inkling-2-Mini-HI2-3.5bpw",
}

REAL_HOME_STR = str(Path.home())
REAL_HOME_RE = re.compile(re.escape(REAL_HOME_STR))
HOST_NAME = socket.gethostname()


def sanitize_text(s: str) -> str:
    s = REAL_HOME_RE.sub("/srv/bench", s)
    if HOST_NAME:
        s = s.replace(HOST_NAME, "xavier-1")
    return s


def sanitize_json_file(path: Path) -> None:
    txt = sanitize_text(path.read_text())
    json.loads(txt)  # validate before overwriting
    path.write_text(txt)


def stack_env(stack: str) -> dict:
    e = os.environ.copy()
    for k in (
        "LD_AUDIT",
        "VF_CAPABILITY",
        "VF_CUBLAS_BF16_TC",
        "VF_CUBLAS_BF16_SKINNY",
        "NVDRIVER_CUDA_WC",
        "NVDRIVER_L1_MEMBAR",
    ):
        e.pop(k, None)
    if stack == "stock":
        e["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.6/lib64:/usr/lib/aarch64-linux-gnu/nvidia"
    elif stack == "vf":
        e["LD_LIBRARY_PATH"] = (
            "/opt/volta-forever/lib:/opt/volta-forever/forward/bf16tc:"
            "/opt/volta-forever/forward:/usr/local/cuda-12.6/lib64:"
            "/usr/lib/aarch64-linux-gnu/nvidia"
        )
        e["VF_CUBLAS_BF16_TC"] = "1"
        e["VF_CUBLAS_BF16_SKINNY"] = "1"
    elif stack == "nvdrv":
        e["LD_LIBRARY_PATH"] = "/opt/nvdriver-gv11b/cuda-shim"
    else:
        raise ValueError(f"Unknown stack {stack}")
    return e


def max_temp_c() -> float:
    m = 0
    for p in Path("/sys/devices/virtual/thermal").iterdir():
        if p.name.startswith("thermal_zone") and (p / "temp").exists():
            try:
                v = int((p / "temp").read_text().strip())
                if v > m:
                    m = v
            except Exception:
                pass
    return round(m / 1000.0, 1)


def read_dmesg_lines() -> list[str]:
    return subprocess.check_output(["sudo", "-n", "dmesg"], text=True).splitlines()


def check_dmesg_delta(before_len: int) -> list[str]:
    delta = read_dmesg_lines()[before_len:]
    return [
        sanitize_text(l)
        for l in delta
        if ("[ERR]" in l and "nvgpu" in l)
        or any(k in l for k in ["Out of memory", "OOM", "Xid", "gpu fault", "mmu fault", "Unhandled", "sked exception"])
    ]


def collect_hardware(res_dir: Path) -> None:
    def cmd_out(cmd: list[str]) -> str:
        try:
            return sanitize_text(subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=30).strip())
        except Exception as e:
            return f"error: {e}"

    # Measure direct NVMe read via dd 1 GiB from an existing large read-only weight file
    nvme_test = "unknown"
    try:
        out = subprocess.check_output(
            ["dd", "if=/mnt/llm-models/Inkling-2-Mini-HI2-3.5bpw/model-00001-of-00001.safetensors", "of=/dev/null", "bs=4M", "count=256", "iflag=direct"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=30,
        )
        nvme_test = out.strip().splitlines()[-1]
    except Exception as e:
        nvme_test = f"error: {e}"

    mem_lines = Path("/proc/meminfo").read_text().splitlines()
    mem_map = {}
    for l in mem_lines:
        if ":" in l:
            k, v = l.split(":", 1)
            mem_map[k] = v.strip()

    nvdrv_so = Path("/opt/nvdriver-gv11b/cuda-shim/libnvdriver_cuda.so")
    nvdrv_sha = hashlib.sha256(nvdrv_so.read_bytes()).hexdigest()[:16] if nvdrv_so.exists() else ""

    sizes_bytes = {}
    for name, mpath in MODELS.items():
        tot = sum(f.stat().st_size for f in Path(mpath).rglob("*") if f.is_file())
        sizes_bytes[name] = {"bytes": tot, "gib": round(tot / (1024**3), 2)}

    emc_raw = cmd_out(["sudo", "-n", "cat", "/sys/kernel/debug/bpmp/debug/clk/emc/rate"])
    emc_hz = int(emc_raw) if emc_raw.isdigit() else 0
    hw = {
        "alias": "xavier-1",
        "device_tree_model": Path("/sys/firmware/devicetree/base/model").read_text().rstrip("\x00").strip(),
        "kernel": cmd_out(["uname", "-r"]),
        "arch": cmd_out(["uname", "-m"]),
        "os_pretty": cmd_out(["sh", "-c", ". /etc/os-release && printf '%s' \"$PRETTY_NAME\""]),
        "cpu_summary": cmd_out(["sh", "-c", "lscpu | grep -E 'Model name|CPU\\(s\\)|Thread|Core'"]),
        "gpu": "Volta GV11B (sm_72, 512 CUDA cores, 64 Tensor Cores)",
        "power_profile_bench": "25w-perf (--allow-over-15w)",
        "gpu_max_freq_25w_hz": int(Path("/sys/class/devfreq/17000000.gpu/max_freq").read_text().strip()),
        "emc_clk_rate_25w_hz": emc_hz,
        "mem_total_kib": mem_map.get("MemTotal", ""),
        "mem_available_kib": mem_map.get("MemAvailable", ""),
        "cma_free_kib": mem_map.get("CmaFree", ""),
        "swap_total_kib": mem_map.get("SwapTotal", ""),
        "nvme_1gib_direct_read": nvme_test,
        "tensorfold_version": cmd_out([TF_NATIVE, "--version"]),
        "tensorfold_commit": cmd_out(["git", "-C", TENSORFOLD_ROOT, "rev-parse", "--short", "HEAD"]),
        "cuda_stock_nvcc": cmd_out(["/usr/local/cuda-12.6/bin/nvcc", "--version"]).splitlines()[-1],
        "volta_forever_forward": cmd_out(["ls", "-d", "/opt/volta-forever/forward"]),
        "nvdriver_shim_sha256_16": nvdrv_sha,
        "models": sizes_bytes,
    }
    p = res_dir / "hardware_xavier.json"
    p.write_text(json.dumps(hw, indent=2))
    sanitize_json_file(p)
    print(f"Wrote {p}", flush=True)


def start_server(stack: str, model_path: str, extra_args: list[str], port: int, log_path: Path):
    env = stack_env(stack)
    cmd = [TF_NATIVE, "serve", model_path, "--backend", "cuda", "--port", str(port)] + extra_args
    lf = open(log_path, "w")
    srv = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True)
    ready = False
    for _ in range(240):
        if srv.poll() is not None:
            break
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    if not ready:
        lf.close()
        txt = log_path.read_text()
        raise RuntimeError(f"Server failed ({stack} {model_path}):\n{txt[-1500:]}")

    libcuda_maps = []
    maps_txt = Path(f"/proc/{srv.pid}/maps").read_text()
    for line in maps_txt.splitlines():
        if "libcuda" in line or "libnvdriver_cuda" in line:
            libcuda_maps.append(line.strip())
    if stack == "nvdrv":
        bad = [l for l in libcuda_maps if "cuda-shim" not in l and "libnvdriver_cuda" not in l]
        if bad:
            stop_server(srv, lf, log_path)
            raise RuntimeError(f"Proprietary libcuda mapped under nvdrv: {bad}")
    return srv, lf, [sanitize_text(l) for l in libcuda_maps]


def stop_server(srv, lf, log_path: Path) -> None:
    if srv.poll() is None:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except Exception:
            srv.kill()
            srv.wait()
    lf.close()
    raw = log_path.read_text()
    lines = raw.splitlines()
    if len(lines) > 120:
        raw = "\n".join(lines[:40] + ["... [trimmed middle lines] ..."] + lines[-40:]) + "\n"
    log_path.write_text(sanitize_text(raw))


def run_bench_http(arm: str, model_id: str, port: int, out_path: Path, conns: str, repeats: int, cold_repeats: int, max_tokens: int, suites: str, vision_repeats: int = 2) -> None:
    cmd = [
        sys.executable,
        str(SCRIPTS / "bench_http.py"),
        "--url", f"http://127.0.0.1:{port}",
        "--arm", arm,
        "--model", model_id,
        "--conns", conns,
        "--repeats", str(repeats),
        "--cold-repeats", str(cold_repeats),
        "--max-tokens", str(max_tokens),
        "--vision-repeats", str(vision_repeats),
        "--suites", suites,
        "--out", str(out_path),
    ]
    subprocess.check_call(cmd)
    sanitize_json_file(out_path)


def run_phase_a(res_dir: Path, which: str) -> None:
    stacks = ["stock", "vf", "nvdrv"]
    base_port = 18400
    if which in ("all", "a1"):
        for idx, st in enumerate(stacks):
            # 1) DSpark + 4GiB cache: perf + agentic + tasks
            arm = f"lfm3-17b-{st}-dspark"
            slog = res_dir / f"{arm}-startup.log"
            srv, lf, maps = start_server(
                st, MODELS["LFM3-1.7B"],
                ["--no-thinking", "--context", "32768", "--parallel", "8", "--prompt-cache-gib", "4", "--drafter", MODELS["LFM3-1.7B-DSpark"]],
                base_port + idx * 10 + 1, slog,
            )
            try:
                out_json = res_dir / f"{arm}.json"
                run_bench_http(arm, "LFM3-1.7B", base_port + idx * 10 + 1, out_json, "1,4,8", 2, 1, 128, "perf,agentic,tasks")
                d = json.loads(out_json.read_text())
                d["libcuda_maps"] = maps
                out_json.write_text(json.dumps(d, indent=2))
            finally:
                stop_server(srv, lf, slog)

            # 2) No-draft + 4GiB cache: perf
            arm_nd = f"lfm3-17b-{st}-nodraft"
            slog_nd = res_dir / f"{arm_nd}-startup.log"
            srv, lf, maps = start_server(
                st, MODELS["LFM3-1.7B"],
                ["--no-thinking", "--context", "32768", "--parallel", "8", "--prompt-cache-gib", "4", "--no-drafts"],
                base_port + idx * 10 + 2, slog_nd,
            )
            try:
                out_json = res_dir / f"{arm_nd}.json"
                run_bench_http(arm_nd, "LFM3-1.7B", base_port + idx * 10 + 2, out_json, "1,4,8", 2, 1, 128, "perf")
                d = json.loads(out_json.read_text())
                d["libcuda_maps"] = maps
                out_json.write_text(json.dumps(d, indent=2))
            finally:
                stop_server(srv, lf, slog_nd)

            # 3) Cold prefill scaling 2K -> 32K (prompt-cache-gib 0)
            arm_c = f"lfm3-17b-{st}-cold"
            slog_c = res_dir / f"{arm_c}-startup.log"
            srv, lf, _ = start_server(
                st, MODELS["LFM3-1.7B"],
                ["--no-thinking", "--context", "36864", "--parallel", "1", "--prompt-cache-gib", "0", "--no-drafts"],
                base_port + idx * 10 + 3, slog_c,
            )
            try:
                out_json = res_dir / f"{arm_c}.json"
                run_bench_http(arm_c, "LFM3-1.7B", base_port + idx * 10 + 3, out_json, "1", 1, 2, 32, "cold")
            finally:
                stop_server(srv, lf, slog_c)

        # 4) Agentic no-cache ablation (stock)
        arm_nc = "lfm3-17b-stock-dspark-nocache"
        slog_nc = res_dir / f"{arm_nc}-startup.log"
        srv, lf, _ = start_server(
            "stock", MODELS["LFM3-1.7B"],
            ["--no-thinking", "--context", "32768", "--parallel", "8", "--prompt-cache-gib", "0", "--drafter", MODELS["LFM3-1.7B-DSpark"]],
            base_port + 9, slog_nc,
        )
        try:
            run_bench_http(arm_nc, "LFM3-1.7B", base_port + 9, res_dir / f"{arm_nc}.json", "1,4,8", 1, 1, 128, "agentic")
        finally:
            stop_server(srv, lf, slog_nc)

    if which in ("all", "maxctx"):
        for idx, st in enumerate(["stock", "nvdrv"]):
            arm_mc = f"lfm3-17b-{st}-maxctx"
            slog_mc = res_dir / f"{arm_mc}-startup.log"
            port = base_port + 40 + idx
            srv, lf, _ = start_server(
                st, MODELS["LFM3-1.7B"],
                ["--no-thinking", "--context", "65536", "--parallel", "8", "--prompt-cache-gib", "0", "--no-drafts"],
                port, slog_mc,
            )
            try:
                out_json = res_dir / f"{arm_mc}.json"
                subprocess.check_call([
                    sys.executable, str(SCRIPTS / "bench_maxctx.py"),
                    "--url", f"http://127.0.0.1:{port}",
                    "--model", "LFM3-1.7B",
                    "--arm", arm_mc,
                    "--out", str(out_json),
                    "--c1-tokens", "32768,65536",
                    "--c4-tokens", "16384,32768,65536",
                    "--c8-tokens", "16384,32768",
                ])
                sanitize_json_file(out_json)
            finally:
                stop_server(srv, lf, slog_mc)


def run_phase_b(res_dir: Path) -> None:
    base_port = 18500
    for idx, st in enumerate(["stock", "vf", "nvdrv"]):
        # DSpark + vision + tasks + c=1 perf
        arm = f"omni-{st}-dspark"
        slog = res_dir / f"{arm}-startup.log"
        srv, lf, maps = start_server(
            st, MODELS["LFM3-Omni-2B"],
            ["--no-thinking", "--vision", "--vision-image-tokens", "512", "--context", "16384", "--parallel", "4", "--prompt-cache-gib", "2", "--drafter", MODELS["LFM3-1.7B-DSpark"]],
            base_port + idx * 10 + 1, slog,
        )
        try:
            out_json = res_dir / f"{arm}.json"
            run_bench_http(arm, "LFM3-Omni-2B", base_port + idx * 10 + 1, out_json, "1", 2, 1, 128, "perf,vision,tasks", vision_repeats=2)
            d = json.loads(out_json.read_text())
            d["libcuda_maps"] = maps
            out_json.write_text(json.dumps(d, indent=2))
        finally:
            stop_server(srv, lf, slog)

        # No-draft + vision + c=1 perf
        arm_nd = f"omni-{st}-nodraft"
        slog_nd = res_dir / f"{arm_nd}-startup.log"
        srv, lf, maps = start_server(
            st, MODELS["LFM3-Omni-2B"],
            ["--no-thinking", "--vision", "--vision-image-tokens", "512", "--context", "16384", "--parallel", "4", "--prompt-cache-gib", "2", "--no-drafts"],
            base_port + idx * 10 + 2, slog_nd,
        )
        try:
            out_json = res_dir / f"{arm_nd}.json"
            run_bench_http(arm_nd, "LFM3-Omni-2B", base_port + idx * 10 + 2, out_json, "1", 2, 1, 128, "perf,vision", vision_repeats=2)
            d = json.loads(out_json.read_text())
            d["libcuda_maps"] = maps
            out_json.write_text(json.dumps(d, indent=2))
        finally:
            stop_server(srv, lf, slog_nd)


def run_phase_c(res_dir: Path) -> None:
    out_json = res_dir / "inkling2_3way.json"
    subprocess.check_call([
        sys.executable, str(SCRIPTS / "bench_inkling2.py"),
        "--bin", TF_CLI,
        "--model", MODELS["Inkling-2-Mini-HI2-3.5bpw"],
        "--stacks", "stock,vf,nvdrv",
        "--out", str(out_json),
    ])
    sanitize_json_file(out_json)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a1", "maxctx", "b", "c", "all"], default="all")
    ap.add_argument("--res-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    dmesg_before = len(read_dmesg_lines())

    try:
        subprocess.check_call(["sudo", "-n", "xavier-power-profile", "25w-perf", "--allow-over-15w"], stdout=subprocess.DEVNULL)
        collect_hardware(res_dir)
        if args.phase in ("all", "a1"):
            run_phase_a(res_dir, "a1")
        if args.phase in ("all", "maxctx"):
            run_phase_a(res_dir, "maxctx")
        if args.phase in ("all", "b"):
            run_phase_b(res_dir)
        if args.phase in ("all", "c"):
            run_phase_c(res_dir)
    finally:
        subprocess.call(["sudo", "-n", "xavier-power-profile", "15w-stock"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    restored = Path("/sys/class/devfreq/17000000.gpu/max_freq").read_text().strip()
    bad = check_dmesg_delta(dmesg_before)
    print(f"Suite phase={args.phase} finished: restored_max_freq={restored} temp={max_temp_c()}C dmesg_bad={len(bad)}", flush=True)
    if bad:
        for l in bad:
            print("  DMESG_BAD:", l)
    if restored != "675750000" or bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
