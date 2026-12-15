#!/usr/bin/env bash
# Finish the outstanding Strata/W7800 benchmark cells. Safe to re-run; each step logs and continues on failure.
# Runs on par1-cs25 (box). Results land in ~/bench-w7800/results/.
set -uo pipefail
H=/home/chenco_adm
B=$H/bench-w7800
V=$B/.venv/bin/python
URL=http://127.0.0.1:18220
LOG=$H/strata/logs/finish-bench.log
exec >>"$LOG" 2>&1
echo "=== $(date -Is) finish-bench start"

# --- gates -------------------------------------------------------------------
ls "$H" >/dev/null 2>&1 || { echo "GATE: root filesystem not healthy"; exit 3; }
n11=0
for f in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    v=$(grep -m1 "^gfx_target_version" "$f" 2>/dev/null | tr -dc "0-9")
    if [ -n "$v" ] && [ "$v" -ge 110000 ] && [ "$v" -lt 111000 ]; then n11=$((n11 + 1)); fi
done
[ "$n11" -ge 1 ] || { echo "GATE: no gfx11 in KFD topology"; exit 4; }
HIP=$("$H/strata/Strata-rdna3/.venv/bin/python" - <<'PY'
import glob
idx = 0
for n in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*"), key=lambda p: int(p.rsplit("/", 1)[1])):
    try:
        t = open(n + "/properties").read()
    except OSError:
        continue
    d = dict(l.split()[:2] for l in t.splitlines() if len(l.split()) == 2)
    g = int(d.get("gfx_target_version", "0"))
    if g == 0:
        continue
    if 110000 <= g < 111000:
        print(idx)
        raise SystemExit(0)
    idx += 1
raise SystemExit("no gfx11")
PY
) || { echo "GATE: no gfx11 device"; exit 5; }
echo "W7800 at HIP $HIP"

# --- server ------------------------------------------------------------------
up() { curl -s -o /dev/null -w '%{http_code}' "$URL/v1/models" 2>/dev/null; }
if [ "$(up)" != "200" ]; then
    pkill -f "q4-1gpu[.]config[.]json" 2>/dev/null
    sleep 2
    setsid nohup "$H/strata/strata" >>"$H/strata/logs/serve-bench.log" 2>&1 &
    for _ in $(seq 1 180); do [ "$(up)" = "200" ] && break; sleep 10; done
fi
if [ "$(up)" != "200" ]; then
    echo "GATE: server did not come up (see $H/strata/logs/serve-bench.log)"
    exit 6
fi
echo "server ready $(date -Is)"

# --- 1. full context, c=1 + c=4 + c=8 ----------------------------------------
"$V" "$B/scripts/bench_maxctx.py" --url "$URL" --model qwen-flash-q4 --ssh-host localhost \
    --arm tuned --out "$B/results/tuned-maxctx.json" \
    --c1-tokens 131072,200000,260000 --c4-tokens 65536,100000 --c8-tokens 32768,48000 \
    > "$B/results/tuned-maxctx.log" 2>&1 || echo "maxctx rc=$?"

# --- 2. BetterBench (L80) ----------------------------------------------------
L80BIN=$H/.local/bin/L80
if [ -x "$L80BIN" ]; then
    "$L80BIN" betterbench --no-update-check \
        --endpoint "$URL/v1" --model qwen-flash-q4 --max-model-len 262144 \
        --note "hardware=1x Radeon Pro W7800 48GB (gfx1100)" \
        --note "engine=Strata RDNA3, UD-Q4_K_XL, MTP-4" \
        --out "$B/results/tuned-betterbench.json" \
        --payload-out "$B/results/tuned-betterbench-payload.json" \
        -- --no-update-check --max-model-len 262144 \
        > "$B/results/tuned-betterbench.log" 2>&1 || echo "L80 rc=$? (see tuned-betterbench.log)"
else
    echo "no L80 binary; skipping BetterBench"
fi

# --- 3. drafter sweep: no draft / MTP-2 (MTP-4 = production arm) -------------
STRATA_SPEC_BENCH=1 "$H/strata/Strata-rdna3/.venv/bin/python" "$H/strata/tune_strata.py" \
    --variants tuned-spec0,tuned-spec2 --sizes 16000 --conc 1 --repeat 1 --out-tokens 256 \
    > "$H/strata/logs/spec-sweep.log" 2>&1 || echo "spec sweep rc=$?"

echo "=== $(date -Is) finish-bench done"
