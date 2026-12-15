#!/usr/bin/env bash
# Boot Strata config arms on the RDNA3 card and run the classic suites against each.
set -euo pipefail
ROOT=${ROOT:-$HOME/bench-w7800}
STRATA=${STRATA:-$HOME/strata/Strata-rdna3}
DATA=${DATA:-$HOME/strata/Strata-data}
OUT=${OUT:-$ROOT/results}
PORT=${PORT:-18220}
URL=http://127.0.0.1:$PORT
ARMS=${ARMS:-base,tuned,spec0,spec2,spec4}
CONNS=${CONNS:-1,2,4}
REPEATS=${REPEATS:-3}
SUITES=${SUITES:-perf,cold,agentic,tasks}
BETTERBENCH=${BETTERBENCH:-0}
mkdir -p "$OUT"
PY=${PY:-$ROOT/.venv/bin/python}
[ -x "$PY" ] || PY=python3

hip_idx() { python3 - <<'PY'
import glob, sys
i = 0
for n in sorted(glob.glob("/sys/class/kfd/kfd/topology/nodes/*"), key=lambda p: int(p.rsplit("/", 1)[1])):
    try: t = open(n + "/properties").read()
    except OSError: continue
    d = dict(l.split()[:2] for l in t.splitlines() if len(l.split()) == 2)
    g = int(d.get("gfx_target_version", "0"))
    if g == 0: continue
    if 110000 <= g < 111000: print(i); sys.exit(0)
    i += 1
sys.exit(1)
PY
}
IDX=$(hip_idx)

make_cfg() {
  "$PY" - "$1" "$2" "$STRATA" "$DATA" <<'PY'
import json, sys
name, out, strata, data = sys.argv[1:5]
cfg = json.load(open(strata + "/rdna3/configs/q4-1gpu.json"))
cfg = json.loads(json.dumps(cfg).replace("@DATA@", data).replace("@STRATA@", strata))
args = cfg.get("args", [])
def setarg(flag, val):
    if val is None:
        if flag in args:
            i = args.index(flag); del args[i:i + 2]
        return
    if flag in args: args[args.index(flag) + 1] = val
    else: args += [flag, val]
tuned = {"--ple-io": "ram", "--prefill": "auto:32768", "--kv-resident": "262144"}
if name == "tuned":
    for k, v in tuned.items(): setarg(k, v)
elif name == "spec0": setarg("--spec", "0")
elif name == "spec2": setarg("--spec", "2")
elif name == "spec4": pass
elif name == "dflash2":
    for k, v in tuned.items(): setarg(k, v)
    cfg["drafting"] = "dflash2"
elif name != "base":
    raise SystemExit("unknown arm " + name)
cfg["args"] = args
json.dump(cfg, open(out, "w"), indent=1)
PY
}

wait_ready() {
  for i in $(seq 1 240); do
    curl -fsS "$URL/v1/models" >/dev/null 2>&1 && return 0
    kill -0 "$1" 2>/dev/null || return 1
    sleep 5
  done
  return 1
}

for arm in ${ARMS//,/ }; do
  echo "[$arm] config"
  make_cfg "$arm" "$OUT/cfg-$arm.json"
  HIP_VISIBLE_DEVICES="$IDX" GPU_MAX_HW_QUEUES=6 XDG_CONFIG_HOME="$STRATA/.config" \
    setsid "$STRATA/.venv/bin/python" "$STRATA/serve/server.py" --engine strata \
      --config "$OUT/cfg-$arm.json" --port "$PORT" > "$OUT/engine-$arm.log" 2>&1 &
  pid=$!
  if ! wait_ready $pid; then
    echo "[$arm] boot FAILED"; tail -5 "$OUT/engine-$arm.log"; kill -TERM -$pid 2>/dev/null || true; continue
  fi
  echo "[$arm] serving"
  "$PY" "$ROOT/scripts/bench_http.py" --url "$URL" --arm "$arm" --model bench \
      --conns "$CONNS" --repeats "$REPEATS" --suites "$SUITES" --out "$OUT/$arm-http.json" || echo "[$arm] http suite failed"
  "$PY" "$ROOT/scripts/bench_spec_strata.py" --url "$URL" --arm "$arm" --out "$OUT/$arm-spec.json" || echo "[$arm] spec suite failed"
  if [ "$BETTERBENCH" = "1" ]; then
    L80 betterbench --endpoint "$URL/v1" --model bench --out "$OUT/$arm-betterbench.json" \
      -- --no-update-check 2>&1 | tee "$OUT/$arm-betterbench.log" || echo "[$arm] betterbench failed"
  fi
  kill -TERM -$pid 2>/dev/null || kill "$pid" 2>/dev/null
  sleep 8; kill -KILL -$pid 2>/dev/null || true
  sleep 3
done
echo "arms done: $ARMS"
