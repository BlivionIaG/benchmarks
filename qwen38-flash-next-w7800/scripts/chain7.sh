#!/usr/bin/env bash
# Best-fit c=4 batching test for the W7800: 4 slots with --kv-resident 32768
# (the fork's own 1-GPU recipe) so each slot has a 32K resident KV window and
# the freed VRAM feeds expert slots. Engine flags live in a config copy.
set -uo pipefail
H=/home/chenco_adm; B=$H/bench-w7800; R=$H/strata/Strata-rdna3; URL=http://127.0.0.1:18220
LOG=$H/strata/logs/chain7.log; exec >>"$LOG" 2>&1
echo "=== $(date -Is) chain7 start (4 slots, kv-resident 32768)"
up(){ curl -s -o /dev/null -w "%{http_code}" "$URL/v1/models" 2>/dev/null; }

pkill -f "chain6" 2>/dev/null
pkill -f "serve/server[.]py --engine" 2>/dev/null
sleep 3

C=$H/strata/Strata-data/q4-1gpu-b4.config.json
python3 - "$H/strata/Strata-data/q4-1gpu.config.json" "$C" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); a=c["args"]
if "--batch-mtp" not in a: a.append("--batch-mtp")
for i,x in enumerate(a):
    if x == "--kv-resident":
        print("kv-resident %s -> 32768" % a[i+1]); a[i+1] = "32768"
c["log"]=sys.argv[2]+".engine.log"
json.dump(c,open(sys.argv[2],"w"),indent=1)
PY

cd "$R"
: > "$C.engine.log"
( setsid nohup ./.venv/bin/python serve/server.py --engine strata --config "$C" \
    --host 127.0.0.1 --port 18220 --parallel 4 >>"$H/strata/logs/serve-b4.log" 2>&1 & )
for _ in $(seq 1 90); do [ "$(up)" = "200" ] && break; sleep 10; done
echo "-- up=$(up)"
grep -E "parallel requests" "$H/strata/logs/serve-b4.log" | head -2
grep -E "MiB of VRAM free" "$C.engine.log" | tail -2
tail -3 "$C.engine.log"
[ "$(up)" = "200" ] || { echo "BOOT FAIL"; exit 6; }

cd "$B"
.venv/bin/python scripts/bench_http.py --url "$URL" --arm b4kv32 --model qwen-flash-q4 \
  --conns 1,2,4 --repeats 2 --suites perf --out "$B/results/b4kv32-http.json" --ssh-host localhost \
  > "$B/results/b4kv32-http.log" 2>&1
echo "-- bench rc=$?"
echo "-- mid-run state check:"; curl -s "$URL/metrics" | head -c 220; echo
grep -E "^\[perf\]" "$B/results/b4kv32-http.log" | tail -12
echo "=== $(date -Is) chain7 done"
