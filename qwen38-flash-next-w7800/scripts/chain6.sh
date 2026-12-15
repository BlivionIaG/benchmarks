#!/usr/bin/env bash
# Batched-slot A/B for the W7800 Strata install. Engine flags live in a config copy;
# the server only takes --parallel. Logs to ~/strata/logs/chain6.log.
set -uo pipefail
H=/home/chenco_adm; B=$H/bench-w7800; R=$H/strata/Strata-rdna3; URL=http://127.0.0.1:18220
LOG=$H/strata/logs/chain6.log; exec >>"$LOG" 2>&1
echo "=== $(date -Is) chain6 start"
up(){ curl -s -o /dev/null -w "%{http_code}" "$URL/v1/models" 2>/dev/null; }

C=$H/strata/Strata-data/q4-1gpu-p4.config.json
python3 - "$H/strata/Strata-data/q4-1gpu.config.json" "$C" <<'PY'
import json,sys
c=json.load(open(sys.argv[1])); a=c["args"]
if "--batch-mtp" not in a: a.append("--batch-mtp")
c["log"]=sys.argv[2]+".engine.log"
json.dump(c,open(sys.argv[2],"w"),indent=1)
print("engine args now:", a)
PY

run() {
  local n=$1 tag=$2
  : > "$C.engine.log"
  ( cd "$R" && setsid nohup ./.venv/bin/python serve/server.py --engine strata --config "$C" \
      --host 127.0.0.1 --port 18220 --parallel "$n" >>"$H/strata/logs/serve-$tag.log" 2>&1 & )
  for _ in $(seq 1 90); do [ "$(up)" = "200" ] && break; sleep 10; done
  echo "-- $tag up=$(up)"
  grep -E "parallel requests" "$H/strata/logs/serve-$tag.log" | head -2
  echo "-- $tag engine tail:"; tail -5 "$C.engine.log" 2>/dev/null
  [ "$(up)" = "200" ] || return 1
  ( cd "$B" && .venv/bin/python scripts/bench_http.py --url "$URL" --arm "$tag" --model qwen-flash-q4 \
      --conns 1,2,4 --repeats 2 --suites perf --out "$B/results/$tag-http.json" --ssh-host localhost ) \
      >> "$B/results/$tag-http.log" 2>&1
  echo "-- $tag bench rc=$?"
  return 0
}

if run 4 p4mtp; then
  echo "== BetterBench concurrency ladder on 4 slots"
  $H/.local/bin/L80 betterbench --endpoint "$URL/v1" --model qwen-flash-q4 --concurrency \
    --note engine=strata-rdna3 --note slots=4 --note hardware="1x W7800 48GB" \
    --out "$B/results/parallel4-betterbench.json" \
    --payload-out "$B/results/parallel4-betterbench-payload.json" --dry-run \
    > "$B/results/parallel4-betterbench.log" 2>&1
  echo "bb rc=$?"
elif run 2 p2mtp; then
  :
else
  echo "== both slot counts failed"
fi
echo "=== $(date -Is) chain6 done"
