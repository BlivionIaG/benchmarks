#!/usr/bin/env bash
# BetterBench on the live production server, then the drafter sweep with the port free.
# Runs on par1-cs25 (box). Results land in ~/bench-w7800/results/.
set -uo pipefail
H=/home/chenco_adm; B=$H/bench-w7800; URL=http://127.0.0.1:18220
LOG=$H/strata/logs/bench-chain2.log; exec >>"$LOG" 2>&1
echo "=== $(date -Is) chain2 start"
up() { curl -s -o /dev/null -w '%{http_code}' "$URL/v1/models" 2>/dev/null; }

echo "-- betterbench (server up=$(up))"
"$H/.local/bin/L80" betterbench --endpoint "$URL/v1" --model qwen-flash-q4 \
    --note engine=strata-rdna3 --note "hardware=1x W7800 48GB" --note quant=UD-Q4_K_XL --note draft=mtp4 \
    --out "$B/results/tuned-betterbench.json" --payload-out "$B/results/tuned-betterbench-payload.json" --dry-run \
    > "$B/results/tuned-betterbench.log" 2>&1 || echo "L80 rc=$?"
ls -l "$B/results/tuned-betterbench.json" 2>/dev/null || echo "no betterbench json"

echo "-- stop production server"
S=$(pgrep -f "serve/server[.]py --engine strata --config /home/chenco_adm/strata/Strata-data/q4-1gpu" | head -1)
[ -n "${S:-}" ] && kill "$S" && echo "killed $S"
for _ in $(seq 1 40); do [ "$(up)" != "200" ] && break; sleep 2; done
echo "server up=$(up) (expect 000)"

echo "-- drafter sweep"
STRATA_SPEC_BENCH=1 "$H/strata/Strata-rdna3/.venv/bin/python" "$H/strata/tune_strata.py" \
    --variants tuned-spec0,tuned-spec2,tuned-spec4 --sizes 16000 --conc 1 --repeat 1 --out-tokens 256 \
    > "$H/strata/logs/spec-sweep2.log" 2>&1 || echo "sweep rc=$?"
echo "=== $(date -Is) chain2 done"
