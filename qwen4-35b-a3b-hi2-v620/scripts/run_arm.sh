#!/usr/bin/env bash
# Serve one Qwen4-35B-A3B HI2 arm with tools/rdna/serve_rdna.sh from a
# vllm-rdna (rdna_extras) checkout, run BetterBench against it, and leave raw
# artifacts in $OUT. Run on the GPU host.
#
#   TREE=/srv/bench/vllm-rdna VENV=/srv/bench/venv-7.14.0 \
#   MODEL=/srv/bench/models/Qwen4-35B-A3B-hi2-4bpw \
#   bash scripts/run_arm.sh tp1|tp2|tp4 [--quick]
#
# Cards default to a nested set on one PCIe domain (tp1=4, tp2=4,5, tp4=4,5,6,7);
# override with GPUS=. The script refuses to start when a target card already
# holds VRAM or reports load, because other jobs share the host.
set -euo pipefail

ARM=${1:?usage: run_arm.sh tp1|tp2|tp4 [--quick]}
QUICK=${2:-}
: "${TREE:?vllm-rdna checkout (rdna_extras)}"
: "${VENV:?python venv with the ROCm 7.14 torch stack}"
: "${MODEL:?path to Qwen4-35B-A3B-hi2-4bpw}"
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/../results}
PORT=${PORT:-18120}
SERVED=qwen4-35b-hi2
LOAD_TIMEOUT=${LOAD_TIMEOUT:-1800}
mkdir -p "$OUT"

case $ARM in
    tp1) RECIPE=qwen4-35b-hi2-tp1; GPUS=${GPUS:-4};       TP=1; EXTRA="" ;;
    tp2) RECIPE=qwen4-35b-hi2-tp2; GPUS=${GPUS:-4,5};     TP=2; EXTRA="" ;;
    # No TP=4 HI2 recipe ships: reuse the TP=2 recipe and override TP only.
    tp4) RECIPE=qwen4-35b-hi2-tp2; GPUS=${GPUS:-4,5,6,7}; TP=4; EXTRA="TP=4" ;;
    # TP=1 with MAXBAT=2048 (the launcher tip for c=8 without queuing); concurrency sweep only
    tp1m) RECIPE=qwen4-35b-hi2-tp1; GPUS=${GPUS:-4};      TP=1; EXTRA="MAXBAT=2048"; BB_FLAGS=--concurrency ;;
    *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac

# --- host-load gate: other jobs share this host; wait for a quiet CPU (load1 < MAX_LOAD) up to 20 min
MAX_LOAD=${MAX_LOAD:-25}
for _ in $(seq 1 120); do
    (( $(cut -d. -f1 /proc/loadavg) < MAX_LOAD )) && break
    sleep 10
done
echo "load1 at start: $(cut -d' ' -f1 /proc/loadavg)" | tee "$OUT/load_at_start_$ARM.txt"

# --- pre-flight: target cards idle, port free ---------------------------------
snap() { rocm-smi --showmeminfo vram --showuse --csv 2>/dev/null; }
snap > "$OUT/gpu_preflight_$ARM.csv" || true
IFS=, read -ra IDS <<< "$GPUS"
for i in "${IDS[@]}"; do
    used=$(rocm-smi -d "$i" --showmeminfo vram --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(int(next(iter(d.values()))["VRAM Total Used Memory (B)"]))')
    busy=$(rocm-smi -d "$i" --showuse --json | python3 -c 'import json,sys; d=json.load(sys.stdin); print(int(float(next(iter(d.values()))["GPU use (%)"])))')
    if (( used > 1<<30 || busy > 5 )); then
        echo "GPU $i busy (used=$used B, use=$busy %); refusing to start" >&2; exit 3
    fi
done
if ss -ltn "( sport = :$PORT )" | grep -q LISTEN; then echo "port $PORT in use" >&2; exit 3; fi

# --- sampler: per-card VRAM and load for all cards, every 10 s ---------------
python3 "$HERE/gpu_sampler.py" 10 > "$OUT/gpu_samples_$ARM.csv" &
SAMPLER=$!
cleanup() { kill "$SAMPLER" 2>/dev/null || true; kill -TERM -- -"$SERVER" 2>/dev/null || true; sleep 5; kill -KILL -- -"$SERVER" 2>/dev/null || true; }
trap cleanup EXIT

# --- serve ---------------------------------------------------------------------
# SOURCE_SHA: the rdna_extras commit whose tree $TREE matches (checked with rsync -rc against that commit)
(git -C "$TREE" rev-parse HEAD 2>/dev/null || echo "${SOURCE_SHA:?set SOURCE_SHA when TREE has no git metadata}") > "$OUT/source_$ARM.txt"
SERVE_ARGS=(RECIPE=$RECIPE MODEL="$MODEL" VENV="$VENV" HIP_VISIBLE_DEVICES=$GPUS HOST=127.0.0.1 PORT=$PORT ${EXTRA:+$EXTRA})
# Recipe default tokenizer plus usage.prompt_tokens_details, so BetterBench can confirm every request was cold.
SERVE_ARGS+=("EXTRA_ARGS=--tokenizer $MODEL/tokenizer-compat --enable-prompt-tokens-details")
echo "bash tools/rdna/serve_rdna.sh ${SERVE_ARGS[*]}" | sed "s#$MODEL#\$MODEL#g; s#$VENV#\$VENV#g" > "$OUT/serve_cmd_$ARM.txt"
PRINT=1 bash "$TREE/tools/rdna/serve_rdna.sh" "${SERVE_ARGS[@]}" 2>&1 | sed "s#$HOME#~#g; s#$MODEL#\$MODEL#g" > "$OUT/serve_plan_$ARM.txt"
t0=$(date +%s)
( cd "$TREE" && exec setsid bash tools/rdna/serve_rdna.sh "${SERVE_ARGS[@]}" ) > "$OUT/serve_$ARM.log" 2>&1 &
SERVER=$!

until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
    kill -0 $SERVER 2>/dev/null || { echo "server exited" >&2; exit 4; }
    (( $(date +%s) - t0 > LOAD_TIMEOUT )) && { echo "load timeout" >&2; exit 4; }
    sleep 5
done
echo "$(( $(date +%s) - t0 ))" > "$OUT/cold_load_s_$ARM.txt"
echo "ready after $(cat "$OUT/cold_load_s_$ARM.txt") s"

# --- smoke: text + vision ----------------------------------------------------
python3 "$HERE/smoke.py" --port "$PORT" --model "$SERVED" --out "$OUT/smoke_$ARM.json"

# --- BetterBench (dry run: publishing is a separate, explicit step) -----------
NOTES=(--note "engine=vllm-rdna rdna_extras (opengfx1030/vllm-rdna) $(cut -c1-9 "$OUT/source_$ARM.txt")"
       --note "hardware=${TP}x Radeon Pro V620 (gfx1030, 32 GB)"
       --note "tp=$TP" ${EXTRA:+--note "recipe_override=$EXTRA"} --note "quant=HI2 v5 4bpw" --note "spec=MTP=2")
L80 betterbench --endpoint "http://127.0.0.1:$PORT/v1" --model "$SERVED" "${NOTES[@]}" \
    --out "$OUT/betterbench_$ARM.json" --dry-run --payload-out "$OUT/payload_$ARM.json" ${BB_FLAGS:-} ${QUICK:+--quick} \
    2>&1 | tee "$OUT/betterbench_$ARM.log"
