#!/usr/bin/env bash
# Reproducible runner for:
#   1. Live default arm (MTP N=7 adaptive): SpecBench + Extended (c=1..16, 4K..993K prefill+needle, vision)
#   2. Fixed-N SpecBench MTP sweep: N = 1, 2, 3, 4, 5, 7 (--no-mtp-adaptive-verification;
#      N=0 requires re-exporting the core with --include-no-mtp)
#
# Drives the HTTP client strictly on rank0 loopback (127.0.0.1:8000) and always restores
# the production systemd services on exit.
set -euo pipefail

RANK0_SSH="${RANK0_SSH:?set RANK0_SSH=user@host-rank0}"
RANK1_SSH="${RANK1_SSH:?set RANK1_SSH=user@host-rank1}"
RENDEZVOUS="${RENDEZVOUS:?set RENDEZVOUS=ip:29800}"
CORE_PATH="${CORE_PATH:?set CORE_PATH=/path/to/core}"
PUB_KEYS="${PUB_KEYS:?set PUB_KEYS=/path/to/development-publisher.json}"
MODEL_ID="${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
REMOTE_WORK="${REMOTE_WORK:-/tmp/ds41-bench}"
RANK0_SVC="${RANK0_SVC:-spark-ds41f-flare-rank0.service}"
RANK1_SVC="${RANK1_SVC:-spark-ds41f-flare-rank1.service}"

stop_temp_flare() {
  ssh -o BatchMode=yes "$RANK0_SSH" 'if [ -f /tmp/ds41-bench/flare_tmp.pid ]; then kill $(cat /tmp/ds41-bench/flare_tmp.pid) 2>/dev/null || true; rm -f /tmp/ds41-bench/flare_tmp.pid; fi' || true
  ssh -o BatchMode=yes "$RANK1_SSH" 'if [ -f /tmp/ds41-bench/flare_tmp.pid ]; then kill $(cat /tmp/ds41-bench/flare_tmp.pid) 2>/dev/null || true; rm -f /tmp/ds41-bench/flare_tmp.pid; fi' || true
  sleep 3
}

restore_systemd() {
  stop_temp_flare
  ssh -o BatchMode=yes "$RANK1_SSH" "sudo systemctl start $RANK1_SVC" || true
  ssh -o BatchMode=yes "$RANK0_SSH" "sudo systemctl start $RANK0_SVC" || true
}
trap restore_systemd EXIT

if [ "${SKIP_DEFAULT:-0}" != "1" ]; then
  echo "=== 1. Default live arm (N=7 adaptive): SpecBench + Extended (c=1..16, 4K..993K, vision) ==="
  ssh -o BatchMode=yes "$RANK0_SSH" "
  set -euo pipefail
  python3 $REMOTE_WORK/scripts/bench_flare_specbench.py \
    --base-url http://127.0.0.1:8000 \
    --model $MODEL_ID \
    --arm mtp7_adaptive \
    --dataset $REMOTE_WORK/datasets/specbench_frozen.json \
    --mode all \
    --max-tokens 512 \
    --out $REMOTE_WORK/raw/specbench_mtp7_adaptive.json \
    2>&1 | tee $REMOTE_WORK/raw/specbench_mtp7_adaptive.log
  "
fi

echo "=== 2. Stop systemd services for fixed-N MTP sweep (N=1, 2, 3, 4, 5, 7) ==="
ssh -o BatchMode=yes "$RANK0_SSH" "sudo systemctl stop $RANK0_SVC"
ssh -o BatchMode=yes "$RANK1_SSH" "sudo systemctl stop $RANK1_SVC"
sleep 3

start_arm() {
  local arm="$1"
  local extra_flags="$2"
  ssh -o BatchMode=yes "$RANK1_SSH" "
    nohup /usr/local/bin/flare run \
      --rank 1 --rendezvous $RENDEZVOUS \
      --embedding-table-storage disk --embedding-table-workers 8 \
      --kv-cache-limit memory \
      --publisher-keys $PUB_KEYS \
      $extra_flags \
      > $REMOTE_WORK/raw/serve_${arm}_rank1.log 2>&1 < /dev/null &
    echo \$! > $REMOTE_WORK/flare_tmp.pid
  "
  ssh -o BatchMode=yes "$RANK0_SSH" "
    nohup /usr/local/bin/flare run $CORE_PATH \
      --rank 0 --rendezvous $RENDEZVOUS \
      --host 127.0.0.1 --port 8000 --no-advertise \
      --served-model-name $MODEL_ID \
      --embedding-table-storage disk --embedding-table-workers 8 \
      --kv-cache-limit memory \
      --publisher-keys $PUB_KEYS \
      $extra_flags \
      > $REMOTE_WORK/raw/serve_${arm}_rank0.log 2>&1 < /dev/null &
    echo \$! > $REMOTE_WORK/flare_tmp.pid
  "
  ssh -o BatchMode=yes "$RANK0_SSH" "
    for i in \$(seq 1 90); do
      if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
        echo 'ready in '\${i}'s'
        exit 0
      fi
      sleep 1
    done
    echo 'ERROR: FLARE failed to become ready for $arm' >&2
    tail -n 40 $REMOTE_WORK/raw/serve_${arm}_rank0.log >&2
    exit 1
  "
}

for N in 1 2 3 4 5 7; do
  arm="mtp${N}_fixed"
  flags="--max-concurrency 1 --mtp-draft-tokens ${N} --no-mtp-adaptive-verification"
  start_arm "$arm" "$flags"
  ssh -o BatchMode=yes "$RANK0_SSH" "
    set -euo pipefail
    python3 $REMOTE_WORK/scripts/bench_flare_specbench.py \
      --base-url http://127.0.0.1:8000 \
      --model $MODEL_ID \
      --arm $arm \
      --dataset $REMOTE_WORK/datasets/specbench_frozen.json \
      --mode specbench \
      --max-tokens 512 \
      --out $REMOTE_WORK/raw/specbench_${arm}.json \
      2>&1 | tee $REMOTE_WORK/raw/specbench_${arm}.log
  "
  stop_temp_flare
done

echo "=== 3. Restoring production systemd services ==="
restore_systemd
trap - EXIT
ssh -o BatchMode=yes "$RANK0_SSH" "
  for i in \$(seq 1 90); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo 'production restored and healthy'
      exit 0
    fi
    sleep 1
  done
  exit 1
"
