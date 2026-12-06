#!/usr/bin/env bash
# Run tp1, tp2, tp4 one after another; a failed arm does not stop the next one.
# Same environment as run_arm.sh (TREE, VENV, MODEL, SOURCE_SHA).
HERE=$(cd "$(dirname "$0")" && pwd)
for arm in ${ARMS:-tp1 tp2 tp4}; do
    echo "=== $arm $(date -u +%FT%TZ)"
    bash "$HERE/run_arm.sh" "$arm" "$@" || echo "=== $arm FAILED rc=$?"
    sleep 20
done
echo "=== all done $(date -u +%FT%TZ)"
