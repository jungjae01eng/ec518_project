#!/usr/bin/env bash
# Thin local launcher: Python owns CARLA groups; this shell owns telemetry only.
set -euo pipefail
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${EC518_PYTHON:-"$REPO/.venv/bin/python"}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
OUTPUT=''
for ((index=1;index<=$#;index++)); do
  if [[ "${!index}" == --output=* ]]; then
    OUTPUT=${!index}; OUTPUT=${OUTPUT#--output=}; break
  fi
  if [[ "${!index}" == --output ]]; then
    next=$((index + 1)); OUTPUT=${!next:-}; break
  fi
done
if [[ -z "$OUTPUT" ]]; then
  exec "$PY" -B "$REPO/scripts/distributed_ppo.py" "$@"
fi
mkdir -p "$OUTPUT"
# Refuse reuse before opening/truncating any evidence files.
exec 9>"$OUTPUT/.launcher.lock"
flock -n 9 || { echo 'This invocation directory already has a launcher.'; exit 1; }
test ! -e "$OUTPUT/invocation.json" || { echo 'Choose a fresh output directory.'; exit 1; }
TELEMETRY=''; WORKER=''
cleanup() {
  code=$?
  trap - EXIT
  trap '' INT TERM
  if [[ -n "$WORKER" ]]; then
    kill -TERM "$WORKER" 2>/dev/null || true
    wait "$WORKER" 2>/dev/null || true
  fi
  if [[ -n "$TELEMETRY" ]]; then
    kill -TERM "$TELEMETRY" 2>/dev/null || true
    wait "$TELEMETRY" 2>/dev/null || true
  fi
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=timestamp,uuid,name,memory.used,memory.total,utilization.gpu --format=csv --loop=5 \
    > "$OUTPUT/gpu.csv" 2> "$OUTPUT/gpu-telemetry.stderr.log" &
  TELEMETRY=$!
fi
"$PY" -B -u "$REPO/scripts/distributed_ppo.py" "$@" > >(tee "$OUTPUT/launcher.log") 2>&1 &
WORKER=$!
status=0
wait "$WORKER" || status=$?
WORKER=''
exit "$status"
