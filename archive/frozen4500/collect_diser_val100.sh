#!/usr/bin/env bash
# Collect the historical 100-scene validation cohort while other CARLA jobs are idle.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
python="${EC518_PYTHON:-$repo/.venv/bin/python}"
output="$repo/datasets/20261121_multitask_pretrain_25k_v2_val100"
if tmux -L default has-session -t '=ec518-diser-random-25k' 2>/dev/null; then
    echo 'Refusing VAL collection while the production TRAIN session is active.' >&2
    exit 1
fi
if pgrep -af '[C]arlaUE4|[d]iser_25k_launcher|[d]ata_collection.diser_dataset'; then
    echo 'Refusing VAL collection while another collector or CARLA is active.' >&2
    exit 1
fi
mode=--new
[[ ! -e "$output" ]] || mode=--resume
exec "$python" -B -m av_rig_design.data_collection.diser_dataset "$mode" \
    --config av_rig_design/configs/diser_random_six_val100_v2.yaml \
    --output "$output" --split val \
    --server-root "${CARLA_ROOT:-$repo/assets/carla/0.9.15}" --port 2076 --tm-port 8176
