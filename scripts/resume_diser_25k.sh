#!/usr/bin/env bash
# Continue a six-camera TRAIN run under its original acquisition and recovery checks.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec "$repo/.venv/bin/python" -B -m av_rig_design.data_collection.diser_25k_launcher resume "$@"
