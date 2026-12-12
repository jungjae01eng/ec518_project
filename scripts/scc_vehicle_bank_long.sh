#!/usr/bin/env bash
# SCC entry point for the versioned vehicle-bank experiment. Submit preflight
# and training as separate jobs; neither mode retries a failed CARLA process.
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ec518_vehicle_bank
#$ -pe omp 8
#$ -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=48:00:00,mem_per_core=8G
#$ -notify
set -euo pipefail

MODE=${1:-}
if [[ "$MODE" != preflight && "$MODE" != train ]]; then
  echo 'Usage: scc_vehicle_bank_long.sh preflight|train' >&2
  exit 2
fi
: "${JOB_ID:?Submit this script through qsub}"
: "${CUDA_VISIBLE_DEVICES:?SCC must assign exactly one GPU}"
: "${EC518_DEPLOY:?Absolute immutable source deployment required}"
: "${EC518_PYTHON:?Absolute verified Python environment required}"
: "${EC518_CARLA_ROOT:?Absolute CARLA 0.9.15 root required}"
: "${EC518_SETTINGS:?Absolute prepared run settings required}"
: "${EC518_OUTPUT_ROOT:?Absolute output root required}"
: "${EC518_TORCH_HOME:?Absolute EfficientNet cache root required}"
: "${EC518_VULKAN_SELECTOR:?Transferred selector from the verified SCC diagnostic required}"

for path in "$EC518_DEPLOY" "$EC518_CARLA_ROOT" "$EC518_OUTPUT_ROOT" "$EC518_TORCH_HOME"; do
  [[ "$path" = /* ]] || { echo "Expected absolute path: $path" >&2; exit 2; }
done
for path in "$EC518_PYTHON" "$EC518_SETTINGS" "$EC518_VULKAN_SELECTOR"; do
  [[ "$path" = /* && -f "$path" ]] || { echo "Missing absolute file: $path" >&2; exit 2; }
done
printf '%s  %s\n' \
  39a3428f69b8fed811fae397129fb655fc117ee896c38cc97604390ef79ac6ca \
  "$EC518_VULKAN_SELECTOR" | sha256sum --quiet -c -

cd "$EC518_DEPLOY"
[[ -f SOURCE_SHA256SUMS ]] || { echo 'Missing source manifest' >&2; exit 2; }
sha256sum --quiet -c SOURCE_SHA256SUMS
[[ -x "$EC518_PYTHON" ]] || { echo 'Python is not executable' >&2; exit 2; }
CARLA_BINARY="$EC518_CARLA_ROOT/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
[[ -x "$CARLA_BINARY" ]] || { echo 'CARLA binary is not executable' >&2; exit 2; }
if ldd "$CARLA_BINARY" | grep -q 'not found'; then
  echo 'CARLA has unresolved shared libraries' >&2
  exit 2
fi

mkdir -p "$EC518_OUTPUT_ROOT"
exec 8>"$EC518_OUTPUT_ROOT/.vehicle-bank-long.lock"
flock -n 8 || { echo 'Another vehicle-bank SCC job owns this output root' >&2; exit 1; }
JOB_DIR="$EC518_OUTPUT_ROOT/job-$JOB_ID"
mkdir "$JOB_DIR"
exec > >(tee -a "$JOB_DIR/job.log") 2>&1
echo "Mode: $MODE; job: $JOB_ID; host: $(hostname); source: $EC518_DEPLOY"
date -Is

export PYTHONPATH="$EC518_DEPLOY:$EC518_DEPLOY/av_rig_design/cross_view_transformers"
export TORCH_HOME="$EC518_TORCH_HOME" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/ec518-vehicle-bank-mpl-$JOB_ID"
mkdir -p "$MPLCONFIGDIR"

# Bind the Python learner and Vulkan renderer to the scheduler-assigned GPU.
GPU_UUID=$("$EC518_PYTHON" -B - <<'PY'
import ctypes
import uuid
import carla
import torch
import pytorch_lightning as pl
if torch.__version__ != '1.11.0+cu113' or pl.__version__ != '1.6.2':
    raise SystemExit('Expected verified Torch 1.11.0+cu113 / Lightning 1.6.2 environment')
if torch.cuda.device_count() != 1:
    raise SystemExit('Expected exactly one scheduler-visible CUDA device')
properties = torch.cuda.get_device_properties(0)
if 'L40S' not in properties.name or properties.total_memory < 44 * 2**30:
    raise SystemExit('Expected an allocated L40S with at least 44 GiB')
driver = ctypes.CDLL('libcuda.so.1')
def checked(code):
    if code:
        raise SystemExit('CUDA driver UUID query failed: ' + str(code))
checked(driver.cuInit(0))
device = ctypes.c_int()
checked(driver.cuDeviceGet(ctypes.byref(device), 0))
raw = (ctypes.c_ubyte * 16)()
checked(driver.cuDeviceGetUuid(ctypes.byref(raw), device))
print('GPU-' + str(uuid.UUID(bytes=bytes(raw))))
PY
)
echo "Assigned GPU: $GPU_UUID"
nvidia-smi -i "$GPU_UUID" > "$JOB_DIR/gpu-before.txt"
GPU_BUS=$(nvidia-smi -i "$GPU_UUID" --query-gpu=pci.bus_id --format=csv,noheader | tr '[:upper:]' '[:lower:]' | tr -d ' ')
GPU_BUS=${GPU_BUS: -12}
DRI_CANDIDATE="pci-${GPU_BUS//[:.]/_}"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export VK_INSTANCE_LAYERS=VK_LAYER_MESA_device_select
export MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1
unset DISPLAY NODEVICE_SELECT
DRI_PRIME=$("$EC518_PYTHON" -B "$EC518_VULKAN_SELECTOR" "${GPU_UUID#GPU-}" "$DRI_CANDIDATE")
export DRI_PRIME
echo "Vulkan DRI_PRIME: $DRI_PRIME"

# The prepared settings bind this job to two independent map/server port blocks.
mapfile -t RUN_FIELDS < <("$EC518_PYTHON" -B - "$EC518_SETTINGS" "$MODE" <<'PY'
import json
import sys
from pathlib import Path
settings = json.loads(Path(sys.argv[1]).read_text())
mode = sys.argv[2]
server = settings['server']
if (server.get('host') != '127.0.0.1' or server.get('owned') is not True
        or 'validation_port' not in server):
    raise SystemExit('SCC requires two owned localhost CARLA servers')
expected_stop = 18 if mode == 'preflight' else 5004
if (settings['stop_timesteps'] != expected_stop
        or settings['pm_schedule']['total_steps'] != 30024
        or (settings['resume'] is None) != (mode == 'preflight')):
    raise SystemExit('Settings do not match the declared preflight/full boundary')
output = Path(settings['output'])
if not output.is_absolute() or output.exists():
    raise SystemExit('Use a fresh absolute PPO output directory')
print(server['port'])
print(server['validation_port'])
print(output)
print(settings['panels'])
PY
)
[[ ${#RUN_FIELDS[@]} -eq 4 ]] || { echo 'Could not parse prepared settings' >&2; exit 2; }
TRAIN_PORT=${RUN_FIELDS[0]}
VAL_PORT=${RUN_FIELDS[1]}
RUN_OUTPUT=${RUN_FIELDS[2]}
BANK_MANIFEST=${RUN_FIELDS[3]}
echo "PPO output: $RUN_OUTPUT; bank: $BANK_MANIFEST; ports: $TRAIN_PORT/$VAL_PORT"

# Verify the original donor, constructor cache, and free ports before launch.
"$EC518_PYTHON" -B - "$EC518_SETTINGS" "$TORCH_HOME" "$TRAIN_PORT" "$VAL_PORT" <<'PY'
import hashlib
import json
import shutil
import socket
import sys
from pathlib import Path
settings = json.loads(Path(sys.argv[1]).read_text())
cache = Path(sys.argv[2]) / 'hub/checkpoints/efficientnet-b4-6ed6700e.pth'
if not cache.is_file():
    raise SystemExit('EfficientNet constructor weights are absent: ' + str(cache))
if hashlib.sha256(cache.read_bytes()).hexdigest() != '6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959':
    raise SystemExit('EfficientNet constructor weights have the wrong checksum')
expected = '6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676'
for key in ('perception_checkpoint', 'policy_initializer'):
    path = Path(settings[key])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit('Verified vehicle donor mismatch: ' + key)
bank = json.loads(Path(settings['panels']).read_text())
ports = [int(sys.argv[3]), int(sys.argv[4])]
all_ports = [port + delta for port in ports for delta in range(3)]
all_ports += list(bank['traffic_manager_ports'].values())
if len(set(all_ports)) != len(all_ports):
    raise SystemExit('CARLA and traffic-manager port ranges overlap')
for port in all_ports:
    with socket.socket() as probe:
        probe.bind(('0.0.0.0', port))
if shutil.disk_usage(Path(settings['output']).parent).free < 16 * 2**30:
    raise SystemExit('Keep at least 16 GiB free for checkpoints and reserve')
print('Inputs, donor and ports passed; free bytes:', shutil.disk_usage(Path(settings['output']).parent).free)
PY

PROFILE=av_rig_design/configs/vehicle_bank_long5004.yaml
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$EC518_SETTINGS" > "$JOB_DIR/admission.log" 2>&1
if [[ "$MODE" = train ]]; then
  : "${EC518_PREFLIGHT_MARKER:?Provide the successful preflight receipt}"
  "$EC518_PYTHON" -B - "$EC518_PREFLIGHT_MARKER" "$EC518_SETTINGS" <<'PY'
import json
import sys
from pathlib import Path
receipt = json.loads(Path(sys.argv[1]).read_text())
settings = json.loads(Path(sys.argv[2]).read_text())
resume = Path(settings['resume']).resolve()
resume_receipt = json.loads((resume / 'checkpoint.json').read_text())
if (receipt.get('status') != 'passed' or receipt.get('timesteps') != 36
        or receipt.get('rendered_rgb_probes') != 2
        or resume_receipt.get('timesteps', 0) < 36):
    raise SystemExit('Full job requires the completed recovery preflight and a checkpoint at or after 36')
anchor = Path(receipt['checkpoint']).resolve()
checkpoint = resume
visited = set()
while checkpoint != anchor:
    if checkpoint in visited:
        raise SystemExit('Recovery checkpoint ancestry has a cycle')
    visited.add(checkpoint)
    run = checkpoint.parent
    prior = json.loads((run / 'run.json').read_text())['settings']['resume']
    if prior is None:
        raise SystemExit('Recovery checkpoint does not descend from the verified preflight')
    checkpoint = Path(prior).resolve()
print('Verified recovery lineage to preflight:', len(visited), 'prior run(s)')
PY
  "$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
    --run-settings "$EC518_SETTINGS" --verify-restore > "$JOB_DIR/restore.log" 2>&1
fi

PIDS=()
WORKER=''
TELEMETRY=''
cleanup() {
  status=$?
  trap - EXIT INT TERM USR1 USR2
  trap '' INT TERM USR1 USR2
  if [[ -n "$WORKER" ]]; then kill -TERM -- "-$WORKER" 2>/dev/null || true; fi
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  [[ -z "$TELEMETRY" ]] || kill "$TELEMETRY" 2>/dev/null || true
  sleep 2
  if [[ -n "$WORKER" ]]; then kill -KILL -- "-$WORKER" 2>/dev/null || true; wait "$WORKER" 2>/dev/null || true; fi
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done
  [[ -z "$TELEMETRY" ]] || wait "$TELEMETRY" 2>/dev/null || true
  echo "SCC $MODE job $JOB_ID finished with status $status; logs: $JOB_DIR"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM USR1 USR2
ulimit -c 0

for entry in "$TRAIN_PORT:Town03_Opt" "$VAL_PORT:Town05_Opt"; do
  port=${entry%%:*}
  map=${entry#*:}
  (cd "$EC518_CARLA_ROOT"; exec setsid "$CARLA_BINARY" CarlaUE4 \
    -RenderOffScreen -quality-level=Low -ResX=320 -ResY=180 -nosound -unattended \
    -stdout -FullStdOutLogOutput "-abslog=$JOB_DIR/unreal-$port.log" \
    "-carla-rpc-port=$port") > "$JOB_DIR/carla-$port.log" 2>&1 &
  PIDS+=("$!")
  # The Python probe loads only the world owned by this job and destroys its sensor.
  "$EC518_PYTHON" -B - "$port" "$map" "$JOB_DIR" <<'PY'
import json
import queue
import sys
import time
from pathlib import Path
import carla
import numpy as np
from av_rig_design.simulation.provider import _empty_async
port, map_name, directory = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
deadline = time.monotonic() + 180
while True:
    client = carla.Client('127.0.0.1', port)
    client.set_timeout(5.)
    try:
        if client.get_server_version() != '0.9.15':
            raise ValueError('Expected CARLA 0.9.15')
        world = client.get_world()
        break
    except RuntimeError:
        if time.monotonic() >= deadline:
            raise
        time.sleep(3)
client.set_timeout(120.)
_empty_async(world)
if world.get_map().name.rsplit('/', 1)[-1] != map_name:
    world = client.load_world(map_name)
_empty_async(world)
if world.get_map().name.rsplit('/', 1)[-1] != map_name:
    raise RuntimeError('CARLA loaded the wrong map')
camera = world.get_blueprint_library().find('sensor.camera.rgb')
for key, value in (('image_size_x', '400'), ('image_size_y', '224'), ('fov', '90')):
    camera.set_attribute(key, value)
pose = world.get_map().get_spawn_points()[0]
pose.location.z += 2.
frames = queue.Queue()
sensor = world.spawn_actor(camera, pose)
try:
    sensor.listen(frames.put)
    frame = frames.get(timeout=30.)
    rgb = np.frombuffer(frame.raw_data, dtype=np.uint8).reshape(frame.height, frame.width, 4)[:, :, :3]
    if rgb.shape != (224, 400, 3) or not np.any(rgb != rgb[0, 0]):
        raise RuntimeError('Rendered RGB is empty or has wrong shape')
    receipt = dict(status='passed', map=map_name, port=port, server_version=client.get_server_version(),
                   client_version=client.get_client_version(), carla_package=carla.__file__,
                   frame=int(frame.frame), shape=list(rgb.shape), rgb_std=float(rgb.std()))
    (directory / f'rgb-{port}.json').write_text(json.dumps(receipt, indent=2) + '\n')
finally:
    sensor.stop()
    if not sensor.destroy():
        raise RuntimeError('Preflight camera cleanup did not complete')
print('CARLA RPC + rendered RGB passed:', map_name, port, flush=True)
PY
done

# Record combined rendering memory and keep telemetry through PPO/PM updates.
nvidia-smi -i "$GPU_UUID" > "$JOB_DIR/gpu-both-servers.txt"
(
  while true; do
    date -Is
    nvidia-smi -i "$GPU_UUID" --query-gpu=memory.used,memory.free,utilization.gpu \
      --format=csv,noheader,nounits || exit
    sleep 10
  done
) > "$JOB_DIR/gpu-telemetry.log" 2>&1 &
TELEMETRY=$!

run_worker() {
  local label=$1 settings=$2
  shift 2
  setsid "$EC518_PYTHON" -B -u -m av_rig_design.pipeline.experiment "$PROFILE" \
    --run-settings "$settings" "$@" > "$JOB_DIR/$label.log" 2>&1 &
  WORKER=$!
  local code=0
  wait "$WORKER" || code=$?
  WORKER=''
  tail -n 25 "$JOB_DIR/$label.log"
  if (( code != 0 )); then
    echo "$label failed with status $code; no automatic retry"
    exit "$code"
  fi
}

if [[ "$MODE" = preflight ]]; then
  run_worker baselines "$EC518_SETTINGS" --baselines
fi
run_worker ppo "$EC518_SETTINGS" --execute

# A complete preflight proves a real PPO update and six distinct PM samples.
"$EC518_PYTHON" -B - "$RUN_OUTPUT" "$JOB_DIR" "$MODE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
output, job, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
summary = json.loads((output / 'summary.json').read_text())
stop = 18 if mode == 'preflight' else 5004
checkpoint = output / f'checkpoint-{stop:08d}'
receipt = json.loads((checkpoint / 'checkpoint.json').read_text())
if ((output / 'INCOMPLETE').exists() or summary.get('status') != 'completed_bounded_run'
        or summary.get('timesteps') != stop or receipt.get('timesteps') != stop):
    raise SystemExit('Incomplete PPO result or paired checkpoint')
for name, expected in receipt['sha256'].items():
    if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != expected:
        raise SystemExit('Paired checkpoint hash failed: ' + name)
if mode == 'preflight':
    rows = [json.loads(line) for line in (output / 'transitions.jsonl').read_text().splitlines()]
    rollouts = [json.loads(line) for line in (output / 'rollouts.jsonl').read_text().splitlines()]
    if (len(rows) != 18 or len(rollouts) != 1 or rollouts[0]['decisions'] != 18
            or not any(row['pm_updates'] == 6 for row in rows)):
        raise SystemExit('Preflight did not include six real PM updates')
    for row in rows:
        info = row['information']
        if row['pm_updates']:
            masks = info['training_vehicle_hashes']
            if row['pm_updates'] != 6 or len(masks) != 6 or len(set(masks)) != 6:
                raise SystemExit('Nonempty decision did not train on six distinct vehicle targets')
            if len(info['validation_scene_ids']) != 3:
                raise SystemExit('Historical design-validation panel changed')
    if (rollouts[0].get('ppo_optimization_epochs') != 10
            or rollouts[0].get('ppo_optimizer_steps') != 30
            or summary.get('pm_optimizer_steps') != sum(row['pm_updates'] for row in rows)):
        raise SystemExit('PPO optimization did not complete')
marker = dict(status='passed', checkpoint=str(checkpoint), timesteps=stop,
              pm_optimizer_steps=summary['pm_optimizer_steps'])
(job / ('step18-passed.json' if mode == 'preflight' else 'train-passed.json')).write_text(
    json.dumps(marker, indent=2) + '\n')
print('Verified complete paired PPO checkpoint:', checkpoint)
PY
if [[ "$MODE" = preflight ]]; then
  # Exercise a fresh-process recovery on the same source and bank before the
  # operator is allowed to submit a separate 5,004-decision job.
  RECOVERY_SETTINGS="$JOB_DIR/recovery36-settings.json"
  RECOVERY_OUTPUT="$JOB_DIR/recovery36"
  "$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
    --prepare-long-resume "$RECOVERY_SETTINGS" \
    --original-settings "$EC518_SETTINGS" \
    --resume-checkpoint "$RUN_OUTPUT/checkpoint-00000018" \
    --output "$RECOVERY_OUTPUT" --stop-timesteps 36 > "$JOB_DIR/recovery-settings.log" 2>&1
  "$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
    --run-settings "$RECOVERY_SETTINGS" --verify-restore > "$JOB_DIR/recovery-restore.log" 2>&1
  run_worker recovery36 "$RECOVERY_SETTINGS" --execute
  "$EC518_PYTHON" -B - "$RECOVERY_OUTPUT" "$JOB_DIR" "$RUN_OUTPUT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
output, job, original = (Path(value) for value in sys.argv[1:4])
summary = json.loads((output / 'summary.json').read_text())
checkpoint = output / 'checkpoint-00000036'
receipt = json.loads((checkpoint / 'checkpoint.json').read_text())
if ((output / 'INCOMPLETE').exists() or summary.get('status') != 'completed_bounded_run'
        or summary.get('initial_timesteps') != 18 or summary.get('timesteps') != 36
        or receipt.get('timesteps') != 36):
    raise SystemExit('Recovery did not finish a second complete PPO rollout')
rollouts = [json.loads(line) for line in (output / 'rollouts.jsonl').read_text().splitlines()]
if (len(rollouts) != 1 or rollouts[0]['decisions'] != 18
        or rollouts[0].get('ppo_optimization_epochs') != 10
        or rollouts[0].get('ppo_optimizer_steps') != 30):
    raise SystemExit('Fresh-process recovery did not complete a PPO optimization')
for name, expected in receipt['sha256'].items():
    if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != expected:
        raise SystemExit('Recovery checkpoint hash failed: ' + name)
for rgb_path in sorted(job.glob('rgb-*.json')):
    rgb = json.loads(rgb_path.read_text())
    if (rgb.get('status') != 'passed' or rgb.get('server_version') != '0.9.15'
            or rgb.get('shape') != [224, 400, 3] or rgb.get('rgb_std', 0) <= 0):
        raise SystemExit('Both live CARLA RGB probes must pass')
if len(list(job.glob('rgb-*.json'))) != 2:
    raise SystemExit('Missing RGB probe for one fixed-map server')
marker = dict(status='passed', checkpoint=str(checkpoint), timesteps=36,
              recovered_from=str(original / 'checkpoint-00000018'),
              pm_optimizer_steps=summary['pm_optimizer_steps'],
              rendered_rgb_probes=2)
(job / 'preflight-passed.json').write_text(json.dumps(marker, indent=2) + '\n')
print('Verified fresh-process recovery through decision 36:', checkpoint)
PY
fi
date -Is
