#!/usr/bin/env bash
# SCC entry point for the V3 fresh-scene experiment. Prepared settings bound each job.
# No automatic retry, resume, or extension beyond the explicit stop decision.
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N ec518_mucar_v3
#$ -pe omp 8
#$ -l gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=48:00:00,mem_per_core=8G
#$ -notify
set -euo pipefail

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
# Admit only the historical vehicle profile and the two controlled two-task arms.
# Settings, donor and resume checks below are performed under this exact profile.
PROFILE=${EC518_PROFILE:-av_rig_design/configs/mucar_v3_vehicle.yaml}
case "$PROFILE" in
  av_rig_design/configs/mucar_v3_vehicle.yaml)
    EXPECTED_PROTOCOL=mucar_v3_fresh_v1 ;;
  av_rig_design/configs/mucar_v3_diser_vehicle_lane_vehicle_reward.yaml|\
  av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml)
    EXPECTED_PROTOCOL=diser_aligned_vehicle_lane_v1 ;;
  *) echo "Unsupported V3 SCC profile: $PROFILE" >&2; exit 2 ;;
esac
[[ -f "$PROFILE" ]] || { echo "Missing V3 SCC profile: $PROFILE" >&2; exit 2; }
[[ -x "$EC518_PYTHON" ]] || { echo 'Python is not executable' >&2; exit 2; }
CARLA_BINARY="$EC518_CARLA_ROOT/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
[[ -x "$CARLA_BINARY" ]] || { echo 'CARLA binary is not executable' >&2; exit 2; }
if ldd "$CARLA_BINARY" | grep -q 'not found'; then
  echo 'CARLA has unresolved shared libraries' >&2
  exit 2
fi

mkdir -p "$EC518_OUTPUT_ROOT"
exec 8>"$EC518_OUTPUT_ROOT/.mucar-v3.lock"
flock -n 8 || { echo 'Another V3 SCC job owns this output root' >&2; exit 1; }
JOB_DIR="$EC518_OUTPUT_ROOT/job-$JOB_ID"
mkdir "$JOB_DIR"
exec > >(tee -a "$JOB_DIR/job.log") 2>&1
echo "Protocol: $EXPECTED_PROTOCOL; profile: $PROFILE; job: $JOB_ID; host: $(hostname); source: $EC518_DEPLOY"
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

# Native encoder construction must remain offline on the compute node.
printf '%s  %s\n' \
  6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959 \
  "$TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth" | sha256sum --quiet -c -

# Validate immutable V3 inputs and the complete resume bundle before any RPC.
"$EC518_PYTHON" -B -m av_rig_design.pipeline.experiment "$PROFILE" \
  --run-settings "$EC518_SETTINGS" > "$JOB_DIR/admission.log" 2>&1
# Serialize port admission and server startup on a shared compute host. The
# lock is released after both listeners answer RPC, allowing distinct jobs to
# run together while overlapping port plans fail before touching either world.
exec 9>"/tmp/ec518-mucar-v3-port-start-${UID}.lock"
flock -w 900 9 || { echo 'Timed out waiting for local CARLA port startup lock' >&2; exit 2; }
mapfile -t RUN_FIELDS < <("$EC518_PYTHON" -B - "$EC518_SETTINGS" "$PROFILE" "$EXPECTED_PROTOCOL" <<'PYFIELDS'
import json, socket, sys
from pathlib import Path
from av_rig_design.pipeline.experiment import load_experiment_config
from av_rig_design.pipeline.fresh_experiment import _provider_types, load_settings, read_scene_configuration
config=load_experiment_config(sys.argv[2])
if config['protocol'] != sys.argv[3]:
    raise SystemExit('SCC profile protocol differs from selected arm')
s=load_settings(sys.argv[1],config)
provider_type,_,_=_provider_types(config)
p=provider_type(read_scene_configuration(s['fresh_scene']))
c=p.configuration
p.close()
if s['server']['host']!='127.0.0.1' or s['perception_device']!='cuda' or s['policy_device']!='cuda':
    raise SystemExit('SCC V3 settings require localhost and explicit CUDA devices')
if s['stop_timesteps'] not in (18,36,5004):
    raise SystemExit('Declare smoke18, recovery36 or bounded5004')
if s['stop_timesteps']==18 and s['resume'] is not None:
    raise SystemExit('Smoke18 starts from verified donor')
if s['stop_timesteps']>18:
    if s['resume'] is None:
        raise SystemExit('Complete smoke and recovery before longer jobs')
    previous=json.loads((Path(s['resume'])/'checkpoint.json').read_text())['timesteps']
    if (s['stop_timesteps']==36 and previous!=18) or (s['stop_timesteps']==5004 and previous<36):
        raise SystemExit('Resume boundary does not meet V3 smoke/recovery sequence')
ports=[c['port']+i for i in range(3)]+[s['server']['validation_port']+i for i in range(3)]+[c['tm_port']]
if len(set(ports))!=len(ports):
    raise SystemExit('V3 port blocks overlap')
for port in ports:
    with socket.socket() as sock:sock.bind(('0.0.0.0',port))
print(c['port']);print(s['server']['validation_port']);print(c['map_name']);print(c['development_map']);print(s['output']);print(s['stop_timesteps']);print(c['tm_port'])
PYFIELDS
)
[[ ${#RUN_FIELDS[@]} -eq 7 ]] || { echo 'V3 settings admission failed' >&2; exit 2; }
TRAIN_PORT=${RUN_FIELDS[0]}
VAL_PORT=${RUN_FIELDS[1]}
TRAIN_MAP=${RUN_FIELDS[2]}
VAL_MAP=${RUN_FIELDS[3]}
RUN_OUTPUT=${RUN_FIELDS[4]}
STOP=${RUN_FIELDS[5]}
TM_PORT=${RUN_FIELDS[6]}
MODE="v3-through-$STOP"
if [[ "$EXPECTED_PROTOCOL" == diser_aligned_vehicle_lane_v1 && "$RUN_OUTPUT" != "$EC518_OUTPUT_ROOT/"* ]]; then
  echo 'Two-task PPO output must be inside its independently locked output root' >&2
  exit 2
fi
echo "Ports: TRAIN $TRAIN_PORT-$((TRAIN_PORT+2)), DEV $VAL_PORT-$((VAL_PORT+2)), TM $TM_PORT; output: $RUN_OUTPUT"
if [[ "$STOP" != 18 ]]; then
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

for entry in "$TRAIN_PORT:$TRAIN_MAP" "$VAL_PORT:$VAL_MAP"; do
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
flock -u 9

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

# The V3 runner performs independent frozen development references and saves
# paired checkpoints. A failed job retains INCOMPLETE and is never retried here.
run_worker ppo "$EC518_SETTINGS" --execute
"$EC518_PYTHON" -B - "$RUN_OUTPUT" "$JOB_DIR" "$STOP" "$EXPECTED_PROTOCOL" "$PROFILE" <<'PYVERIFY'
import hashlib,json,sys
from pathlib import Path
output,job,stop=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])
expected_protocol,profile_path=sys.argv[4:6]
summary=json.loads((output/'summary.json').read_text())
checkpoint=output/('checkpoint-%08d'%stop)
receipt=json.loads((checkpoint/'checkpoint.json').read_text())
if (output/'INCOMPLETE').exists() or summary['status']!='completed_bounded_run' or summary['timesteps']!=stop:
    raise SystemExit('Incomplete V3 result')
profile=receipt['provenance']['profile']
if (receipt['timesteps']!=stop or profile['protocol']!=expected_protocol
        or set(receipt['sha256'])!={'policy.zip','training.pt'}):
    raise SystemExit('Unexpected V3 checkpoint boundary')
from av_rig_design.pipeline.experiment import load_experiment_config
if profile != load_experiment_config(profile_path):
    raise SystemExit('SCC checkpoint was produced under another reward profile')
for name,digest in receipt['sha256'].items():
    if hashlib.sha256((checkpoint/name).read_bytes()).hexdigest()!=digest:
        raise SystemExit('Checkpoint checksum mismatch')
rows=[json.loads(line) for line in (output/'transitions.jsonl').read_text().splitlines()]
if not rows or any(r['pm_updates']!=(2 if r['information']['requested_rig'] else 0) for r in rows):
    raise SystemExit('V3 PM update accounting differs')
if any(r['information']['validation_scene_ids'] for r in rows):
    raise SystemExit('Development data entered PPO transitions')
rollouts=[json.loads(line) for line in (output/'rollouts.jsonl').read_text().splitlines()]
if not rollouts or any(r['ppo_optimization_epochs']!=10 or r['ppo_optimizer_steps']!=30 for r in rollouts):
    raise SystemExit('PPO optimization did not complete')
if stop==18 and summary.get('distinct_train_targets',0)<2:
    raise SystemExit('Smoke did not establish different actual TRAIN vehicle targets')
(job/'passed.json').write_text(json.dumps(dict(status='passed',checkpoint=str(checkpoint),timesteps=stop,
    protocol=expected_protocol,profile=profile_path,rendered_rgb_probes=2),indent=2))
print('Verified bounded V3 paired checkpoint:',checkpoint)
PYVERIFY
date -Is
