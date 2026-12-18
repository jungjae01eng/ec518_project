#!/usr/bin/env bash
# One immutable B+C deployment; qualify the allocated GPU before production use.
# No CARLA, automatic retry, transfer, or configuration fallback is performed.
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -N mucar_stage1_bc
#$ -pe omp 8
#$ -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=48:00:00,mem_per_core=8G
set -euo pipefail

MODE="${1:-}"
[[ "$MODE" = qualify || "$MODE" = train || "$MODE" = recovery-study || "$MODE" = train-reviewed || "$MODE" = train-ablation ]] || { echo 'Usage: qsub ... scc_stage1_bc30k.sh qualify|train|recovery-study|train-reviewed|train-ablation' >&2; exit 2; }
if [[ "$MODE" = train-reviewed ]]; then
  : "${EC518_RECOVERY_REVIEW:?Absolute path to the separately reviewed admission}"
  : "${EC518_RECOVERY_REVIEW_SHA256:?Pin the reviewed receipt before submission}"
  [[ "$EC518_RECOVERY_REVIEW" = /* && "$EC518_RECOVERY_REVIEW_SHA256" =~ ^[0-9a-f]{64}$ ]]
  printf '%s  %s\n' "$EC518_RECOVERY_REVIEW_SHA256" "$EC518_RECOVERY_REVIEW" | sha256sum --quiet -c -
fi
if [[ "$MODE" = train-ablation ]]; then
  : "${EC518_ABLATION_PROFILE:?Use one locked 70/30 or 90/10 profile}"
  : "${EC518_BASELINE_REVIEW:?Pinned historical functional-recovery decision}"
  : "${EC518_BASELINE_REVIEW_SHA256:?Historical decision SHA-256}"
  [[ "$EC518_ABLATION_PROFILE" = vehicle_lane_stage1_bc30k_70_30_v1 || "$EC518_ABLATION_PROFILE" = vehicle_lane_stage1_bc30k_90_10_v1 ]]
  [[ "$EC518_BASELINE_REVIEW" = /* && "$EC518_BASELINE_REVIEW_SHA256" =~ ^[0-9a-f]{64}$ ]]
  printf '%s  %s\n' "$EC518_BASELINE_REVIEW_SHA256" "$EC518_BASELINE_REVIEW" | sha256sum --quiet -c -
fi
: "${JOB_ID:?Submit with qsub}"
: "${CUDA_VISIBLE_DEVICES:?Use the scheduler-assigned GPU}"
: "${EC518_DEPLOY:?Absolute immutable source deployment}"
: "${EC518_PYTHON:?Absolute verified SCC Python}"
: "${EC518_B_TRAIN:?Absolute B TRAIN split directory}"
: "${EC518_C_TRAIN:?Absolute C TRAIN split directory}"
: "${EC518_VAL_ROOT:?Absolute frozen1189 view or verified complete1500 split}"
: "${EC518_NUSCENES_CHECKPOINT:?Absolute original nuScenes initializer}"
: "${EC518_TORCH_HOME:?Absolute existing EfficientNet cache}"
: "${EC518_OUTPUT_ROOT:?Absolute new-experiment output root}"
for path in "$EC518_DEPLOY" "$EC518_PYTHON" "$EC518_B_TRAIN" "$EC518_C_TRAIN" \
  "$EC518_VAL_ROOT" "$EC518_NUSCENES_CHECKPOINT" "$EC518_TORCH_HOME" "$EC518_OUTPUT_ROOT"; do
  [[ "$path" = /* ]] || { echo "Expected absolute path: $path" >&2; exit 2; }
done
cd "$EC518_DEPLOY"
test -x "$EC518_PYTHON"
test -f SOURCE_SHA256SUMS
sha256sum --quiet -c SOURCE_SHA256SUMS
printf '%s  %s\n' 0da175d1503679aad7621761e6ebc9207569fe4822d8116fc45bb690f0d06d16 \
  "$EC518_NUSCENES_CHECKPOINT" | sha256sum --quiet -c -
printf '%s  %s\n' 6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959 \
  "$EC518_TORCH_HOME/hub/checkpoints/efficientnet-b4-6ed6700e.pth" | sha256sum --quiet -c -

# A single owner creates new outputs; previous run/checkpoint directories stay intact.
mkdir -p "$EC518_OUTPUT_ROOT"
exec 8>"$EC518_OUTPUT_ROOT/.stage1-bc.lock"
flock -n 8 || { echo 'Another Stage 1 job owns this output root' >&2; exit 1; }
JOB_DIR="$EC518_OUTPUT_ROOT/job-$JOB_ID"
mkdir "$JOB_DIR"
exec > >(tee "$JOB_DIR/job.log") 2>&1
printf 'Mode: %s; job: %s; host: %s; source: %s\n' "$MODE" "$JOB_ID" "$(hostname -s)" "$EC518_DEPLOY"
date -Is
export PYTHONPATH="$EC518_DEPLOY:$EC518_DEPLOY/av_rig_design/cross_view_transformers"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export TORCH_HOME="$EC518_TORCH_HOME"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mucar-bc-mpl-$JOB_ID"
mkdir -p "$MPLCONFIGDIR"
nvidia-smi > "$JOB_DIR/nvidia-smi-before.txt"

# The separate strict probe sets its own workspace; ordinary controls retain job9253112 settings.
if [[ "$MODE" = recovery-study ]]; then unset CUBLAS_WORKSPACE_CONFIG; fi

# Verify the existing runtime without installing packages or changing GPU visibility.
"$EC518_PYTHON" -B - "$JOB_DIR/runtime.json" <<'PY'
import json, platform, subprocess, sys
from pathlib import Path
import numpy, torch, pytorch_lightning
from av_rig_design.perception.stage1_training import numerical_backend
assert torch.__version__ == '1.11.0+cu113', torch.__version__
assert pytorch_lightning.__version__ == '1.6.2', pytorch_lightning.__version__
assert torch.cuda.device_count() == 1, 'Exactly one assigned GPU is required'
card = torch.cuda.get_device_properties(0)
assert (('L40S' in card.name and card.total_memory >= 44 * 2**30)
        or ('A100' in card.name and card.total_memory >= 75 * 2**30)), card
result = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
              lightning=pytorch_lightning.__version__, numpy=numpy.__version__,
              gpu_name=card.name, gpu_memory_bytes=card.total_memory,
              cudnn_version=torch.backends.cudnn.version(),
              driver_versions=sorted(set(subprocess.check_output(
                  ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines())),
              numerical_backend=numerical_backend())
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
PY
CONFIG=av_rig_design/configs/vehicle_lane_stage1_bc.yaml
if [[ "$MODE" = train-ablation ]]; then
  CONFIG="av_rig_design/configs/$EC518_ABLATION_PROFILE.yaml"
  test -f "$CONFIG"
fi
BASE=(--config "$CONFIG" --initializer "$EC518_NUSCENES_CHECKPOINT")
DATA=(--b-root "$EC518_B_TRAIN" --c-root "$EC518_C_TRAIN" --val-root "$EC518_VAL_ROOT")
if [[ -n "${EC518_VAL_MANIFEST_SHA256:-}" ]]; then
  DATA+=(--val-manifest-sha256 "$EC518_VAL_MANIFEST_SHA256")
fi
# A bounded recovery study reuses the old data admission, never its source identity.
if [[ "$MODE" = recovery-study ]]; then
  : "${EC518_PRIOR_JOB:?Original job9253112 directory}"
  : "${EC518_PRIOR_SOURCE:?Original immutable qualification2/source}"
  test -f "$EC518_PRIOR_JOB/admission/admission.json"
  (cd "$EC518_PRIOR_SOURCE" && sha256sum --quiet -c SOURCE_SHA256SUMS)
  sha256sum "$EC518_PRIOR_JOB/admission/admission.json" > "$JOB_DIR/prior-admission.sha256"
  STUDY=("${BASE[@]}" "${DATA[@]}" --admission "$EC518_PRIOR_JOB/admission/admission.json"
         --prior-source "$EC518_PRIOR_SOURCE" --device cuda)
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${STUDY[@]}" \
    --study-action seed --output "$JOB_DIR/seed"
  CUBLAS_WORKSPACE_CONFIG=:4096:8 "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${STUDY[@]}" \
    --study-action deterministic-probe --output "$JOB_DIR/deterministic-probe"
  for control in 0 1 2; do
    "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${STUDY[@]}" \
      --study-action trajectory --study-role control --study-seed "$JOB_DIR/seed" \
      --output "$JOB_DIR/control-$control"
  done
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification \
    --study-action envelope --study-seed "$JOB_DIR/seed" \
    --controls "$JOB_DIR/control-0" "$JOB_DIR/control-1" "$JOB_DIR/control-2" --output "$JOB_DIR/envelope"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${STUDY[@]}" \
    --study-action trajectory --study-role heldout --study-seed "$JOB_DIR/seed" \
    --envelope "$JOB_DIR/envelope/envelope.json" --output "$JOB_DIR/heldout"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${STUDY[@]}" \
    --study-action trajectory --study-role recovered --study-seed "$JOB_DIR/seed" \
    --reference "$JOB_DIR/heldout" --resume "$JOB_DIR/heldout/checkpoint-00000003" \
    --envelope "$JOB_DIR/envelope/envelope.json" --output "$JOB_DIR/recovered"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification \
    --study-action assess --study-seed "$JOB_DIR/seed" --reference "$JOB_DIR/heldout" \
    --resumed "$JOB_DIR/recovered" --envelope "$JOB_DIR/envelope/envelope.json" --output "$JOB_DIR/assessment"
  "$EC518_PYTHON" -B - "$JOB_DIR/assessment/assessment.json" <<'PYSTUDY'
import json, sys
result = json.load(open(sys.argv[1]))
print('Bounded recovery screen:', result['status'])
print('No production qualification or submission is performed by this diagnostic.')
if result['status'] != 'bounded_screen_passed':
    raise SystemExit(1)
PYSTUDY
  exit 0
fi

# Full production/legacy qualification admission remains unchanged.
"$EC518_PYTHON" -B -m av_rig_design.perception.stage1_training "${BASE[@]}" "${DATA[@]}" \
  --output "$JOB_DIR/admission" --device cpu --admit-only
"$EC518_PYTHON" -B - "$JOB_DIR/admission/admission.json" <<'PYADMIT'
import json, sys
admission = json.load(open(sys.argv[1]))
assert admission['status'] == 'admitted_without_training'
decoded = admission['native_decode']
assert decoded['status'] == 'passed'
assert decoded['records_per_source'] == {'B': 16, 'C': 16}
assert decoded['distinct_records'] == 32 and decoded['physical_batches'] == 12
assert decoded['decoded_subsets'] == 192 and decoded['camera_counts'] == [1, 2, 3, 4, 5, 6]
assert decoded['targets_unchanged']
PYADMIT

if [[ "$MODE" = qualify ]]; then
  # All five training phases are bounded; recovery phases use separate processes.
  "$EC518_PYTHON" -B -m unittest \
    tests.perception.test_stage1_bc_training tests.perception.test_stage1_bc_qualification -v \
    > "$JOB_DIR/cpu-recovery-tests.log" 2>&1
  QUALIFY=("${BASE[@]}" --b-root "$EC518_B_TRAIN" --c-root "$EC518_C_TRAIN"
           --admission "$JOB_DIR/admission/admission.json" --device cuda --updates 3)
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase stress --output "$JOB_DIR/six-camera"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase stress --max-lr --output "$JOB_DIR/six-camera-max-lr"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase reference --output "$JOB_DIR/reference"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase split --output "$JOB_DIR/split"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase resume --resume "$JOB_DIR/reference/checkpoint-00000001" --output "$JOB_DIR/resumed"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification \
    --phase compare --reference "$JOB_DIR/reference" --split "$JOB_DIR/split" \
    --resumed "$JOB_DIR/resumed" --output "$JOB_DIR/recovery"
  "$EC518_PYTHON" -B - "$JOB_DIR" <<'PY'
import json, math, sys
from collections import Counter
from pathlib import Path
from av_rig_design.perception.stage1_training import (
    load_configuration, source_identity, numerical_backend, sha256, verify_checkpoint)
root = Path(sys.argv[1])
read = lambda path: json.loads(path.read_text())
admission = read(root / 'admission/admission.json')
assert admission['status'] == 'admitted_without_training'
identity = admission['identity']
assert identity['source_sha256'] == source_identity()
assert identity['configuration'] == load_configuration('av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
assert identity['numerical_backend'] == numerical_backend()
for name, max_lr in [('six-camera', False), ('six-camera-max-lr', True)]:
    result = read(root / name / 'phase.json')
    assert result['status'] == 'passed' and result['device'] == 'cuda'
    assert not (root / name / 'INCOMPLETE').exists()
    assert result['kind'] == 'bc30k_hardware_recovery_qualification'
    assert result['identity'] == identity and result['phase'] == 'stress'
    assert result['max_lr_probe'] is max_lr and len(result['updates']) == 3
    assert result['final_step'] == 3 and result['sample_presentations'] == 48
    for row in result['updates']:
        assert row['physical_batch'] == 16 and row['cameras'] == 6
        assert Counter(row['source_datasets']) == {'B': 8, 'C': 8}
        assert len(set(row['sample_ids'])) == 16 and len(row['payload_sha256']) == 16
        assert all(math.isfinite(row[key]) for key in [
            'loss', 'gradient_norm_before_clip', 'gradient_norm_after_clip', 'lr', 'seconds', 'samples_per_second'])
        assert all(math.isfinite(value) for value in row['losses'].values())
        assert row['seconds'] > 0 and row['samples_per_second'] > 0
        assert row['gradient_norm_after_clip'] <= 5.001
        assert row['peak_reserved_bytes'] >= row['peak_allocated_bytes'] > 0
        assert row['host_peak_rss_bytes'] > 0
        assert row['host_available_bytes'] is not None and row['host_available_bytes'] > 0
        assert row['model_state_finite'] and row['optimizer_state_finite']
        assert row['scheduler_step'] == row['step']
        assert row['sample_presentations'] == row['step'] * 16
        if max_lr: assert row['lr'] == .004
        prediction = row['vehicle_prediction']
        assert 0 <= prediction['minimum'] <= prediction['mean'] <= prediction['maximum'] <= 1
        assert 0 <= prediction['foreground_cells'] <= prediction['cells']
        assert prediction['threshold'] == .4
        for task in ['vehicle', 'lane']:
            gradients = row['task_gradient_norms'][task]
            assert gradients['shared'] > 0 and gradients[task] > 0
            assert all(math.isfinite(value) for value in gradients.values())
# Only an independent-process reference/split/resume comparison can admit recovery.
recovery = read(root / 'recovery/comparison.json')
assert recovery['status'] == 'passed' and recovery['device'] == 'cuda'
assert recovery['identity'] == identity
assert recovery['criterion'] == {'atol': 1e-6, 'rtol': 1e-5}
assert recovery['final_step'] == 3 and recovery['sample_presentations'] == 48
assert len(set(recovery['distinct_process_ids'])) == 3 and recovery['exact_input_sequence']
for key in ['initial_state', 'immediate_restore']:
    assert recovery[key]['bit_exact'] and recovery[key]['equivalent']
assert recovery['split_boundary']['equivalent']
assert recovery['continuation']['equivalent']
assert not recovery['continuation']['mismatched_paths']
assert not (root / 'recovery/INCOMPLETE').exists()
verify_checkpoint(recovery['latest_checkpoint'], identity)
receipts = ['admission/admission.json', 'six-camera/phase.json', 'six-camera-max-lr/phase.json',
            'reference/phase.json', 'split/phase.json', 'resumed/phase.json', 'recovery/comparison.json']
result = dict(status='qualified', identity=identity, runtime=read(root / 'runtime.json'),
              qualification_directory=str(root.resolve()), recovery=recovery,
              receipt_sha256={name: sha256(root / name) for name in receipts})
(root / 'qualification.json').write_text(json.dumps(result, indent=2) + '\n')
print('SCC physical batch16 B+C and fresh-process recovery passed:', root / 'qualification.json')
PY
elif [[ "$MODE" = train-reviewed ]]; then
  # Separate admission for the reviewed A100 study. Historical gates stay unchanged.
  "$EC518_PYTHON" -B scripts/scc_stage1_bc_review.py verify \
    --review "$EC518_RECOVERY_REVIEW" --sha256 "$EC518_RECOVERY_REVIEW_SHA256" --job-dir "$JOB_DIR"
elif [[ "$MODE" = train-ablation ]]; then
  # Reuse historical capacity/recovery rationale; check this new objective on
  # real B+C data and verify its own fresh-process restore before fitting.
  "$EC518_PYTHON" -B - "$EC518_BASELINE_REVIEW" <<'PYREVIEW'
import json, sys
receipt = json.load(open(sys.argv[1]))
assert receipt['protocol'] == 'bc30k_reviewed_functional_recovery_v1'
assert receipt['decision'] == 'GO' and receipt['numerical_equivalence'] == 'unqualified'
assert receipt['historical_screen'] == 'no_go'
PYREVIEW
  QUALIFY=("${BASE[@]}" --b-root "$EC518_B_TRAIN" --c-root "$EC518_C_TRAIN"
           --admission "$JOB_DIR/admission/admission.json" --device cuda --updates 3)
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase stress --max-lr --output "$JOB_DIR/six-camera-max-lr"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase reference --output "$JOB_DIR/reference"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase split --output "$JOB_DIR/split"
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_qualification "${QUALIFY[@]}" \
    --phase resume --resume "$JOB_DIR/split/checkpoint-00000001" --output "$JOB_DIR/resumed"
  "$EC518_PYTHON" -B - "$JOB_DIR" "$CONFIG" "$EC518_BASELINE_REVIEW_SHA256" <<'PYABLATION'
import json, math, sys
from pathlib import Path
from av_rig_design.perception import stage1_training as train
from av_rig_design.perception.stage1_qualification import read_state
root, profile, baseline_sha = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
read = lambda name: json.loads((root / name / 'phase.json').read_text())
admission = json.loads((root / 'admission/admission.json').read_text())
cfg = train.load_configuration(profile)
identity = admission['identity']
assert admission['status'] == 'admitted_without_training' and admission['native_decode']['status'] == 'passed'
assert identity['configuration'] == cfg and identity['source_sha256'] == train.source_identity()
assert identity['numerical_backend'] == train.numerical_backend()
assert cfg['protocol'] in (train.VEHICLE70_PROTOCOL, train.VEHICLE90_PROTOCOL)
stress, reference, split, resumed = (read(name) for name in
    ('six-camera-max-lr', 'reference', 'split', 'resumed'))
assert len({row['process_token'] for row in (stress, reference, split, resumed)}) == 4
for name, row in zip(('six-camera-max-lr', 'reference', 'split', 'resumed'),
                     (stress, reference, split, resumed)):
    assert row['status'] == 'passed' and row['identity'] == identity and row['device'] == 'cuda'
    assert not (root / name / 'INCOMPLETE').exists()
    assert all(math.isfinite(update['loss']) and all(math.isfinite(x) for x in update['losses'].values())
               and math.isfinite(update['gradient_norm_before_clip'])
               and update['scheduler_step'] == update['step'] and
               update['optimizer_step_counts'] == [update['step']] for update in row['updates'])
assert stress['max_lr_probe'] and len(stress['updates']) == 3
assert all(update['cameras'] == 6 and update['physical_batch'] == 16 and update['lr'] == .004
           and all(update['task_gradient_norms'][task]['shared'] > 0 and
                   update['task_gradient_norms'][task][task] > 0 for task in ('vehicle', 'lane'))
           for update in stress['updates'])
assert [row['final_step'] for row in (reference, split, resumed)] == [3, 1, 3]
assert reference['initial_sampler'] == split['initial_sampler']
assert split['final_sampler'] == resumed['initial_sampler']
assert train.compare_states(read_state(root / 'reference', reference['initial_state']),
                            read_state(root / 'split', split['initial_state']))['bit_exact']
assert train.compare_states(read_state(root / 'split', split['boundary_state']),
                            read_state(root / 'resumed', resumed['initial_state']))['bit_exact']
keys = ('step', 'sample_presentations', 'physical_batch', 'cameras', 'batch_tensor_sha256',
        'sample_ids', 'source_datasets', 'payload_sha256', 'global_indices', 'selected_camera_indices')
for left, right in zip(reference['updates'], split['updates'] + resumed['updates']):
    assert all(left[key] == right[key] for key in keys), 'Matched continuation input differs'
train.verify_checkpoint(root / 'resumed/checkpoint-00000003', identity)
receipt = dict(status='admitted', criterion='exact_restore_and_finite_matched_continuation',
               numerical_equivalence='unqualified', identity=identity,
               historical_review_sha256=baseline_sha,
               phase_sha256={name: train.sha256(root / name / 'phase.json') for name in
                             ('six-camera-max-lr', 'reference', 'split', 'resumed')})
train.write_json(root / 'ablation-admission.json', receipt)
print('Separate weighted-objective admission passed:', root / 'ablation-admission.json')
PYABLATION
else
  : "${EC518_QUALIFICATION:?Path to successful qualification.json from this source/data/runtime}"
  "$EC518_PYTHON" -B - "$EC518_QUALIFICATION" "$JOB_DIR" <<'PY'
import json, sys
from pathlib import Path
from av_rig_design.perception.stage1_training import sha256, verify_checkpoint
qualification = json.loads(Path(sys.argv[1]).read_text())
root = Path(sys.argv[2])
admission = json.loads((root / 'admission/admission.json').read_text())
runtime = json.loads((root / 'runtime.json').read_text())
assert qualification['status'] == 'qualified'
assert qualification['identity'] == admission['identity'], 'Source/data/config/initializer changed since qualification'
assert qualification['runtime'] == runtime, 'Allocated hardware or dependency runtime differs from qualification'
qualification_root = Path(sys.argv[1]).resolve().parent
assert qualification_root == Path(qualification['qualification_directory']).resolve()
expected_receipts = {'admission/admission.json', 'six-camera/phase.json', 'six-camera-max-lr/phase.json',
                     'reference/phase.json', 'split/phase.json', 'resumed/phase.json', 'recovery/comparison.json'}
assert set(qualification['receipt_sha256']) == expected_receipts
for name, expected in qualification['receipt_sha256'].items():
    assert sha256(qualification_root / name) == expected, 'Qualification evidence changed: ' + name
verify_checkpoint(qualification['recovery']['latest_checkpoint'], qualification['identity'])
print('Production inputs match the qualified experiment')
PY
fi

if [[ "$MODE" = train || "$MODE" = train-reviewed || "$MODE" = train-ablation ]]; then
  OPTIONS=()
  if [[ -n "${EC518_RESUME:-}" ]]; then
    test -f "$EC518_RESUME/checkpoint.json"
    OPTIONS+=(--resume "$EC518_RESUME")
  fi
  # The locked profile supplies exactly75,000 cumulative updates; no fallback budget.
  "$EC518_PYTHON" -B -m av_rig_design.perception.stage1_training "${BASE[@]}" "${DATA[@]}" \
    --device cuda --output "$JOB_DIR/train" "${OPTIONS[@]}"
fi
nvidia-smi > "$JOB_DIR/nvidia-smi-after.txt"
date -Is
