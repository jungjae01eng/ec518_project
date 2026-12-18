# Perception model

The final camera experiments use a shared EfficientNet-B4 and Cross-View Transformer (CVT) with two bird's-eye-view (BEV) outputs. A separate three-task model adds governing traffic-signal recognition. The [pipeline guide](../pipeline/README.md) describes the two-task PPO experiments.

## Inputs and outputs

[The manifest reader](../cross_view_transformers/cross_view_transformer/data/carla_dataset.py) loads one to six synchronized RGB views, scales each image once to `[0, 1]` and preserves the order of the corresponding intrinsics and extrinsics. CVT normalizes the images internally. The prediction inputs are `image` (batch × cameras × 3 × 224 × 400), `intrinsics` (3 × 3 per camera) and `extrinsics` (4 × 4 per camera).

[The shared model](model.py) produces vehicle and lane-marking logits on the same 200 × 200 grid covering 100 × 100 m. The optional signal head averages three class logits over the cameras. [Supervised losses](losses.py) apply vehicle focal loss over the grid, lane focal loss over known cells only and signal cross-entropy over eligible cases. A governing light can be eligible even when outside the camera views. Labels and eligibility masks stay outside the model inputs.

## Usage

Run commands from the repository root with the [project environment](../../README.md) active.

| Workflow | Entry point and data |
| --- | --- |
| Final B+C Stage 1 and validation | [Training runner](stage1_training.py) with the [three loss profiles and frozen validation view](../../README.md#2-train-and-evaluate-stage-1) |
| Two-task PPO | [Completed donor loader](stage1_donor.py) and [online fitting](training.py) using the 70/30 or 90/10 donor |
| Separate fixed-six Stage 1 and Stage 2 | [Native trainer](../cross_view_transformers/scripts/train.py) and [profile-specific commands](../../README.md#3-train-and-evaluate-stage-2-separately) |
| Earlier variable-camera experiments | `cvt_ec518_stage1` then `cvt_ec518_stage2` on matching three-task manifests, or `cvt_ec518_vehicle_lane_stage1_25k` for the separate two-task control |
| Signal diagnostics | [Archived measurements and limitations](../../outputs/mucar_v2/02-signal-localization/README.md) on a separate development panel |

The [dataset guide](../../datasets/README.md) distinguishes the acquisition protocols. B+C Stage 1 and the three-task Stage 2 experiment use different initializers and cannot be chained. The [V1 evaluation](../../outputs/mucar_v1/03-stage2/README.md) used a matched pair of historical checkpoints.

## Checkpoints and adaptation

- **B+C Stage 1.** Keep the entire completed run, including the checkpoint directory, `identity.json`, `completion.json` and final validation JSON. [Donor admission](stage1_donor.py) verifies provenance, training counters, native model and validation before loading the two BEV heads. Restoring software state does not guarantee bitwise GPU replay.
- **Lightning.** [The checkpoint loader](cvt.py) builds new heads on a vehicle-only Stage 1 model or strictly restores a Stage 2 model using its original initializer. The native trainer resumes full state only with `experiment.resume_checkpoint`. [Output admission](output.py) reserves a fresh run directory before Hydra writes logs.
- **Online PPO.** For each nonempty decision, score the current model before training it twice on the last six TRAIN observations. Each contributes equally to the update, regardless of camera count. Both reward arms use equal vehicle and lane loss coefficients and normal BatchNorm. Continuation requires the matching policy and perception state from the same boundary.

## Original Stage 1 sources

For recovery with an original source identity, choose one of the three profile names in the [Stage 1 loop](../../README.md#2-train-and-evaluate-stage-1) as `PROFILE`. Set `RUN` and the absolute input paths there first. Run the following in a separate shell from a full Git checkout, then run the training command for that profile inside the exported directory. The 50/50 control used `3d42c41`. Both weighted runs additionally used the trainer and profiles from `aec12b7`.

```bash
TRAIN_SRC="$RUN/source-$PROFILE"
mkdir -p "$TRAIN_SRC"
git archive 3d42c41 av_rig_design | tar -x -C "$TRAIN_SRC"
if [[ "$PROFILE" != vehicle_lane_stage1_bc ]]; then
  git archive aec12b7 av_rig_design/perception/stage1_training.py \
    av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml \
    av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml | tar -x -C "$TRAIN_SRC"
fi
cd "$TRAIN_SRC"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
```

The runner checks 52 training files. Return to the original configured shell for PPO. A newly trained model may differ from the exact published donor required by the camera experiment.

## Historical signal diagnostics

These CPU experiments require the original Town03 audit, OpenDRIVE map, 200-scene panel, 10k TRAIN manifest and checkpoint pair located by [the panel builder](../../scripts/signal_pilot_panel.py) and [the pilot](../../scripts/evaluate_signal_pilot.py). The `file-list` mode lists which trial payloads to stage under `$DATA/train`. Leave the original panel and previous fit directories intact. The following sequence uses fresh output paths for each fit.

```bash
BASE="$PWD/outputs/archive/runs/diagnostics"
DATA="$BASE/town03_signal_pilot_inputs"
OUT="$BASE/signal-$(date +%Y%m%d_%H%M%S)"
PILOT=scripts/evaluate_signal_pilot.py
python -B "$PILOT" check --data "$DATA" --training-manifest "$DATA/training-manifest.json"
python -B "$PILOT" compare --data "$DATA" --training-manifest "$DATA/training-manifest.json" --output "$OUT/pilot"
python -B "$PILOT" control --grid-sweep --data "$DATA" --reference "$OUT/pilot" --output "$OUT/grid"
python -B "$PILOT" locator --data "$DATA" --reference "$OUT/pilot" --output "$OUT/locator"
```

Each fold holds out one junction for the new probes. Verified-view and verified-crop arms use privileged information. The frozen model had access to other scenes at these junctions. The [same-scene detector study](../../scripts/signal_detector_learnability.py) measures fitting on 12 scenes and cannot establish generalization.

Detector evaluation checks the exact original reader source and locator artifacts. A later path migration changed the reader fingerprint. The commands below restore its matching scripts and paths in a fresh temporary directory. Keep the original locator reference and sampled fitting panel even after generating new pilot results.

```bash
SOURCE=$(mktemp -d)
git archive e6583f8 scripts | tar -x -C "$SOURCE"
mkdir "$SOURCE/outputs"
ln -s "$PWD/outputs/archive" "$SOURCE/outputs/archive"
ln -s "$PWD/outputs/archive/runs/camera_design" "$SOURCE/outputs/camera_design"
REFERENCE="$BASE/20261206_001923_signal-native-pixel-locator"
DETECT="$SOURCE/scripts/evaluate_signal_detection.py"
python -B "$DETECT" --data "$DATA" --reference "$REFERENCE" --output "$OUT/detection"
python -B "$DETECT" --hard-negatives --data "$DATA" --reference "$REFERENCE" --output "$OUT/mining"
PANEL="$BASE/20261206_052838_signal-learnability"
for VARIANT in dense_a dense_b; do
  python -B "$SOURCE/scripts/signal_detector_learnability.py" \
    --variant "$VARIANT" --device cpu --epochs 30 --image-batch-size 1 --with-reader \
    --data "$DATA" --reference "$REFERENCE" --panel-run "$PANEL" --baseline-run "$PANEL" \
    --output "$OUT/$VARIANT" || break
done
```
