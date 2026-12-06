# Perception

## Purpose

Build the shared RGB perception model for vehicle BEV, lane-marking BEV and governing-signal state while retaining the inherited DISeR CVT.

## Architecture

<!-- BEGIN EC518 ARCHITECTURE -->
```mermaid
%% Canonical README diagram. Run python docs/update_architecture.py --write after editing.
flowchart TB
    SIM["CARLA scenes and labels"]
    DATA["Dataset collection<br/>saved TRAIN / VAL / TEST"]
    STAGES["Supervised training<br/>Stage 1 vehicle CVT → Stage 2 three-task PM"]
    PM["PM inference<br/>RGB + calibration → vehicle / lane / signal"]
    CD["Camera Designer<br/>camera rig actions"]
    LOOP["Shared execution<br/>separate DV then TRAIN captures"]
    SCORE["Frozen DV scoring<br/>vehicle / signal / joint reward"]
    FIT["TRAIN-only PM updates<br/>all three supervised losses"]
    PPO["PPO policy updates<br/>after a completed rollout"]
    EVAL["Held-fixed DV comparisons<br/>fixed / random / supplied rigs"]
    FINAL["Common-initializer adaptation → TEST<br/>pending research workflow"]

    SIM --> DATA
    DATA -->|TRAIN only| STAGES
    STAGES -->|initial weights| PM
    CD -->|rig| LOOP
    LOOP -->|apply rig and capture| SIM
    SIM -->|RGB, calibration and separate targets| LOOP
    LOOP -->|DV RGB and calibration| PM
    PM -->|DV predictions| SCORE
    LOOP -->|DV targets| SCORE
    SCORE -->|reward, then fit| FIT
    LOOP -->|TRAIN inputs and targets| FIT
    FIT -->|updated PM weights| PM
    FIT -->|rewarded transitions| PPO
    PPO -->|updated policy| CD
    LOOP -->|next DV RGB + calibration| CD
    PM -->|frozen predictions| EVAL
    EVAL -. selected rig .-> FINAL
    STAGES -. common initializer .-> FINAL
    DATA -. held-out TEST .-> FINAL

    classDef default fill:#edf0f3,stroke:#8a929b,color:#35404c
    classDef focus fill:#173e68,stroke:#0d2947,color:#ffffff
    classDef pending fill:#edf0f3,stroke:#8a929b,color:#35404c,stroke-dasharray:5 4
    class FINAL pending
    class STAGES,PM,FIT focus
```
<!-- END EC518 ARCHITECTURE -->

Stage 1 trains the vehicle CVT. Stage 2 retains its vehicle output and shares RGB features across calibrated BEV prediction and a signal branch: vehicle and lane heads use the deeper decoded BEV features, while a shallow spatial signal head produces per-camera logits that are averaged across views.

Prediction accepts only RGB, camera intrinsics and extrinsics. The PM supports 1–6 actual views at 224×400 and a 200×200 BEV grid. Stage 2 sums vehicle focal loss, known-cell lane focal loss and eligible-signal cross-entropy, each with coefficient 1. Lane and signal task means count supervised samples, and signal eligibility does not depend on visibility. These coefficients are independent of camera-design reward weights.

The loading paths serve different purposes:

- **Weights transfer:** `build_multitask_from_stage1` loads vehicle weights and initializes new heads. `load_multitask_from_stage2` loads all PM weights for inference or fresh adaptation. Neither restores optimizer state, and the retained Stage 1 file is still required to reconstruct Stage 2.
- **Native continuation:** `experiment.resume_checkpoint` selects a full Lightning checkpoint for model, AdamW, scheduler and loop restoration. Keep its training/source contract and retained initializer unchanged, and write results to a fresh run. Legacy checkpoints missing optimizer identity need independently verified, SHA-bound evidence under the [attestation contract](../cross_view_transformers/cross_view_transformer/model/native_checkpoint.py).
- **Paired PM snapshots:** `training.py` captures perception optimizer/scheduler state, buffers, modes and Torch RNG for the coupled camera-design checkpoint. This is a separate format from native Lightning continuation.

## Files

| File | Responsibility |
| --- | --- |
| [model.py](model.py), [losses.py](losses.py) | Shared features, three task heads, masked supervision and native loss reporting |
| [cvt.py](cvt.py) | Strict Stage 1 construction and Stage 2 weights loading with initializer provenance |
| [training.py](training.py) | One supervised update and the perception state used by paired camera-design checkpoints |
| [vehicle.py](vehicle.py) | Original vehicle-only adapter and run-local visualization |
| [diagnostics.py](diagnostics.py) | Reviewed training-pilot admission and a disposable one-update diagnostic |
| [diser_smoke.py](diser_smoke.py), [scc_diser_smoke.sh](scc_diser_smoke.sh) | Verify fixed-six pilot inputs and test one physical 16-scene update on a BU SCC A100 |
| [output.py](output.py) | Native Hydra output containment and fresh-run admission before logging or configuration writes |

## Workflow

Verify the complete dataset, train Stage 1 and inspect vehicle predictions before selecting its initializer for Stage 2. Once validated, use the Stage 2 PM as the common camera-design initializer and retain all three supervised losses across reward objectives.


## Usage

Run from the repository root after the environment and input-path setup in the [repository README](../../README.md). Set `EC518_DATA_ROOT` to a verified complete dataset and, for Stage 2, `EC518_STAGE1_CHECKPOINT` to the validated initializer.

```bash
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage2
```

Append `--cfg job --resolve` to either command to inspect configuration without training or creating a run. For example:

```bash
python -B av_rig_design/cross_view_transformers/scripts/train.py \
  +experiment=cvt_ec518_stage1 --cfg job --resolve
python -B -m av_rig_design.perception.diagnostics --help
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests/perception -t tests -v
```

Default run directories are `outputs/training/stage1/<timestamp>_vehicle-bev` and `outputs/training/stage2/<timestamp>_multitask`, using `YYYYMMDD_HHMMSS` in `America/New_York`. Explicit output bases and run names remain available. Existing run directories and native multirun are refused.

The November three-task profiles above require complete TRAIN/VAL/TEST manifests with 25,000/1,500/1,500 samples. The [fixed-six reconstruction](../../docs/diser_six_training.md) has separate profiles for its own TRAIN and VAL manifests. See the [verification report](../../docs/verification.md) for the limitations of native continuation and research performance.

## Town03 signal pilot

From the BU checkout root, use the local EC518 environment and the archived 10k checkpoint pair. This diagnostic uses a selective copy of published Town03 trials, the original 10k training manifest, and the retained December 2 crop audit and OpenDRIVE file. The data check requires 60 verified-visible examples per color and 20 confirmed absences outside the training manifest.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$PWD/.venv/bin/python"
PILOT="$PWD/scripts/evaluate_signal_pilot.py"
STAGE="$PWD/outputs/diagnostics/town03_signal_pilot_inputs"
mkdir -p "$STAGE"
"$PY" -B "$PILOT" file-list > "$STAGE/trials.txt"
SCC=jungjae@scc1.bu.edu
REMOTE=/projectnb/rlvn/projects/jungjae/ec518/datasets
rsync -av "$SCC:$REMOTE/multitask_10k_v1/train/manifest.json" "$STAGE/training-manifest.json"
rsync -av --files-from="$STAGE/trials.txt" "$SCC:$REMOTE/multitask_25k_v2/" "$STAGE/"
"$PY" -B "$PILOT" check --data "$STAGE" --training-manifest "$STAGE/training-manifest.json"
```

After the check prints 200 verified scenes, launch the CPU comparison in the same shell.

```bash
OUT="$PWD/outputs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_town03-signal-pilot"
nice -n 10 "$PY" -B "$PILOT" compare --data "$STAGE" --training-manifest "$STAGE/training-manifest.json" --output "$OUT"
```

The five main predictions use the same panel and leave-one-junction-out folds:

| Prediction | Inputs and fitting |
| --- | --- |
| `full_image` | Saved signal head, averaged over all six views |
| `correct_view` | Saved head on the ground-truth-selected view, an oracle diagnostic |
| `gt_crop` | Fresh color reader fitted on training-fold ground-truth crops, evaluated on oracle crops |
| `predicted_crop` | The same color reader on a learned locator's crop, with training-only abstention calibration |
| `fresh_full_image` | Fresh scaled linear classifier on frozen features pooled over all six full images |

The full-image probe and crop reader fit the same positive training scenes. The locator also uses training-fold negatives, and only training-fold absence examples set its cutoff. No held-out junction contributes to fitting, scaling, crop sizing or threshold calibration. PM parameters and buffers stay frozen. `fresh_view` and forced `top_crop` remain supplementary diagnostics.

Per-color recall includes every verified-visible positive. A `predicted_crop` abstention is a miss. Only `predicted_crop` can predict absence, so only that arm reports absence false positives. The other arms store `absence_false_positives: null`. Absence cases must have a complete saved forward path that reaches one mapped junction. Range-limit, road-end and ambiguous paths cannot fill the absence quota.

These are held-out junctions for the new probes only. The frozen PM was trained on other scenes from the same Town03 junctions, so this is a localization diagnostic, not evidence of unseen-junction generalization. Correct-view and ground-truth-crop rows are oracle diagnostics. The predicted-crop function receives RGB-derived features and calibration only, with box sizes and abstention cutoff learned from the training folds. Positive examples are selected for verified visibility, so their accuracy does not measure success over all eligible scenes. The native head and fresh crop reader also differ in classifier and training procedure; the fresh full-image/view rows help interpret that confound. Absence cutoff calibration uses training examples and may overestimate specificity.

Before launching, run the synthetic leakage and freezing regression checks. This does not execute the pilot or load research checkpoints.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -B -m unittest tests.perception.test_signal_pilot -v
```

Local verification on December 5 passed the 200-scene panel check and a seven-scene CPU extraction/fitting smoke test, including native-logit parity and unchanged PM state. The [smoke receipt](../../outputs/diagnostics/20261205_230537_town03-signal-smoke/result.json) is a local, ignored artifact. The full comparison has not been run.

The fresh output contains `panel.json`, `predictions.json`, `metrics.json` and `checkpoint.json`. If fewer than 20 candidate absences verify, repeat file-list, transfer, check and compare with the same larger `--absence-candidates` value at every step. Each additional candidate requires only its trial receipt and sample file.
