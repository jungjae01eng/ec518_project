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

Default run directories are `outputs/archive/runs/training/stage1/<timestamp>_vehicle-bev` and `outputs/archive/runs/training/stage2/<timestamp>_multitask`, using `YYYYMMDD_HHMMSS` in `America/New_York`. Explicit output bases and run names remain available. Existing run directories and native multirun are refused.

The November three-task profiles above require complete TRAIN/VAL/TEST manifests with 25,000/1,500/1,500 samples. The [fixed-six reconstruction](../../docs/diser_six_training.md) has separate profiles for its own TRAIN and VAL manifests. See the [verification report](../../docs/verification.md) for the limitations of native continuation and research performance.

## Town03 signal pilot

From the BU checkout root, use the local EC518 environment and the archived 10k checkpoint pair. This diagnostic uses a selective copy of published Town03 trials, the original 10k training manifest, and the retained December 2 crop audit and OpenDRIVE file. The data check requires 60 verified-visible examples per color and 20 confirmed absences outside the training manifest.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$PWD/.venv/bin/python"
PILOT="$PWD/scripts/evaluate_signal_pilot.py"
STAGE="$PWD/outputs/archive/runs/diagnostics/town03_signal_pilot_inputs"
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
OUT="$PWD/outputs/archive/runs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_town03-signal-pilot"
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

Local verification on December 5 passed the 200-scene panel check and a seven-scene CPU extraction/fitting smoke test, including native-logit parity and unchanged PM state. The smoke receipt is archived locally at `outputs/archive/runs/diagnostics/20261205_230537_town03-signal-smoke/result.json`. The subsequent [completed comparison](../../outputs/mucar_v2/02-signal-localization/03-signal-pilot.json) measured 71.7% balanced accuracy for verified crops and 8.3% for learned crops with abstention on the visible-positive panel.

The fresh output contains `panel.json`, `predictions.json`, `metrics.json` and `checkpoint.json`. If fewer than 20 candidate absences verify, repeat file-list, transfer, check and compare with the same larger `--absence-candidates` value at every step. Each additional candidate requires only its trial receipt and sample file.

## Offline localization control

Use the completed pilot panel, checkpoints and folds to compare exact oracle crops (A), training-sized crops at the same verified center (B), those crops at the nearest 8-pixel candidate in the same camera (C), and learned selection with forced prediction and abstention separately (D). A–C use ground-truth locations only as diagnostic controls. The PM remains frozen.

The pilot did not serialize fitted crop readers. The control reconstructs them with the same deterministic training path and refuses to publish results unless all original predictions, learned rectangles and cutoff values reproduce the reference. This checks prediction equivalence, not byte-identical historical coefficients. Pixel rounding/clipping and intended versus actual crop centers are recorded.

From the BU checkout root, this command **launches CPU evaluation** into a fresh directory. It never changes the reference results.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT="$PWD/outputs/archive/runs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-localization-control"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_signal_pilot.py control \
  --data "$PWD/outputs/archive/runs/diagnostics/town03_signal_pilot_inputs" \
  --reference "$PWD/outputs/archive/runs/diagnostics/20261205_232124_town03-signal-pilot" \
  --output "$OUT"
```

Success prints original-prediction replay for every fold and an A–D table. The directory contains per-color recall, balanced accuracy, geometric/accepted center-inside-box coverage, D abstention/absence results, per-scene predictions, panel/provenance JSON and three fixed per-color PNG examples. Coverage distinguishes the selected verified head from any verified governing head. Abstentions remain misses across all 60 visible positives of each color. The [completed control](../../outputs/mucar_v2/02-signal-localization/04-localization-control.json) measured A/B/C/D-forced/D-abstain balanced accuracy of 71.7/63.9/36.7/35.0/8.3%. Full per-scene outputs and fitted models remain in the workstation archive.


For the **8-, 4-, 2-, and 1-pixel grid comparison**, run the same control with `--grid-sweep`. It uses nested integer candidate grids retaining the original 8-pixel centers, the same verified head and camera, and unchanged crop sizes and clipping. Each fold fits its original reader once and reuses it across all spacings. The original predictions must reproduce before results are published.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT="$PWD/outputs/archive/runs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-grid-spacing-control"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_signal_pilot.py control \
  --grid-sweep \
  --data "$PWD/outputs/archive/runs/diagnostics/town03_signal_pilot_inputs" \
  --reference "$PWD/outputs/archive/runs/diagnostics/20261205_232124_town03-signal-pilot" \
  --output "$OUT"
```

This launches CPU evaluation. The table adds `C_grid_4px`, `C_grid_2px`, and `C_grid_1px` beside the original `C_grid` (8 pixels), with per-color recall, balanced accuracy and center coverage. JSON results and three annotated examples go into the fresh output directory. This grid comparison is fixture-tested but awaits manual execution. It measures an oracle localization constraint, not an improved learned locator. The PM and learned selection remain unchanged.


## Native-pixel signal locator

This manual CPU experiment fits a separate box-supervised locator on the same 200-scene panel and held-out junction folds. It combines native RGB patch/context features with frozen PM features and calibrated viewing rays, then scans all six views at one-pixel spacing in bounded chunks.

The vehicle/lane PM stays frozen. Each original fold reader is reconstructed once, must reproduce the saved pilot predictions, and is checked unchanged during the new experiment. Locator fitting uses verified training-head boxes and only known-negative views or verified absences. Crop sizes and the 90th-percentile absence cutoff use training junctions only. Inference receives RGB-derived features and calibration, never verified boxes or the correct camera.

From the BU checkout root, this command **launches locator fitting and CPU evaluation**. It requires the staged panel and original pilot/checkpoint files described above. It does not fine-tune the PM or change the reader after reconstruction, and does not contact CARLA.

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
OUT="$PWD/outputs/archive/runs/diagnostics/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-native-pixel-locator"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_signal_pilot.py locator \
  --data "$PWD/outputs/archive/runs/diagnostics/town03_signal_pilot_inputs" \
  --reference "$PWD/outputs/archive/runs/diagnostics/20261205_232124_town03-signal-pilot" \
  --output "$OUT"
```

Progress prints frozen-feature extraction, fold fitting, and held-out scene counts with elapsed time. Success reproduces all original fold predictions and prints `L_forced` and `L_abstain` alongside the original controls. Both report per-color recall, balanced accuracy and selected/any-governing-head center coverage. Positive abstentions count as misses. Only abstaining methods report absence false positives.

The fresh output contains `metrics.json`, `predictions.json`, `panel.json`, `provenance.json`, three fixed per-color PNGs, and `fold_models.joblib` containing each fitted locator and unchanged reader. The figure marks original selection in magenta and new selection in red. The [completed native-pixel run](../../outputs/mucar_v2/02-signal-localization/06-native-pixel-locator.json) measured 40.0% forced color balanced accuracy. A governing head was localized and read correctly in 24 of 180 visible-positive scenes.

This is an exploratory Town03 localization comparison, not an independently tested signal model. Earlier panel results informed the design, the frozen PM previously saw other Town03 scenes, and absence cases occupy different junctions from positive cases. A successful result still needs independent-scene evaluation before use in camera-design rewards.

## Detect traffic lights before selecting the governing head

The [selection audit](../../outputs/mucar_v2/02-signal-localization/11-supervision-audit.json) found no traffic-light pixels anywhere in 146 of 152 missed crops. This manual CPU control uses the same 200 Town03 scenes and 11 junction folds. It fits a small stride-one RGB heatmap to same-frame CARLA traffic-light pixels, including lights belonging to other approaches. A negative requires a labeled non-light surface at valid depth. Unassigned pixels and invalid or far depth are ignored.

**Launch on bu-desktop** from the repository root. Required local inputs are the staged payloads, the completed native-pixel run with its saved fold models, and the original Stage 2 checkpoint and matching Stage 1 donor used by the pilot.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
BASE="$PWD/outputs/archive/runs/diagnostics"
OUT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-detection-first"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_signal_detection.py \
  --data "$BASE/town03_signal_pilot_inputs" \
  --reference "$BASE/20261206_001923_signal-native-pixel-locator" \
  --output "$OUT"
```

The detector proposes 1, 3, 5, or 10 centers across all six cameras combined. Only RGB drives proposals. The saved fold-specific locator reranks those proposals with its original RGB and calibrated frozen features. The saved reader predicts color on its original training-derived crop size. Label maps, depth, and controller geometry supply training targets or held-out scoring only.

A completed run prints 11 folds and writes `predictions.json`, `metrics.json`, and `provenance.json` into the fresh output directory. In `metrics.json`, `detection` measures recall of visible semantic regions, false positives, ignored proposals, localization error in native pixels, and scene coverage of verified governing surfaces. Connected regions can split one light or merge several. `selection` separates missing proposals, incorrect governing selection, and incorrect color after successful localization on the 180 visible-positive scenes. The 20 verified-absence scenes contribute to generic detection scoring. All four budgets use forced proposals without an abstention threshold.

### Training-junction hard negatives

The completed detection-first run reached top-10 governing-surface coverage of 42/180 overall and 5/60 green. Add `--hard-negatives` to test one fixed sampling change. After epoch 3, the fold's current detector scores only its training-junction images and replaces half of each view's random negative slots with the highest-scoring verified non-light pixels. Positive patches, negative counts, six total epochs, Adam state, shuffle stream, reader, selector and top-10 budget are retained. Mining adds an inference pass and increases elapsed time.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
BASE="$PWD/outputs/archive/runs/diagnostics"
OUT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-hard-negatives"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_signal_detection.py \
  --hard-negatives \
  --data "$BASE/town03_signal_pilot_inputs" \
  --reference "$BASE/20261206_001923_signal-native-pixel-locator" \
  --output "$OUT"
```

The final table prints coverage changes against the saved baseline by color. `metrics.json` includes `top10_coverage_comparison`, and `provenance.json` records each fold's training IDs, example counts, mined slots and optimizer-update count. This option passed synthetic sampling, fold-isolation and unchanged-budget checks. The completed hard-negative run reduced governing top-10 coverage to 11/180 from 42/180. Retain the original detector as the learned baseline.

### Same-scene detector learnability

The original detection-first run is the current learned baseline. The hard-negative variant reduced governing top-10 coverage from 42/180 to 11/180. Further detector changes await the fitting diagnostic below. The 200-scene panel is development data.

This manual CPU command fits the original 1,753-parameter detector on 12 fixed scenes and evaluates those same scenes. Selection uses four size strata per color with weather and junction diversity. The original six epochs continue to 30 with the same Adam state and shuffle stream. No hard-negative mining is enabled.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
BASE="$PWD/outputs/archive/runs/diagnostics"
OUT="$BASE/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_signal-learnability"
nice -n 10 .venv/bin/python -B -u scripts/signal_detector_learnability.py \
  --data "$BASE/town03_signal_pilot_inputs" \
  --reference "$BASE/20261206_001923_signal-native-pixel-locator" \
  --output "$OUT"
```

The diagnostic needs the staged NPZs and saved panel. It uses the RGB detector independently of the PM. Success writes `complete.json` after epoch 30. `metrics.jsonl` records fixed-sample weighted BCE, dense counts at 0.5, top-K region/ governing coverage, false positives, and governing pixel rank and suppression. Numeric heatmaps and RGB/heatmap PNGs appear at epochs 0, 6 and 30. Detector checkpoints at 6 and 30 retain model, optimizer and shuffle state. Same-scene results measure fitting capability.

Low sampled loss with weak dense predictions motivates sampling/coverage review. Weak fitting after the extended schedule motivates capacity or optimization checks. Good fitting with weak held-junction scores motivates a larger training cohort. High raw governing rank followed by suppression identifies proposal-selection loss.

The [local supervision audit](../../outputs/mucar_v2/02-signal-localization/11-supervision-audit.json) found 3,857 generic light regions in existing Town05 VAL but zero eligible governing labels. Town05 can evaluate generic detection, while governing-state evaluation requires resolving its association evidence. The full 10k/25k payloads need separate access for a larger semantic inventory. Their historical crop evidence supports using existing data before requesting new collection.

### Dense signal fitting comparison

Use the completed 12-scene fitting panel to compare dense supervision with the historical sampled-patch detector. This is a same-scene fitting experiment, not independent validation or a replacement for V2 vehicle/lane training.

| Variant | Model | Parameters | Interior receptive field |
| --- | --- | ---: | --- |
| Historical sampled | Original RGB CNN, fixed sampled patches | 1,753 | 9 × 9 |
| `dense_a` | Same CNN, full-image supervision | 1,753 | 9 × 9 |
| `dense_b` | Two-level U-Net, widths 8/16/32, native skip features | 29,761 | Maximum 44 × 44 |

Both dense models accept RGB only and produce native 224 × 400 logits. They use no BatchNorm, dropout, vehicle/lane weights, or signal-eligibility filter.

```mermaid
flowchart LR
  A[Native RGB] --> B[3x3 conv: 12]
  B --> C[3x3 dilated conv: 12]
  C --> D[3x3 conv: 1]
  D --> E[Native light logits]
```

Variant A replicates four border pixels before the valid convolutions. Variant B adds multiscale context while retaining the finest features through a skip connection.

```mermaid
flowchart LR
  RGB[Native RGB] --> F[224x400: 8 channels]
  F --> H[Pool: 112x200, 16 channels]
  H --> Q[Pool: 56x100, 32 channels]
  Q --> U[Upsample and fuse: 16 channels]
  H --> U
  U --> V[Upsample and fuse: 8 channels]
  F --> V
  V --> O[1x1 conv: native logits]
```

Each U-Net feature block has two 3×3 convolutions and ReLUs. Upsampling is nearest-neighbor, and the maximum receptive-field alignment depends on output position modulo four.

**Loss.** Both dense variants use per-image class-normalized binary focal loss with gamma 2 and equal positive/negative weights. Average each class over its known pixels, combine with weights 0.5/0.5, then average images; an empty class contributes zero, and unknown pixels contribute no loss or gradient.

This keeps abundant easy background from dominating while exposing all known background locations. Dice is omitted to avoid another objective term; within-image positive pixels still weight larger regions more heavily. Historical sampled BCE and dense focal values are not directly comparable, and historical-to-A changes both coverage and loss. A-to-B keeps the dense loss, image order, Adam settings and budget fixed.

**Manual CPU launches**, from the repository root. Inputs are the staged payloads, pinned original reference, and completed fitting panel/metrics; do not rerun the historical fit.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
BASE="$PWD/outputs/archive/runs/diagnostics"
STAMP=$(TZ=America/New_York date +%Y%m%d_%H%M%S)

for VARIANT in dense_a dense_b; do
  nice -n 10 .venv/bin/python -B -u scripts/signal_detector_learnability.py \
    --variant "$VARIANT" --device cpu --epochs 30 --image-batch-size 1 --with-reader \
    --data "$BASE/town03_signal_pilot_inputs" \
    --reference "$BASE/20261206_001923_signal-native-pixel-locator" \
    --panel-run "$BASE/20261206_052838_signal-learnability" \
    --baseline-run "$BASE/20261206_052838_signal-learnability" \
    --output "$BASE/${STAMP}_signal-${VARIANT}" || break
done
```

Thirty epochs expose all 72 views 30 times: 2,160 image exposures and 2,160 updates at batch size one. This differs from the historical 840 patch updates. Inspect pixel precision/recall/IoU at 0.5, top-K region and governing coverage, false positives, raw ranks, maps and measured cost; execution completion alone is not a detection success.

The optional `--with-reader` flag applies the saved fold-specific governing selector and crop reader without refitting either. It additionally requires the locally pinned Stage 1/2 checkpoint pair referenced by `scripts/evaluate_signal_pilot.py`; PM parameters and buffers stay frozen. The detector still fits these same 12 scenes, so downstream scores remain fitting diagnostics.

Use CPU by default. CUDA is selectable only when an otherwise idle GPU is available, and its actual peak memory is recorded; no GPU qualification was performed during preparation. CPU saved-tensor accounting at FP32/image batch one retained 11.74 MiB for A and 36.40 MiB for B through forward plus loss, excluding workspaces, live backward tensors, allocator and runtime. A provisional 4 GiB GPU allowance is a planning estimate, not a measured peak or guarantee; the CPU commands require no GPU.

Larger fitting is gated on reviewing these results. The original 10k TRAIN cohort is the proposed expansion, pending payload access and semantic verification. Existing Town05 VAL100 can support a separate generic-detector holdout, but its zero eligible governing labels cannot establish governing-color generalization. The current Town03 panel remains development data.
