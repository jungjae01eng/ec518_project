# Evaluation

## Overview

Score fixed, seeded-random and supplied rigs on matched design-validation scenes with a frozen PM. Reports compare the same camera count and protocol without fitting a model or choosing the best rig.

<details>
<summary>Historical multi-task execution diagram</summary>

This shared diagram describes the multi-task design-validation reward path; V3 scores fresh TRAIN captures for rewards and uses separate frozen development references.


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
    class SCORE,EVAL focus
```
<!-- END EC518 ARCHITECTURE -->

</details>

## Files

| File | Responsibility |
| --- | --- |
| [metrics.py](metrics.py) | Pooled vehicle/lane counts, eligible-signal accuracy and visibility summaries |
| [references.py](references.py) | Reference rig sampling, frozen scoring and comparable report summaries |

## Implementation

Sample each random rig once at the fixed rig's camera count, then score every declared rig on the same ordered DV scenes and camera-independent targets.
Compare compatible reports and retain all random scores, since a random-reference average is not a best-of-random search result.

## Usage

**V3:** the [canonical runner](../pipeline/README.md#mucar-v3-fresh-scene-protocol) performs frozen fixed-one/fixed-six and three random-six development references before training and every 108 decisions or bounded stop. Paired checkpoints are saved before optional post-rollout evaluation. The nine pinned development layouts and compatible vehicle donor are external assets. Development does not enter V3 rewards or FIFO fitting, and its reference-rig scores are not learned-rig TEST scores. There is no standalone final learned-rig TEST CLI.

**Native supervised evaluation:** the trainer records validation metrics during fitting. The inherited CVT `scripts/test.py` hard-codes `model-v1.ckpt` and uses the training loader; it is not the canonical held-out evaluation command. `scripts/evaluate_diser_val100.py` reproduces only the frozen4500 donor/final-checkpoint comparison on its pinned 100-scene cohort; it is not a general arbitrary-checkpoint evaluator.


This package exposes Python APIs rather than a separate CLI. The following **source-checked API sketch** requires a loaded PM, an admitted provider, a valid fixed rig and the checkpoint’s SHA-256; its variables are supplied by the caller:

```python
from av_rig_design.evaluation.references import reference_rigs, evaluate_rigs, compare_evaluations

records = reference_rigs(fixed_rig, random_count=3, seed=20261115, single_cam=False)
report = evaluate_rigs(perception, provider, records, {"sha256": checkpoint_sha256}, objective_label="joint")
comparison = compare_evaluations([report])
```

For supplied rigs, pass records with `rig_id`, `condition` and `rig` instead of generating references. Each rig is a list of `[x, y, z, pitch, yaw, FoV]` mounts within the [native A/B bounds](../camera_design/README.md), and comparisons require equal actual camera counts.

`evaluate_rigs` captures only `design_validation`, checks matched scenes and targets, and fingerprints the actual PM parameters and buffers. The caller declares the checkpoint file hash. Replay requires `allow_replay=True` and remains diagnostic rather than evidence of action-dependent rendering.

| Metric | Rule |
| --- | --- |
| Vehicle/lane IoU | Pool TP, FP and FN across the panel before dividing, with default sigmoid threshold `0.4` |
| Lane mask | Count only `lane_valid` cells, with `None` if the panel has no known cells |
| Empty foreground union | IoU is `0` when valid cells exist but TP + FP + FN is zero |
| Signal accuracy | Correct eligible governing signals / all eligible governing signals, with absence excluded and no eligible signals reported as `None` |
| Visibility summaries | Keep eligible invisible and unknown cases in the denominator, and report correct verified-visible signals separately |

Visibility describes signal-head surface evidence, not bulb-state legibility. Reports reject mixed annotation protocols, thresholds, panels, PM regimes or architecture identities, and frozen comparisons also require the same checkpoint declaration and actual PM state.

An `equal_adaptation` regime only records a declared common initializer, TRAIN protocol, equal update budget and all three loss coefficients. Adaptation must happen outside this module, its evidence still needs review, and the final optimized-rig/equal-adaptation/held-out TEST comparison is pending.

See the [evaluation tests](../../tests/evaluation/test_evaluation.py), [pipeline](../pipeline/README.md) and [project setup](../../README.md).

## Verification

Synthetic CPU checks validate metric, matching and frozen-state behavior without rendering:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -B -m unittest tests.evaluation.test_evaluation tests.evaluation.test_camera_addition -v
```

## Related documentation

[Pipeline and recovery](../pipeline/README.md) · [Perception](../perception/README.md) · [Dataset contracts](../../datasets/README.md) · [Diagnostic results](../../outputs/ppo_diagnostics/README.md).

<details>
<summary>Historical camera-addition and density/rig diagnostics</summary>

These commands preserve source-pinned historical reproductions. They are **not runnable against the current V3 source** without the explicitly required original checkout and private artifacts. CLI options were source-checked; no capture or evaluation was launched during this documentation review.

## Recorded second-camera diagnostic

The recorded comparison used the original placement action at decision 2 in three complete episodes. It tested the skipped addition and five fixed random placements independently against their own one-camera baseline. [Camera rigs](../../outputs/ppo_diagnostics/01-camera-rigs.json) · [Paired results](../../outputs/ppo_diagnostics/01-camera-addition.csv)

To prepare a new plan, use an isolated checkout of `2ffd488419786faa705c69a8f81f2171f990a2f2`. Its environment step and score functions match the saved source-parity checks. The current environment step has changed and fails those checks. The deployed source was recovered from the teammate handoff. Run provenance supports matching the checked functions but does not identify the entire original working tree.

**CPU preparation.** Start in the current project root on bu-desktop. Set `REPRO_SRC` to the absolute path of the isolated checkout. The handoff contains the transitions, settings, paired step-3852 bundle, canonical annotations and camera-panel assets. The Stage 1 and 2 donor hashes are verified against the run.

```bash
PROJECT="$PWD"
: "${REPRO_SRC:?Set REPRO_SRC to the absolute path of the isolated baseline checkout}"
test "$(git -C "$REPRO_SRC" rev-parse HEAD)" = 2ffd488419786faa705c69a8f81f2171f990a2f2 || exit 1
export PYTHONPATH="$REPRO_SRC:$REPRO_SRC/av_rig_design/cross_view_transformers"
export TORCH_HOME="$PROJECT/.cache/torch" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
DIAG="$PROJECT/outputs/archive/runs/diagnostics"
INPUTS="$DIAG/ppo-second-camera-inputs.8oZAn1"
DONORS="$DIAG/20261205_011201_tesu-ppo-vehicle-lane/assets/checkpoints"
OUT="$DIAG/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_ppo-second-camera-prepare"
nice -n 10 "$PROJECT/.venv/bin/python" -B "$REPRO_SRC/scripts/evaluate_ppo_camera_addition.py" \
  --inputs "$INPUTS" --stage1 "$DONORS/stage1.ckpt" --stage2 "$DONORS/stage2.ckpt" \
  --output "$OUT" --prepare-only
```

These canonical archive paths create a fresh plan identity. Replaying the original saved captures requires the historical source and the original path strings bound into their plan. The output index identifies the workstation archive and historical path mappings. [Output index](../../outputs/README.md)

Success writes `plan.json`. It pins the first, lower-middle and last episode (starts3853,3901,3955), the exact saved first camera and decision2 action, and five additional cameras sampled once using NumPy PCG64 seed20261206. Every physical dimension is sampled independently and uniformly within the native bounds; the same five mounts are reused across the three episodes and all scenes. A missing skipped camera is explicitly unavailable, never replaced. The source check distinguishes candidate-source agreement from proof of which code actually executed historically.

**Manual rendering and frozen scoring:** only after input preparation passes, allocate a separate local CARLA0.9.15 server on RPC2070, with streaming2071 and secondary2072. Do not attach to the active PPO or collection server. The evaluator requires explicit exclusive ownership and rejects an occupied/synchronous world. It starts no server itself. CPU inference still requires CARLA GPU rendering; wait until this can run without contention. Keep the server in its own terminal, using the existing CARLA installation and launch procedure. The evaluator loads the recorded design-validation map through the existing owner.

```bash
# In the prepared shell, after allocating the separate server, choose a fresh output.
OUT="$DIAG/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_ppo-second-camera"
nice -n 10 "$PROJECT/.venv/bin/python" -B -u "$REPRO_SRC/scripts/evaluate_ppo_camera_addition.py" \
  --inputs "$INPUTS" --stage1 "$DONORS/stage1.ckpt" --stage2 "$DONORS/stage2.ckpt" --output "$OUT" \
  --render --host 127.0.0.1 --port 2070 --exclusive-server
```

The evaluation captures both cameras together for each addition on the original three design-validation cases. Its one-camera baseline uses only view0 from that same synchronized capture, with copied RGB/calibration/targets and view-specific visibility metadata. This is a sensor-input ablation, not a separately rendered one-camera world. Each addition has its own baseline identified by `pair_id`; rendering variation between additions is never included in its delta. Canonical targets, strict scene checks, exact paired camera0 RGB equality, matching frame/world IDs, and native calibration tolerances remain required. Ordered scene identities, partitions, state signatures and target hashes must also match across all three episode groups, including cached replay. A mismatch stops with retained evidence rather than changing targets. Both checkpoints score the exact same captured arrays in eval/no-grad mode with parameters and all buffers fingerprinted. There is no optimizer or PM adaptation. Checkpoint3852 is the common pre-segment model, not the contemporaneous model before every historical decision. A recoverable positive decision2 gate is rejected as inconsistent input; only missing or undecodable parameters are reported unavailable. Cleanup failures are reported without hiding the original error.

Success requires `complete.json` with `status: passed`, `comparison.csv`, and `results.json`. Each row reports pooled vehicle/lane IoU at prediction threshold0.4, lane evaluated only on valid cells, reward `0.5*vehicle_iou + 0.5*lane_iou`, and deltas relative to that model/addition's same-capture one-camera baseline. All five random outcomes and improved/unchanged/worse counts are retained separately from the skipped action. Values and deltas are fractions. With all actions available there are18 two-camera capture panels ×3 cases (54 captures). Each panel supplies two input conditions scored by2 models:72 model/condition rows and216 case-level inferences. The plan also retains three original one-camera rig definitions for provenance; these are not separately rendered. `complete.json` reports `captured_rigs: 18`, `scored_rigs: 36`, and `model_count: 2`. The previous separate-render attempt failed exact image matching and is preserved. The version2 plan records the new acquisition procedure, so old-plan caches are not silently accepted. Synchronized caches live under `captures/`; `--captures /path/to/captures` can replace `--render` for a later CPU-only replay of the exact same plan and verified hashes.

Regression checks use synthetic fixtures and do not establish successful CARLA rendering or a reward improvement:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 .venv/bin/python -B -m unittest \
  tests.evaluation.test_camera_addition tests.evaluation.test_evaluation -q
```

## Controlled density and rig diagnostic

`scripts/evaluate_ppo_distribution_shift.py` prepares a small factorial test before further PPO adaptation. It changes only NPC density (2 versus 15) and camera rig (one seeded randomized six-camera rig versus the recorded canonical rig). Two canonical sites × three seeded arrangements × four conditions give **24 captures and 48 frozen-model forwards**. The random rig stays fixed throughout. The two NPCs are a uniformly selected, recorded subset of the corresponding fifteen; exact blueprints, colors, poses, target hashes, weather, and calibration are checked across conditions.

All conditions use the canonical stationary-actor protocol, NPC-plus-static vehicle targets excluding ego, and each site's pinned canonical lane/validity targets. Fresh teacher observations are retained but do not change the scored lane mask. This isolates density/rig effects within that protocol, not moving versus stationary traffic or capture warmup. Captures are sequential with six model cameras; scene geometry matches, but photometry need not be bit-identical. Dense layouts must be content-distinct. Fifteen-NPC sampling precedes its nested two-NPC replay; rig order is counterbalanced, density order is not.

**Source and inputs.** The retained plan’s evaluator and model sources, scene assets and donors have 178 protected file hashes. The eight shared capture and geometry modules match the V2 worktree at main revision `2ffd488419786faa705c69a8f81f2171f990a2f2`. The current main `simulation/contracts.py` has changed. Preserve the original plan and source-parity check when reusing these results.

Fresh plans require the V2 worktree at `.tools/worktrees/v2-stage1`, the archived handoff under `outputs/archive/runs/diagnostics/ppo-second-camera-inputs.8oZAn1/`, the V1 donors under `outputs/archive/collaboration/`, the V2 checkpoint at `outputs/archive/scc/scc-job-9120376/run/checkpoints/last.ckpt`, and cached EfficientNet weights. The pinned evaluator reaches the V2 donor through its preserved historical path. The output index lists the historical mappings on bu-desktop. [Output index](../../outputs/README.md)

**Prepare a fresh experiment on CPU.** The snippet assumes an isolated checkout of the revision above with no pre-existing `outputs` entry. Its local link supplies the workspace’s retained inputs. All new results go to a fresh directory in the current workspace. For the original archived plan, use the recorded runtime and paths when verifying its historical hashes.

```bash
PROJECT="$PWD"
: "${REPRO_SRC:?Set REPRO_SRC to the absolute path of the isolated baseline checkout}"
test "$(git -C "$REPRO_SRC" rev-parse HEAD)" = 2ffd488419786faa705c69a8f81f2171f990a2f2 || exit 1
if [ ! -e "$REPRO_SRC/outputs" ] && [ ! -L "$REPRO_SRC/outputs" ]; then
  ln -s "$PROJECT/outputs" "$REPRO_SRC/outputs"
fi
test "$(realpath "$REPRO_SRC/outputs")" = "$(realpath "$PROJECT/outputs")" || exit 1
export CUDA_VISIBLE_DEVICES='' TORCH_HOME="$PROJECT/.cache/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
EVALUATOR="$REPRO_SRC/scripts/evaluate_ppo_distribution_shift.py"
PY="$PROJECT/.venv/bin/python"
DIAG="$PROJECT/outputs/archive/runs/diagnostics"
OUT="$DIAG/$(TZ=America/New_York date +%Y%m%d_%H%M%S)_density-rig-factorial"
"$PY" -B "$EVALUATOR" prepare --model-code "$PROJECT/.tools/worktrees/v2-stage1" \
  --inputs "$DIAG/ppo-second-camera-inputs.8oZAn1" --output "$OUT"
python3 -m json.tool "$OUT/plan.json"
```

Success prints `prepared_not_captured`, 24 captures and 48 model inferences. Configuration changes invalidate the plan; prepare a fresh output rather than editing its hashes. Optional `smoke --output "$OUT"` scores two existing canonical fixtures on CPU (four forwards), without rendering. It is not a completed factorial experiment.

**Manual simulator prerequisite:** use only a separately allocated, idle, asynchronous local server on port 2070. If no such server exists, start one manually in another terminal after confirming that its GPU/ports are available:

```bash
cd /home/jungjae/project/ec518_project
./assets/carla/0.9.15/CarlaUE4.sh -RenderOffScreen -nosound -unattended -carla-rpc-port=2070
```

Do not start a duplicate server or stop an unrelated process. The capture command refuses occupied or synchronously ticked worlds and protected collection ports. It loads the two declared maps on this exclusive server, owns only its new actors/sensors, and restores changed settings/lights through the existing lifecycle code.

**Launch the bounded capture manually:**

```bash
nice -n 10 "$PY" -B -u "$EVALUATOR" capture \
  --output "$OUT" --host 127.0.0.1 --port 2070 --exclusive-server
```

Rerun this same command to resume verified captures. Existing raw files are never overwritten. An interrupted publication leaving a raw file without its receipt fails closed for review. Success is `capture-complete.json` with 24 captures and three distinct dense vehicle masks per site. No server process is launched or killed by this script.

**Launch offline CPU evaluation after capture:**

```bash
nice -n 10 "$PY" -B -u "$EVALUATOR" evaluate --output "$OUT"
python3 -m json.tool "$OUT/evaluation/complete.json"
```

The pre-PPO Stage 2 and completed V2 model stay in evaluation mode with gradients disabled; parameters and all named buffers, including nonpersistent buffers, are fingerprinted. Only RGB and calibration enter inference. Success is 24 conditions, 48 forwards, unchanged frozen state, and `cuda_initialized: false`.

`evaluation/results.csv` and `results.json` contain per-scene vehicle IoU/precision/recall/foreground counts, valid-cell lane IoU at prediction thresholds **0.4 and 0.5**, paired effects, and density-response counts. Rig effects mean **canonical minus random**; density effects mean **15 minus 2**; interaction is the rig-effect change between densities. Summaries retain signed/absolute effects and their ranges. They are descriptive results for six blocks and one random rig, not statistical significance or a comparison of entire rig distributions. Saved probability maps and visibility evidence permit later analysis without rerendering.

Visibility uses semantic/depth points inside recorded vehicle boxes for confirmed visible objects; wholly out-of-frustum objects are nonvisible; unmatched in-view cases remain unknown. Reported strata are positive vehicle-footprint recall/counts, not per-cell visibility or precision over background. Original full-BEV metrics remain unchanged.

**Completed experiment.** All 24 captures and 48 CPU model evaluations passed the frozen-state check. Across the four conditions, pooled vehicle IoU at threshold 0.4 ranged from 4.30% to 8.88% for pre-PPO Stage 2 and from 3.03% to 6.61% for V2. Density effects varied across arrangements. The original `smoke/complete.json` and `evaluation/complete.json` are in the private `outputs/archive/runs/diagnostics/20261207_distribution_shift_verified/` run. [Per-scene metrics](../../outputs/ppo_diagnostics/04-factorial-scenes.csv) · [Paired effects](../../outputs/ppo_diagnostics/04-factorial-contrasts.json)

</details>
