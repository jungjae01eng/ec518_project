# Evaluation

## Purpose

Score fixed, seeded-random and supplied rigs on matched design-validation scenes with a frozen PM. Reports compare the same camera count and protocol without fitting a model or choosing the best rig.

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
    class SCORE,EVAL focus
```
<!-- END EC518 ARCHITECTURE -->

## Files

| File | Responsibility |
| --- | --- |
| [metrics.py](metrics.py) | Pooled vehicle/lane counts, eligible-signal accuracy and visibility summaries |
| [references.py](references.py) | Reference rig sampling, frozen scoring and comparable report summaries |

## Workflow

Sample each random rig once at the fixed rig's camera count, then score every declared rig on the same ordered DV scenes and camera-independent targets.
Compare compatible reports and retain all random scores, since a random-reference average is not a best-of-random search result.

## Usage

This package exposes Python APIs rather than a separate CLI. With a loaded PM, an admitted capture provider and the checkpoint's recorded SHA-256:

```python
from av_rig_design.evaluation.references import reference_rigs, evaluate_rigs, compare_evaluations

records = reference_rigs(fixed_rig, random_count=3, seed=20261115, single_cam=True)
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

## Recorded second-camera diagnostic

Run [evaluate_ppo_camera_addition.py](../../scripts/evaluate_ppo_camera_addition.py) from the repository root. This separate counterfactual diagnostic deliberately compares one versus two cameras; it does not relax the equal-camera-count requirement of the main research comparison API.

External inputs are the completed ledger window3853–3960, its segment `run.json` and settings, candidate deployed source, the complete paired checkpoint3852, canonical scene annotations, panels, reviewed ROI assets, and original Stage1/Stage2 checkpoint files. The runner accepts the bounded SCC directory mirror under `--inputs`. By default it uses the retained local checkpoint copies under `outputs/diagnostics/20261205_011201_tesu-ppo-vehicle-lane/assets/checkpoints/`; `--stage1` and `--stage2` can relocate them, but their hashes must match the paired run provenance. These are external artifacts, not files supplied by a clean checkout.

**CPU input preparation only:** set `INPUTS` to the actual transferred directory. A new output is required on every invocation. Missing artifacts or incompatible provenance stop preparation.

```bash
cd /home/jungjae/project/ec518_project
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
INPUTS="$PWD/outputs/diagnostics/ppo-second-camera-inputs.8oZAn1"
OUT="$PWD/outputs/diagnostics/$(date +%Y%m%d_%H%M%S)_ppo-second-camera-prepare"
nice -n 10 .venv/bin/python -B scripts/evaluate_ppo_camera_addition.py \
  --inputs "$INPUTS" --output "$OUT" --prepare-only
```

Success writes `plan.json`. It pins the first, lower-middle and last episode (starts3853,3901,3955), the exact saved first camera and decision2 action, and five additional cameras sampled once using NumPy PCG64 seed20261206. Every physical dimension is sampled independently and uniformly within the native bounds; the same five mounts are reused across the three episodes and all scenes. A missing skipped camera is explicitly unavailable, never replaced. The source check distinguishes candidate-source agreement from proof of which code actually executed historically.

**Manual rendering and frozen scoring:** only after input preparation passes, allocate a separate local CARLA0.9.15 server on RPC2070, with streaming2071 and secondary2072. Do not attach to the active PPO or collection server. The evaluator requires explicit exclusive ownership and rejects an occupied/synchronous world. It starts no server itself. CPU inference still requires CARLA GPU rendering; wait until this can run without contention. Keep the server in its own terminal, using the existing CARLA installation and launch procedure. The evaluator loads the recorded design-validation map through the existing owner.

```bash
# Run from the repository root after allocating the separate server.
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
INPUTS="$PWD/outputs/diagnostics/ppo-second-camera-inputs.8oZAn1"
OUT="$PWD/outputs/diagnostics/$(date +%Y%m%d_%H%M%S)_ppo-second-camera"
nice -n 10 .venv/bin/python -B -u scripts/evaluate_ppo_camera_addition.py \
  --inputs "$INPUTS" --output "$OUT" \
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

**Local prerequisites.** Run from the repository root with the existing `.venv`, CARLA 0.9.15 SDK/assets, cached EfficientNet weights, and at least 2 GiB free. This diagnostic currently depends on BU-specific external paths: `outputs/diagnostics/ppo-second-camera-inputs.8oZAn1/`, the archived pre-PPO Stage 2 checkpoint and its Stage 1 donor under `outputs/archive/collaboration/20261204_203101_yjpark86.DaFWAC/project/outputs/`, the completed V2 checkpoint under `outputs/imports/scc-job-9120376/run/checkpoints/last.ckpt`, and `.tools/worktrees/v2-stage1` for the native V2 factory. The three checkpoint hashes, source, acquisition assets and reference captures are verified and pinned. These inputs are not supplied by a clean checkout. `--inputs` and `--model-code` relocate the handoff/factory; checkpoint identities and local defaults are explicit in the script.

**Prepare only; no simulator connection or model inference:**

```bash
cd /home/jungjae/project/ec518_project
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
OUT="$PWD/outputs/diagnostics/$(date +%Y%m%d_%H%M%S)_density-rig-factorial"
.venv/bin/python -B scripts/evaluate_ppo_distribution_shift.py prepare --output "$OUT"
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
nice -n 10 .venv/bin/python -B -u scripts/evaluate_ppo_distribution_shift.py capture \
  --output "$OUT" --host 127.0.0.1 --port 2070 --exclusive-server
```

Rerun this same command to resume verified captures. Existing raw files are never overwritten. An interrupted publication leaving a raw file without its receipt fails closed for review. Success is `capture-complete.json` with 24 captures and three distinct dense vehicle masks per site. No server process is launched or killed by this script.

**Launch offline CPU evaluation after capture:**

```bash
nice -n 10 .venv/bin/python -B -u scripts/evaluate_ppo_distribution_shift.py evaluate --output "$OUT"
python3 -m json.tool "$OUT/evaluation/complete.json"
```

The pre-PPO Stage 2 and completed V2 model stay in evaluation mode with gradients disabled; parameters and all named buffers, including nonpersistent buffers, are fingerprinted. Only RGB and calibration enter inference. Success is 24 conditions, 48 forwards, unchanged frozen state, and `cuda_initialized: false`.

`evaluation/results.csv` and `results.json` contain per-scene vehicle IoU/precision/recall/foreground counts, valid-cell lane IoU at prediction thresholds **0.4 and 0.5**, paired effects, and density-response counts. Rig effects mean **canonical minus random**; density effects mean **15 minus 2**; interaction is the rig-effect change between densities. Summaries retain signed/absolute effects and their ranges. They are descriptive results for six blocks and one random rig, not statistical significance or a comparison of entire rig distributions. Saved probability maps and visibility evidence permit later analysis without rerendering.

Visibility uses semantic/depth points inside recorded vehicle boxes for confirmed visible objects; wholly out-of-frustum objects are nonvisible; unmatched in-view cases remain unknown. Reported strata are positive vehicle-footprint recall/counts, not per-cell visibility or precision over background. Original full-BEV metrics remain unchanged.

**Verification evidence:** the final CPU smoke receipt is [complete.json](../../outputs/diagnostics/20261207_distribution_shift_verified/smoke/complete.json). The user subsequently completed all 24 captures and 48 CPU model inferences; [completion receipt](../../outputs/diagnostics/20261207_distribution_shift_verified/evaluation/complete.json) confirms unchanged frozen state. All four cells remained weak: pooled vehicle IoU at prediction threshold 0.4 ranged 4.30–8.88% for Stage 2 and 3.03–6.61% for V2. Density effects varied by arrangement; neither two NPCs nor the sampled random rig restored native-validation performance. See [saved results](../../outputs/diagnostics/20261207_distribution_shift_verified/evaluation/results.json). This small diagnostic does not establish readiness for frozen-perception PPO.
