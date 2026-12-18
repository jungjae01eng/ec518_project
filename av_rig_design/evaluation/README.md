# Evaluation

[metrics.py](metrics.py) computes foreground segmentation counts and, for compatible three-task models, governing-signal accuracy. [references.py](references.py) checks held-fixed rigs on matched design-validation panels. MuCaR V3 runs its own four-layout reference protocol in [fresh_experiment.py](../pipeline/fresh_experiment.py).

## Reading the reported scores

| Measurement | Population and aggregation |
| --- | --- |
| Stage 1 validation | For each camera count from one to six, pool TP, FP and FN across 1,189 Town05_Opt records. Average the six resulting IoUs equally. |
| PPO TRAIN | Average pre-update vehicle IoU over nonempty decisions and lane IoU over captures with known lane cells. The reward calculation also retains zero lane scores for unsupported captures. Mean terminal count includes every episode. |
| PPO DEV | For each reference rig, pool counts across four recorded Town05_Opt layouts. Report each random rig and the arithmetic mean across all three. |

Foreground IoU is `TP / (TP + FP + FN)` at sigmoid threshold 0.4. A zero union scores zero. Only cells in `lane_valid` contribute to lane IoU. An all-unknown lane target in the DISeR-aligned online protocol has zero lane reward and zero masked loss. Its support is recorded separately. The [earlier three-task protocol](../../docs/architecture.mmd) reports missing lane support as unavailable and retains eligible off-camera signals in the accuracy denominator.

The Stage 1 trainer performs validation during fitting. The inherited CVT test script uses its training loader. The [archived 100-scene evaluator](../../archive/frozen4500/evaluate_diser_val100.py) applies only to its original frozen vehicle experiment.

## Development references

The [pipeline](../pipeline/README.md#development-evaluation-and-recovery) records a fixed six-camera rig, its first view from the same capture, and three six-camera rigs sampled uniformly within the [native bounds](../camera_design/README.md) using seed 20261115. It holds each rig fixed across the layouts and checks that the PM parameters and buffers remain unchanged during scoring. The PM can change between probes.

To evaluate the starting donor without fitting, prepare **new** settings and an unused output path as in the [run guide](../pipeline/README.md#prepare-and-run-one-arm). With the DEV server ready, use this command in place of training.

```bash
python -B -m av_rig_design.pipeline.experiment "$PROFILE" --run-settings "$ARM.json" --reference-check
```

The result is `$ARM/references.json`. For trained runs, use the saved `analysis.jsonl` probes. The standalone reference operation constructs the donor on CPU and does not restore an adapted PM.

## Scope and limitations

A reference score describes the current PM on a known rig. The separate `--evaluate-selected-rigs` operation requires two nonempty terminal rigs, completed searches with matching donor and budget, original transition logs and matching checkpoint bundles. It scores both rigs and count-matched controls on DEV with one frozen donor. The reported online results do not establish a learned-rig advantage, equal per-rig adaptation or held-out TEST performance.

The [historical diagnostics](../../outputs/ppo_diagnostics/README.md) retain same-capture camera additions and a two-density, two-rig comparison. Their [camera addition](../../scripts/evaluate_ppo_camera_addition.py) and [distribution shift](../../scripts/evaluate_ppo_distribution_shift.py) evaluators require the original panels and source snapshots. Those experiments use different targets from the fresh-scene protocol.
