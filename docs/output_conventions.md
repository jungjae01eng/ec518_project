# Generated files

Use one run directory for related configuration, metrics, logs, figures and checkpoints. New automatic run names are `YYYYMMDD_HHMMSS_short-description`, in **Eastern Time (`America/New_York`)**. The timezone uses **EST (UTC−05:00)** in winter and **EDT (UTC−04:00)** during daylight saving time, independent of the machine’s local timezone. Category directories have permanent names. Add an issue number only when relevant, for example `20261117_120000_issue-21-gpu-resume`.

| Location | Contents |
| --- | --- |
| `datasets/<dataset>/` | Canonical samples, split manifests, reviews, provenance and collection recovery state |
| `outputs/archive/runs/training/stage1/<run>/` | Vehicle-BEV training |
| `outputs/archive/runs/training/stage2/<run>/` | Three-task training |
| `outputs/archive/runs/training/vehicle/<run>/` | Inherited generic CVT training |
| `outputs/archive/runs/camera_design/experiment_a/<run>/` | Single-camera design runs |
| `outputs/archive/runs/camera_design/experiment_b/<run>/` | Multi-camera design runs |
| `outputs/archive/runs/evaluation/<run>/` | Explicit evaluation and figure runs |
| `outputs/archive/runs/diagnostics/<run>/` | Bounded pilots, inspections and requested debugging |
| `outputs/archive/runs/frozen4500/` | Original frozen4500 run, model and same-town evaluation |
| `outputs/archive/scc/scc-job-<id>/` | Original workstation mirrors of SCC jobs 9120376 and 9143720 |
| `outputs/archive/deployments/` | Original long-bank SCC source and staged inputs |

The default output helpers use `outputs/archive/runs/` for newly generated local runs. Existing provenance, checkpoints and collaborator handoffs have their own archive directories. Dataset snapshots and collection recovery state live in `datasets/`.

## Select a destination

For a report or GitHub submission, use the [experiment results index](../outputs/README.md). Results are grouped by research phase. Give an SCC result the directory name `scc-job-<id>/` within its phase and include its metrics, checkpoint identity and evaluation conditions. Retain large transfer payloads, complete checkpoints and logs under `outputs/archive/` on the workstation. The phase folders contain compact evidence for readers. Saved SCC settings and receipts retain their execution-time paths. See the [results index](../outputs/INDEX.md) for current evidence locations.

- **Collection:** `python -m av_rig_design.data_collection.workflow --new` defaults to this checkout's `datasets/ec518_multitask/`. `--output /absolute/dataset` overrides it. For resume/status/verification of an existing collection, select its original root explicitly. Never use a publication view as a resume root.
- **B+C Stage 1 and fresh PPO** require explicit output directories. The [final workflow](../README.md#running-the-pipeline) creates a new parent for each set of runs. Save PPO settings alongside the run directory. The [portable result tables](../outputs/mucar_v3/README.md) are separate from live outputs.
- **Native Lightning Stage 1/2** defaults are the stage directories above. `EC518_TRAIN_OUT` and `EC518_STAGE2_OUT`, or `experiment.save_dir=/absolute/base`, override the base. `experiment.uuid=<run>` overrides the leaf. Hydra logs/configuration, TensorBoard events and checkpoints share that leaf; offline W&B also stays below it. Checkpoint output must remain inside the run.
- **Vehicle camera baseline:** `log_dir: null` selects an A/B category from `SINGLE_CAM`. An explicit YAML `log_dir` selects the exact run. Final `policy.zip`, `config.yaml`, monitor data, best policy/PM checkpoints and optional figures stay together. Fresh-run refusal applies to supported `TEST_MODE: 3`; historical read-existing modes keep their explicit path semantics. Intentional best-checkpoint replacement within the run is preserved.
- **Shared A/B runner:** version-1 run settings deliberately require an absolute `output`. Keep that schema and its paired continuation bundle. Use the helper below when preparing settings; the runner refuses an occupied destination.
- **Pilot/PM diagnostics:** omitting `--output` selects one fresh diagnostics run. An explicit path must also be new. Configuration inspection does not allocate a run.
- **Release preparation:** always supply explicit `--source`, `--output`, `--card` and snapshot label. `datasets/huggingface_prepared/<release>/` is a local staging convention, not canonical data or recovery state. Hardlinked payloads must not be edited or chmodded.

Choose a conventional shared-run destination without creating it:

```bash
python - <<'PY'
from av_rig_design.output_paths import default_output
print(default_output('camera_design/experiment_b', 'joint-search'))
PY
```

Default paths are anchored to the checkout, independent of the launch directory. Use absolute custom paths for reproducible commands, especially dataset, initializer, resume-checkpoint and attestation inputs. The repeated hour when daylight saving time ends can produce the same timestamp twice. Existing collision checks refuse reuse; choose another explicit run ID if needed. Same-second collisions are handled in the same way. Historical receipts retain their original run identifiers, paths and timestamps.

## Run contents and continuation

Keep the resolved configuration and input identities, the metrics/transition ledger, final summary, and the checkpoints required for continuation. Native runs use `.hydra/`, event files and `checkpoints/`. Shared runs use `run.json`, `transitions.jsonl`, `summary.json` and complete `checkpoint-<step>/` bundles containing both policy and PM state. Keep incomplete markers after failures; they prevent partial results from being accepted.

Native and shared continuation read the old checkpoint and write a **fresh run**. Retain original dataset manifests, initializer files and paired checkpoint members. Renaming outputs does not authorize changing their recorded provenance or scientific configuration. Hydra metadata and file-log overrides must stay inside the run. Custom callbacks own their explicitly configured destinations. Native Hydra multirun is refused; launch one declared run at a time. `--cfg job --resolve` inspects configuration without reserving a directory.

## Other writers and temporary files

| Producer | Output policy |
| --- | --- |
| Collection manager, workers and native debugger | Keep dataset-owned `collection-logs/`, episode names and UTC recovery/provenance timestamps unchanged. Saved recovery records can reference these paths. |
| Canonical annotation preparation | Explicit fresh artifact directory; preserve its complete manifest/NPZ bundle and marker contract. |
| Pure evaluation/reference APIs | Return reports; the caller chooses whether and where to save them. No automatic file or plot generation. |
| Inherited CVT `test.py` / `viz.py` | Evaluation profile; run-local figures/logs/configuration. `experiment.checkpoint_path` remains an input. |
| CVT benchmark, overfit, data view and conversion | Diagnostics profile for invocation files. Conversion still writes loader-consumed labels to explicit `data.labels_dir`; their layout is unchanged. |
| Legacy capture/export helpers | Explicit dataset/export root. Calibration JSON exports require explicit filenames; visualization and histograms default to diagnostics runs. Per-frame writers do not allocate timestamp directories; repeated frame filenames retain caller-owned replacement semantics. They do not provide fresh-run refusal. |
| Dataset loading and IoU helpers | No automatic debugging PNGs. Use an explicit inspection command when images are needed. |
| Unit tests and codec self-check | Automatically cleaned temporary directories; no permanent `outputs/` runs. |
| Model/runtime caches | Dependency caches and CARLA installation/runtime files are separate from research runs; keep the documented Torch cache under `.cache/torch/`. |

Do not delete datasets, recovery logs, selected research checkpoints or unique reference evidence as routine housekeeping. Remove failed/disposable runs only after checking their continuation and provenance dependencies. Live Unreal/GPU cache behavior requires a separately approved resource window; CPU path tests do not establish it.
