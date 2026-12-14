# EC518 source guide

The [main README](../README.md) contains setup and workflow commands. The six packages below own the project implementations.

| Directory | Responsibility |
| --- | --- |
| [perception/](perception/README.md) | Three-task PM, supervised losses, CVT handoff and training |
| [camera_design/](camera_design/README.md) | Camera constraints, policy features, rewards and paired checkpoints |
| [simulation/](simulation/README.md) | CARLA, synchronization, calibration, labels and annotation contracts |
| [data_collection/](data_collection/README.md) | Capture, deterministic scheduling, safe recovery and publication |
| [pipeline/](pipeline/README.md) | Shared PM/PPO execution and the vehicle-only baseline |
| [evaluation/](evaluation/README.md) | Frozen metrics and matched rig comparisons |
| [cross_view_transformers/](cross_view_transformers/README.md) | Vendored CVT and native Lightning Stage 1/2 trainer |
| `stablebaselines3/` | Vendored RL algorithms, including `ppo/ppo.py` |
| `configs/` | Capture, collection and experiment profiles |

The historical shared environment scores design-validation observations before fitting on separate TRAIN observations. V3 instead scores each fresh TRAIN observation before adapting on its six-observation FIFO; separate development references never enter rewards or fitting. Both paths use RGB and calibration for prediction, and PPO optimizes its policy after a completed rollout. See the [V3 protocol](pipeline/README.md#mucar-v3-fresh-scene-protocol).

## Root files

| File | Purpose |
| --- | --- |
| [__init__.py](__init__.py) | Lightweight bootstrap for bundled import roots |
| [main.py](main.py) | Original eight auxiliary capture, calibration, count and visualization commands |
| [collect_dataset.sh](collect_dataset.sh) | Shell launcher for `data_collection.workflow` |
| [models.py](models.py) | Saved-name exports of `BEVModel` and `BEVFeatureExtractor` |
| [multitask_perception.py](multitask_perception.py) | Saved-name exports of `MultiTaskPerception`, `MultiTaskLoss` and `build_multitask_from_stage1` |
| [output_paths.py](output_paths.py) | Shared run naming, output reservation and path checks |
| [nusccalib.json](nusccalib.json), [nuscncars.json](nuscncars.json) | Original calibration and vehicle-count reference data |
| [requirements-baseline.lock.txt](requirements-baseline.lock.txt) | Pinned baseline installation list |
| `README.md` | This guide |

Use canonical imports such as `av_rig_design.simulation.labels`. The two saved-name modules export the same canonical classes needed by supported checkpoints and Hydra signatures. They contain no second implementation or global-patch forwarding.

The generic `_compat.py`, old `src` namespace and redundant root wrappers are retired. Supported module commands are in the functional guides. See the [migration and change review](../docs/change_review.md#retired-module-paths) for replacements and unsupported historical import/pickle paths.

## Data and outputs

Collection source inventories identify the current implementations. Existing source hashes remain historical audit records, while saved plans, catalogs, reviews, deterministic identities, manifests and recovery state still govern resume admission. Relocation does not rewrite provenance.

Follow the [output conventions](../docs/output_conventions.md) for new runs. Canonical data and recovery logs remain under their original dataset roots, diagnostics use `outputs/archive/runs/diagnostics/`, and routine tests use temporary directories. Run names use Eastern Time, while historical and recovery timestamps remain unchanged.

The [verification report](../docs/verification.md) distinguishes software checks from outstanding accuracy, GPU-continuation and native CARLA reliability work.

## Acknowledgements

CARLA rendering builds on work by [Jonah Philion](https://www.cs.toronto.edu/~jphilion/). Perception builds on [Cross View Transformers](https://github.com/bradyz/cross_view_transformers), and camera design builds on [DISeR](https://github.com/tzofi/diser).
