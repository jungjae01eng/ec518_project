# Implementation change review

Reviewed on 2026-11-17 against the imported DISeR commit `e04c8a0`, the relevant development commits, and the complete working tree at HEAD `d50365d`. The repository is a DISeR-based research extension with documented adaptations, not an exact reproduction of the published experiments.

| Component | Original behavior | Reason for change | Current implementation | Verification | Assessment |
| --- | --- | --- | --- | --- | --- |
| Functional packages and imports | Root files and `src` mixed simulation, learning and orchestration | Make ownership and supported commands clear | Six packages own implementations, with two small saved-name export modules | Fresh-process imports, pickle/class identity, CLI and checkpoint tests | Readability or organizational improvement |
| CVT and shared features | Vehicle-only CVT | Share RGB computation across three required tasks | Inherited CVT, decoder, backbone and focal loss, with an optional encoder feature return | Imported-source comparison, unchanged legacy return path and vehicle parity | Necessary research extension |
| Three-task PM | Vehicle logits only | Add lane markings and governing-signal prediction | Deep calibrated BEV heads plus a shallow spatial signal head, with three supervised task means | CPU loss/gradient tests and actual GPU forward/backward | Necessary research extension |
| Policy features | Used the first camera count across a minibatch, mutated observations and shared an eager backbone | Correct mixed-camera batches and independent policy state | Groups actual views by count, preserves observations and owns a copied template | Mixed-count, gradients, ownership and reload regressions | Verified correctness fix |
| CARLA and BEV geometry | Local runtime assumptions and imported raster orientation | Align the inspected CARLA environment with CVT coordinates | Exact frames, measured calibration and the committed `8cec50b` axis correction | Physical-formula checks, geometry tests and live scratch capture | Necessary compatibility or reliability change |
| Three-task annotations | Original vehicle scope lacked lane and signal supervision | Supply synchronized camera-independent research targets | Explicit NPC/static vehicle scope, conservative lane validity and topology-based governing signals | Label, projection, visibility and full-verifier tests | Necessary research extension |
| Collection and recovery | No complete three-task immutable dataset contract | Preserve data through interruption and observed simulator failures | Deterministic IDs/seeds, checksums, atomic persistence, leases, owned workers and bounded retry state | Persistence/process tests, full checksum scan and two live scratch captures across resume | Necessary compatibility or reliability change |
| Canonical lane references | Fresh teacher targets can vary across rig captures | Keep comparison targets fixed without hiding changed scenes | Explicit optional annotation artifacts, retained raw evidence and strict current geometry/vehicle checks | Canonical preparation, provider and lineage tests | Necessary research extension |
| Native Stage 1/2 | Imported Lightning integration was incomplete and resume selected an implicit file | Support supervised training and explicit continuation | Vehicle Stage 1, three-task Stage 2 and one strict Lightning restore | Configuration, handoff and fixed-batch continuation tests | Verified correctness fix |
| Native optimizer identity | Numeric optimizer IDs do not establish parameter identity | Prevent equal-shaped parameters receiving unrelated Adam moments | Ordered names/groups/tensor specifications and initialized-state inventory, validated before state application | Reordered-parameter, sparse-state, corrupt-state and near-final tests | Necessary compatibility or reliability change |
| Legacy native continuation | Older files lack optimizer identity | Continue only with independently established evidence | Optional checksum-bound attestation, with weights-only loading preserved | Ordinary and attested continuation tests | Necessary compatibility or reliability change |
| Shared camera-design loop | Vehicle-only fitting and scoring | Compare reward objectives under one three-task PM protocol | DV scoring before TRAIN fitting, followed by PPO updates after a rollout | All six A/B/objective fixture conditions and split-leakage tests | Necessary research extension |
| Paired continuation | A policy ZIP cannot restore the coupled PM and capture state | Preserve software state at completed updates | Policy, PM, optimizers, scheduler, provider/vector state, provenance and RNG together | Uninterrupted/resumed equality and invalid-bundle tests | Necessary compatibility or reliability change |
| Evaluation | Loose rig comparisons can mix targets or PM regimes | Make comparisons scientifically interpretable | Frozen matched DV scoring, all seeded-random references retained and explicit regime declarations | Metric, matching, buffer-preservation and report-compatibility tests | Necessary research extension |
| Run outputs | Fixed directories, sibling ZIPs, CWD figures and Hydra writes before main | Avoid overwrite and scattered artifacts | Small path helper, early run reservation and contained artifacts | Real CLI startup/refusal, temporary-output and logger-cleanup tests | Necessary compatibility or reliability change |
| Test organization | Flat tests and cross-TestCase fixture coupling | Keep meaningful coverage easy to locate | Six categories, plain fixtures and a small discovery bootstrap | Full discovery, category runs and preserved regression scenarios | Readability or organizational improvement |
| Boolean panel sizes | Python accepts `True` as an integer | Reject a state that otherwise fails on the next capture | Positive actual integer panel counts required before restoration | Rejection leaves environment, provider, model, optimizer, scheduler, modes and RNG unchanged | Verified correctness fix |
| Loader cleanup in this review | An initial `DictConfig` was immediately overwritten, beside obsolete commented mutations | Remove dead work and misleading examples | The same `to_object` then `DictConfig` reconstruction and strict weights load | Actual before/after public-CVT load, 435 equal state tensors and 270 equal ordered parameters | Readability or organizational improvement |
| Diagram maintenance | Seven independent diagrams would drift | Keep the requested overview consistent | One Mermaid source and a small fixed-target marker updater | Check-only synchronization and source/edge review | Optional or potentially unnecessary, retained for this documentation requirement |

## Complexity intentionally retained

- Synchronization and measured transforms prevent cross-frame pixels, labels and calibration.
- Known-lane masks, governing-signal eligibility and visibility are different facts. Combining them would silently change supervision.
- Scene, target and split checks prevent reward leakage or easier targets for a different camera rig.
- Atomic samples, manifests, leases and process identities cover different persistence and ownership failures.
- Native Lightning files, PM snapshots and paired PPO/PM bundles restore different state. A common checkpoint framework would add coupling.
- Named optimizer identity and explicit legacy evidence prevent ambiguous Adam-state mapping.

The smaller generic array validator was not expanded into another full visibility verifier. The producer, raw-data verifier, saved metadata accessor and live admission each retain their own boundary.

## Simplifications and deferred options

This review changed one invalid-state type check and removed the overwritten loader assignment plus obsolete comments. It did not rewrite neural, optimizer, scheduler, reward or geometry algorithms, and it removed no regression coverage.

A duplicated nonempty-rig bounds check could later delegate to `validate_rig`, but the checkpoint path also handles episode counts, shapes and empty rigs. No measured maintenance or correctness benefit justified changing it now.

Legacy mesh/export helpers and read-existing baseline modes are optional to the main research path, but remain intentional public utilities. There is no demonstrated need to delete them in this review. No major implementation change was found to lack a defensible purpose, though this does not establish useful learned models or final research results.

## Documentation maintenance

Edit [architecture.mmd](architecture.mmd), then run `python docs/update_architecture.py --write`. Run `python docs/update_architecture.py --check` to verify all seven copies without writing.

The dark-blue highlights change by folder. Nodes and edges come from the same source. Diagram consistency is checked mechanically, while its scientific meaning is reviewed against the implementation.

See [verification.md](verification.md) for current runtime evidence, unresolved native failures and collection readiness.

## Retired module paths

The historical `src` namespace is retired. Its implementations remain in `simulation/`; update old imports using this table:

| Retired import | Canonical module |
| --- | --- |
| `src.sim_nuscenes` | `av_rig_design.simulation.carla` |
| `src.multitask_labels` | `av_rig_design.simulation.labels` |
| `src.tools` | `av_rig_design.simulation.scene` |
| `src.annotator` | `av_rig_design.simulation.vehicle_annotation` |
| `src.calib` | `av_rig_design.simulation.calibration` |
| `src.viz` | `av_rig_design.simulation.visualization` |
| `src.utils` | `av_rig_design.simulation.mesh` |

This also retires package-qualified `av_rig_design.src` imports and the direct `src/sim_nuscenes.py` script path. The original explicit rollout diagnostic remains in `simulation.carla.main()`, and `main.py` keeps its eight Fire commands. External scripts and arbitrary Python objects containing old `src` pickle lookups need canonical replacements. Archived scripts and source snapshots remain unchanged historical evidence; use their recorded source snapshot or revision to reproduce them. Supported PM/policy checkpoints retain their required `models`, `multitask_perception`, and CVT identities.

The generic `_compat.py` helper and root `env.py`, `collect_dataset.py`, and `collect_labels.py` wrappers are also retired. Run the vehicle baseline through `python -m av_rig_design.pipeline.vehicle_baseline`, dataset collection through `python -m av_rig_design.data_collection.workflow`, and the pilot through `python -m av_rig_design.data_collection.capture`. The low-level collector is `av_rig_design.data_collection.collector`; managed workers invoke that module from the repository root, retaining their writer-lease descriptor and process-session ownership. Old root imports/script paths and generic old `env` object pickles are outside the retained interface. Patch canonical implementation modules directly rather than expecting the saved-name export modules to forward global mutations.

The following extension aliases are retired. Import the canonical modules directly, or use `python -m` for modules with command-line entry points:

| Retired root module | Canonical replacement |
| --- | --- |
| `canonical_annotations` | `av_rig_design.simulation.annotations` |
| `carla_provider` | `av_rig_design.simulation.provider` |
| `dataset_workflow` | `av_rig_design.data_collection.workflow` (CLI) |
| `prepare_dataset_release` | `av_rig_design.data_collection.release` (CLI) |
| `rl_utils` | `av_rig_design.camera_design.ppo` |
| `multitask_ppo` | `av_rig_design.pipeline.environment` |
| `multitask_evaluation` | `av_rig_design.evaluation.references` |
| `shared_experiment` | `av_rig_design.pipeline.experiment` (CLI) |

Supported continuation stores environment/provider state dictionaries and PM/policy state, without pickling the retired environment, provider, callback, or annotation-loader classes. Generic external Python objects or scripts importing retired names must use the canonical modules. Existing checkpoint files are not rewritten. Legacy workflow names remain recognized by release safety checks for processes launched from older checkouts.
