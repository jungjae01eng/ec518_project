# Regression tests

Run these commands from the repository root with the project environment activated.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests -v
```

The default suite uses CPU fixtures, temporary files and harmless local child processes. The latest V3 CPU run (2026-12-13) executed 583 tests: 580 passed, one GPU test skipped, and two historical additional5k launcher tests errored on their frozen source-protocol hash gate. These guards remain intentional; use the historical pinned deployment for that collection rather than replacing its hashes. The 18 focused V3 runner/checkpoint tests passed. It does not need a running CARLA server. Install the pinned project dependencies and CARLA Python client first; policy import checks also need the EfficientNet weights described in the [main setup guide](../README.md). Set `TORCH_HOME` to the existing cache when needed. CUDA operator checks are skipped unless `EC518_RUN_CUDA_TESTS=1`; reserve a GPU window before opting in.

| Location | Responsibility |
| --- | --- |
| [perception/](perception/) | PM outputs and losses, saved-data loading, Stage 1/2 handoff, training state and native Lightning continuation |
| [camera_design/](camera_design/) | Policy features, camera counts, padding and gradient behavior |
| [simulation/](simulation/) | Camera/label geometry, capture contracts, canonical annotations, provider matching and public simulator commands |
| [data_collection/](data_collection/) | Record admission, capture cleanup, atomic persistence, recovery, process ownership, workflow and publication safety |
| [pipeline/](pipeline/) | Coupled PM/PPO execution, A/B profiles, paired checkpoints and the vehicle baseline |
| [evaluation/](evaluation/) | Signal metrics, frozen scoring, fixed/random references and valid comparisons |
| [test_architecture.py](test_architecture.py), [test_compatibility.py](test_compatibility.py), [test_output_paths.py](test_output_paths.py) | Implementation ownership, shared README diagrams, import/serialization interfaces and no-write output/CLI inspection |
| [fixtures/](fixtures/) | Small shared builders and path/process helpers; no datasets, saved checkpoints or imported TestCases |

Run a category or select a filename without changing the complete-suite command:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests/perception -t tests -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests -p test_native_training_resume.py -v
```

Each category has an `__init__.py` so Python 3.10 discovery descends into it. These import the shared test bootstrap, which keeps test category names ahead of the application's bundled import roots during discovery. Import shared helpers through `tests.fixtures`; do not import another test module or call another TestCase's setup. Use the shared checkout paths instead of assuming a test's directory depth. Keep helpers local when only one module needs them.

Collection process tests require Linux/POSIX process and file-lock behavior. Native, PM-snapshot and paired PPO/PM checkpoints have separate test cases because they restore different state. Their fixtures are generated in temporary directories. These tests verify software contracts; they do not establish perception accuracy, live CARLA crash reliability, GPU training continuation or exact multiworker DataLoader replay.

The overall diagram has one source in [docs/architecture.mmd](../docs/architecture.mmd). After editing it, run `python -B docs/update_architecture.py --write`. The architecture test runs its read-only `--check` mode from outside the checkout.
