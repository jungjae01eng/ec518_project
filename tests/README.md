# Regression tests

Run these commands from the repository root with the project environment activated.

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests -v
```

The default suite runs on CPU with temporary files, process fixtures and the CARLA client. It does not start a simulator. Follow the [environment setup](../README.md#environment-setup), including the EfficientNet weights and `TORCH_HOME`. Set `EC518_V2_DONOR` to the archived job 9120376 `last.ckpt` for two optional real-checkpoint tests. The CUDA operator check requires a reserved GPU and `EC518_RUN_CUDA_TESTS=1`. See the [verification record](../docs/verification.md) for the latest results.

| Location | Responsibility |
| --- | --- |
| [perception/](perception/) | PM outputs and losses, saved-data loading, Stage 1/2 handoff, training state and native Lightning continuation |
| [camera_design/](camera_design/) | Policy features, camera counts, padding and gradient behavior |
| [simulation/](simulation/) | Camera/label geometry, capture contracts, canonical annotations, provider matching and public simulator commands |
| [data_collection/](data_collection/) | Record admission, capture cleanup, atomic persistence, recovery, process ownership, workflow and publication safety |
| [pipeline/](pipeline/) | Coupled PM/PPO execution, A/B profiles, paired checkpoints and the vehicle baseline |
| [evaluation/](evaluation/) | Signal metrics, frozen scoring, fixed/random references and valid comparisons |
| [test_architecture.py](test_architecture.py), [test_compatibility.py](test_compatibility.py), [test_output_paths.py](test_output_paths.py) | Implementation ownership, architecture figures and links, import/serialization interfaces and no-write output/CLI inspection |
| [fixtures/](fixtures/) | Small shared builders and path/process helpers; no datasets, saved checkpoints or imported TestCases |

Run a category or select a filename without changing the complete-suite command:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests/perception -t tests -v
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python -B -m unittest discover -s tests -p test_native_training_resume.py -v
```

Each category has an `__init__.py` so Python 3.10 discovery descends into it. These import the shared test bootstrap, which keeps test category names ahead of the application's bundled import roots during discovery. Use `tests.fixtures` for shared builders. Importing a test class into another module’s namespace causes duplicate discovery. Use the shared checkout paths instead of assuming a test's directory depth. Keep helpers local when only one module needs them.

Collection process tests require Linux/POSIX process and file-lock behavior. Native, PM-snapshot and paired PPO/PM checkpoints have separate test cases because they restore different state. Their fixtures are generated in temporary directories. These tests verify software contracts; they do not establish perception accuracy, live CARLA crash reliability, GPU training continuation or exact multiworker DataLoader replay.

The [architecture checker](../docs/update_architecture.py) verifies the current figures and links to the [historical diagram](../docs/architecture.mmd). Run `python -B docs/update_architecture.py --check` from the repository root.
