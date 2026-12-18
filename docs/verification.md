# Submission verification

The December 17, 2026 review covered a source-only export of `mucar_v3` with the proposed submission files. Model assets were supplied separately. The earlier November 17 collection and GPU record is available with `git show 3cd6d7c:docs/verification.md`.

## Reproduce the offline checks

Run from the repository root. The first two commands use only the Python standard library. For the suite, use the [project environment](../README.md#environment-setup) and its EfficientNet cache.

```bash
python -B scripts/summarize_results.py
python -B docs/update_architecture.py --check
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -m unittest discover -s tests -v
```

[Discovery](../tests/README.md) ran 720 tests with the optional `EC518_V2_DONOR` supplied from job 9120376. **719 passed and one CUDA operator test was skipped.** Without the donor, two additional checks skip. The suite uses temporary fixtures and no running simulator. Four PPO checks formerly ran twice through an imported test class. They now run once each.

## Evidence and limits

| Area | Checked | Limits |
|---|---|---|
| Runtime | Linux, Python 3.10.22, PyTorch 1.11.0+cu113, Lightning 1.6.2 and CARLA client 0.9.15. The two initializer files matched their SHA-256 values. Both download URLs responded. | The review environment used pip 26.2.2. Follow the pinned pip 24.0 installation for legacy Lightning metadata. A new Conda installation was not tested. |
| [Collection](diser_six_collection.md) | Both original acquisition revisions passed their protocol checks. The current source rejected both historical identities as intended. The additional-5k tests use the archived file digests in a fixture. | No new rendering or end-to-end verification of the external 30,000-record corpus. Fresh rendering can change payload hashes. |
| [Stage 1](research/stage1_bc_implementation_verification.md) | Strict CPU loading of all three final donors, 437 state tensors each. Original 52-file training inventories reconstructed. Final scores recomputed across the six camera counts. | Exact recovery requires the matching source and original data. A later training run is a new model. |
| [Stage 2](diser_six_training.md) | Native Stage 1 and Stage 2 Hydra profiles resolved. The historical V1 model loaded all 441 tensors. Re-evaluation of 100 scenes returned 42.0845% vehicle and 54.0912% masked lane IoU. | Logged GPU values were 42.0545% and 54.0834%. The small difference is unexplained. Neither evaluation contained eligible signals. |
| [PPO](../av_rig_design/pipeline/README.md) | All four profiles passed settings preparation and offline admission with the published donors and four development layouts. Both 70/30 CPU checkpoints restored at decision 36 without simulator calls. | CUDA continuation, CARLA startup and shutdown, and long training were not repeated. Historical shutdown faults occurred after checkpoint checks. |
| [Results](../outputs/mucar_v3/README.md) | Recomputed final validation means, all 5,184 online rewards, capture and lane-support counts, episode-end camera counts and the common camera-count adjustment. Fixed and random endpoint values were checked against archived development results. | Single-seed training trajectories and four-layout reference probes cannot establish selected-rig performance after equal adaptation on unseen TEST scenes. |

The local `pip check` reported invalid legacy Lightning dependency syntax and missing notebook extras for nuScenes and the optional Open3D installation. None was needed by the checked execution paths. The [runtime lock](../av_rig_design/requirements-baseline.lock.txt) omits optional notebook and mesh tooling.

## Source compatibility

The original PPO runner records 150 Python files, including the bundled dependencies and inherited calibration helpers. [CARLA setup](../av_rig_design/simulation/carla.py), [scene capture](../av_rig_design/simulation/scene.py) and the [Vulkan selector](../external/select_carla_vulkan_gpu.py) retain their hash-checked bytes, including their original headers. The legacy nuScenes export helpers contain upstream data-root defaults. They are outside the current workflow, which uses repository calibration files. The vendored CVT documentation describes its own example paths and environment.

Use [the archive index](../archive/README.md) for superseded scripts and the historical finite-bank checksum inventory. No active entry point imports the archived scripts. Never replace a recorded digest with the hash of a different deployment.
