# MuCaR implementation guide

`av_rig_design` connects synchronized CARLA captures, calibrated BEV perception and PPO camera design. Run module commands from the checkout root with the [environment configured](../README.md#environment-setup).

## Execution paths

| Component | Entry points and contracts |
|---|---|
| [Data collection](data_collection/README.md) | `diser_dataset.py` records six calibrated RGB views per trajectory. `diser_annotations.py` builds vehicle, lane and signal targets. `workflow.py` manages the earlier variable-camera collection. |
| [Simulation](simulation/README.md) | `provider.py` controls world ownership. `fresh.py` supplies fresh TRAIN scenes and replays development layouts. `carla.py` and `scene.py` handle native actors, sensors and measurements. |
| [Perception](perception/README.md) | `stage1_training.py` fits and validates the two BEV heads. `stage1_donor.py` checks completed checkpoints. `model.py` and `losses.py` also support the separate three-task model. |
| [Camera design](camera_design/README.md) | `space.py` maps actions to physical poses and FoV. `policy_features.py` encodes real views. `rewards.py` combines task scores. `ppo.py` saves and restores paired state. |
| [Pipeline](pipeline/README.md) | `experiment.py` dispatches profiles. `fresh_experiment.py` prepares runs, evaluates reference rigs and resumes. `environment.py` scores each nonempty rig before fitting the PM. |
| [Evaluation](evaluation/README.md) | `metrics.py` computes foreground counts and eligible signal accuracy. `references.py` supports matched, frozen comparisons. |

The [configs](configs/) directory separates collection plans, training loss profiles and camera rewards. `vehicle_lane_stage1_bc*.yaml` controls supervised training. `mucar_v3_diser_vehicle_lane_*reward*.yaml` selects the donor and reward. All four final profiles share the [scene specification](configs/mucar_v3_diser_vehicle_lane_scene.yaml). Signal recognition belongs to the [separate Stage 2 workflow](../README.md#3-train-and-evaluate-stage-2-separately).

## Using the component

The commands below inspect interfaces, print a resolved PPO profile and reproduce saved metrics without starting CARLA. Follow the [root workflow](../README.md#running-the-pipeline) for live operations.

```bash
python -B -m av_rig_design.data_collection.diser_dataset --help
python -B -m av_rig_design.perception.stage1_training --help
python -B -m av_rig_design.pipeline.experiment av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml
python -B scripts/summarize_results.py
```

Use the bundled [CVT](cross_view_transformers/) and [Stable-Baselines3](stablebaselines3/) implementations with the [runtime lock](requirements-baseline.lock.txt). The [Lightning trainer](cross_view_transformers/scripts/train.py) uses Hydra experiment profiles for native Stage 1 and Stage 2. The [Vulkan selector](../external/select_carla_vulkan_gpu.py) matches CARLA to the allocated NVIDIA device in scheduler deployments.

Keep [models.py](models.py) and [multitask_perception.py](multitask_perception.py) available for serialized names. [output_paths.py](output_paths.py) reserves new run directories. Restoring an experiment checks source hashes as well as weights. See [checkpoint and bank requirements](pipeline/README.md#required-external-inputs) before moving assets or changing code.
