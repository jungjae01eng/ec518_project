# DISeR and MuCaR V3 camera optimization

MuCaR uses the sequential camera designer from [DISeR](https://openaccess.thecvf.com/content/ICCV2023/papers/Klinghoffer_DISeR_Designing_Imaging_Systems_with_Reinforcement_Learning_ICCV_2023_paper.pdf) to study two objectives. One rewards vehicle segmentation. The other averages vehicle and lane-marking segmentation scores. Both keep the same online perception losses. The experiment combines these rewards with two [Stage 1](diser_vs_mucar_v3_stage1.md) initializers. Traffic-signal recognition remains outside this comparison.

## Differences from DISeR

The [released implementation](https://github.com/tzofi/diser/tree/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655), [supplement, §2.3](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Klinghoffer_DISeR_Designing_Imaging_ICCV_2023_supplemental.pdf) and local code describe different parts of the protocol. A release default alone cannot establish the settings used to obtain a paper result.

| Component | DISeR reference | MuCaR V3 implementation |
| --- | --- | --- |
| Scene sampling | Released `src/tools.py` samples generated road waypoints and retries ego placement. | [Fresh TRAIN provider](../../av_rig_design/simulation/fresh.py) samples Town03_Opt waypoints at 1 m spacing, retries collisions at most eight times and requests 15 non-ego vehicles. |
| Targets | The active training call in the release's `env.py` uses the full vehicle target. | The vehicle mask includes all spawned non-ego vehicles, including occluded footprints. A separate overhead teacher supplies masked lane markings on the same grid. |
| Camera actions | Experiment B uses up to six cameras and no camera cost. | [Action bounds](../../av_rig_design/camera_design/README.md) keep roll fixed and vary translation, pitch, yaw and horizontal FoV. An empty rig receives zero reward and produces no synthetic view. |
| Policy features | Released `models.py` uses the first observation's camera count for a minibatch. | The [feature extractor](../../av_rig_design/camera_design/policy_features.py) groups observations by actual count. The policy and perception model (PM) use separate copies of the pretrained encoder. |
| PM adaptation | The released buffer collects observations, but the loss uses the last prediction in the loop. | Each of two [PM updates](../../av_rig_design/perception/training.py) averages the losses of all retained observations, up to six. Both tasks have coefficient 1.0. |
| PPO | The supplement describes two environments and 18 steps per environment. | A single learner collects 18 decisions, then trains for ten epochs of three minibatches each. The profile allows 5,004 decisions. |
| Evaluation | DISeR describes separate candidate selection and per-rig training and testing. | MuCaR evaluates the evolving PM on fixed and random reference rigs at four development layouts. Equal per-rig adaptation and held-out testing remain open. |

### Acquisition and reward

A nonempty rig receives a fresh TRAIN capture even when the latest action skips a placement. The [environment](../../av_rig_design/pipeline/environment.py) scores the PM in evaluation mode before updating it, checks that parameters and buffers stayed fixed during scoring, and then adds the observation to the training buffer. Online AdamW uses weight decay 0.01 and a OneCycle schedule with peak learning rate 0.0004 and 10,008 possible updates. Empty decisions leave the PM and schedule unchanged.

The [annotation code](../../av_rig_design/data_collection/diser_annotations.py) uses synchronized semantic and depth evidence for lane paint. Conservative non-road negatives and a safety buffer leave much of the road unknown. Only valid cells enter lane IoU. Vehicle and lane grids cover 100 m by 100 m at 0.5 m per cell. Models receive RGB and camera calibration. Teacher images, actor boxes and simulator labels serve as supervision and evaluation evidence.

## Results at a common decision budget

All four runs have a verified 1,296-decision prefix with 216 episodes, 72 rollouts and 2,160 PPO optimizer steps per run. The 70/30 vehicle run continued to 5,004 decisions. The comparison below uses only the common prefix. The [endpoint hashes](../../outputs/mucar_v3/endpoint_hashes.csv) identify the paired policy and training payloads at that boundary.

| Stage 1 and reward | Captures | Captures with valid lane cells | Mean terminal cameras | Vehicle IoU | Lane IoU on supported captures |
| --- | ---: | ---: | ---: | ---: | ---: |
| 70/30 vehicle | 1,206 | 1,184 | 3.19 | 9.70% | 60.10% |
| 70/30 joint | 1,188 | 1,167 | 3.81 | 10.30% | 61.80% |
| 90/10 vehicle | 1,203 | 1,181 | 4.91 | 13.59% | 62.28% |
| 90/10 joint | 1,163 | 1,142 | 3.13 | 10.69% | 59.46% |

Recompute this table from [TRAIN counts](../../outputs/mucar_v3/ppo_decisions.csv) and inspect the [DEV endpoints](../../outputs/mucar_v3/dev_references.csv) from the repository root.

```bash
python3 -B scripts/summarize_results.py
```

All TRAIN IoUs use a 0.4 prediction threshold before fitting. Each nonempty capture contributes one vehicle score. The table excludes captures without known lane cells from the lane mean. The joint reward assigns zero to the lane component on those captures. Including those zeros gives lane means of 59.01%, 60.71%, 61.14% and 58.39%, respectively. The mean terminal count includes every episode, even if its final rig is empty.

## Interpretation and reproducibility

The comparison uses one seed, 2022. The number of nonempty decisions changes how many TRAIN scenes each run acquires and how many PM updates it performs. The same seed and decision index do not guarantee matched traffic or identical masks. Perception weights, camera counts and geometry all vary during search. These measurements describe the trajectories and cannot isolate the effect of camera placement.

The [run guide](../../av_rig_design/pipeline/README.md) documents donor admission and paired recovery. DEV probes track the current PM on a fixed rig and three independently sampled, held-fixed six-camera rigs. A first-view subset provides the one-camera control. No learned rig contributes to those reference scores. The [evaluation guide](../../av_rig_design/evaluation/README.md) describes the separate frozen-donor comparison and its limitations.

The archived runs include CARLA shutdown faults after successful checkpoint verification. A valid checkpoint establishes the saved software state. It cannot establish a clean simulator shutdown or bit-identical continuation of live traffic.
