# SCC 9143720 · vehicle-only PPO through decision 5,004

The job resumed the step-36 checkpoint from SCC 9143458 and finished 276 more rollouts. Across the complete chain, PPO made 5,004 decisions in 834 episodes and perception training used all 60 distinct TRAIN vehicle targets over 29,526 updates. The final three policy episodes ended with 4, 4 and 5 cameras. The executable baseline is Git commit `357b944212c87bc64db3414c4f7eb1f21f49b30f`. [Receipts and input hashes](summary.json)

| Final checkpoint, vehicle IoU at 0.4 | Scenes | Fixed one | Fixed six |
|---|---:|---:|---:|
| Historical TRAIN subset | 6 | 13.60% | 41.97% |
| Design-validation panel used for reward | 3 | 9.71% | 14.71% |
| Independent design-validation panel used for analysis | 9 | 7.51% | 10.43% |

The independent panel's fixed-six IoU peaked at 25.70% at decision 1,188 and fell to 10.43% by the end. The final TRAIN score would substantially overstate performance on the nine analysis layouts. All three rows use fixed reference rigs. The final policy rollout's mean vehicle reward was 0.1434 on its own sequence of rigs.

![Fixed-rig vehicle IoU and camera selection across PPO training](training-progress.png)

| File | Contents |
|---|---|
| [Initial fixed-rig baselines](initial-baselines.csv) | Frozen donor at the start of the preflight on six TRAIN and three design-validation layouts |
| [Reference evaluations](reference-iou.csv) | Counts and pooled IoU at each of 49 saved evaluation points |
| [Decisions](decisions.csv) | Applied normalized placement gate, camera count, reward and number of perception updates performed on each decision. The gate is the clipped action supplied to the environment. |
| [Rollouts](rollouts.csv) | PPO metrics, camera-count distributions, episode endpoints and target diversity for all 278 rollouts, including the two preflight rollouts |
| [Terminal rigs](terminal-rigs.csv) | One row per mounted camera at episode end. Empty rigs are recorded in the decisions table. |
| [Paired checkpoints](checkpoints.csv) | Bundle path relative to the repository root on bu-desktop and SHA-256 of both members of each of the 51 bundles |
| [Executed configuration](config.yaml) | Decoded vehicle-only profile, PPO hyperparameters, perception optimizer schedule, resume step and input hashes |

On bu-desktop the verified final bundle is `outputs/archive/scc/scc-job-9143720/full5004-replayfix1/checkpoint-00005004/`. Its policy and perception state are needed together for a training resume.
