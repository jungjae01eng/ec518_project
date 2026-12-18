# Vehicle-only PPO smoke test through decision 36

The December 7 smoke test used six distinct TRAIN vehicle-mask hashes and three separate design-validation layouts, each with 15 NPCs. The initializer was the vehicle Stage 1 checkpoint with SHA-256 `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676`. The bank manifest SHA-256 was `1497a2c7d6b2bf73b5f266d1d2ec33a2e18fecb110f96bdcd671218611b16fc8`.

| Decisions | Episode-final camera counts | Mean reward | PPO approximate KL | Clip fraction | Perception updates |
|---|---|---:|---:|---:|---:|
| 1–18 | 3, 1, 2 | 0.04350 | 0.3792 | 47.22% | 78 |
| 19–36 | 2, 3, 2 | 0.07744 | 0.2239 | 47.78% | 30 |

The first updated policy finished all three sampled episodes with multiple cameras. PPO used six placement decisions per episode, vehicle IoU reward at threshold 0.4, and no camera-count penalty. The action log records normalized placement gates. Placement probabilities were unavailable. [Decisions](decisions.csv) · [Rollout scores, optimizer steps and checkpoint hashes](rollouts.csv)

Fixed-six design-validation IoU rose from 10.90% before fitting to 13.86% at decision 18 and finished at 13.78%. At decision 36, fixed-six TRAIN IoU was 20.17%. The baseline froze the initializer and used the identical first view for its one-camera and six-camera scores. Decision 23 consumed the last updates of the original 108-step perception schedule. Decisions 24–36 used the frozen model, and its state verification passed. Each of the six TRAIN layouts supplied five of the 30 continuation updates. The final nine predicted masks were distinct across the nine recorded layouts. This short run measures placement behavior after one PPO update on a finite scene bank. [Fixed-rig counts and scores](fixed-rigs.csv) · [Per-layout scores and mask hashes](layout-response.csv)

## Separately captured baseline and continuation attempts

The earlier `08:40:04` bank completed its frozen baseline. Its fixed-six pooled vehicle IoU was 16.89% on six TRAIN layouts and 10.85% on three design-validation layouts. The corresponding `08:41:45` baseline scored 16.80% and 10.90%. A direct comparison of the nine acquisition NPZ pairs found identical vehicle masks, camera mounts, intrinsics and extrinsics for all nine layouts. All nine six-view RGB arrays differed. Only the `08:41:45` bank has a retained PPO run. [Both fixed-rig baselines](independent-captures-baselines.csv) · [Per-layout hashes](independent-captures-hashes.csv)

The first continuation saved progress for decisions 19–26. The operator recorded a simulator timeout during decision 27. The run retained an incomplete marker and zero committed transition rows. A separate interrupted retry was reported through decision 20. The successful retry restored step 18 and produced the complete decision 19–36 ledger used here. [Acquisition and recovery receipts](acquisition-and-recovery.json) · [Executed smoke configuration](config.yaml)

The two raw experiment directories in the external archive are `outputs/archive/runs/camera_design/vehicle_bank_20261207_084004/` and `outputs/archive/runs/camera_design/vehicle_bank_20261207_084145/`. The latter holds the original `smoke18-baselines.json`, the incomplete `continue36/`, and the completed `smoke18/` and `continue36-retry1/` records.
