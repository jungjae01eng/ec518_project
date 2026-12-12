# MuCaR V1

1. [Pretrained Stage 1, 4,500 scenes](01-frozen4500/README.md). The nuScenes CVT donor and epoch 40 were compared on disjoint Town03 records.
2. [Stage 1 from scratch, 10,000 scenes](02-stage1-10k/README.md). The teammate's training and separate validation jobs selected epoch 28 for the downstream vehicle donor.
3. [Stage 2](03-stage2/README.md). Six archived job attempts cover failures, a smoke test and multi-task training.
4. [Signal fine-tuning](04-signal-finetune/README.md). The selected signal checkpoint initialized perception for the original PPO run.
5. [Optional-placement and fixed-six PPO](05-ppo/README.md). Includes complete and interrupted segments, resume ancestry, camera counts and performance curves.
