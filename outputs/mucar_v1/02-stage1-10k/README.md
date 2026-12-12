# V1 Stage 1 · 10k vehicle training

SCC job **8989623** trained a vehicle model for 40 epochs and 25,000 optimizer steps on the six-camera `multitask_10k_v1/train` split. This run began from scratch. Its saved Hydra override was `+experiment=cvt_six_10k_scratch`, the vehicle initialization and resume checkpoints were null, and backbone pretraining was disabled. The earlier pretrained frozen4500 experiment has a separate lineage. [Run settings](settings.json)

The training job wrote the loss history. SCC job **9019098** encountered a dataset permission error during validation. Job **9019446** then evaluated all 40 saved epochs on the 100-scene native validation split. It selected **epoch 28, step 17,500**, with vehicle IoU of **45.72% at threshold 0.4** and **43.63% at 0.5**. The checkpoint filename uses zero-based epoch 27. [Training curve](train_epochs.csv) · [Validation by epoch](validation_epochs.csv) · [Selected checkpoint and checksum](selected_checkpoint.json)

[Jobs and outcomes](jobs.csv) · [Training and validation loss figure](train_val_loss.png)
