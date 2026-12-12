# Fixed-six perception training

The `cvt_diser_six_stage1_v1` profile trains the original vehicle CVT on six real, calibration-paired views per scene. Its reader verifies record identity, camera order, six synchronized frames and measured calibration. Stage 1 reads RGB, calibration and the vehicle target. Stage 2 opens the same records and also reads lane and governing-signal labels.

| Setting | Stage 1 | Stage 2 |
| --- | --- | --- |
| Initialization | [Pinned nuScenes vehicle checkpoint](../av_rig_design/perception/cvt.py), all 435 state tensors | Native Stage 1 checkpoint trained on these TRAIN/VAL manifests |
| Optimizer | Fresh AdamW | Fresh AdamW and two new task heads |
| Schedule | 40 epochs, one OneCycle | One initial supervised pass, configurable with `trainer.max_epochs` |
| Physical batch | 16 scenes × 6 cameras, eight workers, one GPU | Same |
| Production horizon | 25,000 TRAIN scenes → 1,563 updates/epoch → 62,520 updates | 1,563 updates |

Both profiles use seed 2022, maximum LR 0.004, weight decay 1e-7, warmup proportion 0.3 and gradient clipping at 5. Stage 1 starts at LR 0.0004 and trains with ordinary BatchNorm. The last partial batch counts toward every epoch. The released generic 30,001-update default differs from the paper’s 40 epochs at this batch size.

## Check the pilot

Run from the checkout with the EC518 environment activated. Set `EC518_DATA_ROOT` to the **completed reconstructed pilot** containing `train/manifest.json` and `val/manifest.json`. The smoke test expects 40 TRAIN and 20 VAL records by default.

```bash
export EC518_REPO="$PWD"
export EC518_PYTHON="$(command -v python)"
export TORCH_HOME="$EC518_REPO/.cache/torch"
# Set EC518_DATA_ROOT and EC518_NUSCENES_CHECKPOINT to the staged pilot and original donor.
python -B -m av_rig_design.perception.diser_smoke --mode inputs \
  --data-root "$EC518_DATA_ROOT" --workers 8 --output /tmp/ec518-six-inputs.json
qsub -P rlvn -v EC518_REPO,EC518_PYTHON,EC518_DATA_ROOT,EC518_NUSCENES_CHECKPOINT,TORCH_HOME \
  av_rig_design/perception/scc_diser_smoke.sh
```

Use a new receipt path for each CPU check. The SCC job requests one 80 GB A100 and eight CPU slots, verifies every pilot file, then runs a single supervised Stage 1 optimizer update. The node needs access to the selected Python environment, cached EfficientNet-B4 constructor weights, donor file and dataset. Check the job’s `inputs.json` and `stage1.json` under `outputs/archive/runs/diagnostics/`.

The job uses the ordinary shuffled TRAIN loader and standard BatchNorm. With the pilot counts its OneCycle horizon is 120 updates. The smoke exits after the first step and records the pre-clipping gradient norm, learning rates, output shape and peak GPU memory.

## Resolve or run a full stage

Set `EC518_DATA_ROOT` to the separate, complete reconstruction with 25,000 TRAIN and 1,500 VAL records. Both profiles keep TEST closed. These commands print the resolved configurations without starting training.

```bash
trainer=av_rig_design/cross_view_transformers/scripts/train.py
python -B "$trainer" +experiment=cvt_diser_six_stage1_v1 --cfg job --resolve
# Set EC518_STAGE1_CHECKPOINT to the chosen trained six-view Stage 1 file.
python -B "$trainer" +experiment=cvt_diser_six_stage2_v1 --cfg job --resolve
```

For an authorized training run on an allocated GPU, omit `--cfg job --resolve`. `EC518_TRAIN_OUT` and `EC518_STAGE2_OUT` override the Stage 1 and Stage 2 output bases. The trainer writes full native checkpoints after validation and retains `checkpoints/last.ckpt`. Native continuation takes `experiment.resume_checkpoint=/absolute/path/to/last.ckpt` and starts a new output run. Keep the original donor available.

The Stage 2 loss ignores unknown lane cells and ineligible signals. A uniquely associated governing light may be eligible when it is off camera. Check the pilot’s counts of known lane negatives and eligible signals before interpreting lane IoU or signal accuracy.
