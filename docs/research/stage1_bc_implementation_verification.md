# B+C Stage 1 verification and recovery

All three [supervised runs](diser_vs_mucar_v3_stage1.md#training-and-validation) completed 40 epochs and 75,000 updates. Each produced a verified final checkpoint and a full 1,189-scene development evaluation for each of six camera counts. The 70/30 and 90/10 runs supplied the two-task PPO experiments. The 50/50 model is the supervised control.

## Completion evidence

The release consists of original, externally stored run directories. Preserve the following files together.

| File | Verification |
| --- | --- |
| `identity.json` | Configuration, training sources, dataset manifests, initializer and numerical backend |
| `updates.jsonl` | 75,000 update records including selected views, identities and counters |
| `checkpoint-00075000/checkpoint.json`, `training.pt` | Checkpoint identity and complete optimizer, scheduler, sampler, RNG and model state |
| `validation-step-00075000.json` | Counts, metrics, threshold, cohort and frozen-model check |
| `completion.json` | Completion status, final step and SHA-256 digests for checkpoint and validation |

[The donor loader](../../av_rig_design/perception/stage1_donor.py) requires a matching protocol, reviewed training-source map and independently supplied checkpoint digest. The full checks include tensor names, shapes, dtypes, finiteness, both BEV heads, optimizer and scheduler counters and the validation receipt. During submission review, all three archival checkpoints loaded strictly on CPU with 437 state tensors apiece. The mean IoUs were recomputed from the six sets of foreground counts.

| Run | Final `training.pt` SHA-256 |
| --- | --- |
| 50/50, job 9256412 | `0dfe73ff8cb08963638a6022c9c0f8350ec21d95d5c62fd8d63749d19ec6562b` |
| 70/30, job 9262641 | `52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed` |
| 90/10, job 9262642 | `98252419ff85ebf42d4ed774f76479f034f6bed638fc9e3e27c7927ac0ec23e1` |

The [weighted-run source map](../../av_rig_design/configs/mucar_stage1_bc30k_70_30_source.json) covers both 70/30 and 90/10. For 50/50, use `source_sha256` from the **original verified job 9256412** identity file, SHA-256 `03ceaf2bf8637ce319c56283107b139a6c46d4a5cffa29aab8d53c5b0c6cf187`. Its 52 hashes match the production source archive `production-review1.tar.gz` (SHA-256 `bfa26fe32e18a80bc4c99ace4fd5e4c2e4d48c4fe14c7d9543572f83865830e4`). The earlier `mucar_stage1_bc30k_source.json` has different training and qualification hashes and fails admission for this completed control. See [source reconstruction](diser_vs_mucar_v3_stage1.md#reconstruct-the-original-training-sources).

## Checkpoint boundaries

[The training loop](../../av_rig_design/perception/stage1_training.py) saves after committed optimizer updates, every 1,000 steps and at each epoch boundary, before validation. Evaluation restores model modes and RNG and checks parameters and persistent and nonpersistent buffers. A valid checkpoint can survive a failed evaluation. A run with an `INCOMPLETE` marker is ineligible as a completed donor.

For an interrupted run, repeat the original training command with `--resume "$CHECKPOINT_DIR"` and a fresh `--output`. Point `CHECKPOINT_DIR` at the verified directory containing `checkpoint.json` and `training.pt`. The runner restores the next batch cursor and keeps the original 75,000-update schedule. Keep the source, resolved paths, dataset and validation-view identities, initializer, configuration and numerical backend unchanged. Work after the last saved cursor can be repeated. A completed 75,000-update checkpoint has no remaining training steps.

## Final evidence review and production decision — December 15

The two diagnostic jobs below preceded production on an NVIDIA A100 80 GB. Their original numerical checks failed. The [reviewed admission procedure](../../scripts/scc_stage1_bc_review.py) instead required exact immediate restoration and successful bounded continuation, while retaining both failed numerical results. This decision left the loss, model, optimizer and training schedule unchanged.

- **Job 9253112.** Dataset admission and the two six-camera, physical-batch-16 stress phases passed, including the maximum LR probe. Initialization and immediate restoration were bitwise exact. The independent first update differed in 109 paths, with maximum absolute difference 0.000798583. Continuation differed in 499 paths, with maximum difference 9.65625 in BatchNorm running variance.
- **Job 9255169.** Three uninterrupted controls were compared with a held-out trajectory on the same six batches. Same-process and fresh-process restarts both used that trajectory's update-3 checkpoint. The restarts reached update 6 and 96 cumulative presentations, with matching sample IDs, views, tensor hashes, sampler and discrete counters. All measured outputs and states remained finite. Floating-point differences exceeded the original control envelope.

The first observed differences appeared in backward gradients at update 1 for the uninterrupted comparisons and update 4 for both restarts. Differences in forward outputs and losses followed one update later. The deterministic probe rejected `upsample_bilinear2d_backward_out_cuda` under PyTorch 1.11 and CUDA 11.3. This is consistent with GPU nondeterminism. The probe cannot establish a unique cause.

| Comparison | Maximum absolute joint-loss difference | Vehicle probability max / RMS | Lane probability max / RMS | Vehicle / lane mask disagreement at 0.4 |
| --- | ---: | ---: | ---: | ---: |
| Held-out vs control 0 | 0.000998974 | 0.0677642 / 0.00145979 | 0.257877 / 0.00751907 | 0.0271875% / 0.292969% |
| Held-out vs control 1 | 0.00167906 | 0.416354 / 0.00467142 | 0.825727 / 0.0230506 | 0.0687500% / 0.595000% |
| Held-out vs control 2 | 0.000750422 | 0.111493 / 0.00208721 | 0.414676 / 0.00973111 | 0.0462500% / 0.386250% |
| Same-process restart | 0.00116920 | 0.0344457 / 0.000916178 | 0.170767 / 0.00527821 | 0.0104688% / 0.206406% |
| Fresh-process restart | 0.000686765 | 0.0265192 / 0.000818380 | 0.183470 / 0.00480082 | 0.0123438% / 0.202031% |

These historical values come from the job's comparison summaries. Controls span updates 1–6 and restarts span updates 4–6. Disagreement counts all 640,000 cells per batch, including background and unknown lane cells. The comparisons share a reference run, and the control maxima have no calibrated error coverage. They cannot guarantee foreground IoU stability or numerical equivalence over a full run.

## Reproduction limits

Production used the [deployment launcher](../../scripts/scc_stage1_bc30k.sh) with a separately reviewed receipt for 50/50 and the same baseline review for the ablations. That launcher depends on a deployment-specific `SOURCE_SHA256SUMS`, scheduler environment and original evidence directories. These private inputs are external to a clean checkout. The [direct training commands](diser_vs_mucar_v3_stage1.md#training-and-validation) invoke the same training module without reproducing cluster admission or scheduling.

[Sampler tests](../../tests/perception/test_stage1_bc_data.py), [checkpoint tests](../../tests/perception/test_stage1_bc_training.py), [qualification tests](../../tests/perception/test_stage1_bc_qualification.py) and [donor admission tests](../../tests/perception/test_stage1_bc_donor.py) exercise complementary CPU fixtures. They do not establish bitwise GPU trajectory equivalence.
