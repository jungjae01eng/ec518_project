# B+C Stage 1 implementation and execution verification

Review date: December 15, 2026. Stage 1 production job **9256412** was submitted after the reviewed receipt and fresh source/data/runtime admission, and was running on an A100 80 GB as of December 16; completion and validation are pending. The scientific recommendation was **GO under the separately identified exact-integrity and functional-recovery review below; numerical trajectory equivalence remains unqualified.** Jobs9253112 and9255169 retain their original failed numerical-gate results. The research configuration is unchanged. Historical preparation and submission statements below describe the state when those sections were written.

The research comparison and decision register are in [DISeR versus MuCaR V3 Stage 1](diser_vs_mucar_v3_stage1.md). This report concerns actual implementation and execution evidence, not expected model quality.

## Final evidence review and production decision — December 15

This section supersedes the historical preparation/NO-GO statements below. Evidence is the user's authenticated SCC extraction of job9255169 `assessment/assessment.json`, all five comparison summaries, the deterministic probe, and job9253112's earlier capacity/recovery receipts. Noninteractive SSH authentication was unavailable. No additional GPU execution was needed. Detailed tensors remain on SCC; summaries were checked against the implementation that produces them.

There is **one held-out uninterrupted trajectory compared with three independent calibration controls**, not three independent held-out trajectories. The three calibration pairs themselves share runs. Both restarts resume the held-out trajectory's exact update3 checkpoint.

| Comparison | First gradient difference | First forward/loss/forward-BN difference | AdamW floating-state difference | Discrete-state failures |
| --- | --- | --- | --- | --- |
| Held-out versus control0 | update1 backward | update2 forward | update1 postupdate | 0 |
| Held-out versus control1 | update1 backward | update2 forward | update1 postupdate | 0 |
| Held-out versus control2 | update1 backward | update2 forward | update1 postupdate | 0 |
| Same-process restart | update4 backward | update5 forward | update4 postupdate | 0 |
| Fresh-process restart | update4 backward | update5 forward | update4 postupdate | 0 |

Inputs, sample/payload IDs, selected cameras, sampler and counters match exactly. The initial forward predictions, losses and forward BN buffers are identical in each comparison. Gradient differences precede subsequent forward differences. Vehicle-head BN affine gradients first differ after clipping (update1 or4), while other gradient groups already differ before clipping. The group summary combines gradients and model parameters; therefore it does not independently locate the first changed model-parameter snapshot or post-backward BN buffer. Those remain available in full per-stage JSON/PT records. The first named tensor in traversal order is not a causal kernel localization. The strict A100 probe specifically rejects `upsample_bilinear2d_backward_out_cuda` as unsupported for deterministic execution in Torch1.11/CUDA11.3; this supports a backward nondeterminism explanation without establishing it as the sole cause.

Observed maxima below are over each comparison's saved forward stages. Maxima/RMS may occur at different steps or elements. Control comparisons cover updates1–6; restart comparisons cover4–6 from an identical boundary3. They are descriptive, not equal-horizon statistical tests.

| Comparison | Joint loss absolute difference | Vehicle probability max / RMS | Lane probability max / RMS | Vehicle / lane mask disagreement at0.4 |
| --- | --- | --- | --- | --- |
| Held-out/control0 | 0.000998974 | 0.0677642 / 0.00145979 | 0.257877 / 0.00751907 | 0.0271875% / 0.292969% |
| Held-out/control1 | 0.00167906 | 0.416354 / 0.00467142 | 0.825727 / 0.0230506 | 0.0687500% / 0.595000% |
| Held-out/control2 | 0.000750422 | 0.111493 / 0.00208721 | 0.414676 / 0.00973111 | 0.0462500% / 0.386250% |
| Same-process | 0.00116920 | 0.0344457 / 0.000916178 | 0.170767 / 0.00527821 | 0.0104688% / 0.206406% |
| Fresh-process | 0.000686765 | 0.0265192 / 0.000818380 | 0.183470 / 0.00480082 | 0.0123438% / 0.202031% |

Peak vehicle/lane task-loss absolute differences respectively: control0 `7.10040e-6 / 9.94682e-4`; control1 `2.78358e-5 / 1.68169e-3`; control2 `2.93329e-5 / 7.52687e-4`; same-process `2.45916e-6 / 1.17171e-3`; fresh-process `2.57045e-6 / 6.88314e-4`. Fresh vehicle/lane logit maxima are0.634742/0.776905, versus control maxima up to3.05559/6.38872. Local probability changes can be substantial: a small all-cell RMS does not establish foreground IoU equivalence. Mask disagreement is over all640000 prediction cells, not foreground-only or lane-valid-only support. No validation-IoU stability or long-horizon guarantee follows from it.

The earlier unlabelled tail includes genuine corresponding-element examples: BN variance230844.09375 versus230818.484375 differs25.609375 (approximately0.01109% of the larger magnitude); an encoder parameter−0.19140227 versus−0.19030689 differs0.00109538 (approximately0.5723%); a gradient0.00628108 versus−0.00201672 changes sign. These examples must not be assigned to a comparison because its file header was omitted. The scaled errors use `abs(a-b)/(1e-6+1e-5*max(abs(a),abs(b)))`; they are dimensionless tolerance units, not percentages. Full per-element relative distributions cannot be reconstructed from selected maxima; near-zero denominators also make raw relative errors misleading.

### Why the numerical screen failed and what it establishes

The frozen maximum from three controls has no calibrated coverage or false-rejection probability. Requiring every tensor/step/stage/max/RMS statistic to pass compounds that problem, and paired calibration errors are dependent. Exceeding this envelope is an observed failure of the declared diagnostic screen; it is not sufficient evidence of a training or recovery implementation failure. Failure counts663/2725/883 versus30/20 also have unequal horizons and correlated measurements (scalar maximum/RMS duplicate one error). They cannot quantify comparative severity.

Recovery predictions and task losses show no excess at the broad aggregate scale of the observed uninterrupted comparisons, and both begin diverging at the same execution phase. Some individual metrics exceed the calibration envelope; this review does not erase them. The evidence does not demonstrate a recovery-specific numerical defect, nor does it prove statistical equivalence. No tolerance is increased to manufacture a pass.

### Separately identified admission decision

The reviewed production criterion is exact recovery integrity plus bounded functional correctness, with numerical continuation characterized but **unqualified**. It is a deliberate admission-policy change, not a change to training and not a relabelling of either historical failed receipt.

- **Exact integrity: passed for tested boundaries.** Immediate restoration covers all named parameters, persistent/nonpersistent buffers, optimizer, scheduler and Python/NumPy/Torch CPU/CUDA RNG. Restore validates dataset/source/config/backend identity, sampler cursor, optimizer mapping/options, counters and full scheduler horizon. All five comparison summaries have empty discrete-state failure lists.
- **Functional continuation: passed for tested suffix.** Same/fresh restarts consume updates4–6 and reach cumulative6 updates/96 presentations, with matching actual input hashes/IDs/camera indices/sampler. Forward outputs/losses, preclip/postclip gradients and postupdate model/optimizer state are finite; AdamW and OneCycle counters equal each committed step. This verifies the tested suffix, not every epoch transition of a75000-update run.
- **Numerical trajectory equivalence: unqualified.** The ordinary backend cannot guarantee identical future gradients. Retain all drift receipts and report the limitation. A new statistical regression bound would need independently justified coverage and task-level endpoints; it is unnecessary to invent one for this production decision.

**GO recommendation:** proceed with the unchanged30k/40epoch/physical16/75000update/1.2m-presentation, FP32 normal-BN vehicle+lane experiment, original nuScenes initializer, AdamW/OneCycle maxLR0.004. Capacity/max-LR stress and dataset admission from9253112 remain useful positive evidence. No further GPU diagnostic is required before this reviewed launch. Predictive quality, long-run stability and trajectory reproducibility remain empirical outcomes to monitor via separate vehicle/lane validation metrics and verified epoch/periodic checkpoints.

The reviewed launcher must bind both job identities, unchanged evidence hashes, exact functional checks, fresh production admission and matching runtime. It must preserve the legacy strict gate and the historical `no_go`/`production_qualified=false` receipts. Production starts from the original initializer, never from diagnostic checkpoint0/3/6. Recovery uses only a production checkpoint with matching production identity. Actual submission remains manual.

The prepared implementation adds `train-reviewed` to the existing SCC launcher and a focused `scripts/scc_stage1_bc_review.py` receipt verifier. Its distinct protocol is `bc30k_reviewed_functional_recovery_v1`. Creation reads existing SCC evidence on CPU, retains the failed screen, checks exact identities/counters and finite comparison metrics, and records prediction/loss variation without fitting a tolerance. Submission pins the new receipt SHA256; the allocated job checks unchanged evidence and completed checkpoint payloads, independently admits current data, and requires identical production source/configuration/runtime. The legacy `train` qualification branch remains intact. Trainer and qualification source files, model, optimizer, sampler, loss, configuration and checkpoint schema are unchanged from recovery3.

Exact transfer, CPU receipt creation, SGE submission and monitoring commands are in the [production handoff](../../outputs/archive/handoffs/stage1-bc30k-production-review1-20261215/OPERATOR.md). Receipt creation on the actual SCC files and production execution are pending operator action, not claimed as locally verified. A new A10080 allocation is required; no new diagnostic training is requested.

Local validation: five focused CPU receipt-guard tests pass, including altered evidence, discrete mismatch, repeated updates, nonfinite comparison values, hash/runtime changes, refusal to overwrite a receipt and valid reviewed admission. They use synthetic receipts and mocked native checkpoint verification; actual checkpoint bytes are reverified on SCC by the existing verifier before training. Shell syntax and Git whitespace checks pass. Training regressions were not repeated because the trainer/model/configuration are byte-identical to recovery3. Only launch/review tooling, its focused tests, README and this report change; Git index and historical source manifests/checkpoints remain untouched.

## A100 recovery investigation and prospective controls — December 15

**Current evidence supersedes the earlier pre-submission status below.** User-supplied job9253112 receipts report completion at18:10:42, scheduler `failed=0`, application `exit_status=1`. Dataset B+C admission/native subset decoding passed. Both six-camera physical16 stress phases, including LR0.004, passed three updates. Reference0→3, independent0→1 and restored1→3 phases passed individually. The final numerical comparison failed, so no production qualification receipt was earned.

| Comparison | Exact/equivalent | Recorded difference |
|---|---|---|
| Initialization | Bit-exact | Zero |
| Immediate checkpoint restore | Bit-exact | Zero |
| Independent first update | Failed strict float criterion |109 mismatched paths; maximum absolute0.0007985830307 in encoder cross-view MLP weight |
| Continued updates after restore | Failed strict float criterion |499 mismatched paths; maximum absolute9.65625 in vehicle-logits BN running variance |

The latter tensor's reference maximum was609093.8125, but those tensor-wide maxima do not establish a same-element relative error. No such ratio is used here. Existing receipts preserve post-update state statistics and scalar prediction summaries; they do **not** contain paired complete forward outputs or gradients. Therefore the first differing operation on A100, per-component elementwise RMS/relative errors, and whether BN differences follow earlier activation changes remain unestablished. The independent first-update failure means checkpoint restoration is not required for divergence; it does not rule out every additional recovery-specific defect. The earlier local unsupported bilinear-backward evidence remains relevant but is not an A100 probe result.

### Prepared bounded measurement, not an executed A100 result

New study identity: `bc30k_a100_recovery_controls_v1`; deployment identity: `20261215_stage1_bc30k_recovery3`. The new opt-in `recovery-study` mode in the existing SCC launcher does not change or overwrite qualification2. It executes30 diagnostic optimizer updates total: three six-update independent controls, one six-update held-out reference, a same-process3→6 replay and a fresh-process3→6 continuation. The unchanged sampler naturally supplies camera counts1,2,3,4,5,6. Each final trajectory represents six committed updates/96 presentations; repeated diagnostic work is not added to a production training count.

The same production model, native loss aggregation, AdamW/clipping/OneCycle, batch16 and camera sampler are reused. An optional `train_update(observer=None)` callback snapshots four actual stages: forward logits/losses, complete preclip gradients, postclip gradients and postupdate model/optimizer/scheduler/RNG. No extra forward/backward is added by the observer. Existing first-step task-gradient probes retain their state/RNG restoration. Snapshots include probabilities, same-frame input hashes, task losses, BN buffers and all native persistent/nonpersistent state. Classification separates encoder, decoder, vehicle/lane heads, BN affine parameters, BN buffers and AdamW state. Synchronization/copying can affect GPU scheduling; all study trajectories use identical instrumentation, and CPU noninterference is not a proof of GPU timing noninterference.

Before those controls, one fresh process attempts a native strict deterministic forward/backward on a real batch16 one-camera input, with zero optimizer updates. It records Torch/CUDA/cuDNN, GPU/driver, TF32, cuBLAS and deterministic settings. Only an explicit unsupported deterministic-operation exception is classified as such; generic runtime/nonfinite failures propagate. The probe uses errors rather than warn-only, TF32 off, deterministic cuDNN on, benchmark off and `CUBLAS_WORKSPACE_CONFIG=:4096:8`. It is not a complete deterministic training trial or evidence that all operations/camera counts are supported when one batch passes. The ordinary study then retains job9253112's explicit backend: deterministic algorithms/cuDNN deterministic/benchmark off, TF32 on, cuBLAS workspace unset. Unsupported strict CUDA execution alone does not invalidate ordinary recovery.

### Prospective criterion

Three independent controls are measured before any held-out reference. For each update, stage and individual floating tensor, the symmetric same-index scaled difference is:

`abs(a_i-b_i) / (1e-6 + 1e-5 * max(abs(a_i), abs(b_i)))`.

Reports retain absolute maximum/RMS, scaled maximum/RMS, fraction over1, changed-element counts and both values at the actual maximum-error index. Foreground prediction disagreement at threshold0.4 is separate. There is no division of unrelated tensor maxima.

The envelope uses the maximum observed control value for each tensor's maximum/RMS scaled error, with a floor of1 from the declared strict error scale. Foreground-disagreement bounds use observed control maxima. No arbitrary multiplier or held-out-driven expansion is permitted. BN running variance cannot inflate parameter or prediction limits. These are prospective diagnostic bounds; the older strict `compare_phases()` and production qualification gate remain unchanged. The rounded group tolerances discussed in the historical local section below are **not used**.

Held-out uninterrupted execution must fit the frozen envelope against all three controls. Same-process and fresh-process continuations must also fit it. Model/optimizer/scheduler/RNG restoration remains bit-exact. Dataset/configuration/source/backend, batch/target hashes, sampler/counters, optimizer options/steps, nonfloating buffers and scheduler/RNG state remain exact. Missing/duplicate updates, missing six-camera execution, malformed stage inventories, hash tampering or nonfinite values reject rather than producing a vacuous pass.

If independent held-out variation exceeds the envelope, controls have not established a stable criterion: report NO-GO/inconclusive rather than blame restoration or enlarge thresholds using recovery results. A passing screen is **bounded empirical consistency**, not statistical equivalence or a guarantee over75000 updates. Its receipt deliberately says `production_qualified=false`; the production launcher cannot consume it as a replacement qualification. Component/output/loss drift and instrumentation effects must be reviewed before adopting any production criterion.

### Integrity reuse and source changes

The diagnostic verifies the pinned qualification2 source manifest and its admitted file hashes, permits only reviewed changes to `stage1_training.py` and `stage1_qualification.py` in the executable source map, and records a new source identity. Original admission, runtime and successful stress receipt hashes are bound into the new diagnostic identity. Hardware type/memory, Python and driver must match the previous capacity evidence. B/C and VAL manifests/configuration/initializer/backend remain exact; every consumed payload is hashed on access. No repeated full30000-payload scan is required for this diagnostic. This bounded reuse does not assert that every unused payload has remained unchanged since old admission. The old receipt/checkpoint identity is not rewritten or accepted under a new source fingerprint.

Changed implementation files: `av_rig_design/perception/stage1_training.py` (no-op-by-default observer), `av_rig_design/perception/stage1_qualification.py` (opt-in study/statistics/guards), `scripts/scc_stage1_bc30k.sh` (new bounded mode), and their two existing focused CPU test files. No architecture, label, loss weight, optimizer setting, camera sampler, BN policy, precision, physical batch or schedule changed. Checkpoint schema remains unchanged. New diagnostics are labeled and not eligible as completed production donors. The separate DISeR-aligned PPO integration remains untouched.

### Results, operator action and production decision

**33/33 focused CPU tests passed in12.781s** (training, qualification and donor suites). They verify observer noninterference, actual separate-process fixture controls/recovery, source/backend/capacity reuse guards, unsupported-operation classification, same-index error statistics, prospective envelopes, finite/discrete checks and rejection of truncated/tampered evidence. These are synthetic CPU checks, not executed A100 results. The final test receipt is [cpu-regression.log](../../outputs/archive/runs/diagnostics/a100-recovery-study-20261215/cpu-regression.log).

**A100 independent controls: pending. Same-process replay: pending. Fresh-process continuation: pending. Strict A100 probe: pending. Production: NO-GO pending those measurements and review.** Noninteractive SSH reached SCC but authentication was denied; no new job was submitted or ID invented.

[Exact transfer, archive verification, bounded qsub, monitoring and recovery instructions](../../outputs/archive/handoffs/stage1-bc30k-recovery3-20261215/OPERATOR.md) are preserved with the new source archive. The submission uses A10080, eight CPU slots, six-hour bound and the existing environment/data/initializer. It does not redo max-LR stress, run CARLA/PPO, or start production. Returning the actual qsub ID and assessment receipt enables the next evidence-based decision.

If qualified, production must use a separately reviewed source/runtime admission and unchanged40epochs/75000updates/1.2m presentations. Epoch/periodic checkpoints precede native validation, with separate vehicle and masked-lane IoU@0.4. Recovery verifies receipt/payload/source/backend/cursor, resumes the same full schedule into a fresh output, and preserves incomplete evidence. Do not use diagnostic checkpoint0/3/6 as a production donor or silently update PPO producer-source pins. No qualified production qsub is supplied while this gate is unresolved.

## Historical pre-submission reproducibility revision — December 15

This historical section records the state before job9253112 and is superseded by the current A100 section above. At that time the revision was prepared locally, production was NO-GO, and Dataset C was still transferring according to the user. No transfer was interrupted or duplicated. The user's read-only inventory confirms A100 80 GB candidate hosts, including scc-210/212/219/220/221/305; no allocation or hardware measurement has occurred for this experiment.

### Confirmed findings and bounded interpretation

An independent review found no demonstrated missing model, optimizer, scheduler, RNG, BatchNorm or sampler state in the existing restore. State snapshots clone tensors rather than retaining aliases; gradients are cleared before every update. Python/NumPy/Torch CPU/all CUDA RNG are restored. EfficientNet drop-connect uses Torch device RNG, and inherited reentrant activation checkpointing preserves that RNG. Its repeated backbone BN update remains inherited behavior on both trajectories. The old prefix diagnostic did not exercise the production sampler or a new Python process, which is now corrected in SCC qualification.

Strict deterministic execution was tested on the actual native model with cuDNN deterministic=true, benchmark=false, TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and `torch.use_deterministic_algorithms(True)`. Native backward failed before any optimizer update with:

```text
upsample_bilinear2d_backward_out_cuda does not have a deterministic implementation
```

The native CVT decoder uses bilinear upsampling with `align_corners=True`. A separate five-repeat CUDA backward probe held the input and incoming gradient fixed: all four repeats differed from the first, with maximum absolute gradient differences 9.54e-7–1.43e-6. This confirms actual operation-level nondeterminism in the installed Torch1.11/CUDA11.3 runtime. It does not prove that this is the only contributor to the full-model drift. Neither architecture nor dependencies were changed to bypass it.

Two fresh-process, real B-prefix, physical16×one-camera replay experiments then used the same tighter settings with deterministic **warn-only**, allowing the unsupported operation to run. Both restored the committed state and RNG bit-exactly; input hashes matched. Both failed the unchanged float criterion. Across reconstruction, same-object repeat, and reference comparisons:

| Observed maximum absolute difference | Value |
| --- | ---: |
| Parameter tensors | 0.000865728 |
| AdamW moments | 0.000598338 |
| BN/model buffers | 0.0625 |

Representative large BN running variances were approximately606,161, so an absolute buffer difference alone is not a useful error scale. Losses remained close; this does not make the parameter criterion pass. Numerical flags were changed only within these explicitly labeled diagnostic processes; production defaults remain unchanged.

The production criterion remains exact payload/source/data/cursor/counter/RNG identities, exact immediate state restoration, and float continuation `atol=1e-6, rtol=1e-5`. No threshold was relaxed. A **candidate for further measurement, not an approved production criterion**, is group-specific absolute bounds of 1e-3 for parameters, 1e-3 for optimizer moments, and 0.1 for floating model buffers, retaining rtol1e-5 and exact nonfloating/RNG state; per-task loss differences would additionally be bounded at1e-5 on identical inputs. These rounded bounds cover the two observed tighter-backend local repeats only. They do not establish six-camera A100 behavior or long-horizon equivalence, and are not implemented in any admission gate. Prefer measuring matched uninterrupted repeats on the actual allocated GPU before deciding whether such a criterion is scientifically acceptable. A blanket tolerance increase would be unjustified.

### Minimal implementation corrections

- `stage1_training.py`: all requested replay controls must pass before publishing success. Previously a failed same-object control could coexist with a passing primary replay. Numerical execution identity now records deterministic/warn-only settings, cuDNN/TF32/cuBLAS configuration and library versions; production admission/checkpoints bind it and restore rejects a mismatch. Checkpoint schema and training mathematics are unchanged. Earlier source fingerprints remain strict.
- `stage1_qualification.py`: new bounded qualification entry point, reusing the production model, update, data loader, sampler and checkpoint code. It separates capacity/stress measurement from recovery and does not create a second training implementation.
- `scc_stage1_bc30k.sh`: A10080 preference; full destination admission; actual B+C stress; independent reference/prefix/resume Python processes; exact common-boundary restoration; receipt-bound production admission.
- Focused tests cover the previously missing control gate, backend identity rejection, three actual CPU processes, exact sampler continuation, independent-prefix drift attribution, input/state tampering and failure markers.

The recovery reference saves checkpoint1 and continues to3. A fresh process loads that exact reference checkpoint1 and continues to3, ensuring the compared suffixes start from identical saved parameters, optimizer and RNG. A separate independently initialized first-update control checks initial state exactly and its trained state using the original numerical criterion. It is not confused with serialization integrity.

### Prepared SCC measurements and status

The capacity and maximum-LR probes each run three real B+C updates, with eight records from each collection per batch, physical16 and six views. The maximum-LR probe forces0.004 only within its separately labeled diagnostic. Each records task losses and independent shared/head gradients, clipping, actual-forward vehicle probability/foreground statistics, model/optimizer finiteness, optimizer/scheduler counters, synchronized step time, peak allocated/reserved VRAM and host RSS/available RAM. Timings include diagnostic task-gradient probes and must not be presented as ordinary full-training throughput.

Recovery uses the actual production sampler, selected cameras, loader and consumed cursor rather than sequential prefix indices. Its bounded first3 steps use production counts1/2/3; worst-case six-camera memory is independently tested by the stress phases. Native B+C GPU execution, native1189 validation admission, fresh-process GPU recovery and maximum-LR stability remain **pending SCC execution**. Successful CPU fixtures are not substituted for those measurements.

The revised procedure and exact qsub/monitor/recovery commands are in the [SCC section of the technical report](diser_vs_mucar_v3_stage1.md#scc-dependency-and-qualification-procedure). Fresh deployment: `experiments/20261215_stage1_bc30k_qualification2/{source,assets}`; fresh output root: `outputs/stage1_bc30k_qualification2`. Qualification runs first. Full75k training is allowed only after a valid qualification receipt and matching source/data/runtime. No automatic retry or transfer is performed. Noninteractive SCC authentication is unavailable here; there is no submitted job ID.

Final focused CPU run: **46 tests passed in5.806seconds** (14 training,5 qualification,7 donor,20 data), including three independent Python interpreters. Shell/embedded-Python syntax and Git whitespace checks passed. The earlier74-test result remains historical; the unrelated full repository suite was not rerun. Evidence: `outputs/archive/runs/diagnostics/stage1-bc-replay-20261215/`, including strict failure, five-repeat operation probe, two full-model replay repeats, observed envelope and final CPU log.

## Source and changes

Base: branch `mucar_v3`, HEAD `22ff45a7bb78110dc8372a65e6b52b55c369e0cd`. The checkout already contained 11 modified tracked files and two untracked files from earlier work. They were preserved. This task added the following nine files and updated two existing README files:

| File | Responsibility |
| --- | --- |
| `av_rig_design/cross_view_transformers/cross_view_transformer/data/stage1_bc.py` | Strict multi-root B+C admission, immutable VAL reference view, aligned subsets, consumed-batch sampler |
| `av_rig_design/perception/stage1_training.py` | Opt-in single-device training, native model/loss/optimizer reuse, evaluation, exact-cursor checkpointing and bounded hardware probes |
| `av_rig_design/perception/stage1_donor.py` | New completed B+C donor identity and strict CVT/lane loading; older donor contracts untouched |
| `av_rig_design/configs/vehicle_lane_stage1_bc.yaml` | Locked 30k/40-epoch/physical16/75k protocol |
| `scripts/scc_stage1_bc30k.sh` | SGE qualification, source/data/runtime gates, manual full run and recovery |
| `tests/perception/test_stage1_bc_data.py` | Data, slicing, offset, batching, snapshot and sampler regression tests |
| `tests/perception/test_stage1_bc_training.py` | CPU training/recovery, frozen evaluation and failure semantics |
| `tests/perception/test_stage1_bc_donor.py` | Completed-donor contract rejection/admission tests using explicitly synthetic fixtures |
| `docs/research/diser_vs_mucar_v3_stage1.md` | Research comparison, decision history and SCC commands |

This implementation report is an additional new documentation file. `README.md` and `av_rig_design/perception/README.md` now identify the new protocol and correct stale claims that the failed four-epoch run had not launched. Historical source/configurations and PPO files were not rewritten. `PROJECT_STATE.md` receives a concise task record; it remains local under the repository's existing ignore policy.

A separate runner is necessary because the historical Lightning path explicitly does not guarantee exact mid-epoch multiworker replay. It reuses the existing `ModelModule`, `build_vehicle_lane_cvt`, `initialize_nuscenes_vehicle`, `BinarySegmentationLoss`, `MaskedLaneLoss`, native AdamW parameter selector and native OneCycle construction. It does not duplicate CVT architecture or change the old trainer.

## Locked configuration

| Parameter | Value |
| --- | --- |
| Protocol | `vehicle_lane_stage1_bc30k_v1` |
| Seed / records | 2022 / 30,000 unique indexed B+C TRAIN records |
| Epochs / physical batch / accumulation | 40 / 16 / 1 |
| Updates / presentations | 1,875 per epoch; 75,000 total; 1,200,000 presentations |
| Cameras | 1–6 real views; one count per batch; independent per-record deterministic subsets |
| Count balance | 12,500 batches / 200,000 presentations for each count across the full schedule |
| Optimizer | AdamW, maximum LR 0.004, weight decay 1e-7, native single parameter group |
| OneCycle | 75,000 steps, div factor10, final div factor10, warmup0.3, no momentum cycling |
| Loss | Full-grid vehicle focal and known-cell lane focal, alpha−1/gamma2, coefficients1/1 |
| Clipping / precision / BN | Norm5 / FP32 tensors / normal trainable BatchNorm |
| Initialization | Original nuScenes SHA `0da175d1503679aad7621761e6ebc9207569fe4822d8116fc45bb690f0d06d16` |
| Validation | Initialization and each epoch; fixed subsets at all six counts; threshold0.4 |
| Recovery cadence | Every1,000 updates, each completed epoch, and explicit bounded-stop boundary |

The requested LR, physical batch, loss coefficients and BN regime were not changed after the local failures. The maximum-LR probe is separately identified and does not replace the production schedule. No signal objective or signal head is added to Stage1.

## Data verification

Source-side verification is supplied by the user's actual offset-aware commands: B25,000/25,000 and C5,000/5,000 hashes passed, B VAL1,189 passed. B/C IDs, seeds and recorded payload hashes do not overlap. Their exact manifests are pinned in the reader. C retains global index25,000 while its local trial index starts at0.

The local workstation does not have the full B+C datasets. Its existing verified B10k prefix supports bounded diagnostics. **SCC transfer completion and all destination payload hashes have not been independently verified in this task.** The earlier directory size316GiB without a manifest is not admission evidence. The active transfer was left untouched.

Data tests establish every scene exactly once per epoch, all40 epochs, no dropped partial partitions, exactly1,875 batches/epoch, balanced global camera counts, no RNG consumption by subset selection, same RGB/K/E indices, unchanged targets/validity, strict C offset, path/hash rejection and prefetch-safe cursor recovery. A real CPU check loaded16 B-prefix scenes at all six camera counts:96 subsets, correctly collated physical batches16, unchanged targets and finite native calibration. This is not full30k admission.

Before SCC qualification, `--admit-only` must hash every B/C/VAL payload and additionally decode16 B plus16 C boundary examples at every count:32 real records,192 subsets,12 physical batches. Its `native_decode` receipt is mandatory in the launcher. Actual C decoding on SCC remains pending.

For partial VAL, `create_validation_snapshot` writes only a new manifest reference view and receipt. It preserves the parent `collecting`/1500 status and checks the pinned1189 manifest and underlying payload hashes. The view fails if the parent changes; it is not a separate payload backup. A newly completed1500 cohort requires an explicit independently verified manifest hash. Historical VAL100, November15 VAL1500 and TEST are not merged into this cohort. TEST was not opened.

## Tests and measured hardware results

**Final relevant CPU regression run: 74 tests passed in4.044seconds.** The command combined new data/training/donor tests with the existing multi-task model, lane loading and native training recovery tests. Individual new suites contain20 data tests,11 training tests and7 donor tests. No historical test guard was weakened. The entire unrelated repository suite was not rerun.

The real CPU evaluation check used four explicitly identified historical VAL100 records at all six counts (24 forward passes). It exercised native task metrics and RGB/vehicle/lane/validity visualization, and verified that model parameters and buffers were unchanged. This verifies the inference/evaluation path; it does not qualify the full native1189 cohort or establish useful generalization.

| Bounded GPU measurement | Observed result | Interpretation |
| --- | --- | --- |
| Physical16 × six views | CUDA OOM in CVT attention, request5.01GiB with4.89GiB free | Local A2000 is not qualified for the full recipe |
| Physical16 × one view, three normal-horizon updates | Passed; peak4,607,661,568bytes (4.29GiB) | Actual losses, backward, clipping and optimizer exercised; smaller-camera diagnostic only |
| Physical16 × one view, three LR0.004 probe updates | Passed; same peak; final vehicle/lane losses0.010387/0.516990 | No observed numerical failure in this bounded condition; not fullsix qualification |
| Native one-view GPU recovery | Exact immediate restoration; subsequent trajectory failed tolerance | Serialization verified; numerical trajectory qualification unresolved |
| Same-object replay control | Exact immediate restoration; subsequent trajectory also failed | Reconstruction is not necessary for the drift; exact kernel cause unestablished |

The actual GPU was an idle RTX A2000 12GB with12,282MiB reported memory, driver595.99.02,0% initial utilization and30°C. PyTorch was1.11.0+cu113. cuDNN benchmark was false, deterministic mode false, and TF32 allowed for cuDNN and matmul. These execution settings were recorded, not changed to make a test pass.

Normal one-view losses across three batches: vehicle0.011099/0.012286/0.009975; lane1.3984/1.3109/1.1170. Pre-clipping joint norms21.456/21.009/17.973 became5.0. Initial shared-encoder gradient norms were0.033504 for vehicle and2.63554 for lane (~78.7×). Each task reached its own head; cross-task head gradients were zero in isolated probes. Task probes restore model buffers and RNG before the actual update. This scale difference is an observation on the new lane initialization, not proof of instability or permission to change weights.

The full six-view test failed before optimizer updates. No inference-only result is presented as training feasibility. Gradient accumulation, smaller training batches, frozen BN, reduced LR, AMP or attention changes were not substituted.

## Recovery and failure guarantees

Checkpoints use a new explicit `stage1_bc` schema while retaining native `state_dict`/`hyper_parameters` names for model transfer. They are not historical Lightning-resume files. Bundles contain `training.pt`, a SHA256 receipt and a temporary checkpoint marker removed only after verification. The full state includes model parameters, persistent/nonpersistent buffers, AdamW state, OneCycle state, epoch/next-batch/update/presentation counters, sampler reconstruction state, Python/NumPy/Torch CPU/CUDA RNG, source/data/config/initializer identities and validation provenance. FP32 uses no AMP scaler.

A checkpoint is written after a committed optimizer update and before epoch validation. Evaluation restores RNG and modes and checks parameters/buffers unchanged. Failure preserves the checkpoint and run-level `INCOMPLETE`; successful production completion requires final validation, not just a checkpoint. Explicit recovery uses a new output and the same full75k horizon. Work beyond the last saved cursor may be replayed after interruption; the saved cursor itself does not skip or repeat committed records.

The CPU deterministic fixture restored model/BN/dropout, optimizer, scheduler and RNG bit-for-bit and matched its uninterrupted trajectory. Separate sampler tests prove the exact scene schedule and prefetch-safe cursor. These complementary fixtures are not an already executed interrupted full B+C epoch.

On real native GPU data, restore-before-update comparisons were bit-exact with maximum difference0; input hashes and RNG matched. At `atol=1e-6, rtol=1e-5`, the final controlled comparison observed:

| Comparison | Maximum parameter difference | Maximum optimizer-moment difference | Maximum buffer difference |
| --- | ---: | ---: | ---: |
| Reconstructed continuation vs uninterrupted |0.00100535 |0.00455761 |7.625 |
| Same-object repeat vs previous restored trajectory |0.00123297 |0.00609705 |42.625 |
| Same-object repeat vs uninterrupted |0.00119569 |0.00539138 |48.125 |

The largest buffer differences involved running variances around606,000. The same-object control supports numerical execution nondeterminism rather than missing checkpoint state. It does not identify the specific operation or establish an acceptable production tolerance. All failed receipts and markers remain. **The strict trajectory gate was not relaxed.** The next numerical qualification should examine deterministic backend execution or a separately justified tolerance under matched controls; it must not silently alter the declared recipe.

## Donor handoff and preserved PPO

The new donor protocol is `vehicle_lane_stage1_bc30k_v1`. Admission requires completed40 epochs/75,000 updates/1.2m presentations, both TRAIN manifests, native validation identity, original initializer hash, independently supplied reviewed training-source hashes, exact checkpoint digest, native architecture/loss configuration, full optimizer/scheduler accounting and a SHA-bound final validation receipt. A partial or incomplete run is rejected. `load_bc_donor` strictly restores CVT and lane tensors; the independent policy encoder uses the documented `backbone.cvt.encoder.` namespace.

No completed B+C donor exists. The existing isolated two-task PPO handoff and older A/V2 donor guards were preserved; its current CLI is not claimed to have executed or admitted a future B+C donor. The new reader/loader contract is prepared for that explicit future handoff. No PPO action, objective, update timing, FIFO, hyperparameter or5,004-decision budget changed. No PPO launch occurred.

## SCC commands and remaining gates

The [research report](diser_vs_mucar_v3_stage1.md#scc-dependency-and-qualification-procedure) contains complete SCC-visible paths, validation-view preparation, qsub qualification, conditional production submission, monitoring and recovery commands. The launcher independently checks its source manifest, initializer/cache hashes, full dataset admission, runtime and the numerical recovery result. A prepared command is not a submitted job.

No live SCC GPU inventory, user quota or destination completeness was established because authenticated access was unavailable; a read-only command was requested from the user. Candidate48GB L40S and80GB A100 allocations must be measured, not assumed sufficient. There is no submitted job ID.

After the transfer completes: verify destination hashes; provision the small source deployment and original initializer; freeze/admit native VAL; run the bounded SCC qualification; inspect all receipts and accounting; submit full40-epoch training only if all gates pass. The current numerical-recovery failure may also reproduce on SCC, so do not treat the qualification job as guaranteed to pass.

## Final readiness matrix

| Requirement | Status | Evidence | Remaining action |
| --- | --- | --- | --- |
| DISeR methodology reviewed | Passed | Original paper/supplement +17 verified upstream source files | Preserve distinctions from released defaults |
| Original V3 requirements reconstructed | Passed | Decision register and available historical evidence | No claim to unavailable conversations |
| 30k dataset admitted | Source verified; destination pending | User B/C hash verification; strict reader | Finish transfer and full SCC admission |
| Camera sampler implemented | Passed CPU |40epoch exact accounting + real B subset checks | Actual fullB+C admission on SCC |
| Model initialization verified | Passed bounded | Strict nuScenes SHA and native GPU/CPU construction | Retain initializer for recovery |
| Multi-task losses verified | Passed bounded | Actual GPU gradients and74 CPU regressions | Six-view GPU optimization qualification |
| Batch16 verified | One-view only; six-view local failure | A2000 OOM and successful one-view measurements | Qualify larger allocated SCC GPU |
|40-epoch scheduler verified | Passed implementation/CPU |75,000 horizon;1875×40; strict config tests | Execute only after qualification |
| Validation verified | Code/limited real-input check passed |24 historicalVAL100 forward passes, frozen state | Admit/evaluate native1189 or newly verified1500 |
| Checkpoint recovery verified | CPU + immediate nativeGPU restore passed; GPU trajectory gate failed | Full-state exact restore and replay controls | Resolve or qualify numerical execution without silent tolerance changes |
| SCC dataset verified | Pending | No completion receipt supplied yet | Run destination verifier after rsync exits0 |
| Full training launched | No | No qsub executed | All gates must pass first |
| PPO donor compatibility prepared | Contract/loader prepared; actual donor pending | New strict protocol; existingPPO unchanged | CompleteStage1 and qualify explicit PPO admission |

## Evidence directory

`outputs/archive/runs/diagnostics/stage1-bc-implementation-20261215-145005/` preserves the pre-task Git state, final CPU log, data receipts, original GPU OOM, ordinary/max-LR probes, failed recovery and diagnostic/control variants, real CPU evaluation figures, upstream audit evidence, final source identity and preservation check. Use per-run source hashes when interpreting measurements: diagnostic instrumentation evolved during this task. Historical outputs and source manifests were not edited.
