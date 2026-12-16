# DISeR versus MuCaR V3 Stage 1

This report defines the **DISeR-aligned multi-task extension** approved on December 15, 2026. It does not claim a bit-exact reproduction of the published DISeR experiment or a successful new training result. The new protocol is 30,000 B+C TRAIN records, 40 epochs, physical batch 16, AdamW maximum learning rate 0.004, and 75,000 optimizer updates. Vehicle and lane losses both have coefficient 1. Traffic-signal fitting is deferred to Stage 2; its absence here does not complete the broader three-task proposal.

The current source revision, working-tree changes, tests, hardware measurements and launch status belong in the implementation receipt. A source commit alone is insufficient while the working tree contains reviewed changes. Historical collection receipts, source manifests and checkpoints remain immutable.

## Evidence conventions and scope

- **PAPER:** explicitly stated in the ICCV 2023 main paper.
- **SUPPLEMENT:** explicitly stated in the published supplementary material.
- **CODE:** observed in the pinned released implementation or named MuCaR source/configuration.
- **INFERRED:** derived arithmetic or an interpretation of the stated evidence.
- **UNVERIFIED:** not established by the available publication, source or execution evidence.

Implementation, completed measurements, planned experiments and assumptions are distinguished throughout. Sources reviewed include the proposal, `document.md`, component documentation, resolved V2 settings, archived December 15 diagnostics, dataset specifications and the user's available instructions and terminal transcripts. Not all private ChatGPT conversations are accessible; no claim is made to have reviewed them.

The upstream comparison is pinned to [`tzofi/diser` commit a49fe9c0f42eb613f27eec0b91fe86dbf1b05655](https://github.com/tzofi/diser/tree/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655). Primary publication sources are the [main paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Klinghoffer_DISeR_Designing_Imaging_Systems_with_Reinforcement_Learning_ICCV_2023_paper.pdf) and [supplement](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Klinghoffer_DISeR_Designing_Imaging_ICCV_2023_supplemental.pdf), particularly §2.3. The original proposal is preserved in [project_proposal.pdf](../papers/project_proposal.pdf).

## Independent upstream source findings

The original main paper and supplement were reread, including rendered supplement §2.3. Seventeen critical release files were freshly compared against preserved public blob hashes for the pinned upstream revision. Local import commit `e04c8a0` is an export provenance detail, not the authors' commit identifier. No authors' completed training receipt was available.

| Finding | Category | Exact supporting source and consequence |
| --- | --- | --- |
| 25,000 randomized-rig CARLA pretraining examples and 40 pretraining epochs | PAPER / SUPPLEMENT | Main §4.2.1; supplement §2.3. “Sample” does not independently establish a unique vehicle layout. |
| Published pretraining camera-count distribution, NPC count, town split, and full-CVT initialization checkpoint | UNVERIFIED | Neither six-view released defaults nor our nuScenes donor establish these published execution details. |
| Six named views returned by the supervised data interface | CODE | `cross_view_transformers/cross_view_transformer/data/data_module.py:18–35`, `data/tools.py:16–22`. This is not evidence for uniform 1–6 sampling in the paper. |
| Released scraper samples a catalog of nuScenes calibrations; yaw/FoV perturbation defaults are zero | CODE | `src/sim_nuscenes.py:431–456,480–522`, `src/calib.py:31–72`. B/C's six independent uniform roof mounts are a documented reconstruction of the paper's intent, not the released catalog distribution. |
| Generated 1 m road waypoints; projected candidate, z+0.05; unbounded broad exception retry | CODE | `src/tools.py:188–225`, `src/sim_nuscenes.py:184–194`. V3's bounded collision-only retry and explicit records are correctness changes. |
| Offline default two requested NPCs; online configuration 15 | CODE | `src/sim_nuscenes.py:431–437,292`, `configs/expt.yaml`. Nearby waypoints are scanned by distance with stochastic acceptance and blueprint/color draws (`src/tools.py:142–182`). |
| Autopilot and synchronous 0.05 s ticks; default offline retention differs from B/C | CODE / INFERRED | `src/sim_nuscenes.py:194–195,219–278,319–323,378–395,431–456`: defaults imply steps 50…140 if that scraper path is repaired/executed; B/C records only step 50 after 150 ticks. |
| Default validation root equals training root | CODE | `data/data_module.py:36–43`; a commented Town05 path does not prove independent published validation. Our explicit Town05 cohort is a deliberate improvement, not evidence about authors' actual data leakage. |
| Visibility filtering disabled in offline focal loss; online fitting passes all-NPC target despite a visibility comment | CODE | `losses.py:27–59`, `env.py:271–274,465–491`, `src/sim_nuscenes.py:236–256`. Invisible vehicles therefore contribute in the active released code. Published offline visibility handling is unverified. |
| PM input224×400; ImageNet normalization; 200×200 BEV over 100×100 m | SUPPLEMENT / CODE | Supplement p.5; `models.py:38–68`, `model/encoder.py:38–46`. Disk scraper's225-pixel height is a code discrepancy. Current EC518 axis alignment is measured and should not be rotated to copy a release raster sign difference. |
| EfficientNet-B4 reductions2/4, CVT dimension128, four32-dimensional heads, decoder128/128/64 | CODE | `config/model/cvt.yaml`, `models.py:31–62`. Full nuScenes CVT initialization for offline CARLA fitting is a MuCaR choice; release backbone uses ImageNet `from_pretrained`. |
| Supplement names Adam; supervised implementation constructs AdamW | SUPPLEMENT / CODE | Supplement §2; `model/model_module.py:86–95`. Report both. |
| Batch16, LR.004, wd1e−7, OneCycle div10/finaldiv10/pct.3, norm clip5, FP32 | CODE | `config/config.yaml:20–55`, `model/model_module.py:86–95`. These are released defaults, not certified published-run hyperparameters. |
| 30,001 default updates does not reconcile automatically with 25k × 40 epochs | CODE / SUPPLEMENT / INFERRED | `config/config.yaml:42`. One-GPU retained-partial batches would imply62,520 updates; drop-last would imply62,480. Neither number is a verified published execution count. |
| Publication PPO recipe18 steps/environment, batch6,10 epochs, two processes, policy LR.0003, PM online LR.0004 | SUPPLEMENT | §2.3. The online PM rate is distinct from supervised pretraining LR.004. |
| Released default PPO mode actually uses2 steps and batch2 | CODE | `env.py:723–738,790–796`; alternate mode uses18/6. `NUM_STEPS=100000` is a released default, while supplement plots have different displayed horizons. No single executed budget is established. |
| Fresh arrangements at each nonempty camera decision, even a skipped placement with an existing rig | CODE | `env.py:309–317`, `src/sim_nuscenes.py:355–413,174–284`. The scene is not held until episode reset; successive rigs lack a matched-scene guarantee. |
| Supplement says six recent episodes; released FIFO stores six observations | SUPPLEMENT / CODE | Supplement §2.3; `env.py:465–498`. Two optimizer iterations build concatenated predictions but loss uses the final loop prediction/target only. Earlier forwards can still update BN. MuCaR retains the corrected full-FIFO loss. |
| Online reward uses no-grad without necessarily setting eval mode | CODE | `env.py:465–466,510–511`. Frozen validation must protect parameters and buffers rather than reproduce BN mutation. |
| Camera penalty depends on experiment | SUPPLEMENT / CODE | Supplement §1.2 and `env.py:271–282,540–554`: experiment B has no penalty; C includes camera cost0.025 plus yaw-overlap penalty up to0.3. |
| Final evaluation uses separately collected25k TRAIN/5k TEST per selected/reference rig | PAPER | §4.2.1:100 candidate episodes, top20 with20 more episodes each, selectbest and train separate PMs. These are not the randomized pretraining25k. |
| Release recovery lacks paired atomic checkpoint/FIFO/RNG/scene receipts | CODE | `env.py:674–689,742–758`, `rl_utils.py:44–95`; it loads/changes a donor scheduler and retries after exceptions. V3's strict paired recovery is an intentional engineering improvement. |

All release paths in this table are relative to `av_rig_design/` at the pinned [upstream source](https://github.com/tzofi/diser/tree/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design). The active collection/geometry corrections are documented in the [collection guide](../diser_six_collection.md) and [implementation document](../../document.md). Copying known buffer, synchronization, raster or recovery defects is not an acceptable reproduction strategy.

## Decision register

| Original design / subsequent change | Current approved requirement | Supporting evidence | Status and ambiguity |
| --- | --- | --- | --- |
| Proposal: vehicle, governing-signal state and lane perception, with task-dependent camera optimization | Stage 1 vehicle+lane; Stage 2 signal adaptation; immediate PPO comparison vehicle-only versus vehicle+lane | Proposal pp.1–2; latest explicit December 15 requirements | Intentional milestone scope; not completion of the broader three-task study |
| November fixed-six documentation: vehicle-only Stage 1 then lane/signal Stage 2 | Joint vehicle+lane Stage 1 takes precedence | [Historical training guide](../diser_six_training.md); latest requirements | Preserve historical configuration, introduce a separately named protocol |
| November DISeR-style collection: six independent random mounts, broad road locations, NPC-only labels and passive auxiliary annotations | Reuse B+C without rewriting payloads | [Collection guide](../diser_six_collection.md), B/C YAML profiles | Acquisition verified historically; no additional scenes created by subset sampling |
| November 15 dataset A was deliberately chosen for the December 15 run | B+C now replaces A for this new experiment | Archived A preflight/failed-run diagnostics; current user decision | Not a mistaken path repair; do not reopen selection without concrete incompatibility |
| A run: 4 epochs, batch 1, maximum LR0.00025, 100,000 updates | 40 epochs, physical batch 16, maximum LR0.004, 75,000 updates | New locked protocol | Many factors change together; cannot causally attribute any gain to one factor |
| C described informally as additional traffic-light data | C is 5,000 ordinary TRAIN scenes with natural signals | C collection specification, IDs and verification | No 5,000 eligible-signal claim; future Stage 2 must count usable labels |
| Original release has a default 30,001-step limit | Do not use that default for 30k × 40 epochs | Released trainer config versus supplement40 epochs | Published executed update count is not proven by the default |
| Original V3 vehicle donor and later completed-A donor guards | Add a new B+C donor identity, retain existing guards | Existing loader/admission contracts | Tensor compatibility alone does not admit a donor |
| Proposal uses development rewards and equal final adaptation | Current V3 online reward uses fresh TRAIN before PM updates; DEV monitoring is separate | [Technical implementation document](../../document.md), isolated two-task PPO profile | Explicit methodology departure; no TEST-performance claim |

## Dataset identity and acquisition

Source-side B and C payload verification was completed on `bu-desktop2`. B had 25,000/25,000 TRAIN and 1,189/1,500 VAL records; C had 5,000/5,000 TRAIN and zero VAL records. The offset-aware C verifier passed. The older workstation verifier's sample-identity exception was a reader-version mismatch, not evidence of corrupt data.

| Dataset / cohort | Identity and count | Role |
| --- | --- | --- |
| B TRAIN `20261121_multitask_pretrain_25k_v2` | 25,000; IDs `train-0000000`–`train-0024999`; seeds42–25041; manifest `2b9ae1821ce1a72aa04ec03b3512eb9ddc2f2c0386845947d862a2e9e1fe431e` | New Stage 1 TRAIN |
| C TRAIN `20261205_multitask_pretrain_5k_v2` | 5,000; IDs `train-0025000`–`train-0029999`; seeds25042–30041; manifest `1302233fcdf40b330ded6011acd85aabbcc44894b1c0df83fe5956970832f2f0` | New Stage 1 TRAIN, local trial indices0–4999 plus sample offset25000 |
| B native Town05 VAL | Last verified1,189; source manifest `d4858cf65c287c81fa04a6a05c6e310eb36135ce8370c418b2b05d9130b4f42f`; parent status remains collecting/target1500 | Use complete1500 only if newly verified, otherwise immutable identified1189 cohort |
| Historical V2 VAL100 | Manifest `a3089c10fdc73413c2fc81869a058c579be8ad7c5b6f3972d73b434aa74340fc` | Reused development cohort; duplicated local directories are not extra samples |
| November15 VAL1500 | Separate reviewed-approach acquisition and lane-validity contract | Historical/out-of-distribution diagnostic; not pooled into native B validation |
| TEST | Not opened for this preparation or donor selection | Reserved |

B/C have no recorded overlap in sample IDs, scene seeds or payload SHA-256 values. This establishes distinct saved records, not unique physical intersections. B's configuration SHA is `9316fff8db0d904ba65e4f28960156eafa0a1199dcb4c561f9929ba1685598c4`; C's is `3f1d4bb137fcab96127c0290750b59c7aa90751dc3832048c679e24f4ecd6b3a`. Their differences include count, scene/sample offsets and collection identity. Each original six-view record is admitted before subset selection.

The user's active transfer is not a completeness receipt. SCC's previously inspected `multitask_25k_v2/train` occupied316GiB but had no manifest; similarity in directory size does not prove a complete B copy. Destination manifest and every payload must be verified after transfer. B's source total was354,068,854,106bytes (about330GiB), C67,995,591,412bytes (about64GiB). Filesystem-wide2.2TiB free does not establish project/user quota. No second bulk copy or collection is required by this implementation.

| Setting | DISeR PAPER | DISeR SUPPLEMENT | DISeR CODE | Historical MuCaR V2 | Failed A Stage1 | New B+C V3 |
| --- | --- | --- | --- | --- | --- | --- |
| Main task | Vehicle BEV | Vehicle BEV | Vehicle BEV | Vehicle+lane | Vehicle+lane | Vehicle+lane; intentional extension |
| Unique pretraining scenes | Randomized camera pretraining | 25,000 | Runtime corpus not established by defaults | 10,000 | 25,000 | 30,000; intentional +20% over published size |
| Epochs / presentations | See supplement | 40 epochs | Default step cap not executed-run proof | 40; 400,000 presentations | 4; 100,000 | 40; 1,200,000 |
| Camera count | Randomized rigs; precise distribution requires qualification | Up to 6 in design | Released disk collector and PPO differ | Six retained views | Recorded 1–6, strongly imbalanced | Deterministic 1–6 subsets of six existing views, one count per batch |
| Camera geometry | Search position/orientation/FoV | Paper bounds | Mount/search bounds; disk catalog is not uniform independent sampling | Six independently uniform recorded mounts | Recorded variable rigs | Preserve B/C recorded mounts; do not recollect each subset |
| Ego sampling | CARLA road scenes | Exact published pose distribution unverified | Generated road-waypoint draws | Broad road waypoints | Eight reviewed TRAIN approaches | Broad B+C positions |
| NPCs and movement | Publication counts require source qualification | Publication counts require source qualification | Released calls/settings differ across offline/online paths | Two requested; Autopilot | Fifteen requested | Two requested; same original B+C captures |
| TRAIN / VAL towns | Simulated AV scenes | Published pretraining town split unverified | Town03 default; same TRAIN root used for VAL by default | Town03_Opt / Town05_Opt | Reviewed Town03 / Town05 approaches | Native B+C Town03_Opt / B Town05_Opt |
| Acquisition cadence | Not an exact saved execution trace | — | Scraper settings and retention code |150 × 0.05 s ticks, one record at loop step 50 / snapshot tick 51 | Separate reviewed acquisition | Same recorded B/C cadence; not re-simulated |
| Weather | Exact published law unverified | — | Categorical presets or optional uniform draw | Recorded collection weather | Recorded reviewed-scene weather | Preserve B/C weather; no recollection or resampling |
| Vehicle labels | Vehicle BEV | — | Box rasterization; visibility handling below | NPC-only; excludes ego | NPC + static | Native NPC-only, excludes ego |
| Lane labels | Not a DISeR task | Not a DISeR task | No original lane objective | RoadLine positives, buffered nonroad negatives, unknown road cells | Reviewed lane-validity support | Native B+C lane target/valid mask unchanged |
| Box construction | Vehicle footprints | — | Bottom four world box corners; ego excluded in active NPC target | Native NPC boxes in synchronized ego frame | NPC plus static footprints | Preserve native NPC boxes/raster; do not relabel from camera visibility |
| Frame/calibration contract | Calibrated CVT | — | Release scraper and online conventions require separate audit | Measured RGB/K/E, exact frame IDs | Same-frame reviewed records | Strict native validation before aligned RGB/K/E slicing |
| RGB / BEV | CVT images and BEV | — | Config/source define dimensions |400 × 224 RGB; 200 × 200 BEV over 100 × 100 m | Same dimensions | Same; 0.5 m/cell |

B/C camera bounds are x ±2.090605 m, y ±0.997059 m, z 1.385296–1.885296 m, pitch ±20°, yaw ±180°, horizontal FoV 50–120°, roll 0°. These describe six independently randomized mounts in the recorded data. Taking subsets is an intentional V3 training adaptation, not an additional independent draw of CARLA traffic or mount geometry. Every complete training schedule contains 75,000 batches, divisible by 6, so each count receives 12,500 batches and 200,000 scene presentations. An individual epoch has 1,875 batches and cannot be exactly balanced among six counts; deterministic rotation balances the complete 40-epoch schedule.

## Architecture, losses and optimization

The architecture remains the existing EfficientNet-B4/CVT vehicle model plus the existing lane projection. RGB and paired intrinsics/extrinsics are the only perception inputs. Ground-truth boxes, semantic/depth images, signal annotations and scene IDs are supervision/provenance, not inference features. Full six-view record validation precedes identical-index slicing of RGB/K/E. There are no padded cameras. Native RGB is float32 in [0,1], then the CVT applies its original ImageNet normalization. Intrinsics are 3×3 and extrinsics are 4×4. The six-view checker reconstructs optical-camera-from-right-handed-ego extrinsics as `OPTICAL_FROM_CARLA @ inverse(camera_pose_in_CARLA_ego) @ RH_TO_CARLA` from measured poses, and checks the intrinsics against FoV and 400×224 image geometry. This conversion is inherited from the verified local data contract, not changed by subset sampling. A physical batch contains 16 distinct scenes with one common count, while different scenes may choose different subsets.

| Setting | DISeR PAPER | DISeR SUPPLEMENT | DISeR CODE | Historical V2 | Failed A Stage1 | New B+C V3 |
| --- | --- | --- | --- | --- | --- | --- |
| Architecture | CVT vehicle perception | CVT details | EfficientNet/CVT encoder+decoder | Existing B4/CVT + lane | Same two-task model | Preserve model; no new signal objective |
| Initialization | CVT pretraining context | CARLA-pretrained PM for PPO; offline full-CVT initializer unverified | Released checkpoint/config code | nuScenes CVT, new lane head | Same nuScenes initialization | Exact original nuScenes checkpoint, new seeded lane head |
| Vehicle objective | BEV segmentation | — | Sigmoid focal, alpha −1, gamma 2, full grid mean | Same | Same | Same, coefficient 1 |
| Visibility masking | Must distinguish paper intention/code | — | `BinarySegmentationLoss` has disabled visibility filtering | No view-conditioned masking | Full BEV targets | Full native NPC target; invisible cells still supervise |
| Lane objective | None | None | None | Masked focal mean per supervised scene | Same | Same, coefficient 1 |
| Optimizer | Not safely inferred from paper alone | Adam (broad statement) | AdamW | AdamW | AdamW | AdamW |
| Physical batch / accumulation | — | — | 16 default | 16 / 1 | 1 / 1 | 16 / 1 mandatory |
| Maximum LR | — | — |0.004 CVT default |0.004 |0.00025 |0.004; not PM-online LR |
| Weight decay | — | — |1e−7 CVT default |1e−7 |1e−7 |1e−7 |
| OneCycle | — | — | maximum LR .004;div 10, final div 10, warmup 0.3, no momentum cycle |25,000 steps |100,000 steps |75,000 steps |
| Update count | Not determined by default |40 epochs |30,001 default limit |25,000 |100,000 |75,000 exactly |
| Gradient clipping | — | — |norm 5 configured |5 |5 |5; record preclip norms and effects |
| BN | — | — |Normal training BN |Normal |Normal |Normal; no silent frozen-BN substitution |
| Validation | Vehicle IoU | Final evaluations differ from pretraining | Metrics/data loader behavior | Native 100 | Reviewed 1,500 | Native B fixed subsets, threshold 0.4, pooled metrics |

The original initializer SHA-256 is `0da175d1503679aad7621761e6ebc9207569fe4822d8116fc45bb690f0d06d16`. Historical SCC job 9120376's final two-task checkpoint has SHA `f7537b0071e7b0e45980bcfae1a3534a0efb2a9a20e386ec4b2ab826031a0ebd`; it is a comparison/exploratory model, not the new experiment's initialization. Its actual [resolved configuration](../../outputs/mucar_v2/scc-job-9120376/training-config.yaml) and [provenance](../../outputs/mucar_v2/scc-job-9120376/provenance.json) identify 10k TRAIN / 100 VAL. “25k updates” must not be relabeled “25k scenes.”

Vehicle focal loss is the mean over all BEV cells and samples. The lane focal loss first sums known-cell losses per scene, divides by that scene's known-cell count, then averages scenes with any known support. Empty lane support contributes zero; unknown cells contribute no gradient. Alpha −1 disables alpha balancing; gamma 2 remains active. Equal coefficients do not imply equal shared-backbone gradients. Both task gradients must reach the shared encoder and their corresponding heads, and each task's head-specific gradient must be measured without confusing it with the other task.

The existing backbone's activation checkpointing recomputes selected layers during backward. Earlier measurements found 32 backbone BN counters advanced twice per update while 23 other BN modules advanced once. That is inherited execution behavior, not evidence that the new physical batch 16 acts like batch 1 or that BN alone caused the failed model. The new experiment retains normal BN and must measure finite states/gradients on its actual path.

The new schedule starts at 0.0004, peaks at 0.004, and anneals under the configured OneCycle rule. A bounded preflight retains the 75,000-step production horizon. A separately identified maximum-LR stress probe is not an alternate production scheduler. A reproducible numerical failure at the required loss/LR combination is a launch blocker. Lowering LR, changing coefficients, freezing BN or substituting gradient accumulation would create a different experiment requiring an explicit identity.

## What the failed experiment established

The December 15 A experiment deliberately used 25,000 variable-camera scenes, eight TRAIN approaches, 15 requested NPCs plus static labels, four epochs, batch 1 and maximum LR 0.00025. It completed 100,000 updates but did not become a useful vehicle detector. The archived [full-validation table](../../outputs/archive/runs/diagnostics/stage1-recovery-20261215.UU9pu9/tables.md) reports final vehicle IoU 0.054%, precision 1.141%, recall 0.056%, and masked lane IoU 34.221% on 1,500 A-VAL scenes. These are development results, not TEST performance.

[Controlled recovery findings](../../outputs/archive/runs/diagnostics/stage1-recovery-20261215.UU9pu9/findings.md) observed newly occupied-cell probability gain −0.18 percentage points for the 100k model versus +12.74 for nuScenes and +4.92 for V2 on three fixed-rig layouts. Strict loading, selected geometry checks and active vehicle gradients did not reveal a disconnected head. Inference BN swaps, warm-started loss changes and early controls did not establish a successful production correction. These observations do not establish one causal explanation of the failure.

A lower focal loss is not evidence of better localization. New validation therefore records vehicle IoU, precision, recall, predicted and target foreground counts; masked lane IoU, predicted positive fraction and all-positive baseline; task losses; per-camera-count metrics; and representative predictions. Clearly visible vehicle recall is reported only if matched visibility evidence supports that subset. It must not be fabricated from a global BEV target. Threshold remains 0.4. Pooled foreground IoU is the supervised metric; PPO uses mean per-scene reward. Their denominators and interpretation differ.

Initialization and each completed epoch receive native validation. The first epoch is inspected for scene responsiveness, foreground collapse and loss/gradient behavior. One low IoU does not alone justify stopping or silently changing settings. Severe localization collapse supported by independent response evidence must be reported. Epoch 40 remains the declared completed-donor boundary; an earlier model must be described as a partial donor rather than relabeled as completed.

## PPO differences and preserved contracts

The new Stage 1 task does not change PPO. The two-task integration remains in its preserved isolated handoff until deliberate reconciliation. Both vehicle-only camera reward and 50/50 vehicle/lane reward train the same two-task PM; signal reward remains zero. A future comparison must hold donor, data, adaptation budget and scoring rules constant across arms. No Stage 1 result guarantees useful PPO learning.

| Setting | DISeR PAPER | DISeR SUPPLEMENT | DISeR CODE | Historical V2 / earlier MuCaR | Failed A donor plan | New B+C donor plan |
| --- | --- | --- | --- | --- | --- | --- |
| Camera action | Placement and geometry | Bounds / maximum 6 | Gate plus x, y, z, pitch, yaw, FoV; fixed roll | Historical optional/fixed-six studies | Existing V3 representation | Unchanged |
| Episode | Sequential camera construction |6 decisions |6 configurable | Various historical runs |6 |6 |
| Reward | Vehicle IoU with resource tradeoff | Camera penalty setting | Released pre-update IoU and configured penalty | Earlier fixed DEV panel; memorization diagnosed | Fresh TRAIN prefit IoU | Fresh TRAIN prefit vehicle or 50/50 joint IoU |
| PM observations | Alternating perception adaptation | Six recent episodes wording | Six-observation FIFO; last-example loss bug | Repeated bank fitting | Six genuine observations;full-buffer mean | Same corrected FIFO |
| PM updates | Alternating | Two fitting epochs | Two update iterations | Historical bank: 6 per decision | Two per nonempty decision | Same |
| PPO rollout/minibatch/epochs | PPO |18/env;6;10, two workers | Default mode: 2/2; alternate: 18/6 | Different historical budgets |18/6/10; one learner | Same |
| PPO learning rate | — | — | Distinguish policy/PM rates | Varies historically |0.0003 |Same |
| Online PM schedule | — | — | Load and modify donor schedule | Historical finite bank: 30,024 |maximum LR 0.0004, wd 0.01, horizon 10,008 |Same; independent of Stage 1 rate 0.004 / horizon 75,000 |
| Scene generation | New scene evaluation | — | New arrangements during evaluation | Single canonical layout, then 60-layout bank | Fresh TRAIN: 15 NPCs + static, reviewed approaches |Same PPO acquisition; distribution differs from B+C |
| Checkpoint | — | — | Release execution-specific | Preserved historical bundles | Rollout + optimization → paired checkpoint → optional DEV |Same |
| Search budget | — | — |Released NUM_STEPS=100000 default | Historical 5,004 finite-bank run completed |5,004 cumulative planned |Unchanged 5,004 |
| Final evaluation | Selected rig evaluation | Separate 25k/5k per-rig datasets | Released evaluation path | Development results | Equal adaptation / untouched TEST incomplete | Same incomplete requirement |

The original randomized-rig pretraining set of 25,000 is separate from DISeR's final per-rig 25,000/5,000 evaluation datasets. B+C is not a per-rig final evaluation set. Native B/C lane validity differs from reviewed online PPO support, and NPC density, ego-site coverage and static-vehicle membership differ. These shifts can affect confidence, localization and lane IoU. No reward or label contract is silently changed to hide them.

The B+C donor contract must pin both TRAIN manifests, admitted VAL identity, deterministic camera sampler protocol, initializer hash, architecture, loss, optimizer, scheduler, source and resolved configuration, completed epochs/updates/presentations, checkpoint digest and validation. Existing A production and V2 exploratory identities remain strict. Recovery rejects changed datasets, sources or configuration and restores model buffers, optimizer, scheduler, RNG and the exact next batch. A checkpoint's existence is not proof of a completed experiment or useful perception.

## Scientific comparability and limitations

The new run changes datasets, NPC/label distribution, batch statistics, LR, epochs, total exposures and camera sampling relative to failed A. Better vehicle IoU would support a useful combined recipe, not establish which change caused recovery. V2 versus new V3 also changes dataset size, camera sampling and validation cohort. Equal numerical task weights do not isolate a multi-task benefit. A DISeR comparison must state 30k versus 25k, two tasks versus one, recorded-view subsampling, CARLA version/annotations and PPO differences.

Historical validation panels have been examined repeatedly and are development data. Native Town03/Town05 separation provides geographic separation, not proof of an untouched final test. There is no new independent scene for each camera subset. An unchanged camera winner, zero vehicle predictions or weak tradeoff is retained. Report per-task metrics and geometry; do not interpret aggregate gain as universal improvement.

## Implementation and launch readiness

The companion implementation receipt separates CPU fixtures, real-data GPU execution, native cohort admission and SCC qualification. Synthetic fixtures cannot certify 30k destination completeness or batch-16 memory. The local A2000 has 12 GB. L40S 48 GB and A100 80 GB are candidate resources, not guaranteed fits. Do not launch full training until actual 16-scene × 6-view forward passes, both losses, backward passes, clipping, optimizer steps and mid-epoch recovery pass on the allocated device.

The [SCC launcher](../../scripts/scc_stage1_bc30k.sh) is a preparation interface, not evidence of a submitted job. Use exact source checksums, SCC-visible dataset/initializer paths, the verified environment and a new output. Keep transfer destinations unchanged. Initial and epoch validation, full-state checkpoints, persistent logs and manual recovery are mandatory. No automatic research-configuration changes are permitted on failure.

At preparation time, source-side B/C data are verified. Destination transfer completion, final VAL admission, physical batch-16 GPU qualification and production-run completion require explicit receipts. No job ID or model-quality claim is inferred from a prepared command. See the [implementation verification report](stage1_bc_implementation_verification.md) for current results and exact commands.

### Local bounded hardware evidence

The actual A2000 12 GB physical batch-16, six-camera forward path ran out of CUDA memory. The failing attention allocation requested about 5.01 GiB when about 4.89 GiB remained free. This is a **failed worst-case qualification**, not a numerical-loss failure and not permission to reduce physical batch size. Evidence is preserved under `outputs/archive/runs/diagnostics/stage1-bc-implementation-20261215-145005/gpu-batch16-six/preflight.json`.

The separate one-camera physical batch-16 test completed three real-data updates from the B prefix, with a measured peak of 4,607,661,568 bytes (4.29 GiB). Vehicle losses were 0.011099, 0.012286 and 0.009975; lane losses were 1.3984, 1.3109 and 1.1170. Pre-clipping total norms 21.456, 21.009 and 17.973 were clipped to 5.0. On the first batch the vehicle/shared norm was 0.033504 and lane/shared norm 2.63554, approximately 78.7 times larger. Both corresponding heads and the shared encoder received gradients; cross-task head gradients were zero in isolated task probes. This demonstrates finite one-view updates and task-scale imbalance on that probe, not six-view feasibility or a proven cause of collapse. The declared coefficients remain unchanged.

A separately labeled one-view stress probe ran three updates at LR 0.004 with finite vehicle/lane losses (last: 0.010387 / 0.516990), and the same 4.29 GiB peak. It did not change the production OneCycle schedule.

These measurements use 48 real B-prefix examples, not an admitted 30k training run. SCC qualification remains necessary. A successful smaller-camera test does not satisfy the six-camera resource condition.

The initial native GPU recovery comparison did **not** pass its declared `atol=1e-6`, `rtol=1e-5` trajectory tolerance. Model, optimizer, scheduler and RNG state immediately after restore matched bit-for-bit, and replay input hashes and RNG were equal. After two further one-view updates, the observed maximum decoder-weight difference was approximately 0.000343; one BN running-variance difference was 21.5 on a value around 606,040. This distinguishes correct serialization from unqualified numerical trajectory equivalence. The subsequent same-object replay control also failed the unchanged tolerance, despite another bit-exact restore: its maximum parameter difference was 0.001233, optimizer-moment difference 0.006097, and BN-buffer difference 42.625. Thus model reconstruction is not necessary for the observed drift. cuDNN deterministic mode was off and TF32 was on; numerical execution nondeterminism is supported, but the exact responsible kernel has not been identified. These are not six-view recovery results. The launcher keeps its strict recovery gate; no production launch is justified by a passing file hash alone.


### SCC dependency and qualification procedure

The existing SCC environment used Torch 1.11.0+cu113 and Lightning 1.6.2. Its current availability and GPU allocation must be checked on SCC; no upgrade is implied. SGE must expose exactly one GPU. Prefer an available A100 80 GB allocation; the launcher accepts an A100 with at least 75 GiB or an explicitly requested L40S with at least 44 GiB, and still requires actual memory/recovery tests. Changing allocated GPU family or dependency versions requires new qualification. CARLA, Vulkan and Traffic Manager are not needed for saved-data Stage 1.

The user's read-only SCC inventory identified A100 80 GB hosts `scc-210`, `scc-212`, `scc-219`, `scc-220`, `scc-221` and `scc-305`. This confirms candidate hardware exists, not that a GPU has been allocated to this experiment or is immediately schedulable. Current queue policy and resource consumption still determine the actual job placement.

Required external inputs are the exact source deployment with `SOURCE_SHA256SUMS`, B and C TRAIN splits, the admitted native B VAL view, original nuScenes initializer, and EfficientNet-B4 constructor cache. Source trees and configuration files are small; datasets already transferring must not be copied again. A source deployment must include current working-tree corrections, not only committed HEAD. The deployment checksum list is newly generated for that deployment; historical `SOURCE_SHA256SUMS` files stay unchanged.

After transfer finishes, use the dataset reader's full hash admission. If B VAL is still the pinned 1,189-record collection, create its separate immutable **manifest reference view** on SCC; this copies only metadata. It leaves the source `collecting` status and target 1,500 untouched and rejects changes to the parent manifest or payloads on admission/access. It is not an independent physical backup. If 1,500 VAL records have completed, verify their payloads and explicitly pin that manifest instead. Do not silently substitute the historical VAL100.

The following commands run **on SCC** after provisioning the named source and initializer. The initializer and cache paths are explicit deployment choices, not a claim they already exist. Verify them before submission.

```bash
PROJECT=/projectnb/rlvn/projects/jungjae/ec518
export EC518_DEPLOY="$PROJECT/experiments/20261215_stage1_bc30k_qualification2/source"
export EC518_PYTHON="$PROJECT/envs/ppo-vehicle-lane/bin/python"
export EC518_B_TRAIN="$PROJECT/datasets/multitask_25k_v2/train"
export EC518_C_TRAIN="$PROJECT/datasets/20261205_multitask_pretrain_5k_v2/train"
export EC518_VAL_ROOT="$PROJECT/dataset-views/b-val1189-bc30k-v1"
export EC518_NUSCENES_CHECKPOINT="$PROJECT/experiments/20261215_stage1_bc30k_qualification2/assets/cvt_nuscenes_vehicles_50k.ckpt"
export EC518_TORCH_HOME="$PROJECT/experiments/20261207_vehicle_bank_long5004/.cache/torch"
export EC518_OUTPUT_ROOT="$PROJECT/outputs/stage1_bc30k_qualification2"
cd "$EC518_DEPLOY"
export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
sha256sum --quiet -c SOURCE_SHA256SUMS

# Read existing native data and create only a new small validation-view directory.
"$EC518_PYTHON" -B - "$PROJECT/datasets/multitask_25k_v2/val" "$EC518_VAL_ROOT" <<'PY'
import json, sys
from cross_view_transformer.data.stage1_bc import create_validation_snapshot
print(json.dumps(create_validation_snapshot(sys.argv[1], sys.argv[2]), indent=2))
PY
```

The snapshot command deliberately fails if the source is no longer the pinned 1,189 cohort or the output exists. For a newly complete 1,500 cohort, set `EC518_VAL_ROOT` to its native split and `EC518_VAL_MANIFEST_SHA256` to the independently verified current hash; include that variable in qsub's `-v` list. The complete-cohort reader still validates B configuration, town, IDs, frames and payloads.

```bash
# Inspect the currently available resources and quota rather than assuming a slot.
qhost -F gpu_type,gpu_memory
qstat -u "$USER"
df -h "$PROJECT"

mkdir -p "$EC518_OUTPUT_ROOT"
VARS=EC518_DEPLOY,EC518_PYTHON,EC518_B_TRAIN,EC518_C_TRAIN,EC518_VAL_ROOT,EC518_NUSCENES_CHECKPOINT,EC518_TORCH_HOME,EC518_OUTPUT_ROOT
QUALIFY_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=06:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS" \
  "$EC518_DEPLOY/scripts/scc_stage1_bc30k.sh" qualify)
printf 'Qualification job: %s\n' "$QUALIFY_JOB"
```

These commands request A100 80 GB as the preferred candidate, not as a claim of current availability. If inventory and allocation instead require L40S 48 GB, explicitly change both resource values in qualification and production commands to `gpu_type=L40S,gpu_memory=48G`, then qualify that hardware separately. Do not run production on a different GPU/runtime using an earlier receipt.

Qualification first hashes the existing destination payloads and decodes 16 B and 16 C boundary records at all six camera counts (12 physical batches / 192 subsets with unchanged targets). It then performs three physical16 × six-camera updates using both B and C, a separate three-update maximum-LR stress test, and a production-sampler recovery comparison. Reference, independent-prefix control, and restored-suffix runs execute in separate Python processes. The restored process resumes the reference trajectory’s saved first-update checkpoint, so both suffixes begin at the exact same state. The independent prefix starts from the same initialization and is compared using the unchanged numerical criterion; it is not mislabeled as a serialization check. The recovery trajectory uses actual camera-count/subset sampling; the six-view stress test is a separate worst-case resource check. The comparison retains the original GPU tolerance `atol=1e-6, rtol=1e-5`, while checkpoint, sample-order, cursor, counter and RNG identities remain exact. A previous local GPU trajectory failed this tolerance; the updated SCC test is not guaranteed to pass. Failure preserves evidence and prevents a qualification receipt.

Numerical backend settings are recorded and bound to admission rather than changed silently. Runtime identity includes Torch/CUDA/cuDNN, driver, assigned GPU model and memory, deterministic-algorithm/cuDNN/TF32 flags and cuBLAS workspace configuration. Any required numerical execution change must be reviewed and qualified again.

After a successful job, inspect `job-<id>/qualification.json`, its preflight receipts and `qacct -j <id>`. The full command requires that receipt and re-verifies dataset/source/configuration/runtime identity. Do not submit merely because `qstat` no longer lists qualification.

```bash
# Read-only monitoring; no restart or submission occurs here.
qstat -j "$QUALIFY_JOB"
tail -n 30 "$EC518_OUTPUT_ROOT/job-$QUALIFY_JOB/job.log"
qacct -j "$QUALIFY_JOB" | grep -E '^(end_time|failed|exit_status)'
test ! -f "$EC518_OUTPUT_ROOT/job-$QUALIFY_JOB/qualification.json" || \
  python3 -m json.tool "$EC518_OUTPUT_ROOT/job-$QUALIFY_JOB/qualification.json"
```

Require scheduler `failed 0`, application `exit_status 0` and a successful qualification receipt before the following production submission. A missing accounting record while the job is active is not a failure or a completion receipt.

```bash
export EC518_QUALIFICATION="$EC518_OUTPUT_ROOT/job-$QUALIFY_JOB/qualification.json"
test -f "$EC518_QUALIFICATION"
TRAIN_JOB=$(qsub -terse -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=48:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS,EC518_QUALIFICATION" \
  "$EC518_DEPLOY/scripts/scc_stage1_bc30k.sh" train)
printf 'Stage 1 job: %s\n' "$TRAIN_JOB"
```

Outputs are under `job-<id>/train/`: resolved identity, update records, validation receipts/figures, complete checkpoint directories, and a completion receipt only after success. Check `qstat`, `job.log`, the latest `updates.jsonl` rows and each `validation-step-*.json`. A complete checkpoint may remain inside an incomplete run. Recovery uses a new SGE job/output directory and the exact same deployment, data view, configuration and original initializer:

```bash
# Set the actual complete checkpoint directory after checking its receipt and hash.
export EC518_RESUME="$EC518_OUTPUT_ROOT/job-$TRAIN_JOB/train/checkpoint-00001000"
qsub -P rlvn -pe omp 8 \
  -l gpus=1,gpu_type=A100,gpu_memory=80G,h_rt=48:00:00,mem_per_core=8G \
  -o "$EC518_OUTPUT_ROOT" -v "$VARS,EC518_QUALIFICATION,EC518_RESUME" \
  "$EC518_DEPLOY/scripts/scc_stage1_bc30k.sh" train
```

The example checkpoint number must exist; do not infer it from an unsaved progress row. The continuation remains bounded at 75,000 cumulative updates. Work after the last completed checkpoint is intentionally replayed after interruption; records before the checkpoint cursor must not be repeated or skipped by restoration. No automatic restart is provided.
