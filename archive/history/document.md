# DISeR to MuCaR V3: Architecture, Methodology, and Reproduction Reference

> **Project:** Multi-Task Camera Configuration Design for Autonomous Driving (MuCaR)
> **Reference date:** December 13, 2026
> **Intended audience:** EC518 teammates, researchers, and coding agents working on the same repository
> **Purpose:** Explain what comes from DISeR, what MuCaR changed, why those changes were made, what has been verified, and what remains experimental.
> **Historical scope.** This snapshot predates the completed B+C training and four-run comparison. Follow the [current instructions](../../README.md) for execution.

**Evidence policy.** This reference incorporates the independent December 13 review of the current MuCaR execution paths, configurations and saved experimental evidence. DISeR claims distinguish the paper, supplement and preserved source attributed to commit `a49fe9c0f42eb613f27eec0b91fe86dbf1b05655`, with selected pinned public-source corroboration; the entire preserved mirror was not freshly hash-compared against GitHub. The document correction did not rerun experiments. Before execution, verify the actual checkout/deployment identity and referenced receipts. A *planned* workflow is not an executable or validated result.

## Quick navigation

1. [Executive decision record](#1-executive-decision-record)
2. [Research history and version boundaries](#2-research-history-and-version-boundaries)
3. [System architecture and data flow](#3-system-architecture-and-data-flow)
4. [Complete DISeR versus MuCaR comparison](#4-complete-diser-versus-mucar-comparison)
5. [Action space, rewards, and online optimization](#5-action-space-rewards-and-online-optimization)
6. [Perception model, labels, and BatchNorm](#6-perception-model-labels-and-batchnorm)
7. [Simulation design and safety](#7-simulation-design-and-safety)
8. [Checkpointing, failures, and resume](#8-checkpointing-failures-and-resume)
9. [Scientific controls and evaluation](#9-scientific-controls-and-evaluation)
10. [Verified results and limitations](#10-verified-results-and-limitations)
11. [Source-code map](#11-source-code-map)
12. [SCC portability and external assets](#12-scc-portability-and-external-assets)
13. [Handoff rules and acceptance checklist](#13-handoff-rules-and-acceptance-checklist)
14. [Source references](#14-source-references)

---

## 1. Executive decision record

### 1.1 Research question

**DISeR** jointly learns a camera configuration (camera designer, CD) and a task-specific perception model (PM). In its autonomous-driving experiment, the task is vehicle bird's-eye-view (BEV) segmentation. **MuCaR** extends the idea toward camera configurations optimized for multiple driving-perception tasks: vehicles, painted lane markings, and governing traffic-signal state. **The current V3 online PPO protocol has been exercised only for vehicle perception; the multi-task PPO extension is not yet completed.**

### 1.2 The five essential V3 corrections

| ID | Historical 60-layout PPO (`vehicle_bank`) | MuCaR V3 implementation | Why it matters | Verification |
|---|---|---|---|---|
| B1 | Replayed 60 recorded vehicle arrangements | Generate a fresh randomized CARLA TRAIN scene for every decision ending with a nonempty camera rig | Avoid reusing a small fixed set of vehicle target masks | Live PPO18/36: 22 captured scenes with 22 distinct target hashes |
| B2 | Reward calculated on three fixed development arrangements | Compute vehicle IoU on the newly captured TRAIN scene **before** PM fitting | Reserve DEV for monitoring/selection and restore current-scene online reward; historical DEV-based policy selection was not itself proof of PM-gradient or TEST leakage | Audited transition records and CPU tests |
| B3 | PM adapted using six sampled bank cases with six optimizer steps per nonempty decision | Maintain six **recent genuine observations**; perform two full-buffer optimizer steps per nonempty decision | Restore intended recent-data adaptation and correct per-sample gradients | Gradient fixtures; 44 cumulative updates at PPO36 |
| B4 | Next policy observation came from a fixed development-panel case | Return current fresh capture's RGB, intrinsics, and extrinsics | Match PPO state transition to actual camera action and scene | Audited transition/frame records |
| B5 | Paired checkpoint recovery for bank replay | Preserve complete PPO/PM state **plus** fresh-scene RNG, FIFO, camera/episode state, and protocol identity | Enable reproducible, fail-closed manual recovery | Live CPU checkpoint-18 to decision-36 continuation; fault fixtures |

### 1.3 Decisions that deliberately did **not** change

| Category | Decision | Reason |
|---|---|---|
| Network | Keep active `VehicleOnlyPerception` (EfficientNet + CVT); preserve separate multi-task implementation in the codebase | V3 corrects training protocol, not the model architecture |
| Camera policy | Preserve policy, PPO algorithm, optional placement gate and six-camera limit | Avoid conflating training-protocol fixes with architecture or hyperparameter tuning |
| Geometry | Preserve verified K/E calibration, exact-frame synchronization and corrected donor-compatible BEV axes | Keep measured target/calibration alignment and stricter acquisition checks; a different coordinate convention alone is not a defect |
| Supervised training | Preserve Stage 1 and Stage 2 implementation and checkpoint lineage | Maintain consistency with earlier MuCaR research |
| Historical experiments | Keep original optional-placement V1, finite-bank baseline, and their pinned sources | Allow independent reporting and reproducibility |
| PPO configuration | One learner; rollout 18; minibatch 6; ten epochs; policy LR `3e-4` | Use intended paper-style configuration while documenting deviations from release |
| Online vehicle task | Reward = vehicle IoU at threshold `0.4`; zero camera-count penalty | Controlled starting point for future multi-task comparison |
| BN | `normal` remains default; `frozen_running_stats` is an explicit experimental mode | Offline evidence favors frozen statistics in a limited comparison; no long-run verdict |
| Scope | Do not integrate traffic-signal PPO reward, preference-conditioned policy, or a new network in V3 vehicle-only validation | Avoid premature expansion |

### 1.4 Status vocabulary

| Label | Meaning |
|---|---|
| **LIVE-VERIFIED** | Observed in bounded, actual CARLA/PPO execution and supported by saved receipts |
| **CPU-VERIFIED** | Exercised with CPU tests, fixtures, saved inputs, or offline adaptation |
| **SOURCE-REVIEWED** | Audited in code, but not necessarily exercised in final deployment |
| **HISTORICAL** | Result belongs to an earlier protocol; not evidence that V3 reproduces it |
| **DEFERRED** | Intentionally outside the current vehicle-only V3 implementation |
| **UNVERIFIED** | Needs execution or evidence; do not represent as completed |

---

## 2. Research history and version boundaries

| Stage | Principal design | Main finding | What the finding **does not** prove | Results directory |
|---|---|---|---|---|
| MuCaR V1, frozen4500 | Pretrained nuScenes CVT, six-camera, vehicle-only supervised fit | Completed supervised baseline; reported same-town vehicle IoU `43.57%` at `0.4` on a particular held-out cohort | Not a PPO-selected-rig TEST score | [outputs/mucar_v1/01-frozen4500/](../../outputs/mucar_v1/01-frozen4500/) |
| MuCaR V1 scratch10k / Stage 2 | Scratch vehicle donor, then vehicle/lane/signal investigations | Established donor and multi-task training artifacts | No validated end-to-end V3 multi-task PPO | [outputs/mucar_v1/02-stage1-10k/](../../outputs/mucar_v1/02-stage1-10k/) through [04-signal-finetune/](../../outputs/mucar_v1/04-signal-finetune/) |
| MuCaR V1 original PPO | Fixed canonical panels, red/yellow/green traffic-signal phases, repeated vehicle arrangement | Step-3852 PM showed vehicle-template memorization; optional-camera run completed to 5,004 decisions; fixed-six series to 24,732 in accessible snapshot | Repeated labels do not, by themselves, prove why the policy chose one camera | [outputs/mucar_v1/05-ppo/](../../outputs/mucar_v1/05-ppo/) and [outputs/ppo_diagnostics/](../../outputs/ppo_diagnostics/) |
| MuCaR V2 | Expanded vehicle/lane training and signal-localization diagnostics, including SCC job `9120376` | Preserved multi-task-capable implementation and research controls | V2 outputs do not automatically validate V3 online multi-task training | [outputs/mucar_v2/](../../outputs/mucar_v2/) |
| Corrected 60-layout PPO | Fixed bank of 60 TRAIN layouts, six sampled TRAIN cases per nonempty decision, three fixed reward layouts | SCC job `9143720` completed 5,004 decisions; 29,526 PM updates; multiple-camera terminal episode rigs | Strong development generalization, fresh-scene training, or untouched TEST performance | [outputs/vehicle_bank/](../../outputs/vehicle_bank/) |
| MuCaR V3 | Fresh TRAIN scenes, current-scene reward/observation, six-item FIFO, two full-buffer PM updates | Normal-BN PPO18 and PPO36 recovery passed in CARLA; frozen-BN option passed offline tests | SCC CUDA, long-run convergence, or vehicle+lane PPO success | Local raw evidence under `outputs/archive/runs/`; compact `outputs/mucar_v3/` may be added |

**Avoid a naming mistake:** Versioned [outputs/](../../outputs/) folders are *experiment histories*. Git branches are *source-development histories*. `mucar_v3` is a branch on the existing codebase, not a second independent MuCaR implementation. `diser-repro` is an earlier collection/pretraining reference and should not be merged wholesale.

### 2.1 Observed Limitations of Historical Fixed-Layout PPO

| Evidence | Observation | Interpretation |
|---|---|---|
| Original V1 TRAIN panel | Three traffic-light phases shared the same ego and surrounding vehicles; TRAIN vehicle label had 866 positive cells | RGB and traffic-light supervision varied, but **vehicle target membership/layout did not** |
| Original V1 DEV panel | Three phases shared another single vehicle target, 834 positive cells | Development had a different, still repeated vehicle arrangement |
| Step-3852 checkpoint | 11,226 recorded PM updates, consistent with 3,742 nonempty decisions × 3 under the inspected protocol | One repeated TRAIN mask follows retained panel proofs and the inspected loop; the complete pre-3852 per-update ledger and historical source attestation are unavailable |
| Moved-layout counterfactual | Adapted PM detected 0/670 newly occupied cells and cleared 0/742 vacated cells; original pre-PPO Stage 2 initializer detected 90/670 new cells (not the V3 Stage 1 donor) | Strong evidence of layout memorization in that checkpoint |
| Finite-bank repair | 60 distinct TRAIN target masks in long PPO | Broader than V1, but still reused a finite set |
| SCC `9143720` final | Fixed-six vehicle IoU@0.4: six-scene historical TRAIN reference 41.97%, three PPO reward scenes 14.71%, nine additional DEV scenes 10.43% | Severe distribution dependence; TRAIN is not final evaluation |
| Same nine DEV layouts | Fixed-six IoU 22.99% at step 648, 10.43% at step 5,004 | Generalization degraded despite successful 5,004-decision run |

**Causality warning:** Switching from the 60-layout experiment to V3 changes scene sampling, reward/observation source, and PM adaptation *together*. Comparing their scores does **not** isolate scene diversity as the cause.

---

## 3. System architecture and data flow

### 3.1 High-level system

```mermaid
flowchart LR
    PPO[Camera Designer<br/>PPO policy/value] --> ACT[Placement gate + camera pose/FoV]
    ACT --> RIG[Cumulative rig, 0-6 cameras]
    RIG -- Nonempty --> SIM[CARLA fresh TRAIN scene<br/>ego + 15 requested NPCs]
    SIM --> CAP[Frame-matched RGB, K, E<br/>and NPC-only vehicle BEV]
    CAP --> INFER[VehicleOnlyPerception with theta_t<br/>eval-mode vehicle logits]
    INFER --> SCORE[Sigmoid and IoU@0.4<br/>pre-update TRAIN reward]
    SCORE --> PPO
    SCORE --> FIFO[Then append capture to six-item FIFO]
    FIFO --> FIT[Two full-buffer PM updates]
    FIT --> UPDATED[Updated PM theta_t+1<br/>used on later decisions]
    UPDATED -. subsequent decisions .-> INFER
    SCORE --> NEXT[Return capture as next policy observation]
    NEXT --> PPO
    DEV[Separate development panel] -. inference only .-> DEV_SCORE[PM eval on DEV<br/>no PPO reward or PM fitting]
```

**Interpretation:** The current scene is scored with PM parameters `theta_t` before its capture enters the FIFO. Two PM updates then produce parameters for later decisions; they do not change the current reward. The separate DEV evaluation supplies no PPO reward or PM fitting example. The CD and PM co-adapt. The PM therefore changes during training, so the reward function is not stationary. A successful PPO optimizer call does not prove that the policy learned a useful rig.

### 3.2 One PPO decision, exactly

```mermaid
flowchart TD
    INIT[Initial DEV evaluation before new training or checkpoint] --> A[Policy sees previous observation]
    A --> B[Sample raw action; retain value and log probability]
    B --> C[Clip executed action; decode gate and geometry]
    C --> D[Update cumulative camera rig]
    D --> E{Rig nonempty?}
    E -- No --> F[Zero reward; zero observation; no capture or PM step]
    E -- Yes --> G[Draw one fresh TRAIN scene]
    G --> H[Capture synchronized RGB/K/E and NPC target]
    H --> I[PM eval; sigmoid probabilities; vehicle IoU at 0.4]
    I --> J[Append genuine capture; keep six newest]
    J --> K[Two full-buffer optimizer and scheduler steps]
    K --> L[Return capture observation, reward and done]
    F --> N{Six decisions in episode?}
    L --> N
    N -- Yes --> O[Vector env retains terminal observation in info;<br/>resets rig and returns reset observation;<br/>preserves PM and FIFO]
    N -- No --> P[Vector env returns current capture or empty observation]
    O --> M[Store previous observation, raw action, reward,<br/>episode-start flag, value and log probability]
    P --> M
    M --> NEXT[Set next policy input to vector-env returned observation]
    NEXT --> Q{18 decisions collected?}
    Q -- No --> A
    Q -- Yes --> R[Ten PPO epochs, 30 minibatch steps]
    R --> S[Validate accounting and flush transitions]
    S --> T[Save and verify paired checkpoint]
    T --> U[Post-rollout DEV if due; record diagnostics]
    U --> V{Cumulative stop reached?}
    V -- No --> A
    V -- Yes --> W[Mandatory cleanup; only then publish success]
```

**Sequence note:** This diagram reflects the *final reviewed checkpoint-order correction* after PPO36: **checkpoint before post-rollout development evaluation**. Initial DEV evaluation still precedes new training and creation of a new checkpoint. Earlier live PPO18/PPO36 used the previous source ordering. That reorder and the cleanup-success correction are CPU-tested, not yet revalidated in final SCC CUDA execution.

### 3.3 The subtle PPO timing invariant

At decision `t`, the rollout buffer stores **the preceding policy observation** `s_t`, the **raw sampled action** `a_t`, reward `r_t`, episode-start flag, value estimate and original log probability. The executed action is clipped to the environment bounds before decoding; it is distinct from the raw action used by PPO's likelihood ratio. The buffer does **not** independently store a next-observation field for each record. The vector environment's returned observation becomes `_last_obs`, the next policy input.

For a nonterminal nonempty decision, that returned observation contains the newly captured TRAIN RGB/calibration. At terminal decision six, `DummyVecEnv` puts the environment's final observation into `info['terminal_observation']`, calls `reset()`, and returns the empty-rig reset observation instead. Reset clears cameras and episode steps while retaining PM, optimizer/scheduler, FIFO and scene-sampler progression. The next episode's action is therefore based on the reset observation, not the preceding terminal capture. See the [PPO collector](../../av_rig_design/stablebaselines3/common/on_policy_algorithm.py), [vector environment](../../av_rig_design/stablebaselines3/common/vec_env/dummy_vec_env.py) and [camera environment](../../av_rig_design/pipeline/environment.py).

### 3.4 Shapes and semantics

| Data | V3 vehicle-only protocol | Used at inference? | Notes |
|---|---|---|---|
| Multi-view RGB | `[B,N,3,224,400]`, typically B=1 | Yes | Actual `N` is the current physical rig size; float RGB with existing CVT normalization |
| Intrinsics `K` | `[N,3,3]` per sample | Yes | Actual calibrated camera matrices |
| Extrinsics `E` | `[N,4,4]` per sample | Yes | Ego-to-optical-camera transform; ego x-forward/y-left/z-up → optical x-right/y-down/z-forward. CARLA world poses are separate metadata |
| Vehicle BEV target | `[B,1,200,200]` | **No** | Covers 100 m × 100 m at 0.5 m/cell; all spawned NPCs, excluding ego and static-map vehicles |
| NPC boxes, poses, frame IDs | Scene-specific metadata | **No** | For GT creation, synchronization, auditing, provenance |
| Lane BEV + validity | Existing multi-task target format | **No** | Mask unknown cells; don't invent online lane labels |
| Traffic-signal labels | Existing R/Y/G target format | **No** | Governing-signal supervision requires eligibility and matching scene semantics |

PM inputs contain only the `N` genuine views. The environment stores policy RGB as `[1,6,3,224,400]`, K as `[1,6,3,3]`, E as `[1,6,4,4]`, plus actual camera count `[1]`; the vector environment adds its environment batch axis. Unused RGB slots are zero and calibration slots identity matrices. The [policy extractor](../../av_rig_design/camera_design/policy_features.py) removes the singleton capture axis, groups minibatch entries by actual camera count and excludes padded views. Padding is storage, not an additional physical camera. The [capture implementation](../../av_rig_design/simulation/carla.py) records measured ego-to-camera calibration and separate synchronized world poses.

---

## 4. Complete DISeR versus MuCaR comparison

**Reading the tables:** “DISeR paper” describes the published research, “DISeR release” describes the pinned code, “finite-bank” is SCC `9143720`, and “V3” is the new vehicle-only protocol. These are **four different evidence sources**, not four names for an identical experiment.

### 4.1 Scene generation and CARLA (items 1-10)

| # | Component | DISeR paper / pinned release | Historical finite-bank PPO | MuCaR V3 decision and implementation | Status |
|---:|---|---|---|---|---|
| 1 | Scene generation | Fresh CARLA scene per candidate observation in AV task; released `env._get_obs()` calls `CarlaClient.rollout()` | Finite bank of 60 TRAIN arrangements | **RESTORED** fresh `FreshCarlaProvider` in shared PPO | LIVE-VERIFIED |
| 2 | Refresh frequency | Scene capture occurs at each nonempty camera-design decision | Six bank samples per nonempty decision | **RESTORED** one new scene per nonempty decision | LIVE-VERIFIED |
| 3 | Skip placement | Camera rig can stay unchanged while `_get_obs()` captures another scene | New bank cases, not a fresh physical scene | **RESTORED** fresh scene even when gate skips if rig nonempty | CPU-VERIFIED / live path observed |
| 4 | Ego pose | Sampled/generated CARLA road waypoints | Recorded ego poses replayed | Randomized generated road waypoint, collision-only bounded resampling | LIVE-VERIFIED |
| 5 | NPC layout/identities | Random vehicle identities; distance-ordered road-waypoint candidates with 5% acceptance draws | Fixed layouts replayed | Randomize blueprints and candidate acceptance; retain distance-ordered waypoint placement and record identities/poses | LIVE-VERIFIED |
| 6 | Vehicle behavior | `set_autopilot(True)` for ego/NPCs; scene-capture interval must be distinguished from sustained motion | Stationary replay actors during search | Autopilot registration retained; **one 0.05 s capture tick, zero warmup**; do not claim moving traffic | SOURCE-REVIEWED / live snapshots |
| 7 | Density | Released AV environment requests `num_npcs=15` | 15 requested | Request 15, log actual successful spawn count | LIVE-VERIFIED 15/15 on PPO scenes |
| 8 | Pedestrians | No pedestrian spawning in pinned AV camera-design path | Not part of vehicle search | Zero explicitly spawned pedestrians | SOURCE-REVIEWED |
| 9 | Weather | Released `rollout()` samples categorical/random weather | Recorded bank weather | Categorical weather sampled per fresh scene; nonuniform mixture in §7; log settings | SOURCE-REVIEWED |
| 10 | Sensor consistency | Released sensor queues have less stringent matching than EC518 capture | Exact-frame replay/checks | Preserve strict RGB, K/E, actor and label frame alignment | LIVE-VERIFIED |

### 4.2 PPO camera designer, action, and rewards (items 11-25)

| # | Component | DISeR paper/release | Historical finite-bank PPO | MuCaR V3 decision | Status |
|---:|---|---|---|---|---|
| 11 | Training reward source | IoU of current CARLA candidate scene | Three fixed development arrangements | **CHANGE:** reward from current TRAIN scene | LIVE-VERIFIED |
| 12 | Next observation | Current candidate-rig rendered RGB/calibration | First fixed development-panel observation | **CHANGE:** actual newly captured TRAIN observation | LIVE-VERIFIED |
| 13 | Timing | Compute reward before PM update | Same intended order | **KEEP**, enforce frozen evaluation state | CPU + LIVE-VERIFIED |
| 14 | Reward target | Vehicle BEV IoU | Vehicle IoU | IoU at threshold **0.4**, NPC-only full-scene GT | LIVE-VERIFIED |
| 15 | Camera-count penalty | Paper Experiment B: none; supplement C includes camera-count and yaw-redundancy penalties | None in vehicle bank | **KEEP none** for vehicle-only comparison | SOURCE-REVIEWED |
| 16 | Maximum cameras | Six in AV Experiment B | Six | **KEEP six** | LIVE-VERIFIED |
| 17 | Placement gate | Seven-variable design action with placement control; threshold 0.5 | Same | **KEEP:** decoded gate >0.5 or normalized raw coordinate >0 after environmental clipping | SOURCE + CPU-VERIFIED |
| 18 | Position bounds | Roof-box search region corresponding to Renault Zoe | Existing bounded action space | **KEEP** actual x/y/z bounds in §5 | SOURCE-REVIEWED |
| 19 | Orientation/FoV | Yaw ±180°, pitch ±20°, FoV 50–120° | Same | **KEEP**, roll = 0 | SOURCE-REVIEWED |
| 20 | Learning rate | Supplement explicitly specifies PPO `3e-4` | `3e-4` | **KEEP `3e-4`** | SOURCE-REVIEWED |
| 21 | Rollout/minibatch | Supplement 18/6; released README entry selects `TEST_MODE=3`, whose active constructor uses 2/2; other paths use 18/6 | 18/6 | **KEEP 18/6**, document paper-vs-code discrepancy | SOURCE-REVIEWED |
| 22 | PPO epochs | Ten | Ten | **KEEP ten** | LIVE-VERIFIED |
| 23 | Gamma / GAE / clip | `0.99 / 0.95 / 0.2` in chosen comparison | Same | **KEEP** | SOURCE-REVIEWED |
| 24 | Learner / environment parallelism | One PPO learner with two environment workers (`NUM_CPU=2`, `SubprocVecEnv`); supplement reports two processes | One learner; two CARLA servers for different roles | **KEEP one learner / one TRAIN environment**; DEV server is evaluation-only | SOURCE-REVIEWED |
| 25 | Action/feature handling | Published concept accommodates variable camera counts; released extractor uses the first sample's camera count for a minibatch; default orthogonal initialization can overwrite loaded features | Corrected EC518 variable-rig handling | **KEEP corrected handling and loaded encoder weights** | CPU + LIVE-VERIFIED bounded |

### 4.3 Perception model, supervision, and optimization (items 26-39)

| # | Component | DISeR paper/release | Historical finite-bank PPO | MuCaR V3 decision | Status |
|---:|---|---|---|---|---|
| 26 | Perception backbone | CVT vehicle BEV PM | MuCaR CVT-based perception | **KEEP** vehicle-only EfficientNet/CVT PM; multi-task heads remain in separate preserved code | SOURCE-REVIEWED |
| 27 | PM pretraining | Paper: 25,000 randomly rigged CARLA pretraining examples | Scratch-trained 10k Stage 1 donor | **KEEP 10k donor for V3 control**, not faithful DISeR reproduction | CHECKPOINT VERIFIED |
| 28 | Policy feature initialization | Paper: initialize CD PPO backbone from pretrained CVT; released initialization can overwrite pretrained layers | Pretrained features preserved by EC518 correction | **KEEP** verified initialization separation | CPU-VERIFIED |
| 29 | PM observation buffer | Supplement says six recent **episodes**; released FIFO stores six **observations**, retained across resets | Six sampled bank cases, not across-decision FIFO | **CHANGE** to FIFO of recent six genuine captures | LIVE-VERIFIED counters; CPU gradient test |
| 30 | PM update frequency | Released `EPOCHS=2` passes through buffer | Six optimizer steps per nonempty decision | **CHANGE** two complete-buffer optimizer steps per nonempty decision | LIVE-VERIFIED |
| 31 | Full-buffer loss | Released `_train` builds concatenated predictions but loss uses last-loop `pred,gt` | Each bank case contributes but no FIFO | **FIX** equal mean loss across all FIFO samples; upstream earlier forwards can still change BN buffers despite no direct loss gradient | CPU gradient test |
| 32 | PM optimizer | Supplement names Adam; release uses AdamW and loads donor optimizer state; precise prior history unavailable | Fresh AdamW | **KEEP fresh AdamW at initialization**, restore saved state on continuation | CPU-VERIFIED |
| 33 | PM learning-rate schedule | Release loads donor OneCycle state then sets `total_steps=100000`; inherited trajectory not fully established | OneCycle maximum **30,024** (5,004×6) | **CHANGE** maximum **10,008** (5,004×2) | CPU + LIVE-VERIFIED counters |
| 34 | Ground-truth membership | Released code has all-vehicle vs camera-visible target variants; its `env.step` passes `gt_1` into `_train` | Full-scene NPC-only bank labels | **KEEP** NPC-only full-scene vehicle GT, no visibility filtering | LIVE-VERIFIED |
| 35 | BEV axes and geometry | Raster signs differ from EC518 donor/CVT convention; see directional fixture | Donor-aligned axes | **KEEP** measured forward-up/right-right target and calibration alignment | CPU + LIVE-VERIFIED masks |
| 36 | Empty rig | Release creates black/padded input with identity calibration and reported count one; fitting still runs when enabled | Zero reward, no PM update | **KEEP** no capture or PM update when rig empty | LIVE-VERIFIED |
| 37 | PM scoring mode | Released `_run_perception` does not consistently call eval() | Corrected explicit eval | **KEEP** frozen scoring and buffer non-mutation checks | CPU-VERIFIED |
| 38 | Variable `N` cameras | Released padding and extractor weaknesses | EC518 corrected variable camera support | **KEEP** mixed-camera FIFO | CPU-VERIFIED |
| 39 | BatchNorm (MuCaR extension) | No matching experimental frozen-running-statistics control published | Normal BN used in bank run | **PRESERVE two modes:** normal default, frozen-running-stats optional | CPU-VERIFIED frozen; live normal only |

### 4.4 Reproducibility, evaluation, and MuCaR extensions (items 40-47)

| # | Component | DISeR paper/release | Historical finite-bank PPO | MuCaR V3 decision | Status |
|---:|---|---|---|---|---|
| 40 | RGB/calibration | RGB, K/E | Strong EC518 K/E checks | **KEEP** exact synchronized calibration | LIVE-VERIFIED |
| 41 | Checkpoint recovery | Limited guarantees in released baseline | Hash-verified PPO/PM pairs | **EXTEND** source-bound FIFO/RNG/scene recovery | LIVE-VERIFIED old ordering; CPU-VERIFIED final ordering |
| 42 | Development evaluation | Paper describes post-search candidate ranking and matched per-rig train/test evaluation; equivalent held-out DEV bank not specified | Three fixed development cases used as training reward | **SEPARATE** DEV entirely from PPO reward and PM fitting | CPU + LIVE-VERIFIED |
| 43 | Final TEST | Paper has matched selected-rig per-rig training/testing | Not done for completed 60-bank run | **ADD LATER** untouched TEST scoring; do not call DEV TEST | DEFERRED |
| 44 | PPO-selected rigs | Paper ranks candidates and evaluates selected geometries | Mainly fixed one/six reference measurements | **ADD LATER** evaluate actual selected rigs | DEFERRED |
| 45 | Random-rig comparison | Paper reports random search and a separate Random Rig reference | Incomplete final comparison | Three random-six DEV references implemented; selected-rig/equal-camera final comparison pending | LIVE DEV REFERENCES / FINAL DEFERRED |
| 46 | nuScenes rig comparison | Paper includes nuScenes reference | Incomplete under matching protocol | **ADD LATER** rig reference under matched evaluation | DEFERRED |
| 47 | Lane / signal tasks | DISeR AV PM optimizes vehicle BEV | MuCaR V1/V2 supervised heads and experiments | **PRESERVE**, but online vehicle+lane and traffic-signal PPO are **not validated** | DEFERRED |

The supplement's 18 steps **per environment** with two workers would collect 36 transitions; V3's one-worker rollout collects 18. Equal `n_steps` is not an equal total sample budget. The released [configuration](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/configs/expt.yaml) declares `NUM_STEPS=100000`; V3's planned cumulative 5,004 decisions are a bounded project budget, not a reproduction of that released search duration. See [supplement §2](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Klinghoffer_DISeR_Designing_Imaging_ICCV_2023_supplemental.pdf) for paper hyperparameters and the episode-buffer wording.

---

## 5. Action space, rewards, and online optimization

### 5.1 Physical camera search space

| Action coordinate | Physical interpretation | V3 bound / conversion | Notes |
|---|---|---|---|
| `p` | Optional add-camera gate | Normalized action >0 means decoded gate >0.5 | Raw Gaussian sample is **not** itself an add probability; execution may clip it |
| `x` | Roof longitudinal position | `[-2.090605, +2.090605]` m | Existing bounded rooftop volume |
| `y` | Roof lateral position | `[-0.997059, +0.997059]` m | Existing bounded rooftop volume |
| `z` | Height | `[1.385296, 1.885296]` m | 0.5 m allowed vertical span |
| `pitch` | Tilt | `[-20°, +20°]` | Existing sign/axis convention maintained |
| `yaw` | Rotation | `[-180°, +180°]` | Full turn search |
| `FoV` | Field of view | `[50°, 120°]` | Intrinsics must match selected FoV |
| `roll` | Camera roll | `0°`, not separately optimized | Controlled physical simplification |

The policy's observation can include a variable number of physical cameras, up to six. A **six-decision episode is not the same as six installed cameras**. An all-skip episode is a possible stochastic trajectory, not automatically proof of a policy bug.

### 5.2 Reward and losses

```text
Vehicle-only PPO reward (current V3):
    vehicle_logits = PM_pre_update(RGB_t, K_t, E_t)["bev"]
    prediction = sigmoid(vehicle_logits) >= 0.4
    r_t = foreground_IoU(prediction, NPC_only_vehicle_BEV_t)

    If physical rig is empty: r_t = 0; no PM update.
    No camera-count penalty for vehicle-only baseline.

Online PM objective:
    For each of two optimizer steps:
        L_FIFO = (1/|FIFO|) * sum_{i in FIFO} L_vehicle(PM(obs_i), target_i)
        backward(L_FIFO); optimizer.step(); scheduler.step()
```

The [native evaluator](../../av_rig_design/evaluation/metrics.py) pools foreground TP, FP and FN across the supplied cases and computes `TP / (TP + FP + FN)`; it does not average per-scene IoUs. An empty union scores zero when known cells exist; a task with no known cells has no score (`None`). All vehicle-grid cells are valid; lane scoring instead uses its validity mask. Online V3 rewards supply one current TRAIN case; development references aggregate their cohort. The probability threshold `0.4` is not an IoU acceptance criterion.

The [FIFO trainer](../../av_rig_design/perception/training.py) uses sigmoid focal loss with `alpha=-1` (alpha weighting disabled), `gamma=2`, and mean reduction over each observation's BEV cells. Each retained observation contributes exactly `1 / FIFO_length` to each of two optimizer steps. It accumulates these gradients through separate actual-view forwards, not a padded joint PM batch. Scheduler stepping occurs once per optimizer step.

### 5.3 PPO configuration and accounting

| Setting | V3 active value | Significance |
|---|---:|---|
| Episode length | 6 decisions | Clears cumulative camera rig at episode reset |
| Maximum cameras | 6 | A placement can be skipped |
| PPO rollout | 18 decisions | Three six-decision episodes per rollout |
| PPO minibatch | 6 decisions | Three minibatches per epoch |
| PPO optimization epochs | 10 | **30 minibatch optimizer steps per complete rollout** |
| Policy LR | `0.0003` | Retained for methodological comparability |
| Discount `gamma` | `0.99` | Retained |
| GAE `lambda` | `0.95` | Retained |
| PPO clip | `0.2` | Not a hard bound on observed KL |
| Value coefficient | `0.5` | Existing configuration |
| Entropy coefficient | `0` | Exploration still arises from stochastic policy |
| Gradient norm clip | `0.5` | Existing configuration |
| Advantage normalization | Enabled, per minibatch | Existing PPO behavior |
| Target KL early stop | Disabled | High KL must be monitored, not automatically treated as bug |
| PM optimizer | AdamW | Two full-buffer updates per nonempty decision |
| PM maximum LR | `0.0004` | Verified profile; not policy LR |
| PM weight decay | `0.01` | Verified profile |
| PM OneCycle horizon | `10,008` max updates | `5,004 × 2`, actual updates fewer if empty rigs occur |

**Diagnostics caveat:** Approximate KL in the current vendored logger is the final PPO epoch's three-minibatch mean; clip fraction and entropy/loss summaries aggregate over all PPO minibatches. Do not compare them as if they were identically aggregated metrics.

---

## 6. Perception model, labels, and BatchNorm

### 6.1 Model and training stages

| Part | Existing implementation | V3 status |
|---|---|---|
| Image backbone | EfficientNet feature extraction | Preserved |
| Cross-view fusion | CVT maps RGB + K/E into BEV features | Preserved |
| Vehicle head | BEV vehicle occupancy segmentation | Used by live V3 PPO |
| Lane head | Painted lane BEV with valid-cell supervision | Existing Stage 2 capability, **not live V3 PPO-validated** |
| Signal head | Governing traffic-light red/yellow/green recognition/localization work | Preserved experimental code, **not V3 PPO reward** |
| Stage 1 supervised training | Existing CVT training with source-pinned donor checkpoints | Preserved; not re-run for V3 |
| Stage 2 supervised training | Existing vehicle/lane/signal multi-task profiles | Preserved; not replaced by V3 |
| Camera policy features | Strictly loaded donor encoder; separate PPO heads initialized independently | Distinct PM and policy models; `ortho_init=False` prevents recursive initialization overwriting loaded encoder weights |

The live B loader constructs `VehicleOnlyPerception` without lane/signal heads. `MultiTaskPerception` remains a separate supervised implementation and the architecture declared by blocked C/D templates. Camera reward weights and PM supervision weights are independent: signal supervision in C/D does not imply a signal PPO reward.

### 6.2 Donor lineage is a research variable

| Item | DISeR | MuCaR V3 |
|---|---|---|
| Pretraining dataset | Paper: 25k random-camera CARLA pretraining samples | Initial controlled protocol uses historical scratch 10k Stage 1 donor |
| Donor model | Authors' pretrained CVT source/weights not reproduced exactly | Stage 1 SHA-256 `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676` |
| Policy backbone | Initialized from pretraining (paper) | Preserved existing verified feature-loading procedure |
| BEV coordinate convention | Original source convention | Corrected donor-compatible EC518 convention |
| What comparison is defensible? | Published DISeR method and reported published metrics | DISeR-*style* fresh-scene implementation, not a bit-exact DISeR reproduction |

The [policy feature loader](../../av_rig_design/camera_design/policy_features.py) loads the donor encoder strictly; [policy construction](../../av_rig_design/pipeline/experiment.py) sets `ortho_init=False`. This does not pretrain every PPO layer or share trainable tensors between CD and PM.

| Lineage | Training / split identity | Selected checkpoint and use | Evidence |
|---|---|---|---|
| V1 Stage 1 scratch10k | Job 8989623; vehicle-only, six-camera `multitask_10k_v1`; 10,000 TRAIN and 100 native validation scenes; backbone pretraining disabled | Epoch 28 / step 17,500 (filename epoch 27); SHA `6882e53c…`; V3 PM and policy encoder initializer | [Settings and selected checkpoint](../../outputs/mucar_v1/02-stage1-10k/README.md) |
| V1 Stage 2 | Job 9035149 starts from selected V1 Stage 1; same six-camera 10k data; vehicle/lane/signal loss weights 1 / 0.01 / 0.001 | Step 25,000 provides the starting checkpoint for signal-only fine-tuning; native validation has zero eligible signals | [Stage 2 settings and outcomes](../../outputs/mucar_v1/03-stage2/README.md) |
| Signal-only fine-tuning | Job 9062482 fits only the signal head; auxiliary 1,147-case development pool excludes 10k training IDs/seeds but is not proven intersection-disjoint | Selected `best_signal.ckpt` initializes the original teammate PPO PM; distinct from V3's Stage 1 donor | [Checkpoint lineage](../../outputs/mucar_v1/04-signal-finetune/checkpoint_lineage.json) and [pool definition](../../outputs/mucar_v1/04-signal-finetune/README.md) |
| V2 Stage 1 | Job 9120376; vehicle/lane training, nuScenes initialization; same named 10k TRAIN / 100 VAL dataset with hashes recorded | Completed `last.ckpt`, SHA `f7537b00…`; separate comparison model, not V3 initializer or proof of signal training | [Configuration](../../outputs/mucar_v2/scc-job-9120376/training-config.yaml) and [manifest/checkpoint identities](../../outputs/mucar_v2/scc-job-9120376/provenance.json) |

These historical native-validation splits are not interchangeable with V3's Town05 development bank or untouched TEST. Full hashes and original settings remain in the linked receipts; §12 pins the required V3 donor.

### 6.3 Online adaptation and BN modes

| Mode | Running mean/variance/counters | BN learned scale/bias | Other parameters | Status |
|---|---|---|---|---|
| `normal` (default) | Update during FIFO fitting | Trainable | Trainable | Live PPO18/PPO36 passed |
| `frozen_running_stats` | Remain pinned to donor values | **Trainable** | **Trainable** | CPU/offline matched training passed; no live frozen-mode PPO |

There are **55 BatchNorm layers** in the PM: 32 in EfficientNet and 23 elsewhere. Normal adaptation repeatedly processes a small FIFO. Activation checkpoint recomputation in the backbone is consistent with the observed doubled BatchNorm running-counter increments. Frozen mode re-applies `.eval()` to BN modules after `model.train()` while leaving the rest of training active. The comparison changes the forward normalization behavior, not just the checkpoint contents.

**Matched 12-TRAIN-observation, 24-update offline result:** normal and frozen-running-statistics arms start from the V3 Stage 1 donor. All scores use probability threshold 0.4 on the six saved development captures defined in §10.2; the one-camera condition slices the first view of the fixed-six inputs.

| Development view | Donor | Normal BN after 24 PM steps | Frozen BN after 24 PM steps |
|---|---:|---:|---:|
| One camera IoU | 6.78% | 5.47% | 6.87% |
| Six cameras IoU | 15.42% | 12.12% | 15.66% |
| Six-camera precision | 60.26% | 64.86% | 55.80% |
| Six-camera recall | 17.16% | 12.97% | 17.87% |

**Interpretation:** Freezing BN improved development IoU/recall at this endpoint while reducing precision. This is **not** proof of long-run superiority, not a final TEST result, and not license to change the default silently. A proposed 36-scene matched comparison collected no scenes: map loading failed during confirmed host RAM/swap exhaustion. Resource pressure is the strongest supported explanation for the RenderThread timeout; its exact internal engine stall mechanism was not established.

---

## 7. Simulation design and safety

### 7.1 Current V3 scene protocol

| Item | Exact current intent | Evidence / limit |
|---|---|---|
| TRAIN map | `Town03_Opt` | Bounded live validation |
| Development map | `Town05_Opt` | Nine held-out recorded layouts, separate provider |
| TEST map | `Town01_Opt` reserved | Untouched final TEST evaluation not completed |
| Ego vehicle | One fixed blueprint-list selection; `vehicle.citroen.c3` in all verified V3 scenes | Source selects `vehicle.*` list index 1; road waypoint is randomized, not ego blueprint |
| NPC vehicles | 15 requested, actor identity/pose logged | 15/15 in saved 22 PPO TRAIN scenes |
| Pedestrians | No explicit pedestrian spawning in vehicle-only protocol | Do not describe as pedestrian perception |
| Ego spawn clearance | `0.10 m` above projected waypoint | Controlled same-pose trials |
| NPC spawn clearance | `0.05 m` | Existing historical convention retained |
| Ego collision recovery | Up to **8 attempts**, resample generated waypoints for **collision only** | 24-scene diagnostic used a **12-attempt** diagnostic allowance; actual PPO settings use 8 |
| TM cache | Task-private, generated from loaded map | Avoids incorrect installed `Town03_Opt.bin`; shared CARLA assets unchanged |
| Capture | Exact-frame RGB, K/E, actor snapshot and label | Captured after one 0.05-s synchronized tick, zero warmup in verified settings |
| Motion | Ego/NPC Autopilot enabled | **Do not claim sustained moving traffic**; no saved NPC planar speed >0.1 m/s; vertical settling reaches about 0.49 m/s |
| Cleanup | Restore borrowed world settings/weather, destroy owned task actors and return owned TM to asynchronous mode; `close()` does not destroy the process-global TM | Passed bounded runs; verify TM listener release after client process exit; SIGKILL/native crash cannot guarantee cleanup |

[Scene generation](../../av_rig_design/simulation/scene.py) uses generated 1 m road waypoints. NPC candidates are ordered by distance from the ego, with candidates within 2 m deprioritized; each receives a 5% acceptance draw. Accepted candidates attempt a randomly chosen vehicle blueprint until 15 successful spawns are reached or candidates are exhausted. Thus positions are road-constrained and distance-biased, not uniformly random across the map. Requested and actual populations are recorded separately.

The current categorical weather weights are normalized by [the CARLA client](../../av_rig_design/simulation/carla.py): ClearNoon, ClearSunset and the custom night preset each receive 20%; each of the other twelve presets receives 1/30 (about 3.33%). Per-scene recorded weather remains the acquisition evidence. Verified settings use zero warmup and one 0.05 s synchronized capture tick. Maximum recorded NPC planar speed was about 0.0392 m/s in PPO18 and 0.0307 m/s in PPO36; these snapshots do not validate sustained traffic motion.

The `outputs/archive/runs/diagnostics/20261120_185148_diser-stage1-contract-audit/upstream/geometry-fixture.json` places an ego-relative CARLA box at 10 m forward / 4 m right: released raster centroid `(120,92)`, EC518 and CVT-view centroid `(80,108)`. This establishes the specific sign/convention difference and EC518 alignment, not that every alternative coordinate convention is intrinsically invalid.

### 7.2 Why bounded retries are not an arbitrary patch

Original DISeR `scrape_single()` resamples ego road waypoints after a failed spawn. Its released loop can run without a useful per-ego bound and suppress exceptions. V3 keeps the intended randomized selection but accepts **only specifically classified collision failures** for bounded resampling, records all candidate transforms and reasons, and fails rather than changing camera action or hiding other errors.

A rejected waypoint must **not**:

- increment the PPO decision or episode count;
- create an admitted scene, reward or policy transition;
- enter the PM FIFO;
- step PM optimizer or scheduler;
- silently change the camera rig or initial seed.

If all eight candidates fail, record `failure.json`, retain `INCOMPLETE`, and restart manually only after investigating whether the same deterministic candidate sequence will fail again.

### 7.3 Resource and renderer handling

| Risk | Observed evidence | Design decision |
|---|---|---|
| Incorrect installed TM map cache | Native segfault during `get_trafficmanager`; fixed by private correct-map cache | Preserve private cache path/provenance |
| Ego spawn collision | 0.05 m failed at one Town03 pose; 0.10 m succeeded | Explicit ego-only clearance and bounded collision-only resampling |
| Simultaneous headless server startup | Workstation kernel OOM during nearly simultaneous servers and map changes | Sequential TRAIN then DEV startup with map and RGB probes; request adequate **host RAM** |
| Vulkan vs CUDA resources | Successful RPC does not prove usable RGB rendering | Use actual RGB sensor probe, not `no_rendering_mode` |
| Host memory vs GPU VRAM | Workstation OOM occurred with exhausted swap; GPU memory at crash unmeasured | Request and monitor both separately |
| Live CARLA after crash | Simulator world state is not serialized | Check ports/world/actors/TM before manual restart |

Do not alter PPO policy or model architecture to compensate for an infrastructure resource error.

---

## 8. Checkpointing, failures, and resume

### 8.1 What the paired checkpoint contains

| State group | Required contents | Status |
|---|---|---|
| PPO | Policy network parameters/buffers, optimizer, rollout counters | Implemented; verified bounded restore |
| PM | Model parameters/buffers, optimizer, scheduler | Implemented; verified bounded restore |
| Online FIFO | Ordered genuine RGB/K/E/target records, max six | Implemented; CPU/live resume |
| Scene generation | RNG, draw counter, map fingerprint, scene/acquisition identity | Implemented; resume fixtures |
| Camera episode | Cumulative rig, step/episode state, next observation | Implemented |
| Process RNG | Python, NumPy, Torch and CUDA RNG state where applicable | Implemented; CPU tests |
| Provenance | Donor, profile, configuration, source manifest, BN mode, acquisition, device and geometry | Compatibility checks enforced |
| Integrity | `policy.zip`, `training.pt`, manifest and SHA-256 hashes | Paired-file hash validation |

### 8.2 Final verified ordering

Initial frozen DEV evaluation runs before new training and before any new checkpoint. The following ordering applies to each subsequent completed rollout:

```text
Complete 18-decision rollout -> PPO optimizer update
    -> validate accounting and flush transition records
    -> SAVE AND VERIFY paired learner checkpoint
    -> optional development reference evaluation
    -> continue or finish; publish success only after all required cleanup succeeds
```

This ordering and the cleanup-success logic are **CPU regression-verified after** the original live PPO18/PPO36 runs. The checkpoint schema/cadence did not change.

| Property | Guarantee / limitation |
|---|---|
| Safe boundary | Completed 18-decision PPO rollouts, not partial rollouts |
| Cadence | Automatically at each completed 18-decision rollout in the reviewed V3 runner |
| Development eval | Initial evaluation before training/new checkpoint; post-rollout evaluations every 108 decisions and at bounded end occur after save/hash verification |
| Ordinary lost progress | Up to one incomplete 18-decision rollout and the associated unsaved work |
| Checkpoint storage | Roughly 101–109 MB per pair observed; ~28–30 GB for ~278 pairs if unpruned (estimate) |
| Atomic durability | Fail-closed incomplete-marker/hash protocol; **not** full fsync-backed atomic directory durability |
| Interrupted save | Reject partial new bundle; old verified bundle retained in tested fixture |
| Native crash / SIGKILL | Cannot guarantee final cleanup, a receipt, or a new checkpoint |
| DEV failure after save | Completed checkpoint remains usable, but run remains incomplete and final DEV metrics may be missing |
| End at 5,004 | No documented evaluation-only recovery command to regenerate missing final DEV metrics |
| Compatibility | Source/config/BN/donor/device identities are strict; do not bypass to load an older checkpoint |
| Live physics replay | CARLA world pixels and actor physics are not serialized; exact replay is **not guaranteed** |

### 8.3 Failure matrix and response

| Failure | Reuse last checkpoint? | Expected disposition | Manual action |
|---|---|---|---|
| Recoverable ego spawn collision | Not needed; retry within scene | Up to 8 collision-only candidate attempts | Verify rejection ledger |
| Eight attempts exhausted | Yes, from preceding valid boundary | `failure.json`, `INCOMPLETE` | Inspect repeated seed/waypoints before retry |
| NPC setup/sensor/frame error | Yes | Fail capture; no spurious completed transition | Inspect CARLA world and evidence |
| PM loss/optimizer error | Yes | Current incomplete rollout lost | Fix cause; recover last verified pair |
| PPO optimizer error | Yes | Current unsaved rollout/update lost | Investigate numerics/source; recover |
| Initial DEV evaluation failure | Only an existing input checkpoint, if supplied | No newly saved checkpoint; incomplete run and failure receipt when writable | Inspect failure before preparing another bounded run |
| Post-rollout DEV evaluation failure | **Yes, at just-completed boundary under new order** | Valid checkpoint, incomplete run, missing DEV metric | Continue manually from verified pair at a greater stop; no automatic/evaluation-only retry |
| Partial checkpoint write | Yes, preceding complete pair | New bundle rejected by hashes/marker | Select previous verified bundle |
| Logger/environment cleanup error | Yes | Run marked incomplete despite checkpoint | Keep primary error plus cleanup failures |
| CARLA native crash / SCC job kill | Yes if a prior complete pair exists | No guaranteed cleanup/final receipt | Inspect resources/ports and restart cleanly |
| Incompatible V3 source / BN / device | **No silent resume** | Admission rejects mismatch | Use exact original source and device; otherwise start new experiment |

### 8.4 Minimal recovery recipe (conceptual, not a ready-to-run SCC command)

1. Locate the most recent **complete, hash-verified** checkpoint; ignore incomplete new bundles even if their filenames look newer.
2. Verify it against the **exact source manifest**, donor and external assets, BN mode, device, action/label protocol, scheduler horizon, and settings.
3. Confirm TRAIN/DEV ports and CARLA actor/world state are safe to reuse or re-create.
4. Create **fresh** continuation settings and a **new output directory** using the documented `--prepare-long-resume` path.
5. Run `--verify-restore` offline; only then execute the bounded continuation. Its cumulative stop must be greater than the checkpoint timestep and at most 5,004. The original final stop can be retained only if it is still ahead of that checkpoint; this is not an evaluation-only retry at the same stopping point.
6. Do not cross-resume CPU checkpoints as SCC CUDA experiments or normal-BN checkpoints as frozen-BN experiments.

The canonical CLI family is `python -B -m av_rig_design.pipeline.experiment`; use the verified argument forms in [av_rig_design/pipeline/README.md](../../av_rig_design/pipeline/README.md), not invented short forms from this document.

---

## 9. Scientific controls and evaluation

### 9.1 Experimental matrix

| Experiment | Scene source | PM supervision | PPO reward | Main question | Current status |
|---|---|---|---|---|---|
| **A. Historical finite-bank reference** | Repeated 60-layout bank | Vehicle | Vehicle IoU on historical fixed development reward panel | What did the corrected bank-based protocol do? | HISTORICAL completed, not a fair B-only contrast |
| **B. V3 DISeR-style vehicle-only baseline** | Fresh randomized TRAIN | Vehicle | Vehicle IoU on current TRAIN capture | Can corrected fresh-scene co-design operate and learn? | LIVE-VERIFIED PPO18/36; no long outcome |
| **C. Multi-task PM, vehicle-reward control** | Matched fresh TRAIN | Vehicle + lane + signal in `MultiTaskPerception` | Vehicle IoU | Control for reward comparisons using the multi-task PM | **Blocked template**; requires verified labels for all tasks, common initialization and admission support |
| **D. Multi-task PM, vehicle + lane reward** | Matched fresh TRAIN | Vehicle + lane + signal in `MultiTaskPerception` | Weighted vehicle + valid-cell lane IoU | Effect of camera reward relative to C under the same PM training protocol | **Blocked template**; same label/initialization/admission requirements as C |
| **E. MuCaR vehicle + lane + signal** | Matched and signal-relevant scenes | Vehicle + lane + governing signal | Explicitly designed multi-task reward | Does signal-aware design help? | DEFERRED; reward/eligibility and scene sampling not settled |
| **Random camera rigs** | Matched evaluation layouts | Frozen PM for current DEV references; final adaptation protocol still required | Evaluation only | Does learned policy beat random at equal camera budgets? | Three seeded random-six DEV references implemented; final equal-count comparison deferred |
| **nuScenes rig** | Matched evaluation layouts | PM protocol matched | Evaluation only | How does learned geometry compare with reference rig? | DEFERRED |

**B/C/D interpretation:** B executes `VehicleOnlyPerception` with vehicle supervision. C and D both declare `MultiTaskPerception`, `supervision: multitask` and vehicle/lane/signal loss coefficients 1/1/1. C declares camera-reward weights 1/0/0; D declares 0.5/0.5/0. Both are provisional templates with no common checkpoint and execution admission blocked. **B versus C changes architecture and supervision**, so it is not an architecture-only ablation. **C versus D is intended to isolate the reward objective**, holding initialization, supervised losses, scene distribution, camera bounds and adaptation budget fixed. Signal supervision does not imply signal-based PPO reward. No new experimental arm is implied here.

### 9.2 Evaluation partition contract

| Partition | PM gradients? | PPO reward? | Model selection? | Final publication use |
|---|---|---|---|---|
| TRAIN | Yes | Yes | No | Report online reward/training diagnostics, not held-out performance |
| Development | No | No | Yes | Checkpoints/hyperparameter selection and generalization trends |
| Untouched TEST | No | No | No during development | Final evaluation after model/rig selection |

### 9.3 Fair comparison requirements

| Potential confounder | Required control |
|---|---|
| More training data | Identical underlying TRAIN observation budget or explicitly labeled additional-data ablation |
| PM donor | Same checkpoint or isolated donor comparison |
| Camera counts | Evaluate matched number of cameras, not only 1 vs 6 |
| Camera space | Same rooftop bounds, gate, FoV and episode length |
| Rewards | Same TRAIN reward for controlled scene-sampling comparisons; separate multi-task reward study |
| PM update budget | Same number of optimizer steps and FIFO protocol |
| BN mode | Same mode within a comparison or an explicit BN ablation |
| Scene distribution | Same generated layout streams or immutable paired captures where feasible |
| Development selection | Same fixed inputs/model-selection rule, independent of PPO reward |
| Final testing | Evaluate actual policy-selected rigs on held-out scenes, not merely fixed reference rigs |
| PPO action sampling | Separate stochastic training outcomes from deterministic rig selection |

Independent fresh TRAIN captures supply stochastic online rewards, not paired counterfactual measurements of two rigs on identical traffic. Matched camera comparisons belong in the separate evaluation protocol. The current fixed-six reference is not automatically a nuScenes configuration. Three seeded random-six rigs are held fixed across the nine DEV layouts and all results retained; ranking random-search candidates is a different procedure. Final selected-rig versus equal-camera random/nuScenes comparisons still require common TRAIN-only initialization, equal adaptation and untouched TEST.

### 9.4 Reference DISeR published numbers are **not** MuCaR results

| DISeR AV experiment B, Table 1 | Reported IoU | Interpretation |
|---|---:|---|
| Random rig | 8.4% | DISeR's own evaluation protocol |
| nuScenes rig | 35.5% | DISeR's own evaluation protocol |
| Learned rig | 42.7% | DISeR's own selected-rig + per-rig PM protocol |

The paper selects candidate rigs through repeated search and trains/evaluates PMs on matched per-rig CARLA scenes (including 25k training and 5k testing images for the per-rig comparison). The historical MuCaR fixed-six six-scene TRAIN-reference IoU 41.97% is **not comparable** to DISeR's learned-rig TEST 42.7%.

---

## 10. Verified results and limitations

### 10.1 Live V3 normal-BN smoke and recovery

| Measure | PPO18 (decisions 1-18) | PPO36 continuation (19-36) | Meaning |
|---|---:|---:|---|
| Completed decisions | 18 | 18 more, 36 cumulative | Verified bounded execution |
| Complete episodes | 3 | 3 more, 6 cumulative | Six decisions/episode |
| Fresh nonempty scenes | 15 | 7 | 22 total; all had distinct target hashes |
| NPC count per captured scene | 15/15 | 15/15 | Captured scene population, not long-run spawn guarantee |
| PM optimizer updates | 30 | 14 | 44 cumulative, two per nonempty decision |
| PPO minibatch optimizer steps | 30 | 30 | 60 cumulative |
| End camera counts | 3,3,3 | 1,0,5 | Stochastic policy has not shown a consistent optimum |
| Approx. KL | 0.04655 | 0.06989 | Last-epoch statistic; not a hard clipping violation |
| Clip fraction | 53.89% | 20.00% | Different aggregation window from KL |
| Paired checkpoint | Decision 18 verified | Decision 36 verified | Live CPU manual recovery succeeded |

**Two live-source qualifications:** One ego waypoint collision was recovered on decision 15 without an extra transition. The saved runs predate later optional BN plumbing, success-reporting, and checkpoint-order source changes; those later changes were tested offline, not by replaying identical live PPO source.

### 10.2 Paired identical-input PM degradation

**Evaluation cohorts must remain separate:**

| Results | Inputs and targets | Checkpoint/adaptation / metric |
|---|---|---|
| Live V3 reference analyses [M4–M5] | Nine fixed Town05 development layouts, rerendered by the reference provider; fixed-one is sliced from fixed-six; three seeded random-six references also scored | Current normal-BN PM, frozen during evaluation; pooled vehicle IoU at probability threshold 0.4; development only |
| Offline Tables 6.3 and 10.2–10.4 [M6–M8] | Six saved development captures: three scene seeds × 2/15 NPCs, same fixed-six rig and ego pose; NPC-only targets reconstructed from synchronized recorded boxes; one-camera results use first view | Identical saved inputs for each compared checkpoint/BN condition; threshold 0.4; development only, not nine live rerenders |

Different cohorts and live rerenders can produce different metrics without an inconsistent evaluator. Do not pool these two protocols. Exact cohort definitions and per-scene records are in `outputs/archive/runs/diagnostics/v3-stability-review-20261213/pm/fixed-results.json`, `outputs/archive/runs/diagnostics/v3-pm-weight-bn-ablation-20261213/results.json` and `outputs/archive/runs/diagnostics/v3-frozen-bn-offline-20261213/results.json`.

| Six saved development captures, 6 cameras, threshold 0.4 | Stage 1 donor | Normal-BN PM18 | Normal-BN PM36 |
|---|---:|---:|---:|
| Vehicle IoU@0.4 | 15.42% | 13.66% | 12.24% |
| Precision | 60.26% | 66.67% | 64.99% |
| Recall | 17.16% | 14.66% | 13.11% |
| Predicted positive cells | 843 | 651 | 597 |

The decline is **not merely different CARLA frames**: the inputs and NPC-only masks were identical in this offline study. BN buffer/parameter swapping implicated the running statistics as the dominant contributor on that cohort.

### 10.3 Parameter-vs-BN attribution

| Six-camera model, same six saved DEV captures | IoU@0.4 | Interpretation |
|---|---:|---|
| Donor parameters + donor BN buffers | 15.42% | Reference |
| PM36 parameters + PM36 BN buffers | 12.24% | Adapted model |
| PM36 parameters + donor BN buffers | 15.19% | Restores most lost IoU without reverting PM weights |
| Donor parameters + PM36 BN buffers | 11.85% | Degraded predictions with original weights |

### 10.4 BN controlled 24-update training ablation

| Six-camera metric on the same six saved DEV captures, threshold 0.4 | Normal BN | Frozen running-statistics BN | Qualification |
|---|---:|---:|---|
| IoU@0.4 | 12.12% | 15.66% | Identical 12 TRAIN observations, 24 optimizer steps |
| Precision | 64.86% | 55.80% | Frozen BN lowered precision |
| Recall | 12.97% | 17.87% | Frozen BN increased recall |
| Predicted occupied cells | 592 | 948 | Both below target 2,960 |

A proposed 36-scene collection/matched comparison **captured no scenes and ran neither training arm**. The preflight map-load failure coincided with confirmed host RAM/swap exhaustion during concurrent server startup/map changes; resource pressure is the strongest supported explanation, not a proven internal Unreal stall mechanism. Do not invent a 72-update comparison result.

### 10.5 Known limits and next experiments

| Topic | Established | Still required |
|---|---|---|
| System correctness | Fresh-scene PPO18/36 normal-BN live and recovery pass; latest recovery/BN options CPU pass | Final SCC CUDA18→36 qualification |
| Perception drift | BN running-statistics adaptation degraded a small, fixed DEV cohort | Longer matched, multi-rig and untouched TEST evaluation |
| Camera selection | Mixed 0-5 installed rigs; zero-camera episode plausible under stochastic gate | Selected-rig vs equal-count random/nuScenes baselines; deterministic empty-reset caveat |
| Traffic dynamics | Randomized placement and active autopilot | Actual moved-vehicle / temporal acquisition if later research claims require it |
| Multi-task | Heads and supervised training preserved | Genuine synchronized lane/signal online supervision, controlled C/D/E experiments |
| Long run | Existing bank 5,004 complete historically; new V3 only 36 | SCC resource preflight and bounded qualification, then approved longer search |
| Logging | Gate/PM/scene hashes captured; aggregate PPO stats | Per-epoch KL and ratio/advantage distributions if instability investigation continues |

---

## 11. Source-code map

### 11.1 Current V3 primary modules

| File | Role | Must preserve/check |
|---|---|---|
| [av_rig_design/pipeline/experiment.py](../../av_rig_design/pipeline/experiment.py) | Canonical CLI, experiment dispatch, resume/admission, provenance | No contradictory protocol selection; source fingerprints and settings |
| [av_rig_design/pipeline/fresh_experiment.py](../../av_rig_design/pipeline/fresh_experiment.py) | Fresh-scene run orchestration, development eval, checkpoints, cleanup | Complete-rollout checkpoint before DEV; success after required cleanup; failure receipts |
| [av_rig_design/pipeline/environment.py](../../av_rig_design/pipeline/environment.py) | Gate, cumulative rigs, PPO transition, fresh-scene reward/PM interface | Correct previous/next observation and reset |
| [av_rig_design/simulation/fresh.py](../../av_rig_design/simulation/fresh.py) | Fresh TRAIN provider and RNG/capture identity | Nonempty capture, private TM cache, scene seeds, retries, cleanup |
| [av_rig_design/simulation/carla.py](../../av_rig_design/simulation/carla.py) | CARLA client, sensors, actor acquisition and spawn helpers | Historical defaults, ego/NPC clearances, bounded retry, no silent source changes |
| [av_rig_design/simulation/scene.py](../../av_rig_design/simulation/scene.py) | World/TM setup, original-state capture, and map/cache initialization | Task-private TM cache, proper world ownership |
| [av_rig_design/simulation/contracts.py](../../av_rig_design/simulation/contracts.py) | Capture/configuration and geometry contracts | K/E, frame identity, label convention |
| [av_rig_design/perception/training.py](../../av_rig_design/perception/training.py) | FIFO PM trainer, BN mode and optimizer steps | Correct full-buffer gradients, eval/scoring isolation |
| [av_rig_design/camera_design/ppo.py](../../av_rig_design/camera_design/ppo.py) | Paired policy/PM state and restore logic | Complete checkpoint serialization, verified hashes, compatibility checks |
| [av_rig_design/camera_design/space.py](../../av_rig_design/camera_design/space.py) | Camera search-space bounds | Match approved action geometry |
| [av_rig_design/camera_design/policy_features.py](../../av_rig_design/camera_design/policy_features.py) | Policy observation encoding | Preserve pretrained feature initialization |
| [av_rig_design/pipeline/vehicle_baseline.py](../../av_rig_design/pipeline/vehicle_baseline.py) | Historical live-scene reference | Useful precedent, **not** independent active V3 runner |
| [av_rig_design/simulation/provider.py](../../av_rig_design/simulation/provider.py) | Historical finite-bank capture/replay | Keep source-pinned historical behavior |
| [av_rig_design/data_collection/diser_capture.py](../../av_rig_design/data_collection/diser_capture.py) | Historical collector and correct-map TM-cache precedent | Do not accidentally invalidate pinned historical data protocol |
| [scripts/scc_mucar_v3.sh](../../scripts/scc_mucar_v3.sh) | SCC deployment/ports/asset checks and bounded execution | Separate CUDA18→36 qualification before long run |

### 11.2 Configuration and tests

| Path | Purpose | Status |
|---|---|---|
| [av_rig_design/configs/mucar_v3_vehicle.yaml](../../av_rig_design/configs/mucar_v3_vehicle.yaml) | Executable vehicle-only fresh-scene profile | Implemented |
| [av_rig_design/configs/mucar_v3_c_unvalidated.yaml](../../av_rig_design/configs/mucar_v3_c_unvalidated.yaml) | Planned multi-task PM with vehicle-only reward | Admission deliberately blocked |
| [av_rig_design/configs/mucar_v3_d_unvalidated.yaml](../../av_rig_design/configs/mucar_v3_d_unvalidated.yaml) | Planned multi-task PM with vehicle+lane reward | Admission deliberately blocked |
| [tests/simulation/test_fresh.py](../../tests/simulation/test_fresh.py) | Fresh provider, cache, spawn, RNG and capture contracts | CPU tests |
| [tests/pipeline/test_fresh_environment.py](../../tests/pipeline/test_fresh_environment.py) | Action/observation/reward/FIFO invariants | CPU tests |
| [tests/pipeline/test_fresh_experiment.py](../../tests/pipeline/test_fresh_experiment.py) | Run/recovery/cleanup/checkpoint ordering and failure injection | CPU tests |
| [av_rig_design/pipeline/README.md](../../av_rig_design/pipeline/README.md) | Canonical detailed usage, manual recovery and SCC handoff | **Source of actual executable commands** |
| [README.md](../../README.md) | Short project setup and primary workflow | Keep command-focused |
| [outputs/README.md](../../outputs/README.md) | Compact historical experiment index | Do not mirror full raw archive |

**Compatibility-sensitive files to retain:** [av_rig_design/models.py](../../av_rig_design/models.py), [av_rig_design/multitask_perception.py](../../av_rig_design/multitask_perception.py), [av_rig_design/main.py](../../av_rig_design/main.py), vendored CVT package metadata, historical `archive/vehicle_bank/SOURCE_SHA256SUMS`, and old path aliases supporting historical source/class resolution. Do not remove them merely because V3 does not call them directly.

---

## 12. SCC portability and external assets

### 12.1 Source and environment

| Requirement | Evidence / handoff decision |
|---|---|
| Git branch | `mucar_v3` in existing repository; explicitly checkout this branch |
| Local V3 base | Local HEAD `13d2b12460c5a54b4dfe3adfef232384bd424b97` before V3 commit; **not** an adequate identity for the uncommitted V3 patch |
| Current final source | Must be captured by a final reviewed commit and deployment source manifest; staged + unstaged changes must be reconciled |
| Other branches | `master` historical integrated project, `diser-repro` pinned reference, `multitask-data` historical |
| Software | Linux x86-64, Python 3.10.22 in local reports, CARLA 0.9.15, Torch `1.11.0+cu113`, Lightning `1.6.2`; match actual dependency files |
| Hardware | Local RTX A2000 12 GB for CARLA; historic bank L40S 48 GB; current V3 learner checks were CPU; SCC CUDA unverified |
| Resource request | Existing SCC wrapper expects ~64 GB host RAM, 8 CPU slots, a 48-GB-class GPU, bounded wall time |
| Rendering | CARLA Vulkan/off-screen must produce an actual nonblank sensor frame; RPC readiness alone is insufficient |
| Startup | Start TRAIN CARLA, load/check Town03 and RGB; then DEV Town05 and RGB; monitor host RAM/swap and VRAM |
| Run identity | Explicit immutable source manifest + settings + donor/DEV hashes + BN mode + device |

### 12.2 Required external artifacts (not part of a clean Git clone)

| Artifact | Pinned identity / condition | Purpose |
|---|---|---|
| Stage 1 donor `stage1.ckpt` | `6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676` | PM and policy-feature initialization lineage |
| Development `manifest.json` | `de37a124708c28d8a59ee5559f3357ab692918a8f0e809122c3daa60114a4e3d` | Fixed development layout package |
| Development payloads | Nine `vehicle-analysis_validation-000.npz` to `008.npz`, verified against their manifests | Frozen reference-rig evaluation |
| Development `complete.json` | Adjacent semantic receipt; verify current byte hash | Admission completeness |
| EfficientNet cache | `6ed6700e361e3878dc53f285f3df4abf9f39f6da23545cac065b7dc9467a8959` | Offline pretrained backbone constructor |
| Vulkan selector | `39a3428f69b8fed811fae397129fb655fc117ee896c38cc97604390ef79ac6ca` | Correct GPU rendering selection |
| CARLA binary/maps | 0.9.15 with Town03_Opt, Town05_Opt, correct native libraries and rendering | Simulator runtime |
| Original `archive/vehicle_bank/SOURCE_SHA256SUMS` | Historical SCC job 9143720 manifest, **not** a V3 checksum manifest | Do not overwrite or repin |

A cloned repository may document paths where local artifacts once lived. That does not mean those files exist in the new environment. Resolve actual SCC paths, verify hashes, and create **new** absolute-path settings for the selected node. Do not commit checkpoints, full datasets, raw captures, teammate archives, or private filesystem material.

### 12.3 Minimal SCC qualification stages

| Stage | Work | Required evidence | Forbidden shortcut |
|---|---|---|---|
| Source freeze | Reviewed V3 commit + immutable deployment manifest | All source and assets verified | Using local uncommitted HEAD as source identity |
| CUDA/CARLA preflight | Verify GPU assignment, Vulkan and real RGB frame, both maps and free ports | Successful renderer and memory/port health | Treating successful RPC as proof of rendered images |
| CUDA18 | Fresh donor initialization, 18 decisions | One PPO update, valid checkpoint and cleanup | Reusing local CPU checkpoint as CUDA state |
| CUDA36 | Fresh process restore 18→36 | Exact state checks, new paired checkpoint | Bypassing source/BN/device compatibility |
| Intermediate | Consider 108 decisions with frozen DEV analysis | Learning and drift monitoring | Jumping directly to 5,004 |
| Long V3 search | 5,004 cumulative decisions if approved | Stable checkpoints, selected rigs and independent evaluation | Claiming last TRAIN IoU as final TEST outcome |

---

## 13. Handoff rules and acceptance checklist

### 13.1 Historical deployment checklist

| Step | Required action | Acceptance criterion |
|---|---|---|
| 1 | Read [README.md](../../README.md), [av_rig_design/pipeline/README.md](../../av_rig_design/pipeline/README.md), and this reference | Understand which protocol/version is being run |
| 2 | Verify current branch, commit, source manifest, and clean Git status | No hidden local-only source modifications |
| 3 | Confirm installed CARLA/Python/CUDA versions and GPU rendering | Actual nonblank RGB capture works |
| 4 | Verify donor, development package, cache and Vulkan hashes | All external assets match pinned identities |
| 5 | Prepare node-specific settings using actual paths, normal BN by default unless explicitly chosen | Settings admission passes; no implicit protocol changes |
| 6 | Run bounded CUDA18 and verify checkpoint | 18 decisions, 30 PPO minibatch steps, 2×nonempty PM updates |
| 7 | Restore CUDA18 and continue to 36 | Compatible state, counters and FIFO resume; no source bypass |
| 8 | Read development reference metrics and camera counts | Understand small-sample limitations, not claim final performance |
| 9 | Report distinct TRAIN/development/TEST metrics and any failures | No leakage or invented comparison |
| 10 | Obtain separate approval before long search or multi-task modifications | Scope remains controlled |

### 13.2 Never silently change these invariants

- Do **not** merge `diser-repro` into MuCaR or duplicate the source tree as a separate active implementation.
- Do **not** change Stage 1 donor, camera action space, BEV geometry, PPO hyperparameters, or PM FIFO schedule to make a smoke pass without defining a new protocol.
- Do **not** score PPO rewards on development cases or train the PM on TEST.
- Do **not** repin historical dataset/source hashes just to make old tests green. Historical additional-5k tests can reject new V3 shared collection source by design.
- Do **not** claim that Autopilot registration proves moving traffic when snapshots show almost no movement.
- Do **not** assume normal and frozen BN checkpoints are interchangeable; do **not** silently resume old CPU/source-pinned checkpoints under new SCC CUDA/source.
- Do **not** convert an incomplete run into a successful run merely because a valid checkpoint was saved.
- Do **not** treat the finite-bank baseline, fresh-scene V3, and future multi-task PPO as one controlled ablation.
- Do **not** delete original outputs and collaborator evidence to improve repository appearance.

### 13.3 Status of final implementation at this reference date

| Claim | Honest status |
|---|---|
| Five intended V3 PPO pipeline changes implemented | **PASS** in source audits, CPU checks and bounded normal-BN live execution |
| Fresh scenes, rewards, observations, FIFO, camera actions | **PASS** in bounded PPO18/PPO36 evidence |
| Complete state restore | **PASS** for CPU live 18→36 and deterministic fixtures |
| Latest cleanup and checkpoint-order fixes | **CPU-VERIFIED**; executed after the saved PPO18/36 source snapshots |
| Frozen BN option | **OFFLINE-VERIFIED only**; normal BN remains default |
| Historical 60-layout results | **PRESERVED**, not a fresh-scene control |
| SCC CUDA18→36 on finalized source | **NOT YET VERIFIED** |
| Full 5,004-decision V3 learning | **NOT YET VERIFIED** |
| C/D multi-task PPO and E three-task-reward PPO | **DEFERRED / NOT IMPLEMENTED end-to-end** |
| Selected-rig and untouched TEST benchmarks | **NOT YET COMPLETED** |
| V3 GitHub branch publication | **PENDING** final staging/commit/push |

---

## 14. Source references

### 14.1 External primary sources

| ID | Reference | How used |
|---|---|---|
| **[D1]** | [Klinghoffer et al., “DISeR: Designing Imaging Systems with Reinforcement Learning,” ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Klinghoffer_DISeR_Designing_Imaging_Systems_with_Reinforcement_Learning_ICCV_2023_paper.pdf) | Co-design methodology, AV experiment B/C, camera space, 25k pretraining, Table 1 and per-rig evaluation |
| **[D2]** | [Pinned authors' `av_rig_design/env.py`](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/env.py) | Fresh capture on nonempty rig, six-observation FIFO, two epochs, released last-sample gradient bug, placement gate |
| **[D3]** | [Pinned authors' `sim_nuscenes.py`](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/src/sim_nuscenes.py) | Randomized ego/NPC/weather, Autopilot registration, unbounded ego retry, broad rollout retry |
| **[D4]** | [Pinned authors' `src/tools.py`](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/src/tools.py) | Released NPC vehicle placement and `set_autopilot` |
| **[D5]** | [Pinned upstream repository root](https://github.com/tzofi/diser/tree/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655) | Source release identity and original reference implementation |
| **[D6]** | [Official DISeR supplementary material, §§2–2.3](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Klinghoffer_DISeR_Designing_Imaging_ICCV_2023_supplemental.pdf) | PPO hyperparameters, parallel processes, episode-buffer description and optimizer terminology |
| **[D7]** | [Pinned released execution configuration](https://github.com/tzofi/diser/blob/a49fe9c0f42eb613f27eec0b91fe86dbf1b05655/av_rig_design/configs/expt.yaml) | `TEST_MODE=3`, two workers and 100,000-step search budget |

### 14.2 Project primary evidence and availability

| ID | Evidence path relative to repository | Availability | Supports |
|---|---|---|---|
| **[M1]** | [outputs/mucar_v1/05-ppo/README.md](../../outputs/mucar_v1/05-ppo/README.md) and [outputs/ppo_diagnostics/README.md](../../outputs/ppo_diagnostics/README.md) | Tracked repository files | Original PPO memorization and experiment lineage |
| **[M2]** | [outputs/vehicle_bank/scc-job-9143720/README.md](../../outputs/vehicle_bank/scc-job-9143720/README.md) | Tracked repository files | Completed 60-layout baseline and fixed-rig development scores |
| **[M3]** | `outputs/archive/runs/camera_design/mucar_v3_two_capture.57rqigfb/` | Ignored local archive; provision separately | Successful same-rig, different-scene RGB/BEV checks |
| **[M4]** | `outputs/archive/runs/camera_design/mucar_v3_ppo18_retry.jww7zp26/` | Ignored local archive; provision separately | V3 normal-BN PPO18 and decision-18 checkpoint |
| **[M5]** | `outputs/archive/runs/camera_design/mucar_v3_ppo36_recovery.cMt2V9Qb/` | Ignored local archive; provision separately | Live decision-18 to decision-36 recovery |
| **[M6]** | `outputs/archive/runs/diagnostics/v3-stability-review-20261213/` | Ignored local archive; provision separately | Placement-gate distribution, frozen fixed-input PM comparisons |
| **[M7]** | `outputs/archive/runs/diagnostics/v3-pm-weight-bn-ablation-20261213/` | Ignored local archive; provision separately | Factorial PM-parameter vs BN-buffer attribution |
| **[M8]** | `outputs/archive/runs/diagnostics/v3-frozen-bn-offline-20261213/` | Ignored local archive; provision separately | Matched 12-TRAIN-case, 24-update BN comparison |
| **[M9]** | `outputs/archive/runs/diagnostics/v3-spawn-admission.ern96q5b/` | Ignored local archive; provision separately | Live spawn-retry/scene-diversity diagnostic (12 allowed attempts in this diagnostic) |
| **[M10]** | `outputs/archive/provenance/20261212-output-migration/` | Ignored local archive; provision separately | Verified historical outputs migration and hashes |
| **[M11]** | `outputs/archive/runs/diagnostics/v3-carla-renderthread-20261213-1218/` | Ignored local archive; provision separately | Host OOM and sequential CARLA readiness evidence |
| **[M12]** | [av_rig_design/pipeline/README.md](../../av_rig_design/pipeline/README.md) and [scripts/scc_mucar_v3.sh](../../scripts/scc_mucar_v3.sh) | Tracked repository files | Up-to-date canonical commands and SCC packaging contract |

**Portability warning:** M1, M2 and M12 are tracked source/compact-result references. M3–M11 are ignored local archive content. They are pointers for users who have the original research data, **not links guaranteed to resolve after a Git clone**. If the teammate needs evidence, share a reviewed compact result summary or a verified asset bundle separately.

---

> **Final principle:** Implement the smallest documented scientific change necessary for the intended experiment. Keep the underlying MuCaR architecture and historical protocols intact. Distinguish **implemented**, **bounded-verified**, **historical**, and **unvalidated** functionality. Record external assets, source identity, training budgets, and evaluation splits before interpreting results.
