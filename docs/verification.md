# Pipeline verification

Verification date is 2026-11-17 in `America/New_York`. Review began at master `d50365de029c5c37e41db523d66e29711c77aa1a`, with the existing staged, unstaged and untracked restructuring work preserved.

## Evidence and limits

| Area | Verified evidence | Limit |
| --- | --- | --- |
| Imports, interfaces and configuration | Fresh-process imports, native Stage 1/2 resolution, A/B profiles, public CLI and category fixtures | A new Conda environment was not created |
| Geometry and labels | Exact-frame/calibration regressions, four physical-formula mounts within `1.83e-7`, and 23 packaged asset hashes | These do not independently certify every semantic annotation |
| Existing datasets | Fresh SHA-256 and inventory checks for 26,000 vehicle, 8,153 production three-task and 10 retained v2 samples | Production TRAIN is still incomplete |
| Real GPU PM | Actual TRAIN camera and public vehicle initializer, bitwise retained vehicle/center outputs, three finite losses and nonzero branch/shared gradients | No optimizer step, useful accuracy or native GPU save/resume qualification |
| CUDA decoder | Existing opt-in operator test passed | Strict CUDA bilinear backward remains unsupported in this pinned Torch version |
| Native continuation | Valid and attested CPU restoration, reordered/corrupt optimizer rejection, near-final and uninterrupted/resumed fixture checks | Automatic native RNG replay and exact multiworker mid-epoch replay remain unqualified |
| Shared PPO/PM | All A/B objectives, paired state and fixed-batch continuation verified with bounded CPU fixtures | No long PPO search, convergence or final optimized-rig result |
| Reference evaluation | Frozen matched fixed/random/supplied-rig DV APIs and pooled metrics | Equal adaptation is a declaration requiring separate evidence, and final held-out TEST is pending |
| Live collection | Two TRAIN samples across fresh and resumed managed invocations, seven RGB images, unchanged first-sample hash and verified world/resource cleanup | One town, two cases and no active-crash retry cannot certify long-run reliability |

The pre-review baseline was **290 tests, 289 passed and one optional CUDA skip**. The final suite passed **292 tests, 291 passed and one optional CUDA skip**. The two additions cover boolean panel-size rejection without state mutation and read-only README diagram consistency. No existing regression test was removed.

| Independent category run | Result |
| --- | --- |
| Perception | 68 tests, one optional CUDA skip |
| Camera design | 5 passed |
| Simulation | 59 passed |
| Data collection | 85 passed |
| Pipeline | 52 passed |
| Evaluation | 9 passed |

The remaining 14 tests cover root architecture, compatibility and output contracts. Python, YAML and shell syntax checks passed, all checked project-owned relative Markdown links resolved, and all seven architecture blocks matched their shared source. Mermaid semantics were reviewed against source, but a graphical GitHub rendering was not tested locally.

## Live scratch check

Only a new scratch dataset was used, with RPC ports 2450–2452. The normal plan validator rejected an initial 2/1/1 target proposal before any server or dataset started, so valid 10/10/10 metadata was used with cumulative manager limits 1 then 2.

Exactly two TRAIN samples were captured, with seeds 42 and 43 and four/three cameras. No VAL or TEST sample was captured. Public initialization and partial-resume admission were used between the existing manager calls, and the offline verifier correctly reported a valid partial TRAIN split at 2/10.

Both workers exited 0 and both captures had `native_died=false`. Cleanup confirmed no owned actors, no frozen lights and an asynchronous world. **Both native servers still SIGSEGV'd after the owned stop request**, with `VulkanRHI::FMemoryManager::DumpMemory` at the top of the teardown stack.

The manager joined the processes and cleared the active episodes. This is a real unresolved native shutdown fault, even though persistence, partial resume and owned resource release passed. The historical active-capture RHI crash also remains unexplained, and no live retry of that failure class occurred in this probe.

## Existing collection readiness

| Production field | Verified state |
| --- | --- |
| TRAIN | 5,153 / 25,000, with 19,847 remaining |
| Validation / TEST | 1,500 / 1,500 each |
| Next sample / scene seed | `train-0005153` / `5195` |
| Next approach / signal / cameras | `655:1:0:-1` / red / two |
| Recovery | Inactive and unblocked, one native failure, one controlled termination, `2528:1` |

Saved-plan, review, catalog, manifest and recovery admission passed without taking a production lease. The live probe preserved 8,387 canonical records, 8,153 NPZ stat records, 191 non-NPZ hashes and all filenames. The recovery bytes and failure counters were unchanged.

**Data-safety and bounded resume checks pass. Unattended native reliability is not certified.** Any approved overnight run should use the existing managed recovery mechanism and retain its failure budgets and logs. The two-sample probe does not establish that the remaining collection will finish overnight.

No production collection was started. CARLA workers, scratch endpoints and GPU compute resources were released after verification. Recheck resources immediately before an approved launch.

## Reproduce software checks

From the repository root after environment setup:

```bash
OMP_NUM_THREADS=2 EC518_RUN_CUDA_TESTS=0 CUDA_VISIBLE_DEVICES='' \
  python -B -m unittest discover -s tests -v
python -B docs/update_architecture.py --check
```

Native `--cfg job --resolve`, collection `--initialize-only`/`--status` and profile description commands are inspection. Actual capture, `--execute`, training commands and opt-in CUDA tests require allocated resources.

The local detailed receipts are under `/tmp/ec518-final-review-x7lzaeyi/`, `/tmp/ec518-precommit-perception-2ji1mabm/` and `/tmp/ec518-precommit-sim-environment-w4fy6_t8/`. These are temporary execution records, not published datasets or final experimental results. Existing selected research evidence was not removed or rewritten.

## Working-tree preservation

All 67,475 recorded protected entries retained their file identity, size, timestamps, links and recorded metadata hashes. The full payload scan independently checked all 34,163 canonical NPZ hashes. Dataset documentation was the only permitted change under `datasets/`.

HEAD stayed unchanged. During the review, 45 staged entries changed independently of the lead and agent commands. Of these, 44 matched recorded initial working-file hashes and one dataset README had no initial source-hash record. The current index was preserved, rather than replaced with the earlier snapshot. No agent staged, committed, reset or pushed anything. New documentation and follow-up fixes still require the user's final staging review.
