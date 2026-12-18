# Corrected vehicle-only PPO

| Attempt | Outcome | Evidence |
|---|---|---|
| Desktop development through decision 36 | Completed. Used six TRAIN layouts and three design-validation layouts. The perception optimizer reached its 108-update budget on decision 23. | [Smoke run](01-smoke36/README.md) |
| SCC 9141097, first long-bank preflight | Failed before a step-18 checkpoint. Both rendered RGB probes passed. During TRAIN replay, CARLA rejected the ego spawn at its recorded pose with a collision. The scheduler reported application exit status 1. | Operator's SCC job and PPO log excerpts, Dec 7. The failing call was `vehicle_bank.render_entry`. |
| SCC 9143458, corrected long-bank preflight | Passed. Two RGB probes succeeded, step 18 saved at 90 PM updates, and a fresh process restored it and reached decision 36 at 174 cumulative PM updates. | [Checkpoint inventory](scc-job-9143720/checkpoints.csv) · [First two rollouts](scc-job-9143720/rollouts.csv). The original pass receipt is in `outputs/archive/scc/scc-job-9143720/job-9143458/preflight-passed.json` in the external archive. |
| SCC 9143720, full run | Resumed the corrected SCC preflight and reached step 5,004. The bank contained 60 TRAIN, three design-validation and nine additional analysis layouts. | [Final report and curves](scc-job-9143720/README.md) |

The desktop smoke run and the SCC long-bank run have separate training histories and optimizer schedules. The production checkpoint chain starts with job 9143458.

During long-bank acquisition, the first capture of analysis-validation layout 006 was quarantined after the image-quality check rejected a dark view. A fresh capture supplied the accepted record. The bank retains the previous partial manifest, the quarantined capture, and the accepted capture with separate hashes. Its origin matches the `08:41:45` smoke bank. The final receipt records 72 distinct vehicle masks across the three partitions. [Long-bank provenance](long-bank-acquisition.json)

All 276 files in the first SCC source manifest and all 277 in the corrected deployment verified. The corrected source changed `pipeline/experiment.py` and added `simulation/vehicle_bank_replay.py` under `av_rig_design/`. The deployment lineage records both manifests, the donor and backbone hashes, and the preflight and production evidence. [Deployment and job lineage](deployment-lineage.json)
