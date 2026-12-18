# V1 Stage 2 · vehicle, lane and signal training

Job **9035149** started from the selected V1 Stage 1 vehicle checkpoint and trained on the six-camera 10k data for five epochs. The supervised loss weights were 1.0 for vehicles, 0.01 for lanes and 0.001 for signals. At step 25,000, the native validation vehicle IoU was **42.05%** and the lane IoU was **54.08%**, both at threshold 0.4. The archived curve has one row per 1,000 updates. [Per-window metrics](scc-job-9035149-metrics.csv) · [Loss figure](scc-job-9035149-loss.png) · [Settings by job](settings_by_job.json)

The job history includes three failed attempts, a two-update smoke test and a one-epoch trial. Job 9034248 reached its last epoch and wrote its step-5,000 checkpoint. The source for that status is the training log. [All six jobs and recorded outcomes](jobs.csv)

The native validation split had zero eligible signals for measuring signal-state accuracy. The separate signal evaluation used a larger pool. [Signal checkpoint and evaluation](../04-signal-finetune/README.md)
