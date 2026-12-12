# V1 signal evaluation and fine-tuning

The 10k training split contained **744 eligible signal cases**. Its native 100-scene validation split contained **zero**. Job 9052088 built an auxiliary evaluation pool of **1,147 eligible cases** from the Town03 25k training collection after excluding the 10k training IDs and seeds. The pool had 825 red, 182 yellow and 140 green signals. It supports a development comparison. Intersection-disjoint signal generalization remains unverified. [Jobs and pool evidence](jobs.csv)

Job 9052350 evaluated Stage 2 checkpoints from steps 1,000, 22,000 and 25,000. All three predicted red on every case, yielding **71.93% raw accuracy and 33.33% balanced accuracy**. Job 9062482 then trained only the signal head from step 25,000. Of five epochs, epoch 4 attained the highest balanced accuracy at **33.53%**. Its red, yellow and green recalls were **93.33%, 4.40% and 2.86%**, respectively. [Pre-fine-tuning confusion matrices](scc-job-9052350-signal-evaluation.json) · [Fine-tuning history](scc-job-9062482-finetune.json)

The selected `best_signal.ckpt` initialized the teammate's PPO perception model. The lineage file gives both checkpoint content hashes and the fine-tuning optimizer settings. [Checkpoint lineage](checkpoint_lineage.json)
