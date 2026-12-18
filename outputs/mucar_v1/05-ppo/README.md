# V1 PPO · optional placement and fixed six

The teammate's optional-placement search and fixed-six PPO run used vehicle/lane reward with weights 0.5/0.5 and signal reward weight 0. Their perception initializer was `best_signal.ckpt`. The camera policy used the Stage 1 vehicle checkpoint as its initializer. The canonical panels repeat signal states within each vehicle layout. Their IoU and rewards measure design-validation performance during PPO.

| Camera condition | Last completed decision in snapshot | Cameras in last 18 decisions | Vehicle IoU | Lane IoU | Mean reward |
| --- | ---: | --- | ---: | ---: | ---: |
| Optional placement | 5,004 | One camera in all 18 | 2.91% | 29.88% | 0.1639 |
| Fixed six | 24,732 | Six cameras in all 18 | 2.98% | 27.47% | 0.1522 |

Scores are means over each run's last 18 decisions. The runs had different search budgets and adapted their own perception weights. Camera count alone cannot explain the score difference.

- **Optional placement.** The full curve covers 278 rollouts. Camera counts were reconstructed from all 5,004 physical-rig records in the checkpoint ancestry, truncating each parent ledger at the actual resume point. `camera_placement_rate` in the author's curve is the fraction of decisions with a nonempty rig. [Metrics](optional-through-5004.csv) · [Camera counts and episode endpoints](optional-camera-counts.csv) · [Figure](optional-through-5004.png)
- **Fixed six.** The saved profiles specify six fixed poses and fields of view. The full curve covers 1,374 rollouts. The next attempted segment targeted step 24,840 and has an incomplete marker and zero saved decisions. [Metrics including pooled counts](fixed-six-through-24732.csv) · [Figure](fixed-six-through-24732.png)
- **Run history.** Of 262 segment receipts, 249 have a bounded completion summary and 13 have an incomplete marker. Many segments are successive resumes of the same search. Each row names its run, resume parent, protocol, ledger span and most recent paired-checkpoint hashes when available. [Segment index](segments.csv) · [Recorded configuration groups](protocols.json)
- **Other attempts.** The archive contains 17 settings files with no corresponding run receipt, launcher and scheduler logs showing startup successes and failures, and three standalone simulator probes. Five recovery directory entries were inaccessible during transfer. Their contents and outcomes are unknown. [Unmatched settings](settings_without_receipts.csv) · [Launcher evidence](launcher_evidence.csv) · [Simulator probes](simulator_probes.csv)

The source paths in the catalogs are relative to the teammate's SCC project snapshot. The source snapshot recorded commit `f01397e5ea501b5986340fdcd6132c137a5c3886` with local modifications. Use the protocol and input hashes from each saved run receipt when attributing results.
