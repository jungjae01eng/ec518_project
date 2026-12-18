# Historical finite-bank PPO

[Job 9143720](../outputs/vehicle_bank/scc-job-9143720/README.md) completed the vehicle-only 5,004-decision run on 60 TRAIN layouts. The final state had 29,526 perception updates. Both simulators faulted during shutdown after checkpoint verification. This experiment predates the fresh-scene two-task comparison.

## Reconstruct the deployment source

The [archived manifest](../archive/vehicle_bank/SOURCE_SHA256SUMS) has SHA-256 `7c25607deb6d6befdeb289ac01da7bb7dadfb095644e254f4049ad065ab2f9be`. Its 277 entries include five generated CVT package metadata files and the original Vulkan selector. Reconstruct them from the exact revision in a new directory.

```bash
DEPLOY=$(mktemp -d)
git archive 357b944212c87bc64db3414c4f7eb1f21f49b30f | tar -x -C "$DEPLOY"
cmp archive/vehicle_bank/SOURCE_SHA256SUMS "$DEPLOY/SOURCE_SHA256SUMS"
(cd "$DEPLOY" && sha256sum --quiet -c SOURCE_SHA256SUMS)
```

The original source snapshot, pretrained vehicle checkpoint, 60-layout bank, nine extra development layouts and paired preflight checkpoint at decision 36 are required for an exact continuation. The source archive supplies only the code. [Deployment lineage](../outputs/vehicle_bank/deployment-lineage.json) and [acquisition evidence](../outputs/vehicle_bank/long-bank-acquisition.json) distinguish the corrected replay from the earlier failed preflight.

The scheduler launcher accepts `preflight` or `train` and checks the deployment and device identities. The original operational instructions are retained in Git for use with those external inputs. Read them as a historical transcript, including the old host-specific variables.

```bash
git show 3cd6d7c:docs/vehicle_bank_long_scc.md
```

The [current runner](../av_rig_design/pipeline/README.md) uses different scenes, donors and update rules.
