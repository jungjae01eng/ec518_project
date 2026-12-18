# Historical two-workstation PPO

This experiment separated CARLA rendering from the learner. It used a previous Stage 1 and Stage 2 pair, canonical actor replay, separate training and design-validation captures, and a maximum of 18 decisions. The [final study](research/diser_vs_mucar_v3_ppo.md) uses fresh TRAIN rewards and a different perception model.

The [attempt record](../outputs/ppo_diagnostics/05-distributed-attempts.json) documents the preflight and callback failure. Matching only scene seeds did not recover original NPC geometry. Replaying the original blueprints, colors and poses passed the six prescribed captures. Later operator output reported an 18-decision retry. These records do not support a long-run comparison.

## Reproduction inputs

The [distributed launcher](../scripts/distributed_ppo.sh) uses a workspace with `INPUT_SHA256SUMS`, `assets/checkpoints/{stage1,stage2}.ckpt`, `inputs/scenes/`, `inputs/panels.json` and `inputs/canonical_original/`. Supply the original bundle separately on both machines. Run from the repository root with the same source revision and environment. The server machine owns CARLA 0.9.15 on ports 2050–2052 and 2060–2062. Use a trusted network and set `CARLA_HOST` on the learner.

```bash
# Both machines, with WORK pointing to their respective copy of the bundle
export EC518_PYTHON="$(command -v python)"
: "${WORK:?Set the absolute workspace directory}"
(cd "$WORK" && sha256sum -c INPUT_SHA256SUMS)
mkdir -p outputs/archive/runs/camera_design
ATTEMPT=$(mktemp -d "$PWD/outputs/archive/runs/camera_design/distributed.XXXXXXXX")
```

```bash
# Server machine, keep this process open
bash scripts/distributed_ppo.sh servers --workspace "$WORK" --output "$ATTEMPT/servers" \
  --carla-root "$PWD/assets/carla/0.9.15"
```

```bash
# Learner machine, in order
: "${CARLA_HOST:?Set the address of the allocated simulator}"
(
  set -e
  for action in prepare check preflight; do
    CUDA_VISIBLE_DEVICES='' bash scripts/distributed_ppo.sh "$action" \
      --workspace "$WORK" --output "$ATTEMPT/$action" --host "$CARLA_HOST"
  done
)
```

Only after successful preflight, the original GPU command is `bash scripts/distributed_ppo.sh learn --workspace "$WORK" --output "$ATTEMPT/learn" --host "$CARLA_HOST"`. The original network and scheduler investigation is available through `git show 3cd6d7c:docs/distributed_ppo.md`.
