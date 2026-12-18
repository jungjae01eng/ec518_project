# Six-camera CARLA collection for Stage 1

The supervised vehicle and lane-marking experiment combines 25,000 TRAIN trajectories from collection B with 5,000 from collection C. The development set is the frozen 1,189-record prefix of B VAL. See [dataset preparation](../datasets/README.md) for the exact input manifests and validation snapshot. Reuse those artifacts for the reported experiments.

## Historical source compatibility

The original collectors pin the acquisition plan and 15 source and calibration files. Both protocol checks pass in the indicated Git revisions. Later simulator and loader changes cause both checks to reject the current checkout. Keep the original pins when resuming or verifying a recorded experiment.

| Collection | Source | Plan | Protocol SHA-256 |
| --- | --- | --- | --- |
| B | `583f017` | [25k](../av_rig_design/configs/diser_random_six_collection_v2.yaml) | `9316fff8db0d904ba65e4f28960156eafa0a1199dcb4c561f9929ba1685598c4` |
| C | `31ff3a9` | [5k](../av_rig_design/configs/diser_random_six_additional5k_v2.yaml) | `3f1d4bb137fcab96127c0290750b59c7aa90751dc3832048c679e24f4ecd6b3a` |

A new collection reproduces the sampling procedure. CARLA may render different pixels, IDs, or timestamps. The [Stage 1 loader](../av_rig_design/cross_view_transformers/cross_view_transformer/data/stage1_bc.py) will reject a different manifest or sample digest. Keep newly captured data separate.

## Recollecting the cohorts

Start at the repository root with the [project environment](../README.md) activated, a full Git history and the Linux CARLA 0.9.15 installation. The commands extract the two acquisition revisions without switching branches. Keep both directories for later recovery. Use absolute paths for the simulator and collection roots.

```bash
export CARLA_ROOT="${CARLA_ROOT:-$PWD/assets/carla/0.9.15}"
export B_NEW="$PWD/datasets/recollected_B"
export C_NEW="$PWD/datasets/recollected_C"
export B_CODE="$(mktemp -d)"
export C_CODE="$(mktemp -d)"
git archive 583f017 av_rig_design | tar -x -C "$B_CODE"
git archive 31ff3a9 av_rig_design | tar -x -C "$C_CODE"
(cd "$B_CODE" && python -B -c 'from av_rig_design.data_collection import diser_25k_launcher as l; l.checked_protocol()')
(cd "$C_CODE" && python -B -c 'from av_rig_design.data_collection import diser_25k_launcher as l; l.checked_protocol(l.ADDITIONAL_CONFIG)')
```

Run these long captures **serially** after both checks succeed. Allow hundreds of GiB of free storage. The foreground collector owns the CARLA process, RPC ports 2076–2078 and Traffic Manager port 8176. It checks the saved trial, actor cleanup and frame alignment before publishing each sample.

```bash
(
  set -e
  cd "$B_CODE"
  export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
  plan=av_rig_design/configs/diser_random_six_collection_v2.yaml
  python -B -m av_rig_design.data_collection.diser_dataset --new \
    --config "$plan" --server-root "$CARLA_ROOT" --output "$B_NEW" --split train
  python -B -m av_rig_design.data_collection.diser_dataset --resume \
    --config "$plan" --server-root "$CARLA_ROOT" --output "$B_NEW" --split val --trial-limit 1189
  cd "$C_CODE"
  export PYTHONPATH="$PWD:$PWD/av_rig_design/cross_view_transformers"
  python -B -m av_rig_design.data_collection.diser_dataset --new \
    --config av_rig_design/configs/diser_random_six_additional5k_v2.yaml \
    --server-root "$CARLA_ROOT" --output "$C_NEW" --split train
)
```

Use `--resume` after an interrupted run with the same revision, plan, split and output. The trial limit counts **additional** trajectories. Subtract any committed B VAL records from 1,189 before resuming. Retain the original 1,500 VAL target and `collecting` status. C VAL remains empty.

After stopping all writers, verify each raw directory. The verifier reads its saved protocol and all trial receipts. Check the printed counts even when the command succeeds because partial prefixes are valid.

```bash
python -B -m av_rig_design.data_collection.diser_dataset --verify --output "$B_NEW"
python -B -m av_rig_design.data_collection.diser_dataset --verify --output "$C_NEW"
```

The detached TRAIN launcher additionally requires `tmux`, checks ownership and disk capacity and performs bounded recovery for confirmed capture-time simulator crashes. Its original 25k shell wrappers expect a local `.venv`. The foreground commands above use the active interpreter and require manual recovery.

## Sampling and labels

| Property | Collection contract |
| --- | --- |
| Map and seed | B TRAIN uses Town03_Opt seeds 42–25,041. C TRAIN continues with 25,042–30,041 and sample offset 25,000. B VAL uses Town05_Opt beginning at 1,000,042. |
| Scene | Random road waypoint and weather, ego Autopilot, two requested nearby NPCs and natural signal phases. |
| Timing | 150 synchronous ticks at 0.05 s per trajectory. The single retained frame is loop step 50, snapshot tick 51. |
| Cameras | Six independent uniform mounts at 400 × 224. In metres, x ±2.090605, y ±0.997059 and z 1.385296–1.885296. Pitch ±20°, yaw ±180°, roll 0° and horizontal FoV 50–120°. |
| Vehicle | `bev` contains the non-ego NPC footprints. `bev_released` only records the legacy rasterizer comparison. |
| Lane markings | Depth-supported painted lines and buffered non-road ground negatives. Cells outside `lane_valid` are unknown. |
| Traffic signals | Governing-state eligibility and visibility are recorded independently. Signal visibility and class do not determine admission. |

Stored RGB views, intrinsics and extrinsics share the same order. Teacher RGB, semantic and depth arrays are supervision evidence. The final two-task model uses RGB and calibration alone. The six random mounts reconstruct the DISeR design bounds. Its public disk scraper sampled a catalog, so these cohorts do not establish identical reproduction of the original data.

## Previous protocols

The retired catalog run and randomized v1 pilot saved ten frames per trajectory. The 10k TRAIN prefix, separate 100-scene validation sample and earlier frozen 4,500-record run belong to historical experiments. None adds records to B+C.
