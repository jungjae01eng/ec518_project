"""Select the Town03 recognition panel from the saved v2 production audit."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from xml.etree import ElementTree

import numpy as np
from av_rig_design.data_collection import diser_dataset as native

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'outputs/archive/collaboration/20261204_203101_yjpark86.DaFWAC'
PROBE = ROOT / 'outputs/archive/runs/diagnostics/20261202_town03-signal-crop-probe'
PROTOCOL = ROOT / 'outputs/archive/runs/diagnostics/20261121_133742_diser-one-frame-validation/expected-production-protocol.json'
MAP = ROOT / 'assets/carla/0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive/Town03_Opt.xodr'
COLORS = ('red', 'yellow', 'green')


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def shortlist(absence_candidates):
    """Round-robin across junctions within color. Never use saved predictions."""
    eligible = {r['sample_id']: r for r in read_csv(
        ARCHIVE / 'project/outputs/signal_validation/eligible_candidates_9052088.csv')}
    buckets = defaultdict(list)
    for row in read_csv(PROBE / 'crop_predictions.csv'):
        other = eligible.get(row['sample_id'])
        if other:
            if other['color'] != row['truth']:
                raise ValueError('Archived labels disagree')
            buckets[row['truth'], row['junction']].append(row)
    rng = random.Random(2022)
    selected = {}
    for color in COLORS:
        groups = [buckets[k][:] for k in sorted(buckets) if k[0] == color]
        for group in groups:
            rng.shuffle(group)
        chosen = []
        while len(chosen) < 60:
            if not any(groups):
                raise ValueError(f'Fewer than 60 visible examples of {color}')
            chosen.extend(group.pop() for group in groups if group)
        for row in chosen[:60]:
            selected[int(row['sample_id'][6:])] = row
    # These are candidates only. The payload must prove absence and spatial group.
    pool = [i for i in range(10000, 25000) if f'train-{i:07d}' not in eligible]
    rng.shuffle(pool)
    return selected, pool[:absence_candidates]


def paths_for_transfer(indices):
    for i in indices:
        folder = f'train/trials/trial-{i:06d}'
        yield f'{folder}/trial.json'
        yield f'{folder}/train-{i:07d}.npz'


def verified_heads(signal):
    """Clipped rectangles for same-frame semantic/depth-confirmed governing heads."""
    heads = []
    for view, info in enumerate(signal.get('visibility', [])):
        if info.get('visible') is True and info.get('visibility_valid') is True:
            for h in info['heads']:
                points = np.asarray(h['projected_hull_pixels'])
                count = h['matched_semantic_depth_pixels']
                if (count > 0 and points.ndim == 2 and points.shape[1] == 2
                        and len(points) >= 3 and np.isfinite(points).all()):
                    lo = np.maximum(0, np.floor(points.min(0))).astype(int)
                    hi = np.minimum([400, 224], np.ceil(points.max(0))).astype(int)
                    if np.all(hi > lo):
                        heads.append((count, view, [int(v) for v in (*lo, *hi)]))
    return heads


def absence_junction(auxiliary, road_junctions):
    """Use the recorded forward path's actual junction, never a nearby unrelated stop."""
    path = auxiliary.get('ego_path', [])
    if (not path or not auxiliary.get('path_complete')
            or auxiliary.get('path_end_reason') != 'junction_reached'):
        return None
    group = road_junctions.get(str(path[-1]['road_id']))
    reached = {road_junctions.get(str(p['road_id'])) for p in path}
    if group is None or group == '-1' or reached - {'-1', group}:
        return None
    return group


def build_panel(root, training_manifest, n_candidates):
    if native.checksum(training_manifest) != 'c73d759df746ba676ea77fe10f75a5b24abeeaee063aee54eb0101100a2b5ac8':
        raise ValueError('Need the original manifest used by the frozen 10k model')
    used = native.read_json(training_manifest)['samples']
    used_ids = {r['sample_id'] for r in used}
    used_seeds = {r['scene_seed'] for r in used}
    if native.checksum(PROTOCOL) != 'f25d650d1008af62fff37b512172e88a92ccfd5d99934e6a2a3d019c74c0f96d':
        raise ValueError('Acquisition protocol differs from the audited v2 protocol')
    spec = native.read_json(PROTOCOL)
    steps = native.plan_steps(spec['plan'])
    audited = native.read_json(PROBE/'metrics.json')
    if native.checksum(MAP) != audited['opendrive_sha256']:
        raise ValueError('Town03 OpenDRIVE differs from the crop audit')
    membership = defaultdict(set)
    roads = ElementTree.parse(MAP).findall('road')
    road_junctions = {r.get('id'): r.get('junction') for r in roads}
    for road in roads:
        if road.get('junction') != '-1':
            for light in road.findall('signals/signal'):
                membership[light.get('id')].add(road.get('junction'))
    selected, negatives = shortlist(n_candidates)
    rows = []
    absent = 0
    for i in [*selected, *negatives]:
        if i not in selected and absent == 20:
            break
        row, = native.read_trial(root/'train', spec, 'train', i, steps, hash_files=True)
        if row['sample_id'] in used_ids or row['scene_seed'] in used_seeds:
            raise ValueError('Overlap with 10k training manifest')
        with np.load(root/'train'/row['path'], allow_pickle=False) as a:
            frame = row['snapshot_frame']
            meta = json.loads(str(a['metadata_json'].item()))
            if (meta['opendrive_sha256'] != audited['opendrive_sha256']
                    or meta['scene_seed'] != row['scene_seed'] or meta['map_name'].split('/')[-1] != 'Town03_Opt'
                    or not np.array_equal(a['rig_annotation_frame_ids'], np.full(6, frame))):
                raise ValueError(f'Wrong map, seed or annotation frames in {row["sample_id"]}')
            sig = meta['annotations']['signal']
            aux = meta['auxiliary_evidence']
            lights = aux['light_records']
            state = int(a['signal_state'])
            heads = verified_heads(sig)
            if i in selected:
                source = selected[i]
                if not (bool(a['signal_eligible']) and sig['status'] == 'unique' and sig['state_valid']
                        and sig['state_frame'] == frame and heads and state == COLORS.index(source['truth'])):
                    raise ValueError('Positive scene disagrees with audited labels')
                light, = [v for v in lights if v['id'] == sig['signal_id']]
                group, = membership[str(light['opendrive_id'])]
                if group != source['junction'] or str(light['opendrive_id']) != source['opendrive_signal_id']:
                    raise ValueError('Governing junction disagrees with crop audit')
            else:
                if not (state == -1 and not bool(a['signal_eligible']) and sig.get('status') == 'absent'
                        and sig.get('presence') is False and sig.get('presence_valid') and sig.get('path_complete')
                        and sig.get('inventory_complete')):
                    continue
                group = absence_junction(aux, road_junctions)
                if group is None:
                    continue
                absent += 1
            rows.append(dict(sample_id=row['sample_id'], scene_seed=row['scene_seed'], path=row['path'],
                             sha256=row['sha256'], junction=group, state=state, heads=heads,
                             invisible_views=[v for v, info in enumerate(sig.get('visibility', []))
                                              if info.get('visibility_valid') and info.get('visible') is False]))
    if Counter(r['state'] for r in rows) != {0:60, 1:60, 2:60, -1:20}:
        raise ValueError(f'Insufficient confirmed panel: {Counter(r["state"] for r in rows)}. '
                         'Increase --absence-candidates and stage its additional files.')
    for g in {r['junction'] for r in rows}:
        if {r['state'] for r in rows if r['junction'] != g} != {-1, 0, 1, 2}:
            raise ValueError(f'Missing training support when holding out junction {g}')
    return rows
