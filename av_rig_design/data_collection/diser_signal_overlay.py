"""Derive immutable pre-fork signal annotations from a hash-pinned v1 TRAIN manifest."""
import argparse
from collections import Counter
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from av_rig_design.data_collection import diser_annotations
from av_rig_design.data_collection.diser_capture import _path_from_snapshot
from av_rig_design.data_collection.six_view_format import CAMERA_NAMES
from av_rig_design.simulation import labels


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _checked_bytes(path, expected):
    raw = path.read_bytes()
    if _digest(raw) != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')
    return raw


def _publish(path, data):
    """Make the completed file visible atomically and refuse to replace existing bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != data:
                raise FileExistsError(f'Refusing to replace existing derived labels: {path}')
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _signal(observation, *, pre_fork):
    # The original teacher and all lane targets stay in the source. Only the signal is re-decoded.
    arrays, annotation = diser_annotations.annotate_observation(observation, pre_fork=pre_fork)
    return dict(state=int(arrays['signal_state']), eligible=bool(arrays['signal_eligible']),
                association=annotation['signal'])


def _derive_row(split_dir, row, config_hash, map_hash, road_map):
    import carla  # Only Location/Transform and the local OpenDRIVE map are used here.

    path = split_dir / row['path']
    if path.is_symlink() or split_dir not in path.resolve(strict=True).parents:
        raise ValueError(f'Sample escapes its split directory: {path}')
    raw = _checked_bytes(path, row['sha256'])
    with np.load(io.BytesIO(raw), allow_pickle=False) as sample:
        meta = json.loads(str(sample['metadata_json']))
        frame = int(sample['snapshot_frame'])
        if (str(sample['config_sha256']) != config_hash or row['sample_id'] != str(sample['sample_id'])
                or row['index'] != int(sample['sample_index']) or meta['sample_id'] != row['sample_id']
                or frame != row['snapshot_frame'] or meta['annotations']['frame'] != frame
                or meta['opendrive_sha256'] != map_hash or tuple(sample['camera_names']) != CAMERA_NAMES):
            raise ValueError(f'Source sample identity, geometry or frame differs: {path}')
        ego = sample['ego_world_pose_carla']
        auxiliary = dict(meta['auxiliary_evidence'])
        auxiliary.pop('teacher', None)
        for key in ('rig_semantic', 'rig_depth_m', 'rig_annotation_frame_ids'):
            if key in sample:
                auxiliary[key] = sample[key]
        observation = dict(frame=frame, ego_world_pose_carla=ego, image=sample['image'],
                           intrinsics=sample['intrinsics'], extrinsics=sample['extrinsics'], auxiliary=auxiliary)
        saved = dict(state=int(sample['signal_state']), eligible=bool(sample['signal_eligible']),
                     association=meta['annotations']['signal'])
    if _signal(observation, pre_fork=False) != saved:
        raise ValueError(f'Original governing signal or per-view visibility did not replay: {path}')

    # V1 stored neither the road station nor the reason the walk ended. Recover both only if
    # every previously recorded lane, XYZ position, forward distance and completeness flag agrees.
    pose = carla.Transform(carla.Location(*map(float, ego[:3, 3])))
    points, complete, reason = _path_from_snapshot(road_map, pose, with_end_reason=True)
    recorded_fields = [{k: v for k, v in point.items() if k != 's_m'} for point in points]
    if recorded_fields != auxiliary['ego_path'] or complete != auxiliary['path_complete']:
        raise ValueError(f'Offline map traversal differs from the recorded prefix: {path}')
    auxiliary.update(ego_path=points, path_end_reason=reason)
    updated = _signal(observation, pre_fork=True)
    if updated != saved and (saved['association']['status'] != 'unresolved'
                             or updated['association']['reason'] != 'unique_stop_before_fork'):
        raise ValueError(f'Unexpected change outside the pre-fork rule: {path}')
    return dict(sample_id=row['sample_id'], sample_index=row['index'], trial=row['trial'],
                scene_seed=row['scene_seed'], snapshot_frame=frame, path=row['path'], source_sha256=row['sha256'],
                path_end_reason=reason, original_state=saved['state'], original_eligible=saved['eligible'],
                original_status=saved['association']['status'], signal_state=updated['state'],
                signal_eligible=updated['eligible'], signal=updated['association'])


def write_overlay(dataset, opendrive, output, *, manifest_sha256, protocol_sha256):
    import carla

    dataset = Path(dataset).resolve(strict=True)
    output = Path(output).absolute()
    if dataset == output.resolve() or dataset in output.resolve().parents:
        raise ValueError('Derived annotations must be stored outside the source dataset')
    split_dir = dataset / 'train'
    protocol_path, manifest_path = dataset / 'protocol.json', split_dir / 'manifest.json'
    protocol = json.loads(_checked_bytes(protocol_path, protocol_sha256))
    manifest = json.loads(_checked_bytes(manifest_path, manifest_sha256))
    config_hash = _digest(json.dumps(protocol, sort_keys=True, allow_nan=False).encode())
    if (protocol['task'] != 'ec518_diser_six_v1' or protocol['plan']['profile'] != 'diser_six_collection_v1'
            or manifest['config_sha256'] != config_hash or manifest['task'] != protocol['task']
            or manifest['split'] != 'train' or manifest['map_name'] != protocol['plan']['splits']['train']['town']
            or tuple(manifest['camera_names']) != CAMERA_NAMES):
        raise ValueError('Expected the pinned six-camera reference collection and TRAIN manifest')
    map_bytes = Path(opendrive).read_bytes()
    map_hash = _digest(map_bytes)
    road_map = carla.Map(manifest['map_name'], map_bytes.decode())
    records = []
    for index, row in enumerate(manifest['samples']):
        if row['index'] != index or row['sample_id'] != f'train-{index:07d}':
            raise ValueError('Unexpected sample identity or row order')
        records.append(_derive_row(split_dir, row, config_hash, map_hash, road_map))
    before = Counter(r['original_state'] for r in records if r['original_eligible'])
    after = Counter(r['signal_state'] for r in records if r['signal_eligible'])
    result = dict(annotation_version=2, rule='unique_stop_on_observed_lane_before_fork', scope='signal only',
                  split='train', map_name=manifest['map_name'], camera_names=list(CAMERA_NAMES),
                  source_manifest_sha256=manifest_sha256, source_protocol_sha256=protocol_sha256,
                  source_config_sha256=config_hash, opendrive_sha256=map_hash,
                  implementation_sha256={
                      'diser_annotations.py': _digest(Path(diser_annotations.__file__).read_bytes()),
                      'simulation/labels.py': _digest(Path(labels.__file__).read_bytes()),
                      'path_from_snapshot': _digest(inspect.getsource(_path_from_snapshot).encode()),
                      'derivation': _digest(Path(__file__).read_bytes())},
                  record_count=len(records), original_eligible=sum(before.values()),
                  derived_eligible=sum(after.values()),
                  class_counts={name:dict(original=before[state], derived=after[state])
                                for state,name in enumerate(('red','yellow','green'))},
                  records=records)
    _checked_bytes(protocol_path, protocol_sha256)
    _checked_bytes(manifest_path, manifest_sha256)
    _publish(output, (json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + '\n').encode())
    return {k:result[k] for k in ('record_count','original_eligible','derived_eligible','class_counts')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--opendrive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='A new standalone signal-label JSON file')
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--protocol-sha256', required=True)
    print(json.dumps(write_overlay(**vars(parser.parse_args())), sort_keys=True))


if __name__ == '__main__':
    main()
