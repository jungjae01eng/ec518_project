"""Prepare and pin explicit static lane annotations before camera optimization.

The annotation rig fixes reference observation support. It does not claim that
the retained lane pixels were observed at a candidate camera's current frame.
No simulator is launched here, and the ordinary fresh-label provider is unchanged.
"""

from copy import deepcopy
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from numbers import Integral
from pathlib import Path
import sys

import numpy as np

from av_rig_design.simulation.labels import build_lane_bev, build_vehicle_bev, _pose


PROTOCOL = 'canonical_static_lane_v1'
ROLES = ('train', 'design_validation')
GRID = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    """Atomically update only this new artifact's preparation manifest."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    created = False
    try:
        with temporary.open('x') as stream:
            created = True
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        temporary.replace(path)
    except BaseException:
        # An existing temporary belongs to somebody else. Only remove a file
        # created by this call, and preserve the original write/replace failure.
        if created:
            try:
                temporary.unlink()
            except BaseException:
                pass
        raise


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def _build_provenance():
    """Record source/runtime evidence without importing or allocating GPU packages."""
    root = Path(__file__).resolve().parents[1]
    files = ('simulation/annotations.py', 'simulation/provider.py', 'simulation/contracts.py',
             'simulation/labels.py', 'simulation/carla.py', 'simulation/scene.py',
             'simulation/vehicle_annotation.py', 'data_collection/capture.py',
             'data_collection/collector.py', 'camera_design/space.py')
    packages = {}
    for name in ('carla', 'torch', 'numpy'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version, packages=packages,
                generator_sha256={name: _file_hash(root / name) for name in files},
                build_protocol='Two recreated fixed-rig repetitions of every R/Y/G and confirmed-absence layout',
                verification_scope='Exact target repeatability, raw regeneration, measured geometry/calibration, ROI and frame checks; not independent semantic-truth certification')


def _normalized_hashes(vehicle, lane, valid):
    """Match the runtime's final batch/channel shapes and float32/bool dtypes."""
    values = dict(vehicle_bev=np.asarray(vehicle, np.float32)[None],
                  lane_bev=np.asarray(lane, np.float32)[None], lane_valid=np.asarray(valid, bool)[None])
    if any(value.shape != (1, 1, 200, 200) for value in values.values()):
        raise ValueError('Canonical targets require one shared 200 by 200 grid')
    return {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in values.items()}


def _verify_raw(raw, metadata, spec, mask, annotation_rig):
    """Rebuild labels and verify measured sensor/frame/box lineage independently."""
    snapshot_frame, teacher_frame = np.asarray(raw['snapshot_frame']), np.asarray(raw['teacher_frame'])
    if any(value.shape != () or value.dtype != np.int64 for value in (snapshot_frame, teacher_frame)):
        raise ValueError('Annotation snapshot and teacher frames must be scalar int64 arrays')
    frame = int(snapshot_frame.item())
    count = len(annotation_rig)
    if (np.asarray(raw['image']).shape != (count, 3, 224, 400) or np.asarray(raw['image']).dtype != np.uint8
            or np.asarray(raw['intrinsics']).shape != (count, 3, 3)
            or np.asarray(raw['extrinsics']).shape != (count, 4, 4)):
        raise ValueError('Annotation RGB/calibration/frame arrays violate the sensor contract')
    for name in ('rgb_frame_ids', 'semantic_frame_ids', 'depth_frame_ids'):
        values = np.asarray(raw[name])
        if values.shape != (count,) or values.dtype != np.int64 or not (values == frame).all():
            raise ValueError('Annotation modalities do not share the admitted frame')
    if (frame < 0 or int(teacher_frame.item()) != frame
            or any(metadata.get(key) != frame for key in ('snapshot_frame', 'label_frame', 'signal_frame', 'lane_source_frame'))
            or not np.array_equal(raw['rig_configuration'], annotation_rig)):
        raise ValueError('Annotation frame or fixed rig differs from its declared capture')
    observation = metadata.get('frame_observation', {})
    world = observation.get('world_episode_id')
    if (observation.get('snapshot_frame') != frame or isinstance(world, bool)
            or not isinstance(world, (str, Integral))):
        raise ValueError('Annotation requires explicit captured-frame world identity')
    if (int(np.asarray(raw['signal_state']).item()) != spec['signal_state']
            or metadata.get('scene_seed') != spec['scene_seed'] or metadata.get('approach_id') != spec['approach_id']):
        raise ValueError('Annotation raw case differs from its fixed phase/layout specification')

    # Measured camera poses must form the same ego/world/optical coordinate chain.
    ego = _pose(raw['ego_world_pose_carla'], 'annotation ego pose')
    optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
    handedness = np.diag([1., -1., 1., 1.])
    maximum_pose_error, maximum_projection_error, projected_corners = 0., 0., 0
    boxes = np.asarray(raw['vehicle_boxes_ego_carla'], np.float64)
    if boxes.ndim != 3 or boxes.shape[1:] != (4, 8) or not np.isfinite(boxes).all():
        raise ValueError('Annotation requires finite recorded vehicle boxes')
    for index in range(count):
        relative = _pose(raw['camera_ego_poses_carla'][index], 'annotation camera ego pose')
        measured = _pose(raw['camera_world_poses_carla'][index], 'annotation camera world pose')
        pose_error = float(np.max(np.abs(ego @ relative - measured)))
        maximum_pose_error = max(maximum_pose_error, pose_error)
        expected = optical @ np.linalg.inv(relative) @ handedness
        if (pose_error > 2e-4 or not np.allclose(raw['extrinsics'][index], expected, atol=1e-5, rtol=0)):
            raise ValueError('Annotation calibration disagrees with measured camera poses')
        K = np.asarray(raw['intrinsics'][index], np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError('Invalid annotation intrinsics')
        if boxes.size:
            # Compare box projection through the saved E and the measured pose chain.
            points = boxes.transpose(1, 0, 2).reshape(4, -1)
            first = np.asarray(raw['extrinsics'][index]) @ handedness @ points
            second = optical @ np.linalg.inv(relative) @ points
            usable = (first[2] > .1) & (second[2] > .1)
            if usable.any():
                a, b = K @ first[:, usable][:3], K @ second[:, usable][:3]
                a, b = a[:2] / a[2], b[:2] / b[2]
                maximum_projection_error = max(maximum_projection_error, float(np.max(np.abs(a - b))))
                projected_corners += int(usable.sum())

    # The same reviewed ROI and unchanged raw teacher rule determine known support.
    negative = np.asarray(raw['teacher_negative_valid'])
    if negative.dtype != bool or negative.shape != (200, 200) or not np.array_equal(negative, mask):
        raise ValueError('Annotation negative support differs from its reviewed ROI')
    teacher = dict(semantic=raw['teacher_semantic_ids'], depth_m=raw['teacher_depth_m'],
                   intrinsics=raw['teacher_intrinsics'], sensor_to_world=raw['teacher_sensor_to_world'],
                   lane_negative_valid=negative, roadline_tag=metadata['roadline_tag'],
                   ground_z=metadata['teacher_ground_z'], depth_convention=metadata['teacher_depth_convention'],
                   max_ground_error_m=metadata['max_ground_error_m'])
    semantic, depth = np.asarray(teacher['semantic']), np.asarray(teacher['depth_m'])
    if (semantic.ndim != 2 or semantic.dtype != np.uint8 or depth.shape != semantic.shape
            or depth.dtype != np.float32 or not np.isfinite(depth).all() or (depth < 0).any()):
        raise ValueError('Annotation raw teacher semantic/depth arrays are invalid')
    for name, dtype in (('camera_semantic_ids', np.uint8), ('camera_depth_m', np.float32)):
        value = np.asarray(raw[name])
        if value.shape != (count, 224, 400) or value.dtype != dtype or not np.isfinite(value).all():
            raise ValueError('Annotation rig semantic/depth arrays are invalid')
    teacher.update({key: frame for key in ('frame', 'rgb_frame', 'semantic_frame', 'depth_frame')})
    lane, valid, evidence = build_lane_bev(teacher, ego, GRID)
    vehicle = build_vehicle_bev(boxes, GRID)[0]
    for name, rebuilt in (('bev', vehicle), ('lane_bev', lane[0]), ('lane_valid', valid[0])):
        if not np.array_equal(raw[name], rebuilt):
            raise ValueError('Annotation raw label does not reproduce: ' + name)
    hashes = _normalized_hashes(vehicle, lane[0], valid[0])
    return dict(frame=frame, world_episode_id=int(world) if isinstance(world, Integral) else world,
                target_sha256=hashes, ego_pose_carla=ego.tolist(), vehicle_boxes_ego_carla=boxes.tolist(),
                pose_chain_max_error=maximum_pose_error, box_projection_chain_max_error_pixels=maximum_projection_error,
                projected_box_corners=projected_corners, lane_known_cells=int(valid.sum()),
                lane_positive_cells=int(lane.sum()), paint_evidence=evidence,
                source_lane_status=metadata.get('lane_status'),
                semantic_review_scope='Existing scoped negative ROI review retained; rendered RoadLines remain a semantic proxy')


def prepare_canonical_annotations(strict_provider, output_dir, annotation_rig):
    """Verify two complete fixed-rig phase-panel repetitions, then freeze an artifact.

    The caller owns simulator allocation and cleanup. Any failed or partial build
    retains its raw evidence and INCOMPLETE marker and cannot be loaded.
    """
    provider = strict_provider
    if (getattr(provider, 'kind', None) != 'live' or provider._closed or provider._failed
            or provider._layouts or getattr(provider, 'canonical_annotations', None) is not None
            or getattr(provider, 'canonical_contract', None) is not None):
        raise ValueError('Prepare annotations with a fresh strict provider before any candidate captures')
    rig = provider._rig(annotation_rig).copy()
    output = Path(output_dir).absolute()
    source_root = provider.provenance.get('dataset_root')
    if source_root and output.resolve().is_relative_to(Path(source_root).resolve()):
        raise ValueError('Canonical development artifacts must stay outside source datasets')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    marker = output / 'INCOMPLETE'
    marker.write_text('Not admitted until both full annotation repetitions pass.\n')
    manifest_path = output / 'manifest.json'
    manifest = dict(format_version=1, protocol=PROTOCOL, status='incomplete',
                    base_provider_provenance=deepcopy(provider.provenance), annotation_rig=rig.tolist(),
                    panels=deepcopy(provider.panels), build_provenance=_build_provenance(),
                    grid=GRID, raw_records=[], entries={},
                    semantics='Fixed reference annotation support, not current candidate-time visibility')
    _write_json(manifest_path, manifest)
    original_capture = provider.capture_fn
    capture = original_capture
    if capture is None:
        from av_rig_design.data_collection.capture import capture_dataset_sample
        capture = capture_dataset_sample
    current = {}
    verified = {}

    def retain_raw(*args, **kwargs):
        raw = capture(*args, **kwargs)
        index = current['index']
        current['index'] += 1
        role, repetition = current['role'], current['repetition']
        spec = provider.panels[role][index]
        relative = Path('raw') / ('pass_' + str(repetition)) / role / ('case_' + str(index) + '.npz')
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: np.asarray(value) for key, value in raw.items() if key != 'metadata'}
        payload['metadata_json'] = np.array(json.dumps(raw['metadata'], sort_keys=True, allow_nan=False))
        if any(value.dtype.hasobject for value in payload.values()):
            raise ValueError('Canonical raw evidence cannot contain pickle/object arrays')
        with path.open('xb') as stream:
            np.savez_compressed(stream, **payload)
        record = dict(path=str(relative), sha256=_file_hash(path), role=role,
                      layout_id=spec['layout_id'], scene_id=spec['scene_id'], repetition=repetition,
                      signal_state=spec['signal_state'], verified=False)
        manifest['raw_records'].append(record)
        _write_json(manifest_path, manifest)
        proof = _verify_raw(raw, raw['metadata'], spec,
                            provider.assets[role]['masks'][spec['approach_id']], rig)
        record.update(verification=proof, verified=True)
        key = role + ':' + spec['layout_id']
        verified.setdefault(key, []).append(record)
        _write_json(manifest_path, manifest)
        return raw

    # The strict provider independently checks scene equality across phases/repetitions.
    provider.capture_fn = retain_raw
    try:
        for repetition in range(2):
            for role in ROLES:
                current.update(role=role, repetition=repetition, index=0)
                cases = provider.capture(rig.tolist(), role)
                if len(cases) != len(provider.panels[role]) or current['index'] != len(cases):
                    raise ValueError('Annotation repetition did not capture its entire fixed panel')
        for key, records in verified.items():
            role, layout = key.split(':', 1)
            specs = [spec for spec in provider.panels[role] if spec['layout_id'] == layout]
            expected_phases = sorted(spec['signal_state'] for spec in specs)
            for repetition in (0, 1):
                phases = sorted(record['signal_state'] for record in records if record['repetition'] == repetition)
                if phases != expected_phases:
                    raise ValueError('Annotation phase counterbalance is incomplete')
            first = records[0]['verification']
            if any(record['verification']['target_sha256'] != first['target_sha256'] for record in records):
                raise ValueError('Annotation targets differ across independent repetitions/phases')
            # Rebuild the frozen payload from verified raw evidence, not candidate observations.
            with np.load(output / records[0]['path'], allow_pickle=False) as raw:
                targets = dict(vehicle_bev=raw['bev'], lane_bev=raw['lane_bev'], lane_valid=raw['lane_valid'])
            relative = Path('targets') / (_json_hash(dict(key=key)) + '.npz')
            (output / relative).parent.mkdir(exist_ok=True)
            with (output / relative).open('xb') as stream:
                np.savez_compressed(stream, **targets)
            catalog = provider.assets[role]['catalog']
            approach = next(item for item in catalog['approaches'] if item['approach_id'] == specs[0]['approach_id'])
            entry = dict(role=role, layout_id=layout, partition=[catalog['map_fingerprint'], approach['junction_id']],
                         source_frame=first['frame'], source_world_episode_id=first['world_episode_id'],
                         ego_pose_carla=first['ego_pose_carla'], vehicle_boxes_ego_carla=first['vehicle_boxes_ego_carla'],
                         geometry=deepcopy(provider._layouts[key]['geometry']), target_sha256=first['target_sha256'],
                         targets_path=str(relative), targets_file_sha256=_file_hash(output / relative),
                         raw_paths=[record['path'] for record in records])
            entry['annotation_id'] = _json_hash(entry)
            manifest['entries'][key] = entry
        expected = {role + ':' + spec['layout_id'] for role in ROLES for spec in provider.panels[role]}
        if set(manifest['entries']) != expected:
            raise ValueError('Canonical artifact lacks a declared layout')
        manifest['status'] = 'verified'
        _write_json(manifest_path, manifest)
        marker.unlink()
    except BaseException as error:
        manifest.update(status='incomplete', error=repr(error))
        try:
            _write_json(manifest_path, manifest)
        except BaseException:
            # Failure reporting must not hide the capture/verification exception.
            pass
        raise
    finally:
        provider.capture_fn = original_capture
    return manifest_path


class CanonicalLaneTargets:
    """Load immutable checked reference labels and expose copies plus JSON lineage."""

    def __init__(self, directory_or_manifest, expected_provenance=None):
        path = Path(directory_or_manifest)
        path = path / 'manifest.json' if path.is_dir() else path
        self.root = path.parent.resolve()
        if (self.root / 'INCOMPLETE').exists():
            raise ValueError('Canonical annotation preparation is incomplete')
        raw_manifest = path.read_bytes()
        manifest = json.loads(raw_manifest)
        if (manifest.get('format_version') != 1 or manifest.get('protocol') != PROTOCOL
                or manifest.get('status') != 'verified' or manifest.get('grid') != GRID
                or not isinstance(manifest.get('base_provider_provenance'), dict)
                or not isinstance(manifest.get('entries'), dict) or not manifest['entries']):
            raise ValueError('Unsupported or unverified canonical annotation manifest')
        if expected_provenance is not None and manifest['base_provider_provenance'] != expected_provenance:
            raise ValueError('Canonical annotations do not match the base provider provenance')
        panels = manifest.get('panels')
        if (not isinstance(panels, dict) or set(panels) != set(ROLES)
                or _json_hash(panels) != manifest['base_provider_provenance'].get('panel_sha256')):
            raise ValueError('Canonical annotation panels differ from pinned provider provenance')
        expected_entries = {role + ':' + spec['layout_id'] for role in ROLES for spec in panels[role]}
        if set(manifest['entries']) != expected_entries:
            raise ValueError('Canonical annotation entries differ from the fixed panels')
        self.manifest = deepcopy(manifest)
        self._targets = {}
        records = {}
        capture_ids = set()
        for record in manifest.get('raw_records', []):
            if (not isinstance(record, dict) or record.get('verified') is not True
                    or not _valid_sha(record.get('sha256')) or record.get('role') not in ROLES
                    or type(record.get('repetition')) is not int or record.get('repetition') not in (0, 1)):
                raise ValueError('Canonical raw verification record is invalid')
            spec = next((case for case in panels[record['role']] if case['scene_id'] == record.get('scene_id')), None)
            identity = record['repetition'], record['role'], record.get('scene_id')
            if (spec is None or identity in capture_ids or record.get('layout_id') != spec['layout_id']
                    or record.get('signal_state') != spec['signal_state']):
                raise ValueError('Canonical raw captures differ from the two declared panel repetitions')
            capture_ids.add(identity)
            raw_path = self._path(record['path'])
            if _file_hash(raw_path) != record['sha256'] or record['path'] in records:
                raise ValueError('Canonical raw evidence checksum/identity differs')
            records[record['path']] = record
        if len(records) != 2 * sum(len(cases) for cases in panels.values()):
            raise ValueError('Canonical annotation evidence lacks a full repeated panel')
        entries = {}
        for key, entry in manifest['entries'].items():
            if (entry.get('role') not in ROLES or key != entry['role'] + ':' + entry.get('layout_id', '')
                    or entry.get('annotation_id') != _json_hash({name: value for name, value in entry.items() if name != 'annotation_id'})
                    or not _valid_sha(entry.get('targets_file_sha256'))):
                raise ValueError('Canonical entry identity/content hash differs')
            partition = entry.get('partition')
            if (not isinstance(partition, list) or len(partition) != 2 or not _valid_sha(partition[0])
                    or type(partition[1]) is not int):
                raise ValueError('Canonical entry requires a map/intersection partition')
            target_path = self._path(entry['targets_path'])
            if _file_hash(target_path) != entry['targets_file_sha256']:
                raise ValueError('Canonical target payload checksum differs')
            with np.load(target_path, allow_pickle=False) as saved:
                vehicle, lane, valid = saved['vehicle_bev'], saved['lane_bev'], saved['lane_valid']
            if (vehicle.shape != (1, 200, 200) or lane.shape != vehicle.shape or valid.shape != vehicle.shape
                    or vehicle.dtype != np.uint8 or lane.dtype != np.uint8 or valid.dtype != bool
                    or not np.isin(vehicle, [0, 1]).all() or not np.isin(lane, [0, 1]).all() or np.any(lane[~valid])):
                raise ValueError('Canonical targets violate the binary/unknown-cell grid contract')
            hashes = _normalized_hashes(vehicle, lane, valid)
            if hashes != entry.get('target_sha256'):
                raise ValueError('Canonical normalized target hashes differ')
            boxes = np.asarray(entry['vehicle_boxes_ego_carla'], np.float64)
            if not np.array_equal(vehicle, build_vehicle_bev(boxes, GRID)[0]):
                raise ValueError('Canonical vehicle boxes do not reproduce the stored footprint')
            _pose(entry['ego_pose_carla'], 'canonical reference ego pose')
            references = [records[name] for name in entry.get('raw_paths', []) if name in records]
            if len(references) != len(entry.get('raw_paths', [])) or not references:
                raise ValueError('Canonical entry lacks its verified raw references')
            for repetition in (0, 1):
                phases = sorted(record['signal_state'] for record in references if record['repetition'] == repetition)
                if phases not in ([0, 1, 2], [-1]):
                    raise ValueError('Canonical entry requires two complete matched phase repetitions')
            for record in references:
                if (record['role'] != entry['role'] or record['layout_id'] != entry['layout_id']
                        or record['verification']['target_sha256'] != hashes):
                    raise ValueError('Canonical raw reference and frozen entry disagree')
            if (entry['source_frame'] != references[0]['verification']['frame']
                    or entry['source_world_episode_id'] != references[0]['verification']['world_episode_id']):
                raise ValueError('Canonical annotation frame/world lineage differs')
            self._targets[key] = dict(lane_bev=lane.copy(), lane_valid=valid.copy())
            entries[key] = {name: deepcopy(entry[name]) for name in
                            ('role', 'partition', 'source_frame', 'source_world_episode_id', 'ego_pose_carla',
                             'geometry', 'target_sha256', 'annotation_id', 'vehicle_boxes_ego_carla')}
        self.contract = dict(protocol=PROTOCOL, manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(), entries=entries)

    def _path(self, relative):
        relative = Path(relative)
        path = self.root / relative
        if relative.is_absolute() or path.is_symlink() or not path.resolve().is_relative_to(self.root):
            raise ValueError('Canonical payload path escapes its artifact')
        return path

    def targets_for(self, key):
        return {name: value.copy() for name, value in self._targets[key].items()}
