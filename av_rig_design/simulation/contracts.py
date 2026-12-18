"""Camera-independent capture contracts shared by simulation and evaluation.

This module checks RGB/calibration, labels and provenance without constructing a
perception model, camera environment, PPO policy or CARLA client.
"""

import hashlib
from numbers import Integral

import numpy as np
import torch


TASKS = ('vehicle', 'signal', 'lane')
INPUTS = ('image', 'intrinsics', 'extrinsics')
TARGETS = ('vehicle_bev', 'lane_bev', 'lane_valid', 'signal_state', 'signal_eligible')
VEHICLE_LANE_TARGETS = ('vehicle_bev', 'lane_bev', 'lane_valid')


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _partition_key(metadata):
    fingerprint, junction = metadata.get('map_fingerprint'), metadata.get('junction_id')
    if (not isinstance(fingerprint, str) or not fingerprint
            or not isinstance(junction, Integral) or isinstance(junction, bool)):
        raise ValueError('Capture needs a map fingerprint and integer junction identity')
    if metadata.get('fresh_scene_protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        # V3 partitions entire maps. Preserve the measured junction separately.
        name = metadata.get('map_name')
        if (not isinstance(name, str) or not name or '/' in name
                or len(fingerprint) != 64
                or any(char not in '0123456789abcdef' for char in fingerprint)):
            raise ValueError('Fresh capture requires actual map name and OpenDRIVE hash')
        return 'whole-map:' + name, -1
    return fingerprint, int(junction)


def rig_calibration(rig):
    """Derive zero-roll CARLA mounts' K and optical-from-right-handed-ego E."""
    optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                        [1., 0., 0., 0.], [0., 0., 0., 1.]])
    handedness = np.diag([1., -1., 1., 1.])
    intrinsics, extrinsics = [], []
    for x, y, z, pitch, yaw, fov in rig:
        if not 0 < fov < 180:
            raise ValueError('Camera FoV must be inside (0,180) degrees')
        pitch, yaw = np.radians([pitch, yaw])
        cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        mount = np.array([[cp*cy, -sy, -sp*cy, x], [cp*sy, cy, -sp*sy, y],
                          [sp, 0., cp, z], [0., 0., 0., 1.]])
        focal = 400. / (2. * np.tan(np.radians(fov) / 2.))
        intrinsics.append([[focal, 0., 200.], [0., focal, 112.], [0., 0., 1.]])
        extrinsics.append(optical @ np.linalg.inv(mount) @ handedness)
    return np.asarray(intrinsics, dtype=np.float32)[None], np.asarray(extrinsics, dtype=np.float32)[None]


def _visibility_group(metadata, count, eligible):
    """Visibility is a diagnostic subgroup, never a signal eligibility filter."""
    views = metadata.get('signal_visibility')
    if not isinstance(views, (tuple, list)) or len(views) != count:
        raise ValueError('Signal visibility must describe every actual camera')
    for view in views:
        if not isinstance(view, dict):
            raise ValueError('Signal visibility records must be dictionaries')
        for field in ('visible', 'in_fov'):
            if view.get(field) is not None and not isinstance(view[field], bool):
                raise ValueError('Signal visibility must preserve true/false/unknown values')
        for field in ('visibility_valid', 'projection_valid', 'occlusion_checked'):
            if not isinstance(view.get(field), bool):
                raise ValueError('Signal visibility validity flags must be boolean')
        if (view['visibility_valid'] != (view.get('visible') is not None)
                or view.get('in_fov') is None and view['projection_valid']
                or view.get('in_fov') is not None and not view['projection_valid']
                or view.get('visible') is True and not (eligible and view['in_fov'] is True and view['occlusion_checked'])
                or view.get('visible') is False and not (eligible and view['projection_valid']
                     and (view['in_fov'] is False or view['occlusion_checked']))):
            raise ValueError('Signal visibility and its evidence disagree')
    values = [view.get('visible') for view in views]
    aggregate = True if any(value is True for value in values) else False if all(value is False for value in values) else None
    if 'signal_visible' not in metadata or metadata['signal_visible'] is not aggregate:
        raise ValueError('Rig visibility contradicts its per-view evidence')
    return 'visible' if aggregate is True else 'invisible' if aggregate is False else 'unknown'


def _tensor_case(case, device, *, supervision='multitask'):
    """Transfer only the explicitly selected supervision, never invent absent tasks."""
    if supervision not in ('multitask', 'vehicle', 'vehicle_lane'):
        raise ValueError('Unknown perception supervision mode')
    target_keys = (('vehicle_bev',) if supervision == 'vehicle' else
                   VEHICLE_LANE_TARGETS if supervision == 'vehicle_lane' else TARGETS)
    return ({key: torch.as_tensor(_array(case['inputs'][key]), device=device)
             for key in INPUTS},
            {key: torch.as_tensor(_array(case['targets'][key]), device=device)
             for key in target_keys})


def annotation_contract_identity(canonical_contract):
    """Identify an externally verified annotation contract; never verify a flag in metadata."""
    if canonical_contract is None:
        return dict(target_protocol='fresh_same_frame_v1', canonical_manifest_sha256=None)
    if (not isinstance(canonical_contract, dict)
            or canonical_contract.get('protocol') != 'canonical_static_lane_v1'
            or not isinstance(canonical_contract.get('entries'), dict)):
        raise ValueError('Invalid expected canonical annotation contract')
    digest = canonical_contract.get('manifest_sha256')
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in '0123456789abcdef' for char in digest)):
        raise ValueError('Canonical annotation contract requires its verified manifest SHA-256')
    return dict(target_protocol='canonical_static_lane_v1', canonical_manifest_sha256=digest)


def _validate_lane_annotation(metadata, targets, role, canonical_contract):
    """Bind static lane targets to pinned source evidence, separate from the current frame."""
    identity = annotation_contract_identity(canonical_contract)
    protocol = metadata.get('target_protocol', 'fresh_same_frame_v1')
    if protocol != identity['target_protocol']:
        raise ValueError('Capture target protocol differs from the expected annotation contract')
    if canonical_contract is None:
        if metadata.get('lane_annotation') is not None:
            raise ValueError('Fresh targets cannot claim a canonical lane annotation')
        return
    annotation = metadata.get('lane_annotation')
    fields = {'contract_sha256', 'key', 'source_frame', 'source_world_episode_id',
              'ego_pose_carla', 'annotation_id'}
    layout = metadata.get('layout_id')
    if not isinstance(layout, str) or not layout or not isinstance(annotation, dict) or set(annotation) != fields:
        raise ValueError('Canonical lane targets require explicit source annotation lineage')
    key = role + ':' + layout
    entry = canonical_contract['entries'].get(key)
    if (annotation['contract_sha256'] != identity['canonical_manifest_sha256'] or annotation['key'] != key
            or not isinstance(entry, dict) or entry.get('role') != role
            or entry.get('partition') != list(_partition_key(metadata))):
        raise ValueError('Canonical annotation asset, layout or partition differs')
    source_frame = entry.get('source_frame')
    source_world = entry.get('source_world_episode_id')
    if (not isinstance(source_frame, Integral) or isinstance(source_frame, bool) or source_frame < 0
            or not isinstance(source_world, (str, Integral)) or isinstance(source_world, bool)
            or isinstance(source_world, str) and not source_world
            or not isinstance(entry.get('annotation_id'), str) or not entry['annotation_id']
            or not isinstance(entry.get('geometry'), dict)
            or annotation['source_frame'] != source_frame
            or annotation['source_world_episode_id'] != source_world
            or annotation['annotation_id'] != entry['annotation_id']
            or metadata.get('lane_source_frame') != source_frame):
        raise ValueError('Canonical annotation source world/frame/identity differs')
    # Frame numbers from different world episodes have no temporal ordering.
    # The verified asset loader/provider establishes preparation before candidate actions.
    expected_pose = np.asarray(entry.get('ego_pose_carla'), dtype=np.float64)
    for value in (annotation['ego_pose_carla'], metadata.get('ego_world_pose_carla')):
        pose = np.asarray(value, dtype=np.float64)
        if (expected_pose.shape != (4, 4) or pose.shape != (4, 4)
                or not np.isfinite(expected_pose).all() or not np.isfinite(pose).all()
                or not np.allclose(pose, expected_pose, atol=2e-4, rtol=0)):
            raise ValueError('Canonical annotation and current ego poses differ')
    hashes = entry.get('target_sha256')
    if not isinstance(hashes, dict) or set(hashes) != {'vehicle_bev', 'lane_bev', 'lane_valid'}:
        raise ValueError('Canonical annotation target hashes are incomplete')
    for name, dtype in (('vehicle_bev', np.float32), ('lane_bev', np.float32), ('lane_valid', bool)):
        value = np.ascontiguousarray(_array(targets[name]), dtype=dtype)
        if hashlib.sha256(value.tobytes()).hexdigest() != hashes[name]:
            raise ValueError('Canonical annotation target hash differs: ' + name)


def _validate_reviewed_vehicle_lane(metadata, targets, frame, count):
    """Require current teacher evidence at an externally reviewed catalog anchor.

    The provider verifies review/catalog asset hashes before capture. This check
    binds its delivered case to that review and current frame; metadata alone is
    not a substitute for reviewing new road geometry.
    """
    if (metadata.get('task_scope') != 'vehicle_lane'
            or metadata.get('vehicle_target_scope') != 'npc_and_static_vehicle_components_excluding_ego'
            or metadata.get('fresh_scene_protocol') != 'mucar_v3_vehicle_lane_fresh_v1'
            or metadata.get('lane_status') != 'reviewed_scoped'):
        raise ValueError('Two-task capture requires reviewed Stage 1-compatible target semantics')
    for key in ('capture_configuration_sha256', 'lane_review_sha256',
                'lane_negative_mask_sha256', 'lane_catalog_sha256'):
        digest = metadata.get(key)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(value not in '0123456789abcdef' for value in digest)):
            raise ValueError('Two-task capture requires verified acquisition/review identity: ' + key)
    for key in ('layout_id', 'scene_signature', 'approach_id'):
        if not isinstance(metadata.get(key), str) or not metadata[key]:
            raise ValueError('Two-task capture requires scene/anchor identity: ' + key)
    if metadata.get('lane_review_approach_id') != metadata['approach_id']:
        raise ValueError('Lane review belongs to another catalog approach')
    ego = np.asarray(metadata.get('ego_world_pose_carla'), dtype=np.float64)
    reviewed = np.asarray(metadata.get('lane_review_ego_pose_carla'), dtype=np.float64)
    if (ego.shape != (4, 4) or reviewed.shape != (4, 4)
            or not np.isfinite(ego).all() or not np.isfinite(reviewed).all()
            or not np.allclose(ego, reviewed, atol=2e-4, rtol=0)
            or not np.allclose(ego[3], [0., 0., 0., 1.], atol=1e-6, rtol=0)
            or abs(np.linalg.det(ego[:3, :3])) < 1e-8):
        raise ValueError('Current ego pose differs from the reviewed lane anchor')
    # All teacher modalities and per-camera annotation sensors share the RGB tick.
    for key, length in (('teacher_frame_ids', 3), ('semantic_frame_ids', count), ('depth_frame_ids', count)):
        frames = metadata.get(key)
        if (not isinstance(frames, (list, tuple)) or len(frames) != length
                or any(not isinstance(value, Integral) or isinstance(value, bool)
                       or value != frame for value in frames)):
            raise ValueError('Two-task teacher/annotation frames differ: ' + key)
    if metadata.get('lane_source_frame') != frame:
        raise ValueError('Two-task lane labels must use the current teacher frame')
    if not _array(targets['lane_valid']).any():
        raise ValueError('Two-task capture has no known lane supervision')


def _validate_native_vehicle_lane(metadata, targets, frame):
    """Admit the explicit NPC-only/native teacher contract without anchor masks."""
    if (metadata.get('task_scope') != 'vehicle_lane'
            or metadata.get('vehicle_target_scope') != 'npc_only'
            or metadata.get('lane_status') != 'native_bc_depth_ground_v1'
            or metadata.get('requested_npcs') != 15 or metadata.get('actual_npcs') != 15
            or len(metadata.get('npc_actors', [])) != 15):
        raise ValueError('DISeR-aligned capture requires 15 NPC-only targets and native lane evidence')
    for key in ('capture_configuration_sha256', 'scene_signature', 'lane_teacher_sha256'):
        value = metadata.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Missing DISeR-aligned acquisition identity: ' + key)
    if (metadata.get('teacher_frame_ids') != [frame] * 3
            or metadata.get('lane_source_frame') != frame
            or metadata.get('lane_evidence', {}).get('source_frame') != frame):
        raise ValueError('Native lane teacher and RGB frames differ')
    for key in ('ego_world_pose_carla', 'lane_teacher_world_pose_carla'):
        pose = np.asarray(metadata.get(key), dtype=np.float64)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)):
            raise ValueError('Native lane teacher requires valid measured poses')
    # Empty known support stays masked and scores zero; it never redraws a scene.
    evidence = metadata['lane_evidence']
    lane, valid = _array(targets['lane_bev']), _array(targets['lane_valid'])
    if (evidence.get('paint_cells') != int(lane.sum())
            or evidence.get('known_negative_cells') != int((valid & ~lane.astype(bool)).sum())
            or evidence.get('unknown_cells') != int((~valid).sum())):
        raise ValueError('Native lane evidence and target support differ')


def validate_capture_case(case, role, partitions, provider_kind, requested_rig, canonical_contract=None,
                          *, supervision='multitask'):
    """Check one RGB/target/provenance bundle without model or simulator mutation."""
    if role not in ('train', 'design_validation') or role not in partitions:
        raise ValueError('Only declared TRAIN/design-validation captures are admitted')
    if provider_kind not in ('live', 'replay'):
        raise ValueError('Declare a live or checksum-verified replay provider')
    if supervision not in ('multitask', 'vehicle', 'vehicle_lane'):
        raise ValueError('Unknown perception supervision mode')
    vehicle_only = supervision == 'vehicle'
    two_task = supervision == 'vehicle_lane'
    if (vehicle_only or two_task) and canonical_contract is not None:
        raise ValueError('Vehicle-bank supervision cannot use a canonical lane contract')
    if set(case) != {'inputs', 'targets', 'metadata'}:
        raise ValueError('Separate RGB/calibration, targets and metadata in each capture')
    inputs, targets, metadata = case['inputs'], case['targets'], case['metadata']
    target_keys = ('vehicle_bev',) if vehicle_only else VEHICLE_LANE_TARGETS if two_task else TARGETS
    if set(inputs) != set(INPUTS) or set(targets) != set(target_keys):
        raise ValueError('Unexpected inference or target fields')
    image = _array(inputs['image'])
    count = image.shape[1] if image.ndim == 5 else 0
    if (not 1 <= count <= 6 or image.shape != (1, count, 3, 224, 400)
            or image.dtype != np.float32 or not np.isfinite(image).all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError('Expected one synchronized 1–6-camera RGB rig in [0,1]')
    for key, size in (('intrinsics', 3), ('extrinsics', 4)):
        matrices = _array(inputs[key])
        if (matrices.shape != (1, count, size, size) or matrices.dtype != np.float32
                or not np.isfinite(matrices).all() or np.any(np.abs(np.linalg.det(matrices)) < 1e-8)):
            raise ValueError('Invalid ordered camera ' + key)
    for key in (('vehicle_bev',) if vehicle_only else ('vehicle_bev', 'lane_bev', 'lane_valid')):
        value = _array(targets[key])
        if value.shape != (1, 1, 200, 200) or not np.isin(value, [0, 1]).all():
            raise ValueError('Invalid shared-grid ' + key)
    if vehicle_only:
        # A vehicle-only bank declares unsupported auxiliary tasks, never absence.
        fresh = metadata.get('fresh_scene_protocol') == 'mucar_v3_fresh_v1'
        digest = metadata.get('capture_configuration_sha256' if fresh else 'bank_manifest_sha256')
        if (metadata.get('task_scope') != 'vehicle_only'
                or metadata.get('vehicle_target_scope') != 'npc_only'
                or not isinstance(digest, str) or len(digest) != 64
                or any(value not in '0123456789abcdef' for value in digest)
                or not isinstance(metadata.get('layout_id'), str) or not metadata['layout_id']
                or not isinstance(metadata.get('scene_signature'), str) or not metadata['scene_signature']):
            raise ValueError('Vehicle-only capture requires its verified NPC-only acquisition identity')
    else:
        if _array(targets['lane_valid']).dtype != bool:
            raise ValueError('Lane validity must be boolean')
        if np.any(_array(targets['lane_bev'])[~_array(targets['lane_valid'])]):
            raise ValueError('Unknown lane cells cannot contain positive labels')
    if not vehicle_only and not two_task:
        state, eligible = _array(targets['signal_state']), _array(targets['signal_eligible'])
        if (state.shape != (1,) or eligible.shape != (1,) or state.dtype != np.int64 or eligible.dtype != bool
                or not (int(state[0]) in (0, 1, 2) if eligible[0] else int(state[0]) == -1)):
            raise ValueError('Signal class/eligibility disagree')
        association_record = metadata.get('signal_association')
        if not isinstance(association_record, dict):
            raise ValueError('Capture needs its camera-independent governing-signal association')
        association = association_record.get('status')
        if (metadata.get('signal_presence_valid') is not True
                or bool(eligible[0]) and (association != 'unique' or metadata.get('signal_presence') is not True)
                or not bool(eligible[0]) and (association != 'absent' or metadata.get('signal_presence') is not False)):
            raise ValueError('Signal eligibility must distinguish unique governing lights from confirmed absence')
    split = metadata.get('split')
    if (split not in (('train',) if role == 'train' else ('val', 'design_validation'))
            or metadata.get('role', role) != role or _partition_key(metadata) not in partitions[role]):
        raise ValueError('Capture does not belong to the requested intersection partition')
    frame = metadata.get('snapshot_frame')
    frames = metadata.get('rgb_frame_ids')
    if (not isinstance(frame, Integral) or isinstance(frame, bool) or frame < 0
            or not isinstance(frames, (tuple, list)) or len(frames) != count
            or any(not isinstance(value, Integral) or isinstance(value, bool) or value != frame for value in frames)
            or metadata.get('label_frame') != frame
            or not vehicle_only and not two_task and metadata.get('signal_frame') != frame):
        raise ValueError('Capture, calibration and labels must describe the same simulation frame')
    if not vehicle_only:
        _validate_lane_annotation(metadata, targets, role, canonical_contract)
    if two_task:
        if metadata.get('fresh_scene_protocol') == 'diser_aligned_vehicle_lane_v1':
            _validate_native_vehicle_lane(metadata, targets, frame)
        else:
            _validate_reviewed_vehicle_lane(metadata, targets, frame, count)
    if provider_kind == 'live' and ((not vehicle_only and canonical_contract is None
                                    and metadata.get('lane_source_frame') != frame)
            or metadata.get('calibration_frame') != frame
            or not isinstance(metadata.get('world_episode_id'), (str, Integral))
            or isinstance(metadata.get('world_episode_id'), bool)):
        raise ValueError('Live capture needs world identity and current lane/calibration lineage')
    rig = np.asarray(metadata.get('rig_configuration'), dtype=np.float64)
    if rig.shape != (count, 6) or not np.isfinite(rig).all():
        raise ValueError('Capture needs the actual ordered physical rig')
    expected_intrinsics, expected_extrinsics = rig_calibration(rig)
    if (not np.allclose(_array(inputs['intrinsics']), expected_intrinsics, atol=1e-3, rtol=1e-5)
            or not np.allclose(_array(inputs['extrinsics']), expected_extrinsics, atol=1e-3, rtol=0)):
        raise ValueError('Capture calibration disagrees with the declared ordered physical rig')
    if provider_kind == 'live' and (rig.shape != np.asarray(requested_rig).shape
            or not np.allclose(rig, requested_rig, atol=1e-5, rtol=0)):
        raise ValueError('Rendered rig differs from the requested action geometry')
    if provider_kind == 'replay' and metadata.get('sample_checksum_verified') is not True:
        raise ValueError('Saved replay requires checksum-verified admitted samples')
    if not vehicle_only and not two_task:
        _visibility_group(metadata, count, bool(eligible[0]))
    identity = metadata.get('scene_id', metadata.get('sample_id'))
    if not isinstance(identity, str) or not identity:
        raise ValueError('Capture requires a reproducible scene identity')
    return identity
