"""Annotation-only targets for the fixed Town03 traffic-light detector panel."""

import numpy as np

from av_rig_design.data_collection.diser_annotations import RH_TO_CARLA, validate_camera_geometry
from av_rig_design.simulation.labels import _head_box_coordinates
from scripts.signal_pilot_panel import verified_heads


def validate_record(record, meta, scene):
    """Bind the saved panel identity, governing annotations and calibration to the RGB frame."""
    frame = int(record['snapshot_frame'])
    annotations = meta['annotations']
    auxiliary = meta['auxiliary_evidence']
    signal = annotations['signal']
    if (str(record['sample_id'].item()) != scene['sample_id'] or meta['sample_id'] != scene['sample_id']
            or meta['scene_seed'] != scene['scene_seed'] or meta['map_name'].split('/')[-1] != 'Town03_Opt'
            or meta['carla_version'] != '0.9.15' or not auxiliary['inventory_complete']):
        raise ValueError('Panel identity, map or traffic-light inventory mismatch')
    target_frames = np.full(6, frame)
    if (any(meta[key] != frame for key in ('frame', 'image_frame', 'snapshot_frame'))
            or annotations['frame'] != frame or not np.array_equal(meta['rgb_frame_ids'], target_frames)
            or not np.array_equal(record['rgb_frame_ids'], target_frames)
            or not np.array_equal(record['rig_annotation_frame_ids'], target_frames)
            or any(light['state_frame'] != frame for light in auxiliary['light_records'])):
        raise ValueError('RGB, annotation or controller state frame mismatch')

    # Require the same reviewed positive heads or explicit governing absence as the saved panel.
    state = int(record['signal_state'])
    recorded_heads = [[count, view, box] for count, view, box in verified_heads(signal)]
    if (state != scene['state'] or recorded_heads != [list(head) for head in scene['heads']]
            or bool(record['signal_eligible']) != (state >= 0)):
        raise ValueError('Governing state or verified heads disagree with panel')
    if state >= 0:
        if (state not in (0, 1, 2) or signal['status'] != 'unique' or signal['state_frame'] != frame
                or not signal['state_valid'] or not recorded_heads or len(signal['visibility']) != 6):
            raise ValueError('Invalid governing state or head evidence')
    elif (state != -1 or signal['status'] != 'absent' or signal['presence'] is not False
          or not signal['presence_valid'] or not signal['path_complete']):
        raise ValueError('Missing explicit governing absence')

    # Use the acquisition pipeline's FoV/K and native-pose/E checks.
    image = record['image']
    if image.shape != (6, 3, 224, 400) or image.dtype != np.uint8:
        raise ValueError('Expected six native RGB images at 400 x 224')
    poses = record['camera_ego_poses_carla']
    validate_camera_geometry(record['intrinsics'], record['extrinsics'], poses, 400, 224,
                             record['camera_fov_degrees'])
    if not np.allclose(record['ego_world_pose_carla'] @ poses,
                       record['camera_world_poses_carla'], rtol=0, atol=1e-5):
        raise ValueError('Camera world poses disagree with ego-relative calibration')


def semantic_masks(record, meta):
    """Return class-positive pixels and scored support, including known negatives."""
    tag = meta['auxiliary_evidence']['traffic_light_tag']
    ids, depth = record['rig_semantic'], record['rig_depth_m']
    if (tag != 7 or ids.shape != (6, 224, 400) or depth.shape != ids.shape
            or ids.dtype != np.uint8 or not np.issubdtype(depth.dtype, np.floating)):
        raise ValueError('Expected native CARLA TrafficLight class 7 and six semantic/depth rasters')
    # IDs 1..28 are assigned CARLA 0.9.15 classes. Ignore unassigned IDs and missing/far depth.
    known = (ids >= 1) & (ids <= 28) & np.isfinite(depth) & (depth > 0) & (depth < 999)
    return (ids == tag) & known, known


def governing_pixels(record, meta):
    """Recover confirmed governing surface pixels from the native 3-D head membership test."""
    signal = meta['annotations']['signal']
    result = np.zeros((6, 224, 400), dtype=bool)
    if signal['status'] == 'absent' and signal['presence_valid'] and signal['presence'] is False:
        return result
    if signal['status'] != 'unique' or not signal['state_valid']:
        raise ValueError('Unresolved governing signal is outside this panel')
    light, = [item for item in meta['auxiliary_evidence']['light_records']
              if item['id'] == signal['signal_id']]
    boxes = [_head_box_coordinates(corners) for corners in light['head_boxes_world_carla']]
    positive, _ = semantic_masks(record, meta)
    depth, K, E = record['rig_depth_m'], record['intrinsics'], record['extrinsics']
    world_from_ego = record['ego_world_pose_carla'] @ RH_TO_CARLA

    for view, evidence in enumerate(signal['visibility']):
        if not evidence['in_fov']:
            continue
        heads = evidence['heads']
        if len(heads) != len(boxes) or evidence['depth_tolerance_m'] != 0.1:
            raise ValueError('Governing-head inventory or native depth tolerance changed')
        # Match the native pixel-center and optical-z convention before testing the physical box.
        rows, cols = np.nonzero(positive[view])
        rays = np.linalg.inv(K[view].astype(float)) @ np.vstack((cols + 0.5, rows + 0.5, np.ones(len(rows))))
        world_from_optical = world_from_ego @ np.linalg.inv(E[view].astype(float))
        points = (world_from_optical[:3, :3] @ (rays * depth[view, rows, cols])
                  + world_from_optical[:3, 3, None]).T
        for (origin, axes, lengths), head in zip(boxes, heads):
            coordinates = (points - origin) @ axes.T
            inside = ((coordinates >= -0.1) & (coordinates <= lengths + 0.1)).all(axis=1)
            if int(inside.sum()) != head['matched_semantic_depth_pixels']:
                raise ValueError('Reconstructed governing pixels disagree with retained head evidence')
            result[view, rows[inside], cols[inside]] = True
    return result
