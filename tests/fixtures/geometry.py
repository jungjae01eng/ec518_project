"""Small NumPy geometry and record builders, independent of saved outputs."""

import json
import numpy as np


BEV = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)


MAP_XML = ('<OpenDRIVE><road id="19" length="120"><lanes><laneSection s="0">'
           '<right><lane id="-1" type="driving"/></right></laneSection></lanes></road>'
           '<junction id="143"><connection incomingRoad="19"><laneLink from="-1" to="-1"/>'
           '</connection></junction><junction id="26"/><junction id="87"/></OpenDRIVE>')


def box(forward_corners, right_corners):
    """Four CARLA bottom corners followed by their top counterparts."""
    return np.array([
        forward_corners * 2,
        right_corners * 2,
        [0.] * 4 + [1.5] * 4,
        [1.] * 8,
    ])


def sample():
    """One structurally valid candidate, with prediction inputs separate from GT."""
    intrinsics = np.array([
        [200., 0., 200.],
        [0., 200., 112.],
        [0., 0., 1.],
    ], np.float32)
    inputs = dict(
        image=np.full((1, 1, 3, 224, 400), .5, np.float32),
        intrinsics=intrinsics[None, None],
        extrinsics=np.eye(4, dtype=np.float32)[None, None],
    )
    targets = dict(
        vehicle_bev=np.zeros((1, 1, 200, 200), np.uint8),
        lane_bev=np.zeros((1, 1, 200, 200), np.uint8),
        lane_valid=np.ones((1, 1, 200, 200), bool),
        signal_state=np.array([0], np.int64),
        signal_eligible=np.array([True]),
    )
    metadata = dict(
        frame=10, image_frame=10, snapshot_frame=10, label_frame=10,
        signal_frame=10, lane_source_frame=5, lane_status='candidate_unverified',
    )
    return inputs, targets, metadata


def teacher(size=800):
    """An overhead paint teacher with known projection and depth in metres."""
    # At 100 m with focal length 800 px, one source pixel spans 0.125 m.
    sensor_to_world = np.array([
        [0., 0., 1., 0.],
        [0., 1., 0., 0.],
        [-1., 0., 0., 100.],
        [0., 0., 0., 1.],
    ])
    semantic_ids = np.ones((size, size), np.uint8)
    if size == 800:
        semantic_ids[320:336, 401] = 24
        semantic_ids[352:368, 401] = 24
    intrinsics = np.array([
        [800., 0., size / 2],
        [0., 800., size / 2],
        [0., 0., 1.],
    ])
    return dict(
        semantic=semantic_ids, intrinsics=intrinsics,
        sensor_to_world=sensor_to_world, roadline_tag=24, ground_z=0., frame=5,
        rgb_frame=5, semantic_frame=5, depth_frame=5, paint_accepted=False,
        depth_m=np.full((size, size), 100.), depth_convention='optical_z',
    )


def dataset_sample(count):
    optical_from_carla = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                                  [1., 0., 0., 0.], [0., 0., 0., 1.]])
    extrinsics = optical_from_carla @ np.diag([1., -1., 1., 1.])
    intrinsic = np.array([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]], np.float32)
    meta = dict(label_frame=10, signal_frame=10, signal_association=dict(status='unique'),
                signal_presence=True, signal_presence_valid=True,
                signal_visibility=[dict(in_fov=False, occlusion_checked=False, visible=None)
                                   for _ in range(count)])
    return dict(image=np.zeros((count, 3, 224, 400), np.uint8),
                intrinsics=np.repeat(intrinsic[None], count, axis=0),
                extrinsics=np.repeat(extrinsics.astype(np.float32)[None], count, axis=0),
                camera_world_poses_carla=np.repeat(np.eye(4)[None], count, axis=0),
                camera_ego_poses_carla=np.repeat(np.eye(4)[None], count, axis=0),
                ego_world_pose_carla=np.eye(4), rgb_frame_ids=np.full(count, 10, np.int64),
                snapshot_frame=np.int64(10), rig_configuration=np.tile([0., 0., 1.5, 0., 0., 90.], (count, 1)),
                bev=np.zeros((1, 200, 200), np.uint8),
                vehicle_boxes_ego_carla=np.zeros((0, 4, 8)),
                lane_bev=np.zeros((1, 200, 200), np.uint8), lane_valid=np.zeros((1, 200, 200), bool),
                signal_state=np.int64(0), signal_eligible=np.bool_(True), metadata_json=json.dumps(meta),
                teacher_frame=np.int64(10), teacher_semantic_ids=np.zeros((2, 2), np.uint8),
                teacher_depth_m=np.ones((2, 2), np.float32), teacher_intrinsics=intrinsic.copy(),
                teacher_negative_valid=np.zeros((200, 200), bool),
                teacher_sensor_to_world=np.eye(4))
