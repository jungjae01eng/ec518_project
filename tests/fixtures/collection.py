"""Deterministic persisted-sample builders, without TestCase dependencies."""

import json

import numpy as np
import yaml

from av_rig_design.data_collection import collector
from av_rig_design.simulation.labels import build_lane_bev, dataset_signal_visibility, lane_coverage
from tests.fixtures.geometry import dataset_sample, teacher
from tests.fixtures.paths import SOURCE


def collection_plan():
    """Return a fresh copy of the shipped collection plan."""
    return yaml.safe_load((SOURCE / 'configs/multitask_dataset.yaml').read_text())


def collection_catalog():
    """Two small controlled/uncontrolled approaches for persistence checks."""
    return dict(approaches=[
        dict(approach_id='controlled', junction_id=1, status='unique'),
        dict(approach_id='uncontrolled', junction_id=2, status='absent'),
    ])


def mount_pose(configuration):
    """Build a roll-zero CARLA mount: metres and pitch/yaw in degrees."""
    x, y, z, pitch, yaw, _ = configuration
    p, q = np.radians([pitch, yaw])
    cp, sp, cq, sq = np.cos(p), np.sin(p), np.cos(q), np.sin(q)
    pose = np.eye(4)
    pose[:3, :3] = [[cp*cq, -sq, -sp*cq], [cp*sq, cq, -sp*sq], [sp, 0., cp]]
    pose[:3, 3] = [x, y, z]
    return pose


class CollectionSamples:
    """Reuse one geometric teacher while building explicit split/index records."""

    def __init__(self):
        annotation = teacher()
        annotation.update(depth_m=annotation['depth_m'].astype(np.float32),
                          frame=10, rgb_frame=10, semantic_frame=10, depth_frame=10,
                          lane_negative_valid=np.ones((200, 200), bool))
        self.annotation = annotation
        self.lane, self.valid, _ = build_lane_bev(annotation, np.eye(4),
            dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.))

    def arrays(self, plan, catalog, split, index, review_hash):
        """Wrap the existing geometry fixture with the real deterministic sampler."""
        approach, seed, phase = collector.sample_scene(plan, catalog, split, index)
        rig, rig_metadata = collector.sample_rig(plan, split, index)
        count = len(rig)
        arrays = dataset_sample(count)
        poses = np.array([mount_pose(configuration) for configuration in rig])
        optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                            [1., 0., 0., 0.], [0., 0., 0., 1.]])
        extrinsics = optical @ np.linalg.inv(poses) @ np.diag([1., -1., 1., 1.])
        focal = 400 / (2 * np.tan(np.radians(rig[:, 5]) / 2))
        intrinsic = np.zeros((count, 3, 3), np.float32)
        intrinsic[:, 0, 0] = intrinsic[:, 1, 1] = focal
        intrinsic[:, :2, 2] = [200., 112.]
        intrinsic[:, 2, 2] = 1.
        annotation = self.annotation
        arrays.update(intrinsics=intrinsic, extrinsics=extrinsics.astype(np.float32),
            camera_ego_poses_carla=poses, camera_world_poses_carla=poses.copy(),
            rig_configuration=rig, lane_bev=self.lane[0], lane_valid=self.valid[0],
            teacher_semantic_ids=annotation['semantic'], teacher_depth_m=annotation['depth_m'],
            teacher_intrinsics=annotation['intrinsics'], teacher_sensor_to_world=annotation['sensor_to_world'],
            teacher_negative_valid=annotation['lane_negative_valid'],
            camera_semantic_ids=np.zeros((count, 224, 400), np.uint8),
            camera_depth_m=np.ones((count, 224, 400), np.float32),
            semantic_frame_ids=np.full(count, 10, np.int64), depth_frame_ids=np.full(count, 10, np.int64),
            npc_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            static_vehicle_boxes_world_carla=np.empty((0, 8, 3)), static_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            sample_id=np.array(f'{split}-{index:07d}'), sample_index=np.int64(index), split=np.array(split),
            config_sha256=np.array(collector.content_hash(plan)),
            signal_state=np.int64(phase), signal_eligible=np.bool_(phase >= 0))
        views = [dataset_signal_visibility([], K, E, np.eye(4), semantic, depth, 7,
                    signal_present=phase >= 0) for K, E, semantic, depth in
                 zip(intrinsic, extrinsics, arrays['camera_semantic_ids'], arrays['camera_depth_m'])]
        metadata = dict(task='ec518_multitask', data_format_version=2, pilot=False,
            catalog_sha256=collector.content_hash(catalog), lane_review_sha256=review_hash,
            vehicle_label_scope=plan['vehicle_label_scope'], static_vehicle_components=[],
            frame=10, image_frame=10, snapshot_frame=10, label_frame=10, signal_frame=10, lane_source_frame=10,
            scene_seed=seed, approach_id=approach['approach_id'], junction_id=approach['junction_id'],
            signal_association=dict(status=approach['status']), signal_presence=phase >= 0,
            signal_presence_valid=True, signal_visibility=views,
            signal_visible=collector.visibility_any([view['visible'] for view in views]),
            signal_any_in_fov=collector.visibility_any([view['in_fov'] for view in views]),
            governing_signal_boxes_world_carla=[], traffic_light_semantic_tag=7,
            actual_signal_state=('Red', 'Yellow', 'Green')[phase] if phase >= 0 else None,
            teacher_ground_z=0., roadline_tag=24, teacher_depth_convention='optical_z', max_ground_error_m=.15,
            lane_coverage=lane_coverage(arrays['lane_bev'], arrays['lane_valid']),
            cleanup=dict(completed=True, remaining_actor_ids=[], cleanup_errors=[]), **rig_metadata)
        arrays['metadata_json'] = np.array(json.dumps(metadata))
        return arrays
