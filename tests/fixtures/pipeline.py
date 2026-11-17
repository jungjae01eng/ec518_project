"""Small shared perception/capture fixtures with no simulator or policy construction."""

from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import nn

from av_rig_design.simulation.contracts import rig_calibration


class TinyPM(nn.Module):
    """Train all three task parameters while retaining the real tensor interface."""

    def __init__(self):
        super().__init__()
        self.vehicle = nn.Parameter(torch.tensor(.2))
        self.lane = nn.Parameter(torch.tensor(.2))
        self.signal = nn.Parameter(torch.tensor([2., 0., 0.]))
        self.seen_keys = []

    def forward(self, inputs):
        self.seen_keys.append(set(inputs))
        batch = inputs['image'].shape[0]
        return dict(bev=self.vehicle.expand(batch, 1, 200, 200),
                    lane=self.lane.expand(batch, 1, 200, 200),
                    signal=self.signal[None].expand(batch, 3))

class CaptureProvider:
    """Synthetic owned-world fixture; no simulator or real geometry claim."""
    kind = 'live'
    provenance = dict(scope='synthetic_unit_fixture')
    partitions = dict(train=[('train-map', 1)], design_validation=[('val-map', 2)], test=[('test-map', 3)])

    def __init__(self, transform=None, all_absent=False):
        self.calls, self.closed, self.transform, self.all_absent = 0, False, transform, all_absent

    def capture(self, rig, role):
        self.calls += 1
        cases = [self.case(rig, role, index) for index in range(2)]
        if self.transform:
            self.transform(cases, role)
        return cases

    def case(self, rig, role, index):
        count = len(rig)
        eligible = not self.all_absent
        targets = dict(vehicle_bev=np.ones((1, 1, 200, 200), dtype=np.uint8),
                       lane_bev=np.zeros((1, 1, 200, 200), dtype=np.uint8),
                       lane_valid=np.zeros((1, 1, 200, 200), dtype=bool),
                       signal_state=np.array([index if eligible else -1], dtype=np.int64),
                       signal_eligible=np.array([eligible], dtype=bool))
        targets['lane_valid'][:, :, :2, :2] = True
        targets['lane_bev'][:, :, :1, :2] = 1
        visible = (index == 0) if eligible else None
        metadata = dict(split='train' if role == 'train' else 'val', role=role,
                        map_fingerprint='train-map' if role == 'train' else 'val-map',
                        junction_id=1 if role == 'train' else 2, scene_id=role + str(index),
                        snapshot_frame=10, label_frame=10, signal_frame=10, lane_source_frame=10,
                        calibration_frame=10, world_episode_id='synthetic-world',
                        rgb_frame_ids=[10] * count, rig_configuration=deepcopy(rig),
                        scene_signature='fixed-scene-' + str(index), signal_visible=visible,
                        signal_association=dict(status='unique' if eligible else 'absent'),
                        signal_presence=eligible, signal_presence_valid=True,
                        signal_visibility=[dict(visible=visible, in_fov=visible,
                                                visibility_valid=eligible, projection_valid=eligible,
                                                occlusion_checked=visible is True) for _ in rig])
        intrinsics, extrinsics = rig_calibration(rig)
        inputs = dict(image=np.full((1, count, 3, 224, 400), .25, dtype=np.float32),
                      intrinsics=intrinsics, extrinsics=extrinsics)
        return dict(inputs=inputs, targets=targets, metadata=metadata)

    def state_dict(self):
        return dict(calls=self.calls)

    def load_state_dict(self, state):
        self.calls = state['calls']

    def close(self):
        self.closed = True

def canonical_fixture(case, manifest_sha256='c'*64):
    """Pin synthetic source evidence independently of the candidate RGB frame."""
    case = deepcopy(case)
    metadata = case['metadata']
    role = metadata['role']
    layout = metadata['scene_id']
    key = role + ':' + layout
    pose = np.eye(4).tolist()
    entry = dict(role=role, partition=[metadata['map_fingerprint'], metadata['junction_id']],
                 source_frame=77, source_world_episode_id='annotation-world', ego_pose_carla=pose,
                 geometry=dict(ego_pose=pose), annotation_id='annotation-' + key,
                 target_sha256={name: hashlib.sha256(np.ascontiguousarray(case['targets'][name], dtype=dtype).tobytes()).hexdigest()
                                for name, dtype in (('vehicle_bev', np.float32), ('lane_bev', np.float32), ('lane_valid', bool))})
    contract = dict(protocol='canonical_static_lane_v1', manifest_sha256=manifest_sha256, entries={key: entry})
    metadata.update(target_protocol=contract['protocol'], layout_id=layout, lane_source_frame=77,
                    ego_world_pose_carla=pose,
                    lane_annotation=dict(contract_sha256=manifest_sha256, key=key, source_frame=77,
                        source_world_episode_id='annotation-world', ego_pose_carla=pose,
                        annotation_id=entry['annotation_id']))
    return case, contract
