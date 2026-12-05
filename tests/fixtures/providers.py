"""Small no-RPC CARLA world/provider builders shared by simulation tests."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from types import SimpleNamespace

import numpy as np

from av_rig_design.simulation.provider import CarlaCaptureProvider
from av_rig_design.simulation.contracts import rig_calibration
from av_rig_design.simulation.labels import canonical_opendrive_sha256


class Light:
    def __init__(self, identifier):
        self.identifier, self.state = identifier, 'Red'
        self.type_id = 'traffic.traffic_light'

    def get_opendrive_id(self):
        return self.identifier

    def get_state(self):
        return self.state

    def is_frozen(self):
        return True


class Actors(list):
    def filter(self, pattern):
        return self


class World:
    def __init__(self, name, episode):
        self.name, self.id = name, episode
        self.xml = '<OpenDRIVE><header name="' + name + '"/></OpenDRIVE>'
        self.lights = Actors([Light('10'), Light('20')])

    def get_map(self):
        return SimpleNamespace(name=self.name, to_opendrive=lambda: self.xml)

    def get_actors(self):
        return self.lights


class LifecycleLight(Light):
    def __init__(self, identifier, world):
        super().__init__(identifier)
        self.world, self.frozen, self.state = world, False, 'Green'
        self.fail_restore = False

    def is_frozen(self):
        return self.frozen

    def freeze(self, flag):
        for light in self.world.lights:
            light.frozen = flag
            if not flag and self.world.advance_after_unfreeze:
                light.state = 'Yellow'

    def set_state(self, state):
        name = str(state).split('.')[-1]
        if self.fail_restore and name == 'Green':
            raise RuntimeError('deliberate restore failure')
        self.state = name


class LifecycleWorld(World):
    def __init__(self, name='Town03_Opt'):
        super().__init__(name, 99)
        self.lights = Actors([LifecycleLight('10', self), LifecycleLight('20', self)])
        self.synchronous, self.occupied, self.advance_after_unfreeze = False, False, False

    def get_settings(self):
        return SimpleNamespace(synchronous_mode=self.synchronous)

    def get_actors(self):
        return Actors(list(self.lights) + ([SimpleNamespace(type_id='vehicle.unrelated')] if self.occupied else []))

    def wait_for_tick(self, timeout):
        return SimpleNamespace(frame=1)


class LifecycleClient:
    def __init__(self, world):
        self.world, self.loads = world, []

    def get_world(self):
        return self.world

    def get_server_version(self):
        return '0.9.15'

    def load_world(self, name):
        self.loads.append(name)
        self.world = LifecycleWorld(name)
        return self.world


class Owner:
    def __init__(self):
        self.worlds = {'train': World('Town03_Opt', 31), 'design_validation': World('Town05_Opt', 51)}
        self.requests, self.closed = [], False

    def client_for(self, role):
        self.requests.append(role)
        world = self.worlds[role]
        return SimpleNamespace(get_world=lambda: world), world.id

    @contextmanager
    def ambient_lights(self, client, role):
        world = client.get_world()
        for light in world.lights:
            light.state = 'Red'
        yield {light.identifier: dict(state='Red', frozen=True) for light in world.lights}
        for light in world.lights:
            if light.state != 'Red':
                raise AssertionError('The capture double failed to restore ambient lights')

    def close(self):
        self.closed = True


class Capture:
    def __init__(self):
        self.calls = 0
        self.geometry_drift = self.mask_drift = self.stale_calibration = self.signal_drift = False
        self.validity_drift = False
        self.settings_drift, self.metadata_changes = False, {}

    def __call__(self, client, plan, catalog, approach, rig, seed, phase, *, lane_negative_valid, frame_observer,
                 recorded_npcs=None):
        self.calls += 1
        count, frame, world = len(rig), 100 + self.calls, client.get_world()
        governed = phase >= 0
        if governed:
            world.lights[0].state = ('Red', 'Yellow', 'Green')[phase]
        if self.signal_drift:
            world.lights[1].state = 'Green'
        observation = frame_observer(world, SimpleNamespace(frame=frame))
        for light in world.lights:
            light.state = 'Red'
        K, E = rig_calibration(rig)
        if self.stale_calibration:
            K[0, 0, 0, 0] += 10
        pose = np.eye(4)
        if self.geometry_drift and self.calls > 1:
            pose[0, 3] += 1
        mask = np.zeros((1, 200, 200), np.uint8)
        if self.mask_drift and count > 1:
            mask[0, 0, 0] = 1
        visible = (abs(rig[0][4]) < 90) if governed else None
        view = dict(visible=visible, visibility_valid=governed, in_fov=bool(visible),
                    projection_valid=True, occlusion_checked=bool(visible))
        metadata = dict(label_frame=frame, signal_frame=frame, lane_source_frame=frame,
            snapshot_frame=frame, rgb_frame_ids=[frame] * count,
            frame_observation=observation, map_fingerprint=catalog['map_fingerprint'],
            map_name=catalog['map_name'], junction_id=approach['junction_id'], approach_id=approach['approach_id'],
            ego_blueprint='vehicle.tesla.model3', ego_color=None, weather={'cloudiness': 20.},
            world_settings=dict(synchronous_mode=True, fixed_delta_seconds=.1 if self.settings_drift else .05),
            static_vehicle_geometry_sha256='b' * 64,
            npc_actors=[dict(actor_id=self.calls, blueprint='vehicle.a', color='1,2,3', world_pose_carla=pose.tolist())],
            signal_presence=governed, signal_presence_valid=True,
            signal_association=dict(status='unique' if governed else 'absent'),
            actual_signal_state=('Red', 'Yellow', 'Green')[phase] if governed else None,
            signal_visibility=[deepcopy(view) for _ in rig], signal_visible=visible)
        metadata.update(deepcopy(self.metadata_changes))
        valid = lane_negative_valid[None].copy()
        if self.validity_drift and count > 1:
            valid[0, 187, 104] = False
        return dict(image=np.zeros((count, 3, 224, 400), np.uint8), intrinsics=K[0], extrinsics=E[0],
                    rig_configuration=np.asarray(rig), rgb_frame_ids=np.full(count, frame, np.int64),
                    snapshot_frame=np.array(frame, np.int64), ego_world_pose_carla=np.eye(4),
                    vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
                    bev=mask.copy(), lane_bev=np.zeros_like(mask), lane_valid=valid,
                    signal_state=np.array(phase, np.int64), signal_eligible=np.array(governed, bool), metadata=metadata)


class ProviderFixture:
    """Own explicit provider inputs without a unittest lifecycle."""

    def __init__(self):
        self.owner, self.capture = Owner(), Capture()
        self.plan = dict(splits={'train': dict(map_name='Town03_Opt'), 'val': dict(map_name='Town05_Opt')})
        self.assets, self.panels = {}, {}
        for role, split in [('train', 'train'), ('design_validation', 'val')]:
            world = self.owner.worlds[role]
            approaches = [dict(approach_id='1:2:0:-1', junction_id=1, status='unique', signal_opendrive_id='10'),
                          dict(approach_id='2:3:0:-1', junction_id=2, status='absent', signal_opendrive_id=None)]
            self.assets[role] = dict(catalog=dict(split=split, map_name=world.name,
                map_fingerprint=canonical_opendrive_sha256(world.xml), approaches=approaches),
                masks={a['approach_id']: np.ones((200, 200), bool) for a in approaches})
            self.panels[role] = [dict(scene_id=role + str(phase), layout_id='governed',
                approach_id=approaches[0]['approach_id'], scene_seed=42, signal_state=phase) for phase in range(3)]
            self.panels[role].append(dict(scene_id=role + 'absent', layout_id='absent',
                approach_id=approaches[1]['approach_id'], scene_seed=43, signal_state=-1))
        self.rig = [[0., 0., 1.5, 0., 0., 90.]]

    def provider(self, **options):
        return CarlaCaptureProvider(self.plan, self.assets, self.panels, self.owner,
                                    provenance={'test_double': True}, capture_fn=self.capture, **options)

    def canonical_fixture(self):
        """An already-verified asset double; artifact verification has its own tests."""
        reference = self.provider()
        entries, targets = {}, {}
        for role in ('train', 'design_validation'):
            cases = reference.capture(self.rig, role)
            catalog = self.assets[role]['catalog']
            for case in cases:
                metadata = case['metadata']
                key = role + ':' + metadata['layout_id']
                if key in entries:
                    continue
                approach = next(row for row in catalog['approaches']
                                if row['approach_id'] == metadata['approach_id'])
                entries[key] = dict(role=role, partition=[metadata['map_fingerprint'], metadata['junction_id']],
                    source_frame=metadata['snapshot_frame'], source_world_episode_id=metadata['world_episode_id'],
                    ego_pose_carla=np.eye(4).tolist(), vehicle_boxes_ego_carla=[],
                    geometry=reference._geometry(dict(ego_world_pose_carla=np.eye(4)), metadata, approach),
                    target_sha256={name: hashlib.sha256(case['targets'][name].tobytes()).hexdigest()
                                   for name in ('vehicle_bev', 'lane_bev', 'lane_valid')},
                    annotation_id=hashlib.sha256(key.encode()).hexdigest())
                targets[key] = (case['targets']['lane_bev'][0].astype(np.uint8), case['targets']['lane_valid'][0].copy())
        contract = dict(protocol='canonical_static_lane_v1', manifest_sha256='c'*64, entries=entries)
        expected = deepcopy(reference.provenance)

        class VerifiedAsset:
            def __init__(self, path, expected_provenance):
                if expected_provenance != expected:
                    raise ValueError('Different annotation provenance')
                self.contract = deepcopy(contract)

            def targets_for(self, key):
                lane, valid = targets[key]
                return dict(lane_bev=lane.copy(), lane_valid=valid.copy())

        return VerifiedAsset, contract


def make_provider_fixture():
    """Return fresh owner/capture doubles and matched train/validation panels."""
    return ProviderFixture()
