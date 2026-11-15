"""Offline capture doubles check live-provider contracts without CARLA RPC."""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from carla_provider import CarlaCaptureProvider, ExclusiveCarlaOwner
from multitask_ppo import rig_calibration
from src.multitask_labels import canonical_opendrive_sha256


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

    def __call__(self, client, plan, catalog, approach, rig, seed, phase, *, lane_negative_valid, frame_observer):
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


class CarlaProviderTest(unittest.TestCase):
    def setUp(self):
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

    def test_explicit_canonical_support_is_fixed_with_separate_source_frames(self):
        asset, contract = self.canonical_fixture()
        with patch.dict(sys.modules, canonical_annotations=SimpleNamespace(CanonicalLaneTargets=asset)):
            provider = self.provider(canonical_annotations='verified-fixture')
        self.capture.validity_drift = True
        cases = provider.capture(self.rig * 2, 'train')
        for case in cases:
            metadata = case['metadata']
            self.assertEqual(set(case['inputs']), {'image', 'intrinsics', 'extrinsics'})
            self.assertTrue(case['targets']['lane_valid'].all())
            self.assertEqual(metadata['fresh_lane_teacher']['lane_valid']['changed_cells'], 1)
            self.assertEqual(metadata['lane_status'], 'canonical_reference_support')
            self.assertEqual(metadata['lane_coverage']['total_valid_cells'], 40000)
            self.assertEqual(metadata['label_frame'], metadata['snapshot_frame'])
            self.assertNotEqual(metadata['lane_source_frame'], metadata['snapshot_frame'])
            self.assertEqual(metadata['lane_annotation']['contract_sha256'], contract['manifest_sha256'])
        self.assertEqual(provider.provenance['target_protocol'], 'canonical_static_lane_v1')

    def test_canonical_support_rejects_scene_vehicle_signal_and_resume_changes(self):
        for flag in ('geometry_drift', 'mask_drift', 'signal_drift', 'stale_calibration'):
            self.setUp()
            asset, _ = self.canonical_fixture()
            with patch.dict(sys.modules, canonical_annotations=SimpleNamespace(CanonicalLaneTargets=asset)):
                provider = self.provider(canonical_annotations='verified-fixture')
            setattr(self.capture, flag, True)
            with self.assertRaises(ValueError):
                provider.capture(self.rig * 2, 'train')
        self.setUp()
        asset, _ = self.canonical_fixture()
        with patch.dict(sys.modules, canonical_annotations=SimpleNamespace(CanonicalLaneTargets=asset)):
            provider = self.provider(canonical_annotations='verified-fixture')
        with self.assertRaises(ValueError):
            self.provider().load_state_dict(provider.state_dict())

    def test_action_dependent_cameras_and_matched_phases_keep_only_rgb_calibration_inputs(self):
        provider = self.provider()
        first = provider.capture(self.rig, 'design_validation')
        second = provider.capture(self.rig + [[.2, .1, 1.6, -5., 180., 110.]], 'design_validation')
        self.assertEqual([int(c['targets']['signal_state'][0]) for c in first], [0, 1, 2, -1])
        self.assertEqual(second[0]['inputs']['image'].shape, (1, 2, 3, 224, 400))
        self.assertEqual(set(second[0]['inputs']), {'image', 'intrinsics', 'extrinsics'})
        self.assertEqual(first[0]['metadata']['scene_signature'], second[0]['metadata']['scene_signature'])
        self.assertNotEqual(first[0]['metadata']['snapshot_frame'], second[0]['metadata']['snapshot_frame'])
        self.assertIs(second[-1]['targets']['signal_eligible'][0].item(), False)
        self.assertIsNone(second[-1]['metadata']['signal_visible'])

    def test_invisible_governing_signal_remains_eligible(self):
        rig = [[0., 0., 1.5, 0., 180., 90.]]
        cases = self.provider().capture(rig, 'train')
        self.assertTrue(cases[0]['targets']['signal_eligible'].item())
        self.assertIs(cases[0]['metadata']['signal_visible'], False)

    def test_geometry_mask_calibration_and_ambient_drift_fail_closed(self):
        for flag in ('geometry_drift', 'mask_drift', 'stale_calibration', 'signal_drift', 'settings_drift'):
            with self.subTest(flag=flag):
                self.setUp()
                provider = self.provider()
                provider.capture(self.rig, 'train')
                setattr(self.capture, flag, True)
                with self.assertRaises(ValueError):
                    provider.capture(self.rig * 2, 'train')
                with self.assertRaisesRegex(RuntimeError, 'Only open'):
                    provider.capture(self.rig, 'train')

    def test_matching_failure_identifies_geometry_versus_target_masks(self):
        for flag, detail in (('geometry_drift', 'geometry_matches=False'), ('mask_drift', "changed_masks=['bev']")):
            self.setUp()
            provider = self.provider()
            provider.capture(self.rig, 'train')
            setattr(self.capture, flag, True)
            with self.assertRaises(ValueError) as raised:
                provider.capture(self.rig * 2, 'train')
            self.assertIn('train:governed', str(raised.exception))
            self.assertIn(detail, str(raised.exception))

    def test_one_changed_lane_validity_cell_blocks_admission_and_resumption(self):
        provider = self.provider()
        provider.capture(self.rig, 'train')
        self.capture.validity_drift = True
        with self.assertRaises(ValueError) as raised:
            provider.capture(self.rig * 2, 'train')
        message = str(raised.exception)
        self.assertIn('geometry_matches=True', message)
        self.assertIn("changed_masks=['lane_valid']", message)
        self.assertIn('scene_id=train0', message)
        self.assertIn('cameras=2', message)
        with self.assertRaises(RuntimeError):
            provider.capture(self.rig, 'train')
        with self.assertRaises(ValueError):
            self.provider().load_state_dict(provider.state_dict())

    def test_direct_provider_rejects_corrupt_signal_metadata_before_matrix_admission(self):
        changes = [dict(signal_association=dict(status='ambiguous')), dict(signal_presence=False),
                   dict(signal_presence_valid=1), dict(actual_signal_state='Green'),
                   dict(signal_visible=None),
                   dict(signal_visibility=[dict(visible=True, visibility_valid=True, in_fov=False,
                                                 projection_valid=True, occlusion_checked=False)])]
        for change in changes:
            with self.subTest(change=change):
                self.setUp()
                self.capture.metadata_changes = change
                with self.assertRaises(ValueError):
                    self.provider().capture(self.rig, 'train')

    def test_state_continuation_retains_scene_proofs_and_checks_configuration(self):
        provider = self.provider()
        provider.capture(self.rig, 'train')
        state = provider.state_dict()
        restored = self.provider()
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)
        restored.capture(self.rig * 2, 'train')
        corrupt = deepcopy(state)
        corrupt['layouts']['train:governed']['targets']['bev'] = 'broken'
        with self.assertRaisesRegex(ValueError, 'hashes'):
            self.provider().load_state_dict(corrupt)
        corrupt = deepcopy(state)
        corrupt['layouts']['train:governed']['geometry']['ego_pose'][0][0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.provider().load_state_dict(corrupt)
        self.panels['train'][0]['scene_seed'] = 50
        with self.assertRaises(ValueError):
            self.provider()

    def test_reserved_roles_invalid_rigs_and_incomplete_counterbalance_are_rejected(self):
        provider = self.provider()
        with self.assertRaises(RuntimeError):
            provider.capture(self.rig, 'test')
        self.assertEqual(self.owner.requests, [])
        for rig in ([], [[0., 0., 1., 0., 0., 90.]], [[0., 0., 1.5, 0., 0., 200.]]):
            with self.assertRaises(ValueError):
                provider.capture(rig, 'train')
        self.panels['train'].pop(0)
        with self.assertRaisesRegex(ValueError, 'matched R/Y/G'):
            self.provider()

    def test_native_a_bounds_are_preserved_without_b_height_clamping(self):
        provider = self.provider(single_cam=True)
        rig = [[1.72200568478, -.00475453292289, 1.05, -5., 0., 80.]]
        cases = provider.capture(rig, 'train')
        self.assertEqual(cases[0]['metadata']['rig_configuration'], rig)
        with self.assertRaises(ValueError):
            provider.capture(self.rig, 'train')

    def test_owner_requires_explicit_dedicated_non_collection_endpoint(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        for options in (dict(owned=False, port=2050), dict(owned=True, port=2040),
                        dict(owned=True, port='2040'), dict(owned=True, port=True),
                        dict(owned=True, port=65534)):
            with self.assertRaises(ValueError):
                ExclusiveCarlaOwner('127.0.0.1', maps=maps, **options)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        self.assertIsNone(owner.client)
        owner.close()
        self.assertTrue(owner.closed)

    def test_owner_rejects_any_collection_endpoint_overlap_before_rpc(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        factory = Mock()
        for port in range(2038, 2043):
            with self.subTest(port=port), self.assertRaisesRegex(ValueError, 'non-collection'):
                ExclusiveCarlaOwner('127.0.0.1', port, maps, owned=True, client_factory=factory)
        for port in (2037, 2043):
            owner = ExclusiveCarlaOwner('127.0.0.1', port, maps, owned=True, client_factory=factory)
            self.assertIsNone(owner.client)
            owner.close()
        factory.assert_not_called()

    def test_owner_requires_finite_positive_real_timeout_without_rpc(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        factory = Mock()
        for timeout in (float('nan'), float('inf'), -float('inf'), 0, -1, True, False, '30', None):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, 'finite positive real'):
                ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True,
                                    timeout=timeout, client_factory=factory)
        for timeout in (1, .5, np.float32(.25), np.float64(30.)):
            owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True,
                                        timeout=timeout, client_factory=factory)
            self.assertEqual(owner.timeout, float(timeout))
            self.assertIsNone(owner.client)
            owner.close()
        factory.assert_not_called()

    def test_owner_context_restores_frozen_colors_then_flags_without_rewinding_phase(self):
        world = LifecycleWorld()
        world.advance_after_unfreeze = True
        client = LifecycleClient(world)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050,
            {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}, owned=True)
        with owner.ambient_lights(client, 'train') as baseline:
            self.assertEqual(baseline, {'10': dict(state='Red', frozen=True), '20': dict(state='Red', frozen=True)})
            self.assertTrue(all(light.frozen and light.state == 'Red' for light in world.lights))
            with self.assertRaises(RuntimeError):
                with owner.ambient_lights(client, 'train'):
                    pass
        self.assertTrue(all(not light.frozen and light.state == 'Yellow' for light in world.lights))
        self.assertFalse(owner.active)
        self.assertFalse(owner.unverified)

    def test_owner_failure_keeps_primary_cause_and_cleanup_detail(self):
        world, maps = LifecycleWorld(), {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        with self.assertRaisesRegex(RuntimeError, 'deliberate restore failure') as raised:
            with owner.ambient_lights(LifecycleClient(world), 'train'):
                world.lights[0].fail_restore = True
                raise ValueError('primary capture failure')
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertIn('primary capture failure', str(raised.exception.__cause__))
        self.assertTrue(owner.unverified)
        self.assertFalse(owner.active)
        with self.assertRaisesRegex(RuntimeError, 'remains unverified'):
            owner.close()
        self.assertFalse(owner.closed)
        with self.assertRaises(RuntimeError):
            owner.client_for('train')

    def test_owner_refuses_occupied_or_synchronous_world_before_map_load(self):
        maps = {'train': 'Town03_Opt', 'design_validation': 'Town05_Opt'}
        world, client = LifecycleWorld('Town01'), None
        client = LifecycleClient(world)
        owner = ExclusiveCarlaOwner('127.0.0.1', 2050, maps, owned=True)
        owner.client = client
        for field in ('occupied', 'synchronous'):
            setattr(world, field, True)
            with self.assertRaisesRegex(RuntimeError, 'empty asynchronous'):
                owner.client_for('train')
            setattr(world, field, False)
            self.assertEqual(client.loads, [])
        _, episode = owner.client_for('train')
        self.assertEqual(client.loads, ['Town03_Opt'])
        self.assertEqual(episode, 99)


if __name__ == '__main__':
    unittest.main()
