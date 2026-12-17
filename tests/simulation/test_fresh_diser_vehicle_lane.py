"""CPU acquisition and replay fixtures for the distinct broad-road PPO protocol."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from av_rig_design.data_collection.diser_annotations import strict_lane_from_teacher, corrected_vehicle_bev
from av_rig_design.simulation.fresh import (
    FreshDiserVehicleLaneProvider, FreshDiserVehicleLaneDevelopmentProvider,
    prepare_diser_vehicle_lane_development_bank, load_diser_vehicle_lane_development_bank,
    _DiserDevelopmentCapture,
)
from tests.simulation.test_fresh import Client, RIG
from tests.simulation.test_diser_annotations import ground_teacher
from tests.simulation.test_fresh_vehicle_lane import FixtureCapture, FixtureOwner


def native_teacher(frame=42, ego=None, unknown=False):
    source = ground_teacher(tag=1 if unknown else 10)
    source['rgb'] = np.zeros((*source['semantic'].shape, 3), np.uint8)
    if not unknown:
        source['semantic'][60, 60] = 24
    for key in ('frame', 'rgb_frame', 'semantic_frame', 'depth_frame'):
        source[key] = frame
    if ego is not None:
        source['sensor_to_world'] = ego @ source['sensor_to_world']
    return source


class NativeClient(Client):
    unknown = False

    def rollout(self, rig):
        sessions = super().rollout(rig)
        boxes = np.repeat(np.asarray(sessions[0][2][0]), 15, axis=0)
        boxes[:, 1] += np.arange(15)[:, None] * 2
        sessions[0][2] = [boxes]
        sessions[0][3] = [boxes]
        self.last_capture['metadata'].update(actual_npcs=15,
            npc_actors=[dict(blueprint='vehicle.fixture', actor_id=i) for i in range(15)])
        self.last_capture['lane_teacher'] = native_teacher(unknown=self.unknown)
        return sessions


class NativeStaticCapture(FixtureCapture):
    def __call__(self, *args, **kwargs):
        assert kwargs.get('native_vehicle_lane') is True
        arrays = super().__call__(*args, **kwargs)
        ego = arrays['ego_world_pose_carla']
        teacher = native_teacher(ego=ego)
        lane, valid, evidence = strict_lane_from_teacher(teacher, ego, 42)
        arrays.update(teacher_rgb=teacher['rgb'], teacher_semantic_ids=teacher['semantic'],
            teacher_depth_m=teacher['depth_m'], teacher_intrinsics=teacher['intrinsics'],
            teacher_sensor_to_world=teacher['sensor_to_world'], lane_bev=lane, lane_valid=valid,
            vehicle_boxes_ego_carla=arrays['npc_vehicle_boxes_ego_carla'].copy(),
            bev=corrected_vehicle_bev(arrays['npc_vehicle_boxes_ego_carla']))
        arrays['metadata'].update(vehicle_label_scope='npc_only', roadline_tag=24, road_semantic_tag=1,
            native_ground_tags=teacher['nonpaint_ground_tags'], native_lane_evidence=evidence)
        return arrays


class NativeSupportDriftCapture(NativeStaticCapture):
    """Change rendered ground evidence while keeping paint and actors fixed."""
    def __init__(self):
        super().__init__()
        self.support_drift = False
        self.paint_drift = None

    def __call__(self, *args, **kwargs):
        arrays = super().__call__(*args, **kwargs)
        if not (self.support_drift or self.paint_drift):
            return arrays
        semantic = arrays['teacher_semantic_ids']
        if self.support_drift:
            semantic[50, 50] = 1  # Road veto changes a few known negatives.
        if self.paint_drift == 'boundary':
            semantic[60, 62] = 24  # One adjacent BEV paint cell.
        elif self.paint_drift == 'two':
            semantic[60, 62] = 24
            semantic[64, 60] = 24
        elif self.paint_drift == 'nonlocal':
            semantic[50, 50] = 24
        elif self.paint_drift == 'remove':
            semantic[60, 60] = 10  # Material painted target change.
        frame = int(arrays['snapshot_frame'])
        teacher = dict(rgb=arrays['teacher_rgb'], semantic=semantic,
            depth_m=arrays['teacher_depth_m'], intrinsics=arrays['teacher_intrinsics'],
            sensor_to_world=arrays['teacher_sensor_to_world'], frame=frame,
            rgb_frame=frame, semantic_frame=frame, depth_frame=frame,
            depth_convention='optical_z', roadline_tag=24, road_tag=1,
            nonpaint_ground_tags=arrays['metadata']['native_ground_tags'])
        lane, valid, evidence = strict_lane_from_teacher(
            teacher, arrays['ego_world_pose_carla'], frame)
        arrays.update(lane_bev=lane, lane_valid=valid)
        arrays['metadata']['native_lane_evidence'] = evidence
        return arrays


class DiserFreshTests(unittest.TestCase):
    def test_uses_ordinary_sampler_with_native_teacher_and_preserves_rng_recovery(self):
        provider = FreshDiserVehicleLaneProvider({}, client_factory=NativeClient)
        first = provider.capture(RIG, 'train')[0]
        state = provider.state_dict()
        second = provider.capture(RIG * 3, 'train')[0]
        resumed = FreshDiserVehicleLaneProvider({}, client_factory=NativeClient)
        resumed.load_state_dict(state)
        actual = resumed.capture(RIG * 3, 'train')[0]
        self.assertEqual(second['metadata'], actual['metadata'])
        self.assertNotEqual(first['metadata']['scene_seed'], second['metadata']['scene_seed'])
        self.assertNotEqual(first['metadata']['vehicle_mask_sha256'], second['metadata']['vehicle_mask_sha256'])
        for key in second['targets']:
            np.testing.assert_array_equal(second['targets'][key], actual['targets'][key])
        self.assertTrue(provider._client.options['lane_teacher'])
        self.assertEqual(provider._client.options['max_spawn_attempts'], 8)
        self.assertEqual(provider._client.options['warmup_frames'], 0)
        self.assertEqual(provider._client.options['ego_spawn_clearance'], .10)
        self.assertEqual(provider._client.options['spawn_clearance'], .05)
        self.assertEqual(provider._client.options['fix_nnpcs'], 15)
        self.assertFalse(provider._client.options['filter_occluded'])
        self.assertFalse(hasattr(provider, 'assets'))  # no reviewed TRAIN anchor catalog
        self.assertIn('all Town03', provider.provenance['ego_support'])
        self.assertEqual(set(first['inputs']), {'image', 'intrinsics', 'extrinsics'})
        self.assertEqual(first['metadata']['vehicle_target_scope'], 'npc_only')
        self.assertGreater(first['targets']['lane_bev'].sum(), 0)
        self.assertTrue(np.any(first['targets']['lane_valid'] & ~first['targets']['lane_bev'].astype(bool)))

    def test_same_scene_targets_independent_of_candidate_camera_count(self):
        cases = [FreshDiserVehicleLaneProvider({}, client_factory=NativeClient).capture(RIG*n, 'train')[0]
                 for n in (1, 3, 6)]
        for case in cases[1:]:
            for key in case['targets']:
                np.testing.assert_array_equal(case['targets'][key], cases[0]['targets'][key])
        p = FreshDiserVehicleLaneProvider({}, client_factory=NativeClient)
        with self.assertRaises(ValueError):
            p.capture([], 'train')
        self.assertEqual(p.draw_counter, 0)

    def test_empty_known_lane_support_is_preserved_without_retry(self):
        with patch.object(NativeClient, 'unknown', True):
            provider = FreshDiserVehicleLaneProvider({}, client_factory=NativeClient)
            case = provider.capture(RIG, 'train')[0]
        self.assertFalse(case['targets']['lane_valid'].any())
        self.assertEqual(provider.draw_counter, 1)

    def test_wrong_teacher_frame_or_short_population_fails_closed(self):
        original = NativeClient.rollout
        def invalid(client, rig):
            sessions = original(client, rig)
            client.last_capture['lane_teacher']['depth_frame'] = 43
            return sessions
        p = FreshDiserVehicleLaneProvider({}, client_factory=NativeClient)
        with patch.object(NativeClient, 'rollout', invalid):
            with self.assertRaisesRegex(ValueError, 'frame'):
                p.capture(RIG, 'train')
        with self.assertRaises(RuntimeError):
            p.state_dict()
        with self.assertRaises(ValueError):
            FreshDiserVehicleLaneProvider({}, client_factory=Client).capture(RIG, 'train')

    def test_protocol_changes_and_spawn_relaxation_rejected(self):
        for config in ({'protocol': 'mucar_v3_fresh_v1'}, {'max_spawn_attempts':12},
                       {'map_name':'Town05_Opt'}, {'spawn_clearance': .3}):
            with self.assertRaises(ValueError):
                FreshDiserVehicleLaneProvider(config)

    def test_native_development_prepare_load_and_actual_rig_replay(self):
        ref = _DiserDevelopmentCapture({})
        with patch('av_rig_design.simulation.labels.canonical_opendrive_sha256',
                   side_effect=lambda role: ref.assets[role]['catalog']['map_fingerprint']):
            with tempfile.TemporaryDirectory() as directory:
                path = prepare_diser_vehicle_lane_development_bank(Path(directory)/'bank', {},
                    FixtureOwner(), rig=RIG, capture_fn=NativeStaticCapture())
                bank = load_diser_vehicle_lane_development_bank(path)
                self.assertEqual(len(bank['entries']), 4)
                capture = NativeStaticCapture()
                p = FreshDiserVehicleLaneDevelopmentProvider(path, FixtureOwner(), capture_fn=capture)
                one, six = p.capture(RIG, 'design_validation'), p.capture(RIG*6, 'design_validation')
                for a, b in zip(one, six):
                    for key in a['targets']:
                        np.testing.assert_array_equal(a['targets'][key], b['targets'][key])
                    self.assertEqual(a['metadata']['vehicle_target_scope'], 'npc_only')
                capture.pose_shift = 1.
                with self.assertRaisesRegex(ValueError, 'geometry'):
                    p.capture(RIG, 'design_validation')
                p.close()

    def test_native_development_freezes_bank_support_but_rejects_target_drift(self):
        ref = _DiserDevelopmentCapture({})
        with patch('av_rig_design.simulation.labels.canonical_opendrive_sha256',
                   side_effect=lambda role: ref.assets[role]['catalog']['map_fingerprint']):
            with tempfile.TemporaryDirectory() as directory:
                path = prepare_diser_vehicle_lane_development_bank(Path(directory)/'bank', {},
                    FixtureOwner(), rig=RIG, capture_fn=NativeStaticCapture())
                capture = NativeSupportDriftCapture()
                capture.support_drift = True
                provider = FreshDiserVehicleLaneDevelopmentProvider(
                    path, FixtureOwner(), capture_fn=capture)
                one = provider.capture(RIG, 'design_validation')
                six = provider.capture(RIG * 6, 'design_validation')
                self.assertTrue(any(case['metadata']['lane_replay_valid_disagreement_cells'] > 0
                                    for case in one))
                for first, second in zip(one, six):
                    np.testing.assert_array_equal(first['targets']['lane_valid'],
                                                  second['targets']['lane_valid'])
                    self.assertEqual(first['metadata']['lane_target_source'], 'frozen_development_bank')
                    self.assertEqual(first['metadata']['lane_valid_sha256'],
                                     second['metadata']['lane_valid_sha256'])
                capture.paint_drift = 'remove'
                with self.assertRaisesRegex(ValueError, 'paint changed away'):
                    provider.capture(RIG, 'design_validation')
                provider.close()

    def test_native_development_accepts_one_adjacent_paint_cell_only(self):
        ref = _DiserDevelopmentCapture({})
        with patch('av_rig_design.simulation.labels.canonical_opendrive_sha256',
                   side_effect=lambda role: ref.assets[role]['catalog']['map_fingerprint']):
            with tempfile.TemporaryDirectory() as directory:
                path = prepare_diser_vehicle_lane_development_bank(Path(directory)/'bank', {},
                    FixtureOwner(), rig=RIG, capture_fn=NativeStaticCapture())
                capture = NativeSupportDriftCapture()
                capture.paint_drift = 'boundary'
                provider = FreshDiserVehicleLaneDevelopmentProvider(
                    path, FixtureOwner(), capture_fn=capture)
                one = provider.capture(RIG, 'design_validation')
                six = provider.capture(RIG * 6, 'design_validation')
                for first, second in zip(one, six):
                    np.testing.assert_array_equal(first['targets']['lane_bev'],
                                                  second['targets']['lane_bev'])
                    np.testing.assert_array_equal(first['targets']['lane_valid'],
                                                  second['targets']['lane_valid'])
                    self.assertEqual(first['metadata']['lane_replay_paint_disagreement_cells'], 1)
                    self.assertNotEqual(first['metadata']['lane_replay_target_sha256'],
                                        first['metadata']['lane_target_sha256'])
                provider.close()
                for drift, message in (('two', 'more than one'), ('nonlocal', 'away from')):
                    with self.subTest(drift=drift):
                        capture = NativeSupportDriftCapture()
                        capture.paint_drift = drift
                        provider = FreshDiserVehicleLaneDevelopmentProvider(
                            path, FixtureOwner(), capture_fn=capture)
                        with self.assertRaisesRegex(ValueError, message):
                            provider.capture(RIG, 'design_validation')
                        provider.close()


class NativeTeacherSensorTests(unittest.TestCase):
    def test_teacher_registered_for_existing_cleanup_and_measured_pose_checked(self):
        import carla
        from types import SimpleNamespace
        from unittest.mock import Mock
        from av_rig_design.simulation.carla import _spawn_lane_teacher, _lane_teacher_record
        registered, spawned = [], []
        def blueprint(name):
            return SimpleNamespace(id=name, set_attribute=Mock())
        def spawn(bp, pose):
            actor = SimpleNamespace(id=len(spawned) + 1, type_id=bp.id, listen=Mock())
            spawned.append((actor, pose, bp))
            return actor
        world = SimpleNamespace(get_blueprint_library=lambda: SimpleNamespace(find=blueprint), spawn_actor=spawn)
        def register(actor, role):
            registered.append((actor.id, role))
            return actor
        ego = carla.Transform(carla.Location(x=123., y=-45., z=.1), carla.Rotation(yaw=32.))
        sensors = _spawn_lane_teacher(world, ego, register)
        self.assertEqual(len(sensors), 3)
        self.assertTrue(all(role.endswith('_sensor') for _, role in registered))
        self.assertEqual([row[0] for row in registered], [1, 2, 3])
        for actor, pose, bp in spawned:
            self.assertAlmostEqual(pose.location.z, 60.1, places=4)
            self.assertEqual(pose.location.x, 123.)
            self.assertEqual(pose.location.y, -45.)
            self.assertEqual(pose.rotation.pitch, -90.)
            self.assertEqual(pose.rotation.yaw, 32.)
            actor.listen.assert_called_once()
        raw = np.zeros((2, 2, 4), np.uint8).tobytes()
        images = [SimpleNamespace(frame=42, transform=spawned[0][1], width=2, height=2, raw_data=raw)
                  for _ in range(3)]
        record = _lane_teacher_record(images, 42)
        self.assertEqual(record['rgb'].shape, (2, 2, 3))
        self.assertEqual(record['semantic_frame'], 42)
        self.assertEqual(set(record['nonpaint_ground_tags']), {'Sidewalk', 'Terrain'})
        images[2].frame = 43
        with self.assertRaisesRegex(ValueError, 'frames'):
            _lane_teacher_record(images, 42)
        images[2].frame = 42
        images[2].transform = carla.Transform(carla.Location(x=999.))
        with self.assertRaisesRegex(ValueError, 'transforms'):
            _lane_teacher_record(images, 42)

    def test_partial_teacher_spawn_remains_registered_for_owner_cleanup(self):
        import carla
        from types import SimpleNamespace
        from unittest.mock import Mock
        from av_rig_design.simulation.carla import _spawn_lane_teacher
        registered = []
        bp = SimpleNamespace(set_attribute=Mock())
        world = SimpleNamespace(get_blueprint_library=lambda: SimpleNamespace(find=lambda name: bp))
        world.spawn_actor = Mock(side_effect=[SimpleNamespace(id=1, listen=Mock()),
                                              RuntimeError('sensor spawn failed')])
        def register(actor, role):
            registered.append((actor.id, role))
            return actor
        with self.assertRaisesRegex(RuntimeError, 'sensor spawn failed'):
            _spawn_lane_teacher(world, carla.Transform(), register)
        self.assertEqual(registered, [(1, 'lane_rgb_sensor')])
