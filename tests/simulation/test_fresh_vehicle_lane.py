"""CPU fixtures for reviewed two-task acquisition and matched VAL replay."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.simulation.contracts import rig_calibration
from av_rig_design.simulation.fresh import (
    FreshVehicleLaneProvider, FreshVehicleLaneDevelopmentProvider,
    load_vehicle_lane_development_bank, prepare_vehicle_lane_development_bank,
)
from av_rig_design.simulation.labels import build_lane_bev, build_vehicle_bev, static_vehicle_boxes_to_ego
from tests.fixtures.geometry import box

RIG = [[0., 0., 1.5, 0., 0., 90.]]


class FixtureOwner:
    def __init__(self):
        self.closed = False
        self.calls = []

    def client_for(self, role):
        self.calls.append(role)
        return SimpleNamespace(get_world=lambda: SimpleNamespace(
            get_map=lambda: SimpleNamespace(to_opendrive=lambda: role))), 7

    @contextmanager
    def ambient_lights(self, client, role):
        yield {}

    def close(self):
        self.closed = True


class FixtureCapture:
    """Produce raw collector fields; label reconstruction is tested separately."""
    def __init__(self):
        self.calls = []
        self.mutate = None
        self.pose_shift = 0.

    def __call__(self, client, plan, catalog, approach, rig, seed, phase, **kwargs):
        self.calls.append((seed, deepcopy(rig), deepcopy(kwargs.get('recorded_npcs'))))
        root = Path(__file__).resolve().parents[2] / 'av_rig_design/configs/multitask_reference'
        split = catalog['split']
        review = json.loads((root / 'reviews' / split / 'review.json').read_text())
        ego = np.asarray(review['approaches'][approach['approach_id']]['pose'])
        n, frame = len(rig), 42
        static_world = np.zeros((catalog['static_vehicle_component_count'],8,3),np.float64)
        static_world[:,:,0] = 500.  # Out-of-grid map components are still inventoried.
        static = static_vehicle_boxes_to_ego(static_world,ego)
        K, E = rig_calibration(rig)
        rng = np.random.RandomState(seed)
        npc = np.repeat(np.array(box([8, 8, 6, 6], [2, 0, 0, 2]))[None], 15, axis=0)
        npc[:, 0] += rng.uniform(-3, 3)
        lane = np.zeros((1, 200, 200), np.uint8)
        valid = kwargs['lane_negative_valid'][None].copy()
        first = np.argwhere(valid)[0]
        lane[tuple(first)] = 1
        poses = kwargs.get('recorded_npcs') or [dict(blueprint='vehicle.fixture', color='1,2,3',
            pose=ego.tolist()) for _ in range(15)]
        actors = [dict(actor_id=i, blueprint=row['blueprint'], color=row['color'],
                       world_pose_carla=deepcopy(row['pose'])) for i, row in enumerate(poses)]
        actors[0]['world_pose_carla'][0][3] += self.pose_shift
        signals = {}
        if approach['signal_opendrive_id'] is not None:
            signals[str(approach['signal_opendrive_id'])] = dict(state='Red', frozen=True)
        cleanup = dict(completed=True, cleanup_errors=[])
        kwargs['cleanup_record'].update(cleanup)
        metadata = dict(snapshot_frame=frame, label_frame=frame, lane_source_frame=frame,
            map_fingerprint=catalog['map_fingerprint'], map_name=catalog['map_name'],
            approach_id=approach['approach_id'], junction_id=approach['junction_id'],
            vehicle_label_scope=plan['vehicle_label_scope'], static_vehicle_geometry_sha256=catalog['static_vehicle_geometry_sha256'],
            actual_npcs=15, requested_npcs=15, npc_actors=actors, cleanup=cleanup,
            scene_seed=seed, static_vehicle_component_count=len(static),
            ego_blueprint='vehicle.tesla.model3', ego_color=None, weather={'cloudiness':float(rng.uniform())},
            world_settings={'fixed_delta_seconds':.05}, actual_signal_state='Red' if phase == 0 else None,
            frame_observation=dict(snapshot_frame=frame, world_episode_id=7, signals=signals),
            teacher_ground_z=float(ego[2,3]), roadline_tag=6, teacher_depth_convention='optical_z', max_ground_error_m=.15)
        arrays = dict(metadata=metadata, snapshot_frame=np.array(frame),
            image=np.full((n, 3, 224, 400), 127, np.uint8), intrinsics=K[0], extrinsics=E[0],
            rgb_frame_ids=np.full(n, frame), semantic_frame_ids=np.full(n, frame), depth_frame_ids=np.full(n, frame),
            teacher_frame=np.array(frame), rig_configuration=np.asarray(rig), ego_world_pose_carla=ego,
            teacher_negative_valid=kwargs['lane_negative_valid'], teacher_semantic_ids=np.zeros((2048,2048),np.uint8),
            teacher_depth_m=np.full((2048,2048),60.,np.float32), teacher_intrinsics=np.array([[1024,0,1024],[0,1024,1024],[0,0,1.]]),
            teacher_sensor_to_world=np.eye(4), camera_semantic_ids=np.zeros((n,224,400),np.uint8),
            camera_depth_m=np.ones((n,224,400),np.float32), npc_vehicle_boxes_ego_carla=npc,
            static_vehicle_boxes_world_carla=static_world, static_vehicle_boxes_ego_carla=static,
            vehicle_boxes_ego_carla=np.concatenate((npc,static)), bev=build_vehicle_bev(np.concatenate((npc,static)), plan['bev'])[0], lane_bev=lane, lane_valid=valid)
        if self.mutate:
            self.mutate(arrays)
        return arrays


class FreshVehicleLaneTests(unittest.TestCase):
    def setUp(self):
        self.owner, self.capture = FixtureOwner(), FixtureCapture()
        self.provider = FreshVehicleLaneProvider({}, capture_owner=self.owner, capture_fn=self.capture)
        self.map_patch = patch('av_rig_design.simulation.labels.canonical_opendrive_sha256',
            side_effect=lambda role:self.provider.assets[role]['catalog']['map_fingerprint'])
        self.lane_patch = patch('av_rig_design.data_collection.collector.replay_saved_lane',
            side_effect=lambda arrays, metadata, mask:(arrays['lane_bev'].copy(), arrays['lane_valid'].copy(), {}))
        self.map_patch.start()
        self.lane_patch.start()
        self.addCleanup(self.map_patch.stop)
        self.addCleanup(self.lane_patch.stop)

    def test_lazy_asset_admission_and_distinct_static_protocol(self):
        self.assertFalse(self.owner.calls)
        self.assertIn('static', self.provider.provenance['acquisition_difference'])
        self.assertEqual(self.provider.plan['scene']['spawn_clearance_m'], .3)
        self.assertEqual(set(self.provider.assets), {'train','design_validation'})
        with self.assertRaises(ValueError):
            FreshVehicleLaneProvider({'test_map':'Town01_Opt'})
        with self.assertRaises(ValueError):
            FreshVehicleLaneProvider({'spawn_clearance':.1})

    def test_fresh_three_target_case_and_rng_continuation(self):
        first = self.provider.capture(RIG, 'train')[0]
        state = self.provider.state_dict()
        expected = self.provider.capture(RIG * 3, 'train')[0]
        resumed = FreshVehicleLaneProvider({}, capture_owner=FixtureOwner(), capture_fn=FixtureCapture())
        resumed.load_state_dict(state)
        actual = resumed.capture(RIG * 3, 'train')[0]
        self.assertEqual(first['targets']['lane_valid'].dtype, bool)
        self.assertEqual(set(first['targets']), {'vehicle_bev','lane_bev','lane_valid'})
        self.assertNotEqual(first['metadata']['scene_id'], actual['metadata']['scene_id'])
        self.assertEqual(expected['metadata'], actual['metadata'])
        for key in expected['targets']:
            np.testing.assert_array_equal(expected['targets'][key], actual['targets'][key])
        self.assertNotIn('signal_state', first['targets'])
        self.assertEqual(actual['inputs']['image'].shape,(1,3,3,224,400))

    def test_failed_label_frame_pose_or_cleanup_poison_capture(self):
        mutations = [lambda a:a['semantic_frame_ids'].__setitem__(0, 41),
            lambda a:a['ego_world_pose_carla'].__setitem__((0,3), 1000),
            lambda a:a['lane_valid'].fill(False),
            lambda a:a['metadata']['cleanup']['cleanup_errors'].append('fixture stop failure'),
            lambda a:a['bev'].fill(0),
            lambda a:a.pop('teacher_depth_m')]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                capture = FixtureCapture()
                capture.mutate = mutate
                provider = FreshVehicleLaneProvider({}, capture_owner=FixtureOwner(), capture_fn=capture)
                with self.assertRaises((ValueError, RuntimeError, KeyError)):
                    provider.capture(RIG,'train')
                with self.assertRaises(RuntimeError):
                    provider.state_dict()
                self.assertIsNotNone(provider.last_failure)
                provider.close()

    def test_pose_reconstruction_lane_positive_negative_and_invalid_depth(self):
        # Exercise the real collector lane builder at one reviewed rotated anchor.
        self.lane_patch.stop()
        arrays = self.capture(None,self.provider.plan,self.provider.assets['train']['catalog'],
            self.provider.assets['train']['catalog']['approaches'][0], RIG, 7, 0,
            lane_negative_valid=next(iter(self.provider.assets['train']['masks'].values())), cleanup_record={})
        ego = arrays['ego_world_pose_carla']
        teacher_pose = ego.copy()
        teacher_pose[:3,:3] = ego[:3,:3] @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
        teacher_pose[2,3] += 60.
        arrays['teacher_sensor_to_world'] = teacher_pose
        arrays['teacher_semantic_ids'][1000:1020,1000:1020] = 6
        from av_rig_design.data_collection.collector import replay_saved_lane
        lane, valid, _ = replay_saved_lane(arrays, arrays['metadata'],arrays['teacher_negative_valid'])
        self.assertTrue(lane.any())
        self.assertTrue(np.any(valid & ~lane.astype(bool)))
        self.assertFalse(np.any(lane[~valid]))
        arrays['teacher_semantic_ids'].fill(0)
        no_paint, known, _ = replay_saved_lane(arrays, arrays['metadata'],arrays['teacher_negative_valid'])
        self.assertFalse(no_paint.any())
        self.assertTrue(known.any())
        arrays['teacher_depth_m'].fill(np.nan)
        no_lane, unknown, _ = replay_saved_lane(arrays, arrays['metadata'],arrays['teacher_negative_valid'])
        self.assertFalse(unknown.any())
        self.assertFalse(no_lane.any())
        self.lane_patch.start()

    def test_real_teacher_labels_flow_through_provider_without_signal_targets(self):
        # Full adapter path with real teacher reprojection, not the label mock.
        self.lane_patch.stop()
        from av_rig_design.data_collection.collector import replay_saved_lane
        def real_teacher(arrays):
            ego=arrays['ego_world_pose_carla']
            pose=ego.copy()
            pose[:3,:3]=ego[:3,:3] @ np.array([[0,0,1],[0,1,0],[-1,0,0]])
            pose[2,3]+=60.
            arrays['teacher_sensor_to_world']=pose
            arrays['teacher_semantic_ids'][1000:1020,1000:1020]=6
            lane,valid,_=replay_saved_lane(arrays,arrays['metadata'],arrays['teacher_negative_valid'])
            arrays.update(lane_bev=lane,lane_valid=valid)
        self.capture.mutate=real_teacher
        case=self.provider.capture(RIG,'train')[0]
        self.assertGreater(case['targets']['lane_bev'].sum(),0)
        self.assertTrue(np.any(case['targets']['lane_valid'] & ~case['targets']['lane_bev'].astype(bool)))
        self.assertEqual(set(case['inputs']),{'image','intrinsics','extrinsics'})
        self.assertEqual(set(case['targets']),{'vehicle_bev','lane_bev','lane_valid'})
        self.lane_patch.start()

    def test_prepare_load_and_variable_rig_replay_validate_actual_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = prepare_vehicle_lane_development_bank(Path(directory)/'bank',{},FixtureOwner(),
                rig=RIG,capture_fn=FixtureCapture())
            bank = load_vehicle_lane_development_bank(path)
            self.assertEqual(len(bank['panels']['design_validation']),4)
            capture = FixtureCapture()
            provider = FreshVehicleLaneDevelopmentProvider(path,FixtureOwner(),capture_fn=capture)
            one = provider.capture_extended_validation(RIG)
            six = provider.capture_extended_validation(RIG * 6)
            self.assertEqual(one[0]['metadata']['scene_signature'],six[0]['metadata']['scene_signature'])
            self.assertEqual(six[0]['inputs']['image'].shape,(1,6,3,224,400))
            self.assertTrue(all(row[2] is not None for row in capture.calls))
            capture.pose_shift=.01
            with self.assertRaisesRegex(ValueError,'geometry or fixed targets'):
                provider.capture_extended_validation(RIG)
            provider.close()
            payload=path.parent/bank['entries'][0]['payload']
            with payload.open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError,'checksum'):
                load_vehicle_lane_development_bank(path)

    def test_preparation_preserves_capture_error_when_cleanup_also_fails(self):
        owner=FixtureOwner()
        count=[]
        def close():
            count.append(1)
            raise RuntimeError('owner cleanup failed')
        owner.close=close
        capture=FixtureCapture()
        def fail(arrays):
            raise ValueError('primary capture failed')
        capture.mutate=fail
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'failed'
            with self.assertRaisesRegex(ValueError,'primary capture failed'):
                prepare_vehicle_lane_development_bank(output,{},owner,rig=RIG,capture_fn=capture)
            self.assertEqual(len(count),1)
            failure=json.loads((output/'failure.json').read_text())
            self.assertIn('owner cleanup failed',failure['cleanup_errors'][0])
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'complete.json').exists())

    def test_successful_capture_but_failed_owner_cleanup_has_no_complete_receipt(self):
        owner=FixtureOwner()
        calls=[]
        def close():
            calls.append(1)
            raise RuntimeError('final owner cleanup failed')
        owner.close=close
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'failed-close'
            with self.assertRaisesRegex(RuntimeError,'final owner cleanup failed'):
                prepare_vehicle_lane_development_bank(output,{},owner,rig=RIG,capture_fn=FixtureCapture())
            self.assertEqual(len(calls),1)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'complete.json').exists())
            self.assertIn('final owner cleanup failed',(output/'failure.json').read_text())

    def test_legacy_vehicle_bank_and_incomplete_capture_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'manifest.json'
            path.write_text(json.dumps({'protocol':'vehicle_bank_long_v1'}))
            with self.assertRaisesRegex(ValueError,'lane-qualified'):
                load_vehicle_lane_development_bank(path)
            capture=FixtureCapture()
            capture.mutate=lambda a:a['metadata']['cleanup']['cleanup_errors'].append('fail')
            output=Path(directory)/'new'
            with self.assertRaises(RuntimeError):
                prepare_vehicle_lane_development_bank(output,{},FixtureOwner(),rig=RIG,capture_fn=capture)
            self.assertTrue((output/'INCOMPLETE').exists())
            self.assertFalse((output/'complete.json').exists())


if __name__ == '__main__':
    unittest.main()
