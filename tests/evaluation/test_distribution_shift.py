"""CPU regressions for the paired density/rig diagnostic; no simulator calls."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'distribution_shift', ROOT / 'scripts/evaluate_ppo_distribution_shift.py')
diag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diag)


class DistributionShiftTest(unittest.TestCase):
    def test_subset_is_repeatable_unique_and_not_always_first_two(self):
        first = diag.nested_indices(20261207)
        self.assertEqual(list(first), list(diag.nested_indices(20261207)))
        self.assertEqual(len(set(first)), 2)
        self.assertTrue(all(0 <= i < 15 for i in first))
        draws = {tuple(diag.nested_indices(seed)) for seed in range(10)}
        self.assertGreater(len(draws), 1)

    def test_metric_threshold_and_valid_mask(self):
        probability = np.array([[.4, .8], [.1, .9]])
        target = np.array([[1, 0], [1, 0]], dtype=bool)
        valid = np.array([[1, 1], [1, 0]], dtype=bool)
        result = diag.metric_counts(probability, target, valid, threshold=.4)
        self.assertEqual(result['tp'], 1)
        self.assertEqual(result['fp'], 1)
        self.assertEqual(result['fn'], 1)
        self.assertAlmostEqual(result['iou'], 1/3)
        self.assertAlmostEqual(result['precision'], .5)
        self.assertAlmostEqual(result['recall'], .5)
        # Altering invalid cells must not change any reported metric/count.
        probability[1, 1] = 0.
        target[1, 1] = True
        self.assertEqual(result, diag.metric_counts(probability, target, valid, threshold=.4))

    def test_replay_records_preserve_actor_identity_and_subset(self):
        actors = [dict(actor_id=i, blueprint='vehicle.test', color='1,2,3',
                       world_pose_carla=np.eye(4).tolist())
                  for i in range(15)]
        for i, actor in enumerate(actors):
            actor['world_pose_carla'][0][3] = float(i)
        records = diag.replay_records({'metadata': {'npc_actors': actors}}, [2, 9])
        self.assertEqual(len(records), 2)
        self.assertEqual([x['pose'][0][3] for x in records], [2., 9.])
        self.assertEqual(set(records[0]), {'blueprint', 'color', 'pose'})
        self.assertEqual(records[1]['color'], '1,2,3')

    def test_factorial_interaction_uses_paired_cells(self):
        rows = []
        for density, rig, iou in [(2, 'random', .2), (2, 'canonical', .3),
                                  (15, 'random', .1), (15, 'canonical', .15)]:
            rows.append(dict(site='fixture', seed=4, model='model', threshold=.4,
                             density=density, rig=rig, vehicle={'iou': iou}, lane={'iou': iou}))
        effects = diag.paired_effects(rows)[0]['vehicle']
        self.assertAlmostEqual(effects['rig_effect_at_2'], .1)
        self.assertAlmostEqual(effects['density_effect_random'], -.1)
        self.assertAlmostEqual(effects['interaction'], -.05)
        with self.assertRaises(ValueError):
            diag.paired_effects(rows[:-1])

    def test_visibility_distinguishes_unknown_from_out_of_view(self):
        # Optical camera looks along CARLA +x. The foreground cuboid is in front.
        import sys
        sys.path.insert(0, str(ROOT))
        box = np.array([[4, 6, 6, 4, 4, 6, 6, 4],
                        [-1, -1, 1, 1, -1, -1, 1, 1],
                        [-1, -1, -1, -1, 1, 1, 1, 1], [1]*8], float)
        optical = np.array([[0, 1, 0, 0], [0, 0, -1, 0],
                            [1, 0, 0, 0], [0, 0, 0, 1]], float)
        raw = dict(vehicle_boxes_ego_carla=box[None], ego_world_pose_carla=np.eye(4),
                   intrinsics=np.array([[[200, 0, 200], [0, 200, 112], [0, 0, 1]]], float),
                   extrinsics=(optical @ np.diag([1., -1, 1, 1]))[None],
                   camera_semantic_ids=np.zeros((1, 224, 400), np.uint8),
                   camera_depth_m=np.full((1, 224, 400), 5., np.float32))
        _, evidence = diag.visibility_regions(raw, [10])
        self.assertEqual(evidence[0]['group'], 'unknown')
        raw['camera_semantic_ids'][0, 112, 200] = 10
        _, evidence = diag.visibility_regions(raw, [10])
        self.assertEqual(evidence[0]['group'], 'visible')
        raw['vehicle_boxes_ego_carla'][0, 0] *= -1
        _, evidence = diag.visibility_regions(raw, [10])
        self.assertEqual(evidence[0]['group'], 'nonvisible')

    def test_frozen_guard_catches_nonpersistent_buffer_mutation(self):
        import torch
        class Fixture(torch.nn.Module):
            def __init__(self, mutate):
                super().__init__()
                self.register_buffer('counter', torch.zeros(1), persistent=False)
                self.mutate = mutate
            def forward(self, inputs):
                if set(inputs) != {'image', 'intrinsics', 'extrinsics'}:
                    raise AssertionError('Annotations leaked into inference')
                if self.mutate:
                    self.counter.add_(1)
                return {'bev': torch.zeros(1, 1, 200, 200),
                        'lane': torch.zeros(1, 1, 200, 200)}
        raw = dict(image=np.zeros((1, 3, 224, 400), np.uint8),
                   intrinsics=np.eye(3)[None], extrinsics=np.eye(4)[None],
                   vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
                   ego_world_pose_carla=np.eye(4),
                   camera_semantic_ids=np.zeros((1, 224, 400), np.uint8),
                   camera_depth_m=np.ones((1, 224, 400), np.float32),
                   bev=np.zeros((1, 200, 200), np.uint8))
        reference = dict(lane_bev=raw['bev'], lane_valid=np.ones_like(raw['bev'], bool))
        diag.score_raw(Fixture(False).eval(), raw, reference, [10])
        with self.assertRaisesRegex(ValueError, 'Frozen model state changed'):
            diag.score_raw(Fixture(True).eval(), raw, reference, [10])

    def test_scene_pairing_rejects_target_identity_and_pose_drift(self):
        from copy import deepcopy
        raw = dict(ego_world_pose_carla=np.eye(4),
                   static_vehicle_boxes_world_carla=np.empty((0,8,3)),
                   static_vehicle_boxes_ego_carla=np.empty((0,4,8)),
                   npc_vehicle_boxes_ego_carla=np.zeros((2,4,8)),
                   bev=np.zeros((1,200,200), np.uint8),
                   metadata=dict(map_fingerprint='map', approach_id='approach', weather={},
                       actual_signal_state='Red', static_vehicle_geometry_sha256='static',
                       ego_blueprint='vehicle.ego', ego_color='1,2,3',
                       world_settings=dict(fixed_delta_seconds=.05, synchronous_mode=True,
                                           no_rendering_mode=False),
                       npc_actors=[dict(blueprint='vehicle.car', color='1,2,3',
                                        world_pose_carla=np.eye(4).tolist()) for _ in range(2)]))
        diag.assert_scene_match(raw, deepcopy(raw))
        for change in ('target', 'pose', 'identity', 'weather'):
            candidate = deepcopy(raw)
            if change == 'target': candidate['bev'][0, 0, 0] = 1
            elif change == 'pose': candidate['npc_vehicle_boxes_ego_carla'][0, 0, 0] += .01
            elif change == 'identity': candidate['metadata']['npc_actors'][0]['blueprint'] = 'vehicle.other'
            else: candidate['metadata']['weather']['cloudiness'] = 90.
            with self.assertRaises(ValueError, msg=change):
                diag.assert_scene_match(raw, candidate)

    def test_atomic_capture_publication_does_not_overwrite(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'capture.npz'
            diag.save_raw(path, {'image': np.zeros((1,), np.uint8), 'metadata': {'frame': 1}})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                diag.save_raw(path, {'image': np.ones((1,), np.uint8), 'metadata': {'frame': 2}})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(diag.read_raw(path)['metadata']['frame'], 1)


if __name__ == '__main__':
    unittest.main()
