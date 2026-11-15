"""Focused offline checks of task isolation, reward semantics and capture state."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from multitask_ppo import (MultiTaskCameraEnv, camera_action_spec, evaluate_cases,
                           rig_calibration, validate_capture_case)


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


def make_env(objective='joint', provider=None, **kwargs):
    model = TinyPM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
    env = MultiTaskCameraEnv(model, optimizer, scheduler, provider or CaptureProvider(),
                             objective=objective, episode_len=2, **kwargs)
    return env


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


class MultiTaskCameraTest(unittest.TestCase):
    def test_canonical_lineage_is_explicit_and_current_dynamic_frames_remain_required(self):
        rig = [[0., 0., 1.5, 0., 0., 90.]]
        provider = CaptureProvider()
        original = provider.case(rig, 'design_validation', 0)
        canonical, contract = canonical_fixture(original)
        # Source frame77 in another world is distinct from current RGB frame10.
        self.assertEqual(validate_capture_case(canonical, 'design_validation', provider.partitions,
                                               'live', rig, contract), 'design_validation0')
        with self.assertRaisesRegex(ValueError, 'target protocol'):
            validate_capture_case(canonical, 'design_validation', provider.partitions, 'live', rig)
        with self.assertRaisesRegex(ValueError, 'target protocol'):
            validate_capture_case(original, 'design_validation', provider.partitions, 'live', rig, contract)
        fresh_stale = deepcopy(original)
        fresh_stale['metadata']['lane_source_frame'] = 77
        with self.assertRaisesRegex(ValueError, 'lane/calibration lineage'):
            validate_capture_case(fresh_stale, 'design_validation', provider.partitions, 'live', rig)
        for field in ('label_frame', 'signal_frame', 'calibration_frame'):
            changed = deepcopy(canonical)
            changed['metadata'][field] = 77
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)

    def test_canonical_contract_rejects_tampered_targets_partition_pose_and_lineage(self):
        rig = [[0., 0., 1.5, 0., 0., 90.]]
        provider = CaptureProvider()
        original, contract = canonical_fixture(provider.case(rig, 'design_validation', 0))
        for name in ('vehicle_bev', 'lane_bev', 'lane_valid'):
            changed = deepcopy(original)
            index = (0, 0, 1, 0) if name == 'lane_valid' else (0, 0, 0, 0)
            changed['targets'][name][index] = 1 - changed['targets'][name][index]
            with self.subTest(target=name), self.assertRaisesRegex(ValueError, 'target hash'):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)
        for field, value in (('contract_sha256', 'd'*64), ('key', 'train:other'),
                             ('source_frame', 78), ('source_world_episode_id', 'different-world'),
                             ('annotation_id', 'different-annotation')):
            changed = deepcopy(original)
            changed['metadata']['lane_annotation'][field] = value
            with self.subTest(lineage=field), self.assertRaises(ValueError):
                validate_capture_case(changed, 'design_validation', provider.partitions, 'live', rig, contract)
        wrong = deepcopy(contract)
        next(iter(wrong['entries'].values()))['partition'] = ['train-map', 1]
        with self.assertRaisesRegex(ValueError, 'partition'):
            validate_capture_case(original, 'design_validation', provider.partitions, 'live', rig, wrong)
        moved = deepcopy(original)
        moved['metadata']['ego_world_pose_carla'] = np.eye(4).tolist()
        moved['metadata']['ego_world_pose_carla'][0][3] = 2.1e-4
        with self.assertRaisesRegex(ValueError, 'ego poses'):
            validate_capture_case(moved, 'design_validation', provider.partitions, 'live', rig, contract)

    def test_fresh_checkpoint_configuration_does_not_gain_canonical_fields(self):
        env = make_env()
        state = env.state_dict()
        self.assertNotIn('annotation_contract', state['configuration'])
        canonical = make_env()
        _, canonical.provider.canonical_contract = canonical_fixture(
            canonical.provider.case([[0., 0., 1.5, 0., 0., 90.]], 'design_validation', 0))
        with self.assertRaisesRegex(ValueError, 'protocol/provenance'):
            canonical.load_state_dict(state)
        env.close()
        canonical.close()

    def test_transition_revision_is_local_and_updates_only_on_successful_transitions(self):
        env = make_env()
        self.assertEqual(env._transition_revision, 0)
        env.reset()
        self.assertEqual(env._transition_revision, 1)
        env.step(-np.ones(7, dtype=np.float32))
        self.assertEqual(env._transition_revision, 2)
        state = env.state_dict()
        self.assertNotIn('_transition_revision', state)
        self.assertNotIn('_transition_revision', state['configuration'])
        env.load_state_dict(state)
        self.assertEqual(env._transition_revision, 3)
        corrupted = deepcopy(state)
        corrupted['steps'] = -1
        with self.assertRaises(ValueError):
            env.load_state_dict(corrupted)
        self.assertEqual(env._transition_revision, 3)
        env.close()

    def test_boolean_pm_update_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            make_env(updates_per_case=True)

    def test_forward_camera_calibration_has_expected_optical_axes_and_pixel_center(self):
        intrinsics, extrinsics = rig_calibration([[0., 0., 1.5, 0., 0., 90.]])
        np.testing.assert_allclose(intrinsics[0, 0], [[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
        np.testing.assert_allclose(extrinsics[0, 0], [[0., -1., 0., 0.], [0., 0., -1., 1.5],
                                                   [1., 0., 0., 0.], [0., 0., 0., 1.]])

    def test_action_spec_preserves_native_bounds_and_single_camera_fixed_dimensions(self):
        ranges, fixed = camera_action_spec(False)
        self.assertEqual(ranges[3], [1.385296, 1.885296])
        self.assertEqual(fixed, {})
        single = make_env(single_cam=True)
        single.step(np.ones(4, dtype=np.float32))
        _, fixed = camera_action_spec(True)
        self.assertEqual(single.cameras[0], [fixed['x'], fixed['y'], 1.99491291905, 20., fixed['yaw'], 120.])
        self.assertEqual(single.optimizer_steps, 2)
        single.close()

    def test_objectives_change_only_reward_and_all_three_task_parameters_update(self):
        states, rewards = [], {}
        for objective in ('vehicle', 'signal', 'joint'):
            env = make_env(objective)
            before = {key: value.clone() for key, value in env.perception.state_dict().items()}
            observation, reward, done, info = env.step(np.ones(7, dtype=np.float32))
            states.append(deepcopy(env.perception.state_dict()))
            rewards[objective] = reward
            self.assertEqual(observation['cameras'].tolist(), [1])
            self.assertFalse(done)
            self.assertEqual(env.optimizer_steps, 2)
            self.assertEqual(env.scheduler.last_epoch, 2)
            self.assertEqual(info['evaluation']['signal_visibility']['invisible']['eligible'], 1)
            self.assertEqual(info['evaluation']['phase_counts'], dict(red=1, yellow=1, green=0))
            self.assertTrue(all(keys == {'image', 'intrinsics', 'extrinsics'} for keys in env.perception.seen_keys))
            self.assertFalse(env.perception.training)
            for key, value in states[-1].items():
                self.assertFalse(torch.equal(value, before[key]), key)
            env.close()
        self.assertEqual(rewards['vehicle'], 1.)
        self.assertEqual(rewards['signal'], .5)
        self.assertAlmostEqual(rewards['joint'], 2/3)
        for state in states[1:]:
            for key in state:
                self.assertTrue(torch.equal(state[key], states[0][key]))

    def test_absent_case_is_masked_but_invisible_eligible_case_remains_in_denominator(self):
        provider = CaptureProvider()
        cases = provider.capture([[0., 0., 1.5, 0., 0., 90.]], 'design_validation')
        absent = deepcopy(cases[0])
        absent['targets']['signal_state'][0] = -1
        absent['targets']['signal_eligible'][0] = False
        absent['metadata']['signal_visible'] = None
        absent['metadata']['signal_visibility'] = [dict(visible=None, in_fov=None,
                                                        visibility_valid=False, projection_valid=False,
                                                        occlusion_checked=False)]
        model = TinyPM().train()
        report = evaluate_cases(model, [absent, cases[1]])
        self.assertTrue(model.training)
        self.assertEqual(report['counts']['signal'], dict(correct=0, eligible=1))
        self.assertEqual(report['scores']['signal'], 0.)
        self.assertEqual(report['absent_count'], 1)
        self.assertEqual(report['signal_visibility']['invisible']['eligible'], 1)

    def test_missing_selected_signal_denominator_fails_before_forward_or_update(self):
        env = make_env('signal', CaptureProvider(all_absent=True))
        with self.assertRaisesRegex(ValueError, 'no eligible signal'):
            env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(env.perception.seen_keys, [])
        self.assertEqual(env.optimizer_steps, 0)
        self.assertTrue(env.provider.closed)
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_empty_rig_has_no_capture_no_fitting_and_truthful_zero_camera_placeholder(self):
        env = make_env()
        observation, reward, done, info = env.step(-np.ones(7, dtype=np.float32))
        self.assertEqual(observation['cameras'].tolist(), [0])
        self.assertEqual(reward, 0.)
        self.assertEqual(env.provider.calls, 0)
        self.assertEqual(env.optimizer_steps, 0)
        self.assertEqual(env.perception.seen_keys, [])
        self.assertTrue(info['empty_rig'])
        env.close()

    def test_reserved_split_stale_frame_wrong_rig_and_false_visibility_fail_closed(self):
        mutations = [
            lambda case: case['metadata'].update(split='test'),
            lambda case: case['metadata'].update(map_fingerprint='train-map', junction_id=1),
            lambda case: case['metadata'].update(rgb_frame_ids=[9]),
            lambda case: case['metadata'].update(rig_configuration=[[0., 0., 1.5, 0., 0., 90.]]),
            lambda case: case['metadata']['signal_visibility'][0].update(visibility_valid=False),
            lambda case: case['metadata'].update(signal_visible=False),
            lambda case: case['inputs']['extrinsics'].__setitem__((0, 0, 0, 3), 3.),
        ]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                def transform(cases, role):
                    if role == 'design_validation':
                        mutation(cases[0])
                env = make_env(provider=CaptureProvider(transform))
                with self.assertRaises(ValueError):
                    env.step(np.ones(7, dtype=np.float32))
                self.assertEqual(env.optimizer_steps, 0)
                self.assertEqual(env.perception.seen_keys, [])
                self.assertTrue(env.provider.closed)

    def test_partial_live_capture_failure_cleans_owned_provider_and_prohibits_reuse(self):
        def fail(cases, role):
            raise RuntimeError('controlled capture failure')
        env = make_env(provider=CaptureProvider(fail))
        with self.assertRaisesRegex(RuntimeError, 'controlled capture failure'):
            env.step(np.ones(7, dtype=np.float32))
        self.assertTrue(env.provider.closed)
        with self.assertRaises(RuntimeError):
            env.state_dict()
        with self.assertRaises(RuntimeError):
            env.step(np.ones(7, dtype=np.float32))

    def test_live_panel_scene_targets_cannot_change_with_rig(self):
        provider = CaptureProvider()
        env = make_env(provider=provider)
        env.step(np.ones(7, dtype=np.float32))
        def changed(cases, role):
            cases[0]['targets']['vehicle_bev'][0, 0, 0, 0] = 0
        provider.transform = changed
        before = env.optimizer_steps
        with self.assertRaisesRegex(ValueError, 'targets changed'):
            env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(env.optimizer_steps, before)

    def test_replay_is_explicit_checksum_verified_and_labeled_without_geometry_claim(self):
        provider = CaptureProvider()
        provider.kind = 'replay'
        with self.assertRaisesRegex(ValueError, 'integration-check'):
            make_env(provider=provider)
        env = make_env(provider=provider, allow_replay=True)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            env.step(np.ones(7, dtype=np.float32))
        def admitted(cases, role):
            for case in cases:
                case['metadata']['sample_checksum_verified'] = True
        provider = CaptureProvider(admitted)
        provider.kind = 'replay'
        env = make_env(provider=provider, allow_replay=True)
        _, _, _, info = env.step(np.ones(7, dtype=np.float32))
        self.assertTrue(info['integration_only'])
        self.assertFalse(info['action_dependent_capture'])
        env.close()

    def test_environment_state_roundtrip_preserves_provider_and_space_rng(self):
        env = make_env()
        env.seed(123)
        env.step(np.ones(7, dtype=np.float32))
        state = env.state_dict()
        action = env.action_space.sample()
        observation = env.observation_space.sample()
        random_number = env.np_random.random()
        clone = make_env()
        clone.load_state_dict(state)
        self.assertEqual(clone.optimizer_steps, env.optimizer_steps)
        self.assertEqual(clone.provider.calls, env.provider.calls)
        np.testing.assert_array_equal(clone.action_space.sample(), action)
        self.assertEqual(clone.np_random.random(), random_number)
        for key, value in clone.observation_space.sample().items():
            np.testing.assert_array_equal(value, observation[key])
        self.assertEqual(clone.cameras, env.cameras)
        for key in state['observation']:
            np.testing.assert_array_equal(clone._last_observation[key], state['observation'][key])
        corrupted = deepcopy(state)
        corrupted['cameras'][0][2] = 500
        before = clone.provider.calls
        with self.assertRaisesRegex(ValueError, 'bounds'):
            clone.load_state_dict(corrupted)
        self.assertEqual(clone.provider.calls, before)
        env.close()
        clone.close()

    def test_scheduler_capacity_is_checked_before_any_pm_update(self):
        env = make_env()
        env.scheduler = torch.optim.lr_scheduler.OneCycleLR(env.optimizer, max_lr=.01, total_steps=1)
        with self.assertRaisesRegex(ValueError, 'scheduler horizon'):
            env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(env.optimizer_steps, 0)
        self.assertEqual(env.perception.seen_keys, [])


if __name__ == '__main__':
    unittest.main()
