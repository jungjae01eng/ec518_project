"""Offline integration checks of the shared capture, reward and TRAIN-update boundary."""

from copy import deepcopy
import random
import unittest

import numpy as np
import torch

from tests.fixtures.pipeline import CaptureProvider, TinyPM, canonical_fixture
from tests.fixtures.checkpoints import assert_equal
from av_rig_design.camera_design.space import camera_action_spec
from av_rig_design.pipeline.environment import MultiTaskCameraEnv


def make_env(objective='joint', provider=None, **kwargs):
    model = TinyPM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10)
    env = MultiTaskCameraEnv(model, optimizer, scheduler, provider or CaptureProvider(),
                             objective=objective, episode_len=2, **kwargs)
    return env


class MultiTaskCameraTest(unittest.TestCase):
    def test_vehicle_bank_updates_each_distinct_target_and_reports_no_auxiliary_metrics(self):
        def vehicle_cases(cases, role):
            for index, case in enumerate(cases):
                case['targets'] = {'vehicle_bev': case['targets']['vehicle_bev']}
                case['targets']['vehicle_bev'][:, :, :index + 1, :] = 0
                case['metadata'].update(task_scope='vehicle_only', vehicle_target_scope='npc_only',
                                        bank_manifest_sha256='a'*64, layout_id=role+str(index))

        env = make_env('vehicle', CaptureProvider(vehicle_cases), supervision='vehicle',
                       loss_coefficients=dict(vehicle=1., lane=0., signal=0.))
        self.addCleanup(env.close)
        before = {name: value.clone() for name, value in env.perception.named_parameters()}
        _, _, _, info = env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(env.optimizer_steps, 2)
        self.assertEqual(len(set(info['training_vehicle_hashes'])), 2)
        self.assertEqual(len(info['validation_vehicle_hashes']), 2)
        self.assertIsNone(info['evaluation']['scores']['lane'])
        self.assertIsNone(info['evaluation']['scores']['signal'])
        self.assertIsNone(info['evaluation']['absent_count'])
        self.assertTrue(torch.equal(before['lane'], env.perception.lane))
        self.assertTrue(torch.equal(before['signal'], env.perception.signal))
        self.assertFalse(torch.equal(before['vehicle'], env.perception.vehicle))
        self.assertEqual(env.state_dict()['configuration']['supervision'], 'vehicle')

        def duplicates(cases, role):
            vehicle_cases(cases, role)
            if role == 'train':
                cases[1]['targets']['vehicle_bev'] = cases[0]['targets']['vehicle_bev'].copy()

        rejected = make_env('vehicle', CaptureProvider(duplicates), supervision='vehicle',
                            loss_coefficients=dict(vehicle=1., lane=0., signal=0.))
        self.addCleanup(rejected.close)
        with self.assertRaisesRegex(ValueError, 'distinct content vehicle masks'):
            rejected.step(np.ones(7, dtype=np.float32))
        self.assertEqual(rejected.optimizer_steps, 0)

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
        for objective in ('vehicle', 'lane', 'signal', 'joint'):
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
        self.assertEqual(rewards['lane'], .5)
        self.assertEqual(rewards['signal'], .5)
        self.assertAlmostEqual(rewards['joint'], 2/3)
        for state in states[1:]:
            for key in state:
                self.assertTrue(torch.equal(state[key], states[0][key]))

    def test_missing_selected_signal_denominator_fails_before_forward_or_update(self):
        env = make_env('signal', CaptureProvider(all_absent=True))
        with self.assertRaisesRegex(ValueError, 'no eligible signal'):
            env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(env.perception.seen_keys, [])
        self.assertEqual(env.optimizer_steps, 0)
        self.assertTrue(env.provider.closed)
        with self.assertRaises(RuntimeError):
            env.reset()

    def test_lane_only_requires_known_cells_and_allows_absent_signals(self):
        env = make_env('lane', CaptureProvider(all_absent=True))
        self.addCleanup(env.close)
        _, reward, _, info = env.step(np.ones(7, dtype=np.float32))
        self.assertEqual(reward, .5)
        self.assertIsNone(info['evaluation']['scores']['signal'])

        def unknown_lane(cases, role):
            for case in cases:
                case['targets']['lane_valid'].fill(False)
                case['targets']['lane_bev'].fill(0)

        unknown = make_env('lane', CaptureProvider(unknown_lane))
        self.addCleanup(unknown.close)
        with self.assertRaisesRegex(ValueError, 'no known lane'):
            unknown.step(np.ones(7, dtype=np.float32))
        self.assertEqual(unknown.perception.seen_keys, [])
        self.assertEqual(unknown.optimizer_steps, 0)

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


    def test_boolean_checkpoint_panel_sizes_are_rejected_before_any_state_changes(self):
        source = make_env()
        self.addCleanup(source.close)
        source.step(np.ones(7, dtype=np.float32))
        saved = source.state_dict()
        target = make_env()
        self.addCleanup(target.close)
        with torch.no_grad():
            target.perception.vehicle.add_(7.)
        target.perception.train()

        def observed_state():
            return deepcopy(dict(environment=target.state_dict(),
                model=target.perception.state_dict(), optimizer=target.optimizer.state_dict(),
                scheduler=target.scheduler.state_dict(),
                modes=[module.training for module in target.perception.modules()],
                seen_keys=target.perception.seen_keys,
                rng=(random.getstate(), np.random.get_state(), torch.get_rng_state())))

        before = observed_state()
        for role in ('train', 'design_validation'):
            corrupted = deepcopy(saved)
            corrupted['panel_sizes'][role] = True
            with self.subTest(role=role), self.assertRaisesRegex(ValueError, 'capture-panel state'):
                target.load_state_dict(corrupted)
            assert_equal(self, before, observed_state())

        # The same genuine integer-count snapshot must remain admissible.
        self.assertEqual(saved['panel_sizes'], dict(train=2, design_validation=2))
        target.load_state_dict(saved)
        assert_equal(self, saved, target.state_dict())


if __name__ == '__main__':
    unittest.main()
