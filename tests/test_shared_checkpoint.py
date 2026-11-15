"""Exercise complete vendored PPO + three-task PM continuation on CPU."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from multitask_ppo import MultiTaskCameraEnv, rig_calibration
from rl_utils import learn_multitask_chunk, save_multitask_checkpoint, load_multitask_checkpoint
from stablebaselines3 import PPO
from stablebaselines3.common.torch_layers import BaseFeaturesExtractor
from stablebaselines3.common.vec_env import DummyVecEnv


class CheckpointPM(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([-.2, .1, .3]))
        self.dropout = nn.Dropout(.2)
        self.register_buffer('seen', torch.tensor(0), persistent=False)

    def forward(self, inputs):
        if self.training:
            self.seen.add_(1)
        logits = self.dropout(self.logits)
        return dict(bev=logits[0].expand(1, 1, 200, 200),
                    lane=logits[1].expand(1, 1, 200, 200), signal=logits[None])


class CheckpointFeatures(BaseFeaturesExtractor):
    """Small policy used only to verify PPO plumbing, not the native CVT policy."""
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=2)

    def forward(self, observations):
        image = observations['image'].flatten(1).mean(1)
        return torch.stack((image, observations['cameras'].flatten().float()/6), dim=1)


class CheckpointProvider:
    kind = 'replay'
    provenance = dict(purpose='synthetic_checkpoint_regression')
    partitions = dict(train={('train-map', 1)}, design_validation={('val-map', 2)}, test=set())

    def __init__(self):
        self.calls = 0

    def capture(self, rig, role):
        self.calls += 1
        training = role == 'train'
        truth = np.zeros((1, 1, 200, 200), np.float32)
        truth[..., 95:105, 95:105] = 1
        recorded_rig = [[0, 0, 1.5, 0, 0, 90]]
        intrinsics, extrinsics = rig_calibration(recorded_rig)
        return [dict(inputs=dict(image=np.full((1, 1, 3, 224, 400), .3, np.float32),
                    intrinsics=intrinsics, extrinsics=extrinsics),
            targets=dict(vehicle_bev=truth, lane_bev=truth.copy(), lane_valid=np.ones_like(truth, dtype=bool),
                         signal_state=np.array([1], np.int64), signal_eligible=np.array([True])),
            metadata=dict(split='train' if training else 'val', role=role,
                sample_id=role+'-case', map_fingerprint='train-map' if training else 'val-map',
                junction_id=1 if training else 2, snapshot_frame=10, rgb_frame_ids=[10],
                label_frame=10, signal_frame=10, rig_configuration=recorded_rig,
                signal_association=dict(status='unique'), signal_presence=True, signal_presence_valid=True,
                signal_visible=False,
                signal_visibility=[dict(visible=False, visibility_valid=True, in_fov=False,
                                        projection_valid=True, occlusion_checked=False)],
                sample_checksum_verified=True))]

    def state_dict(self):
        return dict(calls=self.calls)

    def load_state_dict(self, state):
        self.calls = state['calls']


def make_environment():
    perception = CheckpointPM().eval()
    optimizer = torch.optim.AdamW(perception.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=20)
    return MultiTaskCameraEnv(perception, optimizer, scheduler, CheckpointProvider(),
                              objective='joint', episode_len=3, allow_replay=True)


def make_policy(environment, presence_bias=2.):
    """Use a tiny real PPO update; negative presence keeps observations unchanged."""
    model = PPO('MultiInputPolicy', DummyVecEnv([lambda: environment]),
        n_steps=2, batch_size=2, n_epochs=1, learning_rate=.001,
        policy_kwargs=dict(features_extractor_class=CheckpointFeatures, net_arch=[8]),
        device='cpu', seed=91)
    with torch.no_grad():
        model.policy.action_net.bias[0] = presence_bias
        model.policy.log_std.fill_(-6)
    return model


def assert_equal(test, left, right):
    if torch.is_tensor(left):
        test.assertTrue(torch.equal(left.cpu(), right.cpu()))
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left:
            assert_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class SharedCheckpointTest(unittest.TestCase):
    def test_intervening_empty_step_or_reset_invalidates_completed_chunk(self):
        for transition in ('step', 'reset'):
            with self.subTest(transition=transition):
                environment = make_environment()
                model = make_policy(environment, presence_bias=-2.)
                learn_multitask_chunk(model, 2)
                self.assertEqual(environment.optimizer_steps, 0)
                before_observation = deepcopy(environment._last_observation)
                before_timesteps = model.num_timesteps
                if transition == 'step':
                    environment.step(-np.ones(7, dtype=np.float32))
                else:
                    environment.reset()
                assert_equal(self, before_observation, environment._last_observation)
                self.assertEqual(before_timesteps, model.num_timesteps)
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / 'stale'
                    with self.assertRaisesRegex(ValueError, 'complete PPO update'):
                        save_multitask_checkpoint(path, model)
                    self.assertFalse(path.exists())
                environment.close()

    def test_old_bundle_without_revision_rebinds_a_fresh_target(self):
        environment = make_environment()
        model = make_policy(environment)
        learn_multitask_chunk(model, 2)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_multitask_checkpoint(Path(temporary) / 'legacy', model)
            # Recreate the previous valid policy format: no process-local token.
            del model._shared_environment_revision
            with (path / 'policy.zip').open('wb') as stream:
                model.save(stream)
            manifest = json.loads((path / 'checkpoint.json').read_text())
            manifest['sha256']['policy.zip'] = hashlib.sha256((path / 'policy.zip').read_bytes()).hexdigest()
            (path / 'checkpoint.json').write_text(json.dumps(manifest))
            payload = torch.load(path / 'training.pt', map_location='cpu')
            self.assertNotIn('_transition_revision', payload['environment'])
            fresh = make_environment()
            restored = load_multitask_checkpoint(path, fresh)
            self.assertIs(type(restored._shared_environment_revision), int)
            self.assertEqual(restored._shared_environment_revision, fresh._transition_revision)
            save_multitask_checkpoint(Path(temporary) / 'rebound', restored)
            learn_multitask_chunk(restored, 2)
            self.assertEqual(restored.num_timesteps, 4)
            fresh.close()
        environment.close()

    def test_early_rejection_preserves_target_and_late_failure_requires_a_fresh_target(self):
        environment = make_environment()
        model = make_policy(environment)
        learn_multitask_chunk(model, 2)
        provenance = dict(purpose='failure_boundary_regression')
        with tempfile.TemporaryDirectory() as temporary:
            path = save_multitask_checkpoint(Path(temporary) / 'checkpoint', model, provenance)
            fresh = make_environment()
            before = deepcopy(fresh.state_dict())
            before_pm = deepcopy(fresh.perception.state_dict())
            before_revision = fresh._transition_revision
            with self.assertRaisesRegex(ValueError, 'provenance'):
                load_multitask_checkpoint(path, fresh, expected_provenance={'different': True})
            assert_equal(self, before, fresh.state_dict())
            assert_equal(self, before_pm, fresh.perception.state_dict())
            self.assertEqual(fresh._transition_revision, before_revision)
            self.assertFalse(fresh._failed)
            original_policy = (path / 'policy.zip').read_bytes()
            (path / 'policy.zip').write_bytes(original_policy + b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_multitask_checkpoint(path, fresh, expected_provenance=provenance)
            assert_equal(self, before, fresh.state_dict())
            assert_equal(self, before_pm, fresh.perception.state_dict())
            self.assertEqual(fresh._transition_revision, before_revision)
            self.assertFalse(fresh._failed)
            (path / 'policy.zip').write_bytes(original_policy)

            # Keep the file/manifest checksum valid, but corrupt a late PM payload.
            original_training = (path / 'training.pt').read_bytes()
            original_manifest = (path / 'checkpoint.json').read_text()
            payload = torch.load(path / 'training.pt', map_location='cpu')
            payload['perception']['model']['logits'] = torch.zeros(4)
            torch.save(payload, path / 'training.pt')
            manifest = json.loads(original_manifest)
            manifest['sha256']['training.pt'] = hashlib.sha256((path / 'training.pt').read_bytes()).hexdigest()
            (path / 'checkpoint.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Model state tensor differs'):
                load_multitask_checkpoint(path, fresh, expected_provenance=provenance)
            self.assertTrue(fresh._failed)
            for operation in (fresh.reset, fresh.state_dict,
                              lambda: fresh.step(-np.ones(7, dtype=np.float32)),
                              lambda: fresh.load_state_dict(before)):
                with self.assertRaises(RuntimeError):
                    operation()
            fresh.close()

            # Discard that target, restore the original trusted bundle, and resume.
            (path / 'training.pt').write_bytes(original_training)
            (path / 'checkpoint.json').write_text(original_manifest)
            replacement = make_environment()
            restored = load_multitask_checkpoint(path, replacement, expected_provenance=provenance)
            self.assertEqual(restored._shared_environment_revision, replacement._transition_revision)
            learn_multitask_chunk(restored, 2)
            self.assertEqual(restored.num_timesteps, 4)
            replacement.close()
        environment.close()

    def test_complete_ppo_pm_provider_and_rng_continuation(self):
        torch.set_num_threads(2)
        torch.manual_seed(91)
        np.random.seed(91)
        random.seed(91)
        environment = make_environment()
        model = PPO('MultiInputPolicy', DummyVecEnv([lambda: environment]),
            n_steps=2, batch_size=2, n_epochs=1, learning_rate=.001,
            policy_kwargs=dict(features_extractor_class=CheckpointFeatures, net_arch=[8]),
            device='cpu', seed=91)
        # Make placements occur so the check really updates all supervised heads.
        with torch.no_grad():
            model.policy.action_net.bias[0] = 2
            model.policy.log_std.fill_(-6)
        learn_multitask_chunk(model, 2)
        self.assertEqual(environment.optimizer_steps, 2)
        self.assertEqual(environment.steps, 2)
        self.assertFalse(environment._done)  # Save after a full PPO update inside an episode.
        provenance = dict(purpose='synthetic_execution_only')
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'checkpoint'
            save_multitask_checkpoint(path, model, provenance)
            # Advance the original path, then reconstruct the same saved boundary.
            learn_multitask_chunk(model, 2)
            expected_policy = deepcopy(model.policy.state_dict())
            expected_optimizer = deepcopy(model.policy.optimizer.state_dict())
            expected_pm = deepcopy(environment.perception.state_dict())
            expected_pm_optimizer = deepcopy(environment.optimizer.state_dict())
            expected_environment = deepcopy(environment.state_dict())
            expected_rng = (random.random(), np.random.rand(), torch.rand(3))

            restored_environment = make_environment()
            restored = load_multitask_checkpoint(path, restored_environment,
                                                 expected_provenance=provenance)
            learn_multitask_chunk(restored, 2)
            assert_equal(self, expected_policy, restored.policy.state_dict())
            assert_equal(self, expected_optimizer, restored.policy.optimizer.state_dict())
            assert_equal(self, expected_pm, restored_environment.perception.state_dict())
            assert_equal(self, expected_pm_optimizer, restored_environment.optimizer.state_dict())
            assert_equal(self, expected_environment, restored_environment.state_dict())
            self.assertEqual(int(environment.perception.seen), int(restored_environment.perception.seen))
            self.assertEqual(environment.scheduler.last_epoch, restored_environment.scheduler.last_epoch)
            self.assertEqual(restored.num_timesteps, 4)
            assert_equal(self, expected_rng, (random.random(), np.random.rand(), torch.rand(3)))
            with self.assertRaisesRegex(ValueError, 'provenance'):
                load_multitask_checkpoint(path, make_environment(), expected_provenance={'other': True})
            with (path / 'policy.zip').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_multitask_checkpoint(path, make_environment())

    def test_rejects_partial_or_changed_chunk_boundaries(self):
        environment = make_environment()
        model = PPO('MultiInputPolicy', DummyVecEnv([lambda: environment]), n_steps=2,
            batch_size=2, n_epochs=1,
            policy_kwargs=dict(features_extractor_class=CheckpointFeatures, net_arch=[8]), device='cpu')
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, 'complete PPO update'):
                save_multitask_checkpoint(Path(temporary) / 'premature', model)
        with self.assertRaisesRegex(ValueError, 'multiple'):
            learn_multitask_chunk(model, 1)
        learn_multitask_chunk(model, 2)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_multitask_checkpoint(Path(temporary) / 'default-provenance', model)
            restored = load_multitask_checkpoint(path, make_environment())
            self.assertEqual(restored.num_timesteps, model.num_timesteps)
        with self.assertRaisesRegex(ValueError, 'chunk schedule'):
            learn_multitask_chunk(model, 4)


if __name__ == '__main__':
    unittest.main()
