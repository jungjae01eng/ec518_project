"""Exercise the released camera action and repaired perception loop without a simulator."""

from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
import torch

from av_rig_design.camera_design.space import camera_action_spec
from av_rig_design.pipeline.vehicle_baseline import BinarySegmentationLoss, CARLAEnv


class SceneLogits(torch.nn.Module):
    """Each scene has its own weights so its contribution to the FIFO gradient is observable."""

    def __init__(self):
        super().__init__()
        pattern = torch.tensor([[2., -2.], [2., -2.]])
        self.logits = torch.nn.Parameter(pattern.repeat(8, 1, 1, 1))

    def forward(self, observation):
        return {'bev': self.logits[int(observation['scene'])].unsqueeze(0)}


def stub_environment(single_cam=False, update=False):
    # Exercise the real step and reward methods. Only replace CARLA's rendered observations.
    env = object.__new__(CARLAEnv)
    env.single_cam, env.update = single_cam, update
    env.ranges, fixed = camera_action_spec(single_cam)
    if single_cam:
        env.def_x, env.def_y, env.def_yaw = fixed['x'], fixed['y'], fixed['yaw']
    env.rollout_length, env.cam_thresh = 6, .5
    env.mesh = env.direct_cameras = env.viz = env.rescale_reward = False
    env.scale, env.penalty = 1., 0.
    env.steps, env.cameras = 0, []
    env.device = torch.device('cpu')
    env.perception = SceneLogits().eval()
    env.optimizer = torch.optim.SGD(env.perception.parameters(), lr=.005)
    env.scheduler = torch.optim.lr_scheduler.StepLR(env.optimizer, step_size=100)
    env.loss = BinarySegmentationLoss()
    env.buffer = {'obs': [], 'gt': []}
    ground_truth = np.array([[[[1., 1.], [0., 0.]]]], dtype=np.float32)
    env._get_obs = lambda: ({'scene': np.array(env.steps)}, ground_truth, np.zeros_like(ground_truth))
    env.obs_fxn = env._get_obs
    return env


class DiserCameraReferenceTest(unittest.TestCase):
    def test_vehicle_action_to_frozen_iou_and_episode_boundary(self):
        for single in (False, True):
            with self.subTest(single_cam=single), redirect_stdout(StringIO()):
                env = stub_environment(single_cam=single)
                width = len(env.ranges)
                original = env.perception.logits.detach().clone()
                # A raw zero maps to p=0.5 and skips. A later skip keeps a previously placed rig.
                for decision, confidence in enumerate((0., 1., -1., 1., -1., -1.), start=1):
                    action = np.full(width, -1. if decision == 2 else 1.)
                    action[0] = confidence
                    _, reward, done, _ = env.step(action)
                    self.assertEqual(done, decision == 6)
                    self.assertAlmostEqual(reward, 0. if decision == 1 else 1. / 3.)
                    expected_count = 0 if decision == 1 else (1 if single or decision < 4 else 2)
                    self.assertEqual(len(env.cameras), expected_count)
                    if decision in (2, 4):
                        end = 0 if decision == 2 else 1
                        expected = [bounds[end] for bounds in env.ranges[1:]]
                        if single:
                            z, pitch, fov = expected
                            expected = [env.def_x, env.def_y, z, pitch, env.def_yaw, fov]
                        np.testing.assert_allclose(env.cameras[-1], expected, rtol=0, atol=1e-8)
                env.reset()
                self.assertEqual(env.steps, 0)
                self.assertEqual(env.cameras, [])
                self.assertEqual(env.buffer, {'obs': [], 'gt': []})
                self.assertTrue(torch.equal(original, env.perception.logits))

    def test_two_real_updates_per_decision_use_all_six_records_across_reset(self):
        env = stub_environment(update=True)
        truth = np.array([[[[1., 1.], [0., 0.]]]], dtype=np.float32)
        for scene in range(7):
            data = {'scene': np.array(scene)}
            before = env.perception.logits.detach().clone()
            self.assertTrue(np.isfinite(env._train(data, truth)))
            data['scene'][...] = -1
            expected = list(range(max(0, scene - 5), scene + 1))
            self.assertEqual([int(item['scene']) for item in env.buffer['obs']], expected)
            changed = (before != env.perception.logits.detach()).flatten(1).any(1)
            self.assertEqual(changed.nonzero().flatten().tolist(), expected)
            self.assertEqual(env.scheduler.last_epoch, 2 * (scene + 1))
            self.assertFalse(env.perception.training)
            if scene == 5:
                with redirect_stdout(StringIO()):
                    env.reset()
                self.assertEqual(len(env.buffer['obs']), 6)
