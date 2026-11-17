"""Small policy features and state assertions shared by paired continuation tests."""

import numpy as np
import torch

# Initialize the project's vendored-module search paths without constructing models.
import av_rig_design
from stablebaselines3.common.torch_layers import BaseFeaturesExtractor


class CheckpointFeatures(BaseFeaturesExtractor):
    """Small policy used only to verify PPO plumbing, not the native CVT policy."""
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=2)

    def forward(self, observations):
        image = observations['image'].flatten(1).mean(1)
        return torch.stack((image, observations['cameras'].flatten().float()/6), dim=1)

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
