"""Regression for padded and mixed-camera PPO minibatches."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design/cross_view_transformers'))
from models import BEVFeatureExtractor
import models


class CameraEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.counts = []

    def forward(self, batch):
        self.counts.append(batch['image'].shape[1])
        signal = batch['image'].mean((2, 3, 4)) + batch['intrinsics'][..., 0, 0]
        return signal.sum(1)[:, None, None, None].expand(-1, 4, 4, 4)


def extractor():
    # Exercise the production forward method without constructing a second CVT.
    model = object.__new__(BEVFeatureExtractor)
    nn.Module.__init__(model)
    model.dim, model.extractor, model.relu = 4, CameraEncoder(), nn.ReLU()
    for name in ('conv1', 'conv2', 'conv3'):
        layer = nn.Conv2d(4, 4, 1, stride=2)
        nn.init.constant_(layer.weight, .1)
        nn.init.zeros_(layer.bias)
        setattr(model, name, layer)
    return model.eval()


def observations(counts, legacy_axis=True):
    batch = len(counts)
    inputs = dict(image=torch.rand(batch, 6, 3, 4, 4),
                  intrinsics=torch.eye(3)[None, None].repeat(batch, 6, 1, 1),
                  extrinsics=torch.eye(4)[None, None].repeat(batch, 6, 1, 1),
                  cameras=torch.tensor(counts, dtype=torch.uint8)[:, None])
    if legacy_axis:
        for key in ('image', 'intrinsics', 'extrinsics'):
            inputs[key] = inputs[key][:, None]
    return inputs


class PolicyCameraCountsTest(unittest.TestCase):
    def test_separate_policy_extractors_do_not_share_backbone_state(self):
        class OwnedEncoder(nn.Module):
            def __init__(self, backbone, *unused):
                super().__init__()
                self.backbone = backbone

        backbone = nn.Conv2d(3, 4, 1)
        backbone.register_buffer('running', torch.ones(4))
        inputs = torch.ones(1, 3, 4, 4)
        initial_output = backbone(inputs).detach().clone()
        with mock.patch.object(models, 'backbone', backbone), mock.patch.object(models, 'Encoder', OwnedEncoder):
            first, second = BEVFeatureExtractor(None), BEVFeatureExtractor(None)
        before = deepcopy(first.state_dict())
        first_tensors = dict(first.named_parameters()) | dict(first.named_buffers())
        second_tensors = dict(second.named_parameters()) | dict(second.named_buffers())
        for name in first_tensors:
            self.assertNotEqual(first_tensors[name].data_ptr(), second_tensors[name].data_ptr())
        second.load_state_dict({name: value + 1 for name, value in second.state_dict().items()})
        for name, value in before.items():
            self.assertTrue(torch.equal(value, first.state_dict()[name]))
        self.assertTrue(torch.equal(first.extractor.backbone(inputs), initial_output))

    def test_mixed_counts_match_individual_forwards_and_preserve_inputs(self):
        torch.manual_seed(8)
        for legacy_axis in (False, True):
            model = extractor()
            inputs = observations([1, 6, 0, 2], legacy_axis)
            original = deepcopy(inputs)
            actual = model(inputs)
            individual = torch.cat([model({key: value[index:index+1] for key, value in inputs.items()})
                                    for index in range(4)])
            torch.testing.assert_close(actual, individual, rtol=1e-6, atol=1e-6)
            self.assertTrue(torch.equal(actual[2], torch.zeros(4)))
            self.assertNotIn(0, model.extractor.counts)
            for key in inputs:
                self.assertTrue(torch.equal(inputs[key], original[key]))
            order = torch.tensor([3, 1, 0, 2])
            reordered = model({key: value[order] for key, value in inputs.items()})
            torch.testing.assert_close(reordered, actual[order])

    def test_all_actual_views_receive_gradients_and_padding_is_ignored(self):
        model = extractor()
        inputs = observations([1, 2, 6, 0], legacy_axis=False)
        inputs['image'].requires_grad_()
        model(inputs).sum().backward()
        for index, count in enumerate((1, 2, 6, 0)):
            norms = inputs['image'].grad[index].flatten(1).abs().sum(1)
            self.assertTrue((norms[:count] > 0).all())
            self.assertTrue((norms[count:] == 0).all())

    def test_homogeneous_positive_counts_preserve_original_math(self):
        model = extractor()
        for count in (1, 2, 6):
            inputs = observations([count, count], legacy_axis=False)
            batch = {key: inputs[key][:, :count] for key in ('image', 'intrinsics', 'extrinsics')}
            original = model.conv3(model.relu(model.conv2(model.relu(model.conv1(model.extractor(batch))))))
            torch.testing.assert_close(model(inputs), original.reshape(2, 4))

    def test_empty_rigs_and_invalid_counts(self):
        model = extractor()
        self.assertTrue(torch.equal(model(observations([0, 0])), torch.zeros(2, 4)))
        self.assertEqual(model.extractor.counts, [])
        for count in (-1., .5, 7., float('nan')):
            inputs = observations([1])
            inputs['cameras'] = torch.tensor([[count]])
            with self.assertRaisesRegex(ValueError, 'camera count'):
                model(inputs)


if __name__ == '__main__':
    unittest.main()
