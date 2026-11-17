"""Shared PM wiring, supervised losses and native task metrics."""

import unittest
from unittest import mock

import numpy as np
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

from tests.fixtures.perception import TinyCVT, TinyPM, camera_inputs, small_targets
from av_rig_design.perception.model import MultiTaskPerception
from av_rig_design.perception.losses import MultiTaskLoss, multitask_loss
from cross_view_transformer.metrics import MaskedLaneIoU, EligibleSignalAccuracy
from cross_view_transformer.common import setup_model_module
from cross_view_transformer.losses import MultipleLoss, BinarySegmentationLoss


class MultitaskPerceptionTest(unittest.TestCase):
    def test_masked_losses_reduce_per_task_and_unknown_cells_have_zero_gradient(self):
        predictions = dict(
            bev=torch.linspace(-1., 1., 8).reshape(2, 1, 2, 2).requires_grad_(),
            lane=torch.linspace(.7, -.5, 8).reshape(2, 1, 2, 2).requires_grad_(),
            signal=torch.tensor([[.2, -.4, .8], [.4, .3, -.2]], requires_grad=True),
        )
        targets = small_targets()
        total, per_sample = multitask_loss(predictions, targets)

        # Independently reconstruct focal loss from BCE and correct-class probability.
        expected = {}
        for output, target in (('bev', 'vehicle_bev'), ('lane', 'lane_bev')):
            bce = F.binary_cross_entropy_with_logits(predictions[output], targets[target], reduction='none')
            probability = torch.sigmoid(predictions[output])
            correct_probability = probability * targets[target] + (1 - probability) * (1 - targets[target])
            focal = bce * (1 - correct_probability).square()
            if output == 'bev':
                expected['vehicle'] = focal.flatten(1).mean(1)
            else:
                valid = targets['lane_valid']
                expected['lane'] = (focal * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
        expected['signal'] = torch.stack([
            -F.log_softmax(predictions['signal'][0], dim=0)[2],
            predictions['signal'][1].sum() * 0,
        ])
        for task in ('vehicle', 'lane', 'signal'):
            self.assertTrue(torch.allclose(per_sample[task], expected[task], atol=1e-7))
        # Missing supervision contributes neither loss nor a denominator sample.
        expected_total = expected['vehicle'].mean() + expected['lane'][0] + expected['signal'][0]
        self.assertTrue(torch.allclose(total, expected_total, atol=1e-7))
        total.backward()
        self.assertTrue(torch.isfinite(predictions['bev'].grad).all())
        self.assertGreater(float(predictions['bev'].grad[0].abs().sum()), 0.)
        self.assertEqual(float(predictions['lane'].grad[~targets['lane_valid']].abs().sum()), 0.)
        self.assertGreater(float(predictions['lane'].grad[targets['lane_valid']].abs().sum()), 0.)
        self.assertEqual(float(predictions['signal'].grad[1].abs().sum()), 0.)

    def test_all_unknown_lane_and_ineligible_signals_remain_finite(self):
        targets = small_targets()
        targets['lane_valid'][:] = False
        targets['signal_eligible'][:] = False
        targets['signal_state'][:] = -1
        predictions = dict(
            bev=torch.zeros(2, 1, 2, 2, requires_grad=True),
            lane=torch.zeros(2, 1, 2, 2, requires_grad=True),
            signal=torch.zeros(2, 3, requires_grad=True),
        )
        total, per_sample = multitask_loss(predictions, targets)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.equal(per_sample['lane'], torch.zeros(2)))
        self.assertTrue(torch.equal(per_sample['signal'], torch.zeros(2)))
        self.assertTrue(torch.allclose(total, per_sample['vehicle'].mean()))

    def test_pm_preserves_vehicle_output_and_rejects_privileged_or_wrong_size_inputs(self):
        cvt = TinyCVT().eval()
        model = MultiTaskPerception(cvt).eval()
        inputs = camera_inputs()
        with torch.no_grad():
            legacy = cvt(inputs)
            outputs = model(inputs)
        for key in ('bev', 'center'):
            self.assertTrue(torch.equal(outputs[key], legacy[key]))
        self.assertEqual(tuple(outputs['lane'].shape), (1, 1, 200, 200))
        self.assertEqual(tuple(outputs['signal'].shape), (1, 3))
        self.assertTrue(all(torch.isfinite(value).all() for value in outputs.values()))
        with self.assertRaises(ValueError):
            model(dict(inputs, signal_state=torch.tensor([0])))
        with self.assertRaises(ValueError):
            model(dict(inputs, image=inputs['image'][..., :223, :]))
        with self.assertRaises(ValueError):
            model(camera_inputs(cameras=0))
        with self.assertRaises(ValueError):
            model(camera_inputs(cameras=7))

    def test_signal_one_view_parity_and_multiview_permutation_and_gradients(self):
        model = MultiTaskPerception(TinyCVT()).eval()
        inputs = camera_inputs()
        with torch.no_grad():
            _, features = model.cvt.encoder(inputs, return_image_features=True)
            previous_signal = model.signal_head(features[0])
            self.assertTrue(torch.equal(model(inputs)['signal'], previous_signal))
        for count in (2, 6):
            inputs = camera_inputs(cameras=count)
            inputs['image'] *= torch.linspace(.5, 1.5, count)[None, :, None, None, None]
            inputs['image'].requires_grad_()
            outputs = model(inputs)
            self.assertEqual(tuple(outputs['signal'].shape), (1, 3))
            self.assertEqual(tuple(outputs['lane'].shape), (1, 1, 200, 200))
            reverse = torch.arange(count-1, -1, -1)
            reordered = model({key: value[:, reverse] for key, value in inputs.items()})
            for key in outputs:
                self.assertTrue(torch.allclose(outputs[key], reordered[key], atol=1e-6))
            loss = outputs['signal'].square().mean() + outputs['lane'].mean() + outputs['bev'].mean()
            image_gradient, = torch.autograd.grad(loss, inputs['image'])
            self.assertTrue(torch.isfinite(image_gradient).all())
            self.assertTrue((image_gradient.flatten(2).abs().sum(2) > 0).all())
        with self.assertRaises(ValueError):
            model(dict(camera_inputs(cameras=2), intrinsics=camera_inputs()['intrinsics']))

    def test_native_multitask_loss_reports_the_actual_masked_task_means(self):
        predictions = dict(bev=torch.zeros(2, 1, 2, 2), lane=torch.zeros(2, 1, 2, 2),
                           signal=torch.tensor([[.2, .4, .8], [.1, .5, .3]]))
        targets = small_targets()
        total, per_sample = multitask_loss(predictions, targets)
        actual, terms = MultiTaskLoss()(predictions, targets)
        self.assertTrue(torch.equal(actual, total))
        self.assertTrue(torch.equal(terms['vehicle'], per_sample['vehicle'].mean()))
        self.assertTrue(torch.equal(terms['lane'], per_sample['lane'][0]))
        self.assertTrue(torch.equal(terms['signal'], per_sample['signal'][0]))
        self.assertTrue(torch.allclose(actual, sum(terms.values())))

    def test_native_loss_factory_preserves_vehicle_and_multitask_training_interfaces(self):
        cfg = OmegaConf.create(dict(model={}, optimizer=dict(lr=.001), scheduler=None,
            experiment=dict(log_image_interval=1),
            metrics=dict(signal={'_target_': 'cross_view_transformer.metrics.EligibleSignalAccuracy'}),
            loss=dict(focal_weight=1.0, focal={'_target_': 'cross_view_transformer.losses.BinarySegmentationLoss'})))
        batch = dict(camera_inputs(2), **small_targets())
        batch['bev'] = batch['vehicle_bev']
        with mock.patch('cross_view_transformer.common.setup_network', side_effect=lambda config: TinyPM()):
            vehicle = setup_model_module(cfg)
            self.assertIsInstance(vehicle.loss_func, MultipleLoss)
            prediction = vehicle(batch)
            loss, _ = vehicle.loss_func(prediction, batch)
            self.assertTrue(torch.equal(loss, BinarySegmentationLoss()(prediction, batch)))
            cfg.loss = {'_target_': 'av_rig_design.perception.losses.MultiTaskLoss'}
            multitask = setup_model_module(cfg)
            self.assertIsInstance(multitask.loss_func, MultiTaskLoss)
            loss, terms = multitask.loss_func(multitask(batch), batch)
            self.assertTrue(torch.allclose(loss, sum(terms.values())))

    def test_lane_and_signal_metrics_aggregate_valid_counts(self):
        lane = MaskedLaneIoU()
        prediction = dict(lane=torch.tensor([[[[10., -10.], [10., 10.]]]]))
        batch = dict(lane_bev=torch.tensor([[[[1., 0.], [0., 0.]]]]),
                     lane_valid=torch.tensor([[[[True, True], [False, False]]]]))
        lane.update(prediction, batch)
        self.assertAlmostEqual(lane.compute()['@0.40'], 1., places=6)
        self.assertEqual(lane.compute()['known_cells'], 2.)
        lane.update(dict(lane=-prediction['lane']), batch)
        self.assertAlmostEqual(lane.compute()['@0.40'], 1/3, places=6)
        self.assertEqual(lane.compute()['known_cells'], 4.)
        lane.reset()
        lane.update(prediction, dict(batch, lane_valid=torch.zeros_like(batch['lane_valid'])))
        self.assertTrue(np.isnan(lane.compute()['@0.40']))
        self.assertEqual(lane.compute()['known_cells'], 0.)
        lane.reset()
        lane.update(dict(lane=torch.full_like(prediction['lane'], -10.)),
                    dict(batch, lane_bev=torch.zeros_like(batch['lane_bev'])))
        self.assertEqual(lane.compute()['@0.40'], 0.)

        signal = EligibleSignalAccuracy()
        signal.update(dict(signal=torch.tensor([[0., 0., 4.], [4., 0., 0.]])),
                      dict(signal_state=torch.tensor([2, -1]), signal_eligible=torch.tensor([True, False]),
                           signal_visible=torch.tensor([False, False])))
        signal.update(dict(signal=torch.tensor([[0., 4., 0.], [4., 0., 0.]])),
                      dict(signal_state=torch.tensor([1, 2]), signal_eligible=torch.tensor([True, True])))
        self.assertAlmostEqual(float(signal.compute()['accuracy']), 2/3, places=6)
        self.assertEqual(int(signal.compute()['eligible_cases']), 3)
        signal.reset()
        signal.update(dict(signal=torch.tensor([[0., 0., 0.]])),
                      dict(signal_state=torch.tensor([-1]), signal_eligible=torch.tensor([False])))
        self.assertTrue(torch.isnan(signal.compute()['accuracy']))
        self.assertEqual(int(signal.compute()['eligible_cases']), 0)


if __name__ == '__main__':
    unittest.main()
