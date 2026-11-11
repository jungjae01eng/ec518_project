"""Small offline checks for the shared PM"""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from multitask_perception import (
    MultiTaskPerception,
    multitask_loss,
    supervised_update,
    validate_training_case,
)


def camera_inputs(batch_size=1):
    """Use the real image/calibration shapes without any simulator metadata."""
    intrinsics = torch.tensor([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
    return dict(
        image=torch.full((batch_size, 1, 3, 224, 400), .25),
        intrinsics=intrinsics[None, None].repeat(batch_size, 1, 1, 1),
        extrinsics=torch.eye(4)[None, None].repeat(batch_size, 1, 1, 1),
    )


def small_targets():
    """Two samples have different masks/classes; the loss does not need large grids."""
    return dict(
        vehicle_bev=torch.tensor([[[[0., 1.], [0., 0.]]], [[[1., 0.], [0., 1.]]]]),
        lane_bev=torch.tensor([[[[1., 0.], [0., 0.]]], [[[0., 0.], [0., 0.]]]]),
        lane_valid=torch.tensor([[[[True, False], [True, False]]], [[[False, False], [False, False]]]]),
        signal_state=torch.tensor([2, -1]),
        signal_eligible=torch.tensor([True, False]),
    )


class TinyEncoder(nn.Module):
    """A cheap shared RGB feature map with the real encoder's optional interface."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 32, 1, stride=4)
        self.backbone.output_shapes = [(1, 32, 56, 100)]

    def forward(self, batch, return_image_features=False):
        features = self.backbone(batch['image'].flatten(0, 1))
        bev_features = features[:, :8]
        if return_image_features:
            return bev_features, [features]
        return bev_features


class TinyCVT(nn.Module):
    """Preserve the vehicle/center output contract while testing only PM wiring."""
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.decoder = nn.Upsample(size=(200, 200), mode='nearest')
        self.decoder.out_channels = 8
        self.to_logits = nn.Conv2d(8, 2, 1)
        self.outputs = dict(bev=[0, 1], center=[1, 2])

    def forward(self, batch):
        logits = self.to_logits(self.decoder(self.encoder(batch)))
        return {key: logits[:, start:stop] for key, (start, stop) in self.outputs.items()}


class TinyPM(nn.Module):
    """Three trainable logits make optimizer/mode checks fast and deterministic."""
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([-.2, .1, .3]))
        self.fail_forward = False

    def forward(self, inputs):
        if self.fail_forward:
            raise RuntimeError('controlled PM forward failure')
        count = inputs['image'].shape[0]
        return dict(
            bev=self.logits[0].expand(count, 1, 2, 2),
            lane=self.logits[1].expand(count, 1, 2, 2),
            signal=self.logits[None].expand(count, -1),
        )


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
            model(dict(inputs, image=inputs['image'].repeat(1, 2, 1, 1, 1)))

    def test_training_admission_rejects_reserved_intersections_and_diagnostic_cases(self):
        project = Path(__file__).resolve().parents[1]
        plan = yaml.safe_load((project / 'av_rig_design/configs/multitask_labels.yaml').read_text())
        inputs = {key: value.numpy() for key, value in camera_inputs().items()}
        targets = dict(
            vehicle_bev=np.zeros((1, 1, 200, 200), np.uint8),
            lane_bev=np.zeros((1, 1, 200, 200), np.uint8),
            lane_valid=np.ones((1, 1, 200, 200), bool),
            signal_state=np.array([0], np.int64), signal_eligible=np.array([True]),
        )
        metadata = dict(
            frame=10, image_frame=10, snapshot_frame=10, label_frame=10,
            signal_frame=10, lane_source_frame=5, lane_status='candidate_unverified',
            junction_id=143, split='train', train_eligible=True,
            map_fingerprint=plan['map']['canonical_opendrive_sha256'],
            collection='training_label_pilot', signal_visibility={'in_fov': False},
        )
        # Camera visibility alone must never disqualify an eligible training case.
        validate_training_case(inputs, targets, metadata, plan)
        rejected_changes = [
            dict(junction_id=26), dict(junction_id=87), dict(junction_id=999),
            dict(split='design_validation'), dict(split='test'),
            dict(train_eligible=False), dict(collection='association_diagnostic'),
            dict(map_fingerprint='0' * 64),
        ]
        for change in rejected_changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_training_case(inputs, targets, dict(metadata, **change), plan)

    def test_one_optimizer_step_and_forward_failure_both_restore_evaluation_mode(self):
        model = TinyPM().eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.)
        before = model.logits.detach().clone()
        previous_epoch = scheduler.last_epoch
        report = supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        self.assertFalse(model.training)
        self.assertTrue(np.isfinite(report['loss']))
        self.assertEqual(set(report['per_sample']), {'vehicle', 'lane', 'signal'})
        self.assertTrue(all(len(values) == 2 for values in report['per_sample'].values()))
        self.assertTrue(torch.isfinite(model.logits.grad).all())
        self.assertFalse(torch.equal(model.logits, before))
        self.assertEqual(int(optimizer.state[model.logits]['step']), 1)
        self.assertEqual(scheduler.last_epoch, previous_epoch + 1)

        # A failed forward cannot step the optimizer or leave the PM in train mode.
        model.fail_forward = True
        before_failure = model.logits.detach().clone()
        with self.assertRaisesRegex(RuntimeError, 'controlled PM forward failure'):
            supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        self.assertFalse(model.training)
        self.assertTrue(torch.equal(model.logits, before_failure))
        self.assertEqual(int(optimizer.state[model.logits]['step']), 1)
        self.assertEqual(scheduler.last_epoch, previous_epoch + 1)


if __name__ == '__main__':
    unittest.main()
