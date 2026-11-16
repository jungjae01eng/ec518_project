"""Small offline checks for the shared PM"""

from pathlib import Path
import sys
import unittest
from unittest import mock
import tempfile
import os
import hashlib
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design'))
from multitask_perception import (
    MultiTaskPerception,
    multitask_loss,
    supervised_update,
    validate_training_case,
    build_multitask_from_stage1,
    load_multitask_from_stage2,
    MultiTaskLoss,
    capture_perception_training_state,
    restore_perception_training_state,
)
from cross_view_transformer.metrics import MaskedLaneIoU, EligibleSignalAccuracy
from cross_view_transformer.common import setup_model_module
from cross_view_transformer.losses import MultipleLoss, BinarySegmentationLoss


def camera_inputs(batch_size=1, cameras=1):
    """Use the real image/calibration shapes without any simulator metadata."""
    intrinsics = torch.tensor([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
    return dict(
        image=torch.full((batch_size, cameras, 3, 224, 400), .25),
        intrinsics=intrinsics[None, None].repeat(batch_size, cameras, 1, 1),
        extrinsics=torch.eye(4)[None, None].repeat(batch_size, cameras, 1, 1),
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
        batch_size, cameras = batch['image'].shape[:2]
        bev_features = features[:, :8].reshape(batch_size, cameras, 8, *features.shape[-2:]).mean(1)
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
            cfg.loss = {'_target_': 'multitask_perception.MultiTaskLoss'}
            multitask = setup_model_module(cfg)
            self.assertIsInstance(multitask.loss_func, MultiTaskLoss)
            loss, terms = multitask.loss_func(multitask(batch), batch)
            self.assertTrue(torch.allclose(loss, sum(terms.values())))

    def test_stage_configs_share_records_and_keep_the_initializer_explicit(self):
        config_dir = Path(__file__).resolve().parents[1] / 'av_rig_design/cross_view_transformers/config'
        environment = dict(EC518_DATA_ROOT='/tmp/config-test-only-data', EC518_TRAIN_OUT='/tmp/config-test-only-stage1',
                           EC518_STAGE2_OUT='/tmp/config-test-only-stage2', EC518_STAGE1_CHECKPOINT='/tmp/not-a-usable-checkpoint')
        with mock.patch.dict(os.environ, environment), initialize_config_dir(config_dir=str(config_dir)):
            stage1 = compose(config_name='config', overrides=['+experiment=cvt_ec518_stage1'])
            stage2 = compose(config_name='config', overrides=['+experiment=cvt_ec518_stage2'])
            self.assertEqual(set(stage2.model), {'_target_', 'checkpoint_path'})
            self.assertEqual(set(stage2.loss), {'_target_'})
            self.assertEqual(set(stage2.metrics), {'vehicle_iou', 'lane_iou', 'signal'})
            self.assertFalse(stage1.data.load_multitask_targets)
            self.assertTrue(stage2.data.load_multitask_targets)
            for key in ('dataset_dir', 'val_dir', 'test_dir'):
                self.assertEqual(stage1.data[key], stage2.data[key])
            self.assertEqual(stage2.data.expected_train_samples, 25000)
            self.assertEqual(stage2.data.expected_val_samples, 1500)
            self.assertEqual(stage2.data.expected_test_samples, 1500)
            self.assertEqual(stage2.scheduler.total_steps, stage2.trainer.max_steps)
            self.assertNotEqual(stage1.experiment.save_dir, stage2.experiment.save_dir)

    def test_stage1_factory_validates_saved_geometry_without_constructing_real_cvt(self):
        encoder = dict(backbone=dict(image_height=224, image_width=400),
                       cross_view=dict(image_height=224, image_width=400),
                       bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'structural-test-only.ckpt'
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), path)
            with mock.patch('multitask_perception.load_backbone', return_value=TinyCVT()) as load:
                self.assertIsInstance(build_multitask_from_stage1(path), MultiTaskPerception)
                load.assert_called_once_with(str(path))
            encoder['backbone']['image_width'] = 480
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), path)
            with mock.patch('multitask_perception.load_backbone') as load:
                with self.assertRaises(ValueError):
                    build_multitask_from_stage1(path)
                load.assert_not_called()
        with self.assertRaises(ValueError):
            build_multitask_from_stage1(None)

    def test_native_stage2_weights_load_all_heads_from_retained_stage1(self):
        encoder = dict(backbone=dict(image_height=224, image_width=400),
                       cross_view=dict(image_height=224, image_width=400),
                       bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
        with tempfile.TemporaryDirectory() as temporary:
            stage1 = Path(temporary) / 'stage1.ckpt'
            stage2 = Path(temporary) / 'stage2.ckpt'
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), stage1)
            model = MultiTaskPerception(TinyCVT()).eval()
            saved = dict(
                hyper_parameters=dict(
                    model=dict(_target_='multitask_perception.build_multitask_from_stage1', checkpoint_path=str(stage1)),
                    experiment=dict(native_resume_contract=dict(sources=dict(
                        initialization_checkpoint_sha256=hashlib.sha256(stage1.read_bytes()).hexdigest())))),
                state_dict={'backbone.' + name: value for name, value in model.state_dict().items()})
            torch.save(saved, stage2)
            with mock.patch('multitask_perception.load_backbone', return_value=TinyCVT()) as load:
                loaded = load_multitask_from_stage2(stage2)
                load.assert_called_once_with(str(stage1))
            self.assertFalse(loaded.training)
            self.assertEqual(loaded.stage2_provenance['stage1_checkpoint_sha256'],
                             hashlib.sha256(stage1.read_bytes()).hexdigest())
            self.assertEqual(loaded.stage2_provenance['checkpoint_sha256'], hashlib.sha256(stage2.read_bytes()).hexdigest())
            self.assertTrue(loaded.stage2_provenance['native_source_contract'])
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            with torch.no_grad():
                expected, actual = model(camera_inputs()), loaded(camera_inputs())
            for task in expected:
                self.assertTrue(torch.equal(expected[task], actual[task]), task)

            # Older native Stage 2 weights without a source contract still load strictly.
            del saved['hyper_parameters']['experiment']
            torch.save(saved, stage2)
            with mock.patch('multitask_perception.load_backbone', return_value=TinyCVT()):
                self.assertIsInstance(load_multitask_from_stage2(stage2), MultiTaskPerception)

    def test_native_stage2_weights_reject_wrong_factory_heads_prefix_and_changed_initializer(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage1 = Path(temporary) / 'retained.ckpt'
            stage2 = Path(temporary) / 'stage2.ckpt'
            stage1.write_bytes(b'fixture initializer')
            saved = dict(
                hyper_parameters=dict(
                    model=dict(_target_='multitask_perception.build_multitask_from_stage1', checkpoint_path=str(stage1)),
                    experiment=dict(native_resume_contract=dict(sources=dict(
                        initialization_checkpoint_sha256=hashlib.sha256(stage1.read_bytes()).hexdigest())))),
                state_dict={'backbone.' + name: value for name, value in MultiTaskPerception(TinyCVT()).state_dict().items()})
            changes = [
                ('factory', lambda value: value['hyper_parameters']['model'].update(_target_='original.vehicle.CVT'), ValueError),
                ('head', lambda value: value['state_dict'].pop('backbone.signal_head.3.weight'), RuntimeError),
                ('prefix', lambda value: value['state_dict'].update({'encoder.weight': torch.ones(1)}), ValueError),
                ('nan', lambda value: value['state_dict']['backbone.lane_head.bias'].fill_(float('nan')), ValueError),
                ('inf', lambda value: value['state_dict']['backbone.lane_head.bias'].fill_(float('inf')), ValueError),
                ('contract', lambda value: value['hyper_parameters']['experiment'].update(native_resume_contract={}), ValueError),
            ]
            for label, change, error in changes:
                with self.subTest(label=label):
                    bad = deepcopy(saved)
                    change(bad)
                    torch.save(bad, stage2)
                    with mock.patch('multitask_perception.build_multitask_from_stage1',
                                    return_value=MultiTaskPerception(TinyCVT())), self.assertRaises(error):
                        load_multitask_from_stage2(stage2)
            torch.save(saved, stage2)
            stage1.write_bytes(b'changed initializer')
            with mock.patch('multitask_perception.build_multitask_from_stage1') as build:
                with self.assertRaisesRegex(ValueError, 'differs from the native source contract'):
                    load_multitask_from_stage2(stage2)
                build.assert_not_called()
            stage1.unlink()
            with self.assertRaises(FileNotFoundError):
                load_multitask_from_stage2(stage2)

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

    def test_perception_checkpoint_restores_nonpersistent_buffers_rng_and_exact_continuation(self):
        def training_pair():
            model = TinyPM().eval()
            model.register_buffer('runtime_grid', torch.arange(4.), persistent=False)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                                                           cycle_momentum=False)
            return model, optimizer, scheduler

        model, optimizer, scheduler = training_pair()
        supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        model.runtime_grid.add_(3.)
        snapshot = capture_perception_training_state(model, optimizer, scheduler, 1, dict(run='fixture'))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'perception-state.pt'
            torch.save(snapshot, path)
            snapshot = torch.load(path, map_location='cpu')
        expected_random = torch.rand(5)
        frozen_logits = model.logits.detach().clone()
        # The snapshot must remain independent of later live tensor mutations.
        model.runtime_grid.add_(1.)
        model.logits.data.add_(2.)
        self.assertTrue(torch.equal(snapshot['model']['logits'], frozen_logits))
        self.assertTrue(torch.equal(snapshot['buffers']['runtime_grid'], torch.arange(4.) + 3.))
        restored, restored_optimizer, restored_scheduler = training_pair()
        steps = restore_perception_training_state(snapshot, restored, restored_optimizer, restored_scheduler,
                                                 expected_provenance=dict(run='fixture'))
        self.assertEqual(steps, 1)
        self.assertTrue(torch.equal(torch.rand(5), expected_random))
        self.assertFalse(restored.training)
        self.assertTrue(torch.equal(restored.runtime_grid, torch.arange(4.) + 3.))

        # Resume two independent copies from the same checkpoint and compare the next update.
        restore_perception_training_state(snapshot, model, optimizer, scheduler)
        first = supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        second = supervised_update(restored, camera_inputs(2), small_targets(), restored_optimizer, restored_scheduler)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(model.logits, restored.logits))
        self.assertEqual(scheduler.last_epoch, 2)
        self.assertEqual(restored_scheduler.last_epoch, 2)
        self.assertEqual(optimizer.param_groups[0]['lr'], restored_optimizer.param_groups[0]['lr'])
        for key, value in optimizer.state[model.logits].items():
            self.assertTrue(torch.equal(torch.as_tensor(value),
                                        torch.as_tensor(restored_optimizer.state[restored.logits][key])))
        bad = deepcopy(snapshot)
        identifier = bad['optimizer']['param_groups'][0]['params'][0]
        bad['optimizer']['state'][identifier]['exp_avg'] = torch.ones(5)
        with self.assertRaises(ValueError):
            restore_perception_training_state(bad, restored, restored_optimizer, restored_scheduler)
        for key, replacement in (('exp_avg', None), ('exp_avg_sq', 0.), ('exp_avg', torch.ones(3).double())):
            bad = deepcopy(snapshot)
            if replacement is None:
                del bad['optimizer']['state'][identifier][key]
            else:
                bad['optimizer']['state'][identifier][key] = replacement
            before = restored.logits.detach().clone()
            with self.assertRaises(ValueError):
                restore_perception_training_state(bad, restored, restored_optimizer, restored_scheduler)
            self.assertTrue(torch.equal(restored.logits, before))

    def test_perception_checkpoint_rejects_corruption_and_configuration_before_mutating(self):
        model = TinyPM().eval()
        model.register_buffer('runtime_grid', torch.arange(4.), persistent=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                                                       cycle_momentum=False)
        snapshot = capture_perception_training_state(model, optimizer, scheduler, 0, dict(run='fixture'))
        corruptions = []
        bad = deepcopy(snapshot)
        bad['buffers']['runtime_grid'] = torch.ones(3)
        corruptions.append(bad)
        bad = deepcopy(snapshot)
        bad['model']['logits'][0] = float('nan')
        corruptions.append(bad)
        bad = deepcopy(snapshot)
        bad['scheduler']['total_steps'] = 20
        corruptions.append(bad)
        bad = deepcopy(snapshot)
        bad['optimizer_steps'] = 2
        corruptions.append(bad)
        bad = deepcopy(snapshot)
        bad['optimizer']['param_groups'][0]['weight_decay'] = .5
        corruptions.append(bad)
        for bad in corruptions:
            previous = model.logits.detach().clone()
            rng = torch.get_rng_state().clone()
            with self.assertRaises(ValueError):
                restore_perception_training_state(bad, model, optimizer, scheduler)
            self.assertTrue(torch.equal(model.logits, previous))
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            self.assertEqual(scheduler.last_epoch, 0)
        with self.assertRaises(ValueError):
            restore_perception_training_state(snapshot, model, optimizer, scheduler,
                                              expected_provenance=dict(run='other'))
        other_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=20,
                                                             cycle_momentum=False)
        with self.assertRaises(ValueError):
            restore_perception_training_state(snapshot, model, optimizer, other_scheduler)

    def assert_training_state_equal(self, expected, actual):
        """Compare snapshots, including moments, buffers, modes and RNG tensors."""
        if torch.is_tensor(expected):
            self.assertTrue(torch.equal(expected, actual))
        elif isinstance(expected, dict):
            self.assertEqual(set(expected), set(actual))
            for key in expected:
                self.assert_training_state_equal(expected[key], actual[key])
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(expected), len(actual))
            for left, right in zip(expected, actual):
                self.assert_training_state_equal(left, right)
        else:
            self.assertEqual(expected, actual)

    def test_perception_checkpoint_rejects_reordered_optimizer_ids_before_mutation(self):
        model = nn.ParameterList([nn.Parameter(torch.tensor([1., 2.])),
                                  nn.Parameter(torch.tensor([3., 4.]))])
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        (model[0].square().sum() + 3 * model[1].square().sum()).backward()
        optimizer.step()
        snapshot = capture_perception_training_state(model, optimizer, None, 1)
        identifiers = snapshot['optimizer']['param_groups'][0]['params']
        self.assertFalse(torch.equal(snapshot['optimizer']['state'][identifiers[0]]['exp_avg'],
                                     snapshot['optimizer']['state'][identifiers[1]]['exp_avg']))
        bad = deepcopy(snapshot)
        bad['optimizer']['param_groups'][0]['params'].reverse()
        # Distinct live values make any premature model load observable as well.
        with torch.no_grad():
            model[0].add_(7.)
        before = capture_perception_training_state(model, optimizer, None, 1)
        with self.assertRaisesRegex(ValueError, 'Optimizer parameter groups differ'):
            restore_perception_training_state(bad, model, optimizer, None)
        self.assert_training_state_equal(before, capture_perception_training_state(model, optimizer, None, 1))

    def test_cyclic_optimizer_options_reject_invalid_values_and_preserve_valid_legacy_continuation(self):
        def training_pair(kind):
            model = nn.Linear(2, 1).eval()
            if kind == 'adam':
                optimizer = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.83, .97))
                bounds = dict(base_momentum=.55, max_momentum=.87)
            else:
                optimizer = torch.optim.SGD(model.parameters(), lr=.001, momentum=.2)
                # Native SGD permits momentum above one; the preflight must preserve it.
                bounds = dict(base_momentum=1.1, max_momentum=1.4)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                                                           cycle_momentum=True, **bounds)
            return model, optimizer, scheduler

        def update(model, optimizer, scheduler):
            optimizer.zero_grad(set_to_none=True)
            model(torch.tensor([[1., 2.]])).square().sum().backward()
            optimizer.step()
            scheduler.step()

        for kind in ('adam', 'sgd'):
            model, optimizer, scheduler = training_pair(kind)
            update(model, optimizer, scheduler)
            snapshot = capture_perception_training_state(model, optimizer, scheduler, 1)
            if kind == 'sgd':
                self.assertGreater(snapshot['optimizer']['param_groups'][0]['momentum'], 1.)
            invalid_values = [(float('nan'), .97), (.5, float('inf')), (-.1, .97), (.5, 1.), (.5, .4)] if kind == 'adam' else [
                float('nan'), float('inf'), -.1]
            for value in invalid_values:
                with self.subTest(kind=kind, value=value):
                    bad = deepcopy(snapshot)
                    bad['optimizer']['param_groups'][0]['betas' if kind == 'adam' else 'momentum'] = value
                    with torch.no_grad():
                        next(model.parameters()).add_(1.)
                    before = capture_perception_training_state(model, optimizer, scheduler, 1)
                    with self.assertRaisesRegex(ValueError, 'Invalid cyclic optimizer'):
                        restore_perception_training_state(bad, model, optimizer, scheduler)
                    self.assert_training_state_equal(before,
                        capture_perception_training_state(model, optimizer, scheduler, 1))

            # Optional-inventory absence stays compatible, including scheduled values
            # different from a fresh scheduler.
            legacy = deepcopy(snapshot)
            legacy.pop('optimizer_state_ids')
            restored, restored_optimizer, restored_scheduler = training_pair(kind)
            self.assertEqual(restore_perception_training_state(legacy, restored, restored_optimizer, restored_scheduler), 1)
            self.assert_training_state_equal(snapshot,
                capture_perception_training_state(restored, restored_optimizer, restored_scheduler, 1))
            restore_perception_training_state(snapshot, model, optimizer, scheduler)
            update(model, optimizer, scheduler)
            update(restored, restored_optimizer, restored_scheduler)
            self.assert_training_state_equal(capture_perception_training_state(model, optimizer, scheduler, 2),
                capture_perception_training_state(restored, restored_optimizer, restored_scheduler, 2))

    def test_learning_rate_states_validate_scalars_before_mutation_and_preserve_native_values(self):
        for scheduled in (False, True):
            model = TinyPM().eval()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = (torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                                                            cycle_momentum=False) if scheduled else None)
            snapshot = capture_perception_training_state(model, optimizer, scheduler, 0)
            invalid_rates = [True, False, float('nan'), float('inf'), '0.001',
                             torch.tensor([.001]), torch.tensor(.001 + .1j)]
            if not scheduled:
                invalid_rates.append(-.001)
            corruptions = []
            for rate in invalid_rates:
                bad = deepcopy(snapshot)
                bad['optimizer']['param_groups'][0]['lr'] = rate
                if scheduled:
                    bad['scheduler']['_last_lr'] = [rate]
                corruptions.append(bad)
            if scheduled:
                # Boolean False compares equal to 0.0; correspondence alone is insufficient.
                for last_rates in ([False], [torch.tensor([0.])], [float('nan')], [], None):
                    bad = deepcopy(snapshot)
                    bad['optimizer']['param_groups'][0]['lr'] = 0.
                    bad['scheduler']['_last_lr'] = last_rates
                    corruptions.append(bad)
            for index, bad in enumerate(corruptions):
                with self.subTest(scheduled=scheduled, corruption=index):
                    with torch.no_grad():
                        model.logits.add_(1.)
                    before = capture_perception_training_state(model, optimizer, scheduler, 0)
                    with self.assertRaises(ValueError):
                        restore_perception_training_state(bad, model, optimizer, scheduler)
                    self.assert_training_state_equal(before,
                        capture_perception_training_state(model, optimizer, scheduler, 0))

            # Zero, NumPy scalar and native scalar-tensor LRs stay loadable.
            for rate in (0., np.float64(.002), torch.tensor(.003)):
                valid = deepcopy(snapshot)
                valid['optimizer']['param_groups'][0]['lr'] = rate
                if scheduled:
                    valid['scheduler']['_last_lr'] = [rate]
                self.assertEqual(restore_perception_training_state(valid, model, optimizer, scheduler), 0)
                self.assert_training_state_equal(valid,
                    capture_perception_training_state(model, optimizer, scheduler, 0))

    def test_native_linear_onecycle_terminal_rates_preserve_finite_state_with_valid_betas(self):
        for maximum_momentum in (.95, .99):
            model = TinyPM().eval()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                anneal_strategy='linear', cycle_momentum=True, base_momentum=.85, max_momentum=maximum_momentum)
            for _ in range(10):
                optimizer.zero_grad(set_to_none=True)
                model.logits.sum().mul(0.).backward()
                optimizer.step()
                scheduler.step()
            snapshot = capture_perception_training_state(model, optimizer, scheduler, 10)
            self.assertLess(snapshot['optimizer']['param_groups'][0]['lr'], 0.)
            if maximum_momentum == .95:
                # Torch 1.11 emits a negative final LR; restore it without another update.
                self.assertEqual(restore_perception_training_state(snapshot, model, optimizer, scheduler), 10)
                self.assert_training_state_equal(snapshot,
                    capture_perception_training_state(model, optimizer, scheduler, 10))
            else:
                # A near-one maximum extrapolates beta1 beyond its usable native domain.
                self.assertGreater(snapshot['optimizer']['param_groups'][0]['betas'][0], 1.)
                with torch.no_grad():
                    model.logits.add_(1.)
                before = capture_perception_training_state(model, optimizer, scheduler, 10)
                with self.assertRaisesRegex(ValueError, 'Invalid cyclic optimizer betas'):
                    restore_perception_training_state(snapshot, model, optimizer, scheduler)
                self.assert_training_state_equal(before,
                    capture_perception_training_state(model, optimizer, scheduler, 10))

    def test_initialized_optimizer_inventory_preserves_unused_parameters_and_legacy_v1(self):
        class PartlyUsedPM(TinyPM):
            def __init__(self):
                super().__init__()
                self.offset = nn.Parameter(torch.tensor(.02))
                self.unused = nn.Parameter(torch.tensor(.7))

            def forward(self, inputs):
                return {key: value + self.offset for key, value in super().forward(inputs).items()}

        def training_pair():
            model = PartlyUsedPM().eval()
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.001, total_steps=10,
                                                           cycle_momentum=False)
            return model, optimizer, scheduler

        model, optimizer, scheduler = training_pair()
        empty = capture_perception_training_state(model, optimizer, scheduler, 0)
        self.assertEqual(empty['optimizer_state_ids'], [])
        empty.pop('optimizer_state_ids')
        self.assertEqual(restore_perception_training_state(empty, model, optimizer, scheduler), 0)
        supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        snapshot = capture_perception_training_state(model, optimizer, scheduler, 1)
        self.assertEqual(len(snapshot['optimizer_state_ids']), 2)
        self.assertEqual(len(snapshot['optimizer']['param_groups'][0]['params']), 3)
        self.assertNotIn(model.unused, optimizer.state)

        # Existing format-1 snapshots remain valid without the new optional field.
        legacy = deepcopy(snapshot)
        legacy.pop('optimizer_state_ids')
        restored, restored_optimizer, restored_scheduler = training_pair()
        self.assertEqual(restore_perception_training_state(legacy, restored, restored_optimizer, restored_scheduler), 1)
        first = supervised_update(model, camera_inputs(2), small_targets(), optimizer, scheduler)
        second = supervised_update(restored, camera_inputs(2), small_targets(), restored_optimizer, restored_scheduler)
        self.assertEqual(first, second)
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter, dict(restored.named_parameters())[name]))
        for parameter, restored_parameter in ((model.logits, restored.logits), (model.offset, restored.offset)):
            for key, value in optimizer.state[parameter].items():
                self.assertTrue(torch.equal(torch.as_tensor(value),
                                            torch.as_tensor(restored_optimizer.state[restored_parameter][key])))
        self.assertNotIn(restored.unused, restored_optimizer.state)

        # A new inventory detects selective deletion, without requiring unused parameters.
        missing = deepcopy(snapshot)
        missing['optimizer']['state'].pop(snapshot['optimizer_state_ids'][0])
        before = restored.logits.detach().clone()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            restore_perception_training_state(missing, restored, restored_optimizer, restored_scheduler)
        self.assertTrue(torch.equal(restored.logits, before))
        # Even legacy format-1 cannot claim completed Adam updates with no moments.
        legacy['optimizer']['state'].clear()
        with self.assertRaisesRegex(ValueError, 'initialized parameter state'):
            restore_perception_training_state(legacy, restored, restored_optimizer, restored_scheduler)

if __name__ == '__main__':
    unittest.main()
