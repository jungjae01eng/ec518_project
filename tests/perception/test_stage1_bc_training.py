"""Full-state CPU recovery fixtures for the opt-in B+C training loop."""

from copy import deepcopy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torchmetrics import MetricCollection

from av_rig_design.perception import stage1_training as train
from av_rig_design.perception.cvt import NUSCENES_VEHICLE_SHA256
from av_rig_design.perception.losses import MaskedLaneLoss
from cross_view_transformer.data.stage1_bc import CameraBatchSampler
from cross_view_transformer.losses import BinarySegmentationLoss, MultipleLoss
from cross_view_transformer.model.model_module import ModelModule


PROFILE = train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml'
VEHICLE70_PROFILE = train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc30k_70_30_v1.yaml'
VEHICLE90_PROFILE = train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc30k_90_10_v1.yaml'


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.cvt = nn.Module()
        self.cvt.encoder = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.Dropout(.15))
        self.cvt.to_logits = nn.Conv2d(4, 1, 1)
        self.lane_head = nn.Conv2d(4, 1, 1)
        self.register_buffer('nonpersistent', torch.tensor([7.]), persistent=False)

    def forward(self, batch):
        value = self.cvt.encoder(batch['image'].mean(1))
        return dict(bev=self.cvt.to_logits(value), lane=self.lane_head(value))


def model(cfg):
    loss = MultipleLoss(dict(vehicle=BinarySegmentationLoss(), lane=MaskedLaneLoss(),
                             vehicle_weight=cfg['loss_weights']['vehicle'],
                             lane_weight=cfg['loss_weights']['lane']))
    module = ModelModule(TinyBackbone(), loss, MetricCollection({}), cfg['optimizer'], cfg['scheduler'])
    optimizers, schedulers = module.configure_optimizers()
    return module, optimizers[0], schedulers[0]['scheduler']


def batch(index=0, cameras=1):
    generator = torch.Generator().manual_seed(200 + index)
    return dict(image=torch.rand(16, cameras, 3, 4, 4, generator=generator),
                intrinsics=torch.eye(3).repeat(16, cameras, 1, 1),
                extrinsics=torch.eye(4).repeat(16, cameras, 1, 1),
                bev=(torch.rand(16, 1, 4, 4, generator=generator) > .7).float(),
                lane_bev=(torch.rand(16, 1, 4, 4, generator=generator) > .5).float(),
                lane_valid=torch.ones(16, 1, 4, 4, dtype=torch.bool))


def identical(test, first, second):
    if torch.is_tensor(first):
        test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(set(first), set(second))
        for key in first:
            identical(test, first[key], second[key])
    elif isinstance(first, (list, tuple)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            identical(test, a, b)
    elif isinstance(first, np.ndarray):
        test.assertTrue(np.array_equal(first, second))
    elif callable(first):
        test.assertEqual((first.__module__, first.__qualname__), (second.__module__, second.__qualname__))
    else:
        test.assertEqual(first, second)


class Stage1BCTrainingTest(unittest.TestCase):
    def test_weighted_profiles_change_only_protocol_and_coefficients(self):
        for path, weights in [(VEHICLE70_PROFILE, {'vehicle': 1.4, 'lane': 0.6}),
                              (VEHICLE90_PROFILE, {'vehicle': 1.8, 'lane': 0.2})]:
            with self.subTest(path=path.name):
                alternative = train.load_configuration(path)
                reference = deepcopy(self.cfg)
                reference['protocol'] = alternative['protocol']
                reference['loss_weights'] = alternative['loss_weights']
                self.assertEqual(reference, alternative)
                self.assertEqual(alternative['loss_weights'], weights)
                with mock.patch.object(train, 'sha256', return_value=NUSCENES_VEHICLE_SHA256), \
                     mock.patch('cross_view_transformer.common.setup_model_module', return_value=object()):
                    _, native = train.build_module(alternative, 'verified-nuscenes-fixture')
                self.assertEqual(native['experiment']['protocol'], alternative['protocol'])
                self.assertEqual(native['loss']['vehicle_weight'], weights['vehicle'])
                self.assertEqual(native['loss']['lane_weight'], weights['lane'])
                for key, value in [('loss_weights', {'vehicle': 1., 'lane': 1.}),
                                   ('total_updates', 75001), ('seed', 2023)]:
                    changed = deepcopy(alternative)
                    changed[key] = value
                    with self.assertRaisesRegex(ValueError, 'Locked B.C protocol'):
                        train.validate_config(changed)

    def test_weighted_loss_and_shared_gradient(self):
        for path in (VEHICLE70_PROFILE, VEHICLE90_PROFILE):
            with self.subTest(path=path.name):
                cfg = train.load_configuration(path)
                module, _, _ = model(cfg)
                data = batch()
                prediction = module(data)
                total, terms = module.loss_func(prediction, data)
                vehicle = cfg['loss_weights']['vehicle']
                lane = cfg['loss_weights']['lane']
                self.assertTrue(torch.allclose(total, vehicle * terms['vehicle'] + lane * terms['lane']))
                shared = module.backbone.cvt.encoder[0].weight
                vehicle_gradient = torch.autograd.grad(terms['vehicle'], shared, retain_graph=True)[0]
                lane_gradient = torch.autograd.grad(terms['lane'], shared, retain_graph=True)[0]
                total.backward()
                self.assertTrue(torch.allclose(shared.grad, vehicle * vehicle_gradient + lane * lane_gradient,
                                               rtol=1e-5, atol=1e-6))

    def test_weighted_checkpoint_identity_and_cross_protocol_rejection(self):
        for path, expected_protocol in ((VEHICLE70_PROFILE, train.VEHICLE70_PROTOCOL),
                                        (VEHICLE90_PROFILE, train.VEHICLE90_PROTOCOL)):
            with self.subTest(path=path.name), tempfile.TemporaryDirectory() as directory:
                cfg = train.load_configuration(path)
                module, optimizer, scheduler = model(cfg)
                train.train_update(module, optimizer, scheduler, batch())
                identity = deepcopy(self.identity)
                identity['configuration'] = cfg
                checkpoint = train.save_checkpoint(directory, module, optimizer, scheduler,
                                                   CameraBatchSampler(), identity, {}, 1)
                self.assertEqual(train.verify_checkpoint(checkpoint, identity)['stage1_bc']['protocol'],
                                 expected_protocol)
                restored, opt, schedule = model(cfg)
                self.assertEqual(train.restore_checkpoint(checkpoint, restored, opt, schedule,
                                                          CameraBatchSampler(), identity)[0], 1)
                original, original_opt, original_schedule = model(self.cfg)
                with self.assertRaisesRegex(ValueError, 'identity differs'):
                    train.restore_checkpoint(checkpoint, original, original_opt, original_schedule,
                                             CameraBatchSampler(), self.identity)
                other_path = VEHICLE90_PROFILE if path == VEHICLE70_PROFILE else VEHICLE70_PROFILE
                other_cfg = train.load_configuration(other_path)
                other_identity = deepcopy(identity)
                other_identity['configuration'] = other_cfg
                other_model, other_opt, other_schedule = model(other_cfg)
                with self.assertRaisesRegex(ValueError, 'identity differs'):
                    train.restore_checkpoint(checkpoint, other_model, other_opt, other_schedule,
                                             CameraBatchSampler(), other_identity)

    def test_all_requested_replay_controls_must_pass(self):
        names = ['restore_before_update', 'recovery', 'control_restore_before_update',
                 'same_object_repeat', 'control_vs_uninterrupted']
        good = {name: {'equivalent': True} for name in names}
        train.require_replay_checks(good, control=True)
        for name in names:
            bad = deepcopy(good)
            bad[name]['equivalent'] = False
            with self.assertRaisesRegex(RuntimeError, name):
                train.require_replay_checks(bad, control=True)
        with self.assertRaisesRegex(RuntimeError, 'same_object_repeat'):
            train.require_replay_checks({k: v for k, v in good.items() if k != 'same_object_repeat'}, control=True)

    def test_numerical_backend_records_without_mutating_settings(self):
        before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                  torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32)
        with mock.patch.dict('os.environ', {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            value = train.numerical_backend()
        self.assertEqual(value['cublas_workspace_config'], ':4096:8')
        self.assertIn('deterministic_warn_only', value)
        self.assertEqual(before, (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
                                 torch.backends.cudnn.benchmark, torch.backends.cuda.matmul.allow_tf32))

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.cfg = train.load_configuration(PROFILE)
        self.identity = dict(configuration=self.cfg, source_sha256={'fixture.py': 'verified'},
                             datasets={'train': 'fixture'}, initializer_sha256='fixture')
        train.seed_all(2022)

    def test_protocol_rejects_silent_recipe_changes(self):
        for key, value in [('batch_size', 1), ('total_updates', 30001), ('epochs', 4),
                           ('optimizer', dict(lr=.00025, weight_decay=1.e-7)), ('batchnorm', 'frozen')]:
            cfg = deepcopy(self.cfg)
            cfg[key] = value
            with self.assertRaisesRegex(ValueError, 'Locked B.C protocol'):
                train.validate_config(cfg)

    def test_mid_epoch_resume_is_bit_exact_on_cpu(self):
        module, optimizer, scheduler = model(self.cfg)
        sampler = CameraBatchSampler()
        for step in range(2):
            train.train_update(module, optimizer, scheduler, batch(step, step + 1))
        checkpoint = train.save_checkpoint(self.root, module, optimizer, scheduler, sampler,
                                          self.identity, {}, 2)
        train.verify_checkpoint(checkpoint, self.identity)
        for step in range(2, 5):
            train.train_update(module, optimizer, scheduler, batch(step, step + 1))
        expected = dict(model=deepcopy(module.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
                        scheduler=deepcopy(scheduler.state_dict()), rng=train.rng_state())
        train.seed_all(99)
        restored, opt, schedule = model(self.cfg)
        resumed_sampler = CameraBatchSampler()
        step, _ = train.restore_checkpoint(checkpoint, restored, opt, schedule, resumed_sampler, self.identity)
        self.assertEqual(step, 2)
        self.assertEqual(next(iter(resumed_sampler)), list(CameraBatchSampler())[2])
        for step in range(2, 5):
            train.train_update(restored, opt, schedule, batch(step, step + 1))
        identical(self, expected, dict(model=restored.state_dict(), optimizer=opt.state_dict(),
                                      scheduler=schedule.state_dict(), rng=train.rng_state()))

    def test_evaluation_restores_random_states_and_buffers(self):
        module, _, _ = model(self.cfg)
        before, rng = train.tensor_identity(module), train.rng_state()
        with train.frozen_evaluation(module):
            random.random()
            np.random.rand(7)
            torch.rand(9)
            module(batch())
        identical(self, before, train.tensor_identity(module))
        identical(self, rng, train.rng_state())
        self.assertTrue(module.training)

    def test_evaluation_keeps_primary_error_when_buffer_also_changes(self):
        module, _, _ = model(self.cfg)
        try:
            with train.frozen_evaluation(module):
                module.backbone.nonpersistent.add_(1)
                raise RuntimeError('primary inference failure')
        except RuntimeError as error:
            self.assertEqual(str(error), 'primary inference failure')
            self.assertIn('changed model', error.stage1_cleanup_failure)
        else:
            self.fail('Expected primary inference error')

    def test_native_validation_metrics_and_visuals_are_frozen(self):
        module, _, _ = model(self.cfg)
        class Fixture:
            def __len__(self):
                return 2
            def __getitem__(self, key):
                index, epoch, cameras = key
                self.last = key
                return {name: value[0] for name, value in batch(index, cameras).items()}
        before = train.tensor_identity(module)
        result = train.evaluate(module, Fixture(), torch.device('cpu'), self.root, 0)
        self.assertEqual(set(result['per_camera_count']), {str(k) for k in range(1, 7)})
        self.assertEqual(result['per_camera_count']['6']['vehicle']['known'], 32)
        self.assertTrue(result['state_unchanged'])
        self.assertEqual(len(list(self.root.glob('*.png'))), 4)
        identical(self, before, train.tensor_identity(module))

    def test_task_probes_do_not_change_actual_optimizer_trajectory(self):
        module, optimizer, scheduler = model(self.cfg)
        before, rng = deepcopy(module.state_dict()), train.rng_state()
        first = train.train_update(module, optimizer, scheduler, batch(), task_gradients=True)
        actual = deepcopy(module.state_dict())
        other, opt, schedule = model(self.cfg)
        other.load_state_dict(before)
        train.restore_rng(rng)
        train.train_update(other, opt, schedule, batch(), task_gradients=False)
        identical(self, actual, other.state_dict())
        self.assertGreater(first['task_gradient_norms']['vehicle']['shared'], 0)
        self.assertGreater(first['task_gradient_norms']['vehicle']['vehicle'], 0)
        self.assertGreater(first['task_gradient_norms']['lane']['shared'], 0)
        self.assertGreater(first['task_gradient_norms']['lane']['lane'], 0)
        self.assertEqual(first['task_gradient_norms']['vehicle']['lane'], 0)

    def test_update_observer_copies_stages_without_changing_state_or_rng(self):
        module, optimizer, scheduler = model(self.cfg)
        initial, rng = deepcopy(module.state_dict()), train.rng_state()
        observations = []
        # Task-gradient probes must not be mistaken for actual update stages.
        observed_row = train.train_update(
            module, optimizer, scheduler, batch(), clip_norm=.01, task_gradients=True,
            observer=lambda stage, payload: observations.append((stage, payload)))
        expected = train.full_state_cpu(module, optimizer, scheduler)
        other, opt, schedule = model(self.cfg)
        other.load_state_dict(initial)
        train.restore_rng(rng)
        plain_row = train.train_update(other, opt, schedule, batch(), clip_norm=.01, task_gradients=True)
        identical(self, expected, train.full_state_cpu(other, opt, schedule))
        identical(self, observed_row, plain_row)
        self.assertEqual([stage for stage, _ in observations], ['forward', 'backward', 'postclip', 'postupdate'])
        stages = dict(observations)
        self.assertEqual(set(stages['forward']), {'prediction', 'loss', 'terms'})
        self.assertEqual(set(stages['forward']['prediction']), {'bev', 'lane'})
        self.assertAlmostEqual(float(stages['forward']['loss']), observed_row['loss'])
        for prediction in stages['forward']['prediction'].values():
            self.assertEqual(prediction.device.type, 'cpu')
            self.assertFalse(prediction.requires_grad)
            self.assertIsNone(prediction.grad_fn)
        for stage, target in [('backward', 'gradient_norm_before_clip'), ('postclip', 'gradient_norm_after_clip')]:
            gradients = stages[stage]['gradients']
            self.assertEqual(set(gradients), {name for name, _ in module.named_parameters()})
            norm = sum(float(value.square().sum()) for value in gradients.values() if value is not None) ** .5
            self.assertAlmostEqual(norm, observed_row[target], places=5)
        self.assertGreater(observed_row['gradient_norm_before_clip'], .01)
        identical(self, stages['postupdate'], expected)
        # Retained snapshots must not alias parameters, buffers or gradient storage.
        for value in stages['postclip']['gradients'].values():
            if value is not None:
                value.zero_()
        for value in stages['postupdate']['model'].values():
            value.zero_()
        identical(self, expected['model'], train.tensor_identity(module))
        self.assertGreater(train.gradient_norm(module.parameters()), 0)

    def test_update_observer_failure_propagates_before_optimizer_step(self):
        module, optimizer, scheduler = model(self.cfg)
        before = {name: parameter.detach().clone() for name, parameter in module.named_parameters()}
        scheduler_before = deepcopy(scheduler.state_dict())
        def fail(stage, payload):
            self.assertEqual(stage, 'forward')
            raise RuntimeError('diagnostic evidence write failed')
        with self.assertRaisesRegex(RuntimeError, 'diagnostic evidence write failed'):
            train.train_update(module, optimizer, scheduler, batch(), observer=fail)
        identical(self, before, dict(module.named_parameters()))
        identical(self, scheduler_before, scheduler.state_dict())
        self.assertFalse(optimizer.state)

    def test_corrupt_payload_or_identity_is_rejected(self):
        module, optimizer, scheduler = model(self.cfg)
        train.train_update(module, optimizer, scheduler, batch())
        path = train.save_checkpoint(self.root, module, optimizer, scheduler, CameraBatchSampler(),
                                     self.identity, {}, 1)
        changed = deepcopy(self.identity)
        changed['source_sha256'] = {'fixture.py': 'different'}
        with self.assertRaisesRegex(ValueError, 'identity differs'):
            train.restore_checkpoint(path, module, optimizer, scheduler, CameraBatchSampler(), changed)
        with (path / 'training.pt').open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            train.read_checkpoint(path)

    def test_changed_execution_profile_rejected_before_restore(self):
        module, optimizer, scheduler = model(self.cfg)
        identity = deepcopy(self.identity)
        identity['numerical_backend'] = train.numerical_backend()
        before = train.tensor_identity(module)
        changed = dict(identity['numerical_backend'], cudnn_deterministic=not identity['numerical_backend']['cudnn_deterministic'])
        with mock.patch.object(train, 'numerical_backend', return_value=changed):
            with self.assertRaisesRegex(ValueError, 'Numerical execution settings'):
                train.restore_checkpoint(self.root / 'not_read', module, optimizer, scheduler, CameraBatchSampler(), identity)
        identical(self, before, train.tensor_identity(module))

    def test_sampler_tampering_rejected_before_model_mutation(self):
        module, optimizer, scheduler = model(self.cfg)
        train.train_update(module, optimizer, scheduler, batch())
        path = train.save_checkpoint(self.root, module, optimizer, scheduler, CameraBatchSampler(),
                                     self.identity, {}, 1)
        payload = train.read_checkpoint(path)
        payload['stage1_bc']['sampler']['next_batch'] = 4
        torch.save(payload, path / 'training.pt')
        receipt = json.loads((path / 'checkpoint.json').read_text())
        receipt['sha256']['training.pt'] = train.sha256(path / 'training.pt')
        train.write_json(path / 'checkpoint.json', receipt)
        before = train.tensor_identity(module)
        with self.assertRaisesRegex(ValueError, 'Sampler cursor'):
            train.restore_checkpoint(path, module, optimizer, scheduler, CameraBatchSampler(), self.identity)
        identical(self, before, train.tensor_identity(module))

    def test_terminal_cursor_and_completed_checkpoint(self):
        sampler = CameraBatchSampler()
        sampler.set_progress(40, 0)
        self.assertEqual(list(sampler), [])
        self.assertEqual(len(sampler), 0)
        module, optimizer, scheduler = model(self.cfg)
        # A terminal serialization fixture does not claim 75k trained updates.
        scheduler.last_epoch = 75000
        path = train.save_checkpoint(self.root, module, optimizer, scheduler, sampler,
                                     self.identity, {}, 75000)
        self.assertFalse((path / 'INCOMPLETE').exists())
        self.assertEqual(train.read_checkpoint(path)['stage1_bc']['cursor']['epoch'], 40)

    def test_evaluation_failure_leaves_completed_checkpoint_in_incomplete_run(self):
        cfg = deepcopy(self.cfg)
        cfg.update(updates_per_epoch=2, total_updates=4)
        module, _, _ = model(self.cfg)
        data = mock.Mock(identity={'fixture': True})
        output = self.root / 'run'
        args = SimpleNamespace(b_root='B', c_root='C', val_root='VAL', initializer='initializer',
                               output=str(output), admit_only=False, device='cpu', resume=None, stop_after_updates=2)
        samples = []
        for i in range(2):
            value = batch(i, i + 1)
            value.update(sample_id=['fixture'] * 16, source_dataset=['B'] * 16,
                         sample_sha256=['sha'] * 16, global_index=torch.arange(16), local_index=torch.arange(16),
                         selected_camera_indices=torch.zeros(16, i + 1, dtype=torch.long), scene_seed=torch.arange(16))
            samples.append(value)
        with mock.patch('cross_view_transformer.data.stage1_bc.BCTrainDataset', return_value=data), \
             mock.patch('cross_view_transformer.data.stage1_bc.NativeValidationDataset', return_value=data), \
             mock.patch('av_rig_design.perception.cvt.NUSCENES_VEHICLE_SHA256', 'fixture'), \
             mock.patch.object(train, 'sha256', return_value='fixture'), \
             mock.patch.object(train, 'build_module', return_value=(module, {})), \
             mock.patch.object(train, 'make_loader', return_value=samples), \
             mock.patch.object(train, 'evaluate', side_effect=[{'step': 0}, RuntimeError('development failed')]):
            with self.assertRaisesRegex(RuntimeError, 'development failed'):
                train.run_training(args, cfg)
        self.assertTrue((output / 'checkpoint-00000002/checkpoint.json').is_file())
        self.assertFalse((output / 'checkpoint-00000002/INCOMPLETE').exists())
        self.assertTrue((output / 'INCOMPLETE').exists())
        self.assertFalse((output / 'completion.json').exists())
        self.assertIn('development failed', (output / 'failure.json').read_text())

    def test_successful_bounded_run_preserves_full_scheduler_horizon(self):
        module, _, _ = model(self.cfg)
        data = mock.Mock(identity={'fixture': True})
        output = self.root / 'normal'
        args = SimpleNamespace(b_root='B', c_root='C', val_root='VAL', initializer='initializer',
                               output=str(output), admit_only=False, device='cpu', resume=None, stop_after_updates=1)
        value = batch()
        value.update(sample_id=['fixture'] * 16, source_dataset=['B'] * 16,
                     sample_sha256=['sha'] * 16, global_index=torch.arange(16), local_index=torch.arange(16),
                     selected_camera_indices=torch.zeros(16, 1, dtype=torch.long), scene_seed=torch.arange(16))
        def evaluation(*arguments):
            train.write_json(output / 'validation-step-00000000.json', {'step': 0})
            return {'step': 0}
        with mock.patch('cross_view_transformer.data.stage1_bc.BCTrainDataset', return_value=data), \
             mock.patch('cross_view_transformer.data.stage1_bc.NativeValidationDataset', return_value=data), \
             mock.patch('av_rig_design.perception.cvt.NUSCENES_VEHICLE_SHA256', 'fixture'), \
             mock.patch.object(train, 'sha256', return_value='fixture'), \
             mock.patch.object(train, 'build_module', return_value=(module, {})), \
             mock.patch.object(train, 'make_loader', return_value=[value]), \
             mock.patch.object(train, 'evaluate', side_effect=evaluation):
            train.run_training(args, self.cfg)
            saved = train.read_checkpoint(output / 'checkpoint-00000001')
        self.assertEqual(saved['lr_schedulers'][0]['total_steps'], 75000)
        self.assertFalse((output / 'INCOMPLETE').exists())
        self.assertEqual(json.loads((output / 'completion.json').read_text())['status'], 'completed_bounded_segment')


if __name__ == '__main__':
    unittest.main()
