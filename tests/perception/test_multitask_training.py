"""Supervised PM updates, admission and complete perception snapshots."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
import yaml

from tests.fixtures.paths import PROJECT
from tests.fixtures.perception import TinyCVT, TinyPM, camera_inputs, small_targets
from av_rig_design.perception.model import MultiTaskPerception, VehicleOnlyPerception
from av_rig_design.perception.diagnostics import validate_training_case
from av_rig_design.perception.training import (
    supervised_update, capture_perception_training_state, restore_perception_training_state)


class MultitaskPerceptionTest(unittest.TestCase):
    def test_two_task_fifo_uses_each_observation_and_both_losses_without_signal(self):
        from av_rig_design.perception.training import supervised_fifo_update
        from av_rig_design.perception.losses import MaskedLaneLoss
        from cross_view_transformer.losses import SigmoidFocalLoss

        class IndexedPM(nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = nn.Parameter(torch.linspace(-.3, .4, 48).reshape(6, 2, 2, 2))

            def forward(self, inputs):
                index = int(inputs['image'][0, 0, 0, 0, 0])
                return dict(bev=self.logits[index:index+1, :1], lane=self.logits[index:index+1, 1:])

        cases = []
        for i in range(6):
            inputs = camera_inputs(cameras=i+1)
            inputs['image'].fill_(i)
            valid = torch.tensor([[[[True, False], [True, False]]]])
            if i == 5:
                valid[:] = False  # The loss safely handles no known cells; reward admission rejects it earlier.
            targets = dict(vehicle_bev=torch.full((1, 1, 2, 2), float(i % 2)),
                           lane_bev=torch.zeros(1, 1, 2, 2), lane_valid=valid)
            cases.append(dict(inputs=inputs, targets=targets))
        model = IndexedPM()
        reference = deepcopy(model)
        expected = sum((SigmoidFocalLoss(alpha=-1., gamma=2., reduction='mean')(
            reference(c['inputs'])['bev'], c['targets']['vehicle_bev'])
            + MaskedLaneLoss()(reference(c['inputs']), c['targets'])) / 6 for c in cases)
        expected.backward()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10)
        for step in range(2):
            report = supervised_fifo_update(model, cases, optimizer, scheduler, supervision='vehicle_lane',
                                           loss_coefficients=dict(vehicle=1., lane=1., signal=0.))
            self.assertEqual(report['observations'], 6)
            self.assertEqual(set(report['per_sample']), {'vehicle', 'lane'})
            self.assertEqual(scheduler.last_epoch, step+1)
            if step == 0:
                torch.testing.assert_close(model.logits.grad, reference.logits.grad)
                self.assertAlmostEqual(report['loss'], float(expected), places=6)
            self.assertTrue((model.logits.grad[:, 0].flatten(1).abs().sum(1) > 0).all())
            self.assertTrue((model.logits.grad[:5, 1, :, 0].abs().sum(1) > 0).all())
            self.assertEqual(float(model.logits.grad[:, 1, :, 1].abs().sum()), 0.)
            self.assertEqual(float(model.logits.grad[5, 1].abs().sum()), 0.)
        state = capture_perception_training_state(model, optimizer, scheduler, 2)
        restored = IndexedPM()
        opt = torch.optim.AdamW(restored.parameters(), lr=.001)
        sched = torch.optim.lr_scheduler.StepLR(opt, 10)
        self.assertEqual(restore_perception_training_state(state, restored, opt, sched), 2)
        torch.testing.assert_close(restored.logits, model.logits, rtol=0, atol=0)

    def test_vehicle_adapter_preserves_logits_without_auxiliary_parameters(self):
        native = TinyCVT().eval()
        model = VehicleOnlyPerception(native).eval()
        inputs = camera_inputs(cameras=2)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(inputs)['bev'], native(inputs)['bev']))
        self.assertEqual(set(model(inputs)), {'bev'})
        self.assertEqual(set(model.state_dict()), {'cvt.' + key for key in native.state_dict()})
        with self.assertRaisesRegex(ValueError, 'RGB and calibration only'):
            model(dict(inputs, vehicle_bev=torch.zeros(1)))

    def test_vehicle_update_uses_every_example_and_native_snapshot_preserves_bn(self):
        class VehicleFixture(nn.Module):
            def __init__(self):
                super().__init__()
                self.pixels = nn.Parameter(torch.tensor([-.3, .4]).reshape(2, 1, 1, 1).expand(2, 1, 2, 2).clone())
                self.bn = nn.BatchNorm2d(1)
                self.register_buffer('grid', torch.arange(3.), persistent=False)

            def forward(self, inputs):
                return {'bev': self.bn(self.pixels)}

        model = VehicleFixture().eval()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10)
        targets = {'vehicle_bev': small_targets()['vehicle_bev']}
        report = supervised_update(model, {}, targets, optimizer, scheduler, supervision='vehicle',
                                   loss_coefficients=dict(vehicle=1., lane=0., signal=0.))
        self.assertEqual(set(report['per_sample']), {'vehicle'})
        self.assertEqual(len(report['per_sample']['vehicle']), 2)
        self.assertTrue((model.pixels.grad.flatten(1).abs().sum(1) > 0).all())
        self.assertEqual(int(model.bn.num_batches_tracked), 1)
        self.assertFalse(any(module.training for module in model.modules()))
        before = {key: value.clone() for key, value in model.named_buffers()}
        with torch.no_grad():
            logits = model({})['bev'].clone()
            model({})
        self.assertTrue(all(torch.equal(before[key], value) for key, value in model.named_buffers()))
        state = capture_perception_training_state(model, optimizer, scheduler, 1)
        restored = VehicleFixture()
        new_optimizer = torch.optim.AdamW(restored.parameters(), lr=.001)
        new_scheduler = torch.optim.lr_scheduler.StepLR(new_optimizer, 10)
        self.assertEqual(restore_perception_training_state(state, restored, new_optimizer, new_scheduler), 1)
        with torch.no_grad():
            self.assertTrue(torch.equal(logits, restored({})['bev']))
        self.assertTrue(all(torch.equal(value, dict(restored.named_buffers())[key])
                            for key, value in model.named_buffers()))
        with self.assertRaisesRegex(ValueError, 'only vehicle targets'):
            supervised_update(model, {}, dict(targets, lane_bev=torch.full((1,), float('nan'))), optimizer,
                              supervision='vehicle')

    def test_vehicle_loss_is_full_batch_mean_without_batchnorm_coupling(self):
        from cross_view_transformer.losses import SigmoidFocalLoss

        class IndependentSamples(nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = nn.Parameter(torch.tensor([-.3, .4]).reshape(2, 1, 1, 1))

            def forward(self, inputs):
                return {'bev': self.logits}

        model = IndependentSamples()
        target = torch.tensor([1., 0.]).reshape(2, 1, 1, 1)
        reference = model.logits.detach().clone().requires_grad_()
        expected = SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')(reference, target).mean()
        expected.backward()
        report = supervised_update(model, {}, {'vehicle_bev': target},
                                   torch.optim.SGD(model.parameters(), lr=.01), supervision='vehicle')
        self.assertEqual(report['loss'], float(expected))
        self.assertTrue(torch.equal(model.logits.grad, reference.grad))
        self.assertTrue((model.logits.grad.flatten().abs() > 0).all())

    def test_training_signature_preserves_saved_model_and_module_identities(self):
        from av_rig_design.perception.training import _training_signature

        perception = MultiTaskPerception(TinyCVT())
        optimizer = torch.optim.AdamW(perception.parameters(), lr=.001)
        signature = _training_signature(perception, optimizer, None)
        self.assertEqual(signature['model_class'], 'multitask_perception.MultiTaskPerception')
        self.assertEqual(signature['modules'][0], ('', 'multitask_perception.MultiTaskPerception'))
        self.assertEqual([name for name, _ in signature['modules']], [
            '', 'cvt', 'cvt.encoder', 'cvt.encoder.backbone', 'cvt.decoder', 'cvt.to_logits',
            'lane_head', 'signal_head', 'signal_head.0', 'signal_head.1', 'signal_head.2', 'signal_head.3',
        ])

    def test_training_admission_rejects_reserved_intersections_and_diagnostic_cases(self):
        project = PROJECT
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

        # Initialized moments have their own shape/key/dtype/finite contract.
        initialized = TinyPM().eval()
        initialized.register_buffer('runtime_grid', torch.arange(4.), persistent=False)
        initialized_optimizer = torch.optim.AdamW(initialized.parameters(), lr=.001)
        initialized_scheduler = torch.optim.lr_scheduler.OneCycleLR(initialized_optimizer,
            max_lr=.001, total_steps=10, cycle_momentum=False)
        supervised_update(initialized, camera_inputs(2), small_targets(),
                          initialized_optimizer, initialized_scheduler)
        initialized_snapshot = capture_perception_training_state(
            initialized, initialized_optimizer, initialized_scheduler, 1, dict(run='fixture'))
        identifier = initialized_snapshot['optimizer']['param_groups'][0]['params'][0]
        corruptions = [
            ('moment_shape', 'exp_avg', torch.ones(5)),
            ('missing_moment', 'exp_avg', None),
            ('scalar_moment', 'exp_avg_sq', 0.),
            ('moment_dtype', 'exp_avg', torch.ones(3).double()),
            ('moment_nan', 'exp_avg', torch.full((3,), float('nan'))),
            ('moment_inf', 'exp_avg', torch.full((3,), float('inf'))),
        ]
        with torch.no_grad():
            initialized.logits.add_(7.)
        for description, key, replacement in corruptions:
            with self.subTest(corruption=description):
                bad = deepcopy(initialized_snapshot)
                if replacement is None:
                    del bad['optimizer']['state'][identifier][key]
                else:
                    bad['optimizer']['state'][identifier][key] = replacement
                before = capture_perception_training_state(
                    initialized, initialized_optimizer, initialized_scheduler, 1)
                with self.assertRaises(ValueError):
                    restore_perception_training_state(
                        bad, initialized, initialized_optimizer, initialized_scheduler)
                self.assert_training_state_equal(before, capture_perception_training_state(
                    initialized, initialized_optimizer, initialized_scheduler, 1))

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
