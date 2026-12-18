"""CPU fixtures for process-separated B+C qualification; no CARLA or GPU."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from av_rig_design.perception import stage1_qualification as qualification
from av_rig_design.perception import stage1_training as train
from tests.perception.test_stage1_bc_training import batch, model


class FixtureDataset(torch.utils.data.Dataset):
    """Small tensors for native sampler indices; never represented as real data."""
    def __len__(self):
        return 30000

    def __getitem__(self, key):
        index, epoch, cameras = key
        sample = {name: value[0] for name, value in batch(index, cameras).items()}
        sample.update(sample_id=f'train-{index:07d}', source_dataset='B' if index < 25000 else 'C',
                      global_index=index, selected_camera_indices=torch.arange(cameras),
                      sample_sha256=f'fixture-{index}')
        return sample


def build_fixture(cfg, initializer):
    return model(cfg)[0], {'fixture': True}


def run_fixture(phase, output, resume=None):
    """Callable from separate interpreters to test the actual checkpoint protocol."""
    cfg = train.load_configuration(train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
    cfg['num_workers'] = 0
    args = SimpleNamespace(output=str(output), phase=phase, device='cpu', max_lr=False,
                           updates=3, initializer='fixture', resume=resume)
    identity = dict(configuration=cfg, source_sha256={'fixture': 'qualification-v1'},
                    datasets={'fixture': True}, initializer_sha256='fixture')
    return qualification.execute_phase(args, cfg, FixtureDataset(), identity, build_module=build_fixture)


def run_study_fixture(role, output, seed=None, envelope=None, reference=None, resume=None):
    """Actual separate CPU processes exercise diagnostics using tiny named fixtures."""
    cfg = train.load_configuration(train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
    cfg['num_workers'] = 0
    args = SimpleNamespace(output=str(output), device='cpu', initializer='fixture', study_role=role,
                           study_seed=seed, envelope=envelope, reference=reference, resume=resume)
    identity = dict(configuration=cfg, source_sha256={'fixture': 'recovery-study-v1'},
                    datasets={'fixture': True}, initializer_sha256='fixture')
    function = qualification.run_study_seed if role == 'seed' else qualification.run_study_trajectory
    return function(args, cfg, FixtureDataset(), identity, build_module=build_fixture)


class QualificationTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_stress_has_eight_distinct_b_and_c_records_at_six_views(self):
        for item in qualification._stress_batches(FixtureDataset(), 3):
            self.assertEqual(tuple(item['image'].shape), (16, 6, 3, 4, 4))
            self.assertEqual(item['source_dataset'].count('B'), 8)
            self.assertEqual(item['source_dataset'].count('C'), 8)
            self.assertEqual(len(set(item['sample_id'])), 16)

    def test_hashes_include_targets_and_finite_optimizer_check(self):
        first = batch()
        before = qualification.tensor_hashes(first)
        first['bev'][0, 0, 0, 0] += 1
        after = qualification.tensor_hashes(first)
        self.assertNotEqual(before['bev'], after['bev'])
        self.assertEqual(before['image'], after['image'])
        self.assertFalse(qualification.finite_state({'slot': [torch.tensor(float('nan'))]}))

    def test_state_payload_tampering_is_rejected(self):
        cfg = train.load_configuration(train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
        module, optimizer, scheduler = model(cfg)
        receipt = qualification.save_state(self.root, 'state', module, optimizer, scheduler)
        (self.root / receipt['path']).write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'hash/path'):
            qualification.read_state(self.root, receipt)

    def test_three_actual_cpu_processes_restore_exact_state_and_batch_cursor(self):
        reference, split, resumed = [self.root / name for name in ('reference', 'split', 'resumed')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for phase, output, resume in [('reference', reference, None), ('split', split, None),
                                      ('resume', resumed, str(reference / 'checkpoint-00000001'))]:
            code = ('from tests.perception.test_stage1_bc_qualification import run_fixture; '
                    f'run_fixture({phase!r}, {str(output)!r}, {resume!r})')
            completed = subprocess.run([sys.executable, '-B', '-c', code], env=env, cwd=train.PROJECT,
                                       text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = qualification.compare_phases(reference, split, resumed, self.root / 'comparison')
        self.assertEqual(result['status'], 'passed')
        self.assertTrue(result['continuation']['bit_exact'])
        self.assertTrue(result['immediate_restore']['bit_exact'])
        self.assertEqual(result['sample_presentations'], 48)
        self.assertEqual(len(set(result['distinct_process_ids'])), 3)
        self.assertEqual(result['criterion'], {'atol': 0., 'rtol': 0.})
        # Distinguish independent prefix numerical drift from exact restoration.
        prefix_receipt_path = split / 'phase.json'
        prefix_receipt = json.loads(prefix_receipt_path.read_text())
        boundary = qualification.read_state(split, prefix_receipt['boundary_state'])
        parameter = next(value for value in boundary['model'].values() if value.is_floating_point())
        parameter.add_(.01)
        boundary_path = split / prefix_receipt['boundary_state']['path']
        torch.save(boundary, boundary_path)
        prefix_receipt['boundary_state']['sha256'] = train.sha256(boundary_path)
        prefix_receipt_path.write_text(json.dumps(prefix_receipt))
        with self.assertRaisesRegex(ValueError, 'split_boundary'):
            qualification.compare_phases(reference, split, resumed, self.root / 'prefix-drift')
        drift = json.loads((self.root / 'prefix-drift/comparison.json').read_text())
        self.assertEqual(drift['failed_comparisons'], ['split_boundary'])
        self.assertTrue(drift['immediate_restore']['bit_exact'])
        self.assertTrue(drift['continuation']['bit_exact'])
        for directory in (reference, split, resumed):
            self.assertFalse((directory / 'INCOMPLETE').exists())
        # A wrong input identity must fail even when final tensors still match.
        receipt_path = resumed / 'phase.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['updates'][0]['global_indices'][0] += 1
        receipt_path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, 'sample order'):
            qualification.compare_phases(reference, split, resumed, self.root / 'bad-comparison')
        self.assertTrue((self.root / 'bad-comparison/INCOMPLETE').exists())
        self.assertEqual(json.loads((self.root / 'bad-comparison/comparison.json').read_text())['status'], 'failed')

    def test_failed_optimizer_phase_preserves_incomplete_receipt(self):
        with mock.patch.object(qualification, 'measured_update', side_effect=RuntimeError('fixture update failure')):
            with self.assertRaisesRegex(RuntimeError, 'fixture update'):
                run_fixture('reference', self.root / 'failure')
        self.assertTrue((self.root / 'failure/INCOMPLETE').exists())
        self.assertEqual(json.loads((self.root / 'failure/phase.json').read_text())['status'], 'failed')

    def test_elementwise_statistics_use_same_index_and_reject_nonfinite(self):
        left = torch.tensor([1000., 0.], dtype=torch.float64)
        right = torch.tensor([1000., 1.e-4], dtype=torch.float64)
        result = qualification.elementwise_errors(left, right)
        self.assertAlmostEqual(result['maximum_absolute'], 1.e-4)
        self.assertAlmostEqual(result['maximum_scaled'], 1.e-4 / (1.e-6 + 1.e-5 * 1.e-4))
        self.assertEqual(result['largest_absolute_pair']['flat_index'], 1)
        self.assertEqual(result['largest_absolute_pair']['left'], 0.)
        self.assertEqual(result['largest_absolute_pair']['right'], 1.e-4)
        self.assertEqual(result['fraction_over_strict'], .5)
        for value in (float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                qualification.elementwise_errors(torch.tensor([value]), torch.tensor([0.]))

    def test_study_admission_reuses_only_matching_source_runtime_and_capacity(self):
        prior_source = self.root / 'prior-source'
        names = ['av_rig_design/perception/stage1_training.py',
                 'av_rig_design/perception/stage1_qualification.py',
                 'av_rig_design/perception/model.py']
        original = {}
        for name in names:
            path = prior_source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('original fixture ' + name)
            original[name] = train.sha256(path)
        manifest = prior_source / 'SOURCE_SHA256SUMS'
        manifest.write_text(''.join(f'{digest}  {name}\n' for name, digest in original.items()))
        current = dict(original, **{names[0]: 'reviewed-observer-change'})
        cfg, backend = {'fixture': 'configuration'}, {'fixture': 'backend'}
        old = dict(configuration=cfg, source_sha256=original, initializer_sha256='initializer',
                   datasets={'train': {'fixture': 'train'}, 'validation': {'fixture': 'val'}},
                   numerical_backend=backend)
        admission = self.root / 'prior-job/admission/admission.json'
        admission.parent.mkdir(parents=True)
        train.write_json(admission, dict(status='admitted_without_training', identity=old,
                                        native_decode={'status': 'passed'}))
        prior_job = admission.parent.parent
        runtime = dict(gpu_name='NVIDIA A100 80GB PCIe', gpu_memory_bytes=80 * 2**30,
                       driver_versions=['fixture-driver'], python='3.10.22')
        train.write_json(prior_job / 'runtime.json', runtime)
        phases = []
        for name in ('six-camera', 'six-camera-max-lr'):
            path = prior_job / name / 'phase.json'; path.parent.mkdir()
            train.write_json(path, dict(status='passed', identity=old, final_step=3, updates=[{}, {}, {}]))
            phases.append(path)
        dataset = mock.Mock(identity=old['datasets']['train'])
        validation = mock.Mock(identity=old['datasets']['validation'])
        args = SimpleNamespace(admission=str(admission), prior_source=str(prior_source),
                               val_root='frozen-view', val_manifest_sha256='frozen-sha',
                               initializer='initializer', device='cuda')
        actual_sha = train.sha256
        def hashes(path):
            if str(path) == 'initializer': return 'initializer'
            if Path(path) == manifest: return 'a8120c1b9788f43fa3e98e8abfd47a5643c051766b22a308790dd45b7c03737c'
            return actual_sha(path)
        live_runtime = dict(gpu=runtime['gpu_name'], memory_bytes=runtime['gpu_memory_bytes'],
                            drivers=runtime['driver_versions'], python=runtime['python'])
        with mock.patch.object(train, 'sha256', side_effect=hashes), \
             mock.patch.object(train, 'source_identity', return_value=current) as source, \
             mock.patch.object(train, 'numerical_backend', return_value=backend) as numerical, \
             mock.patch.object(qualification, 'study_runtime', return_value=live_runtime) as hardware, \
             mock.patch('cross_view_transformer.data.stage1_bc.NativeValidationDataset', return_value=validation) as reader:
            result = qualification.study_admission(args, cfg, dataset)
            self.assertFalse(result['recovery_diagnostic']['production_admission'])
            self.assertEqual(result['recovery_diagnostic']['changed_source'], [names[0]])
            self.assertEqual(result['recovery_diagnostic']['capacity_receipts'],
                             {path.parent.name: actual_sha(path) for path in phases})
            reader.assert_called_once_with('frozen-view', verify_payloads=False, expected_manifest_sha256='frozen-sha')
            dataset.verify_identity.assert_called_once()
            validation.verify_identity.assert_called_once()
            source.return_value = dict(current, **{names[2]: 'unrelated-model-change'})
            with self.assertRaisesRegex(ValueError, 'Non-diagnostic source'):
                qualification.study_admission(args, cfg, dataset)
            source.return_value = current
            numerical.return_value = {'fixture': 'different-backend'}
            with self.assertRaisesRegex(ValueError, 'backend admission'):
                qualification.study_admission(args, cfg, dataset)
            numerical.return_value = backend
            hardware.return_value = dict(live_runtime, drivers=['different-driver'])
            with self.assertRaisesRegex(ValueError, 'hardware/runtime'):
                qualification.study_admission(args, cfg, dataset)
            hardware.return_value = live_runtime
            phase = json.loads(phases[0].read_text()); phase['status'] = 'failed'
            train.write_json(phases[0], phase)
            with self.assertRaisesRegex(ValueError, 'capacity phase'):
                qualification.study_admission(args, cfg, dataset)
            phase['status'] = 'passed'; train.write_json(phases[0], phase)
            manifest.write_text(manifest.read_text().replace(original[names[2]], 'wrong-source-digest'))
            with self.assertRaisesRegex(ValueError, 'Prior admitted source'):
                qualification.study_admission(args, cfg, dataset)

    def test_strict_probe_only_classifies_explicit_unsupported_operation(self):
        cfg = train.load_configuration(train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
        cfg['num_workers'] = 0
        dataset = mock.Mock(identity={'fixture': True})
        errors = [RuntimeError('upsample_bilinear2d_backward_out_cuda does not have a deterministic implementation'),
                  RuntimeError('deterministic probe CUDA out of memory'), FloatingPointError('bad gradient')]
        for index, error in enumerate(errors):
            with self.subTest(error=repr(error)):
                output = self.root / f'probe-{index}'
                args = SimpleNamespace(output=str(output), device='cpu', initializer='fixture')
                with mock.patch.object(qualification, 'lock_study_backend') as lock, \
                     mock.patch.object(qualification, 'study_runtime', return_value={'fixture': True}), \
                     mock.patch.object(train, 'source_identity', return_value={'fixture': 'source'}), \
                     mock.patch.object(train, 'sha256', return_value='fixture'), \
                     mock.patch.object(train, 'make_loader', return_value=[batch()]), \
                     mock.patch.object(torch.Tensor, 'backward', side_effect=error), \
                     mock.patch.object(torch.optim.AdamW, 'step') as step:
                    if index == 0:
                        result = qualification.run_deterministic_probe(args, cfg, dataset, build_module=build_fixture)
                        self.assertEqual(result['status'], 'unsupported')
                    else:
                        with self.assertRaises(type(error)):
                            qualification.run_deterministic_probe(args, cfg, dataset, build_module=build_fixture)
                    lock.assert_called_once_with(strict=True)
                    step.assert_not_called()
                receipt = json.loads((output / 'probe.json').read_text())
                self.assertEqual(receipt['optimizer_updates'], 0)
                self.assertEqual(receipt['status'], 'unsupported' if index == 0 else 'failed')
                self.assertIn(str(error), receipt['traceback'])

    def test_study_grouping_separates_bn_adamw_and_exact_rng(self):
        cfg = train.load_configuration(train.PROJECT / 'av_rig_design/configs/vehicle_lane_stage1_bc.yaml')
        module, optimizer, scheduler = model(cfg)
        train.train_update(module, optimizer, scheduler, batch())
        inventory = qualification.study_inventory(module, optimizer)
        before = train.full_state_cpu(module, optimizer, scheduler)
        after = deepcopy(before)
        bn_name = 'backbone.cvt.encoder.1.running_var'
        weight_name = 'backbone.cvt.encoder.0.weight'
        after['model'][bn_name].add_(1.e-3)
        after['model'][weight_name].add_(1.e-4)
        slot = next(iter(after['optimizer']['state']))
        after['optimizer']['state'][slot]['exp_avg'].add_(1.e-4)
        after['rng']['cpu'][0] ^= 1
        comparison = qualification.compare_study_snapshot(before, after, 'postupdate', inventory)
        self.assertFalse(comparison['exact'])
        self.assertIn('rng', comparison['exact_failures'])
        self.assertEqual(comparison['tensors']['model.' + bn_name]['group'], 'encoder/bn_buffer')
        self.assertEqual(comparison['tensors']['model.' + weight_name]['group'], 'encoder/parameter')
        self.assertTrue(comparison['tensors'][f'optimizer.state.{slot}.exp_avg']['group'].startswith('adamw/'))
        self.assertNotIn('rng.cpu', comparison['tensors'])
        after = deepcopy(before)
        after['optimizer']['state'][slot]['step'] += 1
        comparison = qualification.compare_study_snapshot(before, after, 'postupdate', inventory)
        self.assertIn(f'optimizer.state.{slot}.step', comparison['exact_failures'])

    def test_prospective_study_uses_separate_controls_heldout_and_recovery(self):
        seed = self.root / 'seed'
        controls = [self.root / f'control-{i}' for i in range(3)]
        heldout, recovered = self.root / 'heldout', self.root / 'recovered'
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        def launch(role, output, **kwargs):
            arguments = ', '.join(f'{key}={str(value)!r}' for key, value in kwargs.items())
            code = ('from tests.perception.test_stage1_bc_qualification import run_study_fixture; '
                    f'run_study_fixture({role!r}, {str(output)!r}' + (', ' + arguments if arguments else '') + ')')
            process = subprocess.run([sys.executable, '-B', '-c', code], cwd=train.PROJECT, env=env,
                                     capture_output=True, text=True, timeout=60)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        launch('seed', seed)
        for control in controls:
            launch('control', control, seed=seed)
        envelope_dir = self.root / 'envelope'
        envelope = qualification.freeze_study_envelope(controls, seed, envelope_dir)
        self.assertEqual(envelope['status'], 'locked')
        self.assertEqual(len(envelope['bounds']), 24)
        envelope_path = envelope_dir / 'envelope.json'
        envelope_sha = train.sha256(envelope_path)
        launch('heldout', heldout, seed=seed, envelope=envelope_path)
        launch('recovered', recovered, seed=seed, envelope=envelope_path, reference=heldout,
               resume=heldout / 'checkpoint-00000003')
        args = SimpleNamespace(output=str(self.root / 'assessment'), envelope=str(envelope_path),
                               study_seed=str(seed), reference=str(heldout), resumed=str(recovered))
        assessed = qualification.assess_study(args)
        self.assertEqual(assessed['status'], 'bounded_screen_passed')
        self.assertFalse(assessed['production_qualified'])
        self.assertTrue(assessed['exact_restoration'])
        self.assertEqual(train.sha256(envelope_path), envelope_sha)
        self.assertTrue(all(item['within_envelope'] for item in assessed['comparisons'].values()))

        # Held-out evidence cannot be used to fit its own acceptance envelope.
        with self.assertRaisesRegex(ValueError, 'controls'):
            qualification.freeze_study_envelope([controls[0], controls[1], heldout], seed, self.root / 'circular')
        reference = qualification.load_study(heldout)
        restored = qualification.load_study(recovered)
        inventory = qualification.load_study(seed)['inventory']
        missing = deepcopy(restored)
        missing['updates'] = []
        with self.assertRaises(ValueError):
            qualification.compare_study_trajectories(heldout, reference, recovered, missing, inventory)
        wrong = deepcopy(restored)
        wrong['updates'][0]['sample_presentations'] += 16
        with self.assertRaisesRegex(ValueError, 'accounting'):
            qualification.compare_study_trajectories(heldout, reference, recovered, wrong, inventory)

        # A genuine held-out numerical excess must fail without changing bounds.
        altered = deepcopy(restored)
        receipt = altered['updates'][0]['snapshots']['forward']
        snapshot = qualification.read_state(recovered, receipt)
        snapshot['prediction']['bev'].add_(1.)
        changed_path = recovered / receipt['path']
        torch.save(snapshot, changed_path)
        with self.assertRaisesRegex(ValueError, 'hash/path'):
            qualification.read_state(recovered, receipt)
        receipt['sha256'] = train.sha256(changed_path)
        comparison = qualification.compare_study_trajectories(heldout, reference, recovered, altered, inventory)
        result = qualification.check_envelope(comparison, envelope)
        self.assertFalse(result['within_envelope'])
        self.assertTrue(any(row.get('tensor') == 'prediction.bev' for row in result['failures']))
        self.assertEqual(train.sha256(envelope_path), envelope_sha)


if __name__ == '__main__':
    unittest.main()
