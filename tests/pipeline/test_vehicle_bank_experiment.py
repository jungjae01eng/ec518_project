"""Disposable CPU checks for the vehicle-bank baseline and native PPO handoff."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from av_rig_design.pipeline.experiment import (load_experiment_config, evaluate_vehicle_baselines,
    execute_run, _require_vehicle_baseline, load_run_settings, _policy_optimizer_steps,
    _load_components, admit_run, _LedgerCameraEnv)
from tests.fixtures.checkpoints import CheckpointFeatures
from tests.fixtures.paths import SOURCE
from tests.fixtures.pipeline import CaptureProvider
from tests.pipeline.test_experiment import predictable_placement


class VehicleFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logit = torch.nn.Parameter(torch.tensor(.2))
        self.register_buffer('nonpersistent', torch.tensor(3.), persistent=False)

    def forward(self, inputs):
        return dict(bev=self.logit.expand(1, 1, 200, 200))


class BankFixture(CaptureProvider):
    """Nine genuine synthetic target contents; no simulator or geometry claim."""
    def capture(self, rig, role):
        self.calls += 1
        return [self.case(rig, role, index) for index in range(6 if role == 'train' else 3)]

    def case(self, rig, role, index):
        case = super().case(rig, role, index)
        mask = np.zeros((1, 1, 200, 200), dtype=np.float32)
        offset = index * 8 + (0 if role == 'train' else 100)
        mask[:, :, offset:offset+4, 10:20] = 1
        case['targets'] = dict(vehicle_bev=mask)
        case['metadata'].update(task_scope='vehicle_only', vehicle_target_scope='npc_only',
            bank_manifest_sha256='a'*64, layout_id=role+str(index))
        return case


def settings(root):
    root = Path(root)
    (root/'bank').mkdir()
    for name in ('manifest.json', 'vehicle.ckpt'):
        (root/name).write_text('synthetic fixture identity')
    return dict(version=1, dataset_root=str(root/'bank'), panels=str(root/'manifest.json'),
        canonical_annotations=None, perception_checkpoint=str(root/'vehicle.ckpt'),
        policy_initializer=str(root/'vehicle.ckpt'), output=str(root/'run'), resume=None,
        baseline_receipt=str(root/'baselines.json'), perception_device='cpu', policy_device='cpu',
        chunk_timesteps=18, stop_timesteps=18,
        pm_schedule=dict(max_lr=.0004, weight_decay=.01, total_steps=108),
        panel_specification={role: [dict(scene_id=role+str(i)) for i in range(6 if role=='train' else 3)]
                             for role in ('train', 'design_validation')},
        server=dict(host='localhost', port=2070, owned=True))


def components():
    return VehicleFixture(), BankFixture(), dict(features_extractor_class=CheckpointFeatures, net_arch=[8])


class VehicleBankExperimentTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.config = load_experiment_config(SOURCE/'configs/vehicle_bank_smoke18.yaml')

    def test_profile_preserves_optional_placement_and_published_ppo(self):
        self.assertEqual(self.config['environment']['supervision'], 'vehicle')
        self.assertEqual(self.config['environment']['episode_len'], 6)
        self.assertEqual(self.config['environment']['cam_threshold'], .5)
        self.assertEqual(self.config['perception']['loss_coefficients'], dict(vehicle=1., lane=0., signal=0.))
        self.assertEqual(self.config['ppo'], dict(n_steps=18,batch_size=6,n_epochs=10,learning_rate=.0003,seed=2022))

    def test_empty_image_batches_can_leave_encoder_step_counter_behind(self):
        head = torch.nn.Linear(2, 7)
        encoder = torch.nn.Parameter(torch.zeros(2))
        optimizer = SimpleNamespace(state={head.bias:dict(step=30), encoder:dict(step=24)})
        model = SimpleNamespace(policy=SimpleNamespace(action_net=head, optimizer=optimizer))
        self.assertEqual(_policy_optimizer_steps(model), 30)

    def test_native_bank_provider_admits_without_rpc_or_test_capture(self):
        # Exercise the real provider/runner interface, not the three-role mock.
        from tests.simulation.test_vehicle_bank import fixture
        from av_rig_design.simulation.provider import ExclusiveCarlaOwner
        with tempfile.TemporaryDirectory() as root:
            run = settings(root)
            manifest, _ = fixture(Path(root) / 'bank')
            run['panels'] = str(manifest)
            with patch('av_rig_design.perception.cvt.load_vehicle_from_stage1',
                       return_value=VehicleFixture()), patch.object(
                       ExclusiveCarlaOwner, 'client_for', side_effect=AssertionError('Unexpected RPC')):
                model, provider, _ = _load_components(self.config, run, 'cpu')
                self.assertEqual(set(provider.partitions), {'train', 'design_validation', 'test'})
                self.assertEqual(provider.partitions['test'], set())
                with self.assertRaises(RuntimeError):
                    provider.capture(self.config['references']['fixed_rig'], 'test')
                result = admit_run(self.config, run, components=(model, provider,
                    dict(features_extractor_class=CheckpointFeatures, net_arch=[8])))
            self.assertEqual(result['status'], 'admitted_without_rpc')
            self.assertFalse(Path(run['output']).exists())

    def test_baseline_shares_first_rgb_and_binds_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            run = settings(root)
            model, provider, kwargs = components()
            result = evaluate_vehicle_baselines(self.config, run, components=(model, provider, kwargs))
            self.assertTrue(result['frozen_state_unchanged'])
            self.assertEqual(provider.calls, 2)  # One six-view capture per role, not four independent renders.
            self.assertEqual(len(result['capture_checks']), 9)
            self.assertEqual(len(result['rows']), 4)
            _require_vehicle_baseline(self.config, run)
            original = Path(run['baseline_receipt']).read_text()
            partial = json.loads(original)
            partial['rows'].pop()
            Path(run['baseline_receipt']).write_text(json.dumps(partial))
            with self.assertRaisesRegex(ValueError, 'matching frozen'):
                _require_vehicle_baseline(self.config, run)
            Path(run['baseline_receipt']).write_text(original)
            Path(run['perception_checkpoint']).write_text('changed donor')
            with self.assertRaisesRegex(ValueError, 'matching frozen'):
                _require_vehicle_baseline(self.config, run)

    def test_baseline_rejects_nonpersistent_buffer_mutation(self):
        class Mutating(VehicleFixture):
            def forward(self, inputs):
                self.nonpersistent.add_(1)
                return super().forward(inputs)
        with tempfile.TemporaryDirectory() as root:
            run = settings(root)
            with self.assertRaisesRegex(RuntimeError, 'parameters or buffers'):
                evaluate_vehicle_baselines(self.config, run, components=(Mutating(), BankFixture(), {}))
            self.assertFalse(Path(run['baseline_receipt']).exists())

    def test_runtime_bank_arrays_do_not_leak_into_saved_settings(self):
        with tempfile.TemporaryDirectory() as root:
            run = settings(root)
            run.pop('panel_specification')
            path = Path(root)/'settings.json'
            path.write_text(json.dumps(run))
            bank = dict(panels={role: [dict(scene_id=role+str(index), _boxes=np.zeros((2,4,8)))
                for index in range(6 if role=='train' else 3)] for role in ('train','design_validation')})
            with patch('av_rig_design.simulation.vehicle_bank.load_bank', return_value=bank):
                admitted = load_run_settings(path, self.config)
            json.dumps(admitted, allow_nan=False)
            self.assertNotIn('_boxes', admitted['panel_specification']['train'][0])

    def test_native_18_decision_fixture_records_updates_diversity_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as root:
            run = settings(root)
            evaluate_vehicle_baselines(self.config, run, components=components())
            with predictable_placement():
                result = execute_run(self.config, run, components=components())
            self.assertEqual(result['timesteps'], 18)
            self.assertEqual(result['pm_updates_this_run'], 108)
            self.assertEqual(result['unique_train_vehicle_masks'], 6)
            self.assertEqual(result['ppo_optimization_epochs'], 10)
            self.assertEqual(result['policy_optimizer_steps'], 30)
            self.assertTrue(result['checkpoint_integrity_verified'])
            self.assertEqual(result['camera_count_distribution'], {str(n):3 for n in range(1,7)})
            self.assertEqual(len(Path(run['output'], 'progress.jsonl').read_text().splitlines()), 18)
            self.assertTrue(Path(run['output'], 'progress.csv').exists())
            self.assertFalse(Path(run['output'], 'INCOMPLETE').exists())
            ledger = [json.loads(line) for line in Path(run['output'], 'transitions.jsonl').read_text().splitlines()]
            self.assertTrue(all(len(set(row['information']['training_vehicle_hashes'])) == 6 for row in ledger))

    def test_continuation_freezes_pm_at_108_and_keeps_full_rollout(self):
        with tempfile.TemporaryDirectory() as root:
            first = settings(root)
            evaluate_vehicle_baselines(self.config, first, components=components())
            original_apply = _LedgerCameraEnv._apply_action
            counter = [0]
            def first_gates(environment, action):
                counter[0] += 1
                chosen = np.asarray(action).copy()
                chosen[0] = -1 if counter[0] in (1, 7, 8, 13, 14) else 1
                return original_apply(environment, chosen)
            with predictable_placement(), patch.object(_LedgerCameraEnv, '_apply_action', first_gates):
                execute_run(self.config, first, components=components())
            self.assertEqual(json.loads((Path(first['output']) / 'summary.json').read_text())['optimizer_steps'], 78)
            resumed = dict(first, stop_timesteps=36,
                output=str(Path(root) / 'continue36'),
                resume=str(Path(first['output']) / 'checkpoint-00000018'),
                freeze_pm_at_schedule=True)
            def continuation_gates(environment, action):
                chosen = np.asarray(action).copy()
                chosen[0] = 1
                return original_apply(environment, chosen)
            with patch.object(_LedgerCameraEnv, '_apply_action', continuation_gates):
                result = execute_run(self.config, resumed, components=components())
            self.assertEqual(result['initial_timesteps'], 18)
            self.assertEqual(result['timesteps'], 36)
            self.assertEqual(result['pm_updates_this_run'], 30)
            self.assertEqual(result['optimizer_steps'], 108)
            self.assertEqual(result['pm_freeze']['first_frozen_decision'], 23)
            self.assertEqual(result['pm_freeze']['first_decision_without_updates'], 24)
            self.assertTrue(result['pm_freeze']['state_unchanged_after_freeze'])
            self.assertEqual(len(result['rollout_comparison']['second']['vehicle_ious']), 18)
            progress = [json.loads(line) for line in
                (Path(resumed['output']) / 'progress.jsonl').read_text().splitlines()]
            self.assertEqual([row['decision'] for row in progress], list(range(19, 37)))
            self.assertEqual(progress[4]['pm_updated_this_decision'], 6)
            self.assertEqual(progress[5]['pm_updated_this_decision'], 0)
            ledger = [json.loads(line) for line in
                (Path(resumed['output']) / 'transitions.jsonl').read_text().splitlines()]
            self.assertEqual(len(ledger), 18)
            self.assertEqual(sum(row['pm_updates'] for row in ledger), 30)
            self.assertEqual([row['timestep'] for row in ledger if row['pm_updates']], list(range(19, 24)))
            self.assertTrue(all(row['information']['pm_frozen'] for row in ledger[4:]))
            from av_rig_design.pipeline.experiment import _prepare_run
            from av_rig_design.camera_design.ppo import load_multitask_checkpoint
            fresh_environment, _, provenance = _prepare_run(self.config, resumed,
                components=components(), admission=True)
            try:
                restored = load_multitask_checkpoint(
                    Path(resumed['output']) / 'checkpoint-00000036', fresh_environment,
                    device='cpu', expected_provenance=provenance)
                self.assertEqual(restored.num_timesteps, 36)
                self.assertEqual(fresh_environment.optimizer_steps, 108)
                self.assertTrue(all(not p.requires_grad for p in fresh_environment.perception.parameters()))
                self.assertEqual(fresh_environment.scheduler.last_epoch, 108)
            finally:
                fresh_environment.close()


if __name__ == '__main__':
    unittest.main()
