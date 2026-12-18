"""CPU regression checks for the bounded long-bank PPO runner and recovery."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from av_rig_design.pipeline.experiment import (
    _load_components, _prepare_run, _require_vehicle_baseline, execute_long_vehicle_run,
    evaluate_vehicle_baselines, load_experiment_config, load_run_settings,
    prepare_long_resume, prepare_vehicle_settings,
)
from av_rig_design.camera_design.ppo import load_multitask_checkpoint
from tests.fixtures.checkpoints import CheckpointFeatures
from tests.fixtures.paths import SOURCE
from tests.pipeline.test_vehicle_bank_experiment import VehicleFixture, BankFixture, settings
from tests.pipeline.test_experiment import predictable_placement
from tests.simulation.test_vehicle_bank_long import expanded_fixture


class SampledBankFixture(BankFixture):
    """Sixty distinct targets with an independently restorable sampler."""

    variable_train_panel = True

    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(2026120718)
        self.draw_counter = 0
        self.exposure_counts = {f'train{i}': 0 for i in range(60)}

    def case(self, rig, role, index):
        case = super().case(rig, role, index % 6)
        mask = np.zeros((1, 1, 200, 200), dtype=np.float32)
        mask[:, :, (index // 10) * 10:(index // 10) * 10 + 3,
             (index % 10) * 10:(index % 10) * 10 + 3] = 1
        case['targets']['vehicle_bev'] = mask
        case['metadata']['scene_id'] = f'{role}{index}'
        case['metadata']['layout_id'] = f'{role}{index}'
        case['metadata']['scene_signature'] = f'{role}{index}'
        return case

    def capture(self, rig, role):
        self.calls += 1
        if role == 'train':
            indices = [int(index) for index in self.rng.choice(60, 6, replace=False)]
            self.draw_counter += 1
            for index in indices:
                self.exposure_counts[f'train{index}'] += 1
        else:
            indices = range(3)
        return [self.case(rig, role, index) for index in indices]

    def capture_historical_train(self, rig):
        return [self.case(rig, 'train', index) for index in range(6)]

    def capture_extended_validation(self, rig):
        return [self.case(rig, 'design_validation', index) for index in range(3, 12)]

    def state_dict(self):
        return dict(rng=deepcopy(self.rng.bit_generator.state), draws=self.draw_counter,
                    exposures=deepcopy(self.exposure_counts))

    def load_state_dict(self, state):
        self.rng.bit_generator.state = deepcopy(state['rng'])
        self.draw_counter = state['draws']
        self.exposure_counts = deepcopy(state['exposures'])


def components():
    return VehicleFixture(), SampledBankFixture(), dict(
        features_extractor_class=CheckpointFeatures, net_arch=[8])


def reference_report(*args):
    # Periodic CARLA reference rendering is tested by the real provider; this
    # fixture isolates PPO, checkpoint and sampler state without simulator RPC.
    score = dict(scores=dict(vehicle=.2))
    panel = dict(fixed_one=score, fixed_six=score,
                 per_layout=[dict(prediction_mask_sha256=str(index)) for index in range(3)])
    return dict(historical_train=panel, historical_design_validation=panel,
                independent_design_validation=panel,
                minimum_validation_prediction_pairwise_iou=0.)


def unhealthy_reference_report(*args):
    report = deepcopy(reference_report(*args))
    report['independent_design_validation']['fixed_six']['scores']['vehicle'] = .01
    return report


def long_settings(root):
    value = settings(root)
    value['pm_schedule']['total_steps'] = 30024
    value['panel_specification']['train'] = [dict(scene_id=f'train{i}') for i in range(60)]
    return value


def exercise_long_runner_resume():
    torch.set_num_threads(2)
    config = load_experiment_config(SOURCE / 'configs/vehicle_bank_long5004.yaml')
    with tempfile.TemporaryDirectory() as directory:
        first = long_settings(directory)
        evaluate_vehicle_baselines(config, first, components=components())
        _require_vehicle_baseline(config, first)
        with predictable_placement(), patch(
                'av_rig_design.pipeline.experiment._score_long_references', reference_report):
            first_result = execute_long_vehicle_run(config, first, components=components())
        assert first_result['timesteps'] == 18
        first_rows = [json.loads(line) for line in (Path(first['output']) / 'rollouts.jsonl').read_text().splitlines()]
        assert first_rows[0]['pm_updates'] == 108
        assert first_rows[0]['ppo_optimization_epochs'] == 10
        assert first_rows[0]['ppo_optimizer_steps'] == 30
        assert first_rows[0]['ppo_approx_kl'] is not None
        assert first_rows[0]['ppo_clip_fraction'] is not None
        assert first_rows[0]['ppo_policy_entropy'] is not None
        assert first_rows[0]['sampler_draw_counter'] == 18
        assert sum(first_rows[0]['sampler_exposure_counts'].values()) == 108
        assert not (Path(first['output']) / 'INCOMPLETE').exists()

        original_path = Path(directory) / 'original-settings.json'
        original_path.write_text(json.dumps({key: value for key, value in first.items()
                                             if key != 'panel_specification'}))
        prepared_path = Path(directory) / 'prepared-resume-settings.json'
        prepared = prepare_long_resume(config, original_path,
            Path(first['output']) / 'checkpoint-00000018', prepared_path,
            Path(directory) / 'prepared-resume-output', 36)
        assert prepared['pm_schedule_total_steps'] == 30024
        assert json.loads(prepared_path.read_text())['stop_timesteps'] == 36

        resumed = dict(first, output=str(Path(directory) / 'resume36'),
                       resume=str(Path(first['output']) / 'checkpoint-00000018'),
                       stop_timesteps=36)
        settings_path = Path(directory) / 'resume36-settings.json'
        settings_path.write_text(json.dumps(resumed))
        code = '''\
import json, sys
from pathlib import Path
from unittest.mock import patch
from av_rig_design.pipeline.experiment import load_experiment_config, execute_long_vehicle_run
from tests.fixtures.paths import SOURCE
from tests.pipeline.test_experiment import predictable_placement
from tests.pipeline.test_vehicle_bank_long_experiment import components, reference_report
config = load_experiment_config(SOURCE / 'configs/vehicle_bank_long5004.yaml')
settings = json.loads(Path(sys.argv[1]).read_text())
with predictable_placement(), patch('av_rig_design.pipeline.experiment._score_long_references', reference_report):
    execute_long_vehicle_run(config, settings, components=components())
'''
        process = subprocess.run([sys.executable, '-B', '-c', code, str(settings_path)],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'),
            check=False)
        assert process.returncode == 0, process.stderr + process.stdout[-2000:]
        second_result = json.loads((Path(resumed['output']) / 'summary.json').read_text())
        assert second_result['initial_timesteps'] == 18
        assert second_result['timesteps'] == 36
        second_rows = [json.loads(line) for line in (Path(resumed['output']) / 'rollouts.jsonl').read_text().splitlines()]
        assert second_rows[0]['sampler_draw_counter'] == 36
        assert sum(second_rows[0]['sampler_exposure_counts'].values()) == 216
        assert second_rows[0]['pm_updates'] == 108
        assert second_rows[0]['ppo_optimization_epochs'] == 10
        assert second_rows[0]['ppo_optimizer_steps'] == 30

        fresh_environment, _, provenance = _prepare_run(config, resumed,
            components=components(), admission=True)
        try:
            restored = load_multitask_checkpoint(Path(resumed['output']) / 'checkpoint-00000036',
                                                  fresh_environment, device='cpu',
                                                  expected_provenance=provenance)
            assert restored.num_timesteps == 36
            assert fresh_environment.optimizer_steps == 216
            assert fresh_environment.scheduler.total_steps == 30024
            assert fresh_environment.provider.draw_counter == 36
            assert fresh_environment.analysis_bad_streak == 0
            expected_rng = np.random.default_rng()
            expected_rng.bit_generator.state = deepcopy(fresh_environment.provider.rng.bit_generator.state)
            expected_ids = [f'train{int(index)}' for index in expected_rng.choice(60, 6, replace=False)]
            actual_ids = [case['metadata']['scene_id'] for case in fresh_environment.provider.capture(
                config['references']['fixed_rig'], 'train')]
            assert actual_ids == expected_ids
        finally:
            fresh_environment.close()


class LongVehicleRunnerTest(unittest.TestCase):
    def test_long_settings_and_two_fixed_map_owners_need_no_rpc(self):
        config = load_experiment_config(SOURCE / 'configs/vehicle_bank_long5004.yaml')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bank_root = root / 'bank'
            bank_root.mkdir()
            manifest, _ = expanded_fixture(bank_root)
            donor = root / 'donor.ckpt'
            donor.write_bytes(b'synthetic loader fixture')
            settings_path = root / 'settings.json'
            prepared = prepare_vehicle_settings(config, settings_path, manifest, donor,
                root / 'run', host='127.0.0.1', port=2050,
                validation_port=2060, device='cuda', stop_timesteps=18)
            assert prepared['maximum_pm_updates'] == 30024
            settings = load_run_settings(settings_path, config)
            assert len(settings['panel_specification']['train']) == 60
            assert len(settings['panel_specification']['design_validation']) == 3
            with patch('av_rig_design.perception.cvt.load_vehicle_from_stage1',
                       return_value=VehicleFixture()):
                model, provider, _ = _load_components(config, settings, 'cpu')
            try:
                assert len(provider.owner.owners) == 2
                assert provider.draw_counter == 0
                assert model is not None
            finally:
                provider.close()

    def test_long_runner_resumes_sampler_and_optimizer_at_whole_rollout(self):
        exercise_long_runner_resume()

    def test_analysis_health_streak_survives_rolling_recovery(self):
        torch.set_num_threads(2)
        config = load_experiment_config(SOURCE / 'configs/vehicle_bank_long5004.yaml')
        with tempfile.TemporaryDirectory() as directory:
            first = long_settings(directory)
            first['stop_timesteps'] = 108
            evaluate_vehicle_baselines(config, first, components=components())
            with predictable_placement(), patch(
                    'av_rig_design.pipeline.experiment._score_long_references',
                    unhealthy_reference_report):
                result = execute_long_vehicle_run(config, first, components=components())
            assert result['timesteps'] == 108
            saved = sorted(path.name for path in Path(first['output']).glob('checkpoint-*'))
            assert saved == ['checkpoint-00000072', 'checkpoint-00000090', 'checkpoint-00000108']

            resumed = dict(first, output=str(Path(directory) / 'resume126'),
                           resume=str(Path(first['output']) / 'checkpoint-00000108'),
                           stop_timesteps=126)
            with predictable_placement(), patch(
                    'av_rig_design.pipeline.experiment._score_long_references',
                    unhealthy_reference_report):
                stopped = execute_long_vehicle_run(config, resumed, components=components())
            assert stopped['status'] == 'stopped_health_gate'
            assert stopped['timesteps'] == 126
            checkpoint = Path(resumed['output']) / 'checkpoint-00000126'
            assert (checkpoint / 'checkpoint.json').is_file()
            assert not (checkpoint / 'INCOMPLETE').exists()
            assert not (Path(resumed['output']) / 'INCOMPLETE').exists()
            from av_rig_design.camera_design.ppo import load_multitask_checkpoint
            environment, _, provenance = _prepare_run(config, resumed,
                components=components(), admission=True)
            try:
                load_multitask_checkpoint(checkpoint, environment, device='cpu',
                                          expected_provenance=provenance)
                assert environment.analysis_bad_streak == 2
            finally:
                environment.close()
