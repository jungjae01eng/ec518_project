"""Profile parity and direct compatibility with the shared Gym environment."""

from copy import deepcopy
from contextlib import contextmanager, redirect_stderr
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import yaml

from tests.fixtures.pipeline import CaptureProvider, TinyPM
from tests.fixtures.perception import TinyCVT
from tests.fixtures.checkpoints import CheckpointFeatures, assert_equal
from av_rig_design.perception.model import MultiTaskPerception
from av_rig_design.perception.cvt import load_multitask_from_stage2
from av_rig_design.pipeline.experiment import (load_experiment_config, describe_config, load_run_settings,
                               admit_run, execute_run, _require_policy_device)
from stablebaselines3 import PPO

from tests.fixtures.paths import SOURCE

ROOT = SOURCE / 'configs'


@contextmanager
def predictable_placement(present=True):
    """Keep the actual PPO update but choose nonempty or empty fixture actions."""
    original = PPO.__init__

    def initialize(model, *args, **kwargs):
        original(model, *args, **kwargs)
        if getattr(model, 'policy', None) is not None:
            with torch.no_grad():
                model.policy.action_net.bias[0] = 2 if present else -2
                model.policy.log_std.fill_(-6)

    with patch.object(PPO, '__init__', initialize):
        yield


def fixture_settings(directory, config, output='run', stop=2, resume=None):
    """Create only disposable JSON/file identities; no dataset payloads are used."""
    root = Path(directory)
    (root / 'dataset').mkdir(exist_ok=True)
    for name in ('stage1.ckpt', 'stage2.ckpt'):
        (root / name).write_bytes(('synthetic identity: ' + name).encode())
    (root / 'panels.json').write_text(json.dumps({role: [dict(scene_id=role+str(index)) for index in range(2)]
                                               for role in ('train', 'design_validation')}))
    settings = dict(version=1, dataset_root=str(root / 'dataset'), panels=str(root / 'panels.json'),
        canonical_annotations=None, perception_checkpoint=str(root / 'stage2.ckpt'),
        policy_initializer=str(root / 'stage1.ckpt'), pm_schedule=dict(max_lr=.001, weight_decay=1e-10, total_steps=20),
        chunk_timesteps=2, stop_timesteps=stop, perception_device='cpu', policy_device='cpu',
        output=str(root / output), resume=str(resume) if resume else None,
        server=dict(host='localhost', port=2600, owned=True))
    path = root / 'run-settings.json'
    path.write_text(json.dumps(settings))
    return load_run_settings(path, config)


def fixture_components():
    return TinyPM(), CaptureProvider(), dict(features_extractor_class=CheckpointFeatures, net_arch=[8])


def continuation_settings(directory, config):
    """Declare the same full, predecessor and resumed run paths for both fixtures."""
    full = fixture_settings(directory, config, 'full', stop=4)
    half = fixture_settings(directory, config, 'half', stop=2)
    resumed = fixture_settings(directory, config, 'resumed', stop=4,
        resume=Path(half['output']) / 'checkpoint-00000002')
    return full, half, resumed


def execute_predecessor(config, full, half, components=fixture_components):
    """Run the uninterrupted comparison and create the two-step predecessor."""
    expected = execute_run(config, full, components=components())
    execute_run(config, half, components=components())
    return expected


class InitializedFeatures(CheckpointFeatures):
    """A loaded trainable extractor exposes recursive PPO reinitialization."""
    instances = []

    def __init__(self, observation_space, ckpt_path):
        super().__init__(observation_space)
        self.projection = torch.nn.Linear(2, 2)
        self.projection.load_state_dict(torch.load(ckpt_path, map_location='cpu')['feature_projection'])
        self.instances.append(self)

    def forward(self, observations):
        return self.projection(super().forward(observations))


class SharedExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def bounded_profile(self, name='b', objective='joint'):
        config = load_experiment_config(ROOT / ('shared_experiment_'+name+'.yaml'), objective)
        config['ppo'].update(n_steps=2, batch_size=2, n_epochs=1, seed=91)
        return config

    def test_profiles_keep_shared_protocol_and_all_objectives(self):
        profiles = [load_experiment_config(ROOT / ('shared_experiment_'+name+'.yaml')) for name in ('a', 'b')]
        for key in ('perception', 'budget', 'ppo', 'evaluation_threshold', 'canonical_annotations'):
            self.assertEqual(profiles[0][key], profiles[1][key])
        for name, width in (('a', 4), ('b', 7)):
            for objective in ('vehicle', 'lane', 'signal', 'joint'):
                config = load_experiment_config(ROOT / ('shared_experiment_'+name+'.yaml'), objective)
                description = describe_config(config)
                self.assertEqual(len(description['native_action_ranges']), width)
                self.assertEqual(description['objective'], objective)
                self.assertFalse(description['configuration_complete'])

    def test_vehicle_lane_profile_preserves_the_declared_search_and_three_losses(self):
        config = load_experiment_config(ROOT / 'shared_experiment_b_vehicle_lane_504.yaml')
        self.assertEqual(config['ppo'], dict(n_steps=18, batch_size=6, n_epochs=10,
                                            learning_rate=.0003, seed=2022))
        self.assertEqual(config['budget']['search_timesteps'], 504)
        self.assertEqual(config['environment']['reward_weights'], dict(vehicle=.5, lane=.5, signal=0.))
        self.assertEqual(config['perception']['loss_coefficients'], dict(vehicle=1., lane=.01, signal=.001))
        self.assertEqual(config['environment']['updates_per_case'], 1)
        self.assertEqual(config['environment']['episode_len'], 6)

    def test_remote_settings_accept_separate_blocks_and_reject_overlap(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            fixture_settings(directory, config)
            path = Path(directory) / 'run-settings.json'
            raw = json.loads(path.read_text())
            raw['server'] = dict(host='remote-fixture', port=2050, validation_port=2060, owned=True)
            path.write_text(json.dumps(raw))
            self.assertEqual(load_run_settings(path, config)['server'], raw['server'])
            for port in (2050, 2051, 2052, 2040, 2041, 2042, True):
                raw['server']['validation_port'] = port
                path.write_text(json.dumps(raw))
                with self.subTest(port=port), self.assertRaises(ValueError):
                    load_run_settings(path, config)

    def test_sensor_receive_budget_is_optional_positive_finite_and_not_boolean(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            self.assertNotIn('sensor_receive_timeout', settings)
            path = Path(directory) / 'run-settings.json'
            raw = json.loads(path.read_text())
            for budget in (True, False, None, 0, -1, float('inf'), float('nan'), '120'):
                raw['sensor_receive_timeout'] = budget
                path.write_text(json.dumps(raw))
                with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, 'Sensor receive'):
                    load_run_settings(path, config)
            raw['sensor_receive_timeout'] = 120.
            path.write_text(json.dumps(raw))
            self.assertEqual(load_run_settings(path, config)['sensor_receive_timeout'], 120.)

    def test_budget_provenance_is_separate_and_admission_still_writes_nothing(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            baseline = admit_run(config, settings, components=fixture_components())
            settings['sensor_receive_timeout'] = 120.
            enabled = admit_run(config, settings, components=fixture_components())
            expected = deepcopy(baseline['provenance'])
            self.assertNotIn('runtime_capture', expected)
            expected['runtime_capture'] = dict(sensor_receive_timeout=120.)
            self.assertEqual(enabled['provenance'], expected)
            self.assertFalse(Path(settings['output']).exists())

    def test_loader_diagnostic_callback_is_lazy_and_flushes_each_event(self):
        from av_rig_design.pipeline.experiment import _load_components
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            plan = dict(splits={role: dict(map_name='Town01') for role in ('train', 'val')})
            for enabled in (False, True):
                if enabled:
                    settings['sensor_receive_timeout'] = 120.
                with patch('av_rig_design.perception.cvt.load_multitask_from_stage2', return_value=TinyPM()), \
                        patch('av_rig_design.simulation.labels.load_dataset_plan', return_value=plan), \
                        patch('av_rig_design.simulation.provider.ExclusiveCarlaOwner'), \
                        patch('av_rig_design.simulation.provider.CarlaCaptureProvider.from_dataset') as factory:
                    _load_components(config, settings, 'cpu')
                self.assertFalse(Path(settings['output']).exists())
                options = factory.call_args.kwargs
                if not enabled:
                    self.assertNotIn('sensor_receive_timeout', options)
                    self.assertNotIn('sensor_diagnostics', options)
                else:
                    self.assertEqual(options['sensor_receive_timeout'], 120.)
                    # Native execution creates the output before any capture.
                    Path(settings['output']).mkdir()
                    path = Path(settings['output']) / 'sensor-waits.jsonl'
                    callback = options['sensor_diagnostics']
                    for status in ('received', 'timeout'):
                        callback(dict(event='sensor_wait', status=status, role='train', scene_id='case0'))
                        rows = [json.loads(line) for line in path.read_text().splitlines()]
                        self.assertEqual(rows[-1]['status'], status)
                        self.assertEqual(rows[-1]['phase'], 'learning')
                        self.assertGreater(rows[-1]['recorded_at_unix'], 0)
                    self.assertEqual(len(rows), 2)

    def test_annotation_mode_requires_an_explicit_manifest_and_preserves_fresh_default(self):
        config = load_experiment_config(ROOT / 'shared_experiment_b.yaml')
        self.assertEqual(describe_config(config)['target_protocol'], 'fresh_same_frame_v1')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.yaml'
            config['canonical_annotations'] = '/declared/verified/manifest.json'
            path.write_text(yaml.safe_dump(config))
            loaded = load_experiment_config(path)
            self.assertEqual(describe_config(loaded)['target_protocol'], 'canonical_static_lane_v1')
            self.assertEqual(describe_config(loaded)['canonical_annotations'], config['canonical_annotations'])
            # Profile preparation declares the path; the provider verifies it before RPC.
            config['canonical_annotations'] = True
            path.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError):
                load_experiment_config(path)

    def test_profile_rejects_changed_loss_bounds_budget_and_objective(self):
        base = load_experiment_config(ROOT / 'shared_experiment_a.yaml')
        bad = []
        config = deepcopy(base); config['perception']['loss_coefficients']['lane'] = 0; bad.append(config)
        config = deepcopy(base); config['references']['fixed_rig'][0][0] = 0; bad.append(config)
        config = deepcopy(base); config['budget']['search_timesteps'] = 19; bad.append(config)
        config = deepcopy(base); config['environment']['objective'] = 'unknown'; bad.append(config)
        config = deepcopy(base); config['environment']['single_cam'] = False; bad.append(config)
        for key in ('episode_len', 'updates_per_case'):
            config = deepcopy(base); config['environment'][key] = True; bad.append(config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.yaml'
            for config in bad:
                path.write_text(yaml.safe_dump(config))
                with self.assertRaises(ValueError): load_experiment_config(path)

    def test_admission_performs_no_capture_fit_or_output_writes(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            perception, provider, policy = fixture_components()
            before = deepcopy(perception.state_dict())
            with predictable_placement():
                result = admit_run(config, settings, components=(perception, provider, policy))
            self.assertEqual(result['status'], 'admitted_without_rpc')
            self.assertEqual(result['provenance']['scope'], 'injected_cpu_fixture')
            self.assertEqual(provider.calls, 0)
            self.assertTrue(provider.closed)
            self.assertEqual(perception.seen_keys, [])
            assert_equal(self, before, perception.state_dict())
            self.assertFalse(Path(settings['output']).exists())

    def test_primary_failures_survive_cleanup_failures_at_each_run_boundary(self):
        config = self.bounded_profile()
        for stage, target in (('setup', 'av_rig_design.pipeline.experiment._file_sha256'),
                              ('admission', 'av_rig_design.pipeline.experiment._resume_boundary'),
                              ('execution', 'av_rig_design.camera_design.ppo.learn_multitask_chunk')):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                settings = fixture_settings(directory, config)
                components = fixture_components()
                primary = ValueError('original ' + stage + ' failure')
                stderr = StringIO()
                run = execute_run if stage == 'execution' else admit_run
                with patch(target, side_effect=primary), \
                        patch.object(components[1], 'close', side_effect=RuntimeError('actor cleanup unverified')), \
                        redirect_stderr(stderr), self.assertRaises(ValueError) as caught:
                    run(config, settings, components=components)
                self.assertIs(caught.exception, primary)
                self.assertIn("RuntimeError('actor cleanup unverified')", stderr.getvalue())
                self.assertEqual(components[1].calls, 0)
                output = Path(settings['output'])
                self.assertEqual(output.exists(), stage == 'execution')
                if stage == 'execution':
                    self.assertTrue((output / 'INCOMPLETE').exists())
                    self.assertFalse((output / 'summary.json').exists())

    def test_provider_construction_failure_survives_owner_cleanup_failure(self):
        from av_rig_design.pipeline.experiment import _load_components

        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            primary = ValueError('provider construction failed')
            stderr = StringIO()
            plan = dict(splits={role: dict(map_name='Town01') for role in ('train', 'val')})
            with patch('av_rig_design.perception.cvt.load_multitask_from_stage2', return_value=TinyPM()), \
                    patch('av_rig_design.simulation.labels.load_dataset_plan', return_value=plan), \
                    patch('av_rig_design.simulation.provider.ExclusiveCarlaOwner') as owner, \
                    patch('av_rig_design.simulation.provider.CarlaCaptureProvider.from_dataset', side_effect=primary), \
                    redirect_stderr(stderr), self.assertRaises(ValueError) as caught:
                owner.return_value.close.side_effect = RuntimeError('owner cleanup unverified')
                _load_components(config, settings, 'cpu')
            self.assertIs(caught.exception, primary)
            owner.return_value.close.assert_called_once()
            self.assertIn("RuntimeError('owner cleanup unverified')", stderr.getvalue())
            self.assertFalse(Path(settings['output']).exists())

    def test_two_server_loader_relocates_donor_and_single_server_keeps_legacy_loading(self):
        from av_rig_design.pipeline.experiment import _load_components

        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            plan = dict(splits={role: dict(map_name=town) for role, town in
                               (('train', 'Town03_Opt'), ('val', 'Town05_Opt'))})
            for separate in (False, True):
                if separate:
                    settings['server'].update(validation_port=2610)
                with patch('av_rig_design.perception.cvt.load_multitask_from_stage2', return_value=TinyPM()) as load, \
                        patch('av_rig_design.simulation.labels.load_dataset_plan', return_value=plan), \
                        patch('av_rig_design.simulation.provider.ExclusiveCarlaOwner') as single, \
                        patch('av_rig_design.simulation.provider.FixedMapCarlaOwners') as fixed, \
                        patch('av_rig_design.simulation.provider.CarlaCaptureProvider.from_dataset'):
                    _load_components(config, settings, 'cpu')
                    extra = dict(stage1_checkpoint_path=settings['policy_initializer']) if separate else {}
                    load.assert_called_once_with(settings['perception_checkpoint'], device='cpu', **extra)
                    (fixed if separate else single).assert_called_once()
                    (single if separate else fixed).assert_not_called()

    def test_cleanup_failure_without_an_earlier_error_remains_fatal(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            components = fixture_components()
            failure = RuntimeError('actor cleanup unverified')
            with patch.object(components[1], 'close', side_effect=failure), \
                    self.assertRaises(RuntimeError) as caught:
                admit_run(config, settings, components=components)
            self.assertIs(caught.exception, failure)
            self.assertEqual(components[1].calls, 0)
            self.assertFalse(Path(settings['output']).exists())

    def test_admission_cleanup_failure_is_fatal_inside_a_callers_exception_handler(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            components = fixture_components()
            failure = RuntimeError('actor cleanup unverified')
            # A caller retrying from its own except block has no active run failure.
            try:
                raise ValueError('unrelated caller error')
            except ValueError:
                with patch.object(components[1], 'close', side_effect=failure), \
                        redirect_stderr(StringIO()), self.assertRaises(RuntimeError) as caught:
                    admit_run(config, settings, components=components)
            self.assertIs(caught.exception, failure)
            self.assertEqual(components[1].calls, 0)
            self.assertFalse(Path(settings['output']).exists())

    def test_policy_device_comparison_accepts_generic_cuda_and_checks_explicit_indices(self):
        # Device descriptors require no CUDA initialization or allocated tensors.
        for requested, actual in (('cpu', 'cpu'), ('cuda', 'cuda:0'), ('cuda', 'cuda:1'), ('cuda:1', 'cuda:1')):
            model = SimpleNamespace(policy=SimpleNamespace(device=torch.device(actual)))
            _require_policy_device(model, requested)
        for requested, actual in (('cuda', 'cpu'), ('cuda:1', 'cuda:0'), ('cpu', 'cuda:0')):
            model = SimpleNamespace(policy=SimpleNamespace(device=torch.device(actual)))
            with self.subTest(requested=requested, actual=actual), self.assertRaisesRegex(ValueError, 'Policy execution device'):
                _require_policy_device(model, requested)

    def test_execution_rejects_policy_cuda_fallback_before_fresh_or_resumed_learning(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            settings['policy_device'] = 'cuda'
            components = fixture_components()
            # Exercise vendored PPO's actual CUDA-to-CPU fallback without a GPU.
            with patch('av_rig_design.pipeline.experiment._load_components', return_value=components), \
                    patch('torch.cuda.is_available', return_value=False), \
                    patch('av_rig_design.camera_design.ppo.learn_multitask_chunk') as learn:
                with self.assertRaisesRegex(ValueError, 'cpu != cuda'):
                    execute_run(config, settings)
            learn.assert_not_called()
            self.assertEqual(components[1].calls, 0)
            self.assertTrue(components[1].closed)
            self.assertEqual(components[0].seen_keys, [])

            settings = fixture_settings(directory, config, output='resumed', stop=4,
                resume=Path(directory) / 'unused-resume')
            settings['policy_device'] = 'cuda'
            components = fixture_components()
            # Full bundle restoration is covered separately; this isolates a
            # restored CPU policy returned under the explicit CUDA contract.
            restored = SimpleNamespace(policy=SimpleNamespace(device=torch.device('cpu')))
            with patch('av_rig_design.pipeline.experiment._load_components', return_value=components), \
                    patch('av_rig_design.pipeline.experiment._resume_boundary', return_value=2), \
                    patch('av_rig_design.camera_design.ppo.load_multitask_checkpoint', return_value=restored) as restore, \
                    patch('av_rig_design.camera_design.ppo.learn_multitask_chunk') as learn:
                with self.assertRaisesRegex(ValueError, 'cpu != cuda'):
                    execute_run(config, settings)
            restore.assert_called_once()
            learn.assert_not_called()
            self.assertEqual(components[1].calls, 0)
            self.assertTrue(components[1].closed)
            self.assertEqual(components[0].seen_keys, [])

    def test_cpu_admission_remains_allowed_for_requested_cuda_execution(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            settings = fixture_settings(directory, config)
            settings['policy_device'] = 'cuda'
            components = fixture_components()
            with patch('av_rig_design.pipeline.experiment._load_components', return_value=components):
                result = admit_run(config, settings)
            self.assertEqual(result['status'], 'admitted_without_rpc')
            self.assertEqual(result['provenance']['devices']['policy_device'], 'cuda')
            self.assertEqual(components[1].calls, 0)
            self.assertTrue(components[1].closed)
            self.assertEqual(components[0].seen_keys, [])
            self.assertFalse(Path(settings['output']).exists())

    def test_settings_reject_test_panels_unbounded_schedule_unsafe_output_and_protocol_changes(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory:
            valid = fixture_settings(directory, config)
            valid.pop('panel_specification')
            path = Path(directory) / 'settings.json'
            for key, value in (('version', True), ('chunk_timesteps', True), ('chunk_timesteps', 3),
                               ('stop_timesteps', 3), ('output', str(Path(directory) / 'dataset' / 'run')),
                               ('policy_device', 'automatic'), ('server', dict(host='localhost', port=2040, owned=True)),
                               ('pm_schedule', dict(max_lr=.001, weight_decay=0., total_steps=2))):
                changed = deepcopy(valid); changed[key] = value
                path.write_text(json.dumps(changed))
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    load_run_settings(path, config)
            path.write_text(json.dumps(valid))
            changed_profile = deepcopy(config)
            changed_profile['evaluation_threshold'] = .5
            with self.assertRaisesRegex(ValueError, 'fixed BEV threshold 0.4'):
                load_run_settings(path, changed_profile)
            Path(valid['panels']).write_text(json.dumps(dict(train=[{}], design_validation=[{}], test=[{}])))
            with self.assertRaisesRegex(ValueError, 'TRAIN and design-validation'):
                load_run_settings(path, config)

    def test_all_six_conditions_use_real_bounded_ppo_and_keep_terminal_rigs(self):
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            for name in ('a', 'b'):
                for objective in ('vehicle', 'signal', 'joint'):
                    with self.subTest(experiment=name, objective=objective):
                        config = self.bounded_profile(name, objective)
                        settings = fixture_settings(directory, config, output=name+'-'+objective)
                        perception, provider, policy = fixture_components()
                        before = deepcopy(perception.state_dict())
                        result = execute_run(config, settings, components=(perception, provider, policy))
                        self.assertEqual(result['timesteps'], 2)
                        self.assertEqual(result['pm_updates_this_run'], 4)
                        self.assertEqual(result['capture_queries_this_run'], 8)
                        self.assertEqual(provider.calls, 4)
                        self.assertTrue(provider.closed)
                        for key in before:
                            self.assertFalse(torch.equal(before[key], perception.state_dict()[key]), key)
                        output = Path(settings['output'])
                        self.assertFalse((output / 'INCOMPLETE').exists())
                        records = [json.loads(line) for line in (output / 'transitions.jsonl').read_text().splitlines()]
                        self.assertEqual([row['timestep'] for row in records], [1, 2])
                        self.assertEqual(records[0]['information']['optimizer_steps_before'], 0)
                        self.assertEqual([row['episode_decision'] for row in records], [1, 1] if name == 'a' else [1, 2])
                        self.assertEqual([row['terminal'] for row in records], [name == 'a'] * 2)
                        self.assertEqual([len(row['information']['requested_rig']) for row in records], [1, 1] if name == 'a' else [1, 2])
                        for row in records:
                            self.assertEqual(row['information']['objective'], objective)
                            self.assertEqual(len(row['information']['training']), 2)
                            self.assertEqual(set(row['information']['evaluation']['scores']), {'vehicle', 'lane', 'signal'})
                            self.assertEqual(row['pm_updates'], 2)

    def test_execution_keeps_the_sb3_logger_in_the_run_and_closes_it(self):
        from stablebaselines3.common.logger import configure
        created = []
        def configure_run(*args, **kwargs):
            logger = configure(*args, **kwargs)
            logger.close = Mock(wraps=logger.close)
            created.append(logger)
            return logger

        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            config = self.bounded_profile()
            settings = fixture_settings(directory, config)
            with patch('stablebaselines3.common.utils.configure', side_effect=AssertionError('Default logger escaped')), \
                    patch('stablebaselines3.common.logger.configure', side_effect=configure_run) as configure_mock:
                result = execute_run(config, settings, components=fixture_components())
            configure_mock.assert_called_once_with(settings['output'], format_strings=['stdout'])
            self.assertEqual(result['timesteps'], 2)
            created[0].close.assert_called_once()
            self.assertTrue((Path(settings['output']) / 'summary.json').exists())

    def test_shared_logger_cleanup_keeps_the_original_execution_failure(self):
        from stablebaselines3.common.logger import configure
        primary = RuntimeError('controlled execution failure')
        created = []
        def configure_run(*args, **kwargs):
            logger = configure(*args, **kwargs)
            self.addCleanup(logger.close)
            logger.close = Mock(side_effect=RuntimeError('controlled logger cleanup failure'))
            created.append(logger)
            return logger

        with tempfile.TemporaryDirectory() as directory:
            config = self.bounded_profile()
            settings = fixture_settings(directory, config)
            errors = StringIO()
            with patch('stablebaselines3.common.logger.configure', side_effect=configure_run), \
                    patch('av_rig_design.camera_design.ppo.learn_multitask_chunk', side_effect=primary), \
                    redirect_stderr(errors), self.assertRaises(RuntimeError) as caught:
                execute_run(config, settings, components=fixture_components())
            self.assertIs(caught.exception, primary)
            self.assertIn('controlled logger cleanup failure', errors.getvalue())
            created[0].close.assert_called_once()

    def test_shared_logger_failure_is_fatal_inside_a_callers_exception_handler(self):
        from stablebaselines3.common.logger import configure
        def configure_run(*args, **kwargs):
            logger = configure(*args, **kwargs)
            self.addCleanup(logger.close)
            logger.close = Mock(side_effect=RuntimeError('controlled logger cleanup failure'))
            return logger

        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            config = self.bounded_profile()
            settings = fixture_settings(directory, config)
            try:
                raise RuntimeError('unrelated caller failure')
            except RuntimeError:
                with patch('stablebaselines3.common.logger.configure', side_effect=configure_run):
                    with self.assertRaisesRegex(RuntimeError, 'controlled logger cleanup failure'):
                        execute_run(config, settings, components=fixture_components())

    def test_fresh_shared_output_refuses_dangling_symlinks_without_creating_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            config = self.bounded_profile()
            settings = fixture_settings(directory, config)
            path = Path(directory) / 'run-settings.json'
            target = Path(directory) / 'absent'
            Path(settings['output']).symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                load_run_settings(path, config)
            self.assertFalse(target.exists())
            self.assertTrue(Path(settings['output']).is_symlink())

    def test_empty_rigs_record_zero_actual_updates_and_queries(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory, predictable_placement(present=False):
            settings = fixture_settings(directory, config)
            perception, provider, policy = fixture_components()
            before = deepcopy(perception.state_dict())
            result = execute_run(config, settings, components=(perception, provider, policy))
            self.assertEqual(result['pm_updates_this_run'], 0)
            self.assertEqual(result['capture_queries_this_run'], 0)
            self.assertEqual(provider.calls, 0)
            assert_equal(self, before, perception.state_dict())

    def test_native_stage2_handoff_then_real_multitask_pm_fit_in_cpu_fixture(self):
        config = self.bounded_profile('a')
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            settings = fixture_settings(directory, config)
            encoder = dict(backbone=dict(image_height=224, image_width=400),
                cross_view=dict(image_height=224, image_width=400),
                bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), settings['policy_initializer'])
            model = MultiTaskPerception(TinyCVT()).eval()
            torch.save(dict(hyper_parameters=dict(
                model=dict(_target_='multitask_perception.build_multitask_from_stage1',
                           checkpoint_path=settings['policy_initializer']),
                experiment=dict(native_resume_contract=dict(sources=dict(initialization_checkpoint_sha256=
                    hashlib.sha256(Path(settings['policy_initializer']).read_bytes()).hexdigest())))),
                state_dict={'backbone.'+name: value for name, value in model.state_dict().items()}),
                settings['perception_checkpoint'])
            with patch('av_rig_design.perception.cvt.load_backbone', return_value=TinyCVT()):
                loaded = load_multitask_from_stage2(settings['perception_checkpoint'])
            assert_equal(self, model.state_dict(), loaded.state_dict())
            before = deepcopy(loaded.state_dict())
            result = execute_run(config, settings, components=(loaded, CaptureProvider(),
                dict(features_extractor_class=CheckpointFeatures, net_arch=[8])))
            self.assertEqual(result['pm_updates_this_run'], 4)
            self.assertEqual(result['provenance']['pm_handoff'], loaded.stage2_provenance)
            for name in ('cvt.encoder.backbone.weight', 'cvt.to_logits.weight',
                         'lane_head.weight', 'signal_head.3.weight'):
                self.assertFalse(torch.equal(before[name], loaded.state_dict()[name]), name)

    def test_runner_resume_matches_same_chunk_schedule_inside_unfinished_episode(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            full, half, resumed = continuation_settings(directory, config)
            expected = execute_predecessor(config, full, half)
            # A fresh process can admit the predecessor without applying its RNG.
            admission = admit_run(config, resumed, components=fixture_components())
            self.assertEqual(admission['completed_timesteps'], 2)
            actual = execute_run(config, resumed, components=fixture_components())
            self.assertEqual(actual['initial_timesteps'], 2)
            self.assertEqual(actual['pm_updates_this_run'], 4)
            self.assertEqual(actual['optimizer_steps'], expected['optimizer_steps'])
            records = [json.loads(line) for line in (Path(resumed['output']) / 'transitions.jsonl').read_text().splitlines()]
            self.assertEqual([row['episode_decision'] for row in records], [3, 4])
            self.assertFalse(any(row['terminal'] for row in records))
            expected_state = torch.load(Path(full['output']) / 'checkpoint-00000004' / 'training.pt', map_location='cpu')
            actual_state = torch.load(Path(resumed['output']) / 'checkpoint-00000004' / 'training.pt', map_location='cpu')
            assert_equal(self, expected_state['perception'], actual_state['perception'])
            assert_equal(self, expected_state['environment'], actual_state['environment'])
            with (Path(full['output']) / 'checkpoint-00000004' / 'policy.zip').open('rb') as stream:
                full_policy = PPO.load(stream, device='cpu')
            with (Path(resumed['output']) / 'checkpoint-00000004' / 'policy.zip').open('rb') as stream:
                resumed_policy = PPO.load(stream, device='cpu')
            assert_equal(self, full_policy.policy.state_dict(), resumed_policy.policy.state_dict())

    def test_weighted_deployment_losses_and_resume_match_uninterrupted_run(self):
        config = self.bounded_profile()
        weights = dict(vehicle=1., lane=.01, signal=.001)
        config['perception']['loss_coefficients'] = weights
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            full, half, resumed = continuation_settings(directory, config)
            execute_predecessor(config, full, half)
            summary = execute_run(config, resumed, components=fixture_components())
            expected = torch.load(Path(full['output']) / 'checkpoint-00000004' / 'training.pt', map_location='cpu')
            actual = torch.load(Path(resumed['output']) / 'checkpoint-00000004' / 'training.pt', map_location='cpu')
            assert_equal(self, expected['perception'], actual['perception'])
            assert_equal(self, expected['environment'], actual['environment'])
            records = [json.loads(line) for line in (Path(resumed['output']) / 'transitions.jsonl').read_text().splitlines()]
            measured_capture = sum(sum(row['capture_seconds'].values()) for row in records)
            self.assertGreater(measured_capture, 0)
            self.assertAlmostEqual(summary['chunks'][0]['timing_seconds']['capture'], measured_capture)
            self.assertGreater(summary['chunks'][0]['timing_seconds']['ppo_update'], 0)
            self.assertTrue(all('capture_seconds' not in row['information'] for row in records))
            reports = [report for row in records for report in row['information']['training']]
            self.assertTrue(reports)
            for report in reports:
                weighted = sum(weights[task] * report['per_sample'][task][0] for task in weights)
                self.assertAlmostEqual(report['loss'], weighted, places=6)

    def test_loaded_policy_features_survive_construction_and_coupled_resume(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            full, half, resumed = continuation_settings(directory, config)
            projection = dict(weight=torch.tensor([[2., 3.], [4., 5.]]), bias=torch.tensor([6., 7.]))
            torch.save(dict(feature_projection=projection), full['policy_initializer'])

            def components():
                return TinyPM(), CaptureProvider(), dict(features_extractor_class=InitializedFeatures,
                    features_extractor_kwargs=dict(ckpt_path=full['policy_initializer']), net_arch=[8])

            InitializedFeatures.instances.clear()
            admission = admit_run(config, half, components=components())
            self.assertIs(admission['provenance']['policy_ortho_init'], False)
            assert_equal(self, projection, InitializedFeatures.instances[-1].projection.state_dict())
            execute_predecessor(config, full, half, components)
            execute_run(config, resumed, components=components())
            with (Path(full['output']) / 'checkpoint-00000004' / 'policy.zip').open('rb') as stream:
                expected = PPO.load(stream, device='cpu')
            with (Path(resumed['output']) / 'checkpoint-00000004' / 'policy.zip').open('rb') as stream:
                actual = PPO.load(stream, device='cpu')
            self.assertFalse(expected.policy.ortho_init)
            assert_equal(self, expected.policy.features_extractor.state_dict(), actual.policy.features_extractor.state_dict())
            self.assertFalse(torch.equal(projection['weight'], actual.policy.features_extractor.projection.weight))
            InitializedFeatures.instances.clear()

    def test_handoff_and_resume_tampering_fail_before_capture_or_output_creation(self):
        config = self.bounded_profile()
        with tempfile.TemporaryDirectory() as directory, predictable_placement():
            settings = fixture_settings(directory, config)
            perception, provider, policy = fixture_components()
            perception.stage2_provenance = dict(stage1_checkpoint_sha256='0' * 64)
            with self.assertRaisesRegex(ValueError, 'Stage 1 lineage'):
                admit_run(config, settings, components=(perception, provider, policy))
            self.assertTrue(provider.closed)
            self.assertEqual(provider.calls, 0)
            execute_run(config, settings, components=fixture_components())
            checkpoint = Path(settings['output']) / 'checkpoint-00000002'
            (checkpoint / 'training.pt').write_bytes(b'tampered')
            resumed = fixture_settings(directory, config, 'rejected', stop=4, resume=checkpoint)
            components = fixture_components()
            with self.assertRaisesRegex(ValueError, 'checksum'):
                execute_run(config, resumed, components=components)
            self.assertTrue(components[1].closed)
            self.assertEqual(components[1].calls, 0)
            self.assertFalse(Path(resumed['output']).exists())


if __name__ == '__main__': unittest.main()
