"""Vehicle baseline geometry and CLI asset-resolution regressions."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import yaml

from tests.fixtures.paths import SOURCE

from av_rig_design import output_paths
from av_rig_design.perception import vehicle as vehicle_model
from av_rig_design.pipeline import vehicle_baseline
from av_rig_design.pipeline.vehicle_baseline import CARLAEnv


class VehicleBevRotationTest(unittest.TestCase):
    # Corners are the exact 4x8 box recorded in retry01's live failure trace.
    def setUp(self):
        self.corners = np.array([
            [-5.041037424909, -7.008143994564, -6.588871037547, -4.621764467892,
             -5.035743018243, -7.002849587899, -6.583576630882, -4.616470061226],
            [-0.743778743445, -2.029755209405, -2.671100095446, -1.385123629486,
             -0.740259073231, -2.026235539191, -2.667580425232, -1.381603959272],
            [-0.080605865308, -0.071547945907, -0.071525198961, -0.080583118363,
             1.568876016145, 1.577933935546, 1.577956682492, 1.56889876309],
            [1., 1., 1., 1., 1., 1., 1., 1.],
        ])
        self.env = object.__new__(CARLAEnv)

    def test_captured_box_produces_finite_nonempty_bev(self):
        bev, boxes = self.env._boxes_to_bev(self.corners[None])

        self.assertTrue(np.isfinite(bev).all())
        self.assertGreater(np.count_nonzero(bev), 0)
        self.assertEqual(len(boxes), 1)

    def test_material_shear_keeps_geometry_error_diagnostic(self):
        sheared = self.corners.copy()
        sheared[0, 1] += 1e-4

        with self.assertRaisesRegex(ValueError, 'box_index=0') as raised:
            self.env._boxes_to_bev(sheared[None])

        error = raised.exception
        self.assertIsInstance(error.__cause__, ValueError)
        for detail in ('corners=', 'edge_lengths=', 'edge_dot_products=',
                       'orthogonality_max_error=', 'determinant='):
            self.assertIn(detail, str(error))

    def test_cli_resolves_checkout_assets_before_any_capture(self):
        source = SOURCE
        config = yaml.safe_load((source / 'configs/vehicle_baseline_224x400.yaml').read_text())
        checkpoint = dict(hyper_parameters=dict(model=dict(encoder=dict(backbone={}, cross_view={}))))
        failure = RuntimeError('stop before constructing a model or simulator')
        with tempfile.TemporaryDirectory() as directory:
            config['log_dir'] = str(Path(directory) / 'run')
            config_path = Path(directory) / 'baseline.yaml'
            config_path.write_text(yaml.safe_dump(config))
            previous_directory = Path.cwd()
            try:
                os.chdir(directory)
                with mock.patch.object(vehicle_baseline.sys, 'argv', ['vehicle_baseline.py', str(config_path)]), \
                        mock.patch.object(vehicle_baseline.torch, 'load', return_value=checkpoint) as load, \
                        mock.patch.object(vehicle_baseline, 'BEVModel', side_effect=failure) as model, \
                        mock.patch.object(vehicle_baseline, 'make_env') as make_environment, \
                        redirect_stdout(StringIO()):
                    with self.assertRaises(RuntimeError) as raised:
                        vehicle_baseline.main()
                self.assertIs(raised.exception, failure)
                expected_checkpoint = str((source.parent / config['ckpt_path']).resolve())
                load.assert_called_once_with(expected_checkpoint, map_location='cpu')
                model.assert_called_once_with(expected_checkpoint, vehicle_baseline.torch.device('cpu'),
                                              image_size=(400, 224))
                make_environment.assert_not_called()
            finally:
                os.chdir(previous_directory)

        self.assertEqual(vehicle_baseline.SOURCE_ROOT, source)


class DisconnectedEnvironment(vehicle_baseline.gym.Env):
    """Allow real vector/monitor construction, but prohibit any rollout."""

    def __init__(self):
        self.observation_space = vehicle_baseline.spaces.Box(0., 1., shape=(1,), dtype=np.float32)
        self.action_space = vehicle_baseline.spaces.Box(-1., 1., shape=(1,), dtype=np.float32)
        self._closed = False
        self.last_cleanup = None

    def reset(self):
        raise AssertionError('Output checks must not start a rollout')

    def step(self, action):
        raise AssertionError('Output checks must not train or capture')

    def close(self):
        self._closed = True
        self.last_cleanup = dict(completed=True)
        return self.last_cleanup


class VehicleBaselineOutputTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def config(self, **overrides):
        config = yaml.safe_load((SOURCE / 'configs/vehicle_baseline_224x400.yaml').read_text())
        config.update(UPDATE=False, VIZ=True)
        config.update(overrides)
        return config

    def invoke(self, config, learn_error=None):
        """Run only CLI plumbing with a real monitor/logger and no model or simulator."""
        config_path = self.root / 'baseline.yaml'
        config_path.write_text(yaml.safe_dump(config))
        checkpoint = dict(hyper_parameters=dict(model=dict(encoder=dict(backbone={}, cross_view={}))))
        perception = SimpleNamespace(eval=mock.Mock())
        environment = DisconnectedEnvironment()
        model = mock.Mock()
        loggers = []
        original_configure = vehicle_baseline.configure

        def configure(folder, **kwargs):
            logger = original_configure(folder, **kwargs)
            logger.close = mock.Mock(wraps=logger.close)
            loggers.append(logger)
            return logger

        def learn(*args, **kwargs):
            model.set_logger.assert_called_once_with(loggers[0])
            self.assertTrue(Path(loggers[0].get_dir()).is_dir())
            if learn_error is not None:
                raise learn_error

        def save(path):
            # A tiny placeholder checks containment; no policy weights are produced.
            with Path(path).open('xb') as stream:
                stream.write(b'output-path fixture')

        model.learn.side_effect = learn
        model.save.side_effect = save
        with mock.patch.object(vehicle_baseline.sys, 'argv', ['vehicle_baseline.py', str(config_path)]), \
                mock.patch.object(vehicle_baseline.torch.cuda, 'is_available', return_value=False), \
                mock.patch.object(vehicle_baseline.torch, 'load', return_value=checkpoint), \
                mock.patch.object(vehicle_baseline, 'BEVModel', return_value=perception), \
                mock.patch.object(vehicle_baseline, 'make_env', return_value=lambda: environment), \
                mock.patch.object(vehicle_baseline, 'PPO', return_value=model) as policy, \
                mock.patch.object(vehicle_baseline, 'configure', side_effect=configure), \
                redirect_stdout(StringIO()):
            if learn_error is None:
                with self.assertRaises(SystemExit) as caught:
                    vehicle_baseline.main()
                self.assertEqual(caught.exception.code, 0)
            else:
                with self.assertRaises(type(learn_error)) as caught:
                    vehicle_baseline.main()
                self.assertIs(caught.exception, learn_error)
        return SimpleNamespace(model=model, perception=perception, environment=environment,
                               vector=policy.call_args.args[1], loggers=loggers)

    def test_automatic_defaults_select_camera_mode_once_and_keep_all_outputs_in_run(self):
        for name in ('expt.yaml', 'vehicle_baseline_224x400.yaml'):
            self.assertIsNone(yaml.safe_load((SOURCE / 'configs' / name).read_text())['log_dir'])
        previous = Path.cwd()
        work = self.root / 'unrelated'
        work.mkdir()
        try:
            os.chdir(work)
            for single_cam, experiment in ((True, 'experiment_a'), (False, 'experiment_b')):
                with self.subTest(single_cam=single_cam), \
                        mock.patch.object(output_paths, 'PROJECT', self.root / 'checkout'), \
                        mock.patch.object(vehicle_baseline, 'default_output', wraps=output_paths.default_output) as choose, \
                        mock.patch.dict(os.environ, {'SB3_LOGDIR': str(self.root / 'unexpected-sb3')}):
                    result = self.invoke(self.config(log_dir=None, SINGLE_CAM=single_cam))
                    choose.assert_called_once_with('camera_design/' + experiment, 'vehicle-baseline')
                    policy = Path(result.model.save.call_args.args[0])
                    run = policy.parent
                    self.assertEqual(run.parent, self.root / 'checkout/outputs/archive/runs/camera_design' / experiment)
                    self.assertRegex(run.name, r'^\d{8}_\d{6}_vehicle-baseline$')
                    self.assertEqual(policy.name, 'policy.zip')
                    self.assertTrue(policy.is_file())
                    self.assertTrue((run / 'monitor.csv').is_file())
                    snapshot = yaml.safe_load((run / 'config.yaml').read_text())
                    self.assertEqual(snapshot['log_dir'], str(run.resolve()))
                    self.assertEqual(snapshot['ckpt_path'], str((SOURCE.parent / self.config()['ckpt_path']).resolve()))
                    self.assertEqual(snapshot['SINGLE_CAM'], single_cam)
                    self.assertEqual(snapshot['NUM_STEPS'], self.config()['NUM_STEPS'])
                    self.assertFalse(Path(str(run) + '.zip').exists())
                    self.assertEqual(result.perception.visualization_dir, run / 'figures')
                    self.assertEqual(Path(result.loggers[0].get_dir()), run)
                    result.loggers[0].close.assert_called_once()
                    self.assertTrue(result.environment._closed)
                    self.assertFalse((self.root / 'unexpected-sb3').exists())
                    self.assertEqual(list(work.iterdir()), [])
        finally:
            os.chdir(previous)

    def test_explicit_relative_destination_is_honored_without_changing_cwd(self):
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with mock.patch.object(vehicle_baseline, 'default_output') as choose:
                result = self.invoke(self.config(log_dir='chosen/run'))
            choose.assert_not_called()
            result.model.save.assert_called_once_with('chosen/run/policy.zip')
            self.assertTrue((self.root / 'chosen/run/monitor.csv').is_file())
            self.assertTrue((self.root / 'chosen/run/policy.zip').is_file())
            snapshot = yaml.safe_load((self.root / 'chosen/run/config.yaml').read_text())
            self.assertEqual(snapshot['log_dir'], str(self.root / 'chosen/run'))
            self.assertEqual(snapshot['ckpt_path'], str((SOURCE.parent / self.config()['ckpt_path']).resolve()))
            self.assertEqual(Path.cwd(), self.root)
        finally:
            os.chdir(previous)

    def test_learning_failure_preserves_error_and_closes_monitor_and_logger(self):
        run = self.root / 'failed'
        failure = RuntimeError('controlled learner failure')
        result = self.invoke(self.config(log_dir=str(run)), learn_error=failure)
        result.model.save.assert_not_called()
        self.assertTrue(result.environment._closed)
        result.loggers[0].close.assert_called_once()
        self.assertFalse((run / 'policy.zip').exists())
        self.assertTrue(result.vector.results_writer.file_handler.closed)

    def test_existing_run_or_sibling_policy_is_rejected_before_model_construction(self):
        empty = self.root / 'empty'
        empty.mkdir()
        occupied = self.root / 'occupied'
        occupied.mkdir()
        marker = occupied / 'keep.txt'
        marker.write_text('original')
        alias = self.root / 'alias'
        alias.symlink_to(empty, target_is_directory=True)
        sibling = self.root / 'prior'
        Path(str(sibling) + '.zip').write_bytes(b'original policy')
        for run in (empty, occupied, alias, sibling):
            with self.subTest(run=run.name):
                config_path = self.root / 'rejected.yaml'
                config_path.write_text(yaml.safe_dump(self.config(log_dir=str(run))))
                with mock.patch.object(vehicle_baseline.sys, 'argv', ['vehicle_baseline.py', str(config_path)]), \
                        mock.patch.object(vehicle_baseline.torch.cuda, 'is_available', return_value=False), \
                        mock.patch.object(vehicle_baseline.torch, 'load') as load, \
                        mock.patch.object(vehicle_baseline, 'BEVModel') as model, \
                        mock.patch.object(vehicle_baseline, 'make_env') as environment, \
                        redirect_stdout(StringIO()), self.assertRaises(FileExistsError):
                    vehicle_baseline.main()
                load.assert_not_called()
                model.assert_not_called()
                environment.assert_not_called()
        self.assertEqual(marker.read_text(), 'original')
        self.assertEqual(Path(str(sibling) + '.zip').read_bytes(), b'original policy')
        self.assertFalse(sibling.exists())
        self.assertEqual(list(empty.iterdir()), [])


class VehicleVisualizationOutputTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = object.__new__(vehicle_model.BEVModel)
        torch.nn.Module.__init__(self.model)
        self.batch = dict(image=torch.ones(1, 1, 3, 4, 4))
        self.truth = torch.zeros(1, 1, 8, 8)
        self.prediction = torch.zeros(1, 1, 8, 8)

    def test_episode_step_reuse_produces_distinct_run_local_figures_without_model_state(self):
        figures = self.root / 'run/figures'
        self.model.visualization_dir = figures
        previous = Path.cwd()
        before = (dict(self.model.named_parameters()), dict(self.model.named_buffers()))
        with redirect_stdout(StringIO()):
            self.model.viz(self.batch, self.truth, self.prediction, 1)
            self.model.viz(self.batch, self.truth, self.prediction, 1)
        self.assertEqual(sorted(p.name for p in figures.iterdir()),
                         ['eval000000_step000001_000.jpg', 'eval000001_step000001_000.jpg'])
        self.assertTrue(all(p.stat().st_size > 0 for p in figures.iterdir()))
        self.assertEqual(before, (dict(self.model.named_parameters()), dict(self.model.named_buffers())))
        self.assertEqual(Path.cwd(), previous)
        self.assertEqual(vehicle_model.plt.get_fignums(), [])

    def test_direct_visualization_uses_one_diagnostic_default_and_preserves_cwd(self):
        previous = Path.cwd()
        with mock.patch.object(output_paths, 'PROJECT', self.root), \
                mock.patch.object(vehicle_model, 'default_output', wraps=output_paths.default_output) as choose, \
                redirect_stdout(StringIO()):
            self.model.viz(self.batch, self.truth, self.prediction, 1)
            self.model.viz(self.batch, self.truth, self.prediction, 2)
        choose.assert_called_once_with('diagnostics', 'vehicle-predictions')
        figures = self.model.visualization_dir
        self.assertEqual(figures.parent.parent, self.root / 'outputs/archive/runs/diagnostics')
        self.assertRegex(figures.parent.name, r'^\d{8}_\d{6}_vehicle-predictions$')
        self.assertEqual(len(list(figures.glob('*.jpg'))), 2)
        self.assertEqual(Path.cwd(), previous)

    def test_default_visualization_refuses_an_existing_run_without_figures(self):
        run = self.root / 'occupied-run'
        run.mkdir()
        with mock.patch.object(vehicle_model, 'default_output', return_value=run):
            with self.assertRaises(FileExistsError):
                self.model.viz(self.batch, self.truth, self.prediction, 1)
        self.assertEqual(list(run.iterdir()), [])

    def test_existing_figure_is_not_overwritten_and_render_resources_close(self):
        figures = self.root / 'figures'
        figures.mkdir()
        image = figures / 'eval000000_step000001_000.jpg'
        image.write_bytes(b'preserved image')
        self.model.visualization_dir = figures
        with redirect_stdout(StringIO()), self.assertRaises(FileExistsError):
            self.model.viz(self.batch, self.truth, self.prediction, 1)
        self.assertEqual(image.read_bytes(), b'preserved image')
        self.assertEqual(vehicle_model.plt.get_fignums(), [])


if __name__ == '__main__':
    unittest.main()
