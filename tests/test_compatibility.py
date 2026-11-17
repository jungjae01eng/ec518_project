"""Supported saved names and public perception command interfaces."""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from tests.fixtures.paths import PROJECT, SOURCE
from tests.fixtures.process import run_python

ROOT = PROJECT


class PackageInterfacesTest(unittest.TestCase):
    def test_saved_exports_preserve_class_identity_and_canonical_vehicle_names(self):
        code = """
            import importlib, pickle, sys
            exports = {
                'models': {
                    'BEVFeatureExtractor': 'camera_design.policy_features',
                    'BEVModel': 'perception.vehicle',
                },
                'multitask_perception': {
                    'MultiTaskPerception': 'perception.model',
                    'MultiTaskLoss': 'perception.losses',
                    'build_multitask_from_stage1': 'perception.cvt',
                },
            }
            for old, names in exports.items():
                if sys.argv[1] == 'new':
                    for path in names.values():
                        importlib.import_module('av_rig_design.' + path)
                facade = importlib.import_module(old)
                if old == 'multitask_perception':
                    for retired in ('multitask_loss', 'supervised_update', 'capture_perception_training_state',
                                    'restore_perception_training_state', 'load_multitask_from_stage2', 'load_backbone', 'main'):
                        assert not hasattr(facade, retired), retired
                qualified = importlib.import_module('av_rig_design.' + old)
                assert set(facade.__all__) == set(names), old
                assert set(qualified.__all__) == set(names), old
                for name, path in names.items():
                    implementation = importlib.import_module('av_rig_design.' + path)
                    value = getattr(implementation, name)
                    assert getattr(facade, name) is value
                    assert getattr(qualified, name) is value
                    if old == 'models':
                        assert value.__init__.__globals__ is implementation.__dict__
                    assert facade is not implementation
                    assert pickle.loads(pickle.dumps(value)) is value
                    saved = ('c' + old + chr(10) + name + chr(10) + '.').encode()
                    assert pickle.loads(saved) is value
                    if name != 'build_multitask_from_stage1':
                        assert value.__module__ == old, name
            canonical_classes = {
                'pipeline.vehicle_baseline': ['CARLAEnv', 'make_env', 'set_global_seeds'],
                'pipeline.environment': ['MultiTaskCameraEnv'],
                'camera_design.ppo': ['SaveOnBestTrainingRewardCallback'],
                'pipeline.experiment': ['_LedgerCameraEnv'],
                'simulation.provider': ['ExclusiveCarlaOwner', 'CarlaCaptureProvider'],
                'simulation.annotations': ['CanonicalLaneTargets'],
            }
            for path, names in canonical_classes.items():
                module = importlib.import_module('av_rig_design.' + path)
                for name in names:
                    value = getattr(module, name)
                    assert value.__module__ == module.__name__, (path, name)
                    assert pickle.loads(pickle.dumps(value)) is value
        """
        with tempfile.TemporaryDirectory() as directory:
            for order, pythonpath in (('old', SOURCE), ('new', ROOT)):
                with self.subTest(order=order):
                    result = run_python(['-c', textwrap.dedent(code), order],
                                             pythonpath=pythonpath, cwd=directory)
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_checkpoint_helpers_keep_the_original_exports(self):
        code = '''
            import av_rig_design
            from cross_view_transformer.model import model_module, native_checkpoint
            names = ('read_legacy_optimizer_attestation', 'validate_native_checkpoint')
            for name in names:
                assert getattr(model_module, name) is getattr(native_checkpoint, name)
            assert model_module.ModelModule.__module__ == 'cross_view_transformer.model.model_module'
        '''
        result = run_python(['-c', textwrap.dedent(code)])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_retired_root_cli_reports_the_canonical_diagnostic_command(self):
        root = PROJECT
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0', OMP_NUM_THREADS='2')
        retired = subprocess.run([sys.executable, '-B', str(root / 'av_rig_design/multitask_perception.py'), '--help'],
                                 cwd=root, env=environment, text=True, capture_output=True, timeout=30)
        self.assertNotEqual(retired.returncode, 0)
        self.assertIn('python -m av_rig_design.perception.diagnostics', retired.stderr)
        current = subprocess.run([sys.executable, '-B', '-m', 'av_rig_design.perception.diagnostics', '--help'],
                                 cwd=root, env=environment, text=True, capture_output=True, timeout=30)
        self.assertEqual(current.returncode, 0, current.stderr)
        self.assertIn('--checkpoint', current.stdout)
        missing_labels = subprocess.run([sys.executable, '-B', '-m', 'av_rig_design.perception.diagnostics',
            '--review', 'unused-review.json', '--output', 'unused-output'],
            cwd=root, env=environment, text=True, capture_output=True, timeout=30)
        self.assertEqual(missing_labels.returncode, 2)
        self.assertIn('the following arguments are required: --labels', missing_labels.stderr)


if __name__ == '__main__':
    unittest.main()
