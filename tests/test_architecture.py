"""Canonical implementation ownership and cold-import dependency contracts."""

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from tests.fixtures.paths import PROJECT as ROOT, SOURCE
from tests.fixtures.process import run_python


class ArchitectureLayoutTest(unittest.TestCase):
    def run_python(self, code, *arguments):
        environment = dict(os.environ, PYTHONPATH=str(ROOT),
                           CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0',
                           OMP_NUM_THREADS='2', PAGER='cat')
        # Preserve the original calibration client's optional historical lookup.
        environment.setdefault('CARLAPATH', str(SOURCE))
        # Supported imports and commands must work without any retired src module.
        guard = textwrap.dedent("""
            import importlib.abc
            import sys
            class RejectRetiredNamespace(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if (fullname == 'src' or fullname.startswith('src.')
                            or fullname == 'av_rig_design.src'
                            or fullname.startswith('av_rig_design.src.')):
                        raise AssertionError('Retired namespace import: ' + fullname)
            sys.meta_path.insert(0, RejectRetiredNamespace())
        """)
        with tempfile.TemporaryDirectory() as directory:
            return subprocess.run(
                [sys.executable, '-B', '-c', guard + textwrap.dedent(code), *arguments],
                cwd=directory, env=environment, text=True, capture_output=True, timeout=45)

    def test_readme_architecture_blocks_match_the_shared_source(self):
        # Check documentation without depending on the caller's working directory.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'docs/update_architecture.py'), '--check'],
                cwd=directory, text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(os.listdir(directory), [])

    def test_retired_simulation_namespace_is_unavailable(self):
        self.assertFalse((SOURCE / 'src').exists())
        for name in ('_compat', 'collect_dataset', 'collect_labels', 'env'):
            with self.subTest(module=name):
                self.assertFalse((SOURCE / (name + '.py')).exists())
        self.assertTrue((SOURCE / 'models.py').is_file())
        self.assertTrue((SOURCE / 'multitask_perception.py').is_file())
        code = '''
            import importlib.util, sys
            import av_rig_design
            from av_rig_design.simulation import labels
            assert importlib.util.find_spec('av_rig_design.src') is None
            assert not any(name == 'src' or name.startswith('src.') or
                           name == 'av_rig_design.src' or name.startswith('av_rig_design.src.')
                           for name in sys.modules)
            assert labels.build_vehicle_bev.__module__ == 'av_rig_design.simulation.labels'
        '''
        environment = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='',
                           EC518_RUN_CUDA_TESTS='0', OMP_NUM_THREADS='2')
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, '-B', '-c', textwrap.dedent(code)], cwd=directory,
                env=environment, capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_canonical_modules_own_functions_globals_and_serialized_classes(self):
        code = '''
            import importlib, pickle, sys, types
            from pathlib import Path
            from unittest.mock import patch
            # The optional mesh helper can be inspected without its engine or assets.
            sys.modules['open3d'] = types.ModuleType('open3d')
            root = Path(sys.argv[1])
            functions = [
                ('simulation.labels', 'build_vehicle_bev'),
                ('simulation.carla', 'receive_frame'),
                ('simulation.scene', 'circle_points'),
                ('simulation.vehicle_annotation', 'get_matrix'),
                ('simulation.calibration', 'get_scenes'),
                ('simulation.visualization', 'parse_calibration'),
                ('simulation.mesh', 'xz_to_xyz'),
                ('data_collection.collector', 'main'),
                ('data_collection.capture', 'capture_dataset_sample'),
            ]
            for canonical, function_name in functions:
                module = importlib.import_module('av_rig_design.' + canonical)
                function = getattr(module, function_name)
                assert function.__globals__ is module.__dict__, canonical
                assert function.__module__ == module.__name__, canonical
                implementation = Path(module.__file__).resolve()
                assert implementation == root / (canonical.replace('.', '/') + '.py'), canonical
                assert implementation.parent.name == canonical.split('.')[0], canonical
                assert implementation.name == canonical.split('.')[-1] + '.py', canonical
                assert Path(function.__code__.co_filename).resolve() == implementation, canonical
                assert pickle.loads(pickle.dumps(function)) is function, canonical
                with patch.object(module, '_identity_probe', object(), create=True):
                    assert function.__globals__['_identity_probe'] is module._identity_probe
                assert '_identity_probe' not in function.__globals__
            for canonical, name in (
                ('simulation.carla', 'CarlaClient'),
                ('simulation.scene', 'ClientSideBoundingBoxes'),
            ):
                module = importlib.import_module('av_rig_design.' + canonical)
                value = getattr(module, name)
                assert value.__module__ == module.__name__, name
                assert pickle.loads(pickle.dumps(value)) is value, name
        '''
        result = self.run_python(code, str(SOURCE))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_internal_imports_use_canonical_modules(self):
        old_modules = {'collect_dataset', 'collect_labels', 'env', '_compat', 'src'}
        old_qualified = {'av_rig_design.' + name for name in old_modules}
        violations = []
        # Compatibility adapters and their tests intentionally retain historical names.
        for package in ('perception', 'camera_design', 'simulation', 'data_collection',
                        'pipeline', 'evaluation'):
            for path in (SOURCE / package).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.level == 0:
                        names = [node.module or '']
                        if node.module == 'av_rig_design':
                            names.extend('av_rig_design.' + alias.name for alias in node.names)
                    else:
                        continue
                    for name in names:
                        if any(name == old or name.startswith(old + '.')
                               for old in old_modules | old_qualified):
                            violations.append(f'{path.relative_to(ROOT)}:{node.lineno}: {name}')
        self.assertEqual(violations, [])

    def test_package_and_scoring_imports_do_not_initialize_policy_or_simulator(self):
        code = '''
            import sys
            import av_rig_design
            assert not any(name in sys.modules for name in ('torch', 'numpy', 'gym', 'carla'))
            import torch, numpy as np, random
            torch.manual_seed(91)
            np.random.seed(91)
            random.seed(91)
            before = torch.get_rng_state().clone(), np.random.get_state(), random.getstate()
            import av_rig_design.camera_design.space
            import av_rig_design.camera_design.rewards
            import av_rig_design.simulation.contracts
            import av_rig_design.evaluation.metrics
            assert torch.equal(before[0], torch.get_rng_state())
            after_numpy = np.random.get_state()
            assert before[1][0] == after_numpy[0]
            assert np.array_equal(before[1][1], after_numpy[1])
            assert before[1][2:] == after_numpy[2:]
            assert before[2] == random.getstate()
            forbidden = ('gym', 'carla', 'stablebaselines3', 'cross_view_transformer',
                         'av_rig_design.camera_design.policy_features',
                         'av_rig_design.pipeline.environment')
            assert not any(name in sys.modules for name in forbidden)
        '''
        result = run_python(['-c', textwrap.dedent(code)])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_pure_labels_and_package_imports_do_not_load_optional_engines(self):
        code = '''
            import sys
            import av_rig_design.simulation
            import av_rig_design.main
            from av_rig_design.simulation import labels
            assert callable(labels.build_vehicle_bev)
            assert not any(name in sys.modules for name in (
                'carla', 'open3d', 'torch',
                'av_rig_design.simulation.carla',
                'av_rig_design.simulation.mesh',
                'av_rig_design.simulation.calibration',
            ))
        '''
        result = self.run_python(code)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
