"""Offline import and CLI contracts for canonical simulator modules."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


from tests.fixtures.paths import PROJECT as ROOT, SOURCE


class SimulationInterfacesTest(unittest.TestCase):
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

    def test_original_fire_command_names_use_canonical_functions(self):
        code = '''
            from unittest.mock import patch
            from av_rig_design import main
            from av_rig_design.simulation import carla, calibration, visualization
            with patch.object(main, 'Fire') as dispatch:
                main.main()
            commands = dispatch.call_args.args[0]
            assert commands == {
                'scrape': carla.scrape,
                'scrape_calib': calibration.scrape_calib,
                'check_parsing': calibration.check_parsing,
                'scrape_ncars': calibration.scrape_ncars,
                'plot_ncardist': calibration.plot_ncardist,
                'visualize': visualization.visualize,
                'copy_map_data': visualization.copy_map_data,
                'find_lyft_run': visualization.find_lyft_run,
            }
            import sys
            assert 'open3d' not in sys.modules
        '''
        result = self.run_python(code)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_original_script_and_package_command_help_do_not_connect_to_carla(self):
        code = '''
            import carla, runpy, sys
            from unittest.mock import patch
            entry = sys.argv[1]
            sys.argv = [entry, 'scrape', '--help']
            with patch.object(carla, 'Client', side_effect=AssertionError('No RPC allowed')):
                if entry.endswith('.py'):
                    runpy.run_path(entry, run_name='__main__')
                else:
                    runpy.run_module(entry, run_name='__main__')
        '''
        for entry in (str(SOURCE / 'main.py'), 'av_rig_design.main'):
            with self.subTest(entry=entry):
                result = self.run_python(code, entry)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('scrape', result.stdout + result.stderr)

    def test_canonical_rollout_diagnostic_preserves_fake_client_trace_and_output(self):
        code = '''
            from contextlib import redirect_stdout
            import io
            import numpy as np
            from unittest.mock import patch
            from av_rig_design.simulation import carla
            trace = []
            class FakeClient:
                def __init__(self):
                    trace.append(('create', {}))
                def rollout(self, **kwargs):
                    trace.append(('rollout', kwargs))
                    return [[np.zeros((3, 2, 2), np.uint8)]]
            rig = [[1., 1., 0., 0.], [1., 1., 0., 0.]]
            expected = [('create', {}), ('rollout', {}),
                        ('rollout', {'cameras': rig}), ('rollout', {'cameras': rig})]
            stream = io.StringIO()
            with patch.object(carla, 'CarlaClient', FakeClient), redirect_stdout(stream):
                assert carla.main() is None
            assert trace == expected, trace
            assert stream.getvalue() == ('1' + chr(10) + '3' + chr(10)
                                         + '(2, 2)' + chr(10)) * 2
        '''
        result = self.run_python(code)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
