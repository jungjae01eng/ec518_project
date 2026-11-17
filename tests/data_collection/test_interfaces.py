"""Fresh-process compatibility checks for the functional package boundaries."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


from tests.fixtures.paths import PROJECT as ROOT, SOURCE
from tests.fixtures.process import run_python


class PackageInterfacesTest(unittest.TestCase):
    def test_canonical_collection_modules_own_functions_and_provenance(self):
        code = """
            import hashlib, sys
            from unittest.mock import patch
            from av_rig_design.data_collection import collector, capture
            assert collector.capture_dataset_sample is capture.capture_dataset_sample
            assert collector.content_hash.__globals__ is collector.__dict__
            assert collector.content_hash.__module__ == collector.__name__
            assert capture.capture_dataset_sample.__module__ == capture.__name__
            inventory = capture.source_inventory()
            expected = {'data_collection/collector.py', 'data_collection/capture.py',
                        'simulation/labels.py', 'simulation/carla.py', 'simulation/scene.py'}
            assert set(inventory) == expected
            for relative, digest in inventory.items():
                assert digest == hashlib.sha256((capture.SOURCE / relative).read_bytes()).hexdigest()
            with patch.object(collector, 'json') as serializer:
                serializer.dumps.return_value = 'shared'
                assert collector.content_hash({}) == hashlib.sha256(b'shared').hexdigest()
            assert 'carla' not in sys.modules
        """
        result = run_python(['-c', textwrap.dedent(code)])
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_canonical_collection_clis_validate_from_an_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / 'unused-output')
            config = str(SOURCE / 'configs/multitask_dataset.yaml')
            entry = ['-m', 'av_rig_design.data_collection.collector']
            result = run_python([*entry, config, '--output', output, '--validate-config'],
                                     cwd=directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['status'], 'valid_offline_dataset_plan')
            failed = run_python([*entry, config + '.missing', '--output', output], cwd=directory)
            self.assertEqual(failed.returncode, 1, failed.stderr)
            help_result = run_python(['-m', 'av_rig_design.data_collection.capture', '--help'],
                                          cwd=directory)
            self.assertEqual(help_result.returncode, 0, help_result.stderr)
            self.assertFalse(Path(output).exists())

    def test_canonical_collection_cli_preserves_status_and_failure_exit_codes(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / 'dataset')
            command = ['-m', 'av_rig_design.data_collection.workflow']
            initialized = run_python([*command, '--output', output, '--new', '--initialize-only'])
            self.assertEqual(initialized.returncode, 0, initialized.stderr)
            statuses = []
            for cwd in (ROOT, directory):
                status = run_python([*command, '--output', output, '--status'], cwd=cwd)
                self.assertEqual(status.returncode, 0, status.stderr)
                statuses.append(json.loads(status.stdout))
                incomplete = run_python([*command, '--output', output, '--verify'], cwd=cwd)
                self.assertEqual(incomplete.returncode, 1, incomplete.stderr)
            self.assertEqual(statuses[0], statuses[1])

    def test_shell_launcher_initializes_and_reports_from_an_unrelated_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / 'dataset')
            environment = dict(os.environ, EC518_PYTHON=sys.executable,
                               EC518_CARLA_ROOT=str(Path(directory) / 'no-carla-assets'),
                               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2')
            launcher = ['bash', str(SOURCE / 'collect_dataset.sh'), '--output', output]
            initialized = subprocess.run([*launcher, '--new', '--initialize-only'], cwd=directory,
                                         env=environment, capture_output=True, text=True, timeout=45)
            self.assertEqual(initialized.returncode, 0, initialized.stderr)
            status = subprocess.run([*launcher, '--status'], cwd=directory, env=environment,
                                    capture_output=True, text=True, timeout=45)
            self.assertEqual(status.returncode, 0, status.stderr)
            canonical = run_python(['-m', 'av_rig_design.data_collection.workflow',
                                         '--output', output, '--status'])
            self.assertEqual(canonical.returncode, 0, canonical.stderr)
            self.assertEqual(json.loads(status.stdout), json.loads(canonical.stdout))


if __name__ == '__main__':
    unittest.main()
