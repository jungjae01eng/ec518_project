"""Output naming stays deterministic within a run and creates no artifacts on inspection."""

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
from av_rig_design import output_paths


class OutputPathsTest(unittest.TestCase):
    def test_default_run_uses_eastern_time_and_this_checkout_without_creating_directories(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(output_paths, 'PROJECT', Path(directory)), \
                patch.object(output_paths, 'datetime') as clock:
            clock.now.side_effect = lambda zone: datetime(2026, 11, 17, 4, 5, 6, tzinfo=timezone.utc).astimezone(zone)
            path = output_paths.default_output('training/stage1', 'vehicle-bev')
            self.assertEqual(path, Path(directory) / 'outputs/archive/runs/training/stage1/20261116_230506_vehicle-bev')
            clock.now.assert_called_once_with(output_paths.RUN_TIMEZONE)
            self.assertFalse(path.parent.exists())

    def test_eastern_time_uses_est_edt_and_handles_dst_transitions(self):
        cases = [
            (datetime(2026, 1, 15, 17, 30, tzinfo=timezone.utc), '20260115_123000', 'EST'),
            (datetime(2026, 7, 15, 17, 30, tzinfo=timezone.utc), '20260715_133000', 'EDT'),
            (datetime(2026, 3, 8, 6, 59, tzinfo=timezone.utc), '20260308_015900', 'EST'),
            (datetime(2026, 3, 8, 7, 0, tzinfo=timezone.utc), '20260308_030000', 'EDT'),
            (datetime(2026, 11, 1, 5, 30, tzinfo=timezone.utc), '20261101_013000', 'EDT'),
            (datetime(2026, 11, 1, 6, 30, tzinfo=timezone.utc), '20261101_013000', 'EST'),
        ]
        for instant, timestamp, abbreviation in cases:
            with self.subTest(instant=instant), patch.object(output_paths, 'datetime') as clock:
                clock.now.side_effect = lambda zone: instant.astimezone(zone)
                self.assertEqual(output_paths.run_id('probe'), timestamp + '_probe')
                self.assertEqual(instant.astimezone(output_paths.RUN_TIMEZONE).tzname(), abbreviation)
                clock.now.assert_called_once_with(output_paths.RUN_TIMEZONE)

    def test_invalid_default_paths_cannot_escape_the_output_root(self):
        for category in ('', '/tmp/escape', '../escape', 'training/../../escape'):
            with self.subTest(category=category), self.assertRaises(ValueError):
                output_paths.output_root(category)
        for description in ('', '../escape', 'Two Words', 'run/name', 'run_name'):
            with self.subTest(description=description), self.assertRaises(ValueError):
                output_paths.run_id(description)

    def test_hydra_resolvers_cache_one_run_id_without_creating_outputs(self):
        output_paths.register_hydra_resolvers()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(output_paths, 'PROJECT', Path(directory)), \
                patch.object(output_paths, 'datetime') as clock:
            clock.now.side_effect = lambda zone: instant.astimezone(zone)
            instant = datetime(2026, 11, 17, 4, 5, 6, tzinfo=timezone.utc)
            cfg = OmegaConf.create(dict(root='${ec518_output_root:evaluation}',
                                        run='${ec518_run_id:fixed-rigs}'))
            first = cfg.run
            self.assertEqual(first, "20261116_230506_fixed-rigs")
            instant = datetime(2026, 11, 17, 4, 5, 7, tzinfo=timezone.utc)
            self.assertEqual(cfg.run, first)
            self.assertEqual(cfg.root, str(Path(directory) / 'outputs/archive/runs/evaluation'))
            self.assertEqual(list(Path(directory).iterdir()), [])


    def test_inherited_inspection_clis_resolve_from_an_unrelated_cwd_without_outputs(self):
        import os
        import subprocess
        import sys
        import yaml
        from tests.fixtures.paths import PROJECT, SOURCE

        environment = dict(os.environ, CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0')
        environment.pop('PYTHONPATH', None)
        with tempfile.TemporaryDirectory() as directory:
            for name in ('benchmark', 'overfit', 'view_data', 'generate_data', 'test', 'viz'):
                with self.subTest(command=name):
                    command = [sys.executable, '-B', str(SOURCE / f'cross_view_transformers/scripts/{name}.py'),
                        '--cfg', 'job', '--resolve', 'model=cvt', 'data=nuscenes_vehicle',
                        f'data.dataset_dir={directory}/source', f'data.labels_dir={directory}/labels']
                    result = subprocess.run(command, cwd=directory, env=environment,
                                            text=True, capture_output=True, timeout=45)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    cfg = yaml.safe_load(result.stdout)
                    category = 'evaluation' if name in ('test', 'viz') else 'diagnostics'
                    self.assertEqual(Path(cfg['experiment']['save_dir']), PROJECT / 'outputs/archive/runs' / category)
                    self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
