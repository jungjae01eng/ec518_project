"""Native storage admission uses Hydra but never constructs a model or trains."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

from omegaconf import OmegaConf

from tests.fixtures.paths import PROJECT, SOURCE
from av_rig_design.output_paths import register_hydra_resolvers
from av_rig_design.perception.output import NativeTrainingOutput


class NativeOutputTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ec518-native-output-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def configuration(self):
        return OmegaConf.create(dict(
            experiment=dict(save_dir='relative-training', uuid='chosen-run',
                checkpoint_path='${experiment.save_dir}/${experiment.uuid}/checkpoints'),
            hydra=dict(runtime=dict(cwd=str(self.root)),
                run=dict(dir='${experiment.save_dir}/${experiment.uuid}'))))

    def test_relative_destinations_are_normalized_before_chdir_and_invalid_paths_create_nothing(self):
        cfg = self.configuration()
        run = self.root / 'relative-training/chosen-run'
        NativeTrainingOutput().on_run_start(cfg)
        self.assertEqual(cfg.experiment.save_dir, str(run.parent))
        self.assertEqual(cfg.experiment.checkpoint_path, str(run / 'checkpoints'))
        self.assertEqual(cfg.hydra.run.dir, str(run))
        self.assertEqual(list(run.iterdir()), [])

        for field, value in (('hydra.run.dir', str(self.root / 'other-tree')),
                             ('experiment.checkpoint_path', str(self.root / 'outside')),
                             ('experiment.uuid', '../escape')):
            with self.subTest(field=field):
                invalid = self.configuration()
                invalid.experiment.save_dir = str(self.root / 'uncreated')
                OmegaConf.update(invalid, field, value)
                with self.assertRaisesRegex(SystemExit, 'Native output refused'):
                    NativeTrainingOutput().on_run_start(invalid)
                self.assertFalse((self.root / 'uncreated').exists())
                self.assertFalse((self.root / 'other-tree').exists())
                self.assertFalse((self.root / 'outside').exists())

    def test_auxiliary_guard_preserves_the_checkpoint_input_directory(self):
        cfg = self.configuration()
        cfg.experiment.checkpoint_path = 'existing-input-checkpoints'
        NativeTrainingOutput(validate_checkpoints=False).on_run_start(cfg)
        self.assertEqual(cfg.experiment.checkpoint_path, 'existing-input-checkpoints')
        self.assertEqual(list((self.root / 'relative-training/chosen-run').iterdir()), [])
        self.assertFalse((self.root / 'existing-input-checkpoints').exists())

    def test_stage_defaults_and_explicit_overrides_compose_without_creating_outputs(self):
        from hydra import compose, initialize_config_dir

        register_hydra_resolvers()
        environment = dict(os.environ)
        environment.pop('EC518_TRAIN_OUT', None)
        environment.pop('EC518_STAGE2_OUT', None)
        environment.update(EC518_DATA_ROOT=str(self.root / 'data'),
                           EC518_STAGE1_CHECKPOINT=str(self.root / 'initializer.ckpt'))
        with mock.patch.dict(os.environ, environment, clear=True), initialize_config_dir(
                config_dir=str(SOURCE / 'cross_view_transformers/config')):
            for stage, description in (('stage1', 'vehicle-bev'), ('stage2', 'multitask')):
                cfg = compose(config_name='config', overrides=['+experiment=cvt_ec518_' + stage],
                              return_hydra_config=True)
                self.assertEqual(Path(cfg.experiment.save_dir), PROJECT / 'outputs/archive/runs/training' / stage)
                self.assertRegex(cfg.experiment.uuid, r'^\d{8}_\d{6}_' + description + '$')
                run = Path(cfg.experiment.save_dir) / cfg.experiment.uuid
                self.assertEqual(Path(cfg.hydra.run.dir), run)
                self.assertEqual(Path(cfg.experiment.checkpoint_path), run / 'checkpoints')
                self.assertFalse(run.exists())
                custom = compose(config_name='config', overrides=['+experiment=cvt_ec518_' + stage,
                    'experiment.save_dir=' + str(self.root / stage), 'experiment.uuid=explicit',
                    'experiment.checkpoint_path=${experiment.save_dir}/${experiment.uuid}/saved'],
                    return_hydra_config=True)
                self.assertEqual(custom.experiment.uuid, 'explicit')
                self.assertEqual(Path(custom.experiment.checkpoint_path), self.root / stage / 'explicit/saved')
                self.assertFalse((self.root / stage).exists())

    def run_stub(self, *arguments):
        """Use the real trainer CLI/Hydra, with all model/logger/trainer boundaries mocked."""
        driver = self.root / 'native_stub.py'
        driver.write_text(textwrap.dedent('''
            import json, runpy
            from pathlib import Path
            from unittest.mock import patch
            from tests.fixtures.paths import SOURCE
            path = SOURCE / 'cross_view_transformers/scripts/train.py'
            import av_rig_design
            import pytorch_lightning as pl
            from cross_view_transformer import common
            def admitted(cfg):
                Path('admitted.json').write_text(json.dumps(dict(
                    save_dir=cfg.experiment.save_dir, uuid=cfg.experiment.uuid,
                    checkpoint_path=cfg.experiment.checkpoint_path)))
                return object(), object(), None
            with patch.object(common, 'setup_experiment', side_effect=admitted), \\
                 patch.object(pl.loggers, 'TensorBoardLogger'), \\
                 patch.object(pl, 'Trainer') as trainer:
                trainer.return_value.fit.side_effect = lambda *a, **k: Path('fit-called').write_text('mock only')
                runpy.run_path(str(path), run_name='__main__')
        '''))
        environment = dict(os.environ, PYTHONPATH=str(PROJECT), PYTHONDONTWRITEBYTECODE='1',
                           CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0', OMP_NUM_THREADS='2',
                           EC518_DATA_ROOT=str(self.root / 'data'))
        for split in ('train', 'val', 'test'):
            directory = self.root / 'data' / split
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'manifest.json').write_text('{}')
        return subprocess.run([sys.executable, '-B', str(driver), '+experiment=cvt_ec518_stage1',
            'experiment.save_dir=relative-training', 'experiment.uuid=chosen-run',
            'trainer.gpus=0', 'trainer.max_steps=1', 'scheduler.total_steps=1', *arguments],
            cwd=self.root, env=environment, text=True, capture_output=True, timeout=45)

    def test_actual_hydra_inspection_and_collision_preserve_existing_run(self):
        run = self.root / 'relative-training/chosen-run'
        inspection = self.run_stub('--cfg', 'job', '--resolve')
        self.assertEqual(inspection.returncode, 0, inspection.stderr)
        self.assertFalse(run.parent.exists())
        first = self.run_stub()
        self.assertEqual(first.returncode, 0, first.stderr)
        admitted = json.loads((run / 'admitted.json').read_text())
        self.assertEqual(admitted['save_dir'], str(run.parent))
        self.assertEqual(admitted['checkpoint_path'], str(run / 'checkpoints'))
        self.assertTrue((run / 'fit-called').is_file())
        self.assertTrue((run / '.hydra/config.yaml').is_file())
        self.assertEqual(len(list(run.glob('*.log'))), 1)
        def inventory():
            return {str(path.relative_to(run)): (path.stat().st_mtime_ns,
                hashlib.sha256(path.read_bytes()).hexdigest()) for path in run.rglob('*') if path.is_file()}
        original = inventory()
        repeated = self.run_stub()
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn('Native output refused', repeated.stderr)
        self.assertEqual(inventory(), original)

    def test_actual_hydra_refuses_metadata_and_log_escapes_before_writing(self):
        outside = self.root / 'outside'
        outside.mkdir()
        protected = outside / 'config.yaml'
        protected.write_text('preserved configuration')
        for override in ('hydra.output_subdir=' + str(outside),
                         'hydra.output_subdir=../../outside',
                         'hydra.job_logging.handlers.file.filename=' + str(outside / 'unsafe.log')):
            with self.subTest(override=override):
                result = self.run_stub(override)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn('Native output refused', result.stderr)
                self.assertFalse((self.root / 'relative-training').exists())
                self.assertEqual(protected.read_text(), 'preserved configuration')
                self.assertEqual({p.name for p in outside.iterdir()}, {'config.yaml'})

    def test_actual_hydra_keeps_relative_file_logging_inside_the_run(self):
        result = self.run_stub('hydra.job_logging.handlers.file.filename=logs/custom.log')
        self.assertEqual(result.returncode, 0, result.stderr)
        run = self.root / 'relative-training/chosen-run'
        self.assertTrue((run / 'logs/custom.log').is_file())
        self.assertFalse((self.root / 'logs').exists())

    def test_actual_hydra_refuses_multirun_before_any_output(self):
        result = self.run_stub('--multirun')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not support --multirun', result.stderr)
        self.assertFalse((self.root / 'relative-training').exists())
        self.assertFalse((self.root / 'multirun').exists())

    def test_offline_wandb_uses_the_same_run_leaf(self):
        path = SOURCE / 'cross_view_transformers/scripts/train.py'
        spec = importlib.util.spec_from_file_location('native_output_logger_test', path)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        run = self.root / 'offline-run'
        cfg = OmegaConf.create(dict(experiment=dict(save_dir=str(self.root), uuid=run.name,
            logger='wandb', project='fixture', checkpoint_path=str(run / 'checkpoints'),
            checkpoint_interval=1, log_image_interval=1, seed=2022), trainer=dict(gpus=0)))
        with mock.patch.object(native, 'prepare_training_resume', return_value=None), \
                mock.patch.object(native, 'setup_experiment', return_value=(object(), object(), None)), \
                mock.patch.object(native.pl.loggers, 'WandbLogger') as logger, \
                mock.patch.object(native.pl, 'Trainer'):
            native.main.__wrapped__(cfg)
        logger.assert_called_once_with(project='fixture', save_dir=str(run), id='offline-run')


if __name__ == '__main__':
    unittest.main()
