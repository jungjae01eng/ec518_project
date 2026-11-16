"""Explicit native Lightning continuation, with disposable CPU-only fixtures."""

import importlib.util
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import pytorch_lightning as pl
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, TensorDataset


PROJECT = Path(__file__).resolve().parents[1]
CVT_ROOT = PROJECT / 'av_rig_design' / 'cross_view_transformers'
sys.path.insert(0, str(CVT_ROOT))
SPEC = importlib.util.spec_from_file_location('ec518_native_train', CVT_ROOT / 'scripts' / 'train.py')
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)


class TinyTrainingModule(pl.LightningModule):
    """Exercise actual Lightning/AdamW/OneCycle restoration without CVT or CARLA."""

    def __init__(self, cfg):
        super().__init__()
        self.save_hyperparameters(cfg)
        self.linear = torch.nn.Linear(1, 1)
        self.dropout = torch.nn.Dropout(.25)
        self.register_buffer('updates_seen', torch.zeros((), dtype=torch.int64))

    def training_step(self, batch, batch_idx):
        self.updates_seen.add_(1)
        image, truth = batch
        return (self.linear(self.dropout(image)) - truth).square().mean()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), **dict(self.hparams.optimizer))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **dict(self.hparams.scheduler))
        return [optimizer], [dict(scheduler=scheduler, interval='step')]


class NativeTrainingResumeTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ec518-native-resume-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for split in ('train', 'val', 'test'):
            directory = self.root / split
            directory.mkdir()
            (directory / 'manifest.json').write_text('{"fixture": "' + split + '"}\n')

    def configuration(self, stop=2):
        return OmegaConf.create(dict(
            experiment=dict(uuid='declared-run', save_dir=str(self.root), resume_checkpoint=None, seed=2022),
            model=dict(_target_='torch.nn.Linear', in_features=1, out_features=1),
            loss=dict(_target_='torch.nn.MSELoss'),
            metrics=dict(iou=dict(thresholds=[.4, .5])),
            optimizer=dict(lr=.01, weight_decay=.001),
            scheduler=dict(max_lr=.01, total_steps=6, pct_start=.5, cycle_momentum=False),
            data=dict(dataset='carla_manifest', dataset_dir=str(self.root / 'train'),
                      labels_dir=str(self.root / 'train'), val_dir=str(self.root / 'val'),
                      test_dir=str(self.root / 'test'), expected_train_samples=1),
            loader=dict(batch_size=1, num_workers=0),
            trainer=dict(max_steps=stop, gpus=0, precision=32)))

    def checkpoint(self, cfg=None):
        cfg = cfg or self.configuration()
        NATIVE.prepare_training_resume(cfg)
        # Selection/preflight fixtures carry the same full-state fields as Lightning.
        payload = dict(state_dict={'weight': torch.ones(1)}, loops={'fit_loop': {}}, global_step=1,
            optimizer_states=[dict(state={0: dict(step=torch.tensor(1.), exp_avg=torch.zeros(1), exp_avg_sq=torch.zeros(1))},
                                   param_groups=[dict(params=[0], lr=.01)])],
            lr_schedulers=[dict(total_steps=6, last_epoch=1, _step_count=2, _last_lr=[.01])],
            hyper_parameters=OmegaConf.to_container(cfg, resolve=True))
        path = self.root / 'outside-default-layout.ckpt'
        torch.save(payload, path)
        return path, payload

    def test_null_always_starts_fresh_and_explicit_file_ignores_uuid_and_glob(self):
        path, _ = self.checkpoint()
        fresh = self.configuration()
        self.assertIsNone(NATIVE.prepare_training_resume(fresh))
        fresh.experiment.uuid = 'different-output-uuid'
        fresh.experiment.resume_checkpoint = str(path)
        self.assertEqual(NATIVE.prepare_training_resume(fresh), path)

    def test_missing_weights_only_and_legacy_checkpoints_fail_before_configuration_mutation(self):
        cases = [('absent.ckpt', None), ('weights.ckpt', {'state_dict': {'weight': torch.ones(1)}})]
        _, legacy = self.checkpoint()
        del legacy['hyper_parameters']['experiment']['native_resume_contract']
        cases.append(('legacy.ckpt', legacy))
        for name, payload in cases:
            with self.subTest(name=name):
                path = self.root / name
                if payload is not None:
                    torch.save(payload, path)
                cfg = self.configuration()
                cfg.experiment.resume_checkpoint = str(path)
                before = OmegaConf.to_container(cfg, resolve=True)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    NATIVE.prepare_training_resume(cfg)
                self.assertEqual(OmegaConf.to_container(cfg, resolve=True), before)

    def test_training_contract_rejects_changed_architecture_loss_optimizer_schedule_data_and_loader(self):
        path, _ = self.checkpoint()
        for key, value in [('model.in_features', 2), ('loss._target_', 'torch.nn.L1Loss'),
                           ('optimizer.lr', .02), ('scheduler.total_steps', 7),
                           ('data.expected_train_samples', 2), ('loader.batch_size', 2),
                           ('trainer.precision', 64)]:
            with self.subTest(key=key):
                cfg = self.configuration()
                cfg.experiment.resume_checkpoint = str(path)
                OmegaConf.update(cfg, key, value)
                with self.assertRaisesRegex(ValueError, 'differs'):
                    NATIVE.prepare_training_resume(cfg)

    def test_changed_manifest_and_changed_or_missing_stage1_asset_are_rejected(self):
        cfg = self.configuration()
        initialization = self.root / 'retained-stage1.ckpt'
        initialization.write_bytes(b'original-stage1-asset')
        cfg.model.checkpoint_path = str(initialization)
        path, _ = self.checkpoint(cfg)
        cfg.experiment.resume_checkpoint = str(path)
        (self.root / 'train' / 'manifest.json').write_text('{"changed": true}\n')
        with self.assertRaisesRegex(ValueError, 'source identity differs'):
            NATIVE.prepare_training_resume(cfg)
        (self.root / 'train' / 'manifest.json').write_text('{"fixture": "train"}\n')
        initialization.write_bytes(b'replaced-stage1-asset')
        with self.assertRaisesRegex(ValueError, 'source identity differs'):
            NATIVE.prepare_training_resume(cfg)
        initialization.unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'initialization checkpoint'):
            NATIVE.prepare_training_resume(cfg)

    def test_stop_and_scheduler_state_cannot_exceed_or_change_the_declared_horizon(self):
        cfg = self.configuration(stop=7)
        with self.assertRaisesRegex(ValueError, 'OneCycle'):
            NATIVE.prepare_training_resume(cfg)
        path, payload = self.checkpoint()
        cfg = self.configuration(stop=1)
        cfg.experiment.resume_checkpoint = str(path)
        with self.assertRaisesRegex(ValueError, 'precede'):
            NATIVE.prepare_training_resume(cfg)
        payload['lr_schedulers'][0]['total_steps'] = 7
        torch.save(payload, path)
        cfg.trainer.max_steps = 2
        with self.assertRaisesRegex(ValueError, 'scheduler state'):
            NATIVE.prepare_training_resume(cfg)

    def test_existing_contract_shape_remains_compatible_but_seed_and_metrics_cannot_change(self):
        path, payload = self.checkpoint()
        contract = payload['hyper_parameters']['experiment']['native_resume_contract']
        self.assertEqual(contract['version'], 1)
        self.assertEqual(set(contract['configuration']),
                         {'model', 'loss', 'optimizer', 'scheduler', 'data', 'loader', 'trainer'})
        self.assertNotIn('seed', contract['configuration'])
        self.assertNotIn('metrics', contract['configuration'])
        cfg = self.configuration()
        cfg.experiment.resume_checkpoint = str(path)
        self.assertEqual(NATIVE.prepare_training_resume(cfg), path)
        for key, value in [('experiment.seed', 2023), ('metrics.iou.thresholds', [.3, .5])]:
            changed = self.configuration()
            changed.experiment.resume_checkpoint = str(path)
            OmegaConf.update(changed, key, value)
            before = OmegaConf.to_container(changed, resolve=True)
            with self.assertRaisesRegex(ValueError, 'seed or metric configuration'):
                NATIVE.prepare_training_resume(changed)
            self.assertEqual(OmegaConf.to_container(changed, resolve=True), before)

    def test_inconsistent_scheduler_lr_and_adam_counters_are_rejected_before_loading(self):
        path, payload = self.checkpoint()
        corruptions = []
        bad = deepcopy(payload)
        bad['optimizer_states'][0]['state'] = {}
        corruptions.append(bad)
        for key, value in [('last_epoch', 0), ('_step_count', 1), ('_last_lr', [.02])]:
            bad = deepcopy(payload)
            bad['lr_schedulers'][0][key] = value
            corruptions.append(bad)
        for value in (-1., .5, 2., float('nan')):
            bad = deepcopy(payload)
            bad['optimizer_states'][0]['state'][0]['step'] = torch.tensor(value)
            corruptions.append(bad)
        for bad in corruptions:
            torch.save(bad, path)
            cfg = self.configuration()
            cfg.experiment.resume_checkpoint = str(path)
            before = OmegaConf.to_container(cfg, resolve=True)
            with self.assertRaises(ValueError):
                NATIVE.prepare_training_resume(cfg)
            self.assertEqual(OmegaConf.to_container(cfg, resolve=True), before)
        # A parameter used conditionally can have fewer Adam steps than global_step.
        payload['optimizer_states'][0]['state'][0]['step'] = torch.tensor(0.)
        torch.save(payload, path)
        cfg = self.configuration()
        cfg.experiment.resume_checkpoint = str(path)
        self.assertEqual(NATIVE.prepare_training_resume(cfg), path)

        payload['global_step'] = 0
        payload['optimizer_states'][0]['state'] = {}
        payload['lr_schedulers'][0].update(last_epoch=0, _step_count=1)
        torch.save(payload, path)
        self.assertEqual(NATIVE.prepare_training_resume(cfg), path)

    def test_native_entrypoint_adds_explicit_callbacks_without_changing_defaults(self):
        cfg = self.configuration()
        cfg.experiment.update(logger='tensorboard', project='fixture', checkpoint_path=str(self.root / 'checkpoints'),
                              checkpoint_interval=1, log_image_interval=1)
        for extra in ([], [dict(_target_='pytorch_lightning.callbacks.EarlyStopping', monitor='val/loss')]):
            cfg.experiment.callbacks = extra
            module, data = object(), object()
            with mock.patch.object(NATIVE, 'setup_config'), mock.patch.object(NATIVE, 'prepare_training_resume', return_value=None), \
                    mock.patch.object(NATIVE, 'setup_experiment', return_value=(module, data, None)), \
                    mock.patch.object(NATIVE.pl.loggers, 'TensorBoardLogger'), mock.patch.object(NATIVE.pl, 'Trainer') as trainer:
                NATIVE.main.__wrapped__(cfg)
            callbacks = trainer.call_args.kwargs['callbacks']
            self.assertEqual(len(callbacks), 2 + len(extra))
            if extra:
                self.assertIsInstance(callbacks[-1], pl.callbacks.EarlyStopping)
            trainer.return_value.fit.assert_called_once_with(module, datamodule=data, ckpt_path=None)

    def assert_nested_equal(self, left, right):
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        elif callable(left):
            # Torch 1.11 stores a bound annealing method in OneCycle's state;
            # compare its function, since independent scheduler owners differ.
            self.assertEqual(getattr(left, '__func__', left), getattr(right, '__func__', right))
        else:
            self.assertEqual(left, right)

    def trainer(self, stop):
        return pl.Trainer(max_steps=stop, max_epochs=2, gpus=0, logger=False,
            enable_checkpointing=False, enable_model_summary=False, enable_progress_bar=False,
            num_sanity_val_steps=0, default_root_dir=str(self.root))

    def loader(self):
        # Identical rows isolate training-state restoration from sampler-order claims.
        return DataLoader(TensorDataset(torch.ones(8, 1), torch.zeros(8, 1)), batch_size=1,
                          shuffle=False, generator=torch.Generator().manual_seed(123))

    def test_real_lightning_resume_matches_next_fixed_batch_update_under_the_same_torch_rng(self):
        torch.manual_seed(42)
        complete_cfg = self.configuration(stop=2)
        NATIVE.prepare_training_resume(complete_cfg)
        complete = TinyTrainingModule(complete_cfg)
        uninterrupted = self.trainer(2)
        uninterrupted.fit(complete, train_dataloaders=self.loader())

        torch.manual_seed(42)
        split_cfg = self.configuration(stop=1)
        NATIVE.prepare_training_resume(split_cfg)
        split = TinyTrainingModule(split_cfg)
        first = self.trainer(1)
        first.fit(split, train_dataloaders=self.loader())
        path = self.root / 'actual-lightning.ckpt'
        first.save_checkpoint(path)
        rng_at_boundary = torch.get_rng_state().clone()

        resumed_cfg = self.configuration(stop=2)
        resumed_cfg.experiment.resume_checkpoint = str(path)
        self.assertEqual(NATIVE.prepare_training_resume(resumed_cfg), path)
        resumed = TinyTrainingModule(resumed_cfg)
        continuation = self.trainer(2)
        # Lightning does not promise recovery of the full multiworker/random stream.
        # This controlled next-update comparison supplies the identical Torch RNG.
        torch.set_rng_state(rng_at_boundary)
        continuation.fit(resumed, train_dataloaders=self.loader(), ckpt_path=str(path))
        self.assertEqual(continuation.global_step, uninterrupted.global_step)
        self.assert_nested_equal(complete.state_dict(), resumed.state_dict())
        self.assert_nested_equal(uninterrupted.optimizers[0].state_dict(), continuation.optimizers[0].state_dict())
        self.assert_nested_equal(uninterrupted.lr_scheduler_configs[0].scheduler.state_dict(),
                                 continuation.lr_scheduler_configs[0].scheduler.state_dict())


if __name__ == '__main__':
    unittest.main()
