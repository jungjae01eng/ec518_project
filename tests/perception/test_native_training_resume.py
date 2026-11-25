"""Explicit native Lightning continuation, with disposable CPU-only fixtures."""

import hashlib
import importlib.util
import json
from math import isnan
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import os
import subprocess
import textwrap

import pytorch_lightning as pl
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, TensorDataset
from pytorch_lightning.trainer.states import TrainerFn


from tests.fixtures.paths import PROJECT, SOURCE
import av_rig_design  # Make the pinned CVT namespace available.

CVT_ROOT = SOURCE / 'cross_view_transformers'
SPEC = importlib.util.spec_from_file_location('ec518_native_train', CVT_ROOT / 'scripts' / 'train.py')
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)
from cross_view_transformer.model.model_module import ModelModule
from cross_view_transformer.model.native_checkpoint import validate_native_checkpoint, read_legacy_optimizer_attestation


class TinyTrainingModule(ModelModule):
    """Keep native optimizer/checkpoint hooks while fitting a disposable CPU layer."""

    def __init__(self, cfg):
        backbone = torch.nn.Sequential(torch.nn.Dropout(.25), torch.nn.Linear(1, 1))
        super().__init__(backbone, None, None, dict(cfg.optimizer), dict(cfg.scheduler), cfg)
        self.register_buffer('updates_seen', torch.zeros((), dtype=torch.int64))

    def training_step(self, batch, batch_idx):
        self.updates_seen.add_(1)
        image, truth = batch
        return (self.backbone(image) - truth).square().mean()


class PairBackbone(torch.nn.Module):
    """Equal-shaped named weights make positional Adam misbinding observable."""
    def __init__(self, reverse=False, unused=False, frozen=False, buffer=False):
        super().__init__()
        for name in (('right', 'left') if reverse else ('left', 'right')):
            value = torch.tensor([[.2 if name == 'left' else .4]])
            if buffer and name == 'right':
                self.register_buffer(name, value)
            else:
                self.register_parameter(name, torch.nn.Parameter(value, requires_grad=not (frozen and name == 'right')))
        if unused:
            self.unused = torch.nn.Parameter(torch.tensor([[.6]]))
        self.dropout = torch.nn.Dropout(.25)

    def forward(self, image, include_right=True):
        image = self.dropout(image)
        return self.left * image + (3 * self.right * image if include_right else 0.)


class PairTrainingModule(ModelModule):
    reverse = unused = frozen = buffer = conditional = empty = False

    def __init__(self, cfg):
        backbone = PairBackbone(self.reverse, self.unused, self.frozen, self.buffer)
        super().__init__(backbone, None, None, dict(cfg.optimizer), dict(cfg.scheduler), cfg)
        self.register_buffer('updates_seen', torch.zeros((), dtype=torch.int64))

    def training_step(self, batch, batch_idx):
        self.updates_seen.add_(1)
        if self.empty:
            # The loss has a gradient, but every optimizer parameter is unused.
            return torch.zeros((), requires_grad=True)
        image, truth = batch
        include_right = not self.conditional or int(self.updates_seen) == 1
        return (self.backbone(image, include_right) - truth).square().mean()


class ReorderedRegistrationModule(PairTrainingModule):
    reverse = True


class ReorderedOptimizerModule(PairTrainingModule):
    def _optimizer_named_parameters(self):
        return list(reversed(super()._optimizer_named_parameters()))


class FrozenParameterModule(PairTrainingModule):
    frozen = True


class ParameterBecameBufferModule(PairTrainingModule):
    buffer = True


class SparseTrainingModule(PairTrainingModule):
    unused = conditional = True

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, optimizer_idx):
        # An inactive conditional parameter has no gradient, rather than a retained zero.
        optimizer.zero_grad(set_to_none=True)


class EmptyOptimizerStateModule(PairTrainingModule):
    empty = True


class SplitGroupsTrainingModule(PairTrainingModule):
    """A custom optimizer constructor is outside the native full-state contract."""
    def configure_optimizers(self):
        selected = self._optimizer_named_parameters()
        optimizer = torch.optim.AdamW([dict(params=[value]) for _, value in selected], **self.optimizer_args)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, **self.scheduler_args)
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

    def configuration(self, stop=2, horizon=6):
        return OmegaConf.create(dict(
            experiment=dict(uuid='declared-run', save_dir=str(self.root), resume_checkpoint=None, seed=2022),
            model=dict(_target_='torch.nn.Linear', in_features=1, out_features=1),
            loss=dict(_target_='torch.nn.MSELoss'),
            metrics=dict(iou=dict(thresholds=[.4, .5])),
            optimizer=dict(lr=.01, weight_decay=.001),
            scheduler=dict(max_lr=.01, total_steps=horizon, pct_start=.5, cycle_momentum=False),
            data=dict(dataset='carla_manifest', dataset_dir=str(self.root / 'train'),
                      labels_dir=str(self.root / 'train'), val_dir=str(self.root / 'val'),
                      test_dir=str(self.root / 'test'), expected_train_samples=1),
            loader=dict(batch_size=1, num_workers=0),
            trainer=dict(max_steps=stop, gpus=0, precision=32)))

    def checkpoint(self, cfg=None, module_type=TinyTrainingModule, updates=1, name='outside-default-layout.ckpt'):
        cfg = cfg or self.configuration()
        NATIVE.prepare_training_resume(cfg)
        # Genuine native checkpoints keep selection fixtures aligned with save hooks.
        module = module_type(cfg)
        trainer = self.trainer(updates)
        trainer.fit(module, train_dataloaders=self.loader())
        path = self.root / name
        trainer.save_checkpoint(path)
        return path, torch.load(path, map_location='cpu')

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

    def test_verified_dataset_rename_keeps_old_checkpoint_chain_and_new_runtime_paths(self):
        from cross_view_transformer import common

        old = self.root / 'datasets/ec518_multitask_20261115'
        new = old.with_name('20261115_multitask_pretrain_25k')
        old.mkdir(parents=True)
        hashes = {}
        for split in ('train', 'val', 'test'):
            (self.root / split).rename(old / split)
            hashes[split] = hashlib.sha256((old / split / 'manifest.json').read_bytes()).hexdigest()
        cfg = self.configuration(stop=3)
        cfg.data.expected_task = 'ec518_multitask'
        roles = {'dataset_dir': 'train', 'labels_dir': 'train', 'val_dir': 'val', 'test_dir': 'test'}
        original = {key: str(old / split) for key, split in roles.items()}
        current = {key: str(new / split) for key, split in roles.items()}
        cfg.data.update(original)
        with mock.patch.object(common, 'PROJECT', self.root), mock.patch.object(common, '_MULTITASK_MANIFESTS', hashes):
            path, saved = self.checkpoint(cfg)
            original_bytes = hashlib.sha256(path.read_bytes()).hexdigest()
            contract = saved['hyper_parameters']['experiment']['native_resume_contract']
            old.rename(new)
            resumed = deepcopy(cfg)
            resumed.experiment.resume_checkpoint = str(path)

            # Both the archived launcher and a canonical config open the new directory.
            for bindings in (original, current):
                with self.subTest(bindings=bindings):
                    resumed.data.update(bindings)
                    self.assertEqual(NATIVE.prepare_training_resume(resumed), path)
                    self.assertEqual({key: resumed.data[key] for key in roles}, current)
                    self.assertEqual(OmegaConf.to_container(resumed.experiment.native_resume_contract), contract)
            with mock.patch('cross_view_transformer.data.data_module.DataModule') as make_data:
                common.setup_data_module(OmegaConf.create(saved['hyper_parameters']))
                self.assertEqual({key: make_data.call_args.args[1][key] for key in roles}, current)
                self.assertEqual(saved['hyper_parameters']['data']['dataset_dir'], original['dataset_dir'])

            trainer = self.trainer(2)
            trainer.fit(TinyTrainingModule(resumed), train_dataloaders=self.loader(), ckpt_path=path)
            next_path = self.root / 'after-rename.ckpt'
            trainer.save_checkpoint(next_path)
            next_run = deepcopy(resumed)
            next_run.experiment.resume_checkpoint = str(next_path)
            self.assertEqual(NATIVE.prepare_training_resume(next_run), next_path)
            self.assertEqual(OmegaConf.to_container(next_run.experiment.native_resume_contract), contract)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), original_bytes)

            fresh = deepcopy(resumed)
            fresh.experiment.resume_checkpoint = None
            NATIVE.prepare_training_resume(fresh)
            self.assertEqual(fresh.experiment.native_resume_contract.configuration.data.val_dir, current['val_dir'])

            # A matching basename, some matching paths, or the wrong bytes cannot authorize a move.
            for key, value in (('val_dir', current['test_dir']), ('labels_dir', str(self.root / 'other'))):
                bad = deepcopy(cfg)
                bad.data.update(original)
                bad.data[key] = value
                bad.experiment.resume_checkpoint = str(path)
                before = OmegaConf.to_container(bad, resolve=True)
                with self.subTest(key=key), self.assertRaises(ValueError):
                    NATIVE.prepare_training_resume(bad)
                self.assertEqual(OmegaConf.to_container(bad, resolve=True), before)
            other = self.root / 'other' / new.name
            other.mkdir(parents=True)
            for split in hashes:
                (other / split).mkdir()
                (other / split / 'manifest.json').write_bytes((new / split / 'manifest.json').read_bytes())
            bad = deepcopy(resumed)
            bad.data.update({key: str(other / split) for key, split in roles.items()})
            with self.assertRaisesRegex(ValueError, 'differs'):
                NATIVE.prepare_training_resume(bad)
            old.mkdir()
            with self.assertRaisesRegex(ValueError, 'differs'):
                NATIVE.prepare_training_resume(resumed)
            old.rmdir()
            val = new / 'val/manifest.json'
            val.rename(self.root / 'original-val.json')
            val.symlink_to(self.root / 'original-val.json')
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                NATIVE.prepare_training_resume(resumed)
            val.unlink()
            val.write_text('changed manifest')
            with self.assertRaisesRegex(ValueError, 'manifest differs'):
                NATIVE.prepare_training_resume(resumed)

    def test_exact_stage2_target_aliases_preserve_native_resume_identity_in_both_directions(self):
        legacy = ('multitask_perception.build_multitask_from_stage1', 'multitask_perception.MultiTaskLoss')
        canonical = ('av_rig_design.perception.cvt.build_multitask_from_stage1',
                     'av_rig_design.perception.losses.MultiTaskLoss')
        initialization = self.root / 'stage1-identity-only.ckpt'
        initialization.write_bytes(b'unchanged fixture source')
        for saved_targets, requested_targets in ((legacy, canonical), (canonical, legacy)):
            with self.subTest(saved_targets=saved_targets):
                cfg = self.configuration()
                cfg.model = dict(_target_=saved_targets[0], checkpoint_path=str(initialization))
                cfg.loss = dict(_target_=saved_targets[1])
                path, payload = self.checkpoint(cfg)
                original_digest = hashlib.sha256(path.read_bytes()).hexdigest()
                resumed = deepcopy(cfg)
                resumed.model._target_, resumed.loss._target_ = requested_targets
                resumed.experiment.resume_checkpoint = str(path)
                self.assertEqual(NATIVE.prepare_training_resume(resumed), path)
                contract = payload['hyper_parameters']['experiment']['native_resume_contract']
                self.assertEqual(contract['configuration']['model']['_target_'], legacy[0])
                self.assertEqual(contract['configuration']['loss']['_target_'], legacy[1])
                self.assertEqual(OmegaConf.to_container(resumed.experiment.native_resume_contract), contract)

                # Alias admission reaches the unchanged native pre-load hook too.
                module = TinyTrainingModule(resumed)
                module.trainer = self.trainer(2)
                module.trainer.state.fn = TrainerFn.FITTING
                module.on_load_checkpoint(payload)
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), original_digest)
                for key, value in (('model._target_', 'other.factory'), ('loss._target_', 'other.loss'),
                                   ('model.extra_argument', 1), ('optimizer.lr', .02)):
                    changed = deepcopy(resumed)
                    OmegaConf.update(changed, key, value, force_add=True)
                    with self.subTest(changed=key), self.assertRaisesRegex(ValueError, 'differs'):
                        NATIVE.prepare_training_resume(changed)

    def test_native_bootstrap_resolves_canonical_targets_with_original_pythonpath_outside_repository(self):
        code = '''
            import runpy, sys
            from pathlib import Path
            root = Path(sys.argv[1])
            assert str(root) not in sys.path
            runpy.run_path(str(root / 'av_rig_design/cross_view_transformers/scripts/train.py'))
            from hydra.utils import get_method, get_class
            from av_rig_design.perception.cvt import build_multitask_from_stage1
            from av_rig_design.perception.losses import MultiTaskLoss
            assert get_method('av_rig_design.perception.cvt.build_multitask_from_stage1') is build_multitask_from_stage1
            assert get_class('av_rig_design.perception.losses.MultiTaskLoss') is MultiTaskLoss
        '''
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(PROJECT / 'av_rig_design'), str(CVT_ROOT))),
                           CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0', OMP_NUM_THREADS='2')
        result = subprocess.run([sys.executable, '-B', '-c', textwrap.dedent(code), str(PROJECT)],
                                cwd=self.root, env=environment, text=True, capture_output=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)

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

        # A zero-update boundary must retain the genuine initial curve and loop counters.
        zero_path, _ = self.checkpoint(updates=0, name='zero-update.ckpt')
        cfg.experiment.resume_checkpoint = str(zero_path)
        self.assertEqual(NATIVE.prepare_training_resume(cfg), zero_path)

    def write_attestation(self, path, identity):
        """Declare verified original fixture identity, bound to these exact bytes."""
        sidecar = path.with_suffix('.attestation.json')
        sidecar.write_text(json.dumps(dict(version=1,
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            original_source_verification='Unit fixture: original native save identity retained before removing metadata.',
            provenance='Disposable test fixture, not verification of a historical production checkpoint.',
            native_optimizer_identity=identity)))
        return sidecar

    def assert_hook_rejects_without_mutation(self, payload, path, module_type=PairTrainingModule, cfg=None):
        """Exercise the real pre-copy hook against a deliberately different live target."""
        cfg = deepcopy(cfg) if cfg is not None else self.configuration()
        module = module_type(cfg)
        trainer = self.trainer(2)
        trainer.state.fn = TrainerFn.FITTING
        trainer._checkpoint_connector.resume_checkpoint_path = str(path)
        module.trainer = trainer
        optimizers, schedules = module.configure_optimizers()
        optimizer, scheduler = optimizers[0], schedules[0]['scheduler']
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(10.)
            module.updates_seen.add_(99)
        before = dict(model=deepcopy(module.state_dict()), optimizer=deepcopy(optimizer.state_dict()),
            scheduler=deepcopy(scheduler.state_dict()), rng=torch.get_rng_state().clone(),
            modes=[value.training for value in module.modules()], payload=deepcopy(payload))
        with self.assertRaises(ValueError):
            module.on_load_checkpoint(payload)
        self.assert_nested_equal(before['model'], module.state_dict())
        self.assert_nested_equal(before['optimizer'], optimizer.state_dict())
        self.assert_nested_equal(before['scheduler'], scheduler.state_dict())
        self.assert_nested_equal(before['rng'], torch.get_rng_state())
        self.assertEqual(before['modes'], [value.training for value in module.modules()])
        self.assert_nested_equal(before['payload'], payload)

    def test_actual_native_metadata_preserves_sparse_and_empty_initialized_state(self):
        cfg = self.configuration(stop=3)
        for module_type, updates in ((PairTrainingModule, 1), (SparseTrainingModule, 2),
                                     (EmptyOptimizerStateModule, 1)):
            with self.subTest(module_type=module_type.__name__):
                path, payload = self.checkpoint(deepcopy(cfg), module_type, updates, module_type.__name__+'.ckpt')
                identity = payload['native_optimizer_identity']
                self.assertEqual(set(identity), {'version', 'parameters', 'state_tensors', 'optimizer_class',
                    'groups', 'initialized_state_ids', 'optimizer_options', 'scheduler_configuration'})
                self.assertEqual(identity['groups'][0]['names'],
                                 [entry['name'] for entry in identity['parameters'] if entry['requires_grad']])
                self.assertEqual(set(identity['initialized_state_ids']), set(payload['optimizer_states'][0]['state']))
                validate_native_checkpoint(payload)
                resumed_cfg = self.configuration(stop=3)
                resumed_cfg.experiment.resume_checkpoint = str(path)
                self.assertEqual(NATIVE.prepare_training_resume(resumed_cfg), path)
                local_steps = [int(state['step']) for state in payload['optimizer_states'][0]['state'].values()]
                if module_type is SparseTrainingModule:
                    self.assertEqual(sorted(local_steps), [1, 2])
                    self.assertEqual(len(identity['parameters']), 3)
                    self.assertEqual(len(identity['initialized_state_ids']), 2)
                elif module_type is EmptyOptimizerStateModule:
                    self.assertEqual(payload['global_step'], 1)
                    self.assertEqual(identity['initialized_state_ids'], [])

    def test_optimizer_and_model_corruption_fail_before_configuration_or_live_state_mutation(self):
        path, payload = self.checkpoint(module_type=PairTrainingModule)
        identifiers = payload['optimizer_states'][0]['param_groups'][0]['params']
        self.assertEqual(len(identifiers), 2)
        states = payload['optimizer_states'][0]['state']
        self.assertFalse(torch.equal(states[identifiers[0]]['exp_avg'], states[identifiers[1]]['exp_avg']))
        corruptions = []
        bad = deepcopy(payload); bad['native_optimizer_identity']['initialized_state_ids'].pop()
        corruptions.append(('inventory', bad))
        bad = deepcopy(payload); del bad['optimizer_states'][0]['state'][identifiers[1]]
        corruptions.append(('deleted_state', bad))
        bad = deepcopy(payload); del bad['optimizer_states'][0]['state'][identifiers[0]]['exp_avg']
        corruptions.append(('missing_moment', bad))
        for description, value in (('moment_shape', torch.zeros(2)), ('moment_dtype', torch.zeros(1, 1, dtype=torch.float64)),
                                   ('moment_nonfinite', torch.full((1, 1), float('nan')))):
            bad = deepcopy(payload); bad['optimizer_states'][0]['state'][identifiers[0]]['exp_avg'] = value
            corruptions.append((description, bad))
        bad = deepcopy(payload); bad['optimizer_states'][0]['state'][identifiers[0]]['exp_avg_sq'].fill_(-1.)
        corruptions.append(('negative_second_moment', bad))
        for option, value in (('weight_decay', .2), ('max_lr', .02), ('initial_lr', .01), ('min_lr', .002),
                              ('eps', -1.), ('betas', (.9, float('nan'))),
                              ('betas', (.9, .5)), ('amsgrad', True)):
            bad = deepcopy(payload); bad['optimizer_states'][0]['param_groups'][0][option] = value
            corruptions.append(('option_'+option, bad))
        bad = deepcopy(payload); bad['optimizer_states'][0]['param_groups'][0]['params'].reverse()
        corruptions.append(('ordered_ids', bad))
        bad = deepcopy(payload); bad['optimizer_states'][0]['param_groups'].append(deepcopy(bad['optimizer_states'][0]['param_groups'][0]))
        corruptions.append(('extra_group', bad))
        bad = deepcopy(payload); del bad['optimizer_states'][0]['param_groups'][0]['eps']
        corruptions.append(('missing_option', bad))
        for field, value in (('last_epoch', 0), ('_step_count', 1), ('_last_lr', [float('nan')])):
            bad = deepcopy(payload); bad['lr_schedulers'][0][field] = value
            corruptions.append(('scheduler_'+field, bad))
        bad = deepcopy(payload)
        bad['optimizer_states'][0]['param_groups'][0]['lr'] *= 2.
        bad['lr_schedulers'][0]['_last_lr'] = [bad['optimizer_states'][0]['param_groups'][0]['lr']]
        corruptions.append(('joint_optimizer_scheduler_lr', bad))
        for value in (2., .5, True):
            bad = deepcopy(payload); bad['optimizer_states'][0]['state'][identifiers[0]]['step'] = value
            corruptions.append(('local_step_'+str(value), bad))
        for loop_key in ('epoch_loop.batch_loop.optimizer_loop.optim_progress', 'epoch_loop.scheduler_progress'):
            for counter in ('ready', 'completed'):
                bad = deepcopy(payload)
                progress = bad['loops']['fit_loop'][loop_key]
                total = progress['optimizer']['step']['total'] if 'optimizer_loop' in loop_key else progress['total']
                total[counter] = 0
                corruptions.append(('loop_' + loop_key + '_' + counter, bad))
            bad = deepcopy(payload)
            del bad['loops']['fit_loop'][loop_key]
            corruptions.append(('missing_loop_' + loop_key, bad))
        bad = deepcopy(payload); bad['state_dict']['backbone.left'] = torch.zeros(2)
        corruptions.append(('model_shape', bad))
        bad = deepcopy(payload); bad['state_dict']['backbone.left'] = torch.full((1, 1), float('inf'))
        corruptions.append(('model_nonfinite', bad))
        for index, (description, bad) in enumerate(corruptions):
            with self.subTest(corruption=description):
                corrupt_path = self.root / ('corrupt-%02d.ckpt' % index)
                torch.save(bad, corrupt_path)
                cfg = self.configuration()
                cfg.experiment.resume_checkpoint = str(corrupt_path)
                before_cfg, before_rng = OmegaConf.to_container(cfg, resolve=True), torch.get_rng_state().clone()
                with self.assertRaises(ValueError):
                    NATIVE.prepare_training_resume(cfg)
                self.assertEqual(before_cfg, OmegaConf.to_container(cfg, resolve=True))
                self.assert_nested_equal(before_rng, torch.get_rng_state())
                self.assert_hook_rejects_without_mutation(bad, corrupt_path)

    def test_actual_batch_end_checkpoint_accepts_completed_update_with_lagging_batch_counter(self):
        cfg = self.configuration()
        NATIVE.prepare_training_resume(cfg)
        module = TinyTrainingModule(cfg)
        folder = self.root / 'batch-end-checkpoints'
        checkpoint = pl.callbacks.ModelCheckpoint(dirpath=str(folder), filename='{step}',
            every_n_train_steps=1, save_top_k=-1, save_on_train_epoch_end=False)
        trainer = pl.Trainer(max_steps=2, max_epochs=2, gpus=0, logger=False, callbacks=[checkpoint],
            enable_model_summary=False, enable_progress_bar=False, num_sanity_val_steps=0,
            default_root_dir=str(self.root))
        trainer.fit(module, train_dataloaders=self.loader())
        paths = sorted(folder.glob('*.ckpt'))
        self.assertEqual(len(paths), 2)
        for step, path in enumerate(paths, start=1):
            payload = torch.load(path, map_location='cpu')
            validate_native_checkpoint(payload)
            self.assertEqual(payload['global_step'], step)
            fit_loop = payload['loops']['fit_loop']
            self.assertEqual(fit_loop['epoch_loop.batch_loop.optimizer_loop.optim_progress']['optimizer']['step']['total']['completed'], step)
            self.assertEqual(fit_loop['epoch_loop.scheduler_progress']['total']['completed'], step)
            # Lightning saves inside on_train_batch_end, before incrementing batch completion.
            self.assertLess(fit_loop['epoch_loop.batch_progress']['total']['completed'], step)

    def test_cycled_amsgrad_native_checkpoint_preserves_valid_values_and_rejects_shifted_beta(self):
        cfg = self.configuration()
        cfg.optimizer.update(betas=[.82, .97], eps=1e-6, weight_decay=.003, amsgrad=True)
        cfg.scheduler.update(cycle_momentum=True, base_momentum=.55, max_momentum=.87,
                             div_factor=5., final_div_factor=7.)
        path, payload = self.checkpoint(cfg, module_type=PairTrainingModule)
        before_payload, before_rng = deepcopy(payload), torch.get_rng_state().clone()
        validate_native_checkpoint(payload)
        self.assert_nested_equal(before_payload, payload)
        self.assert_nested_equal(before_rng, torch.get_rng_state())
        self.assertTrue(all('max_exp_avg_sq' in state for state in payload['optimizer_states'][0]['state'].values()))
        self.assertEqual(payload['optimizer_states'][0]['param_groups'][0]['betas'][1], .97)
        valid_cfg = deepcopy(cfg)
        valid_cfg.experiment.resume_checkpoint = str(path)
        self.assertEqual(NATIVE.prepare_training_resume(valid_cfg), path)

        # A valid-domain beta1 is still wrong when it differs from the saved native curve.
        bad = deepcopy(payload)
        beta1, beta2 = bad['optimizer_states'][0]['param_groups'][0]['betas']
        bad['optimizer_states'][0]['param_groups'][0]['betas'] = (beta1 + .01, beta2)
        self.assertLess(beta1 + .01, 1.)
        before_bad, before_rng = deepcopy(bad), torch.get_rng_state().clone()
        with self.assertRaises(ValueError):
            validate_native_checkpoint(bad)
        self.assert_nested_equal(before_bad, bad)
        self.assert_nested_equal(before_rng, torch.get_rng_state())
        self.assert_hook_rejects_without_mutation(bad, path, cfg=cfg)

        # Use the same current Torch RNG to compare an actual next Lightning update.
        for legacy in (False, True):
            checkpoint_payload = deepcopy(payload)
            next_path = self.root / ('cycled-amsgrad-%s.ckpt' % legacy)
            identity = checkpoint_payload.pop('native_optimizer_identity') if legacy else None
            torch.save(checkpoint_payload, next_path)
            resumed_cfg = deepcopy(cfg)
            resumed_cfg.experiment.resume_checkpoint = str(next_path)
            if legacy:
                resumed_cfg.experiment.legacy_optimizer_attestation = str(self.write_attestation(next_path, identity))
            self.assertEqual(NATIVE.prepare_training_resume(resumed_cfg), next_path)
            resumed = PairTrainingModule(resumed_cfg)
            trainer = self.trainer(2)
            torch.manual_seed(619)
            trainer.fit(resumed, train_dataloaders=self.loader(), ckpt_path=str(next_path))
            current = dict(model=deepcopy(resumed.state_dict()), optimizer=deepcopy(trainer.optimizers[0].state_dict()),
                scheduler=deepcopy(trainer.lr_scheduler_configs[0].scheduler.state_dict()), rng=torch.get_rng_state().clone())
            if not legacy:
                ordinary = current
            else:
                self.assert_nested_equal(ordinary, current)

    def test_save_hook_rejects_runtime_scheduler_phase_and_optimizer_anchor_changes(self):
        cfg = self.configuration()
        NATIVE.prepare_training_resume(cfg)
        module = TinyTrainingModule(cfg)
        trainer = self.trainer(1)
        trainer.fit(module, train_dataloaders=self.loader())
        optimizer = trainer.optimizers[0]
        scheduler = trainer.lr_scheduler_configs[0].scheduler
        phases = deepcopy(scheduler._schedule_phases)
        scheduler._schedule_phases[0]['end_step'] += 1.
        phase_path = self.root / 'invalid-phase.ckpt'
        with self.assertRaises(ValueError):
            trainer.save_checkpoint(phase_path)
        self.assertFalse(phase_path.exists())
        scheduler._schedule_phases = phases
        for anchor in ('max_lr', 'initial_lr', 'min_lr'):
            with self.subTest(anchor=anchor):
                original = optimizer.param_groups[0][anchor]
                optimizer.param_groups[0][anchor] *= 2.
                path = self.root / ('invalid-' + anchor + '.ckpt')
                with self.assertRaises(ValueError):
                    trainer.save_checkpoint(path)
                self.assertFalse(path.exists())
                optimizer.param_groups[0][anchor] = original
        valid_path = self.root / 'unchanged-native.ckpt'
        trainer.save_checkpoint(valid_path)
        validate_native_checkpoint(torch.load(valid_path, map_location='cpu'))

    def test_same_shaped_registration_optimizer_order_trainability_and_group_changes_reject_before_copy(self):
        path, payload = self.checkpoint(module_type=PairTrainingModule)
        for module_type in (ReorderedRegistrationModule, ReorderedOptimizerModule,
                            FrozenParameterModule, ParameterBecameBufferModule, SplitGroupsTrainingModule):
            with self.subTest(module_type=module_type.__name__):
                self.assert_hook_rejects_without_mutation(payload, path, module_type)
        # Full optimizer restoration is stricter than an explicitly weights-only load.
        weights = SplitGroupsTrainingModule.load_from_checkpoint(str(path), cfg=self.configuration())
        self.assert_nested_equal(payload['state_dict'], weights.state_dict())

    def test_legacy_identity_requires_explicit_original_verification_and_exact_checkpoint_hash(self):
        path, payload = self.checkpoint(module_type=PairTrainingModule)
        identity = payload.pop('native_optimizer_identity')
        torch.save(payload, path)
        cfg = self.configuration()
        cfg.experiment.resume_checkpoint = str(path)
        with self.assertRaisesRegex(ValueError, 'identity|attestation'):
            NATIVE.prepare_training_resume(cfg)
        # No metadata is inferred from the current module or from state_dict ordering.
        self.assertNotIn('native_optimizer_identity', torch.load(path, map_location='cpu'))
        attestation = self.write_attestation(path, identity)
        cfg.experiment.legacy_optimizer_attestation = str(attestation)
        self.assertEqual(read_legacy_optimizer_attestation(attestation, path), identity)
        self.assertEqual(NATIVE.prepare_training_resume(cfg), path)
        original = json.loads(attestation.read_text())
        for field, value in (('checkpoint_sha256', '0'*64), ('original_source_verification', ''),
                             ('provenance', ''), ('version', True)):
            bad = dict(original, **{field: value})
            attestation.write_text(json.dumps(bad))
            before = OmegaConf.to_container(cfg, resolve=True)
            with self.subTest(field=field), self.assertRaises(ValueError):
                NATIVE.prepare_training_resume(cfg)
            self.assertEqual(before, OmegaConf.to_container(cfg, resolve=True))
        attestation.write_text(json.dumps(original))

        # A verified config/sidecar for A must not authorize Lightning to load B.
        other = self.root / 'different-loaded-checkpoint.ckpt'
        changed = deepcopy(payload)
        changed['state_dict']['backbone.left'].add_(1.)
        torch.save(changed, other)
        module = PairTrainingModule(cfg)
        trainer = self.trainer(2)
        before = deepcopy(module.state_dict())
        with mock.patch.object(module, 'load_state_dict', wraps=module.load_state_dict) as copy_weights:
            with self.assertRaisesRegex(ValueError, 'checksum|SHA|sha|hash'):
                trainer.fit(module, train_dataloaders=self.loader(), ckpt_path=str(other))
        copy_weights.assert_not_called()
        self.assert_nested_equal(before, module.state_dict())

    def test_native_entrypoint_adds_explicit_callbacks_without_changing_defaults(self):
        cfg = self.configuration()
        cfg.experiment.update(logger='tensorboard', project='fixture', checkpoint_path=str(self.root / 'checkpoints'),
                              checkpoint_interval=1, log_image_interval=1)
        for index, extra in enumerate(([], [dict(_target_='pytorch_lightning.callbacks.EarlyStopping', monitor='val/loss')])):
            cfg.experiment.checkpoint_path = str(self.root / ('checkpoints-' + str(index)))
            cfg.experiment.callbacks = extra
            module, data = object(), object()
            with mock.patch.object(NATIVE, 'setup_config'), mock.patch.object(NATIVE, 'prepare_training_resume', return_value=None), \
                    mock.patch.object(NATIVE, 'setup_experiment', return_value=(module, data, None)), \
                    mock.patch.object(NATIVE.pl.loggers, 'TensorBoardLogger') as logger, mock.patch.object(NATIVE.pl, 'Trainer') as trainer:
                NATIVE.main.__wrapped__(cfg)
            logger.assert_called_once_with(cfg.experiment.save_dir, name='', version=cfg.experiment.uuid)
            callbacks = trainer.call_args.kwargs['callbacks']
            self.assertEqual(len(callbacks), 2 + len(extra))
            if extra:
                self.assertIsInstance(callbacks[-1], pl.callbacks.EarlyStopping)
            trainer.return_value.fit.assert_called_once_with(module, datamodule=data, ckpt_path=None)

    def test_ec518_profiles_share_one_run_directory_without_creating_outputs(self):
        from hydra import compose, initialize_config_dir

        environment = dict(EC518_DATA_ROOT=str(self.root / 'data'),
            EC518_TRAIN_OUT=str(self.root / 'stage1'), EC518_STAGE2_OUT=str(self.root / 'stage2'),
            EC518_STAGE1_CHECKPOINT=str(self.root / 'stage1.ckpt'))
        with mock.patch.dict(os.environ, environment), initialize_config_dir(config_dir=str(CVT_ROOT / 'config')):
            for stage in ('stage1', 'stage2'):
                with self.subTest(stage=stage):
                    cfg = compose(config_name='config', overrides=['+experiment=cvt_ec518_' + stage],
                                  return_hydra_config=True)
                    description = 'vehicle-bev' if stage == 'stage1' else 'multitask'
                    self.assertRegex(cfg.experiment.uuid, r'^\d{8}_\d{6}_' + description + '$')
                    run_directory = Path(cfg.experiment.save_dir) / cfg.experiment.uuid
                    self.assertEqual(Path(cfg.hydra.run.dir), run_directory)
                    self.assertEqual(Path(cfg.experiment.checkpoint_path), run_directory / 'checkpoints')
                    # Reading the actual logger path must not start its writer or make a run directory.
                    logger = pl.loggers.TensorBoardLogger(cfg.experiment.save_dir, name='',
                                                         version=cfg.experiment.uuid)
                    self.assertEqual(Path(logger.log_dir), run_directory)
                    self.assertFalse(run_directory.exists())

    def assert_nested_equal(self, left, right):
        if torch.is_tensor(left):
            self.assertEqual(left.shape, right.shape)
            self.assertEqual(left.dtype, right.dtype)
            # Bitwise comparison also proves an invalid NaN payload was left unchanged.
            self.assertTrue(torch.equal(left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        elif isinstance(left, float) and isnan(left):
            self.assertTrue(isinstance(right, float) and isnan(right))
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
        return DataLoader(TensorDataset(torch.ones(16, 1), torch.zeros(16, 1)), batch_size=1,
                          shuffle=False, generator=torch.Generator().manual_seed(123))

    def test_real_lightning_resume_matches_next_fixed_batch_update_under_the_same_torch_rng(self):
        for split_step, stop, horizon in ((1, 2, 6), (9, 10, 10)):
            for legacy in (False, True):
                with self.subTest(split_step=split_step, legacy=legacy):
                    torch.manual_seed(42)
                    complete_cfg = self.configuration(stop=stop, horizon=horizon)
                    NATIVE.prepare_training_resume(complete_cfg)
                    complete = TinyTrainingModule(complete_cfg)
                    uninterrupted = self.trainer(stop)
                    uninterrupted.fit(complete, train_dataloaders=self.loader())
                    expected_rng = torch.get_rng_state().clone()

                    torch.manual_seed(42)
                    split_cfg = self.configuration(stop=split_step, horizon=horizon)
                    NATIVE.prepare_training_resume(split_cfg)
                    split = TinyTrainingModule(split_cfg)
                    first = self.trainer(split_step)
                    first.fit(split, train_dataloaders=self.loader())
                    path = self.root / ('actual-%d-%s.ckpt' % (split_step, legacy))
                    first.save_checkpoint(path)
                    rng_at_boundary = torch.get_rng_state().clone()
                    sidecar = None
                    if legacy:
                        payload = torch.load(path, map_location='cpu')
                        identity = payload.pop('native_optimizer_identity')
                        torch.save(payload, path)
                        sidecar = self.write_attestation(path, identity)

                    resumed_cfg = self.configuration(stop=stop, horizon=horizon)
                    resumed_cfg.experiment.resume_checkpoint = str(path)
                    if sidecar is not None:
                        resumed_cfg.experiment.legacy_optimizer_attestation = str(sidecar)
                    self.assertEqual(NATIVE.prepare_training_resume(resumed_cfg), path)
                    resumed = TinyTrainingModule(resumed_cfg)
                    continuation = self.trainer(stop)
                    # This fixed-data check supplies the same Torch RNG explicitly;
                    # it does not assert native multiworker/mid-epoch data replay.
                    torch.set_rng_state(rng_at_boundary)
                    continuation.fit(resumed, train_dataloaders=self.loader(), ckpt_path=str(path))
                    self.assertEqual(continuation.global_step, uninterrupted.global_step)
                    self.assert_nested_equal(complete.state_dict(), resumed.state_dict())
                    self.assert_nested_equal(uninterrupted.optimizers[0].state_dict(), continuation.optimizers[0].state_dict())
                    self.assert_nested_equal(uninterrupted.lr_scheduler_configs[0].scheduler.state_dict(),
                                             continuation.lr_scheduler_configs[0].scheduler.state_dict())
                    self.assert_nested_equal(expected_rng, torch.get_rng_state())


if __name__ == '__main__':
    unittest.main()
