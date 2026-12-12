"""Native Stage 1/2 construction, configuration and saved Hydra targets."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from copy import deepcopy

import torch
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from tests.fixtures.paths import SOURCE
from av_rig_design.output_paths import register_hydra_resolvers
from tests.fixtures.perception import TinyCVT, camera_inputs
from av_rig_design.perception.model import MultiTaskPerception, VehicleOnlyPerception
from av_rig_design.perception.losses import MultiTaskLoss
from av_rig_design.perception.cvt import build_multitask_from_stage1, load_multitask_from_stage2, load_vehicle_from_stage1


class MultitaskPerceptionTest(unittest.TestCase):
    def test_vehicle_factory_checks_trained_donor_hash_and_creates_no_auxiliary_heads(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'vehicle.ckpt'
            torch.save(dict(global_step=12, epoch=1), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with mock.patch('av_rig_design.perception.cvt._load_stage1_vehicle', return_value=TinyCVT()) as load:
                model = load_vehicle_from_stage1(path, expected_sha256=digest)
                self.assertIsInstance(model, VehicleOnlyPerception)
                self.assertFalse(model.training)
                self.assertEqual(model.vehicle_provenance['checkpoint_sha256'], digest)
                self.assertEqual(model.vehicle_provenance['global_step'], 12)
                self.assertFalse(model.vehicle_provenance['auxiliary_heads'])
                self.assertFalse(hasattr(model, 'lane_head'))
                self.assertFalse(hasattr(model, 'signal_head'))
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    load_vehicle_from_stage1(path, expected_sha256='0'*64)
                self.assertEqual(load.call_count, 1)
                torch.save(dict(global_step=0), path)
                with self.assertRaisesRegex(ValueError, 'trained Stage 1'):
                    load_vehicle_from_stage1(path)
                self.assertEqual(load.call_count, 1)

    def test_saved_scratch_backbone_uses_no_pretrained_download_and_preserves_default(self):
        from cross_view_transformer.model.backbones.efficientnet import EfficientNet, EfficientNetExtractor

        # Exercise the native architecture while replacing only weight acquisition.
        network = EfficientNet.from_name('efficientnet-b4')
        with mock.patch.object(EfficientNet, 'from_pretrained', return_value=network) as pretrained, \
                mock.patch.object(EfficientNet, 'from_name', return_value=network) as scratch:
            default = EfficientNetExtractor(['reduction_1'], 32, 48)
            pretrained.assert_called_once_with('efficientnet-b4')
            scratch.assert_not_called()
            pretrained.reset_mock()
            loaded = EfficientNetExtractor(['reduction_1'], 32, 48, pretrained=False)
            scratch.assert_called_once_with('efficientnet-b4')
            pretrained.assert_not_called()
        self.assertEqual(default.output_shapes, loaded.output_shapes)
        self.assertEqual(set(default.state_dict()), set(loaded.state_dict()))

    def test_saved_legacy_hydra_model_and_loss_targets_resolve_canonical_implementations(self):
        encoder = dict(backbone=dict(image_height=224, image_width=400),
                       cross_view=dict(image_height=224, image_width=400),
                       bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
        with tempfile.TemporaryDirectory() as temporary:
            stage1 = Path(temporary) / 'stage1.ckpt'
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), stage1)
            saved_model = OmegaConf.create(dict(
                _target_='multitask_perception.build_multitask_from_stage1', checkpoint_path=str(stage1)))
            with mock.patch('av_rig_design.perception.cvt.load_backbone', return_value=TinyCVT()) as loader:
                self.assertIsInstance(instantiate(saved_model), MultiTaskPerception)
                loader.assert_called_once_with(str(stage1))
            saved_loss = OmegaConf.create(dict(_target_='multitask_perception.MultiTaskLoss'))
            self.assertIsInstance(instantiate(saved_loss), MultiTaskLoss)

    def test_stage_configs_share_records_and_keep_the_initializer_explicit(self):
        register_hydra_resolvers()
        config_dir = SOURCE / 'cross_view_transformers/config'
        environment = dict(EC518_DATA_ROOT='/tmp/config-test-only-data', EC518_TRAIN_OUT='/tmp/config-test-only-stage1',
                           EC518_STAGE2_OUT='/tmp/config-test-only-stage2', EC518_STAGE1_CHECKPOINT='/tmp/not-a-usable-checkpoint')
        with mock.patch.dict(os.environ, environment), initialize_config_dir(config_dir=str(config_dir)):
            stage1 = compose(config_name='config', overrides=['+experiment=cvt_ec518_stage1'])
            stage2 = compose(config_name='config', overrides=['+experiment=cvt_ec518_stage2'])
            self.assertEqual(set(stage2.model), {'_target_', 'checkpoint_path'})
            self.assertEqual(set(stage2.loss), {'_target_'})
            self.assertEqual(stage2.model._target_, 'av_rig_design.perception.cvt.build_multitask_from_stage1')
            self.assertEqual(stage2.loss._target_, 'av_rig_design.perception.losses.MultiTaskLoss')
            self.assertEqual(set(stage2.metrics), {'vehicle_iou', 'lane_iou', 'signal'})
            self.assertFalse(stage1.data.load_multitask_targets)
            self.assertTrue(stage2.data.load_multitask_targets)
            for key in ('dataset_dir', 'val_dir', 'test_dir'):
                self.assertEqual(stage1.data[key], stage2.data[key])
            self.assertEqual(stage2.data.expected_train_samples, 25000)
            self.assertEqual(stage2.data.expected_val_samples, 1500)
            self.assertEqual(stage2.data.expected_test_samples, 1500)
            self.assertEqual(stage2.scheduler.total_steps, stage2.trainer.max_steps)
            self.assertNotEqual(stage1.experiment.save_dir, stage2.experiment.save_dir)

    def test_stage1_factory_validates_saved_geometry_without_constructing_real_cvt(self):
        encoder = dict(backbone=dict(image_height=224, image_width=400),
                       cross_view=dict(image_height=224, image_width=400),
                       bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'structural-test-only.ckpt'
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), path)
            with mock.patch('av_rig_design.perception.cvt.load_backbone', return_value=TinyCVT()) as load:
                self.assertIsInstance(build_multitask_from_stage1(path), MultiTaskPerception)
                load.assert_called_once_with(str(path))
            encoder['backbone']['image_width'] = 480
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), path)
            with mock.patch('av_rig_design.perception.cvt.load_backbone') as load:
                with self.assertRaises(ValueError):
                    build_multitask_from_stage1(path)
                load.assert_not_called()
        with self.assertRaises(ValueError):
            build_multitask_from_stage1(None)

    def test_native_stage2_weights_load_all_heads_from_retained_stage1(self):
        encoder = dict(backbone=dict(image_height=224, image_width=400),
                       cross_view=dict(image_height=224, image_width=400),
                       bev_embedding=dict(bev_height=200, bev_width=200, h_meters=100., w_meters=100., offset=0.))
        with tempfile.TemporaryDirectory() as temporary:
            stage1 = Path(temporary) / 'stage1.ckpt'
            stage2 = Path(temporary) / 'stage2.ckpt'
            torch.save(dict(hyper_parameters=dict(model=dict(encoder=encoder))), stage1)
            model = MultiTaskPerception(TinyCVT()).eval()
            saved = dict(
                hyper_parameters=dict(
                    model=dict(_target_='multitask_perception.build_multitask_from_stage1', checkpoint_path=str(stage1)),
                    experiment=dict(native_resume_contract=dict(sources=dict(
                        initialization_checkpoint_sha256=hashlib.sha256(stage1.read_bytes()).hexdigest())))),
                state_dict={'backbone.' + name: value for name, value in model.state_dict().items()})
            for factory in ('multitask_perception.build_multitask_from_stage1',
                            'av_rig_design.perception.cvt.build_multitask_from_stage1'):
                with self.subTest(factory=factory):
                    saved['hyper_parameters']['model']['_target_'] = factory
                    torch.save(saved, stage2)
                    with mock.patch('av_rig_design.perception.cvt.load_backbone', return_value=TinyCVT()) as load:
                        loaded = load_multitask_from_stage2(stage2)
                        load.assert_called_once_with(str(stage1))
                    for name, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            self.assertFalse(loaded.training)
            self.assertEqual(loaded.stage2_provenance['stage1_checkpoint_sha256'],
                             hashlib.sha256(stage1.read_bytes()).hexdigest())
            self.assertEqual(loaded.stage2_provenance['checkpoint_sha256'], hashlib.sha256(stage2.read_bytes()).hexdigest())
            self.assertTrue(loaded.stage2_provenance['native_source_contract'])
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[name]), name)
            with torch.no_grad():
                expected, actual = model(camera_inputs()), loaded(camera_inputs())
            for task in expected:
                self.assertTrue(torch.equal(expected[task], actual[task]), task)

            # Older native Stage 2 weights without a source contract still load strictly.
            del saved['hyper_parameters']['experiment']
            torch.save(saved, stage2)
            with mock.patch('av_rig_design.perception.cvt.load_backbone', return_value=TinyCVT()):
                self.assertIsInstance(load_multitask_from_stage2(stage2), MultiTaskPerception)

    def test_relocated_donor_requires_the_sha256_recorded_by_stage2(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recorded = root / 'old' / 'stage1.ckpt'
            donor, wrong_donor, stage2 = (root / name for name in ('copy.ckpt', 'other.ckpt', 'stage2.ckpt'))
            donor.write_bytes(b'accepted donor')
            wrong_donor.write_bytes(b'different donor')
            digest = hashlib.sha256(donor.read_bytes()).hexdigest()
            model = MultiTaskPerception(TinyCVT()).eval()
            config = dict(model=dict(_target_='av_rig_design.perception.cvt.build_multitask_from_stage1',
                                     checkpoint_path=str(recorded)))
            state = {'backbone.' + name: tensor for name, tensor in model.state_dict().items()}
            pinned = dict(native_resume_contract=dict(sources=dict(initialization_checkpoint_sha256=digest)))
            for label, experiment, candidate, error in (
                    ('matched', pinned, donor, None),
                    ('mismatched', pinned, wrong_donor, 'differs from the native source contract'),
                    ('missing digest', dict(native_resume_contract=dict(sources={})), donor, 'must pin'),
                    ('legacy', {}, donor, 'requires the saved donor SHA-256')):
                with self.subTest(label=label):
                    torch.save(dict(hyper_parameters=dict(config, experiment=experiment), state_dict=state), stage2)
                    original_bytes = stage2.read_bytes()
                    with mock.patch('av_rig_design.perception.cvt.build_multitask_from_stage1', return_value=model) as build:
                        if error is None:
                            loaded = load_multitask_from_stage2(stage2, stage1_checkpoint_path=candidate)
                            build.assert_called_once_with(donor)
                            self.assertEqual(loaded.stage2_provenance['stage1_checkpoint_sha256'], digest)
                            self.assertEqual(loaded.stage2_provenance['stage1_checkpoint_path'], str(donor.resolve()))
                        else:
                            with self.assertRaisesRegex(ValueError, error):
                                load_multitask_from_stage2(stage2, stage1_checkpoint_path=candidate)
                            build.assert_not_called()
                    self.assertEqual(stage2.read_bytes(), original_bytes)
                    self.assertEqual(donor.read_bytes(), b'accepted donor')
                    self.assertEqual(wrong_donor.read_bytes(), b'different donor')
                    self.assertFalse(recorded.exists())

    def test_native_stage2_weights_reject_wrong_factory_heads_prefix_and_changed_initializer(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage1 = Path(temporary) / 'retained.ckpt'
            stage2 = Path(temporary) / 'stage2.ckpt'
            stage1.write_bytes(b'fixture initializer')
            saved = dict(
                hyper_parameters=dict(
                    model=dict(_target_='multitask_perception.build_multitask_from_stage1', checkpoint_path=str(stage1)),
                    experiment=dict(native_resume_contract=dict(sources=dict(
                        initialization_checkpoint_sha256=hashlib.sha256(stage1.read_bytes()).hexdigest())))),
                state_dict={'backbone.' + name: value for name, value in MultiTaskPerception(TinyCVT()).state_dict().items()})
            changes = [
                ('factory', lambda value: value['hyper_parameters']['model'].update(_target_='original.vehicle.CVT'), ValueError),
                ('head', lambda value: value['state_dict'].pop('backbone.signal_head.3.weight'), RuntimeError),
                ('prefix', lambda value: value['state_dict'].update({'encoder.weight': torch.ones(1)}), ValueError),
                ('nan', lambda value: value['state_dict']['backbone.lane_head.bias'].fill_(float('nan')), ValueError),
                ('inf', lambda value: value['state_dict']['backbone.lane_head.bias'].fill_(float('inf')), ValueError),
                ('contract', lambda value: value['hyper_parameters']['experiment'].update(native_resume_contract={}), ValueError),
            ]
            for label, change, error in changes:
                with self.subTest(label=label):
                    bad = deepcopy(saved)
                    change(bad)
                    torch.save(bad, stage2)
                    with mock.patch('av_rig_design.perception.cvt.build_multitask_from_stage1',
                                    return_value=MultiTaskPerception(TinyCVT())), self.assertRaises(error):
                        load_multitask_from_stage2(stage2)
            torch.save(saved, stage2)
            stage1.write_bytes(b'changed initializer')
            with mock.patch('av_rig_design.perception.cvt.build_multitask_from_stage1') as build:
                with self.assertRaisesRegex(ValueError, 'differs from the native source contract'):
                    load_multitask_from_stage2(stage2)
                build.assert_not_called()
            stage1.unlink()
            with self.assertRaises(FileNotFoundError):
                load_multitask_from_stage2(stage2)


if __name__ == '__main__':
    unittest.main()
