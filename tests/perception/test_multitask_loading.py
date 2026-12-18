"""Native Stage 1/2 construction, configuration and saved Hydra targets."""

import hashlib
import json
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
    def test_v2_admission_rejects_unpinned_bytes_before_deserialization(self):
        from av_rig_design.perception.cvt import V2_CHECKPOINT_SHA256, V2_EXPLORATORY, inspect_vehicle_lane_stage1

        with tempfile.TemporaryDirectory() as root, mock.patch('torch.load') as load:
            path = Path(root) / 'last.ckpt'
            path.write_bytes(b'other donor')
            declared = hashlib.sha256(path.read_bytes()).hexdigest()
            for digest, protocol, sources in (
                (declared, V2_EXPLORATORY, None),
                (V2_CHECKPOINT_SHA256, V2_EXPLORATORY, None),
                (V2_CHECKPOINT_SHA256, V2_EXPLORATORY, {'unrelated.py': 'b'*64}),
                (declared, 'unknown', None),
                (declared, None, None),
            ):
                with self.subTest(protocol=protocol, digest=digest), self.assertRaises(ValueError):
                    inspect_vehicle_lane_stage1(path, expected_sha256=digest,
                        expected_training_sources=sources, donor_protocol=protocol)
            load.assert_not_called()

    @unittest.skipUnless(os.environ.get('EC518_V2_DONOR'), 'Requires archived SCC 9120376 checkpoint')
    def test_real_v2_donor_strict_pm_and_independent_policy_encoder(self):
        from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
        from av_rig_design.perception.cvt import V2_CHECKPOINT_SHA256, V2_EXPLORATORY
        from av_rig_design.pipeline.experiment import load_experiment_config
        from av_rig_design.pipeline.fresh_experiment import load_components, load_settings, prepare
        from av_rig_design.simulation.fresh import FreshVehicleLaneProvider

        donor = Path(os.environ['EC518_V2_DONOR'])
        # A real donor and real two-task acquisition specification. Only the DEV bank is a fixture.
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            scene = root/'scene.json'
            scene.write_text('{}')
            provider = FreshVehicleLaneProvider({})
            bank = dict(provenance=provider.provenance, maps=dict(design_validation='Town05_Opt'))
            provider.close()
            with mock.patch('av_rig_design.simulation.fresh.load_vehicle_lane_development_bank', return_value=bank):
                for objective in ('vehicle', 'joint'):
                    config = load_experiment_config(SOURCE/f'configs/mucar_v3_vehicle_lane_{objective}_reward.yaml')
                    path = root/f'{objective}.json'
                    prepare(config, path, scene, root/'bank'/'manifest.json', donor, root/objective,
                            donor_protocol=V2_EXPLORATORY)
                    settings = load_settings(path, config)
                    self.assertEqual(settings['donor_protocol'], V2_EXPLORATORY)
                    self.assertEqual(settings['stage1_checkpoint_sha256'], V2_CHECKPOINT_SHA256)
                # The production path cannot inherit the exploratory exception from the checkpoint.
                del settings['donor_protocol']
                path.write_text(json.dumps(settings))
                with self.assertRaisesRegex(ValueError, 'Production PPO'):
                    load_settings(path, config)
                settings['donor_protocol'] = V2_EXPLORATORY
                settings['policy_initializer'] = str(scene)
                path.write_text(json.dumps(settings))
                with self.assertRaisesRegex(ValueError, 'Both two-task initializers'):
                    load_settings(path, config)
                settings['policy_initializer'] = settings['perception_checkpoint']
            pm, provider, policy = load_components(config, settings, 'cpu')
            self.addCleanup(provider.close)
            encoder = BEVFeatureExtractor(None, **policy['features_extractor_kwargs'])
            self.assertEqual(pm.stage1_provenance['protocol'], V2_EXPLORATORY)
            self.assertEqual(encoder.encoder_provenance['protocol'], V2_EXPLORATORY)
            self.assertFalse(pm.training)
            self.assertIsNone(pm.signal_head)
            native = torch.load(donor, map_location='cpu')['state_dict']
            for prefix, module in [('backbone.', pm), ('backbone.cvt.encoder.', encoder.extractor)]:
                expected = {k[len(prefix):]: v for k, v in native.items() if k.startswith(prefix)}
                self.assertEqual(set(expected), set(module.state_dict()))
                for key, tensor in module.state_dict().items():
                    self.assertTrue(torch.equal(tensor, expected[key]), key)
            for key, tensor in pm.cvt.encoder.state_dict().items():
                self.assertNotEqual(tensor.data_ptr(), encoder.extractor.state_dict()[key].data_ptr(), key)

    def test_two_task_admission_pins_lineage_and_loads_both_heads_strictly(self):
        from av_rig_design.perception.cvt import (
            NUSCENES_VEHICLE_SHA256, inspect_vehicle_lane_stage1, load_vehicle_lane_from_stage1)
        from cross_view_transformer.common import _MULTITASK_MANIFESTS

        register_hydra_resolvers()
        environment = dict(EC518_DATA_ROOT='/tmp/two-task-fixture-data',
                           EC518_NUSCENES_CHECKPOINT='/tmp/two-task-fixture-initializer')
        with mock.patch.dict(os.environ, environment), initialize_config_dir(
                config_dir=str(SOURCE / 'cross_view_transformers/config')):
            cfg = OmegaConf.to_container(compose(config_name='config', overrides=[
                '+experiment=cvt_ec518_vehicle_lane_stage1_25k']), resolve=True)
        expected_sources = {'fixture-source.py': 'a' * 64}
        cfg['experiment']['native_resume_contract'] = dict(version=1,
            configuration=dict({k: deepcopy(cfg[k]) for k in ('model', 'loss', 'optimizer', 'scheduler', 'data', 'loader')},
                               protocol='vehicle_lane_stage1_25k_v1'),
            sources=dict(manifests={k: _MULTITASK_MANIFESTS[k] for k in ('train', 'val')},
                         initialization_checkpoint_sha256=NUSCENES_VEHICLE_SHA256,
                         training_source_sha256=expected_sources))
        donor = MultiTaskPerception(TinyCVT(), with_signal=False).eval()
        saved = dict(hyper_parameters=cfg, global_step=100000, epoch=3,
                     state_dict={'backbone.'+k: v for k, v in donor.state_dict().items()})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'synthetic-two-task-fixture.ckpt'
            # Only the full native receipt validator and heavy constructor are replaced.
            # This tests admission/strict model loading; it is not a production donor.
            with mock.patch('cross_view_transformer.model.native_checkpoint.validate_native_checkpoint') as native:
                def write(payload):
                    torch.save(payload, path)
                    return hashlib.sha256(path.read_bytes()).hexdigest()
                digest = write(saved)
                provenance = inspect_vehicle_lane_stage1(path, expected_sha256=digest,
                                                        expected_training_sources=expected_sources)
                self.assertEqual(provenance['global_step'], 100000)
                native.assert_called_once()
                with mock.patch('hydra.utils.instantiate', side_effect=lambda cfg: MultiTaskPerception(
                        TinyCVT(), with_signal=False)):
                    loaded = load_vehicle_lane_from_stage1(path, expected_sha256=digest,
                                                          expected_training_sources=expected_sources)
                self.assertFalse(loaded.training)
                self.assertIsNone(loaded.signal_head)
                for key, tensor in donor.state_dict().items():
                    self.assertTrue(torch.equal(tensor, loaded.state_dict()[key]), key)
                for cameras in (1, 3, 6):
                    inputs = camera_inputs(cameras=cameras)
                    self.assertTrue(torch.equal(donor(inputs)['lane'], loaded(inputs)['lane']))
                with self.assertRaisesRegex(ValueError, 'SHA-256'):
                    inspect_vehicle_lane_stage1(path, expected_sha256='0'*64,
                                               expected_training_sources=expected_sources)
                for mutate in (
                    lambda x: x.update(global_step=2),
                    lambda x: x['hyper_parameters']['experiment'].update(protocol='old_10k'),
                    lambda x: x['hyper_parameters']['experiment']['native_resume_contract']['sources'].update(
                        training_source_sha256={'other.py': 'b'*64}),
                    lambda x: x['state_dict'].pop('backbone.lane_head.weight'),
                    lambda x: x['state_dict'].update({'backbone.signal_head.weight': torch.ones(1)}),
                ):
                    bad = deepcopy(saved); mutate(bad)
                    with self.assertRaises(ValueError):
                        inspect_vehicle_lane_stage1(path, expected_sha256=write(bad),
                                                   expected_training_sources=expected_sources)
                bad = deepcopy(saved)
                bad['state_dict']['backbone.lane_head.weight'] = torch.zeros(2, 8, 1, 1)
                digest = write(bad)
                with mock.patch('hydra.utils.instantiate', side_effect=lambda cfg: MultiTaskPerception(
                        TinyCVT(), with_signal=False)), self.assertRaisesRegex(ValueError, 'tensors differ'):
                    load_vehicle_lane_from_stage1(path, expected_sha256=digest,
                                                 expected_training_sources=expected_sources)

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
