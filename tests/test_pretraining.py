"""Offline regression checks for manifest safety and training resumption.

Run from the repository root: python -B -m unittest discover -s tests -v
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pytorch_lightning as pl
import torch
from torchmetrics import MetricCollection
import yaml
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'av_rig_design'))
sys.path.insert(0, str(ROOT / 'av_rig_design/cross_view_transformers'))

import collect_pretraining as collection
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset
from cross_view_transformer.data.data_module import DataModule
from cross_view_transformer.losses import BinarySegmentationLoss, MultipleLoss
from cross_view_transformer.metrics import IoUMetric
from cross_view_transformer.model.model_module import ModelModule

spec = importlib.util.spec_from_file_location(
    'pretraining_train', ROOT / 'av_rig_design/cross_view_transformers/scripts/train.py')
training = importlib.util.module_from_spec(spec)
spec.loader.exec_module(training)


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.directory = self.root / 'train'
        (self.directory / 'samples').mkdir(parents=True)
        self.arrays = self.make_sample()
        self.path = self.directory / 'samples/train-0000000.npz'
        np.savez_compressed(self.path, **self.arrays)
        self.row = collection.entry_for(self.path, self.arrays)
        self.manifest = dict(format_version=1, status='complete', split='train',
                             config_sha256='fixture', target_samples=1, samples=[self.row])
        self.write_manifest()

    @staticmethod
    def make_sample(count=1):
        poses = np.repeat(np.eye(4)[None], count, axis=0)
        optical = np.array([[0, 1, 0, 0], [0, 0, -1, 0],
                            [1, 0, 0, 0], [0, 0, 0, 1.]])
        extrinsics = optical @ poses @ np.diag([1, -1, 1, 1])
        intrinsics = np.repeat(np.array([[[200., 0, 200], [0, 200, 112], [0, 0, 1]]]), count, axis=0)
        return dict(image=np.full((count, 3, 224, 400), 127, dtype=np.uint8),
                    intrinsics=intrinsics, extrinsics=extrinsics,
                    camera_world_poses_carla=poses, camera_ego_poses_carla=poses,
                    ego_world_pose_carla=np.eye(4), vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
                    rig_configuration=np.zeros((count, 6)),
                    rgb_frame_ids=np.full(count, 42), snapshot_frame=np.asarray(42),
                    bev=np.zeros((1, 200, 200), dtype=np.uint8),
                    sample_id=np.asarray('train-0000000'), sample_index=np.asarray(0),
                    split=np.asarray('train'), config_sha256=np.asarray('fixture'))

    def write_manifest(self):
        collection.write_json(self.directory / 'manifest.json', self.manifest)

    def test_resume_refuses_changed_target_without_rewriting_manifest(self):
        original = (self.directory / 'manifest.json').read_bytes()
        with self.assertRaises(ValueError):
            collection.open_manifest(self.directory, 'fixture', 'train', 2)
        self.assertEqual(original, (self.directory / 'manifest.json').read_bytes())

    def test_resume_recovers_final_orphan_without_simulator(self):
        self.manifest.update(status='collecting', samples=[])
        self.write_manifest()
        result = collection.open_manifest(self.directory, 'fixture', 'train', 1)
        self.assertEqual(result['status'], 'complete')
        self.assertEqual(result['samples'], [self.row])
        config = dict(train_samples=1)
        with patch.dict(sys.modules, {'src.sim_nuscenes': None}):
            collection.collect_split(config, self.root, 'train', None, 'fixture')

    def test_resume_refuses_orphan_with_wrong_filename(self):
        self.path.rename(self.path.with_name('unexpected.npz'))
        self.manifest.update(status='collecting', samples=[])
        self.write_manifest()
        with self.assertRaises(ValueError):
            collection.open_manifest(self.directory, 'fixture', 'train', 1)

    def test_verification_rejects_invalid_manifest(self):
        for changes in (dict(format_version=99), dict(target_samples=0),
                        dict(status='complete', target_samples=2),
                        dict(samples=[self.row, self.row], target_samples=2)):
            with self.subTest(changes=changes):
                self.manifest.update(format_version=1, status='complete',
                                     target_samples=1, samples=[self.row])
                self.manifest.update(changes)
                self.write_manifest()
                with self.assertRaises(ValueError):
                    collection.verify_split(self.root, 'train')

    def test_verification_checks_config_and_same_frame_labels(self):
        collection.verify_split(self.root, 'train', config_hash='fixture')
        with self.assertRaises(ValueError):
            collection.verify_split(self.root, 'train', config_hash='another-config')
        self.arrays['rgb_frame_ids'][0] = 43
        with self.assertRaisesRegex(ValueError, 'frames differ'):
            collection.validate_sample(self.arrays)

    def test_persisted_sample_cannot_replace_existing_data(self):
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            collection.save_sample(self.path, self.arrays)
        self.assertEqual(original, self.path.read_bytes())
        self.assertFalse(self.path.with_suffix('.npz.tmp').exists())
        new_path = self.path.with_name('another.npz')
        collection.save_sample(new_path, self.arrays)
        np.testing.assert_array_equal(collection.read_sample(new_path)['image'], self.arrays['image'])

    def test_collection_lock_refuses_another_writer(self):
        with collection.collection_lock(self.root):
            with self.assertRaisesRegex(RuntimeError, 'collector'):
                with collection.collection_lock(self.root):
                    self.fail('A second writer acquired the lock')
        with collection.collection_lock(self.root):
            pass  # Closing the first owner releases the lock, including on exceptions.

    def test_manifest_loader_preserves_one_and_six_camera_inputs(self):
        for count in (1, 6):
            with self.subTest(count=count):
                arrays = self.make_sample(count)
                np.savez_compressed(self.path, **arrays)
                self.manifest['samples'] = [collection.entry_for(self.path, arrays)]
                self.write_manifest()
                sample = CarlaManifestDataset(self.directory)[0]
                self.assertEqual(tuple(sample['image'].shape), (count, 3, 224, 400))
                torch.testing.assert_close(sample['image'], torch.full_like(sample['image'], 127 / 255))
                np.testing.assert_array_equal(sample['extrinsics'], arrays['extrinsics'].astype(np.float32))

    def test_validation_rejects_training_manifest_in_another_directory(self):
        validation = self.root / 'val'
        validation.mkdir()
        collection.write_json(validation / 'manifest.json', self.manifest)
        data = DataModule('carla_manifest', dict(dataset_dir=str(self.directory),
                          val_dir=str(validation)), dict(batch_size=1, num_workers=0))
        with self.assertRaisesRegex(ValueError, 'split'):
            data.get_split('val', loader=False)

    def test_manifest_training_requires_explicit_validation_and_batch_size_one(self):
        data = DataModule('carla_manifest', dict(dataset_dir=str(self.directory)),
                          dict(batch_size=2, num_workers=0))
        with self.assertRaisesRegex(ValueError, 'val_dir'):
            data.get_split('val', loader=False)
        with self.assertRaisesRegex(ValueError, 'batch_size=1'):
            data.train_dataloader()

    def test_legacy_data_settings_still_reach_original_loader(self):
        config = dict(dataset_dir=str(self.root / 'legacy'), multi='none',
                      pitch_adjust=5, noadjust=True, random_angle=True)
        data = DataModule('carla', config, dict(batch_size=1, num_workers=0))
        with patch('cross_view_transformer.data.data_module.compile_data', return_value=[0]) as compile_data:
            data.get_split('val', loader=False)
        self.assertEqual(compile_data.call_args.args, (config['dataset_dir'],))
        for name, expected in dict(limit=5000, pitch_adjust=5, noadjust=True,
                                   random_angle=True, multi=False).items():
            self.assertEqual(compile_data.call_args.kwargs[name], expected)

    def test_missing_manifest_does_not_fall_back_to_legacy_loader(self):
        data = DataModule('carla_manifest', dict(dataset_dir=str(self.root / 'missing')),
                          dict(batch_size=1, num_workers=0))
        with self.assertRaises(FileNotFoundError):
            data.get_split('train', loader=False)

    def test_resume_selects_largest_step_in_configured_checkpoint_directory(self):
        checkpoint_dir = self.root / 'run/checkpoints'
        checkpoint_dir.mkdir(parents=True)
        older = checkpoint_dir / 'model.ckpt'
        newer = checkpoint_dir / 'model-v1.ckpt'
        torch.save(dict(global_step=5), older)
        torch.save(dict(global_step=20), newer)
        os.utime(older, ns=(20, 20))
        os.utime(newer, ns=(10, 10))
        unrelated = self.root / 'other/run/checkpoints'
        unrelated.mkdir(parents=True)
        torch.save(dict(global_step=999), unrelated / 'model.ckpt')
        experiment = OmegaConf.create(dict(save_dir=str(self.root), uuid='run',
                                           checkpoint_path=str(checkpoint_dir)))
        self.assertEqual(training.maybe_resume_training(experiment), newer)

    def test_subset_selection_is_repeatable_and_preserves_source_files(self):
        config = dict(train_samples=6, val_samples=1)
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        source = self.root / 'source'
        source.mkdir()
        collection.write_json(source / 'generation_config.json', config)
        (source / 'generation_config.yaml').write_text(yaml.safe_dump(config))
        originals = {}
        for split, counts in (('train', range(1, 7)), ('val', [1])):
            directory = source / split
            (directory / 'samples').mkdir(parents=True, exist_ok=True)
            rows = []
            for index, count in enumerate(counts):
                arrays = self.make_sample(count)
                sample_id = f'{split}-{index:07d}'
                arrays.update(sample_id=np.asarray(sample_id), sample_index=np.asarray(index),
                              split=np.asarray(split), config_sha256=np.asarray(config_hash))
                path = directory / 'samples' / f'{sample_id}.npz'
                np.savez_compressed(path, **arrays)
                rows.append(collection.entry_for(path, arrays))
                originals[path] = path.read_bytes()
            collection.write_json(directory / 'manifest.json', dict(format_version=1,
                status='complete', split=split, config_sha256=config_hash,
                target_samples=len(rows), samples=rows))
        with patch.object(collection, 'PROJECT', self.root):
            for name in ('subset-a', 'subset-b'):
                collection.create_training_subset(config, source,
                    self.root / 'datasets' / name, size=3, seed=20261115)
        selections = [json.loads((self.root / 'datasets' / name / 'selection_config.json').read_text())
                      for name in ('subset-a', 'subset-b')]
        self.assertEqual(selections[0]['selected_sample_ids'], selections[1]['selected_sample_ids'])
        for name in ('subset-a', 'subset-b'):
            subset = CarlaManifestDataset(self.root / 'datasets' / name / 'train')
            self.assertEqual(len(subset), 3)
            for sample in subset:
                self.assertTrue(torch.isfinite(sample['image']).all())
        for path, original in originals.items():
            self.assertEqual(path.read_bytes(), original)

    def test_verifying_missing_dataset_does_not_create_output(self):
        missing = self.root / 'does-not-exist'
        args = ['collect_pretraining.py', str(ROOT / 'av_rig_design/configs/carla_pretraining.yaml'),
                '--output', str(missing), '--verify']
        with patch.object(sys, 'argv', args), self.assertRaises(FileNotFoundError):
            collection.main()
        self.assertFalse(missing.exists())

    def test_training_entry_point_restores_model_optimizer_and_scheduler(self):
        class TinyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 1, 1)

            def forward(self, batch):
                return {'bev': self.conv(batch['image'])}

        class TinyData(pl.LightningDataModule):
            def train_dataloader(self):
                sample = dict(image=torch.ones(3, 4, 4), bev=torch.ones(1, 4, 4))
                return torch.utils.data.DataLoader([sample, sample], batch_size=1)

            def val_dataloader(self):
                return self.train_dataloader()

        def setup_tiny_experiment(cfg):
            loss = MultipleLoss(dict(focal=BinarySegmentationLoss(), focal_weight=1.0))
            metrics = MetricCollection(dict(iou=IoUMetric(label_indices=None)))
            model = ModelModule(TinyBackbone(), loss, metrics, dict(lr=1e-3),
                dict(max_lr=1e-3, total_steps=8, cycle_momentum=False), cfg=cfg)
            return model, TinyData(), None

        def run(uuid, steps):
            cfg = OmegaConf.create(dict(experiment=dict(save_dir=str(self.root / 'training'),
                uuid=uuid, project='test', seed=2022, logger='tensorboard',
                log_image_interval=1, checkpoint_interval=1,
                checkpoint_path='${experiment.save_dir}/${experiment.uuid}/checkpoints'),
                trainer=dict(gpus=0, max_epochs=3, max_steps=steps, num_sanity_val_steps=0,
                    enable_progress_bar=False, enable_model_summary=False, log_every_n_steps=1)))
            with patch.object(training, 'setup_experiment', side_effect=setup_tiny_experiment):
                training.main.__wrapped__(cfg)
            return torch.load(training.maybe_resume_training(cfg.experiment), map_location='cpu')

        run('resumed', 2)
        resumed = run('resumed', 4)
        uninterrupted = run('uninterrupted', 4)
        self.assertEqual(resumed['global_step'], 4)
        for actual, expected in zip(resumed['lr_schedulers'], uninterrupted['lr_schedulers']):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in expected.items():
                if callable(value):
                    # A deserialized bound method has a new owner, but must use the same function.
                    self.assertIs(actual[key].__func__, value.__func__)
                else:
                    self.assertEqual(actual[key], value)
        for key, value in uninterrupted['state_dict'].items():
            torch.testing.assert_close(resumed['state_dict'][key], value, rtol=0, atol=0)
        before, after = uninterrupted['optimizer_states'][0], resumed['optimizer_states'][0]
        self.assertEqual(before['param_groups'], after['param_groups'])
        for parameter, state in before['state'].items():
            for key, value in state.items():
                torch.testing.assert_close(after['state'][parameter][key], value, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
