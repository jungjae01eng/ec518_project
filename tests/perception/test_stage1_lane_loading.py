"""Two-task data loading and the new 25k native admission contract, without simulator use."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from omegaconf import OmegaConf

import av_rig_design
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset
from cross_view_transformer.data.data_module import DataModule
from tests.fixtures.paths import SOURCE

SPEC = importlib.util.spec_from_file_location('stage1_lane_native_train', SOURCE / 'cross_view_transformers/scripts/train.py')
NATIVE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NATIVE)


class Stage1LaneLoadingTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        # The lane-only payload deliberately has no signal fields.
        self.arrays = dict(image=np.zeros((1, 3, 224, 400), np.uint8),
                           intrinsics=np.eye(3, dtype=np.float32)[None],
                           extrinsics=np.eye(4, dtype=np.float32)[None],
                           bev=np.zeros((1, 200, 200), np.uint8),
                           lane_bev=np.zeros((1, 200, 200), np.uint8),
                           lane_valid=np.zeros((1, 200, 200), bool))
        self.arrays['lane_valid'][0, 2, 3] = True
        self.arrays['lane_bev'][0, 2, 3] = 1
        np.savez(self.root / 'sample.npz', **self.arrays)
        (self.root / 'manifest.json').write_text(json.dumps(dict(
            format_version=2, task='ec518_multitask', status='complete', split='train',
            samples=[dict(sample_id='train-0', path='sample.npz', camera_count=1)])))

    def test_lane_only_loader_preserves_mask_and_needs_no_signal(self):
        module = DataModule('carla_manifest', dict(dataset_dir=str(self.root), load_lane_targets=True),
                            dict(batch_size=1, num_workers=0))
        sample = module.get_split('train', loader=False)[0]
        self.assertEqual(set(sample), {'image', 'intrinsics', 'extrinsics', 'bev', 'view',
                                       'vehicle_bev', 'lane_bev', 'lane_valid'})
        self.assertEqual(int(sample['lane_valid'].sum()), 1)
        self.assertEqual(float(sample['lane_bev'].sum()), 1.)
        self.assertIs(sample['vehicle_bev'], sample['bev'])

    def test_vehicle_only_still_omits_auxiliary_targets(self):
        self.assertEqual(set(CarlaManifestDataset(self.root)[0]),
                         {'image', 'intrinsics', 'extrinsics', 'bev', 'view'})

    def test_lane_positive_in_unknown_cell_is_rejected(self):
        self.arrays['lane_bev'][0, 0, 0] = 1
        np.savez(self.root / 'sample.npz', **self.arrays)
        with self.assertRaisesRegex(ValueError, 'Invalid lane mask'):
            CarlaManifestDataset(self.root, load_lane_targets=True)[0]

    def test_multitask_loader_retains_signal_validation(self):
        self.arrays.update(signal_state=np.array(1, np.int64), signal_eligible=np.array(True, bool))
        np.savez(self.root / 'sample.npz', **self.arrays)
        sample = CarlaManifestDataset(self.root, load_multitask_targets=True)[0]
        self.assertEqual(int(sample['signal_state']), 1)
        self.assertIn('lane_valid', sample)

    def test_schedule_accounts_for_epoch_tail_and_allows_bounded_cpu_stop(self):
        cfg = OmegaConf.create(dict(trainer=dict(gpus=0, accelerator='cpu', max_epochs=2,
                                                accumulate_grad_batches=16, max_steps=3)))
        config = dict(data=dict(expected_task='ec518_multitask', load_lane_targets=True,
                                load_multitask_targets=False, require_complete=True,
                                expected_train_samples=25000, expected_val_samples=1500),
                      scheduler=dict(total_steps=3126))
        sources = dict(manifests={key: NATIVE._MULTITASK_MANIFESTS[key] for key in ('train', 'val')})
        loader = mock.MagicMock(batch_size=1, drop_last=False)
        loader.__len__.return_value = 25000
        with mock.patch.object(NATIVE, 'setup_data_module') as module:
            module.return_value.get_split.return_value = loader
            NATIVE._validate_vehicle_lane_schedule(cfg, config, sources)
            config['scheduler']['total_steps'] = 3125
            with self.assertRaisesRegex(ValueError, 'schedule'):
                NATIVE._validate_vehicle_lane_schedule(cfg, config, sources)
            sources['manifests']['val'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'pinned'):
                NATIVE._validate_vehicle_lane_schedule(cfg, config, sources)

    def test_source_guard_is_scoped_to_new_protocol(self):
        ordinary = dict(data={}, model={})
        self.assertNotIn('training_source_sha256', NATIVE._source_identity(ordinary))
        scoped = NATIVE._source_identity(dict(ordinary, protocol=NATIVE.VEHICLE_LANE_PROTOCOL))
        sources = scoped['training_source_sha256']
        self.assertIn('av_rig_design/cross_view_transformers/scripts/train.py', sources)
        self.assertIn('av_rig_design/perception/model.py', sources)
        self.assertTrue(all(len(digest) == 64 for digest in sources.values()))


if __name__ == '__main__':
    unittest.main()
