"""The reconstructed profile uses six real, synchronized views in ordinary scene batches."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from av_rig_design.data_collection.diser_annotations import OPTICAL_FROM_CARLA, RH_TO_CARLA
from av_rig_design.data_collection.six_view_format import CAMERA_NAMES, FORMAT_VERSION, TASK
from av_rig_design.perception import cvt
from av_rig_design.perception.diser_smoke import CONFIG, configuration, review_inputs
from av_rig_design.perception.losses import MultiTaskLoss
from cross_view_transformer.common import setup_data_module
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset


def fixture(root, split='train', count=1, edit=None, auxiliary=True, offset=0):
    part = root / split
    part.mkdir(exist_ok=True)
    config_hash = hashlib.sha256(b'synthetic six-view calibration').hexdigest()
    manifest = dict(format_version=FORMAT_VERSION, task=TASK, split=split, status='complete',
                    pilot=True, target_samples=count, config_sha256=config_hash,
                    camera_names=list(CAMERA_NAMES), samples=[])
    if offset:
        manifest['sample_index_offset'] = offset
    poses = np.repeat(np.eye(4)[None], 6, axis=0)
    poses[:, 1, 3] = np.arange(6)
    fovs = np.arange(80., 86.)
    focals = 200 / np.tan(np.radians(fovs) / 2)
    K = np.array([[[f, 0, 200], [0, f, 112], [0, 0, 1]] for f in focals], dtype=np.float32)
    E = (OPTICAL_FROM_CARLA @ np.linalg.inv(poses) @ RH_TO_CARLA).astype(np.float32)
    for i in range(count):
        index = offset + i
        name, frame = f'{split}-{index:07d}', 100 + i
        path = part / (name + '.npz')
        image = np.zeros((6, 3, 224, 400), dtype=np.uint8)
        image[:, 0, 0, 0] = i
        image[:, 1, 0, 0] = np.arange(6)
        bev = np.zeros((1, 200, 200), dtype=np.uint8)
        bev[0, 100, 100] = 1
        fields = dict(image=image, intrinsics=K, extrinsics=E, bev=bev, camera_names=np.asarray(CAMERA_NAMES),
                      camera_ego_poses_carla=poses, camera_fov_degrees=fovs, sample_id=np.array(name),
                      split=np.array(split), sample_index=np.int64(index), config_sha256=np.array(config_hash),
                      rgb_frame_ids=np.full(6, frame, np.int64), snapshot_frame=np.int64(frame))
        if auxiliary:
            fields.update(lane_bev=np.zeros_like(bev), lane_valid=np.zeros_like(bev, dtype=bool),
                          signal_state=np.int64(1 if i == 1 else -1), signal_eligible=np.bool_(i == 1),
                          metadata_json=np.array(json.dumps(dict(signal_visible=False))))
        if edit:
            edit(fields)
        np.savez_compressed(path, **fields)
        manifest['samples'].append(dict(sample_id=name, index=index, split=split, path=path.name,
                                        camera_count=6, camera_names=list(CAMERA_NAMES), snapshot_frame=frame,
                                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (part / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


class SixViewTrainingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)

    def test_b16_and_tail_retain_distinct_scenes_and_named_view_order(self):
        fixture(self.root, count=17, auxiliary=False)
        cfg = configuration(self.root, 1, 17, 1, 0)
        loader = setup_data_module(cfg).get_split('train', shuffle=False)
        self.assertIs(type(loader), torch.utils.data.DataLoader)
        batches = iter(loader)
        full = next(batches)
        self.assertEqual(tuple(full['image'].shape), (16, 6, 3, 224, 400))
        self.assertTrue(torch.equal(full['image'][:, 0, 0, 0, 0] * 255, torch.arange(16, dtype=torch.float32)))
        self.assertTrue(torch.equal(full['image'][0, :, 1, 0, 0] * 255, torch.arange(6, dtype=torch.float32)))
        self.assertEqual(len(loader), 2)
        self.assertAlmostEqual(next(batches)['image'][:, 0, 0, 0, 0].item(), 16 / 255.)
        with self.assertRaises(StopIteration):
            next(batches)
        self.assertEqual(set(full), {'image', 'intrinsics', 'extrinsics', 'bev', 'view'})

    def test_offset_manifest_loads_all_tasks_without_reindexing_samples(self):
        manifest = fixture(self.root, count=2, offset=25000)
        dataset = CarlaManifestDataset(self.root/'train', load_multitask_targets=True)
        self.assertEqual([s['sample_id'] for s in dataset.samples], ['train-0025000','train-0025001'])
        self.assertEqual(tuple(dataset[0]['image'].shape), (6,3,224,400))
        self.assertEqual(tuple(dataset[0]['bev'].shape), (1,200,200))
        self.assertIn('lane_bev', dataset[0])
        self.assertIn('lane_valid', dataset[0])
        self.assertEqual(int(dataset[1]['signal_state']), 1)
        path = self.root/'train/manifest.json'
        for offset in (-1, True, 0, '25000'):
            path.write_text(json.dumps(dict(manifest, sample_index_offset=offset)))
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                CarlaManifestDataset(self.root/'train')

    def test_stage2_preserves_inputs_and_existing_missing_or_invisible_supervision(self):
        fixture(self.root, count=2)
        fixture(self.root, 'val')
        cfg = configuration(self.root, 1, 2, 1, 0)
        result = review_inputs(cfg)
        self.assertEqual(result['train']['eligible_signals'], 1)
        self.assertEqual(result['val']['lane_valid_cells'], 0)
        loader = setup_data_module(configuration(self.root, 2, 2, 1, 0)).get_split('train')
        batch = next(iter(loader))
        predictions = dict(bev=torch.zeros_like(batch['bev'], requires_grad=True),
                           lane=torch.zeros_like(batch['lane_bev'], requires_grad=True),
                           signal=torch.zeros((2, 3), requires_grad=True))
        loss, parts = MultiTaskLoss()(predictions, batch)
        self.assertEqual(parts['lane'].item(), 0.)
        self.assertAlmostEqual(parts['signal'].item(), np.log(3), places=6)
        loss.backward()
        self.assertEqual(torch.count_nonzero(predictions['lane'].grad).item(), 0)
        self.assertEqual(torch.count_nonzero(predictions['signal'].grad[0]).item(), 0)
        self.assertEqual(torch.count_nonzero(predictions['signal'].grad[1]).item(), 3)

    def test_reject_camera_identity_frame_and_geometry_disagreement(self):
        for field, change in [('camera_names', lambda a: a[::-1]), ('rgb_frame_ids', lambda a: a - 1),
                              ('sample_index', lambda a: a + 1),
                              ('intrinsics', lambda a: a[::-1]), ('extrinsics', lambda a: a[::-1])]:
            with self.subTest(field=field):
                fixture(self.root, edit=lambda d: d.update({field: change(d[field])}))
                with self.assertRaises(ValueError):
                    CarlaManifestDataset(self.root / 'train')[0]
        manifest = fixture(self.root)
        manifest['samples'][0]['camera_count'] = 5
        (self.root / 'train/manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'manifest record'):
            CarlaManifestDataset(self.root / 'train')

    def test_reject_incomplete_cohort_changed_checksum_and_old_variable_camera_batch(self):
        manifest = fixture(self.root)
        fixture(self.root, 'val')
        cfg = configuration(self.root, 1, 1, 1, 0)
        cfg.data.expected_pilot = False
        with self.assertRaisesRegex(ValueError, 'scope'):
            setup_data_module(cfg).get_split('train')
        cfg.data.expected_pilot = True
        cfg.data.expected_train_samples = 16
        with self.assertRaisesRegex(ValueError, 'expected 16'):
            setup_data_module(cfg).get_split('train')
        cfg.data.expected_train_samples = 1
        with (self.root / 'train' / manifest['samples'][0]['path']).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            review_inputs(cfg)
        manifest.update(format_version=2, task='ec518_multitask')
        (self.root / 'train/manifest.json').write_text(json.dumps(manifest))
        cfg.data.expected_task = manifest['task']
        with self.assertRaisesRegex(ValueError, 'batch_size=1'):
            setup_data_module(cfg).get_split('train')

    def test_profiles_resolve_full_epochs_and_pilot_uses_a_single_horizon(self):
        with initialize_config_dir(config_dir=str(CONFIG)):
            for stage, updates in [(1, 62520), (2, 1563)]:
                cfg = compose(config_name='config', overrides=[f'+experiment=cvt_diser_six_stage{stage}_v1'])
                self.assertEqual((cfg.trainer.max_steps, cfg.scheduler.total_steps), (updates, updates))
                self.assertEqual((cfg.loader.batch_size, cfg.loader.num_workers), (16, 8))
                self.assertIsNone(cfg.data.test_dir)
                self.assertEqual((cfg.optimizer.lr, cfg.optimizer.weight_decay, cfg.scheduler.div_factor,
                                  cfg.scheduler.pct_start, cfg.experiment.seed), (.004, 1e-7, 10, .3, 2022))
        self.assertEqual(configuration(self.root, 1, 40, 20, 0).scheduler.total_steps, 120)

    def test_vehicle_initialization_requires_exact_donor_and_leaves_optimizer_fresh(self):
        network = torch.nn.Linear(3, 2)
        opt = torch.optim.AdamW(network.parameters())
        path = self.root / 'donor.ckpt'
        expected = {k: torch.full_like(v, 0.75) for k, v in network.state_dict().items()}
        torch.save(dict(state_dict={'backbone.' + k: v for k, v in expected.items()},
                        optimizer_states=['discarded']), path)
        with self.assertRaisesRegex(ValueError, 'reviewed nuScenes'):
            cvt.initialize_nuscenes_vehicle(network, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with mock.patch.object(cvt, 'NUSCENES_VEHICLE_SHA256', digest):
            cvt.initialize_nuscenes_vehicle(network, path)
        self.assertTrue(all(torch.equal(v, expected[k]) for k, v in network.state_dict().items()))
        self.assertEqual(len(opt.state), 0)

    def test_stage2_rejects_foreign_stage1_before_constructing_model(self):
        path = self.root / 'stage1.ckpt'
        sources = dict(initialization_checkpoint_sha256=cvt.NUSCENES_VEHICLE_SHA256,
                       manifests=dict(train='train-sha', val='val-sha'))
        cfg = dict(data=dict(expected_task=TASK, load_multitask_targets=False),
                   experiment=dict(native_resume_contract=dict(sources=sources)))
        torch.save(dict(global_step=1, hyper_parameters=cfg), path)
        with mock.patch.object(cvt, 'load_backbone') as build:
            with self.assertRaisesRegex(ValueError, 'six-view Stage 1'):
                cvt.build_multitask_from_stage1(path, expected_manifests=dict(train='other', val='val-sha'))
            with self.assertRaisesRegex(ValueError, 'original CVT architecture'):
                cvt.build_multitask_from_stage1(path, expected_manifests=sources['manifests'])
            build.assert_not_called()
