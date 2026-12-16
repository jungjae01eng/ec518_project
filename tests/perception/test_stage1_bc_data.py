"""B+C identity, camera slicing and acknowledged-cursor recovery regressions."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

import av_rig_design
from cross_view_transformer.data import stage1_bc as bc
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset
from tests.perception.test_diser_six_training import fixture


class BatchScheduleTest(unittest.TestCase):
    def test_full_40_epoch_schedule_has_each_scene_once_and_balanced_camera_counts(self):
        sampler = bc.CameraBatchSampler()
        camera_batches = Counter()
        total = 0
        for epoch in range(40):
            sampler.set_epoch(epoch)
            batches = list(sampler)
            self.assertEqual(len(batches), 1875)
            indices = [key[0] for batch in batches for key in batch]
            self.assertEqual(sorted(indices), list(range(30000)))
            for batch in batches:
                self.assertEqual(len(batch), 16)
                self.assertEqual({key[1] for key in batch}, {epoch})
                self.assertEqual(len({key[2] for key in batch}), 1)
                camera_batches[batch[0][2]] += 1
            total += len(indices)
        self.assertEqual(total, 1200000)
        self.assertEqual(camera_batches, {k: 12500 for k in range(1, 7)})

    def test_mid_epoch_restore_ignores_prefetch_and_matches_exact_remaining_keys(self):
        uninterrupted = list(bc.CameraBatchSampler(epoch=7))
        sampler = bc.CameraBatchSampler(epoch=7)
        iterator = iter(sampler)
        for _ in range(18):
            next(iterator)  # workers may fetch beyond the 12 acknowledged updates
        sampler.set_progress(7, 12)
        state = sampler.state_dict()
        restored = bc.CameraBatchSampler()
        restored.load_state_dict(state)
        self.assertEqual(list(restored), uninterrupted[12:])
        self.assertEqual(sampler.next_batch, 12)
        self.assertEqual(len(restored), 1863)

    def test_resume_rejects_a_different_seed_or_budget(self):
        state = bc.CameraBatchSampler().state_dict()
        for field in ('seed', 'epochs', 'size', 'batch_size'):
            changed = dict(state)
            changed[field] += 1
            with self.assertRaisesRegex(ValueError, 'resume identity'):
                bc.CameraBatchSampler().load_state_dict(changed)
        with self.assertRaisesRegex(ValueError, 'resume identity'):
            bc.CameraBatchSampler().load_state_dict(dict(state, size=30000.0))

    def test_subset_and_sampler_do_not_consume_global_rng(self):
        random.seed(51)
        np.random.seed(51)
        torch.manual_seed(51)
        before = (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())
        list(bc.CameraBatchSampler(size=96))
        for k in range(1, 7):
            self.assertEqual(bc.camera_indices(42, 3, k), bc.camera_indices(42, 3, k))
        self.assertEqual(random.getstate(), before[0])
        self.assertTrue(np.array_equal(np.random.get_state()[1], before[1][1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), before[2]))

    def test_subset_draws_change_across_scenes_and_epochs_and_val_is_fixed(self):
        self.assertGreater(len({bc.camera_indices(i, 0, 3) for i in range(30)}), 1)
        self.assertGreater(len({bc.camera_indices(9, epoch, 3) for epoch in range(30)}), 1)
        self.assertEqual(bc.camera_indices(9, 0, 6), tuple(range(6)))
        with self.assertRaisesRegex(ValueError, 'Validation camera subsets'):
            bc.camera_indices(9, 1, 3, validation=True)

    def test_invalid_batches_and_cursor_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'complete physical batches'):
            bc.CameraBatchSampler(size=30001)
        with self.assertRaisesRegex(ValueError, 'cursor'):
            bc.CameraBatchSampler(start_batch=1876)
        for value in (True, 30000.0):
            with self.assertRaisesRegex(ValueError, 'complete physical batches'):
                bc.CameraBatchSampler(size=value)

    def test_terminal_cursor_serializes_and_has_no_batches(self):
        sampler = bc.CameraBatchSampler(epoch=40)
        self.assertEqual(list(sampler), [])
        self.assertEqual(len(sampler), 0)
        other = bc.CameraBatchSampler()
        other.load_state_dict(sampler.state_dict())
        self.assertEqual(other.state_dict(), sampler.state_dict())


class CombinedIdentityTest(unittest.TestCase):
    def children(self):
        rows = [dict(sample_id=f'train-{index:07d}', scene_seed=42 + index,
                     sha256=hashlib.sha256(str(index).encode()).hexdigest()) for index in range(30000)]
        return [SimpleNamespace(root=Path('/tmp/B/train'), samples=rows[:25000]),
                SimpleNamespace(root=Path('/tmp/C/train'), samples=rows[25000:])]

    def test_exact_union_and_c_global_local_indices(self):
        with mock.patch.object(bc, '_admit_split', side_effect=self.children()) as admit:
            dataset = bc.BCTrainDataset('/tmp/B/train', '/tmp/C/train', verify_payloads=False)
        self.assertEqual(len(dataset), 30000)
        self.assertEqual(admit.call_args_list[1].args[3], 25000)
        with mock.patch.object(bc, '_load_subset', return_value={}) as load:
            dataset[25007, 3, 2]
        self.assertEqual(load.call_args.args[1:5], (7, 25007, 3, 2))
        self.assertEqual(load.call_args.args[-1], 'C')

    def test_overlap_is_rejected_even_with_different_directory_names(self):
        for field in ('sample_id', 'scene_seed', 'sha256'):
            children = self.children()
            children[1].samples[0][field] = children[0].samples[0][field]
            with mock.patch.object(bc, '_admit_split', side_effect=children):
                with self.assertRaisesRegex(ValueError, f'duplicate {field}'):
                    bc.BCTrainDataset('/tmp/B/train', '/tmp/C/train', verify_payloads=False)

    def test_bounded_native_decode_covers_both_sources_and_rejects_target_changes(self):
        dataset = object.__new__(bc.BCTrainDataset)

        def sample(self, key):
            index, epoch, cameras = key
            target = torch.zeros(1, 200, 200)
            return dict(image=torch.zeros(cameras, 3, 224, 400),
                        intrinsics=torch.eye(3).repeat(cameras, 1, 1),
                        extrinsics=torch.eye(4).repeat(cameras, 1, 1),
                        vehicle_bev=target, lane_bev=target.clone(), lane_valid=target.bool(),
                        global_index=index, local_index=index if index < 25000 else index - 25000,
                        source_dataset='B' if index < 25000 else 'C', sample_id=f'train-{index:07d}',
                        sample_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
                        selected_camera_indices=torch.arange(cameras))

        with mock.patch.object(bc.BCTrainDataset, 'verify_identity'), \
                mock.patch.object(bc.BCTrainDataset, '__getitem__', sample):
            result = dataset.qualify_decoding()
        self.assertEqual(result['records_per_source'], {'B': 16, 'C': 16})
        self.assertEqual(result['decoded_subsets'], 192)
        self.assertIn(25000, [row['global_index'] for row in result['records']])
        self.assertEqual(result['physical_batches'], 12)

        def changed(self, key):
            value = sample(self, key)
            if key[2] == 2:
                value['lane_bev'][0, 0, 0] = 1
            return value

        with mock.patch.object(bc.BCTrainDataset, 'verify_identity'), \
                mock.patch.object(bc.BCTrainDataset, '__getitem__', changed):
            with self.assertRaisesRegex(ValueError, 'subset changed'):
                dataset.qualify_decoding()


class NativeSubsetTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        manifest = fixture(self.root, count=2)
        manifest.update(pilot=False, map_name='Town03_Opt')
        for index, row in enumerate(manifest['samples']):
            row.update(trial=index, trial_step=50, scene_seed=42 + index)
        self.path = self.root / 'train' / 'manifest.json'
        self.path.write_text(json.dumps(manifest))
        self.manifest = manifest
        self.native = bc._admit_split(self.root / 'train', 'train', 2, 0,
                                      manifest['config_sha256'], bc.file_sha256(self.path))

    def test_all_camera_counts_slice_rgb_k_e_together_and_keep_targets(self):
        original = self.native[0]
        for count in range(1, 7):
            sample = bc._load_subset(self.native, 0, 0, 3, count, 2022, False, 'B')
            indices = list(bc.camera_indices(0, 3, count))
            for key in ('image', 'intrinsics', 'extrinsics'):
                self.assertTrue(torch.equal(sample[key], original[key][indices]))
            for key in ('bev', 'vehicle_bev', 'lane_bev', 'lane_valid', 'view'):
                self.assertTrue(torch.equal(sample[key], original[key]))
            self.assertEqual(sample['selected_camera_indices'].tolist(), indices)
            self.assertEqual(sample['image'].shape, (count, 3, 224, 400))

    def test_payload_corruption_is_rejected_before_decoding(self):
        payload = self.root / 'train' / self.manifest['samples'][0]['path']
        with payload.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'Payload checksum'):
            bc._load_subset(self.native, 0, 0, 0, 1, 2022, False, 'B')

    def test_manifest_hash_and_acquisition_identity_are_strict(self):
        with self.assertRaisesRegex(ValueError, 'Pinned train manifest'):
            bc._admit_split(self.root / 'train', 'train', 2, 0,
                            self.manifest['config_sha256'], '0' * 64)
        changed = dict(self.manifest)
        changed['samples'][0]['scene_seed'] = 999
        self.path.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'Global/local sample identity'):
            bc._admit_split(self.root / 'train', 'train', 2, 0, self.manifest['config_sha256'])

    def test_production_reader_does_not_admit_fixture_or_10k_prefix(self):
        with self.assertRaisesRegex(ValueError, 'Pinned train manifest'):
            bc.BCTrainDataset(self.root / 'train', self.root / 'train', verify_payloads=False)

    def test_symlink_and_path_escape_rejected(self):
        row = dict(self.manifest['samples'][0])
        row['path'] = '../outside.npz'
        with self.assertRaisesRegex(ValueError, 'inside its dataset'):
            bc._payload_path(self.root / 'train', row)
        link = self.root / 'train' / 'linked.npz'
        link.symlink_to(self.root / 'train' / self.manifest['samples'][0]['path'])
        row['path'] = 'linked.npz'
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            bc._payload_path(self.root / 'train', row)

    def test_offset_child_uses_original_payload_identity(self):
        second = self.root / 'C'
        second.mkdir()
        manifest = fixture(second, count=1, offset=25000)
        native = CarlaManifestDataset(second / 'train', load_lane_targets=True)
        # Low-level subset loading preserves native C identities without any file rewrite.
        native.samples[0]['scene_seed'] = 25042
        sample = bc._load_subset(native, 0, 25000, 2, 3, 2022, False, 'C')
        self.assertEqual(sample['global_index'], 25000)
        self.assertEqual(sample['local_index'], 0)
        self.assertEqual(sample['sample_id'], 'train-0025000')

    def test_validation_parent_mutation_is_rejected(self):
        view = object.__new__(bc.NativeValidationDataset)
        view.native = self.native
        view.receipt_sha256 = None
        view.identity = dict(manifest_sha256=bc.file_sha256(self.path))
        view.verify_identity()
        self.path.write_text(self.path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'parent manifest changed'):
            view.verify_identity()

    def test_mixed_camera_tensors_cannot_be_padded_silently(self):
        samples = [bc._load_subset(self.native, i, i, 0, i + 1, 2022, False, 'B') for i in range(2)]
        with self.assertRaises(RuntimeError):
            torch.utils.data.default_collate(samples)

    def test_completed_validation_requires_a_verified_manifest_identity(self):
        with self.assertRaisesRegex(ValueError, 'independently verified manifest'):
            bc.NativeValidationDataset(self.root / 'train')

    def test_snapshot_view_retains_manifest_and_rejects_modified_receipt(self):
        original = self.path.read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        destination = self.root / 'snapshot'
        # The mocked native admission is intentionally tiny; production callers
        # must still pass the pinned 1189-record admission arguments below.
        with mock.patch.object(bc, 'VAL1189_MANIFEST', digest), \
                mock.patch.object(bc, '_admit_split', return_value=self.native) as admit:
            bc.create_validation_snapshot(self.root / 'train', destination)
            self.assertEqual(admit.call_args.args[1:4], ('val', 1189, 0))
            self.assertEqual(self.path.read_bytes(), original)
            self.assertEqual((destination / 'manifest.json').read_bytes(), original)
            view = bc.NativeValidationDataset(destination)
            receipt = json.loads((destination / 'frozen.json').read_text())
            receipt['count'] = 1500
            (destination / 'frozen.json').write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, 'snapshot identity changed'):
                view.verify_identity()


if __name__ == '__main__':
    unittest.main()
