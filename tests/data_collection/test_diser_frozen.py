"""Frozen prefixes keep native acquisition provenance and independent payloads."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scripts.prepare_diser_frozen import freeze, verify
from av_rig_design.data_collection import diser_dataset as native


class FrozenDatasetTest(unittest.TestCase):
    def source(self, root):
        plan, steps = native.load_plan(native.AV_ROOT / 'configs/diser_random_six_collection_v2.yaml')
        spec = native.protocol(plan, True)
        root.mkdir()
        native.save_json(root / 'protocol.json', spec)
        manifest = native.split_manifest(spec, 'train', steps)
        for i in range(16):
            name = f'train-{i:07d}'
            directory = root / 'train' / 'trials' / f'trial-{i:06d}'
            directory.mkdir(parents=True)
            path = directory / (name + '.npz')
            np.savez(path, sample_id=name, split='train', config_sha256=manifest['config_sha256'],
                     sample_index=i, snapshot_frame=51, camera_names=native.CAMERA_NAMES,
                     rgb_frame_ids=np.full(6, 51))
            row = dict(index=i, sample_id=name, path=f'trials/trial-{i:06d}/{name}.npz',
                       trial_step=50, camera_count=6, camera_names=list(native.CAMERA_NAMES),
                       split='train', trial=i, scene_seed=42+i, snapshot_frame=51, sha256=native.checksum(path))
            native.save_json(directory/'trial.json', dict(trial=i, split='train', scene_seed=42+i,
                config_sha256=manifest['config_sha256'], samples=[row], cleanup=dict(completed=True,
                cleanup_errors=[], remaining_actor_ids=[], trial_start_frame=0, trial_ticks=150, trial_final_frame=150)))
            manifest['samples'].append(row)
        native.save_json(root/'train/manifest.json', manifest)
        return manifest

    def test_native_tuple_protocol_copy_verification_and_overwrite_refusal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'source', root/'frozen'
            original = self.source(source)
            freeze(source, output, 'train', 16)
            verify(output, 'train', 16)
            saved = json.loads((output/'train/manifest.json').read_text())
            self.assertEqual(saved, original)
            self.assertEqual(saved['target_samples'], 25000)
            self.assertEqual(saved['status'], 'collecting')
            for row in original['samples']:
                a, b = source/'train'/row['path'], output/'train'/row['path']
                self.assertEqual(a.read_bytes(), b.read_bytes())
                self.assertNotEqual(a.stat().st_ino, b.stat().st_ino)
            with self.assertRaises(FileExistsError):
                freeze(source, output, 'train', 16)
            with self.assertRaises(ValueError):
                verify(output, 'train', 17)
            target = output/'train'/original['samples'][0]['path']
            target.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verify(output, 'train', 16)
            self.assertEqual(native.checksum(source/'train'/original['samples'][0]['path']), original['samples'][0]['sha256'])

    def test_changed_protocol_and_insufficient_prefix_are_rejected_before_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'source', root/'frozen'
            self.source(source)
            with self.assertRaises(ValueError):
                freeze(source, output, 'train', 17)
            spec = native.read_json(source/'protocol.json')
            spec['plan']['fix_nnpcs'] = 3
            native.save_json(source/'protocol.json', spec)
            with self.assertRaises(ValueError):
                freeze(source, output, 'train', 16)
            self.assertFalse(output.exists())
