"""Integrity boundaries for deriving signal labels from a frozen capture manifest."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from av_rig_design.data_collection.diser_signal_overlay import _derive_row, _publish, write_overlay


class SignalOverlayTests(unittest.TestCase):
    def test_mismatched_source_is_rejected_before_map_or_output(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {'carla': object()}):
            base = Path(temp)
            dataset = base / 'reference'
            split = dataset / 'train'
            split.mkdir(parents=True)
            (dataset / 'protocol.json').write_bytes(b'{}')
            (split / 'manifest.json').write_bytes(b'{}')
            valid = hashlib.sha256(b'{}').hexdigest()
            wrong = '0' * 64
            output = base / 'derived' / 'labels.json'

            for protocol, manifest, name in ((wrong, valid, 'protocol.json'), (valid, wrong, 'manifest.json')):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'SHA-256 mismatch.*' + name):
                    write_overlay(dataset, base / 'map.xodr', output,
                                  protocol_sha256=protocol, manifest_sha256=manifest)
            with self.assertRaisesRegex(ValueError, 'outside the source dataset'):
                write_overlay(dataset, base / 'map.xodr', split / 'labels.json',
                              protocol_sha256=valid, manifest_sha256=valid)

            (split / 'scene.npz').write_bytes(b'changed sample')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch.*scene.npz'):
                _derive_row(split, {'path': 'scene.npz', 'sha256': wrong}, valid, valid, None)
            self.assertFalse(output.parent.exists())
            self.assertFalse((split / 'labels.json').exists())

    def test_publication_is_idempotent_and_refuses_conflicting_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'derived' / 'labels.json'
            _publish(path, b'original')
            inode = path.stat().st_ino
            _publish(path, b'original')
            with self.assertRaises(FileExistsError):
                _publish(path, b'changed')
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), b'original')
            self.assertEqual(list(path.parent.iterdir()), [path])
