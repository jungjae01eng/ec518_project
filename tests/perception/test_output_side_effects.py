"""Legacy data reads and metrics must not emit debugging images."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
import torchvision

from cross_view_transformer.data import carla_dataset, tools
from tests.fixtures.process import run_python


class OutputSideEffectsTest(unittest.TestCase):
    def test_legacy_carla_item_returns_the_same_targets_without_debug_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'info.json').write_text(json.dumps(dict(boxes=[[]], scene_calib='fixture', cam_adjust={})))
            target = torch.zeros(1, 200, 200)
            image = torch.zeros(1, 3, 4, 4)
            fixture = SimpleNamespace(ixes=[(str(root), 0)], is_train=False, data_aug_conf={},
                random_angle=False, nusccalib={'fixture': {}}, pts_occlusion_filter=False,
                view=np.eye(3), get_image_data=Mock(return_value=dict(image=image, intrinsics=torch.eye(3)[None],
                                                     extrinsics=torch.eye(4)[None])),
                get_binimg=Mock(return_value=(target, [])))
            with patch.object(carla_dataset, 'choose_cams', return_value=['CAM_FRONT']), \
                    patch.object(carla_dataset.cv2, 'imwrite', side_effect=AssertionError('Unexpected debug image')):
                result = carla_dataset.CarlaBEV2.__getitem__(fixture, 0)
            self.assertIs(result['image'], image)
            self.assertIs(result['bev'], target)
            self.assertEqual({p.name for p in root.iterdir()}, {'info.json'})

    def test_legacy_iou_keeps_its_rotation_without_saving_pngs(self):
        predictions = torch.ones(1, 1, 200, 200)
        target = torch.ones_like(predictions, dtype=torch.bool)
        rotated = torchvision.transforms.functional.rotate(predictions > 0, -10., fill=0, center=(100, 0))
        expected_intersection = float((rotated & target).sum())
        expected_union = float((rotated | target).sum())
        with patch('PIL.Image.Image.save', side_effect=AssertionError('Unexpected metric image')):
            result = tools.get_batch_iou(predictions, target, 7)
        self.assertEqual(result, (expected_intersection, expected_union, expected_intersection / expected_union))

    def test_pm_diagnostic_refuses_a_dangling_output_symlink_before_loading_data(self):
        from av_rig_design.perception import diagnostics
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'absent'
            link = Path(directory) / 'output'
            link.symlink_to(target, target_is_directory=True)
            with patch.object(diagnostics, 'load_training_pilot', side_effect=AssertionError('No data loading')):
                with self.assertRaises(FileExistsError):
                    diagnostics.run_check(SimpleNamespace(output=link))
            self.assertFalse(target.exists())
            self.assertTrue(link.is_symlink())

    def test_codec_self_check_cleans_its_temporary_image(self):
        with tempfile.TemporaryDirectory() as directory:
            result = run_python(['-m', 'av_rig_design.cross_view_transformers.cross_view_transformer.data.common'], cwd=directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
