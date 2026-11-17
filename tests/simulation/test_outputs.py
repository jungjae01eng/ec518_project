"""Legacy export paths tested with synthetic data and no simulator connection."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image
from pyquaternion import Quaternion

from tests.fixtures.paths import SOURCE
from av_rig_design.simulation import visualization, vehicle_annotation

# Import the historical client dependency without requiring a server or map assets.
with mock.patch.dict(os.environ, CARLAPATH=str(SOURCE)):
    from av_rig_design.simulation import calibration


class FakeImage:
    frame, width, height = 12, 4, 2
    raw_data = bytearray(np.zeros((height, width, 4), dtype=np.uint8).tobytes())

    def save_to_disk(self, path, converter):
        Path(path).write_bytes(b'synthetic camera image')

    def convert(self, converter):
        pass


class SimulationOutputsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ec518-geometry-outputs-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        self.caller = self.root / 'caller'
        self.caller.mkdir()
        os.chdir(self.caller)
        connection = mock.patch.object(vehicle_annotation.carla, 'Client',
                                       side_effect=AssertionError('No CARLA connection allowed'))
        connection.start()
        self.addCleanup(connection.stop)

    def calibration_inputs(self):
        counts, calib = self.root / 'counts.json', self.root / 'calibration.json'
        counts.write_text(json.dumps({'1': 2, '3': 1}))
        calib.write_text(json.dumps({'scene': {'CAM_FRONT': {'fov': 90, 'yaw': 0}}}))
        return counts, calib

    def test_visualization_reserves_one_run_and_preserves_capture_inputs(self):
        captures = self.root / 'captures'
        episode = captures / '0'
        episode.mkdir(parents=True)
        calib = {cam: dict(trans=[0, 0, 0], fov=90, yaw=0) for cam in visualization.CAMORDER}
        adjustments = {cam: dict(fov=0, yaw=0) for cam in visualization.CAMORDER}
        calib_path = self.root / 'calib.json'
        calib_path.write_text(json.dumps({'scene': calib}))
        (episode / 'info.json').write_text(json.dumps(dict(scene_calib='scene', cam_adjust=adjustments,
                                                         boxes=[[], []])))
        for step in range(2):
            for camera in range(6):
                Image.new('RGB', (4, 4)).save(episode / f'{step:04}_{camera:02}.jpg')
        before = {path: path.read_bytes() for path in captures.rglob('*') if path.is_file()}
        output = self.root / 'diagnostics' / '20261116_120000_capture-visualization'
        with mock.patch.object(visualization, 'default_output', return_value=output) as choose, \
                mock.patch.object(visualization.plt, 'savefig',
                                  side_effect=lambda path: Path(path).write_bytes(b'plot')) as save:
            visualization.visualize(captures, calib_path, height=4, width=4)
        choose.assert_called_once_with('diagnostics', 'capture-visualization')
        self.assertEqual([call.args[0] for call in save.call_args_list],
                         [output / 'test00000_000.jpg', output / 'test00000_001.jpg'])
        self.assertEqual(before, {path: path.read_bytes() for path in captures.rglob('*') if path.is_file()})
        with self.assertRaises(FileExistsError):
            visualization.visualize(captures, calib_path, output_dir=output)
        with self.assertRaisesRegex(ValueError, 'outside'):
            visualization.visualize(captures, calib_path, output_dir=captures / 'plots')
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_calibration_exports_require_explicit_unoccupied_destinations_before_reading_data(self):
        existing = self.root / 'existing.json'
        existing.write_bytes(b'reference must survive')
        alias = self.root / 'alias.json'
        alias.symlink_to(existing)
        broken = self.root / 'broken.json'
        broken.symlink_to(self.root / 'absent.json')
        with mock.patch.object(calibration, 'NuScenes') as dataset:
            for export in (calibration.scrape_calib, calibration.scrape_ncars):
                for missing in (None, '', ' '):
                    with self.subTest(export=export.__name__, missing=missing), self.assertRaisesRegex(ValueError, 'outname'):
                        export('mini', outname=missing)
                for occupied in (existing, alias, broken):
                    with self.subTest(export=export.__name__, occupied=occupied), self.assertRaises(FileExistsError):
                        export('mini', outname=occupied)
            dataset.assert_not_called()
        self.assertEqual(existing.read_bytes(), b'reference must survive')
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_calibration_and_count_exports_preserve_extraction_values(self):
        rotation = Quaternion(matrix=np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])).elements.tolist()
        records = {
            ('scene', 'scene-token'): dict(name='scene'),
            ('sample_data', 'image-token'): dict(calibrated_sensor_token='sensor-token'),
            ('calibrated_sensor', 'sensor-token'): dict(camera_intrinsic=[[500, 0, 500], [0, 500, 250], [0, 0, 1]],
                rotation=rotation, translation=[1, 2, 3]),
            ('sample_annotation', 'car'): dict(category_name='vehicle.car'),
            ('sample_annotation', 'person'): dict(category_name='human.pedestrian'),
        }
        sample = dict(scene_token='scene-token', data={'CAM_FRONT': 'image-token'}, anns=['car', 'person'])
        dataset = SimpleNamespace(version='v1.0-mini', sample=[sample], get=lambda table, token: records[table, token])
        output = self.root / 'exports'
        with mock.patch.object(calibration, 'NuScenes', return_value=dataset), \
                mock.patch.object(calibration, 'get_scenes', return_value=['scene']):
            calibration.scrape_calib('mini', outname=output / 'rig.json', width=1000)
            calibration.scrape_ncars('mini', outname=output / 'counts.json')
        rig = json.loads((output / 'rig.json').read_text())['scene']['CAM_FRONT']
        self.assertTrue(np.allclose(rig['trans'], [1, -2, 3]))
        self.assertAlmostEqual(rig['fov'], 90.)
        self.assertAlmostEqual(rig['yaw'], 0.)
        self.assertEqual(json.loads((output / 'counts.json').read_text()), {'1': 1})
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_histogram_uses_one_fresh_default_run_or_an_explicit_image(self):
        counts, calib = self.calibration_inputs()
        output = self.root / 'diagnostics' / '20261116_120000_calibration-histogram'
        with mock.patch.object(calibration, 'default_output', return_value=output) as choose:
            calibration.plot_ncardist(counts, calib)
            choose.assert_called_once_with('diagnostics', 'calibration-histogram')
            with self.assertRaises(FileExistsError):
                calibration.plot_ncardist(counts, calib)
        self.assertTrue((output / 'ncarhist.jpg').read_bytes().startswith(b'\xff\xd8'))
        explicit = self.root / 'explicit' / 'histogram.png'
        calibration.plot_ncardist(counts, calib, explicit)
        before = explicit.read_bytes()
        self.assertTrue(before.startswith(b'\x89PNG'))
        with self.assertRaises(FileExistsError):
            calibration.plot_ncardist(counts, calib, explicit)
        self.assertEqual(explicit.read_bytes(), before)
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_map_copy_honors_source_destination_and_preserves_episode_distribution(self):
        source, output = self.root / 'mounted captures', self.root / 'raw export'
        expected = [(0, 3), (1, 3), (2, 4), (3, 4), (4, 5), (5, 5)]
        for index, town in expected:
            episode = source / f'carlasim{town}' / str(index)
            episode.mkdir(parents=True)
            (episode / 'info.json').write_text(json.dumps(dict(index=index, town=town)))
        (source / 'carlasim3/0/info-link.json').symlink_to('info.json')
        with self.assertRaisesRegex(ValueError, 'outf'):
            visualization.copy_map_data(3, totalfnum=6, source_root=source)
        visualization.copy_map_data(3, output, totalfnum=6, source_root=source)
        self.assertEqual(sorted(path.name for path in output.iterdir()), [f'{i}_{town}' for i, town in expected])
        self.assertTrue((output / '0_3/info-link.json').is_symlink())
        self.assertEqual((output / '0_3/info-link.json').readlink(), Path('info.json'))
        for index, town in expected:
            self.assertEqual((output / f'{index}_{town}' / 'info.json').read_bytes(),
                             (source / f'carlasim{town}' / str(index) / 'info.json').read_bytes())
        with self.assertRaises(FileExistsError):
            visualization.copy_map_data(3, output, totalfnum=6, source_root=source)
        with self.assertRaisesRegex(ValueError, 'outside'):
            visualization.copy_map_data(3, source / 'export', totalfnum=6, source_root=source)
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_frame_exports_require_roots_and_preserve_annotation_payloads(self):
        image, boxes = FakeImage(), [np.array([[0, 0], [2, 2]])]
        for root in (None, '', ' '):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, 'path'):
                vehicle_annotation.save_output(image, boxes, path=root)
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, 'data_path'):
                vehicle_annotation.save2darknet(boxes, [2], image, data_path=root)
        for output_format, suffix in (('json', 'txt'), ('pickle', 'pkl')):
            output = self.root / output_format
            vehicle_annotation.save_output(image, boxes, vehicle_class=[2], old_bboxes=boxes,
                old_vehicle_class=[1], path=output, save_patched=True, add_data={'frame': 12}, out_format=output_format)
            self.assertEqual(json.loads((output / 'out_bbox' / ('000012.' + suffix)).read_text()),
                dict(bboxes=[[[0, 0], [2, 2]]], vehicle_class=[2], removed_bboxes=[[[0, 0], [2, 2]]],
                     removed_vehicle_class=[1], others={'frame': 12}))
            self.assertTrue((output / 'out_rgb' / '000012.png').is_file())
            self.assertTrue((output / 'out_rgb_bbox' / '000012.png').is_file())
        self.assertEqual(list(self.caller.iterdir()), [])

    def test_darknet_export_keeps_frame_names_labels_and_train_list_under_one_root(self):
        output = self.root / 'darknet'
        boxes = [np.array([[0, 0], [2, 2]])]
        for prefix in ('../escape', '/absolute', 'bad/prefix', 'bad\\prefix'):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'prefix'):
                vehicle_annotation.save2darknet(boxes, [2], FakeImage(), data_path=output, customName=prefix)
        self.assertFalse(output.exists())
        vehicle_annotation.save2darknet(boxes, [2], FakeImage(), data_path=output, save_train=True, customName='case')
        frame = output / 'data' / 'obj' / 'case_000012.jpg'
        self.assertTrue(frame.is_file())
        self.assertEqual(frame.with_suffix('.txt').read_text(), '2 0.25 0.5 0.5 1.0 \n')
        self.assertEqual((output / 'data' / 'train.txt').read_text(), str(frame) + '\n')
        self.assertEqual(list(self.caller.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
