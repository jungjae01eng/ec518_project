"""Checked evaluation sidecars must stay separate from perception inputs."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'av_rig_design/cross_view_transformers'))
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset


class ManifestMetadataTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.metadata = dict(
            split='val', sample_id='val-0000000', map_name='Town05_Opt',
            map_fingerprint='a' * 64, junction_id=53, approach_id='53:4:0:-1', scene_seed=1000042,
            frame=10, image_frame=10, snapshot_frame=10, label_frame=10, signal_frame=10,
            rgb_frame_ids=[10, 10], signal_association=dict(status='unique'),
            signal_presence=True, signal_presence_valid=True, signal_visible=False,
            actual_signal_state='Red',
            signal_visibility=[self.invisible_view(), self.invisible_view()])
        self.arrays = dict(
            sample_id=np.array('val-0000000'), split=np.array('val'),
            image=np.zeros((2, 3, 224, 400), np.uint8),
            intrinsics=np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0),
            extrinsics=np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0),
            bev=np.zeros((1, 200, 200), np.uint8),
            lane_bev=np.zeros((1, 200, 200), np.uint8),
            lane_valid=np.ones((1, 200, 200), bool),
            rig_configuration=np.tile([0., 0., 1.5, 0., 0., 90.], (2, 1)),
            rgb_frame_ids=np.array([10, 10], np.int64), snapshot_frame=np.array(10, np.int64),
            signal_state=np.array(0, np.int64), signal_eligible=np.array(True, bool))
        self.record = dict(sample_id='val-0000000', split='val', path='sample.npz', camera_count=2,
                           junction_id=53, approach_id='53:4:0:-1', scene_seed=1000042,
                           snapshot_frame=10, signal_state=0, signal_required=True)
        self.manifest = dict(format_version=2, task='ec518_multitask', status='complete',
                             split='val', samples=[self.record])
        self.write_fixture()

    @staticmethod
    def invisible_view():
        return dict(visible=False, visibility_valid=True, in_fov=False,
                    projection_valid=True, occlusion_checked=False)

    def write_fixture(self):
        """Refresh fixture payload/checksum together unless a test deliberately corrupts it."""
        np.savez_compressed(self.root / 'sample.npz', **self.arrays,
                            metadata_json=np.array(json.dumps(self.metadata)))
        self.record['sha256'] = hashlib.sha256((self.root / 'sample.npz').read_bytes()).hexdigest()
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))

    def dataset(self):
        return CarlaManifestDataset(self.root, load_multitask_targets=True)

    def test_verified_identity_hashes_and_rig_stay_out_of_model_sample(self):
        dataset = self.dataset()
        sidecar = dataset.metadata(0)
        self.assertEqual(sidecar['manifest_sha256'], hashlib.sha256(
            (self.root / 'manifest.json').read_bytes()).hexdigest())
        self.assertEqual(sidecar['sample_sha256'], self.record['sha256'])
        self.assertIs(sidecar['sample_checksum_verified'], True)
        self.assertEqual(sidecar['rig_configuration'], self.arrays['rig_configuration'].tolist())
        self.assertIs(sidecar['signal_eligible'], True)
        self.assertIs(sidecar['signal_visible'], False)
        self.assertEqual(set(dataset[0]), {'image', 'intrinsics', 'extrinsics', 'bev', 'view',
                                         'vehicle_bev', 'lane_bev', 'lane_valid', 'signal_state',
                                         'signal_eligible'})
        # Returned dicts are fresh JSON objects, not retained mutable admission state.
        sidecar['signal_visibility'][0]['visible'] = True
        self.assertIs(dataset.metadata(0)['signal_visibility'][0]['visible'], False)

    def test_unknown_visibility_does_not_remove_signal_eligibility(self):
        self.metadata['signal_visibility'][0].update(visible=None, visibility_valid=False,
                                                    in_fov=True, occlusion_checked=True)
        self.metadata['signal_visible'] = None
        self.write_fixture()
        result = self.dataset().metadata(0)
        self.assertIsNone(result['signal_visible'])
        self.assertIs(result['signal_eligible'], True)

    def test_invalid_projection_cannot_claim_known_field_of_view(self):
        view = self.metadata['signal_visibility'][0]
        view.update(visible=None, visibility_valid=False,
                    projection_valid=False, occlusion_checked=False)
        self.metadata['signal_visible'] = None
        for in_fov in (False, True):
            with self.subTest(in_fov=in_fov):
                view['in_fov'] = in_fov
                self.write_fixture()
                with self.assertRaisesRegex(ValueError, 'visibility value and evidence'):
                    self.dataset().metadata(0)

    def test_unknown_projection_keeps_governing_signal_eligible(self):
        self.metadata['signal_visibility'][0].update(
            visible=None, visibility_valid=False, in_fov=None,
            projection_valid=False, occlusion_checked=False)
        self.metadata['signal_visible'] = None
        self.write_fixture()
        result = self.dataset().metadata(0)
        self.assertIsNone(result['signal_visibility'][0]['in_fov'])
        self.assertIsNone(result['signal_visible'])
        self.assertIs(result['signal_eligible'], True)
        self.assertEqual(result['signal_state'], 0)

    def test_verified_invisible_governing_signal_stays_eligible(self):
        for in_fov, occlusion_checked in ((False, False), (True, True)):
            with self.subTest(in_fov=in_fov, occlusion_checked=occlusion_checked):
                for view in self.metadata['signal_visibility']:
                    view.update(in_fov=in_fov, occlusion_checked=occlusion_checked)
                self.write_fixture()
                result = self.dataset().metadata(0)
                self.assertIs(result['signal_visible'], False)
                self.assertIs(result['signal_eligible'], True)
                self.assertEqual(result['signal_state'], 0)

    def test_confirmed_absence_remains_ineligible(self):
        self.metadata.update(signal_association=dict(status='absent'), signal_presence=False,
                             signal_visible=None, actual_signal_state=None)
        for view in self.metadata['signal_visibility']:
            view.update(visible=None, visibility_valid=False)
        self.arrays.update(signal_state=np.array(-1, np.int64), signal_eligible=np.array(False, bool))
        self.record.update(signal_state=-1, signal_required=False)
        self.write_fixture()
        result = self.dataset().metadata(0)
        self.assertIs(result['signal_eligible'], False)
        self.assertEqual(result['signal_state'], -1)

    def test_checksum_failure_precedes_metadata_admission(self):
        with (self.root / 'sample.npz').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.dataset().metadata(0)
        result = self.dataset().metadata(0, verify_checksum=False)
        self.assertIs(result['sample_checksum_verified'], False)

    def test_v1_cannot_claim_three_task_evaluation_metadata(self):
        self.manifest.update(format_version=1)
        self.manifest.pop('task')
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'version 2'):
            self.dataset().metadata(0)

    def test_partition_and_case_mismatches_fail(self):
        for key, value in [('split', 'train'), ('sample_id', 'train-0000000'),
                           ('junction_id', 54), ('approach_id', 'different'), ('scene_seed', 7),
                           ('map_fingerprint', ''), ('map_name', '')]:
            original = self.metadata[key]
            with self.subTest(field=key):
                self.metadata[key] = value
                self.write_fixture()
                with self.assertRaises(ValueError):
                    self.dataset().metadata(0)
            self.metadata[key] = original

    def test_visibility_aggregate_and_evidence_fail_closed(self):
        changes = [dict(visible=True), dict(visible=1), dict(visibility_valid=1),
                   dict(visible=None), dict(projection_valid=False), dict(in_fov=True),
                   dict(occlusion_checked=0)]
        for change in changes:
            with self.subTest(change=change):
                self.metadata['signal_visibility'][0] = dict(self.invisible_view(), **change)
                self.write_fixture()
                with self.assertRaises(ValueError):
                    self.dataset().metadata(0)
        self.metadata['signal_visibility'][0] = self.invisible_view()
        self.metadata['signal_visible'] = 0
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'Rig visibility'):
            self.dataset().metadata(0)

    def test_wrong_view_count_or_non_boolean_eligibility_fails(self):
        self.metadata['signal_visibility'].pop()
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'every saved camera'):
            self.dataset().metadata(0)
        self.metadata['signal_visibility'].append(self.invisible_view())
        self.arrays['signal_eligible'] = np.array(1, np.int64)
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'scalar int64/bool'):
            self.dataset().metadata(0)

    def test_frame_and_rig_mismatches_fail(self):
        self.arrays['rgb_frame_ids'][1] = 9
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'frame IDs'):
            self.dataset().metadata(0)
        self.arrays['rgb_frame_ids'][1] = 10
        self.arrays['rig_configuration'][0, 0] = np.nan
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'finite recorded camera rigs'):
            self.dataset().metadata(0)

    def test_checksum_flag_and_path_are_explicit(self):
        with self.assertRaisesRegex(ValueError, 'boolean'):
            self.dataset().metadata(0, verify_checksum=1)
        self.record['path'] = '../outside.npz'
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, 'within its manifest'):
            self.dataset().metadata(0)


if __name__ == '__main__':
    unittest.main()
