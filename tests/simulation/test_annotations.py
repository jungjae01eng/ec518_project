"""Canonical artifacts use repeated raw evidence, never a failed candidate cache."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from av_rig_design.simulation.annotations import prepare_canonical_annotations, CanonicalLaneTargets, GRID, _write_json, _verify_raw
from av_rig_design.simulation.provider import CarlaCaptureProvider
from av_rig_design.simulation.labels import build_lane_bev, build_vehicle_bev
from av_rig_design.simulation.contracts import validate_capture_case
from tests.fixtures import providers as fixtures
from tests.fixtures.paths import SOURCE


class FullRawCapture(fixtures.Capture):
    """Extend the existing no-RPC double with a reproducible overhead teacher."""

    def __init__(self):
        super().__init__()
        self.corrupt_after = None
        self.fresh_validity_drift = False

    def __call__(self, *args, **kwargs):
        raw = super().__call__(*args, **kwargs)
        frame, count = int(raw['snapshot_frame']), len(args[4])
        optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.], [1., 0., 0., 0.], [0., 0., 0., 1.]])
        handedness = np.diag([1., -1., 1., 1.])
        relative = np.stack([handedness @ np.linalg.inv(E) @ optical for E in raw['extrinsics']])
        # One known vehicle exercises the independent box projection and raster chain.
        boxes = np.array([[[8., 12., 12., 8., 8., 12., 12., 8.],
                           [2., 2., 4., 4., 2., 2., 4., 4.],
                           [0., 0., 0., 0., 2., 2., 2., 2.], [1.] * 8]])
        teacher_pose = np.array([[0., 0., 1., 0.], [0., 1., 0., 0.],
                                 [-1., 0., 0., 60.], [0., 0., 0., 1.]])
        K = np.array([[64., 0., 64.], [0., 64., 64.], [0., 0., 1.]])
        semantic = np.ones((128, 128), np.uint8)
        semantic[60:64, 65:67] = 24
        teacher = dict(semantic=semantic, depth_m=np.full((128, 128), 60., np.float32),
                       intrinsics=K, sensor_to_world=teacher_pose,
                       lane_negative_valid=kwargs['lane_negative_valid'], roadline_tag=24,
                       ground_z=0., depth_convention='optical_z', max_ground_error_m=.15,
                       frame=frame, rgb_frame=frame, semantic_frame=frame, depth_frame=frame)
        lane, valid, evidence = build_lane_bev(teacher, np.eye(4), GRID)
        raw.update(camera_ego_poses_carla=relative, camera_world_poses_carla=relative.copy(),
            vehicle_boxes_ego_carla=boxes, bev=build_vehicle_bev(boxes, GRID)[0],
            lane_bev=lane[0], lane_valid=valid[0],
            semantic_frame_ids=np.full(count, frame, np.int64), depth_frame_ids=np.full(count, frame, np.int64),
            teacher_frame=np.array(frame, np.int64), teacher_intrinsics=K,
            teacher_sensor_to_world=teacher_pose, teacher_semantic_ids=semantic,
            teacher_depth_m=teacher['depth_m'], teacher_negative_valid=teacher['lane_negative_valid'].copy(),
            teacher_rgb=np.zeros((128, 128, 3), np.uint8),
            camera_semantic_ids=np.zeros((count, 224, 400), np.uint8),
            camera_depth_m=np.full((count, 224, 400), 100., np.float32))
        raw['metadata'].update(scene_seed=args[5], roadline_tag=24, teacher_ground_z=0.,
            teacher_depth_convention='optical_z', max_ground_error_m=.15,
            lane_status='candidate_unverified', paint=evidence)
        if self.corrupt_after is not None and self.calls >= self.corrupt_after:
            raw['lane_valid'][0, 100, 100] = ~raw['lane_valid'][0, 100, 100]
        if self.fresh_validity_drift and count > 1:
            # A typed one-cell fresh observation difference leaves paint/geometry unchanged.
            row, column = np.argwhere(~raw['lane_valid'][0] & ~raw['lane_bev'][0].astype(bool))[0]
            raw['lane_valid'][0, row, column] = True
        return raw


class CanonicalAnnotationsTest(unittest.TestCase):
    def setUp(self):
        setup = fixtures.make_provider_fixture()
        self.plan, self.assets, self.panels, self.owner = setup.plan, setup.assets, setup.panels, setup.owner
        self.capture = FullRawCapture()
        self.provider = CarlaCaptureProvider(self.plan, self.assets, self.panels, self.owner,
            provenance={'offline_test': True}, capture_fn=self.capture)
        self.rig = [[0., 0., 1.5, 0., 0., 90.]]
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'annotation'

    def prepare(self):
        return prepare_canonical_annotations(self.provider, self.output, self.rig)

    def test_complete_repeated_artifact_has_verified_raw_lineage_and_normalized_hashes(self):
        manifest = self.prepare()
        self.assertEqual(self.capture.calls, 16)
        self.assertIs(self.provider.capture_fn, self.capture)
        loaded = CanonicalLaneTargets(manifest, expected_provenance=self.provider.provenance)
        self.assertEqual(loaded.contract['protocol'], 'canonical_static_lane_v1')
        self.assertEqual(loaded.contract['manifest_sha256'], hashlib.sha256(manifest.read_bytes()).hexdigest())
        self.assertEqual(set(loaded.contract['entries']), {'train:governed', 'train:absent',
                                                         'design_validation:governed', 'design_validation:absent'})
        self.assertEqual(len(loaded.manifest['raw_records']), 16)
        entry = loaded.contract['entries']['train:governed']
        self.assertEqual(entry['source_world_episode_id'], 31)
        self.assertEqual(entry['source_frame'], 101)
        self.assertEqual(np.asarray(entry['vehicle_boxes_ego_carla']).shape, (1, 4, 8))
        labels = loaded.targets_for('train:governed')
        self.assertEqual(labels['lane_bev'].shape, (1, 200, 200))
        self.assertEqual(labels['lane_bev'].dtype, np.uint8)
        self.assertEqual(labels['lane_valid'].dtype, bool)
        self.assertEqual(hashlib.sha256(labels['lane_bev'].astype(np.float32)[None].tobytes()).hexdigest(),
                         entry['target_sha256']['lane_bev'])
        labels['lane_valid'][:] = False
        self.assertTrue(loaded.targets_for('train:governed')['lane_valid'].any())
        proof = loaded.manifest['raw_records'][0]['verification']
        self.assertGreater(proof['projected_box_corners'], 0)
        self.assertEqual(proof['source_lane_status'], 'candidate_unverified')
        self.assertIn('not independent semantic-truth', loaded.manifest['build_provenance']['verification_scope'])
        source = SOURCE
        generator_hashes = loaded.manifest['build_provenance']['generator_sha256']
        for relative in ('simulation/annotations.py', 'simulation/provider.py',
                         'simulation/contracts.py', 'simulation/labels.py',
                         'simulation/carla.py', 'simulation/scene.py',
                         'simulation/vehicle_annotation.py', 'data_collection/capture.py',
                         'data_collection/collector.py',
                         'camera_design/space.py'):
            self.assertEqual(generator_hashes[relative],
                             hashlib.sha256((source / relative).read_bytes()).hexdigest())
        self.assertNotIn('canonical_annotations.py', generator_hashes)
        self.assertNotIn('carla_provider.py', generator_hashes)
        self.assertNotIn('collect_labels.py', generator_hashes)
        self.assertFalse(any(name.startswith('src/') for name in generator_hashes))

    def test_partial_failure_retains_raw_and_marker_and_restores_capture_callable(self):
        self.capture.corrupt_after = 6
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertIs(self.provider.capture_fn, self.capture)
        self.assertTrue((self.output / 'INCOMPLETE').exists())
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertEqual(len(manifest['raw_records']), 6)
        self.assertTrue((self.output / manifest['raw_records'][-1]['path']).is_file())
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            CanonicalLaneTargets(self.output)

    def test_json_dump_and_replace_failures_remove_only_the_owned_temporary(self):
        path = Path(self.temporary.name) / 'manifest.json'
        temporary = path.with_suffix('.json.tmp')
        for target in ('av_rig_design.simulation.annotations.json.dump', 'av_rig_design.simulation.annotations.Path.replace'):
            with self.subTest(target=target):
                error = OSError('deliberate manifest write failure')
                with patch(target, side_effect=error):
                    with self.assertRaises(OSError) as raised:
                        _write_json(path, {'status': 'incomplete'})
                self.assertIs(raised.exception, error)
                self.assertFalse(temporary.exists())
                self.assertFalse(path.exists())

    def test_json_cleanup_failure_preserves_the_original_error(self):
        path = Path(self.temporary.name) / 'manifest.json'
        error = OSError('original dump failure')
        with patch('av_rig_design.simulation.annotations.json.dump', side_effect=error), \
                patch('av_rig_design.simulation.annotations.Path.unlink', side_effect=PermissionError('cleanup denied')):
            with self.assertRaises(OSError) as raised:
                _write_json(path, {'status': 'incomplete'})
        self.assertIs(raised.exception, error)
        self.assertTrue(path.with_suffix('.json.tmp').exists())

    def test_preexisting_json_temporary_is_never_removed(self):
        path = Path(self.temporary.name) / 'manifest.json'
        temporary = path.with_suffix('.json.tmp')
        temporary.write_bytes(b'unrelated preparation')
        with self.assertRaises(FileExistsError):
            _write_json(path, {'status': 'incomplete'})
        self.assertEqual(temporary.read_bytes(), b'unrelated preparation')
        self.assertFalse(path.exists())

    def test_failure_manifest_error_does_not_hide_capture_error_or_remove_raw(self):
        error = RuntimeError('original capture failure')

        def capture(*args, **kwargs):
            if self.capture.calls == 5:
                raise error
            return self.capture(*args, **kwargs)

        def write_json(path, value):
            if 'error' in value:
                raise OSError('failure manifest write failed')
            return _write_json(path, value)

        self.provider.capture_fn = capture
        with patch('av_rig_design.simulation.annotations._write_json', side_effect=write_json):
            with self.assertRaises(RuntimeError) as raised:
                self.prepare()
        self.assertIs(raised.exception, error)
        self.assertIs(self.provider.capture_fn, capture)
        self.assertTrue((self.output / 'INCOMPLETE').exists())
        manifest = json.loads((self.output / 'manifest.json').read_text())
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertEqual(len(manifest['raw_records']), 5)
        self.assertTrue(all((self.output / row['path']).is_file() for row in manifest['raw_records']))

    def test_raw_frame_identity_requires_scalar_int64_without_truncation(self):
        spec = self.panels['train'][0]
        catalog = self.assets['train']['catalog']
        approach = next(row for row in catalog['approaches'] if row['approach_id'] == spec['approach_id'])
        mask = self.assets['train']['masks'][spec['approach_id']]
        client, _ = self.owner.client_for('train')
        raw = self.capture(client, self.plan, catalog, approach, self.rig, spec['scene_seed'],
                           spec['signal_state'], lane_negative_valid=mask, frame_observer=self.provider._observe)
        proof = _verify_raw(raw, raw['metadata'], spec, mask, self.rig)
        self.assertEqual(proof['frame'], 101)
        invalid = (np.array(101.9), np.array(101, np.int32), np.array([101], np.int64), np.array(True))
        for field in ('snapshot_frame', 'teacher_frame'):
            for value in invalid:
                with self.subTest(field=field, shape=value.shape, dtype=value.dtype):
                    changed = dict(raw, **{field: value})
                    with self.assertRaisesRegex(ValueError, 'scalar int64'):
                        _verify_raw(changed, changed['metadata'], spec, mask, self.rig)

    def test_previously_used_provider_is_not_an_annotation_preparation_fallback(self):
        self.provider.capture(self.rig, 'train')
        with self.assertRaisesRegex(ValueError, 'fresh strict'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_canonical_mode_and_occupied_output_are_rejected_before_capture(self):
        self.provider.canonical_contract = {'protocol': 'canonical_static_lane_v1'}
        with self.assertRaisesRegex(ValueError, 'fresh strict'):
            self.prepare()
        self.provider.canonical_contract = None
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(self.capture.calls, 0)

    def test_source_dataset_output_is_rejected(self):
        self.provider.provenance['dataset_root'] = self.temporary.name
        with self.assertRaisesRegex(ValueError, 'outside source datasets'):
            self.prepare()
        self.assertFalse(self.output.exists())

    def test_payload_corruption_and_wrong_base_provenance_fail_closed(self):
        manifest = self.prepare()
        with self.assertRaisesRegex(ValueError, 'base provider provenance'):
            CanonicalLaneTargets(manifest, expected_provenance={'wrong': True})
        data = json.loads(manifest.read_text())
        path = self.output / data['entries']['train:governed']['targets_path']
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            CanonicalLaneTargets(manifest)

    def test_raw_evidence_corruption_and_marker_block_loading(self):
        manifest = self.prepare()
        data = json.loads(manifest.read_text())
        path = self.output / data['raw_records'][0]['path']
        with path.open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'raw evidence checksum'):
            CanonicalLaneTargets(manifest)
        (self.output / 'INCOMPLETE').write_text('not admitted')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            CanonicalLaneTargets(manifest)

    def test_entry_content_corruption_and_path_escape_are_rejected(self):
        manifest = self.prepare()
        data = json.loads(manifest.read_text())
        data['entries']['train:governed']['source_frame'] += 1
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'content hash'):
            CanonicalLaneTargets(manifest)
        data = json.loads(manifest.read_text())
        data['raw_records'][0]['path'] = '../outside.npz'
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'escapes'):
            CanonicalLaneTargets(manifest)

    def test_real_loader_provider_and_pure_admission_keep_canonical_targets_fixed(self):
        manifest = self.prepare()
        capture = FullRawCapture()
        capture.calls = 100  # Current RGB frames differ from the annotation lineage.
        capture.fresh_validity_drift = True
        provider = CarlaCaptureProvider(self.plan, self.assets, self.panels, fixtures.Owner(),
            provenance={'offline_test': True}, capture_fn=capture, canonical_annotations=manifest)
        rig = self.rig + [[.2, .1, 1.6, -5., 180., 110.]]
        cases = provider.capture(rig, 'train')
        frozen = CanonicalLaneTargets(manifest).targets_for('train:governed')
        for case in cases:
            validate_capture_case(case, 'train', provider.partitions, provider.kind, rig,
                                  canonical_contract=provider.canonical_contract)
            lineage = case['metadata']['lane_annotation']
            self.assertEqual(lineage['contract_sha256'], provider.canonical_contract['manifest_sha256'])
            self.assertNotEqual(lineage['source_frame'], case['metadata']['snapshot_frame'])
        self.assertTrue(np.array_equal(cases[0]['targets']['lane_valid'][0], frozen['lane_valid']))
        self.assertEqual(int(cases[0]['targets']['lane_valid'].sum()), int(frozen['lane_valid'].sum()))
        self.assertTrue(cases[0]['targets']['signal_eligible'].item())
        self.assertFalse(cases[-1]['targets']['signal_eligible'].item())
        audit = cases[0]['metadata']['fresh_lane_teacher']
        self.assertEqual(audit['lane_valid']['changed_cells'], 1)
        self.assertEqual(audit['lane_bev']['changed_cells'], 0)
        self.assertEqual(audit['lane_valid']['frame'], cases[0]['metadata']['snapshot_frame'])
        self.assertNotEqual(audit['lane_valid']['sha256'],
                            provider.canonical_contract['entries']['train:governed']['target_sha256']['lane_valid'])

    def test_default_fresh_provider_still_rejects_the_same_one_cell_drift(self):
        self.provider.capture(self.rig, 'train')
        self.capture.fresh_validity_drift = True
        with self.assertRaisesRegex(ValueError, 'changed_masks=.*lane_valid'):
            self.provider.capture(self.rig * 2, 'train')


if __name__ == '__main__':
    unittest.main()
