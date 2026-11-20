"""Scope and integrity checks for an approved, single-capture lane amendment."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from av_rig_design.data_collection import admit_preserved, collector, lane_amendment


class LaneAmendmentTest(unittest.TestCase):
    def test_resolution_rejects_unreviewed_dossier_before_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'amendment_v2.json').write_text('{"status":"approved"}')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                lane_amendment.derive_amended_sample(root, root)

    def test_single_capture_marker_is_bound_to_every_replayed_array(self):
        marker = {'lane_review_amendment': {}}
        reference = {'sample_id': np.array(lane_amendment.SAMPLE_ID),
                     'image': np.array([23, 29], dtype=np.uint8)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(lane_amendment, 'derive_amended_sample', return_value=reference):
                lane_amendment.verify_review_binding(root, reference, marker)
                for changes in ({'sample_id': np.array('train-0013201')},
                                {'image': np.array([23, 30], dtype=np.uint8)},
                                {'image': reference['image'].astype(np.int32)}):
                    with self.subTest(changes=changes), self.assertRaises(ValueError):
                        lane_amendment.verify_review_binding(root, dict(reference, **changes), marker)

    def test_ordinary_rows_cannot_inherit_the_derived_region_without_its_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review_path = root / 'reviews/train/review.json'
            review_path.parent.mkdir(parents=True)
            mask_path = review_path.parent / 'ordinary.npy'
            ordinary = np.zeros((200, 200), dtype=bool)
            ordinary[2, 1] = True
            np.save(mask_path, ordinary)
            review_path.write_text(json.dumps({'approaches': {'anchor': {
                'path': mask_path.name, 'sha256': collector.checksum(mask_path)}}}))
            parent_hash = collector.checksum(review_path)
            metadata = {'lane_review_sha256': parent_hash, 'approach_id': 'anchor'}
            (root / lane_amendment.EVIDENCE_DIR).mkdir(parents=True)
            enlarged = ordinary.copy()
            enlarged[2, 2] = True
            with patch.object(lane_amendment, 'PARENT_SHA256', parent_hash):
                for sample_id in (lane_amendment.SAMPLE_ID, 'train-0013201'):
                    with self.subTest(sample_id=sample_id):
                        arrays = {'sample_id': np.array(sample_id), 'teacher_negative_valid': ordinary}
                        lane_amendment.verify_review_binding(root, arrays, metadata)
                        with self.assertRaises(ValueError):
                            lane_amendment.verify_review_binding(root, dict(arrays, teacher_negative_valid=enlarged), metadata)


    def test_each_approved_marker_uses_its_own_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            references = {
                'train-0013244': {'sample_id': np.array('train-0013244'),
                                  'lane_valid': np.array([True, False])},
                'train-0019503': {'sample_id': np.array('train-0019503'),
                                  'lane_valid': np.array([False, True])},
            }
            marker = {'lane_review_amendment': {}}
            with patch.dict(lane_amendment.APPROVALS, dict.fromkeys(references, {})), \
                    patch.object(lane_amendment, 'derive_amended_sample',
                                 side_effect=lambda root, *, sample_id: references[sample_id]) as derive:
                for sample_id, expected in references.items():
                    with self.subTest(sample_id=sample_id):
                        lane_amendment.verify_review_binding(root, expected, marker)
                        derive.assert_called_with(root, sample_id=sample_id)
                        transplanted = dict(expected, lane_valid=~expected['lane_valid'])
                        with self.assertRaisesRegex(ValueError, 'hash-bound replay'):
                            lane_amendment.verify_review_binding(root, transplanted, marker)

    def test_pinned_dossier_must_match_approved_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'amendment_v2.json'
            dossier = {'applicability': {'sample_id': 'train-0019503', 'carla_frame': 77436}}
            path.write_text(json.dumps(dossier))
            spec = dict(sample_id='train-0019503', frame=77436,
                        amendment_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            with patch.dict(lane_amendment.APPROVALS, {spec['sample_id']: spec}, clear=True):
                actual, review = lane_amendment.load_approval(path)
                self.assertEqual(actual, spec)
                self.assertEqual(review, dossier)
                spec['frame'] = 40895
                with self.assertRaisesRegex(ValueError, 'identity differs'):
                    lane_amendment.load_approval(path)
                spec['frame'] = 77436
                path.write_text(json.dumps({'applicability': {'sample_id': 'train-0013244',
                                                            'carla_frame': 40895}}))
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    lane_amendment.load_approval(path)


    def test_rejection_guard_uses_each_capture_frame_and_original_coverage(self):
        for spec in lane_amendment.APPROVALS.values():
            with self.subTest(sample=spec['sample_id']), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                episode = root / 'collection-logs/train-test/episode-test'
                episode.mkdir(parents=True)
                index = int(spec['sample_id'].split('-')[1])
                metadata = dict(scene_seed=index + 42, approach_id='anchor',
                                run_provenance=dict(managed_episode=str(episode), world_episode_id=7))
                blocker = dict(episode=str(episode),
                               message='Scientific, I/O, provenance or live-server failure')
                rejection = root / 'rejected' / f"{spec['sample_id']}-frame-{spec['frame']}"
                observed = dict(index=index, sample_id=spec['sample_id'], scene_seed=index + 42,
                                approach_id='anchor', admitted=index, status='rejected',
                                reason='lane_coverage_below_floor', stage='labels', error_stage='labels',
                                error_type='ValueError', fatal_for_recovery=True,
                                rejected_path=str(rejection),
                                coverage=dict(passes=False, total_valid_cells=spec['original_valid_cells']))
                records = {
                    'worker-exit.json': dict(returncode=1, native_died=False, observed=observed),
                    'clean-close.json': dict(world_episode_id=7, task_actor_ids=[], frozen_light_ids=[],
                                             synchronous_mode=False, fixed_delta_seconds=None),
                    'server-exit.json': dict(native_identity_after=None),
                }
                for name, value in records.items():
                    (episode / name).write_text(json.dumps(value))
                result = admit_preserved.rejection_evidence(root, blocker, metadata, index,
                                                           spec['sample_id'], spec)
                self.assertEqual(result['worker_exit_sha256'], collector.checksum(episode / 'worker-exit.json'))
                observed['coverage']['total_valid_cells'] += 1
                (episode / 'worker-exit.json').write_text(json.dumps(records['worker-exit.json']))
                with self.assertRaisesRegex(ValueError, 'saved lane-coverage rejection'):
                    admit_preserved.rejection_evidence(root, blocker, metadata, index, spec['sample_id'], spec)
