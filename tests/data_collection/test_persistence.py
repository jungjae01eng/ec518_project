"""Offline collection checks with temporary files and disconnected processes."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from av_rig_design.data_collection import collector
from av_rig_design.simulation.labels import lane_coverage
from tests.fixtures.collection import CollectionSamples, collection_catalog, collection_plan
from tests.fixtures.paths import PROJECT


class CollectionPersistenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_template = collection_plan()
        cls.catalog = collection_catalog()
        cls.samples = CollectionSamples()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = deepcopy(self.plan_template)
        self.plan['splits']['train']['target_samples'] = 3
        self.review_hash = 'fixture-review'

    def arrays(self, index):
        return self.samples.arrays(self.plan, self.catalog, 'train', index, self.review_hash)

    def sample_path(self, index):
        directory = self.root / 'train/samples'
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f'train-{index:07d}.npz'

    def write_sample(self, index, arrays=None):
        path = self.sample_path(index)
        with path.open('xb') as stream:
            np.savez_compressed(stream, **(self.arrays(index) if arrays is None else arrays))
            stream.flush()
            os.fsync(stream.fileno())
        return path

    def reopen(self):
        return collector.open_manifest(self.root, self.plan, 'train', self.catalog, False, self.review_hash)

    def wait_file(self, path, timeout=5.):
        deadline = time.monotonic() + timeout
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(path.exists(), f'Test-owned child did not create {path.name}')

    def test_complete_orphan_is_adopted_once_and_old_bytes_stay_unchanged(self):
        self.plan['splits']['train']['target_samples'] = 2
        old = self.write_sample(0)
        self.assertEqual(self.reopen()['status'], 'collecting')
        digest = collector.checksum(old)
        orphan = self.write_sample(1)
        orphan_digest = collector.checksum(orphan)
        recovered = self.reopen()
        self.assertEqual(self.reopen()['status'], 'complete')
        self.assertEqual([row['index'] for row in recovered['samples']], [0, 1])
        self.assertEqual(collector.checksum(old), digest)
        self.assertEqual(collector.checksum(orphan), orphan_digest)
        self.assertEqual(len(self.reopen()['samples']), 2)
        events = [json.loads(line) for line in (self.root / 'train/recovery-events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['sample_ids'], ['train-0000001'])

    def test_canonical_collection_preserves_admitted_historical_source_evidence(self):
        arrays = self.arrays(0)
        metadata = json.loads(str(arrays['metadata_json']))
        historical = {'collect_dataset.py': '1' * 64, 'collect_labels.py': '2' * 64,
                      'src/multitask_labels.py': '3' * 64, 'src/sim_nuscenes.py': '4' * 64,
                      'src/tools.py': '5' * 64}
        metadata['run_provenance'] = dict(source_sha256=historical)
        arrays['metadata_json'] = np.array(json.dumps(metadata))
        sample = self.write_sample(0, arrays)
        original = sample.read_bytes()
        manifest = self.reopen()
        self.assertEqual(len(manifest['samples']), 1)
        self.assertEqual(sample.read_bytes(), original)
        with np.load(sample, allow_pickle=False) as saved:
            retained = json.loads(str(saved['metadata_json']))['run_provenance']['source_sha256']
        self.assertEqual(retained, historical)
        self.assertEqual(manifest['samples'][0]['sha256'], collector.checksum(sample))
        self.assertEqual(collector.sample_scene(self.plan, self.catalog, 'train', 1)[1],
                         self.plan['scene_seed'] + 1)

    def test_partial_temporary_is_retained_and_not_admitted(self):
        self.write_sample(0)
        self.reopen()
        temporary = self.sample_path(1).with_suffix('.npz.partial.tmp')
        temporary.write_bytes(b'PK-incomplete')
        before = collector.sample_rig(self.plan, 'train', 1)
        recovered = self.reopen()
        self.assertEqual(len(recovered['samples']), 1)
        self.assertEqual(temporary.read_bytes(), b'PK-incomplete')
        self.assertEqual(recovered['samples'][-1]['index'] + 1, 1)
        after = collector.sample_rig(self.plan, 'train', 1)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertEqual(before[1], after[1])

    def test_incomplete_final_npz_fails_closed_and_is_retained(self):
        self.write_sample(0)
        self.reopen()
        manifest = self.root / 'train/manifest.json'
        before = manifest.read_bytes()
        bad = self.sample_path(1)
        bad.write_bytes(b'PK-incomplete')
        with self.assertRaises(Exception):
            self.reopen()
        self.assertEqual(bad.read_bytes(), b'PK-incomplete')
        self.assertEqual(manifest.read_bytes(), before)

    def test_structurally_valid_unknown_lane_orphan_is_not_adopted(self):
        self.write_sample(0)
        self.reopen()
        manifest = self.root / 'train/manifest.json'
        before = manifest.read_bytes()
        arrays = self.arrays(1)
        arrays['lane_bev'] = np.zeros((1, 200, 200), np.uint8)
        arrays['lane_valid'] = np.zeros((1, 200, 200), bool)
        metadata = json.loads(str(arrays['metadata_json']))
        metadata['lane_coverage'] = lane_coverage(arrays['lane_bev'], arrays['lane_valid'])
        arrays['metadata_json'] = np.array(json.dumps(metadata))
        orphan = self.write_sample(1, arrays)
        # General shape/frame validation passes; the existing coverage floor must not.
        collector.read_sample(orphan)
        digest = collector.checksum(orphan)
        with self.assertRaises(ValueError):
            self.reopen()
        self.assertEqual(collector.checksum(orphan), digest)
        self.assertEqual(manifest.read_bytes(), before)

    def test_orphan_filename_and_deterministic_identity_must_match(self):
        for field in ('sample_id', 'sample_index', 'scene_seed', 'rig'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                original = self.root
                self.root = Path(folder)
                try:
                    arrays = self.arrays(0)
                    if field == 'sample_id':
                        arrays[field] = np.array('train-0000001')
                    elif field == 'sample_index':
                        arrays[field] = np.int64(1)
                    elif field == 'scene_seed':
                        metadata = json.loads(str(arrays['metadata_json']))
                        metadata['scene_seed'] += 1
                        arrays['metadata_json'] = np.array(json.dumps(metadata))
                    else:
                        arrays['rig_configuration'] = arrays['rig_configuration'].copy()
                        arrays['rig_configuration'][0, 4] += .01
                    path = self.write_sample(0, arrays)
                    digest = collector.checksum(path)
                    with self.assertRaises(ValueError):
                        self.reopen()
                    self.assertEqual(collector.checksum(path), digest)
                finally:
                    self.root = original

    def test_gapped_prefix_and_changed_manifest_identity_fail_closed(self):
        self.write_sample(0)
        self.reopen()
        manifest = self.root / 'train/manifest.json'
        before = manifest.read_bytes()
        orphan = self.write_sample(2)
        with self.assertRaises(ValueError):
            self.reopen()
        self.assertEqual(manifest.read_bytes(), before)
        orphan.unlink()  # Only this test-owned fixture is removed.
        changed = json.loads(before)
        changed['samples'][0]['index'] = 1
        collector.write_json(manifest, changed)
        with self.assertRaises(ValueError):
            self.reopen()

    def test_existing_manifest_statistics_must_match_the_payload(self):
        self.write_sample(0)
        original = self.reopen()
        manifest = self.root / 'train/manifest.json'
        fields = ('camera_count', 'snapshot_frame', 'scene_seed', 'junction_id',
                  'signal_state', 'signal_required', 'lane_valid_cells', 'approach_id', 'split')
        for field in fields:
            with self.subTest(field=field):
                changed = deepcopy(original)
                value = changed['samples'][0][field]
                changed['samples'][0][field] = (not value if isinstance(value, bool)
                    else value + 1 if isinstance(value, int) else 'different')
                collector.write_json(manifest, changed)
                before = manifest.read_bytes()
                with self.assertRaises(ValueError):
                    self.reopen()
                self.assertEqual(manifest.read_bytes(), before)

    def test_atomic_commit_never_replaces_an_existing_sample(self):
        final = self.sample_path(0)
        final.write_bytes(b'old-valid-content')
        temporary = final.with_suffix('.tmp')
        temporary.write_bytes(b'new-content')
        with self.assertRaises(FileExistsError):
            collector.atomic_sample_commit(temporary, final)
        self.assertEqual(final.read_bytes(), b'old-valid-content')
        self.assertEqual(temporary.read_bytes(), b'new-content')
        target = self.sample_path(1)
        collector.atomic_sample_commit(temporary, target)
        self.assertEqual(target.read_bytes(), b'new-content')
        self.assertFalse(temporary.exists())

    def test_abrupt_worker_death_before_and_after_atomic_commit(self):
        code = '''
from pathlib import Path
import os,sys,time
sys.path.insert(0,sys.argv[1])
from av_rig_design.data_collection.collector import atomic_sample_commit
source,temporary,final,ready=map(Path,sys.argv[2:6])
payload=source.read_bytes()
with temporary.open('xb') as stream:
    stream.write(payload if sys.argv[6]=='committed' else payload[:len(payload)//2])
    stream.flush()
    os.fsync(stream.fileno())
if sys.argv[6]=='committed':
    atomic_sample_commit(temporary,final)
ready.write_text('ready')
time.sleep(30)
'''
        for stage in ('temporary', 'committed'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as folder:
                original = self.root
                self.root = Path(folder)
                self.plan['splits']['train']['target_samples'] = 2
                try:
                    old = self.write_sample(0)
                    self.reopen()
                    old_digest = collector.checksum(old)
                    source = self.root / 'fixture.npz'
                    with source.open('xb') as stream:
                        np.savez_compressed(stream, **self.arrays(1))
                    final = self.sample_path(1)
                    temporary = final.with_suffix('.pending.tmp')
                    ready = self.root / 'ready'
                    child = subprocess.Popen([sys.executable, '-B', '-c', code,
                        str(PROJECT), str(source), str(temporary),
                        str(final), str(ready), stage], start_new_session=True)
                    try:
                        self.wait_file(ready)
                        os.kill(child.pid, signal.SIGKILL)
                        child.wait(timeout=3.)
                    finally:
                        collector.stop_owned_process(child, grace=.1)
                    recovered = self.reopen()
                    self.assertEqual(collector.checksum(old), old_digest)
                    if stage == 'temporary':
                        self.assertEqual(len(recovered['samples']), 1)
                        self.assertTrue(temporary.exists())
                        self.assertFalse(final.exists())
                    else:
                        self.assertEqual(len(recovered['samples']), 2)
                        self.assertEqual(recovered['status'], 'complete')

                        self.assertEqual(collector.checksum(final), collector.checksum(source))
                        self.assertEqual(len(self.reopen()['samples']), 2)
                finally:
                    self.root = original


if __name__ == '__main__':
    unittest.main()
