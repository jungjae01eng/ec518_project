"""Offline file and process recovery checks; no CARLA, models or GPU jobs."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
CLEAN_WORLD = dict(world_episode_id=123, frame=10, task_actor_ids=[], frozen_light_ids=[],
    synchronous_mode=False, fixed_delta_seconds=None, map_name='Carla/Maps/Town03_Opt')
sys.path.insert(0, str(PROJECT / 'av_rig_design'))
import collect_dataset as collector
from src.multitask_labels import build_lane_bev, dataset_signal_visibility, lane_coverage
import test_multitask_labels as geometry_fixtures


def mount_pose(configuration):
    """Build a roll-zero CARLA mount: metres and pitch/yaw in degrees."""
    x, y, z, pitch, yaw, _ = configuration
    p, q = np.radians([pitch, yaw])
    cp, sp, cq, sq = np.cos(p), np.sin(p), np.cos(q), np.sin(q)
    pose = np.eye(4)
    pose[:3, :3] = [[cp*cq, -sq, -sp*cq], [cp*sq, cq, -sp*sq], [sp, 0., cp]]
    pose[:3, 3] = [x, y, z]
    return pose


class CollectionRecoveryTest(unittest.TestCase):
    """Use temporary datasets and real NPZ validation at each admission boundary."""

    @classmethod
    def setUpClass(cls):
        cls.plan_template = yaml.safe_load((PROJECT / 'av_rig_design/configs/multitask_dataset.yaml').read_text())
        cls.catalog = dict(approaches=[
            dict(approach_id='controlled', junction_id=1, status='unique'),
            dict(approach_id='uncontrolled', junction_id=2, status='absent'),
        ])
        annotation = geometry_fixtures.teacher()
        annotation.update(depth_m=annotation['depth_m'].astype(np.float32),
                          frame=10, rgb_frame=10, semantic_frame=10, depth_frame=10,
                          lane_negative_valid=np.ones((200, 200), bool))
        cls.annotation = annotation
        cls.lane, cls.valid, _ = build_lane_bev(annotation, np.eye(4),
            dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.))

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = deepcopy(self.plan_template)
        self.plan['splits']['train']['target_samples'] = 3
        self.review_hash = 'fixture-review'

    def arrays(self, index):
        """Wrap the existing geometry fixture with the real deterministic sampler."""
        approach, seed, phase = collector.sample_scene(self.plan, self.catalog, 'train', index)
        rig, rig_metadata = collector.sample_rig(self.plan, 'train', index)
        count = len(rig)
        arrays = geometry_fixtures.MulticameraDatasetGeometryTest.dataset_sample(count)
        poses = np.array([mount_pose(configuration) for configuration in rig])
        optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                            [1., 0., 0., 0.], [0., 0., 0., 1.]])
        extrinsics = optical @ np.linalg.inv(poses) @ np.diag([1., -1., 1., 1.])
        focal = 400 / (2 * np.tan(np.radians(rig[:, 5]) / 2))
        intrinsic = np.zeros((count, 3, 3), np.float32)
        intrinsic[:, 0, 0] = intrinsic[:, 1, 1] = focal
        intrinsic[:, :2, 2] = [200., 112.]
        intrinsic[:, 2, 2] = 1.
        annotation = self.annotation
        arrays.update(intrinsics=intrinsic, extrinsics=extrinsics.astype(np.float32),
            camera_ego_poses_carla=poses, camera_world_poses_carla=poses.copy(),
            rig_configuration=rig, lane_bev=self.lane[0], lane_valid=self.valid[0],
            teacher_semantic_ids=annotation['semantic'], teacher_depth_m=annotation['depth_m'],
            teacher_intrinsics=annotation['intrinsics'], teacher_sensor_to_world=annotation['sensor_to_world'],
            teacher_negative_valid=annotation['lane_negative_valid'],
            camera_semantic_ids=np.zeros((count, 224, 400), np.uint8),
            camera_depth_m=np.ones((count, 224, 400), np.float32),
            semantic_frame_ids=np.full(count, 10, np.int64), depth_frame_ids=np.full(count, 10, np.int64),
            npc_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            static_vehicle_boxes_world_carla=np.empty((0, 8, 3)), static_vehicle_boxes_ego_carla=np.empty((0, 4, 8)),
            sample_id=np.array(f'train-{index:07d}'), sample_index=np.int64(index), split=np.array('train'),
            config_sha256=np.array(collector.content_hash(self.plan)),
            signal_state=np.int64(phase), signal_eligible=np.bool_(phase >= 0))
        views = [dataset_signal_visibility([], K, E, np.eye(4), semantic, depth, 7,
                    signal_present=phase >= 0) for K, E, semantic, depth in
                 zip(intrinsic, extrinsics, arrays['camera_semantic_ids'], arrays['camera_depth_m'])]
        metadata = dict(task='ec518_multitask', data_format_version=2, pilot=False,
            catalog_sha256=collector.content_hash(self.catalog), lane_review_sha256=self.review_hash,
            vehicle_label_scope=self.plan['vehicle_label_scope'], static_vehicle_components=[],
            frame=10, image_frame=10, snapshot_frame=10, label_frame=10, signal_frame=10, lane_source_frame=10,
            scene_seed=seed, approach_id=approach['approach_id'], junction_id=approach['junction_id'],
            signal_association=dict(status=approach['status']), signal_presence=phase >= 0,
            signal_presence_valid=True, signal_visibility=views,
            signal_visible=collector.visibility_any([view['visible'] for view in views]),
            signal_any_in_fov=collector.visibility_any([view['in_fov'] for view in views]),
            governing_signal_boxes_world_carla=[], traffic_light_semantic_tag=7,
            actual_signal_state=('Red', 'Yellow', 'Green')[phase] if phase >= 0 else None,
            teacher_ground_z=0., roadline_tag=24, teacher_depth_convention='optical_z', max_ground_error_m=.15,
            lane_coverage=lane_coverage(arrays['lane_bev'], arrays['lane_valid']),
            cleanup=dict(completed=True, remaining_actor_ids=[], cleanup_errors=[]), **rig_metadata)
        arrays['metadata_json'] = np.array(json.dumps(metadata))
        return arrays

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

    def test_complete_orphan_is_adopted_once_and_old_bytes_stay_unchanged(self):
        old = self.write_sample(0)
        self.reopen()
        digest = collector.checksum(old)
        orphan = self.write_sample(1)
        orphan_digest = collector.checksum(orphan)
        recovered = self.reopen()
        self.assertEqual([row['index'] for row in recovered['samples']], [0, 1])
        self.assertEqual(collector.checksum(old), digest)
        self.assertEqual(collector.checksum(orphan), orphan_digest)
        self.assertEqual(len(self.reopen()['samples']), 2)
        events = [json.loads(line) for line in (self.root / 'train/recovery-events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['sample_ids'], ['train-0000001'])

    def test_last_orphan_updates_manifest_complete_status(self):
        self.plan['splits']['train']['target_samples'] = 2
        self.write_sample(0)
        self.assertEqual(self.reopen()['status'], 'collecting')
        self.write_sample(1)
        self.assertEqual(self.reopen()['status'], 'complete')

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

    def test_native_retry_budget_survives_state_reload(self):
        state = dict(total_native_failures=0, controlled_terminations=0, per_index={})
        path = self.root / 'retry-state.json'
        self.assertTrue(collector.record_native_failure(state, 2501))
        collector.write_json(path, state)
        state = json.loads(path.read_text())
        self.assertTrue(collector.record_native_failure(state, 2501, controlled=True))
        self.assertFalse(collector.record_native_failure(state, 2501))
        self.assertEqual(state['per_index']['2501'], 3)
        self.assertEqual(state['controlled_terminations'], 1)
        self.assertTrue(collector.record_native_failure(state, 2502))
        self.assertFalse(collector.record_native_failure(state, 2503))
        self.assertEqual(state['total_native_failures'], 5)

    def test_completed_orphan_does_not_charge_an_unadmitted_index(self):
        state = dict(total_native_failures=0, controlled_terminations=0, per_index={})
        self.assertTrue(collector.record_native_failure(state, None))
        self.assertEqual(state['total_native_failures'], 1)
        self.assertEqual(state['per_index'], {})

    def test_scientific_and_io_errors_win_over_native_death_classification(self):
        cases = [
            (dict(status='rejected', error="KeyboardInterrupt('SIGTERM')", error_stage='capture'), True),
            (dict(fatal_for_recovery=True, error="KeyboardInterrupt('SIGTERM')"), True),
            (dict(error="ValueError('Lane coverage')", error_stage='capture'), True),
            (dict(error="OSError('Disk full')", error_stage='save'), True),
            (dict(error="ValueError('Changed provenance')", error_stage='validate'), True),
            (dict(error="RuntimeError('Unknown capture defect')", error_stage='capture'), True),
            (dict(error="RuntimeError('RPC time-out of 30000ms while waiting for the simulator')",
                  cleanup=dict(primary_error="ValueError('Calibration')"), error_stage='capture'), True),
            (dict(error="TimeoutError('No RGB callback for simulation frame 10')", error_stage='capture'), False),
            (dict(error="KeyboardInterrupt('SIGTERM')", error_stage='save'), False),
        ]
        for status, expected in cases:
            with self.subTest(status=status):
                self.assertEqual(collector.worker_failure_is_fatal(status), expected)

    def test_inherited_worker_context_does_not_unlock_its_live_manager(self):
        code = '''
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from collect_dataset import writer_lease
with writer_lease(Path(sys.argv[2]),int(sys.argv[3])):
    pass
'''
        with collector.writer_lease(self.root) as descriptor:
            child = subprocess.run([sys.executable, '-B', '-c', code,
                str(PROJECT / 'av_rig_design'), str(self.root), str(descriptor)],
                pass_fds=(descriptor,), capture_output=True, text=True, timeout=5.)
            self.assertEqual(child.returncode, 0, child.stderr)
            with self.assertRaises(RuntimeError):
                with collector.writer_lease(self.root):
                    pass

    def test_abrupt_worker_death_before_and_after_atomic_commit(self):
        code = '''
from pathlib import Path
import os,sys,time
sys.path.insert(0,sys.argv[1])
from collect_dataset import atomic_sample_commit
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
                        str(PROJECT / 'av_rig_design'), str(source), str(temporary),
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

    def managed_arguments(self):
        return SimpleNamespace(pilot=False, catalog=False, approach_ids=None,
            managed_batch_size=1, managed_retries=2, managed_log_dir=self.root / 'manager-logs',
            split='train', config=PROJECT / 'av_rig_design/configs/multitask_dataset.yaml',
            review=self.root / 'review.json', managed_gdb=False, limit=1)

    def check_fatal_worker_error(self, native_dead, error_type, stage, rejected=False):
        catalog_path = self.root / 'catalogs/train.json'
        catalog_path.parent.mkdir()
        collector.write_json(catalog_path, self.catalog)
        server = Mock(pid=50001, returncode=None)
        server.poll.side_effect = lambda: server.returncode
        worker = Mock(pid=50002, returncode=1)
        worker.poll.return_value = 1
        worker.wait.return_value = 1

        def start(args, plan, episode):
            collector.write_json(episode / 'native-start.json', dict(pid=server.pid, start_ticks=1))
            return server

        def failed_worker(command, **kwargs):
            progress = Path(command[command.index('--managed-status') + 1])
            collector.write_json(progress, dict(index=0,
                status='rejected' if rejected else 'failed', error=f"{error_type}('Scientific or I/O failure')",
                error_type=error_type, error_stage=stage))
            if native_dead:
                server.returncode = -signal.SIGSEGV
            return worker

        with patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
             patch.object(collector, 'managed_resources', return_value={}), \
             patch.object(collector, 'managed_world_status', return_value=CLEAN_WORLD), \
             patch.object(collector, 'start_owned_server', side_effect=start) as launch, \
             patch.object(collector.subprocess, 'Popen', side_effect=failed_worker), \
             patch.object(collector, 'stop_owned_process'), \
             patch.object(collector, 'stop_owned_server'), \
             patch.object(collector, 'process_identity', side_effect=lambda pid:
                dict(pid=pid, start_ticks=1, state='S') if server.returncode is None else None), \
             patch.object(collector, 'record_native_failure', wraps=collector.record_native_failure) as retry:
            with self.assertRaisesRegex(RuntimeError, 'automatic retry prohibited'):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
        self.assertEqual(launch.call_count, 1)
        if not native_dead:
            retry.assert_not_called()
        state = json.loads((self.root / 'managed-recovery-state.json').read_text())
        self.assertTrue(state['blocked_reason'])

    def test_scientific_worker_error_never_retries_even_if_native_also_dies(self):
        cases = [(False, 'ValueError', 'capture', False),
                 (True, 'ValueError', 'capture', False),
                 (True, 'OSError', 'save', False),
                 (True, 'ValueError', 'validate', False),
                 (True, 'ValueError', 'quality', True)]
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                original = self.root
                self.root = Path(folder)
                try:
                    self.check_fatal_worker_error(*case)
                finally:
                    self.root = original

    def run_native_failure_case(self, durable_before_death=False):
        catalog_path = self.root / 'catalogs/train.json'
        catalog_path.parent.mkdir()
        collector.write_json(catalog_path, self.catalog)
        servers, workers, scheduled = [], [], []

        def start(args, plan, episode):
            if workers:
                self.assertGreaterEqual(workers[-1].wait.call_count, 1)
            server = Mock(pid=51000 + len(servers), returncode=None)
            server.poll.side_effect = lambda: server.returncode
            servers.append(server)
            collector.write_json(episode / 'native-start.json', dict(pid=server.pid, start_ticks=1))
            return server

        def worker_process(command, **kwargs):
            progress = Path(command[command.index('--managed-status') + 1])
            index = json.loads((progress.parent / 'worker-command.json').read_text())['initial_index']
            approach, seed, phase = collector.sample_scene(self.plan, self.catalog, 'train', index)
            rig, _ = collector.sample_rig(self.plan, 'train', index)
            scheduled.append((index, seed, phase, approach['approach_id'], rig.copy()))
            collector.write_json(progress, dict(index=index, status='capturing'))
            worker = Mock(pid=52000 + len(workers), returncode=None if not workers else 0)
            worker.poll.side_effect = lambda: worker.returncode
            worker.wait.side_effect = lambda: worker.returncode
            if not workers:
                if durable_before_death:
                    self.write_sample(index)
                servers[-1].returncode = -signal.SIGSEGV
            else:
                self.write_sample(index)
            workers.append(worker)
            return worker

        def stop(process, grace=5.):
            if process.returncode is None:
                process.returncode = -signal.SIGTERM
            process.wait()
            return process.returncode

        with patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
             patch.object(collector, 'managed_resources', return_value={}), \
             patch.object(collector, 'managed_world_status', return_value=CLEAN_WORLD), \
             patch.object(collector, 'start_owned_server', side_effect=start), \
             patch.object(collector.subprocess, 'Popen', side_effect=worker_process), \
             patch.object(collector, 'stop_owned_process', side_effect=stop), \
             patch.object(collector, 'stop_owned_server', side_effect=lambda process, episode: stop(process)), \
             patch.object(collector, 'process_identity', side_effect=lambda pid:
                next((dict(pid=pid, start_ticks=1, state='S') for server in servers
                      if server.pid == pid and server.returncode is None), None)), \
             patch.object(collector, 'sleep'):
            result = collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
        self.assertEqual(result['samples'], 1)
        state = json.loads((self.root / 'managed-recovery-state.json').read_text())
        return scheduled, state

    def test_observed_native_death_joins_worker_and_retries_same_case(self):
        scheduled, state = self.run_native_failure_case()
        self.assertEqual(len(scheduled), 2)
        self.assertEqual(scheduled[0][:4], scheduled[1][:4])
        self.assertEqual(scheduled[0][0], 0)
        np.testing.assert_array_equal(scheduled[0][4], scheduled[1][4])
        self.assertEqual(state['per_index'], {'0': 1})
        self.assertEqual(len(self.reopen()['samples']), 1)

    def test_committed_orphan_is_recovered_before_failure_index_is_charged(self):
        scheduled, state = self.run_native_failure_case(durable_before_death=True)
        self.assertEqual(len(scheduled), 1)
        self.assertEqual(state['per_index'], {})
        self.assertEqual(state['total_native_failures'], 1)
        self.assertEqual(len(self.reopen()['samples']), 1)

    def test_startup_native_deaths_consume_persistent_retry_budget(self):
        catalog = self.root / 'catalogs/train.json'
        catalog.parent.mkdir()
        collector.write_json(catalog, self.catalog)

        def start(args, plan, episode):
            collector.write_json(episode / 'native-start.json', dict(pid=60001, start_ticks=1))
            server = Mock(pid=60001, returncode=-signal.SIGSEGV)
            server.poll.return_value = -signal.SIGSEGV
            return server

        with patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
             patch.object(collector, 'managed_resources', return_value={}), \
             patch.object(collector, 'start_owned_server', side_effect=start) as launch, \
             patch.object(collector, 'stop_owned_server'), \
             patch.object(collector, 'process_identity', return_value=None), \
             patch.object(collector.subprocess, 'Popen') as worker, \
             patch.object(collector, 'managed_world_status') as rpc:
            with self.assertRaisesRegex(RuntimeError, 'retry budget exhausted'):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
            self.assertEqual(launch.call_count, 3)  # Initial attempt and two retries.
            with self.assertRaisesRegex(RuntimeError, 'retry budget exhausted'):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
            self.assertEqual(launch.call_count, 3)
        worker.assert_not_called()
        rpc.assert_not_called()
        state = json.loads((self.root / 'managed-recovery-state.json').read_text())
        self.assertEqual(state['total_native_failures'], 3)
        self.assertEqual(state['per_index'], {'0': 3})

    def test_controller_death_before_counter_write_cannot_reset_the_budget(self):
        catalog = self.root / 'catalogs/train.json'
        catalog.parent.mkdir()
        collector.write_json(catalog, self.catalog)

        def start(args, plan, episode):
            collector.write_json(episode / 'native-start.json', dict(pid=61001, start_ticks=1))
            server = Mock(pid=61001, returncode=-signal.SIGSEGV)
            server.poll.return_value = -signal.SIGSEGV
            return server

        with patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
             patch.object(collector, 'managed_resources', return_value={}), \
             patch.object(collector, 'start_owned_server', side_effect=start) as launch, \
             patch.object(collector, 'stop_owned_server'), \
             patch.object(collector, 'process_identity', return_value=None), \
             patch.object(collector, 'record_native_failure', side_effect=SystemExit('injected controller death')):
            with self.assertRaises(SystemExit):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
            state = json.loads((self.root / 'managed-recovery-state.json').read_text())
            self.assertIsNotNone(state['active_episode'])
            with self.assertRaisesRegex(RuntimeError, 'unclosed or fatal'):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
            self.assertEqual(launch.call_count, 1)

    def test_interrupted_normal_stop_clears_intent_only_with_valid_clean_proof(self):
        for condition in ('clean', 'unverified', 'fatal_worker', 'native_loss'):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as folder:
                original = self.root
                self.root = Path(folder)
                try:
                    self.check_interrupted_stop(condition)
                finally:
                    self.root = original

    def check_interrupted_stop(self, condition):
        catalog = self.root / 'catalogs/train.json'
        catalog.parent.mkdir()
        collector.write_json(catalog, self.catalog)
        server = Mock(pid=63001, returncode=None)
        server.poll.side_effect = lambda: server.returncode
        worker = Mock(pid=63002, returncode=1 if condition == 'fatal_worker' else 0)
        worker.poll.side_effect = lambda: worker.returncode
        worker.wait.side_effect = lambda: worker.returncode
        world_reads = 0
        stops = []

        def start(args, plan, episode):
            collector.write_json(episode / 'native-start.json', dict(pid=server.pid, start_ticks=1))
            return server

        def world_status(plan):
            nonlocal world_reads
            world_reads += 1
            if condition == 'unverified' and world_reads > 1:
                raise RuntimeError('Restoration is unverified')
            return CLEAN_WORLD

        def run_worker(command, **kwargs):
            progress = Path(command[command.index('--managed-status') + 1])
            if condition == 'fatal_worker':
                status = dict(index=0, status='failed', error="ValueError('Calibration')",
                              error_type='ValueError', error_stage='capture', fatal_for_recovery=True)
            else:
                self.write_sample(0)
                status = dict(index=0, status='accepted')
            collector.write_json(progress, status)
            return worker

        def stop(process, episode):
            stops.append(process)
            collector.write_json(episode / 'stop-request.json', dict(reason='normal_teardown',
                native_healthy_before_stop=True,
                native_identity_before_stop=dict(pid=process.pid, start_ticks=1, state='S')))
            if len(stops) == 1:
                if condition == 'native_loss':
                    collector.write_json(episode / 'native-stop.json',
                        dict(signal='SIGSEGV', owned_stop_requested=False))
                raise KeyboardInterrupt('SIGTERM during normal owned-server teardown')
            process.returncode = -signal.SIGTERM
            process.wait()

        with patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
             patch.object(collector, 'managed_resources', return_value={}), \
             patch.object(collector, 'managed_world_status', side_effect=world_status), \
             patch.object(collector, 'start_owned_server', side_effect=start), \
             patch.object(collector.subprocess, 'Popen', side_effect=run_worker), \
             patch.object(collector, 'stop_owned_server', side_effect=stop), \
             patch.object(collector, 'process_identity', side_effect=lambda pid:
                dict(pid=pid, start_ticks=1, state='S') if server.returncode is None else None):
            with self.assertRaises(KeyboardInterrupt):
                collector.managed_collect(self.managed_arguments(), self.plan, self.root, -1)
        self.assertEqual(len(stops), 2)
        self.assertGreaterEqual(worker.wait.call_count, 1)
        state = json.loads((self.root / 'managed-recovery-state.json').read_text())
        if condition == 'clean':
            self.assertIsNone(state['active_episode'])
            manifest = json.loads((self.root / 'train/manifest.json').read_text())
            self.assertEqual(len(manifest['samples']), 1)
        else:
            self.assertIsNotNone(state['active_episode'])

    def test_debugger_exit_with_live_owned_native_is_fatal(self):
        episode = self.root / 'native-episode'
        episode.mkdir()
        collector.write_json(episode / 'native-start.json', dict(pid=70001, start_ticks=123))
        debugger = Mock()
        debugger.poll.return_value = 1
        with patch.object(collector, 'process_identity',
                          return_value=dict(pid=70001, start_ticks=123, state='S')):
            with self.assertRaisesRegex(RuntimeError, 'native remains alive'):
                collector.native_process_failed(debugger, episode)
        # Loading symbols can precede a native PID; an exited wrapper cannot.
        (episode / 'native-start.json').unlink()
        with self.assertRaisesRegex(RuntimeError, 'identity is missing'):
            collector.native_process_failed(debugger, episode, starting=True)
        debugger.poll.return_value = None
        self.assertFalse(collector.native_process_failed(debugger, episode, starting=True))
        with self.assertRaisesRegex(RuntimeError, 'identity is missing'):
            collector.native_process_failed(debugger, episode)

    def test_native_disappearance_is_detected_while_debugger_is_alive(self):
        episode = self.root / 'native-episode'
        episode.mkdir()
        collector.write_json(episode / 'native-start.json', dict(pid=70001, start_ticks=123))
        debugger = Mock()
        debugger.poll.return_value = None
        states = [None, dict(pid=70001, start_ticks=123, state='Z'),
                  dict(pid=70001, start_ticks=124, state='S')]
        for identity in states:
            with self.subTest(identity=identity), \
                 patch.object(collector, 'process_identity', return_value=identity):
                self.assertTrue(collector.native_process_failed(debugger, episode))

    def test_unrequested_sigsegv_stop_is_a_failure_with_live_stopped_native(self):
        episode = self.root / 'native-episode'
        episode.mkdir()
        collector.write_json(episode / 'native-start.json', dict(pid=70001, start_ticks=123))
        debugger = Mock()
        debugger.poll.return_value = None
        stop = episode / 'native-stop.json'
        with patch.object(collector, 'process_identity',
                          return_value=dict(pid=70001, start_ticks=123, state='T')):
            collector.write_json(stop, dict(signal='SIGSEGV', owned_stop_requested=False))
            self.assertTrue(collector.native_process_failed(debugger, episode))
            for signal_name, planned in [('SIGINT', False), ('SIGSEGV', True)]:
                with self.subTest(signal=signal_name, planned=planned):
                    collector.write_json(stop, dict(signal=signal_name, owned_stop_requested=planned))
                    with self.assertRaisesRegex(RuntimeError, 'Planned or non-crash'):
                        collector.native_process_failed(debugger, episode)

    def test_process_disappearance_during_shutdown_still_joins_the_child(self):
        child = Mock(pid=62001, returncode=0)
        child.poll.return_value = None
        with patch.object(collector.os, 'getpgid', side_effect=ProcessLookupError), \
             patch.object(collector.os, 'killpg') as signal_group:
            self.assertEqual(collector.stop_owned_process(child), 0)
        child.wait.assert_called_once()
        signal_group.assert_not_called()

    def test_launch_metadata_failure_cannot_orphan_the_created_child(self):
        # A harmless executable stands in for CARLA; network probes are mocked.
        installation = self.root / 'fake-installation'
        binary = installation / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n')
        binary.chmod(0o700)
        episode = self.root / 'launch-episode'
        episode.mkdir()
        args = SimpleNamespace(managed_server=installation, managed_gdb=False)
        original_popen = subprocess.Popen
        children = []

        def launch(*args, **kwargs):
            child = original_popen(*args, **kwargs)
            children.append(child)
            return child

        try:
            with patch.object(collector.socket, 'socket'), \
                 patch.object(collector.Path, 'iterdir', return_value=[]), \
                 patch.object(collector.resource, 'getrlimit', return_value=(0, 0)), \
                 patch.object(collector.subprocess, 'Popen', side_effect=launch), \
                 patch.object(collector, 'write_json', side_effect=OSError('metadata disk failure')), \
                 patch.object(collector, 'stop_owned_server', side_effect=OSError('teardown report failure')):
                with self.assertRaises(OSError):
                    collector.start_owned_server(args, self.plan, episode)
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
        finally:
            for child in children:
                collector.stop_owned_process(child, grace=.1)

    def test_stop_owned_process_joins_and_escalates_term_resistant_child(self):
        ready = self.root / 'ready'
        code = ('import signal,time,sys;from pathlib import Path;'
                'signal.signal(signal.SIGTERM,signal.SIG_IGN);'
                'Path(sys.argv[1]).write_text("ready");time.sleep(30)')
        child = subprocess.Popen([sys.executable, '-B', '-c', code, str(ready)], start_new_session=True)
        self.addCleanup(lambda: collector.stop_owned_process(child, grace=.1))
        self.wait_file(ready)
        self.assertEqual(collector.stop_owned_process(child, grace=.1), -signal.SIGKILL)
        self.assertIsNotNone(child.poll())

    def wait_file(self, path, timeout=5.):
        deadline = time.monotonic() + timeout
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(path.exists(), f'Test-owned child did not create {path.name}')

    def test_parent_death_keeps_worker_lease_but_native_does_not_inherit_it(self):
        # These are CPU-only stand-ins. A private session makes teardown exact.
        ready = self.root / 'children.json'
        code = '''
import json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from collect_dataset import writer_lease
root=Path(sys.argv[2])
with writer_lease(root) as fd:
    worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],pass_fds=(fd,))
    native=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],close_fds=True)
    Path(sys.argv[3]).write_text(json.dumps(dict(worker=worker.pid,native=native.pid)))
    time.sleep(30)
'''
        parent = subprocess.Popen([sys.executable, '-B', '-c', code, str(PROJECT / 'av_rig_design'),
                                   str(self.root), str(ready)], start_new_session=True)
        def cleanup():
            try:
                os.killpg(parent.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            parent.wait(timeout=3.)
        self.addCleanup(cleanup)
        self.wait_file(ready)
        children = json.loads(ready.read_text())
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=3.)
        with self.assertRaises(RuntimeError):
            with collector.writer_lease(self.root):
                pass
        os.kill(children['worker'], signal.SIGTERM)
        deadline = time.monotonic() + 3.
        while True:
            try:
                with collector.writer_lease(self.root):
                    break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    self.fail('Lease stayed locked after the only inheriting worker exited')
                time.sleep(.01)
        # The fake native is alive, proving it did not keep the writer descriptor.
        os.kill(children['native'], 0)


if __name__ == '__main__':
    unittest.main()
