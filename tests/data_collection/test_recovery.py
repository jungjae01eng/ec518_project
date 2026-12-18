"""Test bounded retries after native failures and preserve committed scene identities."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from av_rig_design.data_collection import collector
from tests.fixtures.collection import CollectionSamples, collection_catalog, collection_plan
from tests.fixtures.paths import PROJECT


CLEAN_WORLD = dict(world_episode_id=123, frame=10, task_actor_ids=[], frozen_light_ids=[],
    synchronous_mode=False, fixed_delta_seconds=None, map_name='Carla/Maps/Town03_Opt')


class ManagedCollectionRecoveryTest(unittest.TestCase):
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

    def run_native_failure_case(self, durable_before_death=False, validate_worker=False):
        catalog_path = self.root / 'catalogs/train.json'
        catalog_path.parent.mkdir()
        collector.write_json(catalog_path, self.catalog)
        servers, workers, scheduled = [], [], []
        native_popen = subprocess.Popen

        def start(args, plan, episode):
            if workers:
                self.assertGreaterEqual(workers[-1].wait.call_count, 1)
            state = json.loads((self.root / 'managed-recovery-state.json').read_text())
            self.assertEqual(state['active_episode']['source_sha256'],
                             collector.checksum(Path(collector.__file__)))
            server = Mock(pid=51000 + len(servers), returncode=None)
            server.poll.side_effect = lambda: server.returncode
            servers.append(server)
            collector.write_json(episode / 'native-start.json', dict(pid=server.pid, start_ticks=1))
            return server

        def worker_process(command, **kwargs):
            self.assertEqual(command[:6], [sys.executable, '-B', '-u', '-m',
                'av_rig_design.data_collection.collector',
                str(self.managed_arguments().config.resolve())])
            self.assertEqual(command[6:14], ['--output', str(self.root), '--split', 'train',
                '--limit', '1', '--load-map', '--review'])
            self.assertEqual(kwargs['pass_fds'], (lease_fd,))
            self.assertEqual(command[command.index('--managed-worker-fd') + 1], str(lease_fd))
            self.assertEqual(os.fstat(lease_fd).st_ino, (self.root / '.collection.lock').stat().st_ino)
            self.assertIs(kwargs['start_new_session'], True)
            self.assertEqual(kwargs['cwd'], PROJECT)
            self.assertEqual(kwargs['stdin'], subprocess.DEVNULL)
            self.assertEqual(kwargs['stderr'], subprocess.STDOUT)
            for option in ('--output', '--review', '--managed-status', '--managed-episode'):
                self.assertTrue(Path(command[command.index(option) + 1]).is_absolute(), option)
            if validate_worker:
                # Exercise the actual module bootstrap without entering its lease/world path.
                child = native_popen([*command, '--validate-config'], **kwargs)
                try:
                    self.assertEqual(child.wait(timeout=15.), 0)
                finally:
                    collector.stop_owned_process(child, grace=.1)
                self.assertIn('valid_offline_dataset_plan', Path(kwargs['stdout'].name).read_text())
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

        with collector.writer_lease(self.root) as lease_fd, \
             patch.object(collector, 'lane_review_masks', return_value=({}, self.review_hash)), \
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
            result = collector.managed_collect(self.managed_arguments(), self.plan, self.root, lease_fd)
        self.assertEqual(result['samples'], 1)
        state = json.loads((self.root / 'managed-recovery-state.json').read_text())
        return scheduled, state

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

    def test_native_retry_budget_survives_state_reload(self):
        with self.subTest(failed_index=None):
            state = dict(total_native_failures=0, controlled_terminations=0, per_index={})
            self.assertTrue(collector.record_native_failure(state, None))
            self.assertEqual(state['total_native_failures'], 1)
            self.assertEqual(state['per_index'], {})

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

    def test_canonical_worker_bootstrap_ignores_caller_cwd_and_pythonpath(self):
        hostile = self.root / 'hostile-imports'
        hostile.mkdir()
        (hostile / 'av_rig_design.py').write_text("raise AssertionError('Inherited path shadowed the project')\n")
        caller_cwd = Path.cwd()
        original_root = self.root
        for inherited_path in (None, str(hostile)):
            with self.subTest(pythonpath=inherited_path), tempfile.TemporaryDirectory() as directory:
                self.root = Path(directory)
                try:
                    os.chdir(self.root)
                    with patch.dict(os.environ):
                        if inherited_path is None:
                            os.environ.pop('PYTHONPATH', None)
                        else:
                            os.environ['PYTHONPATH'] = inherited_path
                        self.run_native_failure_case(validate_worker=True)
                finally:
                    os.chdir(caller_cwd)
                    self.root = original_root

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


if __name__ == '__main__':
    unittest.main()
