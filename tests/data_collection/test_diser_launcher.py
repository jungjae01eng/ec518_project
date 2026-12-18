"""Gate and recovery tests. All capture uses an in-memory fixture."""
from contextlib import ExitStack, contextmanager, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import time
import signal
import sys
import subprocess
from queue import Queue
from unittest.mock import patch

from av_rig_design.data_collection import diser_dataset as native
from av_rig_design.data_collection import diser_25k_launcher as launcher
from tests.data_collection.test_diser_dataset import FakeCapture, RandomCapture


# Source inventory from the 31ff3a9 collection release. These digest fixtures
# let the real configuration and pin checks run even in a source-only checkout.
ADDITIONAL_SOURCE_SHA256 = {
    'nusccalib.json': '5d31c886e873cc45b402c021fbe7c490c99eeb36ca6ebedc1f5065121c0aba46',
    'nuscncars.json': 'c6d22396219565799c6227f7a7b74f8c9cde358c68415a994088f7c03e374cc8',
    'data_collection/diser_capture.py': '9dbdff7e3c4148c6f00e00b8a388ac4a8648f482a5df501c12dd9441461b8fbb',
    'data_collection/diser_annotations.py': '297bd5ef2d081ab9d316d0601eedd9f2ca33f90c91257f6abb48c16520dcedbd',
    'data_collection/six_view_format.py': 'eaa854e8836e782e8b5ccbccf668daee37c4e0928a640633668ee6e0128d9606',
    'data_collection/diser_dataset.py': 'cfef17c082d9f51cb49e0c0f5a8a767f75e60682e46fa18ba946b6682b944f35',
    'data_collection/collector.py': 'eea8c5e43fde30e5d7f54316509fcb54d58631368bbfbbe22d61ae6a099e6384',
    'data_collection/capture.py': 'e270970991fb55bc5c7d5d6a796d65c37825d35c95d731f698084bfd5cbb17a3',
    'simulation/carla.py': 'cc6ccc093b328ed48489364f6c6c7668f965aaa834ae4c219b1dd600203086ff',
    'simulation/scene.py': '68f992d3373176c149b05fd8f38d6aba13a060d0e31a9ec421d044e86b012235',
    'simulation/labels.py': '1b24bc91d93137eb62761f376451545a766c48b3de93b54cae3509e9ccbee0c9',
    'cross_view_transformers/cross_view_transformer/data/carla_dataset.py': 'ae0171b1fa1cbf002da9af69a7643684c2701bcb705e8e6e1e506372444f1692',
    'cross_view_transformers/cross_view_transformer/data/tools.py': 'f82559e6eb51fe382c7338d70e59284dbf0db6085d1352a1483d418fd366b0ca',
    'data_collection/diser_rigs.py': '4030dfc46983161013845193d2d318f37c4a1f5d87cd07189ea6a2b14da67be1',
    'camera_design/space.py': '27c78eefdb4668cd930d45e091a80726c33e2c9cd7e51cd4e6e88185c39e4e5b',
}


def additional_protocol_fixture():
    """Reconstruct the recorded 5k protocol without altering its production pin."""
    def archived_checksum(path):
        return ADDITIONAL_SOURCE_SHA256[path.relative_to(native.AV_ROOT).as_posix()]

    with patch.object(native, 'checksum', side_effect=archived_checksum):
        return launcher.checked_protocol(launcher.ADDITIONAL_CONFIG)


class CollectionSourceTests(unittest.TestCase):
    def test_current_acquisition_sources_cannot_resume_historical_cohorts(self):
        for config in (launcher.CONFIG, launcher.ADDITIONAL_CONFIG):
            with self.subTest(config=config.name), self.assertRaisesRegex(ValueError, 'differ'):
                launcher.checked_protocol(config)


class WorkerProcessTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'launcher').mkdir()
        native.save_json(self.root / 'protocol.json', {'fixture': True})
        self.args = SimpleNamespace(output=self.root)

    def test_subprocess_exit_status_controls_retry(self):
        for code, error in ((0, None), (1, ValueError), (75, ValueError), (-11, ValueError), (-6, ValueError)):
            script = (f'import sys; sys.exit({code})' if code >= 0 else
                      'import os, signal, resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0)); '
                      f'os.kill(os.getpid(),{-code})')
            with self.subTest(code=code), patch.object(launcher, 'worker_command',
                    return_value=[sys.executable, '-B', '-c', script]):
                if error is None:
                    launcher.invoke_worker(self.args)
                else:
                    with self.assertRaises(error):
                        launcher.invoke_worker(self.args)

    def test_supervisor_stop_terminates_and_joins_child(self):
        with patch.object(launcher, 'worker_command', return_value=['fixture']), \
                patch.object(launcher.subprocess, 'Popen') as popen:
            child = popen.return_value
            child.wait.side_effect = [KeyboardInterrupt(), 0]
            child.poll.return_value = None
            with self.assertRaises(KeyboardInterrupt):
                launcher.invoke_worker(self.args)
            child.terminate.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)
            child.wait.assert_called_with(timeout=60)
            self.assertTrue(popen.call_args.kwargs['start_new_session'])

    def test_hung_child_stop_reports_owner_without_replacement(self):
        with patch.object(launcher, 'worker_command', return_value=['fixture']), \
                patch.object(launcher.subprocess, 'Popen') as popen:
            child = popen.return_value
            child.pid = 12345
            child.wait.side_effect = [KeyboardInterrupt(), subprocess.TimeoutExpired('fixture', 60)]
            child.poll.return_value = None
            with self.assertRaisesRegex(RuntimeError, 'PID 12345.*No replacement'):
                launcher.invoke_worker(self.args)
            popen.assert_called_once()
            child.terminate.assert_called_once()

    def decision_child(self, mutation, exit_code):
        # Real child writes through single_attempt, then exits or aborts during shutdown.
        script = '''
import os, sys, signal, resource
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from av_rig_design.data_collection import diser_25k_launcher as l
n = l.native
root, mutation, exit_code, token = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[-1]
episode = root / 'server-episodes' / token
def failed_capture(*args):
    episode.mkdir(parents=True)
    n.save_json(episode/'stop-request.json', {'native_healthy_before_stop':False})
    n.save_json(episode/'server-exit.json', {'returncode':-11, 'native_identity_after':None})
    n.save_json(episode/'exit.json', {'returncode':-11})
    raise TimeoutError('No RGB callback for simulation frame 1704')
args = SimpleNamespace(output=root, attempt_token=token)
with patch.object(l, 'run_worker', side_effect=failed_capture):
    assert l.single_attempt(args, n.read_json(root/'protocol.json'), ()) == 75
path = root/'launcher'/f'retry-decision-{token}.json'
decision = n.read_json(path)
changes = {'token':('attempt_token','0'*32), 'pid':('worker_pid',-1),
           'config':('config_sha256','wrong'), 'root':('output','wrong'),
           'episode':('episode','old-episode'), 'version':('version',2)}
if mutation in changes:
    key,value = changes[mutation]
    decision[key] = value
    n.save_json(path, decision)
elif mutation == 'evidence':
    n.save_json(episode/'exit.json', {'returncode':-11, 'changed':True})
elif mutation == 'partial':
    path.write_text('{')
elif mutation == 'missing':
    path.unlink()
elif mutation == 'healthy':
    n.save_json(episode/'stop-request.json', {'native_healthy_before_stop':True})
elif mutation == 'extra_episode':
    (root/'server-episodes'/('extra-'+token)).mkdir()
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
if exit_code < 0:
    os.kill(os.getpid(),-exit_code)
sys.exit(exit_code)
'''
        return [sys.executable, '-B', '-c', script, str(self.root), mutation, str(exit_code)]

    def test_saved_decision_survives_shutdown_abort_and_remains_on_disk(self):
        for code in (75, -6):
            with self.subTest(code=code), patch.object(launcher, 'worker_command',
                    return_value=self.decision_child('valid', code)), \
                    self.assertRaisesRegex(RuntimeError, f'worker exit {code}'):
                launcher.invoke_worker(self.args)
        self.assertEqual(len(list((self.root/'launcher').glob('retry-decision-*.json'))), 2)

    def test_abort_requires_exact_decision_and_unchanged_fresh_native_evidence(self):
        for mutation in ('missing', 'partial', 'token', 'pid', 'config', 'root', 'episode',
                         'version', 'evidence', 'healthy', 'extra_episode'):
            with self.subTest(mutation=mutation), patch.object(launcher, 'worker_command',
                    return_value=self.decision_child(mutation, -6)), \
                    self.assertRaisesRegex(ValueError, 'unverified retry decision'):
                launcher.invoke_worker(self.args)

    def test_saved_decision_cannot_authorize_other_worker_exit_codes(self):
        for code in (1, -15, -9, -11):
            with self.subTest(code=code), patch.object(launcher, 'worker_command',
                    return_value=self.decision_child('valid', code)), self.assertRaises(ValueError):
                launcher.invoke_worker(self.args)


class DesktopLauncherTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(redirect_stdout(StringIO()))
        self.root = Path(stack.enter_context(TemporaryDirectory())) / 'cohort with spaces'
        plan, _ = native.load_plan(native.AV_ROOT / 'configs/diser_six_collection_v1.yaml')
        plan.update(pref=2, start_ix=0, skipframes=1)
        plan['splits']['train']['trials'] = 3
        self.steps = (0, 1)
        self.spec = native.protocol(plan, True)
        digest = native.content_hash(self.spec)
        self.args = SimpleNamespace(mode='start', output=self.root, server_root=self.root.parent,
                                    port=2076, tm_port=8176, approve_500=False, check=False)
        stack.enter_context(patch.multiple(launcher, GATE=4, TARGET=6, PROTOCOL_SHA=digest))
        self.host = stack.enter_context(patch.object(launcher, 'check_host'))
        stack.enter_context(patch.object(launcher.shutil, 'disk_usage', return_value=SimpleNamespace(free=1024 * launcher.GIB)))
        self.session = stack.enter_context(patch.object(launcher, 'session_active', return_value=False))
        self.tmux = stack.enter_context(patch.object(launcher, 'start_session'))
        self.server = stack.enter_context(patch.object(native, 'owned_server', return_value=nullcontext(self.root)))
        stack.enter_context(patch.object(native, 'DiserCapture', return_value=nullcontext(FakeCapture())))
        self.invocation = stack.enter_context(patch.object(
            launcher, 'invoke_worker', side_effect=lambda args: launcher.run_worker(args, self.spec, self.steps)))
        self.quality = {'eligible_signals': 1, 'eligible_trials': 1, 'independent_trials': 2,
                        'eligible_classes': {'red': 1}, 'approval_blockers': [], 'records_reviewed': 4,
                        'dataset_config_sha256': digest}
        def fake_review(root, manifest, count):
            return dict(self.quality, reviewed_population_sha256=native.content_hash(manifest['samples'][:count]))
        stack.enter_context(patch.object(launcher, 'review_records', side_effect=fake_review))

    def initialize(self):
        launcher.launch(self.args, self.spec, self.steps)
        self.tmux.assert_called_once()
        self.args.mode = 'resume'

    def worker(self):
        launcher.run_worker(self.args, self.spec, self.steps)

    def manifest(self):
        return native.read_json(self.root / 'train/manifest.json')

    def test_one_frame_production_plan_has_one_index_per_independent_trial(self):
        plan, steps = native.load_plan(launcher.CONFIG)
        self.assertEqual(steps, (50,))
        self.assertEqual((plan['pref'], plan['start_ix'], plan['skipframes'], plan['saved_row_stride']),
                         (150, 50, 10, 10))
        spec = native.protocol(plan, auxiliary=True)
        self.assertTrue(launcher.plan_is_random(spec))
        self.assertEqual(plan['splits']['train']['trials'], 25_000)
        self.assertEqual(native.split_manifest(spec, 'train', steps)['target_samples'], 25_000)
        self.assertEqual(len(spec['camera_names']), 6)
        self.assertEqual(plan['seed'], 42)
        _, old_steps = native.load_plan(native.AV_ROOT / 'configs/diser_random_six_collection_v1.yaml')
        self.assertEqual(old_steps, tuple(range(50, 150, 10)))

    def test_additional_profile_only_changes_identity_count_and_preserves_worker_config(self):
        from copy import deepcopy
        original, steps = native.load_plan(launcher.CONFIG)
        additional, other_steps = native.load_plan(launcher.ADDITIONAL_CONFIG)
        expected = deepcopy(original)
        expected['profile'] = 'diser_random_six_additional5k_v2'
        expected['splits']['train'].update(trials=5000, seed_offset=25000, sample_index_offset=25000)
        self.assertEqual(additional, expected)
        self.assertEqual(other_steps, steps)
        spec, _ = additional_protocol_fixture()
        self.assertEqual(launcher.train_target(spec), 5000)
        self.assertEqual(native.split_manifest(spec, 'train', steps)['sample_index_offset'], 25000)
        self.args.config = launcher.ADDITIONAL_CONFIG
        command = launcher.worker_command(self.args, 'attempt')
        self.assertEqual(command[command.index('--config') + 1], str(launcher.ADDITIONAL_CONFIG))
        self.assertEqual(launcher.collection_session(self.args.config), 'ec518-diser-random-5k')
        with patch.object(native, 'protocol', return_value=dict(spec, changed=True)), \
                self.assertRaisesRegex(ValueError, 'differ'):
            launcher.checked_protocol(launcher.ADDITIONAL_CONFIG)

    def test_additional_worker_crosses_500_and_stops_at_5000_without_touching_history(self):
        spec, steps = additional_protocol_fixture()
        self.args.config = launcher.ADDITIONAL_CONFIG
        self.root.mkdir()
        (self.root/'launcher').mkdir()
        native.save_json(self.root/'protocol.json', spec)
        for split in ('train', 'val'):
            native.recover_split(self.root, spec, split, steps)
        manifest = native.split_manifest(spec, 'train', steps)
        manifest['samples'] = [{'index':25000+i} for i in range(499)]
        history = self.root/'launcher/crash-recovery.json'
        native.save_json(history, {'preserved_test_history': True})
        before = history.read_bytes()
        admitted = []
        def advance(root, saved_spec, split, cadence, current, capture, limit):
            self.assertEqual((split, cadence, limit), ('train', (50,), 1))
            # Two boundaries stand in for the intervening successfully committed records.
            count = 500 if not admitted else 5000
            current['samples'].extend({'index':25000+i} for i in range(len(current['samples']), count))
            current['status'] = 'complete' if count == 5000 else 'collecting'
            native.save_json(root/'train/manifest.json', current)
            admitted.append(count)
        with patch.object(native, 'recover_split', return_value=manifest), \
                patch.object(native, 'collect_trials', side_effect=advance), \
                patch.object(launcher, 'check_disk', return_value=1) as disk, \
                patch.object(launcher, 'review_gate') as gate:
            launcher.run_worker(self.args, spec, steps)
            self.assertEqual(admitted, [500, 5000])
            disk.assert_called_once_with(self.root, manifest['samples'], 5000, 5000)
            gate.assert_not_called()
            self.server.assert_called_once()
            self.assertEqual(native.read_json(self.root/'launcher/verified-train.json')['records'], 5000)
            launcher.run_worker(self.args, spec, steps)
            self.server.assert_called_once()  # Completed resume never starts CARLA again.
        self.assertEqual(history.read_bytes(), before)

    def test_first_stop_manual_approval_and_verified_completion(self):
        self.initialize()
        self.worker()
        first = self.manifest()['samples']
        self.assertEqual([r['scene_seed'] for r in first], [42, 42, 43, 43])
        self.assertFalse((self.root / 'launcher/approval-500.json').exists())
        self.worker()  # A plain resume at the gate does not open the simulator.
        self.server.assert_called_once()
        self.args.approve_500 = True
        self.worker()
        rows = self.manifest()['samples']
        self.assertEqual(rows[:4], first)
        self.assertEqual([r['index'] for r in rows], list(range(6)))
        self.assertEqual([r['scene_seed'] for r in rows[4:]], [44, 44])
        self.assertTrue(launcher.check_approval(self.root, self.manifest()))
        self.assertEqual(native.read_json(self.root / 'launcher/verified-train.json'), launcher.completion_receipt(self.root))
        self.args.approve_500 = False
        self.worker()
        self.assertEqual(self.server.call_count, 2)

    def test_published_trial_ahead_of_manifest_recovers_at_gate_without_carla(self):
        self.initialize()
        m = native.recover_split(self.root, self.spec, 'train', self.steps)
        native.collect_trials(self.root, self.spec, 'train', self.steps, m, FakeCapture(), limit=1)
        before = self.manifest()
        native.collect_trials(self.root, self.spec, 'train', self.steps, m, FakeCapture(), limit=1)
        native.save_json(self.root / 'train/manifest.json', before)
        self.args.check = True
        self.host.reset_mock()
        launcher.launch(self.args, self.spec, self.steps)
        self.host.assert_not_called()
        self.worker()
        self.server.assert_not_called()
        self.assertEqual(self.manifest(), m)
        self.assertTrue((self.root / 'launcher/review-500.json').is_file())

    def test_zero_eligible_and_edited_review_cannot_unlock_gate(self):
        self.quality['eligible_signals'] = 0
        self.initialize()
        self.worker()
        self.args.approve_500 = True
        with self.assertRaisesRegex(ValueError, 'blocks'):
            self.worker()
        path = self.root / 'launcher/review-500.json'
        forged = native.read_json(path)
        forged['eligible_signals'] = 10
        native.save_json(path, forged)
        with self.assertRaisesRegex(ValueError, 'Recomputed annotations differ'):
            self.worker()
        self.server.assert_called_once()
        self.assertFalse((self.root / 'launcher/approval-500.json').exists())

    def test_early_approval_active_writer_and_existing_directory_are_refused(self):
        self.args.check = True
        launcher.launch(self.args, self.spec, self.steps)
        self.assertFalse(self.root.exists())
        self.args.check = False
        self.initialize()
        self.args.mode = 'start'
        with self.assertRaisesRegex(ValueError, 'new dataset'):
            launcher.launch(self.args, self.spec, self.steps)
        self.args.mode = 'resume'
        with native.writer_lease(self.root), self.assertRaisesRegex(RuntimeError, 'active writer'):
            launcher.launch(self.args, self.spec, self.steps)
        self.args.approve_500 = True
        with self.assertRaisesRegex(ValueError, 'exactly 500'):
            launcher.launch(self.args, self.spec, self.steps)
        self.session.return_value = True
        with self.assertRaisesRegex(RuntimeError, 'already active'):
            launcher.launch(self.args, self.spec, self.steps)
        self.tmux.assert_called_once()

    def test_source_change_refuses_collection_and_low_disk_creates_nothing(self):
        with self.assertRaisesRegex(ValueError, 'differ'):
            launcher.checked_protocol()  # setUp deliberately pins a different, small fixture plan.
        with patch.object(launcher.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(RuntimeError, 'Insufficient'):
                launcher.check_disk(self.root, [], 500)
        self.assertFalse(self.root.exists())

    def test_prepared_random_cohort_crosses_old_stop_and_keeps_prior_dataset_read_only(self):
        legacy = self.spec
        plan = dict(legacy['plan'], camera_rig=native.PAPER_RIG, signal_matching='shared_prefix_v2')
        self.spec = native.protocol(plan, True)
        self.args.mode = 'prepare'
        launcher.launch(self.args, self.spec, self.steps)
        self.tmux.assert_not_called()
        self.assertTrue(launcher.prepared_empty(self.root, self.spec, self.steps))
        with self.assertRaisesRegex(ValueError, 'original protocol'):
            launcher.read_dataset(self.root, legacy, self.steps)
        self.args.mode = 'start'
        self.initialize()
        with patch.object(native, 'DiserCapture', return_value=nullcontext(RandomCapture())):
            self.worker()
        self.assertEqual(len(self.manifest()['samples']), 6)
        self.assertFalse((self.root / 'launcher/review-500.json').exists())
        self.assertFalse(launcher.prepared_empty(self.root, self.spec, self.steps))
        self.assertEqual([r['scene_seed'] for r in self.manifest()['samples']], [42, 42, 43, 43, 44, 44])
        self.args.approve_500 = True
        with self.assertRaisesRegex(ValueError, 'no 500-record'):
            launcher.launch(self.args, self.spec, self.steps)

    @contextmanager
    def crashed_server(self, *args, **kwargs):
        folder = self.root / 'server-episodes'
        folder.mkdir(exist_ok=True)
        episode = folder / f'episode-{len(list(folder.iterdir()))}'
        episode.mkdir()
        try:
            yield episode
        except (RuntimeError, TimeoutError):
            native.save_json(episode / 'stop-request.json', {'native_healthy_before_stop': False})
            native.save_json(episode / 'server-exit.json', {'returncode': -11, 'native_identity_after': None})
            native.save_json(episode / 'exit.json', {'returncode': -11})
            raise

    def recover(self):
        with patch.object(native, 'owned_server', side_effect=self.crashed_server), \
                patch.object(launcher, 'plan_is_random', return_value=True), \
                patch.object(launcher.time, 'sleep'):
            launcher.run_with_recovery(self.args, self.spec, self.steps)

    def test_crash_retries_same_seed_and_preserves_committed_records(self):
        self.initialize()
        manifest = self.manifest()
        native.collect_trials(self.root, self.spec, 'train', self.steps, manifest, FakeCapture(), 1)
        first = manifest['samples'].copy()
        seeds = []

        class InterruptedCapture(FakeCapture):
            @contextmanager
            def capture_trial(self, seed, *, auxiliary):
                seeds.append(seed)
                if len(seeds) == 1:
                    raise RuntimeError('No RGB callback for simulation frame 123')
                with super().capture_trial(seed, auxiliary=auxiliary) as frames:
                    yield frames

        with patch.object(native, 'DiserCapture', return_value=nullcontext(InterruptedCapture())):
            self.recover()
        verified = native.recover_split(self.root, self.spec, 'train', self.steps, verify_only=True)
        self.assertEqual(seeds, [43, 43, 44])
        self.assertEqual(verified['samples'][:2], first)
        self.assertEqual([row['index'] for row in verified['samples']], list(range(6)))
        history = native.read_json(self.root / 'launcher/crash-recovery.json')
        self.assertEqual(len(history['failures']), 1)
        self.assertTrue(history['failures'][0]['retry'])
        # A completed invocation preserves the history and never opens another server.
        with patch.object(native, 'owned_server') as server, \
                patch.object(launcher, 'plan_is_random', return_value=True):
            launcher.run_with_recovery(self.args, self.spec, self.steps)
        server.assert_not_called()
        self.assertEqual(native.read_json(self.root / 'launcher/crash-recovery.json'), history)

    def test_retry_limit_survives_new_supervisor_and_keeps_all_failures(self):
        self.initialize()
        with patch.object(FakeCapture, 'capture_trial', side_effect=RuntimeError('No RGB callback')) as capture:
            with self.assertRaisesRegex(RuntimeError, 'retry limit'):
                self.recover()
            self.assertEqual(capture.call_count, 4)  # Initial attempt plus three replacements.
            with self.assertRaisesRegex(RuntimeError, 'retry limit'):
                self.recover()
            self.assertEqual(capture.call_count, 4)
        events = native.read_json(self.root / 'launcher/crash-recovery.json')['failures']
        self.assertEqual([event['retry'] for event in events], [True, True, True, False])
        self.assertEqual(self.manifest()['samples'], [])

    def test_validation_interrupt_and_unconfirmed_timeout_do_not_retry(self):
        self.initialize()
        for error in (ValueError('bad labels'), KeyboardInterrupt(), RuntimeError('No RGB callback')):
            with self.subTest(error=type(error).__name__), \
                    patch.object(launcher, 'run_worker', side_effect=error) as worker, \
                    self.assertRaises(type(error)):
                launcher.run_with_recovery(self.args, self.spec, self.steps)
            worker.assert_called_once()
        self.assertFalse((self.root / 'launcher/crash-recovery.json').exists())

    def test_crash_classifier_rejects_stale_shutdown_and_missing_evidence(self):
        self.initialize()
        with self.assertRaises(RuntimeError):
            with self.crashed_server():
                raise RuntimeError('No RGB callback')
        episode = next((self.root / 'server-episodes').iterdir())
        error = RuntimeError('No RGB callback')
        self.assertEqual(launcher.crash_episode(self.root, set(), error), episode)
        self.assertIsNone(launcher.crash_episode(self.root, {episode}, error))
        self.assertIsNone(launcher.crash_episode(self.root, set(), RuntimeError('Low disk space')))
        native.save_json(episode / 'stop-request.json', {'native_healthy_before_stop': True})
        self.assertIsNone(launcher.crash_episode(self.root, set(), error))
        (episode / 'stop-request.json').unlink()
        self.assertIsNone(launcher.crash_episode(self.root, set(), error))

    def test_progress_restores_consecutive_budget_but_not_hourly_budget(self):
        now = time.time()
        history = {'failures': [dict(retry=True, committed=2, time=now-10)] * 3}
        self.assertFalse(launcher.retry_available(history, 2, now))
        self.assertTrue(launcher.retry_available(history, 4, now))
        history['failures'] *= 2
        self.assertFalse(launcher.retry_available(history, 4, now))
        self.assertTrue(launcher.retry_available(history, 4, now+3601))

    def test_publish_before_manifest_is_reconciled_without_duplicate(self):
        self.initialize()
        collect = native.collect_trials
        calls = []
        def interrupted(*args, **kwargs):
            previous = self.manifest()
            collect(*args, **kwargs)
            calls.append(len(self.manifest()['samples']))
            if len(calls) == 1:
                native.save_json(self.root / 'train/manifest.json', previous)
                raise RuntimeError('No RGB callback')
        with patch.object(native, 'collect_trials', side_effect=interrupted):
            self.recover()
        self.assertEqual(calls, [2, 4, 6])
        verified = native.recover_split(self.root, self.spec, 'train', self.steps, verify_only=True)
        self.assertEqual([r['index'] for r in verified['samples']], list(range(6)))
        history = native.read_json(self.root / 'launcher/crash-recovery.json')
        self.assertEqual(history['failures'][0]['committed'], 2)

    def test_corrupt_saved_record_stops_before_replacement_server(self):
        self.initialize()
        manifest = self.manifest()
        native.collect_trials(self.root, self.spec, 'train', self.steps, manifest, FakeCapture(), 1)
        def corrupt(seed, **kwargs):
            (self.root/'train'/manifest['samples'][0]['path']).write_bytes(b'corrupt disposable fixture')
            raise RuntimeError('No RGB callback')
        with patch.object(FakeCapture, 'capture_trial', side_effect=corrupt) as capture, \
                self.assertRaisesRegex(ValueError, 'changed sample'):
            self.recover()
        capture.assert_called_once()
        self.assertEqual(len(list((self.root/'server-episodes').iterdir())), 1)

    def test_worker_service_stop_signals_do_not_restart(self):
        self.initialize()
        saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
        try:
            for sig in saved:
                with self.subTest(signal=sig), \
                        patch.object(sys, 'argv', ['launcher', 'worker', '--output', str(self.root)]), \
                        patch.object(launcher, 'checked_protocol', return_value=(self.spec, self.steps)), \
                        patch.object(launcher, 'run_worker', side_effect=lambda *args: signal.raise_signal(sig)) as worker, \
                        self.assertRaises(KeyboardInterrupt):
                    launcher.main()
                worker.assert_called_once()
        finally:
            for sig, handler in saved.items():
                signal.signal(sig, handler)
        self.assertFalse((self.root/'launcher/crash-recovery.json').exists())

    def test_attempt_reports_only_confirmed_crash_as_retryable(self):
        self.initialize()
        with patch.object(native, 'owned_server', side_effect=self.crashed_server), \
                patch.object(FakeCapture, 'capture_trial', side_effect=RuntimeError('No RGB callback')):
            self.assertEqual(launcher.single_attempt(self.args, self.spec, self.steps), 75)
        with patch.object(launcher, 'run_worker', side_effect=ValueError('bad calibration')), \
                self.assertRaises(ValueError):
            launcher.single_attempt(self.args, self.spec, self.steps)

    def test_actual_rgb_timeout_retries_only_with_confirmed_native_crash(self):
        from av_rig_design.simulation.carla import receive_frame

        self.initialize()
        def missing_rgb(*args, **kwargs):
            receive_frame(Queue(), frame=1704, timeout=.001)

        # Exercise the exception raised by the real queue reader, not a RuntimeError stand-in.
        with patch.object(native, 'owned_server', side_effect=self.crashed_server), \
                patch.object(FakeCapture, 'capture_trial', side_effect=missing_rgb):
            self.assertEqual(launcher.single_attempt(self.args, self.spec, self.steps), 75)
        self.assertEqual(self.manifest()['samples'], [])

        # Prior crash evidence cannot authorize a later timeout with no new server episode.
        with patch.object(launcher, 'run_worker', side_effect=missing_rgb), \
                self.assertRaisesRegex(TimeoutError, 'No RGB callback.*1704'):
            launcher.single_attempt(self.args, self.spec, self.steps)

        episode = next((self.root/'server-episodes').iterdir())
        native.save_json(episode/'stop-request.json', {'native_healthy_before_stop': True})
        with self.assertRaises(TimeoutError) as raised:
            missing_rgb()
        self.assertIsNone(launcher.crash_episode(self.root, set(), raised.exception))
        native.save_json(episode/'stop-request.json', {'native_healthy_before_stop': False})
        native.save_json(episode/'exit.json', {'returncode': -15})
        self.assertIsNone(launcher.crash_episode(self.root, set(), raised.exception))

    def test_backoff_holds_supervisor_lease_and_interrupt_preserves_reservation(self):
        self.initialize()
        def interrupt(_):
            with self.assertRaisesRegex(RuntimeError, 'supervisor is already active'):
                launcher.run_with_recovery(self.args, self.spec, self.steps)
            raise KeyboardInterrupt()
        with patch.object(native, 'owned_server', side_effect=self.crashed_server), \
                patch.object(FakeCapture, 'capture_trial', side_effect=RuntimeError('No RGB callback')), \
                patch.object(launcher.time, 'sleep', side_effect=interrupt), \
                self.assertRaises(KeyboardInterrupt):
            launcher.run_with_recovery(self.args, self.spec, self.steps)
        history = native.read_json(self.root / 'launcher/crash-recovery.json')
        self.assertEqual(len(history['failures']), 1)
        self.assertTrue(history['failures'][0]['retry'])
