"""Exercise collection leases, worker shutdown and simulator process ownership offline."""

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


from av_rig_design.data_collection import collector
from tests.fixtures.collection import collection_plan
from tests.fixtures.paths import PROJECT


class CollectionProcessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_template = collection_plan()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.plan = deepcopy(self.plan_template)
        self.plan['splits']['train']['target_samples'] = 3
        self.review_hash = 'fixture-review'

    def wait_file(self, path, timeout=5.):
        deadline = time.monotonic() + timeout
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(path.exists(), f'Test-owned child did not create {path.name}')

    def test_inherited_worker_context_does_not_unlock_its_live_manager(self):
        code = '''
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from av_rig_design.data_collection.collector import writer_lease
with writer_lease(Path(sys.argv[2]),int(sys.argv[3])):
    pass
'''
        with collector.writer_lease(self.root) as descriptor:
            child = subprocess.run([sys.executable, '-B', '-c', code,
                str(PROJECT), str(self.root), str(descriptor)],
                pass_fds=(descriptor,), capture_output=True, text=True, timeout=5.)
            self.assertEqual(child.returncode, 0, child.stderr)
            with self.assertRaises(RuntimeError):
                with collector.writer_lease(self.root):
                    pass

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
        binary.write_text(f'#!{sys.executable}\nimport time\ntime.sleep(30)\n')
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

        actual_iterdir = Path.iterdir
        try:
            with patch.object(collector.socket, 'socket'), \
                 patch.object(collector.Path, 'iterdir', lambda path:
                              iter(()) if path == Path('/proc') else actual_iterdir(path)), \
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

    def test_parent_death_keeps_worker_lease_but_native_does_not_inherit_it(self):
        # These are CPU-only stand-ins. A private session makes teardown exact.
        ready = self.root / 'children.json'
        code = '''
import json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from av_rig_design.data_collection.collector import writer_lease
root=Path(sys.argv[2])
with writer_lease(root) as fd:
    worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],pass_fds=(fd,))
    native=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],close_fds=True)
    Path(sys.argv[3]).write_text(json.dumps(dict(worker=worker.pid,native=native.pid)))
    time.sleep(30)
'''
        parent = subprocess.Popen([sys.executable, '-B', '-c', code, str(PROJECT),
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
        # A zombie also answers kill(pid, 0); inspect its independent OS state.
        native_stat = Path('/proc') / str(children['native']) / 'stat'
        native_state = native_stat.read_text().rsplit(')', 1)[1].split()[0]
        self.assertNotIn(native_state, ('Z', 'X'))


class ManagedLauncherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_template = collector.load_dataset_plan(PROJECT / 'av_rig_design/configs/multitask_dataset.yaml')

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'dataset'
        self.plan = deepcopy(self.plan_template)

    def collection_arguments(self):
        """Make an executable placeholder that the mocked manager never executes."""
        carla_root = self.base / 'carla'
        binary = carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/sh\nexit 99\n')
        binary.chmod(0o700)
        return SimpleNamespace(carla_root=carla_root, batch_size=73, gdb=False)

    def test_managed_launcher_preserves_explicit_vulkan_icd_and_legacy_default(self):
        arguments = self.collection_arguments()
        arguments.managed_server = arguments.carla_root
        arguments.managed_gdb = False
        actual_iterdir = Path.iterdir
        for index, supplied in enumerate((None, '/tmp/chosen-vulkan-icd.json')):
            with self.subTest(supplied=supplied):
                episode = self.base / f'episode-{index}'
                episode.mkdir()
                environment = {} if supplied is None else {'VK_ICD_FILENAMES': supplied}
                process = Mock(pid=50001)
                with patch.dict(os.environ, environment, clear=True), \
                     patch.object(collector.socket, 'socket'), \
                     patch.object(Path, 'iterdir', lambda path:
                                  iter(()) if path == Path('/proc') else actual_iterdir(path)), \
                     patch.object(collector.resource, 'getrlimit', return_value=(0, 0)), \
                     patch.object(collector.subprocess, 'Popen', return_value=process) as popen, \
                     patch.object(collector, 'process_identity', return_value={'pid': 50001, 'start_ticks': 1}):
                    self.assertIs(collector.start_owned_server(arguments, self.plan, episode), process)
                expected = supplied or '/usr/share/vulkan/icd.d/nvidia_icd.json'
                self.assertEqual(popen.call_args.kwargs['env']['VK_ICD_FILENAMES'], expected)
                self.assertEqual(popen.call_count, 1)


if __name__ == '__main__':
    unittest.main()
