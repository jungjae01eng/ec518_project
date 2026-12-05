"""No-GPU checks for the local-server/remote-learner execution boundary."""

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

from scripts import distributed_ppo as launch


class DistributedStartupTest(unittest.TestCase):
    def test_remote_readiness_never_checks_local_pid_or_socket(self):
        stale, fresh = Mock(), Mock()
        stale.get_server_version.side_effect = RuntimeError('startup timeout')
        fresh.get_server_version.return_value = '0.9.15'
        factory = Mock(side_effect=[stale, fresh])
        with patch.dict(sys.modules, {'carla': SimpleNamespace(Client=factory)}), \
                patch.object(launch.subprocess, 'check_output') as sockets, \
                patch.object(launch.os, 'getpgid') as groups, \
                patch.object(launch.time, 'sleep'):
            client, world = launch.wait_for_server('192.168.1.213', 2050)
        self.assertIs(client, fresh)
        self.assertIs(world, fresh.get_world.return_value)
        self.assertEqual(factory.call_count, 2)
        factory.assert_called_with('192.168.1.213', 2050)
        sockets.assert_not_called()
        groups.assert_not_called()

    def test_local_wrapper_child_requires_owned_group_and_session(self):
        client = Mock()
        client.get_server_version.return_value = '0.9.15'
        process = Mock(pid=101)
        process.poll.return_value = None
        for session, succeeds in [(101, True), (999, False)]:
            with self.subTest(session=session), \
                    patch.dict(sys.modules, {'carla': SimpleNamespace(Client=Mock(return_value=client))}), \
                    patch.object(launch.subprocess, 'check_output', return_value='LISTEN pid=202'), \
                    patch.object(launch.os, 'getpgid', return_value=101), \
                    patch.object(launch.os, 'getsid', return_value=session):
                if succeeds:
                    self.assertIs(launch.wait_for_server('127.0.0.1', 2050, process)[0], client)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'outside the owned'):
                        launch.wait_for_server('127.0.0.1', 2050, process)

    def test_server_gates_are_sequential_and_first_is_rechecked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / 'carla/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b'fixture, not CARLA')
            args = SimpleNamespace(carla_root=root / 'carla', output=root, launch_method='direct')
            processes = [Mock(pid=101), Mock(pid=102)]
            processes[0].poll.return_value = 1
            events = []
            def ready(args, port, split, process):
                events.append(('ready', port))
                return Mock(), Mock()
            def rgb(client, world, output):
                events.append(('rgb', output.name))
            with patch.object(launch.socket, 'socket'), \
                    patch.object(launch.subprocess, 'check_output', return_value='31, 0'), \
                    patch.object(launch.subprocess, 'Popen', side_effect=processes), \
                    patch.object(launch, 'ready_world', side_effect=ready), \
                    patch.object(launch, 'capture_rgb', side_effect=rgb), \
                    patch.object(launch, 'stop_servers') as stop:
                with self.assertRaisesRegex(RuntimeError, 'server exited'):
                    launch.servers(args)
            self.assertEqual(events, [('ready', 2050), ('rgb', 'rgb-2050-initial'),
                ('ready', 2060), ('rgb', 'rgb-2060-initial'), ('ready', 2050), ('rgb', 'rgb-2050-paired')])
            stop.assert_called_once_with(processes, root)
            self.assertEqual(json.loads((root / 'READY.json').read_text())['ports'], [2050, 2060])

    def test_busy_gpu_starts_nothing(self):
        with patch.object(launch.subprocess, 'check_output', return_value='2000, 0'), \
                patch.object(launch.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, 'GPU is occupied'):
                launch.servers(SimpleNamespace())
        popen.assert_not_called()

    def test_cleanup_preserves_preexisting_exit_and_owns_only_created_session(self):
        with tempfile.TemporaryDirectory() as temp:
            failed = subprocess.Popen([sys.executable, '-c', 'raise SystemExit(139)'], start_new_session=True)
            failed.wait()
            alive = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
            unrelated = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
            try:
                launch.stop_servers([failed, alive], Path(temp))
                before = json.loads((Path(temp) / 'before-cleanup.json').read_text())['processes']
                after = json.loads((Path(temp) / 'after-cleanup.json').read_text())['processes']
                self.assertEqual(before, [{'pid': failed.pid, 'status': 139}, {'pid': alive.pid, 'status': None}])
                self.assertEqual(after[1]['status'], -signal.SIGTERM)
                self.assertIsNone(unrelated.poll())
            finally:
                for process in [failed, alive, unrelated]:
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    def test_settings_keep_eighteen_decisions_and_remote_exclusive_worlds(self):
        args = SimpleNamespace(workspace=Path('/fixture/workspace'), output=Path('/fixture/attempt'), host='192.168.1.213')
        settings = launch.run_settings(args)
        self.assertEqual(settings['stop_timesteps'], 18)
        self.assertEqual(settings['pm_schedule']['total_steps'], 1512)
        self.assertEqual(settings['server'], dict(host='192.168.1.213', port=2050, validation_port=2060, owned=True))
        self.assertIsNone(settings['resume'])
        self.assertNotIn('sensor_receive_timeout', settings)
        args.sensor_receive_timeout = 120.
        extended = launch.run_settings(args)
        self.assertEqual(extended.pop('sensor_receive_timeout'), 120.)
        self.assertEqual(extended, settings)

    def test_invalid_sensor_receive_deadline_is_rejected_before_execution(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with self.subTest(value=value):
                result = subprocess.run([sys.executable, '-B', str(Path(launch.__file__)),
                    'preflight', '--workspace', '/unused', '--output', '/unused',
                    '--host', 'remote', '--sensor-receive-timeout', value], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('must be finite and positive', result.stderr)

    def test_term_during_remote_capture_closes_provider_without_process_signals(self):
        # Deliver the real signal inside a fake capture, exercising the learner
        # handler and preflight finally together without a simulator connection.
        import av_rig_design.pipeline.experiment as experiment
        provider = Mock()
        provider.capture.side_effect = lambda *args: os.kill(os.getpid(), signal.SIGTERM)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'inputs').mkdir()
            (root / 'inputs/distributed_profile.yaml').write_text('references:\n  fixed_rig: []\n')
            args = SimpleNamespace(workspace=root, output=root, host='remote', command='preflight')
            previous = signal.getsignal(signal.SIGTERM)
            with patch.object(launch, 'load_inputs', return_value=({}, {})), \
                    patch.object(experiment, 'admit_run', return_value={}), \
                    patch.object(launch, 'ready_world'), \
                    patch.object(launch, 'provider', return_value=provider), \
                    patch.object(launch.os, 'killpg') as kill_group:
                with self.assertRaises(KeyboardInterrupt):
                    launch.learner(args)
            provider.close.assert_called_once()
            kill_group.assert_not_called()
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)


if __name__ == '__main__':
    unittest.main()
