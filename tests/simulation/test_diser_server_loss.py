"""Handle a verified loss of an owned CARLA process without contacting its dead world."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from av_rig_design.data_collection.diser_capture import DiserCapture


class OwnedSimulatorLossTest(unittest.TestCase):
    def capture(self, owner):
        capture = object.__new__(DiserCapture)
        capture._owned_native = owner
        capture.closed, capture.timeout = False, 1.
        capture.context = {'tm_owned': True, 'actor_ids': [10, 12]}
        capture.tm = Mock()
        capture.sim = SimpleNamespace(_cleanup_normal_context=Mock(return_value={'cleanup_errors': []}))
        return capture

    def test_exited_replaced_and_zombie_owner_preserve_error_and_skip_all_cleanup_rpcs(self):
        owner = {'pid': 100, 'start_ticks': 200}
        for identity in (None, dict(owner, state='Z'), dict(owner, start_ticks=201, state='R')):
            with self.subTest(identity=identity), patch(
                    'av_rig_design.data_collection.diser_capture.process_identity', return_value=identity):
                capture = self.capture(owner)
                cause = TimeoutError('lost during acquisition')
                with patch('sys.stderr'), self.assertRaises(TimeoutError) as caught:
                    with capture:
                        raise cause
                self.assertIs(caught.exception, cause)
                receipt = capture.last_cleanup
                self.assertTrue(capture.closed)
                self.assertFalse(receipt['completed'])
                self.assertTrue(receipt['native_exited'])
                self.assertEqual(receipt['primary_error'], repr(cause))
                self.assertTrue(receipt['cleanup_errors'])
                self.assertIs(capture.close(), receipt)
                capture.tm.set_synchronous_mode.assert_not_called()
                capture.sim._cleanup_normal_context.assert_not_called()

    def test_live_borrowed_and_unreadable_identity_retain_normal_cleanup(self):
        owner = {'pid': 100, 'start_ticks': 200}
        for mode in ('live', 'borrowed', 'unreadable'):
            capture = self.capture(None if mode == 'borrowed' else owner)
            with self.subTest(mode=mode), patch(
                    'av_rig_design.data_collection.diser_capture.process_identity',
                    return_value=dict(owner, state='S'), side_effect=PermissionError() if mode == 'unreadable' else None
            ) as inspect:
                capture.close()
                if mode == 'borrowed':
                    inspect.assert_not_called()
                capture.sim._cleanup_normal_context.assert_called_once_with(capture.context, True, None, 1.)
                capture.tm.set_synchronous_mode.assert_called_once_with(False)

    def test_loss_during_spawn_preserves_the_first_error_without_retry_or_partial_admission(self):
        # Reuse the isolated ten-frame backend, which provides real sampling and mock CARLA calls.
        from tests.simulation import test_diser_capture
        fixture = test_diser_capture.CaptureBackendTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        capture = fixture.capture
        capture._owned_native = {'pid': 100, 'start_ticks': 200}
        first = RuntimeError('transport lost while spawning ego')
        capture.world.spawn_actor.side_effect = first
        with patch('av_rig_design.data_collection.diser_capture.process_identity', return_value=None), \
                patch('sys.stderr'), self.assertRaises(RuntimeError) as caught:
            with capture.capture_trial(42, auxiliary=False):
                self.fail('A failed trial must never yield a record')
        self.assertIs(caught.exception, first)
        capture.world.spawn_actor.assert_called_once()
        capture.sim._cleanup_normal_context.assert_not_called()
        self.assertFalse(capture.last_cleanup['completed'])
        self.assertEqual(capture.last_cleanup['primary_error'], repr(first))
        self.assertFalse(capture._active)
