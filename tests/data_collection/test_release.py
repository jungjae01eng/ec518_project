"""Offline publication guards for legacy and portable collection recovery state."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


from av_rig_design.data_collection import release


class DatasetReleaseStateTest(unittest.TestCase):
    """An absent process does not make an unresolved dataset safe to publish."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / 'dataset'
        self.source.mkdir()
        self.states = [self.source / 'managed-recovery-state.json'] + [
            self.source / split / 'managed-recovery-state.json' for split in ('train', 'val', 'test')]

    def write_state(self, path, **changes):
        state = dict(active_episode=None, total_native_failures=1, per_index={'2528': 1})
        state.update(changes)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state))
        return path.read_bytes()

    @contextmanager
    def process_list(self, processes):
        """Replace only the process inventory, preserving other path traversal."""
        actual_iterdir = Path.iterdir
        with patch.object(release.Path, 'iterdir', lambda path:
                          iter(processes) if path == Path('/proc') else actual_iterdir(path)):
            yield

    def require_without_processes(self):
        # Model an orphaned manager state, independently of the host process list.
        with self.process_list([]):
            release.require_stopped(self.source)

    def test_missing_and_inactive_legacy_and_split_states_are_accepted_without_writes(self):
        self.require_without_processes()
        before = {path: self.write_state(path) for path in self.states}
        self.require_without_processes()
        self.assertEqual({path: path.read_bytes() for path in self.states}, before)

    def test_active_legacy_or_split_episode_is_rejected_without_reset(self):
        for path in self.states:
            with self.subTest(state=path.relative_to(self.source)):
                before = self.write_state(path, active_episode={'initial_index': 25})
                with self.assertRaisesRegex(RuntimeError, 'Unresolved managed collection episode'):
                    self.require_without_processes()
                self.assertEqual(path.read_bytes(), before)
                path.unlink()

    def test_blocked_legacy_or_split_state_is_rejected_even_after_episode_closed(self):
        for path in self.states:
            with self.subTest(state=path.relative_to(self.source)):
                before = self.write_state(path, blocked_reason={'message': 'label failure'})
                with self.assertRaisesRegex(RuntimeError, 'fatal state'):
                    self.require_without_processes()
                self.assertEqual(path.read_bytes(), before)
                path.unlink()

    def test_orphaned_validation_or_test_episode_prevents_publication_before_output_creation(self):
        card = self.base / 'card.md'
        card.write_text('Fixture dataset card.\n')
        output = self.base / 'release'
        for split in ('val', 'test'):
            with self.subTest(split=split):
                self.write_state(self.states[0])
                path = self.source / split / 'managed-recovery-state.json'
                before = self.write_state(path, active_episode={'initial_index': 0})
                with self.process_list([]):
                    with self.assertRaisesRegex(RuntimeError, 'Unresolved managed collection episode'):
                        release.prepare_release(self.source, output, card, 'fixture')
                self.assertFalse(output.exists())
                self.assertEqual(path.read_bytes(), before)
                path.unlink()

    def test_live_portable_workflow_with_relative_output_is_rejected(self):
        process = self.base / '12345'
        process.mkdir()
        (process / 'cwd').symlink_to(self.base, target_is_directory=True)
        entry_points = [
            ['/clone/av_rig_design/dataset_workflow.py'],
            ['-m', 'av_rig_design.dataset_workflow'],
            ['-m', 'av_rig_design.data_collection.workflow'],
            ['/clone/av_rig_design/data_collection/workflow.py'],
            ['-m', 'av_rig_design.data_collection.collector'],
            ['/clone/av_rig_design/data_collection/collector.py'],
        ]
        for entry_point in entry_points:
            for output_arguments in (['--output', 'dataset'], ['--output=dataset']):
                with self.subTest(entry_point=entry_point, arguments=output_arguments):
                    arguments = ['/usr/bin/python', *entry_point, '--resume', *output_arguments]
                    (process / 'cmdline').write_bytes(b'\0'.join(part.encode() for part in arguments) + b'\0')
                    with self.process_list([process]):
                        with self.assertRaisesRegex(RuntimeError, 'Collector PID 12345'):
                            release.require_stopped(self.source)

    def test_workflow_targeting_another_dataset_does_not_block_publication(self):
        process = self.base / '12345'
        process.mkdir()
        (process / 'cwd').symlink_to(self.base, target_is_directory=True)
        arguments = ['/usr/bin/python', '/clone/av_rig_design/dataset_workflow.py',
                     '--resume', '--output', 'another-dataset']
        (process / 'cmdline').write_bytes(b'\0'.join(part.encode() for part in arguments) + b'\0')
        with self.process_list([process]):
            release.require_stopped(self.source)


if __name__ == '__main__':
    unittest.main()
