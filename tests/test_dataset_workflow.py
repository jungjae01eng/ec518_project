"""Offline clean-clone dataset initialization and continuation boundaries."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'av_rig_design'))
import collect_dataset as collector
import dataset_workflow as workflow
import test_collection_recovery as recovery_fixtures


class DatasetWorkflowTest(unittest.TestCase):
    """Use only shipped configuration and disposable local output directories."""

    @classmethod
    def setUpClass(cls):
        cls.plan_template = collector.load_dataset_plan(workflow.DEFAULT_CONFIG)
        recovery_fixtures.CollectionRecoveryTest.setUpClass()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / 'dataset'
        self.plan = deepcopy(self.plan_template)

    def initialize(self):
        with workflow.new_dataset(self.root, self.plan):
            pass

    def copied_reference(self):
        reference = self.base / 'reference'
        shutil.copytree(workflow.DEFAULT_REFERENCE, reference)
        return reference

    @staticmethod
    def tree_bytes(root):
        return {str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob('*') if path.is_file()}

    def update_index(self, reference, relative):
        index_path = reference / 'reference.json'
        index = json.loads(index_path.read_text())
        index['files'][relative] = collector.checksum(reference / relative)
        collector.write_json(index_path, index)

    def test_shipped_reference_covers_all_three_default_splits(self):
        index = workflow.load_reference(self.plan)
        self.assertEqual(index['schema_version'], 1)
        self.assertEqual(index['carla_version'], '0.9.15')
        self.assertEqual(len(index['files']), 23)
        for split, count in (('train', 8), ('val', 4), ('test', 4)):
            reference = workflow.DEFAULT_REFERENCE
            catalog = json.loads((reference / f'catalogs/{split}.json').read_text())
            masks, _ = collector.lane_review_masks(reference / f'reviews/{split}/review.json', catalog)
            self.assertEqual(len(masks), count)
            self.assertEqual(catalog['map_name'], self.plan['splits'][split]['map_name'])

    def test_changed_mask_cannot_keep_its_original_review_approval(self):
        reference = self.copied_reference()
        mask_path = next((reference / 'reviews/train/masks').glob('*.npy'))
        mask = np.load(mask_path, allow_pickle=False)
        mask.flat[0] = not mask.flat[0]
        np.save(mask_path, mask, allow_pickle=False)
        with self.assertRaises((ValueError, RuntimeError)):
            workflow.load_reference(self.plan, reference)

    def test_missing_runtime_asset_is_rejected(self):
        reference = self.copied_reference()
        (reference / 'catalogs/val.json').unlink()
        with self.assertRaises((ValueError, RuntimeError, OSError)):
            workflow.load_reference(self.plan, reference)

    def test_wrong_map_is_rejected_even_with_updated_file_checksums(self):
        reference = self.copied_reference()
        catalog_path = reference / 'catalogs/train.json'
        catalog = json.loads(catalog_path.read_text())
        catalog['map_name'] = 'Town10HD_Opt'
        collector.write_json(catalog_path, catalog)
        review_path = reference / 'reviews/train/review.json'
        review = json.loads(review_path.read_text())
        review['catalog_sha256'] = collector.content_hash(catalog)
        collector.write_json(review_path, review)
        self.update_index(reference, 'catalogs/train.json')
        self.update_index(reference, 'reviews/train/review.json')
        with self.assertRaises((ValueError, RuntimeError)):
            workflow.load_reference(self.plan, reference)

    def test_reference_inventory_cannot_escape_its_package(self):
        reference = self.copied_reference()
        outside = self.base / 'outside.json'
        outside.write_text('{}')
        index_path = reference / 'reference.json'
        index = json.loads(index_path.read_text())
        index['files']['../outside.json'] = collector.checksum(outside)
        collector.write_json(index_path, index)
        with self.assertRaises((ValueError, RuntimeError)):
            workflow.load_reference(self.plan, reference)

    def test_new_dataset_publishes_three_empty_manifests_and_independent_budgets(self):
        with workflow.new_dataset(self.root, self.plan) as descriptor:
            self.assertIsInstance(descriptor, int)
            self.assertEqual(workflow.load_saved_plan(self.root), self.plan)
            for split in ('train', 'val', 'test'):
                manifest = json.loads((self.root / split / 'manifest.json').read_text())
                self.assertEqual(manifest['samples'], [])
                self.assertEqual(manifest['status'], 'collecting')
                self.assertEqual(manifest['target_samples'], self.plan['splits'][split]['target_samples'])
                state_path = workflow.recovery_state_path(self.root, split)
                self.assertEqual(state_path, self.root / split / 'managed-recovery-state.json')
                state = json.loads(state_path.read_text())
                self.assertEqual(state['policy']['split'], split)
                self.assertEqual(state['total_native_failures'], 0)
                self.assertEqual(state['per_index'], {})
                self.assertIsNone(state['active_episode'])
        self.assertTrue((self.root / 'generation_config.json').is_file())
        self.assertTrue((self.root / 'generation_config.yaml').is_file())

    def test_new_dataset_holds_the_exclusive_writer_lease(self):
        with workflow.new_dataset(self.root, self.plan):
            with self.assertRaises(RuntimeError):
                with collector.writer_lease(self.root):
                    pass
        with collector.writer_lease(self.root):
            pass

    def test_new_refuses_existing_outputs_without_changing_them(self):
        self.root.mkdir()
        protected = self.root / 'existing.txt'
        protected.write_text('keep me')
        before = self.tree_bytes(self.root)
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            with workflow.new_dataset(self.root, self.plan):
                self.fail('An occupied output must not be entered')
        self.assertEqual(self.tree_bytes(self.root), before)

    def test_new_refuses_a_symlink_to_an_existing_output(self):
        actual = self.base / 'actual'
        actual.mkdir()
        (actual / 'keep.txt').write_text('preserve')
        self.root.symlink_to(actual, target_is_directory=True)
        before = self.tree_bytes(actual)
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            with workflow.new_dataset(self.root, self.plan):
                self.fail('A symlink output must not be replaced')
        self.assertTrue(self.root.is_symlink())
        self.assertEqual(self.tree_bytes(actual), before)

    def test_resume_validation_is_read_only(self):
        self.initialize()
        before = self.tree_bytes(self.root)
        self.assertIsNone(workflow.validate_resume(self.root, self.plan))
        self.assertEqual(self.tree_bytes(self.root), before)

    def test_resume_rejects_changed_generation_settings_without_writes(self):
        self.initialize()
        changed = deepcopy(self.plan)
        changed['rig_seed'] += 1
        before = self.tree_bytes(self.root)
        with self.assertRaises((ValueError, RuntimeError)):
            workflow.validate_resume(self.root, changed)
        self.assertEqual(self.tree_bytes(self.root), before)

    def test_incomplete_initialization_cannot_be_resumed(self):
        self.initialize()
        (self.root / 'val/manifest.json').unlink()
        before = self.tree_bytes(self.root)
        with self.assertRaises((ValueError, RuntimeError, OSError)):
            workflow.validate_resume(self.root, self.plan)
        self.assertEqual(self.tree_bytes(self.root), before)

    def test_resume_keeps_a_legacy_train_failure_budget(self):
        self.initialize()
        current = workflow.recovery_state_path(self.root, 'train')
        state = json.loads(current.read_text())
        state.update(total_native_failures=1, controlled_terminations=1, per_index={'2528': 1})
        legacy = self.root / 'managed-recovery-state.json'
        collector.write_json(legacy, state)
        current.unlink()
        before = self.tree_bytes(self.root)
        self.assertEqual(workflow.recovery_state_path(self.root, 'train'), legacy)
        self.assertEqual(workflow.recovery_state_path(self.root, 'val'),
                         self.root / 'val/managed-recovery-state.json')
        workflow.validate_resume(self.root, self.plan)
        self.assertEqual(self.tree_bytes(self.root), before)
        self.assertEqual(json.loads(legacy.read_text())['per_index'], {'2528': 1})

    def test_duplicate_legacy_and_split_state_locations_are_rejected(self):
        self.initialize()
        current = workflow.recovery_state_path(self.root, 'train')
        shutil.copyfile(current, self.root / 'managed-recovery-state.json')
        with self.assertRaises((ValueError, RuntimeError)):
            workflow.recovery_state_path(self.root, 'train')

    def test_unclosed_or_fatal_recovery_cannot_be_resumed(self):
        self.initialize()
        state_path = workflow.recovery_state_path(self.root, 'train')
        original = json.loads(state_path.read_text())
        for changes in ({'active_episode': {'initial_index': 0}},
                        {'blocked_reason': {'message': 'scientific failure'}},
                        {'total_native_failures': 5}):
            with self.subTest(changes=changes):
                collector.write_json(state_path, dict(original, **changes))
                before = self.tree_bytes(self.root)
                with self.assertRaises((ValueError, RuntimeError)):
                    workflow.validate_resume(self.root, self.plan)
                self.assertEqual(self.tree_bytes(self.root), before)

    def test_index_zero_and_continuation_keep_original_deterministic_sampling(self):
        self.initialize()
        fixture = recovery_fixtures.CollectionRecoveryTest(methodName='runTest')
        fixture.plan = self.plan
        fixture.catalog = json.loads((self.root / 'catalogs/train.json').read_text())
        fixture.review_hash = collector.checksum(self.root / 'reviews/train/review.json')
        first = fixture.arrays(0)
        path = self.root / 'train/samples/train-0000000.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, **first)
        manifest = collector.open_manifest(self.root, self.plan, 'train', fixture.catalog,
                                           False, fixture.review_hash)
        self.assertEqual(manifest['samples'][0]['sample_id'], 'train-0000000')
        self.assertEqual(manifest['samples'][0]['scene_seed'], self.plan['scene_seed'])
        before = self.tree_bytes(self.root)
        rig_before, metadata_before = collector.sample_rig(self.plan, 'train', 1)
        scene_before = collector.sample_scene(self.plan, fixture.catalog, 'train', 1)
        workflow.validate_resume(self.root, self.plan)
        reopened = collector.open_manifest(self.root, self.plan, 'train', fixture.catalog,
                                           False, fixture.review_hash)
        self.assertEqual(len(reopened['samples']), 1)
        self.assertEqual(self.tree_bytes(self.root), before)
        rig_after, metadata_after = collector.sample_rig(self.plan, 'train', len(reopened['samples']))
        np.testing.assert_array_equal(rig_before, rig_after)
        self.assertEqual(metadata_before, metadata_after)
        self.assertEqual(scene_before, collector.sample_scene(self.plan, fixture.catalog, 'train', 1))
        self.assertFalse((path.parent / 'train-0000001.npz').exists())

    def test_cli_initialize_only_and_status_never_launch_a_manager(self):
        with patch.object(collector, 'managed_collect', side_effect=AssertionError('No live collection')):
            with redirect_stdout(io.StringIO()):
                self.assertEqual(workflow.main(['--new', '--output', str(self.root), '--initialize-only']), 0)
                self.assertEqual(workflow.main(['--status', '--output', str(self.root)]), 0)
        workflow.validate_resume(self.root, self.plan)

    def test_new_custom_port_is_saved_and_resume_cannot_silently_change_it(self):
        with patch.object(collector, 'managed_collect', side_effect=AssertionError('No live collection')):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = workflow.main(['--new', '--output', str(self.root), '--port', '2440',
                                        '--initialize-only'])
                self.assertEqual(result, 0)
                saved = workflow.load_saved_plan(self.root)
                self.assertEqual(saved['port'], 2440)
                before = self.tree_bytes(self.root)
                result = workflow.main(['--resume', '--output', str(self.root), '--port', '2440',
                                        '--initialize-only'])
                self.assertEqual(result, 0)
                result = workflow.main(['--resume', '--output', str(self.root), '--port', '2441',
                                        '--initialize-only'])
                self.assertEqual(result, 1)
                self.assertEqual(self.tree_bytes(self.root), before)

    def collection_arguments(self):
        """Make an executable placeholder that the mocked manager never executes."""
        carla_root = self.base / 'carla'
        binary = carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
        binary.parent.mkdir(parents=True)
        binary.write_text('#!/bin/sh\nexit 99\n')
        binary.chmod(0o700)
        return SimpleNamespace(carla_root=carla_root, batch_size=73, gdb=False)

    def test_all_three_managers_are_serial_and_receive_separate_saved_budgets(self):
        arguments = self.collection_arguments()
        calls = []

        def complete(worker_args, plan, root, lease_fd, *, state_path):
            calls.append((worker_args, state_path, lease_fd))
            self.assertEqual(root, self.root)
            self.assertEqual(plan, self.plan)
            return dict(status='complete', split=worker_args.split,
                        samples=plan['splits'][worker_args.split]['target_samples'])

        with workflow.new_dataset(self.root, self.plan) as descriptor:
            with patch.object(collector, 'managed_collect', side_effect=complete), \
                 patch.object(workflow.resource, 'setrlimit'), redirect_stdout(io.StringIO()):
                workflow.run_collection(arguments, self.plan, self.root, descriptor)
        self.assertEqual([args.split for args, _, _ in calls], ['train', 'val', 'test'])
        for args, state_path, descriptor in calls:
            self.assertEqual(state_path, self.root / args.split / 'managed-recovery-state.json')
            self.assertEqual(args.managed_batch_size, 73)
            self.assertEqual(args.managed_retries, 2)
            self.assertEqual(args.config, self.root / 'generation_config.yaml')
            self.assertEqual(args.review, self.root / 'reviews' / args.split / 'review.json')
            self.assertEqual(args.limit, self.plan['splits'][args.split]['target_samples'])
            self.assertFalse(args.managed_gdb)
            self.assertIsInstance(descriptor, int)

    def test_fatal_first_split_prevents_later_split_managers(self):
        arguments = self.collection_arguments()
        with workflow.new_dataset(self.root, self.plan) as descriptor:
            with patch.object(collector, 'managed_collect', side_effect=RuntimeError('fatal label error')) as manager, \
                 patch.object(workflow.resource, 'setrlimit'), redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'fatal label error'):
                    workflow.run_collection(arguments, self.plan, self.root, descriptor)
        self.assertEqual(manager.call_count, 1)
        self.assertEqual(manager.call_args.args[0].split, 'train')

    def test_completed_count_cannot_hide_missing_or_corrupt_payloads(self):
        self.plan['splits'] = {split: dict(spec, target_samples=10)
                               for split, spec in self.plan['splits'].items()}
        self.initialize()
        for split in ('train', 'val', 'test'):
            manifest_path = self.root / split / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest.update(status='complete', samples=[dict(
                index=index, sample_id=f'{split}-{index:07d}',
                path=f'samples/{split}-{index:07d}.npz', sha256='0' * 64, camera_count=1)
                for index in range(10)])
            collector.write_json(manifest_path, manifest)
        arguments = SimpleNamespace(carla_root=self.base / 'not-installed', batch_size=500, gdb=False)
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                first_path = self.root / 'train/samples/train-0000000.npz'
                if corrupt:
                    first_path.write_bytes(b'corrupt retained payload')
                before = self.tree_bytes(self.root)
                with collector.writer_lease(self.root) as descriptor:
                    with patch.object(collector, 'managed_collect') as manager, \
                         patch.object(collector, 'start_owned_server') as server, \
                         patch.object(workflow.resource, 'setrlimit'), redirect_stdout(io.StringIO()):
                        with self.assertRaisesRegex(ValueError, 'Missing or changed admitted sample'):
                            workflow.run_collection(arguments, self.plan, self.root, descriptor)
                manager.assert_not_called()
                server.assert_not_called()
                self.assertEqual(self.tree_bytes(self.root), before)

    def test_all_complete_verified_splits_need_no_carla_installation(self):
        self.plan['splits'] = {split: dict(spec, target_samples=10)
                               for split, spec in self.plan['splits'].items()}
        original_scene = collector.sample_scene
        original_rig = collector.sample_rig
        with workflow.new_dataset(self.root, self.plan) as descriptor:
            for split in ('train', 'val', 'test'):
                fixture = recovery_fixtures.CollectionRecoveryTest(methodName='runTest')
                fixture.plan = self.plan
                fixture.catalog = json.loads((self.root / f'catalogs/{split}.json').read_text())
                fixture.review_hash = collector.checksum(self.root / f'reviews/{split}/review.json')
                # Reuse its calibrated NPZ fixture with this split's actual RNG streams.
                for index in range(10):
                    with patch.object(collector, 'sample_scene', side_effect=lambda plan, catalog, _, index:
                                      original_scene(plan, catalog, split, index)), \
                         patch.object(collector, 'sample_rig', side_effect=lambda plan, _, index:
                                      original_rig(plan, split, index)):
                        arrays = fixture.arrays(index)
                    arrays['split'] = np.array(split)
                    arrays['sample_id'] = np.array(f'{split}-{index:07d}')
                    with (self.root / split / 'samples' / f'{split}-{index:07d}.npz').open('xb') as stream:
                        np.savez_compressed(stream, **arrays)
                manifest = collector.open_manifest(self.root, self.plan, split, fixture.catalog,
                                                   False, fixture.review_hash)
                self.assertEqual(manifest['status'], 'complete')
            arguments = SimpleNamespace(carla_root=self.base / 'not-installed', batch_size=500, gdb=False)
            before = self.tree_bytes(self.root)
            with patch.object(collector, 'managed_collect') as manager, \
                 patch.object(collector, 'start_owned_server') as server, \
                 patch.object(workflow.resource, 'setrlimit'), redirect_stdout(io.StringIO()):
                workflow.run_collection(arguments, self.plan, self.root, descriptor)
            manager.assert_not_called()
            server.assert_not_called()
            self.assertEqual(self.tree_bytes(self.root), before)

    def test_verify_reports_all_partial_splits_and_returns_failure(self):
        self.initialize()
        before = self.tree_bytes(self.root)
        reports = []

        def verify(root, split):
            self.assertEqual(root, self.root)
            reports.append(split)
            report = dict(status='passed', split=split, samples=0,
                          target=self.plan['splits'][split]['target_samples'], complete=False)
            collector.write_json(root / split / 'verification.json', report)
            return report

        with patch.object(collector, 'verify_split', side_effect=verify), \
             patch.object(collector, 'managed_collect') as manager, redirect_stdout(io.StringIO()):
            result = workflow.main(['--verify', '--output', str(self.root)])
        self.assertEqual(result, 1)
        self.assertEqual(reports, ['train', 'val', 'test'])
        manager.assert_not_called()
        for split in reports:
            self.assertFalse(json.loads((self.root / split / 'verification.json').read_text())['complete'])
        for relative, contents in before.items():
            self.assertEqual((self.root / relative).read_bytes(), contents)

    def test_offline_verification_inspects_stopped_fatal_state_without_resetting_it(self):
        self.initialize()
        state_path = workflow.recovery_state_path(self.root, 'train')
        state = json.loads(state_path.read_text())
        state.update(total_native_failures=5, per_index={'0': 3},
                     blocked_reason={'message': 'retained scientific failure'})
        collector.write_json(state_path, state)
        state_bytes = state_path.read_bytes()
        with self.assertRaises(RuntimeError):
            workflow.validate_resume(self.root, self.plan)
        reports = []

        def verify(root, split):
            reports.append(split)
            report = dict(status='passed', split=split, samples=0,
                          target=self.plan['splits'][split]['target_samples'], complete=False)
            collector.write_json(root / split / 'verification.json', report)
            return report

        with patch.object(collector, 'verify_split', side_effect=verify), \
             patch.object(collector, 'managed_collect') as manager, redirect_stdout(io.StringIO()):
            self.assertEqual(workflow.main(['--verify', '--output', str(self.root)]), 1)
        self.assertEqual(reports, ['train', 'val', 'test'])
        self.assertEqual(state_path.read_bytes(), state_bytes)
        manager.assert_not_called()
        with self.assertRaises(RuntimeError):
            workflow.validate_resume(self.root, self.plan)

    def test_offline_verification_refuses_an_unclosed_episode(self):
        self.initialize()
        state_path = workflow.recovery_state_path(self.root, 'train')
        state = json.loads(state_path.read_text())
        state['active_episode'] = {'initial_index': 0, 'path': 'unclosed'}
        collector.write_json(state_path, state)
        before = self.tree_bytes(self.root)
        with patch.object(collector, 'verify_split') as verifier, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(workflow.main(['--verify', '--output', str(self.root)]), 1)
        verifier.assert_not_called()
        self.assertEqual(self.tree_bytes(self.root), before)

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

    def test_subprocess_help_requires_no_carla_assets(self):
        result = subprocess.run([sys.executable, '-B', str(PROJECT / 'av_rig_design/dataset_workflow.py'), '--help'],
                                cwd=self.base, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--new', result.stdout)
        self.assertIn('--resume', result.stdout)
        self.assertIn('--initialize-only', result.stdout)


if __name__ == '__main__':
    unittest.main()
