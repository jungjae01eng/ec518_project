"""CPU-only preparation and pairing regressions; no CARLA or learned model runs."""

from copy import deepcopy
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.fixtures.pipeline import CaptureProvider

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    'camera_addition', ROOT / 'scripts/evaluate_ppo_camera_addition.py')
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


def ledger():
    """Eighteen synthetic complete episodes, with deliberately distinct mounts."""
    rows = []
    for episode in range(18):
        first = [1., episode / 20., 0., 0., 0., 0., 0.]
        rig = [diagnostic.decode_mount(first)]
        for position in range(1, 7):
            action = first if position == 1 else [-1., -.5, .5, .5, -.5, .5, -.5]
            rows.append(dict(timestep=3853 + episode * 6 + position - 1,
                episode_decision=position, action=action, terminal=position == 6,
                information=dict(requested_rig=deepcopy(rig), physical_camera_count=1)))
    return rows


class CameraAdditionTest(unittest.TestCase):
    def test_episode_selection_is_by_timestep_with_lower_middle(self):
        episodes = diagnostic.select_episodes(ledger())
        self.assertEqual([episode[0]['timestep'] for episode in episodes], [3853, 3901, 3955])

    def test_missing_duplicate_or_broken_episode_is_rejected(self):
        rows = ledger()
        for broken in (rows[:-1], rows[:1] + rows, rows[:20] + rows[21:]):
            with self.assertRaises(ValueError):
                diagnostic.select_episodes(broken)
        rows[5]['terminal'] = False
        with self.assertRaises(ValueError):
            diagnostic.select_episodes(rows)

    def test_skip_flip_preserves_six_physical_parameters(self):
        skip = [-1., -.2, .3, -.4, .5, -.6, .7]
        add = [1.] + skip[1:]
        np.testing.assert_array_equal(diagnostic.decode_mount(skip), diagnostic.decode_mount(add))
        with self.assertRaises(ValueError):
            diagnostic.decode_mount([0.] * 6)
        with self.assertRaises(ValueError):
            diagnostic.decode_mount([2.] + [0.] * 6)

    def test_random_bank_is_fixed_and_every_addition_keeps_first_view(self):
        episodes = diagnostic.select_episodes(ledger())
        plan = diagnostic.build_rigs(episodes)
        self.assertEqual(plan, diagnostic.build_rigs(episodes))
        self.assertEqual(len(plan['rigs']), 21)
        self.assertFalse(plan['unavailable'])
        for episode in episodes:
            rows = [row for row in plan['rigs'] if row['episode_start'] == episode[0]['timestep']]
            self.assertEqual(len(rows), 7)
            baseline = rows[0]['rig'][0]
            for row in rows:
                self.assertEqual(row['rig'][0], baseline)
            randoms = [row['rig'][1] for row in rows if row['condition'] == 'random']
            self.assertEqual(randoms, plan['sampling']['bank'])
        self.assertNotEqual(plan['sampling']['bank'], diagnostic.build_rigs(episodes, seed=7)['sampling']['bank'])

    def test_missing_second_action_is_unavailable_not_substituted(self):
        episodes = diagnostic.select_episodes(ledger())
        del episodes[0][1]['action']
        plan = diagnostic.build_rigs(episodes)
        self.assertEqual(len(plan['unavailable']), 1)
        self.assertEqual(plan['unavailable'][0]['episode_start'], 3853)
        self.assertEqual(len(plan['rigs']), 20)

    def test_positive_second_gate_is_rejected_and_native_gate_flip_agrees(self):
        from av_rig_design.pipeline.environment import MultiTaskCameraEnv
        from av_rig_design.camera_design.space import camera_action_spec
        episodes = diagnostic.select_episodes(ledger())
        for record in diagnostic.build_rigs(episodes)['rigs']:
            if record['condition'] != 'skipped':
                continue
            self.assertEqual(record['saved_action'][1:], record['forced_action'][1:])
            env = object.__new__(MultiTaskCameraEnv)
            env.ranges, env.fixed = camera_action_spec(False)
            env.single_cam, env.cam_threshold = False, .5
            env.cameras = deepcopy(record['rig'][:1])
            env._apply_action(record['saved_action'])
            self.assertEqual(env.cameras, record['rig'][:1])
            env._apply_action(record['forced_action'])
            self.assertEqual(env.cameras, record['rig'])
        episodes[0][1]['action'][0] = 1.
        with self.assertRaisesRegex(ValueError, 'not a saved skip'):
            diagnostic.build_rigs(episodes)

    def test_local_source_parity_and_semantic_fingerprint(self):
        # Check source-parity enforcement itself without an SCC source snapshot.
        checks = diagnostic.verify_source_parity(ROOT)
        self.assertIn('av_rig_design/evaluation/metrics.py', checks)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'function.py'
            path.write_text('def f():\n    return 0.4\n')
            first = diagnostic._ast_definition(path, 'f')
            path.write_text('def f():\n    # explanatory comment\n    return 0.4\n')
            self.assertEqual(first, diagnostic._ast_definition(path, 'f'))
            path.write_text('def f():\n    return 0.5\n')
            self.assertNotEqual(first, diagnostic._ast_definition(path, 'f'))

    def test_pair_requires_unchanged_rgb_calibration_labels_and_scene(self):
        provider = CaptureProvider()
        first = [[0., 0., 1.5, 0., 0., 90.]]
        baseline = provider.capture(first, 'design_validation')
        candidate = provider.capture(first + [[1., 0., 1.5, 0., 90., 70.]], 'design_validation')
        diagnostic.assert_paired_cases(baseline, candidate)
        # A valid second camera must never conceal a changed first camera or target.
        for group, key in [('inputs', 'image'), ('inputs', 'intrinsics'),
                           ('inputs', 'extrinsics'), ('targets', 'vehicle_bev'),
                           ('targets', 'lane_bev'), ('targets', 'lane_valid')]:
            changed = deepcopy(candidate)
            array = changed[0][group][key]
            array.flat[0] = (not array.flat[0]) if array.dtype == bool else array.flat[0] + 1
            with self.assertRaises(ValueError):
                diagnostic.assert_paired_cases(baseline, changed)
        changed = deepcopy(candidate)
        changed[0]['metadata']['scene_signature'] = 'different-scene'
        with self.assertRaises(ValueError):
            diagnostic.assert_paired_cases(baseline, changed)

    def test_capture_cache_checks_content_and_plan_identity(self):
        cases = CaptureProvider().capture([[0., 0., 1.5, 0., 0., 90.]], 'design_validation')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / 'cache'
            diagnostic.save_cases(directory, cases, 'a' * 64)
            loaded = diagnostic.load_cases(directory, 'a' * 64)
            diagnostic.assert_paired_cases(cases, loaded)
            with self.assertRaises(ValueError):
                diagnostic.load_cases(directory, 'b' * 64)
            payload = next(directory.glob('*.npz'))
            payload.write_bytes(payload.read_bytes() + b'corruption')
            with self.assertRaises(ValueError):
                diagnostic.load_cases(directory, 'a' * 64)

    def test_restores_all_buffers_and_freezes_without_optimizer(self):
        original = torch.nn.Linear(2, 1)
        original.register_buffer('grid', torch.zeros(2), persistent=False)
        original.register_buffer('running', torch.zeros(1))
        saved = deepcopy(original)
        with torch.no_grad():
            saved.weight.fill_(3.)
            saved.grid.fill_(4.)
            saved.running.fill_(5.)
        state = dict(model=saved.state_dict(), buffers=dict(saved.named_buffers()), provenance={})
        module = types.ModuleType('av_rig_design.perception.cvt')
        module.load_multitask_from_stage2 = lambda *args, **kwargs: deepcopy(original)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'checkpoint.json').write_text(json.dumps(dict(provenance={}, chunk_size=36)))
            torch.save(dict(timesteps=3852, provenance={}, chunk_size=36, perception=state), root / 'training.pt')
            with patch.dict(sys.modules, {'av_rig_design.perception.cvt': module}):
                models = diagnostic.load_models(dict(bundle=root, stage1=root/'unused1', stage2=root/'unused2'))
            self.assertTrue(torch.equal(models['step3852'].grid, saved.grid))
            self.assertTrue(torch.equal(models['step3852'].running, saved.running))
            self.assertTrue(torch.equal(models['step3852'].weight, saved.weight))
            self.assertTrue(torch.equal(models['original_stage2'].grid, original.grid))
            for model in models.values():
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_first_view_subset_preserves_frame_targets_and_removes_second_visibility(self):
        from av_rig_design.simulation.contracts import validate_capture_case
        provider = CaptureProvider()
        rig = [[0., 0., 1.5, 0., 0., 90.], [1., 0., 1.5, 0., 90., 70.]]
        cases = provider.capture(rig, 'design_validation')
        cases[0]['inputs']['image'][:, 0] = .25
        cases[0]['inputs']['image'][:, 1] = .75
        visible = cases[0]['metadata']['signal_visibility'][1]
        invisible = cases[1]['metadata']['signal_visibility'][0]
        cases[0]['metadata']['signal_visibility'] = [deepcopy(invisible), deepcopy(visible)]
        cases[0]['metadata']['signal_any_in_fov'] = True
        baseline = diagnostic.first_view_cases(cases)
        self.assertFalse(baseline[0]['metadata']['signal_visible'])
        self.assertEqual(baseline[0]['metadata']['signal_any_in_fov'], invisible['in_fov'])
        for a, b in zip(baseline, cases):
            validate_capture_case(a, 'design_validation', provider.partitions, 'live', rig[:1])
            self.assertEqual(a['inputs']['image'].shape, (1, 1, 3, 224, 400))
            self.assertEqual(a['metadata']['source_capture_rig'], rig)
            for key in a['targets']:
                np.testing.assert_array_equal(a['targets'][key], b['targets'][key])
        diagnostic.assert_paired_cases(baseline, cases)
        baseline[0]['inputs']['image'].fill(0)
        self.assertTrue(np.all(cases[0]['inputs']['image'][:, 0] == .25))
        stale = diagnostic.first_view_cases(cases)
        stale[0]['metadata']['snapshot_frame'] += 1
        with self.assertRaisesRegex(ValueError, 'frame/world differs'):
            diagnostic.assert_paired_cases(stale, cases)

    def test_deltas_use_each_additions_own_model_and_capture_baseline(self):
        rows = []
        for model in ('initial', 'adapted'):
            for episode in (3853, 3901, 3955):
                for index, difference in enumerate((-.1, -.05, 0., .05, .1)):
                    # Baselines vary across captures; sharing one would corrupt deltas.
                    base = (.1 if model == 'initial' else .6) + index * .02
                    for condition, offset in (('baseline', 0.), ('random', difference)):
                        rows.append(dict(model=model, episode_start=episode,
                            pair_id=f'{episode}-{index}', condition=condition,
                            vehicle_iou=base+offset, lane_iou=base-offset/2,
                            reward=base+offset/4))
        summary = diagnostic.summarize_rows(rows)
        self.assertEqual(len(summary), 6)
        for row in summary:
            self.assertEqual(row['increased_reward'], 2)
            self.assertEqual(row['decreased_reward'], 2)
            self.assertEqual(row['unchanged_reward'], 1)

    def test_synthetic_cached_scoring_writes_both_models_and_paired_deltas(self):
        from tests.evaluation.test_evaluation import CanonicalEvaluationProvider
        from tests.fixtures.pipeline import TinyPM
        provider = CanonicalEvaluationProvider()
        plan = diagnostic.build_rigs(diagnostic.select_episodes(ledger()))
        # Two additions have different first-view RGB; each needs its own baseline.
        plan['rigs'] = plan['rigs'][:3]
        plan['scene_ids'] = ['design_validation0', 'design_validation1']
        plan['plan_sha256'] = 'a'*64
        by_name = {r['rig_id']: r['rig'] for r in plan['rigs']}
        class SpyPM(TinyPM):
            def forward(self, inputs):
                self.assertions = (not self.training, not torch.is_grad_enabled(),
                                   all(not p.requires_grad for p in self.parameters()))
                assert all(self.assertions)
                result = super().forward(inputs)
                score = (inputs['image'].mean() - .4) * 10
                result['bev'] = score.expand(1, 1, 200, 200)
                return result
        models = {'original_stage2': SpyPM().eval(), 'step3852': SpyPM().eval()}
        loaded = []
        def cached(path, _):
            loaded.append(path.name)
            cases = provider.capture(by_name[path.name], 'design_validation')
            for case in cases:
                case['inputs']['image'][:, 0] = .2 if path.name.endswith('skipped') else .8
                case['inputs']['image'][:, 1] = 1.
            return cases
        for model in models.values():
            model.requires_grad_(False)
        with tempfile.TemporaryDirectory() as temporary:
            args = types.SimpleNamespace(render=False, inputs=Path(temporary),
                output=Path(temporary), captures=Path(temporary)/'unused')
            with patch.object(diagnostic, 'load_models', return_value=models), \
                 patch.object(diagnostic, 'make_provider', return_value=provider), \
                 patch.object(diagnostic, 'load_cases', side_effect=cached), \
                 redirect_stdout(io.StringIO()):
                diagnostic.run(args, plan, {'_local_paths': {}}, {})
            result = json.loads((args.output/'results.json').read_text())
            self.assertEqual(len(result['rows']), 8)
            self.assertEqual(len(loaded), 2)
            self.assertTrue(all(not name.endswith('baseline') for name in loaded))
            for row in result['rows']:
                expected = .5 if row['condition'] == 'skipped' else 0.
                self.assertEqual(row['delta_reward'], expected)
            self.assertEqual(json.loads((args.output/'complete.json').read_text())['captured_rigs'], 2)
            self.assertEqual(json.loads((args.output/'complete.json').read_text())['status'], 'passed')
            self.assertTrue(provider.closed)
            for model in models.values():
                self.assertEqual(model.assertions, (True, True, True))
                self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_global_scene_check_rejects_changed_later_baseline_and_keeps_primary_error(self):
        from tests.evaluation.test_evaluation import CanonicalEvaluationProvider
        from tests.fixtures.pipeline import TinyPM
        provider = CanonicalEvaluationProvider()
        plan = diagnostic.build_rigs(diagnostic.select_episodes(ledger()))
        plan['rigs'] = [row for row in plan['rigs'] if row['condition'] == 'skipped'][:2]
        plan.update(scene_ids=['design_validation0', 'design_validation1'], plan_sha256='a'*64)
        by_name = {r['rig_id']: r['rig'] for r in plan['rigs']}
        def cached(path, _):
            cases = provider.capture(by_name[path.name], 'design_validation')
            if '3901' in path.name:
                cases[0]['metadata']['scene_signature'] = 'different-weather-or-actors'
            return cases
        models = {name: TinyPM().eval().requires_grad_(False) for name in ('original_stage2', 'step3852')}
        with tempfile.TemporaryDirectory() as temporary:
            args = types.SimpleNamespace(render=False, inputs=Path(temporary),
                output=Path(temporary), captures=Path(temporary)/'unused')
            with patch.object(diagnostic, 'load_models', return_value=models), \
                 patch.object(diagnostic, 'make_provider', return_value=provider), \
                 patch.object(diagnostic, 'load_cases', side_effect=cached), \
                 patch.object(provider, 'close', side_effect=RuntimeError('cleanup failure')), \
                 redirect_stdout(io.StringIO()), \
                 unittest.mock.patch('sys.stderr', new_callable=io.StringIO), \
                 self.assertRaisesRegex(ValueError, 'changed across the diagnostic panel'):
                diagnostic.run(args, plan, {'_local_paths': {}}, {})
            self.assertFalse((args.output/'complete.json').exists())

    def test_nonpersistent_buffer_mutation_cannot_publish_success(self):
        from tests.evaluation.test_evaluation import CanonicalEvaluationProvider
        from tests.fixtures.pipeline import TinyPM
        class MutatingPM(TinyPM):
            def __init__(self):
                super().__init__()
                self.register_buffer('grid', torch.zeros(1), persistent=False)
            def forward(self, inputs):
                self.grid.add_(1)
                return super().forward(inputs)
        provider = CanonicalEvaluationProvider()
        plan = diagnostic.build_rigs(diagnostic.select_episodes(ledger()))
        plan['rigs'] = plan['rigs'][1:2]
        plan.update(scene_ids=['design_validation0', 'design_validation1'], plan_sha256='a'*64)
        model = MutatingPM().eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as temporary:
            args = types.SimpleNamespace(render=False, inputs=Path(temporary),
                output=Path(temporary), captures=Path(temporary)/'unused')
            with patch.object(diagnostic, 'load_models', return_value={'original_stage2': model}), \
                 patch.object(diagnostic, 'make_provider', return_value=provider), \
                 patch.object(diagnostic, 'load_cases', return_value=provider.capture(plan['rigs'][0]['rig'], 'design_validation')), \
                 self.assertRaisesRegex(RuntimeError, 'Frozen model parameters or buffers changed'):
                diagnostic.run(args, plan, {'_local_paths': {}}, {})
            self.assertFalse((args.output/'complete.json').exists())


if __name__ == '__main__':
    unittest.main()
