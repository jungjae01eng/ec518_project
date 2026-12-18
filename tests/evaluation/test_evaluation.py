"""Reference evaluation arithmetic, frozen state and comparison contracts."""

from copy import deepcopy
import unittest
import numpy as np
import torch

from tests.fixtures.pipeline import CaptureProvider, TinyPM, canonical_fixture
from av_rig_design.evaluation.metrics import evaluate_cases
from av_rig_design.camera_design.rewards import objective_reward
from av_rig_design.evaluation.references import reference_rigs, evaluate_rigs, compare_evaluations


RIG = [[0., 0., 1.5, 0., 0., 90.]]
CHECKPOINT = dict(sha256='a'*64, purpose='unit fixture')


class CanonicalEvaluationProvider(CaptureProvider):
    """Pin synthetic annotation metadata before any candidate reference is scored."""

    def __init__(self, manifest_sha256='c'*64):
        super().__init__()
        self.provenance = dict(CaptureProvider.provenance)
        self.annotations = {}
        self.canonical_contract = dict(protocol='canonical_static_lane_v1', manifest_sha256=manifest_sha256, entries={})
        for role in ('train', 'design_validation'):
            for index in range(2):
                source, contract = canonical_fixture(self.case(RIG, role, index), manifest_sha256)
                self.canonical_contract['entries'].update(contract['entries'])
                self.annotations[role, index] = {key: deepcopy(source['metadata'][key]) for key in
                    ('target_protocol', 'layout_id', 'lane_source_frame', 'ego_world_pose_carla', 'lane_annotation')}

    def capture(self, rig, role):
        cases = super().capture(rig, role)
        for index, case in enumerate(cases):
            case['metadata'].update(deepcopy(self.annotations[role, index]))
            case['metadata'].update(
                fresh_lane_teacher={name: dict(frame=10, world_episode_id='synthetic-world',
                    sha256='e'*64, changed_cells=changed) for name, changed in (('lane_bev', 0), ('lane_valid', 1))},
                lane_validity_semantics='support verified under the fixed annotation configuration')
        return cases


class EvaluationTest(unittest.TestCase):
    def test_two_task_scoring_masks_unknown_cells_and_fails_closed_without_lane_support(self):
        from tests.fixtures.perception import camera_inputs

        class TwoTaskPM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logits = torch.nn.Parameter(torch.tensor([[[[10., -10.], [10., -10.]]]]))
                self.bn = torch.nn.BatchNorm2d(1)

            def forward(self, inputs):
                return dict(bev=self.bn(self.logits), lane=self.bn(self.logits))

        model = TwoTaskPM().train()
        original = deepcopy(model.state_dict())
        case = dict(inputs=camera_inputs(), targets=dict(
            vehicle_bev=torch.tensor([[[[1., 1.], [0., 0.]]]]),
            lane_bev=torch.tensor([[[[1., 0.], [0., 0.]]]]),
            lane_valid=torch.tensor([[[[True, True], [False, False]]]])), metadata={})
        result = evaluate_cases(model, [case], supervision='vehicle_lane')
        self.assertEqual(result['scores'], dict(vehicle=1/3, lane=1., signal=None))
        self.assertEqual(result['counts']['lane']['known_cells'], 2)
        self.assertTrue(model.training)
        for key, value in original.items():
            self.assertTrue(torch.equal(model.state_dict()[key], value))
        empty = deepcopy(case)
        empty['targets']['lane_valid'][:] = False
        with self.assertRaisesRegex(ValueError, 'known lane cells'):
            evaluate_cases(model, [case, empty], supervision='vehicle_lane')
        with self.assertRaises(ValueError):
            evaluate_cases(model, [], supervision='vehicle_lane')
        missing = deepcopy(case); del missing['targets']['lane_bev']
        with self.assertRaises((KeyError, ValueError)):
            evaluate_cases(model, [missing], supervision='vehicle_lane')

    def test_vehicle_only_scoring_pools_counts_and_does_not_claim_signal_absence(self):
        class VehiclePM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bn = torch.nn.BatchNorm2d(3)

            def forward(self, inputs):
                image = self.bn(inputs['image'][:, 0])
                return {'bev': image[:, :1, :200, :200] * 0 + 1}

        model = VehiclePM().train()
        original = deepcopy(model.state_dict())
        cases = [CaptureProvider().case(RIG, 'design_validation', i) for i in range(2)]
        for index, case in enumerate(cases):
            truth = case['targets']['vehicle_bev']
            truth.fill(0)
            truth[:, :, :100 * (index + 1)] = 1
            case['targets'] = {'vehicle_bev': truth}
            case['metadata'] = {}  # Scoring never requires or fabricates auxiliary evidence.
        result = evaluate_cases(model, cases, supervision='vehicle')
        self.assertEqual(result['scores'], dict(vehicle=.75, lane=None, signal=None))
        self.assertEqual(result['counts']['vehicle'], dict(tp=60000, fp=20000, fn=0, known_cells=80000))
        for key in ('absent_count', 'signal_visibility', 'signal_observation', 'phase_counts'):
            self.assertIsNone(result[key])
        self.assertTrue(model.training)
        self.assertTrue(model.bn.training)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[name]), name)

    def test_canonical_evaluation_reports_annotation_lineage_separately_and_rejects_mixing(self):
        rigs = reference_rigs(RIG, 1)
        canonical = evaluate_rigs(TinyPM(), CanonicalEvaluationProvider(), rigs, CHECKPOINT)
        self.assertEqual(canonical['target_protocol'], 'canonical_static_lane_v1')
        self.assertEqual(canonical['canonical_manifest_sha256'], 'c'*64)
        for row in canonical['rows']:
            for frame in row['frames']:
                self.assertEqual(frame['frame'], 10)
                self.assertEqual(frame['label_frame'], 10)
                self.assertEqual(frame['signal_frame'], 10)
                self.assertEqual(frame['lane_source_frame'], 77)
                self.assertEqual(frame['lane_annotation']['source_frame'], 77)
                self.assertEqual(frame['lane_annotation']['source_world_episode_id'], 'annotation-world')
                self.assertNotEqual(frame['world_episode_id'], frame['lane_annotation']['source_world_episode_id'])
                self.assertEqual(frame['fresh_lane_teacher']['lane_valid'],
                    dict(frame=10, world_episode_id='synthetic-world', sha256='e'*64, changed_cells=1))
                self.assertEqual(frame['fresh_lane_teacher']['lane_bev']['changed_cells'], 0)
                self.assertEqual(frame['lane_validity_semantics'],
                    'support verified under the fixed annotation configuration')
        fresh = evaluate_rigs(TinyPM(), CaptureProvider(), rigs, CHECKPOINT)
        self.assertEqual(fresh['target_protocol'], 'fresh_same_frame_v1')
        self.assertIsNone(fresh['canonical_manifest_sha256'])
        with self.assertRaises(ValueError):
            compare_evaluations([fresh, canonical])
        different_asset = evaluate_rigs(TinyPM(), CanonicalEvaluationProvider('d'*64), rigs, CHECKPOINT)
        with self.assertRaises(ValueError):
            compare_evaluations([canonical, different_asset])

    def test_observation_success_keeps_invisible_unknown_and_excludes_absence(self):
        provider = CaptureProvider()
        cases = [provider.case(RIG, 'design_validation', 0) for _ in range(5)]
        for index, (case, visible, state) in enumerate(zip(cases, (True, False, None, True, None), (0, 0, 0, 1, -1))):
            eligible = state >= 0
            case['targets']['signal_state'][0] = state
            case['targets']['signal_eligible'][0] = eligible
            case['metadata']['signal_visible'] = visible
            case['metadata']['signal_visibility'] = [dict(visible=visible, in_fov=visible,
                visibility_valid=visible is not None, projection_valid=visible is not None,
                occlusion_checked=visible is True)]
        result = evaluate_cases(TinyPM(), cases)
        self.assertEqual(result['scores']['signal'], .75)
        self.assertEqual(result['signal_observation']['success'], .25)
        self.assertEqual(result['signal_observation']['upper'], .5)
        self.assertEqual(result['signal_observation']['eligible'], 4)
        self.assertEqual(result['absent_count'], 1)
        self.assertEqual(objective_reward(result, 'signal', {}), .75)

    def test_seeded_random_references_preserve_count_and_global_rng(self):
        np.random.seed(52); state = deepcopy(np.random.get_state())
        records = reference_rigs(RIG, random_count=4, seed=91)
        self.assertEqual(records, reference_rigs(RIG, random_count=4, seed=91))
        self.assertEqual(len(records), 5)
        self.assertTrue(all(len(row['rig']) == 1 for row in records))
        np.testing.assert_array_equal(state[1], np.random.get_state()[1])
        self.assertTrue(all(row['sampling']['camera_count'] == 1 for row in records[1:]))

    def test_reference_scoring_is_frozen_and_retains_every_random_rig(self):
        model = TinyPM().train()
        model.register_buffer('persistent', torch.ones(1))
        model.register_buffer('grid', torch.ones(1), persistent=False)
        provider = CaptureProvider()
        rigs = reference_rigs(RIG, random_count=3, seed=4)
        report = evaluate_rigs(model, provider, rigs, CHECKPOINT)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(model.grid, torch.ones(1)))
        self.assertEqual(provider.calls, 4)
        self.assertEqual([row['rig'] for row in report['rows']], [row['rig'] for row in rigs])
        combined = compare_evaluations([report])
        self.assertEqual(combined['random_distribution']['signal']['rigs'], 3)
        self.assertEqual(combined['random_distribution']['signal']['mean'], .5)

    def test_mismatched_rig_scene_split_or_frozen_state_is_rejected(self):
        rigs = reference_rigs(RIG, 1)
        for kind in ('rig', 'scene', 'split'):
            provider = CaptureProvider()
            def transform(cases, role):
                if kind == 'rig': cases[0]['metadata']['rig_configuration'][0][0] += .2
                elif kind == 'scene' and provider.calls == 2: cases[0]['metadata']['scene_signature'] = 'changed'
                elif kind == 'split': cases[0]['metadata']['split'] = 'test'
            provider.transform = transform
            with self.assertRaises(ValueError):
                evaluate_rigs(TinyPM(), provider, rigs, CHECKPOINT)
        class MutatingPM(TinyPM):
            def forward(self, inputs):
                self.grid.add_(1)
                return super().forward(inputs)
        model = MutatingPM(); model.register_buffer('grid', torch.zeros(1), persistent=False)
        with self.assertRaisesRegex(RuntimeError, 'changed PM'):
            evaluate_rigs(model, CaptureProvider(), rigs, CHECKPOINT)

    def test_comparator_rejects_count_state_panel_and_protocol_confounding(self):
        first = evaluate_rigs(TinyPM(), CaptureProvider(), reference_rigs(RIG, 1), CHECKPOINT)
        for field, value in (('threshold', .5), ('panel_sha256', 'b'*64), ('model_state_sha256', 'c'*64)):
            changed = deepcopy(first); changed[field] = value
            with self.assertRaises(ValueError): compare_evaluations([first, changed])
        changed = deepcopy(first); changed['rows'][0]['camera_count'] = 2
        with self.assertRaisesRegex(ValueError, 'camera counts'): compare_evaluations([first, changed])
        declaration = dict(kind='equal_adaptation', training_split='train', common_initializer_sha256='d'*64,
            optimizer_updates=5, loss_coefficients=dict(vehicle=1., signal=1., lane=1.), training_protocol='same documented protocol')
        report = evaluate_rigs(TinyPM(), CaptureProvider(), [dict(rig_id='selected', condition='optimized', rig=RIG)],
                               CHECKPOINT, pm_regime=declaration)
        self.assertIn('declaration_only', compare_evaluations([report])['adaptation_verification'])
        wrong = deepcopy(report); wrong['pm_regime']['optimizer_updates'] = 6
        with self.assertRaises(ValueError): compare_evaluations([report, wrong])

    def test_mixed_objectives_preserve_labels_and_do_not_pool_reused_random_rigs(self):
        base = evaluate_rigs(TinyPM(), CaptureProvider(), reference_rigs(RIG, 3, seed=19), CHECKPOINT,
                             objective_label='lane')
        self.assertEqual(base['rows'][0]['diagnostic_rewards']['lane'], base['rows'][0]['metrics']['scores']['lane'])
        reports = []
        # Synthetic report scores isolate aggregation from the PM's predictions.
        objectives = (('vehicle', .1), ('lane', .3), ('signal', .5), ('joint', .9))
        for objective, score in objectives:
            report = deepcopy(base)
            report['objective_label'] = objective
            for row in report['rows']:
                row['objective_label'] = objective
                row['metrics']['scores']['signal'] = score
            reports.append(report)
        comparison = compare_evaluations(reports)
        self.assertIsNone(comparison['random_distribution'])
        self.assertEqual(comparison['unique_random_rig_configurations'], 3)
        for objective, score in objectives:
            summary = comparison['random_distributions_by_objective'][objective]['signal']
            self.assertEqual(summary['rigs'], 3)
            self.assertAlmostEqual(summary['mean'], score)
            self.assertEqual(sum(row['objective_label'] == objective for row in comparison['rows']), 4)
        with self.assertRaisesRegex(ValueError, 'Duplicate rig identity'):
            compare_evaluations([reports[0], deepcopy(reports[0])])

    def test_module_classes_are_part_of_the_architecture_comparison(self):
        class DifferentOperationPM(TinyPM):
            def forward(self, inputs):
                outputs = super().forward(inputs)
                outputs['signal'] = -outputs['signal']
                return outputs
        rigs = reference_rigs(RIG, 1)
        first = evaluate_rigs(TinyPM(), CaptureProvider(), rigs, CHECKPOINT)
        changed = evaluate_rigs(DifferentOperationPM(), CaptureProvider(), rigs, CHECKPOINT)
        self.assertEqual(first['model_state_sha256'], changed['model_state_sha256'])
        self.assertNotEqual(first['architecture_sha256'], changed['architecture_sha256'])
        with self.assertRaisesRegex(ValueError, 'architecture_sha256'):
            compare_evaluations([first, changed])

    def test_absent_case_is_masked_but_invisible_eligible_case_remains_in_denominator(self):
        provider = CaptureProvider()
        cases = provider.capture([[0., 0., 1.5, 0., 0., 90.]], 'design_validation')
        absent = deepcopy(cases[0])
        absent['targets']['signal_state'][0] = -1
        absent['targets']['signal_eligible'][0] = False
        absent['metadata']['signal_visible'] = None
        absent['metadata']['signal_visibility'] = [dict(visible=None, in_fov=None,
                                                        visibility_valid=False, projection_valid=False,
                                                        occlusion_checked=False)]
        model = TinyPM().train()
        report = evaluate_cases(model, [absent, cases[1]])
        self.assertTrue(model.training)
        self.assertEqual(report['counts']['signal'], dict(correct=0, eligible=1))
        self.assertEqual(report['scores']['signal'], 0.)
        self.assertEqual(report['absent_count'], 1)
        self.assertEqual(report['signal_visibility']['invisible']['eligible'], 1)


if __name__ == '__main__': unittest.main()
