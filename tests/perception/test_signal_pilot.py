"""CPU fixtures for the manual pilot. Never read research datasets or checkpoints."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

# These scripts are also directly executable, so resolve their sibling import as the CLI does.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import evaluate_signal_pilot as pilot
import signal_pilot_locator as locator
import signal_pilot_panel as panel
sys.path.pop(0)


class Probe:
    """Record fitted inputs and make deterministic synthetic predictions."""
    def fit(self, x, y):
        self.x, self.y = np.array(x), np.array(y)
        return self

    def decision_function(self, x):
        return np.asarray(x)[:, 0]

    def predict(self, x):
        return np.zeros(len(x), dtype=int)


def features(value=0):
    dense = np.zeros((6, 28, 50, 2), dtype=np.float32)
    dense[3, 10, 20, 0] = 2 + value
    return dict(dense=dense, rgb=np.full((6, 224, 400, 3), 30+value, dtype=np.uint8),
                pooled=np.full((6, 4), value, dtype=float), logits=np.zeros((6, 3)))


def scenes():
    return [dict(sample_id=f's-{i}', scene_seed=i, sha256=str(i), junction=str(i//4),
                 state=i%4-1, heads=[] if i%4 == 0 else [(10, 0, [4, 4, 12, 20])],
                 invisible_views=[1]) for i in range(12)]


class SignalPilotTests(unittest.TestCase):
    def test_predicted_crop_independent_of_held_annotations(self):
        f = features()
        fitted = (Probe(), [8, 16], 1, Probe(), Probe(), Probe())
        prediction = pilot.predict(fitted, f)
        self.assertEqual(prediction['predicted_view'], 3)
        self.assertEqual(prediction['predicted_box'], [160, 76, 168, 92])
        original = scenes()[1]
        changed = dict(original, state=2, heads=[(999, 5, [0, 0, 400, 224])], invisible_views=[3])
        a, b = pilot.score(fitted, f, original), pilot.score(fitted, f, changed)
        for key in ('predicted_view', 'predicted_box', 'predicted_crop', 'detected', 'locator_score', 'cutoff'):
            self.assertEqual(a[key], b[key])
            self.assertEqual(a[key], prediction[key])
        self.assertNotEqual(a['truth'], b['truth'])
        # Abstention must depend on the trained cutoff, not held-out visibility.
        self.assertEqual(pilot.predict((Probe(), [8, 16], 3, Probe(), Probe(), Probe()), f)['predicted_crop'], -1)

    def test_fold_partition_and_duplicate_rejection(self):
        rows = scenes()
        held_all = []
        for group, train, held in pilot.junction_folds(rows):
            self.assertFalse(set(train) & set(held))
            self.assertEqual(set(train) | set(held), set(range(len(rows))))
            self.assertTrue(all(rows[i]['junction'] != group for i in train))
            held_all.extend(held)
        self.assertEqual(sorted(held_all), list(range(len(rows))))
        for key in ('sample_id', 'scene_seed', 'sha256'):
            broken = deepcopy(rows)
            broken[4][key] = broken[0][key]
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                list(pilot.junction_folds(broken))
        with self.assertRaisesRegex(ValueError, 'Missing training support'):
            list(pilot.junction_folds(rows[:4]))

    def test_fit_excludes_held_features_labels_boxes_and_calibration(self):
        rows = scenes()
        fs = [features(i) for i in range(len(rows))]
        _, train, held = next(pilot.junction_folds(rows))
        def fit():
            with patch.object(pilot, 'classifier', side_effect=Probe):
                return pilot.train_fold(rows, fs, train)
        before = fit()
        for i in held:
            rows[i].update(state=999, heads=[(10, 5, [0, 0, 400, 224])])
            fs[i] = features(100)
        after = fit()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2], after[2])
        for i in (0, 3, 4, 5):
            np.testing.assert_array_equal(before[i].x, after[i].x)
            np.testing.assert_array_equal(before[i].y, after[i].y)

    def test_absence_requires_actual_unambiguous_junction(self):
        roads = {'1': '-1', '2': '100', '3': '200'}
        aux = dict(path_complete=True, path_end_reason='junction_reached',
                   ego_path=[{'road_id': 1}, {'road_id': 2}])
        self.assertEqual(panel.absence_junction(aux, roads), '100')
        for change in ({'path_complete': False}, {'path_end_reason': 'range_limit'},
                       {'ego_path': [{'road_id': 1}]}, {'ego_path': [{'road_id': 999}]},
                       {'ego_path': [{'road_id': 3}, {'road_id': 2}]}):
            self.assertIsNone(panel.absence_junction(dict(aux, **change), roads))

    def test_heads_reject_invalid_geometry_and_unverified_visibility(self):
        head = dict(projected_hull_pixels=[[1, 2], [3, 2], [3, 4]], matched_semantic_depth_pixels=3)
        info = dict(visible=True, visibility_valid=True, heads=[head])
        self.assertEqual(panel.verified_heads({'visibility': [info]}), [(3, 0, [1, 2, 3, 4])])
        for change in ({'matched_semantic_depth_pixels': -1}, {'matched_semantic_depth_pixels': 0},
                       {'projected_hull_pixels': [[1, 2, 3]]*3},
                       {'projected_hull_pixels': [[np.nan, 1]]*3}):
            self.assertEqual(panel.verified_heads({'visibility': [dict(info, heads=[dict(head, **change)])]}), [])
        self.assertEqual(panel.verified_heads({'visibility': [dict(info, visibility_valid=False)]}), [])

    def test_extraction_preserves_parameters_and_all_buffers(self):
        pm = nn.Module()
        pm.cvt = nn.Module()
        enc = pm.cvt.encoder = nn.Module()
        enc.norm = nn.Identity()
        enc.backbone = nn.Module()
        enc.backbone.layers = nn.Sequential(nn.BatchNorm2d(3), nn.AvgPool2d(8))
        enc.backbone.idx_pick = [1]
        enc.down = nn.Identity()
        pm.signal_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 3))
        pm.lane_head = nn.Linear(3, 1)
        pm.register_buffer('grid', torch.ones(2), persistent=False)
        pm.eval().requires_grad_(False)
        original = pilot._state_hashes(pm)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'train').mkdir()
            np.savez(root/'train/sample.npz', image=np.zeros((6, 3, 224, 400), dtype=np.uint8),
                     intrinsics=np.tile(np.eye(3), (6, 1, 1)), extrinsics=np.tile(np.eye(4), (6, 1, 1)),
                     camera_ego_poses_carla=np.tile(np.eye(4), (6, 1, 1)), camera_fov_degrees=np.ones(6))
            with patch.object(pilot, 'validate_camera_geometry'):
                result = pilot.extract(pm, root, {'path': 'sample.npz'})
                self.assertEqual(result['dense'].shape, (6, 28, 50, 6))
                self.assertEqual(pilot._state_hashes(pm), original)
                # Native parity must work with absent or arbitrary held-out annotations.
                def native_forward(inputs):
                    image = inputs['image'][0]
                    shallow = enc.down(enc.backbone.layers(enc.norm(image)))
                    return {'signal': pm.signal_head(shallow).mean(0, keepdim=True)}
                with patch.object(pm, 'forward', side_effect=native_forward) as forward:
                    absent = pilot.extract(pm, root, {'path': 'sample.npz', 'heads': []}, verify_native=True)
                    altered = pilot.extract(pm, root, {'path': 'sample.npz', 'heads': None,
                                                       'state': 999, 'invisible_views': None}, verify_native=True)
                    self.assertEqual([call.args[0]['image'].shape[1] for call in forward.call_args_list],
                                     [6, 1, 6, 1])
                for key in result:
                    np.testing.assert_array_equal(result[key], absent[key])
                    np.testing.assert_array_equal(result[key], altered[key])
                self.assertEqual(pilot._state_hashes(pm), original)
                self.assertTrue(all(p.grad is None for p in pm.parameters()))
                pm.train()
                with self.assertRaisesRegex(ValueError, 'frozen PM'):
                    pilot.extract(pm, root, {'path': 'sample.npz'})
                pm.eval().requires_grad_(True)
                with self.assertRaisesRegex(ValueError, 'frozen PM'):
                    pilot.extract(pm, root, {'path': 'sample.npz'})
        pm.grid.add_(1)
        self.assertNotEqual(pilot._state_hashes(pm), original)

    def test_real_classifier_fit_and_fresh_full_image_prediction(self):
        rows = scenes()
        fs = [features(i) for i in range(len(rows))]
        _, train, held = next(pilot.junction_folds(rows))
        fitted = pilot.train_fold(rows, fs, train)
        fresh = fitted[4]
        np.testing.assert_array_equal(fresh[-1].classes_, [0, 1, 2])
        self.assertEqual(fresh[-1].n_features_in_, fs[0]['pooled'].shape[1])
        for i in held:
            result = pilot.score(fitted, fs[i], rows[i])
            expected = int(fresh.predict([fs[i]['pooled'].mean(0)])[0])
            self.assertEqual(result['fresh_full_image'], expected)
            self.assertNotIn('fresh_full', result)

    def test_metrics_count_abstention_as_miss(self):
        rows = [dict.fromkeys(pilot.ARMS, i) | dict(truth=i, detected=False,
                correct_head=False, predicted_crop=-1) for i in range(3)]
        rows.append(dict(truth=-1, detected=True, predicted_crop=0))
        rows.append(dict(truth=-1, detected=False, predicted_crop=-1))
        summary = pilot.summarize(rows)
        self.assertEqual(summary['predicted_crop']['balanced_accuracy'], 0)
        self.assertEqual(summary['predicted_crop']['support'], [1,1,1])
        self.assertEqual(summary['predicted_crop']['confusion_RYG_abstain'], [[0,0,0,1]]*3)
        self.assertEqual(summary['predicted_crop']['absence_false_positives'],
                         dict(count=1, total=2, rate=0.5))
        for arm in pilot.ARMS:
            if arm != 'predicted_crop':
                self.assertEqual(summary[arm]['balanced_accuracy'], 1)
                self.assertIsNone(summary[arm]['absence_false_positives'])
        # Missing predictions must not silently disappear from recall denominators.
        rows[0]['fresh_full_image'] = None
        with self.assertRaisesRegex(ValueError, 'Missing or invalid'):
            pilot.summarize(rows)

    def test_control_crop_rounding_and_grid_geometry(self):
        self.assertEqual(pilot.crop_box((164,84), (8,16)), [160,76,168,92])
        self.assertEqual(pilot.crop_box((1.5,2.5), (3,6)), [0,0,3,6])
        self.assertEqual(pilot.crop_box((399,223), (8,16)), [392,208,400,224])
        self.assertEqual(pilot.crop_box((2.5,4), (3,6), centered=True), [1,1,4,7])
        # A/B/C choose the same verified head, even when D chooses another view.
        scene = dict(scenes()[1], heads=[(10,0,[1,1,4,7]), (5,3,[160,80,168,88])])
        fitted = (Probe(), [3,6], 3, Probe(), Probe(), Probe())
        feature = features()
        baseline = pilot.score(fitted, feature, scene)
        row = pilot.control_predictions(fitted, feature, scene, baseline)
        self.assertEqual(row['arms']['A_exact']['box'], [1,1,4,7])
        self.assertEqual(row['arms']['B_center']['selection_center'], [2.5,4.0])
        self.assertEqual(row['arms']['C_grid']['selection_center'], [4,4])
        self.assertEqual(row['arms']['C_grid']['box'], [3,1,6,7])
        self.assertFalse(row['arms']['C_grid']['center_inside_selected_box'])
        self.assertTrue(row['arms']['D_forced']['center_inside_any_box'])
        self.assertFalse(row['arms']['D_forced']['center_inside_selected_box'])
        self.assertEqual(row['arms']['D_forced']['prediction'], 0)
        self.assertEqual(row['arms']['D_abstain']['prediction'], -1)
        self.assertEqual(row['arms']['D_forced']['box'], baseline['predicted_box'])

    def test_grid_sweep_preserves_origin_ties_bounds_and_original_arms(self):
        for dimension in (400, 224):
            previous = set()
            for spacing in (8, 4, 2, 1):
                points = set(range(4 % spacing, dimension, spacing))
                self.assertTrue(previous <= points)
                previous = points
        for spacing in (8, 4, 2, 1):
            for point in ((0,0), (8,8), (399.5,223.5), (2.5,4)):
                selected = pilot.nearest_grid_point(point, spacing)
                self.assertTrue(all(type(v) is int for v in selected))
                self.assertTrue(0 <= selected[0] < 400 and 0 <= selected[1] < 224)
                self.assertEqual(json.loads(json.dumps(selected)), selected)
        self.assertEqual(pilot.nearest_grid_point((8,8), 8), [4,4])
        self.assertEqual(pilot.nearest_grid_point((6,6), 4), [4,4])
        self.assertEqual(pilot.nearest_grid_point((.5,.5), 1), [0,0])
        self.assertEqual(pilot.nearest_grid_point((399.5,223.5), 1), [399,223])
        with self.assertRaises(ValueError):
            pilot.nearest_grid_point((10,10), 3)
        fitted = (Probe(), [3,6], 3, Probe(), Probe(), Probe())
        feature, scene = features(), scenes()[1]
        baseline = pilot.score(fitted, feature, scene)
        original = pilot.control_predictions(fitted, feature, scene, baseline)
        sweep = pilot.control_predictions(fitted, feature, scene, baseline, (8,4,2,1))
        for name, arm in original['arms'].items():
            self.assertEqual(sweep['arms'][name], arm)
        for spacing in (4,2,1):
            arm = sweep['arms'][pilot.GRID_ARMS[spacing]]
            self.assertEqual(arm['view'], sweep['verified_view'])
            self.assertEqual(arm['box'][2]-arm['box'][0], 3)
            self.assertEqual(arm['box'][3]-arm['box'][1], 6)

    def test_control_metrics_keep_geometric_and_accepted_coverage_separate(self):
        fitted = (Probe(), [8,16], 3, Probe(), Probe(), Probe())
        feature = features()
        rows = []
        for color in range(3):
            scene = dict(scenes()[1], state=color, heads=[(10,3,[160,80,168,88])])
            rows.append(pilot.control_predictions(fitted, feature, scene, pilot.score(fitted, feature, scene)))
        summary = pilot.summarize_control(rows)
        self.assertEqual(summary['D_abstain']['recall'], [0,0,0])
        self.assertEqual(summary['D_abstain']['center_coverage']['selected']['geometric_fraction'], 1)
        self.assertEqual(summary['D_abstain']['center_coverage']['selected']['accepted_fraction'], 0)
        self.assertEqual(summary['D_forced']['center_coverage']['selected']['accepted_fraction'], 1)
        self.assertEqual(summary['A_exact']['recall'], [1,0,0])
        self.assertIsNone(summary['A_exact']['absence_false_positives'])

    def test_control_requires_saved_predictions_to_replay(self):
        expected = dict(sample_id='test', gt_crop=1, predicted_crop=-1, top_crop=2,
                        predicted_view=0, predicted_box=[1,2,3,4], locator_score=1.25, cutoff=2.0)
        pilot.require_prediction_replay(dict(expected), expected)
        for change in ({'gt_crop': 0}, {'predicted_view': 1}, {'predicted_crop': 2},
                       {'predicted_box': [2,2,3,4]}, {'cutoff': 2.01}):
            with self.assertRaisesRegex(ValueError, 'Refit differs'):
                pilot.require_prediction_replay(dict(expected, **change), expected)

    def test_control_reference_checks_exact_payloads_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'data'
            reference = Path(tmp)/'reference'
            (root/'train').mkdir(parents=True)
            reference.mkdir()
            rows = []
            for i in range(200):
                payload = root/'train'/f'{i}.npz'
                payload.write_bytes(str(i).encode())
                rows.append(dict(sample_id=str(i), scene_seed=i, sha256=pilot.native.checksum(payload),
                                 path=payload.name, state=i//60 if i<180 else -1, junction=str(i%2)))
            stage2, donor = Path(tmp)/'stage2', Path(tmp)/'donor'
            stage2.write_bytes(b'stage2')
            donor.write_bytes(b'donor')
            data = dict(panel=rows, predictions=[dict(sample_id=r['sample_id']) for r in rows], metrics={},
                        checkpoint=dict(checkpoint_sha256=pilot.native.checksum(stage2),
                                        stage1_checkpoint_sha256=pilot.native.checksum(donor)))
            for name, value in data.items():
                (reference/f'{name}.json').write_text(json.dumps(value))
            with patch.object(pilot, 'STAGE2', stage2), patch.object(pilot, 'DONOR', donor):
                saved = pilot.load_control_reference(reference, root)
                self.assertEqual(saved['panel'], rows)
                (root/'train/0.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Changed panel payload'):
                    pilot.load_control_reference(reference, root)
                (root/'train/0.npz').write_bytes(b'0')
                donor.write_bytes(b'changed donor')
                with self.assertRaisesRegex(ValueError, 'Changed reference checkpoint'):
                    pilot.load_control_reference(reference, root)

    def test_control_writes_json_and_figures_with_real_numpy_locator_coordinates(self):
        ss = scenes()
        fs = [features(i) for i in range(len(ss))]
        fitted = (Probe(), np.array([8., 16.]), 3., Probe(), Probe(), Probe())
        predictions = [pilot.score(fitted, f, s) for f, s in zip(fs, ss)]
        pm = nn.Linear(2, 2)
        pm.stage2_provenance = {'fixture': True}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root/'reference'
            reference.mkdir()
            saved = dict(panel=ss, predictions=predictions, metrics={}, checkpoint=pm.stage2_provenance)
            for name, value in saved.items():
                (reference/f'{name}.json').write_text(json.dumps(value, allow_nan=False))
            before = {p.name: p.read_bytes() for p in reference.iterdir()}
            saved['hashes'] = {name: pilot.native.checksum(reference/f'{name}.json') for name in saved}
            args = SimpleNamespace(reference=reference, data=root/'data', output=root/'out')
            # Keep actual locate/control construction, strict JSON writers and figure rendering.
            with patch.object(pilot, 'load_control_reference', return_value=saved), \
                    patch.object(pilot, 'load_multitask_from_stage2', return_value=pm), \
                    patch.object(pilot, 'extract', side_effect=fs), \
                    patch.object(pilot, 'train_fold', return_value=fitted), redirect_stdout(StringIO()):
                pilot.run_control(args)
            outputs = {p.stem: json.loads(p.read_text()) for p in args.output.glob('*.json')}
            self.assertEqual(set(outputs), {'panel', 'predictions', 'metrics', 'provenance'})
            self.assertEqual(len(outputs['predictions']), len(ss))
            for row in outputs['predictions']:
                for arm in ('D_forced', 'D_abstain'):
                    self.assertEqual(row['arms'][arm]['selection_center'], [164, 84])
            self.assertEqual(outputs['metrics']['D_abstain']['support'], [3, 3, 3])
            self.assertTrue(outputs['provenance']['original_prediction_replay'])
            self.assertEqual(len(list(args.output.glob('*.png'))), 3)
            self.assertEqual(before, {p.name: p.read_bytes() for p in reference.iterdir()})
            args.grid_sweep = True
            args.output = root/'grid-sweep'
            with patch.object(pilot, 'load_control_reference', return_value=saved), \
                    patch.object(pilot, 'load_multitask_from_stage2', return_value=pm), \
                    patch.object(pilot, 'extract', side_effect=fs), \
                    patch.object(pilot, 'train_fold', return_value=fitted) as fit, redirect_stdout(StringIO()):
                pilot.run_control(args)
                self.assertEqual(fit.call_count, len(list(pilot.junction_folds(ss))))
            sweep_outputs = {p.stem: json.loads(p.read_text()) for p in args.output.glob('*.json')}
            self.assertEqual(sweep_outputs['provenance']['grid_spacings'], [8,4,2,1])
            self.assertEqual(set(sweep_outputs['metrics']), set(outputs['metrics']) |
                             {'C_grid_4px', 'C_grid_2px', 'C_grid_1px'})
            for name in outputs['metrics']:
                self.assertEqual(outputs['metrics'][name], sweep_outputs['metrics'][name])
            for name in pilot.GRID_ARMS.values():
                self.assertEqual(sweep_outputs['metrics'][name]['support'], [3,3,3])
                self.assertIsNone(sweep_outputs['metrics'][name]['absence_false_positives'])
            self.assertEqual(len(list(args.output.glob('*.png'))), 3)
            self.assertEqual(before, {p.name: p.read_bytes() for p in reference.iterdir()})


            args.mode = 'locator'
            args.grid_sweep = False
            args.output = root/'locator'
            with patch.object(pilot, 'load_control_reference', return_value=saved), \
                    patch.object(pilot, 'load_multitask_from_stage2', return_value=pm), \
                    patch.object(pilot, 'extract', side_effect=fs), \
                    patch.object(pilot, 'train_fold', return_value=fitted), \
                    patch.object(locator, 'fit', return_value=(Probe(), 2.)) as fit, \
                    patch.object(locator, 'locate', return_value=(1., 0, 8, 12)), redirect_stdout(StringIO()):
                pilot.run_control(args)
            self.assertEqual(fit.call_count, len(list(pilot.junction_folds(ss))))
            for call, (_, train, _) in zip(fit.call_args_list, pilot.junction_folds(ss)):
                self.assertEqual(call.args[2], train)
            improved = {p.stem: json.loads(p.read_text()) for p in args.output.glob('*.json')}
            for name in outputs['metrics']:
                self.assertEqual(outputs['metrics'][name], improved['metrics'][name])
            self.assertTrue(improved['provenance']['reader_unchanged'])
            self.assertEqual(improved['metrics']['L_abstain']['recall'], [0, 0, 0])
            self.assertEqual(improved['metrics']['L_abstain']['absence_false_positives']['count'], 0)
            self.assertIsNone(improved['metrics']['L_forced']['absence_false_positives'])
            import joblib
            models = joblib.load(args.output/'fold_models.joblib')
            self.assertEqual(set(models), {s['junction'] for s in ss})
            self.assertTrue(all(pilot.reader_digest(value['reader']) == pilot.reader_digest(fitted[3])
                                for value in models.values()))
            self.assertEqual(before, {p.name: p.read_bytes() for p in reference.iterdir()})

            # All PM state, including nonpersistent buffers, is protected before fitting.
            pm.register_buffer('scratch_grid', torch.zeros(1), persistent=False)
            args.output = root/'mutated-pm'
            def mutated_extraction(*unused, **kwargs):
                pm.scratch_grid.add_(1)
                return fs[0]
            with patch.object(pilot, 'load_control_reference', return_value=saved), \
                    patch.object(pilot, 'load_multitask_from_stage2', return_value=pm), \
                    patch.object(pilot, 'extract', side_effect=mutated_extraction), \
                    patch.object(pilot, 'train_fold') as fit, redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'Frozen PM changed during feature extraction'):
                    pilot.run_control(args)
                fit.assert_not_called()
            self.assertFalse(args.output.exists())

            # A reader mutation must fail before any result directory is published.
            args.output = root/'mutated-reader'
            def mutate_reader(*unused):
                fitted[3].unexpected_update = True
                return Probe(), 2.
            with patch.object(pilot, 'load_control_reference', return_value=saved), \
                    patch.object(pilot, 'load_multitask_from_stage2', return_value=pm), \
                    patch.object(pilot, 'extract', side_effect=fs), \
                    patch.object(pilot, 'train_fold', return_value=fitted), \
                    patch.object(locator, 'fit', side_effect=mutate_reader), \
                    patch.object(locator, 'locate', return_value=(1., 0, 8, 12)), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'Frozen crop reader changed'):
                    pilot.run_control(args)
            self.assertFalse(args.output.exists())


    def test_control_figures_render_without_research_data(self):
        fitted = (Probe(), [8,16], 3, Probe(), Probe(), Probe())
        fs = [features(i) for i in range(3)]
        ss = [dict(scenes()[i+1], state=i) for i in range(3)]
        rows = [pilot.control_predictions(fitted, f, s, pilot.score(fitted, f, s)) for f,s in zip(fs,ss)]
        with tempfile.TemporaryDirectory() as tmp:
            pilot.draw_control_examples(Path(tmp), rows, fs, ss)
            files = list(Path(tmp).glob('*.png'))
            self.assertEqual(len(files), 3)
            self.assertTrue(all(p.read_bytes().startswith(b'\x89PNG') for p in files))


class NativeSignalLocatorTests(unittest.TestCase):
    @staticmethod
    def small_feature(marker=0):
        rgb = np.zeros((2, 12, 16, 3), dtype=np.uint8)
        rgb[0, 6:9, 4:7, 0] = 255
        return dict(rgb=rgb, dense=np.full((2, 2, 2, 2), marker, dtype=np.float32))

    def test_native_detail_and_dense_interpolation(self):
        feature = self.small_feature()
        before = locator._features(feature, 0, [[5, 7]], [3, 3])
        feature['rgb'][0, 7, 5] = [0, 255, 0]
        after = locator._features(feature, 0, [[5, 7]], [3, 3])
        self.assertFalse(np.array_equal(before, after))
        np.testing.assert_array_equal(before[:, -2:], after[:, -2:])
        feature['dense'][0, :, :, 0] = [[0, 8], [16, 24]]
        sampled = locator._features(feature, 0, [[8, 8], [0, 0], [15, 11]], [3, 3])
        self.assertEqual(sampled[0, -2], 12)
        self.assertEqual(sampled[1, -2], 0)
        self.assertTrue(np.isfinite(sampled).all())

    def test_fit_excludes_held_junction_and_unknown_negative_views(self):
        rows = [dict(state=0, heads=[(1, 0, [4, 6, 7, 9])], invisible_views=[1]),
                dict(state=-1, heads=[], invisible_views=[]),
                dict(state=2, heads=[(1, 0, [1, 1, 3, 3])], invisible_views=[0])]
        fs = [self.small_feature(i) for i in range(3)]
        sampled = []
        actual_features = locator._features
        def track(feature, view, points, size):
            sampled.append((id(feature), view))
            return actual_features(feature, view, points, size)
        def run():
            with patch.object(locator, 'make_pipeline', return_value=Probe()), \
                 patch.object(locator, '_features', side_effect=track), \
                 patch.object(locator, 'locate', return_value=(.5, 0, 0, 0)) as infer:
                fitted = locator.fit(rows, fs, [0, 1], [3, 3])
            self.assertEqual(infer.call_count, 1)
            self.assertIs(infer.call_args.args[1], fs[1])
            return fitted
        before = run()
        # The positive-view call supplies only nine local positives, never negatives.
        self.assertEqual(sampled.count((id(fs[0]), 0)), 1)
        self.assertEqual(sampled.count((id(fs[0]), 1)), 1)
        self.assertNotIn(id(fs[2]), [identity for identity, _ in sampled])
        rows[2] = dict(state=999, heads=None, invisible_views=None)
        fs[2] = {'invalid': True}
        after = run()
        np.testing.assert_array_equal(before[0].x, after[0].x)
        np.testing.assert_array_equal(before[0].y, after[0].y)
        self.assertEqual(before[1], after[1])

    def test_prediction_precedes_held_annotation_scoring(self):
        feature = features()
        reader = Probe()
        before = pilot.reader_digest(reader)
        with patch.object(locator, 'locate', return_value=(.5, 0, 8, 12)):
            predicted = pilot.predict_pixel_locator(Probe(), 1., reader, [8, 16], feature)
        a, b = {'arms': {}}, {'arms': {}}
        pilot.add_locator_scores(a, deepcopy(predicted), dict(state=0, heads=[(1, 0, [4, 4, 12, 20])]))
        pilot.add_locator_scores(b, deepcopy(predicted), dict(state=2, heads=[(1, 1, [4, 4, 12, 20])]))
        for name in predicted:
            for key in predicted[name]:
                self.assertEqual(a['arms'][name][key], b['arms'][name][key])
        self.assertTrue(a['arms']['L_forced']['center_inside_any_box'])
        self.assertFalse(b['arms']['L_forced']['center_inside_any_box'])
        self.assertEqual(predicted['L_abstain']['prediction'], -1)
        self.assertEqual(before, pilot.reader_digest(reader))

    def test_actual_fit_and_chunked_annotation_free_scan(self):
        rows = [dict(state=0, heads=[(1, 0, [4, 6, 7, 9])], invisible_views=[1]),
                dict(state=-1, heads=[], invisible_views=[])]
        fs = [self.small_feature(), self.small_feature()]
        fs[1]['rgb'].fill(0)
        model, cutoff = locator.fit(rows, fs, [0, 1], [3, 3])
        with patch.object(locator, 'CHUNK_SIZE', 17):
            score, view, x, y = locator.locate(model, fs[0], [3, 3])
        self.assertTrue(np.isfinite([score, cutoff]).all())
        self.assertIn(view, range(2))
        self.assertIn(x, range(16))
        self.assertIn(y, range(12))
        self.assertEqual((score, view, x, y), locator.locate(model, fs[0], [3, 3]))
        json.dumps([score, view, x, y], allow_nan=False)
        fs[0]['dense'][0, 0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            locator.locate(model, fs[0], [3, 3])


if __name__ == '__main__':
    unittest.main()
