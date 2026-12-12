"""Synthetic learnability checks preserve the established detector's six-epoch fit."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'av_rig_design/cross_view_transformers'))
import signal_detector_learnability as diagnostic
import signal_pilot_detector as detector
import evaluate_signal_detection as downstream
sys.path.pop(0)
sys.path.pop(0)


class LearnabilityTests(unittest.TestCase):
    @staticmethod
    def fixture():
        """One tiny six-view scene with known negatives and an ignored border."""
        rgb = np.random.default_rng(1).integers(0, 256, (6, 12, 12, 3), dtype=np.uint8)
        positive = np.zeros((6, 12, 12), bool)
        positive[0, 4:6, 4:6] = True
        known = np.ones_like(positive)
        known[:, 0] = False
        scene = dict(sample_id='fixture', scene_seed=1, junction='1', state=0,
                     heads=[[4, 0, [4, 4, 6, 6]]], path='fixture.npz', sha256='unused')
        return dict(scene=scene, rgb=rgb, positive=positive, known=known,
                    governing=positive.copy(), meta={})

    def test_dense_variants_share_order_budget_and_ignore_unknowns(self):
        torch.set_num_threads(2)
        item = self.fixture()
        receipts = []
        for variant in ('dense_a', 'dense_b'):
            records = []
            def observe(epoch, model, optimizer, generator, stats):
                records.append(stats)
                scores, loss = diagnostic.score_dense(model, item, 'cpu', 6)
                self.assertEqual(scores.shape, item['positive'].shape)
                self.assertTrue(np.isfinite(loss))
            diagnostic.fit_dense([item], variant, 2, 'cpu', 2, observe)
            self.assertEqual(records[-1]['image_exposures'], 12)
            self.assertEqual(records[-1]['optimizer_updates'], 6)
            receipts.append(records)
        self.assertEqual([r['image_order_sha256'] for r in receipts[0]],
                         [r['image_order_sha256'] for r in receipts[1]])
        changed = dict(item, positive=item['positive'].copy())
        changed['positive'][~item['known']] = True
        models = [diagnostic.fit_dense([v], 'dense_a', 1, 'cpu', 2, lambda *a: None)
                  for v in (item, changed)]
        for key, value in models[0].state_dict().items():
            self.assertTrue(torch.equal(value, models[1].state_dict()[key]))

    def test_dense_synthetic_run_saves_reloadable_artifacts_and_comparison(self):
        torch.set_num_threads(2)
        item = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, baseline = root/'reference', root/'baseline'
            reference.mkdir()
            baseline.mkdir()
            (reference/'panel.json').write_text('[]')
            baseline_record = dict(epoch=0, detection={}, ranking=[], optimizer_updates=0,
                                   dense_pixel_counts_at_0_5=dict(tp=1, fp=2, fn=3))
            args = SimpleNamespace(data=root/'data', reference=reference, panel_run=baseline,
                output=root/'result', baseline_run=baseline, variant='dense_b', device='cpu',
                epochs=1, image_batch_size=2, inference_batch_size=6,
                prepare_only=False, with_reader=True)
            frozen = {reference/'panel.json': diagnostic.native.checksum(reference/'panel.json')}
            import evaluate_signal_detection as downstream
            models = {'1': {'saved_reader': [1.], 'saved_selector': [2.]}}
            context = dict(models=models, probe_digest=downstream.pilot.reader_digest(models),
                           features=[{'rgb': item['rgb']}], extraction_seconds=0.)
            def score_saved(feature, candidates, model):
                self.assertEqual(set(feature), {'rgb'})
                self.assertIs(model, models['1'])
                return [dict(p, association_score=p['score'], color=0) for p in candidates]
            with patch.object(diagnostic, 'load_inputs', return_value=(
                    [item['scene']], [item], frozen, [baseline_record])), \
                    patch.object(diagnostic, 'reader_context', return_value=context), \
                    patch.object(downstream, 'REFERENCE', {}), \
                    patch.object(downstream.pilot, 'STAGE2', reference/'panel.json'), \
                    patch.object(downstream.pilot, 'DONOR', reference/'panel.json'), \
                    patch.object(downstream, 'score_candidates', side_effect=score_saved) as scorer:
                diagnostic.run(args)
                self.assertEqual(scorer.call_count, 2)
            records = [json.loads(s) for s in (args.output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['epoch'] for r in records], [0, 1])
            self.assertEqual(records[-1]['image_exposures'], 6)
            self.assertEqual(records[-1]['optimizer_updates'], 3)
            self.assertEqual(records[-1]['selection']['10']['visible_scenes'], 1)
            self.assertEqual(records[-1]['dense_pixel_counts_at_0_5']['unknown'], 72)
            self.assertEqual(json.loads((args.output/'complete.json').read_text())['status'], 'completed')
            comparison = json.loads((args.output/'comparison.json').read_text())
            self.assertIsNone(comparison['milestones'][-1]['historical_at_same_epoch'])
            self.assertTrue((args.output/'epoch-01'/'fixture.png').is_file())
            self.assertEqual(diagnostic.native.checksum(reference/'panel.json'), frozen[reference/'panel.json'])
            # A fresh interpreter reconstructs the architecture from checkpoint metadata.
            np.save(root/'rgb.npy', item['rgb'])
            script = """
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path.cwd()/'scripts'))
from signal_dense_detector import make_model
torch.set_num_threads(2)
root = Path(sys.argv[1])
saved = torch.load(root/'result/epoch-01.pt', map_location='cpu')
model = make_model({'dense_a':'original1753','dense_b':'unet'}[saved['variant']])
model.load_state_dict(saved['state_dict'])
model.eval()
rgb = torch.from_numpy(np.load(root/'rgb.npy')).permute(0,3,1,2).float()/255
with torch.no_grad():
    np.save(root/'reloaded.npy', model(rgb)[:,0].sigmoid().numpy())
"""
            subprocess.run([sys.executable, '-c', script, str(root)], check=True,
                           cwd=Path(__file__).resolve().parents[2], timeout=30)
            with np.load(args.output/'epoch-01'/'fixture-heatmaps.npz') as maps:
                np.testing.assert_allclose(np.load(root/'reloaded.npy'), maps['probability'], atol=1e-7)

    def test_prepare_only_and_fresh_output_guard(self):
        item = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'reference').mkdir()
            (root/'reference/panel.json').write_text('[]')
            args = SimpleNamespace(data=root/'data', reference=root/'reference', panel_run=root/'old',
                output=root/'prepared', baseline_run=None, variant='dense_a', device='cpu', epochs=1,
                image_batch_size=1, inference_batch_size=6, prepare_only=True, with_reader=False)
            with patch.object(diagnostic, 'load_inputs', return_value=([item['scene']], [item], {}, None)), \
                    patch.object(diagnostic, 'fit_dense', side_effect=AssertionError('No fit permitted')):
                diagnostic.run(args)
                self.assertFalse((args.output/'metrics.jsonl').exists())
                with self.assertRaisesRegex(ValueError, 'fresh output'):
                    diagnostic.run(args)

    def test_frozen_reader_checks_entire_probe_and_nonpersistent_pm_buffer(self):
        import evaluate_signal_detection as downstream
        pm = torch.nn.Linear(2, 1).eval().requires_grad_(False)
        pm.register_buffer('nonpersistent', torch.zeros(1), persistent=False)
        models = {'1': dict(reader={'weights': [1.]}, locator={'weights': [2.]}, crop_size=[2, 2])}
        context = dict(pm=pm, models=models, pm_hashes=downstream.pilot._state_hashes(pm),
                       probe_digest=downstream.pilot.reader_digest(models))
        diagnostic.verify_reader(context)
        pm.nonpersistent.add_(1)
        with self.assertRaisesRegex(RuntimeError, 'perception'):
            diagnostic.verify_reader(context)
        pm.nonpersistent.zero_()
        models['1']['locator']['weights'][0] = 3.
        with self.assertRaisesRegex(RuntimeError, 'selector'):
            diagnostic.verify_reader(context)

    def test_dense_panel_is_exact_pinned_subset_and_baseline_is_immutable(self):
        item = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reference, historical = root/'reference', root/'historical'
            reference.mkdir()
            historical.mkdir()
            for location in (reference, historical):
                diagnostic.write_json(location/'panel.json', [item['scene']])
            diagnostic.write_json(historical/'provenance.json', {})
            (historical/'metrics.jsonl').write_text('{"epoch":0}\n')
            (historical/'epoch-30.pt').write_bytes(b'unchanged archived checkpoint')
            args = SimpleNamespace(reference=reference, panel_run=historical,
                                   baseline_run=historical, data=root/'data', variant='dense_a')
            digest = diagnostic.native.checksum(reference/'panel.json')
            with patch.object(diagnostic, 'DEVELOPMENT_PANEL_SHA256', digest), \
                    patch.object(diagnostic, 'FITTING_PANEL_SHA256', digest), \
                    patch.object(diagnostic, 'choose_panel', side_effect=AssertionError('Do not reselect')), \
                    patch.object(diagnostic, 'read_scene', return_value=item):
                panel, _, frozen, _ = diagnostic.load_inputs(args)
                self.assertEqual(panel, [item['scene']])
                self.assertIn(historical/'epoch-30.pt', frozen)
                (historical/'panel.json').write_text('[]')
                with self.assertRaisesRegex(ValueError, 'exact historical'):
                    diagnostic.load_inputs(args)

    def test_observation_preserves_six_epochs_and_extended_optimizer(self):
        rgb = np.arange(300,dtype=np.uint8).reshape(10,10,3)
        positive = np.zeros((10,10),bool)
        positive[4:6,4:6] = True
        examples = [detector.training_examples(rgb, positive, ~positive, seed=1)]
        baseline = detector.fit_detector(examples)
        events, optimizers, snapshots = [], [], {}
        def observe(epoch, model, optimizer, generator, stats):
            events.append(epoch)
            optimizers.append(id(optimizer))
            self.assertTrue(np.isfinite(stats['sampled_weighted_bce']))
            self.assertEqual(stats['optimizer_updates'], epoch)
            if epoch==6:
                snapshots.update({key:value.clone() for key,value in model.state_dict().items()})
        detector.fit_detector(examples, epochs=30, observer=observe)
        self.assertEqual(events,list(range(31)))
        self.assertEqual(len(set(optimizers)),1)
        for key,value in baseline.state_dict().items():
            self.assertTrue(torch.equal(value,snapshots[key]))

    def test_raw_rank_and_spatial_suppression_explained(self):
        scores = np.zeros((6,12,12),np.float32)
        scores[0,5,5] = .8
        scores[0,5,6] = .9
        governing = np.zeros_like(scores,dtype=bool)
        governing[0,5,5] = True
        known = np.ones_like(governing)
        candidates = detector.proposals_from_scores(scores)
        result = diagnostic.ranking_diagnostic(scores,governing,known,governing,candidates)
        self.assertEqual(result['raw_pixel_rank'],2)
        self.assertEqual(result['top10_suppressor_or_self_rank'],1)
        self.assertFalse(result['any_governing_in_top10'])
        scores[0,5,5] = 1.
        candidates = detector.proposals_from_scores(scores)
        self.assertTrue(diagnostic.ranking_diagnostic(
            scores,governing,known,governing,candidates)['any_governing_in_top10'])


if __name__ == '__main__':
    unittest.main()
