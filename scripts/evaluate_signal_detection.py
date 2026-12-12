"""Manual detection-first control on the completed native-pixel signal pilot."""
import argparse
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch

import evaluate_signal_pilot as pilot
import signal_pilot_detector as detector
from signal_detection_labels import governing_pixels, semantic_masks, validate_record
from signal_detection_metrics import TOP_K, score_scene, summarize

# The fitted readers and association probes are trusted local artifacts for this fixed panel.
REFERENCE = {
    'fold_models.joblib': 'cdb2d4d5a68ecaa3435b957d5373e0791a3915e5a11f3d12b66f2b232b84b129',
    'panel.json': '9416837dc0cd337a30eee63b27fc64bfef75e88ea11441af9b83ba6fa575b74e',
    'predictions.json': 'fc203206215798adfb4cde3b48c6a2ac01c446b2c697748b9c402808b344fdc4',
    'provenance.json': '3f0b9ff5ea3c1ced7402450f2142dcbc21668fbba16f61a59f8457591fa2a10b',
}


def load_reference(reference):
    for name, digest in REFERENCE.items():
        if pilot.native.checksum(reference / name) != digest:
            raise ValueError(f'Changed native-pixel reference: {name}')
    scenes = json.loads((reference / 'panel.json').read_text())
    prior = json.loads((reference / 'provenance.json').read_text())
    for module in (pilot, pilot.pixel_locator):
        source = Path(module.__file__)
        if pilot.native.checksum(source) != prior['source_sha256'][source.name]:
            raise ValueError(f'Original reader or locator implementation changed: {source.name}')
    folds = list(pilot.junction_folds(scenes))
    models = joblib.load(reference / 'fold_models.joblib')
    for (group, train, held), saved in zip(folds, prior['folds']):
        if (saved['junction'] != group or saved['train_ids'] != [scenes[i]['sample_id'] for i in train]
                or saved['held_ids'] != [scenes[i]['sample_id'] for i in held]
                or not np.array_equal(models[group]['crop_size'], saved['crop_size'])):
            raise ValueError('Saved probe, crop dimensions or junction split disagrees with panel')
    if len(folds) != len(prior['folds']) or set(models) != {group for group, _, _ in folds}:
        raise ValueError('Missing recorded fold')
    for path, key in ((pilot.STAGE2, 'checkpoint_sha256'), (pilot.DONOR, 'stage1_checkpoint_sha256')):
        if pilot.native.checksum(path) != prior['checkpoint'][key]:
            raise ValueError(f'Wrong frozen PM checkpoint: {path}')
    return scenes, folds, models, prior['checkpoint']


def prepare_examples(data, scenes, *, mining_model=None):
    """Sample pixels separately per record. Only training-fold samples enter each fit."""
    examples = []
    for scene in scenes:
        path = data / 'train' / scene['path']
        if pilot.native.checksum(path) != scene['sha256']:
            raise ValueError(f"Panel payload changed: {scene['sample_id']}")
        with np.load(path, allow_pickle=False) as record:
            meta = json.loads(record['metadata_json'].item())
            validate_record(record, meta, scene)
            positive, known = semantic_masks(record, meta)
            images = record['image'].transpose(0, 2, 3, 1)
            scores = ([None] * len(images) if mining_model is None
                      else detector.score_pixels(mining_model, images))
            examples.append([detector.training_examples(rgb, pos, valid & ~pos,
                                seed=scene['scene_seed'] * 6 + view, hard_scores=score)
                             for view, (rgb, pos, valid, score) in enumerate(zip(images, positive, known, scores))])
    return examples


def mine_training_fold(data, scenes, train, model):
    """Read and score only the explicitly supplied training-junction records."""
    selected = [scenes[i] for i in train]
    print(f'Mining verified negatives from {len(selected)} training scenes', flush=True)
    return [pair for record in prepare_examples(data, selected, mining_model=model) for pair in record]


def predict(image_features, net, fold_model):
    """Rank all six views using RGB. Score proposed centers with the unchanged fold probes."""
    candidates = detector.propose(net, image_features['rgb'], top_k=max(TOP_K))
    return score_candidates(image_features, candidates, fold_model)


def score_candidates(image_features, candidates, fold_model):
    """Apply the unchanged association probe and crop reader to RGB-only proposals."""
    size = fold_model['crop_size']
    for item in candidates:
        view, x, y = item['view'], item['x'], item['y']
        patch = pilot.pixel_locator._features(image_features, view, [[x, y]], size)
        item['association_score'] = float(fold_model['locator'].decision_function(patch)[0])
        if not np.isfinite(item['association_score']):
            raise ValueError('Nonfinite association score')
        item['box'] = pilot.crop_box([x, y], size)
        color = pilot.color_features(image_features['rgb'], view, item['box'])
        item['color'] = int(fold_model['reader'].predict([color])[0])
    return candidates


def selection_metrics(rows):
    """Attribute each visible scene to the first failing stage for each candidate budget."""
    visible = [r for r in rows if r['state'] >= 0]
    result = {}
    for k in TOP_K:
        misses = dict(proposal_miss=0, association_miss=0, color_miss=0, localized_and_correct=0)
        support = [0, 0, 0]
        success = [0, 0, 0]
        for row in visible:
            truth = row['state']
            support[truth] += 1
            candidates = row['candidates'][:k]
            # Reranking is fixed before looking at whether any proposed point was correct.
            chosen = max(range(len(candidates)), key=lambda j: candidates[j]['association_score'])
            ranked = row['evidence']['ranked'][:k]
            if not any(r['governing_pixel'] for r in ranked):
                misses['proposal_miss'] += 1
            elif not ranked[chosen]['governing_pixel']:
                misses['association_miss'] += 1
            elif candidates[chosen]['color'] != truth:
                misses['color_miss'] += 1
            else:
                misses['localized_and_correct'] += 1
                success[truth] += 1
        recalls = [count / n if n else None for count, n in zip(success, support)]
        result[str(k)] = dict(**misses, visible_scenes=len(visible), support_RYG=support,
                              localized_and_correct_recall_RYG=recalls,
                              localized_and_correct_balanced_recall=(
                                  float(np.mean(recalls)) if all(n for n in support) else None))
    return result


def run(args):
    scenes, folds, models, checkpoints = load_reference(args.reference)
    examples = prepare_examples(args.data, scenes)
    pm = pilot.load_multitask_from_stage2(pilot.STAGE2, stage1_checkpoint_path=pilot.DONOR)
    pm.eval().requires_grad_(False)
    frozen = pilot._state_hashes(pm)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, fit_receipts = [], []
    for group, train, held in folds:
        pairs = [pair for i in train for pair in examples[i]]
        mining = None
        if args.hard_negatives:
            mining = lambda model: mine_training_fold(args.data, scenes, train, model)
        reader_before = pilot.reader_digest(models[group]['reader'])
        net = detector.fit_detector(pairs, mine_negatives=mining)
        count = sum(len(labels) for _, labels in pairs)
        negatives = sum(int((labels == 0).sum()) for _, labels in pairs)
        fit_receipts.append(dict(junction=group, train_ids=[scenes[i]['sample_id'] for i in train],
                                 held_ids=[scenes[i]['sample_id'] for i in held],
                                 examples=count, negatives=negatives, epochs=6,
                                 optimizer_updates=6 * ((count + 255) // 256),
                                 mined_slots=(sum(int((labels == 0).sum()) // 2 for _, labels in pairs)
                                              if args.hard_negatives else 0)))
        for i in held:
            scene = scenes[i]
            feature = pilot.extract(pm, args.data, {'path': scene['path']})
            candidates = predict(feature, net, models[group])
            # Only scoring receives held-out semantic IDs, depth or governing identity.
            with np.load(args.data / 'train' / scene['path'], allow_pickle=False) as record:
                meta = json.loads(record['metadata_json'].item())
                semantic, known = semantic_masks(record, meta)
                evidence = score_scene(candidates, semantic, known, scene['heads'], governing_pixels(record, meta))
            rows.append(dict(sample_id=scene['sample_id'], junction=group, state=scene['state'],
                             candidates=candidates, evidence=evidence))
        if pilot.reader_digest(models[group]['reader']) != reader_before:
            raise RuntimeError('Saved reader changed')
        print(f'Junction {group}: scored {len(held)} scenes ({len(rows)}/{len(scenes)})', flush=True)
    if pilot._state_hashes(pm) != frozen:
        raise RuntimeError('Frozen perception weights or buffers changed')
    summary = dict(detection=summarize([r['evidence'] for r in rows]), selection=selection_metrics(rows))
    summary['top10_coverage_comparison'] = {}
    for name, color, baseline in [('overall', None, 42), ('red', 0, 19),
                                  ('yellow', 1, 18), ('green', 2, 5)]:
        subset = [r for r in rows if r['state'] >= 0 and (color is None or r['state'] == color)]
        hits = sum(any(p['governing_pixel'] for p in r['evidence']['ranked'][:10]) for r in subset)
        summary['top10_coverage_comparison'][name] = dict(
            count=hits, total=len(subset), baseline_count=baseline, delta=hits-baseline)
    sources = ('evaluate_signal_detection.py', 'signal_pilot_detector.py',
               'signal_detection_metrics.py', 'signal_detection_labels.py')
    source_sha256 = {name: pilot.native.checksum(Path(__file__).with_name(name)) for name in sources}
    for name, value in [('predictions', rows), ('metrics', summary),
                        ('provenance', dict(reference=str(args.reference.resolve()), sha256=REFERENCE,
                                            checkpoints=checkpoints, seed=detector.SEED, folds=len(folds),
                                            source_sha256=source_sha256,
                                            coverage_baseline='outputs/archive/runs/diagnostics/20261206_005829_signal-detection-first',
                                            coverage_baseline_metrics_sha256='964d3a3d00594b1fc233420985e68826ac4e01c04a908f05c5969377188c1591',
                                            fit_receipts=fit_receipts,
                                            negative_sampling=('half random, half mined once after epoch 3'
                                                               if args.hard_negatives else 'random'),
                                            pm_frozen=True, association='saved fold locator, forced',
                                            reader='saved fold reader and crop size'))]:
        (args.output / f'{name}.json').write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(' K   region recall    FP  unknown   matched error (px)   governing scenes   localized + color')
    for k, value in summary['detection'].items():
        distance = value['matched_centroid_mean_px']
        error = 'n/a' if distance is None else f'{distance:.2f}'
        visible = value['visible_governing_scenes']
        print(f"{k:>2}   {value['component_recall']:>12.2%}  {value['false_positives']:>4}  "
              f"{value['unknown']:>7}   {error:>18}   {value['governing_pixel_scenes']}/{visible}"
              f"               {summary['selection'][k]['localized_and_correct']}/{visible}")
    for name, comparison in summary['top10_coverage_comparison'].items():
        print(f"Top-10 {name}: {comparison['count']}/{comparison['total']}, "
              f"baseline {comparison['baseline_count']}/{comparison['total']}, "
              f"change {comparison['delta']:+d} scenes")
    print(f'Results: {args.output}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ('data', 'reference', 'output'):
        ap.add_argument('--' + option, type=Path, required=True)
    ap.add_argument('--hard-negatives', action='store_true',
                    help='Replace half the negatives once after epoch 3 using training junctions only')
    args = ap.parse_args()
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve())
                                   for p in (args.data, args.reference)):
        ap.error('Choose a fresh output directory outside the inputs')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(args)


if __name__ == '__main__':
    main()
