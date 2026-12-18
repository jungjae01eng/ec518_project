"""Evaluate Stage 1 and its donor on held-out Town03_Opt production records."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

REPO = Path(__file__).resolve().parents[2]
FIRST_RECORD, LAST_RECORD = 4500, 6999
CPU_THREADS = 4

# Configure CPU execution before importing libraries that create thread pools.
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=str(CPU_THREADS),
                  MKL_NUM_THREADS=str(CPU_THREADS), OPENBLAS_NUM_THREADS='1',
                  MPLBACKEND='Agg', TORCH_HOME=str(REPO / '.cache/torch'))
sys.path.insert(0, str(REPO))

import matplotlib.pyplot as plt
import torch

from av_rig_design.output_paths import default_output
from evaluate_diser_val100 import (
    CHECKPOINTS, THRESHOLDS, TRAIN, CarlaManifestDataset,
    counts, load_models, native,
)

OUTPUT = default_output('evaluation', 'frozen4500-town03')


def select_records(first, last):
    train_count = 4500
    manifest_path = TRAIN / 'train/manifest.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    spec = native.read_json(TRAIN / 'protocol.json')
    steps = native.plan_steps(spec['plan'])
    if (steps != (50,) or manifest['split'] != 'train' or
            manifest['map_name'] != spec['plan']['splits']['train']['town'] or
            manifest['map_name'] != 'Town03_Opt' or
            manifest['config_sha256'] != native.content_hash(spec)):
        raise ValueError('Expected the recorded one-frame Town03_Opt production protocol')
    if not train_count <= first <= last < len(manifest['samples']):
        raise ValueError('Requested range must fall within committed records after the training prefix')

    trained_rows = manifest['samples'][:train_count]
    selected = manifest['samples'][first:last + 1]
    if [r['sample_id'] for r in selected] != [f'train-{i:07d}' for i in range(first, last + 1)]:
        raise ValueError('Selected records do not match the requested identities')
    # The 10k release kept the production rows but published a smaller manifest target.
    # Reconstruct the original TRAIN prefix and require its exact checkpoint digest below.
    frozen = dict(manifest, target_samples=spec['plan']['splits']['train']['trials'],
                  samples=trained_rows, status='collecting')
    prefix_digest = hashlib.sha256((json.dumps(frozen, allow_nan=False) + '\n').encode()).hexdigest()
    checkpoint = torch.load(CHECKPOINTS['Stage 1 epoch 40'], map_location='cpu')
    cfg = checkpoint['hyper_parameters']
    original_digest = cfg['experiment']['native_resume_contract']['sources']['manifests']['train']
    if cfg['data']['expected_train_samples'] != train_count or prefix_digest != original_digest:
        raise ValueError('Production prefix differs from the checkpoint training manifest')

    overlap = {}
    for key in ('sample_id', 'trial', 'scene_seed', 'sha256'):
        train_ids = {row[key] for row in trained_rows}
        selected_ids = {row[key] for row in selected}
        overlap[key] = len(train_ids & selected_ids)
        if overlap[key] or len(train_ids) != train_count or len(selected_ids) != len(selected):
            raise ValueError(f'Duplicate or overlapping {key} values')

    dataset = CarlaManifestDataset(TRAIN / 'train')
    if dataset.samples[:train_count] != trained_rows or dataset.samples[first:last + 1] != selected:
        raise ValueError('Selected rows changed during manifest loading')
    evidence = dict(input_dataset=TRAIN.name, training_manifest_sha256=prefix_digest,
                    production_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                    training_records=len(trained_rows), overlap=overlap,
                    first_scene_seed=selected[0]['scene_seed'], last_scene_seed=selected[-1]['scene_seed'])
    return dataset, spec, steps, selected, evidence


def save_figure(path, row, images, truth, probabilities):
    """Use the existing evaluation layout with an explicit same-town label."""
    fig = plt.figure(figsize=(14, 8.2), layout='constrained')
    outer = fig.add_gridspec(2, 1, height_ratios=(2.2, 1))
    rgb_grid = outer[0].subgridspec(2, 3)
    for index, (name, image) in enumerate(zip(row['camera_names'], images)):
        ax = fig.add_subplot(rgb_grid[index // 3, index % 3])
        ax.imshow(image.transpose(1, 2, 0), interpolation='nearest')
        ax.set_title(f'Slot {index} · {name}', fontsize=10)
        ax.set_axis_off()

    bev_grid = outer[1].subgridspec(1, 5)
    tiles = [('Vehicle ground truth', truth)]
    for name, probability in probabilities.items():
        for threshold in THRESHOLDS:
            tiles.append((f'{name}\nProbability ≥ {threshold:.1f}', probability >= threshold))
    for index, (title, mask) in enumerate(tiles):
        ax = fig.add_subplot(bev_grid[0, index])
        ax.imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest', origin='upper')
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"{row['sample_id']} · Held-out Town03_Opt production record\n"
                 'Native 200 × 200 BEV · ego-forward up · white = vehicle')
    fig.savefig(path, dpi=135)
    plt.close(fig)


def evaluate(first, last, output):
    dataset, spec, steps, rows, evidence = select_records(first, last)
    models, tensor_counts = load_models()
    scenes = []
    example_positions = {len(rows) * n // 6 for n in (1, 3, 5)}
    started = time.monotonic()

    with torch.inference_mode():
        for index, row in enumerate(rows):
            verified = native.read_trial(TRAIN / 'train', spec, 'train', row['trial'], steps, hash_files=True)
            if verified != [row]:
                raise ValueError(f"Trial manifest mismatch for {row['sample_id']}")
            sample = dataset[row['index']]
            inputs = {key: sample[key].unsqueeze(0) for key in ('image', 'intrinsics', 'extrinsics')}
            truth = sample['bev'][0].numpy().astype(bool)
            probabilities = {}
            for name, model in models.items():
                logits = model(inputs)['bev']
                if logits.shape != (1, 1, 200, 200) or not torch.isfinite(logits).all():
                    raise ValueError(f'Unexpected vehicle prediction for {name}')
                probabilities[name] = logits[0, 0].sigmoid().numpy()
            scene = dict(sample_id=row['sample_id'], trial=row['trial'], scene_seed=row['scene_seed'],
                         sha256=row['sha256'], ground_truth_cells=int(truth.sum()),
                         models={name: {str(t): counts(p, truth, t) for t in THRESHOLDS}
                                 for name, p in probabilities.items()})
            if index in example_positions:
                scene['figure'] = f"{row['sample_id']}.png"
                save_figure(output / scene['figure'], row, sample['image'].numpy(), truth, probabilities)
            scenes.append(scene)
            if len(scenes) % 50 == 0 or len(scenes) == len(rows):
                print(f'{len(scenes):,}/{len(rows):,} verified and scored '
                      f'in {time.monotonic() - started:.1f}s', flush=True)

    pooled = {}
    for name in models:
        pooled[name] = {}
        for threshold in map(str, THRESHOLDS):
            totals = {key: sum(row['models'][name][threshold][key] for row in scenes)
                      for key in ('tp', 'fp', 'fn')}
            union = sum(totals.values())
            pooled[name][threshold] = dict(**totals, intersection=totals['tp'], union=union,
                                           iou=totals['tp'] / (union + 1e-7))
    evidence.update(label='held-out Town03_Opt production records', device='cpu',
                    scenes_evaluated=len(scenes), cpu_threads=CPU_THREADS,
                    elapsed_seconds=time.monotonic() - started,
                    state_tensors=tensor_counts, pooled=pooled, scenes=scenes,
                    checkpoints={name: dict(path=str(path), sha256=native.checksum(path))
                                 for name, path in CHECKPOINTS.items()})
    (output / 'metrics.json').write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n')
    table = [
        '# Held-out Town03_Opt production records', '',
        f"Both checkpoints scored on {len(scenes):,} committed production records "
        f"from {scenes[0]['sample_id']} through {scenes[-1]['sample_id']}. "
        'All payload hashes and trial receipts passed native verification. The Stage 1 '
        'training manifest hash matched the first 4,500 production rows. Sample IDs, '
        'trial IDs and seeds were disjoint. This is a same-town evaluation.', '',
        '| Model | Vehicle IoU @ 0.4 | Vehicle IoU @ 0.5 |',
        '| --- | ---: | ---: |',
    ]
    for name, scores in pooled.items():
        table.append(f"| {name} | {scores['0.4']['iou']:.2%} | {scores['0.5']['iou']:.2%} |")
    (output / 'results.md').write_text('\n'.join(table) + '\n')
    print('\n'.join(table), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Check the first two records in a temporary directory.')
    args = parser.parse_args()
    priority = os.nice(0)
    if priority < 15:
        os.nice(15 - priority)
    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    cache = Path(os.environ['TORCH_HOME']) / 'hub/checkpoints/efficientnet-b4-6ed6700e.pth'
    if not cache.is_file():
        raise SystemExit(f'Missing local EfficientNet cache: {cache}')

    if args.smoke:
        print('Smoke test: two records with temporary outputs.', flush=True)
        with TemporaryDirectory(prefix='ec518-town03-smoke-') as scratch:
            output = Path(scratch)
            evaluate(FIRST_RECORD, FIRST_RECORD + 1, output)
            if len(list(output.glob('*.png'))) != 2 or not (output / 'metrics.json').is_file():
                raise RuntimeError('Smoke test did not produce the expected artifacts')
        return

    if OUTPUT.exists():
        raise SystemExit(f'Output already exists: {OUTPUT}')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    # Publish the results only after the full cohort has passed verification and scoring.
    with TemporaryDirectory(dir=OUTPUT.parent, prefix='.town03-evaluation-') as scratch:
        temporary_output = Path(scratch) / 'results'
        temporary_output.mkdir()
        evaluate(FIRST_RECORD, LAST_RECORD, temporary_output)
        temporary_output.rename(OUTPUT)
    print(f'Saved results to {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()
