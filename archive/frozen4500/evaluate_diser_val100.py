"""Score the final native CVT and its donor on all 100 independent VAL scenes."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import av_rig_design
from av_rig_design.data_collection import diser_dataset as native
from av_rig_design.output_paths import default_output
from cross_view_transformer.common import load_backbone
from cross_view_transformer.data.carla_dataset import CarlaManifestDataset
from cross_view_transformer.model.native_checkpoint import validate_native_checkpoint


REPO = Path(__file__).resolve().parents[2]
RUN = REPO / 'outputs/archive/runs/frozen4500'
TRAIN = REPO / 'datasets/20261121_multitask_pretrain_25k_v2'
if not (TRAIN / 'train/manifest.json').is_file():
    TRAIN = REPO / 'datasets/multitask_10k_v1'
VAL = REPO / 'datasets/20261121_multitask_pretrain_25k_v2_val100'
OUTPUT = default_output('evaluation', 'frozen4500-val100')
CHECKPOINTS = {
    'nuScenes pretrained': REPO / 'assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt',
    'Stage 1 epoch 40': RUN / 'checkpoints/last.ckpt',
}
THRESHOLDS = (.4, .5)
PANEL_SIZE = 100
EXAMPLE_POSITIONS = (16, 50, 83)


def counts(probability, truth, threshold):
    """Use the native inclusive sigmoid threshold and pooled cell counts."""
    mask = probability >= threshold
    return dict(tp=int((mask & truth).sum()), fp=int((mask & ~truth).sum()),
                fn=int((~mask & truth).sum()))


def save_figure(path, row, images, truth, probabilities):
    """Display stored RGB order and native BEV pixels without reorientation."""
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
    for col, (title, mask) in enumerate(tiles):
        ax = fig.add_subplot(bev_grid[0, col])
        ax.imshow(mask, cmap='gray', vmin=0, vmax=1, interpolation='nearest', origin='upper')
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"{row['sample_id']} · Independent CARLA validation\n"
                 'Native 200 × 200 BEV · ego-forward up · white = vehicle')
    fig.savefig(path, dpi=135)
    plt.close(fig)


def load_validation():
    """Require the same acquisition protocol with only a different VAL target."""
    if not (VAL / 'val/manifest.json').is_file():
        raise SystemExit(f'VAL is missing at {VAL}. Run archive/frozen4500/collect_diser_val100.sh first.')
    spec = native.read_json(VAL / 'protocol.json')
    train_spec = native.read_json(TRAIN / 'protocol.json')
    train_spec['plan']['splits']['val']['trials'] = PANEL_SIZE
    if spec != train_spec:
        raise ValueError('VAL protocol differs from the recorded v2 TRAIN protocol beyond the VAL target')
    steps = native.plan_steps(spec['plan'])
    manifest = native.recover_split(VAL, spec, 'val', steps, verify_only=True)
    if steps != (50,) or manifest['status'] != 'complete' or len(manifest['samples']) != PANEL_SIZE:
        raise ValueError(f'VAL must contain {PANEL_SIZE} verified, committed one-frame trials')
    dataset = CarlaManifestDataset(VAL / 'val')
    if dataset.samples != manifest['samples']:
        raise ValueError('VAL manifest changed between verification and loading')
    return dataset, spec


def load_models():
    """Load the two checkpoints with the native 400×224 image plane."""
    final = torch.load(CHECKPOINTS['Stage 1 epoch 40'], map_location='cpu')
    validate_native_checkpoint(final)
    saved_train = final['hyper_parameters']['data']
    epoch_rows = json.loads((RUN / 'epoch_metrics.json').read_bytes())
    assert [row['epoch'] for row in epoch_rows] == list(range(1, 41))
    assert [row['global_step'] for row in epoch_rows] == list(range(282, 11281, 282))
    assert (final['epoch'], final['global_step']) == (39, 11280)
    assert final['lr_schedulers'][0]['last_epoch'] == final['lr_schedulers'][0]['total_steps'] == 11280
    assert final['loops']['fit_loop']['epoch_progress']['total']['processed'] == 40
    assert saved_train['image']['w'] == 400 and saved_train['image']['h'] == 224
    assert saved_train['bev'] == dict(h=200, w=200, h_meters=100., w_meters=100., offset=0.)

    source = final['hyper_parameters']['experiment']['native_resume_contract']['sources']
    assert native.checksum(CHECKPOINTS['nuScenes pretrained']) == source['initialization_checkpoint_sha256']
    models = {}
    tensor_counts = {}
    for name, path in CHECKPOINTS.items():
        ckpt = torch.load(path, map_location='cpu')
        assert ckpt['hyper_parameters']['data']['bev'] == saved_train['bev']
        # Both checkpoints use the native input plane for the stored 400x224 RGB.
        net = load_backbone(str(path), map_location='cpu', image_size=(400, 224))
        state = net.state_dict()
        assert set(ckpt['state_dict']) == {'backbone.' + key for key in state}
        assert all(torch.equal(value, ckpt['state_dict']['backbone.' + key])
                   and torch.isfinite(value).all() for key, value in state.items())
        assert list(net.outputs['bev']) == [0, 1]
        tensor_counts[name] = len(state)
        models[name] = net.eval()
        print(f'{name}: loaded {len(state)} matching state tensors', flush=True)
    return models, tensor_counts


def main(output):
    dataset, spec = load_validation()
    if output.exists():
        raise FileExistsError(f'Existing evaluation directory: {output}')
    models, tensor_counts = load_models()
    output.mkdir(parents=True, exist_ok=False)
    scenes = []
    with torch.inference_mode():
        for position, row in enumerate(dataset.samples):
            sample = dataset[position]
            inputs = {key: sample[key].unsqueeze(0) for key in ('image', 'intrinsics', 'extrinsics')}
            truth = sample['bev'][0].numpy().astype(bool)
            predictions = {}
            scene = dict(sample_id=row['sample_id'], sha256=row['sha256'],
                         ground_truth_cells=int(truth.sum()), models={})
            for name, model in models.items():
                logits = model(inputs)['bev']
                assert logits.shape == (1, 1, 200, 200) and torch.isfinite(logits).all()
                probability = logits[0, 0].sigmoid().numpy()
                predictions[name] = probability
                scene['models'][name] = dict(
                    max_probability=float(probability.max()),
                    thresholds={str(t): counts(probability, truth, t) for t in THRESHOLDS})
            if position in EXAMPLE_POSITIONS:
                scene['figure'] = f"{row['sample_id']}.png"
                save_figure(output / scene['figure'], row, sample['image'].numpy(), truth, predictions)
            scenes.append(scene)
            if (position + 1) % 10 == 0:
                print(f'Evaluated {position + 1}/{PANEL_SIZE} committed scenes', flush=True)

    pooled = {}
    for name in models:
        pooled[name] = {}
        for threshold in map(str, THRESHOLDS):
            threshold_rows = [s['models'][name]['thresholds'][threshold] for s in scenes]
            totals = {k: sum(row[k] for row in threshold_rows) for k in ('tp', 'fp', 'fn')}
            union = sum(totals.values())
            pooled[name][threshold] = dict(**totals, intersection=totals['tp'], union=union,
                                           iou=totals['tp'] / (union + 1e-7))
    receipt = dict(split='val', scenes_evaluated=PANEL_SIZE, dataset=str(VAL),
                   selection='All 100 independent committed v2 VAL scenes',
                   town=spec['plan']['splits']['val']['town'],
                   val_manifest_sha256=dataset.manifest_sha256,
                   final_epoch=40, optimizer_updates=11280, device='cpu',
                   state_tensors=tensor_counts,
                   checkpoints={name: dict(path=str(path), sha256=native.checksum(path))
                                for name, path in CHECKPOINTS.items()},
                   pooled=pooled, scenes=scenes)
    (output / 'metrics.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    table = [
        '# Vehicle BEV independent validation', '',
        'All 100 committed Town05_Opt VAL scenes, separate from the earlier 24-scene TRAIN panel. '
        'Vehicle cells are pooled over all scenes after inclusive sigmoid thresholding.', '',
        '| Model | IoU @ 0.4 | IoU @ 0.5 |',
        '| --- | ---: | ---: |',
    ]
    for name, scores in pooled.items():
        table.append(f"| {name} | {scores['0.4']['iou']:.2%} | {scores['0.5']['iou']:.2%} |")
    table.extend(['', 'The final checkpoint loaded on CPU and records 40 epochs and 11,280 optimizer updates. '
                  'These scores measure transfer to the held-out CARLA scenes in this VAL cohort.'])
    (output / 'results.md').write_text('\n'.join(table) + '\n')
    print('\n'.join(table), flush=True)


if __name__ == '__main__':
    main(OUTPUT)
