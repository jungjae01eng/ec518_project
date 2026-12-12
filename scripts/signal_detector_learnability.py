"""Manual same-scene fitting diagnostics for sampled and dense RGB signal detectors."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

import signal_pilot_detector as detector
import signal_dense_detector as dense_detector
from signal_pilot_panel import native
from signal_detection_labels import validate_record, semantic_masks, governing_pixels
from signal_detection_metrics import score_scene, summarize


ROOT = Path(__file__).resolve().parents[1]
FITTING_PANEL = ROOT / 'outputs/archive/runs/diagnostics/20261206_052838_signal-learnability'
FITTING_PANEL_SHA256 = 'dcb4071a779491459286d50cc0ef4ae6713633ddd898392fb89f89e1ef1a32c5'
DEVELOPMENT_PANEL_SHA256 = '9416837dc0cd337a30eee63b27fc64bfef75e88ea11441af9b83ba6fa575b74e'


def read_scene(data, scene):
    path = data / 'train' / scene['path']
    if native.checksum(path) != scene['sha256']:
        raise ValueError(f"Changed payload {scene['sample_id']}")
    with np.load(path, allow_pickle=False) as record:
        meta = json.loads(record['metadata_json'].item())
        validate_record(record, meta, scene)
        positive, known = semantic_masks(record, meta)
        governing = governing_pixels(record, meta)
        rgb = record['image'].transpose(0, 2, 3, 1)
    return dict(scene=scene, meta=meta, rgb=rgb, positive=positive, known=known, governing=governing)


def choose_panel(data, panel):
    """Choose four size strata per color, preferring distinct weather and junctions."""
    candidates = []
    for scene in panel:
        if scene['state'] < 0:
            continue
        path = data / 'train' / scene['path']
        if native.checksum(path) != scene['sha256']:
            raise ValueError(f"Changed payload {scene['sample_id']}")
        with np.load(path, allow_pickle=False) as record:
            meta = json.loads(record['metadata_json'].item())
        area = max((box[2]-box[0])*(box[3]-box[1]) for _, _, box in scene['heads'])
        candidates.append(dict(scene, weather_key=str(meta['weather_key']), weather=meta['weather'],
                               largest_head_rectangle_area_px=area))
    chosen = []
    for color in range(3):
        pool = sorted((s for s in candidates if s['state']==color),
                      key=lambda s: (s['largest_head_rectangle_area_px'], s['sample_id']))
        if len(pool) < 4:
            raise ValueError('Four fitting scenes per color are required')
        weathers, junctions = set(), set()
        for indices in np.array_split(np.arange(len(pool)), 4):
            scene = min((pool[i] for i in indices), key=lambda s: (
                s['weather_key'] in weathers, s['junction'] in junctions, s['sample_id']))
            chosen.append(scene)
            weathers.add(scene['weather_key'])
            junctions.add(scene['junction'])
    return chosen


def ranking_diagnostic(scores, governing, known, positive, candidates):
    """Explain whether the highest governing score loses rank or is spatially suppressed."""
    flat = scores.ravel()
    eligible = np.flatnonzero(governing)
    best = int(eligible[np.argmax(flat[eligible])])
    view, y, x = map(int, np.unravel_index(best, scores.shape))
    value = float(flat[best])
    raw_rank = int(np.count_nonzero(flat > value) +
                   np.count_nonzero(flat[:best] == value) + 1)
    suppressor = next((rank+1 for rank, p in enumerate(candidates)
                       if p['view']==view and abs(p['x']-x)<=detector.NMS_RADIUS
                       and abs(p['y']-y)<=detector.NMS_RADIUS), None)
    negatives = scores[known & ~positive]
    selected = any(p['view']==view and p['x']==x and p['y']==y for p in candidates)
    suppressor_point = None if suppressor is None else candidates[suppressor-1]
    return dict(best_governing_score=value, best_governing_center=[view,x,y],
                raw_pixel_rank=raw_rank, top10_suppressor_or_self_rank=suppressor,
                best_governing_pixel_selected=selected,
                best_governing_pixel_suppressed=bool(suppressor is not None and not selected),
                suppressor_or_self=suppressor_point,
                any_governing_in_top10=any(governing[p['view'],p['y'],p['x']] for p in candidates),
                light_score_quantiles=np.quantile(scores[positive], [0,.5,1]).tolist(),
                governing_score_quantiles=np.quantile(scores[governing], [0,.5,1]).tolist(),
                negative_score_quantiles=np.quantile(negatives, [0,.5,.9,.99,1]).tolist())


def save_maps(output, epoch, item, scores, candidates):
    """Save numeric native maps and a fixed-scale RGB/heatmap view of all six cameras."""
    folder = output / f'epoch-{epoch:02d}'
    folder.mkdir(exist_ok=True)
    sample = item['scene']['sample_id']
    np.savez_compressed(folder / f'{sample}-heatmaps.npz', probability=scores,
                        semantic_positive=item['positive'], known=item['known'], governing=item['governing'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(6, 2, figsize=(12, 15))
    for view in range(6):
        axes[view,0].imshow(item['rgb'][view])
        axes[view,1].imshow(scores[view], vmin=0, vmax=1, cmap='magma')
        for ax in axes[view]:
            for _, camera, box in item['scene']['heads']:
                if camera == view:
                    from matplotlib.patches import Rectangle
                    ax.add_patch(Rectangle(box[:2], box[2]-box[0], box[3]-box[1],
                                           fill=False, edgecolor='lime', linewidth=.7))
            for rank, p in enumerate(candidates):
                if p['view']==view:
                    y, x = p['y'], p['x']
                    color = ('gray' if not item['known'][view,y,x] else
                             'cyan' if item['positive'][view,y,x] else 'red')
                    ax.plot(x, y, '+', color=color, markersize=4)
            ax.set_axis_off()
        axes[view,0].set_title(f'Camera {view}')
    fig.suptitle(f'{sample}, epoch {epoch}. Green: heads; top10 cyan: light, red: background FP, gray: unknown.')
    fig.tight_layout()
    fig.savefig(folder / f'{sample}.png', dpi=120)
    plt.close(fig)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def pixel_metrics(counts):
    """Micro-average known pixels at p>=0.5; undefined denominators are null."""
    tp, fp, fn = (counts[k] for k in ('tp', 'fp', 'fn'))
    return dict(precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                iou=tp/(tp+fp+fn) if tp+fp+fn else None)


def synchronize(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def memory_info(device):
    """Linux peak RSS includes cached inputs; CUDA peaks cover the whole run."""
    result = dict(process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if device == 'cuda':
        result.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    return result


def dense_batch(items, indices, device):
    """Map stable scene-major/view-major indices to native RGB and supervision."""
    views = [(items[int(i)//6], int(i)%6) for i in indices]
    rgb = np.stack([item['rgb'][v] for item, v in views])
    target = np.stack([item['positive'][v] for item, v in views])
    known = np.stack([item['known'][v] for item, v in views])
    return (torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device).float()/255,
            torch.from_numpy(target[:, None]).to(device),
            torch.from_numpy(known[:, None]).to(device))


@torch.no_grad()
def score_dense(model, item, device, batch_size):
    """Return probabilities and per-image focal loss using RGB-only model inputs."""
    scores, total = [], 0.
    model.eval()
    for start in range(0, 6, batch_size):
        indices = list(range(start, min(start+batch_size, 6)))
        rgb, target, known = dense_batch([item], indices, device)
        logits = model(rgb)
        total += float(dense_detector.masked_focal_loss(logits, target, known)) * len(indices)
        scores.append(logits[:, 0].sigmoid().cpu().numpy())
    result = np.concatenate(scores)
    if result.shape != item['positive'].shape or not np.isfinite(result).all():
        raise ValueError('Dense model must produce finite native-resolution scores')
    return result, total / 6


def fit_dense(items, variant, epochs, device, batch_size, observer):
    """Fit both architectures with the same seed, image order, Adam and exposures."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(detector.SEED)
        model = dense_detector.make_model({'dense_a': 'original1753', 'dense_b': 'unet'}[variant]).to(device)
    generator = torch.Generator().manual_seed(detector.SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    count, updates = 6 * len(items), 0
    observer(0, model, optimizer, generator, dict(optimizer_updates=0, image_exposures=0,
             training_seconds=0., trajectory_dense_focal=None, image_order_sha256=None))
    for epoch in range(1, epochs+1):
        model.train()
        order = torch.randperm(count, generator=generator)
        synchronize(device)
        started, total = time.monotonic(), 0.
        for indices in order.split(batch_size):
            rgb, target, known = dense_batch(items, indices, device)
            optimizer.zero_grad(set_to_none=True)
            loss = dense_detector.masked_focal_loss(model(rgb), target, known)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite dense focal loss')
            loss.backward()
            optimizer.step()
            updates += 1
            total += float(loss.detach()) * len(indices)
        synchronize(device)
        observer(epoch, model, optimizer, generator, dict(optimizer_updates=updates,
                 image_exposures=epoch*count, training_seconds=time.monotonic()-started,
                 trajectory_dense_focal=total/count,
                 image_order_sha256=hashlib.sha256(order.numpy().tobytes()).hexdigest()))
    return model.eval()


def reader_context(args, panel):
    """Load existing probes and frozen RGB/calibration features; never refit probes."""
    import evaluate_signal_detection as downstream
    pilot = downstream.pilot
    scenes, _, models, checkpoints = downstream.load_reference(args.reference)
    by_id = {s['sample_id']: s for s in scenes}
    for scene in panel:
        if any(scene[k] != by_id[scene['sample_id']][k] for k in by_id[scene['sample_id']]):
            raise ValueError('Fitting panel disagrees with frozen reader reference')
    context = dict(models=models, checkpoints=checkpoints, probe_digest=pilot.reader_digest(models))
    if args.prepare_only:
        return context
    pm = pilot.load_multitask_from_stage2(pilot.STAGE2, stage1_checkpoint_path=pilot.DONOR)
    pm.eval().requires_grad_(False)
    before = pilot._state_hashes(pm)
    started = time.monotonic()
    features = [pilot.extract(pm, args.data, {'path': s['path']}, verify_native=(i == 0))
                for i, s in enumerate(panel)]
    if pilot._state_hashes(pm) != before:
        raise RuntimeError('Frozen perception model changed during feature extraction')
    context.update(pm=pm, pm_hashes=before, features=features,
                   extraction_seconds=time.monotonic()-started)
    return context


def verify_reader(context):
    import evaluate_signal_detection as downstream
    if downstream.pilot.reader_digest(context['models']) != context['probe_digest']:
        raise RuntimeError('Saved selector, reader or crop size changed')
    if 'pm' in context and downstream.pilot._state_hashes(context['pm']) != context['pm_hashes']:
        raise RuntimeError('Frozen perception parameters or buffers changed')


def load_inputs(args):
    """Pin the historical fitting subset and fingerprint immutable inputs."""
    panel_path = args.reference / 'panel.json'
    if native.checksum(panel_path) != DEVELOPMENT_PANEL_SHA256:
        raise ValueError('Expected the fixed development panel')
    original = json.loads(panel_path.read_text())
    frozen_files = {panel_path: native.checksum(panel_path)}
    if args.variant == 'sampled':
        panel = choose_panel(args.data, original)
    else:
        subset_path = args.panel_run / 'panel.json'
        if native.checksum(subset_path) != FITTING_PANEL_SHA256:
            raise ValueError('Expected the exact historical 12-scene fitting panel')
        panel = json.loads(subset_path.read_text())
        original_by_id = {s['sample_id']: s for s in original}
        for scene in panel:
            source = original_by_id[scene['sample_id']]
            if any(scene[k] != source[k] for k in source):
                raise ValueError('Historical subset disagrees with development panel')
        frozen_files[subset_path] = FITTING_PANEL_SHA256
    items = [read_scene(args.data, s) for s in panel]
    for scene in panel:
        frozen_files[args.data / 'train' / scene['path']] = scene['sha256']
    baseline = None
    if args.baseline_run is not None:
        baseline_panel = json.loads((args.baseline_run / 'panel.json').read_text())
        if panel != baseline_panel:
            raise ValueError('Historical comparison requires identical scenes, labels and hashes')
        baseline = [json.loads(line) for line in (args.baseline_run/'metrics.jsonl').read_text().splitlines()]
        if not baseline:
            raise ValueError('Historical comparison requires saved metrics')
        for name in ('panel.json', 'metrics.jsonl', 'provenance.json'):
            path = args.baseline_run / name
            frozen_files[path] = native.checksum(path)
        for path in args.baseline_run.glob('epoch-*.pt'):
            frozen_files[path] = native.checksum(path)
    return panel, items, frozen_files, baseline


def comparison_record(record):
    """Keep performance beside budgets; sampled BCE and dense focal losses differ."""
    fields = ('epoch', 'detection', 'ranking', 'selection', 'dense_pixel_counts_at_0_5',
              'optimizer_updates', 'image_exposures', 'positive_samples', 'negative_samples',
              'sampled_weighted_bce', 'dense_focal', 'elapsed_seconds')
    result = {key: record[key] for key in fields if key in record}
    result['dense_pixel_metrics_at_0_5'] = pixel_metrics(record['dense_pixel_counts_at_0_5'])
    return result


def run(args):
    # Validate options and output placement before touching any run artifacts.
    inputs = [args.data, args.reference, args.panel_run]
    if args.baseline_run is not None:
        inputs.append(args.baseline_run)
    if args.output.exists() or any(args.output.resolve().is_relative_to(p.resolve()) for p in inputs):
        raise ValueError('Choose a fresh output outside the input datasets and references')
    if min(args.epochs, args.image_batch_size, args.inference_batch_size) < 1:
        raise ValueError('Epoch and image batch budgets must be positive')
    if args.variant == 'sampled' and (args.device != 'cpu' or args.epochs != 30):
        raise ValueError('Historical sampled mode retains CPU and 30 epochs')
    if args.device == 'cuda' and not args.prepare_only and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; choose --device cpu')
    panel, items, frozen_files, baseline = load_inputs(args)
    context = reader_context(args, panel) if args.with_reader else None
    if context is not None:
        import evaluate_signal_detection as downstream
        for name in downstream.REFERENCE:
            path = args.reference / name
            frozen_files[path] = native.checksum(path)
        for path in (downstream.pilot.STAGE2, downstream.pilot.DONOR):
            frozen_files[path] = native.checksum(path)

    # Save the exact recipe before fitting; preparation never invokes an update.
    milestones = sorted(e for e in {0, 6, 30, args.epochs} if e <= args.epochs)
    sources = ['signal_detector_learnability.py', 'signal_pilot_detector.py',
               'signal_detection_labels.py', 'signal_detection_metrics.py', 'signal_pilot_panel.py']
    if args.variant != 'sampled':
        sources.append('signal_dense_detector.py')
    if context is not None:
        sources.extend(['evaluate_signal_detection.py', 'evaluate_signal_pilot.py', 'signal_pilot_locator.py'])
    provenance = dict(purpose='Intentional same-scene fitting and scoring; no generalization estimate',
        variant=args.variant, seed=detector.SEED, epochs=args.epochs, milestone_epochs=milestones,
        selection=('Historical sampled selection' if args.variant == 'sampled' else 'Exact frozen historical 12-scene subset'),
        data=str(args.data.resolve()), reference=str(args.reference.resolve()),
        panel_sha256=native.checksum(args.reference/'panel.json'),
        fitting_panel_sha256=FITTING_PANEL_SHA256 if args.variant != 'sampled' else None,
        device=args.device, torch_version=torch.__version__, cpu_threads=torch.get_num_threads(),
        image_batch_size=args.image_batch_size if args.variant != 'sampled' else None,
        inference_batch_size=args.inference_batch_size if args.variant != 'sampled' else 1,
        optimizer='Adam', learning_rate=.001, views_per_epoch=6*len(items) if args.variant != 'sampled' else None,
        loss=('Historical sampled positive-weighted BCE' if args.variant == 'sampled' else
              'Per-image .5 mean positive focal + .5 mean negative focal; gamma=2; mean images; absent class=0'),
        inference='Native RGB float32 /255 only; top 10 global peaks; square within-camera suppression radius4',
        pixel_metric='Known pixels only, p>=.5, pooled TP/FP/FN; undefined denominators=null',
        reader='Saved fold reader/selector, frozen PM RGB+calibration features' if context else 'Disabled',
        sources={name:native.checksum(Path(__file__).with_name(name)) for name in sources},
        frozen_inputs={str(path.resolve()): digest for path, digest in frozen_files.items()})
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/'panel.json', panel)
    write_json(args.output/'provenance.json', provenance)
    print('Fitting scenes:', [s['sample_id'] for s in panel], flush=True)
    if args.prepare_only:
        write_json(args.output/'prepared.json', dict(status='prepared', scenes=len(panel), fitting_launched=False))
        print(f'Prepared and verified {len(panel)} scenes. No fit launched.')
        return

    # Evaluate every epoch with identical candidate generation and evidence scoring.
    if args.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    started, previous_end = time.monotonic(), time.monotonic()
    comparisons = []
    def observe(epoch, model, optimizer, generator, losses):
        nonlocal previous_end
        observation_start = time.monotonic()
        if args.variant == 'sampled':
            losses = dict(losses, training_and_sampled_scoring_seconds=observation_start-previous_end,
                          patch_exposures=epoch*(losses['positive_samples']+losses['negative_samples']))
        scored, ranking, rows = [], [], []
        pixel_counts = dict(tp=0, fp=0, fn=0, tn=0, known=0, unknown=0)
        inference_seconds, downstream_seconds, map_seconds, focal_total = 0., 0., 0., 0.
        model.eval()
        with torch.no_grad():
            for i, item in enumerate(items):
                synchronize(args.device)
                infer_start = time.monotonic()
                if args.variant == 'sampled':
                    scores = detector.score_pixels(model, item['rgb'])
                else:
                    scores, focal = score_dense(model, item, args.device, args.inference_batch_size)
                    focal_total += focal
                synchronize(args.device)
                inference_seconds += time.monotonic()-infer_start
                candidates = detector.proposals_from_scores(scores)
                foreground, positive, known = scores >= .5, item['positive'], item['known']
                pixel_counts['tp'] += int((foreground & positive & known).sum())
                pixel_counts['fp'] += int((foreground & known & ~positive).sum())
                pixel_counts['fn'] += int((~foreground & positive & known).sum())
                pixel_counts['tn'] += int((~foreground & ~positive & known).sum())
                pixel_counts['known'] += int(known.sum())
                pixel_counts['unknown'] += int((~known).sum())
                evidence = score_scene(candidates, positive, known, item['scene']['heads'], item['governing'])
                scored.append(evidence)
                ranking.append(dict(sample_id=item['scene']['sample_id'],
                    **ranking_diagnostic(scores, item['governing'], known, positive, candidates)))
                if context is not None:
                    import evaluate_signal_detection as downstream
                    read_start = time.monotonic()
                    candidates = downstream.score_candidates(context['features'][i], candidates,
                                                              context['models'][item['scene']['junction']])
                    downstream_seconds += time.monotonic()-read_start
                rows.append(dict(sample_id=item['scene']['sample_id'], state=item['scene']['state'],
                                 candidates=candidates, evidence=evidence))
                if epoch in milestones:
                    map_start = time.monotonic()
                    save_maps(args.output, epoch, item, scores, candidates)
                    map_seconds += time.monotonic()-map_start
        result = dict(epoch=epoch, elapsed_seconds=time.monotonic()-started, **losses,
                      detection=summarize(scored), ranking=ranking, dense_pixel_counts_at_0_5=pixel_counts,
                      dense_pixel_metrics_at_0_5=pixel_metrics(pixel_counts),
                      inference_seconds=inference_seconds, inference_images=6*len(items),
                      inference_images_per_second=6*len(items)/inference_seconds,
                      inference_timing='Transfer, forward, sigmoid, return; dense includes focal scoring',
                      downstream_seconds=downstream_seconds, map_saving_seconds=map_seconds,
                      scoring_seconds=time.monotonic()-observation_start-map_seconds,
                      memory=memory_info(args.device), parameter_count=sum(p.numel() for p in model.parameters()))
        if args.variant != 'sampled':
            result.update(dense_focal=focal_total/len(items), model=dense_detector.model_info(model))
        if context is not None:
            verify_reader(context)
            result['selection'] = downstream.selection_metrics(rows)
            result['frozen_feature_extraction_seconds'] = context['extraction_seconds']
        with (args.output/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(result, allow_nan=False)+'\n')
        if epoch in milestones:
            write_json(args.output/f'epoch-{epoch:02d}'/'predictions.json', rows)
            torch.save(dict(epoch=epoch, variant=args.variant, global_step=losses['optimizer_updates'],
                            state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                            shuffle_rng=generator.get_state()), args.output/f'epoch-{epoch:02d}.pt')
            if baseline is not None:
                old = next((r for r in baseline if r['epoch'] == epoch), None)
                comparisons.append(dict(epoch=epoch, current=comparison_record(result),
                                        historical_at_same_epoch=comparison_record(old) if old else None))
                write_json(args.output/'comparison.json', dict(
                    interpretation='Same-scene fitting only. A/B share dense focal loss and image budgets. '
                    'Historical sampled BCE changes coverage and objective; epochs do not match compute or updates.',
                    historical_run=str(args.baseline_run.resolve()), milestones=comparisons,
                    historical_final=comparison_record(baseline[-1])))
        metric = 'sampled_weighted_bce' if args.variant == 'sampled' else 'dense_focal'
        top = result['detection']['10']
        print(f"Epoch {epoch:02d}: {metric} {result[metric]:.5f}; "
              f"region recall {top['component_recall']:.3%}; "
              f"governing {top['governing_pixel_scenes']}/{len(items)}; FP {top['false_positives']}", flush=True)
        previous_end = time.monotonic()

    if args.variant == 'sampled':
        examples = [detector.training_examples(rgb, pos, known & ~pos, seed=item['scene']['scene_seed']*6+view)
                    for item in items for view, (rgb, pos, known) in
                    enumerate(zip(item['rgb'], item['positive'], item['known']))]
        detector.fit_detector(examples, epochs=30, observer=observe)
    else:
        fit_dense(items, args.variant, args.epochs, args.device, args.image_batch_size, observe)

    # Completion records computation, not acceptance of the observed performance.
    for path, digest in frozen_files.items():
        if native.checksum(path) != digest:
            raise RuntimeError(f'Frozen input changed during fitting: {path}')
    if context is not None:
        verify_reader(context)
    write_json(args.output/'complete.json', dict(status='completed', epochs=args.epochs,
               scenes=len(panel), variant=args.variant, inputs_unchanged=True,
               performance_acceptance='Not assessed; training-set diagnostic only'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--variant', choices=('sampled', 'dense_a', 'dense_b'), default='sampled')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--epochs', type=int, default=30, help='Dense epoch budget; sampled retains 30')
    parser.add_argument('--image-batch-size', type=int, default=1, help='Match across dense A/B')
    parser.add_argument('--inference-batch-size', type=int, default=6, help='Dense inference views per batch')
    parser.add_argument('--panel-run', type=Path, default=FITTING_PANEL,
                        help='Dense subset source; must match the frozen historical panel hash')
    parser.add_argument('--baseline-run', type=Path,
                        help='Optional immutable historical sampled run for metric comparison')
    parser.add_argument('--with-reader', action='store_true',
                        help='Reuse frozen PM, saved governing selector and color reader; no refitting')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(args)


if __name__ == '__main__':
    main()
