"""Manual CPU comparison of signal localization on a fixed Town03 panel."""
import argparse
import json
import hashlib
import pickle
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import signal_pilot_locator as pixel_locator

from signal_pilot_panel import ARCHIVE, ROOT, build_panel, native, paths_for_transfer, shortlist
from av_rig_design.data_collection.diser_annotations import validate_camera_geometry
from av_rig_design.perception.cvt import load_multitask_from_stage2
from av_rig_design.perception.training import _state_hashes

STAGE2 = ARCHIVE/'project/outputs/stage2/stage2-10k-5epochs-9035149/step_checkpoints/epoch=4-step=25000.ckpt'
DONOR = ROOT/'outputs/archive/runs/camera_design/experiment_b/20261205_distributed/workspace/assets/checkpoints/stage1.ckpt'
GRID = (28, 50)  # one candidate every eight native RGB pixels
ARMS = ('full_image', 'correct_view', 'gt_crop', 'predicted_crop',
        'fresh_full_image', 'top_crop', 'fresh_view')
GRID_ARMS = {8: 'C_grid', 4: 'C_grid_4px', 2: 'C_grid_2px', 1: 'C_grid_1px'}


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight='balanced', max_iter=1000, random_state=2022))


def color_features(rgb, view, box):
    x0, y0, x1, y1 = box
    patch = rgb[view, y0:y1, x0:x1]
    small = cv2.resize(patch, (8, 16), interpolation=cv2.INTER_AREA).astype(float) / 255
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
    hist = np.histogram(hsv[:, 0], bins=np.arange(0, 181, 10), weights=hsv[:, 1]*hsv[:, 2]/255**2)[0]
    return np.r_[small.ravel(), hist / len(hsv)]


@torch.inference_mode()
def extract(model, root, scene, verify_native=False):
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Feature extraction requires a frozen PM in evaluation mode')
    with np.load(root/'train'/scene['path'], allow_pickle=False) as a:
        images, k, e = a['image'], a['intrinsics'], a['extrinsics']
        validate_camera_geometry(k, e, a['camera_ego_poses_carla'], 400, 224, a['camera_fov_degrees'])
    if images.shape != (6, 3, 224, 400) or images.dtype != np.uint8:
        raise ValueError('Expected six native RGB images')
    x = torch.from_numpy(images).float() / 255
    encoder = model.cvt.encoder
    shallow = encoder.down(encoder.backbone.layers[:encoder.backbone.idx_pick[0]+1](encoder.norm(x)))
    logits = model.signal_head(shallow).numpy()
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite signal logits')
    if verify_native:
        # Verify all-view and fixed-view parity without consulting annotations.
        for selection in (slice(None), slice(0, 1)):
            inputs = {'image': x[selection][None], 'intrinsics': torch.from_numpy(k[selection]).float()[None],
                      'extrinsics': torch.from_numpy(e[selection]).float()[None]}
            np.testing.assert_allclose(model(inputs)['signal'][0].numpy(), logits[selection].mean(0),
                                       atol=1e-5, rtol=1e-4)
    grid = F.adaptive_avg_pool2d(shallow, GRID).permute(0, 2, 3, 1).numpy()
    # A calibrated viewing ray describes each candidate relative to ego.
    yy, xx = np.indices(GRID)
    uv = np.stack((xx*8 + 4, yy*8 + 4, np.ones_like(xx)), -1)
    rays = np.einsum('vij,hwj->vhwi', np.linalg.inv(e[:, :3, :3]) @ np.linalg.inv(k), uv)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return dict(rgb=images.transpose(0, 2, 3, 1), logits=logits,
                dense=np.concatenate([grid, rays], -1).astype(np.float32),
                pooled=F.adaptive_avg_pool2d(shallow, (2, 4)).flatten(1).numpy())


def center(box):
    return (box[0]+box[2])/2, (box[1]+box[3])/2


def junction_folds(scenes):
    """Hold each junction out of every probe fit, including calibration and crop sizing."""
    for key in ('sample_id', 'scene_seed', 'sha256'):
        if len({s[key] for s in scenes}) != len(scenes):
            raise ValueError(f'Duplicate panel {key}')
    for group in sorted({s['junction'] for s in scenes}):
        train = [i for i, s in enumerate(scenes) if s['junction'] != group]
        held = [i for i, s in enumerate(scenes) if s['junction'] == group]
        if {scenes[i]['state'] for i in train} != {-1, 0, 1, 2}:
            raise ValueError(f'Missing training support when holding out junction {group}')
        yield group, train, held


def train_fold(scenes, features, train):
    rng = np.random.RandomState(2022)
    positives, background, patches, labels, sizes = [], [], [], [], []
    global_full, global_view = [], []
    for i in train:
        s, f = scenes[i], features[i]
        grid = f['dense']
        if s['state'] < 0:
            # On verified absences even a visible non-governing controller is a negative.
            bg = grid.reshape(-1, grid.shape[-1])
            background.extend(bg[rng.choice(len(bg), 128, replace=False)])
            continue
        for _, view, box in s['heads']:
            x, y = center(box)
            positives.append(grid[view, min(27, int(y/8)), min(49, int(x/8))])
        # Views with verified occlusion or no governing head in frame can include distractor lights.
        for v in s['invisible_views']:
            bg = grid[v].reshape(-1, grid.shape[-1])
            background.extend(bg[rng.choice(len(bg), 8, replace=False)])
        _, view, box = max(s['heads'], key=lambda h: h[0])
        sizes.append([box[2]-box[0], box[3]-box[1]])
        patches.append(color_features(f['rgb'], view, box))
        labels.append(s['state'])
        # The fresh full-image probe sees every view, without an oracle camera or crop.
        global_full.append(f['pooled'].mean(0))
        global_view.append(f['pooled'][view])
    locator = classifier().fit(np.asarray(positives + background),
                               [1]*len(positives) + [0]*len(background))
    # Calibrate abstention using only absence examples from the training junctions.
    null_scores = [locate(locator, features[i]['dense'])[0] for i in train if scenes[i]['state'] == -1]
    return (locator, np.median(sizes, axis=0), float(np.percentile(null_scores, 90)),
            classifier().fit(patches, labels), classifier().fit(global_full, labels),
            classifier().fit(global_view, labels))


def locate(model, grid):
    flat = grid.reshape(-1, grid.shape[-1])
    score = model.decision_function(flat)
    j = int(np.argmax(score))
    view, y, x = np.unravel_index(j, grid.shape[:-1])
    # Return plain scalars because control artifacts also save the selected center.
    return float(score[j]), int(view), int(x)*8+4, int(y)*8+4


def crop_box(point, size, *, centered=False):
    """B uses the nearest centered slice; C/D preserve original integer crop offsets."""
    wh = np.maximum(1, np.rint(size).astype(int))
    offset = wh/2 if centered else wh//2
    lo = np.clip(np.rint(np.asarray(point)-offset).astype(int), 0, np.array([400, 224])-wh)
    return [*lo.tolist(), *(lo+wh).tolist()]


def predict(fitted, f):
    """Predict from RGB-derived features and calibration, without scene annotations."""
    locator, size, cutoff, reader, fresh_full_image, fresh_view = fitted
    confidence, view, x, y = locate(locator, f['dense'])
    box = crop_box((x, y), size)
    detected = confidence > cutoff
    color = int(reader.predict([color_features(f['rgb'], view, box)])[0])
    return dict(full_image=int(f['logits'].mean(0).argmax()), correct_view=None, gt_crop=None,
                  fresh_full_image=int(fresh_full_image.predict([f['pooled'].mean(0)])[0]), fresh_view=None,
                  predicted_crop=color if detected else -1, top_crop=color,
                  predicted_view=view, predicted_box=box, detected=detected,
                  locator_score=confidence, cutoff=cutoff, correct_head=None, matched_pixels=None)


def score(fitted, f, s):
    result = predict(fitted, f)
    _, _, _, reader, _, fresh_view = fitted
    view = result['predicted_view']
    # Locate returns the grid center; boundary-clipped crops may have another center.
    _, _, x, y = locate(fitted[0], f['dense'])
    result.update(sample_id=s['sample_id'], junction=s['junction'], truth=s['state'])
    # Only now consult the held-out annotations for oracle inputs and evaluation.
    if s['heads']:
        pixels, best, truth_box = max(s['heads'], key=lambda h: h[0])
        result.update(correct_view=int(f['logits'][best].argmax()), matched_pixels=pixels,
                      fresh_view=int(fresh_view.predict([f['pooled'][best]])[0]),
                      gt_crop=int(reader.predict([color_features(f['rgb'], best, truth_box)])[0]),
                      correct_head=bool(result['detected'] and any(v == view and b[0]<=x<b[2] and b[1]<=y<b[3]
                                                        for _, v, b in s['heads'])))
    return result


def summarize(rows):
    present = [r for r in rows if r['truth'] >= 0]
    summary = {}
    absent = [r for r in rows if r['truth'] == -1]
    for arm in ARMS:
        allowed = (0, 1, 2, -1) if arm == 'predicted_crop' else (0, 1, 2)
        if any(r[arm] not in allowed for r in present):
            raise ValueError(f'Missing or invalid positive prediction for {arm}')
        matrix = [[sum(r['truth']==t and r[arm]==p for r in present) for p in (0,1,2,-1)] for t in range(3)]
        totals = [sum(r['truth']==t for r in present) for t in range(3)]
        if not all(totals):
            raise ValueError('Color recall requires held-out examples of all three colors')
        # Denominators include ALL visible positives, including locator abstentions.
        recall = [m[t]/totals[t] for t,m in enumerate(matrix)]
        summary[arm] = dict(balanced_accuracy=sum(recall)/3, recall=recall,
                            support=totals, confusion_RYG_abstain=matrix,
                            absence_false_positives=None)
        if arm == 'predicted_crop':
            if any(r[arm] not in allowed for r in absent):
                raise ValueError('Missing or invalid absence prediction')
            false_positives = sum(r[arm] != -1 for r in absent)
            summary[arm]['absence_false_positives'] = dict(
                count=false_positives, total=len(absent),
                rate=false_positives/len(absent) if absent else None)
    summary['correct_head_center'] = [sum(r['correct_head'] for r in present), len(present)]
    summary['correct_head_and_state'] = [sum(r['correct_head'] and r['predicted_crop']==r['truth']
                                           for r in present), len(present)]
    return summary


def load_control_reference(reference, root):
    """Reuse the completed panel verbatim and verify its immutable input bytes."""
    names = ('panel', 'predictions', 'metrics', 'checkpoint')
    saved = {name: json.loads((reference/f'{name}.json').read_text()) for name in names}
    saved['hashes'] = {name: native.checksum(reference/f'{name}.json') for name in names}
    rows = saved['panel']
    if len(rows) != 200 or Counter(s['state'] for s in rows) != {-1:20, 0:60, 1:60, 2:60}:
        raise ValueError('Control requires the completed 200-scene pilot panel')
    list(junction_folds(rows))
    ids = [r['sample_id'] for r in saved['predictions']]
    if len(ids) != len(set(ids)) or set(ids) != {s['sample_id'] for s in rows}:
        raise ValueError('Reference predictions do not match the panel')
    for row in rows:
        path = root/'train'/row['path']
        if not path.resolve().is_relative_to((root/'train').resolve()) or native.checksum(path) != row['sha256']:
            raise ValueError(f'Changed panel payload: {row["sample_id"]}')
    for path, key in ((STAGE2, 'checkpoint_sha256'), (DONOR, 'stage1_checkpoint_sha256')):
        if native.checksum(path) != saved['checkpoint'][key]:
            raise ValueError(f'Changed reference checkpoint: {path}')
    return saved


def require_prediction_replay(actual, expected):
    """No serialized readers exist in the pilot; require deterministic refit replay."""
    for key, value in expected.items():
        agrees = (np.isclose(actual[key], value, rtol=1e-7, atol=1e-8)
                  if key in ('cutoff', 'locator_score') else actual[key] == value)
        if not agrees:
            raise ValueError(f'Refit differs from pilot for {actual["sample_id"]}: {key}')


def nearest_grid_point(point, spacing):
    """Nested integer grids retain the original 4+8k centers; ties choose lower pixels."""
    if spacing not in GRID_ARMS:
        raise ValueError('Supported grid spacings are 8, 4, 2 and 1 pixels')
    return [int(axis[np.argmin(np.abs(axis-target))])
            for axis, target in zip((np.arange(4 % spacing, 400, spacing),
                                    np.arange(4 % spacing, 224, spacing)), point)]


def control_predictions(fitted, feature, scene, baseline, grid_spacings=(8,)):
    """A-C use the same oracle head; D remains annotation-free learned selection."""
    _, size, _, reader, _, _ = fitted
    _, learned_view, dx, dy = locate(fitted[0], feature['dense'])
    learned = dict(view=learned_view, box=baseline['predicted_box'], selection_center=[dx, dy])
    arms = {name: dict(learned, prediction=baseline[key])
            for name, key in (('D_forced', 'top_crop'), ('D_abstain', 'predicted_crop'))}
    result = dict(sample_id=scene['sample_id'], junction=scene['junction'], truth=scene['state'],
                  detected=baseline['detected'], arms=arms)
    if scene['state'] < 0:
        return result
    _, view, truth_box = max(scene['heads'], key=lambda h: h[0])
    point = center(truth_box)
    points = {GRID_ARMS[spacing]: nearest_grid_point(point, spacing) for spacing in grid_spacings}
    boxes = {'A_exact': truth_box, 'B_center': crop_box(point, size, centered=True)}
    boxes.update({name: crop_box(candidate, size) for name, candidate in points.items()})
    for name, box in boxes.items():
        prediction = int(reader.predict([color_features(feature['rgb'], view, box)])[0])
        arms[name] = dict(prediction=prediction, view=view, box=box,
                          selection_center=list(points.get(name, point)))
    result.update(verified_view=view, verified_box=truth_box, verified_center=list(point))
    for arm in arms.values():
        x, y = arm['selection_center']
        arm['crop_center'] = list(center(arm['box']))
        arm['center_inside_selected_box'] = bool(arm['view'] == view and
            truth_box[0] <= x < truth_box[2] and truth_box[1] <= y < truth_box[3])
        arm['center_inside_any_box'] = bool(any(v == arm['view'] and b[0] <= x < b[2] and b[1] <= y < b[3]
                                              for _, v, b in scene['heads']))
    if arms['A_exact']['prediction'] != baseline['gt_crop']:
        raise ValueError('Exact control crop differs from the original oracle arm')
    return result


def predict_pixel_locator(locator, cutoff, reader, size, feature):
    """Read a learned crop using frozen reader weights and inference-only inputs."""
    confidence, view, x, y = pixel_locator.locate(locator, feature, size)
    box = crop_box((x, y), size)
    color = int(reader.predict([color_features(feature['rgb'], view, box)])[0])
    common = dict(view=view, box=box, selection_center=[x, y], crop_center=list(center(box)),
                  locator_score=confidence, cutoff=cutoff)
    return {'L_forced': dict(common, prediction=color),
            'L_abstain': dict(common, prediction=color if confidence > cutoff else -1)}


def add_locator_scores(row, arms, scene):
    """Consult annotations only after the new locator has made its predictions."""
    if scene['state'] >= 0:
        _, view, box = max(scene['heads'], key=lambda h: h[0])
        for arm in arms.values():
            x, y = arm['selection_center']
            arm['center_inside_selected_box'] = bool(arm['view'] == view and
                box[0] <= x < box[2] and box[1] <= y < box[3])
            arm['center_inside_any_box'] = bool(any(v == arm['view'] and
                b[0] <= x < b[2] and b[1] <= y < b[3] for _, v, b in scene['heads']))
    row['arms'].update(arms)


def reader_digest(reader):
    """Check all fitted reader/scaler state, without changing its parameters."""
    return hashlib.sha256(pickle.dumps(reader, protocol=4)).hexdigest()


def summarize_control(rows, grid_spacings=(8,), *, improved_locator=False):
    """Report all-positive denominators; accepted coverage excludes abstentions."""
    positive = [r for r in rows if r['truth'] >= 0]
    totals = [sum(r['truth'] == c for r in positive) for c in range(3)]
    summary = {}
    names = ('A_exact', 'B_center', *(GRID_ARMS[s] for s in grid_spacings), 'D_forced', 'D_abstain')
    if improved_locator:
        names += ('L_forced', 'L_abstain')
    for name in names:
        matrix = [[sum(r['truth'] == c and r['arms'][name]['prediction'] == p for r in positive)
                   for p in (0,1,2,-1)] for c in range(3)]
        recall = [matrix[c][c]/totals[c] for c in range(3)]
        coverage = {}
        for target in ('selected', 'any'):
            key = f'center_inside_{target}_box'
            geometric = [sum(r['truth'] == c and r['arms'][name][key] for r in positive) for c in range(3)]
            accepted = [sum(r['truth'] == c and r['arms'][name][key]
                            and r['arms'][name]['prediction'] != -1 for r in positive) for c in range(3)]
            coverage[target] = dict(geometric_counts=geometric, accepted_counts=accepted,
                geometric_fraction=sum(geometric)/len(positive), accepted_fraction=sum(accepted)/len(positive),
                geometric_by_color=[geometric[c]/totals[c] for c in range(3)],
                accepted_by_color=[accepted[c]/totals[c] for c in range(3)])
        summary[name] = dict(recall=recall, balanced_accuracy=sum(recall)/3, support=totals,
            confusion_RYG_abstain=matrix, center_coverage=coverage, absence_false_positives=None)
        if name in ('D_abstain', 'L_abstain'):
            absent = [r for r in rows if r['truth'] == -1]
            count = sum(r['arms'][name]['prediction'] != -1 for r in absent)
            summary[name]['absence_false_positives'] = dict(count=count, total=len(absent),
                                                           rate=count/len(absent) if absent else None)
    return summary


def draw_control_examples(output, rows, features, scenes):
    """One fixed example per color, selected by ID rather than prediction outcome."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    by_id = {s['sample_id']: (f, s) for s, f in zip(scenes, features)}
    colors = {'B_center': 'cyan', 'C_grid': 'gold', 'C_grid_4px': 'orange',
              'C_grid_2px': 'dodgerblue', 'C_grid_1px': 'white', 'D_forced': 'magenta',
              'L_forced': 'red'}
    for color in range(3):
        row = min((r for r in rows if r['truth'] == color), key=lambda r: r['sample_id'])
        feature, scene = by_id[row['sample_id']]
        truth_view = row['verified_view']
        learned_name = 'L_forced' if 'L_forced' in row['arms'] else 'D_forced'
        learned_view = row['arms'][learned_name]['view']
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        for col, view in enumerate((truth_view, learned_view)):
            for ax in axes[:, col]:
                ax.imshow(feature['rgb'][view], interpolation='nearest')
                for _, v, box in scene['heads']:
                    if v == view:
                        ax.add_patch(Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                               fill=False, edgecolor='lime', linewidth=1.4))
                for name, color_name in colors.items():
                    if name not in row['arms']:
                        continue
                    arm = row['arms'][name]
                    if arm['view'] == view:
                        b = arm['box']
                        ax.add_patch(Rectangle((b[0],b[1]), b[2]-b[0], b[3]-b[1],
                                               fill=False, edgecolor=color_name, linewidth=1))
                if view == truth_view:
                    for name in GRID_ARMS.values():
                        if name in row['arms']:
                            ax.plot(*row['arms'][name]['selection_center'], '+', color=colors[name], markersize=9)
            point = row['verified_center'] if col == 0 else row['arms'][learned_name]['selection_center']
            axes[1,col].set_xlim(max(0,point[0]-24), min(400,point[0]+24))
            axes[1,col].set_ylim(min(224,point[1]+24), max(0,point[1]-24))
            axes[0,col].set_title(f'{"Verified" if col == 0 else learned_name} camera {view}')
        legend = '; '.join(f'{name}: {color}' for name, color in colors.items() if name in row['arms'])
        acceptance = f'D accepted: {row["detected"]}'
        if 'L_abstain' in row['arms']:
            acceptance += f' | L accepted: {row["arms"]["L_abstain"]["prediction"] != -1}'
        fig.suptitle(f'{row["sample_id"]} | truth {("red","yellow","green")[color]} | '
                     f'{acceptance}\nGreen: verified; +: grid center\n{legend}', fontsize=10)
        fig.tight_layout()
        fig.savefig(output/f'{row["sample_id"]}.png', dpi=160)
        plt.close(fig)


def run_control(args):
    grid_spacings = (8, 4, 2, 1) if getattr(args, 'grid_sweep', False) else (8,)
    improved_locator = getattr(args, 'mode', 'control') == 'locator'
    started = time.monotonic()
    reference = load_control_reference(args.reference, args.data)
    scenes = reference['panel']
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pm = load_multitask_from_stage2(STAGE2, stage1_checkpoint_path=DONOR).eval().requires_grad_(False)
    frozen = _state_hashes(pm)
    features = []
    for i, scene in enumerate(scenes):
        features.append(extract(pm, args.data, scene, verify_native=(i == 0)))
        if improved_locator and (i == 0 or (i+1) % 20 == 0):
            print(f'Frozen features: {i+1}/{len(scenes)} scenes', flush=True)
    if _state_hashes(pm) != frozen:
        raise RuntimeError('Frozen PM changed during feature extraction')
    expected = {r['sample_id']: r for r in reference['predictions']}
    rows, folds, fitted_artifacts = [], [], {}
    for group, train, held in junction_folds(scenes):
        fitted = train_fold(scenes, features, train)
        reader_before = reader_digest(fitted[3])
        # Prove that reader reconstruction matches the completed reference first.
        baselines = {i: score(fitted, features[i], scenes[i]) for i in held}
        for i in held:
            require_prediction_replay(baselines[i], expected[scenes[i]['sample_id']])
        if improved_locator:
            print(f'Locator junction {group}: fitting on {len(train)} training scenes', flush=True)
            locator, cutoff = pixel_locator.fit(scenes, features, train, fitted[1])
        for position, i in enumerate(held, 1):
            baseline = baselines[i]
            row = control_predictions(fitted, features[i], scenes[i], baseline, grid_spacings)
            if improved_locator:
                arms = predict_pixel_locator(locator, cutoff, fitted[3], fitted[1], features[i])
                add_locator_scores(row, arms, scenes[i])
                print(f'Locator junction {group}: {position}/{len(held)} held-out scenes; '
                      f'{time.monotonic()-started:.1f}s elapsed', flush=True)
            rows.append(row)
        if reader_digest(fitted[3]) != reader_before:
            raise RuntimeError('Frozen crop reader changed during localization')
        folds.append(dict(junction=group, train_ids=[scenes[i]['sample_id'] for i in train],
                          held_ids=[scenes[i]['sample_id'] for i in held], crop_size=fitted[1].tolist(),
                          abstention_cutoff=fitted[2]))
        folds[-1]['reader_sha256'] = reader_before
        if improved_locator:
            folds[-1]['locator_cutoff'] = cutoff
            fitted_artifacts[group] = dict(locator=locator, reader=fitted[3],
                                           crop_size=fitted[1], cutoff=cutoff)
        print(f'Control junction {group}: original predictions reproduced', flush=True)
    if _state_hashes(pm) != frozen:
        raise RuntimeError('Frozen PM changed during localization control')
    if any(native.checksum(args.reference/f'{name}.json') != digest for name, digest in reference['hashes'].items()):
        raise ValueError('Reference changed during control')
    summary = summarize_control(rows, grid_spacings, improved_locator=improved_locator)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(reference=str(args.reference.resolve()), reference_sha256=reference['hashes'],
        checkpoint=pm.stage2_provenance, original_prediction_replay=True,
        reader='Deterministic refit of original train_fold; pilot did not serialize fitted readers',
        center_definition='Intended selection point; crop_center separately records pixel rounding/clipping',
        controls='A-C use oracle geometry only; D is unchanged learned selection', folds=folds,
        grid_spacings=list(grid_spacings),
        grid_definition='Nested integer centers: 4 modulo spacing; nearest center, lower-coordinate ties. Same crop size/rounding/clipping at every spacing.')
    for name, data in (('predictions', rows), ('metrics', summary), ('provenance', metadata), ('panel', scenes)):
        (args.output/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    if improved_locator:
        # Local fitted artifacts allow replay without fitting the reader again.
        import joblib
        joblib.dump(fitted_artifacts, args.output/'fold_models.joblib')
        metadata.update(locator='Native-pixel RGB/context plus frozen PM features and calibrated rays',
                        locator_grid_spacing=1, reader_unchanged=True, elapsed_seconds=time.monotonic()-started,
                        source_sha256={p.name: native.checksum(p) for p in
                                       (Path(__file__), Path(pixel_locator.__file__))},
                        limitation='Held junctions excluded from new fits, but historical PM used Town03 scenes')
        (args.output/'provenance.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    draw_control_examples(args.output, rows, features, scenes)
    print('Control       Red recall  Yellow recall  Green recall  Balanced accuracy  Selected-head center coverage (geometric/accepted)')
    for name, result in summary.items():
        r, y, g = result['recall']
        c = result['center_coverage']['selected']
        print(f'{name:12s} {r:10.1%} {y:14.1%} {g:13.1%} {result["balanced_accuracy"]:18.1%}'
              f' {c["geometric_fraction"]:10.1%}/{c["accepted_fraction"]:.1%}')
    for name in ('D_forced', 'D_abstain'):
        coverage = summary[name]['center_coverage']['any']
        print(f'{name} any governing head center coverage: '
              f'{coverage["geometric_fraction"]:.1%} geometric, {coverage["accepted_fraction"]:.1%} accepted')
    print('D_abstain absence false positives:', summary['D_abstain']['absence_false_positives'])
    if improved_locator:
        for name in ('L_forced', 'L_abstain'):
            coverage = summary[name]['center_coverage']['any']
            print(f'{name} any governing head center coverage: '
                  f'{coverage["geometric_fraction"]:.1%} geometric, {coverage["accepted_fraction"]:.1%} accepted')
        print('L_abstain absence false positives:', summary['L_abstain']['absence_false_positives'])
    print('Results:', args.output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['file-list', 'check', 'compare', 'control', 'locator'])
    ap.add_argument('--data', type=Path)
    ap.add_argument('--training-manifest', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--reference', type=Path, help='Completed pilot directory for control or locator mode')
    ap.add_argument('--absence-candidates', type=int, default=128)
    ap.add_argument('--grid-sweep', action='store_true', help='control only: compare nested 8/4/2/1-pixel oracle grids')
    args = ap.parse_args()
    if args.grid_sweep and args.mode != 'control':
        ap.error('--grid-sweep requires control mode')
    if args.absence_candidates < 20:
        ap.error('Need at least 20 absence candidates')
    if args.mode == 'file-list':
        chosen, negatives = shortlist(args.absence_candidates)
        print('\n'.join(paths_for_transfer([*chosen, *negatives])))
        return
    if args.mode in ('control', 'locator'):
        if args.data is None or args.reference is None or args.output is None:
            ap.error('control/locator requires --data, --reference and --output')
        if (args.output.exists() or args.output.resolve().is_relative_to(args.data.resolve())
                or args.output.resolve().is_relative_to(args.reference.resolve())):
            ap.error('Choose a fresh --output outside the data and reference directories')
        run_control(args)
        return
    if args.data is None or args.training_manifest is None:
        ap.error('--data and --training-manifest are required')
    scenes = build_panel(args.data, args.training_manifest, args.absence_candidates)
    folds = list(junction_folds(scenes))
    groups = [g for g, _, _ in folds]
    counts = {g: dict(Counter(s['state'] for s in scenes if s['junction']==g)) for g in groups}
    print('Verified 200 scenes. Counts by junction (0 red, 1 yellow, 2 green, -1 absent):', counts, flush=True)
    if args.mode == 'check':
        return
    if args.output is None or args.output.exists() or args.output.resolve().is_relative_to(args.data.resolve()):
        ap.error('Choose a fresh --output outside the staged data')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if native.checksum(STAGE2) != 'bb81244cca120061d91552d8805548adacaac46876d121d3bfc290a78d7b781b':
        raise ValueError('Wrong Stage 2 model')
    pm = load_multitask_from_stage2(STAGE2, stage1_checkpoint_path=DONOR).eval().requires_grad_(False)
    frozen = _state_hashes(pm)
    features = [extract(pm, args.data, s, verify_native=(i == 0)) for i, s in enumerate(scenes)]
    if _state_hashes(pm) != frozen:
        raise RuntimeError('Frozen PM parameter or buffer changed during feature extraction')
    predictions = []
    for g, train, held in folds:
        model = train_fold(scenes, features, train)
        predictions.extend(score(model, features[i], scenes[i]) for i in held)
        print(f'Junction {g}: {len(held)} held-out predictions', flush=True)
    if _state_hashes(pm) != frozen:
        raise RuntimeError('Frozen PM changed during comparison')
    summary = summarize(predictions)
    print('Arm                  Red recall   Yellow recall   Green recall   Balanced accuracy')
    for arm, result in summary.items():
        if isinstance(result, dict):
            r, y, g = result['recall']
            print(f"{arm:18s} {r:10.1%} {y:15.1%} {g:14.1%} {result['balanced_accuracy']:18.1%}")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in [('panel', scenes), ('metrics', summary), ('predictions', predictions),
                       ('checkpoint', pm.stage2_provenance)]:
        (args.output/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    print('Absence false positives (predicted_crop only):', summary['predicted_crop']['absence_false_positives'])
    print('Absence metrics: not applicable to the other, three-color-only arms.')
    print('Correct governing-head center (count, total):', summary['correct_head_center'])
    print('Results:', args.output)


if __name__ == '__main__':
    main()
