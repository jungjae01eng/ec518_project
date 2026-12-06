"""Manual CPU comparison of signal localization on a fixed Town03 panel."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signal_pilot_panel import ARCHIVE, ROOT, build_panel, native, paths_for_transfer, shortlist
from av_rig_design.data_collection.diser_annotations import validate_camera_geometry
from av_rig_design.perception.cvt import load_multitask_from_stage2
from av_rig_design.perception.training import _state_hashes

STAGE2 = ARCHIVE/'project/outputs/stage2/stage2-10k-5epochs-9035149/step_checkpoints/epoch=4-step=25000.ckpt'
DONOR = ROOT/'outputs/camera_design/experiment_b/20261205_distributed/workspace/assets/checkpoints/stage1.ckpt'
GRID = (28, 50)  # one candidate every eight native RGB pixels
ARMS = ('full_image', 'correct_view', 'gt_crop', 'predicted_crop',
        'fresh_full_image', 'top_crop', 'fresh_view')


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
        best = max(scene['heads'], key=lambda h: h[0])[1]
        for selection in (slice(None), slice(best, best+1)):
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
    return float(score[j]), int(view), x*8+4, y*8+4


def predict(fitted, f):
    """Predict from RGB-derived features and calibration, without scene annotations."""
    locator, size, cutoff, reader, fresh_full_image, fresh_view = fitted
    confidence, view, x, y = locate(locator, f['dense'])
    wh = np.maximum(1, np.rint(size).astype(int))
    lo = np.clip(np.array([x, y])-wh//2, 0, np.array([400,224])-wh)
    box = [*lo.tolist(), *(lo+wh).tolist()]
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['file-list', 'check', 'compare'])
    ap.add_argument('--data', type=Path)
    ap.add_argument('--training-manifest', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--absence-candidates', type=int, default=128)
    args = ap.parse_args()
    if args.absence_candidates < 20:
        ap.error('Need at least 20 absence candidates')
    if args.mode == 'file-list':
        chosen, negatives = shortlist(args.absence_candidates)
        print('\n'.join(paths_for_transfer([*chosen, *negatives])))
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
