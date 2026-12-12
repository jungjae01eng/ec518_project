"""Score ranked RGB proposals against per-view CARLA evidence after inference."""
from collections import Counter

import cv2
import numpy as np

TOP_K = (1, 3, 5, 10)


def score_scene(candidates, semantic, known, heads, governing_pixels):
    """Match integer native-pixel centers in their original views, in score order.

    Each 8-connected visible light-class region in one camera is a proxy target.
    Different heads may touch, and one head may have disconnected visible parts.
    """
    if semantic.ndim != 3 or semantic.shape[0] != 6 or any(
            mask.shape != semantic.shape or mask.dtype != bool
            for mask in (semantic, known, governing_pixels)):
        raise ValueError('Expected boolean evidence masks of matching [6,H,W] shape')
    if np.any(governing_pixels & ~(semantic & known)):
        raise ValueError('Verified governing pixels require evaluable light-class pixels')
    if bool(heads) != bool(governing_pixels.any()):
        raise ValueError('Governing boxes and verified pixels disagree on visibility')

    # Components remain separate across cameras. Even a one-pixel light counts.
    labels, centroids, governing_yx, total = [], [], [], 0
    for view in range(6):
        n, ids, _, centers = cv2.connectedComponentsWithStats(
            (semantic[view] & known[view]).astype(np.uint8), connectivity=8)
        labels.append(ids)
        centroids.append(centers)
        governing_yx.append(np.argwhere(governing_pixels[view]))
        total += n - 1

    # Each component can earn one true positive, at its first ranked center hit.
    matched = set()
    ranked = []
    first_governing = None
    previous = float('inf')
    _, height, width = semantic.shape
    for index, point in enumerate(candidates[:max(TOP_K)]):
        score = float(point['score'])
        view, x, y = (point[key] for key in ('view', 'x', 'y'))
        if not all(isinstance(v, (int, np.integer)) for v in (view, x, y)):
            raise ValueError('Proposal centers must be integer native RGB coordinates')
        if not (0 <= view < 6 and 0 <= y < height and 0 <= x < width):
            raise ValueError('Proposal center outside its camera image')
        if not np.isfinite(score) or score > previous:
            raise ValueError('Expected finite scores sorted across all cameras in descending order')
        previous = score
        component = int(labels[view][y, x])
        key = (view, component)
        error = None
        if not known[view, y, x]:
            outcome = 'unknown'
        elif component == 0:
            outcome = 'background'
        elif key in matched:
            outcome = 'duplicate'
        else:
            outcome = 'matched'
            matched.add(key)
            cx, cy = centroids[view][component]
            error = float(np.hypot(x - cx, y - cy))
        inside = any(v == view and x0 <= x < x1 and y0 <= y < y1
                     for _, v, (x0, y0, x1, y1) in heads)
        governing = bool(governing_pixels[view, y, x])
        nearby = governing_yx[view]
        distance = None
        if len(nearby):
            distance = float(np.min(np.hypot(nearby[:, 0]-y, nearby[:, 1]-x)))
        if governing and first_governing is None:
            first_governing = index
        ranked.append(dict(outcome=outcome, centroid_error_px=error, governing_distance_px=distance,
                           governing_box=bool(inside), governing_pixel=governing))
    return dict(semantic_components=total, visible_governing=bool(heads), ranked=ranked,
                first_governing_pixel_index=first_governing)


def summarize(scene_scores):
    """Pool component counts across scenes. Governing coverage counts each scene once."""
    total = sum(s['semantic_components'] for s in scene_scores)
    visible = sum(s['visible_governing'] for s in scene_scores)
    results = {}
    for k in TOP_K:
        counts = Counter()
        errors = []
        governing_distances = []
        boxes, pixels = 0, 0
        for scene in scene_scores:
            ranked = scene['ranked'][:k]
            counts.update(r['outcome'] for r in ranked)
            errors.extend(r['centroid_error_px'] for r in ranked if r['outcome'] == 'matched')
            boxes += any(r['governing_box'] for r in ranked)
            pixels += any(r['governing_pixel'] for r in ranked)
            # Report the closest proposed center to actual governing support. A
            # proposal from a different camera has no comparable pixel distance.
            distances = [r['governing_distance_px'] for r in ranked if r['governing_distance_px'] is not None]
            if distances:
                governing_distances.append(min(distances))
        results[str(k)] = dict(
            scenes=len(scene_scores), proposals=sum(counts.values()), components=total,
            detected_components=counts['matched'],
            component_recall=counts['matched'] / total if total else None,
            false_positives=counts['duplicate'] + counts['background'],
            duplicate_proposals=counts['duplicate'], known_background=counts['background'],
            unknown=counts['unknown'], centroid_error_count=len(errors),
            matched_centroid_mean_px=float(np.mean(errors)) if errors else None,
            matched_centroid_median_px=float(np.median(errors)) if errors else None,
            governing_same_view_scenes=len(governing_distances),
            governing_no_same_view_scenes=visible-len(governing_distances),
            governing_closest_pixel_median_px=(float(np.median(governing_distances))
                                                if governing_distances else None),
            visible_governing_scenes=visible, governing_box_scenes=boxes, governing_pixel_scenes=pixels,
            governing_box_scene_recall=boxes / visible if visible else None,
            governing_pixel_scene_recall=pixels / visible if visible else None)
    return results
