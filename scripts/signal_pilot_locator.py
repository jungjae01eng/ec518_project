"""Box-supervised native-pixel locator for the manual signal pilot.

Only fitting reads annotations. Inference consumes RGB and frozen image/calibration
features, with crop dimensions learned on the training junctions.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CHUNK_SIZE = 4096


def _features(feature, view, points, size):
    """Sample native RGB detail and bilinear frozen context at integer (x, y)."""
    rgb = feature['rgb'][view]
    height, width = rgb.shape[:2]
    points = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    wh = np.maximum(1, np.rint(size).astype(int))
    if wh.shape != (2,) or np.any(wh > [width, height]):
        raise ValueError('Crop size must fit the native image')

    # A small patch grid preserves color and housing detail lost by 8px pooling.
    offsets = np.array([(x, y) for y in (-.5, -.25, 0, .25, .5)
                        for x in (-.5, 0, .5)])
    patch_points = points[:, None] + np.rint(offsets * wh).astype(int)
    patch_points = np.clip(patch_points, [0, 0], [width-1, height-1])
    patch = rgb[patch_points[..., 1], patch_points[..., 0]].astype(np.float32)/255
    bright = patch.max(-1, keepdims=True)
    chroma = bright - patch.min(-1, keepdims=True)
    detail = np.concatenate((patch, bright, chroma), axis=-1).reshape(len(points), -1)
    outer = np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)])
    context_points = np.clip(points[:, None] + outer * wh, [0, 0], [width-1, height-1])
    context = rgb[context_points[..., 1], context_points[..., 0]].astype(np.float32)/255
    contrast = patch.mean(1) - context.mean(1)

    # Original dense candidates are centered at 4+8k, not at image corners.
    dense = feature['dense'][view]
    coordinates = np.clip((points-4)/8, [0, 0], [dense.shape[1]-1, dense.shape[0]-1])
    lo = np.floor(coordinates).astype(int)
    hi = np.minimum(lo+1, [dense.shape[1]-1, dense.shape[0]-1])
    dx, dy = (coordinates-lo).T
    frozen = ((1-dx)[:, None]*(1-dy)[:, None]*dense[lo[:, 1], lo[:, 0]] +
              dx[:, None]*(1-dy)[:, None]*dense[lo[:, 1], hi[:, 0]] +
              (1-dx)[:, None]*dy[:, None]*dense[hi[:, 1], lo[:, 0]] +
              dx[:, None]*dy[:, None]*dense[hi[:, 1], hi[:, 0]])
    result = np.concatenate((detail, context.reshape(len(points), -1), contrast, frozen), axis=1)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite locator features')
    return result.astype(np.float32)


def locate(locator, feature, size):
    """Scan every native pixel in every camera, without labels or oracle view selection."""
    best = None
    height, width = feature['rgb'].shape[1:3]
    for view in range(len(feature['rgb'])):
        for start in range(0, height*width, CHUNK_SIZE):
            indices = np.arange(start, min(start+CHUNK_SIZE, height*width))
            points = np.column_stack((indices % width, indices // width))
            scores = locator.decision_function(_features(feature, view, points, size))
            if not np.isfinite(scores).all():
                raise ValueError('Nonfinite locator scores')
            chosen = int(np.argmax(scores))
            candidate = (float(scores[chosen]), view, int(points[chosen, 0]), int(points[chosen, 1]))
            # Stable ties prefer earlier camera, row and column.
            if best is None or candidate[0] > best[0]:
                best = candidate
    if best is None:
        raise ValueError('Locator requires at least one nonempty camera image')
    return best


def fit(scenes, features, train, size):
    """Fit boxes and known-negative views from training junctions only."""
    rng = np.random.RandomState(2022)
    positive, negative = [], []
    for i in train:
        scene, feature = scenes[i], features[i]
        height, width = feature['rgb'].shape[1:3]
        for _, view, box in scene['heads']:
            # Equal, small per-head support avoids weighting heads by rectangle area.
            point = np.floor((np.asarray(box[:2])+box[2:])/2).astype(int)
            points = np.unique(np.clip(point + np.array([(x, y) for y in (-1, 0, 1)
                                                        for x in (-1, 0, 1)]),
                                       box[:2], np.asarray(box[2:])-1), axis=0)
            positive.append(_features(feature, view, points, size))
        # Unlisted boxes do not prove background. Unknown views remain unsupervised.
        views = range(len(feature['rgb'])) if scene['state'] == -1 else scene['invisible_views']
        count = 128 if scene['state'] == -1 else 32
        for view in views:
            indices = rng.choice(height*width, min(count, height*width), replace=False)
            points = np.column_stack((indices % width, indices // width))
            negative.append(_features(feature, view, points, size))
    if not positive or not negative:
        raise ValueError('Locator fit requires verified positive and negative training examples')
    positive, negative = np.concatenate(positive), np.concatenate(negative)
    x = np.concatenate((positive, negative))
    y = np.r_[np.ones(len(positive)), np.zeros(len(negative))]
    locator = make_pipeline(StandardScaler(), LogisticRegression(
        C=.1, class_weight='balanced', max_iter=1000, random_state=2022)).fit(x, y)

    # Preserve the original cutoff policy and never calibrate on held-out scenes.
    absence = [locate(locator, features[i], size)[0] for i in train if scenes[i]['state'] == -1]
    if not absence:
        raise ValueError('Locator cutoff requires training-junction absence scenes')
    return locator, float(np.percentile(absence, 90))
