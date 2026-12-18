"""Small RGB-only native-resolution semantic detector for the offline Town03 pilot."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Three valid convolutions use a 9x9 RGB patch without discarding a pixel grid.
RADIUS = 4
NMS_RADIUS = 4
SEED = 2022


def _rgb_array(rgb):
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError('Expected a native uint8 H x W x 3 RGB image')
    return image


def training_examples(rgb, positive_mask, negative_mask, *, seed, hard_scores=None):
    """Sample labeled patches from one training view. Both masks exclude unknowns."""
    image = _rgb_array(rgb)
    positive, negative = np.asarray(positive_mask), np.asarray(negative_mask)
    if any(mask.dtype != bool or mask.shape != image.shape[:2] for mask in (positive, negative)):
        raise ValueError('Both training masks must be boolean and match the native image')
    if np.any(positive & negative):
        raise ValueError('A supervised pixel cannot be both positive and negative')

    # Cap each class per view so a single nearby light cannot dominate the fit.
    rng = np.random.default_rng(seed)
    selected = []
    for mask in (positive, negative):
        indices = np.flatnonzero(mask)
        selected.append(rng.choice(indices, min(len(indices), 64), replace=False))
    if hard_scores is not None:
        if hard_scores.shape != negative.shape or not np.isfinite(hard_scores).all():
            raise ValueError('Hard-negative scores must be finite native-resolution scores')
        # Retain the first half of the original random negatives. Stable score ties
        # prefer lower pixel indices; every replacement is a verified negative.
        count = len(selected[1]) // 2
        if count:
            keep = selected[1][:-count]
            available = np.setdiff1d(np.flatnonzero(negative), keep)
            order = np.argsort(-hard_scores.ravel()[available], kind='stable')
            selected[1] = np.concatenate((keep, available[order[:count]]))
    y, x = np.unravel_index(np.concatenate(selected), positive.shape)
    target = np.repeat(np.array([1, 0], dtype=np.uint8), [len(a) for a in selected])
    offsets = np.arange(-RADIUS, RADIUS + 1)
    rows = np.clip(y[:, None] + offsets, 0, image.shape[0] - 1)
    cols = np.clip(x[:, None] + offsets, 0, image.shape[1] - 1)
    return image[rows[:, :, None], cols[:, None, :]], target


def fit_detector(examples, *, mine_negatives=None, epochs=6, observer=None):
    """Fit one stride-one heatmap on patch/target pairs from training junctions only."""
    patches, labels = zip(*examples)
    x = torch.from_numpy(np.concatenate(patches)).permute(0, 3, 1, 2)
    y = torch.from_numpy(np.concatenate(labels)).float()
    positives = int(y.sum())
    if not 0 < positives < len(y):
        raise ValueError('Detector requires both semantic classes in its training folds')

    # Isolate initialization and shuffling from the fixed perception model and reader.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = nn.Sequential(
            nn.Conv2d(3, 12, 3), nn.ReLU(),
            nn.Conv2d(12, 12, 3, dilation=2), nn.ReLU(),
            nn.Conv2d(12, 1, 3),
        )
    generator = torch.Generator().manual_seed(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - positives) / positives))
    if epochs < 1:
        raise ValueError('Expected a positive epoch budget')

    def report(epoch, trajectory_loss=None):
        if observer is None:
            return
        # Observe the fixed sampled patches with no optimizer or RNG changes.
        with torch.no_grad():
            total = sum(float(criterion(model(chunk.float() / 255).reshape(-1), target)) * len(target)
                        for chunk, target in zip(x.split(256), y.split(256)))
        observer(epoch, model, optimizer, generator, dict(
            sampled_weighted_bce=total / len(y), trajectory_weighted_bce=trajectory_loss,
            positive_samples=positives, negative_samples=len(y)-positives,
            positive_weight=(len(y)-positives)/positives,
            optimizer_updates=epoch * ((len(y)+255)//256)))

    report(0)
    for epoch in range(epochs):
        if epoch == 3 and mine_negatives is not None:
            # Mine once with this fold's partially fitted detector, then keep the
            # same Adam state, shuffle stream and remaining three-epoch budget.
            new_patches, new_labels = zip(*mine_negatives(model.eval()))
            replacement = torch.from_numpy(np.concatenate(new_patches)).permute(0, 3, 1, 2)
            targets = torch.from_numpy(np.concatenate(new_labels)).float()
            if (replacement.shape != x.shape or not torch.equal(targets, y)
                    or not torch.equal(replacement[y == 1], x[y == 1])):
                raise ValueError('Mining must preserve example counts, labels and positive patches')
            x = replacement
            model.train()
        total_loss = 0.
        for indices in torch.randperm(len(y), generator=generator).split(256):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[indices].float() / 255).reshape(-1)
            loss = criterion(logits, y[indices])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite detector training loss')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        report(epoch+1, total_loss / len(y))
    return model.eval()


@torch.no_grad()
def score_pixels(model, rgb):
    """Compute native RGB heatmaps for inference or training-fold negative mining."""
    views = np.asarray(rgb)
    if views.ndim != 4 or not len(views):
        raise ValueError('Expected a nonempty stack of RGB images')
    scores = []
    for view in views:
        image = torch.from_numpy(np.ascontiguousarray(_rgb_array(view))).permute(2, 0, 1)
        # Replication agrees with training_examples at the first and last pixels.
        image = F.pad(image[None].float() / 255, (RADIUS,) * 4, mode='replicate')
        scores.append(model(image)[0, 0].sigmoid().numpy())
    heatmap = np.stack(scores)
    if not np.isfinite(heatmap).all():
        raise ValueError('Nonfinite detector heatmap')
    return heatmap


def propose(model, rgb, top_k=10):
    """Select global top-k RGB heatmap peaks with within-camera suppression."""
    if top_k < 1:
        raise ValueError('Expected a positive top_k')
    return proposals_from_scores(score_pixels(model, rgb), top_k)


def proposals_from_scores(scores, top_k=10):
    """Use the existing same-camera suppression on already computed heatmaps."""
    heatmap = np.array(scores, copy=True)

    result = []
    for _ in range(top_k):
        view, y, x = map(int, np.unravel_index(heatmap.argmax(), heatmap.shape))
        score = float(heatmap[view, y, x])
        if score == -np.inf:
            break
        result.append({'view': view, 'x': x, 'y': y, 'score': score})
        heatmap[view, max(0, y-NMS_RADIUS):y+NMS_RADIUS+1,
                max(0, x-NMS_RADIUS):x+NMS_RADIUS+1] = -np.inf
    return result
