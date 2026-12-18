"""Independent native-RGB light detectors and the shared dense fitting objective.

These diagnostic models do not load or modify the vehicle/lane perception model.
Inputs are floating RGB [N, 3, H, W] in [0, 1]; outputs are logits [N, 1, H, W].
Views are independent batch elements, with no batch normalization or dropout.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class OriginalDenseDetector(nn.Sequential):
    """Original 1,753 parameters and state keys, with native-grid border padding."""

    def __init__(self):
        # Preserve the patch detector's layer creation order, initialization and keys.
        super().__init__(
            nn.Conv2d(3, 12, 3), nn.ReLU(),
            nn.Conv2d(12, 12, 3, dilation=2), nn.ReLU(),
            nn.Conv2d(12, 1, 3),
        )

    def forward(self, rgb):
        _check_rgb(rgb)
        # Replication matches the historical clipped 9x9 patch extraction exactly.
        return super().forward(F.pad(rgb, (4, 4, 4, 4), mode='replicate'))


def _conv_block(inputs, outputs):
    """Two same-grid 3x3 convolutions with pointwise ReLU activations."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU(),
    )


class LightweightUNet(nn.Module):
    """Two pooling levels, widths 8/16/32, and native-resolution skip features."""

    def __init__(self):
        super().__init__()
        # Encoder keeps high-resolution features for small semantic light regions.
        self.encoder0 = _conv_block(3, 8)
        self.encoder1 = _conv_block(8, 16)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _conv_block(16, 32)
        # Nearest upsampling introduces no learned interpolation or extra parameters.
        self.decoder1 = _conv_block(32 + 16, 16)
        self.decoder0 = _conv_block(16 + 8, 8)
        self.head = nn.Conv2d(8, 1, 1)

    def forward(self, rgb):
        _check_rgb(rgb)
        if any(size % 4 for size in rgb.shape[-2:]):
            raise ValueError('U-Net image height and width must be divisible by four')
        # RGB alone determines predictions; calibration and labels are not inputs.
        fine = self.encoder0(rgb)
        coarse = self.encoder1(self.pool(fine))
        middle = self.bottleneck(self.pool(coarse))
        decoded = self.decoder1(torch.cat((
            F.interpolate(middle, scale_factor=2, mode='nearest'), coarse), dim=1))
        decoded = self.decoder0(torch.cat((
            F.interpolate(decoded, scale_factor=2, mode='nearest'), fine), dim=1))
        return self.head(decoded)


def _check_rgb(rgb):
    """Reject incompatible layout/dtype; the data loader validates values once."""
    if (rgb.ndim != 4 or rgb.shape[1] != 3 or not rgb.is_floating_point()
            or rgb.shape[0] < 1 or min(rgb.shape[-2:]) < 4):
        raise ValueError('Expected floating nonempty RGB [N, 3, H, W], H/W >= 4')


def make_model(variant):
    """Build fresh weights using caller RNG; caller controls seed and device."""
    if variant == 'original1753':
        return OriginalDenseDetector()
    if variant == 'unet':
        return LightweightUNet()
    raise ValueError(f'Unknown dense detector variant: {variant!r}')


def model_info(model):
    """JSON-safe architecture metadata, including theoretical interior support."""
    if isinstance(model, OriginalDenseDetector):
        variant, widths, receptive_field = 'original1753', [12, 12], 9
        note = '9x9 centered support; replicated image borders.'
    elif isinstance(model, LightweightUNet):
        variant, widths, receptive_field = 'unet', [8, 16, 32], 44
        # Encoder/pool/encoder/pool/bottleneck supports: 5,6,14,16,32.
        # Two decoder blocks after nearest upsampling extend support to 40 then44.
        # Exact interval propagation gives 44 input positions per axis, but its
        # center depends on output coordinate modulo4 (pooling/nearest parity).
        note = ('Maximum structural support 44x44 in the interior; support center '
                'depends on output coordinate modulo4. Max-pool selections and '
                'ReLUs may reduce actual gradient support; zero-padded borders.')
    else:
        raise ValueError('Expected a detector created by make_model')
    return dict(variant=variant, parameters=sum(p.numel() for p in model.parameters()),
                widths=widths, receptive_field_pixels=receptive_field,
                receptive_field_note=note, batch_normalization=False,
                input='float RGB [N,3,H,W] in [0,1]', output='logits [N,1,H,W]')


def masked_focal_loss(logits, target, known, *, gamma=2., alpha=.5):
    """Per-image class-normalized binary focal loss, then mean over images.

    All tensors have shape [N,1,H,W]; known is boolean. Known targets are binary;
    unknown targets may contain NaN. For each image the loss is alpha times the
    positive mean plus (1-alpha) times the negative mean. Empty classes contribute
    zero without redistributing their weight. Thus an all-negative image receives
    half its negative mean at alpha=.5, and all-unknown images contribute zero.
    The diagnostic fixes gamma=2, alpha=.5 identically for both architectures.
    """
    if (logits.ndim != 4 or logits.shape[1] != 1 or logits.shape[0] < 1
            or min(logits.shape[-2:]) < 1 or not logits.is_floating_point()
            or target.shape != logits.shape or known.shape != logits.shape):
        raise ValueError('Expected matching logits, target and known [N,1,H,W]')
    if known.dtype != torch.bool:
        raise ValueError('Known-pixel mask must be boolean')
    if target.device != logits.device or known.device != logits.device:
        raise ValueError('Logits, targets and known mask must share a device')
    if not math.isfinite(gamma) or gamma < 0 or not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('Focal gamma must be nonnegative and alpha must lie in [0,1]')
    if not torch.isfinite(logits).all():
        raise ValueError('Detector logits must be finite')
    if not ((target[known] == 0) | (target[known] == 1)).all():
        raise ValueError('Known targets must be finite binary values')

    # Remove unknown targets before BCE: multiplying NaN losses by zero is unsafe.
    targets = torch.where(known, target, torch.zeros_like(target)).to(logits.dtype)
    positives = known & (targets == 1)
    negatives = known & (targets == 0)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    probability_correct = torch.exp(-bce)
    focal = (1 - probability_correct).pow(gamma) * bce

    # Each image has equal weight regardless of its known-pixel count or batching.
    # Within each image/class, larger regions still contribute more pixels.
    def class_mean(mask):
        counts = mask.flatten(1).sum(1).clamp_min(1)
        return torch.where(mask, focal, torch.zeros_like(focal)).flatten(1).sum(1) / counts

    return (alpha * class_mean(positives) + (1 - alpha) * class_mean(negatives)).mean()
