"""The three supervised task losses, independent of camera-design reward weights."""

from torch import nn
import torch.nn.functional as F

from cross_view_transformer.losses import SigmoidFocalLoss


def _lane_losses(focal, predictions, targets):
    # Average known lane cells within each sample; unknown cells contribute zero.
    lane_valid = targets['lane_valid'].bool()
    valid_lane_counts = lane_valid.flatten(1).sum(1)
    lane_pixel_losses = focal(predictions['lane'], targets['lane_bev'].float())
    lane_losses = (lane_pixel_losses * lane_valid).flatten(1).sum(1) / valid_lane_counts.clamp_min(1)
    return lane_losses, valid_lane_counts


class MaskedLaneLoss(SigmoidFocalLoss):
    """Average focal loss over known lane cells and then over supervised scenes."""

    def __init__(self):
        super().__init__(alpha=-1., gamma=2., reduction='none')

    def forward(self, predictions, batch):
        losses, counts = _lane_losses(super().forward, predictions, batch)
        return losses.sum() / (counts > 0).sum().clamp_min(1)


def multitask_loss(predictions, targets):
    """Return the sum of three task means and unreduced per-sample losses.

    Vehicle focal loss covers the full grid. Lane focal loss averages known cells
    within each sample, then samples with any known cells. Signal CE averages
    eligible samples. All three diagnostic coefficients are 1, unrelated to PPO.
    """
    focal = SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')

    # Vehicles have a full-grid target, so every cell contributes to each sample.
    vehicle_losses = focal(predictions['bev'], targets['vehicle_bev'].float()).flatten(1).mean(1)

    lane_losses, valid_lane_counts = _lane_losses(focal, predictions, targets)

    # Ignore ineligible signal labels, while keeping eligible off-screen cases.
    signal_eligible = targets['signal_eligible'].bool()
    signal_classes = targets['signal_state'].long().masked_fill(~signal_eligible, -1)
    signal_losses = F.cross_entropy(predictions['signal'], signal_classes, ignore_index=-1, reduction='none')

    # Task means count supervised samples; lane cell counts were handled above.
    # Clamping empty denominators to one leaves missing supervision at zero.
    total = (vehicle_losses.mean() + lane_losses.sum() / (valid_lane_counts > 0).sum().clamp_min(1)
             + signal_losses.sum() / signal_eligible.sum().clamp_min(1))
    return total, dict(vehicle=vehicle_losses, lane=lane_losses, signal=signal_losses)


class MultiTaskLoss(nn.Module):
    """Expose the existing three-task loss through native CVT training's loss interface."""

    def forward(self, predictions, batch):
        total, losses = multitask_loss(predictions, batch)
        # Use the same supervised-sample denominators as the original total, not batch means.
        lane_samples = batch['lane_valid'].flatten(1).any(1).sum().clamp_min(1)
        signal_samples = batch['signal_eligible'].bool().sum().clamp_min(1)
        details = dict(vehicle=losses['vehicle'].mean(), lane=losses['lane'].sum()/lane_samples,
                       signal=losses['signal'].sum()/signal_samples)
        return total, details


# Preserve the native Hydra/checkpoint class identity across the source move.
MultiTaskLoss.__module__ = 'multitask_perception'
