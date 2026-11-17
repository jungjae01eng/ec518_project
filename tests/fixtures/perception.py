"""Small shared RGB/PM fixtures; importing this module creates no model."""

import torch
from torch import nn


def camera_inputs(batch_size=1, cameras=1):
    """Use the real image/calibration shapes without any simulator metadata."""
    intrinsics = torch.tensor([[200., 0., 200.], [0., 200., 112.], [0., 0., 1.]])
    return dict(
        image=torch.full((batch_size, cameras, 3, 224, 400), .25),
        intrinsics=intrinsics[None, None].repeat(batch_size, cameras, 1, 1),
        extrinsics=torch.eye(4)[None, None].repeat(batch_size, cameras, 1, 1),
    )

def small_targets():
    """Two samples have different masks/classes; the loss does not need large grids."""
    return dict(
        vehicle_bev=torch.tensor([[[[0., 1.], [0., 0.]]], [[[1., 0.], [0., 1.]]]]),
        lane_bev=torch.tensor([[[[1., 0.], [0., 0.]]], [[[0., 0.], [0., 0.]]]]),
        lane_valid=torch.tensor([[[[True, False], [True, False]]], [[[False, False], [False, False]]]]),
        signal_state=torch.tensor([2, -1]),
        signal_eligible=torch.tensor([True, False]),
    )

class TinyEncoder(nn.Module):
    """A cheap shared RGB feature map with the real encoder's optional interface."""
    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 32, 1, stride=4)
        self.backbone.output_shapes = [(1, 32, 56, 100)]

    def forward(self, batch, return_image_features=False):
        features = self.backbone(batch['image'].flatten(0, 1))
        batch_size, cameras = batch['image'].shape[:2]
        bev_features = features[:, :8].reshape(batch_size, cameras, 8, *features.shape[-2:]).mean(1)
        if return_image_features:
            return bev_features, [features]
        return bev_features

class TinyCVT(nn.Module):
    """Preserve the vehicle/center output contract while testing only PM wiring."""
    def __init__(self):
        super().__init__()
        self.encoder = TinyEncoder()
        self.decoder = nn.Upsample(size=(200, 200), mode='nearest')
        self.decoder.out_channels = 8
        self.to_logits = nn.Conv2d(8, 2, 1)
        self.outputs = dict(bev=[0, 1], center=[1, 2])

    def forward(self, batch):
        logits = self.to_logits(self.decoder(self.encoder(batch)))
        return {key: logits[:, start:stop] for key, (start, stop) in self.outputs.items()}

class TinyPM(nn.Module):
    """Three trainable logits make optimizer/mode checks fast and deterministic."""
    def __init__(self):
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([-.2, .1, .3]))
        self.fail_forward = False

    def forward(self, inputs):
        if self.fail_forward:
            raise RuntimeError('controlled PM forward failure')
        count = inputs['image'].shape[0]
        return dict(
            bev=self.logits[0].expand(count, 1, 2, 2),
            lane=self.logits[1].expand(count, 1, 2, 2),
            signal=self.logits[None].expand(count, -1),
        )
