"""Shared RGB features and vehicle, lane, and governing-signal prediction heads."""

from torch import nn


class VehicleOnlyPerception(nn.Module):
    """Adapt a native vehicle CVT to the shared runner without auxiliary heads.

    This is the explicit single-task reproduction baseline, not a replacement
    for the multi-task PM used in the research comparisons.
    """

    def __init__(self, cvt):
        super().__init__()
        self.cvt = cvt

    def forward(self, batch):
        # Keep the same RGB-only, calibrated inference boundary as the multi-task PM.
        if set(batch) != {'image', 'intrinsics', 'extrinsics'}:
            raise ValueError('PM inputs must contain RGB and calibration only')
        image = batch['image']
        if image.ndim != 5 or image.shape[2:] != (3, 224, 400) or not 1 <= image.shape[1] <= 6:
            raise ValueError('PM requires 1–6 actual 224x400 camera views per sample')
        batch_size, cameras = image.shape[:2]
        if (batch['intrinsics'].shape != (batch_size, cameras, 3, 3)
                or batch['extrinsics'].shape != (batch_size, cameras, 4, 4)):
            raise ValueError('RGB and calibration must have the same ordered camera views')
        return {'bev': self.cvt(batch)['bev']}


class MultiTaskPerception(nn.Module):
    """Keep pretrained vehicle logits; add lane and signal heads to shared features."""

    def __init__(self, cvt, *, with_signal=True):
        super().__init__()
        self.cvt = cvt
        self.lane_head = nn.Conv2d(cvt.decoder.out_channels, 1, 1)
        # Stage 1 trains both BEV heads without signal parameters or supervision.
        self.signal_head = None
        if with_signal:
            self.add_signal_head()

    def add_signal_head(self):
        """Attach a fresh signal branch without replacing learned BEV parameters."""
        if self.signal_head is not None:
            raise ValueError('A signal head is already registered')
        _, channels, height, width = self.cvt.encoder.backbone.output_shapes[0]
        # Preserve the shallow spatial grid: the pilot signal is only ~7x26 pixels.
        # Flattening keeps location information but ties this head to the image size.
        self.signal_head = nn.Sequential(
            nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * height * width, 3))

    def forward(self, batch):
        if set(batch) != {'image', 'intrinsics', 'extrinsics'}:
            raise ValueError('PM inputs must contain RGB and calibration only')
        image = batch['image']
        if image.ndim != 5 or image.shape[2:] != (3, 224, 400) or not 1 <= image.shape[1] <= 6:
            raise ValueError('PM requires 1–6 actual 224x400 camera views per sample')
        batch_size, cameras = image.shape[:2]
        if (batch['intrinsics'].shape != (batch_size, cameras, 3, 3)
                or batch['extrinsics'].shape != (batch_size, cameras, 4, 4)):
            raise ValueError('RGB and calibration must have the same ordered camera views')
        # One RGB extraction feeds both calibrated BEV prediction and signal state.
        bev_features, image_features = self.cvt.encoder(batch, return_image_features=True)
        decoded = self.cvt.decoder(bev_features)
        logits = self.cvt.to_logits(decoded)
        predictions = {key: logits[:, start:stop] for key, (start, stop) in self.cvt.outputs.items()}
        predictions['lane'] = self.lane_head(decoded)
        # Apply the existing spatial head to each view; the one-view result stays identical.
        if self.signal_head is not None:
            signal_logits = self.signal_head(image_features[0]).reshape(batch_size, cameras, 3)
            predictions['signal'] = signal_logits.mean(1)
        return predictions


# Existing snapshots and pickles name this class through the original module.
MultiTaskPerception.__module__ = 'multitask_perception'
