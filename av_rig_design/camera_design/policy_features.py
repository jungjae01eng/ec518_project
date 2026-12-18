"""Native DISeR policy features with one owned calibrated encoder per policy."""

from copy import deepcopy
import hashlib
import io
from pathlib import Path

from gym import spaces
import torch as th
import torch.nn as nn

from cross_view_transformers.cross_view_transformer.model.encoder import Encoder
from cross_view_transformer.model.backbones.efficientnet import EfficientNetExtractor
from stablebaselines3.common.torch_layers import BaseFeaturesExtractor
from av_rig_design.perception.vehicle import BEVModel, add_ego, grid_conf, dx, bx, nx

# Preserve the original eager template construction and its RNG consumption.
backbone = EfficientNetExtractor(
    ['reduction_2', 'reduction_4'],
    224, 400,
    'efficientnet-b4',
)

cross_view = {
    'heads': 4,
    'dim_head': 32,
    'qkv_bias': True,
    'skip': True,
    'no_image_features': False,
    'image_height': 224,
    'image_width': 400,
}

bev_embedding = {
    'sigma': 1.0,
    'bev_height': 200,
    'bev_width': 200,
    'h_meters': 100.0,
    'w_meters': 100.0,
    'offset': 0.0,
    'decoder_blocks': [128, 128, 64],
}


class BEVFeatureExtractor(BaseFeaturesExtractor):
    """
    :param observation_space: (gym.Space)
    :param features_dim: (int) Number of features extracted.
        This corresponds to the number of unit for the last layer.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128, ckpt_path=None,
                 supervision='vehicle', expected_sha256=None, expected_training_sources=None,
                 donor_protocol=None, expected_protocol=None):
        super().__init__(observation_space, features_dim)
        if supervision not in ('vehicle', 'vehicle_lane'):
            raise ValueError('Unsupported policy encoder supervision lineage')
        if supervision == 'vehicle_lane' and not ckpt_path:
            raise ValueError('Two-task policy features require the admitted Stage 1 donor')
        if donor_protocol is not None and supervision != 'vehicle_lane':
            raise ValueError('Exploratory donor selection requires the two-task policy')
        if expected_protocol is not None and expected_protocol != donor_protocol:
            raise ValueError('Policy initializer donor protocol differs from PM admission')
        self.dim = features_dim
        self.extractor = Encoder(
                # Each policy owns its parameters and BatchNorm buffers during reload.
                deepcopy(backbone),
                cross_view,
                bev_embedding
        )
        if ckpt_path:
            if supervision == 'vehicle_lane':
                from av_rig_design.perception.cvt import inspect_vehicle_lane_stage1
                if donor_protocol in ('vehicle_lane_stage1_bc30k_v1',
                                      'vehicle_lane_stage1_bc30k_70_30_v1',
                                      'vehicle_lane_stage1_bc30k_90_10_v1'):
                    from av_rig_design.perception.stage1_donor import inspect_bc_donor
                    provenance = inspect_bc_donor(ckpt_path, expected_sha256=expected_sha256,
                        expected_training_sources=expected_training_sources,
                        expected_protocol=donor_protocol)
                else:
                    provenance = inspect_vehicle_lane_stage1(ckpt_path, expected_sha256=expected_sha256,
                        expected_training_sources=expected_training_sources, donor_protocol=donor_protocol)
                prefix = 'backbone.cvt.encoder.'
            else:
                provenance = None
                prefix = None
            raw = Path(ckpt_path).read_bytes()
            if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise ValueError('Policy initializer SHA-256 differs from the admitted donor')
            ckpt = th.load(io.BytesIO(raw), map_location='cpu')['state_dict']
            if prefix is None:
                prefixes = [candidate for candidate in ('backbone.encoder.', 'encoder.')
                            if any(name.startswith(candidate) for name in ckpt)]
                if len(prefixes) != 1:
                    raise ValueError('Vehicle policy initializer needs one unambiguous encoder prefix')
                prefix = prefixes[0]
            state = {name[len(prefix):]: value for name, value in ckpt.items() if name.startswith(prefix)}
            current = self.extractor.state_dict()
            if (set(state) != set(current) or any(not th.is_tensor(state[k]) or state[k].shape != current[k].shape
                    or state[k].dtype != current[k].dtype or not th.isfinite(state[k]).all() for k in current)):
                raise ValueError('Policy initializer encoder tensors differ from the required architecture')
            self.extractor.load_state_dict(state, strict=True)
            if provenance is not None:
                self.encoder_provenance = dict(provenance, encoder_prefix=prefix, encoder_tensors=len(state))

        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(128, 128, 1, stride=2)
        self.conv2 = nn.Conv2d(128, 128, 1, stride=2)
        self.conv3 = nn.Conv2d(128, 128, 1, stride=2)

    def forward(self, observations):
        """Encode actual views per rig, including mixed-count PPO minibatches.

        Grouping avoids feeding padding through CVT or truncating another rig's
        views. Empty rigs have no rendered input and receive zero policy features.
        Grouped training uses the actual-view groups' BatchNorm statistics.
        """
        # Accept the original extra capture-batch axis or direct rig observations.
        image = observations['image']
        intrinsics = observations['intrinsics']
        extrinsics = observations['extrinsics']
        if image.ndim == 6 and image.shape[1] == 1:
            image, intrinsics, extrinsics = image[:, 0], intrinsics[:, 0], extrinsics[:, 0]
        if (image.ndim != 5 or intrinsics.shape != (*image.shape[:2], 3, 3)
                or extrinsics.shape != (*image.shape[:2], 4, 4)):
            raise ValueError('Policy observations need ordered RGB and matching calibration')
        counts = observations['cameras'].reshape(-1)
        if (counts.numel() != image.shape[0] or not th.isfinite(counts).all()
                or th.any(counts != counts.long()) or th.any(counts < 0)
                or th.any(counts > min(6, image.shape[1]))):
            raise ValueError('Each policy observation needs a valid actual camera count')

        # Reassemble groups in original minibatch order without modifying input arrays.
        features = image.new_zeros((image.shape[0], self.dim))
        for count in th.unique(counts.long()).tolist():
            if count == 0:
                continue
            indices = th.nonzero(counts == count, as_tuple=False).flatten()
            batch = dict(image=image[indices, :count], intrinsics=intrinsics[indices, :count],
                         extrinsics=extrinsics[indices, :count])
            bev = self.extractor(batch)
            encoded = self.relu(self.conv1(bev))
            encoded = self.relu(self.conv2(encoded))
            encoded = self.conv3(encoded).reshape(len(indices), -1)
            if encoded.shape[1] != self.dim:
                raise ValueError('Policy feature dimension differs from its declared size')
            features = features.index_copy(0, indices, encoded)
        return features


BEVFeatureExtractor.__module__ = 'models'
