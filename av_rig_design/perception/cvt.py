"""Load the pinned CVT component and preserve the native Stage 1/2 handoff."""

import hashlib
import io
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
os.environ.setdefault('TORCH_HOME', str(PROJECT / '.cache/torch'))

import torch
import torch.utils.checkpoint  # Native EfficientNet references this submodule during construction.
from omegaconf import OmegaConf

from cross_view_transformer.common import load_backbone
from cross_view_transformer.model.cvt import CrossViewTransformer
from .model import MultiTaskPerception, VehicleOnlyPerception


NUSCENES_VEHICLE_SHA256 = '0da175d1503679aad7621761e6ebc9207569fe4822d8116fc45bb690f0d06d16'


def initialize_nuscenes_vehicle(network, checkpoint_path):
    """Start the six-view vehicle CVT with the fixed donor weights and native image planes."""
    raw = Path(checkpoint_path).expanduser().read_bytes()
    if hashlib.sha256(raw).hexdigest() != NUSCENES_VEHICLE_SHA256:
        raise ValueError('Stage 1 initialization requires the reviewed nuScenes vehicle checkpoint')
    saved = torch.load(io.BytesIO(raw), map_location='cpu')['state_dict']
    if {'backbone.' + k for k in network.state_dict()} != set(saved):
        raise ValueError('Vehicle donor and requested CVT architecture have different state keys')
    network.load_state_dict({k[len('backbone.'):]: v for k, v in saved.items()}, strict=True)


def build_vehicle_lane_cvt(encoder, decoder, dim_last, outputs):
    """Build the native CVT and lane projection, without a traffic-signal head."""
    cvt = CrossViewTransformer(encoder, decoder, dim_last, outputs)
    return MultiTaskPerception(cvt, with_signal=False)


def _load_stage1_vehicle(checkpoint_path, expected_manifests=None):
    """Validate the retained native architecture before its strict weight load."""
    if not checkpoint_path:
        raise ValueError('An explicit, verified Stage 1 checkpoint is required')
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = torch.load(path, map_location='cpu')
    cfg = OmegaConf.create(saved['hyper_parameters'])
    if expected_manifests is not None:
        from av_rig_design.data_collection.six_view_format import TASK

        sources = cfg.get('experiment', {}).get('native_resume_contract', {}).get('sources', {})
        data = cfg.get('data', {})
        if (data.get('expected_task') != TASK or data.get('load_multitask_targets') is not False
                or sources.get('initialization_checkpoint_sha256') != NUSCENES_VEHICLE_SHA256
                or sources.get('manifests') != expected_manifests or saved.get('global_step', 0) <= 0):
            raise ValueError('The six-view Stage 2 donor must be a trained six-view Stage 1 checkpoint '
                             'from the original nuScenes weights and these TRAIN/VAL manifests')
    try:
        encoder = cfg.model.encoder
        dimensions = [(encoder[name].image_height, encoder[name].image_width)
                      for name in ('backbone', 'cross_view')]
        bev = encoder.bev_embedding
        grid = (bev.bev_height, bev.bev_width, bev.h_meters, bev.w_meters, bev.offset)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError('Stage 1 checkpoint must describe the original CVT architecture') from error
    if dimensions != [(224, 400), (224, 400)] or grid != (200, 200, 100, 100, 0):
        raise ValueError('Stage 1 checkpoint must use 224x400 images and the original 200x200 BEV grid')
    # Native loading remains strict; saved optimization state is deliberately not restored here.
    return load_backbone(str(path))


def build_multitask_from_stage1(checkpoint_path, expected_manifests=None):
    """Load compatible vehicle weights and initialize the native auxiliary heads."""
    return MultiTaskPerception(_load_stage1_vehicle(checkpoint_path, expected_manifests))


def load_vehicle_from_stage1(checkpoint_path, device='cpu', *, expected_sha256=None):
    """Load a trained native vehicle donor without creating lane or signal heads."""
    path = Path(checkpoint_path).expanduser()
    digest = _sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Vehicle donor differs from the declared SHA-256')
    saved = torch.load(path, map_location='cpu')
    if not isinstance(saved, dict) or saved.get('global_step', 0) <= 0:
        raise ValueError('The vehicle baseline requires a trained Stage 1 donor')
    model = VehicleOnlyPerception(_load_stage1_vehicle(path)).to(device).eval()
    model.vehicle_provenance = dict(checkpoint_path=str(path.resolve()), checkpoint_sha256=digest,
        epoch=int(saved.get('epoch', -1)), global_step=int(saved['global_step']),
        initialization='native_stage1_vehicle_weights', auxiliary_heads=False)
    return model


def load_multitask_from_stage2(checkpoint_path, device='cpu', *, stage1_checkpoint_path=None):
    """Load native Stage 2 PM weights for inference or a fresh adaptation run.

    A relocated Stage 1 asset must match the donor SHA-256 saved by Stage 2.
    The retained Stage 1 asset reconstructs the existing architecture. Native
    optimizer/scheduler state is deliberately not restored; continuing native
    training or a coupled PPO run uses its respective full-state resume path.
    ``model.stage2_provenance`` records the two retained file identities.
    """
    path = Path(checkpoint_path).expanduser()
    saved = torch.load(path, map_location='cpu')
    if not isinstance(saved, dict):
        raise ValueError('Expected a native Stage 2 multi-task checkpoint')
    cfg = OmegaConf.create(saved.get('hyper_parameters', {}))
    model_cfg = cfg.get('model', {})
    # Old checkpoints retain the original Hydra path; both names construct the same PM.
    factory_targets = ('av_rig_design.perception.cvt.build_multitask_from_stage1',
                       'multitask_perception.build_multitask_from_stage1')
    if (set(model_cfg) != {'_target_', 'checkpoint_path'}
            or model_cfg.get('_target_') not in factory_targets):
        raise ValueError('Expected a native Stage 2 multi-task checkpoint')
    state = saved.get('state_dict')
    if (not isinstance(state, dict) or not state
            or any(not isinstance(name, str) or not name.startswith('backbone.') for name in state)):
        raise ValueError('Stage 2 checkpoint must contain native backbone-prefixed PM weights')
    if any(not torch.is_tensor(value) or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Stage 2 checkpoint must contain finite PM tensor weights')

    # A native source contract pins the retained initializer, not just its path.
    stage1_path = Path(model_cfg.checkpoint_path).expanduser()
    contract = cfg.get('experiment', {}).get('native_resume_contract')
    expected_digest = None
    if contract is not None:
        if not OmegaConf.is_dict(contract) or not OmegaConf.is_dict(contract.get('sources')):
            raise ValueError('Native Stage 2 source contract must pin the retained Stage 1 checkpoint')
        expected_digest = contract.sources.get('initialization_checkpoint_sha256')
        if expected_digest is None:
            raise ValueError('Native Stage 2 source contract must pin the retained Stage 1 checkpoint')
    if stage1_checkpoint_path is not None:
        if expected_digest is None:
            raise ValueError('An explicit Stage 1 checkpoint path requires the saved donor SHA-256')
        stage1_path = Path(stage1_checkpoint_path).expanduser()
    stage1_digest = _sha256(stage1_path)
    if expected_digest is not None and stage1_digest != expected_digest:
        raise ValueError('Retained Stage 1 checkpoint differs from the native source contract')

    # Native Lightning adds one outer prefix; keep all PM task heads and CVT keys.
    model = build_multitask_from_stage1(stage1_path)
    model.load_state_dict({name[len('backbone.'):]: value for name, value in state.items()}, strict=True)
    model.stage2_provenance = dict(checkpoint_path=str(path.resolve()), checkpoint_sha256=_sha256(path),
        stage1_checkpoint_path=str(stage1_path.resolve()), stage1_checkpoint_sha256=stage1_digest,
        native_source_contract=bool(contract))
    return model.to(device).eval()


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()
