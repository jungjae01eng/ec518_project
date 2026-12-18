"""Load the pinned CVT component and preserve the native Stage 1/2 handoff."""

import hashlib
import io
import os
from copy import deepcopy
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
# Explicit historical exception. Never infer a donor protocol from a filename or tensor shape.
V2_EXPLORATORY = 'v2_scc9120376_vehicle_lane_exploratory_v1'
V2_CHECKPOINT_SHA256 = 'f7537b0071e7b0e45980bcfae1a3534a0efb2a9a20e386ec4b2ab826031a0ebd'
V2_MANIFESTS = {
    'train': 'c73d759df746ba676ea77fe10f75a5b24abeeaee063aee54eb0101100a2b5ac8',
    'val': 'a3089c10fdc73413c2fc81869a058c579be8ad7c5b6f3972d73b434aa74340fc',
}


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


def _validate_v2_donor(saved, cfg):
    """Check SCC 9120376's native training identity, separate from the production 25k contract."""
    experiment, data = cfg['experiment'], cfg['data']
    contract = experiment['native_resume_contract']
    if (saved.get('epoch') != 39 or saved['global_step'] != 25000
            or cfg['trainer'].get('max_steps') != 25000 or cfg['trainer'].get('max_epochs') != 40
            or cfg['scheduler'].get('total_steps') != 25000 or cfg['loader'].get('batch_size') != 16
            or experiment.get('project') != 'diser_six_vehicle_lane_v2_10k'
            or contract.get('version') != 1 or contract.get('sources') != dict(
                kind='carla_manifest_sha256', manifests=V2_MANIFESTS,
                initialization_checkpoint_sha256=NUSCENES_VEHICLE_SHA256)
            or data.get('expected_task') != 'ec518_diser_six_v1'
            or data.get('expected_train_samples') != 10000 or data.get('expected_val_samples') != 100
            or data.get('load_lane_targets') is not True or data.get('load_multitask_targets') is not False
            or not data.get('require_complete') or data.get('test_dir') is not None
            or cfg['model'].get('_target_') != 'av_rig_design.perception.cvt.build_vehicle_lane_cvt'):
        raise ValueError('Incompatible historical V2 donor for SCC job 9120376')


def _read_vehicle_lane_stage1(checkpoint_path, *, expected_sha256, expected_training_sources, donor_protocol=None):
    """Admit the production lineage or the explicitly requested, byte-pinned exploratory donor.

    Source hashes belong to the Stage 1 training snapshot, not this PPO checkout.
    A full native receipt is required even though PPO starts new optimizer state.
    """
    from cross_view_transformer.common import _MULTITASK_MANIFESTS
    from cross_view_transformer.model.native_checkpoint import validate_native_checkpoint

    def digest_valid(value):
        return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)

    if donor_protocol == V2_EXPLORATORY:
        if expected_sha256 != V2_CHECKPOINT_SHA256 or expected_training_sources is not None:
            raise ValueError('Exploratory V2 requires the pinned SCC 9120376 SHA-256 and its own lineage')
    elif donor_protocol is not None:
        raise ValueError('Unknown vehicle/lane donor protocol')
    elif (not digest_valid(expected_sha256) or not isinstance(expected_training_sources, dict)
            or not expected_training_sources
            or any(not isinstance(k, str) or not digest_valid(v) for k, v in expected_training_sources.items())):
        raise ValueError('Two-task admission requires explicit checkpoint and Stage 1 source hashes')
    path = Path(checkpoint_path).expanduser()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError('Two-task Stage 1 checkpoint differs from the declared SHA-256')
    saved = torch.load(io.BytesIO(raw), map_location='cpu')
    if not isinstance(saved, dict) or type(saved.get('global_step')) is not int or saved['global_step'] <= 0:
        raise ValueError('Two-task PPO requires a trained 25k Stage 1 checkpoint')
    cfg = OmegaConf.to_container(OmegaConf.create(saved.get('hyper_parameters', {})), resolve=True)
    experiment = cfg.get('experiment', {})
    contract = experiment.get('native_resume_contract', {})
    source = contract.get('sources', {})
    configuration = contract.get('configuration', {})
    data, model_cfg, loss = cfg.get('data', {}), cfg.get('model', {}), cfg.get('loss', {})
    if donor_protocol == V2_EXPLORATORY:
        _validate_v2_donor(saved, cfg)
    elif (cfg.get('trainer', {}).get('max_steps') != 100000 or cfg.get('trainer', {}).get('max_epochs') != 4
            or cfg.get('scheduler', {}).get('total_steps') != 100000 or saved['global_step'] != 100000):
        raise ValueError('Production PPO requires the completed 100000-update 25k Stage 1, not a bounded preflight')
    elif (experiment.get('protocol') != 'vehicle_lane_stage1_25k_v1'
            or contract.get('version') != 1 or configuration.get('protocol') != experiment['protocol']
            or source.get('manifests') != {k: _MULTITASK_MANIFESTS[k] for k in ('train', 'val')}
            or source.get('initialization_checkpoint_sha256') != NUSCENES_VEHICLE_SHA256
            or source.get('training_source_sha256') != expected_training_sources
            or data.get('expected_task') != 'ec518_multitask' or data.get('load_lane_targets') is not True
            or data.get('load_multitask_targets') is not False or data.get('expected_train_samples') != 25000
            or data.get('expected_val_samples') != 1500 or data.get('test_dir') is not None
            or not data.get('require_complete')
            or model_cfg.get('_target_') != 'av_rig_design.perception.cvt.build_vehicle_lane_cvt'
            or set(loss) != {'bce', 'bce_weight', 'focal', 'focal_weight', 'lane', 'lane_weight'}
            or loss.get('focal_weight') != 1. or loss.get('lane_weight') != 1. or loss.get('bce_weight') != 0.
            or loss.get('focal') != dict(_target_='cross_view_transformer.losses.BinarySegmentationLoss',
                                        label_indices=None, gamma=2., alpha=-1.)
            or loss.get('lane') != {'_target_': 'av_rig_design.perception.losses.MaskedLaneLoss'}):
        raise ValueError('Checkpoint is not the declared 25k vehicle/lane Stage 1 lineage')
    # Configuration copies must agree; identities cannot merely accompany unrelated tensors/configs.
    for key in ('model', 'loss', 'optimizer', 'scheduler', 'data', 'loader'):
        if configuration.get(key) != cfg.get(key):
            raise ValueError('Stage 1 checkpoint configuration contradicts its native contract: ' + key)
    encoder = model_cfg.get('encoder', {})
    dimensions = [(encoder.get(name, {}).get('image_height'), encoder.get(name, {}).get('image_width'))
                  for name in ('backbone', 'cross_view')]
    bev = encoder.get('bev_embedding', {})
    if (dimensions != [(224, 400), (224, 400)] or model_cfg.get('dim_last') != 64
            or model_cfg.get('outputs') != {'bev': [0, 1], 'center': [1, 2]}
            or tuple(bev.get(k) for k in ('bev_height', 'bev_width', 'h_meters', 'w_meters', 'offset'))
               != (200, 200, 100., 100., 0.)):
        raise ValueError('Two-task checkpoint uses an incompatible RGB/BEV architecture')
    state = saved.get('state_dict', {})
    if (not state or any(not isinstance(name, str) or not name.startswith('backbone.') for name in state)
            or not any(name.startswith('backbone.cvt.encoder.') for name in state)
            or not {'backbone.lane_head.weight', 'backbone.lane_head.bias'} <= set(state)
            or any('signal_head' in name for name in state)):
        raise ValueError('Two-task Stage 1 needs complete CVT/lane state and no signal head')
    validate_native_checkpoint(saved)
    provenance = dict(checkpoint_path=str(path.resolve()), checkpoint_sha256=digest,
        global_step=saved['global_step'], epoch=int(saved.get('epoch', -1)),
        manifests=deepcopy(source['manifests']), policy_encoder_prefix='backbone.cvt.encoder.', signal_head=False)
    if donor_protocol == V2_EXPLORATORY:
        # V2 has an archived source tarball but no embedded per-file training source fingerprint.
        provenance.update(protocol=V2_EXPLORATORY, initialization='historical_v2_vehicle_lane_stage1',
            exploratory=True, scc_job=9120376, stage1_vehicle_target='npc_only',
            stage1_dataset='multitask_10k_v1', initialization_checkpoint_sha256=NUSCENES_VEHICLE_SHA256,
            prepared_source_tarball_sha256='faf52d89fabf9935b3a267461708c8803a13bf1bce792a165b6f7a59be68dea3')
    else:
        provenance.update(protocol=experiment['protocol'], initialization='trained_25k_vehicle_lane_stage1',
            training_source_sha256=deepcopy(expected_training_sources),
            stage1_vehicle_target='npc_and_static_vehicle_components_excluding_ego')
    return saved, cfg, provenance


def inspect_vehicle_lane_stage1(checkpoint_path, *, expected_sha256, expected_training_sources, donor_protocol=None):
    """Read-only native checkpoint admission; no GPU, model fitting, or simulator RPC."""
    return _read_vehicle_lane_stage1(checkpoint_path, expected_sha256=expected_sha256,
                                   expected_training_sources=expected_training_sources, donor_protocol=donor_protocol)[2]


def load_vehicle_lane_from_stage1(checkpoint_path, device='cpu', *, expected_sha256, expected_training_sources,
                                  donor_protocol=None):
    """Strictly restore both trained BEV heads; never initialize a missing lane head."""
    from hydra.utils import instantiate

    saved, cfg, provenance = _read_vehicle_lane_stage1(checkpoint_path, expected_sha256=expected_sha256,
                                                     expected_training_sources=expected_training_sources,
                                                     donor_protocol=donor_protocol)
    model_config = deepcopy(cfg['model'])
    # The complete saved weights replace construction weights, so loading never downloads ImageNet weights.
    model_config['encoder']['backbone']['pretrained'] = False
    model = instantiate(OmegaConf.create(model_config))
    state = {name[len('backbone.'):]: value for name, value in saved['state_dict'].items()}
    current = model.state_dict()
    if (set(state) != set(current) or any(state[k].shape != current[k].shape or state[k].dtype != current[k].dtype
                                         for k in current)):
        raise ValueError('Two-task Stage 1 model tensors differ from the requested architecture')
    model.load_state_dict(state, strict=True)
    if model.signal_head is not None:
        raise ValueError('Two-task Stage 1 cannot instantiate a signal head')
    model.stage1_provenance = provenance
    return model.to(device).eval()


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
