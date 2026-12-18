"""Admit only a completed B+C Stage 1 donor, independently of older donor contracts.

This is the handoff boundary for a future PPO run, not a training-resume loader.
The caller pins the training source map and checkpoint digest explicitly. The
completed validation receipt is required even though it follows checkpointing.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import torch

from .cvt import NUSCENES_VEHICLE_SHA256


PROTOCOL = 'vehicle_lane_stage1_bc30k_v1'
# The 90/10 pilot is limited to the verified final payload of SCC job 9262642.
VEHICLE90_SHA256 = '98252419ff85ebf42d4ed774f76479f034f6bed638fc9e3e27c7927ac0ec23e1'


def file_sha256(path):
    """Hash a retained asset without loading its entire payload into memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect_bc_donor(checkpoint, *, expected_sha256, expected_training_sources,
                     expected_protocol=PROTOCOL):
    """Verify the completed protocol, tensor payload and final validation evidence."""
    from .stage1_training import (LOSS_WEIGHTS, VEHICLE70_PROTOCOL, VEHICLE90_PROTOCOL,
                                  validate_config, read_checkpoint, verify_checkpoint)
    from cross_view_transformer.data.stage1_bc import TRAIN_MANIFESTS, CONFIG_HASHES, VAL1189_MANIFEST

    if expected_protocol not in (PROTOCOL, VEHICLE70_PROTOCOL, VEHICLE90_PROTOCOL):
        raise ValueError('B+C donor requires an explicitly supported completed protocol')
    if expected_protocol == VEHICLE90_PROTOCOL and expected_sha256 != VEHICLE90_SHA256:
        raise ValueError('90/10 pilot requires the verified SCC job 9262642 final checkpoint SHA-256')
    path = Path(checkpoint).resolve()
    if path.is_dir():
        path = path / 'training.pt'
    if path.name != 'training.pt' or file_sha256(path) != expected_sha256:
        raise ValueError('B+C donor checkpoint differs from its explicit SHA-256')
    if not expected_training_sources:
        raise ValueError('B+C donor requires an explicit reviewed training-source map')
    if (path.parent / 'INCOMPLETE').exists():
        raise ValueError('Incomplete checkpoint cannot be a donor')
    saved = read_checkpoint(path.parent)
    contract = saved.get('stage1_bc', {})
    identity = contract.get('identity', {})
    cfg = identity.get('configuration', {})
    validate_config(cfg)
    if contract.get('protocol') != expected_protocol:
        raise ValueError('B+C donor protocol differs from the explicitly selected lineage')
    if (contract.get('schema') != 1 or identity.get('source_sha256') != expected_training_sources
            or identity.get('initializer_sha256') != NUSCENES_VEHICLE_SHA256):
        raise ValueError('B+C donor training/source/initializer identity is inconsistent')
    train = identity.get('datasets', {}).get('train', {})
    validation_identity = identity.get('datasets', {}).get('validation', {})
    if (train.get('records') != 30000 or train.get('manifests') != list(TRAIN_MANIFESTS)
            or train.get('configurations') != list(CONFIG_HASHES) or train.get('offsets') != [0, 25000]
            or train.get('vehicle_target') != 'npc_only'
            or validation_identity.get('records') not in (1189, 1500)
            or validation_identity.get('split') != 'val'
            or validation_identity.get('config_sha256') != CONFIG_HASHES[0]
            or (validation_identity.get('records') == 1189
                and validation_identity.get('manifest_sha256') != VAL1189_MANIFEST)):
        raise ValueError('B+C donor dataset identities do not describe the approved cohort')
    native = saved.get('hyper_parameters', {})
    if (native.get('experiment', {}).get('protocol') != expected_protocol
            or native.get('optimizer') != cfg['optimizer'] or native.get('scheduler') != cfg['scheduler']
            or native.get('model', {}).get('_target_') != 'av_rig_design.perception.cvt.build_vehicle_lane_cvt'):
        raise ValueError('B+C native model/optimizer configuration contradicts the protocol')
    weights = LOSS_WEIGHTS[expected_protocol]
    expected_loss = dict(vehicle_weight=weights['vehicle'], lane_weight=weights['lane'],
        vehicle={'_target_': 'cross_view_transformer.losses.BinarySegmentationLoss',
                 'alpha': -1., 'gamma': 2., 'label_indices': None},
        lane={'_target_': 'av_rig_design.perception.losses.MaskedLaneLoss'})
    if native.get('loss') != expected_loss:
        raise ValueError('B+C native loss differs from the locked two-task objective')
    model_cfg = native['model']
    encoder = model_cfg.get('encoder', {})
    bev = encoder.get('bev_embedding', {})
    if (model_cfg.get('dim_last') != 64 or model_cfg.get('outputs') != {'bev': [0, 1], 'center': [1, 2]}
            or encoder.get('backbone', {}).get('model_name') != 'efficientnet-b4'
            or any((encoder.get(key, {}).get('image_height'), encoder.get(key, {}).get('image_width'))
                   != (224, 400) for key in ('backbone', 'cross_view'))
            or tuple(bev.get(key) for key in ('bev_height', 'bev_width', 'h_meters', 'w_meters', 'offset'))
               != (200, 200, 100, 100, 0)):
        raise ValueError('B+C donor architecture differs from the approved RGB/BEV geometry')
    cursor = contract.get('cursor', {})
    if (cursor != dict(epoch=40, next_batch=0, optimizer_updates=75000,
                       sample_presentations=1200000)
            or saved.get('global_step') != 75000 or saved.get('epoch') != 40):
        raise ValueError('B+C production donor requires all 40 epochs and 75000 updates')
    schedule = saved.get('lr_schedulers', [])
    if (len(schedule) != 1 or schedule[0].get('total_steps') != 75000
            or schedule[0].get('last_epoch') != 75000):
        raise ValueError('B+C donor scheduler does not match completed updates')
    states = saved.get('optimizer_states', [])
    if len(states) != 1 or not states[0].get('state'):
        raise ValueError('B+C donor must retain its full optimizer state')
    if any(int(item.get('step', -1)) != 75000 for item in states[0]['state'].values()):
        raise ValueError('B+C donor optimizer counters do not match completed updates')
    state = saved.get('state_dict', {})
    if (not state or any(not n.startswith('backbone.') or 'signal_head' in n for n in state)
            or not {'backbone.lane_head.weight', 'backbone.lane_head.bias'} <= set(state)
            or not any(n.startswith('backbone.cvt.encoder.') for n in state)
            or not any(n.startswith('backbone.cvt.to_logits.') for n in state)
            or any(not torch.is_tensor(t) or not torch.isfinite(t).all() for t in state.values())):
        raise ValueError('B+C donor must contain finite CVT and lane weights without a signal head')
    # A valid recovery checkpoint alone does not certify a completed experiment.
    root = path.parent.parent
    if (root / 'INCOMPLETE').exists():
        raise ValueError('Incomplete B+C runs are recovery evidence, not production donors')
    complete = json.loads((root / 'completion.json').read_text())
    validation = root / 'validation-step-00075000.json'
    if (complete.get('status') != 'completed' or complete.get('global_step') != 75000
            or complete.get('checkpoint_sha256') != expected_sha256
            or complete.get('validation_sha256') != file_sha256(validation)):
        raise ValueError('B+C completion receipt does not bind checkpoint and final validation')
    metrics = json.loads(validation.read_text())
    if (metrics.get('step') != 75000 or metrics.get('threshold') != 0.4
            or metrics.get('state_unchanged') is not True
            or metrics.get('scenes') != validation_identity['records']
            or set(metrics.get('per_camera_count', {})) != set('123456')):
        raise ValueError('B+C final validation does not cover the declared fixed subsets')
    for row in metrics['per_camera_count'].values():
        for task in ('vehicle', 'lane'):
            counts = row.get(task, {})
            for key in ('tp', 'fp', 'fn', 'predicted', 'target', 'known'):
                if type(counts.get(key)) is not int or counts[key] < 0:
                    raise ValueError('B+C validation must contain nonnegative integer foreground counts')
            if (counts['predicted'] != counts['tp'] + counts['fp']
                    or counts['target'] != counts['tp'] + counts['fn']
                    or counts['tp'] + counts['fp'] + counts['fn'] > counts['known']):
                raise ValueError('B+C validation foreground counts are inconsistent')
            for key in ('iou', 'precision', 'recall'):
                if not isinstance(counts.get(key), (int, float)) or not 0 <= counts[key] <= 1:
                    raise ValueError('B+C validation metrics must be finite proportions')
    verify_checkpoint(path.parent, identity)
    return dict(protocol=expected_protocol, checkpoint_sha256=expected_sha256,
                training_source_sha256=deepcopy(expected_training_sources),
                initialization_checkpoint_sha256=NUSCENES_VEHICLE_SHA256,
                dataset_identity=deepcopy(identity.get('datasets')),
                validation=metrics, global_step=75000,
                epochs=40, sample_presentations=1200000,
                policy_encoder_prefix='backbone.cvt.encoder.',
                stage1_vehicle_target='npc_only', signal_head=False)


def load_bc_donor(checkpoint, *, expected_sha256, expected_training_sources,
                  expected_protocol=PROTOCOL, device='cpu'):
    """Strictly load the same trained CVT/lane state for PM and encoder initialization."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    provenance = inspect_bc_donor(checkpoint, expected_sha256=expected_sha256,
                                  expected_training_sources=expected_training_sources,
                                  expected_protocol=expected_protocol)
    path = Path(checkpoint)
    path = path / 'training.pt' if path.is_dir() else path
    saved = torch.load(path, map_location='cpu')
    cfg = deepcopy(saved['hyper_parameters']['model'])
    cfg['encoder']['backbone']['pretrained'] = False
    model = instantiate(OmegaConf.create(cfg))
    state = {n[len('backbone.'):]: value for n, value in saved['state_dict'].items()}
    expected = model.state_dict()
    if (set(state) != set(expected)
            or any(state[n].shape != expected[n].shape or state[n].dtype != expected[n].dtype
                   for n in expected)):
        raise ValueError('B+C donor tensors differ from the declared CVT/lane architecture')
    model.load_state_dict(state, strict=True)
    model.stage1_provenance = provenance
    return model.to(device).eval()
