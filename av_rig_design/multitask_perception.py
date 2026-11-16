"""Shared-feature PM for 1–6 calibrated cameras and the original one-update pilot."""

import argparse
from copy import deepcopy
import hashlib
import json
from math import isfinite
from numbers import Real
import os
from pathlib import Path
import platform
import resource
import sys
from time import monotonic

SOURCE = Path(__file__).resolve().parent
PROJECT = SOURCE.parent
sys.path.insert(0, str(SOURCE / 'cross_view_transformers'))
os.environ.setdefault('TORCH_HOME', str(PROJECT / '.cache/torch'))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from cross_view_transformer.common import load_backbone
from cross_view_transformer.losses import SigmoidFocalLoss
from src.multitask_labels import load_plan, validate_sample


class MultiTaskPerception(nn.Module):
    """Keep pretrained vehicle logits; add lane and signal heads to shared features."""

    def __init__(self, cvt):
        super().__init__()
        self.cvt = cvt
        self.lane_head = nn.Conv2d(cvt.decoder.out_channels, 1, 1)
        _, channels, height, width = cvt.encoder.backbone.output_shapes[0]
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
        signal_logits = self.signal_head(image_features[0]).reshape(batch_size, cameras, 3)
        predictions['signal'] = signal_logits.mean(1)
        return predictions


def build_multitask_from_stage1(checkpoint_path):
    """Load compatible vehicle weights and initialize new heads, without optimizer state.

    The caller must first establish Stage 1 usefulness. Keep this source checkpoint
    available when resuming Stage 2: native model construction uses it again.
    """
    if not checkpoint_path:
        raise ValueError('An explicit, verified Stage 1 checkpoint is required')
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = torch.load(path, map_location='cpu')
    cfg = OmegaConf.create(saved['hyper_parameters'])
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
    return MultiTaskPerception(load_backbone(str(path)))


def load_multitask_from_stage2(checkpoint_path, device='cpu'):
    """Load native Stage 2 PM weights for inference or a fresh adaptation run.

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
    if (set(model_cfg) != {'_target_', 'checkpoint_path'}
            or model_cfg.get('_target_') != 'multitask_perception.build_multitask_from_stage1'):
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


def multitask_loss(predictions, targets):
    """Return the sum of three task means and unreduced per-sample losses.

    Vehicle focal loss covers the full grid. Lane focal loss averages known cells
    within each sample, then samples with any known cells. Signal CE averages
    eligible samples. All three diagnostic coefficients are 1, unrelated to PPO.
    """
    focal = SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')

    # Vehicles have a full-grid target, so every cell contributes to each sample.
    vehicle_losses = focal(predictions['bev'], targets['vehicle_bev'].float()).flatten(1).mean(1)

    # Average known lane cells within each sample; unknown cells contribute zero.
    lane_valid = targets['lane_valid'].bool()
    valid_lane_counts = lane_valid.flatten(1).sum(1)
    lane_pixel_losses = focal(predictions['lane'], targets['lane_bev'].float())
    lane_losses = (lane_pixel_losses * lane_valid).flatten(1).sum(1) / valid_lane_counts.clamp_min(1)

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


def supervised_update(model, inputs, targets, optimizer, scheduler=None):
    """Perform exactly one optimizer step and always return to evaluation mode."""
    model.train()
    try:
        # Clear any previous batch's gradients before building this batch's graph.
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        loss, per_sample = multitask_loss(predictions, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite multi-task loss')
        loss.backward()
        # Reject invalid gradients before changing parameters or scheduler state.
        if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
            raise FloatingPointError('Nonfinite PM gradient')
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return dict(loss=float(loss.detach()),
                    per_sample={key: value.detach().cpu().tolist() for key, value in per_sample.items()})
    finally:
        model.eval()


def _scheduler_snapshot(scheduler):
    """Store legacy bound methods as names, without copying their optimizer owner."""
    if scheduler is None:
        return None
    state = scheduler.state_dict()
    for key, value in state.items():
        if hasattr(value, '__func__'):
            state[key] = value.__func__.__module__ + '.' + value.__func__.__qualname__
    return state


def _scheduler_configuration(state):
    if state is None:
        return None
    counters = {'last_epoch', '_step_count', '_last_lr', '_get_lr_called_within_step'}
    return {key: value for key, value in state.items() if key not in counters}


def _training_signature(model, optimizer, scheduler):
    """Describe the architecture and update configuration without transient counters."""
    def class_name(value):
        return type(value).__module__ + '.' + type(value).__qualname__

    parameter_names = {id(value): name for name, value in model.named_parameters()}
    groups = []
    for group in optimizer.param_groups:
        try:
            names = [parameter_names[id(value)] for value in group['params']]
        except KeyError as error:
            raise ValueError('Optimizer contains a parameter outside the perception model') from error
        # A scheduler changes these values during training; its configuration is checked below.
        dynamic = {'params', 'lr'}
        if scheduler is not None and getattr(scheduler, 'cycle_momentum', False):
            dynamic.update(('betas', 'momentum'))
        groups.append(dict(parameters=names, options={key: value for key, value in group.items() if key not in dynamic}))

    return dict(
        model_class=class_name(model),
        parameters=[(name, tuple(value.shape), str(value.dtype), value.requires_grad)
                    for name, value in model.named_parameters()],
        buffers=[(name, tuple(value.shape), str(value.dtype)) for name, value in model.named_buffers()],
        modules=[(name, class_name(module)) for name, module in model.named_modules()],
        optimizer_class=class_name(optimizer), optimizer_defaults=deepcopy(optimizer.defaults),
        optimizer_groups=groups, scheduler_class=None if scheduler is None else class_name(scheduler),
        scheduler_config=_scheduler_configuration(_scheduler_snapshot(scheduler)))


def capture_perception_training_state(model, optimizer, scheduler, optimizer_steps, provenance=None):
    """Snapshot PM training between updates; the caller owns PPO/replay/scene state.

    Include nonpersistent CVT grids and Torch randomness, which model.state_dict()
    alone omits. CUDA state is included only when this process already uses CUDA.
    """
    if isinstance(optimizer_steps, bool) or not isinstance(optimizer_steps, int) or optimizer_steps < 0:
        raise ValueError('optimizer_steps must be a nonnegative integer')
    if scheduler is not None and scheduler.last_epoch != optimizer_steps:
        raise ValueError('Capture requires a completed optimizer/scheduler update boundary')
    optimizer_state = optimizer.state_dict()
    if (optimizer_steps > 0 and isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
            and not optimizer_state['state']):
        raise ValueError('Completed Adam updates require initialized parameter state')
    # Deep-copy once so later updates cannot silently change an in-memory checkpoint.
    return deepcopy(dict(
        format_version=1, optimizer_steps=optimizer_steps, provenance=provenance,
        signature=_training_signature(model, optimizer, scheduler),
        model=model.state_dict(), buffers=dict(model.named_buffers()),
        module_modes={name: module.training for name, module in model.named_modules()},
        optimizer=optimizer_state, optimizer_state_ids=sorted(optimizer_state['state']),
        scheduler=_scheduler_snapshot(scheduler),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None))


def restore_perception_training_state(state, model, optimizer, scheduler, expected_provenance=None):
    """Strictly restore a compatible snapshot and return its completed update count.

    Validate keys, tensor contracts, update configuration and RNG payloads before
    mutating the live model. Older format-1 snapshots lack the optional initialized
    state inventory: they still load, but selective missing Adam states cannot be
    detected there. Finite scheduled LRs retain native terminal values, including
    negative rates; cyclic beta/momentum coefficients must remain in their native
    domains. Python/NumPy/provider randomness belongs to the caller.
    """
    required = {'format_version', 'optimizer_steps', 'provenance', 'signature', 'model', 'buffers',
                'module_modes', 'optimizer', 'scheduler', 'torch_rng', 'cuda_rng'}
    if (not isinstance(state, dict) or not required.issubset(state)
            or set(state) - required - {'optimizer_state_ids'} or state['format_version'] != 1):
        raise ValueError('Unsupported perception training checkpoint')
    steps = state['optimizer_steps']
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError('Invalid perception optimizer step count')
    if expected_provenance is not None and state['provenance'] != expected_provenance:
        raise ValueError('Perception checkpoint provenance differs from the requested run')
    if state['signature'] != _training_signature(model, optimizer, scheduler):
        raise ValueError('Perception architecture, optimizer or scheduler configuration differs')

    def validate_tensors(saved, current, description):
        if not isinstance(saved, dict) or set(saved) != set(current):
            raise ValueError(description + ' keys differ')
        for name, value in saved.items():
            reference = current[name]
            if (not isinstance(value, torch.Tensor) or value.shape != reference.shape
                    or value.dtype != reference.dtype or not torch.isfinite(value).all()):
                raise ValueError(description + ' tensor differs: ' + name)

    validate_tensors(state['model'], model.state_dict(), 'Model state')
    validate_tensors(state['buffers'], dict(model.named_buffers()), 'Model buffers')
    modules = dict(model.named_modules())
    if (set(state['module_modes']) != set(modules)
            or any(type(value) is not bool for value in state['module_modes'].values())):
        raise ValueError('Model training modes differ')
    # Persistent buffers occur in both payloads; reject contradictory copies.
    for name, value in state['buffers'].items():
        if name in state['model'] and not torch.equal(value, state['model'][name]):
            raise ValueError('Conflicting persistent buffer: ' + name)

    def finite_real_scalar(value):
        # Native optimizers can retain a scalar tensor LR; arrays and booleans are ambiguous.
        if torch.is_tensor(value):
            return (value.ndim == 0 and value.dtype != torch.bool and not value.is_complex()
                    and isfinite(value))
        return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)

    saved_optimizer = state['optimizer']
    current_optimizer = optimizer.state_dict()
    if (not isinstance(saved_optimizer, dict) or set(saved_optimizer) != {'state', 'param_groups'}
            or not isinstance(saved_optimizer['state'], dict)
            or len(saved_optimizer['param_groups']) != len(current_optimizer['param_groups'])):
        raise ValueError('Optimizer state groups differ')
    if 'optimizer_state_ids' in state:
        inventory = state['optimizer_state_ids']
        if (not isinstance(inventory, list) or any(type(value) is not int for value in inventory)
                or len(inventory) != len(set(inventory)) or set(inventory) != set(saved_optimizer['state'])):
            raise ValueError('Initialized optimizer parameter state inventory differs')
    if steps > 0 and isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)) and not saved_optimizer['state']:
        raise ValueError('Completed Adam updates require initialized parameter state')
    parameter_ids, parameter_options = {}, {}
    for saved_group, live_group, current_group in zip(
            saved_optimizer['param_groups'], optimizer.param_groups, current_optimizer['param_groups']):
        # Native IDs follow the signature's parameter order; moments must keep that mapping.
        if (set(saved_group) != set(current_group)
                or saved_group['params'] != current_group['params']):
            raise ValueError('Optimizer parameter groups differ')
        dynamic = {'params', 'lr'}
        cycle_momentum = scheduler is not None and getattr(scheduler, 'cycle_momentum', False)
        if cycle_momentum:
            dynamic.update(('betas', 'momentum'))
        if ({key: value for key, value in saved_group.items() if key not in dynamic}
                != {key: value for key, value in current_group.items() if key not in dynamic}):
            raise ValueError('Optimizer group configuration differs')
        # Schedulers may emit negative terminal rates; preserve finite native values.
        if (not finite_real_scalar(saved_group['lr'])
                or (scheduler is None and saved_group['lr'] < 0)):
            raise ValueError('Invalid optimizer learning rate')
        # Cycling may change these saved coefficients, but not their native domains.
        if cycle_momentum:
            betas = saved_group.get('betas')
            if 'betas' in saved_group and (not isinstance(betas, (tuple, list)) or len(betas) != 2 or any(
                    not finite_real_scalar(value) or not 0 <= value < 1 for value in betas)):
                raise ValueError('Invalid cyclic optimizer betas')
            # Native OneCycle changes beta1 only; beta2 remains part of the fixed setup.
            if (type(scheduler) is torch.optim.lr_scheduler.OneCycleLR and 'betas' in saved_group
                    and betas[1] != current_group['betas'][1]):
                raise ValueError('Invalid cyclic optimizer beta2 configuration')
            if 'momentum' in saved_group and (not finite_real_scalar(saved_group['momentum'])
                                              or saved_group['momentum'] < 0):
                raise ValueError('Invalid cyclic optimizer momentum')
        for identifier, parameter in zip(saved_group['params'], live_group['params']):
            if identifier in parameter_ids:
                raise ValueError('Duplicate optimizer parameter identifier')
            parameter_ids[identifier] = parameter
            parameter_options[identifier] = saved_group
    if not set(saved_optimizer['state']).issubset(parameter_ids):
        raise ValueError('Optimizer state references an unknown parameter')
    for identifier, values in saved_optimizer['state'].items():
        if not isinstance(values, dict):
            raise ValueError('Malformed optimizer parameter state')
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            required_moments = {'step', 'exp_avg', 'exp_avg_sq'}
            if parameter_options[identifier]['amsgrad']:
                required_moments.add('max_exp_avg_sq')
            if set(values) != required_moments:
                raise ValueError('Adam checkpoint is missing or has unexpected moment state')
            for key in required_moments - {'step'}:
                if (not isinstance(values[key], torch.Tensor)
                        or values[key].dtype != parameter_ids[identifier].dtype):
                    raise ValueError('Adam moment tensor dtype differs: ' + key)
        for key, value in values.items():
            if isinstance(value, torch.Tensor) and (
                    not torch.isfinite(value).all()
                    or (key != 'step' and value.shape != parameter_ids[identifier].shape)):
                raise ValueError('Malformed optimizer tensor: ' + key)
            if key == 'step' and (torch.as_tensor(value).numel() != 1
                                  or not 0 <= float(value) <= steps or float(value) != int(value)):
                raise ValueError('Invalid optimizer parameter step')

    if scheduler is None:
        if state['scheduler'] is not None:
            raise ValueError('Unexpected scheduler state')
    else:
        if not isinstance(state['scheduler'], dict) or set(state['scheduler']) != set(scheduler.state_dict()):
            raise ValueError('Scheduler state keys differ')
        if _scheduler_configuration(state['scheduler']) != state['signature']['scheduler_config']:
            raise ValueError('Saved scheduler configuration differs from its signature')
        if state['scheduler'].get('last_epoch') != steps:
            raise ValueError('Scheduler and completed optimizer steps disagree')
        if state['scheduler'].get('_step_count') != steps + 1:
            raise ValueError('Scheduler internal step counter disagrees')
        last_rates = state['scheduler'].get('_last_lr')
        if (not isinstance(last_rates, list) or any(not finite_real_scalar(value) for value in last_rates)
                or last_rates != [group['lr'] for group in saved_optimizer['param_groups']]):
            raise ValueError('Optimizer learning rates disagree with the scheduler')
        horizon = state['scheduler'].get('total_steps')
        if horizon is not None and not 0 <= steps <= horizon:
            raise ValueError('Optimizer step exceeds the scheduler horizon')
    try:
        torch.Generator().set_state(state['torch_rng'].cpu())
    except (AttributeError, TypeError, RuntimeError) as error:
        raise ValueError('Invalid Torch CPU RNG state') from error
    if state['cuda_rng'] is not None:
        if not torch.cuda.is_available() or len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG device count differs')
        for saved_rng, live_rng in zip(state['cuda_rng'], torch.cuda.get_rng_state_all()):
            if (not isinstance(saved_rng, torch.Tensor)
                    or saved_rng.dtype != torch.uint8 or saved_rng.shape != live_rng.shape):
                raise ValueError('Invalid CUDA RNG state')

    # Everything above is a preflight; load only after all compatibility checks pass.
    model.load_state_dict(state['model'], strict=True)
    with torch.no_grad():
        for name, value in model.named_buffers():
            value.copy_(state['buffers'][name])
    optimizer.load_state_dict(deepcopy(saved_optimizer))
    scheduler_state = deepcopy(state['scheduler'])
    if scheduler is not None:
        # Bind legacy saved annealing methods to this scheduler, not a pickled owner.
        for key, value in scheduler.state_dict().items():
            if hasattr(value, '__func__'):
                scheduler_state[key] = value
        scheduler.load_state_dict(scheduler_state)
    for name, module in modules.items():
        module.training = state['module_modes'][name]
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
    return steps


def validate_training_case(inputs, targets, metadata, plan):
    """Reject non-training intersections and diagnostic-only observations."""
    validate_sample(inputs, targets, metadata)
    junction = metadata.get('junction_id')
    if (metadata.get('split') != 'train' or junction not in plan['partitions']['train']
            or junction in plan['partitions']['design_validation'] + plan['partitions']['test']
            or metadata.get('train_eligible') is not True
            or metadata.get('collection') != 'training_label_pilot'
            or metadata.get('map_fingerprint') != plan['map']['canonical_opendrive_sha256']):
        raise ValueError('Use only designated training-pilot observations')


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_training_pilot(labels, plan_path, review_path):
    """Load only the three hash-matched R/Y/G records covered by the paint review."""
    labels = Path(labels).resolve()
    plan = load_plan(plan_path)
    review = json.loads(Path(review_path).read_text())
    if (review['status'] != 'passed_scoped_label_geometry_with_partial_lane_coverage'
            or (PROJECT / review['source']).resolve() != labels):
        raise ValueError('Require the scoped geometry review for this label directory')

    def check_hash(relative):
        if _sha256(labels / relative) != review['artifact_sha256'].get(relative):
            raise ValueError('Label artifact differs from its review: ' + relative)

    check_hash('manifest.json')
    manifest = json.loads((labels / 'manifest.json').read_text())
    if manifest['config'] != plan:
        raise ValueError('Capture and current label plans differ')
    cases, identities = [], []
    for name in ('red', 'yellow', 'green'):
        for filename in ('inputs.npz', 'targets.npz', 'metadata.json'):
            check_hash(name + '/' + filename)
        with np.load(labels / name / 'inputs.npz', allow_pickle=False) as saved:
            inputs = {key: saved[key] for key in saved.files}
        with np.load(labels / name / 'targets.npz', allow_pickle=False) as saved:
            targets = {key: saved[key] for key in saved.files}
        metadata = json.loads((labels / name / 'metadata.json').read_text())
        validate_training_case(inputs, targets, metadata, plan)
        if metadata['junction_id'] != plan['scene']['junction_id'] or not targets['lane_valid'].any():
            raise ValueError('Require the reviewed pilot junction and known lane cells')
        cases.append(dict(inputs=inputs, targets=targets, metadata=metadata))
        identities.append(dict(case=name, frame=metadata['frame'], junction_id=metadata['junction_id'],
                               split=metadata['split'], lane_valid_cells=int(targets['lane_valid'].sum())))
    # Reuse the collector's matching rules; importing this helper does not use CARLA.
    from collect_labels import validate_matched_cases
    validate_matched_cases(cases)
    if len({item['frame'] for item in identities}) != 3:
        raise ValueError('Require three distinct synchronized R/Y/G observations')
    inputs = {key: torch.from_numpy(np.concatenate([case['inputs'][key] for case in cases]))
              for key in cases[0]['inputs']}
    targets = {key: torch.from_numpy(np.concatenate([case['targets'][key] for case in cases]))
               for key in cases[0]['targets']}
    return inputs, targets, identities


def _state_hashes(model):
    """Include parameters and all buffers, including CVT's nonpersistent grids."""
    parameters_and_buffers = list(model.named_parameters()) + list(model.named_buffers())
    hashes = {}
    for name, value in parameters_and_buffers:
        array = value.detach().cpu().contiguous().numpy()
        hashes[name] = hashlib.sha256(array.tobytes()).hexdigest()
    return hashes


def _scores(predictions, targets):
    """Training-pilot foreground IoU and eligible-signal accuracy; no held-out claim."""
    scores = {}
    for key, target_key in (('bev', 'vehicle_bev'), ('lane', 'lane_bev')):
        prediction = predictions[key].sigmoid() >= .4
        truth = targets[target_key].bool()
        valid = targets['lane_valid'] if key == 'lane' else torch.ones_like(truth)
        intersection = int((prediction & truth & valid).sum())
        union = int(((prediction | truth) & valid).sum())
        scores[key + '_iou'] = intersection / union if union else 0.
    eligible = targets['signal_eligible']
    correct = predictions['signal'].argmax(1) == targets['signal_state']
    scores['signal_accuracy'] = float(correct[eligible].float().mean()) if eligible.any() else None
    return scores


def run_check(args):
    """Verify one fresh-from-weights update, then save and strictly reload its state."""
    started = monotonic()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)

    # Load the reviewed training batch and compare frozen CVT/wrapper predictions.
    inputs, targets, identities = load_training_pilot(args.labels, args.plan, args.review)
    torch.manual_seed(20261102)
    cvt = load_backbone(args.checkpoint, image_size=(400, 224)).eval()
    pretrained_state_hashes = _state_hashes(cvt)
    with torch.no_grad():
        original_predictions = cvt(inputs)
    model = MultiTaskPerception(cvt).eval()
    frozen_state_hashes = _state_hashes(model)
    with torch.no_grad():
        predictions_before = model(inputs)
    if (pretrained_state_hashes != _state_hashes(cvt)
            or frozen_state_hashes != _state_hashes(model)
            or any(not torch.equal(original_predictions[key], predictions_before[key])
                   for key in original_predictions)):
        raise AssertionError('Frozen vehicle parity or parameter/buffer preservation failed')
    for key, value in predictions_before.items():
        expected = (3, 3) if key == 'signal' else (3, 1, 200, 200)
        if tuple(value.shape) != expected or not torch.isfinite(value).all():
            raise AssertionError('Invalid PM output: ' + key)

    # Observe the real training graph without changing its losses or optimizer.
    gradient_checks, feature_capture = {}, {}
    def capture_features(module, arguments, features):
        feature_capture['features'] = features
        feature_capture['forwards'] = feature_capture.get('forwards', 0) + 1

    def check_training_graph(module, arguments, predictions):
        loss, per_sample = multitask_loss(predictions, targets)
        if not torch.allclose(loss, sum(per_sample.values()).mean()):
            raise AssertionError('Three eligible samples must reduce to their mean total')
        task_gradient_norms = {}
        for task, values in per_sample.items():
            output_key = 'bev' if task == 'vehicle' else task
            # Stop at each branch's RGB tap, before checkpoint recomputation.
            feature = feature_capture['features'][0 if task == 'signal' else -1]
            feature_grad, logit_grad = torch.autograd.grad(
                values.sum(), (feature, predictions[output_key]), retain_graph=True)
            task_gradient_norms[task] = float(feature_grad.norm())
            if not torch.isfinite(feature_grad).all() or task_gradient_norms[task] <= 0:
                raise AssertionError('Task does not reach shared RGB features: ' + task)
            if task == 'lane' and torch.count_nonzero(logit_grad[~targets['lane_valid']]):
                raise AssertionError('Unknown lane cells contributed gradients')
        sample_logit_gradient_norms = []
        for index in range(3):
            sample_loss = sum(values[index] for values in per_sample.values())
            sample_logit_gradients = torch.autograd.grad(
                sample_loss, (predictions['bev'], predictions['lane'], predictions['signal']), retain_graph=True)
            sample_logit_gradient_norms.append(float(
                torch.stack([gradient.norm() for gradient in sample_logit_gradients]).norm()))
            if (any(not torch.isfinite(gradient).all() for gradient in sample_logit_gradients)
                    or sample_logit_gradient_norms[-1] <= 0):
                raise AssertionError('A sample did not contribute to prediction gradients')
        gradient_checks.update(
            task_rgb_feature_gradient_norms=task_gradient_norms,
            sample_logit_gradient_norms=sample_logit_gradient_norms,
            task_rgb_feature_taps=dict(vehicle='deepest', lane='deepest', signal='shallowest'),
            mode='train',
            unknown_lane_gradient_zero=True,
            batch_reduction_matches=True)

    # New heads need fresh optimization state; this is not resuming CVT training.
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-7, weight_decay=1e-10)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=4e-4, total_steps=1000000, div_factor=10, pct_start=.3,
        final_div_factor=10, cycle_momentum=False)
    learning_rate_used = optimizer.param_groups[0]['lr']
    handles = [cvt.encoder.backbone.register_forward_hook(capture_features),
               model.register_forward_hook(check_training_graph)]
    # Take one real update; hooks inspect its graph and are always removed afterward.
    try:
        update = supervised_update(model, inputs, targets, optimizer, scheduler)
    finally:
        for handle in handles:
            handle.remove()
    if model.training or any(module.training for module in model.modules()) or feature_capture['forwards'] != 1:
        raise AssertionError('Expected one RGB extraction and evaluation restoration')
    if scheduler.last_epoch != 1 or any(int(state['step']) != 1 for state in optimizer.state.values()):
        raise AssertionError('Expected exactly one optimizer/scheduler step')

    # Check parameter-name prefixes; AdamW uses one optimizer parameter group here.
    changed_parameter_counts, parameter_gradient_norms = {}, {}
    trained_state_hashes = _state_hashes(model)
    for parameter_prefix in ('cvt.encoder.backbone.', 'cvt.encoder.cross_views.',
                             'cvt.to_logits.', 'lane_head.', 'signal_head.'):
        parameters = [(name, value) for name, value in model.named_parameters()
                      if name.startswith(parameter_prefix)]
        changed_parameter_counts[parameter_prefix] = sum(
            frozen_state_hashes[name] != trained_state_hashes[name] for name, _ in parameters)
        parameter_gradient_norms[parameter_prefix] = float(torch.stack([
            parameter.grad.norm() for _, parameter in parameters if parameter.grad is not None
        ]).norm())
        if (changed_parameter_counts[parameter_prefix] == 0
                or not np.isfinite(parameter_gradient_norms[parameter_prefix])
                or parameter_gradient_norms[parameter_prefix] <= 0):
            raise AssertionError('Expected finite gradients and changed parameters: ' + parameter_prefix)
    with torch.no_grad():
        predictions_after = model(inputs)
    if any(not torch.isfinite(value).all() for value in predictions_after.values()):
        raise AssertionError('Nonfinite scoring output after update')

    # Save a disposable training check, including the fresh optimizer and scheduler.
    checkpoint_path = output / 'disposable_training_check.pt'
    checkpoint = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        optimizer_steps=1,
        torch_rng_state=torch.get_rng_state(),
        image_size=[400, 224],
        purpose='disposable_training_check',
        loss_weights=dict(vehicle=1., lane=1., signal=1.),
        source_checkpoint_sha256=_sha256(args.checkpoint),
        label_review_sha256=_sha256(args.review))
    torch.save(checkpoint, checkpoint_path)

    # Rebuild a separate model/optimizer pair and verify the saved training state.
    restored = MultiTaskPerception(load_backbone(args.checkpoint, image_size=(400, 224))).eval()
    saved = torch.load(checkpoint_path, map_location='cpu')
    restored.load_state_dict(saved['model'])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=4e-7, weight_decay=1e-10)
    restored_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        restored_optimizer, max_lr=4e-4, total_steps=1000000, div_factor=10, pct_start=.3,
        final_div_factor=10, cycle_momentum=False)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored_scheduler.load_state_dict(saved['scheduler'])
    with torch.no_grad():
        restored_predictions = restored(inputs)
    # Torch 1.11 saves this bound method; compare its function, not object identity.
    scheduler_state = scheduler.state_dict()
    restored_scheduler_state = restored_scheduler.state_dict()
    anneal = scheduler_state.pop('anneal_func')
    restored_anneal = restored_scheduler_state.pop('anneal_func')
    if (_state_hashes(model) != _state_hashes(restored)
            or any(not torch.equal(predictions_after[key], restored_predictions[key]) for key in predictions_after)
            or restored_scheduler_state != scheduler_state or restored_anneal.__func__ is not anneal.__func__
            or restored_optimizer.state_dict()['param_groups'] != optimizer.state_dict()['param_groups']):
        raise AssertionError('Diagnostic checkpoint reload mismatch')
    for parameter, restored_parameter in zip(model.parameters(), restored.parameters()):
        for key, value in optimizer.state.get(parameter, {}).items():
            if not torch.equal(torch.as_tensor(value), torch.as_tensor(restored_optimizer.state[restored_parameter][key])):
                raise AssertionError('Optimizer state did not reload exactly')

    np.savez_compressed(output / 'predictions.npz', **{
        phase + '_' + key: value.detach().numpy()
        for phase, predictions in (('before', predictions_before), ('after', predictions_after))
        for key, value in predictions.items()})

    # Record the tested contracts, update evidence and limited training-pilot scores.
    report = dict(
        status='passed',
        purpose='one_update_training_pilot',
        samples=identities,
        prediction_inputs=list(inputs),
        output_shapes={key: list(value.shape) for key, value in predictions_after.items()},
        vehicle_parity=True,
        frozen_parameters_and_buffers_unchanged=True,
        strict_pretrained_tensors=len(cvt.state_dict()),
        one_shared_rgb_forward=True,
        optimizer='fresh AdamW',
        optimizer_steps=1,
        scheduler='OneCycleLR',
        scheduler_steps=1,
        scheduler_horizon=1000000,
        learning_rate_used=learning_rate_used,
        learning_rate_next=optimizer.param_groups[0]['lr'],
        loss_weights=checkpoint['loss_weights'],
        update=update,
        gradients=parameter_gradient_norms,
        changed_parameter_tensors=changed_parameter_counts,
        graph_checks=gradient_checks,
        scoring_mode='eval/no_grad',
        before_scores=_scores(predictions_before, targets),
        after_scores=_scores(predictions_after, targets),
        checkpoint=str(checkpoint_path),
        checkpoint_reload_exact=True,
        source_checkpoint_sha256=checkpoint['source_checkpoint_sha256'],
        python=sys.executable,
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        device='cpu',
        seed=20261102,
        seconds=monotonic()-started,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations='Three correlated train143 records; partial lane truth; random new heads; no held-out accuracy, CARLA or PPO run')
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, default=PROJECT / 'outputs/multitask_labels/pilot')
    parser.add_argument('--plan', type=Path, default=SOURCE / 'configs/multitask_labels.yaml')
    parser.add_argument('--review', type=Path, required=True, help='Scoped geometry-review JSON matching the saved pilot')
    parser.add_argument('--checkpoint', type=Path, default=PROJECT / 'assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt')
    parser.add_argument('--output', type=Path, required=True, help='New output directory for this disposable update')
    report = run_check(parser.parse_args())
    print(json.dumps({key: report[key] for key in ('status', 'optimizer_steps', 'update', 'checkpoint', 'seconds', 'peak_RSS_KiB')}))


if __name__ == '__main__':
    main()
