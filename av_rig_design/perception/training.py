"""Supervised PM updates and complete paired-run perception training snapshots."""

from copy import deepcopy
import hashlib
from math import isfinite
from numbers import Real

import numpy as np
import torch

from .losses import multitask_loss, _lane_losses


def _vehicle_lane_loss(predictions, targets):
    """Use the Stage 1 full-grid vehicle and valid-cell lane focal objectives."""
    from cross_view_transformer.losses import SigmoidFocalLoss

    if set(targets) != {'vehicle_bev', 'lane_bev', 'lane_valid'}:
        raise ValueError('Two-task fitting requires vehicle, lane, and lane-valid targets only')
    for name, target in (('bev', 'vehicle_bev'), ('lane', 'lane_bev')):
        if predictions[name].shape != targets[target].shape:
            raise ValueError('Two-task prediction and target shapes differ')
    if targets['lane_valid'].shape != targets['lane_bev'].shape:
        raise ValueError('Lane validity must match the lane grid')
    focal = SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')
    vehicle = focal(predictions['bev'], targets['vehicle_bev'].float()).flatten(1).mean(1)
    lane, counts = _lane_losses(focal, predictions, targets)
    return vehicle.mean() + lane.sum() / (counts > 0).sum().clamp_min(1), dict(vehicle=vehicle, lane=lane)


def supervised_update(model, inputs, targets, optimizer, scheduler=None, *, loss_coefficients=None,
                      supervision='multitask'):
    """Perform exactly one optimizer step and always return to evaluation mode."""
    if supervision not in ('multitask', 'vehicle', 'vehicle_lane'):
        raise ValueError('Unknown perception supervision protocol')
    if supervision == 'vehicle' and (set(targets) != {'vehicle_bev'} or
            loss_coefficients not in (None, {'vehicle': 1., 'lane': 0., 'signal': 0.}) or
            loss_coefficients is not None and any(type(value) not in (int, float)
                                                  for value in loss_coefficients.values())):
        raise ValueError('Vehicle-only fitting requires only vehicle targets and unit vehicle loss')
    if supervision == 'vehicle_lane' and (loss_coefficients not in (None, dict(vehicle=1., lane=1., signal=0.))
            or loss_coefficients is not None and any(type(v) not in (int, float) for v in loss_coefficients.values())):
        raise ValueError('Two-task fitting requires unit vehicle and lane losses and no signal loss')
    model.train()
    try:
        # Clear any previous batch's gradients before building this batch's graph.
        optimizer.zero_grad(set_to_none=True)
        predictions = model(inputs)
        if supervision == 'vehicle':
            from cross_view_transformer.losses import SigmoidFocalLoss
            # No auxiliary loss is evaluated, so absent supervision cannot leak NaNs.
            per_sample = dict(vehicle=SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')(
                predictions['bev'], targets['vehicle_bev'].float()).flatten(1).mean(1))
            loss = per_sample['vehicle'].mean()
        elif supervision == 'vehicle_lane':
            loss, per_sample = _vehicle_lane_loss(predictions, targets)
        else:
            loss, per_sample = multitask_loss(predictions, targets)
        if supervision == 'multitask' and loss_coefficients is not None:
            lane_count = targets['lane_valid'].flatten(1).any(1).sum().clamp_min(1)
            signal_count = targets['signal_eligible'].bool().sum().clamp_min(1)
            loss = (
                loss_coefficients['vehicle'] * per_sample['vehicle'].mean()
                + loss_coefficients['lane'] * (per_sample['lane'].sum() / lane_count)
                + loss_coefficients['signal'] * (per_sample['signal'].sum() / signal_count)
            )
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


def supervised_fifo_update(model, cases, optimizer, scheduler=None, *, loss_coefficients=None,
                           supervision='vehicle', batchnorm_mode='normal'):
    """Take one equally weighted update over real, possibly different-camera cases.

    Backpropagating each loss divided by the FIFO length avoids padding camera
    views and retaining six large CVT computation graphs at once.
    """
    expected = dict(vehicle=1., lane=1. if supervision == 'vehicle_lane' else 0., signal=0.)
    if (supervision not in ('vehicle', 'vehicle_lane') or loss_coefficients != expected
            or any(type(v) not in (int, float) for v in loss_coefficients.values())):
        raise ValueError('Fresh FIFO requires the declared vehicle or vehicle/lane supervised losses')
    if batchnorm_mode not in ('normal', 'frozen_running_stats'):
        raise ValueError('Unknown BatchNorm adaptation mode')
    if not 1 <= len(cases) <= 6:
        raise ValueError('FIFO requires one to six genuine observations')
    from av_rig_design.simulation.contracts import _tensor_case
    from cross_view_transformer.losses import SigmoidFocalLoss
    model.train()
    if batchnorm_mode == 'frozen_running_stats':
        # Keep affine weights trainable while using the donor running statistics.
        # EfficientNet remains in train mode, so activation checkpointing is retained.
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
    try:
        optimizer.zero_grad(set_to_none=True)
        losses = []
        task_losses = dict(vehicle=[])
        if supervision == 'vehicle_lane':
            task_losses['lane'] = []
        device = next(model.parameters()).device
        # Each retained observation contributes exactly 1/N of the objective.
        for case in cases:
            inputs, targets = _tensor_case(case, device, supervision=supervision)
            predictions = model(inputs)
            if supervision == 'vehicle_lane':
                loss, components = _vehicle_lane_loss(predictions, targets)
                for task, values in components.items():
                    task_losses[task].append(float(values.mean().detach()))
            else:
                loss = SigmoidFocalLoss(alpha=-1., gamma=2., reduction='none')(
                    predictions['bev'], targets['vehicle_bev'].float()).mean()
                task_losses['vehicle'].append(float(loss.detach()))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite FIFO perception loss')
            (loss / len(cases)).backward()
            losses.append(float(loss.detach()))
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError('Nonfinite FIFO perception gradient')
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return dict(loss=sum(losses) / len(losses), per_sample=task_losses,
                    observations=len(cases))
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


def _state_hashes(model):
    """Include parameters and all buffers, including CVT's nonpersistent grids."""
    parameters_and_buffers = list(model.named_parameters()) + list(model.named_buffers())
    hashes = {}
    for name, value in parameters_and_buffers:
        array = value.detach().cpu().contiguous().numpy()
        hashes[name] = hashlib.sha256(array.tobytes()).hexdigest()
    return hashes
