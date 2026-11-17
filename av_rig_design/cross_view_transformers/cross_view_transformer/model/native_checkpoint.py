"""Integrity checks for native Lightning checkpoints; no state is applied here."""

import torch

from copy import deepcopy
import hashlib
import inspect
import json
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf


NATIVE_OPTIMIZER_IDENTITY = 'native_optimizer_identity'


def _plain(value):
    """Normalize metadata without retaining a bound scheduler/optimizer owner."""
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if callable(value):
        function = getattr(value, '__func__', value)
        return function.__module__ + '.' + function.__qualname__
    return value


def _finite_scalar(value):
    if torch.is_tensor(value):
        return (value.ndim == 0 and value.dtype != torch.bool and not value.is_complex()
                and isfinite(value))
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _scheduler_configuration(state):
    counters = {'last_epoch', '_step_count', '_last_lr', '_get_lr_called_within_step'}
    return _plain({key: value for key, value in state.items() if key not in counters})


def _optimizer_options(groups, cycle_momentum):
    options = []
    for group in groups:
        fixed = {key: value for key, value in group.items() if key not in ('params', 'lr')}
        if cycle_momentum and 'betas' in fixed:
            fixed['betas'] = [fixed['betas'][1]]  # Native OneCycle changes beta1 only.
        options.append(_plain(fixed))
    return options


def read_legacy_optimizer_attestation(path, checkpoint_path):
    """Read an explicitly trusted original-code declaration bound to exact file bytes.

    A checksum prevents attaching the declaration to another checkpoint. The
    provenance declaration itself is a user-selected trust claim, not authentication.
    """
    if not path or not checkpoint_path:
        raise ValueError('Legacy continuation requires an attestation and the actual checkpoint source path')
    attestation = json.loads(Path(path).expanduser().read_text())
    required = {'version', 'checkpoint_sha256', 'original_source_verification', 'provenance', NATIVE_OPTIMIZER_IDENTITY}
    if (not isinstance(attestation, dict) or set(attestation) != required
            or type(attestation['version']) is not int or attestation['version'] != 1
            or any(not isinstance(attestation[key], str) or not attestation[key].strip()
                   for key in ('original_source_verification', 'provenance'))):
        raise ValueError('Legacy optimizer attestation lacks explicit original-source verification/provenance')
    digest = hashlib.sha256()
    with Path(checkpoint_path).expanduser().open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != attestation['checkpoint_sha256']:
        raise ValueError('Legacy optimizer attestation checkpoint SHA-256 differs from the actual source')
    return attestation[NATIVE_OPTIMIZER_IDENTITY]


def validate_native_checkpoint(checkpoint, expected_identity=None, verified_legacy_identity=None):
    """Validate native AdamW/OneCycle continuation without loading or mutating state."""
    if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('state_dict'), dict)
            or not checkpoint['state_dict'] or not isinstance(checkpoint.get('loops'), dict)
            or not isinstance(checkpoint.get('optimizer_states'), list) or len(checkpoint['optimizer_states']) != 1
            or not isinstance(checkpoint.get('lr_schedulers'), list) or len(checkpoint['lr_schedulers']) != 1):
        raise ValueError('Native continuation requires a full Lightning training checkpoint')
    step = checkpoint.get('global_step')
    if not isinstance(step, Integral) or isinstance(step, bool) or step < 0:
        raise ValueError('Invalid native checkpoint global_step')
    # Lightning 1.6 derives its restored global step from these completed updates.
    # Batch-end saves may precede batch completion, so batch counters are not used.
    try:
        loop = checkpoint['loops']['fit_loop']
        optimizer_total = loop['epoch_loop.batch_loop.optimizer_loop.optim_progress']['optimizer']['step']['total']
        scheduler_total = loop['epoch_loop.scheduler_progress']['total']
    except (KeyError, TypeError) as error:
        raise ValueError('Native checkpoint lacks Lightning optimizer/scheduler loop counters') from error
    if any(not isinstance(total, dict) or any(type(total.get(key)) is not int or total[key] != step
               for key in ('ready', 'completed')) for total in (optimizer_total, scheduler_total)):
        raise ValueError('Native Lightning optimizer/scheduler loop counters disagree with global_step')
    identity = checkpoint.get(NATIVE_OPTIMIZER_IDENTITY)
    if identity is None:
        identity = verified_legacy_identity
    if identity is None:
        raise ValueError('Native checkpoint lacks optimizer identity; legacy continuation requires an independently verified attestation')
    fields = {'version', 'parameters', 'state_tensors', 'optimizer_class', 'groups', 'initialized_state_ids',
              'optimizer_options', 'scheduler_configuration'}
    if (not isinstance(identity, dict) or set(identity) != fields or type(identity['version']) is not int
            or identity['version'] != 1 or identity['optimizer_class'] != _plain(torch.optim.AdamW)):
        raise ValueError('Unsupported native optimizer identity')
    if expected_identity is not None:
        for key in ('parameters', 'state_tensors', 'optimizer_class', 'groups'):
            if identity[key] != expected_identity[key]:
                raise ValueError('Native optimizer parameter identity, order, groups or model state differs: ' + key)

    # Check every saved model tensor before Lightning can partially copy weights/buffers.
    specifications = identity['state_tensors']
    if not isinstance(specifications, dict) or set(specifications) != set(checkpoint['state_dict']):
        raise ValueError('Native model state tensor keys differ from their identity')
    for name, value in checkpoint['state_dict'].items():
        spec = specifications[name]
        if (not isinstance(spec, dict) or set(spec) != {'shape', 'dtype'} or not torch.is_tensor(value)
                or spec['shape'] != list(value.shape) or spec['dtype'] != str(value.dtype)
                or not torch.isfinite(value).all()):
            raise ValueError('Invalid native model state tensor: ' + str(name))
    parameters = identity['parameters']
    if not isinstance(parameters, list) or not parameters:
        raise ValueError('Native identity requires ordered backbone parameters')
    named = {}
    for parameter in parameters:
        if (not isinstance(parameter, dict) or set(parameter) != {'name', 'shape', 'dtype', 'requires_grad'}
                or not isinstance(parameter['name'], str) or not parameter['name'].startswith('backbone.')
                or parameter['name'] in named or type(parameter['requires_grad']) is not bool
                or specifications.get(parameter['name']) != {key: parameter[key] for key in ('shape', 'dtype')}):
            raise ValueError('Malformed native parameter identity')
        named[parameter['name']] = parameter

    # Serialized IDs bind moments to explicit names; uninitialized parameters stay absent.
    optimizer = checkpoint['optimizer_states'][0]
    if (not isinstance(optimizer, dict) or set(optimizer) != {'state', 'param_groups'}
            or not isinstance(optimizer['state'], dict) or not isinstance(optimizer['param_groups'], list)
            or not isinstance(identity['groups'], list) or not identity['groups']
            or len(identity['groups']) != len(optimizer['param_groups'])):
        raise ValueError('Native optimizer parameter groups differ')
    identifiers, group_names = {}, []
    for binding, group in zip(identity['groups'], optimizer['param_groups']):
        if (not isinstance(binding, dict) or set(binding) != {'ids', 'names'} or not isinstance(group, dict)
                or not isinstance(binding['ids'], list) or not isinstance(binding['names'], list)
                or binding['ids'] != group.get('params') or len(binding['ids']) != len(binding['names'])):
            raise ValueError('Native optimizer serialized parameter IDs/order differ')
        for identifier, name in zip(binding['ids'], binding['names']):
            if (type(identifier) is not int or identifier in identifiers or not isinstance(name, str) or name not in named
                    or name in group_names or not named[name]['requires_grad']):
                raise ValueError('Native optimizer has duplicate, unknown or frozen parameter bindings')
            identifiers[identifier] = named[name]
            group_names.append(name)
    if set(group_names) != {name for name, parameter in named.items() if parameter['requires_grad']}:
        raise ValueError('Native optimizer omits or adds trainable backbone parameters')
    inventory = identity['initialized_state_ids']
    if (not isinstance(inventory, list) or any(type(value) is not int for value in inventory)
            or len(inventory) != len(set(inventory)) or any(type(value) is not int for value in optimizer['state'])
            or set(inventory) != set(optimizer['state'])
            or not set(inventory).issubset(identifiers)):
        raise ValueError('Native initialized optimizer state inventory differs')

    # Preserve native scheduling math; check configuration, counters and next LR together.
    cfg = _plain(checkpoint.get('hyper_parameters', {}))
    arguments, schedule_arguments = cfg.get('optimizer'), cfg.get('scheduler')
    schedule = checkpoint['lr_schedulers'][0]
    if not isinstance(arguments, dict) or not isinstance(schedule_arguments, dict) or not isinstance(schedule, dict):
        raise ValueError('Native checkpoint lacks optimizer/scheduler configuration')
    horizon = schedule_arguments.get('total_steps')
    cycle = schedule_arguments.get('cycle_momentum', True)
    if (type(horizon) is not int or horizon < 1 or not 0 <= step <= horizon
            or type(cycle) is not bool or schedule.get('total_steps') != horizon
            or type(schedule.get('last_epoch')) is not int or schedule['last_epoch'] != step
            or type(schedule.get('_step_count')) is not int or schedule['_step_count'] != step + 1
            or schedule.get('cycle_momentum') is not cycle or (cycle and schedule.get('use_beta1') is not True)
            or identity['scheduler_configuration'] != _scheduler_configuration(schedule)):
        raise ValueError('Native scheduler configuration, horizon or counters differ')
    anneal = schedule_arguments.get('anneal_strategy', 'cos')
    expected_function = getattr(torch.optim.lr_scheduler.OneCycleLR, '_annealing_' + str(anneal), None)
    if expected_function is None or getattr(schedule.get('anneal_func'), '__func__', None) is not expected_function:
        raise ValueError('Native scheduler annealing function differs')
    defaults = {name: value.default for name, value in inspect.signature(torch.optim.AdamW).parameters.items()
                if name != 'params' and value.default is not inspect.Parameter.empty}
    if set(arguments) - set(defaults):
        raise ValueError('Unknown native AdamW configuration')
    defaults.update(arguments)
    scheduler_defaults = {name: value.default for name, value in inspect.signature(torch.optim.lr_scheduler.OneCycleLR).parameters.items()
                          if value.default is not inspect.Parameter.empty}
    scheduler_defaults.update(schedule_arguments)
    anchors = {'initial_lr', 'max_lr', 'min_lr'} | ({'base_momentum', 'max_momentum'} if cycle else set())
    base_rates = []
    for index, group in enumerate(optimizer['param_groups']):
        if set(group) != set(defaults) | anchors | {'params'}:
            raise ValueError('Native AdamW group option keys differ')
        for key, value in defaults.items():
            if key not in ('lr', 'betas') and _plain(group[key]) != _plain(value):
                raise ValueError('Native AdamW group option differs: ' + key)
        if any(type(group[key]) is not bool for key in ('amsgrad', 'maximize')):
            raise ValueError('Native AdamW Boolean options must be Boolean')
        betas = group['betas']
        if (not isinstance(betas, (tuple, list)) or len(betas) != 2
                or any(not _finite_scalar(value) or not 0 <= value < 1 for value in betas)
                or betas[1] != defaults['betas'][1] or (not cycle and betas[0] != defaults['betas'][0])):
            raise ValueError('Invalid or incompatible native AdamW betas')
        if (any(not _finite_scalar(group[key]) or group[key] < 0 for key in ('eps', 'weight_decay'))
                or not _finite_scalar(group['lr'])
                or any(not _finite_scalar(group[key]) or group[key] < 0 for key in anchors)):
            raise ValueError('Invalid native optimizer learning-rate/momentum options')
        # Check native constructor anchors; do not recompute its learning-rate curve.
        def group_argument(name):
            value = scheduler_defaults[name]
            if isinstance(value, (tuple, list)):
                if len(value) != len(optimizer['param_groups']):
                    raise ValueError('Native scheduler argument group count differs: ' + name)
                value = value[index]
            if not _finite_scalar(value):
                raise ValueError('Invalid native scheduler argument: ' + name)
            return value
        maximum = group_argument('max_lr')
        divisor, final_divisor = group_argument('div_factor'), group_argument('final_div_factor')
        if maximum < 0 or divisor <= 0 or final_divisor <= 0:
            raise ValueError('Invalid native scheduler learning-rate anchors')
        initial = maximum / divisor
        if (group['max_lr'] != maximum or group['initial_lr'] != initial
                or group['min_lr'] != initial / final_divisor):
            raise ValueError('Native scheduler learning-rate anchors differ from configuration')
        if cycle and any(not 0 <= group_argument(key) < 1 or group[key] != group_argument(key)
                         for key in ('base_momentum', 'max_momentum')):
            raise ValueError('Native scheduler beta anchors differ from configuration')
        base_rates.append(initial)
    if schedule.get('base_lrs') != base_rates:
        raise ValueError('Native scheduler base learning rates differ from configuration')
    if identity['optimizer_options'] != _optimizer_options(optimizer['param_groups'], cycle):
        raise ValueError('Native optimizer options differ from their identity')
    rates = schedule.get('_last_lr')
    if (not isinstance(rates, list) or any(not _finite_scalar(value) for value in rates)
            or rates != [group['lr'] for group in optimizer['param_groups']]):
        raise ValueError('Native optimizer learning rates disagree with scheduler state')
    # Ask the installed native scheduler for this boundary's values on copied groups.
    # No optimizer/scheduler constructor, live state or RNG is involved.
    view = SimpleNamespace(**schedule)
    view.optimizer = SimpleNamespace(param_groups=deepcopy(optimizer['param_groups']))
    view.anneal_func = expected_function.__get__(view, type(view))
    view._get_lr_called_within_step = True
    expected_rates = torch.optim.lr_scheduler.OneCycleLR.get_lr(view)
    if expected_rates != rates:
        raise ValueError('Native optimizer learning rates differ from the scheduled next-update values')
    if cycle and any(_plain(expected['betas']) != _plain(saved['betas'])
                     for expected, saved in zip(view.optimizer.param_groups, optimizer['param_groups'])):
        raise ValueError('Native optimizer betas differ from the scheduled next-update values')

    # Conditional parameters may have fewer local steps or no state at all.
    for identifier, state in optimizer['state'].items():
        required = {'step', 'exp_avg', 'exp_avg_sq'}
        group = next(group for group in optimizer['param_groups'] if identifier in group['params'])
        if group['amsgrad']:
            required.add('max_exp_avg_sq')
        if not isinstance(state, dict) or set(state) != required:
            raise ValueError('Native AdamW state has missing or unexpected moment keys')
        local_step = state['step']
        if (not _finite_scalar(local_step) or not 0 <= float(local_step) <= step
                or float(local_step) != int(local_step)):
            raise ValueError('Native AdamW parameter step disagrees with global_step')
        for key in required - {'step'}:
            value, spec = state[key], identifiers[identifier]
            if (not torch.is_tensor(value) or list(value.shape) != spec['shape'] or str(value.dtype) != spec['dtype']
                    or not torch.isfinite(value).all() or (key != 'exp_avg' and torch.any(value < 0))):
                raise ValueError('Invalid native AdamW moment tensor: ' + key)
    return identity
