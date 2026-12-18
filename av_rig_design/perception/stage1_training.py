"""Exact-cursor, single-device B+C Stage 1 using the existing native CVT model.

This opt-in runner reuses native losses and optimizer construction. Its explicit
batch cursor avoids relying on Lightning's historical multiworker replay behavior.
No renderer or PPO component is imported or started by this entry point.
"""

import argparse
from copy import deepcopy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate
from omegaconf import OmegaConf


PROJECT = Path(__file__).resolve().parents[2]
PROTOCOL = 'vehicle_lane_stage1_bc30k_v1'
VEHICLE70_PROTOCOL = 'vehicle_lane_stage1_bc30k_70_30_v1'
VEHICLE90_PROTOCOL = 'vehicle_lane_stage1_bc30k_90_10_v1'
LOSS_WEIGHTS = {PROTOCOL: dict(vehicle=1.0, lane=1.0),
                VEHICLE70_PROTOCOL: dict(vehicle=1.4, lane=0.6),
                VEHICLE90_PROTOCOL: dict(vehicle=1.8, lane=0.2)}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Replace one task-owned receipt atomically, rejecting nonfinite JSON values."""
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def append_json(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + '\n')


def load_configuration(path):
    """Lock the declared full experiment; bounded stops never shorten OneCycle."""
    cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    """Validate a resolved protocol dictionary, also used by donor admission."""
    protocol = cfg.get('protocol')
    if protocol not in LOSS_WEIGHTS:
        raise ValueError('Unknown B+C Stage 1 protocol')
    expected = dict(protocol=protocol, seed=2022, train_records=30000, epochs=40,
                    batch_size=16, accumulate_grad_batches=1, updates_per_epoch=1875,
                    total_updates=75000, sample_presentations=1200000,
                    camera_counts=[1, 2, 3, 4, 5, 6], precision=32,
                    batchnorm='normal', threshold=0.4, gradient_clip_norm=5.0,
                    optimizer=dict(lr=0.004, weight_decay=1.e-7),
                    scheduler=dict(max_lr=0.004, total_steps=75000, div_factor=10,
                                   final_div_factor=10, pct_start=0.3, cycle_momentum=False),
                    loss_weights=LOSS_WEIGHTS[protocol])
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f'Locked B+C protocol differs: {key}')
    if type(cfg.get('num_workers')) is not int or cfg['num_workers'] < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    if type(cfg.get('checkpoint_every_updates')) is not int or cfg['checkpoint_every_updates'] <= 0:
        raise ValueError('checkpoint_every_updates must be positive')
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def numerical_backend():
    """Record execution settings without silently changing the training method."""
    return dict(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


def require_replay_checks(result, control=False):
    """Every requested replay control must pass, not just the primary comparison."""
    checks = ['restore_before_update', 'recovery']
    if control:
        checks += ['control_restore_before_update', 'same_object_repeat', 'control_vs_uninterrupted']
    for name in checks:
        if not result.get(name, {}).get('equivalent', False):
            raise RuntimeError('Real-data replay qualification failed: ' + name)


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA RNG topology differs from checkpoint')
        torch.cuda.set_rng_state_all(state['cuda'])


def tensor_identity(model):
    """Include persistent and nonpersistent buffers in frozen-evaluation checks."""
    return {name: value.detach().cpu().clone() for name, value in
            list(model.named_parameters()) + list(model.named_buffers())}


@contextmanager
def frozen_evaluation(model):
    before, rng = tensor_identity(model), rng_state()
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    primary = None
    try:
        with torch.no_grad():
            yield
    except BaseException as error:
        primary = error
        raise
    finally:
        restore_rng(rng)
        for module, mode in modes:
            module.training = mode
        after = tensor_identity(model)
        if set(before) != set(after) or any(not torch.equal(before[k], after[k]) for k in before):
            if primary is None:
                raise RuntimeError('Development evaluation changed model parameters or buffers')
            primary.stage1_cleanup_failure = 'Development evaluation also changed model parameters or buffers'


def build_module(cfg, initializer):
    """Use the existing CVT factories, native two-task loss and optimizer groups."""
    from cross_view_transformer.common import setup_model_module
    from av_rig_design.perception.cvt import NUSCENES_VEHICLE_SHA256

    if sha256(initializer) != NUSCENES_VEHICLE_SHA256:
        raise ValueError('Unverified nuScenes initializer')
    model = OmegaConf.load(PROJECT / 'av_rig_design/cross_view_transformers/config/model/cvt.yaml')
    model['_target_'] = 'av_rig_design.perception.cvt.build_vehicle_lane_cvt'
    model['outputs'] = dict(bev=[0, 1], center=[1, 2])
    native = OmegaConf.create(dict(
        experiment=dict(protocol=cfg['protocol'], vehicle_initialization_checkpoint=str(Path(initializer).resolve())),
        model=model, data=dict(image=dict(h=224, w=400), bev=dict(h=200, w=200,
                              h_meters=100, w_meters=100, offset=0), label_indices=None),
        loss=dict(vehicle_weight=cfg['loss_weights']['vehicle'], lane_weight=cfg['loss_weights']['lane'],
                  vehicle={'_target_': 'cross_view_transformer.losses.BinarySegmentationLoss',
                           'alpha': -1., 'gamma': 2., 'label_indices': None},
                  lane={'_target_': 'av_rig_design.perception.losses.MaskedLaneLoss'}),
        metrics={}, optimizer=cfg['optimizer'], scheduler=cfg['scheduler']))
    OmegaConf.resolve(native)
    module = setup_model_module(native)
    return module, OmegaConf.to_container(native, resolve=True)


def source_identity():
    """Pin executable project code and native configuration, including dirty edits."""
    roots = [PROJECT / 'av_rig_design/perception',
             PROJECT / 'av_rig_design/cross_view_transformers/cross_view_transformer',
             PROJECT / 'av_rig_design/data_collection']
    paths = {p for root in roots for p in root.rglob('*.py')}
    paths.add(PROJECT / 'av_rig_design/cross_view_transformers/config/model/cvt.yaml')
    return {str(p.relative_to(PROJECT)): sha256(p) for p in sorted(paths)}


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=False) if torch.is_tensor(value) else value
            for key, value in batch.items()}


def gradient_norm(parameters):
    terms = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.0


def task_gradient_probe(module, batch):
    """Measure each task with native backward, then restore all model/RNG state.

    Native reentrant activation checkpointing does not support autograd.grad.
    Separate diagnostic forwards avoid changing the real update's BatchNorm
    buffer trajectory. These forwards are not optimizer updates.
    """
    before, rng = tensor_identity(module), rng_state()
    modes = [(child, child.training) for child in module.modules()]
    results = {}
    try:
        for task in ('vehicle', 'lane'):
            module.zero_grad(set_to_none=True)
            module.train()
            prediction = module(batch)
            _, terms = module.loss_func(prediction, batch)
            terms[task].backward()
            results[task] = {}
            for name, prefix in [('shared', 'backbone.cvt.encoder'), ('vehicle', 'backbone.cvt.to_logits'),
                                 ('lane', 'backbone.lane_head')]:
                results[task][name] = gradient_norm(p for key, p in module.named_parameters() if key.startswith(prefix))
            with torch.no_grad():
                for name, value in list(module.named_parameters()) + list(module.named_buffers()):
                    value.copy_(before[name])
            restore_rng(rng)
    finally:
        with torch.no_grad():
            for name, value in list(module.named_parameters()) + list(module.named_buffers()):
                value.copy_(before[name])
        restore_rng(rng)
        module.zero_grad(set_to_none=True)
        for child, mode in modes:
            child.training = mode
    return results


def train_update(module, optimizer, scheduler, batch, clip_norm=5., task_gradients=False, observer=None):
    """One physical batch, two native task losses, one AdamW and OneCycle step.

    Optional diagnostics call ``observer(stage, payload)`` exactly once at each
    of ``forward``, ``backward``, ``postclip`` and ``postupdate``. Payloads are
    detached CPU copies: forward contains prediction/loss/terms; backward and
    postclip contain named gradients (including None); postupdate is the full
    model/optimizer/scheduler/RNG state. The observer must not mutate training
    objects or consume RNG. With observer=None no snapshot work is performed.
    """
    module.train()
    optimizer.zero_grad(set_to_none=True)
    probes = task_gradient_probe(module, batch) if task_gradients else None
    prediction = module(batch)
    loss, terms = module.loss_func(prediction, batch)
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite joint loss')
    diagnostics = dict(loss=float(loss.detach()), losses={k: float(v.detach()) for k, v in terms.items()})
    named = list(module.named_parameters())
    if task_gradients:
        diagnostics['task_gradient_norms'] = probes
    # Observe the actual joint forward; do not add another BN-changing pass.
    if observer is not None:
        observer('forward', _cpu(dict(prediction=prediction, loss=loss, terms=terms)))
    loss.backward()
    for name, parameter in named:
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError('Nonfinite gradient: ' + name)
    if observer is not None:
        observer('backward', _cpu(dict(gradients={name: parameter.grad for name, parameter in named})))
    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), clip_norm, error_if_nonfinite=True)
    diagnostics.update(gradient_norm_before_clip=float(norm), gradient_norm_after_clip=gradient_norm(module.parameters()),
                       clipping_applied=bool(norm > clip_norm), lr=float(optimizer.param_groups[0]['lr']))
    if observer is not None:
        observer('postclip', _cpu(dict(gradients={name: parameter.grad for name, parameter in named})))
    optimizer.step()
    scheduler.step()
    diagnostics['scheduler_step'] = scheduler.last_epoch
    if observer is not None:
        observer('postupdate', full_state_cpu(module, optimizer, scheduler))
    return diagnostics


def optimizer_names(module, optimizer):
    names = {id(parameter): name for name, parameter in module.named_parameters()}
    return [[names[id(parameter)] for parameter in group['params']] for group in optimizer.param_groups]


def save_checkpoint(output, module, optimizer, scheduler, sampler, identity, native, step, validation=None):
    """Commit a full-state bundle after a completed optimizer update, before VAL."""
    epoch, next_batch = divmod(step, identity['configuration']['updates_per_epoch'])
    sampler.set_progress(epoch, next_batch)
    directory = Path(output) / f'checkpoint-{step:08d}'
    directory.mkdir(exist_ok=False)
    (directory / 'INCOMPLETE').write_text('Checkpoint write in progress\n')
    protocol = identity['configuration']['protocol']
    state = dict(schema=1, protocol=protocol, identity=identity,
                 cursor=dict(epoch=epoch, next_batch=next_batch, optimizer_updates=step,
                             sample_presentations=step * identity['configuration']['batch_size']),
                 sampler=sampler.state_dict(), rng=rng_state(), validation=validation,
                 optimizer_parameter_names=optimizer_names(module, optimizer),
                 nonpersistent_buffers={name: value.detach().cpu().clone()
                                        for name, value in module.named_buffers() if name not in module.state_dict()},
                 amp_scaler=None)
    payload = dict(state_dict=module.state_dict(), hyper_parameters=native, global_step=step, epoch=epoch,
                   optimizer_states=[optimizer.state_dict()], lr_schedulers=[scheduler.state_dict()], stage1_bc=state)
    temporary = directory / 'training.pt.tmp'
    torch.save(payload, temporary)
    temporary.replace(directory / 'training.pt')
    receipt = dict(schema=1, protocol=protocol, global_step=step, sha256={'training.pt': sha256(directory / 'training.pt')})
    write_json(directory / 'checkpoint.json', receipt)
    # Deserialize and verify immediately; a receipt alone is not proof of restore.
    check = read_checkpoint(directory)
    if check['global_step'] != step or check['stage1_bc']['identity'] != identity:
        raise ValueError('Checkpoint round-trip identity differs')
    (directory / 'INCOMPLETE').unlink()
    return directory


def read_checkpoint(directory):
    directory = Path(directory)
    receipt = json.loads((directory / 'checkpoint.json').read_text())
    if receipt.get('protocol') not in LOSS_WEIGHTS or set(receipt.get('sha256', {})) != {'training.pt'}:
        raise ValueError('Invalid B+C paired receipt')
    if sha256(directory / 'training.pt') != receipt['sha256']['training.pt']:
        raise ValueError('Checkpoint payload hash mismatch')
    saved = torch.load(directory / 'training.pt', map_location='cpu')
    state = saved.get('stage1_bc', {})
    cfg = state.get('identity', {}).get('configuration', {})
    if (state.get('protocol') != receipt['protocol'] or cfg.get('protocol') != receipt['protocol']
            or cfg.get('loss_weights') != LOSS_WEIGHTS[receipt['protocol']]):
        raise ValueError('Checkpoint protocol differs from its receipt or configuration')
    return saved


def restore_checkpoint(directory, module, optimizer, scheduler, sampler, identity):
    """Reject changed source/data/config before loading full optimizer and RNG state."""
    if 'numerical_backend' in identity and identity['numerical_backend'] != numerical_backend():
        raise ValueError('Numerical execution settings differ from checkpoint admission')
    if (Path(directory) / 'INCOMPLETE').exists():
        raise ValueError('Incomplete checkpoint cannot be restored')
    saved = read_checkpoint(directory)
    state = saved['stage1_bc']
    step = saved['global_step']
    epoch, batch = divmod(step, identity['configuration']['updates_per_epoch'])
    expected = dict(epoch=epoch, next_batch=batch, optimizer_updates=step,
                    sample_presentations=step * identity['configuration']['batch_size'])
    if (state['schema'] != 1 or state['protocol'] != identity['configuration']['protocol'] or state['identity'] != identity
            or state['cursor'] != expected or saved['epoch'] != epoch
            or not 0 <= step <= identity['configuration']['total_updates']
            or state['optimizer_parameter_names'] != optimizer_names(module, optimizer)):
        raise ValueError('Checkpoint source/dataset/configuration/cursor identity differs')
    if (saved['lr_schedulers'][0]['last_epoch'] != step
            or saved['lr_schedulers'][0]['total_steps'] != identity['configuration']['total_updates']):
        raise ValueError('Scheduler counter or horizon differs')
    if state['sampler']['epoch'] != epoch or state['sampler']['next_batch'] != batch:
        raise ValueError('Sampler cursor differs from completed optimizer updates')
    expected_sampler = sampler.state_dict()
    if set(state['sampler']) != set(expected_sampler) or any(state['sampler'][key] != expected_sampler[key]
            for key in expected_sampler if key not in ('epoch', 'next_batch')):
        raise ValueError('Sampler immutable identity differs')
    if state['rng']['cuda'] is not None and (not torch.cuda.is_available()
            or len(state['rng']['cuda']) != torch.cuda.device_count()):
        raise ValueError('CUDA RNG topology differs from checkpoint')
    old_schedule, new_schedule = saved['lr_schedulers'][0], scheduler.state_dict()
    dynamic = {'last_epoch', '_step_count', '_last_lr'}
    if not compare_states({k: v for k, v in old_schedule.items() if k not in dynamic},
                          {k: v for k, v in new_schedule.items() if k not in dynamic})['equivalent']:
        raise ValueError('Scheduler mathematical configuration differs')
    old_groups, new_groups = saved['optimizer_states'][0]['param_groups'], optimizer.state_dict()['param_groups']
    if len(old_groups) != len(new_groups) or any(
            {k: v for k, v in old.items() if k != 'lr'} != {k: v for k, v in new.items() if k != 'lr'}
            for old, new in zip(old_groups, new_groups)):
        raise ValueError('Optimizer parameter groups or mathematical options differ')
    # Validate every serialized number before changing any live model/optimizer state.
    for value in saved['state_dict'].values():
        if not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError('Checkpoint model state is nonfinite or not a tensor')
    for slot in saved['optimizer_states'][0]['state'].values():
        if int(slot['step']) != step or any(torch.is_tensor(value) and not torch.isfinite(value).all() for value in slot.values()):
            raise ValueError('Checkpoint optimizer state or update counter differs')
    module.load_state_dict(saved['state_dict'], strict=True)
    buffers = dict(module.named_buffers())
    expected_buffers = {name for name in buffers if name not in module.state_dict()}
    if set(state['nonpersistent_buffers']) != expected_buffers:
        raise ValueError('Nonpersistent buffer inventory differs')
    with torch.no_grad():
        for name, value in state['nonpersistent_buffers'].items():
            buffers[name].copy_(value)
    optimizer.load_state_dict(saved['optimizer_states'][0])
    scheduler.load_state_dict(saved['lr_schedulers'][0])
    sampler.load_state_dict(state['sampler'])
    restore_rng(state['rng'])
    return step, state.get('validation')


def verify_checkpoint(directory, identity=None):
    """Verify a completed payload and its full-state accounting without fitting."""
    if (Path(directory) / 'INCOMPLETE').exists():
        raise ValueError('Incomplete checkpoint cannot be verified as complete')
    saved = read_checkpoint(directory)
    state = saved['stage1_bc']
    if identity is not None and state['identity'] != identity:
        raise ValueError('Checkpoint identity differs')
    cfg = state['identity']['configuration']
    validate_config(cfg)
    if state['protocol'] != cfg['protocol']:
        raise ValueError('Checkpoint protocol differs from its configuration')
    step = saved['global_step']
    epoch, batch = divmod(step, cfg['updates_per_epoch'])
    if state['cursor'] != dict(epoch=epoch, next_batch=batch, optimizer_updates=step,
                               sample_presentations=step * cfg['batch_size']):
        raise ValueError('Checkpoint cursor accounting differs')
    if saved['lr_schedulers'][0]['last_epoch'] != step or saved['lr_schedulers'][0]['total_steps'] != 75000:
        raise ValueError('Checkpoint scheduler accounting differs')
    if any(not torch.isfinite(value).all() for value in saved['state_dict'].values()):
        raise ValueError('Checkpoint contains nonfinite model state')
    for slot in saved['optimizer_states'][0]['state'].values():
        if int(slot['step']) != step or any(torch.is_tensor(value) and not torch.isfinite(value).all() for value in slot.values()):
            raise ValueError('Checkpoint optimizer accounting differs')
    return saved


def _counts(prediction, target, valid):
    positive = prediction.sigmoid() >= .4
    target = target.bool()
    return dict(tp=int((positive & target & valid).sum()), fp=int((positive & ~target & valid).sum()),
                fn=int((~positive & target & valid).sum()), predicted=int((positive & valid).sum()),
                target=int((target & valid).sum()), known=int(valid.sum()))


def _scores(counts):
    tp, fp, fn = (counts[key] for key in ('tp', 'fp', 'fn'))
    return dict(counts, iou=tp / max(tp + fp + fn, 1), precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1), positive_fraction=counts['predicted'] / max(counts['known'], 1),
                all_positive_iou=counts['target'] / max(counts['known'], 1))


def evaluate(module, dataset, device, output, step):
    """Fixed subsets at all six counts; pooled foreground scores never feed TRAIN."""
    cohort = getattr(dataset, 'identity', None)
    result = dict(step=step, threshold=.4, aggregation='pooled_foreground_counts_per_camera_count',
                  split=(cohort or {}).get('split_label', 'native_B_development_validation'),
                  scenes=len(dataset), per_camera_count={}, evaluation_cohort_identity=cohort,
                  visible_vehicle_recall='unavailable: no verified instance visibility contract')
    with frozen_evaluation(module):
        for cameras in range(1, 7):
            totals = {task: dict(tp=0, fp=0, fn=0, predicted=0, target=0, known=0) for task in ('vehicle', 'lane')}
            losses = dict(vehicle=0., lane=0.)
            hashes, density, lane_baselines = [], [], []
            response_predictions, response_targets = [], []
            for index in range(len(dataset)):
                batch = move_batch(default_collate([dataset[(index, 0, cameras)]]), device)
                prediction = module(batch)
                _, terms = module.loss_func(prediction, batch)
                for task, pred, target, valid in (
                    ('vehicle', prediction['bev'], batch['bev'], torch.ones_like(batch['bev'], dtype=torch.bool)),
                    ('lane', prediction['lane'], batch['lane_bev'], batch['lane_valid'].bool())):
                    counts = _counts(pred, target, valid)
                    for key, value in counts.items():
                        totals[task][key] += value
                    losses[task] += float(terms[task])
                    if task == 'lane':
                        lane_baselines.append(counts['target'] / max(counts['known'], 1))
                mask = (prediction['bev'].sigmoid() >= .4).cpu().numpy()
                hashes.append(hashlib.sha256(mask.tobytes()).hexdigest())
                density.append(int(mask.sum()))
                if index < 16:
                    response_predictions.append(mask[0, 0])
                    response_targets.append(batch['bev'][0, 0].bool().cpu().numpy())
                if index < 3 and cameras in (1, 6):
                    # Compact reproducible visual: first selected RGB and aligned BEV target/prediction.
                    from PIL import Image, ImageDraw
                    rgb = (batch['image'][0, 0].detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype('uint8')
                    panel = Image.new('RGB', (1400, 244))
                    panel.paste(Image.fromarray(rgb), (0, 0))
                    pictures = [(400, batch['bev'][0, 0].cpu().numpy(), 'Vehicle target'),
                                (600, mask[0, 0], 'Vehicle prediction'),
                                (800, batch['lane_bev'][0, 0].cpu().numpy(), 'Lane target'),
                                (1000, (prediction['lane'][0, 0].sigmoid() >= .4).cpu().numpy(), 'Lane prediction'),
                                (1200, batch['lane_valid'][0, 0].cpu().numpy(), 'Lane valid support')]
                    draw = ImageDraw.Draw(panel)
                    draw.text((0, 225), 'First selected RGB (not a BEV projection)', fill='white')
                    for x, value, label in pictures:
                        panel.paste(Image.fromarray((value * 255).astype('uint8')).convert('RGB'), (x, 0))
                        draw.text((x, 225), label, fill='white')
                    panel.save(Path(output) / f'validation-{step:08d}-k{cameras}-scene{index:04d}.png')
            result['per_camera_count'][str(cameras)] = dict(
                vehicle=_scores(totals['vehicle']), lane=_scores(totals['lane']),
                task_losses={task: value / len(dataset) for task, value in losses.items()},
                distinct_vehicle_prediction_masks=len(set(hashes)), vehicle_prediction_hashes=hashes,
                vehicle_positive_cells=density, mean_per_scene_all_positive_lane_iou=float(np.mean(lane_baselines)))
            def mask_iou(prediction, target):
                return int((prediction & target).sum()) / max(int((prediction | target).sum()), 1)
            matched = [mask_iou(p, t) for p, t in zip(response_predictions, response_targets)]
            shuffled = [mask_iou(p, response_targets[(i + 1) % len(response_targets)])
                        for i, p in enumerate(response_predictions)]
            result['per_camera_count'][str(cameras)]['localization_diagnostic'] = dict(
                scenes=len(matched), mean_matched_iou=float(np.mean(matched)),
                mean_adjacent_target_iou=float(np.mean(shuffled)),
                matched_minus_adjacent=float(np.mean(matched) - np.mean(shuffled)),
                limitation='Fixed first16 validation observations; layouts and rigs can both differ. '
                           'This is an observational shortcut diagnostic, not causal image sensitivity.')
    result['state_unchanged'] = True
    write_json(Path(output) / f'validation-step-{step:08d}.json', result)
    return result


def make_loader(dataset, sampler, workers, seed):
    # A separate generator prevents worker startup/prefetch from perturbing model RNG.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=workers, generator=generator,
                      pin_memory=False, persistent_workers=False)


def run_training(args, cfg):
    from cross_view_transformer.data.stage1_bc import BCTrainDataset, CameraBatchSampler, NativeValidationDataset
    from av_rig_design.perception.cvt import NUSCENES_VEHICLE_SHA256

    if sha256(args.initializer) != NUSCENES_VEHICLE_SHA256:
        raise ValueError('Production admission requires the pinned nuScenes initializer')
    train = BCTrainDataset(args.b_root, args.c_root, verify_payloads=True)
    validation = NativeValidationDataset(args.val_root, expected_manifest_sha256=getattr(args, 'val_manifest_sha256', None))
    native_decode = train.qualify_decoding()
    identity = dict(configuration=cfg, source_sha256=source_identity(),
                    datasets=dict(train=train.identity, validation=validation.identity), initializer_sha256=sha256(args.initializer),
                    numerical_backend=numerical_backend())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Run not completed\n')
    write_json(output / 'identity.json', identity)
    if args.admit_only:
        write_json(output / 'admission.json', dict(status='admitted_without_training', identity=identity,
                                                  native_decode=native_decode))
        return
    step, latest_validation = 0, None
    try:
        device = torch.device(args.device)
        seed_all(cfg['seed'])
        module, native = build_module(cfg, args.initializer)
        module.to(device)
        optimizers, schedulers = module.configure_optimizers()
        optimizer, scheduler = optimizers[0], schedulers[0]['scheduler']
        sampler = CameraBatchSampler(seed=cfg['seed'])
        if args.resume:
            step, latest_validation = restore_checkpoint(args.resume, module, optimizer, scheduler, sampler, identity)
        stop = cfg['total_updates'] if args.stop_after_updates is None else args.stop_after_updates
        if not step < stop <= cfg['total_updates']:
            raise ValueError('Bounded stop must be after restored step and no later than 75000')
        latest_validation = evaluate(module, validation, device, output, step)
        while step < stop:
            epoch, next_batch = divmod(step, cfg['updates_per_epoch'])
            train.verify_identity()
            sampler.set_progress(epoch, next_batch)
            loader = make_loader(train, sampler, cfg['num_workers'], cfg['seed'] + epoch)
            for batch in loader:
                started = time.monotonic()
                batch = move_batch(batch, device)
                if batch['image'].shape[0] != 16:
                    raise ValueError('Every production update requires physical batch16')
                diagnostics = train_update(module, optimizer, scheduler, batch, cfg['gradient_clip_norm'],
                                           task_gradients=step == 0)
                step += 1
                diagnostics.update(step=step, epoch=epoch, sample_presentations=step * 16,
                                   camera_count=batch['image'].shape[1], seconds=time.monotonic() - started)
                for name in ('sample_id', 'source_dataset', 'sample_sha256'):
                    diagnostics[name] = batch[name]
                for name in ('global_index', 'local_index', 'selected_camera_indices', 'scene_seed'):
                    diagnostics[name] = batch[name].detach().cpu().tolist()
                append_json(output / 'updates.jsonl', diagnostics)
                boundary = step % cfg['updates_per_epoch'] == 0
                if boundary or step % cfg['checkpoint_every_updates'] == 0 or step == stop:
                    checkpoint = save_checkpoint(output, module, optimizer, scheduler, sampler, identity, native,
                                                 step, latest_validation)
                    if boundary:
                        latest_validation = evaluate(module, validation, device, output, step)
                if step == stop:
                    break
        result = dict(status='completed' if step == cfg['total_updates'] else 'completed_bounded_segment',
                      step=step, global_step=step, completed_epochs=step // cfg['updates_per_epoch'], sample_presentations=step * 16,
                      checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint / 'training.pt'),
                      validation_step=latest_validation['step'])
        validation_path = output / f"validation-step-{latest_validation['step']:08d}.json"
        result['validation_sha256'] = sha256(validation_path)
        write_json(output / 'completion.json', result)
        (output / 'INCOMPLETE').unlink()
        print(json.dumps(result, indent=2))
    except BaseException as error:
        write_json(output / 'failure.json', dict(type=type(error).__name__, message=str(error), completed_updates=step,
                                                cleanup_failure=getattr(error, 'stage1_cleanup_failure', None)))
        raise


def run_preflight(args, cfg):
    """Real B-prefix GPU qualification is separately labeled, never a 30k donor."""
    from cross_view_transformer.data.carla_dataset import CarlaManifestDataset

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Diagnostic in progress\n')
    result = dict(kind='real_data_physical_batch16_diagnostic', production_admitted=False,
                  configuration=cfg, max_lr_probe=args.preflight_max_lr, updates=[], device=args.device)
    result['numerical_backend'] = numerical_backend()
    try:
        dataset = CarlaManifestDataset(args.preflight_root, load_lane_targets=True)
        if dataset.status != 'complete' or dataset.split != 'train' or dataset.format_version != 3:
            raise ValueError('Real-data diagnostic requires a complete native TRAIN manifest')
        if len(dataset) < 16:
            raise ValueError('Preflight requires 16 distinct real records')
        result['manifest_sha256'] = dataset.manifest_sha256
        result['source_sha256'] = source_identity()
        result['initializer_sha256'] = sha256(args.initializer)
        seed_all(cfg['seed'])
        module, native = build_module(cfg, args.initializer)
        device = torch.device(args.device)
        module.to(device)
        result['normal_batchnorm_modules'] = sum(isinstance(child, torch.nn.modules.batchnorm._BatchNorm)
                                                  for child in module.modules())
        optimizers, schedulers = module.configure_optimizers()
        optimizer, scheduler = optimizers[0], schedulers[0]['scheduler']
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for update in range(args.preflight_updates):
            indices = [(update * 16 + i) % len(dataset) for i in range(16)]
            records = [dataset.samples[i] for i in indices]
            for record in records:
                path = dataset.root / record['path']
                if path.resolve().is_relative_to(dataset.root.resolve()) is False or sha256(path) != record['sha256']:
                    raise ValueError('Preflight real-data payload checksum differs')
            samples = [dataset[i] for i in indices]
            if any(sample['image'].shape[0] != 6 for sample in samples):
                raise ValueError('Worst-case preflight requires six recorded views')
            for sample in samples:
                for key in ('image', 'intrinsics', 'extrinsics'):
                    sample[key] = sample[key][:args.preflight_camera_count]
            batch = move_batch(default_collate(samples), device)
            input_hashes = {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                            for key, value in batch.items() if torch.is_tensor(value)}
            if args.preflight_max_lr:
                for group in optimizer.param_groups:
                    group['lr'] = .004
            before_bn = {name: int(value) for name, value in module.named_buffers() if name.endswith('num_batches_tracked')}
            row = train_update(module, optimizer, scheduler, batch, task_gradients=update == 0)
            row.update(physical_batch=16, cameras=args.preflight_camera_count, update=update + 1)
            row['sample_ids'] = [record['sample_id'] for record in records]
            row['payload_sha256'] = [record['sha256'] for record in records]
            row['batch_tensor_sha256'] = input_hashes
            row['batchnorm_counter_increments'] = {name: int(value) - before_bn[name]
                                                   for name, value in module.named_buffers() if name in before_bn}
            if any(not torch.isfinite(value).all() for value in module.state_dict().values()):
                raise FloatingPointError('Optimizer produced nonfinite model state')
            if device.type == 'cuda':
                torch.cuda.synchronize()
                row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            result['updates'].append(row)
            write_json(output / 'preflight.json', result)
            if args.preflight_recovery and update == 0:
                from cross_view_transformer.data.stage1_bc import CameraBatchSampler
                identity = dict(configuration=cfg, source_sha256=source_identity(),
                                datasets=dict(kind='diagnostic_prefix_only', manifest_sha256=dataset.manifest_sha256),
                                initializer_sha256=sha256(args.initializer), production_admitted=False,
                                numerical_backend=numerical_backend())
                checkpoint = save_checkpoint(output, module, optimizer, scheduler, CameraBatchSampler(),
                                             identity, native, 1)
                expected_at_checkpoint = full_state_cpu(module, optimizer, scheduler)
        if args.preflight_recovery:
            if args.preflight_max_lr:
                raise ValueError('Recovery qualification and forced maximum-LR probe are separate diagnostics')
            expected = full_state_cpu(module, optimizer, scheduler)
            # Release the first CUDA model before reconstructing the second one.
            del batch, samples, module, optimizer, scheduler, optimizers, schedulers
            import gc
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            module, _ = build_module(cfg, args.initializer)
            module.to(device)
            optimizers, schedulers = module.configure_optimizers()
            optimizer, scheduler = optimizers[0], schedulers[0]['scheduler']
            restore_checkpoint(checkpoint, module, optimizer, scheduler, CameraBatchSampler(), identity)
            result['restore_before_update'] = compare_states(expected_at_checkpoint, full_state_cpu(module, optimizer, scheduler))
            write_json(output / 'preflight.json', result)
            if not result['restore_before_update']['equivalent']:
                raise RuntimeError('Checkpoint state differs immediately after native GPU restoration')
            result['resumed_updates'] = []
            for update in range(1, args.preflight_updates):
                samples = [dataset[(update * 16 + i) % len(dataset)] for i in range(16)]
                for sample in samples:
                    for key in ('image', 'intrinsics', 'extrinsics'):
                        sample[key] = sample[key][:args.preflight_camera_count]
                batch = move_batch(default_collate(samples), device)
                actual_hashes = {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                                 for key, value in batch.items() if torch.is_tensor(value)}
                if actual_hashes != result['updates'][update]['batch_tensor_sha256']:
                    raise RuntimeError('Restored physical batch differs from uninterrupted input')
                row = train_update(module, optimizer, scheduler, batch)
                result['resumed_updates'].append(row)
                write_json(output / 'preflight.json', result)
            result['recovery'] = compare_states(expected, full_state_cpu(module, optimizer, scheduler),
                                                 atol=1.e-6 if device.type == 'cuda' else 0.,
                                                 rtol=1.e-5 if device.type == 'cuda' else 0.)
            parameter_names = {name for name, _ in module.named_parameters()}
            result['recovery']['difference_groups'] = difference_groups(result['recovery'], parameter_names)
            result['recovery'].update(checkpoint_sha256=sha256(checkpoint / 'training.pt'),
                                      resumed_from_update=1, final_update=args.preflight_updates)
            if args.preflight_recovery_control:
                # A same-object replay separates reconstruction from kernel nondeterminism.
                restored_trajectory = full_state_cpu(module, optimizer, scheduler)
                restore_checkpoint(checkpoint, module, optimizer, scheduler, CameraBatchSampler(), identity)
                result['control_restore_before_update'] = compare_states(
                    expected_at_checkpoint, full_state_cpu(module, optimizer, scheduler))
                if not result['control_restore_before_update']['equivalent']:
                    raise RuntimeError('Same-object restore changed checkpoint state')
                result['control_updates'] = []
                for update in range(1, args.preflight_updates):
                    samples = [dataset[(update * 16 + i) % len(dataset)] for i in range(16)]
                    for sample in samples:
                        for key in ('image', 'intrinsics', 'extrinsics'):
                            sample[key] = sample[key][:args.preflight_camera_count]
                    batch = move_batch(default_collate(samples), device)
                    actual_hashes = {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                                     for key, value in batch.items() if torch.is_tensor(value)}
                    if actual_hashes != result['updates'][update]['batch_tensor_sha256']:
                        raise RuntimeError('Same-object replay input differs')
                    result['control_updates'].append(train_update(module, optimizer, scheduler, batch))
                control_state = full_state_cpu(module, optimizer, scheduler)
                result['same_object_repeat'] = compare_states(restored_trajectory, control_state,
                                                             atol=1.e-6 if device.type == 'cuda' else 0.,
                                                             rtol=1.e-5 if device.type == 'cuda' else 0.)
                result['same_object_repeat']['difference_groups'] = difference_groups(
                    result['same_object_repeat'], parameter_names)
                result['control_vs_uninterrupted'] = compare_states(expected, control_state,
                                                                    atol=1.e-6 if device.type == 'cuda' else 0.,
                                                                    rtol=1.e-5 if device.type == 'cuda' else 0.)
                result['control_vs_uninterrupted']['difference_groups'] = difference_groups(
                    result['control_vs_uninterrupted'], parameter_names)
            require_replay_checks(result, args.preflight_recovery_control)
        result['status'] = 'passed'
        write_json(output / 'preflight.json', result)
        (output / 'INCOMPLETE').unlink()
    except BaseException as error:
        result.update(status='failed', failure_type=type(error).__name__, failure=str(error))
        if torch.cuda.is_initialized():
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(output / 'preflight.json', result)
        raise


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return deepcopy(value)


def full_state_cpu(module, optimizer, scheduler):
    """Capture model including nonpersistent buffers, optimizer, schedule and RNG."""
    return dict(model=tensor_identity(module), optimizer=_cpu(optimizer.state_dict()),
                scheduler=_cpu(scheduler.state_dict()), rng=_cpu(rng_state()))


def compare_states(first, second, atol=0., rtol=0.):
    """Report actual maximum tensor difference and strict nonfloating-state equality."""
    result = dict(equivalent=True, bit_exact=True, maximum_absolute_difference=0., atol=atol, rtol=rtol,
                  mismatched_paths=[], tensor_differences={})

    def visit(a, b, path):
        equal = True
        if torch.is_tensor(a):
            equal = torch.is_tensor(b) and a.shape == b.shape and a.dtype == b.dtype
            if equal:
                exact = torch.equal(a, b)
                result['bit_exact'] &= exact
                if a.is_floating_point():
                    difference = float((a - b).abs().max()) if a.numel() else 0.
                    result['maximum_absolute_difference'] = max(result['maximum_absolute_difference'], difference)
                    equal = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
                    if not exact:
                        result['tensor_differences'][path] = dict(maximum_absolute_difference=difference,
                                                               reference_maximum_absolute=float(a.abs().max()),
                                                               within_tolerance=equal)
                else:
                    equal = exact
        elif isinstance(a, np.ndarray):
            equal = isinstance(b, np.ndarray) and np.array_equal(a, b)
        elif isinstance(a, dict):
            equal = isinstance(b, dict) and set(a) == set(b)
            if equal:
                for key in a:
                    visit(a[key], b[key], path + '.' + str(key))
        elif isinstance(a, (list, tuple)):
            equal = type(a) is type(b) and len(a) == len(b)
            if equal:
                for i, (left, right) in enumerate(zip(a, b)):
                    visit(left, right, path + '.' + str(i))
        elif callable(a):
            # Older PyTorch stores OneCycle's bound annealing method in its state.
            # The mathematical function must match; Python object addresses cannot.
            equal = callable(b) and (a.__module__, a.__qualname__) == (b.__module__, b.__qualname__)
        else:
            equal = a == b
        if not equal:
            result['equivalent'] = result['bit_exact'] = False
            result['mismatched_paths'].append(path)
    visit(first, second, 'state')
    return result


def difference_groups(comparison, parameter_names):
    """Separate parameter drift from large-scale BN statistics and optimizer moments."""
    groups = {key: dict(maximum_absolute_difference=0., worst_tensor=None, reference_maximum_absolute=0.)
              for key in ('parameters', 'buffers', 'optimizer', 'other')}
    for path, detail in comparison['tensor_differences'].items():
        if path.startswith('state.model.'):
            group = 'parameters' if path[len('state.model.'):] in parameter_names else 'buffers'
        elif path.startswith('state.optimizer.'):
            group = 'optimizer'
        else:
            group = 'other'
        if detail['maximum_absolute_difference'] > groups[group]['maximum_absolute_difference']:
            groups[group] = dict(maximum_absolute_difference=detail['maximum_absolute_difference'],
                                 worst_tensor=path, reference_maximum_absolute=detail['reference_maximum_absolute'])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--b-root')
    parser.add_argument('--c-root')
    parser.add_argument('--val-root')
    parser.add_argument('--val-manifest-sha256')
    parser.add_argument('--initializer', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resume')
    parser.add_argument('--stop-after-updates', type=int)
    parser.add_argument('--admit-only', action='store_true')
    parser.add_argument('--preflight-root')
    parser.add_argument('--preflight-updates', type=int, default=3)
    parser.add_argument('--preflight-max-lr', action='store_true')
    parser.add_argument('--preflight-camera-count', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--preflight-recovery', action='store_true')
    parser.add_argument('--preflight-recovery-control', action='store_true')
    args = parser.parse_args()
    cfg = load_configuration(args.config)
    if args.preflight_root:
        if not 1 <= args.preflight_updates <= 6:
            parser.error('Preflight allows one to six physical updates')
        if args.preflight_recovery and (args.preflight_updates < 3 or args.preflight_max_lr):
            parser.error('Recovery requires at least three updates and the unchanged OneCycle LR')
        if args.preflight_recovery_control and not args.preflight_recovery:
            parser.error('Same-object replay control requires --preflight-recovery')
        run_preflight(args, cfg)
    else:
        if not all((args.b_root, args.c_root, args.val_root)):
            parser.error('Production admission requires --b-root, --c-root and --val-root')
        run_training(args, cfg)


if __name__ == '__main__':
    main()
