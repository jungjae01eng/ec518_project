"""Bounded B+C hardware and fresh-process recovery qualification.

This diagnostic reuses the production model, losses, optimizer and checkpoint
implementation. Its stress batches are explicitly balanced B/C six-view inputs;
its recovery batches follow the unchanged production sampler and loader.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import uuid

import torch
from torch.utils.data._utils.collate import default_collate

from av_rig_design.perception import stage1_training as train
from cross_view_transformer.data.stage1_bc import BCTrainDataset, CameraBatchSampler


ATOL = 1.e-6
RTOL = 1.e-5


def tensor_hashes(batch):
    """Hash exact decoded inputs/targets without consuming any random stream."""
    return {key: hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for key, value in batch.items() if torch.is_tensor(value)}


def finite_state(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_state(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_state(item) for item in value)
    return True


def save_state(output, name, module, optimizer, scheduler):
    """Persist an independently hashed comparison state, including every RNG."""
    path = Path(output) / (name + '.pt')
    torch.save(train.full_state_cpu(module, optimizer, scheduler), path)
    return dict(path=path.name, sha256=train.sha256(path))


def read_state(directory, receipt):
    path = Path(directory) / receipt['path']
    if Path(receipt['path']).name != receipt['path'] or train.sha256(path) != receipt['sha256']:
        raise ValueError('Qualification state payload hash/path differs')
    return torch.load(path, map_location='cpu')


def _prediction_distribution(prediction):
    probability = prediction['bev'].detach().sigmoid()
    return dict(minimum=float(probability.min()), maximum=float(probability.max()),
                mean=float(probability.mean()), foreground_cells=int((probability >= .4).sum()),
                cells=probability.numel(), threshold=.4)


def host_available_memory():
    """Report Linux available RAM without launching monitoring processes."""
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return None


def measured_update(module, optimizer, scheduler, batch, device, task_gradients=False):
    """Observe the actual training forward, without an extra BN-changing pass."""
    observed = {}
    handle = module.register_forward_hook(lambda _module, _inputs, prediction:
                                          observed.update(_prediction_distribution(prediction)))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.monotonic()
    try:
        row = train.train_update(module, optimizer, scheduler, batch, task_gradients=task_gradients)
    finally:
        handle.remove()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    row.update(seconds=elapsed, samples_per_second=16 / elapsed,
               vehicle_prediction=observed, host_available_bytes=host_available_memory(), host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
               optimizer_state_finite=finite_state(optimizer.state_dict()),
               optimizer_step_counts=sorted({int(slot['step']) for slot in optimizer.state.values() if 'step' in slot}),
               model_state_finite=finite_state(train.tensor_identity(module)),
               joint_gradient_norms={name: train.gradient_norm(p for key, p in module.named_parameters() if key.startswith(prefix))
                                     for name, prefix in [('shared', 'backbone.cvt.encoder'),
                                                          ('vehicle', 'backbone.cvt.to_logits'), ('lane', 'backbone.lane_head')]})
    if not row['optimizer_state_finite'] or not row['model_state_finite']:
        raise FloatingPointError('Nonfinite model or optimizer after qualification update')
    if device.type == 'cuda':
        row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return row


def _stress_batches(dataset, updates):
    # This separately labeled capacity probe does not replace production sampling.
    for update in range(updates):
        indices = [index for i in range(8) for index in (update * 8 + i, 25000 + update * 8 + i)]
        yield default_collate([dataset[index, 0, 6] for index in indices])


def execute_phase(args, cfg, dataset, identity, build_module=train.build_module):
    """Run one process phase; explicit injection is used only by CPU fixtures."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Qualification phase has not completed\n')
    result = dict(status='running', kind='bc30k_hardware_recovery_qualification', phase=args.phase,
                  identity=identity, process_id=os.getpid(), process_token=uuid.uuid4().hex,
                  device=args.device, max_lr_probe=bool(args.max_lr), updates=[],
                  criterion=dict(atol=ATOL if args.device == 'cuda' else 0.,
                                 rtol=RTOL if args.device == 'cuda' else 0.,
                                 immediate_restore='bit_exact', discrete_and_rng='exact'))
    try:
        train.seed_all(cfg['seed'])
        device = torch.device(args.device)
        module, native = build_module(cfg, args.initializer)
        module.to(device)
        optimizers, schedulers = module.configure_optimizers()
        optimizer, scheduler = optimizers[0], schedulers[0]['scheduler']
        sampler = CameraBatchSampler(seed=cfg['seed'])
        start = 0
        if args.phase == 'resume':
            start, _ = train.restore_checkpoint(args.resume, module, optimizer, scheduler, sampler, identity)
            if start != 1:
                raise ValueError('Bounded recovery must restore the committed first update')
        result['initial_state'] = save_state(output, 'initial-state', module, optimizer, scheduler)
        result['initial_sampler'] = sampler.state_dict()
        result['initial_step'] = start
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            result['gpu'] = dict(name=torch.cuda.get_device_name(device),
                                 memory_bytes=torch.cuda.get_device_properties(device).total_memory)
        if args.phase == 'stress':
            batches = _stress_batches(dataset, args.updates)
        else:
            batches = train.make_loader(dataset, sampler, cfg['num_workers'], cfg['seed'])
        stop = 1 if args.phase == 'split' else args.updates
        for step, cpu_batch in enumerate(batches, start=start + 1):
            if step > stop:
                break
            batch = train.move_batch(cpu_batch, device)
            if batch['image'].shape[0] != 16:
                raise ValueError('Qualification requires physical batch16')
            hashes = tensor_hashes(batch)
            if args.max_lr:
                for group in optimizer.param_groups:
                    group['lr'] = .004
            row = measured_update(module, optimizer, scheduler, batch, device,
                                  task_gradients=args.phase == 'stress' or step == 1)
            row.update(step=step, sample_presentations=step * 16, physical_batch=16,
                       cameras=int(batch['image'].shape[1]), batch_tensor_sha256=hashes,
                       sample_ids=list(batch['sample_id']), source_datasets=list(batch['source_dataset']),
                       payload_sha256=list(batch['sample_sha256']), global_indices=batch['global_index'].cpu().tolist(),
                       selected_camera_indices=batch['selected_camera_indices'].cpu().tolist())
            if row['optimizer_step_counts'] != [step] or row['scheduler_step'] != step:
                raise ValueError('Optimizer and scheduler counters differ from committed updates')
            result['updates'].append(row)
            if args.phase != 'stress':
                sampler.set_progress(*divmod(step, cfg['updates_per_epoch']))
                if step == 1 or step == stop:
                    checkpoint = train.save_checkpoint(output, module, optimizer, scheduler, sampler,
                                                       identity, native, step)
                    train.verify_checkpoint(checkpoint, identity)
                    row['checkpoint'] = str(checkpoint.resolve())
                    if step == 1:
                        result['boundary_state'] = save_state(output, 'boundary-state', module, optimizer, scheduler)
            train.write_json(output / 'phase.json', result)
            if step == stop:
                break
        if len(result['updates']) != stop - start or scheduler.last_epoch != stop:
            raise ValueError('Bounded phase did not execute its exact optimizer/scheduler budget')
        result.update(status='passed', final_step=stop, sample_presentations=stop * 16,
                      final_sampler=sampler.state_dict(),
                      final_state=save_state(output, 'final-state', module, optimizer, scheduler))
        if args.phase != 'stress':
            result['latest_checkpoint'] = str(checkpoint.resolve())
        train.write_json(output / 'phase.json', result)
        (output / 'INCOMPLETE').unlink()
        return result
    except BaseException as error:
        result.update(status='failed', failure_type=type(error).__name__, failure=str(error))
        train.write_json(output / 'phase.json', result)
        raise


def compare_phases(reference, split, resumed, output):
    """Fail closed unless separate processes replay identical consumed batches."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Fresh-process comparison has not passed\n')
    result = dict(status='running', criterion=dict(atol=ATOL, rtol=RTOL))
    try:
        directories = [Path(reference), Path(split), Path(resumed)]
        receipts = [json.loads((directory / 'phase.json').read_text()) for directory in directories]
        first, middle, last = receipts
        if any((directory / 'INCOMPLETE').exists() or receipt['status'] != 'passed'
               for directory, receipt in zip(directories, receipts)):
            raise ValueError('Cannot compare incomplete qualification phases')
        if [item['phase'] for item in receipts] != ['reference', 'split', 'resume']:
            raise ValueError('Expected reference, split and fresh resume phases')
        if len({item['process_token'] for item in receipts}) != 3 or len({item['process_id'] for item in receipts}) != 3:
            raise ValueError('Recovery must run in three separate processes')
        if any(item['identity'] != first['identity'] or item['device'] != first['device'] for item in receipts):
            raise ValueError('Qualification source/data/configuration/runtime identity differs')
        if first['final_step'] < 3 or middle['final_step'] != 1 or last['initial_step'] != 1 or last['final_step'] != first['final_step']:
            raise ValueError('Qualification update boundaries differ')
        if first['initial_sampler'] != middle['initial_sampler'] or middle['final_sampler'] != last['initial_sampler'] or first['final_sampler'] != last['final_sampler']:
            raise ValueError('Consumed batch cursors differ')
        atol, rtol = (ATOL, RTOL) if first['device'] == 'cuda' else (0., 0.)
        result['criterion'] = dict(atol=atol, rtol=rtol)
        comparisons = [('initial_state', first['initial_state'], middle['initial_state'], reference, split),
                       ('immediate_restore', first['boundary_state'], last['initial_state'], reference, resumed)]
        for name, left, right, left_dir, right_dir in comparisons:
            result[name] = train.compare_states(read_state(left_dir, left), read_state(right_dir, right))
        # Independent first updates are a numerical control, not a restoration test.
        result['split_boundary'] = train.compare_states(read_state(reference, first['boundary_state']),
                                                        read_state(split, middle['boundary_state']), atol=atol, rtol=rtol)
        keys = ('step', 'sample_presentations', 'physical_batch', 'cameras', 'batch_tensor_sha256',
                'sample_ids', 'source_datasets', 'payload_sha256', 'global_indices', 'selected_camera_indices')
        combined = first['updates'][:1] + last['updates']
        if {key: first['updates'][0][key] for key in keys} != {key: middle['updates'][0][key] for key in keys}:
            raise ValueError('Independent prefix input or counters differ')
        if len(first['updates']) != len(combined) or any({key: a[key] for key in keys} != {key: b[key] for key in keys}
                                                       for a, b in zip(first['updates'], combined)):
            raise ValueError('Fresh-process sample order, views, targets or counters differ')
        result['continuation'] = train.compare_states(read_state(reference, first['final_state']),
                                                      read_state(resumed, last['final_state']), atol=atol, rtol=rtol)
        failures = [name for name in ('initial_state', 'immediate_restore') if not result[name]['bit_exact']]
        failures += [name for name in ('split_boundary', 'continuation') if not result[name]['equivalent']]
        if failures:
            result['failed_comparisons'] = failures
            raise ValueError('Fresh-process comparison failed: ' + ', '.join(failures))
        result.update(status='passed', identity=first['identity'], device=first['device'],
                      final_step=first['final_step'], sample_presentations=first['sample_presentations'],
                      distinct_process_ids=[item['process_id'] for item in receipts], exact_input_sequence=True,
                      latest_checkpoint=last['latest_checkpoint'])
        train.write_json(output / 'comparison.json', result)
        (output / 'INCOMPLETE').unlink()
        return result
    except BaseException as error:
        result.update(status='failed', failure_type=type(error).__name__, failure=str(error))
        train.write_json(output / 'comparison.json', result)
        raise

# The opt-in study preserves the old strict qualification and never admits production.
STUDY = 'bc30k_a100_recovery_controls_v1'
STAGES = ('forward', 'backward', 'postclip', 'postupdate')
MEASURES = ('maximum_absolute', 'rms_absolute', 'maximum_scaled', 'rms_scaled', 'fraction_over_strict')


def lock_study_backend(strict=False):
    """Use the old ordinary backend, or one separate fail-closed strict probe."""
    if strict and os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting the strict probe')
    if not strict and os.environ.get('CUBLAS_WORKSPACE_CONFIG') is not None:
        raise ValueError('Ordinary study retains the original unset cuBLAS workspace setting')
    torch.use_deterministic_algorithms(strict, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = strict
    torch.backends.cudnn.allow_tf32 = not strict
    torch.backends.cuda.matmul.allow_tf32 = not strict


def study_admission(args, cfg, dataset):
    """Reuse prior data verification explicitly, without forging source identity."""
    from copy import deepcopy
    from cross_view_transformer.data.stage1_bc import NativeValidationDataset
    previous = json.loads(Path(args.admission).read_text())
    old = previous['identity']
    old_source = Path(args.prior_source)
    expected_manifest = 'a8120c1b9788f43fa3e98e8abfd47a5643c051766b22a308790dd45b7c03737c'
    if train.sha256(old_source / 'SOURCE_SHA256SUMS') != expected_manifest:
        raise ValueError('Prior qualification2 source manifest differs')
    pinned_source = {}
    for line in (old_source / 'SOURCE_SHA256SUMS').read_text().splitlines():
        digest, name = line.split(None, 1)
        pinned_source[name.lstrip('*').removeprefix('./')] = digest
    current = train.source_identity()
    if set(current) != set(old['source_sha256']):
        raise ValueError('Diagnostic source inventory changed unexpectedly')
    allowed = {'av_rig_design/perception/stage1_training.py',
               'av_rig_design/perception/stage1_qualification.py'}
    changed = []
    for name, digest in old['source_sha256'].items():
        if pinned_source.get(name) != digest or train.sha256(old_source / name) != digest:
            raise ValueError('Prior admitted source changed: ' + name)
        if current[name] != digest:
            if name not in allowed:
                raise ValueError('Non-diagnostic source changed: ' + name)
            changed.append(name)
    validation = NativeValidationDataset(args.val_root, verify_payloads=False,
                                         expected_manifest_sha256=getattr(args, 'val_manifest_sha256', None))
    if (previous['status'] != 'admitted_without_training'
            or previous['native_decode']['status'] != 'passed'
            or cfg != old['configuration']
            or dataset.identity != old['datasets']['train']
            or validation.identity != old['datasets']['validation']
            or train.sha256(args.initializer) != old['initializer_sha256']
            or train.numerical_backend() != old['numerical_backend']):
        raise ValueError('Prior data/configuration/initializer/backend admission differs')
    dataset.verify_identity()
    validation.verify_identity()
    prior_job = Path(args.admission).resolve().parent.parent
    prior_runtime = json.loads((prior_job / 'runtime.json').read_text())
    runtime = study_runtime(torch.device(args.device))
    if args.device == 'cuda' and (runtime['gpu'] != prior_runtime['gpu_name']
            or runtime['memory_bytes'] != prior_runtime['gpu_memory_bytes']
            or runtime['drivers'] != prior_runtime['driver_versions']
            or runtime['python'] != prior_runtime['python']):
        raise ValueError('Prior capacity evidence hardware/runtime differs')
    capacity = {}
    for name in ('six-camera', 'six-camera-max-lr'):
        path = prior_job / name / 'phase.json'
        receipt = json.loads(path.read_text())
        if (receipt['status'] != 'passed' or receipt['identity'] != old
                or receipt['final_step'] != 3 or len(receipt['updates']) != 3):
            raise ValueError('Prior capacity phase is not valid: ' + name)
        capacity[name] = train.sha256(path)
    identity = deepcopy(old)
    identity.update(source_sha256=current, recovery_diagnostic=dict(
        protocol=STUDY, prior_admission_sha256=train.sha256(args.admission),
        prior_runtime_sha256=train.sha256(prior_job / 'runtime.json'), capacity_receipts=capacity,
        prior_source_manifest_sha256=expected_manifest, changed_source=changed,
        data_integrity='prior full verification; unchanged manifests; each consumed payload hashed',
        production_admission=False))
    return identity


def study_runtime(device):
    import platform
    result = dict(python=platform.python_version(), backend=train.numerical_backend(), device=str(device))
    if device.type == 'cuda':
        import subprocess
        if torch.cuda.device_count() != 1:
            raise ValueError('Study requires one scheduler-assigned GPU')
        gpu = torch.cuda.get_device_properties(device)
        if 'A100' not in gpu.name or gpu.total_memory < 75 * 2**30:
            raise ValueError('Study requires the qualified A10080 allocation')
        result.update(gpu=gpu.name, memory_bytes=gpu.total_memory,
                      drivers=sorted(set(subprocess.check_output(
                          ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines())))
    return result


def study_inventory(module, optimizer):
    """Keep narrow task/component and BatchNorm classes separate in reports."""
    bn = set()
    for prefix, child in module.named_modules():
        if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
            bn.update(prefix + '.' + key for key, _ in child.named_parameters(recurse=False))
            bn.update(prefix + '.' + key for key, _ in child.named_buffers(recurse=False))
    parameters = set(dict(module.named_parameters()))
    groups = {}
    for name in train.tensor_identity(module):
        region = ('encoder' if '.encoder.' in name else 'decoder' if '.decoder.' in name else
                  'lane_head' if 'lane_head' in name else 'vehicle_head' if 'to_logits' in name else 'other')
        kind = 'bn_parameter' if name in bn and name in parameters else 'bn_buffer' if name in bn else 'parameter' if name in parameters else 'buffer'
        groups[name] = region + '/' + kind
    slots = optimizer.state_dict()['param_groups']
    names = train.optimizer_names(module, optimizer)
    optimizer_names = {str(key): name for group, group_names in zip(slots, names)
                       for key, name in zip(group['params'], group_names)}
    return dict(model_groups=groups, optimizer_names=optimizer_names)


def save_study_payload(output, name, value):
    path = Path(output) / (name + '.pt')
    torch.save(value, path)
    return dict(path=path.name, sha256=train.sha256(path))


def study_updates(output, module, optimizer, scheduler, sampler, dataset, cfg, identity, native, start):
    """Observe actual native updates; never insert diagnostic forwards or backwards."""
    rows = []
    batches = iter(train.make_loader(dataset, sampler, cfg['num_workers'], cfg['seed']))
    for step in range(start + 1, 7):
        batch = train.move_batch(next(batches), next(module.parameters()).device)
        if batch['image'].shape[:2] != (16, step):
            raise ValueError('Expected unchanged first-six production sampler camera sequence')
        row = dict(step=step, sample_presentations=step * 16,
                   batch_tensor_sha256=tensor_hashes(batch), sample_ids=list(batch['sample_id']),
                   source_datasets=list(batch['source_dataset']), payload_sha256=list(batch['sample_sha256']),
                   global_indices=batch['global_index'].cpu().tolist(),
                   selected_camera_indices=batch['selected_camera_indices'].cpu().tolist(), cameras=step,
                   physical_batch=16, snapshots={})
        def observe(stage, payload):
            if stage == 'forward':
                payload['probability'] = {key: value.sigmoid() for key, value in payload['prediction'].items()}
                payload['buffers_after_forward'] = {key: value.detach().cpu().clone() for key, value in module.named_buffers()}
            if not finite_state(payload):
                raise FloatingPointError('Nonfinite diagnostic stage: ' + stage)
            row['snapshots'][stage] = save_study_payload(output, f'step-{step:02d}-{stage}', payload)
        row['metrics'] = train.train_update(module, optimizer, scheduler, batch, task_gradients=step == 1, observer=observe)
        if scheduler.last_epoch != step or sorted({int(slot['step']) for slot in optimizer.state.values()}) != [step]:
            raise ValueError('Study optimizer/scheduler counters differ')
        sampler.set_progress(0, step)
        row['sampler'] = sampler.state_dict()
        if step in (3, 6):
            checkpoint = train.save_checkpoint(output, module, optimizer, scheduler, sampler, identity, native, step)
            train.verify_checkpoint(checkpoint, identity)
            row['checkpoint'] = str(checkpoint.resolve())
        rows.append(row)
        train.write_json(Path(output) / 'updates.json', rows)
    return rows


def run_study_seed(args, cfg, dataset, identity, build_module=train.build_module):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Diagnostic initial state not complete\n')
    train.seed_all(cfg['seed'])
    device = torch.device(args.device)
    module, native = build_module(cfg, args.initializer); module.to(device)
    optimizers, schedules = module.configure_optimizers()
    optimizer, scheduler = optimizers[0], schedules[0]['scheduler']
    sampler = CameraBatchSampler(seed=cfg['seed'])
    checkpoint = train.save_checkpoint(output, module, optimizer, scheduler, sampler, identity, native, 0)
    train.verify_checkpoint(checkpoint, identity)
    result = dict(status='passed', kind=STUDY, identity=identity, runtime=study_runtime(device),
                  inventory=study_inventory(module, optimizer), checkpoint=str(checkpoint.resolve()),
                  initial_state=save_state(output, 'initial-state', module, optimizer, scheduler))
    train.write_json(output / 'study.json', result)
    (output / 'INCOMPLETE').unlink()
    return result


def run_study_trajectory(args, cfg, dataset, identity, build_module=train.build_module):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Recovery study trajectory not complete\n')
    result = dict(status='running', kind=STUDY, role=args.study_role, identity=identity,
                  process_id=os.getpid(), process_token=uuid.uuid4().hex)
    try:
        seed = json.loads((Path(args.study_seed) / 'study.json').read_text())
        if seed['identity'] != identity or seed['status'] != 'passed':
            raise ValueError('Seed admission differs')
        if args.study_role in ('heldout', 'recovered'):
            envelope = json.loads(Path(args.envelope).read_text())
            if envelope['status'] != 'locked' or envelope['identity'] != identity:
                raise ValueError('Lock controls-only envelope before held-out execution')
            result['envelope_sha256'] = train.sha256(args.envelope)
        train.seed_all(cfg['seed']); device = torch.device(args.device)
        result['runtime'] = study_runtime(device)
        if result['runtime'] != seed['runtime']:
            raise ValueError('Runtime differs from seed')
        module, native = build_module(cfg, args.initializer); module.to(device)
        optimizers, schedules = module.configure_optimizers()
        optimizer, scheduler = optimizers[0], schedules[0]['scheduler']
        sampler = CameraBatchSampler(seed=cfg['seed'])
        checkpoint = args.resume if args.study_role == 'recovered' else seed['checkpoint']
        if args.study_role == 'recovered':
            reference = json.loads((Path(args.reference) / 'study.json').read_text())
            if reference['role'] != 'heldout' or reference['status'] != 'passed' or reference['envelope_sha256'] != result['envelope_sha256']:
                raise ValueError('Recovery requires completed held-out reference')
            expected_checkpoint = next(row['checkpoint'] for row in reference['updates'] if row['step'] == 3)
            if Path(checkpoint).resolve() != Path(expected_checkpoint).resolve():
                raise ValueError('Recovery must start at held-out boundary3')
        start, _ = train.restore_checkpoint(checkpoint, module, optimizer, scheduler, sampler, identity)
        expected_start = 3 if args.study_role == 'recovered' else 0
        if start != expected_start:
            raise ValueError('Wrong diagnostic checkpoint boundary')
        initial = train.full_state_cpu(module, optimizer, scheduler)
        expected = (read_state(Path(args.reference), reference['updates'][2]['snapshots']['postupdate'])
                    if start else read_state(args.study_seed, seed['initial_state']))
        result['immediate_restore'] = train.compare_states(expected, initial)
        if not result['immediate_restore']['bit_exact']:
            raise ValueError('Immediate diagnostic restoration is not exact')
        result['initial_sampler'] = sampler.state_dict()
        result['updates'] = study_updates(output, module, optimizer, scheduler, sampler, dataset, cfg, identity, native, start)
        if args.study_role == 'heldout':
            # Replay the same object's boundary3, including nonpersistent buffers and RNG.
            boundary = next(row for row in result['updates'] if row['step'] == 3)
            train.restore_checkpoint(boundary['checkpoint'], module, optimizer, scheduler, sampler, identity)
            comparison = train.compare_states(read_state(output, boundary['snapshots']['postupdate']),
                                               train.full_state_cpu(module, optimizer, scheduler))
            if not comparison['bit_exact']:
                raise ValueError('Same-process boundary restoration is not exact')
            replay = output / 'same-process'; replay.mkdir()
            result['same_process'] = dict(immediate_restore=comparison, directory='same-process',
                updates=study_updates(replay, module, optimizer, scheduler, sampler, dataset, cfg, identity, native, 3))
        result.update(status='passed', final_step=6, sample_presentations=96)
        train.write_json(output / 'study.json', result); (output / 'INCOMPLETE').unlink()
        return result
    except BaseException as error:
        result.update(status='failed', failure_type=type(error).__name__, failure=str(error))
        train.write_json(output / 'study.json', result)
        raise


def run_deterministic_probe(args, cfg, dataset, build_module=train.build_module):
    """One native forward/backward, zero optimizer steps; unsupported ops are evidence."""
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    result = dict(kind=STUDY, optimizer_updates=0, status='running')
    try:
        lock_study_backend(strict=True); device = torch.device(args.device)
        result['runtime'] = study_runtime(device)
        result['source_sha256'] = train.source_identity()
        result['configuration'] = cfg
        result['initializer_sha256'] = train.sha256(args.initializer)
        result['datasets'] = dataset.identity
        train.seed_all(cfg['seed']); module, _ = build_module(cfg, args.initializer); module.to(device); module.train()
        sampler = CameraBatchSampler(seed=cfg['seed'])
        batch = train.move_batch(next(iter(train.make_loader(dataset, sampler, cfg['num_workers'], cfg['seed']))), device)
        result['batch_tensor_sha256'] = tensor_hashes(batch)
        prediction = module(batch); loss, _ = module.loss_func(prediction, batch)
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite strict probe loss')
        loss.backward()
        if not all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in module.parameters()):
            raise FloatingPointError('Nonfinite strict probe gradient')
        result['status'] = 'supported_for_tested_batch'
    except RuntimeError as error:
        import traceback
        result.update(status='unsupported' if 'does not have a deterministic implementation' in str(error).lower() else 'failed',
                      failure=str(error), traceback=traceback.format_exc())
        if result['status'] != 'unsupported':
            train.write_json(output / 'probe.json', result); raise
    except BaseException as error:
        import traceback
        result.update(status='failed', failure=str(error), traceback=traceback.format_exc())
        train.write_json(output / 'probe.json', result)
        raise
    train.write_json(output / 'probe.json', result)
    return result


def elementwise_errors(left, right):
    """Same-index FP64 differences; symmetric scaling is not a ratio of maxima."""
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError('Tensor shape/dtype differs')
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError('Nonfinite comparison tensor')
    a, b = left.double(), right.double()
    delta = (a - b).abs()
    scaled = delta / (ATOL + RTOL * torch.maximum(a.abs(), b.abs()))
    result = dict(maximum_absolute=float(delta.max()) if delta.numel() else 0.,
                  rms_absolute=float(delta.square().mean().sqrt()) if delta.numel() else 0.,
                  maximum_scaled=float(scaled.max()) if delta.numel() else 0.,
                  rms_scaled=float(scaled.square().mean().sqrt()) if delta.numel() else 0.,
                  fraction_over_strict=float((scaled > 1).double().mean()) if delta.numel() else 0.,
                  differing_elements=int((delta != 0).sum()), elements=delta.numel())
    if delta.numel():
        index = int(delta.reshape(-1).argmax())
        result['largest_absolute_pair'] = dict(flat_index=index, left=float(a.reshape(-1)[index]),
                                               right=float(b.reshape(-1)[index]), scaled=float(scaled.reshape(-1)[index]))
    return result


def compare_study_snapshot(left, right, stage, inventory):
    """Numerical tensors are measured; all discrete/runtime accounting stays exact."""
    metrics, exact_failures = {}, []
    def group(path):
        for prefix in ('model.', 'gradients.', 'buffers_after_forward.'):
            if path.startswith(prefix): return inventory['model_groups'].get(path[len(prefix):], 'other')
        if path.startswith('optimizer.state.'):
            parts = path.split('.')
            name = inventory['optimizer_names'].get(parts[2], 'unknown')
            return 'adamw/' + inventory['model_groups'].get(name, 'other')
        if path.startswith(('prediction.', 'probability.')): return path.split('.')[0] + '/' + path.split('.')[1]
        return 'loss' if path == 'loss' or path.startswith('terms.') else 'other'
    def visit(a, b, path):
        if torch.is_tensor(a):
            if not torch.is_tensor(b) or a.shape != b.shape or a.dtype != b.dtype:
                exact_failures.append(path); return
            numerical = (a.is_floating_point() and not path.startswith('rng.')
                         and not path.endswith('.step'))
            if numerical:
                metrics[path] = dict(group=group(path), **elementwise_errors(a, b))
                if path in ('prediction.bev', 'prediction.lane'):
                    metrics[path]['foreground_disagreement'] = float(((a.sigmoid() >= .4) != (b.sigmoid() >= .4)).double().mean())
            elif not torch.equal(a, b): exact_failures.append(path)
        elif isinstance(a, dict):
            if not isinstance(b, dict) or set(a) != set(b): exact_failures.append(path); return
            for key in a:
                child = str(key) if not path else path + '.' + str(key)
                if child in ('scheduler', 'rng', 'optimizer.param_groups'):
                    if not train.compare_states(a[key], b[key])['bit_exact']: exact_failures.append(child)
                else: visit(a[key], b[key], child)
        elif isinstance(a, (list, tuple)):
            if type(a) is not type(b) or len(a) != len(b): exact_failures.append(path); return
            for index, (x, y) in enumerate(zip(a, b)): visit(x, y, path + '.' + str(index))
        elif not train.compare_states(a, b)['bit_exact']: exact_failures.append(path)
    visit(left, right, '')
    groups = {}
    for name, values in metrics.items():
        summary = groups.setdefault(values['group'], dict(tensors=0, differing_tensors=0, worst_scaled=0., worst_tensor=None))
        summary['tensors'] += 1; summary['differing_tensors'] += int(values['differing_elements'] > 0)
        if values['maximum_scaled'] > summary['worst_scaled']:
            summary.update(worst_scaled=values['maximum_scaled'], worst_tensor=name)
    return dict(exact=not exact_failures, exact_failures=exact_failures, tensors=metrics, groups=groups)


def load_study(directory):
    directory = Path(directory)
    data = json.loads((directory / 'study.json').read_text())
    if (directory / 'INCOMPLETE').exists() or data['status'] != 'passed' or data['kind'] != STUDY:
        raise ValueError('Incomplete or incompatible trajectory')
    if 'role' in data:
        expected = list(range(4, 7)) if data['role'] == 'recovered' else list(range(1, 7))
        if ([row['step'] for row in data['updates']] != expected
                or data['final_step'] != 6 or data['sample_presentations'] != 96):
            raise ValueError('Incomplete or duplicate study update schedule')
    return data


def compare_study_trajectories(left_dir, left, right_dir, right, inventory):
    left_steps = [row['step'] for row in left['updates']]
    right_steps = [row['step'] for row in right['updates']]
    if left_steps != list(range(1, 7)) or right_steps not in (list(range(1, 7)), list(range(4, 7))):
        raise ValueError('Incomplete or duplicate study update schedule')
    for row in left['updates'] + right['updates']:
        if (set(row['snapshots']) != set(STAGES) or row['cameras'] != row['step']
                or row['physical_batch'] != 16 or row['sample_presentations'] != 16 * row['step']):
            raise ValueError('Study stage inventory or physical accounting differs')
    comparisons = {}
    left_rows = {row['step']: row for row in left['updates']}
    for row in right['updates']:
        step = row['step']; ref = left_rows[step]
        keys = ('step', 'sample_presentations', 'batch_tensor_sha256', 'sample_ids', 'source_datasets',
                'payload_sha256', 'global_indices', 'selected_camera_indices', 'cameras', 'physical_batch', 'sampler')
        if any(ref[key] != row[key] for key in keys):
            raise ValueError('Exact inputs, sampler or update accounting differ')
        for stage in STAGES:
            a = read_state(left_dir, ref['snapshots'][stage]); b = read_state(right_dir, row['snapshots'][stage])
            comparisons[f'{step}/{stage}'] = compare_study_snapshot(a, b, stage, inventory)
    return comparisons


def freeze_study_envelope(controls, seed_dir, output):
    """Lock only three independent controls; no held-out/recovery data is accepted."""
    import itertools
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Control envelope not locked\n')
    seed = load_study(seed_dir)
    rows = [load_study(path) for path in controls]
    if len(rows) != 3 or any(row['role'] != 'control' or row['identity'] != seed['identity']
                             or row['runtime'] != seed['runtime'] for row in rows):
        raise ValueError('Envelope requires three identically admitted independent controls')
    if len({row['process_token'] for row in rows}) != 3 or len({row['process_id'] for row in rows}) != 3:
        raise ValueError('Controls require three separate processes')
    envelope = {}
    for a, b in itertools.combinations(range(3), 2):
        comparison = compare_study_trajectories(controls[a], rows[a], controls[b], rows[b], seed['inventory'])
        train.write_json(output / f'control-{a}-{b}.json', comparison)
        for key, result in comparison.items():
            if not result['exact']: raise ValueError('Control discrete state differs: ' + key)
            bounds = envelope.setdefault(key, {})
            for name, value in result['tensors'].items():
                bound = bounds.setdefault(name, dict(maximum_scaled=1., rms_scaled=1., group=value['group']))
                for measure in ('maximum_scaled', 'rms_scaled'):
                    bound[measure] = max(bound[measure], value[measure])
                if 'foreground_disagreement' in value:
                    bound['foreground_disagreement'] = max(bound.get('foreground_disagreement', 0.), value['foreground_disagreement'])
    result = dict(status='locked', kind=STUDY, identity=seed['identity'], runtime=seed['runtime'],
                  control_receipts=[dict(path=str(Path(path).resolve()), sha256=train.sha256(Path(path) / 'study.json')) for path in controls],
                  criterion='Per tensor and step: max/RMS symmetric elementwise error <= observed three-control maximum, with original strict scale floor1; foreground disagreement <= observed maximum. No multiplier or post-hoc expansion.',
                  scales=dict(atol=ATOL, rtol=RTOL), bounds=envelope,
                  limitation='Three controls are a bounded empirical screen, not statistical equivalence or a 75000-update guarantee.')
    train.write_json(output / 'envelope.json', result); (output / 'INCOMPLETE').unlink()
    return result


def check_envelope(comparison, envelope):
    expected = [{f'{step}/{stage}' for step in steps for stage in STAGES}
                for steps in (range(1, 7), range(4, 7))]
    if set(comparison) not in expected:
        raise ValueError('Incomplete comparison stage schedule')
    failures = []
    first_difference = None
    for key, result in comparison.items():
        if not result['exact']: failures.append(dict(stage=key, reason='exact_state', paths=result['exact_failures']))
        bounds = envelope['bounds'].get(key, {})
        if set(bounds) != set(result['tensors']):
            failures.append(dict(stage=key, reason='tensor_inventory')); continue
        for name, value in result['tensors'].items():
            if value['differing_elements'] and first_difference is None:
                first_difference = dict(stage=key, tensor=name, group=value['group'])
            for metric in ('maximum_scaled', 'rms_scaled', 'foreground_disagreement'):
                if metric in bounds[name] and value[metric] > bounds[name][metric]:
                    failures.append(dict(stage=key, tensor=name, metric=metric, actual=value[metric], limit=bounds[name][metric]))
    return dict(within_envelope=not failures, failures=failures, first_recorded_difference=first_difference)


def assess_study(args):
    output = Path(args.output); output.mkdir(parents=True, exist_ok=False)
    (output / 'INCOMPLETE').write_text('Recovery assessment not passed\n')
    envelope = json.loads(Path(args.envelope).read_text()); seed = load_study(args.study_seed)
    reference, recovered = load_study(args.reference), load_study(args.resumed)
    if envelope['status'] != 'locked' or envelope['identity'] != seed['identity'] or envelope['runtime'] != seed['runtime']:
        raise ValueError('Envelope identity/runtime differs')
    for role, row in [('heldout', reference), ('recovered', recovered)]:
        if row['role'] != role or row['identity'] != seed['identity'] or row['runtime'] != seed['runtime'] or row['envelope_sha256'] != train.sha256(args.envelope):
            raise ValueError('Held-out recovery identity or prospective envelope differs')
    controls = []
    for item in envelope['control_receipts']:
        if train.sha256(Path(item['path']) / 'study.json') != item['sha256']:
            raise ValueError('Control receipt changed after envelope lock')
        controls.append(load_study(item['path']))
    all_processes = controls + [reference, recovered]
    if len({row['process_token'] for row in all_processes}) != 5 or len({row['process_id'] for row in all_processes}) != 5:
        raise ValueError('Control/held-out/recovery processes must be distinct')
    results = {}
    for index, (item, control) in enumerate(zip(envelope['control_receipts'], controls)):
        compared = compare_study_trajectories(item['path'], control, args.reference, reference, seed['inventory'])
        train.write_json(output / f'heldout-vs-control-{index}.json', compared)
        results[f'heldout_control_{index}'] = check_envelope(compared, envelope)
    replay = reference['same_process']
    if [row['step'] for row in replay['updates']] != [4, 5, 6]:
        raise ValueError('Incomplete same-process replay schedule')
    compared = compare_study_trajectories(args.reference, reference, Path(args.reference) / replay['directory'], replay, seed['inventory'])
    train.write_json(output / 'same-process.json', compared)
    results['same_process'] = check_envelope(compared, envelope)
    compared = compare_study_trajectories(args.reference, reference, args.resumed, recovered, seed['inventory'])
    train.write_json(output / 'fresh-process.json', compared)
    results['fresh_process'] = check_envelope(compared, envelope)
    restored = [row['immediate_restore']['bit_exact'] for row in all_processes] + [replay['immediate_restore']['bit_exact']]
    passed = all(restored) and all(value['within_envelope'] for value in results.values())
    result = dict(status='bounded_screen_passed' if passed else 'no_go', kind=STUDY, comparisons=results,
                  exact_restoration=all(restored), envelope_sha256=train.sha256(args.envelope),
                  production_qualified=False, identity=seed['identity'], runtime=seed['runtime'],
                  next_action='Review component/prediction/loss drift and evidence before any production admission. No automatic tolerance or production-launch change.',
                  limitation=envelope['limitation'])
    train.write_json(output / 'assessment.json', result)
    if passed: (output / 'INCOMPLETE').unlink()
    return result


def study_main(args):
    if args.study_action == 'envelope':
        return freeze_study_envelope(args.controls, args.study_seed, args.output)
    if args.study_action == 'assess': return assess_study(args)
    lock_study_backend(strict=args.study_action == 'deterministic-probe')
    cfg = train.load_configuration(args.config)
    dataset = BCTrainDataset(args.b_root, args.c_root, seed=cfg['seed'], verify_payloads=False)
    if args.study_action == 'deterministic-probe':
        return run_deterministic_probe(args, cfg, dataset)
    identity = study_admission(args, cfg, dataset)
    if args.study_action == 'seed': return run_study_seed(args, cfg, dataset, identity)
    return run_study_trajectory(args, cfg, dataset, identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['stress', 'reference', 'split', 'resume', 'compare'])
    parser.add_argument('--output', required=True)
    parser.add_argument('--config')
    parser.add_argument('--initializer')
    parser.add_argument('--b-root')
    parser.add_argument('--c-root')
    parser.add_argument('--admission')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--updates', type=int, default=3)
    parser.add_argument('--max-lr', action='store_true')
    parser.add_argument('--resume')
    parser.add_argument('--reference')
    parser.add_argument('--split')
    parser.add_argument('--resumed')
    parser.add_argument('--study-action', choices=['seed', 'deterministic-probe', 'trajectory', 'envelope', 'assess'])
    parser.add_argument('--study-role', choices=['control', 'heldout', 'recovered'])
    parser.add_argument('--study-seed')
    parser.add_argument('--prior-source')
    parser.add_argument('--val-root')
    parser.add_argument('--val-manifest-sha256')
    parser.add_argument('--envelope')
    parser.add_argument('--controls', nargs=3)
    args = parser.parse_args()
    if args.study_action:
        if args.phase or args.max_lr:
            parser.error('Study mode cannot be combined with legacy phase or max-LR override')
        required = {
            'seed': ('config', 'initializer', 'b_root', 'c_root', 'val_root', 'admission', 'prior_source'),
            'trajectory': ('config', 'initializer', 'b_root', 'c_root', 'val_root', 'admission', 'prior_source', 'study_seed', 'study_role'),
            'deterministic-probe': ('config', 'initializer', 'b_root', 'c_root'),
            'envelope': ('controls', 'study_seed'),
            'assess': ('study_seed', 'reference', 'resumed', 'envelope'),
        }[args.study_action]
        if any(not getattr(args, name) for name in required):
            parser.error('Missing study inputs: ' + ', '.join(required))
        if args.study_action == 'trajectory':
            if args.study_role in ('heldout', 'recovered') and not args.envelope:
                parser.error('Held-out/recovery needs a locked --envelope')
            if args.study_role == 'recovered' and not (args.resume and args.reference):
                parser.error('Recovery needs --resume and --reference')
        result = study_main(args)
        print(json.dumps({key: result[key] for key in ('status', 'kind', 'production_qualified') if key in result}, indent=2))
        return
    if not args.phase:
        parser.error('Choose --phase or --study-action')
    if args.phase == 'compare':
        if not all([args.reference, args.split, args.resumed]):
            parser.error('Compare needs --reference, --split and --resumed directories')
        result = compare_phases(args.reference, args.split, args.resumed, args.output)
    else:
        if not all([args.config, args.initializer, args.b_root, args.c_root, args.admission]):
            parser.error('Execution needs config, initializer, B/C roots and full admission receipt')
        if not 3 <= args.updates <= 12 or (args.max_lr and args.phase != 'stress'):
            parser.error('Use 3..12 bounded updates; max-LR only in a separate stress phase')
        if (args.phase == 'resume') != bool(args.resume):
            parser.error('Only resume phase requires --resume checkpoint')
        cfg = train.load_configuration(args.config)
        dataset = BCTrainDataset(args.b_root, args.c_root, seed=cfg['seed'], verify_payloads=False)
        admission = json.loads(Path(args.admission).read_text())
        identity = admission['identity']
        if (admission['status'] != 'admitted_without_training' or identity['configuration'] != cfg
                or identity['source_sha256'] != train.source_identity()
                or identity['initializer_sha256'] != train.sha256(args.initializer)
                or identity['datasets']['train'] != dataset.identity
                or identity.get('numerical_backend') != train.numerical_backend()):
            raise ValueError('Qualification differs from fully admitted production inputs/backend')
        result = execute_phase(args, cfg, dataset, identity)
    print(json.dumps({key: result[key] for key in ('status', 'final_step', 'sample_presentations') if key in result}, indent=2))


if __name__ == '__main__':
    main()
