"""Verify one SCC PPO arm and advance one accepted segment at a time.

Use the original deployed PYTHONPATH and the settings admitted by scc_mucar_v3.sh.
Only the explicit chain and chain90 operations submit jobs. Checks do not call CARLA.
"""
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass


def require(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def same(expected, actual, key):
    """Check saved tensors, nested FIFO observations, buffers and RNG byte arrays."""
    import numpy as np
    import torch
    if torch.is_tensor(expected):
        ok = (torch.is_tensor(actual) and expected.dtype == actual.dtype
              and torch.equal(expected.cpu(), actual.cpu()))
    elif isinstance(expected, np.ndarray):
        ok = isinstance(actual, np.ndarray) and np.array_equal(expected, actual)
    elif isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), key + ' fields differ')
        for name, value in expected.items():
            same(value, actual[name], f'{key}.{name}')
        return
    elif isinstance(expected, (tuple, list)):
        require(type(actual) is type(expected) and len(expected) == len(actual), key + ' length/type differs')
        for i, (a, b) in enumerate(zip(expected, actual)):
            same(a, b, f'{key}[{i}]')
        return
    else:
        ok = expected == actual
    require(ok, key + ' differs after restore')


def verify(config, settings, checkpoint, step, env, provenance):
    """Apply the native restore and compare recaptured state to both saved files."""
    import numpy as np
    import torch
    from av_rig_design.camera_design.ppo import load_multitask_checkpoint
    from av_rig_design.perception.training import capture_perception_training_state, _state_hashes
    from av_rig_design.pipeline.experiment import _policy_optimizer_steps
    require(not (checkpoint.parent / 'INCOMPLETE').exists(), 'Incomplete segment')
    receipt = json.loads((checkpoint / 'checkpoint.json').read_text())
    require(receipt['timesteps'] == step and receipt['chunk_size'] == 18, 'Wrong checkpoint')
    model = load_multitask_checkpoint(checkpoint, env, device='cuda', expected_provenance=provenance)
    saved = torch.load(checkpoint / 'training.pt', map_location='cpu')
    same(saved['python_rng'], random.getstate(), 'Python RNG')
    same(saved['numpy_rng'], np.random.get_state(), 'NumPy RNG')
    same(saved['torch_rng'], torch.get_rng_state(), 'CPU RNG')
    same(saved['cuda_rng'], torch.cuda.get_rng_state_all(), 'CUDA RNG')
    same(saved['environment'], env.state_dict(), 'environment')
    same(saved['vector'], {k: getattr(model.get_env(), k) for k in saved['vector']}, 'vector')
    pm = capture_perception_training_state(env.perception, env.optimizer, env.scheduler,
                                            env.optimizer_steps, provenance)
    same(saved['perception'], pm, 'perception')
    with zipfile.ZipFile(checkpoint / 'policy.zip') as archive:
        for name, obj in [('policy', model.policy), ('policy.optimizer', model.policy.optimizer)]:
            state = torch.load(io.BytesIO(archive.read(name + '.pth')), map_location='cpu')
            same(state, obj.state_dict(), name)

    # Encoder moments may have fewer updates on empty rigs. Use the always-active action bias.
    adam = _policy_optimizer_steps(model)
    require(model.num_timesteps == step and model._n_updates == 10 * (step // 18)
            and adam == 30 * (step // 18), 'PPO counters differ')
    for opt in (model.policy.optimizer, env.optimizer):
        require(opt.state and all(param.is_cuda and state['exp_avg'].device == param.device
                and state['exp_avg_sq'].device == param.device for param, state in opt.state.items()),
                'Adam moments on wrong device')
    count = env.provider.draw_counter
    lr = env.optimizer.param_groups[0]['lr']
    require(env.optimizer_steps == env.scheduler.last_epoch == 2 * count
            and env.scheduler.total_steps == 10008 and env.scheduler.get_last_lr() == [lr]
            and env.optimizer_steps + 2 * (5004 - step) <= env.scheduler.total_steps
            and len(env.fresh_fifo) == min(6, count), 'PM schedule or FIFO mismatch')
    require(any(p.requires_grad for p in env.perception.parameters()), 'PM frozen')
    summary = json.loads((checkpoint.parent / 'summary.json').read_text())
    require(summary['status'] == 'completed_bounded_run' and summary['timesteps'] == step
            and Path(summary['latest_checkpoint']) == checkpoint and summary['checkpoint_integrity_verified']
            and summary['pm_optimizer_steps'] == env.optimizer_steps and summary['fresh_scene_count'] == count,
            'Segment boundary mismatch')
    last = json.loads((checkpoint.parent / 'analysis.jsonl').read_text().splitlines()[-1])
    require(last['timestep'] == step and last['reference']['perception_state_sha256'] ==
            _state_hashes(env.perception), 'Last DEV PM differs from checkpoint')
    return dict(status='verified_cuda_restore', timesteps=step, ppo_optimizer_steps=adam,
                ppo_epochs=model._n_updates, pm_updates=env.optimizer_steps, pm_lr=lr,
                scheduler_last_epoch=env.scheduler.last_epoch, scheduler_total_steps=env.scheduler.total_steps,
                scene_draw_counter=count, fifo_size=len(env.fresh_fifo), checkpoint=str(checkpoint),
                checkpoint_manifest_sha256=hashlib.sha256((checkpoint / 'checkpoint.json').read_bytes()).hexdigest(),
                sha256=receipt['sha256'], stage1_checkpoint_sha256=settings['stage1_checkpoint_sha256'],
                rng=['python', 'numpy', 'torch', 'cuda', 'environment', 'provider'],
                reward=config['environment']['reward_weights'], pm_loss=config['perception']['loss_coefficients'])


def check_restore(mode, path, job):
    """Check the exact admitted input or the new end checkpoint, including decision 5004."""
    import torch
    from av_rig_design.pipeline.experiment import load_experiment_config, _prepare_run
    require(mode in ('restore', 'reload') and torch.cuda.device_count() == 1, 'Expected one GPU')
    config = load_experiment_config(os.environ['EC518_PROFILE'])
    settings = json.loads(Path(path).read_text())
    plan = plan_for_root(Path(os.environ['EC518_OUTPUT_ROOT']))
    check_identity(plan, config, settings)
    step = settings['stop_timesteps']
    checkpoint = Path(settings['output']) / f'checkpoint-{step:08d}'
    if mode == 'restore':
        checkpoint = Path(settings['resume'])
        # The admission on a compute node may occur well after the submission check.
        parent_hash = os.environ.get('EC518_PARENT_SHA256', None if plan.paired else ROOT_RECEIPT)
        step = check_payloads(checkpoint, parent_hash)['timesteps']
        check_boundary(plan, step, settings['stop_timesteps'])
    # Use the admitted settings verbatim. The CLI cannot resume past the final target.
    env, _, provenance = _prepare_run(config, settings, admission=False)
    try:
        result = verify(config, settings, checkpoint, step, env, provenance)
    finally:
        env.close()
    result.update(job_id=os.environ['JOB_ID'], mode=mode)
    with (Path(job) / f'cuda-{mode}.json').open('x') as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def check_ledger(output, start, stop, initial_pm, initial_fifo, prior_dev, objective='joint'):
    """Recompute the PPO objective and reconcile optimizer, FIFO and reference records."""
    require(objective in ('vehicle', 'joint'), 'Unknown PPO objective')
    rows = lines(output / 'transitions.jsonl')
    rollouts = lines(output / 'rollouts.jsonl')
    analyses = lines(output / 'analysis.jsonl')
    require([r['timestep'] for r in rows] == list(range(start + 1, stop + 1)), 'Decision gap/duplicate')
    require([r['end_timestep'] for r in rollouts] == list(range(start + 18, stop + 1, 18)),
            'Rollout gap/duplicate')
    pm = initial_pm
    fifo = list(initial_fifo)
    vehicle, lane, diagnostics = [], [], []
    for index, row in enumerate(rows):
        step = row['timestep']
        info = row['information']
        active = bool(info['requested_rig'])
        updates = 2 if active else 0
        require(info['objective'] == objective and info['transition_protocol'] == 'diser_aligned_vehicle_lane_v1'
                and info['validation_scene_ids'] == [] and row['terminal'] == (step % 6 == 0)
                and row['capture_queries'] == int(active) and row['pm_updates'] == updates
                and info['optimizer_steps_before'] == pm and len(info['training']) == updates
                and info['optimizer_steps_after'] == pm + updates, f'Bad transition at {step}')
        pm += updates
        if active:
            scene = info['scene_metadata']
            fifo = (fifo + [scene['scene_id']])[-6:]
            require(scene['split'] == 'train' and scene['map_name'] == 'Town03_Opt'
                    and scene['scene_draw'] * 2 == pm and info['training_scene_ids'] == [scene['scene_id']]
                    and info['fifo_scene_ids'] == fifo and info['fitted_scene_ids'] == [fifo, fifo],
                    f'TRAIN/FIFO mismatch at {step}')
            # Each FIFO observation gets its own masked loss before the mean.
            for report in info['training']:
                terms = report['per_sample']
                expected = sum(statistics.mean(terms[k]) for k in ('vehicle', 'lane'))
                require(math.isclose(report['loss'], expected, abs_tol=1e-6, rel_tol=1e-5),
                        f'Online PM loss differs at {step}')
            evaluation = info['evaluation']
            components = info['reward_components']
            for name, values in [('vehicle', vehicle), ('lane', lane)]:
                counts = evaluation['counts'][name]
                union = counts['tp'] + counts['fp'] + counts['fn']
                iou = counts['tp'] / union if union else 0.
                require(math.isfinite(components[name]) and 0 <= components[name] <= 1
                        and math.isclose(iou, components[name], abs_tol=1e-10)
                        and evaluation['scores'][name] == components[name], f'Bad {name} IoU at {step}')
                values.append(iou)
            expected_reward = vehicle[-1] if objective == 'vehicle' else .5 * (vehicle[-1] + lane[-1])
            require(math.isclose(row['reward'], expected_reward, abs_tol=1e-10)
                    and row['reward'] == components['combined'], f'{objective} reward mismatch at {step}')
        else:
            require(row['reward'] == 0 and info['evaluation'] is None, f'Empty rig mismatch at {step}')

        if step % 18 == 0:
            rollout = rollouts[index // 18]
            metrics = rollout['ppo_metrics']
            kl, clip = metrics['train/approx_kl'], metrics['train/clip_fraction']
            require(rollout['start_timestep'] == step - 17 and rollout['ppo_optimizer_steps'] == 30
                    and rollout['ppo_optimization_epochs'] == 10 and metrics['train/n_updates'] == step // 18 * 10
                    and rollout['pm_optimizer_steps'] == pm and rollout['fifo_scene_ids'] == fifo
                    and math.isfinite(kl) and 0 <= clip <= 1, f'Invalid rollout at {step}')
            diagnostics.append(dict(step=step, approx_kl=kl, clip_fraction=clip))

    # DEV scores only the current PM on unchanged controls. The policy is absent from references().
    expected_steps = [start] + [r['end_timestep'] for r in rollouts
                                if r['end_timestep'] % 108 == 0 or r['end_timestep'] == stop]
    require([a['timestep'] for a in analyses] == expected_steps, 'Missing DEV boundary')
    require(analyses[0]['reference']['perception_state_sha256'] == prior_dev['perception_state_sha256'],
            'PM changed across recovery')
    for analysis in analyses:
        reference = analysis['reference']
        require(reference['cohort'] == prior_dev['cohort'] and reference['objective'] == objective
                and reference['fixed_rigs'] == prior_dev['fixed_rigs']
                and [x['rig'] for x in reference['random_six']] == [x['rig'] for x in prior_dev['random_six']]
                and len(reference['random_six']) == 3 and len(reference['per_layout']) == 4,
                'DEV reference protocol changed')
    require(vehicle and pm == initial_pm + 2 * len(vehicle), 'No PM adaptation')
    return dict(start=start, stop=stop, pm_updates=pm, new_captures=len(vehicle),
                empty_rigs=len(rows) - len(vehicle), mean_reward=statistics.mean(r['reward'] for r in rows),
                captured_vehicle_iou=statistics.mean(vehicle), captured_lane_iou=statistics.mean(lane),
                dev_boundaries=expected_steps, diagnostics=diagnostics)
# SCC coordination uses scheduler accounting and the accepted ledger, never a "latest" glob.
PROFILE = 'av_rig_design/configs/mucar_v3_diser_vehicle_lane_joint_reward.yaml'
PROTOCOL = 'diser_aligned_vehicle_lane_v1'
ROOT_RECEIPT = '658ec7733e1e34ecf7f0e2956dff043083a19f28f702f130166dd55ea84eb73a'
ORIGINAL_SETTINGS = 'cc7b7f7c9cd981798f8333a10d5a9e213c4cd60742450a5deb7bb93aa539b375'
TARGET = 5004
SEGMENT = 432


@dataclass(frozen=True)
class Arm:
    """Each chain has its own settings digest, checkpoint lineage and CARLA sockets."""
    objective: str
    donor: str
    donor_sha: str
    settings_sha: str
    train_port: int

    @property
    def paired(self):
        return self.donor == '90_10'

    @property
    def profile(self):
        return f'av_rig_design/configs/mucar_v3_diser_vehicle_lane_{self.objective}_reward.yaml'

    @property
    def root_name(self):
        return f'diser_vl_ppo{self.donor}_{self.objective}'


LEGACY = Arm('joint', '70_30', '52457e5b151d69346315d5a306fd29463766dc0ac199b65845681cd22061e8ed',
             ORIGINAL_SETTINGS, 2090)
DONOR90 = '98252419ff85ebf42d4ed774f76479f034f6bed638fc9e3e27c7927ac0ec23e1'
PAIR = (
    Arm('vehicle', '90_10', DONOR90, '884842d37bf4945f06f4d3a1d05565e6e87efd8788076db575a8bb62d06546be', 2110),
    Arm('joint', '90_10', DONOR90, '8e5a8126edf8a935906cfac24d4bb94f50554f73f203848a47543cbe026b8b0a', 2130),
)


def plan_for_root(root):
    for plan in (LEGACY,) + PAIR:
        if root.name == plan.root_name:
            return plan
    raise RuntimeError('Unknown output root')


def check_identity(plan, config, settings):
    """Do not carry a 70/30 state or another arm into a fresh 90/10 run."""
    donor = f'vehicle_lane_stage1_bc30k_{plan.donor}_v1'
    weights = (1., 0.) if plan.objective == 'vehicle' else (.5, .5)
    require(os.environ['EC518_PROFILE'] == plan.profile and config['protocol'] == PROTOCOL
            and config['environment']['objective'] == plan.objective
            and config['environment']['reward_weights'] == dict(vehicle=weights[0], lane=weights[1], signal=0.)
            and config['perception']['loss_coefficients'] == dict(vehicle=1., lane=1., signal=0.)
            and settings['donor_protocol'] == config['perception']['stage1_donor_protocol'] == donor
            and settings['stage1_checkpoint_sha256'] == plan.donor_sha
            and settings['server']['port'] == plan.train_port
            and settings['server']['validation_port'] == plan.train_port + 10
            and settings['pm_schedule']['total_steps'] == 10008
            and config['budget']['search_timesteps'] == TARGET, 'Wrong arm, schedule, ports or donor')


def check_boundary(plan, start, stop):
    """Only a new 90/10 arm can enter at 18, and it must first recover to 36."""
    if plan.paired and start == 18:
        require(stop == 36, 'Recovery36 required')
        return
    require(36 <= start < stop <= min(start + SEGMENT, TARGET) and not (start % 18 or stop % 18),
            'Invalid rollout boundary')


def check_payloads(checkpoint, expected_sha):
    """Verify the pinned manifest before trusting its pair of payload hashes."""
    manifest = checkpoint / 'checkpoint.json'
    require(not (checkpoint / 'INCOMPLETE').exists() and not (checkpoint.parent / 'INCOMPLETE').exists()
            and not (checkpoint.parent / 'failure.json').exists(), 'Incomplete checkpoint or segment')
    require(digest(manifest) == expected_sha, 'Checkpoint receipt changed')
    receipt = read(manifest)
    require(set(receipt['sha256']) == {'policy.zip', 'training.pt'}, 'Incomplete pair')
    for name, expected in receipt['sha256'].items():
        require(digest(checkpoint / name) == expected, f'Corrupt {name}')
    return receipt


def completion(job, settings, start, plan):
    """Verify both rendered probes and the immutable endpoint of this exact arm."""
    output, stop = Path(settings['output']), settings['stop_timesteps']
    checkpoint = output / f'checkpoint-{stop:08d}'
    passed, summary = read(job / 'passed.json'), read(output / 'summary.json')
    require(passed['profile'] == plan.profile and passed['protocol'] == PROTOCOL and passed['status'] == 'passed'
            and passed['timesteps'] == stop and passed['checkpoint'] == str(checkpoint)
            and summary['initial_timesteps'] == start and summary['timesteps'] == stop
            and summary['status'] == 'completed_bounded_run' and summary['checkpoint_integrity_verified']
            and summary['latest_checkpoint'] == str(checkpoint), 'Missing or incorrect completion proof')
    for port, town in [(plan.train_port, 'Town03_Opt'), (plan.train_port + 10, 'Town05_Opt')]:
        probe = read(job / f'rgb-{port}.json')
        require(probe['status'] == 'passed' and probe['port'] == port and probe['map'] == town
                and probe['sensor_destroyed'] and probe['empty_async_restored'] and probe['rgb_std'] > 0
                and probe['frame'] in probe['ticks'], 'Incomplete owned RGB preflight')

    run = read(output / 'run.json')
    check_identity(plan, run['provenance']['profile'], settings)
    require(run['settings'] == settings and summary['stage1_checkpoint_sha256'] == plan.donor_sha
            and summary['donor_protocol'] == settings['donor_protocol'], 'Inconsistent run identity')
    return checkpoint, summary, run


def accept_smoke(job, settings, plan):
    """The first job has no parent. Its CUDA state is tested by recovery36 before RPC."""
    require(plan.paired and settings['resume'] is None and settings['stop_timesteps'] == 18,
            'Expected a new 90/10 first rollout')
    checkpoint, summary, run = completion(job, settings, 0, plan)
    pin = digest(checkpoint / 'checkpoint.json')
    receipt = check_payloads(checkpoint, pin)
    require(receipt['timesteps'] == 18 and receipt['provenance'] == run['provenance'],
            'Initial checkpoint identity changed')
    output = checkpoint.parent
    reference = lines(output / 'analysis.jsonl')[0]['reference']
    report = check_ledger(output, 0, 18, 0, [], reference, plan.objective)
    require(report['pm_updates'] == summary['pm_optimizer_steps'] == 2 * summary['fresh_scene_count']
            and summary['distinct_train_targets'] >= 2, 'Incorrect initial PM total')
    report.update(job=job.name, predecessor=None, checkpoint=str(checkpoint),
                  checkpoint_manifest_sha256=pin, sha256=receipt['sha256'], ppo_optimizer_steps=30)
    return report


def accept(job, settings, previous_sha, plan=LEGACY):
    """Validate the successful GPU job and its real ledger before preparing any successor."""
    start_path, output = Path(settings['resume']), Path(settings['output'])
    before = check_payloads(start_path, previous_sha)
    start, stop = before['timesteps'], settings['stop_timesteps']
    check_boundary(plan, start, stop)
    checkpoint, summary, run = completion(job, settings, start, plan)
    # Both CUDA round trips must refer to this job and to the exact payloads on disk.
    restored = read(job / 'cuda-restore.json')
    reloaded = read(job / 'cuda-reload.json')
    manifest_sha = reloaded['checkpoint_manifest_sha256']
    after = check_payloads(checkpoint, manifest_sha)
    require(before['provenance'] == run['provenance'] == after['provenance'],
            'Experiment provenance changed')
    for check, path, record, t, sha in [(restored, start_path, before, start, previous_sha),
                                        (reloaded, checkpoint, after, stop, manifest_sha)]:
        require(check['status'] == 'verified_cuda_restore' and job.name == 'job-' + check['job_id']
                and check['checkpoint'] == str(path) and check['checkpoint_manifest_sha256'] == sha
                and check['sha256'] == record['sha256'] and check['timesteps'] == record['timesteps'] == t
                and check['ppo_optimizer_steps'] == 30 * (t // 18) and check['scheduler_total_steps'] == 10008
                and check['scheduler_last_epoch'] == check['pm_updates'] == check['scene_draw_counter'] * 2,
                'Inconsistent CUDA proof')
    predecessor = start_path.parent
    initial_pm = read(predecessor / 'summary.json')['pm_optimizer_steps']
    report = check_ledger(output, start, stop, initial_pm,
                          lines(predecessor / 'rollouts.jsonl')[-1]['fifo_scene_ids'],
                          lines(predecessor / 'analysis.jsonl')[-1]['reference'], plan.objective)
    require(restored['pm_updates'] == initial_pm and report['pm_updates'] == reloaded['pm_updates'] ==
            summary['pm_optimizer_steps'] == 2 * summary['fresh_scene_count'], 'Incorrect PM total')
    report.update(job=job.name, predecessor=str(start_path), checkpoint=str(checkpoint),
                  checkpoint_manifest_sha256=manifest_sha, sha256=after['sha256'],
                  pm_lr=reloaded['pm_lr'], ppo_optimizer_steps=reloaded['ppo_optimizer_steps'])
    return report

# Preserve the vehicle arm's boundaries from 864 onward, with at most 24 rollouts per job.
STOPS = (432, 864, 1296, 1728, 1998, 2430, 2862, 3294, 3726, 4158, 4590, 5004)


def active_jobs():
    listing = subprocess.check_output(['qstat', '-u', os.environ['USER']], text=True)
    return [r.split()[0] for r in listing.splitlines() if r.split() and r.split()[0].isdigit()]


def wait_success(job_id):
    """Job disappearance alone is insufficient. Require final SGE accounting."""
    require(job_id.isdigit(), 'Invalid SGE job number')
    while job_id in active_jobs():
        time.sleep(45)
    for _ in range(30):
        query = subprocess.run(['qacct', '-j', job_id], text=True, capture_output=True)
        fields = {}
        for line in query.stdout.splitlines():
            parts = line.split()
            if len(parts) > 1 and parts[0] in ('jobnumber', 'failed', 'exit_status', 'hostname', 'end_time'):
                fields[parts[0]] = parts[1] if parts[0] != 'end_time' else ' '.join(parts[1:])
        if query.returncode == 0 and 'exit_status' in fields:
            require(fields.get('jobnumber') == job_id and fields.get('failed') == fields['exit_status'] == '0',
                    f'SGE did not report a successful predecessor: {fields}')
            print('Accounted', fields, flush=True)
            return fields
        time.sleep(30)
    raise RuntimeError('Missing successful accounting for ' + job_id)


def submit(op, base, root, previous, stop, plan=LEGACY):
    """Construct settings through the original runner and issue exactly one limited qsub."""
    start = previous['stop']
    check_boundary(plan, start, stop)
    checkpoint = Path(previous['checkpoint'])
    check_payloads(checkpoint, previous['checkpoint_manifest_sha256'])
    output = root / ('recovery36' if start == 18 else f'segment{start}-{stop}')
    settings = op / f'settings-{stop}.json'
    require(not output.exists() and not settings.exists(), 'Refusing to replace a segment or settings')
    original = op / 'settings-18.json' if plan.paired else base / 'scc-ppo5004-joint.json'
    require(digest(original) == plan.settings_sha, 'Original settings changed')
    env = os.environ.copy()
    env.update(EC518_SETTINGS=str(settings), EC518_JOINT_AUDIT=str(Path(__file__).resolve()),
               EC518_PARENT_SHA256=previous['checkpoint_manifest_sha256'])
    with (op / f'prepare-{stop}.log').open('x') as stream:
        subprocess.run([env['EC518_PYTHON'], '-B', '-m', 'av_rig_design.pipeline.experiment', plan.profile,
                        '--prepare-long-resume', str(settings), '--original-settings', str(original),
                        '--resume-checkpoint', str(checkpoint), '--output', str(output),
                        '--stop-timesteps', str(stop)], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    expected = dict(read(original), output=str(output), resume=str(checkpoint), stop_timesteps=stop)
    require(digest(original) == plan.settings_sha and read(settings) == expected, 'Prepared settings differ')
    for active in active_jobs():
        # The other arm can exit between the queue listing and the detail query.
        detail = subprocess.run(['qstat', '-j', active], text=True, capture_output=True)
        if detail.returncode:
            require(active not in active_jobs(), 'Unable to inspect active job ' + active)
            continue
        duplicate = str(root) in detail.stdout or (plan.profile in detail.stdout and
                    (not plan.paired or str(base / 'source') in detail.stdout))
        require(not duplicate, 'Another job for this arm is active: ' + active)
    newer = [p for p in root.glob('*/checkpoint-*/checkpoint.json') if int(p.parent.name.split('-')[-1]) > start]
    require(not newer, 'Newer checkpoint found. Review the existing continuation.')
    names = ('EC518_DEPLOY,EC518_PYTHON,EC518_CARLA_ROOT,EC518_SETTINGS,EC518_OUTPUT_ROOT,'
             'EC518_TORCH_HOME,EC518_VULKAN_SELECTOR,EC518_PROFILE,EC518_JOINT_AUDIT,EC518_PARENT_SHA256')
    name = f'v90_{plan.objective}_{stop}' if plan.paired else f'vl_joint_{stop}'
    launcher = (base / 'source/scripts' if plan.paired else op) / 'scc_mucar_v3.sh'
    command = ['qsub', '-terse', '-P', 'rlvn', '-N', name, '-pe', 'omp', '8',
               '-l', 'gpus=1,gpu_type=L40S,gpu_memory=48G,h_rt=02:00:00,mem_per_core=8G',
               '-l', 'h=!scc-502*', '-o', str(root), '-v', names, str(launcher)]
    job_id = subprocess.check_output(command, env=env, text=True).strip()
    require(job_id.isdigit(), f'Unexpected qsub output {job_id!r}. Inspect queue, do not retry.')
    with (op / f'job-{stop}.id').open('x') as stream:
        stream.write(job_id + '\n')
    print(time.strftime('%FT%T%z'), 'Submitted', job_id, start, '->', stop, output, flush=True)
    return job_id, expected


def chain(op, paired=False):
    """Follow the vehicle serial strategy. Any exception stops submission, without retry."""
    op = Path(op).resolve()
    base = op.parent
    root = Path(os.environ['EC518_OUTPUT_ROOT'])
    plan = plan_for_root(root)
    require(plan.paired == paired and os.environ['EC518_PROFILE'] == plan.profile
            and Path.cwd() == (base / 'source').resolve()
            and Path(os.environ['EC518_DEPLOY']).resolve() == Path.cwd(), 'Use the correct arm deployment')
    require(STOPS[-1] == TARGET and len(set(STOPS)) == len(STOPS), 'Invalid segment plan')
    with (op / 'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if paired:
            require(op.name == 'op-' + plan.objective and digest(op / 'settings-18.json') == plan.settings_sha,
                    'Wrong operator directory or initial settings')
            settings = read(op / 'settings-18.json')
            require(settings['output'] == str(root / 'smoke18'), 'Unexpected output path')
            job_id = (op / 'job-18.id').read_text().strip()
            previous_sha = None
            stops = (18, 36) + STOPS
        else:
            require(digest(base / 'scc-ppo5004-joint.json') == ORIGINAL_SETTINGS, 'Original settings changed')
            job_id = (op / 'qualification.id').read_text().strip()
            settings = read(op / 'settings-54.json')
            require(settings == dict(read(base / 'scc-ppo5004-joint.json'), stop_timesteps=54,
                                     output=str(root / 'qualify36-54')), 'Qualification settings changed')
            previous_sha = ROOT_RECEIPT
            stops = (54,) + STOPS
        print('Following', plan.root_name, 'from job', job_id, 'through', TARGET, flush=True)
        # Exclusive creation also prevents a second controller after an ambiguous qsub result.
        with (op / 'accepted.jsonl').open('x') as ledger:
            for index, stop in enumerate(stops):
                require(settings['stop_timesteps'] == stop, 'Stop differs from plan')
                account = wait_success(job_id)
                job = root / f'job-{job_id}'
                report = (accept_smoke(job, settings, plan) if stop == 18
                          else accept(job, settings, previous_sha, plan))
                report['accounting'] = account
                ledger.write(json.dumps(report, allow_nan=False) + '\n')
                ledger.flush()
                os.fsync(ledger.fileno())
                print(time.strftime('%FT%T%z'), 'Accepted', job_id, stop, report['diagnostics'][-1], flush=True)
                previous_sha = report['checkpoint_manifest_sha256']
                if stop == TARGET:
                    print('Completed all 5004 decisions for', plan.root_name, flush=True)
                    break
                job_id, settings = submit(op, base, root, report, stops[index + 1], plan)


if __name__ == '__main__':
    if sys.argv[1] in ('chain', 'chain90'):
        chain(sys.argv[2], paired=sys.argv[1] == 'chain90')
    else:
        check_restore(*sys.argv[1:])
