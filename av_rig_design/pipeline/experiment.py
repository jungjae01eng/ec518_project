"""A/B profiles and an explicitly bounded shared PPO development run.

Loading a profile never starts CARLA, constructs a model, or trains anything.
Run admission constructs CPU models and verifies assets without simulator RPC.
Execution requires an explicit option and an already allocated CARLA server.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys
from time import perf_counter, time

import numpy as np
import yaml

from av_rig_design.camera_design.rewards import REWARD_OBJECTIVES
from av_rig_design.camera_design.space import camera_action_spec, validate_rig
from av_rig_design.pipeline.environment import MultiTaskCameraEnv


def load_experiment_config(path, objective=None):
    """Validate the native search domain and shared protocol, with no runtime effects."""
    config = yaml.safe_load(Path(path).read_text())
    if config.get('version') != 1 or config.get('experiment') not in ('A', 'B'):
        raise ValueError('Expected a version-1 Experiment A or B profile')
    environment = config['environment']
    if objective is not None:
        environment['objective'] = objective
    if environment['objective'] not in REWARD_OBJECTIVES:
        raise ValueError('Unknown camera reward objective: ' + str(environment['objective']))
    annotation = config.get('canonical_annotations')
    if annotation is not None and (not isinstance(annotation, str) or not annotation.strip()):
        raise ValueError('Canonical annotations must be an explicit manifest path or null for fresh labels')
    single_cam = config['experiment'] == 'A'
    if (environment['single_cam'] is not single_cam
            or type(environment['episode_len']) is not int
            or environment['episode_len'] != (1 if single_cam else 6)):
        raise ValueError('A uses one camera decision; B uses up to six native decisions')
    if (type(environment['updates_per_case']) is not int
            or environment['updates_per_case'] != 1 or environment['cam_threshold'] != .5):
        raise ValueError('Shared profiles use one three-task update per case and the native placement threshold')
    weights = environment['reward_weights']
    if (set(weights) != {'vehicle', 'signal', 'lane'} or
            any(not np.isfinite(value) or value < 0 for value in weights.values()) or sum(weights.values()) <= 0):
        raise ValueError('Declare finite nonnegative weights for all reward components')
    coefficients = config['perception']['loss_coefficients']
    if (config['perception']['architecture'] != 'MultiTaskPerception'
            or not isinstance(coefficients, dict)
            or set(coefficients) != {'vehicle', 'signal', 'lane'}
            or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                   for value in coefficients.values())):
        raise ValueError('Every objective uses the same PM and all three supervised losses')
    # Unchosen research budgets stay explicit; preparation is not an execution gate.
    ppo = config['ppo']
    if (type(ppo['n_steps']) is not int or ppo['n_steps'] < 2 or type(ppo['batch_size']) is not int
            or ppo['batch_size'] < 2 or ppo['n_steps'] % ppo['batch_size']
            or type(ppo['n_epochs']) is not int or ppo['n_epochs'] < 1
            or not np.isfinite(ppo['learning_rate']) or ppo['learning_rate'] <= 0):
        raise ValueError('Invalid single-environment PPO rollout/update settings')
    for key, value in config['budget'].items():
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError('Budget must be a positive integer or explicitly unchosen: '+key)
    steps = config['budget']['search_timesteps']
    if steps is not None and steps % ppo['n_steps']:
        raise ValueError('Checkpoint/search chunks must finish whole PPO rollouts')
    reference = config['references']
    reference['fixed_rig'] = validate_rig(reference['fixed_rig'], single_cam)
    if type(reference['random_count']) is not int or reference['random_count'] < 1:
        raise ValueError('Keep at least one held-fixed random reference')
    if type(reference['seed']) is not int or reference['seed'] < 0:
        raise ValueError('Declare a nonnegative reference seed independent of scene seeds')
    if not np.isfinite(config['evaluation_threshold']) or not 0 <= config['evaluation_threshold'] <= 1:
        raise ValueError('Invalid BEV threshold')
    return config


def describe_config(config):
    """Report configuration completeness without asserting model or simulator readiness."""
    pending = [key for key, value in config['budget'].items() if value is None]
    if not config['perception']['common_checkpoint']:
        pending.append('useful training-only common_checkpoint')
    ranges, fixed = camera_action_spec(config['environment']['single_cam'])
    return dict(experiment=config['experiment'], objective=config['environment']['objective'],
        environment=config['environment'], ppo=config['ppo'], native_action_ranges=ranges,
        target_protocol='canonical_static_lane_v1' if config.get('canonical_annotations') else 'fresh_same_frame_v1',
        canonical_annotations=config.get('canonical_annotations'),
        fixed_mount_dimensions=dict(fixed, roll=0.), reference_camera_count=len(config['references']['fixed_rig']),
        pending=pending, configuration_complete=not pending,
        limitations='Preparation only. Review live readiness, checkpoint provenance, reward calibration and equal adaptation before research runs.')


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _close_preserving_error(resource, primary_error=None):
    """Report secondary cleanup failures without replacing the original error."""
    try:
        resource.close()
    except BaseException as cleanup_error:
        if primary_error is None:
            raise
        print('Resource cleanup also failed: ' + repr(cleanup_error), file=sys.stderr)


def sensor_diagnostic_writer(path, *, phase='learning'):
    """Return a lazy per-event JSONL writer; construction never creates output.

    Closing each append flushes evidence even when the current capture fails.
    Simulation frame time stays in the event; recorded_at_unix is wall time.
    """
    path = Path(path)
    def record(event):
        value = dict(event, phase=phase, recorded_at_unix=time())
        line = json.dumps(value, allow_nan=False)
        with path.open('a') as stream:
            stream.write(line + '\n')
            stream.flush()
    return record


def load_run_settings(path, config):
    """Read explicit development-run inputs; this function does no model or RPC work.

    Paths are absolute so a saved admission record has no working-directory
    ambiguity. Stop is cumulative PPO decisions; the PM horizon is fixed across
    chunks and resumes, including decisions that produce no cameras or updates.
    The current runtime's BEV reward threshold is fixed at 0.4.
    """
    if config['evaluation_threshold'] != .4:
        raise ValueError('The current shared PPO runtime uses the fixed BEV threshold 0.4')
    settings = json.loads(Path(path).read_text())
    required = {'version', 'dataset_root', 'panels', 'canonical_annotations',
        'perception_checkpoint', 'policy_initializer', 'pm_schedule', 'chunk_timesteps',
        'stop_timesteps', 'perception_device', 'policy_device', 'output', 'resume', 'server'}
    optional = {'sensor_receive_timeout'}
    if (not isinstance(settings, dict) or not required <= set(settings) or set(settings) - required - optional
            or type(settings['version']) is not int or settings['version'] != 1):
        raise ValueError('Expected complete version-1 bounded run settings')
    if 'sensor_receive_timeout' in settings:
        budget = settings['sensor_receive_timeout']
        if (isinstance(budget, bool) or not isinstance(budget, (int, float))
                or not np.isfinite(budget) or budget <= 0):
            raise ValueError('Sensor receive timeout must be a finite positive number')
    for key in ('dataset_root', 'panels', 'canonical_annotations', 'perception_checkpoint',
                'policy_initializer', 'output', 'resume'):
        value = settings[key]
        if value is None and key in ('canonical_annotations', 'resume'):
            continue
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            raise ValueError('Declare an absolute path: ' + key)
        if key == 'output' and Path(value).is_symlink():
            raise ValueError('Output must be a fresh directory, not a symlink')
        settings[key] = str(Path(value).expanduser().resolve())
    if not Path(settings['dataset_root']).is_dir():
        raise ValueError('Dataset root must exist')
    for key in ('panels', 'perception_checkpoint', 'policy_initializer', 'canonical_annotations'):
        if settings[key] is not None and not Path(settings[key]).is_file():
            raise ValueError('Required input file is absent: ' + key)
    for profile_key, setting_key in (('canonical_annotations', 'canonical_annotations'),
                                    ('common_checkpoint', 'perception_checkpoint')):
        declared = config.get(profile_key) if profile_key == 'canonical_annotations' else config['perception'][profile_key]
        if declared and str(Path(declared).expanduser().resolve()) != settings[setting_key]:
            raise ValueError('Run inputs disagree with profile: ' + profile_key)
    output = Path(settings['output'])
    if (output.exists() or output.is_relative_to(Path(settings['dataset_root']))
            or settings['resume'] is not None and output.is_relative_to(Path(settings['resume']))):
        raise ValueError('Use a fresh output directory outside the dataset and resume bundle')

    # Keep capture panels restricted to the two development partitions.
    panels = json.loads(Path(settings['panels']).read_text())
    if (not isinstance(panels, dict) or set(panels) != {'train', 'design_validation'}
            or any(not isinstance(cases, list) or not cases for cases in panels.values())):
        raise ValueError('Declare nonempty TRAIN and design-validation panels only')
    settings['panel_specification'] = panels
    chunk, stop = settings['chunk_timesteps'], settings['stop_timesteps']
    if (type(chunk) is not int or chunk < 1 or chunk % config['ppo']['n_steps']
            or type(stop) is not int or stop < 1 or stop % chunk):
        raise ValueError('Chunk and cumulative stop must finish the unchanged whole-rollout schedule')
    budget = config['budget']['search_timesteps']
    if budget is not None and stop > budget:
        raise ValueError('Cumulative stop exceeds the profile search budget')
    schedule = settings['pm_schedule']
    if (not isinstance(schedule, dict) or set(schedule) != {'max_lr', 'weight_decay', 'total_steps'}
            or any(isinstance(schedule[key], bool) or not isinstance(schedule[key], (int, float))
                   or not np.isfinite(schedule[key]) for key in ('max_lr', 'weight_decay'))
            or schedule['max_lr'] <= 0 or schedule['weight_decay'] < 0
            or type(schedule['total_steps']) is not int
            or schedule['total_steps'] < max(2, stop * len(panels['train']) * config['environment']['updates_per_case'])):
        raise ValueError('Declare a finite PM schedule covering every possible TRAIN update to the stop')
    for key in ('perception_device', 'policy_device'):
        if not isinstance(settings[key], str) or re.fullmatch(r'cpu|cuda(?::[0-9]+)?', settings[key]) is None:
            raise ValueError('Declare cpu or an explicit CUDA device: ' + key)
    server = settings['server']
    if (not isinstance(server, dict) or set(server) not in ({'host', 'port', 'owned'}, {'host', 'port', 'owned', 'validation_port'})
            or not isinstance(server['host'], str) or not server['host'].strip()
            or type(server['port']) is not int or not 1 <= server['port'] <= 65533
            or any(port in (2040, 2041, 2042) for port in range(server['port'], server['port'] + 3))
            or server['owned'] is not True):
        raise ValueError('Declare exclusive ownership of a non-collection CARLA server')
    if 'validation_port' in server:
        validation_port = server.get('validation_port')
        if (type(validation_port) is not int or not 1 <= validation_port <= 65533
                or abs(validation_port - server['port']) < 3
                or any(endpoint in (2040, 2041, 2042)
                       for endpoint in range(validation_port, validation_port + 3))):
            raise ValueError('Use a separate non-collection port block for validation CARLA')
    return settings


def _load_components(config, settings, device):
    """Use the native PM handoff and existing live provider without connecting."""
    from av_rig_design.simulation.provider import CarlaCaptureProvider, ExclusiveCarlaOwner, FixedMapCarlaOwners
    # Defer model and simulator imports until explicit run admission.
    from av_rig_design.perception.cvt import load_multitask_from_stage2
    from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
    from av_rig_design.simulation.labels import load_dataset_plan

    relocated = ({'stage1_checkpoint_path': settings['policy_initializer']}
                 if 'validation_port' in settings['server'] else {})
    perception = load_multitask_from_stage2(settings['perception_checkpoint'], device=device, **relocated)
    plan = load_dataset_plan(Path(settings['dataset_root']) / 'generation_config.yaml')
    maps = {role: plan['splits'][split]['map_name'] for role, split in
            (('train', 'train'), ('design_validation', 'val'))}
    owner_class = FixedMapCarlaOwners if 'validation_port' in settings['server'] else ExclusiveCarlaOwner
    owner = owner_class(maps=maps, **settings['server'])
    try:
        capture_options = {}
        if 'sensor_receive_timeout' in settings:
            capture_options = dict(sensor_receive_timeout=settings['sensor_receive_timeout'],
                sensor_diagnostics=sensor_diagnostic_writer(Path(settings['output']) / 'sensor-waits.jsonl'))
        provider = CarlaCaptureProvider.from_dataset(settings['dataset_root'], settings['panel_specification'],
            owner, single_cam=config['environment']['single_cam'],
            canonical_annotations=settings['canonical_annotations'], **capture_options)
    except BaseException as error:
        _close_preserving_error(owner, error)
        raise
    policy_kwargs = dict(features_extractor_class=BEVFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=2048, ckpt_path=settings['policy_initializer']))
    return perception, provider, policy_kwargs


class _LedgerCameraEnv(MultiTaskCameraEnv):
    """Retain terminal rigs before DummyVecEnv resets an episode automatically."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transitions = []

    def step(self, action):
        decision, started = self.steps + 1, perf_counter()
        self.capture_seconds = dict(train=0., design_validation=0.)
        observation, reward, done, info = super().step(action)
        self.transitions.append(dict(episode_decision=decision, action=np.asarray(action).tolist(),
            reward=float(reward), terminal=bool(done), information=deepcopy(info),
            capture_queries=len(info.get('training_scene_ids', [])) + len(info.get('validation_scene_ids', [])),
            pm_updates=info['optimizer_steps_after'] - info['optimizer_steps_before'],
            capture_seconds=dict(self.capture_seconds),
            seconds=perf_counter() - started))
        return observation, reward, done, info

    def _capture(self, role):
        # Includes remote RGB transfer, labels, and provider checks; excludes PM fitting.
        started = perf_counter()
        cases = super()._capture(role)
        self.capture_seconds[role] += perf_counter() - started
        return cases


def _prepare_run(config, settings, *, components=None, admission=False):
    """Construct the shared objects; injection is limited to CPU execution fixtures."""
    import torch
    from stablebaselines3 import PPO
    from stablebaselines3.common.vec_env import DummyVecEnv

    fixture = components is not None
    if fixture and (settings['perception_device'] != 'cpu' or settings['policy_device'] != 'cpu'):
        raise ValueError('Injected components are CPU fixtures only')
    perception, provider, policy_kwargs = components if fixture else _load_components(
        config, settings, 'cpu' if admission else settings['perception_device'])
    environment = None
    try:
        input_hashes = {key: _file_sha256(settings[key]) if settings[key] is not None else None
                       for key in ('panels', 'canonical_annotations', 'perception_checkpoint', 'policy_initializer')}
        initializer_hash = input_hashes['policy_initializer']
        handoff = deepcopy(getattr(perception, 'stage2_provenance', {}))
        if handoff.get('stage1_checkpoint_sha256', initializer_hash) != initializer_hash:
            raise ValueError('Policy initializer differs from the PM retained Stage 1 lineage')
        if handoff.get('checkpoint_sha256', input_hashes['perception_checkpoint']) != input_hashes['perception_checkpoint']:
            raise ValueError('Stage 2 handoff identity differs from the declared PM file')
        schedule = settings['pm_schedule']
        optimizer = torch.optim.AdamW(perception.parameters(), lr=schedule['max_lr'],
                                     weight_decay=schedule['weight_decay'])
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=schedule['max_lr'],
            total_steps=schedule['total_steps'], div_factor=10, pct_start=.3,
            final_div_factor=10, cycle_momentum=False)
        environment = _LedgerCameraEnv(perception, optimizer, scheduler, provider,
            allow_replay=fixture, loss_coefficients=config['perception']['loss_coefficients'],
            **config['environment'])
        # Preserve the loaded encoder in every objective. Actor/critic and extra
        # policy convolutions keep their default PyTorch initialization instead
        # of PPO recursively applying orthogonal initialization to all modules.
        policy_kwargs = dict(policy_kwargs, ortho_init=False)
        provenance = dict(format_version=1, profile=deepcopy(config),
            inputs=input_hashes,
            provider=deepcopy(provider.provenance), pm_handoff=handoff,
            policy_ortho_init=False,
            pm_schedule=deepcopy(schedule), chunk_timesteps=settings['chunk_timesteps'],
            devices={key: settings[key] for key in ('perception_device', 'policy_device')},
            scope='injected_cpu_fixture' if fixture else 'bounded_live_development')
        if 'sensor_receive_timeout' in settings:
            provenance['runtime_capture'] = dict(sensor_receive_timeout=settings['sensor_receive_timeout'])
        model = None
        if admission or settings['resume'] is None:
            model = PPO('MultiInputPolicy', DummyVecEnv([lambda: environment]),
                policy_kwargs=policy_kwargs, device='cpu' if admission else settings['policy_device'], **config['ppo'])
        return environment, model, provenance
    except BaseException as error:
        _close_preserving_error(environment if environment is not None else provider, error)
        raise


def _resume_boundary(settings, provenance):
    """Check immutable bundle files without applying state or initializing CUDA."""
    if settings['resume'] is None:
        return 0
    directory = Path(settings['resume'])
    manifest = json.loads((directory / 'checkpoint.json').read_text())
    if ((directory / 'INCOMPLETE').exists() or manifest.get('format_version') != 1
            or set(manifest.get('sha256', {})) != {'policy.zip', 'training.pt'}
            or manifest.get('provenance') != provenance
            or manifest.get('chunk_size') != settings['chunk_timesteps']
            or type(manifest.get('timesteps')) is not int or manifest['timesteps'] <= 0
            or manifest['timesteps'] % settings['chunk_timesteps']
            or manifest['timesteps'] >= settings['stop_timesteps']):
        raise ValueError('Resume bundle identity or completed chunk boundary differs')
    if any(_file_sha256(directory / name) != expected for name, expected in manifest['sha256'].items()):
        raise ValueError('Resume bundle checksum differs')
    return manifest['timesteps']


def admit_run(config, settings, *, components=None):
    """Verify CPU construction and files only; no captures, fitting or output writes."""
    environment, model, provenance = _prepare_run(config, settings, components=components, admission=True)
    primary_error = None
    try:
        completed = _resume_boundary(settings, provenance)
        return dict(status='admitted_without_rpc', provenance=provenance, completed_timesteps=completed,
            stop_timesteps=settings['stop_timesteps'], chunk_timesteps=settings['chunk_timesteps'],
            maximum_pm_updates=settings['stop_timesteps'] * len(settings['panel_specification']['train']),
            limitations='CPU construction and file admission only. GPU execution, live matching, resume application, useful PM quality, rig selection, equal adaptation and TEST evaluation are not verified.')
    except BaseException as error:
        primary_error = error
        raise
    finally:
        _close_preserving_error(environment, primary_error)


def _require_policy_device(model, requested_device):
    """Reject execution fallback; generic CUDA accepts its resolved device index."""
    import torch
    requested = torch.device(requested_device)
    actual = model.policy.device
    if (actual.type != requested.type
            or requested.index is not None and actual.index != requested.index):
        raise ValueError('Policy execution device differs from the requested device: '
                         + str(actual) + ' != ' + str(requested))


def execute_run(config, settings, *, components=None):
    """Run only the declared chunks and save paired state; never select a final rig.

    Use a fresh output for each invocation, including resume. Each output names
    its predecessor and preserves per-decision PM updates/query cost. A partially
    restored target is discarded by the existing shared checkpoint loader.
    """
    from av_rig_design.camera_design.ppo import learn_multitask_chunk, load_multitask_checkpoint, save_multitask_checkpoint
    environment, model, provenance = _prepare_run(config, settings, components=components)
    primary_error = None
    run_logger = None
    try:
        completed = _resume_boundary(settings, provenance)
        output = Path(settings['output'])
        output.mkdir(parents=True, exist_ok=False)
        marker = output / 'INCOMPLETE'
        marker.write_text('A bounded run is complete only after summary.json and marker removal.\n')
        (output / 'run.json').write_text(json.dumps(dict(settings=settings, provenance=provenance), indent=2, allow_nan=False) + '\n')
        if settings['resume'] is not None:
            model = load_multitask_checkpoint(settings['resume'], environment,
                device=settings['policy_device'], expected_provenance=provenance)
        # Vendored PPO may silently resolve an unavailable CUDA request to CPU.
        _require_policy_device(model, settings['policy_device'])
        from stablebaselines3.common.logger import configure
        run_logger = configure(str(output), format_strings=['stdout'])
        model.set_logger(run_logger)
        chunks, queries, updates, started = [], 0, 0, perf_counter()
        with (output / 'transitions.jsonl').open('x') as ledger:
            while model.num_timesteps < settings['stop_timesteps']:
                before, chunk_started = model.num_timesteps, perf_counter()
                environment.transitions.clear()
                timing = {}
                learn_multitask_chunk(model, settings['chunk_timesteps'], timing=timing)
                if len(environment.transitions) != settings['chunk_timesteps']:
                    raise RuntimeError('Transition ledger does not match the completed PPO chunk')
                checkpoint = save_multitask_checkpoint(output / ('checkpoint-%08d' % model.num_timesteps), model, provenance)
                for offset, record in enumerate(environment.transitions):
                    record['timestep'] = before + offset + 1
                    ledger.write(json.dumps(record, allow_nan=False) + '\n')
                    queries += record['capture_queries']
                    updates += record['pm_updates']
                ledger.flush()
                chunks.append(dict(timesteps=model.num_timesteps, optimizer_steps=environment.optimizer_steps,
                    checkpoint=str(checkpoint), seconds=perf_counter() - chunk_started,
                    timing_seconds=dict(timing, capture=sum(sum(row['capture_seconds'].values())
                                                           for row in environment.transitions))))
        summary = dict(status='completed_bounded_run', scope=provenance['scope'],
            initial_timesteps=completed, timesteps=model.num_timesteps, optimizer_steps=environment.optimizer_steps,
            pm_updates_this_run=updates, capture_queries_this_run=queries, chunks=chunks,
            seconds=perf_counter() - started, provenance=provenance,
            limitations='Pre-fit path-dependent search rewards; PM persists across episodes; empty rigs skip fitting. No selected-rig claim, final equal adaptation, TEST scoring, useful-quality claim or live world/pixel replay guarantee.')
        # Completion also requires verified cleanup of the owned capture boundary.
        environment.close()
        (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        marker.unlink()
        return summary
    except BaseException as error:
        primary_error = error
        raise
    finally:
        cleanup_error = primary_error
        try:
            _close_preserving_error(environment, primary_error)
        except BaseException as error:
            cleanup_error = error
            raise
        finally:
            if run_logger is not None:
                _close_preserving_error(run_logger, cleanup_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--objective', choices=REWARD_OBJECTIVES)
    parser.add_argument('--run-settings', help='Version-1 JSON; default admits CPU construction without RPC')
    parser.add_argument('--execute', action='store_true', help='Capture/train only the declared bounded chunks')
    args = parser.parse_args()
    config = load_experiment_config(args.config, args.objective)
    if args.execute and not args.run_settings:
        parser.error('--execute requires --run-settings')
    if args.run_settings:
        settings = load_run_settings(args.run_settings, config)
        result = execute_run(config, settings) if args.execute else admit_run(config, settings)
    else:
        result = describe_config(config)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
