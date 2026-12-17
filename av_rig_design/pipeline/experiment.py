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
    if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        from av_rig_design.pipeline.fresh_experiment import validate_config
        return validate_config(config, objective)
    long_bank = config.get('protocol') == 'vehicle_bank_long_v1'
    vehicle_bank = config.get('protocol') in ('vehicle_bank_v1', 'vehicle_bank_long_v1')
    if config.get('protocol') not in (None, 'vehicle_bank_v1', 'vehicle_bank_long_v1'):
        raise ValueError('Unknown experiment protocol')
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
    if vehicle_bank:
        if (environment.get('supervision') != 'vehicle' or environment['objective'] != 'vehicle'
                or weights != dict(vehicle=1., lane=0., signal=0.)
                or config['perception']['architecture'] != 'VehicleOnlyPerception'
                or coefficients != dict(vehicle=1., lane=0., signal=0.)
                or config.get('canonical_annotations') is not None):
            raise ValueError('Vehicle bank uses only vehicle supervision/reward and fresh NPC targets')
    elif (config['perception']['architecture'] != 'MultiTaskPerception'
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
    if long_bank:
        sampling = config.get('sampling')
        checkpoints = config.get('checkpoints')
        if (steps != 5004 or ppo['n_steps'] != 18 or ppo['batch_size'] != 6
                or ppo['n_epochs'] != 10 or ppo['learning_rate'] != .0003
                or not isinstance(sampling, dict)
                or set(sampling) != {'train_cases_per_decision', 'seed'}
                or sampling['train_cases_per_decision'] != 6
                or type(sampling['seed']) is not int or sampling['seed'] < 0
                or not isinstance(checkpoints, dict)
                or checkpoints != dict(analysis_interval=108, recovery_interval=18, recovery_keep=2)):
            raise ValueError('Long vehicle profile must preserve the declared 5,004-decision protocol')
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
    vehicle_bank = config.get('protocol') in ('vehicle_bank_v1', 'vehicle_bank_long_v1')
    pending = [key for key, value in config['budget'].items() if value is None]
    if not config['perception']['common_checkpoint']:
        pending.append('useful training-only common_checkpoint')
    ranges, fixed = camera_action_spec(config['environment']['single_cam'])
    return dict(experiment=config['experiment'], objective=config['environment']['objective'],
        environment=config['environment'], ppo=config['ppo'], native_action_ranges=ranges,
        target_protocol=(config['protocol'] if vehicle_bank or config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1') else
                         'canonical_static_lane_v1' if config.get('canonical_annotations') else 'fresh_same_frame_v1'),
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
    if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        from av_rig_design.pipeline.fresh_experiment import load_settings
        return load_settings(path, config)
    if config['evaluation_threshold'] != .4:
        raise ValueError('The current shared PPO runtime uses the fixed BEV threshold 0.4')
    settings = json.loads(Path(path).read_text())
    required = {'version', 'dataset_root', 'panels', 'canonical_annotations',
        'perception_checkpoint', 'policy_initializer', 'pm_schedule', 'chunk_timesteps',
        'stop_timesteps', 'perception_device', 'policy_device', 'output', 'resume', 'server'}
    long_bank = config.get('protocol') == 'vehicle_bank_long_v1'
    vehicle_bank = config.get('protocol') in ('vehicle_bank_v1', 'vehicle_bank_long_v1')
    optional = {'sensor_receive_timeout'} | ({'baseline_receipt', 'freeze_pm_at_schedule'} if vehicle_bank else set())
    if (not isinstance(settings, dict) or not required <= set(settings) or set(settings) - required - optional
            or type(settings['version']) is not int or settings['version'] != 1):
        raise ValueError('Expected complete version-1 bounded run settings')
    if vehicle_bank:
        if 'freeze_pm_at_schedule' in settings and (long_bank or settings['freeze_pm_at_schedule'] is not True
                or settings['resume'] is None or settings['stop_timesteps'] != 36):
            raise ValueError('PM freeze is only supported for the bounded decision-36 continuation')
        receipt = settings.get('baseline_receipt')
        if not isinstance(receipt, str) or not Path(receipt).is_absolute():
            raise ValueError('Vehicle bank requires an absolute frozen-baseline receipt path')
        settings['baseline_receipt'] = str(Path(receipt).resolve())
        if settings['canonical_annotations'] is not None:
            raise ValueError('Vehicle bank does not use canonical multitask annotations')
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
    if vehicle_bank:
        if long_bank:
            from av_rig_design.simulation.vehicle_bank_long import load_long_bank as load_bank
        else:
            from av_rig_design.simulation.vehicle_bank import load_bank
        bank = load_bank(settings['panels'])
        # Runtime geometry arrays remain private to the provider, never JSON settings.
        panels = {role: [{key: value for key, value in entry.items() if not key.startswith('_')}
                         for entry in entries] for role, entries in bank['panels'].items()}
    else:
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
    if budget is not None and stop > budget and not (not long_bank and vehicle_bank and settings.get('freeze_pm_at_schedule') is True
                                                     and budget == 18 and stop == 36):
        raise ValueError('Cumulative stop exceeds the profile search budget')
    schedule = settings['pm_schedule']
    if (not isinstance(schedule, dict) or set(schedule) != {'max_lr', 'weight_decay', 'total_steps'}
            or any(isinstance(schedule[key], bool) or not isinstance(schedule[key], (int, float))
                   or not np.isfinite(schedule[key]) for key in ('max_lr', 'weight_decay'))
            or schedule['max_lr'] <= 0 or schedule['weight_decay'] < 0
            or type(schedule['total_steps']) is not int
            or (long_bank and schedule['total_steps'] != 5004 * config['sampling']['train_cases_per_decision'])
            or schedule['total_steps'] < max(2, (18 if settings.get('freeze_pm_at_schedule') else stop)
                                           * (config['sampling']['train_cases_per_decision'] if long_bank else len(panels['train']))
                                           * config['environment']['updates_per_case'])):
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
    if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        from av_rig_design.pipeline.fresh_experiment import load_components
        return load_components(config, settings, device)
    from av_rig_design.simulation.provider import CarlaCaptureProvider, ExclusiveCarlaOwner, FixedMapCarlaOwners
    # Defer model and simulator imports until explicit run admission.
    from av_rig_design.perception.cvt import load_multitask_from_stage2
    from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
    from av_rig_design.simulation.labels import load_dataset_plan

    if config.get('protocol') in ('vehicle_bank_v1', 'vehicle_bank_long_v1'):
        from av_rig_design.perception.cvt import load_vehicle_from_stage1
        long_bank = config.get('protocol') == 'vehicle_bank_long_v1'
        if long_bank:
            from av_rig_design.simulation.vehicle_bank_long import load_long_bank as load_bank, LongVehicleBankProvider
            from av_rig_design.simulation.vehicle_bank_replay import render_entry as replay_entry
        else:
            from av_rig_design.simulation.vehicle_bank import load_bank, VehicleBankProvider
        if _file_sha256(settings['perception_checkpoint']) != _file_sha256(settings['policy_initializer']):
            raise ValueError('Vehicle PM and policy must start from the same verified vehicle checkpoint')
        bank = load_bank(settings['panels'])
        perception = load_vehicle_from_stage1(settings['perception_checkpoint'], device=device)
        owner_class = FixedMapCarlaOwners if 'validation_port' in settings['server'] else ExclusiveCarlaOwner
        owner = owner_class(maps=bank['maps'], **settings['server'])
        try:
            provider = (LongVehicleBankProvider(settings['panels'], owner,
                sampling_seed=config['sampling']['seed'], capture_fn=replay_entry) if long_bank else
                VehicleBankProvider(settings['panels'], owner))
            # This bounded smoke declares no final TEST cohort. Keep the shared
            # environment's three-way partition/disjointness checks intact.
            provider.partitions.setdefault('test', set())
        except BaseException as error:
            _close_preserving_error(owner, error)
            raise
        policy_kwargs = dict(features_extractor_class=BEVFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=2048, ckpt_path=settings['policy_initializer']))
        return perception, provider, policy_kwargs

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
        self.progress_path = kwargs.pop('progress_path', None)
        super().__init__(*args, **kwargs)
        self.transitions = []
        self.progress_offset = 0

    def step(self, action):
        decision, started = self.steps + 1, perf_counter()
        cameras_before = len(self.cameras)
        self.capture_seconds = dict(train=0., design_validation=0.)
        observation, reward, done, info = super().step(action)
        self.transitions.append(dict(episode_decision=decision, action=np.asarray(action).tolist(),
            reward=float(reward), terminal=bool(done), information=deepcopy(info),
            capture_queries=len(info.get('training_scene_ids', [])) + len(info.get('validation_scene_ids', [])),
            pm_updates=info['optimizer_steps_after'] - info['optimizer_steps_before'],
            capture_seconds=dict(self.capture_seconds),
            seconds=perf_counter() - started))
        if self.progress_path is not None:
            # Live progress is not a resumable checkpoint; only a whole rollout is.
            with Path(self.progress_path).open('a') as stream:
                progress = dict(decision=self.progress_offset + len(self.transitions),
                    episode_decision=decision, cameras=len(self.cameras),
                    pm_updates=self.optimizer_steps, reward=float(reward),
                    pm_frozen=info.get('pm_frozen', False),
                    pm_updated_this_decision=info.get('pm_updated_this_decision', 0),
                    action=np.asarray(action).tolist(), seconds=perf_counter() - started)
                if info.get('transition_protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
                    scene = info.get('scene_metadata') or {}
                    progress.update(cameras_before=cameras_before,
                        scene_id=scene.get('scene_id'), scene_seed=scene.get('scene_seed'),
                        selected_waypoint_index=(scene.get('ego_spawn_attempts') or [{}])[-1].get('selected_waypoint_index'),
                        rejected_ego_candidates=scene.get('ego_spawn_rejections', 0),
                        requested_npcs=scene.get('requested_npcs'), actual_npcs=scene.get('actual_npcs'),
                        vehicle_mask_sha256=scene.get('vehicle_mask_sha256'),
                        vehicle_positive_cells=scene.get('vehicle_positive_cells'),
                        rgb_frame_ids=scene.get('rgb_frame_ids'), snapshot_frame=scene.get('snapshot_frame'),
                        fifo_scene_ids=[c['metadata']['scene_id'] for c in self.fresh_fifo],
                        fifo_occupancy=len(self.fresh_fifo),
                        pm_losses=[report['loss'] for report in info.get('training', [])],
                        scheduler_steps=self.scheduler.last_epoch if self.scheduler is not None else None)
                if self.supervision == 'vehicle_lane':
                    progress['reward_components'] = info.get('reward_components')
                    progress['lane_target_hashes'] = info.get('training_lane_hashes', [])
                    progress['pm_task_losses'] = [report.get('per_sample') for report in info.get('training', [])]
                stream.write(json.dumps(progress, allow_nan=False) + '\n')
            metric = 'reward' if self.supervision == 'vehicle_lane' else 'vehicle IoU'
            print('Decision %d: %d cameras, %d PM updates, %s %.6f' %
                  (self.progress_offset + len(self.transitions), len(self.cameras), self.optimizer_steps, metric, reward), flush=True)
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
        handoff = deepcopy(getattr(perception, 'vehicle_provenance',
                                   getattr(perception, 'stage1_provenance', getattr(perception, 'stage2_provenance', {}))))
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
        bn_adaptation = (settings.get('pm_bn_mode', 'normal')
                         if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1') else 'normal')
        environment = _LedgerCameraEnv(perception, optimizer, scheduler, provider,
            allow_replay=fixture, loss_coefficients=config['perception']['loss_coefficients'],
            bn_adaptation=bn_adaptation,
            progress_path=(str(Path(settings['output']) / 'progress.jsonl')
                           if config.get('protocol') in ('vehicle_bank_v1', 'vehicle_bank_long_v1', 'mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1') and not admission else None),
            record_train_iou=config.get('protocol') in ('vehicle_bank_long_v1', 'mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'),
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
        if config.get('protocol') == 'vehicle_bank_long_v1' and not fixture:
            source_root = Path(__file__).resolve().parents[1]
            provenance['runner_source_sha256'] = {name: _file_sha256(source_root / name)
                for name in ('pipeline/experiment.py', 'pipeline/environment.py',
                             'camera_design/ppo.py', 'camera_design/space.py',
                             'camera_design/rewards.py', 'camera_design/policy_features.py',
                             'perception/cvt.py', 'perception/model.py',
                             'perception/training.py', 'evaluation/metrics.py',
                             'simulation/vehicle_bank_long.py',
                             'simulation/vehicle_bank_replay.py')}
        if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
            source_root = Path(__file__).resolve().parents[1]
            if 'donor_protocol' in settings:
                if handoff.get('protocol') != settings['donor_protocol']:
                    raise ValueError('Exploratory donor protocol differs from the PM handoff')
                provenance['donor_protocol'] = settings['donor_protocol']
            if 'pm_bn_mode' in settings:
                from av_rig_design.pipeline.fresh_experiment import donor_bn_state_sha256
                provenance['pm_batchnorm'] = dict(mode=settings['pm_bn_mode'],
                    donor_bn_state_sha256=donor_bn_state_sha256(perception),
                    donor_checkpoint_sha256=input_hashes['perception_checkpoint'])
            provenance['fresh_scene_spec_sha256'] = _file_sha256(settings['fresh_scene'])
            if not fixture:
                from av_rig_design.pipeline.fresh_experiment import _provider_types
                _, _, bank_loader = _provider_types(config)
                development_bank = bank_loader(settings['panels'])
                provenance['development_acquisition_compatibility'] = development_bank['_v3_compatibility']
            provenance['runner_source_sha256'] = {str(path.relative_to(source_root)): _file_sha256(path)
                for package in ('pipeline', 'perception', 'camera_design', 'simulation', 'evaluation',
                                'data_collection', 'cross_view_transformers', 'stablebaselines3')
                for path in sorted((source_root / package).rglob('*.py'))}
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
            maximum_pm_updates=settings['pm_schedule']['total_steps'],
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


def _baseline_identity(config, settings):
    """Bind the frozen comparison to these inputs, camera geometry and protocol."""
    return dict(profile=deepcopy(config), inputs={key: _file_sha256(settings[key])
        for key in ('panels', 'perception_checkpoint', 'policy_initializer')},
        fixed_six=config['references']['fixed_rig'],
        fixed_one=config['references']['fixed_rig'][:1], threshold=.4)


def _require_vehicle_baseline(config, settings):
    receipt = json.loads(Path(settings['baseline_receipt']).read_text())
    long_bank = config.get('protocol') == 'vehicle_bank_long_v1'
    expected = {(role, rig, 6 if long_bank and role == 'train' else len(panel))
                for role, panel in settings['panel_specification'].items()
                for rig in ('fixed_one', 'fixed_six')}
    if (receipt.get('status') != 'passed' or receipt.get('identity') != _baseline_identity(config, settings)
            or receipt.get('frozen_state_unchanged') is not True
            or receipt.get('same_capture_first_view') is not True
            or not receipt.get('model_state_hashes') or len(receipt.get('rows', [])) != 4
            or {(row['role'], row['rig'], row['scenes']) for row in receipt.get('rows', [])} != expected):
        raise ValueError('Complete the matching frozen one/six-camera baseline before PPO')
    return receipt


def evaluate_vehicle_baselines(config, settings, *, components=None):
    """Score first-view and six-view inputs from each same capture, without fitting."""
    if config.get('protocol') not in ('vehicle_bank_v1', 'vehicle_bank_long_v1'):
        raise ValueError('This paired baseline is only for the explicit vehicle-bank protocol')
    from av_rig_design.evaluation.metrics import evaluate_cases
    from av_rig_design.perception.training import _state_hashes
    from av_rig_design.simulation.contracts import INPUTS, validate_capture_case
    output = Path(settings['baseline_receipt'])
    if output.exists():
        raise ValueError('Preserve the existing baseline receipt; use a fresh path')
    perception, provider, _ = components or _load_components(config, settings, settings['perception_device'])
    error = None
    try:
        perception.eval()
        for parameter in perception.parameters():
            parameter.requires_grad_(False)
        before, rows, capture_checks = _state_hashes(perception), [], []
        fixed = config['references']['fixed_rig']
        if len(fixed) != 6:
            raise ValueError('Vehicle baseline requires the declared six-camera reference')
        for role in ('train', 'design_validation'):
            six = (provider.capture_historical_train(deepcopy(fixed))
                   if role == 'train' and config.get('protocol') == 'vehicle_bank_long_v1'
                   else provider.capture(deepcopy(fixed), role))
            one = []
            for case in six:
                validate_capture_case(case, role, provider.partitions, provider.kind, fixed, supervision='vehicle')
                first = deepcopy(case)
                first['inputs'] = {key: value[:, :1].copy() for key, value in case['inputs'].items() if key in INPUTS}
                first['metadata']['rig_configuration'] = deepcopy(fixed[:1])
                first['metadata']['rgb_frame_ids'] = case['metadata']['rgb_frame_ids'][:1]
                validate_capture_case(first, role, provider.partitions, provider.kind, fixed[:1], supervision='vehicle')
                one.append(first)
                capture_checks.append(dict(role=role, scene_id=case['metadata']['scene_id'],
                    frame=case['metadata']['snapshot_frame'], first_rgb_exact=True,
                    vehicle_mask_sha256=hashlib.sha256(np.ascontiguousarray(
                        case['targets']['vehicle_bev']).tobytes()).hexdigest()))
            for name, cases in (('fixed_one', one), ('fixed_six', six)):
                evaluation = evaluate_cases(perception, cases, supervision='vehicle')
                if _state_hashes(perception) != before:
                    raise RuntimeError('Frozen baseline changed model parameters or buffers')
                rows.append(dict(role=role, rig=name, scenes=len(cases), evaluation=evaluation))
                print('%s %s: vehicle IoU %.6f' % (role, name, evaluation['scores']['vehicle']), flush=True)
        result = dict(status='passed', identity=_baseline_identity(config, settings), rows=rows,
            capture_checks=capture_checks, frozen_state_unchanged=True, same_capture_first_view=True,
            model_state_hashes=before,
            limitation='Design-validation is development selection data, not an untouched final TEST result.')
        provider.close()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
        return result
    except BaseException as caught:
        error = caught
        raise
    finally:
        _close_preserving_error(provider, error)


def _policy_optimizer_steps(model):
    """Read Adam's always-active action bias counter, including empty-rig batches.

    The image encoder can be skipped for empty observations, so its parameters
    may legitimately have fewer optimizer steps than the action/value heads.
    """
    parameter = model.policy.action_net.bias
    state = model.policy.optimizer.state.get(parameter, {})
    return int(state.get('step', 0))


def execute_run(config, settings, *, components=None):
    """Run only the declared chunks and save paired state; never select a final rig.

    Use a fresh output for each invocation, including resume. Each output names
    its predecessor and preserves per-decision PM updates/query cost. A partially
    restored target is discarded by the existing shared checkpoint loader.
    """
    from av_rig_design.camera_design.ppo import learn_multitask_chunk, load_multitask_checkpoint, save_multitask_checkpoint
    vehicle_bank = config.get('protocol') == 'vehicle_bank_v1'
    baseline = _require_vehicle_baseline(config, settings) if vehicle_bank else None
    environment, model, provenance = _prepare_run(config, settings, components=components)
    primary_error = None
    run_logger = None
    try:
        completed = _resume_boundary(settings, provenance)
        if vehicle_bank and settings['resume'] is None:
            from av_rig_design.perception.training import _state_hashes
            if _state_hashes(environment.perception) != baseline['model_state_hashes']:
                raise ValueError('PPO initializer state differs from the frozen baseline')
        output = Path(settings['output'])
        output.mkdir(parents=True, exist_ok=False)
        marker = output / 'INCOMPLETE'
        marker.write_text('A bounded run is complete only after summary.json and marker removal.\n')
        (output / 'run.json').write_text(json.dumps(dict(settings=settings, provenance=provenance), indent=2, allow_nan=False) + '\n')
        if settings['resume'] is not None:
            model = load_multitask_checkpoint(settings['resume'], environment,
                device=settings['policy_device'], expected_provenance=provenance)
        environment.progress_offset = completed
        if vehicle_bank and settings.get('freeze_pm_at_schedule'):
            environment.freeze_pm_at_schedule = True
            if environment.scheduler.last_epoch == environment.scheduler.total_steps:
                from av_rig_design.perception.training import _state_hashes
                environment.perception.eval()
                for parameter in environment.perception.parameters():
                    parameter.requires_grad_(False)
                environment._pm_frozen_hashes = _state_hashes(environment.perception)
        # Vendored PPO may silently resolve an unavailable CUDA request to CPU.
        _require_policy_device(model, settings['policy_device'])
        from stablebaselines3.common.logger import configure
        run_logger = configure(str(output), format_strings=['stdout', 'json', 'csv'] if vehicle_bank else ['stdout'])
        model.set_logger(run_logger)
        chunks, queries, updates, started = [], 0, 0, perf_counter()
        initial_ppo_updates = model._n_updates
        initial_policy_steps = _policy_optimizer_steps(model) if vehicle_bank else None
        train_hashes, camera_counts, actions = set(), {}, []
        with (output / 'transitions.jsonl').open('x') as ledger:
            while model.num_timesteps < settings['stop_timesteps']:
                before, chunk_started = model.num_timesteps, perf_counter()
                environment.transitions.clear()
                timing = {}
                learn_multitask_chunk(model, settings['chunk_timesteps'], timing=timing)
                if vehicle_bank:
                    run_logger.dump(step=model.num_timesteps)
                if len(environment.transitions) != settings['chunk_timesteps']:
                    raise RuntimeError('Transition ledger does not match the completed PPO chunk')
                checkpoint = save_multitask_checkpoint(output / ('checkpoint-%08d' % model.num_timesteps), model, provenance)
                for offset, record in enumerate(environment.transitions):
                    record['timestep'] = before + offset + 1
                    ledger.write(json.dumps(record, allow_nan=False) + '\n')
                    queries += record['capture_queries']
                    updates += record['pm_updates']
                    if vehicle_bank:
                        train_hashes.update(record['information'].get('training_vehicle_hashes', []))
                        count = len(record['information'].get('requested_rig', []))
                        camera_counts[str(count)] = camera_counts.get(str(count), 0) + 1
                        actions.append(record['action'])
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
        if vehicle_bank:
            # An 18-decision receipt must prove both optimization and diverse fitting.
            expected_updates = ((model.num_timesteps - completed) // config['ppo']['n_steps']) * config['ppo']['n_epochs']
            actual_policy_steps = _policy_optimizer_steps(model) - initial_policy_steps
            expected_policy_steps = expected_updates * config['ppo']['n_steps'] // config['ppo']['batch_size']
            if (model._n_updates - initial_ppo_updates != expected_updates
                    or actual_policy_steps != expected_policy_steps
                    or len(train_hashes) != len(settings['panel_specification']['train'])
                    or len(train_hashes) < 2):
                raise RuntimeError('Smoke did not establish PPO optimization and diverse vehicle targets')
            final_cases = environment.provider.capture(config['references']['fixed_rig'], 'design_validation')
            from av_rig_design.evaluation.metrics import evaluate_cases
            from av_rig_design.perception.training import _state_hashes
            before = _state_hashes(environment.perception)
            held_out = evaluate_cases(environment.perception, final_cases, supervision='vehicle')
            if before != _state_hashes(environment.perception):
                raise RuntimeError('Final held-out scoring changed parameters or buffers')
            checkpoint = Path(chunks[-1]['checkpoint'])
            receipt = json.loads((checkpoint / 'checkpoint.json').read_text())
            if (checkpoint / 'INCOMPLETE').exists() or any(
                    _file_sha256(checkpoint / name) != digest for name, digest in receipt['sha256'].items()):
                raise RuntimeError('Final paired checkpoint integrity check failed')
            summary.update(ppo_optimization_epochs=model._n_updates - initial_ppo_updates,
                policy_optimizer_steps=actual_policy_steps,
                unique_train_vehicle_masks=len(train_hashes), train_vehicle_hashes=sorted(train_hashes),
                camera_count_distribution=camera_counts, placement_actions=actions,
                final_fixed_six_design_validation=held_out,
                initial_frozen_baseline=baseline, checkpoint_integrity_verified=True)
            if settings.get('freeze_pm_at_schedule'):
                ledger_rows = [json.loads(line) for line in (output / 'transitions.jsonl').read_text().splitlines()]
                first_run = Path(settings['resume']).parent
                previous = json.loads((first_run / 'summary.json').read_text())
                previous_rows = [json.loads(line) for line in (first_run / 'transitions.jsonl').read_text().splitlines()]
                prior_metrics = json.loads((first_run / 'progress.json').read_text())
                current_metrics = json.loads((output / 'progress.json').read_text())
                def rollout_behavior(rows, metrics):
                    return dict(camera_counts=[len(row['information']['requested_rig']) for row in rows],
                        final_camera_counts=[len(rows[index]['information']['requested_rig'])
                            for index in (5, 11, 17)],
                        placement_gates=[row['action'][0] for row in rows],
                        placement_probabilities=None,
                        rewards=[row['reward'] for row in rows],
                        vehicle_ious=[row['information']['evaluation']['scores']['vehicle']
                            if row['information'].get('evaluation') is not None else 0. for row in rows],
                        mean_reward=float(np.mean([row['reward'] for row in rows])),
                        approx_kl=metrics.get('train/approx_kl'),
                        clip_fraction=metrics.get('train/clip_fraction'),
                        policy_entropy=(-metrics['train/entropy_loss']
                            if 'train/entropy_loss' in metrics else None),
                        optimizer_epochs=metrics.get('train/n_updates'))
                update_counts = {key: 0 for key in train_hashes}
                for row in ledger_rows:
                    if row['pm_updates']:
                        for digest in row['information']['training_vehicle_hashes']:
                            update_counts[digest] += 1
                train_cases = environment.provider.capture(config['references']['fixed_rig'], 'train')
                train_final = evaluate_cases(environment.perception, train_cases, supervision='vehicle')
                if environment._pm_frozen_hashes is not None and _state_hashes(environment.perception) != environment._pm_frozen_hashes:
                    raise RuntimeError('Final TRAIN evaluation changed frozen PM state')
                # Compare prediction content on the same fixed rig as the
                # underlying vehicle layouts change. Targets remain score-only.
                import torch
                from av_rig_design.simulation.contracts import _tensor_case
                layout_predictions = {}
                environment.perception.eval()
                with torch.no_grad():
                    for role, cases in (('train', train_cases), ('design_validation', final_cases)):
                        layout_predictions[role] = []
                        for case in cases:
                            inputs, _ = _tensor_case(case, next(environment.perception.parameters()).device,
                                                     supervision='vehicle')
                            predicted = (torch.sigmoid(environment.perception(inputs)['bev']) >= .4)
                            digest = hashlib.sha256(predicted.cpu().numpy().tobytes()).hexdigest()
                            layout_predictions[role].append(dict(
                                scene_id=case['metadata']['scene_id'], prediction_mask_sha256=digest,
                                actual_vehicle_mask_sha256=hashlib.sha256(
                                    np.ascontiguousarray(case['targets']['vehicle_bev']).tobytes()).hexdigest(),
                                vehicle_iou=evaluate_cases(environment.perception, [case],
                                                           supervision='vehicle')['scores']['vehicle']))
                if environment._pm_frozen_hashes is not None and _state_hashes(environment.perception) != environment._pm_frozen_hashes:
                    raise RuntimeError('Layout-response evaluation changed frozen PM state')
                summary['pm_freeze'] = dict(schedule_total_steps=environment.scheduler.total_steps,
                    first_frozen_decision=next((row['timestep'] for row in ledger_rows
                        if row['information'].get('pm_frozen')), None),
                    first_decision_without_updates=next((row['timestep'] for row in ledger_rows
                        if row['information'].get('pm_frozen') and row['pm_updates'] == 0), None),
                    per_layout_update_counts=update_counts,
                    state_unchanged_after_freeze=environment.pm_frozen_state_unchanged)
                summary['pm_freeze']['decision_groups'] = dict(
                    before_freeze=[row['timestep'] for row in ledger_rows
                        if not row['information'].get('pm_frozen')],
                    reached_schedule=[row['timestep'] for row in ledger_rows
                        if row['information'].get('pm_frozen') and row['pm_updates'] > 0],
                    after_freeze=[row['timestep'] for row in ledger_rows
                        if row['information'].get('pm_frozen') and row['pm_updates'] == 0])
                summary['rollout_comparison'] = dict(first=rollout_behavior(previous_rows, prior_metrics),
                    second=rollout_behavior(ledger_rows, current_metrics))
                summary['fixed_six_comparison'] = dict(before_continuation=previous['final_fixed_six_design_validation'],
                    after_continuation=held_out, train_after_continuation=train_final)
                summary['layout_response'] = dict(per_layout=layout_predictions,
                    distinct_prediction_masks={role: len({row['prediction_mask_sha256'] for row in rows})
                        for role, rows in layout_predictions.items()})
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


def _long_rollout_metrics(rows, logger_values, *, before_ppo, after_ppo,
                          before_policy_steps, after_policy_steps):
    """Pool the 18 completed decisions without confusing PM fit with PPO reward."""
    if len(rows) != 18 or [row['episode_decision'] for row in rows] != list(range(1, 7)) * 3:
        raise ValueError('Long-run metrics require three complete six-decision episodes')
    counts = [len(row['information']['requested_rig']) for row in rows]
    hashes = [digest for row in rows for digest in row['information'].get('training_vehicle_hashes', [])]
    train_counts = dict(tp=0, fp=0, fn=0)
    validation_counts = dict(tp=0, fp=0, fn=0)
    for row in rows:
        for field, destination in (('training_evaluation_post_update', train_counts),
                                   ('evaluation', validation_counts)):
            report = row['information'].get(field)
            if report is not None:
                for key in destination:
                    destination[key] += report['counts']['vehicle'][key]
    def iou(counts):
        union = counts['tp'] + counts['fp'] + counts['fn']
        return counts['tp'] / union if union else None
    return dict(start_timestep=rows[0]['timestep'], end_timestep=rows[-1]['timestep'],
        decisions=18, mean_reward=float(np.mean([row['reward'] for row in rows])),
        mean_vehicle_iou=float(np.mean([row['reward'] for row in rows])),
        capture_queries=sum(row['capture_queries'] for row in rows),
        camera_counts={str(count): counts.count(count) for count in range(7)},
        final_camera_counts=[counts[index] for index in (5, 11, 17)],
        placement_gates=[row['action'][0] for row in rows],
        placement_probabilities=None,
        pm_updates=sum(row['pm_updates'] for row in rows),
        distinct_train_targets=len(set(hashes)), sampled_train_targets=hashes,
        per_layout_update_counts={digest: hashes.count(digest) for digest in sorted(set(hashes))},
        train_post_update_iou=iou(train_counts), train_post_update_counts=train_counts,
        design_validation_prefit_iou=iou(validation_counts),
        design_validation_prefit_counts=validation_counts,
        ppo_optimization_epochs=after_ppo - before_ppo,
        ppo_optimizer_steps=after_policy_steps - before_policy_steps,
        ppo_approx_kl=logger_values.get('train/approx_kl'),
        ppo_clip_fraction=logger_values.get('train/clip_fraction'),
        ppo_policy_entropy=(-logger_values['train/entropy_loss']
                            if 'train/entropy_loss' in logger_values else None))


def _score_long_references(environment, config):
    """Score one/six fixed views on identical RGB frames at an analysis boundary."""
    import pickle
    import random
    import torch
    from av_rig_design.evaluation.metrics import evaluate_cases
    from av_rig_design.perception.training import _state_hashes
    from av_rig_design.simulation.contracts import INPUTS, _tensor_case, validate_capture_case
    fixed = config['references']['fixed_rig']
    model = environment.perception
    original_modes = {module: module.training for module in model.modules()}
    before = _state_hashes(model)
    provider_before = pickle.dumps(environment.provider.state_dict())
    python_before = pickle.dumps(random.getstate())
    numpy_before = pickle.dumps(np.random.get_state())
    torch_before = torch.get_rng_state().clone()
    cuda_before = ([state.clone() for state in torch.cuda.get_rng_state_all()]
                   if torch.cuda.is_initialized() else None)
    panels = {}
    validation_predictions = []
    try:
        for role, capture in (
                ('historical_train', environment.provider.capture_historical_train),
                ('historical_design_validation', lambda rig: environment.provider.capture(rig, 'design_validation')),
                ('independent_design_validation', environment.provider.capture_extended_validation)):
            six = capture(deepcopy(fixed))
            contract_role = 'train' if role == 'historical_train' else 'design_validation'
            one = []
            for case in six:
                validate_capture_case(case, contract_role, environment.provider.partitions,
                                      environment.provider.kind, fixed, supervision='vehicle')
                first = deepcopy(case)
                first['inputs'] = {key: value[:, :1].copy() for key, value in case['inputs'].items() if key in INPUTS}
                first['metadata']['rig_configuration'] = deepcopy(fixed[:1])
                first['metadata']['rgb_frame_ids'] = case['metadata']['rgb_frame_ids'][:1]
                validate_capture_case(first, contract_role, environment.provider.partitions,
                                      environment.provider.kind, fixed[:1], supervision='vehicle')
                one.append(first)
            panels[role] = dict(scenes=len(six),
                fixed_one=evaluate_cases(model, one, supervision='vehicle'),
                fixed_six=evaluate_cases(model, six, supervision='vehicle'),
                first_view_rgb_exact=True, per_layout=[])
            model.eval()
            with torch.no_grad():
                for case in six:
                    inputs, _ = _tensor_case(case, next(model.parameters()).device,
                                             supervision='vehicle')
                    prediction = (torch.sigmoid(model(inputs)['bev']) >= .4).cpu().numpy()
                    if role != 'historical_train':
                        validation_predictions.append(prediction.astype(bool))
                    panels[role]['per_layout'].append(dict(scene_id=case['metadata']['scene_id'],
                        prediction_mask_sha256=hashlib.sha256(prediction.tobytes()).hexdigest(),
                        prediction_positive_cells=int(prediction.sum()),
                        target_mask_sha256=hashlib.sha256(np.ascontiguousarray(
                            case['targets']['vehicle_bev']).tobytes()).hexdigest()))
        if before != _state_hashes(model):
            raise RuntimeError('Frozen reference evaluation changed PM parameters or buffers')
        if (provider_before != pickle.dumps(environment.provider.state_dict())
                or python_before != pickle.dumps(random.getstate())
                or numpy_before != pickle.dumps(np.random.get_state())
                or not torch.equal(torch_before, torch.get_rng_state())
                or cuda_before is not None and any(not torch.equal(left, right) for left, right
                    in zip(cuda_before, torch.cuda.get_rng_state_all()))):
            raise RuntimeError('Reference capture changed checkpointed sampler or process RNG state')
    finally:
        for module, training in original_modes.items():
            module.training = training
    pairwise_iou = []
    for index, first in enumerate(validation_predictions):
        for second in validation_predictions[index+1:]:
            union = np.logical_or(first, second).sum()
            pairwise_iou.append(float(np.logical_and(first, second).sum() / union) if union else 1.)
    panels['minimum_validation_prediction_pairwise_iou'] = min(pairwise_iou)
    return panels


def execute_long_vehicle_run(config, settings, *, components=None):
    """Run fresh or resumed long vehicle PPO with bounded, hash-verified checkpoints."""
    from av_rig_design.camera_design.ppo import learn_multitask_chunk, load_multitask_checkpoint, save_multitask_checkpoint
    from stablebaselines3.common.logger import configure
    baseline = _require_vehicle_baseline(config, settings)
    environment, model, provenance = _prepare_run(config, settings, components=components)
    run_logger = None
    primary_error = None
    try:
        completed = _resume_boundary(settings, provenance)
        output = Path(settings['output'])
        output.mkdir(parents=True, exist_ok=False)
        marker = output / 'INCOMPLETE'
        marker.write_text('Only complete whole-rollout checkpoints are resumable.\n')
        (output / 'run.json').write_text(json.dumps(dict(settings=settings, provenance=provenance),
                                                  indent=2, allow_nan=False) + '\n')
        if settings['resume'] is not None:
            model = load_multitask_checkpoint(settings['resume'], environment,
                device=settings['policy_device'], expected_provenance=provenance)
        else:
            from av_rig_design.perception.training import _state_hashes
            if _state_hashes(environment.perception) != baseline['model_state_hashes']:
                raise ValueError('Long PPO initializer differs from the matching frozen baseline')
        environment.progress_offset = completed
        _require_policy_device(model, settings['policy_device'])
        run_logger = configure(str(output), format_strings=['stdout', 'json', 'csv'])
        model.set_logger(run_logger)
        analysis_interval = config['checkpoints']['analysis_interval']
        recovery_keep = config['checkpoints']['recovery_keep']
        recovery_paths = []
        rollouts, analyses = [], []
        bad_streak = environment.analysis_bad_streak
        with (output / 'transitions.jsonl').open('x') as ledger, \
                (output / 'rollouts.jsonl').open('x') as rollout_log, \
                (output / 'analysis.jsonl').open('x') as analysis_log:
            while model.num_timesteps < settings['stop_timesteps']:
                before = model.num_timesteps
                before_ppo = model._n_updates
                before_policy_steps = _policy_optimizer_steps(model)
                environment.transitions.clear()
                timing = {}
                started = perf_counter()
                learn_multitask_chunk(model, settings['chunk_timesteps'], timing=timing)
                run_logger.dump(step=model.num_timesteps)
                if len(environment.transitions) != config['ppo']['n_steps']:
                    raise RuntimeError('Long rollout did not contain exactly 18 decisions')
                for offset, row in enumerate(environment.transitions):
                    row['timestep'] = before + offset + 1
                latest_ppo_metrics = (output / 'progress.json').read_text().splitlines()[-1]
                metrics = _long_rollout_metrics(environment.transitions,
                    json.loads(latest_ppo_metrics), before_ppo=before_ppo,
                    after_ppo=model._n_updates, before_policy_steps=before_policy_steps,
                    after_policy_steps=_policy_optimizer_steps(model))
                if (metrics['ppo_optimization_epochs'] != config['ppo']['n_epochs']
                        or metrics['ppo_optimizer_steps'] != config['ppo']['n_epochs'] *
                           config['ppo']['n_steps'] // config['ppo']['batch_size']
                        or any(len(row['information'].get('training_vehicle_hashes', [])) != 6
                               or row['pm_updates'] != 6 for row in environment.transitions
                               if row['information'].get('requested_rig'))):
                    raise RuntimeError('Long rollout omitted sampled TRAIN cases or PPO updates')
                timestep = model.num_timesteps
                retained = timestep % analysis_interval == 0 or timestep == settings['stop_timesteps']
                reference = None
                health = None
                if retained:
                    # Analysis is read-only with respect to every checkpointed
                    # sampler, process RNG and PM tensor. Update the health
                    # streak before saving so a rolling resume cannot lose it.
                    reference = _score_long_references(environment, config)
                    dv = reference['independent_design_validation']['fixed_six']['scores']['vehicle']
                    near_collapse = reference['minimum_validation_prediction_pairwise_iou'] >= .99
                    low_iou = dv < config['health_gate']['minimum_fixed_six_dv_iou']
                    unhealthy = low_iou or (config['health_gate']['stop_on_prediction_collapse'] and near_collapse)
                    bad_streak = bad_streak + 1 if unhealthy else 0
                    environment.analysis_bad_streak = bad_streak
                    health = dict(low_iou=low_iou, near_collapsed_prediction_masks=near_collapse,
                        minimum_prediction_pairwise_iou=reference['minimum_validation_prediction_pairwise_iou'],
                        bad_streak=bad_streak,
                        minimum_fixed_six_dv_iou=config['health_gate']['minimum_fixed_six_dv_iou'],
                        stop_after_consecutive=config['health_gate']['consecutive_failures'])
                checkpoint = save_multitask_checkpoint(output / ('checkpoint-%08d' % timestep),
                                                      model, provenance)
                receipt = json.loads((checkpoint / 'checkpoint.json').read_text())
                if any(_file_sha256(checkpoint / name) != digest for name, digest in receipt['sha256'].items()):
                    raise RuntimeError('Long checkpoint hash verification failed')
                for row in environment.transitions:
                    ledger.write(json.dumps(row, allow_nan=False) + '\n')
                ledger.flush()
                metrics.update(checkpoint=str(checkpoint), retained_analysis=retained,
                               rollout_seconds=perf_counter() - started,
                               timing_seconds=timing,
                               sampler_draw_counter=environment.provider.draw_counter,
                               sampler_exposure_counts=deepcopy(environment.provider.exposure_counts),
                               cumulative_unique_train_targets=sum(
                                   count > 0 for count in environment.provider.exposure_counts.values()),
                               health_bad_streak=bad_streak)
                rollout_log.write(json.dumps(metrics, allow_nan=False) + '\n')
                rollout_log.flush()
                rollouts.append(metrics)
                if not retained:
                    recovery_paths.append(checkpoint)
                    while len(recovery_paths) > recovery_keep:
                        stale = recovery_paths.pop(0)
                        # A verified newer checkpoint exists before older rolling state is removed.
                        import shutil
                        shutil.rmtree(stale)
                else:
                    analysis = dict(timestep=timestep, checkpoint=str(checkpoint),
                        reference=reference, health=health)
                    analysis_log.write(json.dumps(analysis, allow_nan=False) + '\n')
                    analysis_log.flush()
                    analyses.append(analysis)
                    if bad_streak >= config['health_gate']['consecutive_failures']:
                        summary = dict(status='stopped_health_gate', timesteps=timestep,
                            resume_from=str(checkpoint), rollouts=len(rollouts), analyses=len(analyses),
                            reason=analysis['health'])
                        environment.close()
                        (output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
                        marker.unlink()
                        return summary
        environment.close()
        summary = dict(status='completed_bounded_run', initial_timesteps=completed,
            timesteps=model.num_timesteps, pm_optimizer_steps=environment.optimizer_steps,
            ppo_optimization_epochs=model._n_updates, rollouts=len(rollouts), analyses=len(analyses),
            latest_checkpoint=rollouts[-1]['checkpoint'], checkpoint_integrity_verified=True,
            train_sample_size=6, distinct_train_targets_used=sum(
                count > 0 for count in environment.provider.exposure_counts.values()),
            search_capture_queries_this_segment=sum(row['capture_queries'] for row in rollouts),
            search_capture_queries_cumulative=environment.provider.draw_counter * 9,
            periodic_reference_capture_queries_this_segment=18 * len(analyses),
            limitations='Finite matched-scene bank, not dynamic DISeR resampling; design-validation is selection data.')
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


def prepare_vehicle_settings(config, destination, bank, checkpoint, output, *, host='127.0.0.1', port=2070,
                             validation_port=None, device='cpu', stop_timesteps=None):
    """Write a fresh explicit settings file after offline bank verification; never RPC."""
    long_bank = config.get('protocol') == 'vehicle_bank_long_v1'
    if config.get('protocol') not in ('vehicle_bank_v1', 'vehicle_bank_long_v1'):
        raise ValueError('Settings preparation requires the vehicle-bank profile')
    if long_bank:
        from av_rig_design.simulation.vehicle_bank_long import load_long_bank as load_bank
    else:
        from av_rig_design.simulation.vehicle_bank import load_bank
    bank_path, donor, output = Path(bank).resolve(), Path(checkpoint).resolve(), Path(output).resolve()
    verified = load_bank(bank_path)
    if not donor.is_file() or output.exists():
        raise ValueError('Require an existing vehicle checkpoint and a fresh run directory')
    stop = stop_timesteps if stop_timesteps is not None else (config['budget']['search_timesteps'] if long_bank else 18)
    if (type(stop) is not int or stop < 18 or stop % 18 or stop > config['budget']['search_timesteps']
            or not long_bank and stop != 18):
        raise ValueError('Use a whole-rollout stop within the declared vehicle experiment')
    server = dict(host=host, port=port, owned=True)
    if validation_port is not None:
        server['validation_port'] = validation_port
    settings = dict(version=1, dataset_root=str(bank_path.parent), panels=str(bank_path),
        canonical_annotations=None, perception_checkpoint=str(donor), policy_initializer=str(donor),
        pm_schedule=dict(max_lr=.0004, weight_decay=.01,
                         total_steps=(5004 * config['sampling']['train_cases_per_decision']
                                      if long_bank else 18 * len(verified['panels']['train']))),
        chunk_timesteps=18, stop_timesteps=stop, perception_device=device, policy_device=device,
        output=str(output), resume=None,
        baseline_receipt=str(output.parent / (output.name + '-baselines.json')),
        server=server)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(settings, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return dict(status='prepared_without_rpc', settings=str(destination.resolve()),
                output=str(output), maximum_pm_updates=settings['pm_schedule']['total_steps'])


def prepare_long_resume(config, original, checkpoint, destination, output, stop_timesteps):
    """Write a fresh settings file preserving the long run's donor and PM horizon."""
    if config.get('protocol') != 'vehicle_bank_long_v1':
        raise ValueError('Long resume requires the long vehicle profile')
    original = json.loads(Path(original).read_text())
    checkpoint, output, destination = (Path(path).resolve() for path in (checkpoint, output, destination))
    if (original.get('resume') is not None or output.exists() or destination.exists()
            or type(stop_timesteps) is not int or stop_timesteps <= 0
            or stop_timesteps % config['ppo']['n_steps']
            or stop_timesteps > config['budget']['search_timesteps']):
        raise ValueError('Require original fresh-run settings, new paths and a valid stop')
    manifest = json.loads((checkpoint / 'checkpoint.json').read_text())
    if ((checkpoint / 'INCOMPLETE').exists() or manifest.get('timesteps', 0) >= stop_timesteps
            or manifest.get('chunk_size') != original['chunk_timesteps']
            or any(_file_sha256(checkpoint / name) != digest
                   for name, digest in manifest.get('sha256', {}).items())
            or set(manifest.get('sha256', {})) != {'policy.zip', 'training.pt'}):
        raise ValueError('Checkpoint is incomplete, mismatched or beyond the requested stop')
    settings = dict(original, output=str(output), resume=str(checkpoint), stop_timesteps=stop_timesteps)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(settings, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return dict(status='prepared_without_rpc', settings=str(destination), resume=str(checkpoint),
                output=str(output), stop_timesteps=stop_timesteps,
                pm_schedule_total_steps=settings['pm_schedule']['total_steps'])


def prepare_vehicle_continuation(config, original, destination, output):
    """Prepare one fresh 18-decision continuation without altering saved inputs."""
    if config.get('protocol') != 'vehicle_bank_v1':
        raise ValueError('Continuation requires the vehicle-bank profile')
    original = json.loads(Path(original).read_text())
    if original.get('stop_timesteps') != 18 or original.get('resume') is not None:
        raise ValueError('Expected the original completed 18-decision settings')
    predecessor = Path(original['output'])
    summary = json.loads((predecessor / 'summary.json').read_text())
    if (summary.get('status') != 'completed_bounded_run' or summary.get('timesteps') != 18
            or not summary.get('checkpoint_integrity_verified')):
        raise ValueError('The first 18-decision run is not complete')
    output, destination = Path(output).resolve(), Path(destination).resolve()
    if output.exists() or destination.exists() or output.is_relative_to(predecessor):
        raise ValueError('Use new continuation settings and output paths')
    settings = dict(original, stop_timesteps=36, output=str(output),
                    resume=str(predecessor / 'checkpoint-00000018'),
                    freeze_pm_at_schedule=True)
    # The normal offline admission performs the full bank/provenance check.
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(settings, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return dict(status='prepared_without_rpc', settings=str(destination), output=str(output),
                resume=settings['resume'], stop_timesteps=36,
                pm_schedule_total_steps=settings['pm_schedule']['total_steps'])


def verify_vehicle_restore(config, settings):
    """Restore the real paired checkpoint on CPU without connecting to CARLA."""
    import random
    import io
    import zipfile
    import torch
    from av_rig_design.camera_design.ppo import load_multitask_checkpoint
    if (config.get('protocol') != 'vehicle_bank_long_v1'
            and (config.get('protocol') != 'vehicle_bank_v1' or not settings.get('freeze_pm_at_schedule'))):
        raise ValueError('Restore verification requires the vehicle continuation')
    environment, _, provenance = _prepare_run(config, settings, admission=True)
    try:
        boundary = _resume_boundary(settings, provenance)
        saved = torch.load(Path(settings['resume']) / 'training.pt', map_location='cpu')
        model = load_multitask_checkpoint(settings['resume'], environment, device='cpu',
                                          expected_provenance=provenance)
        from av_rig_design.perception.training import _state_hashes, capture_perception_training_state
        def equal(left, right):
            if torch.is_tensor(left):
                return torch.is_tensor(right) and torch.equal(left.cpu(), right.cpu())
            if isinstance(left, np.ndarray):
                return isinstance(right, np.ndarray) and np.array_equal(left, right)
            if isinstance(left, dict):
                return isinstance(right, dict) and set(left) == set(right) and all(
                    equal(left[key], right[key]) for key in left)
            if isinstance(left, (tuple, list)):
                return type(left) is type(right) and len(left) == len(right) and all(
                    equal(a, b) for a, b in zip(left, right))
            return left == right
        restored_pm = capture_perception_training_state(environment.perception,
            environment.optimizer, environment.scheduler, environment.optimizer_steps, provenance=provenance)
        with zipfile.ZipFile(Path(settings['resume']) / 'policy.zip') as archive:
            policy_state = torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu')
            policy_optimizer = torch.load(io.BytesIO(archive.read('policy.optimizer.pth')), map_location='cpu')
        if (model.num_timesteps != boundary
                or not equal(restored_pm, saved['perception'])
                or not equal(model.policy.state_dict(), policy_state)
                or not equal(model.policy.optimizer.state_dict(), policy_optimizer)
                or not equal(environment.state_dict(), saved['environment'])
                or not equal(random.getstate(), saved['python_rng'])
                or not equal(np.random.get_state(), saved['numpy_rng'])
                or not equal(torch.get_rng_state(), saved['torch_rng'])):
            raise RuntimeError('Restored policy, optimizer, scheduler, or RNG counter differs')
        return dict(status='restored_without_rpc', policy_timesteps=model.num_timesteps,
            policy_optimization_epochs=model._n_updates,
            policy_optimizer_steps=_policy_optimizer_steps(model),
            pm_optimizer_steps=environment.optimizer_steps,
            pm_optimizer_state_tensors=len(environment.optimizer.state_dict()['state']),
            pm_scheduler_last_epoch=environment.scheduler.last_epoch,
            pm_scheduler_total_steps=environment.scheduler.total_steps,
            pm_parameter_and_buffer_tensors=len(_state_hashes(environment.perception)),
            python_numpy_torch_and_provider_rng_restored=True,
            checkpoint_integrity_verified=True)
    finally:
        environment.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--objective', choices=REWARD_OBJECTIVES)
    parser.add_argument('--run-settings', help='Version-1 JSON; default admits CPU construction without RPC')
    parser.add_argument('--execute', action='store_true', help='Capture/train only the declared bounded chunks')
    parser.add_argument('--baselines', action='store_true', help='Manually render and score frozen one/six-camera controls')
    parser.add_argument('--prepare-settings', help='Write a fresh vehicle-bank settings JSON; no RPC or model construction')
    parser.add_argument('--prepare-continuation', help='Write fresh settings for decisions 19-36 from the completed smoke')
    parser.add_argument('--prepare-long-resume', help='Write fresh long-run settings from a completed paired checkpoint')
    parser.add_argument('--verify-restore', action='store_true', help='Restore the paired continuation checkpoint on CPU, without RPC')
    parser.add_argument('--original-settings', help='Completed first-rollout settings for bounded continuation')
    parser.add_argument('--resume-checkpoint', help='Completed long-run paired checkpoint to restore')
    parser.add_argument('--stop-timesteps', type=int, help='Whole-rollout stop for long vehicle preparation')
    parser.add_argument('--scene-config', help='V3 JSON fresh-scene provider configuration')
    parser.add_argument('--prepare-comparison-plan', help='Write V3 final rig comparison plan only; no capture or evaluation')
    parser.add_argument('--evaluate-selected-rigs', help='Manually render frozen common-donor matched DEV selected rigs and count-matched controls')
    parser.add_argument('--selected-rig', help='JSON six-column camera mounts with completed selection provenance')
    parser.add_argument('--nuscenes-rig', help='Separately documented JSON rig; never silently alias fixed-six')
    parser.add_argument('--prepare-lane-development', help='Manually capture a new qualified two-task DEV bank; never called by PPO')
    parser.add_argument('--capture-check', action='store_true', help='Manually capture two fresh V3 scenes at the fixed rig')
    parser.add_argument('--reference-check', action='store_true',
                        help='Manually score frozen matched DEV rig references without PPO or PM updates')
    parser.add_argument('--bank', help='Verified vehicle-bank manifest for settings preparation')
    parser.add_argument('--checkpoint', help='Native vehicle Stage 1 checkpoint for both PM and policy')
    parser.add_argument('--donor-protocol', help='Explicitly select the profile-pinned two-task donor on fresh settings')
    parser.add_argument('--output', help='Fresh PPO output directory for settings preparation')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2070)
    parser.add_argument('--validation-port', type=int, help='Separate pinned Town05 CARLA server port')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--pm-bn-mode', choices=['normal', 'frozen_running_stats'],
                        help='Explicit V3 online PM BatchNorm mode for fresh settings')
    args = parser.parse_args()
    config = load_experiment_config(args.config, args.objective)
    if args.donor_protocol is not None:
        from av_rig_design.perception.cvt import V2_EXPLORATORY
        allowed_donors = {'mucar_v3_vehicle_lane_fresh_v1': V2_EXPLORATORY,
                          'diser_aligned_vehicle_lane_v1': config.get('perception', {}).get('stage1_donor_protocol')}
        if not args.prepare_settings or args.donor_protocol != allowed_donors.get(config.get('protocol')):
            parser.error('--donor-protocol requires fresh two-task --prepare-settings and the profile-pinned donor')
    if args.reference_check and config.get('protocol') not in (
            'mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        parser.error('--reference-check requires a V3 fresh-scene profile')
    if config.get('protocol') in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1'):
        from av_rig_design.pipeline.fresh_experiment import main_operation
        print(json.dumps(main_operation(args, config), indent=2))
        return
    if sum(bool(value) for value in (args.execute, args.baselines, args.prepare_settings,
                                     args.prepare_continuation, args.prepare_long_resume,
                                     args.verify_restore)) > 1:
        parser.error('Select only one explicit operation')
    if (args.execute or args.baselines) and not args.run_settings:
        parser.error('--execute/--baselines requires --run-settings')
    if args.prepare_long_resume:
        if not all((args.original_settings, args.resume_checkpoint, args.output, args.stop_timesteps)) or args.run_settings:
            parser.error('--prepare-long-resume needs --original-settings, --resume-checkpoint, --output and --stop-timesteps')
        result = prepare_long_resume(config, args.original_settings, args.resume_checkpoint,
                                     args.prepare_long_resume, args.output, args.stop_timesteps)
    elif args.prepare_continuation:
        if not args.original_settings or not args.output or args.run_settings:
            parser.error('--prepare-continuation needs --original-settings and --output')
        result = prepare_vehicle_continuation(config, args.original_settings,
                                              args.prepare_continuation, args.output)
    elif args.prepare_settings:
        if args.run_settings or not all((args.bank, args.checkpoint, args.output)):
            parser.error('--prepare-settings requires --bank, --checkpoint, --output and no --run-settings')
        result = prepare_vehicle_settings(config, args.prepare_settings, args.bank, args.checkpoint,
                                         args.output, host=args.host, port=args.port,
                                         validation_port=args.validation_port, device=args.device,
                                         stop_timesteps=args.stop_timesteps)
    elif args.run_settings:
        settings = load_run_settings(args.run_settings, config)
        result = (verify_vehicle_restore(config, settings) if args.verify_restore else
                  (execute_long_vehicle_run(config, settings) if config.get('protocol') == 'vehicle_bank_long_v1'
                   else execute_run(config, settings)) if args.execute else
                  evaluate_vehicle_baselines(config, settings) if args.baselines else admit_run(config, settings))
    else:
        result = describe_config(config)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
