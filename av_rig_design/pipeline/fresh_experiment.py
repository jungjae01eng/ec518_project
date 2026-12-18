"""MuCaR V3 admission and bounded execution through the shared experiment CLI.

The TRAIN provider supplies each reward and FIFO observation. A separate bank
provider renders development references without changing the learner RNG.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

import numpy as np

PROTOCOL = 'mucar_v3_fresh_v1'
VEHICLE_LANE_PROTOCOL = 'mucar_v3_vehicle_lane_fresh_v1'
DISER_PROTOCOL = 'diser_aligned_vehicle_lane_v1'
BC_DONOR_PROTOCOL = 'vehicle_lane_stage1_bc30k_v1'
BC_70_30_DONOR_PROTOCOL = 'vehicle_lane_stage1_bc30k_70_30_v1'
BC_90_10_DONOR_PROTOCOL = 'vehicle_lane_stage1_bc30k_90_10_v1'
DONOR = '6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676'


def read_scene_configuration(path):
    """Accept the existing JSON scene files and the explicit YAML profile."""
    import yaml
    configuration = yaml.safe_load(Path(path).read_text())
    if not isinstance(configuration, dict):
        raise ValueError('Scene configuration must be a mapping')
    return configuration


def _two_task(config):
    return config.get('protocol') in (VEHICLE_LANE_PROTOCOL, DISER_PROTOCOL)


def _provider_types(config):
    """Select the admitted label protocol while keeping the shared runner unchanged."""
    if config.get('protocol') == DISER_PROTOCOL:
        from av_rig_design.simulation.fresh import (
            FreshDiserVehicleLaneProvider, FreshDiserVehicleLaneDevelopmentProvider,
            load_diser_vehicle_lane_development_bank)
        return FreshDiserVehicleLaneProvider, FreshDiserVehicleLaneDevelopmentProvider, load_diser_vehicle_lane_development_bank
    if _two_task(config):
        from av_rig_design.simulation.fresh import (
            FreshVehicleLaneProvider, FreshVehicleLaneDevelopmentProvider,
            load_vehicle_lane_development_bank)
        return FreshVehicleLaneProvider, FreshVehicleLaneDevelopmentProvider, load_vehicle_lane_development_bank
    from av_rig_design.simulation.fresh import FreshCarlaProvider, FreshDevelopmentProvider, load_development_bank
    return FreshCarlaProvider, FreshDevelopmentProvider, load_development_bank


def stage1_sources(config):
    """Pin the separately preserved Stage 1 source; never trust a donor's self-declaration alone."""
    path = Path(config['perception']['stage1_source_manifest'])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != config['perception']['stage1_source_manifest_sha256']:
        raise ValueError('Pinned Stage 1 source manifest differs')
    data = json.loads(raw)
    sources = data.get('training_source_sha256', data)
    if not isinstance(sources, dict) or not sources or any(not isinstance(key, str) or not isinstance(value, str) or len(value) != 64 for key, value in sources.items()):
        raise ValueError('Stage 1 source manifest must contain a nonempty source hash mapping')
    return sources


def _bc_donor_protocol(config):
    """Require an explicit Stage 1 objective identity for the DISeR PPO arms."""
    protocol = config['perception'].get('stage1_donor_protocol')
    if protocol not in (BC_DONOR_PROTOCOL, BC_70_30_DONOR_PROTOCOL, BC_90_10_DONOR_PROTOCOL):
        raise ValueError('DISeR-aligned PPO requires a named completed B+C donor protocol')
    return protocol


def _donor_options(config, settings):
    """Keep the two-task PM and independent policy encoder on one admitted donor."""
    from av_rig_design.perception.cvt import V2_EXPLORATORY
    digest = settings['stage1_checkpoint_sha256']
    if config.get('protocol') == DISER_PROTOCOL:
        expected_protocol = _bc_donor_protocol(config)
        if settings.get('donor_protocol') != expected_protocol:
            raise ValueError('DISeR-aligned PPO requires the completed B+C donor protocol')
        return dict(expected_sha256=digest, expected_training_sources=stage1_sources(config),
                    donor_protocol=expected_protocol, expected_protocol=expected_protocol)
    if 'donor_protocol' in settings:
        if not _two_task(config) or settings['donor_protocol'] != V2_EXPLORATORY:
            raise ValueError('Unknown exploratory donor or incompatible profile')
        return dict(expected_sha256=digest, expected_training_sources=None, donor_protocol=V2_EXPLORATORY)
    return dict(expected_sha256=digest, expected_training_sources=stage1_sources(config))


def donor_bn_state_sha256(model):
    """Identify the donor's BatchNorm running state, including tracking counters."""
    import torch
    digest = hashlib.sha256()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            for buffer_name in ('running_mean', 'running_var', 'num_batches_tracked'):
                value = getattr(module, buffer_name)
                if value is not None:
                    digest.update((name + '.' + buffer_name).encode())
                    digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_config(config, objective=None):
    """Admit the vehicle control and explicitly reject unverified task profiles."""
    from av_rig_design.camera_design.space import validate_rig
    two_task = _two_task(config)
    selected = config.get('environment', {}).get('objective') if two_task else 'vehicle'
    if objective is not None and objective != selected:
        raise ValueError('V3 currently admits only the verified vehicle control')
    expected = dict(single_cam=False, episode_len=6, objective='vehicle', updates_per_case=1,
        cam_threshold=.5, reward_weights=dict(vehicle=1., lane=0., signal=0.), supervision='vehicle',
        transition_protocol=PROTOCOL)
    if two_task:
        if selected not in ('vehicle', 'joint'):
            raise ValueError('Two-task profiles require vehicle or joint reward')
        expected.update(objective=selected, supervision='vehicle_lane', transition_protocol=config['protocol'],
            reward_weights=dict(vehicle=1. if selected == 'vehicle' else .5, lane=0. if selected == 'vehicle' else .5, signal=0.))
    if (config.get('protocol') not in (PROTOCOL, VEHICLE_LANE_PROTOCOL, DISER_PROTOCOL) or config.get('environment') != expected
            or config.get('experiment') != ('VL' if two_task else 'B') or config.get('version') != 1
            or config.get('canonical_annotations') is not None
            or config.get('evaluation_threshold') != .4
            or config.get('perception', {}).get('architecture') != ('VehicleLanePerception' if two_task else 'VehicleOnlyPerception')
            or config['perception']['loss_coefficients'] != dict(vehicle=1., lane=1. if two_task else 0., signal=0.)
            or config.get('budget', {}).get('search_timesteps') != 5004
            or config.get('checkpoints') != dict(analysis_interval=108)):
        raise ValueError('Invalid V3 vehicle protocol; C/D require verified additional task admission')
    if config['ppo'] != dict(n_steps=18, batch_size=6, n_epochs=10, learning_rate=.0003,
                            gamma=.99, gae_lambda=.95, clip_range=.2, seed=2022):
        raise ValueError('Preserve the declared V3 PPO settings')
    references = config['references']
    if type(references.get('random_count')) is not int or references['random_count'] < 1:
        raise ValueError('Keep every one of the declared random references')
    if type(references.get('seed')) is not int or not 0 <= references['seed'] < 2**32:
        raise ValueError('Declare an independent random-reference seed')
    fixed = validate_rig(references['fixed_rig'], False)
    if len(fixed) != 6:
        raise ValueError('Declare a six-camera reference')
    if two_task:
        if config.get('adaptation') != dict(fifo_capacity=6, updates_per_nonempty_decision=2, bn_mode_default='normal',
                pm_schedule=dict(max_lr=.0004, weight_decay=.01, total_steps=10008)):
            raise ValueError('Preserve the two-task FIFO and adaptation budget')
        stage1_sources(config)
        if config['protocol'] == DISER_PROTOCOL:
            _bc_donor_protocol(config)
    return config


def load_settings(path, config):
    """Validate immutable inputs and cumulative bounds without simulator RPC."""
    from av_rig_design.pipeline.experiment import _file_sha256
    FreshCarlaProvider, _, load_development_bank = _provider_types(config)
    settings = json.loads(Path(path).read_text())
    required = {'version','dataset_root','panels','canonical_annotations','perception_checkpoint',
        'policy_initializer','pm_schedule','chunk_timesteps','stop_timesteps','perception_device',
        'policy_device','output','resume','server','fresh_scene'}
    allowed = {'pm_bn_mode', 'stage1_checkpoint_sha256', 'donor_protocol'} if _two_task(config) else {'pm_bn_mode'}
    if (not isinstance(settings, dict) or set(settings) - required - allowed
            or not required <= set(settings) or settings['version'] != 1):
        raise ValueError('Declare complete V3 settings')
    if settings.get('pm_bn_mode', 'normal') not in ('normal', 'frozen_running_stats'):
        raise ValueError('Unknown PM BatchNorm adaptation mode')
    for key in ('dataset_root','panels','perception_checkpoint','policy_initializer','output','fresh_scene','resume'):
        if settings[key] is None and key == 'resume':
            continue
        if not isinstance(settings[key], str) or not Path(settings[key]).is_absolute():
            raise ValueError('Declare absolute input/output paths: '+key)
        if key == 'output' and Path(settings[key]).is_symlink():
            raise ValueError('Output cannot be a symlink')
        settings[key] = str(Path(settings[key]).resolve())
    output = Path(settings['output'])
    if (output.exists() or output.is_relative_to(settings['dataset_root'])
            or settings['resume'] and output.is_relative_to(settings['resume'])):
        raise ValueError('Use a fresh output outside source data and resume bundle')
    if settings['canonical_annotations'] is not None:
        raise ValueError('V3 requires actual current-scene labels')
    if _two_task(config):
        from av_rig_design.perception.cvt import inspect_vehicle_lane_stage1
        digest = settings.get('stage1_checkpoint_sha256')
        if not digest or any(_file_sha256(settings[k]) != digest for k in ('perception_checkpoint', 'policy_initializer')):
            raise ValueError('Both two-task initializers must match the declared Stage 1 hash')
        options = _donor_options(config, settings)
        if config['protocol'] == DISER_PROTOCOL:
            from av_rig_design.perception.stage1_donor import inspect_bc_donor
            inspect_bc_donor(settings['perception_checkpoint'], **{k: v for k, v in options.items() if k != 'donor_protocol'})
        else:
            inspect_vehicle_lane_stage1(settings['perception_checkpoint'], **options)
    elif any(_file_sha256(settings[k]) != DONOR for k in ('perception_checkpoint','policy_initializer')):
        raise ValueError('V3 vehicle control requires verified Stage 1 donor 6882e53c')
    if settings['chunk_timesteps'] != 18 or type(settings['stop_timesteps']) is not int or not 0 < settings['stop_timesteps'] <= 5004 or settings['stop_timesteps'] % 18:
        raise ValueError('Stop at complete rollouts through decision 5004')
    if settings['pm_schedule'] != dict(max_lr=.0004, weight_decay=.01, total_steps=10008):
        raise ValueError('V3 keeps the 10008-update PM horizon from its first smoke')
    if any(settings[k] not in ('cpu','cuda') for k in ('policy_device','perception_device')):
        raise ValueError('Declare CPU or CUDA explicitly')
    bank = load_development_bank(settings['panels'])
    scene = read_scene_configuration(settings['fresh_scene'])
    provider = FreshCarlaProvider(scene)
    scene = provider.configuration
    acquisition = deepcopy(provider.provenance)
    provider.close()
    if _two_task(config):
        # Native DEV replay has its own static-anchor provenance and records the
        # compatible fresh TRAIN acquisition inside it. Older two-task banks
        # retain the original direct provenance contract.
        development_acquisition = (bank.get('provenance', {}).get('train_acquisition')
            if config['protocol'] == DISER_PROTOCOL else bank.get('provenance'))
        if development_acquisition != acquisition:
            raise ValueError('TRAIN and development lane acquisition/assets must match')
    server = settings['server']
    if (set(server) != {'host','port','owned','validation_port'} or server['owned'] is not True
            or server['host'] != scene['host'] or server['port'] != scene['port']
            or type(server['validation_port']) is not int or not 1 <= server['validation_port'] <= 65533
            or abs(server['validation_port'] - server['port']) < 3
            or scene['tm_port'] in range(server['validation_port'], server['validation_port'] + 3)):
        raise ValueError('Declare separate exclusively owned TRAIN/development server blocks')
    if bank['maps']['design_validation'] != scene['development_map']:
        raise ValueError('Development bank map disagrees with fresh-scene partitions')
    return settings


def load_components(config, settings, device):
    """Construct independent PM and policy encoder objects, with a lazy provider."""
    from av_rig_design.perception.cvt import load_vehicle_from_stage1
    from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
    FreshCarlaProvider, _, _ = _provider_types(config)
    options = {}
    if _two_task(config):
        from av_rig_design.perception.cvt import load_vehicle_lane_from_stage1
        options = _donor_options(config, settings)
        if config['protocol'] == DISER_PROTOCOL:
            from av_rig_design.perception.stage1_donor import load_bc_donor
            model = load_bc_donor(settings['perception_checkpoint'], device=device,
                                  **{k: v for k, v in options.items() if k != 'donor_protocol'})
        else:
            model = load_vehicle_lane_from_stage1(settings['perception_checkpoint'], device=device, **options)
    else:
        model = load_vehicle_from_stage1(settings['perception_checkpoint'], device=device)
    provider = FreshCarlaProvider(read_scene_configuration(settings['fresh_scene']))
    return model, provider, dict(features_extractor_class=BEVFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=2048, ckpt_path=settings['policy_initializer'],
            **(dict(options, supervision='vehicle_lane') if _two_task(config) else {})))


def prepare(config, destination, scene_config, bank, checkpoint, output, device='cpu', stop=18,
            validation_port=2080, original=None, resume=None, pm_bn_mode=None, donor_protocol=None):
    """Write reviewed fresh settings; checkpoints and historical settings stay intact."""
    if donor_protocol is not None and (original is not None or not _two_task(config)):
        raise ValueError('Select an exploratory donor only on fresh two-task settings')
    if original is None:
        FreshCarlaProvider, _, _ = _provider_types(config)
        provider = FreshCarlaProvider(read_scene_configuration(scene_config))
        scene = provider.configuration
        provider.close()
    if original is None:
        settings = dict(version=1, dataset_root=str(Path(bank).resolve().parent), panels=str(Path(bank).resolve()),
            canonical_annotations=None, perception_checkpoint=str(Path(checkpoint).resolve()),
            policy_initializer=str(Path(checkpoint).resolve()), pm_schedule=dict(max_lr=.0004,weight_decay=.01,total_steps=10008),
            chunk_timesteps=18, stop_timesteps=stop, perception_device=device, policy_device=device,
            output=str(Path(output).resolve()), resume=None, fresh_scene=str(Path(scene_config).resolve()),
            server=dict(host=scene['host'],port=scene['port'],owned=True,validation_port=validation_port))
        if _two_task(config):
            settings['stage1_checkpoint_sha256'] = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            if config['protocol'] == DISER_PROTOCOL:
                expected_protocol = _bc_donor_protocol(config)
                if donor_protocol not in (None, expected_protocol):
                    raise ValueError('DISeR-aligned PPO does not accept historical donors')
                settings['donor_protocol'] = expected_protocol
            elif donor_protocol is not None:
                settings['donor_protocol'] = donor_protocol
        if pm_bn_mode is not None:
            settings['pm_bn_mode'] = pm_bn_mode
    else:
        if pm_bn_mode is not None:
            raise ValueError('Resume retains the original BatchNorm adaptation mode')
        settings = json.loads(Path(original).read_text())
        settings.update(output=str(Path(output).resolve()),resume=str(Path(resume).resolve()),stop_timesteps=stop)
        receipt = json.loads((Path(resume)/'checkpoint.json').read_text())
        if receipt['provenance']['profile']['protocol'] != config['protocol'] or receipt['timesteps'] >= stop:
            raise ValueError('Resume must be a prior completed V3 checkpoint')
    target = Path(destination).resolve()
    if target.exists():
        raise ValueError('Preserve existing settings')
    # Validate before writing, using an isolated temporary JSON outside the output.
    import tempfile
    with tempfile.TemporaryDirectory() as temporary:
        candidate = Path(temporary)/'settings.json'
        candidate.write_text(json.dumps(settings))
        validated = load_settings(candidate,config)
        if resume is not None:
            from av_rig_design.pipeline.experiment import admit_run
            admit_run(config, validated)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as stream:json.dump(settings,stream,indent=2)
    result = dict(status='prepared_without_rpc',settings=str(target),stop_timesteps=stop,maximum_pm_updates=10008)
    if 'donor_protocol' in settings:
        result.update(donor_protocol=settings['donor_protocol'], stage1_checkpoint_sha256=settings['stage1_checkpoint_sha256'])
    return result


def references(environment, config, settings):
    """Evaluate independent fixed-bank captures while preserving all learner state."""
    import torch
    from av_rig_design.simulation.provider import ExclusiveCarlaOwner
    _, FreshDevelopmentProvider, load_development_bank = _provider_types(config)
    supervision = config['environment']['supervision']
    from av_rig_design.perception.training import _state_hashes
    from av_rig_design.evaluation.metrics import evaluate_cases
    from av_rig_design.simulation.contracts import INPUTS,_tensor_case,validate_capture_case
    bank=load_development_bank(settings['panels'])
    port=settings['server']['validation_port']
    owner=ExclusiveCarlaOwner(maps=bank['maps'],host=settings['server']['host'],port=port,owned=True)
    provider=FreshDevelopmentProvider(settings['panels'],owner)
    model=environment.perception
    py_state,np_state,cpu_state=random.getstate(),np.random.get_state(),torch.get_rng_state()
    cuda_state=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    primary_error = None
    before=_state_hashes(model)
    train_draws = getattr(environment.provider, 'draw_counter', None)
    updates_before = environment.optimizer_steps
    modes={m:m.training for m in model.modules()}
    try:
        fixed=config['references']['fixed_rig']
        cases=provider.capture_extended_validation(deepcopy(fixed))
        first=deepcopy(cases)
        for case in first:
            case['inputs']={k:v[:,:1].copy() for k,v in case['inputs'].items() if k in INPUTS}
            case['metadata']['rig_configuration']=deepcopy(fixed[:1])
            case['metadata']['rgb_frame_ids']=case['metadata']['rgb_frame_ids'][:1]
            for key in ('camera_world_poses_carla', 'camera_ego_poses_carla', 'semantic_frame_ids', 'depth_frame_ids'):
                if key in case['metadata']:
                    case['metadata'][key] = case['metadata'][key][:1]
            validate_capture_case(case, 'design_validation', provider.partitions, provider.kind,
                                  fixed[:1], supervision=supervision)
        result=dict(fixed_one=evaluate_cases(model,first,supervision=supervision),
                    fixed_six=evaluate_cases(model,cases,supervision=supervision),per_layout=[],first_view_rgb_exact=True)
        model.eval()
        predictions = []
        with torch.no_grad():
            for case in cases:
                inputs,_=_tensor_case(case,next(model.parameters()).device,supervision=supervision)
                pred=(model(inputs)['bev'].sigmoid()>=.4).cpu().numpy()
                predictions.append(pred)
                result['per_layout'].append(dict(scene_id=case['metadata']['scene_id'],
                    prediction_mask_sha256=hashlib.sha256(pred.tobytes()).hexdigest(),prediction_positive_cells=int(pred.sum()),
                    target_mask_sha256=hashlib.sha256(np.ascontiguousarray(case['targets']['vehicle_bev']).tobytes()).hexdigest(),
                    lane_target_sha256=case['metadata'].get('lane_target_sha256'),
                    lane_replay_paint_disagreement_cells=case['metadata'].get('lane_replay_paint_disagreement_cells'),
                    lane_valid_sha256=case['metadata'].get('lane_valid_sha256'),
                    lane_replay_valid_disagreement_cells=case['metadata'].get('lane_replay_valid_disagreement_cells'),
                    evaluation=evaluate_cases(model,[case],supervision=supervision)))
        # Compare changed occupancy within the same fixed rig; different masks alone
        # do not establish that predictions follow the vehicles.
        result['layout_changes'] = []
        for index in range(1, len(cases)):
            previous = np.asarray(cases[index-1]['targets']['vehicle_bev']) > 0
            current = np.asarray(cases[index]['targets']['vehicle_bev']) > 0
            added, removed = current & ~previous, previous & ~current
            now, prior = predictions[index], predictions[index-1]
            result['layout_changes'].append(dict(
                previous_scene=cases[index-1]['metadata']['scene_id'],
                scene=cases[index]['metadata']['scene_id'],
                newly_occupied_cells=int(added.sum()),
                newly_occupied_predicted_cells=int((added & now).sum()),
                newly_occupied_prediction_gains=int((added & now & ~prior).sum()),
                vacated_cells=int(removed.sum()),
                vacated_cells_now_clear=int((removed & ~now).sum()),
                vacated_prediction_clears=int((removed & prior & ~now).sum())))
        # Seeded independent mounts are held fixed across the same bank layouts.
        from av_rig_design.camera_design.space import camera_action_spec
        bounds = np.asarray(camera_action_spec(False)[0][1:])
        rng = np.random.RandomState(config['references']['seed'])
        result['random_six'] = []
        for index in range(config['references']['random_count']):
            rig = rng.uniform(bounds[:, 0], bounds[:, 1], size=(6, 6)).tolist()
            random_cases = provider.capture_extended_validation(rig)
            if [c['metadata']['scene_id'] for c in random_cases] != [c['metadata']['scene_id'] for c in cases]:
                raise RuntimeError('Random reference scene order differs')
            for a, b in zip(cases, random_cases):
                if any(not np.array_equal(a['targets'][key], b['targets'][key]) for key in
                       (('vehicle_bev', 'lane_bev', 'lane_valid') if _two_task(config) else ('vehicle_bev',))):
                    raise RuntimeError('Random reference targets differ')
            result['random_six'].append(dict(index=index, rig=rig,
                evaluation=evaluate_cases(model, random_cases, supervision=supervision)))
        result['random_sampling'] = dict(seed=config['references']['seed'],
            rule='Independent continuous uniform native x/y/z/pitch/yaw/FoV bounds; roll zero; all valid rigs retained')
        if before!=_state_hashes(model):
            raise RuntimeError('Reference scoring changed PM tensors')
        if train_draws != getattr(environment.provider, 'draw_counter', None) or updates_before != environment.optimizer_steps:
            raise RuntimeError('Reference scoring changed TRAIN state')
        result['scope']='Independent development fixed references; no selected-rig or final TEST claim'
        if _two_task(config):
            result['cohort'] = dict(manifest=settings['panels'], manifest_sha256=hashlib.sha256(Path(settings['panels']).read_bytes()).hexdigest())
            if 'donor_protocol' in settings:
                result['donor_protocol'] = settings['donor_protocol']
            result['perception_state_sha256'] = before
            from av_rig_design.camera_design.rewards import objective_reward
            result['objective'] = config['environment']['objective']
            result['reward_weights'] = config['environment']['reward_weights']
            result['fixed_rigs'] = dict(fixed_one=fixed[:1], fixed_six=fixed)
            for name in ('fixed_one', 'fixed_six'):
                result[name]['objective_score'] = objective_reward(result[name], result['objective'], result['reward_weights'])
            for row in result['random_six']:
                row['objective_score'] = objective_reward(row['evaluation'], result['objective'], result['reward_weights'])
        return result
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            from av_rig_design.pipeline.experiment import _close_preserving_error
            _close_preserving_error(provider, primary_error)
        finally:
            for m,mode in modes.items():
                m.training=mode
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)


def reference_check(config, settings):
    """Score matched frozen DEV rigs through admitted PPO components without training."""
    from av_rig_design.pipeline.experiment import _prepare_run

    environment, _, provenance = _prepare_run(config, settings, admission=True)
    output = Path(settings['output'])
    error, result = None, None
    cleanup_errors = []
    try:
        output.mkdir(parents=True, exist_ok=False)
        (output / 'INCOMPLETE').write_text('Frozen development references in progress\n')
        result = references(environment, config, settings)
        result.update(status='completed_frozen_development_check',
            donor_checkpoint_sha256=settings.get('stage1_checkpoint_sha256'),
            donor_protocol=settings.get('donor_protocol'),
            source_identity=provenance.get('runner_source_sha256'))
    except BaseException as caught:
        error = caught
    finally:
        try:
            environment.close()
        except BaseException as caught:
            cleanup_errors.append(dict(resource='environment', error=repr(caught)))
            if error is None:
                error = caught
    if error is not None:
        if output.is_dir():
            try:
                (output / 'failure.json').write_text(json.dumps(dict(error=repr(error),
                    cleanup_errors=cleanup_errors), indent=2))
            except Exception:
                pass  # Receipt I/O must not replace capture or cleanup errors.
        raise error
    try:
        temporary = output / 'references.json.tmp'
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(output / 'references.json')
        (output / 'INCOMPLETE').unlink()
    except BaseException as caught:
        try:
            (output / 'failure.json').write_text(json.dumps(dict(error=repr(caught),
                cleanup_errors=cleanup_errors), indent=2))
        except Exception:
            pass
        raise
    return result


def execute(config,settings,*,components=None,reference_fn=None):
    """Run only complete 18-decision chunks and retain every paired checkpoint."""
    from av_rig_design.pipeline.experiment import _prepare_run,_resume_boundary,_require_policy_device,_policy_optimizer_steps,_file_sha256
    from av_rig_design.camera_design.ppo import learn_multitask_chunk,load_multitask_checkpoint,save_multitask_checkpoint
    from stablebaselines3.common.logger import configure
    from time import perf_counter
    # Construct native components offline and bind the immutable run identity.
    environment,model,provenance=_prepare_run(config,settings,components=components)
    error=None
    logger=None
    cleanup_errors=[]
    try:
        start=_resume_boundary(settings,provenance)
        output=Path(settings['output'])
        output.mkdir(parents=True,exist_ok=False)
        marker=output/'INCOMPLETE'
        marker.write_text('Resume only complete paired checkpoints.\n')
        import sys
        import torch
        runtime = dict(python=sys.executable, python_version=sys.version,
                       torch_version=torch.__version__, numpy_version=np.__version__,
                       cuda_runtime=torch.version.cuda,
                       cuda_device=(torch.cuda.get_device_name(0) if settings['policy_device'] == 'cuda' else None))
        (output/'run.json').write_text(json.dumps(
            dict(settings=settings,provenance=provenance,runtime=runtime),indent=2))
        if settings['resume'] is not None:
            model=load_multitask_checkpoint(settings['resume'],environment,device=settings['policy_device'],expected_provenance=provenance)
        _require_policy_device(model,settings['policy_device'])
        environment.progress_offset=start
        logger=configure(str(output),format_strings=['stdout','json','csv'])
        model.set_logger(logger)
        # Frozen development references never supply rewards or training examples.
        score=reference_fn or references
        with (output/'analysis.jsonl').open('x') as analyses,(output/'transitions.jsonl').open('x') as ledger,(output/'rollouts.jsonl').open('x') as rollouts:
            analyses.write(json.dumps(dict(timestep=start,reference=score(environment,config,settings)))+'\n')
            analyses.flush()
            # Every native PPO rollout ends at a complete recoverable boundary.
            while model.num_timesteps<settings['stop_timesteps']:
                begin=model.num_timesteps
                epochs=model._n_updates
                steps=_policy_optimizer_steps(model)
                environment.progress_offset = begin
                environment.transitions.clear()
                timing={}
                tic=perf_counter()
                learn_multitask_chunk(model,18,timing=timing)
                logger.dump(step=model.num_timesteps)
                rows=environment.transitions
                if len(rows)!=18 or model._n_updates-epochs!=10 or _policy_optimizer_steps(model)-steps!=30:
                    raise RuntimeError('V3 rollout must have 18 decisions, 10 PPO epochs and 30 minibatches')
                for offset,row in enumerate(rows):
                    row['timestep']=begin+offset+1
                    if row['pm_updates']!=(2 if row['information']['requested_rig'] else 0):
                        raise RuntimeError('Incorrect V3 FIFO update count')
                    ledger.write(json.dumps(row,allow_nan=False)+'\n')
                ledger.flush()
                now=model.num_timesteps
                # Protect the completed learner boundary before optional DEV capture.
                checkpoint=save_multitask_checkpoint(output/('checkpoint-%08d'%now),model,provenance)
                receipt=json.loads((checkpoint/'checkpoint.json').read_text())
                if any(_file_sha256(checkpoint/k)!=v for k,v in receipt['sha256'].items()):
                    raise RuntimeError('Paired checkpoint hash mismatch')
                if now%108==0 or now==settings['stop_timesteps']:
                    analyses.write(json.dumps(dict(timestep=now,reference=score(environment,config,settings)))+'\n')
                    analyses.flush()
                metrics=json.loads((output/'progress.json').read_text().splitlines()[-1])
                counts=[len(r['information']['requested_rig']) for r in rows]
                record=dict(start_timestep=begin+1,end_timestep=now,mean_reward=float(np.mean([r['reward'] for r in rows])),
                    camera_counts=counts,final_camera_counts=[counts[i] for i in (5,11,17)],
                    final_rigs=[rows[i]['information']['requested_rig'] for i in (5,11,17)],
                    placement_gates=[r['action'][0] for r in rows],
                    accepted_placements=[r['action'][0] > 0 for r in rows],
                    placement_probabilities=None,pm_optimizer_steps=environment.optimizer_steps,pm_updates=sum(r['pm_updates'] for r in rows),
                    cumulative_unique_train_targets=len(set(environment.fresh_seen_target_hashes)),
                    fresh_nonempty_decisions=environment.fresh_nonempty_decisions,
                    fifo_scene_ids=[c['metadata']['scene_id'] for c in environment.fresh_fifo],
                    train_prefit_iou=float(np.mean([r['reward'] for r in rows])),
                    train_postfit_iou=[r['information'].get('training_evaluation_post_update', {}).get('scores', {}).get('vehicle') for r in rows],
                    pm_losses=[[report['loss'] for report in r['information']['training']] for r in rows],
                    ppo_optimizer_steps=30,ppo_optimization_epochs=10,ppo_metrics=metrics,checkpoint=str(checkpoint),timing_seconds=timing,seconds=perf_counter()-tic)
                if _two_task(config):
                    record['train_prefit_components'] = [r['information'].get('reward_components') for r in rows]
                    record['train_prefit_objective'] = record.pop('train_prefit_iou')
                    record['supervision'] = 'vehicle_lane'
                rollouts.write(json.dumps(record,allow_nan=False)+'\n')
                rollouts.flush()
        summary=dict(status='completed_bounded_run',initial_timesteps=start,timesteps=model.num_timesteps,
            pm_optimizer_steps=environment.optimizer_steps,latest_checkpoint=str(checkpoint),checkpoint_integrity_verified=True,
            distinct_train_targets=len(set(environment.fresh_seen_target_hashes)),fresh_scene_count=environment.fresh_nonempty_decisions,
            protocol=config['protocol'],limitations='Fresh-scene reward and FIFO adaptation change together; CPU fixture recovery does not establish identical live CARLA physics.')
        if 'donor_protocol' in settings:
            summary.update(donor_protocol=settings['donor_protocol'], stage1_checkpoint_sha256=settings['stage1_checkpoint_sha256'])
    except BaseException as caught:
        error=caught
    finally:
        # Attempt both closes, preserving the primary failure and any cleanup evidence.
        # Completed paired checkpoints remain usable even if resource cleanup fails.
        for name,resource in (('logger',logger),('environment',environment)):
            if resource is None:
                continue
            try:
                resource.close()
            except BaseException as caught:
                cleanup_errors.append(dict(resource=name,error=repr(caught)))
                if error is None:
                    error=caught
    try:
        if error is not None:
            raise error
        # Success includes mandatory cleanup, not just the final learner update.
        (output/'summary.json').write_text(json.dumps(summary,indent=2))
        marker.unlink()
        return summary
    except BaseException as caught:
        # Keep the rejected candidate ledger even when PPO cannot finish a rollout.
        output=Path(settings['output'])
        if output.is_dir():
            try:
                progress=output/'progress.jsonl'
                count=sum(1 for line in progress.read_text().splitlines() if line.strip()) if progress.is_file() else 0
                failure=dict(error=repr(caught), completed_decisions=count,
                    scene_failure=getattr(environment.provider, 'last_failure', None))
                if cleanup_errors:
                    failure['cleanup_errors']=cleanup_errors
                (output/'failure.json').write_text(json.dumps(failure,indent=2,allow_nan=False))
            except Exception:
                pass  # Never replace the original acquisition error.
        raise


def capture_check(config,settings):
    """Manually acquire two fresh scenes at one fixed rig without loading models."""
    FreshCarlaProvider, _, _ = _provider_types(config)
    provider=FreshCarlaProvider(read_scene_configuration(settings['fresh_scene']))
    output=Path(settings['output'])
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    captures=[]
    marker=output/'INCOMPLETE'
    marker.write_text('Two-capture diversity check has not completed.\n')
    close_attempted = False
    cleanup_error = None
    try:
        for index in range(2):
            case=provider.capture(deepcopy(config['references']['fixed_rig']),'train')[0]
            np.savez_compressed(output/('capture-%02d.npz'%index),**case['inputs'],**case['targets'])
            if config['protocol'] == DISER_PROTOCOL:
                # Retain independent annotation evidence only in this bounded diagnostic,
                # never in the policy inputs or six-observation training FIFO.
                teacher = provider._client.last_capture['lane_teacher']
                evidence = output/('teacher-%02d.npz' % index)
                np.savez_compressed(evidence, **{key: value for key, value in teacher.items()
                    if isinstance(value, np.ndarray)})
                (output/('teacher-%02d.json' % index)).write_text(json.dumps(
                    {key: value for key, value in teacher.items() if not isinstance(value, np.ndarray)},
                    indent=2, allow_nan=False))
                case['metadata']['teacher_evidence_file'] = evidence.name
                case['metadata']['teacher_evidence_sha256'] = hashlib.sha256(evidence.read_bytes()).hexdigest()
            rows.append(case['metadata'])
            captures.append(case)
        (output/'capture-check.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
        # CARLA world-to-ego floating point composition can differ across scenes.
        # Use the native contract tolerance, while recording the measured drift.
        calibration_difference = {}
        for key, rtol in (('intrinsics', 1e-5), ('extrinsics', 0.)):
            first, second = captures[0]['inputs'][key], captures[1]['inputs'][key]
            calibration_difference[key] = float(np.max(np.abs(first-second)))
            if not np.allclose(first, second, atol=1e-3, rtol=rtol):
                raise RuntimeError('Fixed-rig calibration changed beyond native tolerance: ' + key)
        if rows[0]['rig_configuration'] != rows[1]['rig_configuration']:
            raise RuntimeError('Fixed rig changed between captures')
        hashes = [hashlib.sha256(np.ascontiguousarray(c['targets']['vehicle_bev']).tobytes()).hexdigest()
                  for c in captures]
        if (len(set(hashes)) != 2 or rows[0]['scene_id'] == rows[1]['scene_id']
                or rows[0]['scene_signature'] == rows[1]['scene_signature']):
            raise RuntimeError('Two captures did not establish content-distinct vehicle targets')
        receipt = dict(status='captured_distinct_targets',output=str(output),captures=2,
                    calibration_maximum_difference=calibration_difference,
                    calibration_tolerance=dict(atol=.001,intrinsics_rtol=1e-5,extrinsics_rtol=0.),
                    vehicle_target_hashes=hashes,metadata=rows)
        if _two_task(config):
            # New two-task capture admission includes successful owned cleanup.
            close_attempted = True
            try:
                provider.close()
            except BaseException as caught:
                cleanup_error = caught
                raise
        (output/'complete.json').write_text(json.dumps(receipt, indent=2, allow_nan=False))
        marker.unlink()
        return receipt
    except BaseException as error:
        # Preserve pre-image spawn failures instead of leaving only INCOMPLETE.
        failure = deepcopy(getattr(provider, 'last_failure', None)) or dict(error=repr(error))
        if _two_task(config):
            if not close_attempted:
                close_attempted = True
                try:
                    provider.close()
                except BaseException as caught:
                    cleanup_error = caught
            failure['error'] = repr(error)
            if cleanup_error is not None:
                failure['cleanup_errors'] = [dict(resource='provider', error=repr(cleanup_error))]
            try:
                (output/'failure.json').write_text(json.dumps(failure, indent=2, allow_nan=False))
            except Exception:
                pass  # A receipt-writing failure must not replace the primary failure.
        else:
            (output/'failure.json').write_text(json.dumps(failure, indent=2, allow_nan=False))
        raise
    finally:
        if not _two_task(config):
            provider.close()


def comparison_plan(config, output, selected_path, nuscenes_path):
    """Record camera comparisons without claiming selection or TEST readiness."""
    from av_rig_design.camera_design.space import validate_rig, camera_action_spec
    documents = {}
    for name, path in [('selected', selected_path), ('nuscenes', nuscenes_path)]:
        document = json.loads(Path(path).read_text())
        if set(document) != {'rig', 'provenance'} or not document['provenance']:
            raise ValueError('Each declared rig requires geometry and selection/source provenance')
        documents[name] = dict(rig=validate_rig(document['rig']), provenance=document['provenance'])
    count = len(documents['selected']['rig'])
    bounds = np.asarray(camera_action_spec(False)[0][1:])
    rng = np.random.RandomState(config['references']['seed'])
    random_rigs = [rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, 6)).tolist()
                   for _ in range(config['references']['random_count'])]
    plan = dict(protocol=config['protocol'], status='prepared_not_evaluated',
        selected=documents['selected'], nuscenes=documents['nuscenes'],
        fixed_one=config['references']['fixed_rig'][:1], fixed_six=config['references']['fixed_rig'],
        random_matched_camera_count=count, random_rigs=random_rigs,
        random_seed=config['references']['seed'],
        sampling_rule='Independent uniform native bounds; retain every valid rig; no best-of-random claim',
        threshold=.4, matched_scene_required=True,
        perception_protocol='Equal adaptation from one training-only common checkpoint for every rig',
        unresolved=['Common checkpoint identity', 'Equal adaptation budget',
                    'Independent final TEST scene manifest; never used for selection'],
        limitation='Fixed-six reference scores are not learned-rig scores; camera-count mismatches are resource comparisons')
    destination=Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x') as stream:
        json.dump(plan,stream,indent=2)
    return plan


def verify_selected_rigs(selections, config, expected_donor_sha256):
    """Bind supplied geometry to a recorded decision in each completed search arm."""
    from av_rig_design.pipeline.experiment import _file_sha256
    source_identity, comparison_identity = None, None
    expected_protocol = _bc_donor_protocol(config)
    for name, objective in (('vehicle_selected', 'vehicle'), ('joint_selected', 'joint')):
        record = selections[name]
        proof = record['provenance']
        if not {'run', 'transitions_sha256', 'decision'} <= set(proof):
            raise ValueError('Selected geometry requires run, transitions_sha256 and decision evidence')
        run = Path(proof['run']).resolve()
        summary = json.loads((run/'summary.json').read_text())
        decision = proof['decision']
        if ((run/'INCOMPLETE').exists() or summary.get('status') != 'completed_bounded_run'
                or type(decision) is not int or not 0 < decision <= summary['timesteps']):
            raise ValueError('Selected geometry must come from a completed run decision')
        ledger = run/'transitions.jsonl'
        if _file_sha256(ledger) != proof['transitions_sha256']:
            raise ValueError('Selected transition ledger hash differs')
        rows = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
        matches = [row for row in rows if row['timestep'] == decision]
        if (len(matches) != 1 or not matches[0].get('terminal')
                or matches[0]['information']['requested_rig'] != record['rig']):
            raise ValueError('Selected rig differs from recorded camera geometry')
        bundle = run/('checkpoint-%08d' % (((decision-1)//18+1)*18))
        receipt = json.loads((bundle/'checkpoint.json').read_text())
        profile = receipt['provenance']['profile']
        if ((bundle/'INCOMPLETE').exists() or receipt.get('format_version') != 1
                or receipt.get('chunk_size') != 18
                or receipt.get('timesteps') != ((decision-1)//18+1)*18
                or profile['protocol'] != DISER_PROTOCOL
                or profile['environment']['objective'] != objective
                or set(receipt['sha256']) != {'policy.zip', 'training.pt'}):
            raise ValueError('Selected arm checkpoint protocol differs')
        provenance = receipt['provenance']
        expected_profile = deepcopy(config)
        expected_profile['environment'].update(objective=objective,
            reward_weights=dict(vehicle=1. if objective == 'vehicle' else .5,
                                lane=0. if objective == 'vehicle' else .5, signal=0.))
        sources = provenance.get('runner_source_sha256')
        if (profile != expected_profile or provenance.get('scope') != 'bounded_live_development'
                or provenance.get('donor_protocol') != expected_protocol
                or provenance.get('pm_handoff', {}).get('protocol') != expected_protocol
                or any(provenance.get('inputs', {}).get(key) != expected_donor_sha256
                       for key in ('perception_checkpoint', 'policy_initializer'))
                or not sources or source_identity is not None and source_identity != sources):
            raise ValueError('Selected arms must share the completed common donor and implementation')
        source_identity = sources
        # Provider provenance already replaces operator paths/ports with asset
        # hashes and acquisition parameters. Compare it rather than the raw scene
        # file digest, which also changes when only an RPC host is relocated.
        required = ('inputs', 'provider', 'pm_handoff', 'pm_schedule',
                    'chunk_timesteps', 'policy_ortho_init', 'devices', 'development_acquisition_compatibility')
        if any(key not in provenance for key in required):
            raise ValueError('Selected arms lack controlled runtime provenance')
        budget = summary.get('timesteps')
        if (type(budget) is not int or budget <= 0 or budget % 18
                or budget > config['budget']['search_timesteps']):
            raise ValueError('Selected arms require a completed whole-rollout comparison budget')
        semantic = {key: deepcopy(provenance[key]) for key in required}
        semantic.update(completed_timesteps=budget,
            pm_batchnorm_mode=provenance.get('pm_batchnorm', {}).get('mode', 'normal'),
            runtime_capture=deepcopy(provenance.get('runtime_capture')))
        if comparison_identity is not None and semantic != comparison_identity:
            raise ValueError('Selected arms differ in runtime protocol, development data or completed budget')
        comparison_identity = semantic
        for filename, digest in receipt['sha256'].items():
            if _file_sha256(bundle/filename) != digest:
                raise ValueError('Selected arm checkpoint payload hash differs')
    return dict(completed_timesteps=comparison_identity['completed_timesteps'],
        budget_scope='full_5004_search' if comparison_identity['completed_timesteps'] == 5004 else 'bounded_development_search',
        controlled_runtime_provenance=comparison_identity)


def frozen_rig_comparison(model, provider, config, selections):
    """Score actual selected rigs and count-matched controls on matched DEV scenes.

    This is a frozen common-donor development diagnostic. It neither selects a
    winning rig using DEV nor substitutes for equal per-rig TRAIN adaptation.
    """
    import torch
    from av_rig_design.camera_design.space import validate_rig, camera_action_spec
    from av_rig_design.evaluation.metrics import evaluate_cases
    from av_rig_design.perception.training import _state_hashes
    from av_rig_design.simulation.contracts import validate_capture_case

    if set(selections) != {'vehicle_selected', 'joint_selected'}:
        raise ValueError('Declare both actual vehicle and joint selected rigs')
    candidates = {}
    for name, value in selections.items():
        if set(value) != {'rig', 'provenance'} or not isinstance(value['provenance'], dict) or not value['provenance']:
            raise ValueError('Each selected rig needs its explicit selection provenance')
        rig = validate_rig(value['rig'], False)
        if not rig:
            raise ValueError('Selected-rig capture requires at least one physical camera')
        candidates[name] = dict(rig=rig, provenance=deepcopy(value['provenance']), condition='selected')
    # Every sampled rig is retained, including low-scoring and tied controls.
    bounds = np.asarray(camera_action_spec(False)[0][1:])
    rng = np.random.RandomState(config['references']['seed'])
    for count in sorted({6} | {len(value['rig']) for value in candidates.values()}):
        candidates['fixed_%d' % count] = dict(rig=deepcopy(config['references']['fixed_rig'][:count]),
            condition='documented_fixed_prefix', provenance={'camera_count': count})
        for index in range(config['references']['random_count']):
            candidates['random_%d_%d' % (count, index)] = dict(
                rig=rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, 6)).tolist(),
                condition='seeded_random_held_fixed', provenance=dict(seed=config['references']['seed'], index=index))
    before = _state_hashes(model)
    modes = {module: module.training for module in model.modules()}
    python_rng, numpy_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    rows, canonical = {}, None
    try:
        model.eval()
        for name, candidate in candidates.items():
            cases = provider.capture_extended_validation(deepcopy(candidate['rig']))
            proofs = []
            for case in cases:
                validate_capture_case(case, 'design_validation', provider.partitions, provider.kind,
                                      candidate['rig'], supervision='vehicle_lane')
                metadata = case['metadata']
                signature = metadata.get('scene_signature')
                if not signature:
                    raise ValueError('Matched selected-rig evaluation requires actual scene signatures')
                proofs.append(dict(scene_id=metadata['scene_id'], scene_signature=signature,
                    targets={key: hashlib.sha256(np.ascontiguousarray(case['targets'][key]).tobytes()).hexdigest()
                             for key in ('vehicle_bev', 'lane_bev', 'lane_valid')}))
            if not proofs or canonical is not None and proofs != canonical:
                raise ValueError('Selected-rig scene state, targets or lane validity support differs')
            canonical = proofs
            per_scene = []
            for case in cases:
                score = evaluate_cases(model, [case], threshold=.4, supervision='vehicle_lane')
                per_scene.append(dict(scene_id=case['metadata']['scene_id'], evaluation=score,
                    vehicle_reward=score['scores']['vehicle'],
                    joint_reward=.5 * (score['scores']['vehicle'] + score['scores']['lane'])))
            rows[name] = dict(candidate, camera_count=len(candidate['rig']), per_scene=per_scene,
                pooled=evaluate_cases(model, cases, threshold=.4, supervision='vehicle_lane'),
                mean_vehicle_reward=float(np.mean([r['vehicle_reward'] for r in per_scene])),
                mean_joint_reward=float(np.mean([r['joint_reward'] for r in per_scene])))
            if before != _state_hashes(model):
                raise RuntimeError('Frozen rig evaluation changed parameters or buffers')
        differences = []
        for selected in ('vehicle_selected', 'joint_selected'):
            for name, row in rows.items():
                if (row['condition'] == 'selected' or (row['camera_count'] != rows[selected]['camera_count']
                        and name != 'fixed_6')):
                    continue
                differences.append(dict(selected=selected, reference=name,
                    camera_count_matched=row['camera_count'] == rows[selected]['camera_count'],
                    vehicle=[a['vehicle_reward']-b['vehicle_reward'] for a,b in zip(rows[selected]['per_scene'],row['per_scene'])],
                    joint=[a['joint_reward']-b['joint_reward'] for a,b in zip(rows[selected]['per_scene'],row['per_scene'])]))
        differences.append(dict(selected='joint_selected', reference='vehicle_selected',
            camera_count_matched=rows['joint_selected']['camera_count'] == rows['vehicle_selected']['camera_count'],
            vehicle=[a['vehicle_reward']-b['vehicle_reward'] for a,b in zip(rows['joint_selected']['per_scene'],rows['vehicle_selected']['per_scene'])],
            joint=[a['joint_reward']-b['joint_reward'] for a,b in zip(rows['joint_selected']['per_scene'],rows['vehicle_selected']['per_scene'])]))
        return dict(status='completed_frozen_development_comparison', candidates=rows,
            paired_differences=differences, matched_scenes=canonical, threshold=.4,
            state_unchanged=True, model_state_sha256=before,
            sampling='Independent uniform native mounts, roll zero; all seeded random rigs retained',
            limitations='Previously used DEVELOPMENT scenes; frozen common donor, no final per-rig adaptation or TEST claim. Different camera counts are separate resource conditions.')
    finally:
        for module, mode in modes.items():
            module.training = mode
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)


def evaluate_selected_rigs(config, settings, selection_path):
    """Manually render selected rigs with the strict completed common B+C donor."""
    from av_rig_design.perception.stage1_donor import load_bc_donor
    from av_rig_design.simulation.provider import ExclusiveCarlaOwner
    if config['protocol'] != DISER_PROTOCOL or settings['resume'] is not None:
        raise ValueError('Frozen comparison requires fresh DISeR-aligned settings and the common donor')
    selections = json.loads(Path(selection_path).read_text())
    if set(selections) != {'vehicle_selected', 'joint_selected'}:
        raise ValueError('Declare the two completed selected search arms')
    selection_verification = verify_selected_rigs(selections, config, settings['stage1_checkpoint_sha256'])
    options = _donor_options(config, settings)
    model = load_bc_donor(settings['perception_checkpoint'], device=settings['perception_device'],
                          **{k: v for k, v in options.items() if k != 'donor_protocol'})
    _, provider_type, load_bank = _provider_types(config)
    bank = load_bank(settings['panels'])
    owner = ExclusiveCarlaOwner(maps=bank['maps'], host=settings['server']['host'],
                               port=settings['server']['validation_port'], owned=True)
    provider = provider_type(settings['panels'], owner)
    output = Path(settings['output'])
    output.mkdir(parents=True, exist_ok=False)
    (output/'INCOMPLETE').write_text('Frozen development comparison in progress\n')
    primary, cleanup_errors = None, []
    try:
        result = frozen_rig_comparison(model, provider, config, selections)
        result.update(selection_verification=selection_verification, donor_provenance=model.stage1_provenance,
            selection_sha256=hashlib.sha256(Path(selection_path).read_bytes()).hexdigest(),
            development_manifest_sha256=hashlib.sha256(Path(settings['panels']).read_bytes()).hexdigest())
    except BaseException as error:
        primary = error
    finally:
        try:
            provider.close()
        except BaseException as error:
            cleanup_errors.append(dict(resource='development_provider', error=repr(error)))
            if primary is None:
                primary = error
    if primary is not None:
        try:
            (output/'failure.json').write_text(json.dumps(dict(error=repr(primary),
                cleanup_errors=cleanup_errors), indent=2))
        except Exception:
            pass  # Receipt I/O must not replace the acquisition/cleanup exception.
        raise primary
    (output/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    (output/'INCOMPLETE').unlink()
    return result


def main_operation(args, config):
    """Use the existing CLI operations with explicit V3 settings and boundaries."""
    from av_rig_design.pipeline.experiment import admit_run, describe_config, _prepare_run, _resume_boundary
    from av_rig_design.camera_design.ppo import load_multitask_checkpoint
    if args.pm_bn_mode is not None and not args.prepare_settings:
        raise ValueError('Select the PM BatchNorm mode only when preparing fresh V3 settings')
    if sum(bool(v) for v in (getattr(args, 'evaluate_selected_rigs', None),getattr(args, 'prepare_lane_development', None),
            getattr(args, 'reference_check', False),args.execute,args.capture_check,args.baselines,args.prepare_settings,
            args.prepare_long_resume,args.prepare_continuation,args.verify_restore,args.prepare_comparison_plan)) > 1:
        raise ValueError('Select one V3 operation')
    if getattr(args, 'prepare_lane_development', None):
        if not _two_task(config) or not args.scene_config:
            raise ValueError('Lane development preparation requires a two-task profile and scene config')
        from av_rig_design.simulation.fresh import FreshVehicleLaneProvider, prepare_vehicle_lane_development_bank
        from av_rig_design.simulation.provider import ExclusiveCarlaOwner
        configuration = read_scene_configuration(args.scene_config)
        if config['protocol'] == DISER_PROTOCOL:
            from av_rig_design.simulation.fresh import (FreshDiserVehicleLaneProvider,
                prepare_diser_vehicle_lane_development_bank)
            FreshVehicleLaneProvider = FreshDiserVehicleLaneProvider
            prepare_vehicle_lane_development_bank = prepare_diser_vehicle_lane_development_bank
        provider = FreshVehicleLaneProvider(configuration)
        scene = provider.configuration
        provider.close()  # Offline validation did not acquire a CARLA client.
        owner = ExclusiveCarlaOwner(maps=dict(train=scene['map_name'], design_validation=scene['development_map']),
            host=scene['host'], port=args.validation_port or 2080, owned=True)
        primary = None
        try:
            manifest = prepare_vehicle_lane_development_bank(args.prepare_lane_development, scene, owner,
                rig=config['references']['fixed_rig'])
            return dict(status='prepared_lane_development', manifest=str(manifest))
        except BaseException as error:
            primary = error
            raise
        finally:
            from av_rig_design.pipeline.experiment import _close_preserving_error
            _close_preserving_error(owner, primary)
    if args.prepare_comparison_plan:
        if not args.selected_rig or not args.nuscenes_rig:
            raise ValueError('Comparison plan requires declared selected and nuScenes rigs')
        return comparison_plan(config,args.prepare_comparison_plan,args.selected_rig,args.nuscenes_rig)
    if args.prepare_continuation or args.baselines:
        raise ValueError('Use --prepare-long-resume for V3; frozen references run before PPO')
    if args.prepare_settings:
        if not all((args.scene_config,args.bank,args.checkpoint,args.output)):
            raise ValueError('V3 preparation requires scene config, bank, checkpoint and output')
        return prepare(config,args.prepare_settings,args.scene_config,args.bank,args.checkpoint,args.output,
            device=args.device,stop=args.stop_timesteps or 18,validation_port=args.validation_port or 2080,
            pm_bn_mode=args.pm_bn_mode, donor_protocol=getattr(args, 'donor_protocol', None))
    if args.prepare_long_resume:
        if not all((args.original_settings,args.resume_checkpoint,args.output,args.stop_timesteps)):
            raise ValueError('V3 resume preparation requires original settings, checkpoint, output and stop')
        return prepare(config,args.prepare_long_resume,None,None,None,args.output,
            original=args.original_settings,resume=args.resume_checkpoint,stop=args.stop_timesteps)
    if not args.run_settings:
        if args.execute or args.capture_check or args.verify_restore or getattr(args, 'evaluate_selected_rigs', None) or getattr(args, 'reference_check', False):
            raise ValueError('Provide run settings')
        return describe_config(config)
    settings=load_settings(args.run_settings,config)
    if getattr(args, 'reference_check', False):
        return reference_check(config, settings)
    if getattr(args, 'evaluate_selected_rigs', None):
        return evaluate_selected_rigs(config, settings, args.evaluate_selected_rigs)
    if args.capture_check:
        return capture_check(config,settings)
    if args.execute:
        return execute(config,settings)
    if args.verify_restore:
        if settings['resume'] is None:
            raise ValueError('Restore verification requires a checkpoint')
        environment,model,provenance=_prepare_run(config,settings,admission=True)
        try:
            before=_resume_boundary(settings,provenance)
            restored=load_multitask_checkpoint(settings['resume'],environment,device='cpu',expected_provenance=provenance)
            return dict(status='restored_without_rpc',timesteps=restored.num_timesteps,
                expected_timesteps=before,pm_updates=environment.optimizer_steps,
                scheduler_last_epoch=environment.scheduler.last_epoch,
                scheduler_total_steps=environment.scheduler.total_steps,
                fifo_size=len(environment.fresh_fifo),
                scene_draw_counter=getattr(environment.provider, 'draw_counter', None),
                paired_checkpoint_integrity_verified=True)
        finally:
            environment.close()
    return admit_run(config,settings)
