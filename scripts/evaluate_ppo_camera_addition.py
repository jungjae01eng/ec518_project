"""Manually score recorded skip-to-add counterfactuals on the frozen PPO panel.

Preparation never connects to CARLA. Rendering requires an explicitly allocated
server; this script never launches servers, PPO, optimizers, or training.
"""

import argparse
import ast
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
WEIGHTS = dict(vehicle=.5, lane=.5, signal=0.)
FIRST, LAST, BOUNDARY = 3853, 3960, 3852
SEGMENT = 'vehicle_lane_5004_fixed_9121229_resume_20261206_160045_1238142'
PREVIOUS = 'vehicle_lane_5004_fixed_9121229_resume_20261206_153021_1232191'
LOCAL_CHECKPOINTS = REPO / 'outputs/diagnostics/20261205_011201_tesu-ppo-vehicle-lane/assets/checkpoints'
# Reviewed Dec 6: the local capture adds recorded-NPC replay and the previously
# verified shared sensor deadline. Geometry, targets and admission checks stay
# identical. Pin this exact pair instead of admitting arbitrary source drift.
REPLAY_CAPTURE_AST_PAIR = (
    'ea99f8a1f09404ab8bb3eb10d9e0b5dbd9fdac0f3623f7e7db6b6fe469f1e989',
    '38673a34c421947c6d3b5415fdbdd3eef2b6e5f26e8064ea56d5f5c764e93a4d')
REPLAY_CAPTURE_FILE_PAIR = (
    '090c9cb68801ba090792492c30a714050cb978ade68bd344f3fccbbbb4aa96e4',
    'e270970991fb55bc5c7d5d6a796d65c37825d35c95d731f698084bfd5cbb17a3')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def decode_mount(action):
    """Decode the saved normalized action, without clipping or changing its pose."""
    from av_rig_design.camera_design.space import camera_action_spec
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
        raise ValueError('Expected the complete seven-dimensional saved action in [-1,1]')
    low, high = np.asarray(camera_action_spec(False)[0], dtype=np.float64).T
    return (low + (action + 1.) * (high - low) / 2.)[1:].tolist()


def select_episodes(records):
    """Select first, lower-middle and last of exactly eighteen complete episodes."""
    rows = [row for row in records if FIRST <= row.get('timestep', -1) <= LAST]
    if [row.get('timestep') for row in rows] != list(range(FIRST, LAST + 1)):
        raise ValueError('Require exactly 108 ordered, unique decisions 3853 through 3960')
    episodes = [rows[index:index + 6] for index in range(0, len(rows), 6)]
    for episode in episodes:
        if ([row.get('episode_decision') for row in episode] != list(range(1, 7))
                or [row.get('terminal') for row in episode] != [False] * 5 + [True]):
            raise ValueError('Saved decisions do not form complete six-decision episodes')
    return [episodes[0], episodes[(len(episodes) - 1) // 2], episodes[-1]]


def build_rigs(episodes, seed=20261206):
    """Preserve each first camera and append one of five fixed uniform mounts."""
    from av_rig_design.camera_design.space import camera_action_spec, validate_rig
    bounds = np.asarray(camera_action_spec(False)[0][1:], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    bank = rng.uniform(bounds[:, 0], bounds[:, 1], size=(5, 6)).tolist()
    records, unavailable = [], []
    for episode in episodes:
        first, second = episode[:2]
        start = first['timestep']
        info = first.get('information', {})
        rig = info.get('requested_rig')
        if rig is None:
            recorded = info.get('recorded_rigs', [])
            if not recorded or any(value != recorded[0] for value in recorded):
                raise ValueError('No unique recorded first camera at timestep %d' % start)
            rig = recorded[0]
        rig = validate_rig(rig, False)
        if len(rig) != 1:
            raise ValueError('The selected episode did not begin with exactly one camera')
        if first.get('action') is not None:
            if (first['action'][0] <= 0 or not np.allclose(
                    decode_mount(first['action']), rig[0], atol=1e-8, rtol=0)):
                raise ValueError('First action does not reconstruct its saved camera')
        if second.get('information', {}).get('requested_rig') != rig:
            raise ValueError('Decision 2 did not retain the unchanged one-camera rig')
        base = dict(episode_start=start, baseline_id='episode-%d-baseline' % start)
        records.append(dict(base, rig_id=base['baseline_id'], condition='baseline', rig=rig))
        try:
            action = second.get('action')
            mount = decode_mount(action)
        except (TypeError, ValueError) as error:
            unavailable.append(dict(episode_start=start, condition='skipped', reason=str(error)))
        else:
            # A recoverable add action contradicts this skip counterfactual;
            # it is not a missing parameter that can be reported unavailable.
            if action[0] > 0:
                raise ValueError('Decision 2 is not a saved skip action')
            forced = list(action)
            forced[0] = 1.
            records.append(dict(base, rig_id='episode-%d-skipped' % start, condition='skipped',
                rig=validate_rig(rig + [mount]), saved_action=action, forced_action=forced,
                action_timestep=second['timestep']))
        for index, mount in enumerate(bank):
            records.append(dict(base, rig_id='episode-%d-random-%d' % (start, index + 1),
                condition='random', random_index=index + 1, rig=validate_rig(rig + [mount])))
    sampling = dict(seed=seed, generator='numpy.random.PCG64', bounds=bounds.tolist(),
        rule='five independent uniform physical x/y/z/pitch/yaw/FoV mounts; one shared bank across episodes; no ranking or redraw',
        bank=bank, units=['m', 'm', 'm', 'degrees', 'degrees', 'degrees'], roll=0.)
    return dict(rigs=records, unavailable=unavailable, sampling=sampling)


def _ast_definition(path, dotted):
    nodes = ast.parse(Path(path).read_text()).body
    for part in dotted.split('.'):
        node = next((item for item in nodes if getattr(item, 'name', None) == part), None)
        if node is None:
            raise ValueError('Missing deployed definition %s in %s' % (dotted, path))
        nodes = getattr(node, 'body', [])
    # Comments and docstrings do not change an execution contract.
    node = deepcopy(node)
    for child in ast.walk(node):
        body = getattr(child, 'body', None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            value = body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                body.pop(0)
    return ast.dump(node, include_attributes=False)


def verify_source_parity(deployed_root, local_root=REPO):
    """Refuse changed action, preprocessing, prediction, reward or scene semantics."""
    checks = {
        'camera_design/space.py': ['camera_action_spec', 'validate_rig'],
        'pipeline/environment.py': ['MultiTaskCameraEnv._apply_action', 'MultiTaskCameraEnv._step'],
        'evaluation/metrics.py': ['evaluate_cases'],
        'camera_design/rewards.py': ['objective_reward'],
        'simulation/contracts.py': ['_tensor_case', 'rig_calibration', 'validate_capture_case'],
        'simulation/provider.py': ['CarlaCaptureProvider._geometry', 'CarlaCaptureProvider._same_geometry',
                                  'CarlaCaptureProvider._canonical_lane', 'CarlaCaptureProvider._capture'],
        'perception/model.py': ['MultiTaskPerception'],
    }
    result = {}
    for relative, names in checks.items():
        relative = 'av_rig_design/' + relative
        deployed, local = Path(deployed_root) / relative, Path(local_root) / relative
        adaptations = []
        for name in names:
            old, new = _ast_definition(deployed, name), _ast_definition(local, name)
            if old != new:
                pair = tuple(hashlib.sha256(value.encode()).hexdigest() for value in (old, new))
                if (relative != 'av_rig_design/simulation/provider.py'
                        or name != 'CarlaCaptureProvider._capture' or pair != REPLAY_CAPTURE_AST_PAIR):
                    raise ValueError('Deployed implementation differs: %s:%s; review before scoring' % (relative, name))
                adaptations.append(dict(definition=name, sha256_pair=pair,
                    change='recorded-NPC reconstruction and shared sensor deadline; strict geometry and target checks unchanged'))
        result[relative] = dict(deployed_sha256=digest(deployed), local_sha256=digest(local),
                               definitions=names, reviewed_adaptations=adaptations)
    relative = 'av_rig_design/data_collection/capture.py'
    pair = (digest(Path(deployed_root) / relative), digest(Path(local_root) / relative))
    if pair[0] != pair[1] and pair != REPLAY_CAPTURE_FILE_PAIR:
        raise ValueError('Capture implementation differs from the reviewed replay/deadline adaptation')
    result[relative] = dict(deployed_sha256=pair[0], local_sha256=pair[1],
        reviewed_adaptation=None if pair[0] == pair[1] else 'recorded-NPC replay and synchronized shared sensor deadline')
    return result


def effective_profile(source, recorded, settings):
    """Use the receipt's resolved profile, allowing only documented launch overrides."""
    adjusted = deepcopy(source)
    overrides = {}
    for section, key in (('budget', 'search_timesteps'), ('perception', 'common_checkpoint')):
        old, new = adjusted[section][key], recorded[section][key]
        if old != new:
            if section == 'perception' and new != settings['perception_checkpoint']:
                raise ValueError('Resolved checkpoint override differs from launch settings')
            if section == 'budget' and (type(new) is not int or new < settings['stop_timesteps']
                                       or new % recorded['ppo']['n_steps']):
                raise ValueError('Invalid resolved search-budget override')
            adjusted[section][key] = new
            overrides[section + '.' + key] = dict(source=old, resolved=new)
    if adjusted != recorded:
        raise ValueError('Resolved profile changes more than the inspected budget/checkpoint overrides')
    return deepcopy(recorded), overrides


def resolve_inputs(root, stage1=None, stage2=None):
    """Support a bounded SCC directory mirror, without copying or rewriting assets."""
    root = Path(root)
    mirrored = (root / 'source_for_jungjae').is_dir() or (root / 'ppo_vehicle_lane_54').is_dir()
    if mirrored:
        setup = root / 'ppo_vehicle_lane_54'
        deployed = root / 'source_for_jungjae'
        paths = dict(transitions=root / 'outputs/rl' / SEGMENT / 'transitions.jsonl',
            run=root / 'outputs/rl' / SEGMENT / 'run.json',
            settings=setup / ('run_settings_5004_fixed_9121229_resume_20261206_160045_1238142.json'),
            profile=deployed / 'av_rig_design/configs/shared_experiment_b_vehicle_lane_504.yaml',
            panels=setup / 'panels.json', assets=setup / 'assets', canonical=setup / 'canonical_9081793/manifest.json',
            bundle=root / 'outputs/rl' / PREVIOUS / 'checkpoint-00003852', deployed=deployed,
            stage1=LOCAL_CHECKPOINTS / 'stage1.ckpt', stage2=LOCAL_CHECKPOINTS / 'stage2.ckpt')
    else:
        paths = dict(transitions=root / 'transitions.jsonl', run=root / 'run.json', settings=root / 'settings.json',
            profile=root / 'profile.yaml', panels=root / 'panels.json', assets=root / 'assets',
            canonical=root / 'canonical/manifest.json', bundle=root / 'checkpoints/step3852', deployed=root / 'deployed',
            stage1=root / 'checkpoints/stage1.ckpt', stage2=root / 'checkpoints/stage2.ckpt')
    if stage1 is not None:
        paths['stage1'] = Path(stage1).resolve()
    if stage2 is not None:
        paths['stage2'] = Path(stage2).resolve()
    return paths


class _OfflineOwner:
    """Permit constructor validation without creating a simulator connection."""
    def client_for(self, role):
        raise RuntimeError('Offline preparation cannot connect to CARLA')

    def ambient_lights(self, *args):
        raise RuntimeError('Offline preparation cannot change a simulator')

    def close(self):
        pass


def make_provider(root, settings, panels, owner):
    """Relocate physical files while retaining their original logical provenance."""
    from av_rig_design.simulation.provider import _read_assets, CarlaCaptureProvider
    paths = settings['_local_paths']
    plan, assets, provenance = _read_assets(paths['assets'])
    provenance['dataset_root'] = settings['dataset_root']
    return CarlaCaptureProvider(plan, assets, panels, owner, provenance=provenance,
        canonical_annotations=paths['canonical'],
        sensor_receive_timeout=settings.get('sensor_receive_timeout', 120.))


def prepare_inputs(root, stage1=None, stage2=None):
    """Check frozen source and artifact lineage without rendering or inference."""
    from av_rig_design.pipeline.experiment import load_experiment_config
    root = Path(root)
    paths = resolve_inputs(root, stage1, stage2)
    required = {key: paths[key] for key in ('transitions', 'run', 'settings', 'profile', 'panels', 'canonical', 'stage1', 'stage2')}
    required['generation_config'] = paths['assets'] / 'generation_config.yaml'
    required.update({name: paths['bundle'] / name for name in ('checkpoint.json', 'policy.zip', 'training.pt')})
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing required artifacts:\n' + '\n'.join(missing))
    source = verify_source_parity(paths['deployed'])
    settings = json.loads(paths['settings'].read_text())
    run_receipt = json.loads(paths['run'].read_text())
    if any(run_receipt.get('settings', {}).get(key) != value for key, value in settings.items()):
        raise ValueError('Segment run receipt differs from its supplied launch settings')
    source_profile = load_experiment_config(paths['profile'])
    profile, profile_overrides = effective_profile(source_profile, run_receipt['provenance']['profile'], settings)
    environment = profile['environment']
    if (profile['experiment'] != 'B' or profile['evaluation_threshold'] != .4
            or environment['objective'] != 'joint' or environment['reward_weights'] != WEIGHTS):
        raise ValueError('Require the deployed Experiment B, threshold .4 and vehicle/lane .5/.5 reward')
    rows = [json.loads(line) for line in paths['transitions'].read_text().splitlines() if line.strip()]
    episodes = select_episodes(rows)
    rigs = build_rigs(episodes)
    panels = json.loads(paths['panels'].read_text())
    scene_ids = [case['scene_id'] for case in panels['design_validation']]
    if len(scene_ids) != 3 or len(set(scene_ids)) != 3:
        raise ValueError('Expected the three recorded canonical design-validation scenes')
    for episode in episodes:
        for row in episode:
            if row.get('information', {}).get('validation_scene_ids') != scene_ids:
                raise ValueError('Ledger scene panel differs from the supplied design-validation panel')
    bundle = paths['bundle']
    receipt = json.loads((bundle / 'checkpoint.json').read_text())
    if ((bundle / 'INCOMPLETE').exists() or receipt.get('timesteps') != BOUNDARY
            or set(receipt.get('sha256', {})) != {'policy.zip', 'training.pt'}):
        raise ValueError('Require a completed paired checkpoint at timestep 3852')
    for name, expected in receipt['sha256'].items():
        if digest(bundle / name) != expected:
            raise ValueError('Paired checkpoint checksum mismatch: ' + name)
    input_hashes = {key: digest(paths[name]) for key, name in {
        'panels': 'panels', 'canonical_annotations': 'canonical',
        'perception_checkpoint': 'stage2', 'policy_initializer': 'stage1'}.items()}
    provenance = receipt['provenance']
    if provenance.get('inputs') != input_hashes or provenance.get('profile') != profile:
        raise ValueError('Paired checkpoint provenance differs from supplied inputs/profile')
    if run_receipt.get('provenance') != provenance:
        raise ValueError('Selected episode segment and paired checkpoint provenance differ')
    settings['_local_paths'] = paths
    provider = make_provider(root, settings, panels, _OfflineOwner())
    try:
        if provider.provenance != provenance.get('provider'):
            raise ValueError('Relocated provider content differs from checkpoint provenance')
        provider_provenance = deepcopy(provider.provenance)
    finally:
        provider.close()
    artifacts = {name: digest(path) for name, path in required.items()}
    canonical = json.loads(paths['canonical'].read_text())
    annotation_rig = np.asarray(canonical['annotation_rig'], dtype=np.float64)
    reusable = []
    for record in rigs['rigs']:
        # A retained six-view capture could support a subset only if every exact
        # requested mount exists. Never approximate a requested pose or FoV.
        if all(any(np.array_equal(mount, old) for old in annotation_rig) for mount in record['rig']):
            reusable.append(record['rig_id'])
    plan = dict(format_version=2, acquisition='simultaneous_two_view_with_first_view_subset', status='prepared', selection='first/lower-middle/last complete episodes',
        selected_episode_starts=[episode[0]['timestep'] for episode in episodes],
        threshold=.4, reward_weights=WEIGHTS, scene_ids=scene_ids, **rigs,
        input_sha256=artifacts, source_parity=source, provider_provenance=provider_provenance,
        diagnostic_script_sha256=digest(Path(__file__)),
        resolved_profile=profile, inspected_launch_overrides=profile_overrides,
        capture_inventory=dict(canonical_raw_records=len(canonical.get('raw_records', [])),
            canonical_camera_count=len(annotation_rig), requested_rigs_recoverable_by_exact_mount_subset=reusable,
            note='Ledger has no RGB arrays. Canonical evidence is reusable only for exact requested mounts; arbitrary view substitution is forbidden.'),
        source_attestation='candidate deployed source matches checked definitions; historical executed source not attested by a source hash in the run receipt',
        relocation={key: str(value) for key, value in paths.items()},
        interpretation='Frozen checkpoint counterfactual at common step3852; not contemporaneous PM at every recorded episode')
    plan['plan_sha256'] = json_hash(plan)
    return plan, settings, panels


def scene_panel_proof(cases):
    """Pin scenes and targets across episodes as well as within each rig pair.

    Camera RGB is deliberately omitted here: different episodes have different
    first cameras. The per-episode pair check below still requires exact RGB.
    """
    proof = []
    for case in cases:
        metadata = case['metadata']
        signature = metadata.get('scene_signature')
        if not isinstance(signature, str) or not signature:
            raise ValueError('Matched panel requires an actual-state scene signature')
        proof.append(dict(scene_id=metadata['scene_id'], signature=signature,
            partition=[metadata['map_fingerprint'], metadata['junction_id']],
            targets={key: hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
                     for key, value in case['targets'].items()}))
    return proof


def first_view_cases(cases):
    """Derive a one-view input from the same two-view capture, never re-render it.

    Copy RGB/K/E and targets so inference cannot mutate the other arm. Metadata
    describes the selected input view while retaining the physical capture rig.
    """
    selected = []
    for case in cases:
        if case['inputs']['image'].shape != (1, 2, 3, 224, 400):
            raise ValueError('Same-capture comparison requires exactly two views')
        result = deepcopy(case)
        for key in ('image', 'intrinsics', 'extrinsics'):
            result['inputs'][key] = case['inputs'][key][:, :1].copy()
        metadata = result['metadata']
        metadata['source_capture_rig'] = deepcopy(metadata['rig_configuration'])
        metadata['selected_capture_views'] = [0]
        for key in ('rgb_frame_ids', 'rig_configuration', 'signal_visibility',
                    'camera_world_poses_carla', 'camera_ego_poses_carla'):
            if key in metadata:
                if len(metadata[key]) != 2:
                    raise ValueError('Per-camera metadata length differs: ' + key)
                metadata[key] = metadata[key][:1]
        # Visibility is evaluated for the selected view, not the discarded one.
        metadata['signal_visible'] = metadata['signal_visibility'][0]['visible']
        if 'signal_any_in_fov' in metadata:
            metadata['signal_any_in_fov'] = metadata['signal_visibility'][0]['in_fov']
        selected.append(result)
    return selected


def assert_paired_cases(baseline, candidate):
    """Require identical camera0 RGB, calibration, targets and matched scene state."""
    if len(baseline) != len(candidate):
        raise ValueError('Paired panels have different lengths')
    checks = []
    for original, added in zip(baseline, candidate):
        a, b = original['metadata'], added['metadata']
        if (not a.get('scene_signature') or a.get('scene_id') != b.get('scene_id')
                or a['scene_signature'] != b.get('scene_signature')):
            raise ValueError('Paired scene identity or actual-state signature differs')
        for key in ('snapshot_frame', 'label_frame', 'signal_frame', 'calibration_frame', 'world_episode_id'):
            if a.get(key) is None or a[key] != b.get(key):
                raise ValueError('Paired capture frame/world differs: ' + key)
        for key in original['targets']:
            if not np.array_equal(original['targets'][key], added['targets'][key]):
                raise ValueError('Paired ground truth differs: ' + key)
        image_a, image_b = original['inputs']['image'][:, 0], added['inputs']['image'][:, 0]
        difference = np.abs(image_a.astype(np.float64) - image_b.astype(np.float64))
        checks.append(dict(scene_id=a['scene_id'], exact_rgb=bool(np.array_equal(image_a, image_b)),
            changed_values=int(np.count_nonzero(difference)), maximum_difference=float(difference.max())))
        if not checks[-1]['exact_rgb']:
            raise ValueError('First-view RGB mismatch: ' + json.dumps(checks[-1]))
        for key in ('intrinsics', 'extrinsics'):
            if not np.allclose(original['inputs'][key][:, 0], added['inputs'][key][:, 0], atol=1e-3,
                               rtol=1e-5 if key == 'intrinsics' else 0):
                raise ValueError('First-view calibration differs: ' + key)
    return checks


def save_cases(directory, cases, plan_hash):
    """Write synchronized data as numeric NPZ plus hashed JSON, without pickle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    records = []
    for index, case in enumerate(cases):
        name = 'case-%03d' % index
        arrays = {section + '__' + key: value for section in ('inputs', 'targets')
                  for key, value in case[section].items()}
        np.savez_compressed(directory / (name + '.npz'), **arrays)
        write_json(directory / (name + '.json'), case['metadata'])
        records.append(dict(npz=name + '.npz', metadata=name + '.json',
            npz_sha256=digest(directory / (name + '.npz')), metadata_sha256=digest(directory / (name + '.json'))))
    write_json(directory / 'manifest.json', dict(plan_sha256=plan_hash, cases=records))


def load_cases(directory, plan_hash):
    """Admit only a complete cache captured for exactly this diagnostic plan."""
    directory = Path(directory)
    receipt = json.loads((directory / 'manifest.json').read_text())
    if receipt.get('plan_sha256') != plan_hash or not receipt.get('cases'):
        raise ValueError('Capture cache belongs to a different or incomplete plan')
    cases = []
    for record in receipt['cases']:
        for field in ('npz', 'metadata'):
            path = directory / record[field]
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError('Capture cache path escapes its directory')
            if digest(path) != record[field + '_sha256']:
                raise ValueError('Capture cache checksum differs')
        case = dict(inputs={}, targets={}, metadata=json.loads((directory / record['metadata']).read_text()))
        with np.load(directory / record['npz'], allow_pickle=False) as arrays:
            for name in arrays.files:
                section, key = name.split('__', 1)
                case[section][key] = arrays[name].copy()
        cases.append(case)
    return cases


def load_models(paths):
    """Load both PM states on CPU; restore saved nonpersistent buffers as well."""
    import torch
    # Native CVT uses its historical package import path.
    sys.path.insert(0, str(REPO / 'av_rig_design/cross_view_transformers'))
    from av_rig_design.perception.cvt import load_multitask_from_stage2
    original = load_multitask_from_stage2(paths['stage2'], device='cpu', stage1_checkpoint_path=paths['stage1'])
    trained = deepcopy(original)
    payload = torch.load(paths['bundle'] / 'training.pt', map_location='cpu')
    receipt = json.loads((paths['bundle'] / 'checkpoint.json').read_text())
    if (payload.get('timesteps') != BOUNDARY or payload.get('provenance') != receipt['provenance']
            or payload.get('chunk_size') != receipt['chunk_size']):
        raise ValueError('Paired training payload boundary/provenance differs')
    saved = payload['perception']
    if saved.get('provenance') != receipt['provenance']:
        raise ValueError('Perception payload provenance differs')
    current = trained.state_dict()
    if set(saved['model']) != set(current):
        raise ValueError('Paired perception state keys differ')
    for key, target in current.items():
        value = saved['model'][key]
        if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
            raise ValueError('Invalid paired perception tensor: ' + key)
    trained.load_state_dict(saved['model'], strict=True)
    buffers = dict(trained.named_buffers())
    if set(buffers) != set(saved['buffers']):
        raise ValueError('Paired perception buffer keys differ')
    with torch.no_grad():
        for key, target in buffers.items():
            value = saved['buffers'][key]
            if value.shape != target.shape or value.dtype != target.dtype or not torch.isfinite(value).all():
                raise ValueError('Invalid paired perception buffer: ' + key)
            if key in saved['model'] and not torch.equal(value, saved['model'][key]):
                raise ValueError('Paired persistent buffer disagrees with its model tensor: ' + key)
            target.copy_(value)
    models = dict(original_stage2=original, step3852=trained)
    for model in models.values():
        model.eval()
        model.requires_grad_(False)
    return models


def summarize_rows(rows):
    """Compute each addition against its own same-capture, same-model baseline."""
    baselines = {(row['model'], row['pair_id']): row for row in rows if row['condition'] == 'baseline'}
    summary = []
    for row in rows:
        baseline = baselines[row['model'], row['pair_id']]
        for task in ('vehicle_iou', 'lane_iou', 'reward'):
            row['delta_' + task] = row[task] - baseline[task]
    for model, episode in sorted({(row['model'], row['episode_start']) for row in rows}):
        random = [row for row in rows if row['model'] == model and row['episode_start'] == episode
                  and row['condition'] == 'random']
        summary.append(dict(model=model, episode_start=episode, random_additions=len(random),
            increased_reward=sum(row['delta_reward'] > 0 for row in random),
            unchanged_reward=sum(row['delta_reward'] == 0 for row in random),
            decreased_reward=sum(row['delta_reward'] < 0 for row in random)))
    return summary


def run(args, plan, settings, panels):
    """Capture each addition once; score its first view and both views with frozen PMs."""
    import torch
    from av_rig_design.simulation.provider import ExclusiveCarlaOwner
    from av_rig_design.simulation.contracts import validate_capture_case
    from av_rig_design.evaluation.metrics import evaluate_cases
    from av_rig_design.camera_design.rewards import objective_reward
    from av_rig_design.perception.training import _state_hashes
    from av_rig_design.pipeline.experiment import _close_preserving_error
    torch.set_num_threads(2)
    models = load_models(settings['_local_paths'])
    fingerprints = {name: _state_hashes(model) for name, model in models.items()}
    if args.render:
        if args.host not in ('127.0.0.1', 'localhost') or not args.exclusive_server:
            raise ValueError('Rendering requires an explicitly exclusive local server')
        if args.port != 2070:
            raise ValueError('Use the reserved diagnostic port 2070, never active PPO/collection ports')
        from av_rig_design.simulation.labels import load_dataset_plan
        dataset_plan = load_dataset_plan(settings['_local_paths']['assets'] / 'generation_config.yaml')
        maps = {role: dataset_plan['splits'][split]['map_name']
                for role, split in (('train', 'train'), ('design_validation', 'val'))}
        owner = ExclusiveCarlaOwner(args.host, args.port, maps, owned=True)
    else:
        owner = _OfflineOwner()
    provider = make_provider(args.inputs, settings, panels, owner)
    rows, paired = [], []
    additions = [record for record in plan['rigs'] if record['condition'] != 'baseline']
    if not additions:
        raise ValueError('No available two-camera additions')
    panel_proof = None
    started = time.monotonic()
    try:
        for record in additions:
            if args.render:
                cases = provider.capture(record['rig'], 'design_validation')
                save_cases(args.output / 'captures' / record['rig_id'], cases, plan['plan_sha256'])
            else:
                cases = load_cases(args.captures / record['rig_id'], plan['plan_sha256'])
            if [case['metadata'].get('scene_id') for case in cases] != plan['scene_ids']:
                raise ValueError('Cached/rendered panel order differs')
            for case in cases:
                validate_capture_case(case, 'design_validation', provider.partitions, 'live', record['rig'],
                                      provider.canonical_contract)
            current_proof = scene_panel_proof(cases)
            if panel_proof is not None and current_proof != panel_proof:
                raise ValueError('Scene state or targets changed across the diagnostic panel')
            panel_proof = current_proof
            baseline = first_view_cases(cases)
            for case in baseline:
                validate_capture_case(case, 'design_validation', provider.partitions, 'live', record['rig'][:1],
                                      provider.canonical_contract)
            paired.append(dict(rig_id=record['rig_id'], checks=assert_paired_cases(baseline, cases)))
            # Each addition gets its own baseline from the same simulator frame.
            for name, model in models.items():
                for condition, inputs in (('baseline', baseline), (record['condition'], cases)):
                    metrics = evaluate_cases(model, inputs, threshold=.4)
                    if fingerprints[name] != _state_hashes(model):
                        raise RuntimeError('Frozen model parameters or buffers changed: ' + name)
                    rows.append(dict(model=name, episode_start=record['episode_start'],
                        pair_id=record['rig_id'],
                        rig_id=record['rig_id'] + ('-first-view' if condition == 'baseline' else ''),
                        condition=condition, vehicle_iou=metrics['scores']['vehicle'],
                        lane_iou=metrics['scores']['lane'], reward=objective_reward(metrics, 'joint', WEIGHTS),
                        metrics=metrics))
            print('%s: first-view baseline and addition scored by both frozen models (%d/%d pairs)' % (
                record['rig_id'], len(paired), len(additions)), flush=True)
    finally:
        _close_preserving_error(provider, sys.exc_info()[1])
    summary = summarize_rows(rows)
    write_json(args.output / 'results.json', dict(rows=rows, random_summary=summary,
        paired_checks=paired, frozen_model_hashes={name: json_hash(value) for name, value in fingerprints.items()},
        unavailable=plan['unavailable'], threshold=.4, reward_weights=WEIGHTS))
    fields = ['model', 'episode_start', 'pair_id', 'condition', 'rig_id', 'vehicle_iou', 'lane_iou', 'reward',
              'delta_vehicle_iou', 'delta_lane_iou', 'delta_reward']
    with (args.output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output / 'complete.json', dict(status='passed', captured_rigs=len(additions), scored_rigs=2*len(additions),
        model_count=len(models), elapsed_seconds=time.monotonic() - started, plan_sha256=plan['plan_sha256']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--stage1', type=Path, help='Override the retained Stage 1 donor location; hash must match')
    parser.add_argument('--stage2', type=Path, help='Override original Stage 2 location; hash must match')
    parser.add_argument('--prepare-only', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true')
    mode.add_argument('--captures', type=Path, help='Previously verified captures directory for this exact plan')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2070)
    parser.add_argument('--exclusive-server', action='store_true')
    args = parser.parse_args()
    if not args.prepare_only and not (args.render or args.captures):
        parser.error('Full scoring requires --captures or explicit --render; preparation uses --prepare-only')
    args.inputs = args.inputs.resolve()
    args.output = args.output.absolute()
    if args.output.is_relative_to(args.inputs) or args.output.is_symlink():
        parser.error('Output must be a fresh directory outside the immutable inputs')
    args.output.mkdir(parents=True, exist_ok=False)
    # CPU-only model scoring; rendering is separately owned by the caller's CARLA.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '2'
    try:
        # Publish a small inventory even if transfer has not supplied every input.
        paths = resolve_inputs(args.inputs, args.stage1, args.stage2)
        write_json(args.output / 'input-inventory.json', {
            name: dict(path=str(path), exists=path.exists(), kind='directory' if path.is_dir() else 'file')
            for name, path in paths.items()})
        plan, settings, panels = prepare_inputs(args.inputs, args.stage1, args.stage2)
        write_json(args.output / 'plan.json', plan)
        if args.prepare_only:
            print('Prepared %d same-capture pairs for episodes %s; no rendering or inference launched.' % (
                sum(record['condition'] != 'baseline' for record in plan['rigs']), plan['selected_episode_starts']))
            return
        run(args, plan, settings, panels)
    except Exception as error:
        write_json(args.output / 'failure.json', dict(status='blocked_or_failed', error=repr(error)))
        raise


if __name__ == '__main__':
    main()
