"""Frozen, held-fixed camera references and comparable development evaluation.

No optimizer is constructed here. Adaptation, when declared, must already have
been performed under a common training-only protocol outside this module.
"""

from copy import deepcopy
import hashlib
import json

import numpy as np

from av_rig_design.camera_design.space import camera_action_spec, validate_rig
from av_rig_design.camera_design.rewards import REWARD_OBJECTIVES, objective_reward
from av_rig_design.evaluation.metrics import evaluate_cases
from av_rig_design.perception.training import _state_hashes
from av_rig_design.simulation.contracts import (
    TARGETS, _array, _partition_key, annotation_contract_identity, validate_capture_case,
)


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(char in '0123456789abcdef' for char in value)


def reference_rigs(fixed_rig, random_count=3, seed=0, single_cam=False):
    """Sample every random rig once at the fixed rig's N; never rank or redraw by score."""
    fixed_rig = validate_rig(fixed_rig, single_cam)
    if type(random_count) is not int or random_count < 1 or type(seed) is not int or seed < 0:
        raise ValueError('Declare a positive number of random references and a nonnegative integer seed')
    ranges, fixed = camera_action_spec(single_cam)
    bounds = np.asarray(ranges[1:])
    rng = np.random.default_rng(seed)
    sampling = dict(distribution='independent uniform native dimensions, conditioned on fixed camera count',
                    seed=seed, camera_count=len(fixed_rig), single_cam=single_cam, bounds=bounds.tolist())
    records = [dict(rig_id='fixed', condition='fixed', rig=fixed_rig, sampling=None)]
    for index in range(random_count):
        sampled = rng.uniform(bounds[:, 0], bounds[:, 1], size=(len(fixed_rig), len(bounds)))
        if single_cam:
            sampled = np.array([[fixed['x'], fixed['y'], row[0], row[1], fixed['yaw'], row[2]] for row in sampled])
        records.append(dict(rig_id=f'random-{index:03d}', condition='random',
                            rig=validate_rig(sampled, single_cam), sampling=deepcopy(sampling)))
    return records


def _regime(value):
    value = deepcopy(value or dict(kind='frozen'))
    if value.get('kind') == 'frozen':
        return dict(kind='frozen')
    if (value.get('kind') != 'equal_adaptation' or value.get('training_split') != 'train'
            or not _sha(value.get('common_initializer_sha256'))
            or type(value.get('optimizer_updates')) is not int or value['optimizer_updates'] < 1
            or value.get('loss_coefficients') != dict(vehicle=1., signal=1., lane=1.)
            or not isinstance(value.get('training_protocol'), str) or not value['training_protocol']):
        raise ValueError('Equal adaptation needs an explicit common training-only protocol and equal update budget')
    value['verification'] = 'declaration_only; checkpoint/training evidence must be reviewed separately'
    return value


def evaluate_rigs(perception, provider, rig_records, checkpoint_provenance, *, allow_replay=False,
                  threshold=.4, pm_regime=None, objective_label=None):
    """Score every rig on the same ordered design-validation panel with a frozen PM."""
    if not _sha(checkpoint_provenance.get('sha256')):
        raise ValueError('Record a checkpoint SHA-256; its file identity is caller-declared')
    if provider.kind not in ('live', 'replay') or provider.kind == 'replay' and not allow_replay:
        raise ValueError('Reference evaluation needs a live provider; replay must be explicitly diagnostic')
    if objective_label is not None and objective_label not in REWARD_OBJECTIVES:
        raise ValueError('Unknown camera reward objective label')
    if not rig_records or len({row['rig_id'] for row in rig_records}) != len(rig_records):
        raise ValueError('Require nonempty, uniquely named recorded rigs')
    regime = _regime(pm_regime)
    if regime['kind'] == 'equal_adaptation' and len(rig_records) != 1:
        raise ValueError('Evaluate one separately adapted model/rig per report')
    canonical_contract = deepcopy(getattr(provider, 'canonical_contract', None))
    annotation_identity = annotation_contract_identity(canonical_contract)
    before = _state_hashes(perception)
    architecture = _hash(dict(
        tensors=[(name, list(value.shape), str(value.dtype)) for name, value in
                 list(perception.named_parameters())+list(perception.named_buffers())],
        modules=[(name, type(module).__module__+'.'+type(module).__qualname__)
                 for name, module in perception.named_modules()]))
    rows, panel = [], None
    for record in rig_records:
        rig = validate_rig(record['rig'], getattr(provider, 'single_cam', False))
        cases = provider.capture(deepcopy(rig), 'design_validation')
        if not isinstance(cases, (list, tuple)) or not cases:
            raise ValueError('Evaluation needs a nonempty design-validation panel')
        proof, frames = [], []
        for case in cases:
            identity = validate_capture_case(case, 'design_validation', provider.partitions, provider.kind, rig,
                                             canonical_contract)
            actual = np.asarray(case['metadata']['rig_configuration'])
            if actual.shape != np.asarray(rig).shape or not np.allclose(actual, rig, atol=1e-5, rtol=0):
                raise ValueError('A held-fixed reference cannot substitute another recorded rig')
            metadata = case['metadata']
            signature = metadata.get('scene_signature')
            if provider.kind == 'live' and (not isinstance(signature, str) or not signature):
                raise ValueError('Live evaluation needs matched actual scene state signatures')
            proof.append(dict(identity=identity, partition=_partition_key(metadata), signature=signature,
                annotation_contract=annotation_identity, lane_annotation=deepcopy(metadata.get('lane_annotation')),
                targets={key: hashlib.sha256(_array(case['targets'][key]).tobytes()).hexdigest() for key in TARGETS}))
            frames.append(dict(scene_id=identity, frame=int(metadata['snapshot_frame']),
                world_episode_id=metadata.get('world_episode_id'), label_frame=int(metadata['label_frame']),
                signal_frame=int(metadata['signal_frame']), lane_source_frame=metadata.get('lane_source_frame'),
                ego_world_pose_carla=deepcopy(metadata.get('ego_world_pose_carla')),
                lane_annotation=deepcopy(metadata.get('lane_annotation'))))
            if annotation_identity['target_protocol'] == 'canonical_static_lane_v1':
                frames[-1].update(fresh_lane_teacher=deepcopy(metadata.get('fresh_lane_teacher')),
                                  lane_validity_semantics=metadata.get('lane_validity_semantics'))
        if len({item['identity'] for item in proof}) != len(proof) or panel is not None and panel != proof:
            raise ValueError('References must use the identical ordered scenes and camera-independent targets')
        panel = proof
        metrics = evaluate_cases(perception, cases, threshold)
        if before != _state_hashes(perception):
            raise RuntimeError('Reference scoring changed PM parameters or buffers')
        rewards = {}
        for objective in REWARD_OBJECTIVES:
            try:
                rewards[objective] = objective_reward(metrics, objective, dict(vehicle=1/3, signal=1/3, lane=1/3))
            except ValueError:
                rewards[objective] = None
        rows.append(dict(record, rig=rig, camera_count=len(rig), frames=frames, metrics=metrics,
                         objective_label=objective_label,
                         diagnostic_rewards=rewards))
    return dict(format_version=1, split='design_validation', provider_kind=provider.kind,
        provider_provenance=deepcopy(provider.provenance), checkpoint=deepcopy(checkpoint_provenance),
        checkpoint_verification='file hash declared; actual model parameters and all buffers fingerprinted',
        model_state_sha256=_hash(before), pm_regime=regime, objective_label=objective_label,
        architecture_sha256=architecture, diagnostic_reward_weights=dict(vehicle=1/3, signal=1/3, lane=1/3),
        **annotation_identity,
        panel_sha256=_hash(panel), threshold=threshold, frozen_state_verified=True, rows=rows,
        signal_observation_definition='correct and verified head-visible / all eligible; not guaranteed legibility')


def compare_evaluations(reports):
    """Reject confounded comparisons and summarize all random rigs, without selection."""
    if not reports:
        raise ValueError('At least one evaluation report is required')
    first = reports[0]
    counts = {row['camera_count'] for report in reports for row in report['rows']}
    if len(counts) != 1:
        raise ValueError('Controlled comparisons require equal actual camera counts')
    for report in reports:
        for key in ('split', 'provider_kind', 'provider_provenance', 'panel_sha256', 'threshold',
                    'architecture_sha256', 'diagnostic_reward_weights', 'pm_regime',
                    'target_protocol', 'canonical_manifest_sha256'):
            if report[key] != first[key]:
                raise ValueError('Evaluation protocol differs: '+key)
        if not report['frozen_state_verified'] or report['split'] != 'design_validation':
            raise ValueError('Development comparisons require frozen design-validation evaluation')
        if first['pm_regime']['kind'] == 'frozen' and (
                report['model_state_sha256'] != first['model_state_sha256'] or report['checkpoint'] != first['checkpoint']):
            raise ValueError('Frozen comparisons require the same checkpoint and actual PM state')
    # A common reference may appear under several reward objectives. Keep those
    # objective conditions separate instead of counting their reused rigs again.
    rows, grouped, seen = [], {}, set()
    for report in reports:
        objective = report.get('objective_label')
        if objective is not None and objective not in REWARD_OBJECTIVES:
            raise ValueError('Unknown camera reward objective label')
        group = 'unlabelled' if objective is None else objective
        grouped.setdefault(group, [])
        for row in report['rows']:
            if 'objective_label' in row and row['objective_label'] != objective:
                raise ValueError('Evaluation row and report objective labels disagree')
            identity = objective, row['rig_id']
            if identity in seen:
                raise ValueError('Duplicate rig identity within one objective comparison')
            seen.add(identity)
            copied = dict(deepcopy(row), objective_label=objective)
            rows.append(copied)
            if copied['condition'] == 'random':
                grouped[group].append(copied)
    summaries = {}
    for group, random_rows in grouped.items():
        summaries[group] = {}
        for task in ('vehicle', 'lane', 'signal'):
            values = [row['metrics']['scores'][task] for row in random_rows]
            summaries[group][task] = (dict(mean=float(np.mean(values)), minimum=min(values), maximum=max(values), rigs=len(values))
                if values and all(value is not None for value in values) else None)
    unique_random = {_hash(row['rig']) for row in rows if row['condition'] == 'random'}
    return dict(comparable=True, camera_count=counts.pop(), rows=rows,
                random_distribution=next(iter(summaries.values())) if len(summaries) == 1 else None,
                random_distributions_by_objective=summaries,
                unique_random_rig_configurations=len(unique_random),
                interpretation='All declared random rigs retained; no best-rig selection or fitting performed',
                reference_reuse='Repeated references across objectives are separate conditions, not independent new random rigs',
                adaptation_verification=first['pm_regime'].get('verification', 'not applicable; frozen PM'))
