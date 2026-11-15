"""Shared three-task camera environment with an explicit capture-provider boundary.

Providers own scene rendering and return separate training and design-validation
panels. Saved replay is allowed only as an explicitly labelled integration check;
it cannot establish that PPO actions render a different physical camera rig.
"""

from copy import deepcopy
import hashlib
from numbers import Integral

import gym
from gym import spaces
from gym.utils import seeding
import numpy as np
import torch


TASKS = ('vehicle', 'signal', 'lane')
INPUTS = ('image', 'intrinsics', 'extrinsics')
TARGETS = ('vehicle_bev', 'lane_bev', 'lane_valid', 'signal_state', 'signal_eligible')


def camera_action_spec(single_cam=False):
    """Return native DISeR A/B ranges; metres and degrees, with fixed zero roll."""
    if single_cam:
        return ([[0., 1.], [1.49491291905 - .5, 1.49491291905 + .5],
                 [-20., 20.], [50., 120.]],
                dict(x=1.72200568478, y=-.00475453292289, yaw=0.))
    return ([[0., 1.], [-2.090605, 2.090605], [-.997059, .997059],
             [2 * .692648, 2 * .692648 + .5], [-20., 20.], [-180., 180.], [50., 120.]], {})


def validate_rig(rig, single_cam=False):
    """Validate native bounds for capture and evaluation without clipping a mount."""
    value = np.asarray(rig, dtype=np.float64)
    if value.ndim != 2 or value.shape[1:] != (6,) or not 1 <= len(value) <= 6 or not np.isfinite(value).all():
        raise ValueError('A rig must contain one to six finite x/y/z/pitch/yaw/FoV mounts')
    ranges, fixed = camera_action_spec(single_cam)
    active = value[:, [2, 3, 5]] if single_cam else value
    if single_cam and (len(value) != 1 or not np.allclose(value[:, [0, 1, 4]],
            [[fixed[key] for key in ('x', 'y', 'yaw')]], atol=1e-8, rtol=0)):
        raise ValueError('Native A fixes one camera at its original x/y/yaw')
    bounds = np.asarray(ranges[1:])
    if np.any(active < bounds[:, 0]) or np.any(active > bounds[:, 1]):
        raise ValueError('Rig exceeds the original native camera bounds')
    return value.tolist()


def _array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _partition_key(metadata):
    fingerprint, junction = metadata.get('map_fingerprint'), metadata.get('junction_id')
    if (not isinstance(fingerprint, str) or not fingerprint
            or not isinstance(junction, Integral) or isinstance(junction, bool)):
        raise ValueError('Capture needs a map fingerprint and integer junction identity')
    return fingerprint, int(junction)


def rig_calibration(rig):
    """Derive zero-roll CARLA mounts' K and optical-from-right-handed-ego E."""
    optical = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                        [1., 0., 0., 0.], [0., 0., 0., 1.]])
    handedness = np.diag([1., -1., 1., 1.])
    intrinsics, extrinsics = [], []
    for x, y, z, pitch, yaw, fov in rig:
        if not 0 < fov < 180:
            raise ValueError('Camera FoV must be inside (0,180) degrees')
        pitch, yaw = np.radians([pitch, yaw])
        cp, sp, cy, sy = np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        mount = np.array([[cp*cy, -sy, -sp*cy, x], [cp*sy, cy, -sp*sy, y],
                          [sp, 0., cp, z], [0., 0., 0., 1.]])
        focal = 400. / (2. * np.tan(np.radians(fov) / 2.))
        intrinsics.append([[focal, 0., 200.], [0., focal, 112.], [0., 0., 1.]])
        extrinsics.append(optical @ np.linalg.inv(mount) @ handedness)
    return np.asarray(intrinsics, dtype=np.float32)[None], np.asarray(extrinsics, dtype=np.float32)[None]


def _visibility_group(metadata, count, eligible):
    """Visibility is a diagnostic subgroup, never a signal eligibility filter."""
    views = metadata.get('signal_visibility')
    if not isinstance(views, (tuple, list)) or len(views) != count:
        raise ValueError('Signal visibility must describe every actual camera')
    for view in views:
        if not isinstance(view, dict):
            raise ValueError('Signal visibility records must be dictionaries')
        for field in ('visible', 'in_fov'):
            if view.get(field) is not None and not isinstance(view[field], bool):
                raise ValueError('Signal visibility must preserve true/false/unknown values')
        for field in ('visibility_valid', 'projection_valid', 'occlusion_checked'):
            if not isinstance(view.get(field), bool):
                raise ValueError('Signal visibility validity flags must be boolean')
        if (view['visibility_valid'] != (view.get('visible') is not None)
                or view.get('in_fov') is None and view['projection_valid']
                or view.get('in_fov') is not None and not view['projection_valid']
                or view.get('visible') is True and not (eligible and view['in_fov'] is True and view['occlusion_checked'])
                or view.get('visible') is False and not (eligible and view['projection_valid']
                     and (view['in_fov'] is False or view['occlusion_checked']))):
            raise ValueError('Signal visibility and its evidence disagree')
    values = [view.get('visible') for view in views]
    aggregate = True if any(value is True for value in values) else False if all(value is False for value in values) else None
    if 'signal_visible' not in metadata or metadata['signal_visible'] is not aggregate:
        raise ValueError('Rig visibility contradicts its per-view evidence')
    return 'visible' if aggregate is True else 'invisible' if aggregate is False else 'unknown'


def _tensor_case(case, device):
    return ({key: torch.as_tensor(_array(case['inputs'][key]), device=device)
             for key in INPUTS},
            {key: torch.as_tensor(_array(case['targets'][key]), device=device)
             for key in TARGETS})


def annotation_contract_identity(canonical_contract):
    """Identify an externally verified annotation contract; never verify a flag in metadata."""
    if canonical_contract is None:
        return dict(target_protocol='fresh_same_frame_v1', canonical_manifest_sha256=None)
    if (not isinstance(canonical_contract, dict)
            or canonical_contract.get('protocol') != 'canonical_static_lane_v1'
            or not isinstance(canonical_contract.get('entries'), dict)):
        raise ValueError('Invalid expected canonical annotation contract')
    digest = canonical_contract.get('manifest_sha256')
    if (not isinstance(digest, str) or len(digest) != 64
            or any(char not in '0123456789abcdef' for char in digest)):
        raise ValueError('Canonical annotation contract requires its verified manifest SHA-256')
    return dict(target_protocol='canonical_static_lane_v1', canonical_manifest_sha256=digest)


def _validate_lane_annotation(metadata, targets, role, canonical_contract):
    """Bind static lane targets to pinned source evidence, separate from the current frame."""
    identity = annotation_contract_identity(canonical_contract)
    protocol = metadata.get('target_protocol', 'fresh_same_frame_v1')
    if protocol != identity['target_protocol']:
        raise ValueError('Capture target protocol differs from the expected annotation contract')
    if canonical_contract is None:
        if metadata.get('lane_annotation') is not None:
            raise ValueError('Fresh targets cannot claim a canonical lane annotation')
        return
    annotation = metadata.get('lane_annotation')
    fields = {'contract_sha256', 'key', 'source_frame', 'source_world_episode_id',
              'ego_pose_carla', 'annotation_id'}
    layout = metadata.get('layout_id')
    if not isinstance(layout, str) or not layout or not isinstance(annotation, dict) or set(annotation) != fields:
        raise ValueError('Canonical lane targets require explicit source annotation lineage')
    key = role + ':' + layout
    entry = canonical_contract['entries'].get(key)
    if (annotation['contract_sha256'] != identity['canonical_manifest_sha256'] or annotation['key'] != key
            or not isinstance(entry, dict) or entry.get('role') != role
            or entry.get('partition') != list(_partition_key(metadata))):
        raise ValueError('Canonical annotation asset, layout or partition differs')
    source_frame = entry.get('source_frame')
    source_world = entry.get('source_world_episode_id')
    if (not isinstance(source_frame, Integral) or isinstance(source_frame, bool) or source_frame < 0
            or not isinstance(source_world, (str, Integral)) or isinstance(source_world, bool)
            or isinstance(source_world, str) and not source_world
            or not isinstance(entry.get('annotation_id'), str) or not entry['annotation_id']
            or not isinstance(entry.get('geometry'), dict)
            or annotation['source_frame'] != source_frame
            or annotation['source_world_episode_id'] != source_world
            or annotation['annotation_id'] != entry['annotation_id']
            or metadata.get('lane_source_frame') != source_frame):
        raise ValueError('Canonical annotation source world/frame/identity differs')
    # Frame numbers from different world episodes have no temporal ordering.
    # The verified asset loader/provider establishes preparation before candidate actions.
    expected_pose = np.asarray(entry.get('ego_pose_carla'), dtype=np.float64)
    for value in (annotation['ego_pose_carla'], metadata.get('ego_world_pose_carla')):
        pose = np.asarray(value, dtype=np.float64)
        if (expected_pose.shape != (4, 4) or pose.shape != (4, 4)
                or not np.isfinite(expected_pose).all() or not np.isfinite(pose).all()
                or not np.allclose(pose, expected_pose, atol=2e-4, rtol=0)):
            raise ValueError('Canonical annotation and current ego poses differ')
    hashes = entry.get('target_sha256')
    if not isinstance(hashes, dict) or set(hashes) != {'vehicle_bev', 'lane_bev', 'lane_valid'}:
        raise ValueError('Canonical annotation target hashes are incomplete')
    for name, dtype in (('vehicle_bev', np.float32), ('lane_bev', np.float32), ('lane_valid', bool)):
        value = np.ascontiguousarray(_array(targets[name]), dtype=dtype)
        if hashlib.sha256(value.tobytes()).hexdigest() != hashes[name]:
            raise ValueError('Canonical annotation target hash differs: ' + name)


def validate_capture_case(case, role, partitions, provider_kind, requested_rig, canonical_contract=None):
    """Check one RGB/target/provenance bundle without model or simulator mutation."""
    if role not in ('train', 'design_validation') or role not in partitions:
        raise ValueError('Only declared TRAIN/design-validation captures are admitted')
    if provider_kind not in ('live', 'replay'):
        raise ValueError('Declare a live or checksum-verified replay provider')
    if set(case) != {'inputs', 'targets', 'metadata'}:
        raise ValueError('Separate RGB/calibration, targets and metadata in each capture')
    inputs, targets, metadata = case['inputs'], case['targets'], case['metadata']
    if set(inputs) != set(INPUTS) or set(targets) != set(TARGETS):
        raise ValueError('Unexpected inference or target fields')
    image = _array(inputs['image'])
    count = image.shape[1] if image.ndim == 5 else 0
    if (not 1 <= count <= 6 or image.shape != (1, count, 3, 224, 400)
            or image.dtype != np.float32 or not np.isfinite(image).all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError('Expected one synchronized 1–6-camera RGB rig in [0,1]')
    for key, size in (('intrinsics', 3), ('extrinsics', 4)):
        matrices = _array(inputs[key])
        if (matrices.shape != (1, count, size, size) or matrices.dtype != np.float32
                or not np.isfinite(matrices).all() or np.any(np.abs(np.linalg.det(matrices)) < 1e-8)):
            raise ValueError('Invalid ordered camera ' + key)
    for key in ('vehicle_bev', 'lane_bev', 'lane_valid'):
        value = _array(targets[key])
        if value.shape != (1, 1, 200, 200) or not np.isin(value, [0, 1]).all():
            raise ValueError('Invalid shared-grid ' + key)
    if _array(targets['lane_valid']).dtype != bool:
        raise ValueError('Lane validity must be boolean')
    if np.any(_array(targets['lane_bev'])[~_array(targets['lane_valid'])]):
        raise ValueError('Unknown lane cells cannot contain positive labels')
    state, eligible = _array(targets['signal_state']), _array(targets['signal_eligible'])
    if (state.shape != (1,) or eligible.shape != (1,) or state.dtype != np.int64 or eligible.dtype != bool
            or not (int(state[0]) in (0, 1, 2) if eligible[0] else int(state[0]) == -1)):
        raise ValueError('Signal class/eligibility disagree')
    association_record = metadata.get('signal_association')
    if not isinstance(association_record, dict):
        raise ValueError('Capture needs its camera-independent governing-signal association')
    association = association_record.get('status')
    if (metadata.get('signal_presence_valid') is not True
            or bool(eligible[0]) and (association != 'unique' or metadata.get('signal_presence') is not True)
            or not bool(eligible[0]) and (association != 'absent' or metadata.get('signal_presence') is not False)):
        raise ValueError('Signal eligibility must distinguish unique governing lights from confirmed absence')
    split = metadata.get('split')
    if (split not in (('train',) if role == 'train' else ('val', 'design_validation'))
            or metadata.get('role', role) != role or _partition_key(metadata) not in partitions[role]):
        raise ValueError('Capture does not belong to the requested intersection partition')
    frame = metadata.get('snapshot_frame')
    frames = metadata.get('rgb_frame_ids')
    if (not isinstance(frame, Integral) or isinstance(frame, bool) or frame < 0
            or not isinstance(frames, (tuple, list)) or len(frames) != count
            or any(not isinstance(value, Integral) or isinstance(value, bool) or value != frame for value in frames)
            or metadata.get('label_frame') != frame or metadata.get('signal_frame') != frame):
        raise ValueError('Capture, calibration and labels must describe the same simulation frame')
    _validate_lane_annotation(metadata, targets, role, canonical_contract)
    if provider_kind == 'live' and ((canonical_contract is None and metadata.get('lane_source_frame') != frame)
            or metadata.get('calibration_frame') != frame
            or not isinstance(metadata.get('world_episode_id'), (str, Integral))
            or isinstance(metadata.get('world_episode_id'), bool)):
        raise ValueError('Live capture needs world identity and current lane/calibration lineage')
    rig = np.asarray(metadata.get('rig_configuration'), dtype=np.float64)
    if rig.shape != (count, 6) or not np.isfinite(rig).all():
        raise ValueError('Capture needs the actual ordered physical rig')
    expected_intrinsics, expected_extrinsics = rig_calibration(rig)
    if (not np.allclose(_array(inputs['intrinsics']), expected_intrinsics, atol=1e-3, rtol=1e-5)
            or not np.allclose(_array(inputs['extrinsics']), expected_extrinsics, atol=1e-3, rtol=0)):
        raise ValueError('Capture calibration disagrees with the declared ordered physical rig')
    if provider_kind == 'live' and (rig.shape != np.asarray(requested_rig).shape
            or not np.allclose(rig, requested_rig, atol=1e-5, rtol=0)):
        raise ValueError('Rendered rig differs from the requested action geometry')
    if provider_kind == 'replay' and metadata.get('sample_checksum_verified') is not True:
        raise ValueError('Saved replay requires checksum-verified admitted samples')
    _visibility_group(metadata, count, bool(eligible[0]))
    identity = metadata.get('scene_id', metadata.get('sample_id'))
    if not isinstance(identity, str) or not identity:
        raise ValueError('Capture requires a reproducible scene identity')
    return identity


def evaluate_cases(perception, cases, threshold=.4):
    """Pool camera-independent targets and counts over one fixed evaluation panel."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Evaluation threshold must be finite and inside [0,1]')
    device = next(perception.parameters()).device
    totals = {task: dict(tp=0, fp=0, fn=0, known_cells=0) for task in ('vehicle', 'lane')}
    groups = {name: dict(correct=0, eligible=0) for name in ('visible', 'invisible', 'unknown')}
    signal_correct = signal_eligible = absent_count = 0
    phase_counts = {phase: 0 for phase in ('red', 'yellow', 'green')}
    original_modes = {module: module.training for module in perception.modules()}
    perception.eval()
    # Predictions see RGB/K/E only. Scores use targets after inference completes.
    try:
        with torch.no_grad():
            for case in cases:
                inputs, targets = _tensor_case(case, device)
                predictions = perception(inputs)
                for task, key, truth_key in (('vehicle', 'bev', 'vehicle_bev'), ('lane', 'lane', 'lane_bev')):
                    logits, truth = predictions[key], targets[truth_key].bool()
                    if logits.shape != truth.shape or not torch.isfinite(logits).all():
                        raise ValueError('Invalid ' + task + ' prediction')
                    valid = targets['lane_valid'].bool() if task == 'lane' else torch.ones_like(truth)
                    predicted = logits.sigmoid() >= threshold
                    totals[task]['tp'] += int((predicted & truth & valid).sum())
                    totals[task]['fp'] += int((predicted & ~truth & valid).sum())
                    totals[task]['fn'] += int((~predicted & truth & valid).sum())
                    totals[task]['known_cells'] += int(valid.sum())
                logits = predictions['signal']
                if logits.shape != (1, 3) or not torch.isfinite(logits).all():
                    raise ValueError('Invalid signal prediction')
                eligible = bool(targets['signal_eligible'].item())
                correct = eligible and int(logits.argmax(1).item()) == int(targets['signal_state'].item())
                signal_eligible += int(eligible)
                signal_correct += int(correct)
                absent_count += int(not eligible)
                if eligible:
                    phase_counts[('red', 'yellow', 'green')[int(targets['signal_state'].item())]] += 1
                group = _visibility_group(case['metadata'], inputs['image'].shape[1], eligible)
                groups[group]['eligible'] += int(eligible)
                groups[group]['correct'] += int(correct)
    finally:
        for module, training in original_modes.items():
            module.training = training
    scores = {}
    for task, counts in totals.items():
        union = counts['tp'] + counts['fp'] + counts['fn']
        scores[task] = (counts['tp'] / union if union else 0.) if counts['known_cells'] else None
    scores['signal'] = signal_correct / signal_eligible if signal_eligible else None
    for counts in groups.values():
        counts['accuracy'] = counts['correct'] / counts['eligible'] if counts['eligible'] else None
    # Unknown visibility remains in the denominator. Bounds describe missing
    # head-surface evidence, not confidence intervals or bulb-state legibility.
    observed = groups['visible']['correct']
    observation = dict(correct_visible=observed, eligible=signal_eligible,
        success=observed/signal_eligible if signal_eligible else None,
        upper=(observed+groups['unknown']['correct'])/signal_eligible if signal_eligible else None,
        definition='correct and verified head-visible / all eligible governing signals')
    return dict(scores=scores, counts=dict(**totals, signal=dict(correct=signal_correct, eligible=signal_eligible)),
                signal_visibility=groups, signal_observation=observation,
                phase_counts=phase_counts, absent_count=absent_count, threshold=threshold)


def _require_reward_targets(cases, objective, weights):
    """Reject an undefined selected reward before forwarding or changing PM state."""
    required = {objective} if objective in ('vehicle', 'signal') else {task for task, weight in weights.items() if weight}
    if 'signal' in required and not any(bool(_array(case['targets']['signal_eligible']).item()) for case in cases):
        raise ValueError('Evaluation panel has no eligible signal targets')
    if 'lane' in required and not any(_array(case['targets']['lane_valid']).any() for case in cases):
        raise ValueError('Evaluation panel has no known lane targets')


def objective_reward(evaluation, objective, weights):
    """Select reward terms without changing the all-three-loss fitting protocol."""
    selected = {objective: 1.} if objective in ('vehicle', 'signal') else weights
    if objective not in ('vehicle', 'signal', 'joint'):
        raise ValueError('Objective must be vehicle, signal or joint')
    total = 0.
    for task, weight in selected.items():
        if weight:
            score = evaluation['scores'][task]
            if score is None:
                raise ValueError('Evaluation panel has no eligible/known ' + task + ' targets')
            total += weight * score
    return float(total)


class MultiTaskCameraEnv(gym.Env):
    """Fit only TRAIN, score only design-validation, and preserve native A/B actions.

    A provider exposes ``kind``, ``provenance``, ``partitions``, ``capture(rig,
    role)``, ``state_dict()`` and ``load_state_dict(state)``. Each capture returns
    cases with separate ``inputs``, ``targets`` and ``metadata``. Live panels must
    preserve scene identities, scene signatures and targets across candidate rigs.
    """

    def __init__(self, perception, optimizer, scheduler, provider, objective='vehicle',
                 reward_weights=None, episode_len=6, single_cam=False,
                 updates_per_case=1, cam_threshold=.5, allow_replay=False):
        super().__init__()
        # Reject an absent or misleading rendering boundary before any model update.
        if provider is None or getattr(provider, 'kind', None) not in ('live', 'replay'):
            raise ValueError('An explicit live or replay capture provider is required')
        if provider.kind == 'replay' and not allow_replay:
            raise ValueError('Saved replay requires explicit integration-check authorization')
        for method in ('capture', 'state_dict', 'load_state_dict'):
            if not callable(getattr(provider, method, None)):
                raise ValueError('Provider lacks ' + method)
        if provider.kind == 'live' and not callable(getattr(provider, 'close', None)):
            raise ValueError('Live providers must clean up their owned simulator resources')
        if not isinstance(provider.provenance, dict) or not provider.provenance:
            raise ValueError('Capture provider needs explicit provenance')
        partitions = provider.partitions
        if set(partitions) != {'train', 'design_validation', 'test'}:
            raise ValueError('Declare training, design-validation and reserved test partitions')
        self.partitions = {key: {tuple(value) for value in values} for key, values in partitions.items()}
        if (not self.partitions['train'] or not self.partitions['design_validation']
                or any(self.partitions[a] & self.partitions[b]
                       for a, b in (('train', 'design_validation'), ('train', 'test'), ('design_validation', 'test')))):
            raise ValueError('Intersection partitions must be disjoint and usable')
        if objective not in ('vehicle', 'signal', 'joint'):
            raise ValueError('Objective must be vehicle, signal or joint')
        self.reward_weights = dict(reward_weights or dict(vehicle=1/3, signal=1/3, lane=1/3))
        if (set(self.reward_weights) != set(TASKS)
                or not all(np.isfinite(value) and value >= 0 for value in self.reward_weights.values())
                or sum(self.reward_weights.values()) <= 0):
            raise ValueError('Declare finite, nonnegative reward weights for all three tasks')
        if (not isinstance(episode_len, int) or isinstance(episode_len, bool) or episode_len < 1
                or not isinstance(updates_per_case, int) or isinstance(updates_per_case, bool) or updates_per_case < 1
                or not 0 <= cam_threshold <= 1):
            raise ValueError('Invalid episode length or PM update protocol')
        self.perception, self.optimizer, self.scheduler, self.provider = perception, optimizer, scheduler, provider
        self.objective, self.episode_len, self.single_cam = objective, episode_len, bool(single_cam)
        self.updates_per_case, self.cam_threshold = updates_per_case, cam_threshold
        self.ranges, self.fixed = camera_action_spec(self.single_cam)
        self.action_space = spaces.Box(-1., 1., shape=(len(self.ranges),), dtype=np.float32)
        self.observation_space = spaces.Dict(dict(
            image=spaces.Box(0., 1., shape=(1, 6, 3, 224, 400), dtype=np.float32),
            intrinsics=spaces.Box(-np.inf, np.inf, shape=(1, 6, 3, 3), dtype=np.float32),
            extrinsics=spaces.Box(-np.inf, np.inf, shape=(1, 6, 4, 4), dtype=np.float32),
            cameras=spaces.Box(0, 6, shape=(1,), dtype=np.uint8)))
        self.seed(0)
        self.perception.eval()
        self.optimizer_steps = 0
        self._panel_sizes, self._panel_proofs = {}, {}
        self.cameras, self.steps, self._done, self._closed, self._failed = [], 0, False, False, False
        # Process-local revisions detect transitions outside a completed PPO chunk.
        # They are not simulator state and are deliberately absent from old snapshots.
        self._transition_revision = 0
        self._last_observation = self._observation()

    def seed(self, seed=None):
        self.np_random, actual_seed = seeding.np_random(seed)
        self.action_space.seed(actual_seed)
        self.observation_space.seed(actual_seed + 1)
        return [actual_seed]

    def _configuration(self):
        configuration = dict(objective=self.objective, reward_weights=self.reward_weights,
                    episode_len=self.episode_len, single_cam=self.single_cam,
                    updates_per_case=self.updates_per_case, cam_threshold=self.cam_threshold,
                    provider_kind=self.provider.kind, provider_provenance=deepcopy(self.provider.provenance),
                    partitions={key: sorted(values) for key, values in self.partitions.items()},
                    timing='design_validation_before_training', loss_coefficients=dict.fromkeys(TASKS, 1.))
        # Preserve the legacy fresh checkpoint contract byte-for-byte in structure.
        contract = getattr(self.provider, 'canonical_contract', None)
        if contract is not None:
            configuration['annotation_contract'] = annotation_contract_identity(contract)
        return configuration

    def _observation(self, case=None):
        observation = dict(image=np.zeros((1, 6, 3, 224, 400), dtype=np.float32),
                           intrinsics=np.tile(np.eye(3, dtype=np.float32), (1, 6, 1, 1)),
                           extrinsics=np.tile(np.eye(4, dtype=np.float32), (1, 6, 1, 1)),
                           cameras=np.array([0], dtype=np.uint8))
        if case is not None:
            count = _array(case['inputs']['image']).shape[1]
            for key in INPUTS:
                observation[key][:, :count] = _array(case['inputs'][key])
            observation['cameras'][0] = count
        return observation

    def reset(self):
        if self._closed or self._failed:
            raise RuntimeError('Environment is closed or failed; construct a fresh target')
        self.cameras, self.steps, self._done = [], 0, False
        self._last_observation = self._observation()
        self._transition_revision += 1
        return deepcopy(self._last_observation)

    def _apply_action(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (len(self.ranges),) or not np.isfinite(action).all() or np.any(np.abs(action) > 1):
            raise ValueError('Camera action must be finite and inside native normalized bounds')
        low, high = np.asarray(self.ranges).T
        physical = low + (action + 1.) * (high - low) / 2.
        if physical[0] > self.cam_threshold:
            if self.single_cam:
                self.cameras = [[self.fixed['x'], self.fixed['y'], physical[1],
                                 physical[2], self.fixed['yaw'], physical[3]]]
            elif len(self.cameras) < 6:
                self.cameras.append(physical[1:].tolist())
            else:
                raise ValueError('Native multi-camera capacity is six')

    def _validate_case(self, case, role):
        identity = validate_capture_case(case, role, self.partitions, self.provider.kind, self.cameras,
                                         getattr(self.provider, 'canonical_contract', None))
        metadata, targets = case['metadata'], case['targets']
        # A live candidate must keep scene state and evaluation truth fixed across rigs.
        if self.provider.kind == 'live':
            signature = metadata.get('scene_signature')
            if not isinstance(signature, str) or not signature:
                raise ValueError('Live matched scenes require a state signature')
            target_hashes = tuple(hashlib.sha256(_array(targets[key]).tobytes()).hexdigest() for key in TARGETS)
            key = role, _partition_key(metadata), identity
            proof = signature, target_hashes
            if key in self._panel_proofs and self._panel_proofs[key] != proof:
                raise ValueError('Live scene state or camera-independent targets changed across rigs')
            self._panel_proofs[key] = proof
        return identity

    def _capture(self, role):
        cases = self.provider.capture(deepcopy(self.cameras), role)
        if not isinstance(cases, (tuple, list)) or not cases:
            raise ValueError('Provider must return a nonempty matched ' + role + ' panel')
        identities = [self._validate_case(case, role) for case in cases]
        if len(set(identities)) != len(identities):
            raise ValueError('A capture panel must not duplicate scene identities')
        if role in self._panel_sizes and self._panel_sizes[role] != len(cases):
            raise ValueError('Capture panel size cannot change the declared PM/evaluation budget')
        self._panel_sizes[role] = len(cases)
        if self.provider.kind == 'live':
            key = role, 'panel_identities'
            if key in self._panel_proofs and self._panel_proofs[key] != identities:
                raise ValueError('Live candidate rigs must use the same ordered scene panel')
            self._panel_proofs[key] = identities
        return cases

    def step(self, action):
        # Failed capture/update can leave partial state; terminate rather than retry blindly.
        if self._failed:
            raise RuntimeError('A failed environment must be reconstructed from a valid checkpoint')
        try:
            transition = self._step(action)
            self._transition_revision += 1
            return transition
        except BaseException:
            self._failed = True
            try:
                self.close()
            except BaseException as cleanup_error:
                self.last_cleanup_error = repr(cleanup_error)
            raise

    def _step(self, action):
        if self._closed or self._done:
            raise RuntimeError('Reset an open environment before taking another episode step')
        self._apply_action(action)
        info = dict(objective=self.objective, integration_only=self.provider.kind == 'replay',
                    action_dependent_capture=self.provider.kind == 'live',
                    requested_rig=deepcopy(self.cameras), optimizer_steps_before=self.optimizer_steps)
        reward = 0.
        if self.cameras:
            # Score before any fit, then train only the separately admitted TRAIN panel.
            validation = self._capture('design_validation')
            training = self._capture('train')
            _require_reward_targets(validation, self.objective, self.reward_weights)
            planned_updates = len(training) * self.updates_per_case
            if (self.scheduler is not None and hasattr(self.scheduler, 'total_steps')
                    and self.scheduler.last_epoch + planned_updates > self.scheduler.total_steps):
                raise ValueError('PM panel would exceed the declared scheduler horizon')
            evaluation = evaluate_cases(self.perception, validation)
            reward = objective_reward(evaluation, self.objective, self.reward_weights)
            from multitask_perception import supervised_update
            reports = []
            for case in training:
                inputs, targets = _tensor_case(case, next(self.perception.parameters()).device)
                for _ in range(self.updates_per_case):
                    reports.append(supervised_update(self.perception, inputs, targets, self.optimizer, self.scheduler))
                    self.optimizer_steps += 1
            info.update(evaluation=evaluation, training=reports,
                        training_scene_ids=[case['metadata'].get('scene_id', case['metadata'].get('sample_id')) for case in training],
                        validation_scene_ids=[case['metadata'].get('scene_id', case['metadata'].get('sample_id')) for case in validation],
                        recorded_rigs=[deepcopy(case['metadata']['rig_configuration']) for case in validation])
            self._last_observation = self._observation(validation[0])
        else:
            self._last_observation = self._observation()
            info.update(empty_rig=True, training=[], evaluation=None)
        self.steps += 1
        self._done = self.steps >= self.episode_len
        info.update(optimizer_steps_after=self.optimizer_steps, physical_camera_count=len(self.cameras))
        return deepcopy(self._last_observation), reward, self._done, info

    def state_dict(self):
        """Snapshot between completed steps; the runner owns full PPO/RNG boundaries."""
        if self._failed or self._closed:
            raise RuntimeError('Cannot checkpoint a failed or closed capture environment')
        return deepcopy(dict(format_version=1, configuration=self._configuration(),
                             cameras=self.cameras, steps=self.steps, done=self._done,
                             optimizer_steps=self.optimizer_steps, panel_sizes=self._panel_sizes,
                             panel_proofs=self._panel_proofs, observation=self._last_observation,
                             provider=self.provider.state_dict(),
                             random_states=dict(environment=self._random_state(self.np_random),
                                                action=self._random_state(self.action_space.np_random),
                                                observation=self._space_random_state(self.observation_space))))

    @staticmethod
    def _random_state(generator):
        if hasattr(generator, 'bit_generator'):
            return dict(kind='generator', state=generator.bit_generator.state)
        return dict(kind='random_state', state=generator.get_state())

    @staticmethod
    def _restore_random_state(generator, saved):
        if saved['kind'] == 'generator' and hasattr(generator, 'bit_generator'):
            generator.bit_generator.state = deepcopy(saved['state'])
        elif saved['kind'] == 'random_state' and hasattr(generator, 'set_state'):
            generator.set_state(deepcopy(saved['state']))
        else:
            raise ValueError('Environment random-generator kind changed')

    @classmethod
    def _space_random_state(cls, space):
        state = dict(random=cls._random_state(space.np_random))
        if isinstance(space, spaces.Dict):
            state['children'] = {name: cls._space_random_state(child) for name, child in space.spaces.items()}
        return state

    @classmethod
    def _restore_space_random_state(cls, space, state):
        cls._restore_random_state(space.np_random, state['random'])
        if isinstance(space, spaces.Dict):
            if set(state.get('children', {})) != set(space.spaces):
                raise ValueError('Checkpoint observation-space children differ')
            for name, child in space.spaces.items():
                cls._restore_space_random_state(child, state['children'][name])

    def load_state_dict(self, state):
        if self._closed or self._failed:
            raise RuntimeError('Environment is closed or failed; construct a fresh target')
        if state.get('format_version') != 1 or state.get('configuration') != self._configuration():
            raise ValueError('Environment checkpoint protocol/provenance does not match')
        if (not isinstance(state.get('steps'), int) or isinstance(state['steps'], bool)
                or not 0 <= state['steps'] <= self.episode_len or not isinstance(state.get('done'), bool)
                or state['done'] != (state['steps'] >= self.episode_len)
                or not isinstance(state.get('optimizer_steps'), int) or isinstance(state['optimizer_steps'], bool)
                or state['optimizer_steps'] < 0):
            raise ValueError('Invalid checkpoint episode boundary')
        try:
            cameras = np.asarray(state.get('cameras'), dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError('Invalid checkpoint camera rig') from error
        if cameras.ndim not in (1, 2):
            raise ValueError('Invalid checkpoint camera rig')
        count = len(cameras)
        if (count > min(state['steps'], 1 if self.single_cam else 6) or count and
                (cameras.shape != (count, 6) or not np.isfinite(cameras).all())):
            raise ValueError('Invalid checkpoint camera rig')
        if count:
            if self.single_cam:
                bounded = cameras[:, [2, 3, 5]]
                bounds = np.asarray(self.ranges[1:])
                if not np.allclose(cameras[:, [0, 1, 4]], [[self.fixed[key] for key in ('x', 'y', 'yaw')]], atol=1e-8, rtol=0):
                    raise ValueError('Checkpoint changes fixed native A camera dimensions')
            else:
                bounded, bounds = cameras, np.asarray(self.ranges[1:])
            if np.any(bounded < bounds[:, 0]) or np.any(bounded > bounds[:, 1]):
                raise ValueError('Checkpoint camera rig exceeds native bounds')
        observation = state.get('observation')
        if (not isinstance(observation, dict) or not self.observation_space.contains(observation)
                or any(not np.isfinite(observation[key]).all() for key in INPUTS)):
            raise ValueError('Invalid checkpoint policy observation')
        if (self.provider.kind == 'live' and int(observation['cameras'][0]) != count
                or not isinstance(state.get('panel_sizes'), dict)
                or any(key not in ('train', 'design_validation') or not isinstance(value, int) or value < 1
                       for key, value in state['panel_sizes'].items())
                or not isinstance(state.get('panel_proofs'), dict)):
            raise ValueError('Invalid checkpoint capture-panel state')
        # Validate RNG state on disposable generators before mutating provider/env state.
        generators = (('environment', self.np_random), ('action', self.action_space.np_random))
        if set(state.get('random_states', {})) != {'environment', 'action', 'observation'}:
            raise ValueError('Incomplete checkpoint environment RNG state')
        for name, generator in generators:
            self._restore_random_state(deepcopy(generator), state['random_states'][name])
        self._restore_space_random_state(deepcopy(self.observation_space), state['random_states']['observation'])
        self.provider.load_state_dict(deepcopy(state['provider']))
        self.cameras, self.steps, self._done = deepcopy(state['cameras']), state['steps'], state['done']
        self.optimizer_steps = state['optimizer_steps']
        self._panel_sizes, self._panel_proofs = deepcopy(state['panel_sizes']), deepcopy(state['panel_proofs'])
        self._last_observation = deepcopy(state['observation'])
        for name, generator in generators:
            self._restore_random_state(generator, state['random_states'][name])
        self._restore_space_random_state(self.observation_space, state['random_states']['observation'])
        self._transition_revision += 1

    def close(self):
        # A provider may restore only the simulator resources it explicitly owns.
        if not self._closed:
            close = getattr(self.provider, 'close', None)
            if callable(close):
                close()
            self._closed = True
