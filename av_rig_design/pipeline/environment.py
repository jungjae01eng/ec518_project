"""Shared Gym boundary coordinating capture, frozen scoring and TRAIN fitting.

The PPO algorithm is outside this module. Providers own rendering; PM predictions
see only RGB and calibration. Replay remains an explicitly labelled diagnostic.
"""

from copy import deepcopy
import hashlib

import gym
from gym import spaces
from gym.utils import seeding
import numpy as np

from av_rig_design.camera_design.space import camera_action_spec, validate_rig
from av_rig_design.camera_design.rewards import REWARD_OBJECTIVES, _require_reward_targets, objective_reward
from av_rig_design.evaluation.metrics import evaluate_cases
from av_rig_design.simulation.contracts import (
    TASKS, INPUTS, TARGETS, _array, _partition_key, _tensor_case,
    annotation_contract_identity, validate_capture_case,
)


class MultiTaskCameraEnv(gym.Env):
    """Fit only TRAIN, score only design-validation, and preserve native A/B actions.

    A provider exposes ``kind``, ``provenance``, ``partitions``, ``capture(rig,
    role)``, ``state_dict()`` and ``load_state_dict(state)``. Each capture returns
    cases with separate ``inputs``, ``targets`` and ``metadata``. Live panels must
    preserve scene identities, scene signatures and targets across candidate rigs.
    """

    def __init__(self, perception, optimizer, scheduler, provider, objective='vehicle',
                 reward_weights=None, episode_len=6, single_cam=False,
                 updates_per_case=1, cam_threshold=.5, allow_replay=False, loss_coefficients=None,
                 supervision='multitask', record_train_iou=False):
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
        if objective not in REWARD_OBJECTIVES:
            raise ValueError('Unknown camera reward objective: ' + str(objective))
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
        self.record_train_iou = bool(record_train_iou)
        # Analysis health belongs to the paired PM/PPO checkpoint so any
        # whole-rollout recovery preserves consecutive-failure accounting.
        self.analysis_bad_streak = 0
        self.objective, self.episode_len, self.single_cam = objective, episode_len, bool(single_cam)
        self.updates_per_case, self.cam_threshold = updates_per_case, cam_threshold
        if supervision not in ('multitask', 'vehicle') or supervision == 'vehicle' and objective != 'vehicle':
            raise ValueError('Vehicle-only supervision is restricted to the vehicle baseline')
        self.supervision = supervision
        self.freeze_pm_at_schedule = False
        self.pm_frozen_state_unchanged = True
        self._pm_frozen_hashes = None
        self.loss_coefficients = (dict.fromkeys(TASKS, 1.) if loss_coefficients is None
                                  else dict(loss_coefficients))
        if supervision == 'vehicle':
            if (self.loss_coefficients != dict(vehicle=1., lane=0., signal=0.)
                    or any(type(value) not in (int, float) for value in self.loss_coefficients.values())):
                raise ValueError('Vehicle baseline requires unit vehicle loss and disabled auxiliary losses')
        elif (set(self.loss_coefficients) != set(TASKS)
                or any(type(value) not in (int, float) or not np.isfinite(value) or value <= 0
                       for value in self.loss_coefficients.values())):
            raise ValueError('Declare a finite positive coefficient for every supervised task')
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
                    timing='design_validation_before_training', loss_coefficients=dict(self.loss_coefficients))
        # Preserve the legacy fresh checkpoint contract byte-for-byte in structure.
        contract = getattr(self.provider, 'canonical_contract', None)
        if contract is not None:
            configuration['annotation_contract'] = annotation_contract_identity(contract)
        if self.supervision == 'vehicle':
            configuration['supervision'] = 'vehicle'
        if self.record_train_iou:
            configuration['record_train_iou'] = True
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
        options = dict(supervision='vehicle') if self.supervision == 'vehicle' else {}
        identity = validate_capture_case(case, role, self.partitions, self.provider.kind, self.cameras,
                                         getattr(self.provider, 'canonical_contract', None), **options)
        metadata, targets = case['metadata'], case['targets']
        # A live candidate must keep scene state and evaluation truth fixed across rigs.
        if self.provider.kind == 'live':
            signature = metadata.get('scene_signature')
            if not isinstance(signature, str) or not signature:
                raise ValueError('Live matched scenes require a state signature')
            keys = ('vehicle_bev',) if self.supervision == 'vehicle' else TARGETS
            target_hashes = tuple(hashlib.sha256(_array(targets[key]).tobytes()).hexdigest() for key in keys)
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
        if self.supervision == 'vehicle' and role == 'train':
            # Signal variants or renamed records cannot masquerade as layout diversity.
            hashes = [hashlib.sha256(_array(case['targets']['vehicle_bev']).tobytes()).hexdigest()
                      for case in cases]
            if len(hashes) < 2 or len(set(hashes)) != len(hashes):
                raise ValueError('Vehicle TRAIN bank must contain distinct content vehicle masks')
        if role in self._panel_sizes and self._panel_sizes[role] != len(cases):
            raise ValueError('Capture panel size cannot change the declared PM/evaluation budget')
        self._panel_sizes[role] = len(cases)
        if self.provider.kind == 'live' and not (role == 'train'
                and getattr(self.provider, 'variable_train_panel', False)):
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
            freeze_now = (self.supervision == 'vehicle' and self.freeze_pm_at_schedule
                          and self.scheduler is not None
                          and self.scheduler.last_epoch == self.scheduler.total_steps)
            if (self.scheduler is not None and hasattr(self.scheduler, 'total_steps')
                    and not freeze_now
                    and self.scheduler.last_epoch + planned_updates > self.scheduler.total_steps):
                raise ValueError('PM panel would exceed the declared scheduler horizon')
            options = dict(supervision='vehicle') if self.supervision == 'vehicle' else {}
            evaluation = evaluate_cases(self.perception, validation, **options)
            reward = objective_reward(evaluation, self.objective, self.reward_weights)
            from av_rig_design.perception.training import supervised_update
            reports = []
            if not freeze_now:
                for case in training:
                    inputs, targets = _tensor_case(case, next(self.perception.parameters()).device, **options)
                    for _ in range(self.updates_per_case):
                        reports.append(supervised_update(
                            self.perception, inputs, targets, self.optimizer, self.scheduler,
                            loss_coefficients=self.loss_coefficients, **options))
                        self.optimizer_steps += 1
                if (self.freeze_pm_at_schedule and self.scheduler is not None
                        and self.scheduler.last_epoch == self.scheduler.total_steps):
                    self.perception.eval()
                    for parameter in self.perception.parameters():
                        parameter.requires_grad_(False)
                    from av_rig_design.perception.training import _state_hashes
                    self._pm_frozen_hashes = _state_hashes(self.perception)
            if freeze_now:
                from av_rig_design.perception.training import _state_hashes
                self.perception.eval()
                current_hashes = _state_hashes(self.perception)
                if current_hashes != self._pm_frozen_hashes:
                    self.pm_frozen_state_unchanged = False
                    changed = [key for key in current_hashes if
                               current_hashes[key] != self._pm_frozen_hashes[key]]
                    raise RuntimeError('Frozen PM parameter or buffer changed: ' + ', '.join(changed[:5]))
            if self.record_train_iou:
                # Diagnostic only: score the sampled TRAIN RGB after PM fitting.
                # This never enters the design-validation reward or PPO observation.
                info['training_evaluation_post_update'] = evaluate_cases(
                    self.perception, training, supervision='vehicle')
            info['pm_frozen'] = bool(self._pm_frozen_hashes is not None)
            info['pm_updated_this_decision'] = len(reports)
            info.update(evaluation=evaluation, training=reports,
                        training_scene_ids=[case['metadata'].get('scene_id', case['metadata'].get('sample_id')) for case in training],
                        validation_scene_ids=[case['metadata'].get('scene_id', case['metadata'].get('sample_id')) for case in validation],
                        recorded_rigs=[deepcopy(case['metadata']['rig_configuration']) for case in validation])
            if self.supervision == 'vehicle':
                for name, cases in (('training_vehicle_hashes', training),
                                    ('validation_vehicle_hashes', validation)):
                    info[name] = [hashlib.sha256(_array(case['targets']['vehicle_bev']).tobytes()).hexdigest()
                                  for case in cases]
            self._last_observation = self._observation(validation[0])
        else:
            self._last_observation = self._observation()
            info.update(empty_rig=True, training=[], evaluation=None)
            if self.freeze_pm_at_schedule:
                info['pm_frozen'] = bool(self._pm_frozen_hashes is not None)
                info['pm_updated_this_decision'] = 0
        self.steps += 1
        self._done = self.steps >= self.episode_len
        info.update(optimizer_steps_after=self.optimizer_steps, physical_camera_count=len(self.cameras))
        return deepcopy(self._last_observation), reward, self._done, info

    def state_dict(self):
        """Snapshot between completed steps; the runner owns full PPO/RNG boundaries."""
        if self._failed or self._closed:
            raise RuntimeError('Cannot checkpoint a failed or closed capture environment')
        snapshot = dict(format_version=1, configuration=self._configuration(),
                             cameras=self.cameras, steps=self.steps, done=self._done,
                             optimizer_steps=self.optimizer_steps, panel_sizes=self._panel_sizes,
                             panel_proofs=self._panel_proofs, observation=self._last_observation,
                             provider=self.provider.state_dict(),
                             random_states=dict(environment=self._random_state(self.np_random),
                                                action=self._random_state(self.action_space.np_random),
                                                observation=self._space_random_state(self.observation_space)))
        if self.record_train_iou:
            snapshot['analysis_bad_streak'] = self.analysis_bad_streak
        return deepcopy(snapshot)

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
        if self.record_train_iou and (type(state.get('analysis_bad_streak')) is not int
                                      or state['analysis_bad_streak'] < 0):
            raise ValueError('Long-run analysis health state is absent or invalid')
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
                or any(key not in ('train', 'design_validation') or type(value) is not int or value < 1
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
        if self.record_train_iou:
            self.analysis_bad_streak = state['analysis_bad_streak']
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
