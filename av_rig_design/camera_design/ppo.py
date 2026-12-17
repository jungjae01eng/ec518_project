"""Project PPO adapters and paired continuation, using the vendored algorithm.

The PPO algorithm itself remains in ``stablebaselines3/ppo/ppo.py``. This module
coordinates complete rollout boundaries and policy/PM/provider state, and retains
the legacy vehicle-only reward callback used by the original baseline.
"""

import io
import os
from time import perf_counter

import fsspec
import numpy as np
import torch

from stablebaselines3.common.callbacks import BaseCallback
from stablebaselines3.common.results_plotter import load_results, ts2xy


def _shared_environment(model):
    """Support one unwrapped owner; simulator/vector wrappers need their own state."""
    from stablebaselines3.common.vec_env import DummyVecEnv
    from av_rig_design.pipeline.environment import MultiTaskCameraEnv
    vector = model.get_env()
    if (type(vector) is not DummyVecEnv or vector.num_envs != 1
            or not isinstance(vector.envs[0], MultiTaskCameraEnv)):
        raise ValueError('Shared continuation requires one MultiTaskCameraEnv in a plain DummyVecEnv')
    return vector, vector.envs[0]


class _ChunkTiming(BaseCallback):
    """Measure rollout and PPO update phases through the existing callback boundary."""

    def __init__(self, result):
        super().__init__()
        self.result = result
        self.result.update(rollout=0., ppo_update=0.)
        self.rollout_started = self.update_started = None

    def _timestamp(self):
        # GPU work is asynchronous; synchronize only the measured phase boundaries.
        if self.model.policy.device.type == 'cuda':
            torch.cuda.synchronize(self.model.policy.device)
        return perf_counter()

    def _on_rollout_start(self):
        now = self._timestamp()
        if self.update_started is not None:
            self.result['ppo_update'] += now - self.update_started
        self.rollout_started = now
        self.update_started = None

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        now = self._timestamp()
        self.result['rollout'] += now - self.rollout_started
        self.update_started = now

    def _on_training_end(self):
        if self.update_started is not None:
            # Includes native progress bookkeeping immediately before PPO.train().
            self.result['ppo_update'] += self._timestamp() - self.update_started
            self.update_started = None


def learn_multitask_chunk(model, timesteps, *, timing=None):
    """Finish whole PPO rollouts before permitting a coupled training checkpoint.

    Use the same chunk size on resumed and uninterrupted paths. This explicitly
    preserves the vendored PPO schedule convention without changing upstream PPO.
    Mid-rollout callbacks are not supported checkpoint boundaries.
    """
    _, environment = _shared_environment(model)
    rollout_size = model.n_steps * model.n_envs
    if (not isinstance(timesteps, int) or isinstance(timesteps, bool)
            or timesteps <= 0 or timesteps % rollout_size):
        raise ValueError('Chunk timesteps must be a positive multiple of the PPO rollout size')
    previous_chunk = getattr(model, '_shared_chunk_size', timesteps)
    if previous_chunk != timesteps:
        raise ValueError('Keep the declared PPO chunk schedule unchanged when continuing')
    model._shared_boundary_ready = False
    model._shared_chunk_size = timesteps
    before = model.num_timesteps
    options = {} if timing is None else dict(callback=_ChunkTiming(timing))
    model.learn(total_timesteps=timesteps, reset_num_timesteps=False, log_interval=None, **options)
    if model.num_timesteps != before + timesteps:
        raise RuntimeError('PPO did not finish the complete declared chunk')
    model._shared_completed_timesteps = model.num_timesteps
    model._shared_environment_revision = environment._transition_revision
    model._shared_boundary_ready = True
    return model


def save_multitask_checkpoint(directory, model, provenance=None):
    """Save policy, PM, provider and RNG together after a completed PPO update.

    A fresh directory and completion manifest prevent loading partial bundles.
    This restores software state, not a live CARLA world's rendered state.
    """
    from copy import deepcopy
    from pathlib import Path
    import hashlib
    import json
    import random
    from av_rig_design.perception.training import capture_perception_training_state

    vector, environment = _shared_environment(model)
    if (not getattr(model, '_shared_boundary_ready', False)
            or getattr(model, '_shared_completed_timesteps', None) != model.num_timesteps
            or getattr(model, '_shared_environment_revision', None) != environment._transition_revision
            or model.num_timesteps <= 0 or model._last_obs is None):
        raise ValueError('Save only after learn_multitask_chunk has finished a complete PPO update')
    provenance = deepcopy(provenance or {})
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    marker = directory / 'INCOMPLETE'
    marker.write_text('Only a complete checkpoint.json admits this bundle.\n')

    # Copy state now; later fitting must not mutate the saved in-memory snapshot.
    payload = dict(format_version=1, provenance=provenance,
        perception=capture_perception_training_state(environment.perception,
            environment.optimizer, environment.scheduler, environment.optimizer_steps,
            provenance=provenance),
        environment=deepcopy(environment.state_dict()),
        vector={key: deepcopy(getattr(vector, key)) for key in
                ('buf_obs', 'buf_dones', 'buf_rews', 'buf_infos', 'actions')},
        python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        timesteps=model.num_timesteps, chunk_size=model._shared_chunk_size)
    with (directory / 'policy.zip').open('wb') as stream:
        model.save(stream)
    torch.save(payload, directory / 'training.pt')
    hashes = {}
    for name in ('policy.zip', 'training.pt'):
        digest = hashlib.sha256()
        with (directory / name).open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    (directory / 'checkpoint.json').write_text(json.dumps(dict(format_version=1,
        timesteps=model.num_timesteps, chunk_size=model._shared_chunk_size,
        provenance=provenance or {}, sha256=hashes,
        scope='Completed software update; live simulator state is not serialized'),
        indent=2, allow_nan=False) + '\n')
    marker.unlink()
    return directory


def load_multitask_checkpoint(directory, environment, device='cpu', expected_provenance=None):
    """Restore a shared bundle; discard the target after application-stage failure.

    Checksum/provenance failures leave the target untouched. Once construction or
    restoration begins, an error makes the target unusable; its owner still closes
    any provider resources. Global RNG is restored after successful construction.
    """
    from pathlib import Path
    import hashlib
    import json
    import random
    from stablebaselines3 import PPO
    from stablebaselines3.common.vec_env import DummyVecEnv
    from av_rig_design.perception.training import restore_perception_training_state

    directory = Path(directory)
    if (directory / 'INCOMPLETE').exists():
        raise ValueError('Incomplete shared checkpoint')
    manifest = json.loads((directory / 'checkpoint.json').read_text())
    if manifest.get('format_version') != 1 or set(manifest.get('sha256', {})) != {'policy.zip', 'training.pt'}:
        raise ValueError('Unsupported shared checkpoint manifest')
    if expected_provenance is not None and manifest['provenance'] != expected_provenance:
        raise ValueError('Shared checkpoint provenance differs')
    # Verify both files before unpickling local, trusted training state.
    for name, expected in manifest['sha256'].items():
        digest = hashlib.sha256()
        with (directory / name).open('rb') as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('Shared checkpoint checksum differs: ' + name)
    # RNG tensors are CPU byte arrays; optimizer loading moves moments to parameters.
    saved = torch.load(directory / 'training.pt', map_location='cpu')
    if (saved.get('format_version') != 1 or saved['provenance'] != manifest['provenance']
            or saved['timesteps'] != manifest['timesteps'] or saved['chunk_size'] != manifest['chunk_size']):
        raise ValueError('Shared checkpoint payload and manifest disagree')

    # Construction can seed the target; any failure from this point is fail-closed.
    try:
        vector = DummyVecEnv([lambda: environment])
        custom_objects = None
        protocol = manifest['provenance'].get('profile', {}).get('protocol')
        fresh = protocol in ('mucar_v3_fresh_v1', 'mucar_v3_vehicle_lane_fresh_v1', 'diser_aligned_vehicle_lane_v1')
        if ((fresh or protocol in ('vehicle_bank_v1', 'vehicle_bank_long_v1'))
                and manifest['provenance'].get('scope') != 'injected_cpu_fixture'):
            # Historical policy bundles serialize the feature class under the
            # legacy `models` alias. Cloudpickle can recreate a different class
            # object, making its zero-argument super() fail during construction.
            from stablebaselines3.common.save_util import load_from_zip_file
            from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
            with (directory / 'policy.zip').open('rb') as stream:
                saved_policy, _, _ = load_from_zip_file(stream, device=device)
            saved_kwargs = saved_policy['policy_kwargs']
            saved_class = saved_kwargs['features_extractor_class']
            if (saved_class.__name__ != 'BEVFeatureExtractor'
                    or saved_class.__module__ != 'models'
                    or set(saved_kwargs) != {'features_extractor_class', 'features_extractor_kwargs', 'ortho_init'}):
                raise ValueError('Saved vehicle policy feature class differs from the declared architecture')
            custom_objects = {'policy_kwargs': dict(saved_kwargs,
                features_extractor_class=BEVFeatureExtractor)}
        with (directory / 'policy.zip').open('rb') as stream:
            model = PPO.load(stream, env=vector, device=device, force_reset=False,
                             custom_objects=custom_objects)
        _shared_environment(model)
        if (model.num_timesteps != saved['timesteps']
                or not getattr(model, '_shared_boundary_ready', False)
                or model._shared_chunk_size != saved['chunk_size']):
            raise ValueError('Policy and perception checkpoint boundaries disagree')
        environment.load_state_dict(saved['environment'])
        # A bounded continuation may save a fully frozen PM. Restore its
        # trainable flags before checking the native training signature.
        saved_parameters = saved['perception']['signature']['parameters']
        if all(item[3] is False for item in saved_parameters):
            for parameter in environment.perception.parameters():
                parameter.requires_grad_(False)
        steps = restore_perception_training_state(saved['perception'], environment.perception,
            environment.optimizer, environment.scheduler, expected_provenance=saved['provenance'])
        if steps != environment.optimizer_steps:
            raise ValueError('Environment and perception optimizer counters disagree')
        if fresh:
            draws = getattr(environment.provider, 'draw_counter', environment.fresh_nonempty_decisions)
            if draws != environment.fresh_nonempty_decisions or environment.scheduler.last_epoch != steps:
                raise ValueError('Fresh provider, PM scheduler and decision counters disagree')
        for key, value in saved['vector'].items():
            setattr(vector, key, value)
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if saved['cuda_rng'] is not None:
            if not torch.cuda.is_available():
                raise ValueError('CUDA RNG continuation requires the recorded CUDA runtime')
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
        # Old valid policy bundles have no revision token. Bind this process-local
        # target only after every component has restored successfully.
        model._shared_environment_revision = environment._transition_revision
    except BaseException:
        environment._failed = True
        raise
    return model


class SaveOnBestTrainingRewardCallback(BaseCallback):
    """
    Callback for saving a model (the check is done every ``check_freq`` steps)
    based on the training reward (in practice, we recommend using ``EvalCallback``).
    :param check_freq: (int)
    :param log_dir: (str) Path to the folder where the model will be saved.
      It must contains the file created by the ``Monitor`` wrapper.
    :param verbose: (int)
    """
    def __init__(self, check_freq: int, log_dir: str, update: bool, hparams=None, verbose=1):
        super(SaveOnBestTrainingRewardCallback, self).__init__(verbose)
        self.check_freq = check_freq
        self.log_dir = log_dir
        self.save_path = os.path.join(log_dir, 'best_model')
        self.perc_path = os.path.join(log_dir, 'best_perception_model')
        self.best_mean_reward = -np.inf
        self.update = update
        self.hparams = hparams

    def _init_callback(self) -> None:
        # Create folder if needed
        if self.perc_path is not None:
            os.makedirs(self.perc_path, exist_ok=True)

    def _on_training_start(self) -> None:
        self.envs = self.training_env

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
          print("------------- Callback for saving a model at {} -------------".format(self.n_calls))
          # Retrieve training reward
          x, y = ts2xy(load_results(self.log_dir), 'timesteps')
          if len(x) > 0:
              # Mean training reward over the last 100 episodes
              mean_reward = np.mean(y[-100:])
              if self.verbose > 0:
                print(f"Num timesteps: {self.num_timesteps}")
                print(f"Best mean reward: {self.best_mean_reward:.2f} - Last mean reward per episode: {mean_reward:.2f}")
              torch.cuda.empty_cache()

              # New best model, you could save the agent here
              if mean_reward > self.best_mean_reward:
                  self.best_mean_reward = mean_reward
                  # Example for saving best model
                  if self.verbose > 0:
                    print(f"Saving new best model to {self.save_path}.zip")
                  self.model.save(self.save_path)
                  # self.perception_net.save()


                  if self.update:
                      try:

                          nets = self.envs.get_attr('network_params')
                          opt = self.envs.get_attr("optimizer")
                          sched = self.envs.get_attr("scheduler")
                          if not isinstance(nets, list):
                              nets = [nets]
                              opt = [opt]
                              sched = [sched]
                          for i in range(len(nets)):
                              save_dict = {'state_dict': nets[i],
                                           'optimizer_states': [opt[i].state_dict()],
                                           'lr_schedulers': [sched[i].state_dict()],
                                           'hyper_parameters': self.hparams,
                              }

                              bytesbuffer = io.BytesIO()
                              torch.save(save_dict, bytesbuffer)
                              with fsspec.open(os.path.join(self.perc_path, "perception_{}.ckpt".format(i)), "wb") as f:
                                f.write(bytesbuffer.getvalue())

                              #torch.save(save_dict, "{}/env_{}_perception.ckpt".format(self.perc_path, i, pickle_module=pickle))
                              print("Saving Perception Model at: {}/perception_{}.ckpt".format(self.perc_path, i))

                      except Exception as e:
                          print(e)

        return True
