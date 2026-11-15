"""Preparation-only A/B profiles for the existing shared environment and PPO.

Loading a profile never starts CARLA, constructs a model, or trains anything.
The environment/PPO dictionaries go directly to the existing constructors.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from multitask_ppo import camera_action_spec, validate_rig


def load_experiment_config(path, objective=None):
    """Validate the native search domain and shared protocol, with no runtime effects."""
    config = yaml.safe_load(Path(path).read_text())
    if config.get('version') != 1 or config.get('experiment') not in ('A', 'B'):
        raise ValueError('Expected a version-1 Experiment A or B profile')
    environment = config['environment']
    if objective is not None:
        environment['objective'] = objective
    if environment['objective'] not in ('vehicle', 'signal', 'joint'):
        raise ValueError('Choose vehicle, signal, or joint reward')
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
    if (config['perception']['architecture'] != 'MultiTaskPerception'
            or config['perception']['loss_coefficients'] != dict(vehicle=1., signal=1., lane=1.)):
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--objective', choices=('vehicle', 'signal', 'joint'))
    args = parser.parse_args()
    print(json.dumps(describe_config(load_experiment_config(args.config, args.objective)), indent=2))
