"""Fixed-count random camera rigs for the DISeR reconstruction."""

from numbers import Integral

import numpy as np

from av_rig_design.camera_design.space import camera_action_spec
from .six_view_format import CAMERA_NAMES


CATALOG_RIG = 'named_catalog_v1'
PAPER_RIG = 'paper_uniform_six_v1'
RIG_COLUMNS = ('x_m', 'y_m', 'z_m', 'pitch_deg', 'yaw_deg', 'horizontal_fov_deg')
CAMERA_SLOTS = tuple(f'slot_{i}' for i in range(len(CAMERA_NAMES)))
_STREAM = 0x52494701  # ASCII "RIG" and sampler version 1


def paper_rig_spec():
    """Describe the sampler that interprets each row of rig_configuration."""
    ranges, _ = camera_action_spec(single_cam=False)
    return dict(name=PAPER_RIG, columns=list(RIG_COLUMNS), uniform_bounds=ranges[1:],
                frame='CARLA ego x forward, y right, z up; positive pitch up, positive yaw right',
                horizontal_fov=True, roll_deg=0., camera_slots=list(CAMERA_SLOTS),
                camera_name_semantics='positional aliases in camera_slots order',
                draw='Six independent mounts per trial, held for all retained frames',
                rng='NumPy PCG64, SeedSequence([scene_seed, stream]), row-major uniform draws',
                stream=_STREAM, bounds_source='DISeR section 4.2.1 and released av_rig_design/env.py multi-camera ranges')


def _seed(scene_seed):
    if (isinstance(scene_seed, (bool, np.bool_)) or not isinstance(scene_seed, Integral)
            or not 0 <= int(scene_seed) < 2**32):
        raise ValueError('Random rig requires a uint32 scene seed')
    return int(scene_seed)


def paper_uniform_rig(scene_seed):
    """Draw x/y/z/pitch/yaw/FoV for six slots without using CARLA's scene RNG."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([_seed(scene_seed), _STREAM])))
    # The released action's first dimension is placement probability. This dataset always has six cameras.
    ranges, _ = camera_action_spec(single_cam=False)
    low, high = np.asarray(ranges[1:], dtype=np.float64).T
    return rng.uniform(low, high, size=(len(CAMERA_SLOTS), len(RIG_COLUMNS)))


def paper_rig_metadata(scene_seed):
    """Bind the per-trial random stream to the stored positional camera names."""
    return dict(camera_rig=PAPER_RIG, camera_slots=list(CAMERA_SLOTS),
                camera_name_semantics='positional aliases in camera_slots order',
                rig_rng=dict(bit_generator='PCG64', seed_sequence_entropy=[_seed(scene_seed), _STREAM]))
