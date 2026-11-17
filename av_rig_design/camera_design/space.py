"""Native DISeR camera dimensions and admissible rig bounds.

Translation is in metres; pitch, yaw and FoV are in degrees. Roll stays zero.
This leaf module does not construct a model, environment or policy.
"""

import numpy as np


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
