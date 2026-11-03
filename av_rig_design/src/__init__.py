"""Load legacy convenience modules only when their attributes are requested."""

from importlib import import_module

__all__ = ['sim_nuscenes', 'calib', 'viz']


def __getattr__(name):
    # Preserve main.py's src.sim_nuscenes/calib/viz interface without eager imports.
    if name not in __all__:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    module = import_module(f'{__name__}.{name}')
    globals()[name] = module
    return module
