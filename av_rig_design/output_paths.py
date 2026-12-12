"""Shared Eastern Time names and repository-relative defaults; callers create run directories."""

from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo


PROJECT = Path(__file__).resolve().parent.parent
RUN_TIMEZONE = ZoneInfo("America/New_York")


def run_id(description):
    """Name one run once, without changing clocks, RNG state or the filesystem."""
    if not isinstance(description, str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', description):
        raise ValueError('Run descriptions use lowercase words separated by hyphens')
    return datetime.now(RUN_TIMEZONE).strftime('%Y%m%d_%H%M%S_') + description


def output_root(category):
    """Keep raw runs in this checkout’s local archive, independent of the caller's CWD."""
    category = Path(category)
    if category.is_absolute() or not category.parts or '..' in category.parts:
        raise ValueError('Output category must be a relative path beneath outputs/archive/runs')
    return PROJECT / 'outputs' / 'archive' / 'runs' / category


def default_output(category, description):
    """Choose a new run path; exclusive creation and explicit overrides belong to the caller."""
    return output_root(category) / run_id(description)


def register_hydra_resolvers():
    """Register only when using Hydra; ordinary simulator/path imports stay lightweight."""
    from omegaconf import OmegaConf

    for name, resolver in (('ec518_run_id', run_id),
                           ('ec518_output_root', lambda category: str(output_root(category)))):
        if not OmegaConf.has_resolver(name):
            OmegaConf.register_new_resolver(name, resolver, use_cache=True)
