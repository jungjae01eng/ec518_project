"""Minimal class and Hydra exports retained by existing perception checkpoints."""

from pathlib import Path
import sys


# Old saved Hydra targets may expose only av_rig_design on the import path.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from av_rig_design.perception.cvt import build_multitask_from_stage1
from av_rig_design.perception.model import MultiTaskPerception
from av_rig_design.perception.losses import MultiTaskLoss

__all__ = ['MultiTaskPerception', 'MultiTaskLoss', 'build_multitask_from_stage1']


if __name__ == '__main__':
    raise SystemExit('This module only serves saved checkpoints. Run: '
                     'python -m av_rig_design.perception.diagnostics')
