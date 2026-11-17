"""Saved policy class lookups backed by the canonical implementations."""

from pathlib import Path
import sys


# Older checkpoints may expose only av_rig_design on the import path.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from av_rig_design.camera_design.policy_features import BEVFeatureExtractor
from av_rig_design.perception.vehicle import BEVModel

__all__ = ['BEVFeatureExtractor', 'BEVModel']
