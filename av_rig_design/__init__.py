"""EC518 research pipeline and its pinned DISeR/CVT dependencies.

The upstream code uses top-level imports. Make those bundled packages available
for both ``python -m av_rig_design...`` and the original script entry points.
No model, simulator, or training object is initialized here.
"""

from pathlib import Path
import sys


SOURCE = Path(__file__).resolve().parent
for directory in (SOURCE, SOURCE / 'cross_view_transformers'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
