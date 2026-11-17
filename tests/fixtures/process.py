"""Fresh Python processes for public import and command-line contracts."""

import os
import subprocess
import sys
from tests.fixtures.paths import PROJECT as ROOT


def run_python(arguments, *, pythonpath=None, cwd=None):
    environment = dict(os.environ, PYTHONPATH=str(pythonpath or ROOT),
                       CUDA_VISIBLE_DEVICES='', EC518_RUN_CUDA_TESTS='0', OMP_NUM_THREADS='2')
    environment.setdefault('TORCH_HOME', str(ROOT / '.cache/torch'))
    result = subprocess.run([sys.executable, '-B', *arguments], cwd=cwd or ROOT,
                            env=environment, text=True, capture_output=True, timeout=45)
    return result
