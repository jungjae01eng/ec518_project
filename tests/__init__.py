"""Keep test categories visible during the documented unittest discovery command."""

from pathlib import Path
import sys

import av_rig_design

# The bundled dependency bootstrap adds the application source to sys.path.
# Unittest's default discovery imports category names such as "perception";
# keep those names bound to tests rather than the application packages.
TEST_ROOT = str(Path(__file__).resolve().parent)
if TEST_ROOT in sys.path:
    sys.path.remove(TEST_ROOT)
sys.path.insert(0, TEST_ROOT)
