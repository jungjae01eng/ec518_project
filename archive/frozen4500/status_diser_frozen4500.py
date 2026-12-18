#!/usr/bin/env python3
"""Print the latest persisted epoch; no TensorBoard server required."""
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
paths = [root/'epoch_metrics.json'] if (root/'epoch_metrics.json').exists() else sorted(root.glob('*/epoch_metrics.json'), key=lambda p: p.stat().st_mtime)
if not paths:
    raise SystemExit('No completed epoch report yet. Check the qsub log and qstat.')
path = paths[-1]
row = json.loads(path.read_text())[-1]
print(path)
print(json.dumps(row, indent=2))
print(f'ETA: {row["eta_seconds"]/3600:.2f} hours of training time (excluding queue delays).')
