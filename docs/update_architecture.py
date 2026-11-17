"""Check README diagrams against one source, or update only their marked blocks."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BEGIN = '<!-- BEGIN EC518 ARCHITECTURE -->'
END = '<!-- END EC518 ARCHITECTURE -->'
TARGETS = {
    'README.md': (),
    'av_rig_design/perception/README.md': ('STAGES', 'PM', 'FIT'),
    'av_rig_design/camera_design/README.md': ('CD', 'PPO'),
    'av_rig_design/simulation/README.md': ('SIM',),
    'av_rig_design/data_collection/README.md': ('DATA',),
    'av_rig_design/pipeline/README.md': ('LOOP',),
    'av_rig_design/evaluation/README.md': ('SCORE', 'EVAL'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Check without writing (default)')
    mode.add_argument('--write', action='store_true', help='Synchronize all seven marked blocks')
    args = parser.parse_args()
    diagram = (ROOT / 'docs/architecture.mmd').read_text().strip()
    updates = []
    for relative, highlighted in TARGETS.items():
        path = ROOT / relative
        text = path.read_text()
        if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(END) < text.index(BEGIN):
            parser.error('Require exactly one ordered architecture marker pair in ' + relative)
        start = text.index(BEGIN) + len(BEGIN)
        end = text.index(END)
        focus = '\n    class ' + ','.join(highlighted) + ' focus' if highlighted else ''
        block = '\n```mermaid\n' + diagram + focus + '\n```\n'
        updated = text[:start] + block + text[end:]
        if updated != text:
            updates.append((path, updated))
    # Validate every target before changing any document.
    if args.write:
        for path, text in updates:
            path.write_text(text)
        print('Updated', len(updates), 'architecture blocks')
        return 0
    for path, _ in updates:
        print('Outdated architecture block:', path.relative_to(ROOT))
    return int(bool(updates))


if __name__ == '__main__':
    raise SystemExit(main())
