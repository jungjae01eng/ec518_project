"""Verify the final architecture figures and links to the earlier three-task diagram."""

import argparse
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent
COMPONENTS = ('perception', 'camera_design', 'simulation', 'data_collection', 'pipeline', 'evaluation')


def links_to(guide, asset, *, image=False):
    """Resolve relative Markdown links from the guide that contains them."""
    pattern = r'!\[[^\]]*\]' if image else r'(?<!!)\[[^\]]*\]'
    links = re.findall(pattern + r'\(([^)\s#]+)(?:#[^)]*)?\)', guide.read_text())
    return any((guide.parent / link).resolve() == asset for link in links)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check documentation without writing (default)')
    parser.parse_args()
    errors = []

    # The current two-task figures are shared with the research report.
    for name in ('system.png', 'perception.png'):
        figure = ROOT / 'assets/figures' / name
        if not figure.is_file() or not figure.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'):
            errors.append(f'Missing or invalid PNG: {figure.relative_to(ROOT)}')
        if not links_to(ROOT / 'README.md', figure, image=True):
            errors.append(f'README.md must embed {figure.relative_to(ROOT)}')

    # Component guides link to one copy of the original three-task workflow.
    diagram = ROOT / 'docs/architecture.mmd'
    if not diagram.is_file() or 'flowchart' not in diagram.read_text():
        errors.append('Missing Mermaid flowchart in docs/architecture.mmd')
    for component in COMPONENTS:
        guide = ROOT / 'av_rig_design' / component / 'README.md'
        if not links_to(guide, diagram):
            errors.append(f'{guide.relative_to(ROOT)} must link to docs/architecture.mmd')
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
