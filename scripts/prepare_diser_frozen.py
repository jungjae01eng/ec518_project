#!/usr/bin/env python3
"""Freeze a committed native trial prefix without changing acquisition provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from av_rig_design.data_collection import diser_dataset as native


def verify(root, split, count):
    record = native.read_json(root / 'frozen.json')
    spec = native.read_json(root / 'protocol.json')
    if (record['split'], record['count'], record['protocol_sha256']) != (split, count, native.checksum(root / 'protocol.json')):
        raise ValueError('Frozen scope or protocol differs')
    manifest = native.recover_split(root, spec, split, native.plan_steps(spec['plan']), verify_only=True)
    if native.checksum(root / split / 'manifest.json') != record['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    if len(manifest['samples']) != count or [r['sample_id'] for r in manifest['samples']] != [f'{split}-{i:07d}' for i in range(count)]:
        raise ValueError('Frozen sample count or identities differ')
    print(f'{root}: {count} {split.upper()} records hash-verified', flush=True)
    return spec


def freeze(source, output, split, count):
    # Atomic manifest replacement makes this one read a committed source snapshot.
    original = (source / split / 'manifest.json').read_bytes()
    manifest = json.loads(original)
    spec = native.read_json(source / 'protocol.json')
    steps = native.plan_steps(spec['plan'])
    plan, expected_steps = native.load_plan(native.AV_ROOT / 'configs/diser_random_six_collection_v2.yaml')
    if steps != (50,) or steps != expected_steps or spec != native.protocol(plan, True):
        raise ValueError('Require the final randomized, auxiliary-labelled one-frame v2 protocol')
    if count < 16 or len(manifest['samples']) < count:
        raise ValueError('Insufficient committed records or less than one physical batch')
    rows = manifest['samples'][:count]
    if [r['sample_id'] for r in rows] != [f'{split}-{i:07d}' for i in range(count)]:
        raise ValueError('Source prefix is not contiguous')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'provenance').mkdir()
    shutil.copy2(source / 'protocol.json', output / 'protocol.json')
    (output / 'provenance' / 'source-manifest.json').write_bytes(original)
    for part in ('train', 'val'):
        (output / part / 'trials').mkdir(parents=True)
        native.save_json(output / part / 'manifest.json', native.split_manifest(spec, part, steps))
    for index, row in enumerate(rows):
        trial = f'trial-{index:06d}'
        src = source / split / 'trials' / trial
        dst = output / split / 'trials' / trial
        if src.is_symlink() or any(p.is_symlink() for p in src.rglob('*')):
            raise ValueError('Refusing symlink in source trial')
        shutil.copytree(src, dst, copy_function=shutil.copy2)
        copied = native.read_trial(output / split, spec, split, index, steps, hash_files=True)
        if copied != [row] or (src / Path(row['path']).name).stat().st_ino == (dst / Path(row['path']).name).stat().st_ino:
            raise ValueError('Copied trial differs or shares a writable inode')
        if (index + 1) % 250 == 0:
            print(f'Copied and verified {index + 1}/{count}', flush=True)
    manifest['samples'] = rows
    manifest['status'] = 'complete' if count == manifest['target_samples'] else 'collecting'
    native.save_json(output / split / 'manifest.json', manifest)
    native.save_json(output / 'frozen.json', dict(version=1, split=split, count=count,
        source=str(source), source_manifest_sha256=hashlib.sha256(original).hexdigest(),
        protocol_sha256=native.checksum(output / 'protocol.json'),
        manifest_sha256=native.checksum(output / split / 'manifest.json'),
        first_sample=rows[0]['sample_id'], last_sample=rows[-1]['sample_id'],
        note='Independent byte copies. Acquisition target/status retained; this prefix is the fixed experiment cohort.'))
    print(f'Frozen {count} records at {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify(args.output.resolve(), args.split, args.count)
    elif args.source is None:
        parser.error('--source is required when creating a snapshot')
    else:
        freeze(args.source.resolve(), args.output.resolve(), args.split, args.count)


if __name__ == '__main__':
    main()
