"""Admit the explicitly approved saved TRAIN frame once, under the collection lease."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import collector
from . import lane_amendment as amendment
from . import workflow


def read_json(path):
    return json.loads(path.read_text())


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_json(path):
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    fsync_dir(path.parent)


def retain_evidence(root, source, spec):
    """A retry can finish installing immutable review artifacts after interruption."""
    dest = root / spec['evidence_dir']
    if dest.resolve() != dest:
        raise ValueError('Refusing a symlinked amendment evidence directory')
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in (('amendment_v2.json', spec['amendment_sha256']),
                           ('added_negative_mask.npy', spec['delta_sha256'])):
        final = dest / name
        if not final.exists():
            with tempfile.NamedTemporaryFile(dir=dest) as tmp:
                tmp.write((source / name).read_bytes())
                tmp.flush()
                os.fsync(tmp.fileno())
                if collector.checksum(Path(tmp.name)) != expected:
                    raise ValueError('Amendment evidence changed: ' + name)
                os.link(tmp.name, final)
        if final.is_symlink() or collector.checksum(final) != expected:
            raise ValueError('Different evidence already exists: ' + str(final))
    for directory in (dest, dest.parent, dest.parent.parent):
        fsync_dir(directory)


def rejection_evidence(root, blocker, metadata, index, sample_id, spec):
    """Tie the manager's generic fatal blocker to the actual captured rejection."""
    origin = Path(metadata['run_provenance']['managed_episode'])
    episode_relative = Path(*origin.parts[-3:])
    if (episode_relative.parts[0] != 'collection-logs' or not blocker
            or blocker.get('message') != 'Scientific, I/O, provenance or live-server failure'
            or Path(blocker['episode']) not in (origin, root / episode_relative)):
        raise ValueError('The current blocker is not the approved rejected episode')
    episode = root / episode_relative
    exit_record = read_json(episode / 'worker-exit.json')
    observed = exit_record['observed']
    reject_path = Path(observed['rejected_path'])
    expected = dict(index=index, sample_id=sample_id, scene_seed=metadata['scene_seed'],
                    approach_id=metadata['approach_id'], admitted=index, status='rejected',
                    reason='lane_coverage_below_floor', stage='labels', error_stage='labels',
                    error_type='ValueError', fatal_for_recovery=True)
    if (exit_record['returncode'] != 1 or exit_record['native_died'] is not False
            or any(observed.get(k) != v for k, v in expected.items())
            or reject_path != origin.parents[2] / 'rejected' / f"{sample_id}-frame-{spec['frame']}"
            or observed['coverage']['passes'] is not False
            or observed['coverage']['total_valid_cells'] != spec['original_valid_cells']):
        raise ValueError('Worker evidence does not identify the saved lane-coverage rejection')
    close = read_json(episode / 'clean-close.json')
    server = read_json(episode / 'server-exit.json')
    if (close.get('world_episode_id') != metadata['run_provenance']['world_episode_id']
            or close['task_actor_ids'] or close['frozen_light_ids'] or close['synchronous_mode'] is not False
            or close['fixed_delta_seconds'] is not None or server['native_identity_after'] is not None):
        raise ValueError('The recorded episode did not complete simulator cleanup')
    return dict(worker_exit=str(episode_relative / 'worker-exit.json'),
                worker_exit_sha256=collector.checksum(episode / 'worker-exit.json'))


def check_published(root, manifest, entry, expected):
    path = root / 'train/samples' / (str(expected['sample_id']) + '.npz')
    if entry != collector.manifest_entry(path, expected):
        raise ValueError('Existing row differs from the approved sample')
    with np.load(path, allow_pickle=False) as payload:
        if 'lane_review_amendment' not in json.loads(str(payload['metadata_json'])):
            raise ValueError('Existing sample does not carry the approved derivation')
    # The native verifier reconstructs every field from the preserved inputs.
    collector.verify_sample(root, manifest, entry)


def admit_preserved(root, amendment_path):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('An existing dataset directory is required')
    root = root.resolve()
    amendment_path = Path(amendment_path).resolve()
    spec, _ = amendment.load_approval(amendment_path)

    with collector.writer_lease(root):
        plan = workflow.load_saved_plan(root)
        catalog = read_json(root / 'catalogs/train.json')
        review_path = root / 'reviews/train/review.json'
        _, review_hash = collector.lane_review_masks(review_path, catalog)
        state_path = workflow.recovery_state_path(root, 'train')
        state = read_json(state_path)
        if (state.get('active_episode') is not None or state['policy'] !=
                collector.initial_recovery_state(plan, 'train', catalog, review_hash)['policy']):
            raise ValueError('The saved manager has an open episode or a different policy')

        arrays = amendment.derive_amended_sample(root, amendment_path.parent)
        index = collector.validate_sample_identity(arrays, plan, 'train', catalog)
        sample_id = str(arrays['sample_id'])
        metadata = json.loads(str(arrays['metadata_json']))
        directory = root / 'train'
        path = directory / 'samples' / (sample_id + '.npz')
        manifest_path = directory / 'manifest.json'
        if any(p.resolve() != p for p in (path, manifest_path, state_path)):
            raise ValueError('A sample, manifest or recovery path passes through a symlink')
        manifest = read_json(manifest_path)
        rows = manifest['samples']
        resolved = [r for r in state.get('resolved_blockers', [])
                    if r.get('amendment_sha256') == spec['amendment_sha256']]
        if resolved:
            if (len(resolved) != 1 or len(rows) <= index or rows[index]['sample_id'] != sample_id
                    or resolved[0]['sample_sha256'] != rows[index]['sha256']):
                raise ValueError('Resolution receipt disagrees with the manifest')
            check_published(root, manifest, rows[index], arrays)
            return dict(status='already_admitted', sample=sample_id, admitted=len(rows))

        evidence = rejection_evidence(root, state.get('blocked_reason'), metadata, index, sample_id, spec)
        if (len(rows) not in (index, index + 1)
                or [e['index'] for e in rows] != list(range(len(rows)))
                or (len(rows) == index + 1 and rows[index]['sample_id'] != sample_id)):
            raise ValueError('The manifest is not at the approved index')
        known_names = {e['sample_id'] + '.npz' for e in rows}
        if any(p.name not in known_names and p != path for p in path.parent.glob('*.npz')):
            raise ValueError('An unrelated orphan needs ordinary recovery')
        if len(rows) == index + 1 and not path.is_file():
            raise ValueError('The manifest already lists a missing file')

        retain_evidence(root, amendment_path.parent, spec)
        if path.exists():
            entry = rows[index] if len(rows) > index else collector.manifest_entry(path, arrays)
            check_published(root, manifest, entry, arrays)
        # Native recovery checks the full prefix once and can adopt a verified
        # derivative left between publication and the original manifest write.
        manifest = collector.open_manifest(root, plan, 'train', catalog, False, review_hash)
        # Fixed private staging lets a retry remove even a second hardlink left
        # by a kill between link() and unlink(). Never truncate a linked sample.
        staging = root / spec['evidence_dir'] / '.admission-staging'
        if staging.is_symlink():
            raise ValueError('Refusing a symlink for the approved staging directory')
        staging.mkdir(exist_ok=True)
        temporary = staging / path.name
        if temporary.is_symlink():
            raise ValueError('Refusing a symlink for the staged sample')
        temporary.unlink(missing_ok=True)
        try:
            if len(manifest['samples']) == index:
                with temporary.open('xb') as stream:
                    np.savez_compressed(stream, **arrays)
                    stream.flush()
                    os.fsync(stream.fileno())
                entry = collector.manifest_entry(temporary, arrays)
                collector.verify_sample(root, manifest, entry, path=temporary)
                collector.atomic_sample_commit(temporary, path)
                manifest['samples'].append(entry)
                collector.write_json(manifest_path, manifest)
        finally:
            temporary.unlink(missing_ok=True)
            staging.rmdir()
        entry = manifest['samples'][index]
        collector.verify_sample(root, manifest, entry)
        sync_json(manifest_path)
        resolved_at = datetime.now(timezone.utc).isoformat()
        receipt = dict(utc=resolved_at, event='preserved_capture_admitted',
                       blocker=state.pop('blocked_reason'), **evidence, sample_id=sample_id,
                       sample_sha256=entry['sha256'], amendment_sha256=spec['amendment_sha256'],
                       amendment_path=str(spec['evidence_dir'] / 'amendment_v2.json'),
                       admitted=index + 1, next_sample_id=f'train-{index + 1:07d}')
        # Completing the receipt and releasing this blocker is one atomic write.
        state.setdefault('resolved_blockers', []).append(receipt)
        collector.write_json(state_path, state)
        sync_json(state_path)
        return dict(status='admitted', sample=sample_id, admitted=len(manifest['samples']),
                    next_sample_id=receipt['next_sample_id'], receipt=receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--amendment', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(admit_preserved(args.output, args.amendment), indent=2))


if __name__ == '__main__':
    main()
