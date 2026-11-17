"""Prepare immutable NPZ hardlinks and provenance for a manual dataset upload.

The upload tree works with CarlaManifestDataset, but is not a collection-resume
directory. Hardlinks share source inodes: never edit or chmod staged NPZ files.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil


SPLITS = ('train', 'val', 'test')
METADATA_FILES = ('generation_config.json', 'generation_config.yaml',
                  'dataset-report.json', 'collection-statistics.json',
                  'provenance.json', 'collection-admission.json',
                  'run-records.jsonl', 'server-episodes.jsonl')


def checksum(path):
    """Hash one file without loading the RGB/annotation payload into memory."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require_stopped(source):
    """Refuse a collector targeting this dataset, including relative output paths."""
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            arguments = [part.decode(errors='replace')
                         for part in (process / 'cmdline').read_bytes().split(b'\0') if part]
            if not any(Path(part).name in ('collect_dataset.py', 'collect_pretraining.py', 'dataset_workflow.py')
                       or part in ('av_rig_design.data_collection.workflow',
                                   'av_rig_design.data_collection.collector',
                                   'av_rig_design.dataset_workflow', 'av_rig_design.collect_dataset')
                       or (Path(part).name in ('workflow.py', 'collector.py')
                           and Path(part).parent.name == 'data_collection')
                       for part in arguments[1:]):
                continue
            working_directory = (process / 'cwd').resolve(strict=True)
            for index, argument in enumerate(arguments):
                output = (arguments[index + 1] if argument == '--output' and index + 1 < len(arguments)
                          else argument.partition('=')[2] if argument.startswith('--output=') else None)
                if output and (working_directory / output).resolve() == source:
                    raise RuntimeError(f'Collector PID {process.name} is using {source}')
        except (FileNotFoundError, ProcessLookupError):
            continue
    # Legacy collection has one root state; the portable workflow keeps one per split.
    states = [source / 'managed-recovery-state.json'] + [
        source / split / 'managed-recovery-state.json' for split in SPLITS]
    for path in states:
        if not path.exists():
            continue
        state = json.loads(path.read_text())
        if state.get('active_episode') is not None or state.get('blocked_reason'):
            raise RuntimeError('Unresolved managed collection episode or fatal state; inspect '
                               + str(path) + ' before staging')


@contextmanager
def paused_dataset(source):
    """Retain the existing collection lease without creating production metadata."""
    descriptor = None
    lock = source / '.collection.lock'
    try:
        if lock.exists():
            descriptor = os.open(lock, os.O_RDONLY)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Dataset writer lease is occupied') from error
        require_stopped(source)
        yield
        require_stopped(source)
    finally:
        if descriptor is not None:
            os.close(descriptor)


def copy_metadata(source, output, relative, records):
    """Copy only named provenance assets; no environments, runtime logs or weights."""
    original = source / relative
    if not original.is_file():
        return
    if original.is_symlink():
        raise ValueError(f'Provenance symlinks are not publication inputs: {original}')
    destination = output / 'provenance' / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('xb') as stream:
        stream.write(original.read_bytes())
    records.append(dict(original_path=str(original), published_path=str(destination.relative_to(output)),
                        sha256=checksum(destination), bytes=destination.stat().st_size))


def prepare_release(source, output, card, snapshot_label, evidence=()):
    """Verify each admitted NPZ once and prepare a fresh, non-overwriting tree."""
    source, output, card = Path(source).resolve(), Path(output).absolute(), Path(card).resolve()
    if not source.is_dir() or not card.is_file():
        raise ValueError('Require an existing source dataset and reviewed dataset card')
    if not snapshot_label.strip():
        raise ValueError('Require an explicit versioned snapshot label')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source):
        raise ValueError('Upload staging must be outside the source dataset')
    evidence = [Path(path).resolve() for path in evidence]
    if len({path.name for path in evidence}) != len(evidence):
        raise ValueError('Evidence filenames must be distinct')
    if any(not path.is_file() or path.suffix != '.json' for path in evidence):
        raise ValueError('Additional reviewed evidence must be existing JSON files')

    # Freeze manifest bytes first. The lease protects the native resumable writer.
    with paused_dataset(source):
        originals = {split: (source / split / 'manifest.json').read_bytes()
                     for split in SPLITS if (source / split / 'manifest.json').is_file()}
        if not originals or 'train' not in originals or 'val' not in originals:
            raise ValueError('Require separate training and validation manifests')
        output.mkdir(parents=True, exist_ok=False)
        incomplete = output / 'PREPARATION_INCOMPLETE'
        incomplete.write_text('Do not upload until release.json exists and this marker is gone.\n')
        shutil.copyfile(card, output / 'README.md')
        manifest_records, samples, metadata = {}, [], []
        seen_ids = set()
        for split, raw in originals.items():
            manifest = json.loads(raw)
            if manifest.get('split') != split or manifest.get('status') not in ('collecting', 'complete'):
                raise ValueError(f'Invalid admitted manifest: {split}')
            if manifest.get('format_version') not in (1, 2) or not manifest.get('samples'):
                raise ValueError(f'Unsupported or empty manifest: {split}')
            original_manifest = output / 'provenance/original_manifests' / f'{split}.json'
            original_manifest.parent.mkdir(parents=True, exist_ok=True)
            original_manifest.write_bytes(raw)
            for number, entry in enumerate(manifest['samples']):
                identifier = entry['sample_id']
                if (not isinstance(identifier, str) or Path(identifier).name != identifier
                        or identifier in seen_ids or entry.get('split') != split):
                    raise ValueError(f'Invalid or repeated sample identity: {identifier}')
                seen_ids.add(identifier)
                original = source / split / entry['path']
                if original.is_symlink() or not original.resolve().is_relative_to(source / split):
                    raise ValueError(f'Sample path escapes its source split: {original}')
                before = original.stat()
                digest = checksum(original)
                after = original.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f'Sample changed while hashing: {identifier}')
                if digest != entry['sha256']:
                    raise ValueError(f'Sample checksum differs from manifest: {identifier}')
                relative = Path('samples') / f'shard_{number // 1000:03d}' / (identifier + '.npz')
                destination = output / split / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Fail on cross-filesystem staging; never silently duplicate the dataset.
                os.link(original, destination)
                if destination.stat().st_ino != after.st_ino:
                    raise RuntimeError(f'Hardlink identity check failed: {identifier}')
                samples.append(dict(sample_id=identifier, split=split, original_path=str(original),
                                    original_relative_path=entry['path'], published_path=str(Path(split) / relative),
                                    sha256=digest, bytes=after.st_size))
                entry['path'] = str(relative)
                if (number + 1) % 1000 == 0:
                    print(f'{split}: {number + 1}/{len(manifest["samples"])} verified and linked', flush=True)
            staged = output / split / 'manifest.json'
            write_json(staged, manifest)
            manifest_records[split] = dict(samples=len(manifest['samples']), status=manifest['status'],
                target_samples=manifest.get('target_samples'), original_sha256=hashlib.sha256(raw).hexdigest(),
                published_sha256=checksum(staged), published_path=str(staged.relative_to(output)))
            copy_metadata(source, output, Path(split) / 'verification.json', metadata)

        # Include configuration, frozen catalogs/reviews and collection-time source only.
        for relative in METADATA_FILES:
            copy_metadata(source, output, Path(relative), metadata)
        for folder, suffixes in [('catalogs', {'.json'}), ('reviews', {'.json', '.npy', '.png'})]:
            for path in sorted((source / folder).rglob('*')):
                if path.is_file() and path.suffix in suffixes:
                    copy_metadata(source, output, path.relative_to(source), metadata)
        for path in sorted((source / 'source-snapshot').rglob('*')):
            relative = path.relative_to(source)
            if path.is_file() and (path.name == 'inventory.json'
                    or ('files' in relative.parts and path.suffix in {'.py', '.yaml', '.txt', '.md'})):
                copy_metadata(source, output, relative, metadata)
        for path in evidence:
            destination = output / 'provenance/evidence' / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            metadata.append(dict(original_path=str(path), published_path=str(destination.relative_to(output)),
                                 sha256=checksum(destination), bytes=destination.stat().st_size))
        for split, raw in originals.items():
            if (source / split / 'manifest.json').read_bytes() != raw:
                raise RuntimeError(f'Source manifest changed: {split}')
        require_stopped(source)
        write_json(output / 'release.json', dict(format_version=1,
            snapshot_label=snapshot_label, created_utc=datetime.now(timezone.utc).isoformat(),
            source_dataset=str(source), manifests=manifest_records, samples=samples, metadata=metadata,
            preview_snapshot=any(record['status'] != 'complete'
                                 or record['samples'] != record['target_samples']
                                 for record in manifest_records.values()),
            card_sha256=checksum(output / 'README.md'), total_samples=len(samples),
            total_sample_bytes=sum(item['bytes'] for item in samples), payload_storage='hardlink',
            collector_resume_supported=False,
            warning='Never edit or chmod staged NPZ files: hardlinks share original dataset inodes.',
            verification_scope='All admitted NPZ checksums; existing raw geometry evidence is preserved, not rerun.',
            upload_performed=False))
    # Leave the warning marker behind if any final writer/manifest check failed.
    incomplete.unlink()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--card', required=True, type=Path)
    parser.add_argument('--snapshot-label', required=True)
    parser.add_argument('--evidence', action='append', default=[], type=Path,
                        help='Additional reviewed JSON verification report; repeat as needed')
    args = parser.parse_args()
    output = prepare_release(args.source, args.output, args.card, args.snapshot_label, args.evidence)
    print(json.dumps(dict(status='prepared_for_manual_upload_only', output=str(output))))


if __name__ == '__main__':
    main()
