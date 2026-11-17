"""Create or resume all three dataset splits using the existing managed collector."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
from types import SimpleNamespace

import yaml

from av_rig_design.data_collection import collector


SOURCE = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = SOURCE / 'configs/multitask_dataset.yaml'
DEFAULT_OUTPUT = SOURCE.parent / 'datasets/ec518_multitask'
DEFAULT_REFERENCE = SOURCE / 'configs/multitask_reference'
STATE_NAME = 'managed-recovery-state.json'


def read_json(path):
    return json.loads(Path(path).read_text())


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def checked_asset(root, relative):
    """Keep configuration paths inside their package, including symlink resolution."""
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts:
        raise ValueError('Reference asset path must be relative and contained')
    path = root / relative
    if path.is_symlink() or root.resolve() not in path.resolve().parents:
        raise ValueError('Reference assets cannot escape their directory')
    return path


def validate_assets(root, index):
    """Check immutable configuration bytes before consulting scoped lane approval."""
    if index.get('schema_version') != 1 or index.get('carla_version') != '0.9.15':
        raise ValueError('Require the reviewed CARLA 0.9.15 reference configuration')
    files = index.get('files', {})
    if not isinstance(files, dict) or not files:
        raise ValueError('Reference configuration has no checksum inventory')
    required = {'reference_plan.json'}
    for relative, digest in files.items():
        path = checked_asset(root, relative)
        if not path.is_file() or collector.checksum(path) != digest:
            raise ValueError('Missing or changed reference asset: ' + str(path))
    reference_plan = read_json(root / 'reference_plan.json')
    for split in collector.SPLITS:
        catalog_path = f'catalogs/{split}.json'
        review_path = f'reviews/{split}/review.json'
        required.update((catalog_path, review_path))
        catalog, review = read_json(root / catalog_path), read_json(root / review_path)
        if (catalog.get('split') != split or catalog.get('server_version') != '0.9.15'
                or catalog.get('map_name') != reference_plan['splits'][split]['map_name']):
            raise ValueError('Reference catalog has the wrong split or CARLA version')
        for entry in review['approaches'].values():
            relative = str(Path(review_path).parent / entry['path'])
            checked_asset(root, relative)
            required.add(relative)
        collector.lane_review_masks(root / review_path, catalog)
    if set(files) != required:
        raise ValueError('Reference checksum inventory differs from its runtime assets')


def check_reference_geometry(plan, reference_plan):
    """Reuse approvals only for the same camera/grid/teacher/scene/map contracts."""
    for key in ('bev', 'camera', 'paint_teacher', 'scene', 'vehicle_label_scope', 'static_vehicle_classes'):
        if plan[key] != reference_plan[key]:
            raise ValueError('Reference approval does not cover changed ' + key)
    for split in collector.SPLITS:
        if plan['splits'][split]['map_name'] != reference_plan['splits'][split]['map_name']:
            raise ValueError('Reference approval does not cover a different map')


def load_reference(plan, reference_dir=DEFAULT_REFERENCE):
    """Validate portable approved assets; actual live map equality is still mandatory."""
    reference_dir = Path(reference_dir)
    index = read_json(reference_dir / 'reference.json')
    validate_assets(reference_dir, index)
    check_reference_geometry(plan, read_json(reference_dir / 'reference_plan.json'))
    return index


def validate_endpoint(plan):
    if plan['host'] not in ('127.0.0.1', 'localhost'):
        raise ValueError('Managed collection owns a local CARLA server; use a loopback host')
    if type(plan['port']) is not int or not 1 <= plan['port'] <= 65533:
        raise ValueError('RPC port must leave room for the two adjacent CARLA ports')


@contextmanager
def new_dataset(root, plan, reference_dir=DEFAULT_REFERENCE):
    """Publish a complete empty dataset atomically, holding its lease through capture.

    An interrupted bootstrap never exposes half-installed manifests as a dataset.
    Existing nonempty directories and symlinks are never replaced.
    """
    root, reference_dir = Path(root).absolute(), Path(reference_dir)
    validate_endpoint(plan)
    index = load_reference(plan, reference_dir)
    if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
        raise FileExistsError('New collection requires an absent or empty output directory; use --resume')
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + root.name + '-initializing-', dir=root.parent) as folder:
        staging = Path(folder)
        with collector.writer_lease(staging) as lease_fd:
            # Install configuration only; there are no dataset payloads in the package.
            for relative in index['files']:
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(checked_asset(reference_dir, relative), destination)
            shutil.copyfile(reference_dir / 'reference.json', staging / 'collection-reference.json')
            collector.write_json(staging / 'generation_config.json', plan)
            (staging / 'generation_config.yaml').write_text(yaml.safe_dump(plan, sort_keys=False))
            for split in collector.SPLITS:
                catalog = read_json(staging / 'catalogs' / (split + '.json'))
                _, review_hash = collector.lane_review_masks(staging / 'reviews' / split / 'review.json', catalog)
                collector.open_manifest(staging, plan, split, catalog, False, review_hash)
                state = collector.initial_recovery_state(plan, split, catalog, review_hash)
                collector.write_json(staging / split / STATE_NAME, state)
            collector.write_json(staging / 'dataset-workflow.json', dict(schema_version=1,
                status='ready', config_sha256=collector.content_hash(plan),
                reference_sha256=collector.checksum(staging / 'collection-reference.json')))
            if root.is_symlink() or (root.exists() and (not root.is_dir() or any(root.iterdir()))):
                raise FileExistsError('Output became occupied during initialization; nothing replaced')
            # rename fails if another creator has populated the output in the meantime.
            staging.rename(root)
            yield lease_fd


def load_saved_plan(root):
    """Resume the saved effective plan, never today's source defaults."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError('Resume requires an existing non-symlink dataset directory')
    plan = collector.load_dataset_plan(root / 'generation_config.yaml')
    if read_json(root / 'generation_config.json') != plan:
        raise ValueError('Saved JSON/YAML generation configurations disagree')
    validate_endpoint(plan)
    return plan


def recovery_state_path(root, split):
    """Preserve a legacy split budget; never silently create a replacement for it."""
    root = Path(root)
    legacy, separate = root / STATE_NAME, root / split / STATE_NAME
    if legacy.exists():
        legacy_split = read_json(legacy).get('policy', {}).get('split')
        if legacy_split not in collector.SPLITS:
            raise ValueError('Legacy recovery state has no recognized split')
        if legacy_split == split:
            if separate.exists():
                raise ValueError('Duplicate legacy and per-split recovery states; inspect without resetting')
            return legacy
    return separate


def validate_resume(root, plan, require_recoverable=True):
    """Read-only readiness/policy validation; managed_collect owns payload recovery."""
    root = Path(root)
    if load_saved_plan(root) != plan:
        raise ValueError('Resume configuration differs from the saved dataset')
    marker = root / 'dataset-workflow.json'
    if marker.exists():
        saved = read_json(marker)
        if (saved.get('schema_version') != 1 or saved.get('status') != 'ready'
                or saved.get('config_sha256') != collector.content_hash(plan)
                or saved.get('reference_sha256') != collector.checksum(root / 'collection-reference.json')):
            raise ValueError('Dataset initialization is incomplete or its identity changed')
        validate_assets(root, read_json(root / 'collection-reference.json'))
        check_reference_geometry(plan, read_json(root / 'reference_plan.json'))
    for split in collector.SPLITS:
        catalog = read_json(root / 'catalogs' / (split + '.json'))
        _, review_hash = collector.lane_review_masks(root / 'reviews' / split / 'review.json', catalog)
        manifest = read_json(root / split / 'manifest.json')
        expected = dict(format_version=2, task='ec518_multitask', split=split, pilot=False,
            config_sha256=collector.content_hash(plan), catalog_sha256=collector.content_hash(catalog),
            lane_review_sha256=review_hash, target_samples=plan['splits'][split]['target_samples'],
            vehicle_label_scope=plan['vehicle_label_scope'])
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError('Saved manifest configuration/catalog/review differs: ' + split)
        state_path = recovery_state_path(root, split)
        if marker.exists() and not state_path.is_file():
            raise ValueError('Missing saved recovery state; do not reset its budget: ' + split)
        if state_path.exists():
            state = read_json(state_path)
            policy = collector.initial_recovery_state(plan, split, catalog, review_hash)['policy']
            if state.get('policy') != policy:
                raise ValueError('Saved recovery policy changed: ' + split)
            if state.get('active_episode') is not None or (require_recoverable and state.get('blocked_reason')):
                raise RuntimeError('Unresolved recovery episode/failure; inspect saved state: ' + str(state_path))
            if require_recoverable and (state['total_native_failures'] >= 5
                    or any(value > 2 for value in state['per_index'].values())):
                raise RuntimeError('Saved native retry budget exhausted: ' + str(state_path))


def progress(root, plan):
    """Report admitted scenes and views without claiming a collecting manifest is live."""
    splits = {}
    for split in collector.SPLITS:
        manifest = read_json(root / split / 'manifest.json')
        count = len(manifest['samples'])
        state_path = recovery_state_path(root, split)
        state = read_json(state_path) if state_path.exists() else None
        splits[split] = dict(samples=count, target=plan['splits'][split]['target_samples'],
            rgb_images=sum(row['camera_count'] for row in manifest['samples']),
            next_sample_id=f'{split}-{count:07d}' if count < manifest['target_samples'] else None,
            manifest_status=manifest['status'], recovery=state)
    return dict(output=str(root), splits=splits,
                note='Manifest counts may lag committed NPZ files; resume validates/adopts them before capture.')


def run_collection(args, plan, root, lease_fd):
    """Run splits serially through the unchanged server/worker/recovery owner."""
    carla_root = Path(args.carla_root).resolve()
    binary = carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    runtime_checked = False
    for split in collector.SPLITS:
        validate_resume(root, plan)
        manifest = read_json(root / split / 'manifest.json')
        if len(manifest['samples']) == manifest['target_samples']:
            # Completion must not bypass the existing checksum/identity/prefix gate.
            catalog = read_json(root / 'catalogs' / (split + '.json'))
            _, review_hash = collector.lane_review_masks(root / 'reviews' / split / 'review.json', catalog)
            collector.open_manifest(root, plan, split, catalog, False, review_hash)
            emit('split_already_complete', split=split, samples=len(manifest['samples']))
            continue
        if not runtime_checked:
            if not binary.is_file() or not os.access(binary, os.X_OK):
                raise ValueError('Set --carla-root or EC518_CARLA_ROOT to an installed CARLA 0.9.15 directory')
            if args.gdb and shutil.which('gdb') is None:
                raise ValueError('--gdb requires an installed GDB and matching CARLA debug symbols')
            # Process-local core policy matches the supported shell launcher.
            _, hard = resource.getrlimit(resource.RLIMIT_CORE)
            resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
            runtime_checked = True
        logs = root / 'collection-logs' / (split + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        emit('split_started', split=split, samples=len(manifest['samples']),
             target=manifest['target_samples'], logs=str(logs))
        worker_args = SimpleNamespace(pilot=False, catalog=False, approach_ids=None,
            managed_batch_size=args.batch_size, managed_retries=2, managed_log_dir=logs,
            split=split, config=root / 'generation_config.yaml',
            review=root / 'reviews' / split / 'review.json', managed_gdb=args.gdb,
            managed_server=carla_root, limit=plan['splits'][split]['target_samples'])
        result = collector.managed_collect(worker_args, plan, root, lease_fd,
                                         state_path=recovery_state_path(root, split))
        if result['samples'] != plan['splits'][split]['target_samples']:
            raise RuntimeError('Managed split ended before its target: ' + split)
        emit('split_completed', **result)
    emit('collection_complete', **progress(root, plan))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    for option, help_text in [('new', 'Initialize an absent/empty output and collect all splits'),
            ('resume', 'Continue the saved plan without replacing any admitted sample'),
            ('status', 'Read manifest progress without connecting to CARLA'),
            ('verify', 'Run the existing offline verifier for every split')]:
        action.add_argument('--' + option, action='store_true', help=help_text)
    parser.add_argument('--config', type=Path, help='New plan (default: bundled YAML); resume requires saved equality')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Canonical raw dataset root (default: %(default)s)')
    parser.add_argument('--carla-root', type=Path,
                        default=Path(os.environ.get('EC518_CARLA_ROOT', SOURCE.parent / 'assets/carla/0.9.15')))
    parser.add_argument('--port', type=int, help='New RPC port; saved and immutable on resume')
    parser.add_argument('--batch-size', type=int, default=500, help='1..500 captures per owned server')
    parser.add_argument('--gdb', action='store_true', help='Record native SIGSEGV stacks using installed GDB')
    parser.add_argument('--initialize-only', action='store_true', help='Initialize/validate without any CARLA connection')
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 500:
        parser.error('--batch-size must be between 1 and 500')
    if args.initialize_only and not (args.new or args.resume):
        parser.error('--initialize-only applies to --new or --resume')
    root = args.output.absolute()
    try:
        if args.new:
            plan = collector.load_dataset_plan(args.config or DEFAULT_CONFIG)
            if args.port is not None:
                plan['port'] = args.port
            with new_dataset(root, plan) as lease_fd:
                emit('initialized', **progress(root, plan))
                if not args.initialize_only:
                    run_collection(args, plan, root, lease_fd)
        else:
            plan = load_saved_plan(root)
            if args.config is not None and collector.load_dataset_plan(args.config) != plan:
                raise ValueError('--config differs from the saved generation plan')
            if args.port is not None and args.port != plan['port']:
                raise ValueError('--port differs from the saved generation plan')
            if args.status:
                emit('progress', **progress(root, plan))
                return 0
            with collector.writer_lease(root) as lease_fd:
                validate_resume(root, plan, require_recoverable=not args.verify)
                if args.verify:
                    complete = True
                    for split in collector.SPLITS:
                        report = root / split / 'verification.json'
                        if report.exists():
                            backup = report.with_name('verification-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
                            shutil.copyfile(report, backup)
                        result = collector.verify_split(root, split)
                        emit('verified', **result)
                        complete = complete and result['complete']
                    if not complete:
                        emit('incomplete_dataset', output=str(root))
                        return 1
                elif args.initialize_only:
                    emit('resume_validated', **progress(root, plan))
                else:
                    run_collection(args, plan, root, lease_fd)
        return 0
    except KeyboardInterrupt:
        emit('interrupted', output=str(root), instruction='Inspect saved state, then use --resume; never reset counters.')
        return 130
    except Exception as error:
        print(json.dumps(dict(event='failed', output=str(root), error=repr(error),
            instruction='Preserve all files and inspect collection-logs/recovery state before resuming.')), file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
