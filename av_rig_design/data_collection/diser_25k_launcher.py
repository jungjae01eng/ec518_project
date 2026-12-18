"""Desktop launcher for the randomized six-camera TRAIN collection."""
import argparse
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from zoneinfo import ZoneInfo

from av_rig_design.data_collection import diser_dataset as native
from av_rig_design.data_collection.diser_25k_review import review_records


REPO = native.AV_ROOT.parent
CONFIG = native.AV_ROOT / 'configs/diser_random_six_collection_v2.yaml'
ADDITIONAL_CONFIG = native.AV_ROOT / 'configs/diser_random_six_additional5k_v2.yaml'
ADDITIONAL_PROTOCOL_SHA = '3f1d4bb137fcab96127c0290750b59c7aa90751dc3832048c679e24f4ecd6b3a'
ADDITIONAL_SESSION = 'ec518-diser-random-5k'
# The catalog receipt remains readable. New collection uses the separately validated protocol.
PREVIOUS_RANDOM_SHA = 'ae9137f7238529ed2a6ebae7942048f19a79b44e46a251ea26feaca395e54c45'
CATALOG_SHA = '9d21ebcc6d683c1f16473c9a6dee7476294b79349cf241f5e56427657f9be4bf'
PROTOCOL_SHA = '9316fff8db0d904ba65e4f28960156eafa0a1199dcb4c561f9929ba1685598c4'
SESSION = 'ec518-diser-random-25k'
MODULE = 'av_rig_design.data_collection.diser_25k_launcher'
GATE, TARGET = 500, 25_000
GIB = 1024 ** 3
PILOT_BYTES_PER_RECORD = 13_500_000  # Rounded up from 16 one-frame trials, including receipts and directories.
RESERVE = 8 * GIB
CRASH_RETRIES = 3
HOURLY_RETRIES = 6
RETRY_DELAY = 60


def crash_episode(root, previous, error):
    """Require an active-capture SIGSEGV from this attempt, not a teardown fault."""
    if not any(message in str(error) for message in
               ('No RGB callback', 'time-out of', 'Owned CARLA')):
        return None
    episodes = set((root / 'server-episodes').glob('*')) - previous
    if len(episodes) != 1:
        return None
    episode = episodes.pop()
    try:
        stop = native.read_json(episode / 'stop-request.json')
        ended = native.read_json(episode / 'server-exit.json')
        if (stop['native_healthy_before_stop'] is False
                and ended['returncode'] == -signal.SIGSEGV
                and ended['native_identity_after'] is None
                and native.read_json(episode / 'exit.json')['returncode'] == -signal.SIGSEGV):
            return episode
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def retry_available(history, count, now):
    retries = [event for event in history['failures'] if event['retry']]
    return (sum(event['committed'] >= count for event in retries) < CRASH_RETRIES
            and sum(now - event['time'] < 3600 for event in retries) < HOURLY_RETRIES)


def worker_command(args, mode):
    command = [sys.executable, '-B', '-u', '-m', MODULE, mode, '--output', str(args.output),
               '--server-root', str(args.server_root), '--port', str(args.port), '--tm-port', str(args.tm_port)]
    config = getattr(args, 'config', CONFIG)
    if config != CONFIG:
        command.extend(['--config', str(config)])
    if args.approve_500:
        command.append('--approve-500')
    return command


def single_attempt(args, spec, steps):
    previous = set((args.output / 'server-episodes').glob('*'))
    try:
        run_worker(args, spec, steps)
    except (RuntimeError, TimeoutError) as error:
        episode = crash_episode(args.output, previous, error)
        if episode is None:
            raise
        token = getattr(args, 'attempt_token', None)
        if token is not None:
            path = args.output / 'launcher' / f'retry-decision-{token}.json'
            if path.exists():
                raise ValueError('Refusing to overwrite a previous retry decision.')
            # Flush the verified decision before native destructors can abort interpreter shutdown.
            native.save_json(path, retry_decision(args.output, token, os.getpid(),
                                                 native.content_hash(spec), episode, str(error)))
        print(f'Capture stopped after CARLA SIGSEGV: {error}', flush=True)
        return 75
    return 0


def retry_decision(root, token, pid, config_hash, episode, error):
    return dict(version=1, attempt_token=token, worker_pid=pid, output=str(root),
                config_sha256=config_hash, episode=episode.name, error=error,
                evidence={name: native.checksum(episode / name) for name in
                          ('stop-request.json', 'server-exit.json', 'exit.json')})


def invoke_worker(args):
    # Process exit releases native Traffic Manager listeners that survive a CARLA crash.
    token = uuid.uuid4().hex
    previous = set((args.output / 'server-episodes').glob('*'))
    config_hash = native.content_hash(native.read_json(args.output / 'protocol.json'))
    command = worker_command(args, 'attempt') + ['--attempt-token', token]
    process = subprocess.Popen(command, cwd=REPO, start_new_session=True)
    try:
        result = process.wait()
    except BaseException:
        if process.poll() is None:
            process.terminate()  # The child's handler unwinds the owned CARLA context.
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f'Worker PID {process.pid} did not stop within 60s. '
                                   'No replacement started; inspect the remaining owner.') from error
        raise
    if result in (75, -signal.SIGABRT):
        path = args.output / 'launcher' / f'retry-decision-{token}.json'
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError('Missing retry decision')
            decision = native.read_json(path)
            episode = crash_episode(args.output, previous, RuntimeError(decision['error']))
            if episode is None or decision != retry_decision(
                    args.output, token, process.pid, config_hash, episode, decision['error']):
                raise ValueError('Retry decision or native evidence differs')
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f'Worker exited with status {result}; unverified retry decision. '
                             'Automatic restart refused.') from error
        raise RuntimeError(f'Owned CARLA crashed during capture; worker exit {result}. Decision: {path}')
    if result:
        raise ValueError(f'Worker exited with status {result}; automatic restart refused.')


def run_with_recovery(args, spec, steps):
    """Retry confirmed native crashes while retaining the worker's admission contract."""
    root = args.output
    history_path = root / 'launcher/crash-recovery.json'
    # Keep a separate supervisor lease during backoff; the native worker owns each write lease.
    with (root / 'launcher/recovery.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('A collection recovery supervisor is already active.') from error
        history = (native.read_json(history_path) if history_path.exists() else
                   dict(version=1, config_sha256=native.content_hash(spec), failures=[]))
        if history.get('version') != 1 or history.get('config_sha256') != native.content_hash(spec):
            raise ValueError('Crash recovery history does not match this protocol.')
        # Fail closed on damaged history. Never silently reset spent retry reservations.
        for event in history['failures']:
            if (type(event['retry']) is not bool or type(event['committed']) is not int
                    or not isinstance(event['time'], (int, float)) or not math.isfinite(event['time'])):
                raise ValueError('Invalid crash recovery history.')
        count = len(read_dataset(root, spec, steps)['samples'])
        if count < train_target(spec) and not retry_available(history, count, time.time()):
            raise RuntimeError('CARLA retry limit reached. Preserved history requires review before resuming.')
        while True:
            previous = set((root / 'server-episodes').glob('*'))
            try:
                invoke_worker(args)
                return
            except RuntimeError as error:
                episode = crash_episode(root, previous, error)
                if episode is None:
                    raise
                # Reconcile a fully published trial under the existing lease and recheck all hashes.
                with native.writer_lease(root):
                    read_dataset(root, spec, steps)
                    count = len(native.recover_split(root, spec, 'train', steps)['samples'])
                now = time.time()
                retry = retry_available(history, count, now)
                history['failures'].append(dict(episode=episode.name, time=now, committed=count,
                                                error=str(error), retry=retry))
                native.save_json(history_path, history)
                if not retry:
                    raise RuntimeError('CARLA retry limit reached. Collection remains stopped.') from error
            # The retry reservation is already durable, and the old attempt has exited.
            print(f'CARLA SIGSEGV in {episode.name}. Verified {count} records. '
                  f'Retrying through native recovery in {RETRY_DELAY}s.', flush=True)
            time.sleep(RETRY_DELAY)
            check_host(args.server_root, args.port, args.tm_port)
            check_disk(root, read_dataset(root, spec, steps)['samples'], train_target(spec), train_target(spec))


def train_target(spec):
    return len(native.plan_steps(spec['plan'])) * spec['plan']['splits']['train']['trials']


def collection_session(config):
    return ADDITIONAL_SESSION if config == ADDITIONAL_CONFIG else SESSION


def checked_protocol(config=CONFIG):
    expected = {CONFIG: PROTOCOL_SHA, ADDITIONAL_CONFIG: ADDITIONAL_PROTOCOL_SHA}
    if config not in expected:
        raise ValueError('Use the pinned original25k or additional5k collection configuration')
    plan, steps = native.load_plan(config)
    spec = native.protocol(plan, auxiliary=True)
    if native.content_hash(spec) != expected[config]:
        raise ValueError(f'Production plan, camera calibration, or collection sources differ from the validated protocol: {config}')
    return spec, steps


def session_active(session=SESSION):
    result = subprocess.run(['tmux', '-L', 'default', 'has-session', '-t', '=' + session], capture_output=True, text=True)
    if result.returncode and not any(msg in result.stderr.lower() for msg in
                                      ('no server running', 'no such file', "can't find session")):
        raise RuntimeError(f'Cannot inspect tmux: {result.stderr.strip()}')
    return result.returncode == 0


def check_host(server, port, tm_port, parent_pid=None):
    from importlib.metadata import version
    import carla  # Confirm that the native Python binding can load without opening a client.
    if version('carla') != '0.9.15' or not hasattr(carla.MapLayer, 'All'):
        raise ValueError('Use the verified CARLA 0.9.15 environment.')
    if not os.access(server / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping', os.X_OK):
        raise ValueError(f'CARLA executable missing. Set CARLA_ROOT to the 0.9.15 installation: {server}')
    if not (server / 'CarlaUE4/Content/Carla/Maps/Town03_Opt.umap').is_file():
        raise ValueError(f'Missing Town03_Opt in the desktop CARLA installation: {server}')
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit() and int(proc.name) != os.getpid():
            try:
                name = (proc / 'comm').read_text().strip()
                if name.startswith('CarlaUE4'):
                    raise RuntimeError(f'Existing CARLA process PID {proc.name}. Leave its owner in control.')
                if name.startswith('python'):
                    argv = (proc / 'cmdline').read_bytes().split(b'\0')
                    if int(proc.name) == parent_pid and MODULE.encode() in argv and b'worker' in argv:
                        continue  # This attempt's supervisor owns the separate recovery lease.
                    modules = {b'av_rig_design.data_collection.diser_dataset', b'av_rig_design.data_collection.collector',
                               b'av_rig_design.data_collection.workflow'}
                    writing = {b'--new', b'--resume', b'--managed-server', b'--managed-worker-fd'}
                    if ((modules.intersection(argv) and writing.intersection(argv))
                            or (b'av_rig_design.data_collection.collector' in argv and b'--output' in argv
                                and b'--verify' not in argv)
                            or (MODULE.encode() in argv and {b'worker', b'attempt'}.intersection(argv))):
                        raise RuntimeError(f'Existing Python collector PID {proc.name}. Leave its owner in control.')
            except (FileNotFoundError, ProcessLookupError):
                pass
    if not (1024 <= port <= 65533 and 1024 <= tm_port <= 65535) or tm_port in range(port, port + 3):
        raise ValueError('Use three consecutive CARLA ports and a separate Traffic Manager port.')
    for number in (port, port + 1, port + 2, tm_port):
        with socket.socket() as sock:
            if number != tm_port:
                # Match native startup after a closed CARLA socket enters TIME_WAIT.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(('127.0.0.1', number))
            except OSError as error:
                raise RuntimeError(f'Cannot reserve local port {number}: {error}') from error


def check_disk(root, rows, endpoint, target=None):
    """Size the next phase from the pilot and up to 100 recent records on this filesystem."""
    target = TARGET if target is None else target
    recent = rows[-100:]
    paths = [root / 'train' / row['path'] for row in recent]
    observed = sum(path.stat().st_size for path in paths)
    for trial in {path.parent for path in paths}:
        observed += (trial / 'trial.json').stat().st_size + trial.stat().st_size
    per_record = math.ceil(1.15 * max(PILOT_BYTES_PER_RECORD, observed / max(1, len(recent))))
    free = shutil.disk_usage(root if root.is_dir() else root.parent).free
    needed = (endpoint - len(rows)) * per_record + RESERVE
    full = (target - len(rows)) * per_record + RESERVE
    phase = f'To {endpoint:,}: {needed / GIB:.1f} GiB. ' if endpoint != target else ''
    print(f'Disk: {free / GIB:.1f} GiB free. {phase}'
          f'To {target:,}: {full / GIB:.1f} GiB (15% margin and 8 GiB reserve).', flush=True)
    if free < needed:
        raise RuntimeError('Insufficient disk space for the next collection phase.')
    return per_record


def read_dataset(root, spec, steps):
    if (native.read_json(root / 'protocol.json') != spec or not (root / 'launcher').is_dir()
            or (root / 'launcher').is_symlink()):
        raise ValueError(f'Resume requires the dataset created by this launcher and its original protocol: {root}')
    path = root / 'train/manifest.json'
    base = native.split_manifest(spec, 'train', steps)
    manifest = native.read_json(path) if path.exists() else base
    if any(manifest.get(key) != value for key, value in base.items() if key not in ('samples', 'status')):
        raise ValueError(f'Unexpected TRAIN manifest: {path}')
    return manifest


def check_idle_writer(root):
    lock = root / '.collection.lock'
    if lock.exists():
        with lock.open('rb') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('This dataset already has an active writer.') from error


def read_review(root, manifest):
    report = native.read_json(root / 'launcher/review-500.json')
    if (report['reviewed_population_sha256'] != native.content_hash(manifest['samples'][:GATE])
            or report['dataset_config_sha256'] != manifest['config_sha256']
            or report['records_reviewed'] != GATE):
        raise ValueError('The saved 500-record review does not match this TRAIN cohort.')
    return report


def check_approval(root, manifest):
    path = root / 'launcher/approval-500.json'
    if not path.exists():
        return False
    report = read_review(root, manifest)
    approval = native.read_json(path)
    if (report['approval_blockers'] or not report['eligible_signals']
            or approval['review_sha256'] != native.checksum(root / 'launcher/review-500.json')
            or approval['reviewed_population_sha256'] != report['reviewed_population_sha256']):
        raise ValueError('Invalid approval for the first 500 records. Collection stays paused.')
    return True


def show_review(root, report):
    print(f"Annotation review: {report['eligible_signals']}/{GATE} eligible governing signals in "
          f"{report['eligible_trials']}/{report['independent_trials']} trials. "
          f"Eligible classes: {report['eligible_classes']}.", flush=True)
    print(f"Review file: {root / 'launcher/review-500.json'}", flush=True)
    if report.get('auxiliary_decode_failures', 0):
        print(f"Inspect the {report['auxiliary_decode_failures']} records with reported auxiliary failures "
              "and the recorded examples before approval.", flush=True)
    if report['approval_blockers']:
        print('Blocked: ' + ' | '.join(report['approval_blockers']), flush=True)


def completion_receipt(root):
    spec = native.read_json(root / 'protocol.json')
    return {'records': train_target(spec), 'config_sha256': native.content_hash(spec),
            'train_manifest_sha256': native.checksum(root / 'train/manifest.json')}


def review_gate(root, manifest, approve):
    """Recompute on approval so an edited summary cannot authorize collection."""
    report_path = root / 'launcher/review-500.json'
    if approve and not report_path.exists():
        raise ValueError('Run ordinary resume to prepare the review, then inspect it before approving.')
    report = review_records(root, manifest, count=GATE)
    if report_path.exists():
        if report != read_review(root, manifest):
            raise ValueError('Recomputed annotations differ from the saved 500-record review.')
    else:
        native.save_json(report_path, report)
    show_review(root, report)
    if not approve:
        print('Paused at 500. Inspect the report and representative NPZs before explicit approval.', flush=True)
        return False
    if report['approval_blockers'] or not report['eligible_signals']:
        raise ValueError('Annotation evidence blocks continuation. All 500 records stay in place.')
    native.save_json(root / 'launcher/approval-500.json', {
        'reviewed_population_sha256': report['reviewed_population_sha256'], 'review_sha256': native.checksum(report_path),
        'approved_at': datetime.now(ZoneInfo('America/New_York')).isoformat(),
    })
    return True


def run_worker(args, spec, steps):
    root = args.output
    plan = spec['plan']
    target = train_target(spec)
    # The native CLI's --trial-limit is relative. Establish our absolute stop only after
    # native crash recovery and keep the same lease through capture and publication.
    with native.writer_lease(root):
        read_dataset(root, spec, steps)
        if not (root / 'val/manifest.json').exists():  # Interrupted during empty split initialization.
            native.recover_split(root, spec, 'val', steps)
        manifest = native.recover_split(root, spec, 'train', steps)
        rows = manifest['samples']
        n = len(rows)
        continuous = plan_is_random(spec)
        approved = continuous or check_approval(root, manifest)
        if n > GATE and not approved:
            raise ValueError('TRAIN is beyond the 500-record stop without matching approval.')
        if args.approve_500 and (continuous or n != GATE):
            raise ValueError('Approval applies only at exactly 500 committed records.')
        if n == GATE and not approved and not review_gate(root, manifest, args.approve_500):
            return
        if n == target:
            native.save_json(root / 'launcher/verified-train.json', completion_receipt(root))
            print(f'Complete: {target:,} TRAIN records hash-verified.', flush=True)
            return
        endpoint = GATE if not continuous and n < GATE else target
        per_record = check_disk(root, rows, endpoint, target)
        check_host(args.server_root, args.port, args.tm_port,
                   parent_pid=os.getppid() if args.mode == 'attempt' else None)
        town = plan['splits']['train']['town']
        with native.owned_server(root, args.server_root, args.port, args.tm_port, town) as episode:
            with native.DiserCapture(port=args.port, tm_port=args.tm_port, map_name=town, reuse_world=True,
                                     traffic_cache_dir=episode, owned_episode=episode, **native.capture_options(plan)) as capture:
                while len(rows) < endpoint:
                    if shutil.disk_usage(root).free < RESERVE + len(steps) * per_record:
                        raise RuntimeError('Low disk space. Stopped at a committed trial boundary.')
                    native.collect_trials(root, spec, 'train', steps, manifest, capture, limit=1)
        print('CARLA released. Verifying every committed TRAIN file.', flush=True)
        verified = native.recover_split(root, spec, 'train', steps, verify_only=True)
        if not continuous and endpoint == GATE:
            review_gate(root, verified, approve=False)
        else:
            native.save_json(root / 'launcher/verified-train.json', completion_receipt(root))
            print(f'Complete: {target:,} TRAIN records hash-verified.', flush=True)


def status(root):
    print(f'Dataset: {root}')
    if not root.exists():
        print('Collection has not started.')
        return
    spec = native.read_json(root / 'protocol.json')
    digest = native.content_hash(spec)
    if digest not in (PROTOCOL_SHA, ADDITIONAL_PROTOCOL_SHA, PREVIOUS_RANDOM_SHA, CATALOG_SHA):
        raise ValueError('This is a different dataset protocol.')
    if digest in (PROTOCOL_SHA, ADDITIONAL_PROTOCOL_SHA):
        session = ADDITIONAL_SESSION if digest == ADDITIONAL_PROTOCOL_SHA else SESSION
        print(f'Host tmux session {session}: {"active" if session_active(session) else "inactive"}')
    else:
        print('Historical acquisition protocol. Status and saved verification are available.')
    steps = native.plan_steps(spec['plan'])
    manifest = read_dataset(root, spec, steps)
    if not (root / 'train/manifest.json').is_file():
        print('TRAIN manifest unavailable. Use resume to reconcile the published trials.')
        return
    n = len(manifest['samples'])
    target = train_target(spec)
    print(f'Committed TRAIN: {n:,}/{target:,}. Remaining: {target - n:,}.')
    if n < target:
        next_index = spec['plan']['splits']['train'].get('sample_index_offset', 0) + n
        print(f'Next manifest ID: train-{next_index:07d}. Native recovery checks published trials before drawing.')
    if (root / 'launcher/review-500.json').exists():
        show_review(root, read_review(root, manifest))
    if not plan_is_random(spec) and n >= GATE:
        print('500-record approval: ' + ('recorded' if check_approval(root, manifest) else 'pending'))
    if n == target:
        path = root / 'launcher/verified-train.json'
        verified = path.exists() and native.read_json(path) == completion_receipt(root)
        print('Final native verification: ' + ('recorded' if verified else 'pending'))
    logs = sorted((root / 'launcher').glob('attempt-*.log'), key=lambda p: p.stat().st_mtime_ns)
    if logs:
        print(f'Latest log: {logs[-1]}')
    history_path = root / 'launcher/crash-recovery.json'
    if history_path.exists():
        failures = native.read_json(history_path)['failures']
        print(f'Automatic recovery: {len(failures)} recorded crashes, '
              f"{sum(event['retry'] for event in failures)} reserved retries. History: {history_path}")


def start_session(log_path, command, session=SESSION):
    # tmux executes this argument vector directly. Only the constant tee pipeline is shell code.
    subprocess.run(['tmux', '-L', 'default', 'new-session', '-d', '-s', session, '-c', str(REPO),
                    'bash', '-c', 'set -o pipefail; log=$1; shift; "$@" 2>&1 | tee -ai -- "$log"',
                    'diser-25k', str(log_path), *command], check=True)


def plan_is_random(spec):
    return spec['plan'].get('camera_rig') == native.PAPER_RIG


def prepared_empty(root, spec, steps):
    receipt = root / 'launcher/prepared.json'
    if not receipt.is_file() or native.read_json(receipt) != {'config_sha256': native.content_hash(spec)}:
        return False
    if any((root / 'launcher').glob('attempt-*.log')):
        return False
    read_dataset(root, spec, steps)
    return all(not native.recover_split(root, spec, split, steps, verify_only=True)['samples']
               for split in spec['plan']['splits'])


def launch(args, spec, steps):
    root = args.output
    config = getattr(args, 'config', CONFIG)
    session = collection_session(config)
    target = train_target(spec)
    if session_active(session):
        raise RuntimeError(f'tmux session {session} is already active. Use the status command.')
    initializing = args.mode in ('start', 'prepare')
    continuous = plan_is_random(spec)
    if continuous and args.approve_500:
        raise ValueError('This protocol has no 500-record approval stop.')
    existing_preparation = False
    if initializing:
        if root.exists() and args.mode == 'start':
            check_idle_writer(root)
            existing_preparation = prepared_empty(root, spec, steps)
        if (root.exists() and not existing_preparation) or not root.parent.is_dir():
            raise ValueError(f'Start requires a new dataset or its unstarted preparation: {root}')
        if any((p / 'protocol.json').exists() or (p / 'generation_config.json').exists()
               or (p / 'train/manifest.json').exists() for p in root.parents):
            raise ValueError('Choose a directory outside existing datasets.')
        rows = []
    else:
        manifest = read_dataset(root, spec, steps)
        check_idle_writer(root)
        rows = manifest['samples']
        n = len(rows)
        approved = continuous or check_approval(root, manifest)
        if n > GATE and not approved:
            raise ValueError('Missing matching approval for a dataset past the 500-record stop.')
        if args.approve_500:
            if n != GATE or not (root / 'launcher/review-500.json').is_file():
                raise ValueError('Approval requires a saved review of exactly 500 records. Use ordinary resume first.')
            report = read_review(root, manifest)
            show_review(root, report)
            if report['approval_blockers'] or not report['eligible_signals']:
                raise ValueError('Governing-signal or other annotation evidence blocks approval.')
        if n == GATE and not approved and not args.approve_500 and (root / 'launcher/review-500.json').is_file():
            show_review(root, read_review(root, manifest))
            print('Paused for your review. Explicit approval is required to continue.')
            return
    # A renamed trial can be one manifest write ahead. In that case the worker decides
    # under the lease whether it needs CARLA or only needs to reconcile and review.
    published = len(list((root / 'train/trials').glob('trial-*'))) * len(steps)
    qa_only = not continuous and len(rows) <= GATE and published == GATE and not args.approve_500 and not (
        root / 'launcher/approval-500.json').exists()
    if not qa_only and len(rows) < target:
        check_host(args.server_root, args.port, args.tm_port)
        check_disk(root, rows, GATE if not continuous and len(rows) < GATE else target, target)
    train = spec['plan']['splits']['train']
    print(f"Config: {config}\nTRAIN only: {train['town']}, all map layers, six cameras, "
          f"{train['trials']:,} trajectories, {len(steps)} saved observation(s) per trajectory.\nDataset: {root}")
    if args.check:
        print('Read-only preflight passed.')
        return
    if initializing and not existing_preparation:
        root.mkdir()  # Refuse even an existing empty directory.
        with native.writer_lease(root):
            native.save_json(root / 'protocol.json', spec)
            (root / 'launcher').mkdir()
            for split in spec['plan']['splits']:
                native.recover_split(root, spec, split, steps)
            if args.mode == 'prepare':
                native.save_json(root / 'launcher/prepared.json', {'config_sha256': native.content_hash(spec)})
                print('Prepared empty manifests. Run the start command when ready.')
                return
    stamp = datetime.now(ZoneInfo('America/New_York')).strftime('%Y%m%d_%H%M%S')
    with tempfile.NamedTemporaryFile(dir=root / 'launcher', prefix=f'attempt-{stamp}-', suffix='.log',
                                     mode='w', delete=False) as log:
        log.write(f'{args.mode} {root}\n')
        log_path = log.name
    cmd = worker_command(args, 'worker')
    start_session(log_path, cmd, session)
    print(f'Started tmux session {session}.\nLog: {log_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('start', 'prepare', 'resume', 'status', 'worker', 'attempt'))
    parser.add_argument('--config', type=Path, default=CONFIG, help='pinned original25k or additional5k profile')
    parser.add_argument('--output', type=Path, default=os.environ.get('DISER_25K_OUTPUT', REPO / 'datasets/20261121_multitask_pretrain_25k_v2'))
    parser.add_argument('--server-root', type=Path, default=os.environ.get('CARLA_ROOT', REPO / 'assets/carla/0.9.15'))
    parser.add_argument('--port', type=int, default=2076)
    parser.add_argument('--tm-port', type=int, default=8176)
    parser.add_argument('--check', action='store_true', help='read-only preflight for start or resume')
    parser.add_argument('--approve-500', action='store_true', help='historical option, refused for randomized collection')
    parser.add_argument('--attempt-token', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attempt_token is not None and (args.mode != 'attempt' or len(args.attempt_token) != 32
            or any(char not in '0123456789abcdef' for char in args.attempt_token)):
        parser.error('--attempt-token requires an attempt and a 32-character hexadecimal token')
    if args.approve_500 and args.mode not in ('resume', 'worker', 'attempt'):
        parser.error('--approve-500 is only for resume')
    if args.check and args.mode not in ('start', 'resume'):
        parser.error('--check is only for start or resume')
    # Resolve relative user paths in the invoking terminal (the shell wrappers retain its cwd).
    args.config = args.config.expanduser().resolve()
    args.output = args.output.expanduser()
    if args.output.is_symlink():
        parser.error('--output must name the dataset directory itself')
    args.output = args.output.resolve()
    args.server_root = args.server_root.expanduser().resolve()
    if args.mode == 'status':
        status(args.output)
        return
    spec, steps = checked_protocol(args.config)
    if args.mode in ('worker', 'attempt'):
        # CARLA owns a separate OS process group. Unwind its native context on a normal service stop.
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.default_int_handler)
        if args.mode == 'attempt':
            sys.exit(single_attempt(args, spec, steps))
        run_with_recovery(args, spec, steps)
    else:
        launch(args, spec, steps)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Use resume to verify committed trials and recover the next seed.')
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f'Collection stopped: {error}')
