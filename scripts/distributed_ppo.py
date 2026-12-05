"""Run owned CARLA servers or the native PPO learner on separate machines.

The workspace holds immutable experiment inputs; this checkout supplies code.
Only ``servers`` starts processes. The learner owns capture access, never remote
processes, and always uses the existing native training/checkpoint implementation.
"""

import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def write_json(path, value):
    """Write a readable diagnostic record, never model or annotation payloads."""
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_once(path, text):
    """Preserve prepared inputs if another invocation already created them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise ValueError('Prepared input differs: ' + str(path))
    else:
        with path.open('x') as stream:
            stream.write(text)


def wait_for_server(host, port, process=None):
    """Use fresh RPC clients within180seconds; assert PID ownership only locally."""
    import carla
    deadline = time.monotonic() + 180
    while True:
        if process is not None:
            if process.poll() is not None:
                raise RuntimeError('Owned CARLA exited before readiness: ' + str(process.returncode))
            listeners = subprocess.check_output(
                ['ss', '-H', '-ltnp', 'sport = :' + str(port)], text=True)
            owners = {int(value) for value in re.findall(r'pid=(\d+)', listeners)}
            if listeners.strip() and (not owners or any(
                    os.getpgid(pid) != process.pid or os.getsid(pid) != process.pid for pid in owners)):
                raise RuntimeError('RPC listener is outside the owned CARLA process group/session')
            if not listeners.strip():
                if time.monotonic() >= deadline:
                    raise RuntimeError('Owned CARLA did not open RPC')
                time.sleep(3)
                continue
        client = carla.Client(host, port)
        client.set_timeout(5.)
        try:
            if client.get_server_version() != '0.9.15':
                raise ValueError('Expected CARLA0.9.15')
            return client, client.get_world()
        except RuntimeError as error:
            print(json.dumps(dict(event='rpc_not_ready', time=time.time(), host=host,
                                  port=port, error=str(error))), flush=True)
            if time.monotonic() >= deadline:
                raise
            time.sleep(3)


def ready_world(args, port, split, process=None):
    """Only a local process owner may load the declared map; remote checks refuse mismatch."""
    from av_rig_design.simulation.labels import load_dataset_plan
    from av_rig_design.simulation.provider import _empty_async
    host = '127.0.0.1' if process is not None else args.host
    client, world = wait_for_server(host, port, process)
    _empty_async(world)
    plan = load_dataset_plan(args.workspace / 'inputs/scenes/generation_config.yaml')
    town = plan['splits'][split]['map_name']
    client.set_timeout(90.)
    if world.get_map().name.rsplit('/', 1)[-1] != town and process is not None:
        world = client.load_world(town)
    _empty_async(world)
    if world.get_map().name.rsplit('/', 1)[-1] != town:
        raise ValueError('Expected preloaded map ' + town + ' at ' + host + ':' + str(port))
    return client, world


def capture_rgb(client, world, output):
    """Save one real nonuniform400x224 frame without changing world settings."""
    import numpy as np
    blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
    for key, value in [('image_size_x', '400'), ('image_size_y', '224'), ('fov', '90')]:
        blueprint.set_attribute(key, value)
    poses = world.get_map().get_spawn_points()
    if not poses:
        raise ValueError('Map has no diagnostic camera spawn')
    pose = poses[0]
    pose.location.z += 2.
    pose.rotation.pitch = -10.
    images = queue.Queue()
    sensor = world.spawn_actor(blueprint, pose)
    try:
        sensor.listen(images.put)
        frame = images.get(timeout=5.)
        rgb = np.frombuffer(frame.raw_data, dtype=np.uint8).reshape(frame.height, frame.width, 4)
        rgb = rgb[:, :, :3][:, :, ::-1].copy()
        output.mkdir(parents=True, exist_ok=False)
        (output / 'rgb.ppm').write_bytes(b'P6\n%d %d\n255\n' % (frame.width, frame.height) + rgb.tobytes())
        valid = rgb.shape == (224, 400, 3) and bool(np.any(rgb != rgb[0, 0]))
        write_json(output / 'rgb.json', dict(time=time.time(), frame=int(frame.frame),
            simulation_timestamp=float(frame.timestamp), map=world.get_map().name,
            server_version=client.get_server_version(), shape=list(rgb.shape),
            mean=float(rgb.mean()), std=float(rgb.std()), nonuniform_rgb=valid))
        if not valid:
            raise ValueError('RGB probe requires a nonuniform224x400 frame')
    finally:
        primary = sys.exc_info()[1]
        errors = []
        try:
            sensor.stop()
        except Exception as error:
            errors.append(repr(error))
        try:
            if not sensor.destroy():
                errors.append('sensor.destroy returned false')
        except Exception as error:
            errors.append(repr(error))
        if errors:
            print('Sensor cleanup failed: ' + repr(errors), file=sys.stderr, flush=True)
            if primary is None:
                raise RuntimeError('Sensor cleanup failed')


def stop_servers(processes, output):
    """Signal only task-created sessions and distinguish startup from shutdown failures."""
    before = [dict(pid=p.pid, status=p.poll()) for p in processes]
    write_json(output / 'before-cleanup.json', dict(time=time.time(), processes=before))
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 20
    for process in processes:
        try:
            process.wait(timeout=max(.01, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # A shell leader may exit before its child. Kill surviving owned groups too.
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    write_json(output / 'after-cleanup.json', dict(time=time.time(),
        processes=[dict(pid=p.pid, status=p.returncode) for p in processes]))


def servers(args):
    """Keep both exclusively allocated servers alive until interruption or server failure."""
    # Renderer selection remains an explicit caller environment choice. Refuse an
    # already occupied GPU before the first process; never kill unrelated work.
    usage = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                     '--format=csv,noheader,nounits'], text=True)
    if any(int(memory) > 1024 or int(utilization) > 10
           for memory, utilization in (row.split(',') for row in usage.strip().splitlines())):
        raise RuntimeError('GPU is occupied; no CARLA process launched')
    for port in (2050, 2051, 2052, 2060, 2061, 2062):
        with socket.socket() as listener:
            listener.bind(('0.0.0.0', port))
    binary = args.carla_root / 'CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping'
    command = [str(binary), 'CarlaUE4'] if args.launch_method == 'direct' else ['bash', str(args.carla_root / 'CarlaUE4.sh')]
    if not binary.is_file():
        raise ValueError('Missing CARLA binary: ' + str(binary))
    processes, streams = [], []
    def interrupted(number, frame):
        raise KeyboardInterrupt('Signal ' + str(number))
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for port, split in ((2050, 'train'), (2060, 'val')):
            argv = command + ['-RenderOffScreen', '-quality-level=Low', '-ResX=320', '-ResY=180',
                '-nosound', '-unattended', '-stdout', '-FullStdOutLogOutput',
                '-abslog=' + str(args.output / ('unreal-%d.log' % port)), '-carla-rpc-port=' + str(port)]
            out = (args.output / ('carla-%d.stdout.log' % port)).open('x')
            err = (args.output / ('carla-%d.stderr.log' % port)).open('x')
            streams.extend([out, err])
            process = subprocess.Popen(argv, cwd=args.carla_root, stdout=out, stderr=err, start_new_session=True)
            processes.append(process)
            write_json(args.output / ('launch-%d.json' % port), dict(time=time.time(), command=argv,
                pid=process.pid, cwd=str(args.carla_root), binary_sha256=digest(binary),
                environment={key: os.environ.get(key) for key in ('CUDA_VISIBLE_DEVICES', 'VK_ICD_FILENAMES',
                    'VK_INSTANCE_LAYERS', 'MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE', 'DRI_PRIME', 'DISPLAY', 'LD_LIBRARY_PATH')}))
            client, world = ready_world(args, port, split, process)
            capture_rgb(client, world, args.output / ('rgb-%d-initial' % port))
        client, world = ready_world(args, 2050, 'train', processes[0])
        capture_rgb(client, world, args.output / 'rgb-2050-paired')
        write_json(args.output / 'READY.json', dict(time=time.time(), status='both_rpc_rgb_passed',
            host=socket.gethostname(), ports=[2050, 2060], pids=[p.pid for p in processes]))
        print('Both servers ready. Leave this process running during the learner.', flush=True)
        while True:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('An owned CARLA server exited; inspect lifecycle and native logs')
            time.sleep(2)
    finally:
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        stop_servers(processes, args.output)
        for stream in streams:
            stream.close()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def provider(args, canonical=None):
    """Construct native remote world owners without connecting or loading models."""
    from av_rig_design.simulation.labels import load_dataset_plan
    from av_rig_design.simulation.provider import CarlaCaptureProvider, FixedMapCarlaOwners
    plan = load_dataset_plan(args.workspace / 'inputs/scenes/generation_config.yaml')
    maps = {role: plan['splits'][split]['map_name'] for role, split in
            (('train', 'train'), ('design_validation', 'val'))}
    owner = FixedMapCarlaOwners(host=args.host, port=2050, validation_port=2060, maps=maps, owned=True)
    options = {}
    if getattr(args, 'sensor_receive_timeout', None) is not None:
        from av_rig_design.pipeline.experiment import sensor_diagnostic_writer
        options = dict(sensor_receive_timeout=args.sensor_receive_timeout,
            sensor_diagnostics=sensor_diagnostic_writer(args.output / 'sensor-waits.jsonl', phase='preflight'))
    try:
        return CarlaCaptureProvider.from_dataset(args.workspace / 'inputs/scenes',
            json.loads((args.workspace / 'inputs/panels.json').read_text()), owner,
            single_cam=False, canonical_annotations=canonical, **options)
    except BaseException:
        owner.close()
        raise


def prepare(args):
    """Relocate verified canonical evidence by changing its dataset path only."""
    import yaml
    from av_rig_design.simulation.annotations import CanonicalLaneTargets
    original = args.workspace / 'inputs/canonical_original'
    target = args.workspace / 'inputs/canonical'
    source = CanonicalLaneTargets(original)
    base = provider(args)
    try:
        old = source.manifest['base_provider_provenance']
        new = base.provenance
        if {k: v for k, v in old.items() if k != 'dataset_root'} != {
                k: v for k, v in new.items() if k != 'dataset_root'}:
            raise ValueError('Canonical relocation changes more than dataset directory')
        for path in original.rglob('*'):
            if path.is_symlink():
                raise ValueError('Canonical source must contain ordinary files')
            if not path.is_file() or path.name == 'manifest.json':
                continue
            dest = target / path.relative_to(original)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if digest(dest) != digest(path):
                    raise ValueError('Existing canonical evidence differs: ' + str(dest))
            else:
                # Exclusive creation protects concurrent preparation and old evidence.
                with path.open('rb') as reader, dest.open('xb') as writer:
                    shutil.copyfileobj(reader, writer)
                if digest(dest) != digest(path):
                    raise ValueError('Canonical copy checksum differs')
        manifest = deepcopy(source.manifest)
        manifest['base_provider_provenance'] = deepcopy(new)
        write_once(target / 'manifest.json', json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        CanonicalLaneTargets(target, expected_provenance=new)
    finally:
        base.close()
    profile_path = REPO / 'av_rig_design/configs/shared_experiment_b_vehicle_lane_504.yaml'
    profile = yaml.safe_load(profile_path.read_text())
    profile['perception']['common_checkpoint'] = str(args.workspace / 'assets/checkpoints/stage2.ckpt')
    write_once(args.workspace / 'inputs/distributed_profile.yaml', yaml.safe_dump(profile, sort_keys=False))
    write_once(args.workspace / 'inputs/distributed-relocation.json', json.dumps(dict(
        source_manifest_sha256=digest(original / 'manifest.json'),
        prepared_manifest_sha256=digest(target / 'manifest.json'),
        changed_field='base_provider_provenance.dataset_root',
        stage1_sha256=digest(args.workspace / 'assets/checkpoints/stage1.ckpt'),
        stage2_sha256=digest(args.workspace / 'assets/checkpoints/stage2.ckpt')), indent=2) + '\n')
    print('Prepared workspace:', args.workspace, flush=True)


def run_settings(args):
    """Keep the authorized18-decision run and original504-decision PM schedule."""
    settings = dict(version=1, dataset_root=str(args.workspace / 'inputs/scenes'),
        panels=str(args.workspace / 'inputs/panels.json'),
        canonical_annotations=str(args.workspace / 'inputs/canonical/manifest.json'),
        perception_checkpoint=str(args.workspace / 'assets/checkpoints/stage2.ckpt'),
        policy_initializer=str(args.workspace / 'assets/checkpoints/stage1.ckpt'),
        pm_schedule=dict(max_lr=.0004, weight_decay=.01, total_steps=1512),
        chunk_timesteps=18, stop_timesteps=18, perception_device='cuda', policy_device='cuda',
        output=str(args.output / 'run'), resume=None,
        server=dict(host=args.host, port=2050, validation_port=2060, owned=True))
    if getattr(args, 'sensor_receive_timeout', None) is not None:
        settings['sensor_receive_timeout'] = args.sensor_receive_timeout
    return settings


def load_inputs(args):
    from av_rig_design.pipeline.experiment import load_experiment_config, load_run_settings
    profile = args.workspace / 'inputs/distributed_profile.yaml'
    config = load_experiment_config(profile, 'joint')
    path = args.output / 'settings.json'
    write_once(path, json.dumps(run_settings(args), indent=2) + '\n')
    return config, load_run_settings(path, config)


def preflight(args):
    """Capture canonical fixed-rig panels remotely without remote process assertions."""
    import yaml
    from av_rig_design.pipeline.experiment import _close_preserving_error
    for port, split in ((2050, 'train'), (2060, 'val')):
        ready_world(args, port, split)
    live = provider(args, args.workspace / 'inputs/canonical/manifest.json')
    start = time.monotonic()
    primary = None
    try:
        rig = yaml.safe_load((args.workspace / 'inputs/distributed_profile.yaml').read_text())['references']['fixed_rig']
        counts, capture_seconds = {}, {}
        for role in ('train', 'design_validation'):
            capture_started = time.monotonic()
            cases = live.capture(rig, role)
            capture_seconds[role] = time.monotonic() - capture_started
            if len(cases) != 3:
                raise ValueError('Expected three prescribed signal phases')
            counts[role] = len(cases)
        write_json(args.output / 'preflight.json', dict(status='canonical_capture_passed',
            host=args.host, seconds=time.monotonic() - start, cases=counts,
            capture_seconds=capture_seconds,
            sensor_receive_timeout=getattr(args, 'sensor_receive_timeout', None)))
    except BaseException as error:
        primary = error
        raise
    finally:
        _close_preserving_error(live, primary)


def learner(args):
    """Admit on CPU, verify remote capture, then call the sole native training runner."""
    from av_rig_design.pipeline.experiment import admit_run, execute_run
    def interrupted(number, frame):
        # Shell termination must unwind provider/native-runner finally blocks;
        # default SIGTERM would abandon actors and world settings remotely.
        raise KeyboardInterrupt('Signal ' + str(number))
    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        config, settings = load_inputs(args)
        admission = admit_run(config, settings)
        write_json(args.output / 'admission.json', admission)
        if args.command == 'check':
            print(json.dumps(admission, indent=2), flush=True)
            return
        preflight(args)
        if args.command == 'preflight':
            return
        result = execute_run(config, settings)
        print(json.dumps(result, indent=2), flush=True)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('servers', 'prepare', 'check', 'preflight', 'learn'))
    parser.add_argument('--workspace', type=Path, required=True,
                        help='Directory containing inputs/ and assets/checkpoints/')
    parser.add_argument('--output', type=Path, required=True, help='Fresh invocation directory for logs/evidence')
    parser.add_argument('--host', help='Explicit remote CARLA host for learner/preparation')
    parser.add_argument('--carla-root', type=Path, help='Local CARLA0.9.15 installation, server mode only')
    parser.add_argument('--launch-method', choices=('direct', 'shell'), default='direct')
    parser.add_argument('--sensor-receive-timeout', type=float,
                        help='Shared wall-clock receive budget per frame in seconds; leaves the frozen plan unchanged')
    args = parser.parse_args()
    if args.sensor_receive_timeout is not None:
        if not math.isfinite(args.sensor_receive_timeout) or args.sensor_receive_timeout <= 0:
            parser.error('--sensor-receive-timeout must be finite and positive')
        if args.command == 'servers':
            parser.error('--sensor-receive-timeout belongs to the learner, not server startup')
    args.workspace, args.output = args.workspace.expanduser().resolve(), args.output.expanduser().resolve()
    if args.command == 'servers':
        if args.carla_root is None:
            parser.error('servers requires --carla-root')
        args.carla_root = args.carla_root.expanduser().resolve()
    elif not args.host or not args.host.strip():
        parser.error('learner/preparation requires an explicit --host')
    # The shell may create the directory for telemetry before entering Python.
    args.output.mkdir(parents=True, exist_ok=True)
    # Hold a role lock across admission, capture and training. Independent output
    # directories must not permit two learners to advance the same remote worlds.
    role = 'servers' if args.command == 'servers' else 'learner'
    lease = (args.workspace / ('.distributed-' + role + '.lock')).open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    marker = args.output / 'invocation.json'
    with marker.open('x') as stream:
        revision = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
        json.dump(dict(command=args.command, workspace=str(args.workspace), host=args.host,
                       time=time.time(), python=sys.executable, code_root=str(REPO), revision=revision,
                       launcher_sha256=digest(__file__)), stream, indent=2)
    os.environ.setdefault('TORCH_HOME', str(REPO / '.cache/torch'))
    status, error_text = 'completed', None
    try:
        import carla
        from importlib.metadata import version
        write_json(args.output / 'runtime.json', dict(python=sys.executable,
            carla_module=carla.__file__, client_package_version=version('carla')))
        if args.command == 'servers':
            servers(args)
        elif args.command == 'prepare':
            prepare(args)
        else:
            learner(args)
    except BaseException as error:
        status, error_text = 'failed_or_interrupted', repr(error)
        raise
    finally:
        write_json(args.output / 'invocation-end.json', dict(time=time.time(), status=status,
            error=error_text, total_wall_seconds=time.monotonic() - start))
        lease.close()


if __name__ == '__main__':
    main()
