"""Collect fixed six-camera DISeR trials and optionally label their saved frames."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import socket
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import yaml

from .collector import checksum, content_hash, start_owned_server, stop_owned_server, writer_lease
from .diser_annotations import annotate_observation, corrected_vehicle_bev, validate_camera_geometry
from .diser_capture import DiserCapture, retained_steps
from .diser_rigs import CATALOG_RIG, PAPER_RIG, paper_rig_metadata, paper_rig_spec, paper_uniform_rig
from .six_view_format import CAMERA_NAMES, FORMAT_VERSION, TASK

AV_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLAN = AV_ROOT / 'configs' / 'diser_six_pilot_v1.yaml'
PIN = 'a49fe9c0f42eb613f27eec0b91fe86dbf1b05655'
BASE_ARRAYS = ('image', 'intrinsics', 'extrinsics', 'camera_names', 'camera_fov_degrees',
               'camera_world_poses_carla', 'camera_ego_poses_carla', 'ego_world_pose_carla',
               'npc_world_poses_carla', 'vehicle_boxes_ego_carla', 'rgb_frame_ids',
               'rig_configuration', 'bev', 'bev_released', 'snapshot_frame')


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported metadata value: {type(value)}')


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, default=_plain, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _sync(path.parent)


def read_json(path):
    return json.loads(path.read_bytes())


def plan_steps(plan):
    return retained_steps(plan['pref'], plan['start_ix'], plan['skipframes'], plan.get('saved_row_stride', 1))


def load_plan(path):
    plan = yaml.safe_load(path.read_text())
    profile = plan.get('camera_rig', CATALOG_RIG)
    if profile not in (CATALOG_RIG, PAPER_RIG):
        raise ValueError(f'Unknown camera rig: {profile}')
    if (profile == PAPER_RIG) != (plan.get('signal_matching') == 'shared_prefix_v2') or plan.get('signal_matching') not in (None, 'shared_prefix_v2'):
        raise ValueError('Randomized six-camera collection requires the versioned shared-prefix signal rule')
    steps = plan_steps(plan)
    splits = plan['splits']
    if not steps or type(plan['pilot']) is not bool or set(splits) != {'train', 'val'}:
        raise ValueError('Declare a TRAIN/VAL profile with a nonempty trial cadence')
    windows = []
    for part in splits.values():
        offset = part.get('sample_index_offset', 0)
        if type(offset) is not int or offset < 0:
            raise ValueError('Sample index offset must be a nonnegative integer')
        start = plan['seed'] + part['seed_offset']
        if type(part['trials']) is not int or part['trials'] <= 0 or not 0 <= start < start + part['trials'] <= 2**32:
            raise ValueError('Invalid trial count or seed interval')
        windows.append(range(start, start + part['trials']))
    if splits['train']['town'] == splits['val']['town'] or max(w.start for w in windows) < min(w.stop for w in windows):
        raise ValueError('TRAIN/VAL need distinct towns and disjoint trial seed intervals')
    return plan, steps


def protocol(plan, auxiliary):
    files = ['nusccalib.json', 'nuscncars.json', 'data_collection/diser_capture.py',
             'data_collection/diser_annotations.py', 'data_collection/six_view_format.py',
             'data_collection/diser_dataset.py', 'data_collection/collector.py', 'data_collection/capture.py',
             'simulation/carla.py', 'simulation/scene.py', 'simulation/labels.py',
             'cross_view_transformers/cross_view_transformer/data/carla_dataset.py',
             'cross_view_transformers/cross_view_transformer/data/tools.py']
    extra = {}
    if plan.get('camera_rig') == PAPER_RIG:
        files.extend(['data_collection/diser_rigs.py', 'camera_design/space.py'])
        extra['camera_rig_sampling'] = paper_rig_spec()
    return dict(task=TASK, format_version=FORMAT_VERSION, upstream=PIN, plan=plan, **extra,
                auxiliary=auxiliary, camera_names=list(CAMERA_NAMES),
                source_sha256={name: checksum(AV_ROOT/name) for name in files})


def split_manifest(spec, split, steps):
    plan = spec['plan']
    # Omit the default so historical manifests remain byte-for-byte compatible in structure.
    offset = plan['splits'][split].get('sample_index_offset', 0)
    identity = {'sample_index_offset': offset} if offset else {}
    return dict(format_version=FORMAT_VERSION, task=TASK, split=split, pilot=plan['pilot'], **identity,
                target_samples=len(steps)*plan['splits'][split]['trials'], camera_names=list(CAMERA_NAMES),
                map_name=plan['splits'][split]['town'], config_sha256=content_hash(spec),
                samples=[], status='collecting')


def capture_options(plan):
    keys = ('pref', 'start_ix', 'skipframes', 'fix_nnpcs', 'spawn_clearance', 'camera_rig', 'saved_row_stride')
    return {key: plan[key] for key in keys if key in plan}


def validate_random_capture(raw, seed):
    """Check six image/sensor/mount associations before the trial becomes visible."""
    reference = paper_uniform_rig(seed)
    m = raw['metadata']
    if (not np.array_equal(raw['rig_configuration'], reference)
            or not np.array_equal(raw['camera_fov_degrees'], reference[:, 5])
            or m['scene_seed'] != seed or any(m.get(k) != v for k, v in paper_rig_metadata(seed).items())
            or tuple(raw['camera_names']) != CAMERA_NAMES):
        raise ValueError('Six-camera draw or slot identity differs from the declared seed')
    frame = int(raw['snapshot_frame'])
    if (raw['image'].shape != (6, 3, 224, 400) or raw['image'].dtype != np.uint8
            or len(m['rgb_sensor_ids']) != 6 or len(set(m['rgb_sensor_ids'])) != 6
            or raw['frame'] != frame or not np.array_equal(raw['rgb_frame_ids'], np.full(6, frame))):
        raise ValueError('RGB sensors, camera dimensions or capture frames differ')
    boxes = raw['vehicle_boxes_ego_carla']
    if (boxes.ndim != 3 or boxes.shape[1:] != (4, 8) or not np.isfinite(boxes).all()
            or not np.array_equal(raw['bev'], corrected_vehicle_bev(boxes))):
        raise ValueError('Vehicle target differs from the captured non-ego box geometry')
    poses = np.asarray(raw['camera_ego_poses_carla'])
    validate_camera_geometry(raw['intrinsics'], raw['extrinsics'], poses, 400, 224, reference[:, 5])
    pitch, yaw = np.deg2rad(reference[:, 3:5]).T
    forward = np.column_stack((np.cos(pitch)*np.cos(yaw), np.cos(pitch)*np.sin(yaw), np.sin(pitch)))
    right = np.column_stack((-np.sin(yaw), np.cos(yaw), np.zeros(6)))
    # CARLA world transforms are float32; small differences survive world-to-ego composition.
    if (not np.allclose(poses[:, :3, 3], reference[:, :3], atol=2e-3, rtol=0)
            or not np.allclose(poses[:, :3, 0], forward, atol=5e-4, rtol=0)
            or not np.allclose(poses[:, :3, 1], right, atol=5e-4, rtol=0)
            or not np.allclose(raw['ego_world_pose_carla'] @ poses, raw['camera_world_poses_carla'], atol=2e-3, rtol=0)):
        raise ValueError('Measured camera pose differs from the requested mount in its image slot')


def frame_arrays(raw, sample_id, index, split, trial, slot, seed, config_sha, *, randomized=False, auxiliary=True):
    """Separate vehicle/model arrays from optional labels and their raw witnesses."""
    arrays = {key: raw[key] for key in BASE_ARRAYS}
    if randomized:
        validate_random_capture(raw, seed)
    try:
        labels, annotation = annotate_observation(raw, pre_fork=randomized)
    except Exception as error:
        if randomized:
            raise
        # Failure in optional evidence may mask its labels but cannot choose another scene.
        labels = dict(lane_bev=np.zeros_like(raw['bev'], dtype=np.uint8),
                      lane_valid=np.zeros_like(raw['bev'], dtype=bool),
                      signal_state=np.array(-1, np.int64), signal_eligible=np.array(False))
        annotation = dict(frame=int(raw['snapshot_frame']), error=repr(error),
                          lane=dict(status='unavailable'), signal=dict(status='unresolved'))
    if randomized and auxiliary:
        evidence = raw['auxiliary']
        top = evidence.get('teacher') or {}
        semantic = top.get('semantic')
        # Missing sensor arrays and decoder errors are failures. Empty observed masks and
        # genuine unknown signal associations are valid outcomes of an ordinary draw.
        if (evidence.get('status') != 'available' or not evidence.get('inventory_complete')
                or evidence.get('ego_path_error') or annotation['lane']['status'] == 'unavailable'
                or annotation['lane'].get('ground_negatives', {}).get('status') == 'unavailable'
                or annotation['signal'].get('error') or annotation['signal'].get('visibility_error')
                or np.shape(semantic) != (2048, 2048) or np.shape(top.get('depth_m')) != (2048, 2048)
                or np.shape(top.get('rgb')) != (2048, 2048, 3)
                or np.shape(evidence.get('rig_semantic')) != (6, 224, 400)
                or np.shape(evidence.get('rig_depth_m')) != (6, 224, 400)
                or not np.array_equal(evidence.get('rig_annotation_frame_ids'), np.full(6, raw['frame']))):
            raise ValueError(f'Incomplete or invalid passive sensor evidence in {sample_id}: '
                             f"acquisition={evidence.get('error') or evidence.get('light_inventory_error') or evidence.get('ego_path_error')}, "
                             f"lane={annotation['lane'].get('error') or annotation['lane'].get('ground_negatives', {}).get('error')}, "
                             f"signal={annotation['signal'].get('error') or annotation['signal'].get('visibility_error')}")
        if np.any(labels['lane_bev'].astype(bool) & ~labels['lane_valid']):
            raise ValueError('Observed paint outside the lane-valid mask')
    auxiliary = raw.get('auxiliary', {})
    teacher = auxiliary.get('teacher') or {}
    details = {k:v for k,v in auxiliary.items() if k not in
               ('teacher', 'rig_semantic', 'rig_depth_m', 'rig_annotation_frame_ids')}
    details['teacher'] = {k:v for k,v in teacher.items() if k not in ('rgb','semantic','depth_m','intrinsics','sensor_to_world')}
    metadata = dict(raw['metadata'], trial=trial, trial_step=slot, scene_seed=seed, split=split,
                    sample_id=sample_id, annotations=annotation, auxiliary_evidence=details)
    for key in ('rgb','semantic','depth_m','intrinsics','sensor_to_world'):
        if key in teacher:
            arrays['teacher_'+key] = teacher[key]
    for key in ('rig_semantic','rig_depth_m','rig_annotation_frame_ids'):
        if key in auxiliary:
            arrays[key] = auxiliary[key]
    arrays.update(labels, sample_id=np.array(sample_id), sample_index=np.array(index),
                  split=np.array(split), config_sha256=np.array(config_sha),
                  metadata_json=np.array(json.dumps(metadata, default=_plain, allow_nan=False)))
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise ValueError('Capture contains an unserializable object array')
    return arrays


def _trial_name(trial):
    return f'trial-{trial:06d}'


def _row_path(split, trial, index):
    return f'trials/{_trial_name(trial)}/{split}-{index:07d}.npz'


def verify_trial_clock(plan, cleanup, steps, frames):
    # One saved row alone cannot prove the trial ran the specified number of ticks.
    if plan.get('saved_row_stride', 1) == 1:
        return
    start = cleanup.get('trial_start_frame')
    if (type(start) is not int or cleanup.get('trial_ticks') != plan['pref']
            or cleanup.get('trial_final_frame') != start + plan['pref']
            or frames != [start + step + 1 for step in steps]):
        raise ValueError('Saved observation or trial lifetime differs from the declared simulator clock')


def read_trial(splitdir, spec, split, trial, steps, *, hash_files):
    path = splitdir/'trials'/_trial_name(trial)
    receipt = read_json(path/'trial.json')
    expected_seed = spec['plan']['seed'] + spec['plan']['splits'][split]['seed_offset'] + trial
    if (receipt['trial'], receipt['split'], receipt['scene_seed'], receipt['config_sha256']) != (
            trial, split, expected_seed, content_hash(spec)):
        raise ValueError(f'Wrong committed trial identity in {path}')
    if spec['plan'].get('camera_rig') == PAPER_RIG:
        cleanup = receipt['cleanup']
        if not cleanup.get('completed') or cleanup.get('cleanup_errors') or cleanup.get('remaining_actor_ids'):
            raise ValueError(f'Invalid randomized trial cleanup receipt in {path}')
    rows = receipt['samples']
    if len(rows) != len(steps):
        raise ValueError(f'Incomplete trial in {path}')
    verify_trial_clock(spec['plan'], receipt['cleanup'], steps, [r['snapshot_frame'] for r in rows])
    for j, row in enumerate(rows):
        ix = spec['plan']['splits'][split].get('sample_index_offset', 0) + trial*len(steps)+j
        if (row['index'], row['sample_id'], row['path'], row['trial_step'], row['camera_count'], row['camera_names']) != (
                ix, f'{split}-{ix:07d}', _row_path(split, trial, ix), steps[j], 6, list(CAMERA_NAMES)):
            raise ValueError(f'Sample identity differs in {path}')
        if (row['split'], row['trial'], row['scene_seed']) != (split, trial, expected_seed):
            raise ValueError(f'Row split, trial or seed differs in {path}')
        sample = splitdir/row['path']
        if sample.is_symlink() or not sample.is_file() or (hash_files and checksum(sample) != row['sha256']):
            raise ValueError(f'Missing or changed sample {sample}')
        if hash_files:
            with np.load(sample, allow_pickle=False) as data:
                if (str(data['sample_id']), str(data['split']), str(data['config_sha256']),
                    int(data['sample_index']), int(data['snapshot_frame'])) != (
                        row['sample_id'], split, receipt['config_sha256'], ix, row['snapshot_frame']):
                    raise ValueError(f'File identity differs from trial receipt: {sample}')
                if tuple(data['camera_names'].tolist()) != CAMERA_NAMES or not np.array_equal(
                        data['rgb_frame_ids'], np.full(6, row['snapshot_frame'])):
                    raise ValueError(f'Camera identity or synchronization differs: {sample}')
    if any(b['snapshot_frame']-a['snapshot_frame'] != b['trial_step']-a['trial_step'] for a,b in zip(rows,rows[1:])):
        raise ValueError(f'Unexpected tick between retained frames in {path}')
    return rows


def recover_split(root, spec, split, steps, *, verify_only=False):
    """A published trial can survive an interruption before the split index is replaced."""
    part = root/split
    base = split_manifest(spec, split, steps)
    path = part/'manifest.json'
    saved = read_json(path) if path.exists() else None
    if saved is None and verify_only:
        raise ValueError(f'Missing manifest: {path}')
    if saved and any(saved.get(k) != v for k,v in base.items() if k not in ('samples','status')):
        raise ValueError(f'Manifest settings differ: {path}')
    if not verify_only:
        (part/'trials').mkdir(parents=True, exist_ok=True)
    trials = sorted((part/'trials').iterdir())
    if len(trials) > spec['plan']['splits'][split]['trials']:
        raise ValueError('Too many trial directories')
    for trial, item in enumerate(trials):
        if item.is_symlink() or item.name != _trial_name(trial):
            raise ValueError(f'Unexpected trial directory {item}')
        base['samples'].extend(read_trial(part, spec, split, trial, steps, hash_files=True))
    if len(base['samples']) == base['target_samples']:
        base['status'] = 'complete'
    if saved:
        old = saved['samples']
        if len(old) % len(steps) or old != base['samples'][:len(old)]:
            raise ValueError(f'Committed manifest rows differ: {path}')
    if verify_only and saved != base:
        raise ValueError(f'Published trials need manifest recovery: {path}')
    if not verify_only and saved != base:
        save_json(path, base)
    return base


def collect_trials(root, spec, split, steps, manifest, backend, limit):
    plan = spec['plan']
    first = len(manifest['samples'])//len(steps)
    stop = min(plan['splits'][split]['trials'], first+limit) if limit is not None else plan['splits'][split]['trials']
    parent = root/split
    pending = parent/'.pending'
    pending.mkdir(exist_ok=True)
    for trial in range(first,stop):
        seed = plan['seed'] + plan['splits'][split]['seed_offset'] + trial
        with backend.capture_trial(seed, auxiliary=spec['auxiliary']) as frames:
            observations = list(frames)
        cleanup = backend.last_cleanup
        if len(observations) != len(steps) or cleanup.get('cleanup_errors') or cleanup.get('remaining_actor_ids'):
            raise RuntimeError('Incomplete trial or uncleared actors before dataset publication')
        if plan.get('camera_rig') == PAPER_RIG:
            if cleanup.get('completed') is not True:
                raise RuntimeError('Trial did not complete; leaving its seed unpublished')
            frames = [int(raw['snapshot_frame']) for raw in observations]
            verify_trial_clock(plan, cleanup, steps, frames)
            if any(frame - frames[0] != step - steps[0] for frame, step in zip(frames, steps)):
                raise ValueError('Unexpected tick between retained frames; trial remains unpublished')
        stage = Path(tempfile.mkdtemp(prefix=_trial_name(trial)+'-',dir=pending))
        rows = []
        for j,(slot,raw) in enumerate(zip(steps,observations)):
            if raw['metadata']['trial_step'] != slot:
                raise ValueError('Backend returned a different trial capture step')
            index = plan['splits'][split].get('sample_index_offset', 0) + trial*len(steps)+j
            sid = f'{split}-{index:07d}'
            arrays = frame_arrays(raw, sid, index, split, trial, slot, seed, manifest['config_sha256'],
                                  randomized=plan.get('camera_rig') == PAPER_RIG, auxiliary=spec['auxiliary'])
            relative = _row_path(split, trial, index)
            sample = stage/Path(relative).name
            with sample.open('xb') as stream:
                np.savez_compressed(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            rows.append(dict(sample_id=sid, index=index, split=split, path=relative, sha256=checksum(sample),
                             trial=trial, trial_step=slot, scene_seed=seed, snapshot_frame=int(arrays['snapshot_frame']),
                             camera_count=6, camera_names=list(CAMERA_NAMES)))
        save_json(stage/'trial.json',dict(trial=trial,split=split,scene_seed=seed,config_sha256=manifest['config_sha256'],
                                         cleanup=cleanup,samples=rows))
        final = parent/'trials'/_trial_name(trial)
        if final.exists():
            raise FileExistsError(final)
        stage.rename(final)
        _sync(final.parent)
        _sync(pending)
        manifest['samples'].extend(rows)
        if len(manifest['samples']) == manifest['target_samples']:
            manifest['status'] = 'complete'
        save_json(parent/'manifest.json', manifest)
        print(f"{split}: {len(manifest['samples'])}/{manifest['target_samples']} admitted, trial {trial}, seed {seed}", flush=True)
        del observations, raw, arrays


@contextmanager
def owned_server(root, server_root, port, tm_port, town):
    """Use the existing owner-checked launcher and release its process group on every exit."""
    import carla
    if tm_port in range(port,port+3) or not 1024 <= port <= 65533 or not 1024 <= tm_port <= 65535:
        raise ValueError('CARLA RPC/streaming ports and the traffic manager port must be distinct')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',tm_port))
    folder = root/'server-episodes'
    folder.mkdir(exist_ok=True)
    episode = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-'),dir=folder))
    resource.setrlimit(resource.RLIMIT_CORE,(0,resource.getrlimit(resource.RLIMIT_CORE)[1]))
    process = start_owned_server(SimpleNamespace(managed_server=server_root,managed_gdb=False),
                                 {'host':'127.0.0.1','port':port},episode)
    try:
        deadline = time.monotonic()+90
        last_error = None
        while process.poll() is None and time.monotonic()<deadline:
            try:
                with socket.create_connection(('127.0.0.1',port),timeout=1.):
                    pass
                # A CARLA client created before the endpoint is ready can stay disconnected.
                client = carla.Client('127.0.0.1',port)
                client.set_timeout(5.)
                world = client.get_world()
                world.wait_for_tick(5.)
                observed = world.get_map().name.split('/')[-1]
                break
            except (OSError, RuntimeError) as error:
                last_error = error
                time.sleep(.5)
        else:
            raise RuntimeError(f'Owned CARLA failed to become ready: {last_error}. See {episode}')
        if observed != town:
            print(f'Loading {town} on the owned simulator (startup map {observed})', flush=True)
            # Allow asset streaming on the startup map to settle before a map reload.
            time.sleep(8)
            client.set_timeout(90.)
            world = client.load_world(town)
            if world.get_map().name.split('/')[-1] != town:
                raise RuntimeError(f'Could not verify requested map {town}')
        print(f'Owned CARLA ready in {town}', flush=True)
        yield episode
    finally:
        stop_owned_server(process,episode)
        save_json(episode/'exit.json',dict(returncode=process.returncode))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    for name in ('new','resume','verify'):
        mode.add_argument('--'+name,action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=DEFAULT_PLAN)
    parser.add_argument('--split',choices=('train','val'),default='train')
    parser.add_argument('--server-root',type=Path,help='local CARLA installation, required for capture')
    parser.add_argument('--port',type=int,default=2076)
    parser.add_argument('--tm-port',type=int,default=8176)
    parser.add_argument('--trial-limit',type=int)
    parser.add_argument('--without-auxiliary',action='store_true',help='base-only acquisition control on a separate dataset')
    args=parser.parse_args(argv)
    root=args.output.resolve()
    if args.verify:
        spec=read_json(root/'protocol.json')
        steps=plan_steps(spec['plan'])
        for split in ('train','val'):
            m=recover_split(root,spec,split,steps,verify_only=True)
            print(f"{split}: {len(m['samples'])}/{m['target_samples']} hash-verified ({m['status']})")
        return
    if not args.server_root or (args.trial_limit is not None and args.trial_limit<1):
        parser.error('capture requires --server-root and a positive --trial-limit if supplied')
    plan,steps=load_plan(args.config)
    spec=protocol(plan,not args.without_auxiliary)
    if args.new:
        root.mkdir(parents=True,exist_ok=False)
    elif not (root/'protocol.json').is_file() or read_json(root/'protocol.json')!=spec:
        raise ValueError('Resume requires this exact dataset, capture sources and plan')
    with writer_lease(root):
        if args.new:
            save_json(root/'protocol.json',spec)
            for split in plan['splits']:
                recover_split(root,spec,split,steps)
        m=recover_split(root,spec,args.split,steps)
        if m['status']=='complete':
            print(f'{args.split} is already complete')
            return
        town=plan['splits'][args.split]['town']
        with owned_server(root,args.server_root,args.port,args.tm_port,town) as episode:
            with DiserCapture(port=args.port,tm_port=args.tm_port,map_name=plan['splits'][args.split]['town'],
                              reuse_world=True,traffic_cache_dir=episode,owned_episode=episode,
                              **capture_options(plan)) as capture:
                collect_trials(root,spec,args.split,steps,m,capture,args.trial_limit)


if __name__=='__main__':
    main()
