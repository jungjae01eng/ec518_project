"""Manual 2×2 NPC-density/camera-rig diagnostic with frozen native perception.

This diagnostic owns no simulator process. Only ``capture --exclusive-server``
connects to a separately allocated local CARLA server. Training is never run.
"""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = REPO / 'outputs/diagnostics/ppo-second-camera-inputs.8oZAn1'
DEFAULT_CODE = REPO / '.tools/worktrees/v2-stage1'
ARCHIVE = REPO / 'outputs/archive/collaboration/20261204_203101_yjpark86.DaFWAC/project/outputs'
CHECKPOINTS = {
    'stage1_donor': (ARCHIVE / 'stage1/20261128_004205_vehicle-10k-scratch/checkpoints/epoch-27-step-17500.ckpt',
                     '6882e53c63948eb26c1e6db2bf3105f7014def071feee261ae9f2dc5de06e676'),
    'stage2': (ARCHIVE / 'stage2/stage2-10k-5epochs-9035149/step_checkpoints/epoch=4-step=25000.ckpt',
               'bb81244cca120061d91552d8805548adacaac46876d121d3bfc290a78d7b781b'),
    'v2': (REPO / 'outputs/imports/scc-job-9120376/run/checkpoints/last.ckpt',
           'f7537b0071e7b0e45980bcfae1a3534a0efb2a9a20e386ec4b2ab826031a0ebd'),
}
GRID = dict(height=200, width=200, h_meters=100., w_meters=100., offset=0.)
SHARED_SOURCE = ('data_collection/capture.py', 'simulation/carla.py', 'simulation/labels.py',
                 'simulation/annotations.py', 'simulation/provider.py', 'simulation/contracts.py',
                 'data_collection/diser_rigs.py', 'camera_design/space.py')


def digest(path):
    """Hash files without loading camera archives into memory."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.shape, value.dtype)).encode() + value.tobytes()).hexdigest()


def write_json(path, value):
    """Publish only new diagnostic files; never replace an existing result."""
    with Path(path).open('x') as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')


def configure_code(code):
    """Use the native V2 factory, with the unchanged shared capture implementation."""
    code = Path(code).resolve()
    imported = sys.modules.get('av_rig_design')
    if imported is not None:
        package_paths = [Path(value).resolve() for value in imported.__path__]
        if package_paths != [code/'av_rig_design']:
            raise RuntimeError('Start a fresh Python process before selecting the native V2 package')
    for relative in SHARED_SOURCE:
        if digest(REPO / 'av_rig_design' / relative) != digest(code / 'av_rig_design' / relative):
            raise ValueError('Main/V2 shared source differs: ' + relative)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('TORCH_HOME', str(REPO / '.cache/torch'))
    sys.path[:0] = [str(code), str(code / 'av_rig_design/cross_view_transformers')]


def read_raw(path):
    with np.load(path, allow_pickle=False) as saved:
        raw = {key: saved[key].copy() for key in saved.files if key != 'metadata_json'}
        raw['metadata'] = json.loads(saved['metadata_json'].item())
    return raw


def save_raw(path, raw):
    """Atomically install one immutable raw capture, including its provenance."""
    path = Path(path)
    payload = {key: np.asarray(value) for key, value in raw.items() if key != 'metadata'}
    payload['metadata_json'] = np.array(json.dumps(raw['metadata'], sort_keys=True, allow_nan=False))
    if any(value.dtype.hasobject for value in payload.values()):
        raise ValueError('Raw capture must not require pickle')
    fd, name = tempfile.mkstemp(prefix='.capture-', suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **payload)
        os.link(name, path)  # Atomic publication, refusing to overwrite a prior capture.
    finally:
        os.unlink(name)


def nested_indices(seed, count=15, keep=2):
    """Select a uniform nested low-density subset, without geometry-based selection."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x535542]))
    return sorted(int(i) for i in rng.choice(count, keep, replace=False))


def replay_records(raw, indices=None):
    """Preserve blueprint, color and measured pose; actor IDs are episode-local."""
    actors = raw['metadata']['npc_actors']
    indices = range(len(actors)) if indices is None else indices
    return [dict(blueprint=actors[i]['blueprint'], color=actors[i]['color'],
                 pose=actors[i]['world_pose_carla']) for i in indices]


def assert_scene_match(reference, candidate, indices=None):
    """Check actual geometry after replay, not merely identical RNG seeds."""
    for key in ('ego_world_pose_carla', 'static_vehicle_boxes_world_carla', 'static_vehicle_boxes_ego_carla'):
        if np.shape(reference[key]) != np.shape(candidate[key]) or not np.allclose(reference[key], candidate[key], atol=2e-4, rtol=0):
            raise ValueError('Scene geometry changed: ' + key)
    a, b = reference['metadata'], candidate['metadata']
    for key in ('map_fingerprint', 'approach_id', 'weather', 'actual_signal_state', 'static_vehicle_geometry_sha256', 'ego_blueprint', 'ego_color'):
        if a[key] != b[key]:
            raise ValueError('Scene state changed: ' + key)
    for key in ('fixed_delta_seconds','synchronous_mode','no_rendering_mode'):
        if a['world_settings'][key] != b['world_settings'][key]:
            raise ValueError('Capture world setting changed: '+key)
    selected = reference['npc_vehicle_boxes_ego_carla']
    if indices is not None:
        selected = selected[indices]
    if selected.shape != candidate['npc_vehicle_boxes_ego_carla'].shape or not np.allclose(
            selected, candidate['npc_vehicle_boxes_ego_carla'], atol=2e-4, rtol=0):
        raise ValueError('Recorded NPC footprints changed')
    intended, actual = replay_records(reference, indices), replay_records(candidate)
    if len(intended) != len(actual):
        raise ValueError('Recorded NPC count changed')
    for first, second in zip(intended, actual):
        if first['blueprint'] != second['blueprint'] or first['color'] != second['color'] or not np.allclose(
                first['pose'], second['pose'], atol=2e-4, rtol=0):
            raise ValueError('Recorded NPC identity or pose changed')
    if indices is None and not np.array_equal(reference['bev'], candidate['bev']):
        raise ValueError('Rig change altered vehicle target')


def metric_counts(probability, target, valid=None, threshold=.4):
    """Use the native global foreground-count convention; undefined precision is null."""
    target = np.asarray(target, bool).squeeze()
    predicted = np.asarray(probability).squeeze() >= threshold
    valid = np.ones_like(target) if valid is None else np.asarray(valid, bool).squeeze()
    if predicted.shape != target.shape or valid.shape != target.shape:
        raise ValueError('Metric shapes differ')
    tp, fp, fn = int((predicted & target & valid).sum()), int((predicted & ~target & valid).sum()), int((~predicted & target & valid).sum())
    return dict(tp=tp, fp=fp, fn=fn, iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                predicted_positive=tp+fp, actual_positive=tp+fn, valid_cells=int(valid.sum()))


def paired_effects(rows):
    """Compute within-block rig/density differences and their difference-in-differences."""
    grouped = {}
    for row in rows:
        key = (row['site'], row['seed'], row['model'], row['threshold'])
        group=grouped.setdefault(key,{})
        condition=(row['density'],row['rig'])
        if condition in group:
            raise ValueError('Duplicate factorial condition')
        group[condition]=row
    effects = []
    for (site, seed, model, threshold), group in sorted(grouped.items()):
        if set(group) != {(2, 'random'), (2, 'canonical'), (15, 'random'), (15, 'canonical')}:
            raise ValueError('Incomplete factorial block')
        result = dict(site=site, seed=seed, model=model, threshold=threshold)
        for task in ('vehicle', 'lane'):
            values = {key: row[task]['iou'] for key, row in group.items()}
            low = values[2, 'canonical']-values[2, 'random']
            high = values[15, 'canonical']-values[15, 'random']
            random = values[15, 'random']-values[2, 'random']
            canonical = values[15, 'canonical']-values[2, 'canonical']
            result[task] = dict(rig_effect_at_2=low, rig_effect_at_15=high,
                density_effect_random=random, density_effect_canonical=canonical,
                mean_rig_effect=(low+high)/2, mean_density_effect=(random+canonical)/2,
                interaction=high-low)
        effects.append(result)
    return effects


def visibility_regions(raw, semantic_tags):
    """Classify vehicle footprints conservatively using annotation-only surface evidence.

    A matched semantic/depth point proves some surface is visible. All-view
    out-of-frustum proves nonvisibility. Occluded/unresolved in-frustum vehicles
    stay unknown. This is footprint-level, not visibility of every BEV cell.
    """
    from av_rig_design.simulation.labels import build_vehicle_bev, signal_visibility, _head_box_coordinates
    boxes = raw['vehicle_boxes_ego_carla']
    ego = raw['ego_world_pose_carla']
    points_by_view = []
    for K, E, semantic, depth in zip(raw['intrinsics'], raw['extrinsics'], raw['camera_semantic_ids'], raw['camera_depth_m']):
        ys, xs = np.nonzero(np.isin(semantic, semantic_tags) & np.isfinite(depth) & (depth > 0) & (depth < 999))
        rays = np.linalg.inv(K) @ np.vstack((xs+.5, ys+.5, np.ones(len(xs))))
        optical = rays * depth[ys, xs]
        transform = ego @ np.diag([1., -1., 1., 1.]) @ np.linalg.inv(E)
        points_by_view.append((transform[:3, :3] @ optical + transform[:3, 3, None]).T)
    regions = {name: np.zeros((200, 200), bool) for name in ('visible', 'nonvisible', 'unknown')}
    evidence = []
    for box in boxes:
        world = (ego @ box)[:3].T
        in_fov, matched, valid = [], 0, True
        try:
            origin, axes, lengths = _head_box_coordinates(world)
            for K, E, points in zip(raw['intrinsics'], raw['extrinsics'], points_by_view):
                projection = signal_visibility([world], K, E, ego, 400, 224)
                in_fov.append(projection['in_fov'])
                local = (points-origin) @ axes.T
                matched += int(((local >= -.1) & (local <= lengths+.1)).all(1).sum())
        except ValueError:
            valid = False
        group = ('visible' if valid and matched else 'nonvisible' if valid and in_fov and not any(in_fov) else 'unknown')
        footprint = build_vehicle_bev(np.asarray([box]), GRID).squeeze().astype(bool)
        regions[group] |= footprint
        evidence.append(dict(group=group, matched_surface_pixels=matched, in_fov=in_fov, footprint_cells=int(footprint.sum())))
    # Conflicting overlapping boxes cannot safely assign a cell to one visibility group.
    conflict = sum(mask.astype(np.uint8) for mask in regions.values()) > 1
    for name in ('visible', 'nonvisible'):
        regions[name] &= ~conflict
    regions['unknown'] |= conflict
    return regions, evidence


def source_files(code, assets, canonical):
    """Pin all local source modules and the small external acquisition assets."""
    paths = [Path(__file__).resolve()]
    paths += list((Path(code)/'av_rig_design').rglob('*.py'))
    paths += [p for p in Path(assets).rglob('*') if p.is_file()]
    paths += [Path(canonical)/'manifest.json']
    return {str(p.resolve()): digest(p) for p in sorted(set(paths))}


def load_plan(output):
    path = Path(output)/'plan.json'
    if digest(path) != (Path(output)/'plan.sha256').read_text().strip():
        raise ValueError('Prepared plan changed')
    plan = json.loads(path.read_text())
    for path, expected in plan['protected_files'].items():
        if digest(path) != expected:
            raise ValueError('Protected input/source changed: ' + path)
    configure_code(plan['model_code'])
    return plan


def prepare(args):
    """Freeze all acquisition choices before the manual simulator run."""
    configure_code(args.model_code)
    from av_rig_design.simulation.provider import _read_assets
    from av_rig_design.simulation.annotations import _verify_raw
    from av_rig_design.data_collection.diser_rigs import paper_uniform_rig, paper_rig_spec
    from av_rig_design.camera_design.space import validate_rig
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    setup = args.inputs.resolve()/'ppo_vehicle_lane_54'
    canonical, assets_path = setup/'canonical_9081793', setup/'assets'
    config, assets, _ = _read_assets(assets_path)
    manifest = json.loads((canonical/'manifest.json').read_text())
    if manifest.get('status') != 'verified' or manifest.get('protocol') != 'canonical_static_lane_v1':
        raise ValueError('Canonical annotations have not passed their original admission')
    rigs = dict(random=paper_uniform_rig(args.rig_seed).tolist(), canonical=validate_rig(manifest['annotation_rig']))
    for rig in rigs.values():
        if len(validate_rig(rig)) != 6:
            raise ValueError('Every scored condition requires six cameras')
    protected = source_files(args.model_code, assets_path, canonical)
    checkpoints = {}
    for name, (path, expected) in CHECKPOINTS.items():
        if digest(path) != expected:
            raise ValueError('Checkpoint identity differs: ' + name)
        checkpoints[name] = str(path)
        protected[str(path)] = expected
    sites = {}
    for role in ('train', 'design_validation'):
        spec = next(s for s in manifest['panels'][role] if s['signal_state'] == 0)
        record = next(r for r in manifest['raw_records'] if r['path'] == 'raw/pass_0/'+role+'/case_0.npz')
        path = canonical/record['path']
        if digest(path) != record['sha256']:
            raise ValueError('Canonical reference hash differs')
        protected[str(path)] = record['sha256']
        raw = read_raw(path)
        _verify_raw(raw, raw['metadata'], spec, assets[role]['masks'][spec['approach_id']], np.asarray(rigs['canonical']))
        sites[role] = dict(spec=spec, reference=str(path), map_name=assets[role]['catalog']['map_name'])
    blocks = [dict(site=site, seed=seed, subset_indices=nested_indices(seed),
                   rig_order=['canonical', 'random'] if index % 2 == 0 else ['random', 'canonical'])
              for site in sites for index, seed in enumerate(args.seeds)]
    plan = dict(version=1, status='prepared_not_captured', model_code=str(args.model_code.resolve()),
        assets=str(assets_path), checkpoints=checkpoints, protected_files=protected, sites=sites,
        rigs=rigs, rig_seed=args.rig_seed, rig_sampler=paper_rig_spec(), blocks=blocks,
        capture_count=len(blocks)*4, model_inferences=len(blocks)*8, thresholds=[.4, .5],
        vehicle_targets='NPC plus static map vehicle components, excluding ego; unchanged full BEV metric',
        lane_targets='Pinned canonical lane and lane_valid for each site after ego/static geometry verification; raw current teacher retained',
        visibility='Semantic+depth-confirmed visible vehicle footprints; all-camera out-of-frustum nonvisible; otherwise unknown',
        acquisition='Static canonical capture protocol, not native moving-traffic reproduction. Fifteen sampled NPCs, uniformly selected nested two, replayed exactly across rigs.',
        effect_signs=dict(rig='canonical minus random', density='15 minus 2', interaction='rig effect at 15 minus rig effect at 2'),
        limitations=['One fixed random rig; no population-level random-rig claim',
                    'Two existing canonical sites, three seeded layouts each; diagnostic, not untouched test',
                    'Sequential six-view captures; geometry/targets match but rendered exposure may differ',
                    '15-NPC layout must be sampled before its nested 2-NPC replay; density capture order not counterbalanced'])
    write_json(output/'plan.json', plan)
    (output/'plan.sha256').write_text(digest(output/'plan.json')+'\n')
    print(json.dumps({k:plan[k] for k in ('status','capture_count','model_inferences','limitations')}, indent=2))


def condition_path(output, block, density, rig):
    return Path(output)/'captures'/f"{block['site']}-{block['seed']}-n{density}-{rig}.npz"


def verify_capture(raw, plan, block, density, rig, assets):
    """Admit frame, calibration, target and pinned static-scene identity together."""
    from av_rig_design.simulation.annotations import _verify_raw
    from av_rig_design.simulation.contracts import rig_calibration
    spec = dict(plan['sites'][block['site']]['spec'], scene_seed=block['seed'])
    proof = _verify_raw(raw, raw['metadata'], spec,
        assets[block['site']]['masks'][spec['approach_id']], np.asarray(plan['rigs'][rig]))
    K, E = [value[0] for value in rig_calibration(plan['rigs'][rig])]
    if not np.allclose(raw['intrinsics'], K, atol=3e-5, rtol=0) or not np.allclose(raw['extrinsics'], E, atol=2e-4, rtol=0):
        raise ValueError('Actual calibration differs from requested rig')
    reference = read_raw(plan['sites'][block['site']]['reference'])
    for key in ('ego_world_pose_carla','static_vehicle_boxes_world_carla','static_vehicle_boxes_ego_carla'):
        if np.shape(reference[key]) != np.shape(raw[key]) or not np.allclose(reference[key],raw[key],atol=2e-4,rtol=0):
            raise ValueError('Pinned lane geometry changed: '+key)
    for key in ('map_fingerprint','static_vehicle_geometry_sha256'):
        if reference['metadata'][key] != raw['metadata'][key]:
            raise ValueError('Pinned lane scene identity changed: '+key)
    if len(raw['npc_vehicle_boxes_ego_carla']) != density or raw['metadata']['actual_npcs'] != density:
        raise ValueError('NPC density differs')
    proof.update(vehicle_target_sha256=array_hash(raw['bev']), pinned_lane_sha256=array_hash(reference['lane_bev']),
                 pinned_lane_valid_sha256=array_hash(reference['lane_valid']))
    return proof


def capture(args):
    """Capture the finite prepared panel on a manually allocated exclusive server."""
    if args.host not in ('127.0.0.1','localhost') or not args.exclusive_server:
        raise ValueError('Use an explicitly exclusive local diagnostic server')
    plan = load_plan(args.output)
    if shutil.disk_usage(args.output).free < 2*1024**3:
        raise RuntimeError('Capture requires at least 2 GiB free for this bounded panel')
    from av_rig_design.simulation.provider import _read_assets, ExclusiveCarlaOwner
    from av_rig_design.data_collection.capture import capture_dataset_sample
    config, assets, _ = _read_assets(plan['assets'])
    destination = args.output/'captures'
    destination.mkdir(exist_ok=True)
    owner = ExclusiveCarlaOwner(args.host,args.port,{k:v['map_name'] for k,v in plan['sites'].items()},owned=True,timeout=30.)
    plan_hash=digest(args.output/'plan.json')
    primary_error=None
    target_hashes={site:{2:[],15:[]} for site in plan['sites']}
    try:
        for block in plan['blocks']:
            site=block['site']; spec=plan['sites'][site]['spec']
            catalog=assets[site]['catalog']; approach=next(a for a in catalog['approaches'] if a['approach_id']==spec['approach_id'])
            high=None; by_density={}
            for density in (15,2):
                first=None
                for rig in block['rig_order']:
                    path=condition_path(args.output,block,density,rig); receipt=path.with_suffix('.json')
                    if path.exists():
                        if not receipt.exists() or digest(path)!=json.loads(receipt.read_text())['sha256'] or json.loads(receipt.read_text()).get('plan_sha256')!=plan_hash:
                            raise ValueError('Incomplete or modified capture; retain for review: '+str(path))
                        raw=read_raw(path)
                    else:
                        client,_=owner.client_for(site)
                        cfg=deepcopy(config);cfg['scene']['npc_count']=[density,density]
                        records=None if high is None else replay_records(high,None if density==15 else block['subset_indices'])
                        with owner.ambient_lights(client,site):
                            raw=capture_dataset_sample(client,cfg,catalog,approach,plan['rigs'][rig],block['seed'],0,
                                lane_negative_valid=assets[site]['masks'][spec['approach_id']],recorded_npcs=records,
                                frame_observer=lambda world,snapshot:dict(snapshot_frame=int(snapshot.frame),world_episode_id=int(world.id)),
                                sensor_receive_timeout=120.)
                        import carla
                        raw['metadata']['capture_runtime']=dict(server_version=client.get_server_version(),
                            client_version=client.get_client_version(),
                            vehicle_semantic_tags={name:int(getattr(carla.CityObjectLabel,name)) for name in config['static_vehicle_classes']})
                        proof=verify_capture(raw,plan,block,density,rig,assets)
                        if high is not None:
                            assert_scene_match(high,raw,None if density==15 else block['subset_indices'])
                        if first is not None:
                            assert_scene_match(first,raw)
                        save_raw(path,raw);write_json(receipt,dict(sha256=digest(path),plan_sha256=plan_hash,verification=proof))
                    verify_capture(raw,plan,block,density,rig,assets)
                    if high is not None:
                        assert_scene_match(high,raw,None if density==15 else block['subset_indices'])
                    if first is not None:
                        assert_scene_match(first,raw)
                    first=raw if first is None else first
                    if high is None:high=raw
                    by_density[density]=raw
                    print(path.name,'verified',flush=True)
            # Density must actually change the occupied BEV region, not only actor count.
            low_mask,high_mask=by_density[2]['bev'].astype(bool),by_density[15]['bev'].astype(bool)
            if np.array_equal(low_mask,high_mask) or np.any(low_mask&~high_mask):
                raise ValueError('Density targets must be different with 2-NPC target nested in 15-NPC target')
            for density in (2,15):
                target_hashes[site][density].append(array_hash(by_density[density]['bev']))
        distinct={site:{str(n):len(set(hashes)) for n,hashes in counts.items()} for site,counts in target_hashes.items()}
        if any(counts['15'] != 3 for counts in distinct.values()):
            raise ValueError('Seeds did not produce three content-distinct dense vehicle layouts per site')
        marker=args.output/'capture-complete.json'
        if not marker.exists():write_json(marker,dict(status='passed',captures=plan['capture_count'],distinct_vehicle_masks=distinct,plan_sha256=plan_hash))
    except BaseException as error:
        primary_error=error
        raise
    finally:
        try:
            owner.close()
        except BaseException as cleanup_error:
            if primary_error is None:
                raise
            raise RuntimeError('Capture failed and owner cleanup also failed: '+repr(cleanup_error)) from primary_error


def load_models(plan):
    """Restore native checkpoints strictly; no optimizer state is constructed."""
    import torch
    from cross_view_transformer.common import load_backbone
    from av_rig_design.perception.cvt import load_multitask_from_stage2
    stage2=load_multitask_from_stage2(plan['checkpoints']['stage2'],device='cpu',stage1_checkpoint_path=plan['checkpoints']['stage1_donor'])
    saved=torch.load(plan['checkpoints']['v2'],map_location='cpu')
    if saved.get('epoch')!=39 or saved.get('global_step')!=25000 or saved['hyper_parameters']['model']['_target_']!='av_rig_design.perception.cvt.build_vehicle_lane_cvt':
        raise ValueError('Expected completed native V2 checkpoint')
    v2=load_backbone(plan['checkpoints']['v2'])
    models=dict(stage2=stage2,v2=v2)
    for model in models.values():model.eval();model.requires_grad_(False)
    return models


def score_raw(model,raw,reference,semantic_tags):
    """Feed only RGB/K/E to the frozen model; annotations enter metrics afterward."""
    import torch
    from av_rig_design.perception.training import _state_hashes
    before=_state_hashes(model)
    inputs={k:torch.from_numpy(raw[k].astype(np.float32)[None]/255. if k=='image' else raw[k].astype(np.float32)[None]) for k in ('image','intrinsics','extrinsics')}
    with torch.no_grad():prediction=model(inputs)
    if before!=_state_hashes(model) or any(m.training for m in model.modules()) or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError('Frozen model state changed')
    probabilities={task:prediction[key].sigmoid().cpu().numpy().squeeze() for task,key in [('vehicle','bev'),('lane','lane')]}
    if any(not np.isfinite(p).all() or p.shape!=(200,200) for p in probabilities.values()):
        raise ValueError('Invalid predicted BEV')
    regions,evidence=visibility_regions(raw,semantic_tags)
    rows=[]
    for threshold in (.4,.5):
        row=dict(threshold=threshold,vehicle=metric_counts(probabilities['vehicle'],raw['bev'],threshold=threshold),
                 lane=metric_counts(probabilities['lane'],reference['lane_bev'],reference['lane_valid'],threshold),visibility={})
        for group,mask in regions.items():
            count=metric_counts(probabilities['vehicle'],raw['bev'],mask,threshold)
            row['visibility'][group]={k:count[k] for k in ('tp','fn','recall','actual_positive')}
        rows.append(row)
    return rows,probabilities,evidence


def evaluate(args,smoke=False):
    """Score saved inputs only; smoke uses old captures and is not a factorial result."""
    plan=load_plan(args.output)
    import torch
    import carla
    from av_rig_design.perception.training import _state_hashes
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    tags=[int(getattr(carla.CityObjectLabel,k)) for k in ('Car','Truck','Bus','Train','Motorcycle','Bicycle')]
    result_dir=args.output/('smoke' if smoke else 'evaluation');result_dir.mkdir(exist_ok=False)
    complete=None
    if not smoke:
        complete_path=args.output/'capture-complete.json'
        if not complete_path.is_file():
            raise ValueError('Capture panel incomplete')
        complete=json.loads(complete_path.read_text())
        if complete.get('status')!='passed' or complete.get('captures')!=plan['capture_count'] or complete.get('plan_sha256')!=digest(args.output/'plan.json'):
            raise ValueError('Capture completion receipt differs from prepared plan')
    from av_rig_design.simulation.provider import _read_assets
    _,assets,_=_read_assets(plan['assets'])
    models=load_models(plan);hashes={name:_state_hashes(model) for name,model in models.items()}
    rows=[];saved_maps={};conditions=[];raws={}
    if smoke:
        conditions=[(dict(site=site,seed=plan['sites'][site]['spec']['scene_seed']),15,'canonical',Path(info['reference'])) for site,info in plan['sites'].items()]
    else:
        conditions=[(b,n,r,condition_path(args.output,b,n,r)) for b in plan['blocks'] for n in (2,15) for r in ('random','canonical')]
    for block,density,rig,path in conditions:
        raw=read_raw(path);reference=read_raw(plan['sites'][block['site']]['reference'])
        if not smoke:
            runtime=raw['metadata']['capture_runtime']
            if runtime.get('server_version')!='0.9.15' or runtime.get('client_version')!='0.9.15':
                raise ValueError('Capture client/server version differs from the verified protocol')
            recorded_tags=runtime['vehicle_semantic_tags']
            if sorted(recorded_tags.values())!=sorted(tags):
                raise ValueError('Recorded vehicle semantic IDs differ from evaluation SDK')
            receipt=json.loads(path.with_suffix('.json').read_text())
            if digest(path)!=receipt['sha256'] or receipt.get('plan_sha256')!=digest(args.output/'plan.json'):
                raise ValueError('Capture or prepared-plan hash mismatch')
            verify_capture(raw,plan,block,density,rig,assets)
        raws[block['site'],block['seed'],density,rig]=raw
        for name,model in models.items():
            metrics,probabilities,evidence=score_raw(model,raw,reference,tags)
            for row in metrics:
                row.update(site=block['site'],seed=block['seed'],density=density,rig=rig,model=name,source=str(path),source_sha256=digest(path))
                rows.append(row)
            key=f"{block['site']}-{block['seed']}-n{density}-{rig}-{name}"
            saved_maps[key]=probabilities['vehicle'];write_json(result_dir/(key+'-visibility.json'),evidence)
            print(key,'scored',flush=True)
    for name,model in models.items():
        if _state_hashes(model)!=hashes[name]:raise ValueError('Model parameters or buffers changed')
    effects=[] if smoke else paired_effects(rows)
    responses=[]
    if not smoke:
        counts={site:{str(n):len({array_hash(raws[site,b['seed'],n,'canonical']['bev']) for b in plan['blocks'] if b['site']==site}) for n in (2,15)} for site in plan['sites']}
        if any(values['15']!=3 for values in counts.values()) or counts!=complete.get('distinct_vehicle_masks'):
            raise ValueError('Distinct layout counts differ from admitted capture panel')
        for block in plan['blocks']:
            site,seed=block['site'],block['seed']
            for density in (2,15):
                assert_scene_match(raws[site,seed,density,'random'],raws[site,seed,density,'canonical'])
            for rig in ('random','canonical'):
                low,high=raws[site,seed,2,rig],raws[site,seed,15,rig]
                assert_scene_match(high,low,block['subset_indices'])
                low_mask,high_mask=low['bev'].squeeze().astype(bool),high['bev'].squeeze().astype(bool)
                if np.any(low_mask&~high_mask) or np.array_equal(low_mask,high_mask):
                    raise ValueError('Invalid nested density targets')
                new=high_mask&~low_mask
                for name in models:
                    for threshold in (.4,.5):
                        before=saved_maps[f'{site}-{seed}-n2-{rig}-{name}']>=threshold
                        after=saved_maps[f'{site}-{seed}-n15-{rig}-{name}']>=threshold
                        responses.append(dict(site=site,seed=seed,rig=rig,model=name,threshold=threshold,
                            newly_occupied_cells=int(new.sum()),newly_occupied_detected=int((new&after).sum()),
                            newly_occupied_switched_on=int((new&~before&after).sum()),
                            removed_region_predicted_at_15=int((new&after).sum()),
                            removed_region_predictions_cleared_at_2=int((new&after&~before).sum()),
                            removed_region_predicted_at_2=int((new&before).sum()),
                            prediction_xor=int((before!=after).sum())))
    summary=[]
    for name in models:
        for threshold in (.4,.5):
            subset=[r for r in effects if r['model']==name and r['threshold']==threshold]
            if not subset:continue
            for task in ('vehicle','lane'):
                fields=('mean_rig_effect','mean_density_effect','interaction')
                means={key:float(np.mean([r[task][key] for r in subset])) for key in fields}
                absolute={key:dict(mean=float(np.mean([abs(r[task][key]) for r in subset])),
                                   minimum=float(min(abs(r[task][key]) for r in subset)),
                                   maximum=float(max(abs(r[task][key]) for r in subset))) for key in fields}
                summary.append(dict(model=name,threshold=threshold,task=task,blocks=len(subset),
                    mean_effects=means,absolute_effects=absolute,largest_absolute_mean_effect=max(means,key=lambda key:abs(means[key])),
                    interpretation='Descriptive paired effect for these sites and this one random rig, not statistical significance'))
    # Recheck source/checkpoint/asset hashes after all scoring, before publishing success.
    load_plan(args.output)
    write_json(result_dir/'results.json',dict(status='passed',scope='existing-capture CPU smoke only' if smoke else 'controlled factorial diagnostic',rows=rows,paired_effects=effects,effect_summary=summary,density_responses=responses,semantic_tags=tags,cuda_initialized=torch.cuda.is_initialized()))
    np.savez_compressed(result_dir/'vehicle_probabilities.npz',**saved_maps)
    columns=['site','seed','density','rig','model','threshold','vehicle_iou','vehicle_precision','vehicle_recall','vehicle_predicted_positive','vehicle_actual_positive','lane_iou']
    with (result_dir/'results.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:
            flat={k:row[k] for k in columns[:6]}
            flat.update({'vehicle_'+k:row['vehicle'][k] for k in ('iou','precision','recall','predicted_positive','actual_positive')});flat['lane_iou']=row['lane']['iou'];writer.writerow(flat)
    write_json(result_dir/'complete.json',dict(status='passed',conditions=len(conditions),model_inferences=len(conditions)*2,thresholds=[.4,.5],frozen_state_unchanged=True,cuda_initialized=torch.cuda.is_initialized()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','capture','evaluate','smoke'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,default=DEFAULT_INPUTS)
    parser.add_argument('--model-code',type=Path,default=DEFAULT_CODE)
    parser.add_argument('--rig-seed',type=int,default=20261207)
    parser.add_argument('--seeds',type=int,nargs=3,default=[20261217,20261218,20261219])
    parser.add_argument('--host',default='127.0.0.1');parser.add_argument('--port',type=int,default=2070)
    parser.add_argument('--exclusive-server',action='store_true')
    args=parser.parse_args()
    if len(set(args.seeds))!=3:parser.error('Use three distinct arrangement seeds')
    if args.mode=='prepare':prepare(args)
    elif args.mode=='capture':capture(args)
    else:evaluate(args,smoke=args.mode=='smoke')


if __name__=='__main__':
    main()
