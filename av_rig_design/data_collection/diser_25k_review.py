"""Summarize a natively verified DISeR prefix without approving collection.

The caller holds the dataset lease and runs native recovery/verification first.
This reader checks saved label consistency and binds coverage to file hashes.
It does not repeat calibration, geometry, or whole-cell annotation audits.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from av_rig_design.data_collection import diser_dataset as native
from av_rig_design.data_collection.diser_annotations import _state


def review_records(root, manifest, count=500):
    """Return compact, JSON-friendly QA for exactly the first ``count`` records."""
    if type(count) is not int or count <= 0 or len(manifest['samples']) < count:
        raise ValueError(f'Need {count} admitted records for prefix review')
    rows, split = manifest['samples'][:count], manifest['split']
    statuses, classes, visibility, failures, examples = Counter(), Counter(), Counter(), [], {}
    trials, eligible_trials = set(), set()
    class_trials = {name:set() for name in ('red','yellow','green')}
    measures = []
    for row in rows:
        path = Path(root)/split/row['path']
        try:
            before = path.stat()
            if native.checksum(path) != row['sha256']:
                raise ValueError('Sample SHA differs from verified manifest')
            with np.load(path, allow_pickle=False) as saved:
                vehicle, paint, valid = saved['bev'], saved['lane_bev'], saved['lane_valid']
                if (vehicle.shape != (1,200,200) or paint.shape != vehicle.shape or valid.shape != vehicle.shape
                        or vehicle.dtype != np.uint8 or paint.dtype != np.uint8 or valid.dtype != np.bool_
                        or not np.isin(vehicle,[0,1]).all() or not np.isin(paint,[0,1]).all()
                        or np.any(paint.astype(bool)&~valid)):
                    raise ValueError('Inconsistent vehicle/lane target arrays or validity')
                state, eligible = saved['signal_state'], saved['signal_eligible']
                if (state.shape != () or state.dtype != np.int64 or eligible.shape != () or eligible.dtype != np.bool_):
                    raise ValueError('Invalid signal state/eligibility arrays')
                state, eligible, frame = int(state), bool(eligible), int(saved['snapshot_frame'])
                metadata = json.loads(saved['metadata_json'].item())
            after = path.stat()
            if (before.st_ino,before.st_size,before.st_mtime_ns) != (after.st_ino,after.st_size,after.st_mtime_ns):
                raise ValueError('Sample changed during hash-bound review')
            annotation = metadata['annotations']
            if annotation['frame'] != frame or row['snapshot_frame'] != frame:
                raise ValueError('Annotation frame differs from the saved snapshot')
            lane, signal = annotation['lane'], annotation['signal']
            npaint, nvalid = int(paint.sum()), int(valid.sum())
            negative, unknown = nvalid-npaint, valid.size-nvalid
            if lane['status'] == 'unavailable':
                if nvalid:
                    raise ValueError('Unavailable lane annotation has valid targets')
            elif (lane['paint_cells'],lane['known_negative_cells'],lane['unknown_cells']) != (npaint,negative,unknown):
                raise ValueError('Lane metadata differs from target counts')
            status = signal['status']
            if status not in ('unique','absent','ambiguous','unresolved'):
                raise ValueError('Unknown governing-signal status')
            supported, raw_state = False, -1
            if status == 'unique':
                selected = [v for v in metadata['auxiliary_evidence']['light_records'] if v['id']==signal['signal_id']]
                if len(selected)!=1 or 'state' not in selected[0] or 'state_frame' not in selected[0]:
                    raise ValueError('Unique signal lacks one captured controller')
                raw_state = _state(selected[0].get('state'))
                supported = raw_state >= 0 and selected[0].get('state_frame') == frame
            if eligible != supported or state != (raw_state if supported else -1):
                raise ValueError('Eligibility/class differs from captured same-frame controller state')
            if eligible and (signal.get('state_valid') is not True or signal.get('state_frame') != frame):
                raise ValueError('Eligible signal metadata lacks valid same-frame state')
            views = signal.get('visibility',[])
            for view in views:
                if (view.get('visible') is not None and type(view['visible']) is not bool
                        or view.get('visibility_valid',False) is not (view.get('visible') is not None)):
                    raise ValueError('Visibility and validity disagree')
            category = None
            if eligible:
                if len(views)!=6 and not signal.get('visibility_error'):
                    raise ValueError('Eligible signal needs six visibility records or a reported decoder failure')
                values = [view.get('visible') for view in views]
                category = 'visible' if True in values else ('invisible' if len(values)==6 and all(v is False for v in values) else 'unknown')
                name = ('red','yellow','green')[state]
                classes[name] += 1
                class_trials[name].add(row['trial'])
                eligible_trials.add(row['trial'])
                visibility[category] += 1
            auxiliary = metadata.get('auxiliary_evidence',{})
            errors = [name for name,present in {
                'annotation_decode':annotation.get('error'), 'lane_unavailable':lane['status']=='unavailable',
                'signal_decode':signal.get('error'), 'visibility_decode':signal.get('visibility_error'),
                'auxiliary_acquisition':auxiliary.get('status')=='unavailable',
                'light_inventory_api':auxiliary.get('light_inventory_error'), 'ego_path_api':auxiliary.get('ego_path_error'),
                'ground_negative_decode':lane.get('ground_negatives',{}).get('status')=='unavailable',
            }.items() if present]
            example = dict(sample_id=row['sample_id'],trial=row['trial'],snapshot_frame=frame,path=row['path'],sha256=row['sha256'])
            if errors:
                failures.append(dict(example,reasons=errors))
            for key in [f'association:{status}']+([f'class:{name}',f'visibility:{category}'] if eligible else []):
                if len(examples.setdefault(key,[]))<3:
                    examples[key].append(example)
            statuses[status] += 1
            trials.add(row['trial'])
            measures.append(dict(paint=npaint,negative=negative,valid=nvalid,unknown=unknown,vehicle=int(vehicle.sum())))
        except (KeyError,TypeError,ValueError,OSError) as error:
            raise ValueError(f"Prefix QA failed for {row['sample_id']} ({path}, SHA {row['sha256']}): {error}") from error
    totals = {key:sum(v[key] for v in measures) for key in ('paint','negative','valid','unknown','vehicle')}
    ranges = {key:dict(min=min(v[key] for v in measures),max=max(v[key] for v in measures)) for key in totals}
    blockers = []
    if not sum(classes.values()):
        blockers.append('No eligible governing-signal case in the reviewed prefix')
    if not totals['vehicle']:
        blockers.append('No positive vehicle target in the reviewed prefix')
    if not totals['valid']:
        blockers.append('No valid lane target in the reviewed prefix')
    return dict(review_version=1,split=split,records_reviewed=count,independent_trials=len(trials),
        eligible_signals=sum(classes.values()),eligible_trials=len(eligible_trials),
        eligible_classes={k:classes[k] for k in ('red','yellow','green')},eligible_class_trials={k:len(v) for k,v in class_trials.items()},
        association_status={k:statuses[k] for k in ('unique','absent','ambiguous','unresolved')},
        eligible_visibility={k:visibility[k] for k in ('visible','invisible','unknown')},
        lane=dict(paint_cells=totals['paint'],known_negative_cells=totals['negative'],valid_cells=totals['valid'],unknown_cells=totals['unknown'],
                  samples_with_paint=sum(v['paint']>0 for v in measures),samples_with_negatives=sum(v['negative']>0 for v in measures),
                  samples_with_valid=sum(v['valid']>0 for v in measures),ranges={k:ranges[k] for k in ('paint','negative','valid','unknown')}),
        vehicle=dict(positive_cells=totals['vehicle'],empty_targets=sum(v['vehicle']==0 for v in measures),ranges=ranges['vehicle']),
        auxiliary_decode_failures=len(failures),auxiliary_failure_examples=failures[:10],approval_blockers=blockers,
        coverage_gaps=[f'No eligible {k} signal' for k in ('red','yellow','green') if not classes[k]],examples=examples,
        reviewed_population_sha256=native.content_hash(rows),manifest_snapshot_sha256=native.content_hash(manifest),
        dataset_config_sha256=manifest['config_sha256'],
        limits=['Native verifier owns IDs, camera order, frame, cadence, hashes and recovery checks',
                'Frames within a trial are correlated; this is coverage, not perception accuracy or automatic approval'])
