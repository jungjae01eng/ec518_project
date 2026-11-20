"""Verify the approved lane negatives for explicitly approved immutable TRAIN captures."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from av_rig_design.data_collection import collector
from av_rig_design.simulation.labels import lane_coverage, validate_dataset_sample


SAMPLE_ID = 'train-0013244'
EVIDENCE_DIR = Path('reviews/amendments/train-0013244-frame-40895')
AMENDMENT_SHA256 = 'f4e0df22207df7152fac87621cfc7cc72193b90d7ef550c6d89e856d8352f772'
DELTA_SHA256 = '9e7be97c376f362f23f198bda6349294002096435fe6029ad4c6931feadbdef6'
PARENT_SHA256 = 'd452a9885944a0fe93ce3979db2a0557d9c55864b9322b8aeff04634b6275f3b'

# Each reviewed capture has its own pinned dossier and replay result.
APPROVALS = {
    SAMPLE_ID: dict(sample_id=SAMPLE_ID, frame=40895, evidence_dir=EVIDENCE_DIR,
        amendment_sha256=AMENDMENT_SHA256, delta_sha256=DELTA_SHA256,
        paint_cells=1560, occluded_cells=701, negative_cells=2815, valid_cells=4375,
        original_valid_cells=3910),
    'train-0019503': dict(sample_id='train-0019503', frame=77436,
        evidence_dir=Path('reviews/amendments/train-0019503-frame-77436'),
        amendment_sha256='e29042767a7c961fd31ed2d4325cebee36e7ac1c6d23624769e51fcdc56d5967',
        delta_sha256='b04b92185204c8c4194e09eaf4846857bd1312eab80f17e75f2615a21a7ce7e9',
        paint_cells=1561, occluded_cells=637, negative_cells=2936, valid_cells=4497,
        original_valid_cells=3975),
}


def _checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Lane amendment evidence checksum mismatch: {path}')
    return data


def load_approval(path):
    """Resolve only dossiers whose complete bytes were explicitly reviewed."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    spec = next((item for item in APPROVALS.values() if item['amendment_sha256'] == digest), None)
    if path.name != 'amendment_v2.json' or spec is None:
        raise ValueError('Lane amendment dossier checksum mismatch')
    review = json.loads(raw)
    if (review['applicability']['sample_id'] != spec['sample_id']
            or review['applicability']['carla_frame'] != spec['frame']):
        raise ValueError('Lane amendment identity differs from its approval')
    return spec, review


def derive_amended_sample(root, evidence_dir=None, *, sample_id=SAMPLE_ID):
    """Replay the approved observation in memory using its frozen collection inputs."""
    root = Path(root)
    evidence = root / APPROVALS[sample_id]['evidence_dir'] if evidence_dir is None else Path(evidence_dir)
    spec, review = load_approval(evidence / 'amendment_v2.json')
    scope, parent = review['applicability'], review['parent']
    delta = np.load(io.BytesIO(_checked_bytes(evidence / 'added_negative_mask.npy', spec['delta_sha256'])),
                    allow_pickle=False)
    plan = json.loads((root / 'generation_config.json').read_text())
    catalog = json.loads((root / 'catalogs/train.json').read_text())
    masks, review_hash = collector.lane_review_masks(root / parent['review'], catalog)
    if (review_hash != PARENT_SHA256 or collector.content_hash(plan) != scope['plan_content_sha256']
            or collector.content_hash(catalog) != scope['catalog_content_sha256']
            or collector.checksum(root / 'collection-admission.json') != parent['original_admission_contract_file_sha256']):
        raise ValueError('Different generation plan, catalog, review or collection contract for lane amendment')
    if collector.checksum(root / scope['rgb_path']) != scope['frame_rgb_sha256']:
        raise ValueError('Preserved RGB evidence differs from the approved frame')
    raw = _checked_bytes(root / scope['capture_path'], scope['frame_capture_sha256'])
    with np.load(io.BytesIO(raw), allow_pickle=False) as source:
        arrays = dict(source)
    meta = json.loads(str(arrays['metadata_json']))
    validate_dataset_sample(arrays)
    collector.validate_sample_identity(arrays, plan, 'train', catalog)
    original = masks[scope['approach_id']]
    if (str(arrays['sample_id']) != spec['sample_id'] or int(arrays['snapshot_frame']) != scope['carla_frame']
            or meta['approach_id'] != scope['approach_id'] or meta['scene_seed'] != scope['scene_seed']
            or meta.get('rejected') is not True or meta.get('rejection_reason') != 'lane_coverage_below_floor'
            or meta['lane_review_sha256'] != review_hash or meta['lane_coverage']['passes']
            or meta['lane_coverage']['total_valid_cells'] != spec['original_valid_cells']
            or not np.array_equal(arrays['teacher_negative_valid'], original)
            or delta.dtype != bool or delta.shape != original.shape or np.any(delta & original)):
        raise ValueError('Lane amendment requires the original rejected observation and a disjoint Boolean delta')
    occluded = original & ~arrays['lane_valid'][0]
    amended = original | delta
    lane, valid, observations = collector.replay_saved_lane(arrays, meta, amended)
    coverage = lane_coverage(lane, valid)
    if (not np.array_equal(lane, arrays['lane_bev']) or int(lane.sum()) != spec['paint_cells']
            or int(occluded.sum()) != spec['occluded_cells'] or valid[0][occluded].any()
            or not np.array_equal(arrays['lane_valid'][0] ^ valid[0], delta)
            or not coverage['passes'] or coverage['negative_cells'] != spec['negative_cells']
            or coverage['total_valid_cells'] != spec['valid_cells']):
        raise ValueError('Preserved-frame replay does not reproduce the reviewed positives, negatives and occlusions')

    # Keep the frozen review on this row as its parent. The amendment describes
    # the only additional negative region and links the row to the original failure.
    del meta['rejected'], meta['rejection_reason']
    for key in ('valid_cells', 'coverage_fraction', 'fully_observed_negative_cells', 'partial_cells'):
        meta['paint'][key] = observations[key]
    meta.update(lane_coverage=coverage, lane_review_amendment={
        'review_revision': review['proposed_review_revision'], 'amendment_sha256': spec['amendment_sha256'],
        'parent_review_sha256': review_hash, 'added_mask_sha256': spec['delta_sha256'],
        'capture_path': scope['capture_path'], 'capture_sha256': scope['frame_capture_sha256'],
        'rgb_path': scope['rgb_path'], 'rgb_sha256': scope['frame_rgb_sha256']})
    arrays.update(teacher_negative_valid=amended, lane_valid=valid, lane_bev=lane,
                  metadata_json=np.array(json.dumps(meta, allow_nan=False)))
    validate_dataset_sample(arrays)
    return arrays


def verify_review_binding(root, arrays, metadata):
    sample_id = str(arrays['sample_id'])
    if 'lane_review_amendment' in metadata:
        if root is None or sample_id not in APPROVALS:
            raise ValueError('Frame-specific lane review cannot be used for another capture')
        expected = derive_amended_sample(root, sample_id=sample_id)
        if set(arrays) != set(expected):
            raise ValueError('Amended sample fields differ from the preserved capture')
        for key, value in expected.items():
            actual = arrays[key]
            if actual.dtype != value.dtype or not np.array_equal(actual, value):
                raise ValueError(f'Amended sample differs from the hash-bound replay: {key}')
        return
    if root is None or metadata.get('lane_review_sha256') != PARENT_SHA256:
        return
    if sample_id not in APPROVALS and not any((root / spec['evidence_dir']).exists() for spec in APPROVALS.values()):
        return
    # A stripped amendment marker must not turn its union into an ordinary mask.
    review_path = root / 'reviews/train/review.json'
    review = json.loads(_checked_bytes(review_path, PARENT_SHA256))
    entry = review['approaches'][metadata['approach_id']]
    source = _checked_bytes(review_path.parent / entry['path'], entry['sha256'])
    ordinary = np.load(io.BytesIO(source), allow_pickle=False)
    actual = arrays['teacher_negative_valid']
    if actual.dtype != ordinary.dtype or not np.array_equal(actual, ordinary):
        raise ValueError('Ordinary capture must retain its original frozen approach mask')
