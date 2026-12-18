"""Separate functional recovery admission for SCC jobs 9253112 and 9255169.

Creation only reads JSON and deployment hashes. Verification additionally checks
the native checkpoint payloads in the production environment before training.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


DEPLOY = Path(__file__).resolve().parents[1]
STAGES = ('forward', 'backward', 'postclip', 'postupdate')
COUNTS = {'heldout_control_0': 663, 'heldout_control_1': 2725, 'heldout_control_2': 883,
          'same_process': 30, 'fresh_process': 20}
CHECKPOINTS = (('heldout', 3), ('recovered', 6))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    number = float(value)
    require(math.isfinite(number), 'Nonfinite evidence')
    return number


def read(path, hashes):
    # Pin exactly the bytes parsed. Reject NaN, infinities and overflowed exponents.
    raw = path.read_bytes()
    hashes[str(path)] = sha256(raw).hexdigest()
    return json.loads(raw, parse_float=finite_number, parse_constant=finite_number)


def comparison_metrics(comparison, start, bounds):
    """Retain per-update outputs and losses without fitting numerical tolerances."""
    keys = {f'{i}/{stage}' for i in range(start, 7) for stage in STAGES}
    require(set(comparison) == keys, 'Missing or extra comparison stage')
    for key, row in comparison.items():
        require(row['exact'] is True and row['exact_failures'] == [], 'Discrete state mismatch at ' + key)
        require(row['tensors'] and set(row['tensors']) == set(bounds[key]), 'Tensor inventory mismatch at ' + key)
    result = {}
    for step in range(start, 7):
        tensors = comparison[f'{step}/forward']['tensors']
        if step == start:
            require(all(t['differing_elements'] == 0 for t in tensors.values()), 'Initial forward changed')
        metrics = {}
        for name in ('loss', 'terms.vehicle', 'terms.lane', 'prediction.bev', 'prediction.lane',
                     'probability.bev', 'probability.lane'):
            fields = ['maximum_absolute', 'rms_absolute']
            if name.startswith('prediction.'):
                fields.append('foreground_disagreement')
            metrics[name] = {k: finite_number(tensors[name][k]) for k in fields}
        result[str(step)] = metrics
    return result


def check_updates(trajectory, reference, start):
    """Require matching physical batches, cursor, views and exact restored state."""
    require(trajectory['immediate_restore']['bit_exact'] is True, 'Immediate restoration failed')
    rows = trajectory['updates']
    require([r['step'] for r in rows] == list(range(start, 7)), 'Wrong continuation boundary')
    for row in rows:
        step = row['step']
        other = reference[step - 1]
        for key in ('batch_tensor_sha256', 'sample_ids', 'source_datasets', 'payload_sha256',
                    'global_indices', 'selected_camera_indices', 'sampler'):
            require(row[key] and row[key] == other[key], 'Input or sampler mismatch at ' + key)
        require(row['sample_presentations'] == step * 16 and row['physical_batch'] == 16
                and row['cameras'] == step and row['sampler']['epoch'] == 0
                and row['sampler']['next_batch'] == row['metrics']['scheduler_step'] == step
                and set(row['snapshots']) == set(STAGES), 'Update accounting mismatch')


def review(prior, study):
    """Rebuild the entire reviewed decision from immutable job-specific evidence."""
    prior, study = prior.resolve(), study.resolve()
    require((prior.name, study.name) == ('job-9253112', 'job-9255169'), 'Wrong historical job IDs')
    hashes = {}
    admission = read(prior / 'admission/admission.json', hashes)
    previous = read(prior / 'recovery/comparison.json', hashes)
    require(admission['status'] == 'admitted_without_training' and admission['native_decode']['status'] == 'passed'
            and previous['status'] == 'failed' and previous['initial_state']['bit_exact'] is True
            and previous['immediate_restore']['bit_exact'] is True
            and previous['failed_comparisons'] == ['split_boundary', 'continuation'], 'Prior evidence differs')

    # Recovery3 changes only diagnostic observation and qualification code.
    seed = read(study / 'seed/study.json', hashes)
    identity = dict(seed['identity'])
    diagnostic = identity.pop('recovery_diagnostic')
    old = admission['identity']
    require(seed['status'] == 'passed' and diagnostic['production_admission'] is False
            and diagnostic['prior_admission_sha256'] == hashes[str(prior / 'admission/admission.json')]
            and identity == dict(old, source_sha256=identity['source_sha256']), 'Admission changed')
    runtime = read(study / 'runtime.json', hashes)
    probe = read(study / 'deterministic-probe/probe.json', hashes)
    require(probe['status'] == 'unsupported' and probe['optimizer_updates'] == 0
            and 'upsample_bilinear2d_backward_out_cuda' in probe['failure'], 'Historical strict probe differs')
    read(prior / 'runtime.json', hashes)
    require('A100' in runtime['gpu_name'] and runtime['numerical_backend'] == identity['numerical_backend']
            and diagnostic['prior_runtime_sha256'] == hashes[str(prior / 'runtime.json')], 'Runtime changed')
    for name in ('six-camera', 'six-camera-max-lr'):
        path = prior / name / 'phase.json'
        phase = read(path, hashes)
        require(phase['status'] == 'passed' and phase['identity'] == old and phase['device'] == 'cuda'
                and phase['final_step'] == len(phase['updates']) == 3 and not (path.parent / 'INCOMPLETE').exists()
                and hashes[str(path)] == diagnostic['capacity_receipts'][name], 'Capacity receipt changed')
        for i, row in enumerate(phase['updates'], 1):
            require(row['physical_batch'] == 16 and row['cameras'] == 6 and row['scheduler_step'] == i
                    and row['optimizer_step_counts'] == [i] and row['model_state_finite'] and row['optimizer_state_finite']
                    and (name == 'six-camera' or row['lr'] == .004), 'Invalid stress update')

    # The old envelope failed. Its INCOMPLETE marker is expected only for the assessment.
    envelope_path = study / 'envelope/envelope.json'
    envelope = read(envelope_path, hashes)
    assessment = read(study / 'assessment/assessment.json', hashes)
    require(envelope['status'] == 'locked' and assessment['status'] == 'no_go'
            and assessment['production_qualified'] is False and assessment['exact_restoration'] is True
            and assessment['envelope_sha256'] == hashes[str(envelope_path)]
            and set(assessment['comparisons']) == set(COUNTS), 'Unexpected historical assessment')
    trajectories = {name: read(study / name / 'study.json', hashes)
                    for name in ('heldout', 'recovered', 'control-0', 'control-1', 'control-2')}
    reference = trajectories['heldout']['updates']
    require(len({i for row in reference for i in row['global_indices']}) == 96, 'Repeated or missing records')
    for item in [envelope, assessment, *trajectories.values()]:
        require(item['identity'] == seed['identity'] and item['runtime'] == seed['runtime'], 'Study identity differs')
    for name, item in trajectories.items():
        require(item['status'] == 'passed' and not (study / name / 'INCOMPLETE').exists()
                and item['role'] == name.split('-')[0] and item['final_step'] == 6
                and item['sample_presentations'] == 96, 'Incomplete trajectory ' + name)
        if item['role'] == 'control':
            control = envelope['control_receipts'][int(name[-1])]
            require(control['sha256'] == hashes[str(study / name / 'study.json')], 'Control changed')
        else:
            require(item['envelope_sha256'] == hashes[str(envelope_path)], 'Envelope changed')
        check_updates(item, reference, 4 if name == 'recovered' else 1)
    check_updates(trajectories['heldout']['same_process'], reference, 4)
    for name, step in CHECKPOINTS:
        folder = study / name / f'checkpoint-{step:08d}'
        receipt = read(folder / 'checkpoint.json', hashes)
        require(not (folder / 'INCOMPLETE').exists() and receipt['global_step'] == step
                and set(receipt['sha256']) == {'training.pt'}, 'Invalid checkpoint receipt')

    metrics, peaks = {}, {}
    for name, count in COUNTS.items():
        result = assessment['comparisons'][name]
        start = 1 if name.startswith('heldout') else 4
        require(result['within_envelope'] is False and len(result['failures']) == count
                and all('reason' not in f for f in result['failures'])
                and result['first_recorded_difference']['stage'] == f'{start}/backward', 'Unexpected failures')
        filename = name.replace('heldout_', 'heldout_vs_').replace('_', '-') + '.json'
        comparison = read(study / 'assessment' / filename, hashes)
        metrics[name] = comparison_metrics(comparison, start, envelope['bounds'])
        # Describe the actual peaks without using them as new pass thresholds.
        rows = list(metrics[name].values())
        peaks[name] = {key: {field: max(row[key][field] for row in rows) for field in values}
                       for key, values in rows[0].items()}

    # Bind the deployment independently of the trainer fingerprint.
    manifest = (DEPLOY / 'SOURCE_SHA256SUMS').read_bytes()
    for name, digest in identity['source_sha256'].items():
        require(sha256((DEPLOY / name).read_bytes()).hexdigest() == digest, 'Source changed: ' + name)
    return dict(protocol='bc30k_reviewed_functional_recovery_v1', decision='GO',
                historical_screen='no_go', numerical_equivalence='unqualified',
                deterministic_probe={k: probe[k] for k in ('status', 'optimizer_updates', 'failure')},
                basis='Exact restoration and finite matched continuation. Three controls do not establish joint coverage.',
                prior_job=str(prior), study_job=str(study), identity=identity, runtime=runtime,
                source_manifest_sha256=sha256(manifest).hexdigest(), evidence_sha256=hashes,
                heldout_trajectories=1, calibration_controls=3, envelope_exceedances=COUNTS,
                numerical_peaks=peaks, numerical_metrics=metrics)


def verify(path, digest, job):
    """Require the reviewed bytes, unchanged evidence and an independent new admission."""
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == digest, 'Review digest mismatch')
    receipt = json.loads(raw)
    study = Path(receipt['study_job'])
    require(receipt == review(Path(receipt['prior_job']), study), 'Reviewed evidence changed')
    admission = read(job / 'admission/admission.json', {})
    require(admission['status'] == 'admitted_without_training' and admission['native_decode']['status'] == 'passed'
            and admission['identity'] == receipt['identity'] and read(job / 'runtime.json', {}) == receipt['runtime'],
            'New admission or runtime differs')
    from av_rig_design.perception.stage1_training import verify_checkpoint
    identity = read(study / 'seed/study.json', {})['identity']
    for name, step in CHECKPOINTS:
        saved = verify_checkpoint(study / name / f'checkpoint-{step:08d}', identity)
        require(saved['global_step'] == step, 'Wrong checkpoint step')
    print('Reviewed functional recovery admission verified. Numerical equivalence remains unqualified.', digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    create = commands.add_parser('create')
    for name in ('prior-job', 'study-job', 'output'):
        create.add_argument('--' + name, type=Path, required=True)
    check = commands.add_parser('verify')
    check.add_argument('--review', type=Path, required=True)
    check.add_argument('--sha256', required=True)
    check.add_argument('--job-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'create':
        result = review(args.prior_job, args.study_job)
        data = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
        with args.output.open('xb') as stream:
            stream.write(data)
        print(sha256(data).hexdigest(), args.output)
    else:
        verify(args.review, args.sha256, args.job_dir)


if __name__ == '__main__':
    main()
