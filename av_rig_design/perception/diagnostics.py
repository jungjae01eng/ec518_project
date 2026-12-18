"""Shared-feature PM for 1–6 calibrated cameras and the original one-update pilot."""

import argparse
import json
from pathlib import Path
import platform
import resource
import sys
from time import monotonic

import numpy as np
import torch

from av_rig_design.output_paths import default_output
from av_rig_design.simulation.labels import load_plan, validate_sample
from .cvt import load_backbone, _sha256
from .losses import multitask_loss
from .model import MultiTaskPerception
from .training import supervised_update, _state_hashes

SOURCE = Path(__file__).resolve().parents[1]
PROJECT = SOURCE.parent


def validate_training_case(inputs, targets, metadata, plan):
    """Reject non-training intersections and diagnostic-only observations."""
    validate_sample(inputs, targets, metadata)
    junction = metadata.get('junction_id')
    if (metadata.get('split') != 'train' or junction not in plan['partitions']['train']
            or junction in plan['partitions']['design_validation'] + plan['partitions']['test']
            or metadata.get('train_eligible') is not True
            or metadata.get('collection') != 'training_label_pilot'
            or metadata.get('map_fingerprint') != plan['map']['canonical_opendrive_sha256']):
        raise ValueError('Use only designated training-pilot observations')


def load_training_pilot(labels, plan_path, review_path):
    """Load only the three hash-matched R/Y/G records covered by the paint review."""
    labels = Path(labels).resolve()
    plan = load_plan(plan_path)
    review = json.loads(Path(review_path).read_text())
    if (review['status'] != 'passed_scoped_label_geometry_with_partial_lane_coverage'
            or (PROJECT / review['source']).resolve() != labels):
        raise ValueError('Require the scoped geometry review for this label directory')

    def check_hash(relative):
        if _sha256(labels / relative) != review['artifact_sha256'].get(relative):
            raise ValueError('Label artifact differs from its review: ' + relative)

    check_hash('manifest.json')
    manifest = json.loads((labels / 'manifest.json').read_text())
    if manifest['config'] != plan:
        raise ValueError('Capture and current label plans differ')
    cases, identities = [], []
    for name in ('red', 'yellow', 'green'):
        for filename in ('inputs.npz', 'targets.npz', 'metadata.json'):
            check_hash(name + '/' + filename)
        with np.load(labels / name / 'inputs.npz', allow_pickle=False) as saved:
            inputs = {key: saved[key] for key in saved.files}
        with np.load(labels / name / 'targets.npz', allow_pickle=False) as saved:
            targets = {key: saved[key] for key in saved.files}
        metadata = json.loads((labels / name / 'metadata.json').read_text())
        validate_training_case(inputs, targets, metadata, plan)
        if metadata['junction_id'] != plan['scene']['junction_id'] or not targets['lane_valid'].any():
            raise ValueError('Require the reviewed pilot junction and known lane cells')
        cases.append(dict(inputs=inputs, targets=targets, metadata=metadata))
        identities.append(dict(case=name, frame=metadata['frame'], junction_id=metadata['junction_id'],
                               split=metadata['split'], lane_valid_cells=int(targets['lane_valid'].sum())))
    # Reuse the collector's matching rules; importing this helper does not use CARLA.
    from av_rig_design.data_collection.capture import validate_matched_cases
    validate_matched_cases(cases)
    if len({item['frame'] for item in identities}) != 3:
        raise ValueError('Require three distinct synchronized R/Y/G observations')
    inputs = {key: torch.from_numpy(np.concatenate([case['inputs'][key] for case in cases]))
              for key in cases[0]['inputs']}
    targets = {key: torch.from_numpy(np.concatenate([case['targets'][key] for case in cases]))
               for key in cases[0]['targets']}
    return inputs, targets, identities


def _scores(predictions, targets):
    """Training-pilot foreground IoU and eligible-signal accuracy; no held-out claim."""
    scores = {}
    for key, target_key in (('bev', 'vehicle_bev'), ('lane', 'lane_bev')):
        prediction = predictions[key].sigmoid() >= .4
        truth = targets[target_key].bool()
        valid = targets['lane_valid'] if key == 'lane' else torch.ones_like(truth)
        intersection = int((prediction & truth & valid).sum())
        union = int(((prediction | truth) & valid).sum())
        scores[key + '_iou'] = intersection / union if union else 0.
    eligible = targets['signal_eligible']
    correct = predictions['signal'].argmax(1) == targets['signal_state']
    scores['signal_accuracy'] = float(correct[eligible].float().mean()) if eligible.any() else None
    return scores


def run_check(args):
    """Verify one fresh-from-weights update, then save and strictly reload its state."""
    started = monotonic()
    output = Path(args.output).absolute()
    if output.is_symlink() or output.exists():
        raise FileExistsError('Diagnostic output must be a new directory')

    # Load the reviewed training batch and compare frozen CVT/wrapper predictions.
    inputs, targets, identities = load_training_pilot(args.labels, args.plan, args.review)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261102)
    cvt = load_backbone(args.checkpoint, image_size=(400, 224)).eval()
    pretrained_state_hashes = _state_hashes(cvt)
    with torch.no_grad():
        original_predictions = cvt(inputs)
    model = MultiTaskPerception(cvt).eval()
    frozen_state_hashes = _state_hashes(model)
    with torch.no_grad():
        predictions_before = model(inputs)
    if (pretrained_state_hashes != _state_hashes(cvt)
            or frozen_state_hashes != _state_hashes(model)
            or any(not torch.equal(original_predictions[key], predictions_before[key])
                   for key in original_predictions)):
        raise AssertionError('Frozen vehicle parity or parameter/buffer preservation failed')
    for key, value in predictions_before.items():
        expected = (3, 3) if key == 'signal' else (3, 1, 200, 200)
        if tuple(value.shape) != expected or not torch.isfinite(value).all():
            raise AssertionError('Invalid PM output: ' + key)

    # Observe the real training graph without changing its losses or optimizer.
    gradient_checks, feature_capture = {}, {}
    def capture_features(module, arguments, features):
        feature_capture['features'] = features
        feature_capture['forwards'] = feature_capture.get('forwards', 0) + 1

    def check_training_graph(module, arguments, predictions):
        loss, per_sample = multitask_loss(predictions, targets)
        if not torch.allclose(loss, sum(per_sample.values()).mean()):
            raise AssertionError('Three eligible samples must reduce to their mean total')
        task_gradient_norms = {}
        for task, values in per_sample.items():
            output_key = 'bev' if task == 'vehicle' else task
            # Stop at each branch's RGB tap, before checkpoint recomputation.
            feature = feature_capture['features'][0 if task == 'signal' else -1]
            feature_grad, logit_grad = torch.autograd.grad(
                values.sum(), (feature, predictions[output_key]), retain_graph=True)
            task_gradient_norms[task] = float(feature_grad.norm())
            if not torch.isfinite(feature_grad).all() or task_gradient_norms[task] <= 0:
                raise AssertionError('Task does not reach shared RGB features: ' + task)
            if task == 'lane' and torch.count_nonzero(logit_grad[~targets['lane_valid']]):
                raise AssertionError('Unknown lane cells contributed gradients')
        sample_logit_gradient_norms = []
        for index in range(3):
            sample_loss = sum(values[index] for values in per_sample.values())
            sample_logit_gradients = torch.autograd.grad(
                sample_loss, (predictions['bev'], predictions['lane'], predictions['signal']), retain_graph=True)
            sample_logit_gradient_norms.append(float(
                torch.stack([gradient.norm() for gradient in sample_logit_gradients]).norm()))
            if (any(not torch.isfinite(gradient).all() for gradient in sample_logit_gradients)
                    or sample_logit_gradient_norms[-1] <= 0):
                raise AssertionError('A sample did not contribute to prediction gradients')
        gradient_checks.update(
            task_rgb_feature_gradient_norms=task_gradient_norms,
            sample_logit_gradient_norms=sample_logit_gradient_norms,
            task_rgb_feature_taps=dict(vehicle='deepest', lane='deepest', signal='shallowest'),
            mode='train',
            unknown_lane_gradient_zero=True,
            batch_reduction_matches=True)

    # New heads need fresh optimization state; this is not resuming CVT training.
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-7, weight_decay=1e-10)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=4e-4, total_steps=1000000, div_factor=10, pct_start=.3,
        final_div_factor=10, cycle_momentum=False)
    learning_rate_used = optimizer.param_groups[0]['lr']
    handles = [cvt.encoder.backbone.register_forward_hook(capture_features),
               model.register_forward_hook(check_training_graph)]
    # Take one real update; hooks inspect its graph and are always removed afterward.
    try:
        update = supervised_update(model, inputs, targets, optimizer, scheduler)
    finally:
        for handle in handles:
            handle.remove()
    if model.training or any(module.training for module in model.modules()) or feature_capture['forwards'] != 1:
        raise AssertionError('Expected one RGB extraction and evaluation restoration')
    if scheduler.last_epoch != 1 or any(int(state['step']) != 1 for state in optimizer.state.values()):
        raise AssertionError('Expected exactly one optimizer/scheduler step')

    # Check parameter-name prefixes; AdamW uses one optimizer parameter group here.
    changed_parameter_counts, parameter_gradient_norms = {}, {}
    trained_state_hashes = _state_hashes(model)
    for parameter_prefix in ('cvt.encoder.backbone.', 'cvt.encoder.cross_views.',
                             'cvt.to_logits.', 'lane_head.', 'signal_head.'):
        parameters = [(name, value) for name, value in model.named_parameters()
                      if name.startswith(parameter_prefix)]
        changed_parameter_counts[parameter_prefix] = sum(
            frozen_state_hashes[name] != trained_state_hashes[name] for name, _ in parameters)
        parameter_gradient_norms[parameter_prefix] = float(torch.stack([
            parameter.grad.norm() for _, parameter in parameters if parameter.grad is not None
        ]).norm())
        if (changed_parameter_counts[parameter_prefix] == 0
                or not np.isfinite(parameter_gradient_norms[parameter_prefix])
                or parameter_gradient_norms[parameter_prefix] <= 0):
            raise AssertionError('Expected finite gradients and changed parameters: ' + parameter_prefix)
    with torch.no_grad():
        predictions_after = model(inputs)
    if any(not torch.isfinite(value).all() for value in predictions_after.values()):
        raise AssertionError('Nonfinite scoring output after update')

    # Save a disposable training check, including the fresh optimizer and scheduler.
    checkpoint_path = output / 'disposable_training_check.pt'
    checkpoint = dict(
        model=model.state_dict(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        optimizer_steps=1,
        torch_rng_state=torch.get_rng_state(),
        image_size=[400, 224],
        purpose='disposable_training_check',
        loss_weights=dict(vehicle=1., lane=1., signal=1.),
        source_checkpoint_sha256=_sha256(args.checkpoint),
        label_review_sha256=_sha256(args.review))
    torch.save(checkpoint, checkpoint_path)

    # Rebuild a separate model/optimizer pair and verify the saved training state.
    restored = MultiTaskPerception(load_backbone(args.checkpoint, image_size=(400, 224))).eval()
    saved = torch.load(checkpoint_path, map_location='cpu')
    restored.load_state_dict(saved['model'])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=4e-7, weight_decay=1e-10)
    restored_scheduler = torch.optim.lr_scheduler.OneCycleLR(
        restored_optimizer, max_lr=4e-4, total_steps=1000000, div_factor=10, pct_start=.3,
        final_div_factor=10, cycle_momentum=False)
    restored_optimizer.load_state_dict(saved['optimizer'])
    restored_scheduler.load_state_dict(saved['scheduler'])
    with torch.no_grad():
        restored_predictions = restored(inputs)
    # Torch 1.11 saves this bound method; compare its function, not object identity.
    scheduler_state = scheduler.state_dict()
    restored_scheduler_state = restored_scheduler.state_dict()
    anneal = scheduler_state.pop('anneal_func')
    restored_anneal = restored_scheduler_state.pop('anneal_func')
    if (_state_hashes(model) != _state_hashes(restored)
            or any(not torch.equal(predictions_after[key], restored_predictions[key]) for key in predictions_after)
            or restored_scheduler_state != scheduler_state or restored_anneal.__func__ is not anneal.__func__
            or restored_optimizer.state_dict()['param_groups'] != optimizer.state_dict()['param_groups']):
        raise AssertionError('Diagnostic checkpoint reload mismatch')
    for parameter, restored_parameter in zip(model.parameters(), restored.parameters()):
        for key, value in optimizer.state.get(parameter, {}).items():
            if not torch.equal(torch.as_tensor(value), torch.as_tensor(restored_optimizer.state[restored_parameter][key])):
                raise AssertionError('Optimizer state did not reload exactly')

    np.savez_compressed(output / 'predictions.npz', **{
        phase + '_' + key: value.detach().numpy()
        for phase, predictions in (('before', predictions_before), ('after', predictions_after))
        for key, value in predictions.items()})

    # Record the tested contracts, update evidence and limited training-pilot scores.
    report = dict(
        status='passed',
        purpose='one_update_training_pilot',
        samples=identities,
        prediction_inputs=list(inputs),
        output_shapes={key: list(value.shape) for key, value in predictions_after.items()},
        vehicle_parity=True,
        frozen_parameters_and_buffers_unchanged=True,
        strict_pretrained_tensors=len(cvt.state_dict()),
        one_shared_rgb_forward=True,
        optimizer='fresh AdamW',
        optimizer_steps=1,
        scheduler='OneCycleLR',
        scheduler_steps=1,
        scheduler_horizon=1000000,
        learning_rate_used=learning_rate_used,
        learning_rate_next=optimizer.param_groups[0]['lr'],
        loss_weights=checkpoint['loss_weights'],
        update=update,
        gradients=parameter_gradient_norms,
        changed_parameter_tensors=changed_parameter_counts,
        graph_checks=gradient_checks,
        scoring_mode='eval/no_grad',
        before_scores=_scores(predictions_before, targets),
        after_scores=_scores(predictions_after, targets),
        checkpoint=str(checkpoint_path),
        checkpoint_reload_exact=True,
        source_checkpoint_sha256=checkpoint['source_checkpoint_sha256'],
        python=sys.executable,
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        device='cpu',
        seed=20261102,
        seconds=monotonic()-started,
        peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        limitations='Three correlated train143 records; partial lane truth; random new heads; no held-out accuracy, CARLA or PPO run')
    (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--labels', type=Path, required=True, help='Saved pilot directory matching --review')
    parser.add_argument('--plan', type=Path, default=SOURCE / 'configs/multitask_labels.yaml')
    parser.add_argument('--review', type=Path, required=True, help='Scoped geometry-review JSON matching the saved pilot')
    parser.add_argument('--checkpoint', type=Path, default=PROJECT / 'assets/checkpoints/cvt_nuscenes_vehicles_50k.ckpt')
    parser.add_argument('--output', type=Path, help='New run directory (default: outputs/archive/runs/diagnostics/<timestamp>_pm-update; America/New_York time)')
    args = parser.parse_args()
    if args.output is None:
        args.output = default_output('diagnostics', 'pm-update')
    report = run_check(args)
    print(json.dumps({key: report[key] for key in ('status', 'optimizer_steps', 'update', 'checkpoint', 'seconds', 'peak_RSS_KiB')}))


if __name__ == '__main__':
    main()
