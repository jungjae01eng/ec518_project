"""Frozen panel scoring with pooled foreground counts and signal eligibility."""

import numpy as np
import torch

from av_rig_design.simulation.contracts import _tensor_case, _visibility_group


def evaluate_cases(perception, cases, threshold=.4, *, supervision='multitask'):
    """Pool camera-independent targets and counts over one fixed evaluation panel."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Evaluation threshold must be finite and inside [0,1]')
    if supervision not in ('multitask', 'vehicle', 'vehicle_lane'):
        raise ValueError('Unknown perception supervision mode')
    vehicle_only = supervision == 'vehicle'
    native_lane = (supervision == 'vehicle_lane' and bool(cases) and all(
        case.get('metadata', {}).get('fresh_scene_protocol') == 'diser_aligned_vehicle_lane_v1'
        for case in cases))
    unknown_lane_scenes = 0
    device = next(perception.parameters()).device
    totals = {task: dict(tp=0, fp=0, fn=0, known_cells=0) for task in ('vehicle', 'lane')}
    groups = {name: dict(correct=0, eligible=0) for name in ('visible', 'invisible', 'unknown')}
    signal_correct = signal_eligible = absent_count = 0
    phase_counts = {phase: 0 for phase in ('red', 'yellow', 'green')}
    original_modes = {module: module.training for module in perception.modules()}
    perception.eval()
    # Predictions see RGB/K/E only. Scores use targets after inference completes.
    try:
        with torch.no_grad():
            for case in cases:
                inputs, targets = _tensor_case(case, device, supervision=supervision)
                predictions = perception(inputs)
                task_fields = [('vehicle', 'bev', 'vehicle_bev')]
                if not vehicle_only:
                    task_fields.append(('lane', 'lane', 'lane_bev'))
                for task, key, truth_key in task_fields:
                    logits, truth = predictions[key], targets[truth_key].bool()
                    if logits.shape != truth.shape or not torch.isfinite(logits).all():
                        raise ValueError('Invalid ' + task + ' prediction')
                    valid = targets['lane_valid'].bool() if task == 'lane' else torch.ones_like(truth)
                    if task == 'lane' and not valid.any():
                        unknown_lane_scenes += 1
                    if task == 'lane' and supervision == 'vehicle_lane' and not valid.any() and not native_lane:
                        raise ValueError('Two-task scoring requires known lane cells in every scene')
                    predicted = logits.sigmoid() >= threshold
                    totals[task]['tp'] += int((predicted & truth & valid).sum())
                    totals[task]['fp'] += int((predicted & ~truth & valid).sum())
                    totals[task]['fn'] += int((~predicted & truth & valid).sum())
                    totals[task]['known_cells'] += int(valid.sum())
                if supervision != 'multitask':
                    continue
                logits = predictions['signal']
                if logits.shape != (1, 3) or not torch.isfinite(logits).all():
                    raise ValueError('Invalid signal prediction')
                eligible = bool(targets['signal_eligible'].item())
                correct = eligible and int(logits.argmax(1).item()) == int(targets['signal_state'].item())
                signal_eligible += int(eligible)
                signal_correct += int(correct)
                absent_count += int(not eligible)
                if eligible:
                    phase_counts[('red', 'yellow', 'green')[int(targets['signal_state'].item())]] += 1
                group = _visibility_group(case['metadata'], inputs['image'].shape[1], eligible)
                groups[group]['eligible'] += int(eligible)
                groups[group]['correct'] += int(correct)
    finally:
        for module, training in original_modes.items():
            module.training = training
    scores = {}
    for task, counts in totals.items():
        union = counts['tp'] + counts['fp'] + counts['fn']
        scores[task] = (counts['tp'] / union if union else 0.) if counts['known_cells'] else None
    if vehicle_only:
        # Unsupported tasks have no denominator; unknown signals are not absences.
        scores['signal'] = None
        return dict(scores=scores, counts=dict(vehicle=totals['vehicle'], lane=None, signal=None),
                    signal_visibility=None, signal_observation=None, phase_counts=None,
                    absent_count=None, threshold=threshold, task_scope='vehicle_only',
                    auxiliary_tasks='not_evaluated')
    if supervision == 'vehicle_lane':
        if not totals['vehicle']['known_cells'] or not totals['lane']['known_cells'] and not native_lane:
            raise ValueError('Two-task scoring requires a nonempty labelled evaluation panel')
        # An all-unknown broad-road lane observation contributes zero reward;
        # it is retained, never redrawn, and is not a measured prediction failure.
        if native_lane and not totals['lane']['known_cells']:
            scores['lane'] = 0.
        support = ({'lane_unknown_scenes': unknown_lane_scenes,
                    'empty_lane_convention': 'zero reward and masked zero loss; not measured prediction failure'}
                   if native_lane else {})
        return dict(**support, scores=dict(scores, signal=None), counts=dict(**totals, signal=None),
                    signal_visibility=None, signal_observation=None, phase_counts=None,
                    absent_count=None, threshold=threshold, task_scope='vehicle_lane',
                    auxiliary_tasks='signal_not_evaluated')
    scores['signal'] = signal_correct / signal_eligible if signal_eligible else None
    for counts in groups.values():
        counts['accuracy'] = counts['correct'] / counts['eligible'] if counts['eligible'] else None
    # Unknown visibility remains in the denominator. Bounds describe missing
    # head-surface evidence, not confidence intervals or bulb-state legibility.
    observed = groups['visible']['correct']
    observation = dict(correct_visible=observed, eligible=signal_eligible,
        success=observed/signal_eligible if signal_eligible else None,
        upper=(observed+groups['unknown']['correct'])/signal_eligible if signal_eligible else None,
        definition='correct and verified head-visible / all eligible governing signals')
    return dict(scores=scores, counts=dict(**totals, signal=dict(correct=signal_correct, eligible=signal_eligible)),
                signal_visibility=groups, signal_observation=observation,
                phase_counts=phase_counts, absent_count=absent_count, threshold=threshold)
