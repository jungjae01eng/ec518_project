"""Camera-designer objectives, separate from supervised PM loss coefficients."""

from av_rig_design.simulation.contracts import _array


def _require_reward_targets(cases, objective, weights):
    """Reject an undefined selected reward before forwarding or changing PM state."""
    required = {objective} if objective in ('vehicle', 'signal') else {task for task, weight in weights.items() if weight}
    if 'signal' in required and not any(bool(_array(case['targets']['signal_eligible']).item()) for case in cases):
        raise ValueError('Evaluation panel has no eligible signal targets')
    if 'lane' in required and not any(_array(case['targets']['lane_valid']).any() for case in cases):
        raise ValueError('Evaluation panel has no known lane targets')


def objective_reward(evaluation, objective, weights):
    """Select reward terms without changing the all-three-loss fitting protocol."""
    selected = {objective: 1.} if objective in ('vehicle', 'signal') else weights
    if objective not in ('vehicle', 'signal', 'joint'):
        raise ValueError('Objective must be vehicle, signal or joint')
    total = 0.
    for task, weight in selected.items():
        if weight:
            score = evaluation['scores'][task]
            if score is None:
                raise ValueError('Evaluation panel has no eligible/known ' + task + ' targets')
            total += weight * score
    return float(total)
