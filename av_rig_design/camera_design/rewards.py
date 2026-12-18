"""Camera-designer objectives, separate from supervised PM loss coefficients."""

from av_rig_design.simulation.contracts import _array

REWARD_OBJECTIVES = ('vehicle', 'lane', 'signal', 'joint')


def _require_reward_targets(cases, objective, weights):
    """Reject an undefined selected reward before forwarding or changing PM state."""
    required = {objective} if objective != 'joint' else {task for task, weight in weights.items() if weight}
    if 'signal' in required and not any(bool(_array(case['targets']['signal_eligible']).item()) for case in cases):
        raise ValueError('Evaluation panel has no eligible signal targets')
    native_unknown = bool(cases) and all(case.get('metadata', {}).get('fresh_scene_protocol') ==
        'diser_aligned_vehicle_lane_v1' for case in cases)
    if 'lane' in required and not native_unknown and not any(_array(case['targets']['lane_valid']).any() for case in cases):
        raise ValueError('Evaluation panel has no known lane targets')


def objective_reward(evaluation, objective, weights):
    """Select reward terms without changing the all-three-loss fitting protocol."""
    if objective not in REWARD_OBJECTIVES:
        raise ValueError('Unknown camera reward objective: ' + str(objective))
    selected = weights if objective == 'joint' else {objective: 1.}
    total = 0.
    for task, weight in selected.items():
        if weight:
            score = evaluation['scores'][task]
            if score is None:
                raise ValueError('Evaluation panel has no eligible/known ' + task + ' targets')
            total += weight * score
    return float(total)
