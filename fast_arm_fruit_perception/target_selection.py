"""Choose a spatial candidate; group/fruit stages also require separation."""
import numpy as np


def select_candidates(candidates, target, *, key='point_m', require_separation=True):
    if target is None:
        return candidates, None
    point = np.asarray(target['point_m'], dtype=float)
    radius = float(target['radius_m'])
    if point.shape != (3,) or not np.isfinite(point).all() or not 0 < radius <= 0.15:
        raise ValueError('Invalid target anchor or radius')
    ranked = []
    for candidate in candidates:
        value = candidate.get(key)
        if value is None or candidate.get('ambiguous_association', False):
            continue
        distance = float(np.linalg.norm(np.asarray(value)-point))
        if np.isfinite(distance) and distance <= radius:
            ranked.append((distance, candidate))
    ranked.sort(key=lambda item: item[0])
    if not ranked:
        return [], 'selected_target_not_observed'
    if require_separation and len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.005:
        return [], 'selected_target_ambiguous'
    return [ranked[0][1]], None
