"""Diagnostic short extrapolation of an independently observed pedicel.

The estimate comes from the visible instance, measured depths and fruit outline.
It never consumes a fitted point, selected stem ID, model output or grasp event
for association. It cannot authorize cutting an unseen section.
"""
import numpy as np

from .point3d import _deproject


MAX_EXTENSION_M = .008


def _line_candidate(sample, inputs):
    import cv2
    _, depth, labels, fruit, group, scale, roi = inputs
    selected = labels[1] == group
    fruit_mask = labels[0] == fruit
    if not fruit or np.count_nonzero(fruit_mask & selected) < 24:
        raise ValueError('no_associated_fruit')
    if np.any(selected & (labels[0] != 0) & ~fruit_mask):
        raise ValueError('multiple_fruits')
    stem = selected & (labels[2] > 0)
    if np.any(stem & (labels[2] == 65535)):
        raise ValueError('overlap')
    ids = np.unique(labels[2][stem])
    if not len(ids):
        raise ValueError('no_stem')
    if len(ids) > 1:
        raise ValueError('multiple_stems')
    count, components, stats, _ = cv2.connectedComponentsWithStats(stem.astype(np.uint8))
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    if count > 2 and stats[order[1], cv2.CC_STAT_AREA] >= 8:
        raise ValueError('disconnected_stem')
    yy, xx = np.nonzero(components == order[0])
    z = depth[yy, xx].astype(float)*scale
    ok = np.isfinite(z) & (z >= .05) & (z <= 1.5)
    if ok.sum() < 16 or ok.mean() < .45:
        raise ValueError('insufficient_depth')
    rays = _deproject(xx+roi[0], yy+roi[1], np.ones(len(xx)), sample)[:, :2].astype(float)
    centre = rays.mean(axis=0)
    eigen, axes = np.linalg.eigh(np.cov(rays.T))
    if eigen[1] < 2.*eigen[0] or eigen[1] <= 0:
        raise ValueError('short_or_branched_stem')
    axis = axes[:, 1]
    # Orient the image line away from the fruit, allowing tilted observations.
    fy, fx = np.nonzero(fruit_mask)
    step = max(1, len(fx)//768)
    fruit_xy = _deproject(fx[::step]+roi[0], fy[::step]+roi[1],
                          np.ones_like(fx[::step]), sample)[:, :2].astype(float)
    side = np.median(fruit_xy, axis=0)-centre
    if side @ axis > 0:
        axis = -axis
    normal = np.array([-axis[1], axis[0]])
    z0 = float(np.median(z[ok]))
    if side @ axis >= 0 or abs(side @ normal)*z0 > .014:
        raise ValueError('axis_misses_fruit')
    along = (rays-centre) @ axis * z0
    lateral = (rays-centre) @ normal * z0
    lo, hi = np.percentile(along, (1, 99))
    if hi - lo < .005:
        raise ValueError('short_stem')
    focal = np.asarray(sample['camera_k']).reshape(3, 3)[0, 0]
    radius = (np.ptp(lateral)+z0/focal)/2
    # A fork, crossing or broad leaf cannot be treated as a single pedicel.
    if not .0005 <= radius <= .0035:
        raise ValueError('width_or_crossing')
    bins = np.clip(((along-lo)/(hi-lo)*6).astype(int), 0, 5)
    edges = []
    for i in range(6):
        idx = bins == i
        if not np.any(idx & ok):
            raise ValueError('depth_gap')
        edges.append((lateral[idx].min(), lateral[idx].max()))
    widths = np.ptp(np.asarray(edges), axis=1)+z0/focal
    if widths.max() > 1.8*np.median(widths) or np.ptp(np.mean(edges, axis=1)) > .0018:
        raise ValueError('unstable_width')
    radius = float(np.median(widths)*.5)
    # Robust axial depth fit with explicit, contiguous measured support.
    keep = ok & (np.abs(z-z0) < .018)
    for _ in range(3):
        if keep.sum() < 14 or keep.sum() < .60*ok.sum():
            raise ValueError('inconsistent_depth')
        slope, intercept = np.linalg.lstsq(
            np.column_stack((along[keep], np.ones(keep.sum()))), z[keep], rcond=None)[0]
        residual = z-(along*slope+intercept)
        keep = ok & (np.abs(residual) <= .0025)
    if keep.sum() < 14 or np.unique(bins[keep]).size < 6:
        raise ValueError('insufficient_support')
    rms = float(np.sqrt(np.mean(residual[keep]**2)))
    if rms > .0015 or abs(slope) > 1.2:
        raise ValueError('poor_fit')
    # For an exposed stem use the measured midpoint. For a hidden base infer
    # its station from the top of the fruit, allowing the natural calyx gap.
    edge = float(np.percentile((fruit_xy-centre) @ axis, 99)*z0+.002)
    base = min(lo, edge)
    station = (base+hi)*.5
    if hi - base > .045 or (lo-base) > .024:
        raise ValueError('unattached_stem')
    station_lo = max(float(along[keep].min()), float(lo))
    projection = max(0., station_lo-station)*np.hypot(1., slope)
    if projection > MAX_EXTENSION_M or projection > hi-lo:
        raise ValueError('extension_too_long')
    ray = np.r_[centre+axis*(station/z0), 1.]
    distance = intercept+slope*station
    tangent = np.r_[axis*distance/z0, 0.] + ray*slope
    tangent /= np.linalg.norm(tangent)
    deeper = ray - tangent*(ray @ tangent)
    point = ray*distance + radius*deeper/np.linalg.norm(deeper)
    if not np.all(np.isfinite(point)) or not .05 <= point[2] <= 1.5:
        raise ValueError('invalid_point')
    return dict(point_camera_m=point.tolist(), axis_camera=tangent.tolist(),
                extrapolation_m=float(projection), fit_rms_m=rms, visible_span_m=float(hi-lo),
                radius_m=radius, support_points=int(keep.sum()), stem_component=int(ids[0]))


def extend_stem(sample, inputs, prediction=None):
    """Return an independent camera-space proposal and optional model agreement."""
    result = dict(status='rejected', point_camera_m=None, agreement_m=None,
                  extrapolation_m=None, fit_rms_m=None, authorized_for_motion=False)
    try:
        result.update(_line_candidate(sample, inputs))
    except ValueError as exc:
        return dict(result, reason=str(exc))
    result.update(status='candidate', reason='extended' if result['extrapolation_m'] else 'visible')
    if prediction is not None:
        point = np.asarray(prediction, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            return dict(result, status='rejected', reason='invalid_prediction')
        delta = point - result['point_camera_m']
        off_axis = delta - np.dot(delta, result['axis_camera'])*np.asarray(result['axis_camera'])
        result.update(agreement_m=float(np.linalg.norm(delta)),
                      model_axis_distance_m=float(np.linalg.norm(off_axis)))
    return result


def fuse_extension_batch(predictions, candidates, axes, extensions, valid, *,
                         weight=.5, limit_mm=12., axial=.5, extension_only=True):
    """Vectorized camera-space fusion for paired offline and runtime inference.

    Only the validation sweep may also evaluate corrections of visible stems.
    At the frozen defaults, correct half the transverse difference and a quarter
    of the axial difference. Reject stale or inconsistent agreement by computing
    it directly from the two points, independent of any recorded metric.
    """
    p, q, direction = (np.asarray(value, dtype=float) for value in (predictions, candidates, axes))
    span = np.asarray(extensions, dtype=float)
    agreement = np.linalg.norm(q-p, axis=1)
    choose = (np.asarray(valid, dtype=bool) & (span <= MAX_EXTENSION_M)
              & ((span > 0.) if extension_only else (span >= 0.))
              & np.isclose(np.linalg.norm(direction, axis=1), 1., rtol=0., atol=1.e-6)
              & (agreement <= limit_mm*.001) & (weight > 0.)
              & (q[:, 2] >= .05) & (q[:, 2] <= 1.5)
              & (p[:, 2] >= .05) & (p[:, 2] <= 1.5))
    fused = p.copy()
    axis = direction[choose]
    shift = (p[choose]-q[choose])
    along = np.sum(shift * axis, axis=1, keepdims=True) * axis
    fused[choose] += weight*(axial*along - shift)
    return fused, choose


def fuse_extension(prediction, proposal):
    """Apply the frozen geometric correction to one model estimate if eligible."""
    p = np.asarray(prediction, dtype=float)
    if not proposal or proposal.get('status') != 'candidate':
        return p
    q = np.asarray(proposal.get('point_camera_m'), dtype=float)
    axis = np.asarray(proposal.get('axis_camera'), dtype=float)
    span = proposal.get('extrapolation_m')
    if (p.shape != (3,) or q.shape != (3,) or axis.shape != (3,)
            or not isinstance(span, (int, float)) or not 0. < span <= MAX_EXTENSION_M):
        return p
    fused, _ = fuse_extension_batch(p[None], q[None], axis[None], [span], [True])
    return fused[0]
