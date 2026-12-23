"""Image-constrained sparse depth localization for a single observed stem.

Only real, current-frame depth samples are fitted. Missing cross-sections are
permitted inside a bounded, bracketed interval; depth is never borrowed from a
fruit, neighbouring instance, old frame, or an unconstrained hole-fill.
"""
from functools import lru_cache
import cv2
import numpy as np
from .sparse_depth_native import hypothesis_scores, image_bins
from .instance_masks import overlap_at


@lru_cache(maxsize=128)
def _depth_pairs(count):
    """Same seed and 96 draws as before; cache only input-independent indices."""
    rng = np.random.default_rng(173)
    pairs = np.asarray([rng.choice(count, 2, replace=False) for _ in range(96)])
    pairs.flags.writeable = False
    return pairs


def _robust_depth_line(t, z, weight, tolerance):
    """RANSAC inverse-depth line; require axial distribution as well as votes."""
    span = float(np.ptp(t))
    if len(t) < 12 or span < 1e-6:
        raise ValueError("insufficient_sparse_depth")
    centre_t = float(np.median(t))
    x = (t - centre_t) / span
    design = np.column_stack((np.ones(len(t)), x))
    groups = np.clip(((x-x.min()) / max(float(np.ptp(x)), 1e-9)*8).astype(int), 0, 7)
    balance = np.bincount(groups, weights=weight, minlength=8)
    weights = weight / np.maximum(balance[groups], 1e-9)
    pairs = _depth_pairs(len(z))
    pairs = pairs[np.abs(x[pairs[:, 0]]-x[pairs[:, 1]]) >= .20]
    a, b = pairs[:, 0], pairs[:, 1]
    slope = (1/z[b]-1/z[a])/(x[b]-x[a])
    intercept = 1/z[a]-slope*x[a]
    models = np.column_stack((intercept, slope))
    scores = hypothesis_scores(x, z, weights, groups, models, tolerance)
    best = None
    if scores is not None:
        eligible = np.flatnonzero((scores[:, 1] >= 4) & (scores[:, 2] >= 12)
                                  & (scores[:, 3] == np.arange(len(scores))))
        if len(eligible):
            # Native sums are sequential; NumPy may use pairwise reduction.
            # Retain every candidate within a conservative forward-error bound
            # and compare those using the original NumPy sum and tie order.
            error = 8 * np.finfo(float).eps * len(z) * float(np.sum(np.abs(weights)))
            high = float(np.max(scores[eligible, 0]))
            finalists = eligible[scores[eligible, 0] >= high-error]
            for row in finalists:
                inv = models[row, 0]+models[row, 1]*x
                prediction = np.divide(1., inv, out=np.full_like(inv, np.inf), where=inv > 0)
                keep = np.abs(z-prediction) <= tolerance
                score = (float(weights[keep].sum()),
                         int(np.count_nonzero(np.bincount(groups[keep], minlength=8))),
                         int(np.count_nonzero(keep)))
                if score[2] >= 12 and score[1] >= 4 and (best is None or score > best[0]):
                    best = score, keep, models[row]
    else:
        # Missing/unsupported native backend keeps the established NumPy path.
        for start in range(0, len(models), 8):
            batch = models[start:start+8]
            inv = batch[:, 0, None]+batch[:, 1, None]*x[None, :]
            prediction = np.divide(1., inv, out=np.full_like(inv, np.inf), where=inv > 0)
            inliers = np.abs(z[None, :]-prediction) <= tolerance
            for row, keep in enumerate(inliers):
                count = int(np.count_nonzero(keep))
                occupied = int(np.count_nonzero(np.bincount(groups[keep], minlength=8)))
                score = (float(weights[keep].sum()), occupied, count)
                if count >= 12 and occupied >= 4 and (best is None or score > best[0]):
                    best = score, keep, batch[row]
    if best is None:
        raise ValueError("no_distributed_sparse_depth_model")
    keep, model = best[1], best[2]
    for _ in range(3):
        w = np.sqrt(weights[keep])
        model = np.linalg.lstsq(design[keep]*w[:, None], (1/z[keep])*w, rcond=None)[0]
        inv = design @ model
        prediction = np.divide(1., inv, out=np.full(len(z), np.inf), where=inv > 0)
        keep = np.abs(z-prediction) <= tolerance
        if np.count_nonzero(keep) < 12 or np.count_nonzero(np.bincount(groups[keep], minlength=8)) < 4:
            raise ValueError("unstable_sparse_depth_model")
    ratio = float(weight[keep].sum()/weight.sum())
    if ratio < .60:
        raise ValueError("ambiguous_or_background_depth")
    rms = float(np.sqrt(np.average((z[keep]-prediction[keep])**2, weights=weights[keep])))
    if rms > tolerance*.75:
        raise ValueError("noisy_sparse_depth_model")
    def predict(station):
        inverse = model[0]+model[1]*(np.asarray(station)-centre_t)/span
        if np.any(inverse <= 0):
            raise ValueError("invalid_sparse_depth_prediction")
        return 1/inverse
    return keep, predict, rms, ratio


def _image_line(region):
    """Use full mask geometry, independently of which depth pixels survived."""
    y, x = np.nonzero(region)
    uv = np.column_stack((x, y)).astype(float)
    centre = np.mean(uv, axis=0)
    vals, vecs = np.linalg.eigh(np.cov(uv.T))
    if vals[-1] / max(vals[0], 1e-6) < 3:
        raise ValueError("not_an_elongated_stem")
    axis = vecs[:, -1]
    normal = np.array([-axis[1], axis[0]])
    station = (uv-centre) @ axis
    transverse = (uv-centre) @ normal
    low, high = np.quantile(station, [.01, .99])
    if high-low < 10:
        raise ValueError("insufficient_image_span")
    edges = np.linspace(low, high+1e-6, min(65, max(9, int((high-low)/2)+1)))
    middle, widths, stations = [], [], []
    # Bins are half-open and disjoint. Sort by station once instead of scanning
    # the whole mask for every bin; quantile and median see the identical points.
    order = np.argsort(station, kind='stable')
    station_sorted, transverse_sorted = station[order], transverse[order]
    bounds = np.searchsorted(station_sorted, edges, side='left')
    bins = image_bins(station_sorted, transverse_sorted, bounds)
    if bins is not None:
        stations = bins[:, 0]
        middle = centre+axis*stations[:, None]+normal*((bins[:, 1]+bins[:, 2])*.5)[:, None]
        widths = bins[:, 2]-bins[:, 1]+1
    else:
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            if hi - lo < 2:
                continue
            # These samples are disjoint and usually only a few pixels wide.
            # Sorting once avoids two general-purpose NumPy quantile/median calls
            # for every cross-section. Linear interpolation matches quantile().
            cross = np.sort(transverse_sorted[lo:hi])
            last = len(cross)-1
            def quantile(fraction):
                position = last*fraction
                lower = int(position)
                delta = position-lower
                if lower == last:
                    return float(cross[last])
                a, b = cross[lower], cross[lower+1]
                return float(a+(b-a)*delta if delta < .5 else b-(b-a)*(1-delta))
            left, right = quantile(.05), quantile(.95)
            centre_index = (lo+hi)//2
            s = float(station_sorted[centre_index]) if (hi-lo)%2 else float(
                (station_sorted[centre_index-1]+station_sorted[centre_index])*.5)
            stations.append(s)
            middle.append(centre+axis*s+normal*((left+right)*.5))
            widths.append(right-left+1)
    if len(middle) < 6 or np.max(np.diff(stations)) > max(5., .15*(high-low)):
        raise ValueError("disconnected_image_centerline")
    return np.asarray(middle), np.asarray(widths)


def _one(region, origin, depth, scale, k, d, distortion_model, config, anchor, fruit_pixels,
         stem_instance_labels=None):
    from .stem_picking import deproject
    from .camera_facing_cylinder import estimate_silhouette_cylinder_center
    from types import SimpleNamespace
    from .instance_masks import project
    from .leaf_separation import separate_stem_region
    x0, y0 = origin
    fruit_pixel = (project(anchor, SimpleNamespace(k=k, d=d, distortion_model=distortion_model))
                   if anchor is not None else
                   np.mean(fruit_pixels, axis=0) if fruit_pixels is not None and len(fruit_pixels) else None)
    if fruit_pixel is not None:
        fruit_pixel = np.asarray(fruit_pixel)-np.array(origin)
    region, leaf = separate_stem_region(region, fruit_pixel)
    line_uv, widths = _image_line(region)
    line_uv += np.array(origin)
    y, x = np.nonzero(region)
    u, v = x+x0, y+y0
    z = depth[v, u].astype(float)*scale
    valid = np.isfinite(z) & (z >= config.min_depth_m) & (z <= config.max_depth_m)
    if valid.sum() < config.sparse_min_support_points:
        raise ValueError("insufficient_sparse_depth")
    distance = cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 3)
    weights = np.minimum(distance[y[valid], x[valid]], 3.)
    u, v, z = u[valid], v[valid], z[valid]
    rays = deproject(u, v, np.ones(len(z)), k, d, distortion_model).astype(float)
    line_rays = deproject(line_uv[:, 0], line_uv[:, 1], np.ones(len(line_uv)),
                         k, d, distortion_model).astype(float)
    _, vectors = np.linalg.eigh(np.cov(line_rays[:, :2].T))
    direction = vectors[:, -1]
    if np.dot(line_rays[-1, :2]-line_rays[0, :2], direction) < 0:
        direction = -direction
    t = rays[:, :2] @ direction
    lt = line_rays[:, :2] @ direction
    if np.any(np.diff(lt) <= 0):
        raise ValueError("folded_image_centerline")
    # Restrict fitting to a local, image-defined interval around the desired cut.
    z0 = float(np.median(z))
    estimated_length = float(np.sum(np.linalg.norm(np.diff(line_rays, axis=0), axis=1))*z0)
    if estimated_length < config.min_length_m:
        raise ValueError("visible_segment_too_short")
    if anchor is not None:
        endpoint = line_rays[[0, -1]]*z0
        reverse = np.linalg.norm(endpoint[-1]-anchor) < np.linalg.norm(endpoint[0]-anchor)
    else:
        if fruit_pixels is None or not len(fruit_pixels):
            raise ValueError("no_fruit_for_association")
        distances = [np.min(np.linalg.norm(fruit_pixels-p, axis=1)) for p in line_uv[[0, -1]]]
        if min(distances) > config.max_fruit_gap_px:
            raise ValueError("no_nearby_fruit")
        reverse = distances[-1] < distances[0]
    fraction = config.offset_m/estimated_length if config.offset_m > 0 else .5
    if not 0 < fraction < 1:
        raise ValueError("cut_offset_outside_usable_segment")
    desired = float(np.interp(1-fraction if reverse else fraction,
                             [0, 1], [lt[0], lt[-1]]))
    window = config.sparse_window_m/max(z0, 1e-6)/2
    local = np.abs(t-desired) <= window
    if local.sum() < config.sparse_min_support_points:
        raise ValueError("insufficient_local_sparse_depth")
    u, v, z, rays, t, weights = (a[local] for a in (u, v, z, rays, t, weights))
    # Preserve the full visible cross-section for independent cylinder proof.
    # The centerline depth fit and displayed inliers use the narrower real-pixel
    # core after leaf filtering; no missing or old depth is synthesized.
    leaf_wide = (u, v, z, t)
    fit_mode = "full_mask"
    if leaf['mode'] == 'filtered':
        centre_u = np.interp(t, lt, line_uv[:, 0])
        centre_v = np.interp(t, lt, line_uv[:, 1])
        width = np.interp(t, lt, widths)
        core = np.hypot(u-centre_u, v-centre_v) <= np.clip(width*.25, 1.5, 3.0)
        if core.sum() < config.sparse_min_support_points:
            raise ValueError('leaf_separation_insufficient_centerline_depth')
        u, v, z, rays, t, weights = (a[core] for a in (u, v, z, rays, t, weights))
        fit_mode = "leaf_centerline"
    try:
        keep, predict, rms, ratio = _robust_depth_line(t, z, weights, config.sparse_depth_residual_m)
    except ValueError as exc:
        if str(exc) != "ambiguous_or_background_depth":
            raise
        # Ignore edge depth outside a narrow image-centreline band on a retry.
        # All samples still belong to the original fruit-owned stem instance.
        centre_u = np.interp(t, lt, line_uv[:, 0])
        centre_v = np.interp(t, lt, line_uv[:, 1])
        local_width = np.interp(t, lt, widths)
        radius_px = np.clip(local_width * .20, 1.0, 1.5)
        core = np.hypot(u-centre_u, v-centre_v) <= radius_px
        if core.sum() < config.sparse_min_support_points:
            raise ValueError("insufficient_centerline_depth_after_contamination") from exc
        u, v, z, rays, t, weights = (a[core] for a in (u, v, z, rays, t, weights))
        keep, predict, rms, ratio = _robust_depth_line(t, z, weights, config.sparse_depth_residual_m)
        if ratio < .80:
            raise ValueError("ambiguous_centerline_depth_after_contamination") from exc
        fit_mode = "centerline_after_depth_contamination"
    if keep.sum() < config.sparse_min_support_points:
        raise ValueError("insufficient_sparse_inliers")
    accepted_t = t[keep]
    lower, upper = float(np.min(accepted_t)), float(np.max(accepted_t))
    original_desired = desired
    if config.offset_m == 0:
        # Prefer the image midpoint, then the nearest actually supported cut interval.
        # Moving along this same visible stem is bounded to 5 mm; fixed offsets never move.
        unique = np.unique(accepted_t)
        proposals = np.r_[desired, (unique[:-1]+unique[1:])/2]
        # Equivalent bracket checks in one sorted pass, avoiding quadratic scans.
        ordered = np.sort(accepted_t)
        zz = predict(proposals)
        left_index = np.searchsorted(ordered, proposals-1e-7, side='left')
        right_index = np.searchsorted(ordered, proposals+1e-7, side='right')
        before_t = ordered[np.maximum(left_index-1, 0)]
        after_t = ordered[np.minimum(right_index, len(ordered)-1)]
        supported = ((left_index >= 3) & (len(ordered)-right_index >= 3)
            & (np.minimum(proposals-lower, upper-proposals)*zz >= config.endpoint_margin_m)
            & (np.abs(proposals-original_desired)*zz <= .005)
            & ((after_t-before_t)*zz <= config.sparse_max_cut_gap_m))
        if np.any(supported):
            valid_proposals = proposals[supported]
            desired = float(valid_proposals[np.argmin(np.abs(valid_proposals-original_desired))])
    if not lower < desired < upper:
        raise ValueError("cut_not_bracketed_by_depth")
    before = accepted_t < desired-1e-7
    after = accepted_t > desired+1e-7
    if min(int(before.sum()), int(after.sum())) < 3:
        raise ValueError("insufficient_depth_on_both_sides")
    # Bounded interpolation across a hole, measured in metres at the cut depth.
    cut_depth = float(predict(desired))
    left, right = float(accepted_t[before].max()), float(accepted_t[after].min())
    gap = (right-left)*cut_depth
    if gap > config.sparse_max_cut_gap_m:
        raise ValueError("unsupported_depth_gap_at_cut")
    chosen = (lt >= lower) & (lt <= upper) & (np.abs(lt-desired) <= window)
    stations = np.r_[max(lower, lt[0]), lt[chosen], min(upper, lt[-1])]
    stations = np.unique(np.clip(stations, lt[0], lt[-1]))
    path_uv = np.column_stack([np.interp(stations, lt, line_uv[:, dim]) for dim in (0, 1)])
    path = deproject(path_uv[:, 0], path_uv[:, 1], predict(stations), k, d, distortion_model)
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    total = float(cumulative[-1])
    target = float(np.interp(desired, stations, cumulative))
    if total < config.min_length_m:
        raise ValueError("insufficient_observed_axial_span")
    if min(target, total-target) < config.endpoint_margin_m:
        raise ValueError("cut_too_close_to_depth_endpoint")
    pixel = np.array([np.interp(desired, lt, line_uv[:, dim]) for dim in (0, 1)])
    px, py = np.rint(pixel).astype(int)
    # Ambiguous pixels are absent from region. Preserve the identity conflict
    # before a generic centreline miss can trigger prediction at the same cut.
    if overlap_at(stem_instance_labels, px, py):
        raise ValueError('selected_group_stem_ambiguous')
    if not (0 <= py-y0 < region.shape[0] and 0 <= px-x0 < region.shape[1]
            and region[py-y0, px-x0]):
        raise ValueError("centerline_outside_mask")
    surface = deproject([pixel[0]], [pixel[1]], [cut_depth], k, d, distortion_model)[0].astype(float)
    # A line is fitted only over this local interval; reject strongly bent sections.
    axis = (path[-1]-path[0]).astype(float)
    axis /= max(float(np.linalg.norm(axis)), 1e-9)
    transverse = path-surface-np.outer((path-surface)@axis, axis)
    residual = float(np.max(np.linalg.norm(transverse, axis=1)))
    if residual > config.sparse_depth_residual_m:
        raise ValueError("curved_or_degenerate_local_segment")
    if reverse:
        axis = -axis
        target = total-target
        path_uv, path = path_uv[::-1], path[::-1]
    local_uv = path_uv[np.linalg.norm(path_uv-pixel, axis=1)*cut_depth /
                        max(float(np.asarray(k).reshape(3, 3)[0, 0]), 1) <= .006]
    if len(local_uv) < 3:
        local_uv = path_uv
    point = surface.copy()
    silhouette = None
    if config.silhouette_center_enabled:
        silhouette = estimate_silhouette_cylinder_center(
            region, local_uv-np.array(origin), surface, axis, k, config)
        if not silhouette.get("valid"):
            raise ValueError("sparse_"+silhouette.get("reason", "invalid_mask_radius"))
        point = np.asarray(silhouette["point_m"], float)
    # Approximate support intervals are explicit: these are fitted, not measured points.
    radius_mm = float(silhouette.get("radius_mm", 0.)) if silhouette else 0.
    half_span = min(target, total-target, .005)
    valid_fraction = float(valid.mean())
    leaf_cylinder = None
    if leaf['mode'] != 'unchanged':
        # The retained 2-D stripe must also be supported by real 3-D samples.
        # A planar leaf can look like a line in one image, so visual shape alone
        # never authorizes an additional cut candidate.
        if silhouette is None or radius_mm <= 0:
            raise ValueError('leaf_separation_requires_radius_evidence')
        from .cylinder_ransac import fit_cylinder
        wide_u, wide_v, wide_z, wide_t = leaf_wide
        # Search only radii consistent with this frame's silhouette. Selecting
        # an unconstrained best fit first can hide a supported, width-consistent
        # cylinder behind a larger-radius fit to the noisy visible surface.
        radius_m = radius_mm * .001
        radius_min = max(config.cylinder_radius_min_m, .80 * radius_m)
        radius_max = min(config.cylinder_radius_max_m, 1.50 * radius_m)
        try:
            wide_keep = np.abs(wide_z-predict(wide_t)) <= config.sparse_depth_residual_m
            points = deproject(wide_u[wide_keep], wide_v[wide_keep], wide_z[wide_keep],
                               k, d, distortion_model)
            _, leaf_cylinder = fit_cylinder(points,
                iterations=config.cylinder_iterations, max_points=config.cylinder_max_points,
                threshold=config.cylinder_threshold_m, radius_min=radius_min,
                radius_max=radius_max, min_ratio=.80,
                min_length=config.min_length_m, axis_hint=axis)
        except (OSError, ValueError) as exc:
            raise ValueError('leaf_separation_cylinder_unavailable') from exc
        if not leaf_cylinder.get('valid'):
            raise ValueError('leaf_separation_insufficient_cylinder_support')
        fitted_axis = np.asarray(leaf_cylinder['axis'], dtype=float)
        radius_ratio = float(leaf_cylinder['radius_mm'])/radius_mm
        axis_alignment = abs(float(np.dot(fitted_axis, axis)))
        if (not np.isfinite(fitted_axis).all() or not np.isfinite(radius_ratio)
                or leaf_cylinder['inlier_ratio'] < .80
                or axis_alignment < .95
                # Metre -> millimetre -> ratio can round a bound by one ULP.
                or not .80 - 1e-12 <= radius_ratio <= 1.50 + 1e-12):
            raise ValueError('leaf_separation_inconsistent_cylinder_evidence'
                f':radius_ratio={radius_ratio:.7f},axis_alignment={axis_alignment:.7f},'
                f'inlier_ratio={leaf_cylinder["inlier_ratio"]:.7f}')
        leaf_cylinder.update(silhouette_radius_ratio=radius_ratio, axis_alignment=axis_alignment)
    result = dict(point_m=point.tolist(), pixel=pixel.tolist(), surface_point_m=surface.tolist(),
        axis_away_from_fruit=axis.tolist(), visible_length_mm=total*1000,
        offset_from_visible_base_mm=target*1000, support_points=int(keep.sum()),
        valid_depth_fraction=valid_fraction, local_line_residual_mm=max(rms, residual)*1000,
        median_depth_mad_mm=rms*1000, centerline_pixels=path_uv.tolist(),
        axis_estimator="image_constrained_sparse_depth_line",
        point_estimator="sparse_depth_silhouette_center" if silhouette else "sparse_depth_surface_midline",
        point_reference="mask_width_estimated_stem_axis" if silhouette else "visible_stem_surface_midline",
        geometry_method="sparse_line", cylinder_fit=None, _silhouette_fit=silhouette,
        local_cut_continuous_support=False, local_cut_half_span_mm=half_span*1000,
        local_cut_inlier_coverage=ratio, local_cut_mask_pixels=int(region.sum()),
        local_cut_inlier_pixels=int(keep.sum()), local_cut_min_bin_inliers=0,
        local_cut_min_bin_coverage=0., sparse_depth_bracketed=True,
        sparse_cut_gap_mm=gap*1000, sparse_cut_shift_mm=float((desired-original_desired)*cut_depth*1000),
        sparse_depth_inlier_ratio=ratio, sparse_depth_fit_mode=fit_mode,
        sparse_depth_rms_mm=rms*1000, sparse_axial_span_mm=total*1000,
        leaf_separation_mode=leaf['mode'], leaf_excluded_pixels=leaf['excluded_pixels'],
        leaf_cylinder_inlier_ratio=(leaf_cylinder['inlier_ratio'] if leaf_cylinder else None),
        leaf_cylinder_radius_ratio=(leaf_cylinder['silhouette_radius_ratio'] if leaf_cylinder else None),
        leaf_cylinder_axis_alignment=(leaf_cylinder['axis_alignment'] if leaf_cylinder else None),
        sparse_radius_estimate_mm=radius_mm,
        sparse_radius_uncertainty_mm=float(cut_depth/max(float(np.asarray(k).reshape(3,3)[0,0]),1)*1000),
        _sparse_fit=dict(valid=True, start_m=path[0].tolist(), end_m=path[-1].tolist(),
                         max_cut_gap_m=config.sparse_max_cut_gap_m,
                         depth_rms_m=rms, half_span_m=half_span,
                         support_stations_m=np.unique(np.round(
                             (deproject(u[keep], v[keep], z[keep], k, d, distortion_model)-surface)@axis, 6)).tolist()))
    return result, u[keep], v[keep]


def extract_sparse_candidates(stem_mask, fruit_mask, group_mask, depth, scale, k, d,
                              distortion_model, config, *, fruit_anchor_m=None,
                              fruit_anchors_m=None, fruit_labels=None,
                              inlier_mask=None, cylinder_axis_hint=None,
                              stem_instance_labels=None, stem_components=None):
    from .mask_components import mask_components
    from .instance_masks import labelled_components
    from .stem_picking import deproject
    if not np.any(stem_mask):
        return [], ["no_stem_mask"]
    if stem_components is not None:
        n, labels, stats, _ = stem_components
    elif stem_instance_labels is not None:
        n, labels, stats, _ = labelled_components(stem_instance_labels)
    else:
        n, labels, stats, _ = mask_components(stem_mask)
    fruit_pixels = None
    if fruit_anchor_m is None and fruit_anchors_m is None and fruit_mask is not None and np.any(fruit_mask):
        fy, fx = np.nonzero(fruit_mask)
        fruit_pixels = np.column_stack((fx, fy))
        if fruit_labels is None:
            fruit_labels = mask_components(fruit_mask)[1]
    anchor = None if fruit_anchor_m is None else np.asarray(fruit_anchor_m, float)
    anchors = None if fruit_anchors_m is None else np.asarray(fruit_anchors_m, float)
    if anchor is not None and (anchor.shape != (3,) or not np.isfinite(anchor).all()):
        return [], ["invalid_fruit_anchor"]
    if anchors is not None and (anchor is not None or anchors.ndim != 2 or anchors.shape[1] != 3
                               or not len(anchors) or not np.isfinite(anchors).all()):
        return [], ["invalid_fruit_anchors"]
    if anchor is None and anchors is None and fruit_pixels is None:
        return [], ["no_fruit_for_association"]
    candidates, rejected = [], []
    for component in sorted(range(1, n), key=lambda i: int(stats[i, 4]), reverse=True)[:config.max_candidates]:
        x, y, w, h, area = map(int, stats[component])
        if area < config.min_component_pixels:
            continue
        region = labels[y:y+h, x:x+w] == component
        if np.any(group_mask) and np.mean(group_mask[y:y+h, x:x+w][region]) < .70:
            rejected.append(f"stem_{component}:not_in_fruit_group")
            continue
        local_anchor = anchor
        if anchors is not None:
            ray = deproject([x+w/2], [y+h/2], [1.], k, d, distortion_model)[0]
            distance = np.linalg.norm(anchors-np.outer(anchors@ray/(ray@ray), ray), axis=1)
            local_anchor = anchors[int(np.argmin(distance))]
        # Pad so the distance transform sees the true boundary at the ROI edge.
        region = np.pad(region, 2)
        try:
            item, u, v = _one(region, (x-2, y-2), depth, scale, k, d,
                              distortion_model, config, local_anchor, fruit_pixels, stem_instance_labels)
        except (ValueError, np.linalg.LinAlgError) as exc:
            rejected.append(str(exc) if str(exc) == 'selected_group_stem_ambiguous'
                            else f"stem_{component}:{exc}")
            continue
        item.update(component=int(component), ambiguous_association=False)
        if fruit_anchor_m is not None or fruit_anchors_m is not None:
            item["fruit_component"] = int(component)
            item["fruit_end_m"] = item["_sparse_fit"]["start_m"]
        else:
            nearest = int(np.argmin(np.linalg.norm(fruit_pixels-np.asarray(item["centerline_pixels"][0]), axis=1)))
            fx, fy = fruit_pixels[nearest]
            item["fruit_component"] = int(fruit_labels[fy, fx])
        candidates.append(item)
        if inlier_mask is not None:
            if item.get('leaf_separation_mode') == 'filtered':
                # Display only the actual fit samples within 4 mm axially of
                # the proposed cut. The complete observed span remains in the
                # geometric checks; this is a local diagnostic cloud, not a
                # claim that every pixel of the whole stem has been segmented.
                xyz = deproject(u, v, depth[v, u].astype(float)*scale,
                                k, d, distortion_model)
                axial = (xyz-np.asarray(item['surface_point_m'])) @ np.asarray(item['axis_away_from_fruit'])
                near_cut = np.abs(axial) <= .004
                inlier_mask[v[near_cut], u[near_cut]] = True
            else:
                inlier_mask[v, u] = True
    if anchor is None and anchors is None:
        ids = [c["fruit_component"] for c in candidates]
        for candidate in candidates:
            candidate["ambiguous_association"] = ids.count(candidate["fruit_component"]) > 1
    return candidates, rejected
