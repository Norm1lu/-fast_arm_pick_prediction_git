"""Sparse, distortion-aware stem surface localization; no robot commands."""
from dataclasses import dataclass
import os
import time
import ctypes
import cv2
import numpy as np
from pathlib import Path
from .mask_components import mask_components
from .instance_masks import overlap_at
from .cylinder_ransac import fit_cylinder
from .camera_facing_cylinder import estimate_silhouette_cylinder_center

cv2.setNumThreads(1)

_CENTERLINE_NATIVE = None
try:
    from ament_index_python.packages import get_package_prefix
    _CENTERLINE_NATIVE = ctypes.CDLL(
        str(Path(get_package_prefix("fast_arm_fruit_perception")) / "lib" / "libfruit_centerline_bins.so"))
    _CENTERLINE_NATIVE.fruit_centerline_bins.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double)]
    _CENTERLINE_NATIVE.fruit_centerline_bins.restype = ctypes.c_int
except (ImportError, OSError, LookupError):
    _CENTERLINE_NATIVE = None


@dataclass
class PickingConfig:
    geometry_method: str = "legacy_cylinder"
    sparse_min_support_points: int = 12
    sparse_depth_residual_m: float = .002
    sparse_max_cut_gap_m: float = .006
    sparse_window_m: float = .030
    min_component_pixels: int = 40
    min_support_points: int = 24
    min_depth_m: float = 0.07
    max_depth_m: float = 0.50
    min_length_m: float = 0.012
    endpoint_margin_m: float = 0.004
    offset_m: float = 0.0  # Zero selects the middle of the usable visible stem.
    max_fruit_gap_px: float = 45.0
    # Reserved fruit point (camera frame) may replace a fresh fruit mask at look pose.
    max_fruit_anchor_gap_m: float = 0.06
    max_segment_gap_m: float = 0.015
    max_line_residual_m: float = 0.004
    max_candidates: int = 12
    cylinder_enabled: bool = True
    cylinder_iterations: int = 96
    cylinder_max_points: int = 384
    cylinder_threshold_m: float = 0.0008
    cylinder_radius_min_m: float = 0.0005
    cylinder_radius_max_m: float = 0.006
    cylinder_min_inlier_ratio: float = 0.65
    stem_mask_erosion_iterations: int = 1
    silhouette_center_enabled: bool = False
    cylinder_temporal_hint_enabled: bool = True
    central_region_ratio: float = 1.0
    group_fruit_match_radius_m: float = .025


def deproject(u, v, z, k, d, distortion_model):
    """Depth z is optical-axis depth in metres, not range along the ray."""
    k = np.asarray(k, np.float64).reshape(3, 3)
    d = np.asarray(d, np.float64)
    if not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    uv = np.column_stack((u, v)).astype(np.float32).reshape(-1, 1, 2)
    if d.size == 0 or not np.any(d):
        xy = uv[:, 0].copy()
        xy[:, 0] = (xy[:, 0] - k[0, 2]) / k[0, 0]
        xy[:, 1] = (xy[:, 1] - k[1, 2]) / k[1, 1]
    elif distortion_model in ("plumb_bob", "rational_polynomial"):
        xy = cv2.undistortPoints(uv, k, d).reshape(-1, 2)
    elif distortion_model == "equidistant":
        xy = cv2.fisheye.undistortPoints(uv, k, d).reshape(-1, 2)
    else:
        raise ValueError(f"Unsupported distortion model: {distortion_model}")
    z = np.asarray(z, np.float32)
    return np.column_stack((xy[:, 0] * z, xy[:, 1] * z, z))


def masked_points(mask, depth, scale, k, d, distortion_model, min_z, max_z,
                  stride=1, limit=0):
    """Read and convert only selected depth pixels; never build a dense cloud."""
    sampled = mask[::stride, ::stride]
    indices = np.flatnonzero(sampled)
    v, u = np.divmod(indices, sampled.shape[1])
    u, v = u * stride, v * stride
    z = depth[v, u].astype(np.float32) * scale
    good = np.isfinite(z) & (z >= min_z) & (z <= max_z)
    u, v, z = u[good], v[good], z[good]
    if limit and len(z) > limit:
        take = np.linspace(0, len(z) - 1, limit, dtype=np.int64)
        u, v, z = u[take], v[take], z[take]
    if not len(z):
        return np.empty((0, 3), np.float32), u, v
    return deproject(u, v, z, k, d, distortion_model), u, v


def _local_axis_samples(line, cumulative, target, segment):
    """Return local centreline points and distances over a symmetric <=10 mm window."""
    radius = min(0.005, target, float(cumulative[-1]) - target)
    low, high = target - radius, target + radius
    inside = (cumulative > low) & (cumulative < high)
    if np.count_nonzero(inside) < 6:
        start, stop = max(0, segment - 2), min(len(line), segment + 4)
        return line[start:stop], cumulative[start:stop]
    distances = np.r_[low, cumulative[inside], high]
    points = np.column_stack([
        np.interp(distances, cumulative, line[:, axis]) for axis in range(3)])
    return points, distances



def _local_observed_cut_support(interior, inlier_u, inlier_v, line_uv,
                                cumulative, target, margin_m, x0, y0):
    """Measure real RANSAC depth support in the fixed cut band of the mask.

    The denominator includes every eroded segmentation pixel in the band,
    including missing depth and rejected background. The five axial bins
    forbid a high aggregate score from hiding a gap across the cut.
    """
    result = dict(local_cut_inlier_coverage=0.0, local_cut_mask_pixels=0,
                  local_cut_inlier_pixels=0, local_cut_min_bin_inliers=0,
                  local_cut_min_bin_coverage=0.0,
                  local_cut_half_span_mm=float(margin_m) * 1000.0,
                  local_cut_continuous_support=False)
    if (margin_m <= 0 or len(line_uv) < 2 or len(cumulative) != len(line_uv)
            or target - margin_m < 0 or target + margin_m > float(cumulative[-1])):
        return result
    yy, xx = np.nonzero(interior)
    if not len(xx):
        return result
    pixels = np.column_stack((xx, yy)).astype(np.float64)
    line = np.asarray(line_uv, dtype=np.float64) - np.array([x0, y0])
    legs = np.diff(line, axis=0)
    norm2 = np.sum(legs * legs, axis=1)
    if np.any(norm2 <= 1e-9):
        return result
    relative = pixels[:, None, :] - line[None, :-1, :]
    alpha = np.clip(np.sum(relative * legs[None], axis=2) / norm2[None], 0.0, 1.0)
    distance2 = np.sum((relative - alpha[:, :, None] * legs[None]) ** 2, axis=2)
    nearest = np.argmin(distance2, axis=1)
    row = np.arange(len(pixels))
    station = (np.asarray(cumulative)[nearest]
               + alpha[row, nearest] * np.diff(cumulative)[nearest])
    lower, upper = target - margin_m, target + margin_m
    selected = (station >= lower) & (station <= upper)
    count = int(np.count_nonzero(selected))
    if count < 50:
        return result
    inlier = np.zeros(interior.shape, dtype=bool)
    inlier[inlier_v - y0, inlier_u - x0] = True
    observed = inlier[yy, xx]
    support = int(np.count_nonzero(selected & observed))
    edges = np.linspace(lower, upper, 6)
    bin_inliers, bin_fractions = [], []
    for i in range(5):
        band = selected & (station >= edges[i]) & (station < edges[i + 1] if i < 4 else station <= edges[i + 1])
        total = int(np.count_nonzero(band))
        used = int(np.count_nonzero(band & observed))
        bin_inliers.append(used)
        bin_fractions.append(used / total if total else 0.0)
    result.update(local_cut_inlier_coverage=support / count,
                  local_cut_mask_pixels=count, local_cut_inlier_pixels=support,
                  local_cut_min_bin_inliers=min(bin_inliers),
                  local_cut_min_bin_coverage=min(bin_fractions),
                  local_cut_continuous_support=(min(bin_inliers) >= 4
                      and min(bin_fractions) >= 0.50))
    return result


def _combine_local_cylinder_axis(local_axis, cylinder_axis, direction,
                                 max_angle_deg=15.0,
                                 prefer_cylinder_axis=False):
    """Combine compatible axes or use a strong full-segment cylinder fit.

    A cylinder fit is supplied only after the per-frame RANSAC quality gates pass.
    When that fit explains nearly the full visible stem and has broad angular
    coverage, use its raw 3D axis consistently; averaging with the image-derived
    tangent can make the selected axis flip across frames. Partial or weak fits
    still defer to the local tangent, preserving the local estimate for curves.
    """
    local = np.asarray(local_axis, dtype=np.float64)
    travel = np.asarray(direction, dtype=np.float64)
    local_norm, travel_norm = float(np.linalg.norm(local)), float(np.linalg.norm(travel))
    if (local.shape != (3,) or travel.shape != (3,) or local_norm <= 1e-9
            or travel_norm <= 1e-9 or not np.isfinite(local).all()
            or not np.isfinite(travel).all()):
        raise ValueError("Axis consensus requires finite 3D directions")
    local = local / local_norm
    travel = travel / travel_norm
    if np.dot(local, travel) < 0:
        local = -local
    if cylinder_axis is None:
        return local, "local_centerline", None
    cylinder = np.asarray(cylinder_axis, dtype=np.float64)
    cylinder_norm = float(np.linalg.norm(cylinder))
    if (cylinder.shape != (3,) or cylinder_norm <= 1e-9
            or not np.isfinite(cylinder).all()):
        return local, "local_centerline", None
    cylinder = cylinder / cylinder_norm
    if np.dot(cylinder, travel) < 0:
        cylinder = -cylinder
    angle = float(np.degrees(np.arccos(np.clip(np.dot(local, cylinder), -1.0, 1.0))))
    if prefer_cylinder_axis:
        return cylinder, "ransac_cylinder_axis", angle
    if angle > max_angle_deg:
        return local, "local_centerline", angle
    combined = local + cylinder
    combined_norm = float(np.linalg.norm(combined))
    if combined_norm <= 1e-9 or not np.isfinite(combined_norm):
        return local, "local_centerline", angle
    return combined / combined_norm, "local_cylinder_consensus", angle


def _cylinder_fit_spans_visible_segment(cylinder_fit, visible_length_m):
    """Whether RANSAC explains enough of the visible stem to own its axis.

    These stricter axis-selection gates do not change fit validity. A fit that
    misses them falls back to the local tangent, which is safer for curvature.
    """
    if not cylinder_fit or not cylinder_fit.get("valid"):
        return False
    try:
        visible_length_m = float(visible_length_m)
        inlier_ratio = float(cylinder_fit.get("inlier_ratio"))
        axial_span_m = float(cylinder_fit.get("axial_span_mm")) * 0.001
        angular_coverage_deg = float(cylinder_fit.get("angular_coverage_deg"))
    except (TypeError, ValueError):
        return False
    return (np.isfinite([visible_length_m, inlier_ratio, axial_span_m,
                         angular_coverage_deg]).all()
            and visible_length_m > 0.0
            and inlier_ratio >= 0.80
            and axial_span_m >= 0.85 * visible_length_m
            and angular_coverage_deg >= 90.0)


def _fit_local_centerline(points, distances, target):
    """Fit a 3D line locally and evaluate its intercept at the requested offset."""
    points = np.asarray(points, dtype=np.float64)
    offsets = np.asarray(distances, dtype=np.float64) - float(target)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("Local centreline fit requires at least three XYZ samples")
    if offsets.shape != (len(points),) or not np.isfinite(points).all() or not np.isfinite(offsets).all():
        raise ValueError("Local centreline fit requires finite, matching samples")
    design = np.column_stack((np.ones(len(offsets)), offsets))
    coefficients, _, _, _ = np.linalg.lstsq(design, points, rcond=None)
    point, tangent = coefficients
    norm = float(np.linalg.norm(tangent))
    if not np.isfinite(norm) or norm <= 1e-9 or not np.isfinite(point).all():
        raise ValueError("Local centreline fit is degenerate")
    residuals = points - (point + offsets[:, None] * tangent)
    residual = float(np.sqrt(np.mean(np.sum(residuals * residuals, axis=1))))
    return point, tangent / norm, residual


def _project_point_to_cylinder_axis(point, cylinder_fit):
    """Project a local cut estimate onto a fitted 3D cylinder centre axis."""
    point = np.asarray(point, dtype=np.float64)
    origin = np.asarray(cylinder_fit.get("axis_point_m"), dtype=np.float64)
    axis = np.asarray(cylinder_fit.get("axis"), dtype=np.float64)
    if (point.shape != (3,) or origin.shape != (3,) or axis.shape != (3,)
            or not np.isfinite(point).all() or not np.isfinite(origin).all()
            or not np.isfinite(axis).all()):
        raise ValueError("Cylinder centre projection requires finite XYZ values")
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-9:
        raise ValueError("Cylinder centre projection requires a nonzero axis")
    axis /= norm
    return origin + axis * float(np.dot(point - origin, axis))


def _robust_cylinder_segment_midpoint(points, cylinder_fit, trim_fraction=0.05):
    """Return the centre of the central axial inlier interval on a 3D cylinder."""
    points = np.asarray(points, dtype=np.float64)
    origin = np.asarray(cylinder_fit.get("axis_point_m"), dtype=np.float64)
    axis = np.asarray(cylinder_fit.get("axis"), dtype=np.float64)
    trim_fraction = float(trim_fraction)
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 24
            or origin.shape != (3,) or axis.shape != (3,)
            or not np.isfinite(points).all() or not np.isfinite(origin).all()
            or not np.isfinite(axis).all() or not 0.0 <= trim_fraction < 0.5):
        raise ValueError("Robust cylinder midpoint requires finite inliers and a valid 3D fit")
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-9:
        raise ValueError("Robust cylinder midpoint requires a nonzero axis")
    axis /= norm
    axial = (points - origin) @ axis
    lower, upper = np.quantile(axial, (trim_fraction, 1.0 - trim_fraction))
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("Robust cylinder inlier interval is degenerate")
    return origin + axis * float((lower + upper) * 0.5)


def _short_visible_segment_cylinder_candidate(
        xyz, uv, line, line_uv, cylinder, fruit_u, fruit_v, fruit_labels,
        stem_mask, component, config, support, valid_depth_fraction, noise):
    """Build a candidate from a strong current-frame fit when local bins are short.

    RANSAC has already filtered these XYZ and UV arrays from this fresh frame.
    This path is limited to a local centerline shorter than min_length; it keeps
    the independent cylinder support, radius, residual, span, and coverage gates.
    """
    if not isinstance(cylinder, dict) or not cylinder.get('valid'):
        return None, 'missing_valid_current_frame_cylinder'
    try:
        points = np.asarray(xyz, dtype=np.float64)
        pixels = np.asarray(uv, dtype=np.float64)
        origin = np.asarray(cylinder['axis_point_m'], dtype=np.float64).reshape(3)
        axis = np.asarray(cylinder['axis'], dtype=np.float64).reshape(3)
        radius = float(cylinder['radius_mm']) * 0.001
        ratio = float(cylinder['inlier_ratio'])
        radial_rms = float(cylinder['radial_rms_mm'])
        reported_span = float(cylinder['axial_span_mm']) * 0.001
        angular_coverage = float(cylinder['angular_coverage_deg'])
    except (KeyError, TypeError, ValueError):
        return None, 'incomplete_cylinder_model'
    if (points.ndim != 2 or points.shape[1] != 3 or pixels.shape != (len(points), 2)
            or len(points) < 24 or not np.isfinite(points).all()
            or not np.isfinite(pixels).all() or not np.isfinite(origin).all()
            or not np.isfinite(axis).all()):
        return None, 'invalid_current_frame_inliers'
    norm = float(np.linalg.norm(axis))
    if not np.isfinite(norm) or norm <= 1e-9:
        return None, 'invalid_cylinder_axis'
    axis /= norm
    actual_span = float(np.ptp((points - origin) @ axis))
    if not np.isfinite(actual_span) or abs(actual_span - reported_span) > 0.0005:
        return None, 'current_frame_span_mismatch'
    support = min(int(support), len(points))
    if support < 100 or len(points) < 100:
        return None, 'insufficient_independent_support'
    if ratio < 0.80:
        return None, 'inlier_ratio_below_fast_quality_gate'
    if radial_rms > 1.0:
        return None, 'radial_residual_above_fast_quality_gate'
    if not config.cylinder_radius_min_m <= radius <= config.cylinder_radius_max_m:
        return None, 'radius_outside_configured_range'
    if actual_span < max(config.min_length_m, 4.0 * radius):
        return None, 'cylinder_span_below_length_gate'
    if angular_coverage < 90.0:
        return None, 'angular_coverage_below_full_axis_gate'
    if len(fruit_u) == 0 or len(fruit_v) == 0:
        return None, 'no_fruit_pixels_for_association'

    axial = (points - origin) @ axis
    lower, upper = np.quantile(axial, (0.05, 0.95))
    safe_span = float(upper - lower)
    if not np.isfinite([lower, upper, safe_span]).all() or safe_span <= 0.0:
        return None, 'degenerate_trimmed_cylinder_span'
    margin = float(config.endpoint_margin_m)
    if safe_span < 2.0 * margin:
        return None, 'trimmed_span_has_no_usable_cut_interval'

    q10, q90 = np.quantile(axial, (0.10, 0.90))
    low_indices = np.flatnonzero(axial <= q10)
    high_indices = np.flatnonzero(axial >= q90)
    if not len(low_indices) or not len(high_indices):
        return None, 'missing_cylinder_endpoint_support'
    low_uv = np.median(pixels[low_indices], axis=0)
    high_uv = np.median(pixels[high_indices], axis=0)
    fruit_u = np.asarray(fruit_u, dtype=np.float64).reshape(-1)
    fruit_v = np.asarray(fruit_v, dtype=np.float64).reshape(-1)
    low_distance = float(np.sqrt(np.min((fruit_u - low_uv[0]) ** 2 + (fruit_v - low_uv[1]) ** 2)))
    high_distance = float(np.sqrt(np.min((fruit_u - high_uv[0]) ** 2 + (fruit_v - high_uv[1]) ** 2)))
    low_is_fruit_end = low_distance <= high_distance
    fruit_end_uv = low_uv if low_is_fruit_end else high_uv
    if min(low_distance, high_distance) > config.max_fruit_gap_px:
        return None, 'cylinder_endpoint_not_associated_with_fruit'

    offset = float(config.offset_m)
    if offset > 0.0:
        if offset < margin or offset > safe_span - margin:
            return None, 'cut_offset_outside_trimmed_cylinder_interval'
        target_t = float(lower + offset if low_is_fruit_end else upper - offset)
        offset_from_base = offset
        point_estimator = 'ransac_cylinder_axis_projection'
    else:
        target_t = float((lower + upper) * 0.5)
        if not margin <= (safe_span * 0.5) <= (safe_span - margin):
            return None, 'trimmed_cylinder_midpoint_inside_endpoint_margin'
        offset_from_base = actual_span * 0.5
        point_estimator = 'ransac_trimmed_visible_segment_midpoint'
    point = origin + axis * target_t

    tolerance = max(0.001, safe_span * 0.04)
    central = np.flatnonzero(np.abs(axial - target_t) <= tolerance)
    if len(central) < 3:
        nearest = np.argsort(np.abs(axial - target_t))[:max(3, int(np.ceil(len(points) * 0.02)))]
        central = np.asarray(nearest, dtype=np.int64)
    median_pixel = np.median(pixels[central], axis=0)
    pixel_index = int(central[np.argmin(np.linalg.norm(pixels[central] - median_pixel, axis=1))])
    pixel = pixels[pixel_index]
    px, py = np.rint(pixel).astype(int)
    if not (0 <= px < stem_mask.shape[1] and 0 <= py < stem_mask.shape[0]
            and stem_mask[py, px]):
        return None, 'cylinder_cut_pixel_outside_stem_mask'

    away_axis = axis if low_is_fruit_end else -axis
    local_axis_angle = None
    local = np.asarray(line, dtype=np.float64)
    if local.ndim == 2 and local.shape[1] == 3 and len(local) >= 2:
        direction = local[-1] - local[0]
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm > 1e-9:
            local_axis_angle = float(np.degrees(np.arccos(np.clip(
                abs(float(np.dot(direction / direction_norm, axis))), -1.0, 1.0))))
    nearest_fruit = int(np.argmin((fruit_u - fruit_end_uv[0]) ** 2 + (fruit_v - fruit_end_uv[1]) ** 2))
    fruit_component = int(fruit_labels[int(fruit_v[nearest_fruit]), int(fruit_u[nearest_fruit])])
    try:
        surface_point = points[pixel_index]
        centreline_pixels = np.asarray(line_uv, dtype=np.float64).reshape(-1, 2).tolist()
        median_noise = float(np.median(noise)) * 1000.0 if len(noise) else 0.0
        depth_fraction = float(valid_depth_fraction)
    except (TypeError, ValueError):
        return None, 'invalid_fallback_diagnostics'
    candidate = {
        'component': int(component), 'fruit_component': fruit_component,
        'point_m': point.astype(float).tolist(), 'pixel': pixel.tolist(),
        'surface_point_m': surface_point.astype(float).tolist(),
        'axis_away_from_fruit': away_axis.astype(float).tolist(),
        'visible_length_mm': actual_span * 1000.0,
        'offset_from_visible_base_mm': offset_from_base * 1000.0,
        'support_points': support, 'valid_depth_fraction': depth_fraction,
        'local_line_residual_mm': radial_rms,
        'axis_estimator': 'ransac_cylinder_axis_short_segment',
        'point_estimator': point_estimator,
        'local_cylinder_axis_angle_deg': local_axis_angle,
        'median_depth_mad_mm': median_noise,
        'centerline_pixels': centreline_pixels,
        'point_reference': 'ransac_visible_cylinder_segment',
        'centerline_binning': 'ransac_cylinder_axis',
        'centerline_bin_count': int(len(centreline_pixels)),
        'cylinder_fit': cylinder, 'short_segment_cylinder_fallback': True,
    }
    return candidate, None


def extract_candidates(stem_mask, fruit_mask, group_mask, depth, scale,
                       k, d, distortion_model, config, fruit_labels=None, inlier_mask=None,
                       cylinder_axis_hint=None, fruit_anchor_m=None, fruit_anchors_m=None,
                       stem_instance_labels=None, stem_components=None):
    """Return per-component visible-surface cut candidates and rejection reasons.

    This does not infer a hidden stem radius, cutter clearance, or hand-eye TF.
    A positive offset is measured from the fruit-facing *visible* stem endpoint.

    A reserved fruit point fixes stem orientation. The caller must first select
    its uniquely owned group; the supplied group mask remains enforced.
    """
    if config.geometry_method == "sparse_line":
        from .sparse_stem import extract_sparse_candidates
        return extract_sparse_candidates(stem_mask, fruit_mask, group_mask, depth, scale,
            k, d, distortion_model, config, fruit_anchor_m=fruit_anchor_m,
            fruit_anchors_m=fruit_anchors_m, fruit_labels=fruit_labels,
            inlier_mask=inlier_mask, cylinder_axis_hint=cylinder_axis_hint,
            stem_instance_labels=stem_instance_labels, stem_components=stem_components)
    profile = os.environ.get("FRUIT_PROFILE") == "1"
    phase_ms = {"components_ms": 0.0, "mask_depth_ms": 0.0,
                "pca_ms": 0.0, "depth_bins_ms": 0.0, "centerline_ms": 0.0}
    total_started = time.perf_counter() if profile else 0.0
    candidates, rejected = [], []
    if not stem_mask.any():
        return [], ["no_stem_mask"]
    anchor = None
    anchors = None
    if fruit_anchor_m is not None:
        anchor = np.asarray(fruit_anchor_m, dtype=np.float64).reshape(3)
        if not np.isfinite(anchor).all():
            return [], ["invalid_fruit_anchor"]
    if fruit_anchors_m is not None:
        anchors = np.asarray(fruit_anchors_m, dtype=np.float64)
        if (anchor is not None or anchors.ndim != 2 or anchors.shape[1:] != (3,)
                or not len(anchors) or not np.isfinite(anchors).all()):
            return [], ["invalid_fruit_anchors"]
    use_anchor = anchor is not None or anchors is not None
    has_fruit_mask = bool(fruit_mask is not None and np.any(fruit_mask))
    if not use_anchor and not has_fruit_mask:
        return [], ["no_fruit_for_association"]
    if stem_components is not None:
        n, labels, stats, _ = stem_components
    elif stem_instance_labels is not None:
        from .instance_masks import labelled_components
        n, labels, stats, _ = labelled_components(stem_instance_labels)
    else:
        n, labels, stats, _ = mask_components(stem_mask)
    if has_fruit_mask:
        if fruit_labels is None:
            fruit_labels = mask_components(fruit_mask)[1]
        fruit_v, fruit_u = np.nonzero(fruit_mask)
    else:
        fruit_labels, fruit_v, fruit_u = None, np.array([], dtype=np.int32), np.array([], dtype=np.int32)
    has_group = bool(group_mask.any())
    height, width = stem_mask.shape
    if profile:
        phase_ms["components_ms"] += (time.perf_counter() - total_started) * 1000.0
    phase_started = time.perf_counter() if profile else 0.0
    order = sorted(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)
    for component in order[:config.max_candidates]:
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < config.min_component_pixels:
            continue
        x, y, w, h = [int(v) for v in stats[component, :4]]
        x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(width, x + w + 2), min(height, y + h + 2)
        region = labels[y0:y1, x0:x1] == component
        if has_group and np.count_nonzero(region & group_mask[y0:y1, x0:x1]) < area * 0.70:
            rejected.append(f"stem_{component}:not_in_fruit_group")
            continue
        # Remove boundary pixels that often mix stem and background depth.
        interior = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=config.stem_mask_erosion_iterations)
        v, u = np.nonzero(interior)
        u, v = u + x0, v + y0
        if len(u) < config.min_support_points:
            rejected.append(f"stem_{component}:too_thin_or_small")
            continue
        interior_count = len(u)
        z = depth[v, u].astype(np.float32) * scale
        good = np.isfinite(z) & (z >= config.min_depth_m) & (z <= config.max_depth_m)
        u, v, z = u[good], v[good], z[good]
        if len(z) < config.min_support_points or len(z) / interior_count < 0.40:
            rejected.append(f"stem_{component}:insufficient_valid_depth")
            continue
        cylinder = None
        if config.cylinder_enabled:
            xyz = deproject(u, v, z, k, d, distortion_model)
            keep, cylinder = fit_cylinder(xyz, iterations=config.cylinder_iterations,
                axis_hint=cylinder_axis_hint,
                max_points=config.cylinder_max_points, threshold=config.cylinder_threshold_m,
                radius_min=config.cylinder_radius_min_m, radius_max=config.cylinder_radius_max_m,
                min_ratio=config.cylinder_min_inlier_ratio, min_length=config.min_length_m)
            if not cylinder['valid']:
                rejected.append(f"stem_{component}:" + cylinder['reason'])
                continue
            u, v, z, xyz = u[keep], v[keep], z[keep], xyz[keep]
        if profile:
            phase_ms["mask_depth_ms"] += (time.perf_counter() - phase_started) * 1000.0
        phase_started = time.perf_counter() if profile else 0.0
        uv = np.column_stack((u, v)).astype(np.float64)
        if cylinder and cylinder.get('valid'):
            cylinder_axis = np.asarray(cylinder.get('axis'), dtype=np.float64)
            axis_norm = float(np.linalg.norm(cylinder_axis))
            axis_point = np.asarray(cylinder.get('axis_point_m'), dtype=np.float64)
            if (cylinder_axis.shape != (3,) or axis_point.shape != (3,)
                    or not np.isfinite(cylinder_axis).all()
                    or not np.isfinite(axis_point).all() or axis_norm <= 1e-9):
                rejected.append(f"stem_{component}:invalid_cylinder_axis_binning")
                continue
            cylinder_axis /= axis_norm
            t = (xyz - axis_point) @ cylinder_axis
            # Avoid empty cross-sections when a tilted stem projects to only a
            # few pixels. Keep at least six bins and unchanged per-bin support;
            # ordinary image-long stems retain all sixteen bins.
            uv_centre = uv.mean(axis=0)
            uv_eigenvalues, uv_eigenvectors = np.linalg.eigh(np.cov(uv.T))
            projected_span_px = float(np.ptp((uv - uv_centre) @ uv_eigenvectors[:, -1]))
            bin_count = min(16, max(6, int(np.ceil(projected_span_px / 3.0))))
            centerline_binning = "ransac_cylinder_axis"
        else:
            eigenvalues, eigenvectors = np.linalg.eigh(np.cov(uv.T))
            if eigenvalues[-1] / max(eigenvalues[0], 1e-6) < 3.0:
                rejected.append(f"stem_{component}:not_an_elongated_stem")
                continue
            t = (uv - uv.mean(axis=0)) @ eigenvectors[:, -1]
            bin_count = 16
            centerline_binning = "image_pca"
        active_edges = np.linspace(float(t.min()), float(t.max()) + 1e-6, bin_count + 1)
        edges = np.full(17, active_edges[-1], dtype=np.float64)
        edges[:len(active_edges)] = active_edges
        if profile:
            phase_ms["pca_ms"] += (time.perf_counter() - phase_started) * 1000.0
        phase_started = time.perf_counter() if profile else 0.0
        if _CENTERLINE_NATIVE is not None:
            uv_native = np.ascontiguousarray(uv, dtype=np.float64)
            z_native = np.ascontiguousarray(z, dtype=np.float32)
            t_native = np.ascontiguousarray(t, dtype=np.float64)
            edges_native = np.ascontiguousarray(edges, dtype=np.float64)
            out_uv = np.zeros((16, 2), dtype=np.float64)
            out_z = np.zeros(16, dtype=np.float64)
            out_support = np.zeros(16, dtype=np.int32)
            out_noise = np.zeros(16, dtype=np.float64)
            line_count = _CENTERLINE_NATIVE.fruit_centerline_bins(
                uv_native.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                z_native.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                t_native.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                edges_native.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(z),
                out_uv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out_support.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                out_noise.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            if line_count < 0 or line_count > 16:
                raise RuntimeError("Native centerline binning returned an invalid result")
            line_uv, line_z = out_uv[:line_count], out_z[:line_count].tolist()
            support, noise = int(out_support[:line_count].sum()), out_noise[:line_count].tolist()
        else:
            bin_ids = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, 15)
            line_uv, line_z, support, noise = [], [], 0, []
            for bin_id in range(16):
                selected = bin_ids == bin_id
                if selected.sum() < 4:
                    continue
                zs = z[selected]
                median_z = float(np.median(zs))
                mad = float(np.median(np.abs(zs - median_z)))
                inliers = np.abs(zs - median_z) <= max(0.003, 3 * 1.4826 * mad)
                if inliers.sum() < 4:
                    continue
                line_uv.append(np.median(uv[selected][inliers], axis=0))
                line_z.append(float(np.median(zs[inliers])))
                support += int(inliers.sum())
                noise.append(mad)
        if profile:
            phase_ms["depth_bins_ms"] += (time.perf_counter() - phase_started) * 1000.0
        if len(line_z) < 6:
            rejected.append(f"stem_{component}:insufficient_centerline_depth")
            continue
        phase_started = time.perf_counter() if profile else 0.0
        line_uv = np.asarray(line_uv)
        line = deproject(line_uv[:, 0], line_uv[:, 1], line_z, k, d, distortion_model)
        # A 15 mm bridge can place the cut in a depth hole. For camera-facing
        # cuts use only consecutive, physically measured centreline sections.
        observed_gap_limit = (min(config.max_segment_gap_m, .004)
                              if config.silhouette_center_enabled
                              else config.max_segment_gap_m)
        breaks = np.flatnonzero(np.linalg.norm(np.diff(line, axis=0), axis=1) > observed_gap_limit) + 1
        spans = np.split(np.arange(len(line)), breaks)
        span = max(spans, key=len)
        if len(span) < 6 or len(span) < len(line) * 0.60:
            rejected.append(f"stem_{component}:discontinuous_depth")
            continue
        line, line_uv = line[span], line_uv[span]
        if use_anchor:
            if anchors is not None:
                gaps = np.linalg.norm(line[[0, -1], None, :]-anchors[None, :, :], axis=2)
                anchor = anchors[int(np.argmin(np.min(gaps, axis=0)))]
            endpoint_gaps = np.array([
                float(np.linalg.norm(line[0] - anchor)),
                float(np.linalg.norm(line[-1] - anchor))])
            # The stored fruit only orients the measured stem here. Match the
            # final fitted cut point to the saved fruit in target selection;
            # a separate endpoint gate can reject that same valid cut early.
            if endpoint_gaps[-1] < endpoint_gaps[0]:
                line, line_uv = line[::-1].copy(), line_uv[::-1].copy()
        else:
            endpoint_distances = np.array([
                np.sqrt(np.min((fruit_u - uv[0]) ** 2 + (fruit_v - uv[1]) ** 2))
                for uv in line_uv[[0, -1]]])
            if float(endpoint_distances.min()) > config.max_fruit_gap_px:
                rejected.append(f"stem_{component}:no_nearby_fruit")
                continue
            if endpoint_distances[-1] < endpoint_distances[0]:
                line, line_uv = line[::-1].copy(), line_uv[::-1].copy()
        cumulative = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        length = float(cumulative[-1])
        # Keep the original >=12 mm global RANSAC fit. A shorter continuous
        # 3-D section may be used only when it leaves both 4 mm endpoint margins
        # and at least 1 mm of common cut section, and its cut band later passes
        # the stricter real-inlier coverage gate.
        partial_observed_segment = (config.silhouette_center_enabled
            and cylinder is not None and cylinder.get('valid')
            and length >= max(.009, 2*config.endpoint_margin_m + .001)
            and len(line) >= 7)
        if length < config.min_length_m and not partial_observed_segment:
            if use_anchor and not has_fruit_mask:
                rejected.append(f"stem_{component}:visible_segment_too_short")
                continue
            short_candidate, short_reason = _short_visible_segment_cylinder_candidate(
                xyz, uv, line, line_uv, cylinder, fruit_u, fruit_v, fruit_labels,
                stem_mask, component, config, support, len(z) / interior_count, noise)
            if short_candidate is None:
                rejected.append(f"stem_{component}:visible_segment_too_short")
                if short_reason:
                    rejected.append(f"stem_{component}:short_segment_cylinder_fallback_{short_reason}")
                continue
            if config.silhouette_center_enabled:
                local_direction = np.asarray(line[-1]-line[0], dtype=np.float64)
                local_norm = float(np.linalg.norm(local_direction))
                if local_norm > 1e-9:
                    local_direction /= local_norm
                    if np.dot(local_direction, short_candidate['axis_away_from_fruit']) < 0:
                        local_direction = -local_direction
                    local_pixels = line_uv - np.array([x0,y0])
                    silhouette = estimate_silhouette_cylinder_center(
                        region, local_pixels,
                        np.asarray(short_candidate['surface_point_m'], dtype=np.float64),
                        local_direction, k, config)
                    if silhouette.get('valid'):
                        short_candidate['point_m'] = silhouette['point_m']
                        short_candidate['axis_away_from_fruit'] = silhouette['axis_away_from_fruit']
                        short_candidate['point_estimator'] = 'camera_facing_silhouette_center'
                        short_candidate['axis_estimator'] = 'local_centerline_tangent_short_segment'
                        short_candidate['point_reference'] = 'camera_facing_silhouette_center'
                        short_candidate['_silhouette_fit'] = silhouette
                        short_candidate['short_segment_silhouette_center'] = True
                near = np.asarray(short_candidate['surface_point_m'], dtype=np.float64)
                center = np.asarray(short_candidate['point_m'], dtype=np.float64)
                local_axis = np.asarray(short_candidate['axis_away_from_fruit'], dtype=np.float64)
                radial = near / max(float(np.linalg.norm(near)), 1e-9)
                radial -= local_axis * float(np.dot(radial, local_axis))
                radial /= max(float(np.linalg.norm(radial)), 1e-9)
                signed_mm = float(np.dot(center-near, radial))*1000.0
                used_silhouette = short_candidate.get('_silhouette_fit') or {}
                radius_mm = (float(used_silhouette['radius_mm']) if used_silhouette.get('valid')
                             else float(cylinder.get('radius_mm', 0.0)) if cylinder else 0.0)
                if radius_mm <= 0.0 or signed_mm < 0.25*radius_mm or signed_mm > 1.5*radius_mm:
                    rejected.append(f"stem_{component}:short_cylinder_center_untrusted_side")
                    continue
            candidates.append(short_candidate)
            if inlier_mask is not None:
                inlier_mask[v, u] = True
            continue
        target = config.offset_m if config.offset_m > 0 else length * 0.5
        if not config.endpoint_margin_m <= target <= length - config.endpoint_margin_m:
            rejected.append(f"stem_{component}:cut_offset_outside_usable_segment")
            continue
        segment = min(int(np.searchsorted(cumulative, target, side="right") - 1), len(line) - 2)
        alpha = (target - cumulative[segment]) / max(cumulative[segment + 1] - cumulative[segment], 1e-9)
        point = line[segment] * (1 - alpha) + line[segment + 1] * alpha
        pixel = line_uv[segment] * (1 - alpha) + line_uv[segment + 1] * alpha
        px, py = np.rint(pixel).astype(int)
        if overlap_at(stem_instance_labels, px, py):
            rejected.append('selected_group_stem_ambiguous')
            continue
        if not (0 <= px < width and 0 <= py < height and stem_mask[py, px]):
            rejected.append(f"stem_{component}:centerline_outside_mask")
            continue
        local, local_distances = _local_axis_samples(line, cumulative, target, segment)
        surface_point = point.copy()
        try:
            point, axis, residual = _fit_local_centerline(local, local_distances, target)
            local_fit_point, local_fit_axis = point.copy(), axis.copy()
        except ValueError:
            rejected.append(f"stem_{component}:degenerate_local_centerline_fit")
            continue
        cylinder_is_full_segment = _cylinder_fit_spans_visible_segment(cylinder, length)
        axis, axis_estimator, cylinder_axis_angle = _combine_local_cylinder_axis(
            axis, cylinder.get('axis') if cylinder and cylinder.get('valid') else None,
            line[-1] - line[0],
            prefer_cylinder_axis=cylinder_is_full_segment)
        point_estimator = "local_stem_centerline_regression"
        if (cylinder and cylinder.get('valid')
                and axis_estimator in ("local_cylinder_consensus", "ransac_cylinder_axis")):
            try:
                if config.offset_m > 0:
                    # Positive offsets are measured from the fruit-facing visible
                    # endpoint selected by the local centreline.
                    point = _project_point_to_cylinder_axis(point, cylinder)
                    point_estimator = "ransac_cylinder_axis_projection"
                else:
                    # The zero-offset cut point is the robust centre of the visible
                    # usable cylinder segment. Quantiles reduce endpoint-mask noise;
                    # only RANSAC inliers from this fresh RGB-D frame are used.
                    point = _robust_cylinder_segment_midpoint(xyz, cylinder)
                    point_estimator = "ransac_trimmed_visible_segment_midpoint"
            except ValueError:
                rejected.append(f"stem_{component}:invalid_cylinder_axis_projection")
                continue
        if residual > config.max_line_residual_m:
            rejected.append(f"stem_{component}:no_reliable_local_straight_segment")
            continue
        local_cut_support = _local_observed_cut_support(
            interior, u, v, line_uv, cumulative, target,
            config.endpoint_margin_m, x0, y0)
        if partial_observed_segment and length < config.min_length_m:
            if (not local_cut_support['local_cut_continuous_support']
                    or local_cut_support['local_cut_inlier_coverage'] < .80):
                rejected.append(f"stem_{component}:partial_segment_cut_not_observed")
                continue
        if profile:
            phase_ms["centerline_ms"] += (time.perf_counter() - phase_started) * 1000.0
        # With a reserved fruit anchor, do not re-associate from a fresh fruit mask.
        # Otherwise associate the closest observed fruit component in this frame.
        if use_anchor:
            fruit_component = int(component)
            fruit_end_m = line[0].astype(float).tolist()
        else:
            nearest = int(np.argmin((fruit_u - line_uv[0, 0]) ** 2 + (fruit_v - line_uv[0, 1]) ** 2))
            fruit_component = int(fruit_labels[fruit_v[nearest], fruit_u[nearest]])
            fruit_end_m = None
        legacy_point = point.copy()
        silhouette = None
        if config.silhouette_center_enabled:
            local_indices = np.flatnonzero(np.abs(cumulative-target) <= .005)
            if len(local_indices) < 3:
                local_indices = np.arange(max(0,segment-2),min(len(line_uv),segment+4))
            local_pixels = line_uv[local_indices] - np.array([x0,y0])
            silhouette = estimate_silhouette_cylinder_center(
                region, local_pixels, local_fit_point, local_fit_axis, k, config)
        if config.silhouette_center_enabled:
            if silhouette and silhouette.get('valid'):
                point = np.asarray(silhouette['point_m'], dtype=np.float64)
                axis = np.asarray(silhouette['axis_away_from_fruit'], dtype=np.float64)
                point_estimator = 'camera_facing_silhouette_center'
                axis_estimator = 'local_centerline_tangent'
            else:
                # A one-sided fit may be numerically sound but physically lie in
                # front of the measured stem. Never return that axis as a cut.
                radial = local_fit_point / np.linalg.norm(local_fit_point)
                radial -= local_fit_axis * np.dot(radial, local_fit_axis)
                radial /= max(np.linalg.norm(radial), 1e-9)
                signed_mm = float(np.dot(legacy_point-local_fit_point, radial))*1000.0
                radius_mm = float(cylinder.get('radius_mm', 0.0)) if cylinder else 0.0
                if (point_estimator != 'ransac_trimmed_visible_segment_midpoint'
                        or radius_mm <= 0.0 or signed_mm < 0.25*radius_mm
                        or signed_mm > 1.5*radius_mm):
                    rejected.append(f"stem_{component}:silhouette_unavailable_and_cylinder_center_untrusted")
                    continue
        entry = {
            "component": int(component), "fruit_component": fruit_component,
            "point_m": point.astype(float).tolist(), "pixel": pixel.tolist(),
            "surface_point_m": surface_point.astype(float).tolist(),
            "axis_away_from_fruit": axis.astype(float).tolist(),
            "visible_length_mm": length * 1000, "offset_from_visible_base_mm": target * 1000,
            "support_points": support, "valid_depth_fraction": len(z) / interior_count,
            "partial_observed_segment": bool(partial_observed_segment and length < config.min_length_m),
            **local_cut_support,
            "local_line_residual_mm": residual * 1000,
            "axis_estimator": axis_estimator, "point_estimator": point_estimator,
            "local_cylinder_axis_angle_deg": cylinder_axis_angle,
            "_local_fit_point_m": local_fit_point.astype(float).tolist(),
            "_local_fit_axis": local_fit_axis.astype(float).tolist(),
            "_silhouette_fit": silhouette,
            "median_depth_mad_mm": float(np.median(noise)) * 1000,
            "centerline_pixels": line_uv.tolist(),
            "point_reference": ("camera_facing_silhouette_center" if point_estimator == "camera_facing_silhouette_center"
                                else "ransac_visible_cylinder_segment" if point_estimator == "ransac_trimmed_visible_segment_midpoint"
                                else "local_stem_centerline"), "centerline_binning": centerline_binning,
            "centerline_bin_count": bin_count,
            "cylinder_fit": cylinder,
        }
        if fruit_end_m is not None:
            entry["fruit_end_m"] = fruit_end_m
        candidates.append(entry)
        if inlier_mask is not None:
            inlier_mask[v, u] = True
    if profile:
        phase_ms["total_ms"] = (time.perf_counter() - total_started) * 1000.0
        phase_ms["candidates"] = len(candidates)
        print("STEM_GEOMETRY_PROFILE", phase_ms, file=__import__("sys").stderr, flush=True)
    if use_anchor:
        # Group ownership is checked by the caller before extraction.
        # The saved fruit anchor fixes axis orientation only.
        for item in candidates:
            item["ambiguous_association"] = False
    else:
        # More than one stem attached to one merged fruit is ambiguous for automatic selection.
        fruit_ids = [item["fruit_component"] for item in candidates]
        for item in candidates:
            item["ambiguous_association"] = fruit_ids.count(item["fruit_component"]) > 1
    return candidates, rejected
