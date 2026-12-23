"""Bounded native RANSAC cylinder filtering for already segmented stem pixels."""
import ctypes
import time
from pathlib import Path
import numpy as np

_library = None


def _native():
    global _library
    if _library is None:
        from ament_index_python.packages import get_package_prefix
        lib = ctypes.CDLL(str(Path(get_package_prefix('fast_arm_fruit_perception')) / 'lib/libfruit_cylinder_ransac.so'))
        lib.fruit_cylinder_ransac.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, *([ctypes.c_double]*5),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_double)]
        lib.fruit_cylinder_ransac.restype = ctypes.c_int
        _library = lib
    return _library.fruit_cylinder_ransac


def ensure_backend():
    """Fail at startup if an enabled compiled filter has not been installed."""
    _native()


def fit_cylinder(points, *, iterations=96, max_points=384, threshold=.0008,
                 radius_min=.0005, radius_max=.006, min_ratio=.65, min_length=.012,
                 axis_hint=None):
    start = time.perf_counter()
    xyz = np.ascontiguousarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('Cylinder input must be finite XYZ points')
    mask = np.zeros(len(xyz), np.uint8)
    values = np.zeros(13, np.float64)
    if len(xyz) < 24:
        return mask.view(bool), {'valid': False, 'reason': 'insufficient_cylinder_points'}
    # Remove only a small, clearly separated depth island. On D405, isolated
    # background pixels can sit ~50 mm behind the stem and rotate the PCA seed;
    # the native RANSAC then finds no model despite >90% clean stem points.
    # Smoothly tilted stems are kept because they have no large depth gap.
    sorted_z = np.sort(xyz[:, 2])
    gaps = np.diff(sorted_z)
    split = int(np.argmax(gaps)) if len(gaps) else 0
    working_indices = np.arange(len(xyz))
    if (len(gaps) and gaps[split] > .020
            and max(split + 1, len(xyz) - split - 1) >= .85 * len(xyz)):
        if split + 1 >= len(xyz) - split - 1:
            working_indices = np.flatnonzero(xyz[:, 2] <= sorted_z[split])
        else:
            working_indices = np.flatnonzero(xyz[:, 2] >= sorted_z[split + 1])
    working_xyz = np.ascontiguousarray(xyz[working_indices])
    working_mask = np.zeros(len(working_xyz), np.uint8)
    hint = None
    if axis_hint is not None:
        hint = np.asarray(axis_hint, dtype=np.float64).reshape(-1)
        if hint.shape != (3,) or not np.isfinite(hint).all():
            raise ValueError('Cylinder axis hint must contain three finite values')
        norm = float(np.linalg.norm(hint))
        if norm <= 1e-9:
            raise ValueError('Cylinder axis hint must have nonzero length')
        hint = np.ascontiguousarray(hint / norm)
    hint_ptr = (None if hint is None else
                hint.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    count = _native()(working_xyz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(working_xyz),
        max_points, iterations, threshold, radius_min, radius_max, min_ratio, min_length,
        hint_ptr, working_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if count < 0:
        raise ValueError('Cylinder fitting failed or configuration is invalid')
    # The outliers still count against the ORIGINAL inlier ratio. Filtering may
    # improve the search direction, but cannot make a weak original mask pass.
    original_ratio = float(count) / len(xyz)
    if count and original_ratio < min_ratio:
        count = 0
        working_mask.fill(0)
    mask[working_indices] = working_mask
    result = dict(valid=bool(count), reason='cylinder_inliers' if count else 'no_supported_cylinder',
                  input_points=len(xyz), inlier_points=count, iterations=iterations,
                  iterations_executed=int(values[11]), axis_hint_used=bool(values[12]),
                  sampled_points=min(max_points, len(working_xyz)), axis_hint_supplied=hint is not None,
                  depth_outliers_removed=len(xyz)-len(working_xyz),
                  fit_ms=(time.perf_counter()-start)*1000)
    if count:
        result.update(axis_point_m=values[:3].tolist(), axis=values[3:6].tolist(),
                      radius_mm=float(values[6]*1000), inlier_ratio=original_ratio, filtered_inlier_ratio=float(values[7]),
                      radial_rms_mm=float(values[8]*1000), axial_span_mm=float(values[9]*1000),
                      angular_coverage_deg=float(np.degrees(values[10])))
    return mask.view(bool), result
