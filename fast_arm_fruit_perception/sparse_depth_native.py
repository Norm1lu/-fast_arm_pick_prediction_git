"""Optional native hypothesis scoring; the original NumPy path is the fallback."""
import ctypes
from pathlib import Path
import numpy as np

_UNSET = object()
_function = _UNSET

def _load():
    global _function
    if _function is _UNSET:
        try:
            from ament_index_python.packages import get_package_prefix
            path = Path(get_package_prefix('fast_arm_fruit_perception'))/'lib/libfruit_sparse_depth_scores.so'
            lib = ctypes.CDLL(str(path))
            fn = lib.fruit_sparse_scores_v1
            dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32)
            fn.argtypes = [dp, dp, dp, ip, ctypes.c_int, dp, ctypes.c_int, ctypes.c_double, dp]
            fn.restype = ctypes.c_int
            _function = fn
        except (ImportError, LookupError, OSError, AttributeError):
            _function = None
    return _function

def hypothesis_scores(x, z, weights, groups, models, tolerance):
    fn = _load()
    if fn is None:
        return None
    n = len(x)
    if (not 12 <= n <= 200000 or len(z) != n or len(weights) != n or len(groups) != n
            or np.shape(models)[-1:] != (2,) or np.ndim(models) != 2
            or not 1 <= len(models) <= 96):
        return None
    x, z, weights, models = [np.ascontiguousarray(a, dtype=np.float64)
                             for a in (x, z, weights, models)]
    groups = np.ascontiguousarray(groups, dtype=np.int32)
    if any(a.ndim != 1 for a in (x, z, weights, groups)):
        return None
    scores = np.empty((len(models), 4), dtype=np.float64)
    dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32)
    result = fn(x.ctypes.data_as(dp), z.ctypes.data_as(dp), weights.ctypes.data_as(dp),
                groups.ctypes.data_as(ip), n, models.ctypes.data_as(dp), len(models),
                tolerance, scores.ctypes.data_as(dp))
    return scores if result == 0 else None

_bins_function = _UNSET

def image_bins(station, transverse, bounds):
    global _bins_function
    if _bins_function is _UNSET:
        try:
            from ament_index_python.packages import get_package_prefix
            lib = ctypes.CDLL(str(Path(get_package_prefix('fast_arm_fruit_perception'))/
                                  'lib/libfruit_sparse_depth_scores.so'))
            fn = lib.fruit_sparse_image_bins_v1
            dp = ctypes.POINTER(ctypes.c_double)
            fn.argtypes = [dp, dp, ctypes.c_int, ctypes.POINTER(ctypes.c_int64), ctypes.c_int, dp]
            fn.restype = ctypes.c_int
            _bins_function = fn
        except (ImportError, LookupError, OSError, AttributeError):
            _bins_function = None
    if _bins_function is None:
        return None
    station, transverse = [np.ascontiguousarray(a, dtype=np.float64)
                           for a in (station, transverse)]
    bounds = np.ascontiguousarray(bounds, dtype=np.int64)
    if (station.ndim != 1 or transverse.shape != station.shape or bounds.ndim != 1
            or not 1 <= len(station) <= 2000000 or not 2 <= len(bounds) <= 65):
        return None
    output = np.empty((len(bounds)-1, 3), dtype=np.float64)
    dp = ctypes.POINTER(ctypes.c_double)
    count = _bins_function(station.ctypes.data_as(dp), transverse.ctypes.data_as(dp),
                          len(station), bounds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                          len(bounds)-1, output.ctypes.data_as(dp))
    return output[:count] if 0 <= count < len(bounds) else None
