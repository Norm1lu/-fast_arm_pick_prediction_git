"""Optional one-pass native path for detector uint16 instance planes.

Any unsupported input or missing library uses the established NumPy algorithm.
The returned arrays own fresh storage; the original source is never mutated.
"""
import ctypes
from pathlib import Path
import numpy as np

_UNSET = object()
_function = _UNSET
_CAPACITY = 301  # The detector protocol admits 1..300 plus 65535 ambiguity.


def _load():
    global _function
    if _function is _UNSET:
        try:
            from ament_index_python.packages import get_package_prefix
            path = Path(get_package_prefix('fast_arm_fruit_perception')) / 'lib/libfruit_instance_components.so'
            library = ctypes.CDLL(str(path))
            func = library.fruit_label_components_v1
            func.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
                             ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double)]
            func.restype = ctypes.c_int
            _function = func
        except (ImportError, LookupError, OSError, AttributeError):
            _function = None
    return _function


def native_labelled_components(source):
    if (not isinstance(source, np.ndarray) or source.ndim != 2 or
            source.dtype != np.dtype(np.uint16) or not source.size or
            source.size > np.iinfo(np.int32).max):
        return None
    func = _load()
    if func is None:
        return None
    raw = np.ascontiguousarray(source)
    labels = np.empty(raw.shape, dtype=np.int32)
    stats = np.zeros((_CAPACITY, 5), dtype=np.int32)
    centroids = np.full((_CAPACITY, 2), np.nan, dtype=np.float64)
    h, w = raw.shape
    n = func(raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), h, w, _CAPACITY,
             labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
             stats.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
             centroids.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    if n < 1 or n > _CAPACITY:
        return None
    return n, labels, stats[:n].copy(), centroids[:n].copy()
