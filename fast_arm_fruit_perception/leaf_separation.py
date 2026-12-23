"""Conservative separation of a narrow stem from attached broad mask regions.

The detector's instance and fruit-group ownership are established before this
module runs. It only removes pixels from that instance; it never borrows another
object or invents depth. A visually ambiguous branch must not produce a cut.
"""
import cv2
import numpy as np
from functools import lru_cache


@lru_cache(maxsize=1)
def _native_thinning():
    """Optional exact accelerator; source-only installs keep OpenCV/NumPy."""
    import ctypes
    from pathlib import Path
    try:
        from ament_index_python.packages import get_package_prefix
        library = ctypes.CDLL(str(Path(get_package_prefix('fast_arm_fruit_perception')) /
                                  'lib/libfruit_stem_thinning.so'))
        function = library.fruit_stem_thinning_v1
        byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=2, flags='C_CONTIGUOUS')
        function.argtypes = [byte_array, ctypes.c_int, ctypes.c_int, byte_array]
        function.restype = ctypes.c_int
        return function
    except (ImportError, LookupError, OSError, AttributeError):
        return None


def _thin_fallback(image):
    """Zhang-Suen thinning when the OpenCV contrib module is unavailable."""
    padded = np.pad(image.astype(bool), 1)
    for _ in range(sum(image.shape) + 1):
        changed = False
        for phase in (0, 1):
            c = padded[1:-1, 1:-1]
            p2, p3, p4 = padded[:-2, 1:-1], padded[:-2, 2:], padded[1:-1, 2:]
            p5, p6, p7 = padded[2:, 2:], padded[2:, 1:-1], padded[2:, :-2]
            p8, p9 = padded[1:-1, :-2], padded[:-2, :-2]
            around = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(p.astype(np.uint8) for p in around)
            transitions = sum((~a & b).astype(np.uint8)
                              for a, b in zip(around, around[1:] + around[:1]))
            if phase == 0:
                blocked = (p2 & p4 & p6) | (p4 & p6 & p8)
            else:
                blocked = (p2 & p4 & p8) | (p2 & p6 & p8)
            remove = c & (count >= 2) & (count <= 6) & (transitions == 1) & ~blocked
            if np.any(remove):
                c[remove] = False
                changed = True
        if not changed:
            return padded[1:-1, 1:-1]
    raise ValueError('leaf_thinning_did_not_converge')


def _skeleton(image):
    native = _native_thinning()
    if native is not None:
        binary = np.ascontiguousarray(image, dtype=np.uint8)
        output = np.empty_like(binary)
        if native(binary, *binary.shape, output) == 0:
            return output.view(bool)
    backend = getattr(getattr(cv2, 'ximgproc', None), 'thinning', None)
    if backend is None:
        return _thin_fallback(image)
    return backend(image.astype(np.uint8)*255) != 0


def separate_stem_region(region, fruit_pixel):
    """Return an instance-local mask and diagnostics; do not modify the input.

    Suspicious width changes or skeleton branches trigger a narrow-axis search.
    The reserved fruit supplies a geometric preference, not permission to merge
    instances. Competing axes or a missing anchor fail closed.
    """
    region = np.asarray(region, dtype=bool)
    if region.ndim != 2 or region.size == 0 or region.size > 262144 or not np.any(region):
        raise ValueError('leaf_mask_invalid_or_too_large')
    binary = region.astype(np.uint8)
    skeleton = _skeleton(binary)
    sy, sx = np.where(skeleton)
    clean = dict(mode='unchanged', excluded_pixels=0)
    if len(sx) < 12:
        return region, clean
    if len(sx) > 4096:
        raise ValueError('leaf_separation_too_complex')
    counts = cv2.filter2D(skeleton.astype(np.uint8), -1, np.ones((3, 3), np.uint8),
                          borderType=cv2.BORDER_CONSTANT)
    branches = int(np.count_nonzero(skeleton & (counts >= 4)))
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    q05, q25, q75, q95 = np.quantile(distance[sy, sx], [.05, .25, .75, .95])
    if branches < 6 and q75 <= 1.25*max(float(q25), 1.) and q05 >= .60*q95:
        return region, clean
    if fruit_pixel is None:
        raise ValueError('leaf_separation_missing_fruit_anchor')
    fruit_pixel = np.asarray(fruit_pixel, dtype=float)
    if fruit_pixel.shape != (2,) or not np.isfinite(fruit_pixel).all():
        raise ValueError('leaf_separation_invalid_fruit_anchor')
    points = np.column_stack((sx, sy))
    lines = cv2.HoughLinesP(skeleton.astype(np.uint8)*255, 1, np.pi/180,
                            threshold=10, minLineLength=12, maxLineGap=6)
    if lines is None:
        raise ValueError('leaf_separation_no_supported_axis')
    if len(lines) > 256:
        raise ValueError('leaf_separation_too_complex')
    options = []
    for x1, y1, x2, y2 in lines[:, 0]:
        origin = np.array([x1, y1], dtype=float)
        direction = np.array([x2-x1, y2-y1], dtype=float)
        length = float(np.linalg.norm(direction))
        if length < 12:
            continue
        direction /= length
        normal = np.array([-direction[1], direction[0]])
        near = np.abs((points-origin) @ normal) < 2.
        if near.sum() < 12:
            continue
        radii = distance[sy[near], sx[near]]
        radius = float(np.median(radii))
        low, high = np.quantile(radii, [.25, .75])
        if low < .72*radius or high > 1.35*radius:
            continue
        votes = int(near.sum())/max(radius, 1.)
        fruit_distance = abs(float((fruit_pixel-origin) @ normal))
        score = votes/(1.+(fruit_distance/max(2*radius, 12.))**2)
        options.append((score, origin, direction, radius, points[near]))
    if not options:
        raise ValueError('leaf_separation_no_supported_axis')
    score, origin, direction, radius, fit_points = max(options, key=lambda item: item[0])
    fit = cv2.fitLine(fit_points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    direction, origin = fit[:2].astype(float), fit[2:].astype(float)
    normal = np.array([-direction[1], direction[0]])
    yy, xx = np.where(binary)
    outside = np.abs((np.column_stack((xx, yy))-origin) @ normal) > max(radius+1.5, 1.2*radius)
    removed = int(outside.sum())
    if score < .3:
        raise ValueError('leaf_separation_ambiguous_shape')
    if removed < max(40, int(len(xx)*.15)):
        # Keep the original shape. The caller still requires independent 3-D
        # evidence because the visual signs of contamination remain ambiguous.
        return region, dict(mode='inspect', excluded_pixels=0, branches=branches)
    if abs(float((fruit_pixel-origin) @ normal)) > max(40., radius*5):
        raise ValueError('leaf_separation_axis_too_far_from_fruit')
    for rival, rival_origin, rival_direction, rival_radius, _ in options:
        alignment = abs(float(np.dot(direction, rival_direction)))
        offset = abs(float(np.dot(rival_origin-origin, normal)))
        if (rival >= score*.45 and
                (alignment < .906307787 or offset > 1.5*max(radius, rival_radius))):
            raise ValueError('leaf_separation_competing_axes')
    filtered = binary.copy()
    filtered[yy[outside], xx[outside]] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filtered, 8)
    if n <= 1:
        raise ValueError('leaf_separation_disconnected')
    component = 1+int(np.argmax(stats[1:, 4]))
    selected = labels == component
    excluded = int(np.count_nonzero(region) - np.count_nonzero(selected))
    return selected, dict(mode='filtered', excluded_pixels=excluded, branches=branches)
