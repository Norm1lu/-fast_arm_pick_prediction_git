"""Camera-space crop geometry composited over recorded RGB-D inputs.

Dimensions and colours follow fast_arm_mujoco/greenhouse_crop.py (STAGES,
berry_assets and pedicels). This CPU renderer uses the ellipsoid flesh proxy,
a curved stem and a serrated leaflet, without requiring a MuJoCo/GL context.
Only measured group pixels and camera calibration determine their placement.
"""
from functools import lru_cache

import numpy as np

from .point3d import _deproject, fruit_anchor


# Radius, half height and colour for ripe, turning, white and green berries.
_STAGES = ((.016, .022, (217, 32, 32)), (.014, .019, (240, 120, 97)),
           (.012, .015, (219, 209, 148)), (.009, .012, (99, 148, 43)))


@lru_cache(maxsize=8)
def _rays(k, d, model, width, height):
    y, x = np.indices((height, width), dtype=np.float32)
    xyz = _deproject(x.ravel(), y.ravel(), np.ones(x.size, np.float32),
                     dict(camera_k=k, camera_d=d, distortion_model=model))
    return xyz[:, :2].T.reshape(2, height, width)


def _project(xyz, sample):
    """Inverse of point3d._deproject with the same distortion convention."""
    import cv2
    k = np.asarray(sample['camera_k'], np.float64).reshape(3, 3)
    d = np.asarray(sample.get('camera_d', ()), np.float64)
    if not np.any(d):
        return xyz[:, :2] / xyz[:, 2:] * (k[0, 0], k[1, 1]) + k[:2, 2]
    projector = (cv2.fisheye.projectPoints if sample.get('distortion_model') == 'equidistant'
                 else cv2.projectPoints)
    zero = np.zeros(3)
    return projector(np.ascontiguousarray(xyz).reshape(-1, 1, 3), zero, zero, k, d)[0].reshape(-1, 2)


def tilt_scene(sample, inputs, target, rng):
    """Rigidly rotate the observed cluster and its supervision in camera space.

    Returns training metadata, unpacked RGB-D and the rotated reference point.
    New surfaces behind the original view are unknown and remain depth holes.
    The returned metadata cannot be mistaken for a new recorded sample.
    """
    import cv2
    rgb, depth, labels, fruit, group, scale, roi = inputs
    z = depth.astype(np.float32)*scale
    finite = np.isfinite(z) & (z >= .05) & (z <= 1.5)
    group_mask = labels[1] == group
    observed = z[group_mask & finite]
    if len(observed) < 24:
        return None
    # Estimate a local surface from measured depths alone. Distant background
    # visible between stems must not follow the berry's rotation.
    median = np.median(observed)
    span = np.clip(5.*np.median(np.abs(observed-median)), .04, .08)
    mask = group_mask | ((labels[0] == fruit) if fruit else False)
    y, x = np.nonzero(mask & finite & (np.abs(z-median) <= span))
    if len(x) < 24:
        return None
    xyz = _deproject(x+roi[0], y+roi[1], z[y, x], sample)
    pivot = np.median(xyz, axis=0)
    angle = np.deg2rad(rng.uniform(20., 50.) * rng.choice((-1., 1.)))
    tip = np.deg2rad(rng.uniform(-12., 12.))
    axis = rng.uniform(-np.pi, np.pi)
    roll = cv2.Rodrigues(np.array([0., 0., angle]))[0]
    pitch = cv2.Rodrigues(np.array([np.cos(axis)*tip, np.sin(axis)*tip, 0.]))[0]
    rotation = pitch @ roll

    def rotate(points):
        return (np.asarray(points)-pivot) @ rotation.T + pivot

    moved = rotate(xyz)
    width = sample.get('image_width', roi[2])
    height = sample.get('image_height', roi[3])
    uv = np.rint(_project(moved, sample))
    valid = ((uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
             & (moved[:, 2] >= .05) & (moved[:, 2] <= 1.5))
    if depth.dtype.kind == 'u':
        valid &= np.rint(moved[:, 2]/scale) <= np.iinfo(depth.dtype).max
    if np.count_nonzero(valid) < 24:
        return None
    # Stable z-buffer at the projected pixel. Select RGB, labels and depth from
    # the same nearest source pixel even if the depths round to the same unit.
    u, v = uv[valid].astype(np.int32).T
    pixel = v*width + u
    order = np.lexsort((moved[valid, 2], pixel))
    chosen = order[np.r_[True, np.diff(pixel[order]) != 0]]
    src = np.flatnonzero(valid)[chosen]
    u, v = u[chosen], v[chosen]
    x0, y0 = max(0, int(u.min())-8), max(0, int(v.min())-8)
    x1, y1 = min(width, int(u.max())+9), min(height, int(v.max())+9)
    region = [x0, y0, x1, y1]
    shape = (y1-y0, x1-x0)
    colour = np.zeros((*shape, 3), dtype=rgb.dtype)
    distance = np.zeros(shape, dtype=depth.dtype)
    masks = np.zeros((3, *shape), dtype=labels.dtype)
    dst = (v-y0, u-x0)
    colour[dst] = rgb[y[src], x[src]]
    distance[dst] = np.rint(moved[src, 2]/scale)
    masks[:, dst[0], dst[1]] = labels[:, y[src], x[src]]
    if np.count_nonzero(masks[1] == group) < 24:
        return None
    # Transform the labels only after rasterisation. Avoid exposing stale
    # pixel projections, fitted points or payload from the original frame.
    anchor = fruit_anchor(sample)
    reference = rotate(target)
    if not .05 <= reference[2] <= 1.5:
        return None
    meta = {key: sample[key] for key in ('camera_k', 'camera_d', 'distortion_model',
            'image_width', 'image_height', 'camera_frame', 'depth_scale_m') if key in sample}
    meta['roi_xyxy'] = region
    if anchor is not None:
        anchor = rotate(anchor)
        if not .05 <= anchor[2] <= 1.5:
            return None
        meta['fruit_point_camera_m'] = anchor.tolist()
    return meta, (colour, distance, masks, fruit, group, scale, region), reference


def _berry(x, y, center, angle, rng):
    """Nearest surface along each calibrated optical ray, in metres."""
    radius, height, colour = _STAGES[rng.choice(4, p=(.55, .2, .1, .15))]
    scale = rng.choice((.84, 1., 1.14))
    radius, height = radius * scale, height * scale
    ca, sa = np.cos(angle), np.sin(angle)
    ax, ay, az = 1. / height**2, 1. / (1.05 * radius)**2, 1. / (.94 * radius)**2
    # Align the long axis in the image plane, then solve (ray*z-c)'Q(ray*z-c)=1.
    u, v = ca*x + sa*y, ca*y - sa*x
    cx, cy, cz = center
    cu, cv = ca*cx + sa*cy, ca*cy - sa*cx
    a = ax*u*u + ay*v*v + az
    b = ax*cu*u + ay*cv*v + az*cz
    det = b*b - a*(ax*cu**2 + ay*cv**2 + az*cz**2 - 1.)
    root = np.sqrt(np.maximum(det, 0.))
    z = np.where(det >= 0., (b-root)/a, np.inf)
    shade = .68 + .4*np.minimum(1., root/np.sqrt(a))
    return z, shade, colour


def _foliage(x, y, center, angle, rng, leaf):
    """Intersect a tilted surface, then add rib relief or a curved tube profile."""
    ca, sa = np.cos(angle), np.sin(angle)
    cx, cy, cz = center
    tilt = rng.uniform(-.45, .45)
    z = (cz - tilt*(ca*cx + sa*cy)) / (1. - tilt*(ca*x + sa*y))
    dx, dy = x*z - cx, y*z - cy
    along = (ca*dx + sa*dy)*np.sqrt(1. + tilt**2)
    across = ca*dy - sa*dx
    if leaf:
        t = np.clip(along/.045 + .5, 0., 1.)
        arch = np.maximum(np.sin(np.pi*t), 0.)
        teeth = 1. - np.abs((17.*t % 2.) - 1.)
        half_width = (.013 + .003*teeth)*arch**.72
        inside = (np.abs(along) < .0225) & (np.abs(across) < half_width)
        rib = np.maximum(0., 1. - np.abs(across)/.016)*arch
        z = z + .003*(t - rib)
        shade = .76 + .24*rib + .23*(np.abs(across) < .00065)
        colour = (64, 130, 38)
    else:
        radius = rng.uniform(.00105, .00165)
        half_length = rng.uniform(.033, .061)
        offset = across - rng.uniform(-.010, .010)*(along/half_length)**2
        inside = (np.abs(along) < half_length) & (np.abs(offset) < radius)
        profile = np.sqrt(np.maximum(0., 1. - (offset/radius)**2))
        z = z - radius*profile
        shade = .7 + .4*profile
        colour = (91, 144, 50)
    return np.where(inside, z, np.inf), shade, colour


def augment_scene(sample, inputs, rng, kind, *, keep_group=None, diagnostics=None):
    """Return (unpacked inputs or None, fraction of valid group depth covered).

    `kind` is fruit, leaf, stem or mixed. `keep_group` simulates a contaminated
    target mask when true, clean foreground segmentation when false, or samples
    both when omitted. Never use a fitted cut point or a fruit anchor to choose
    an occluder. Input coordinates, IDs and crop bounds stay in the same frame.
    Supply a fresh diagnostics dict to inspect the neighbour and visibility.
    """
    if kind not in ('fruit', 'leaf', 'stem', 'mixed'):
        raise ValueError('unknown scene occlusion kind')
    rgb, depth, labels, fruit, group, scale, roi = inputs
    z = depth.astype(np.float32) * scale
    valid = (labels[1] == group) & np.isfinite(z) & (z >= .05) & (z <= 1.5)
    rows, cols = np.nonzero(valid)
    count = len(rows)
    if count < 25:
        return None, 0.
    k = tuple(np.asarray(sample['camera_k']).ravel())
    d = tuple(sample.get('camera_d', ()))
    rays = _rays(k, d, sample.get('distortion_model'), sample.get('image_width', roi[2]),
                 sample.get('image_height', roi[3]))
    x, y = rays[:, roi[1]:roi[3], roi[0]:roi[2]]
    surface = float(np.median(z[valid]))
    colour, distance, masks = rgb.copy(), depth.copy(), labels.copy()
    # Keep the z-buffer in sensor units. A tie in metres after rounding must
    # not replace the observed surface due to float32/float64 conversions.
    buffer = np.where(np.isfinite(z) & (z > 0.), depth, np.inf)
    owner = np.zeros_like(depth, dtype=np.uint8)
    if keep_group is None:
        keep_group = bool(rng.integers(2))
    objects = ('fruit', 'stem', 'leaf') if kind == 'mixed' else (kind,)
    for index, shape in enumerate(objects, 1):
        # Start from an observed ray, offset broad occluders towards the edge
        # so at least part of the original berry usually remains visible.
        pixel = rng.integers(count)
        row, col = rows[pixel], cols[pixel]
        angle = rng.uniform(-np.pi, np.pi)
        if shape == 'fruit':
            cz = max(.071, surface - rng.uniform(.019, .047))
            offset = rng.uniform(.007, .018)
        else:
            cz = max(.058, surface - rng.uniform(.008, .035))
            offset = rng.uniform(.007, .017) if shape == 'leaf' else 0.
        center = (x[row, col]*cz - np.sin(angle)*offset,
                  y[row, col]*cz + np.cos(angle)*offset, cz)
        if shape == 'fruit':
            foreground, shade, base = _berry(x, y, center, angle, rng)
            if diagnostics is not None:
                diagnostics['neighbor_center_m'] = [float(c) for c in center]
        else:
            foreground, shade, base = _foliage(x, y, center, angle, rng, shape == 'leaf')
        # Compare quantized depth so a tie never erases a measured pixel.
        raw = np.rint(foreground/scale)
        hit = (raw*scale >= .05) & (raw*scale <= 1.5) & (raw < buffer)
        if distance.dtype.kind == 'u':
            hit &= raw <= np.iinfo(distance.dtype).max
        buffer[hit] = raw[hit]
        distance[hit] = raw[hit]
        illumination = rng.uniform(.72, 1.18)
        colour[hit] = np.clip(shade[hit, None]*base*illumination, 0, 255).astype(np.uint8)
        owner[hit] = index
    covered = owner > 0
    removed = np.count_nonzero(covered & valid)
    fraction = removed / count
    if diagnostics is not None:
        diagnostics.update(keep_group=bool(keep_group), original_pixels=count,
                           covered_pixels={s: int(np.count_nonzero(valid & (owner == i)))
                                           for i, s in enumerate(objects, 1)})
    if removed < 4 or count - removed < 24:
        return None, fraction
    masks[0, covered] = 0
    masks[2, covered] = 0
    if not keep_group:
        masks[1, covered] = 0
    return (colour, distance, masks, fruit, group, scale, roi), fraction
