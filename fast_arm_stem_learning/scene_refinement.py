"""Compact geometry and appearance summaries for a frozen camera-frame PointNet."""
import numpy as np

VERSION = 'stem_scene_residual_v1'
LIMIT_M = .04


def scene_rejection(inputs, prediction, *, group):
    """Veto uncertain ownership using only the current measured crop.

    A single instance ID need not imply a single depth surface. Check for
    touching layers as well as separately segmented fruits and pedicels.
    """
    rgb, depth, labels, fid, gid, scale, _ = inputs
    if group and prediction['point_count'] < 64:
        return 'insufficient_group_support'
    selected = labels[1] == gid
    for plane, minimum, reason in ((0, 24, 'multiple_fruits'), (2, 5, 'multiple_stems')):
        ids, counts = np.unique(labels[plane][selected], return_counts=True)
        substantial = ids[(ids != 0) & (counts >= minimum)]
        if (len(substantial) > 1 or 65535 in substantial or
                (plane == 0 and fid and len(substantial) and fid not in substantial)):
            return reason
    z = depth.astype(np.float32) * scale
    valid = selected & np.isfinite(z) & (z >= .05) & (z <= 1.5)
    # Group-only input can lack both fruit and stem masks. Use the chromatic
    # fruit surface when available, keeping green leaves out of this check.
    body = valid & (labels[0] != 0)
    if body.sum() < 24:
        body = valid & (rgb[..., 0].astype(np.int16) > rgb[..., 1] + 20.)
    if body.sum() < 24:
        body = valid
    if body.sum() < 24:
        return 'insufficient_surface'
    # Look for two locally smooth sides of a step. The silhouette often has
    # isolated bad disparities or a one-pixel RGB/depth alignment error.
    import cv2
    inner = cv2.erode(body.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if inner.sum() < 24:
        inner = body
    def steps(mask):
        count = 0
        for axis in (0, 1):
            m, d = mask.swapaxes(0, axis), z.swapaxes(0, axis)
            neighbours = m[1:] & m[:-1]
            delta = np.abs(np.diff(d, axis=0))*1000.
            count += np.count_nonzero(neighbours[:-2] & neighbours[1:-1] & neighbours[2:]
                                      & (delta[:-2] < 4.) & (delta[2:] < 4.) & (delta[1:-1] > 10.))
        return count
    if steps(inner) >= 4 or steps(body) >= 24:
        return 'depth_discontinuity'
    q05, q95 = np.percentile(z[body], (5, 95))
    if q95 - q05 > .023:
        return 'depth_layers'
    if group and not fid:
        # A foreground berry may be green. Verify the entire group again
        # without the colour prior, requiring both a step and a broad depth range.
        surface = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if surface.sum() < 24:
            surface = valid
        if steps(surface) >= 4 and np.ptp(np.percentile(z[surface], (5, 95))) > .023:
            return 'multiple_group_surfaces'
    if not group and q05 < prediction['fruit_camera_m'][2] - .014:
        return 'foreground_at_fruit'
    return None


def verify_peripheral_overlap(sample, inputs, prediction, group_model):
    """Check whether the only conflict is a small, distant part of another fruit.

    Both regressors see the original image. Only the surface check is repeated
    on the identified fruit. Never split a depth step inside that fruit.
    """
    from .group_point3d import make_group_points
    from .point3d import project_to_roi

    if (sample.get('stage') != 'stem' or sample.get('reason') != 'no_valid_cut_candidate'
            or sample.get('association_verified') is not True
            or sample.get('stem_association_verified') is not False
            or sample.get('candidate') is not None or group_model is None
            or sample.get('capture_stamp_ns') != sample.get('depth_stamp_ns')):
        return None
    rgb, depth, labels, fid, gid, scale, roi = inputs
    fruit, selected = labels[0] == fid, labels[1] == gid
    other = (labels[0] != 0) & ~fruit
    own = np.count_nonzero(fruit & selected)
    conflict = np.count_nonzero(other & selected)
    # The upstream association already requires 80% containment. Require an
    # almost complete single fruit here and at most 1% spill from other IDs.
    if (not fid or own < 100 or own < .95 * np.count_nonzero(fruit)
            or not 0 < conflict <= .01 * own):
        return None
    isolated = labels.copy()
    isolated[0, other] = 0
    if scene_rejection((rgb, depth, isolated, fid, gid, scale, roi), prediction, group=False):
        return None
    points = make_group_points(sample, inputs)
    if points is None or len(points[0]) < 64:
        return None
    group = group_model.predict(*points)
    if group is None:
        return None
    cut = np.asarray(prediction['point_camera_m'])
    check = np.asarray(group['point_camera_m'])
    difference = float(np.linalg.norm(cut - check))
    if not np.isfinite(difference) or difference > .003:
        return None

    z = depth.astype(np.float32) * scale
    valid = np.isfinite(z) & (z >= .05) & (z <= 1.5)
    if np.count_nonzero(fruit & selected & valid) < .8 * own:
        return None
    h, w = z.shape
    k = np.asarray(sample['camera_k']).reshape(3, 3)
    if not (k[0, 0] > 0 and k[1, 1] > 0):
        return None
    yy, xx = np.ogrid[:h, :w]
    collision = other | (labels == 65535).any(axis=0) | ((labels[1] > 0) & ~selected)
    for point, radius in ((prediction['fruit_camera_m'], .008), (cut, .006), (check, .006)):
        uv = project_to_roi(sample, roi, point)
        if uv is None:
            return None
        x, y = np.rint((np.asarray(uv) + 1) * [(w-1)/2, (h-1)/2]).astype(int)
        if not (2 <= x < w-2 and 2 <= y < h-2 and selected[y, x]):
            return None
        dz = z - point[2]
        supported = valid & selected & (np.abs(dz) <= .004)
        if not supported[y, x] or np.count_nonzero(supported[y-2:y+3, x-2:x+3]) < 16:
            return None
        # Check the measured neighbourhood in metres, including pixels just
        # outside the group. A foreground layer could hide a different stalk.
        local = ((xx-x)/k[0, 0])**2 + ((yy-y)/k[1, 1])**2 <= (radius/point[2])**2
        if np.any(local & (collision | (valid & (dz < -.006)))):
            return None
    return dict(other_pixels=int(conflict), target_pixels=int(own), agreement_m=difference)


def describe(points, delta, *, group):
    """Use only input channels available to this branch at inference.

    The original PointNet already pools the full crop. Preserve local geometry
    separately for coloured surfaces, the upper crop, and different depth layers
    so a foreground branch need not determine the entire prediction.
    """
    x = np.asarray(points, np.float32)
    xyz = x[:, :3]
    r, g, b = x[:, 3:6].T
    uv = x[:, 6:8] if group else x[:, 9:11]
    z = xyz[:, 2]
    regions = [r > g + .16, g > r + .04, uv[:, 1] < -.4,
               z < -.10, z > .10]
    if not group:
        regions.extend([x[:, 6] > .5, x[:, 8] > .5])
    # Each subset has an explicit occupancy, including the empty case.
    membership = np.array(regions, np.float32)
    count = membership.sum(1, keepdims=True)
    planes = np.column_stack((xyz, uv))
    means = (membership @ planes) / np.maximum(count, 1.)
    spread = np.sqrt(np.maximum(0., (membership @ (planes*planes)) /
                                np.maximum(count, 1.) - means**2))
    ranks = (np.array([.02, .1, .25, .5, .75, .9, .98]) * (len(x)-1)).astype(int)
    quantiles = np.partition(x[:, :6], ranks, axis=0)[ranks]
    # Covariance preserves the direction of tilt that independent quantiles lose.
    centered = x[:, :6] - x[:, :6].mean(axis=0)
    cross = centered[:, :3].T @ centered / len(x)
    return np.concatenate((delta, x[0, -3:], [len(x)/768.], quantiles.ravel(),
                           cross.ravel(), count.ravel()/len(x), means.ravel(),
                           spread.ravel())).astype(np.float32)


class SceneRefinement:
    """Bounded residual in metres. Checkpoints also retain the base weights."""

    def __init__(self, state, *, group):
        self.group = group
        if (not isinstance(state, dict) or state.get('schema') != VERSION
                or state.get('branch') != ('group' if group else 'fruit')):
            raise ValueError('Incompatible scene refinement')
        size = len(describe(np.zeros((24, 11 if group else 14), np.float32),
                            np.zeros(3), group=group))

        def array(key, shape):
            value = np.asarray(state.get(key), dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError('Invalid scene refinement ' + key)
            return value

        self.mean = array('mean', (size,))
        self.scale = array('scale', (size,))
        if np.any(self.scale <= 0):
            raise ValueError('Invalid scene feature scale')
        self.layers = []
        for index, output in enumerate((96, 48, 3)):
            self.layers.append((array('w'+str(index), (size, output)),
                                array('b'+str(index), (output,))))
            size = output

    def correction(self, x, delta):
        h = describe(x, delta, group=self.group)
        h = np.clip((h-self.mean) / self.scale, -5., 5.)
        for weight, bias in self.layers[:-1]:
            h = np.maximum(0., h @ weight + bias)
        weight, bias = self.layers[-1]
        return LIMIT_M * np.tanh(h @ weight + bias)
