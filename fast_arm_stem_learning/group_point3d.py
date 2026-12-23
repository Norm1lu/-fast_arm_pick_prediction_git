"""Compact RGB-D group model with no fruit or stem segmentation dependency."""
import json
from pathlib import Path

import numpy as np

from .point3d import _deproject, _subset, NORMAL_SCALE_M


SCHEMA = 'group_rgbd_pointnet_xyz_v1'
PREPROCESSING = 'group_bbox_uv_v1'
MAX_POINTS = 512
CHANNELS = 11
LAYERS = ((11, 32), (32, 48), (96, 32), (32, 3))


def make_group_points(sample, inputs):
    """Sample real depth inside the selected group and centre it on its median."""
    rgb, depth, labels, _, group_id, scale, roi = inputs
    z = depth.astype(np.float32) * scale
    group_mask = labels[1] == group_id
    valid = group_mask & np.isfinite(z) & (z >= .05) & (z <= 1.5)
    selected = _subset(np.flatnonzero(valid), MAX_POINTS)
    if len(selected) < 24:
        return None
    ys, xs = np.divmod(selected, depth.shape[1])
    depths = z[ys, xs]
    median = np.median(depths)
    mad = np.median(np.abs(depths - median))
    keep = np.abs(depths - median) <= max(.025, min(.12, 4.5 * float(mad)))
    ys, xs, depths = ys[keep], xs[keep], depths[keep]
    if len(depths) < 24:
        return None
    xyz = _deproject(xs + roi[0], ys + roi[1], depths, sample)
    anchor = np.median(xyz, axis=0).astype(np.float64)
    relative = np.clip((xyz - anchor) / NORMAL_SCALE_M, -2, 2)
    colours = rgb[ys, xs].astype(np.float32) / 127.5 - 1
    group_y, group_x = np.nonzero(group_mask)
    pixels = np.column_stack((2 * (xs - group_x.min()) / max(1, np.ptp(group_x)) - 1,
                              2 * (ys - group_y.min()) / max(1, np.ptp(group_y)) - 1))
    camera_position = np.broadcast_to(
        np.clip(anchor / [.5, .5, 1.], -2, 2), (len(xyz), 3))
    features = np.concatenate((relative, colours, pixels, camera_position), axis=1)
    return features.astype(np.float32), anchor


class GroupPointCloudRegressor:
    """NumPy inference with validated weights loaded once per process."""

    def __init__(self, path):
        state = json.loads(Path(path).read_text())
        if (state.get('schema') != SCHEMA or state.get('channels') != CHANNELS
                or state.get('preprocessing') != PREPROCESSING
                or type(state.get('training_samples')) is not int
                or state['training_samples'] < 5):
            raise ValueError('Invalid group point-cloud checkpoint')
        self.weights = []
        for index, (inputs, outputs) in enumerate(LAYERS, 1):
            weight = np.asarray(state.get(f'w{index}'), dtype=np.float32)
            bias = np.asarray(state.get(f'b{index}'), dtype=np.float32)
            if (weight.shape != (inputs, outputs) or bias.shape != (outputs,)
                    or not np.isfinite(weight).all() or not np.isfinite(bias).all()
                    or np.max(np.abs(weight)) > 10 or np.max(np.abs(bias)) > 10):
                raise ValueError('Invalid group point-cloud weights')
            self.weights.append((weight, bias))
        self.refinement = None
        if 'scene_refinement' in state:
            from .scene_refinement import SceneRefinement
            self.refinement = SceneRefinement(state['scene_refinement'], group=True)

    def predict(self, features, anchor):
        points = np.asarray(features, dtype=np.float32)
        anchor = np.asarray(anchor, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != CHANNELS
                or not 24 <= len(points) <= MAX_POINTS or not np.isfinite(points).all()
                or np.max(np.abs(points)) > 2.001 or anchor.shape != (3,)
                or not np.isfinite(anchor).all() or not .05 <= anchor[2] <= 1.5):
            raise ValueError('Invalid group point-cloud input')
        hidden = points
        for weight, bias in self.weights[:2]:
            hidden = np.maximum(hidden @ weight + bias, 0)
        pooled = np.concatenate((hidden.mean(axis=0), hidden.max(axis=0)))
        weight, bias = self.weights[2]
        hidden = np.maximum(pooled @ weight + bias, 0)
        weight, bias = self.weights[3]
        delta = np.tanh(hidden @ weight + bias)
        point = anchor + NORMAL_SCALE_M * delta
        if self.refinement is not None:
            point += self.refinement.correction(points, delta)
        if not np.isfinite(point).all() or not .05 <= point[2] <= 1.5:
            return None
        return dict(point_camera_m=point.tolist(), reference_camera_m=anchor.tolist(),
                    input_mode='group_rgbd', point_count=len(points), calibrated=False,
                    authorized_for_motion=False)
