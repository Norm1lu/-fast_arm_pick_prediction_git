"""Geometric occluders preserve camera calibration and target identity."""
import numpy as np
import pytest

from fast_arm_stem_learning.group_point3d import make_group_points
from fast_arm_stem_learning.point3d import make_points
from fast_arm_stem_learning.scene_occlusion import augment_scene, tilt_scene


def _frame():
    sample = dict(camera_k=[390., 0., 320., 0., 391., 240., 0., 0., 1.],
                  camera_d=[-.054, .058, .0006, -.0007, -.020],
                  image_width=640, image_height=480, distortion_model='plumb_bob',
                  fruit_point_camera_m=[0., 0., .14])
    rgb = np.full((120, 100, 3), 190, np.uint8)
    depth = np.full((120, 100), 140, np.uint16)
    labels = np.zeros((3, 120, 100), np.uint16)
    labels[0, 30:110, 10:90] = 8
    labels[1, 10:110, 10:90] = 6
    labels[2, 10:30, 44:56] = 3
    return sample, (rgb, depth, labels, 8, 6, .001, [270, 180, 370, 300])


@pytest.mark.parametrize('kind', ['fruit', 'stem', 'leaf', 'mixed'])
def test_foreground_is_depth_ordered_and_mask_variants_share_identical_geometry(kind):
    sample, inputs = _frame()
    rgb, depth, labels = inputs[:3]
    # A barrier very close to the camera must always be in front of the crop.
    depth[:, 42:48] = 50
    before = [x.copy() for x in inputs[:3]]
    log = {}
    kept, fraction = augment_scene(
        sample, inputs, np.random.default_rng(7), kind, keep_group=True, diagnostics=log)
    # Perturb all available supervision. It must not influence the rendered scene.
    sample.update(candidate={'point_m': [.01, .02, .10]},
                  fitted_stem={'point_camera_m': [.02, .03, .11]},
                  fruit_point_camera_m=[.1, .1, .19])
    removed, fraction2 = augment_scene(sample, inputs, np.random.default_rng(7), kind,
                                       keep_group=False)
    assert 0. < fraction == fraction2 < 1.
    assert kept[3:] == removed[3:] == inputs[3:]
    assert all(np.array_equal(a, b) for a, b in zip(inputs, before))
    np.testing.assert_array_equal(kept[0], removed[0])
    np.testing.assert_array_equal(kept[1], removed[1])
    changed = kept[1] != depth
    assert not changed[:, 42:48].any()
    assert np.all(kept[1][changed] < depth[changed])
    assert np.ptp(kept[1][changed]) > 0
    np.testing.assert_array_equal(kept[0][~changed], rgb[~changed])
    np.testing.assert_array_equal(kept[2][:, ~changed], labels[:, ~changed])
    np.testing.assert_array_equal(kept[2][1], labels[1])
    assert not kept[2][0, changed].any() and not kept[2][2, changed].any()
    assert not removed[2][:, changed].any()
    assert sum(log['covered_pixels'].values()) == np.count_nonzero(changed & (labels[1] == 6))
    assert fraction == sum(log['covered_pixels'].values()) / log['original_pixels']
    assert ('neighbor_center_m' in log) == (kind in ('fruit', 'mixed'))
    assert make_group_points(sample, kept) is not None
    assert make_points(sample, removed) is not None


def test_group_only_frame_needing_no_annotation_or_fruit_anchor():
    sample, inputs = _frame()
    sample.pop('fruit_point_camera_m')
    rgb, depth, labels, _, group, scale, roi = inputs
    labels[0] = labels[2] = 0
    inputs = (rgb, depth.astype(np.float32), labels, 0, group, scale, roi)
    modified, fraction = augment_scene(sample, inputs, np.random.default_rng(33), 'stem')
    assert fraction > 0 and modified[1].dtype == np.float32
    assert make_group_points(sample, modified) is not None
    inputs[1].fill(0.)
    assert augment_scene(sample, inputs, np.random.default_rng(33), 'stem') == (None, 0.)


def test_tilt_rotates_supervision_in_camera_space_without_moving_the_pivot_to_the_label():
    import cv2
    sample, inputs = _frame()
    k = np.array(sample['camera_k']).reshape(3, 3)
    d = np.array(sample['camera_d'])
    # A marker on the stem and a second one on the fruit at different pixels.
    pixels = np.array([[[320., 199.]], [[320., 250.]]])
    xy = cv2.undistortPoints(pixels, k, d).reshape(-1, 2)
    target, anchor = np.column_stack((xy, np.ones(2))) * .140
    sample['fruit_point_camera_m'] = anchor.tolist()
    inputs[0][15:24, 46:55] = [255, 0, 0]
    inputs[0][66:75, 46:55] = [0, 0, 255]
    meta, rotated, reference = tilt_scene(sample, inputs, target, np.random.default_rng(82))
    moved = np.asarray(meta['fruit_point_camera_m'])
    assert np.linalg.norm(reference - moved) == pytest.approx(np.linalg.norm(target-anchor))
    assert abs(reference[0]-moved[0]) > .005
    for p, channel, layer, instance in ((reference, 0, 2, 3), (moved, 2, 0, 8)):
        uv = cv2.projectPoints(p, np.zeros(3), np.zeros(3), k, d)[0].ravel()
        y, x = np.nonzero(rotated[0][:, :, channel] == 255)
        error = np.hypot(x + rotated[-1][0] - uv[0], y + rotated[-1][1] - uv[1])
        closest = np.argmin(error)
        assert error[closest] <= 1.
        row, col = y[closest], x[closest]
        assert rotated[2][layer, row, col] == instance
        assert abs(rotated[1][row, col]*rotated[5] - p[2]) <= .001
    sample['fruit_point_camera_m'] = [.02, .03, .13]
    _, other, _ = tilt_scene(sample, inputs, target + .01, np.random.default_rng(82))
    assert other[-1] == rotated[-1]
    for first, second in zip(rotated[:3], other[:3]):
        np.testing.assert_array_equal(first, second)


def test_tilt_resolves_projected_depth_collisions_without_mixing_rgb_and_labels():
    sample, inputs = _frame()
    sample['camera_d'] = []
    rgb, depth, labels, _, _, scale, roi = inputs
    depth[:, ::2] = 120
    rgb[:, ::2] = [11, 72, 167]
    labels[2, :, ::2] = 12
    # Observe the same rigid transform at a basis of four reference points.
    origin = np.array([0., 0., .14])
    def rotated(point):
        return tilt_scene(sample, inputs, point, np.random.default_rng(123))
    _, view, offset = rotated(origin)
    basis = np.array([rotated(origin + axis)[2]-offset for axis in np.eye(3)*.01]) / .01
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1.e-10)
    y, x = np.nonzero(labels[1] == 6)
    z = depth[y, x]*scale
    points = np.column_stack(((x+roi[0]-320.)*z/390., (y+roi[1]-240.)*z/391., z))
    transformed = (points - origin) @ basis + offset
    pixels = np.rint(transformed[:, :2] / transformed[:, 2:] * [390., 391.] + [320., 240.])
    near, far = (set(map(tuple, pixels[depth[y, x] == value])) for value in (120, 140))
    collisions = np.array(list(near & far), dtype=int)
    assert len(collisions) > 10
    cols, rows = (collisions-view[-1][:2]).T
    assert np.all(view[2][2, rows, cols] == 12)
    assert np.all(view[0][rows, cols] == [11, 72, 167])
