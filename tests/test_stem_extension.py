"""Evidence boundaries for independently extrapolating a camera-space axis."""
import numpy as np
import pytest

from fast_arm_stem_learning.stem_extension import extend_stem, fuse_extension, fuse_extension_batch


def frame():
    sample = dict(camera_k=[390., 0., 320., 0., 390., 240., 0., 0., 1.], camera_d=[])
    rgb = np.full((120, 100, 3), 190, np.uint8)
    depth = np.full((120, 100), 140, np.uint16)
    labels = np.zeros((3, 120, 100), np.uint16)
    labels[0, 70:115, 10:90] = 8
    labels[1, 10:115, 10:90] = 6
    labels[2, 10:30, 46:54] = 3
    return sample, (rgb, depth, labels, 8, 6, .001, [270, 180, 370, 300])


def test_extension_uses_no_fit_or_model_to_select_the_stem():
    sample, inputs = frame()
    short = extend_stem(sample, inputs)
    assert short['reason'] == 'extended' and 0 < short['extrapolation_m'] < .008
    sample.update(candidate={'point_m': [.04, .02, .19]}, stem_component=77)
    shifted = np.array(short['point_camera_m']) + [.004, -.003, 0.]
    crossed = extend_stem(sample, inputs, shifted)
    assert crossed['point_camera_m'] == short['point_camera_m']
    assert crossed['model_axis_distance_m'] == pytest.approx(.004)
    assert crossed['agreement_m'] == pytest.approx(.005)
    assert not crossed['authorized_for_motion']
    inputs[2][2, 30:62, 46:54] = 3
    full = extend_stem(sample, inputs)
    assert full['reason'] == 'visible'
    np.testing.assert_allclose(short['point_camera_m'], full['point_camera_m'], atol=.001)


@pytest.mark.parametrize('fault', ['crossing', 'overlap', 'neighbor', 'width', 'missing_depth',
                                   'depth_step', 'disconnected', 'distant', 'no_fruit'])
def test_ambiguous_or_insufficient_evidence_does_not_propose_a_point(fault):
    sample, inputs = frame()
    _, depth, labels, *_ = inputs
    if fault == 'crossing':
        labels[2, 19:23, 30:70] = 7
    elif fault == 'overlap':
        labels[2, 20, 50] = 65535
    elif fault == 'neighbor':
        labels[0, 70:80, 48:55] = 9
    elif fault == 'width':
        labels[2, 19:23, 30:70] = 3
    elif fault == 'missing_depth':
        depth[15:25] = 0
    elif fault == 'depth_step':
        depth[20:30] += 40
    elif fault == 'disconnected':
        labels[2, 40:45, 46:54] = 3
    elif fault == 'distant':
        labels[0, 70:108] = 0
    else:
        labels[0] = 0
    proposal = extend_stem(sample, inputs, [0., 0., .14])
    assert proposal['point_camera_m'] is None and proposal['status'] == 'rejected'


def test_frozen_fusion_moves_halfway_across_and_a_quarter_along_the_stem():
    p = np.array([.004, -.008, .14])
    candidate = dict(status='candidate', axis_camera=[0., -1., 0.],
                     point_camera_m=[0., 0., .14], extrapolation_m=.008)
    np.testing.assert_allclose(fuse_extension(p, candidate), [.002, -.006, .14])
    np.testing.assert_array_equal(p, [.004, -.008, .14])
    # Inclusive 12 mm agreement is recomputed from the actual model point.
    np.testing.assert_allclose(fuse_extension([.012, 0., .14], candidate), [.006, 0., .14])
    p = np.array([.01201, 0., .14])
    candidate['agreement_m'] = .001
    np.testing.assert_array_equal(fuse_extension(p, candidate), p)


@pytest.mark.parametrize('change', [dict(status='rejected'), dict(extrapolation_m=0.),
    dict(extrapolation_m=.00801), dict(extrapolation_m=float('nan')), dict(axis_camera=[0., 0., 0.]),
    dict(axis_camera=[1., 1., 0.]), dict(point_camera_m=[0., float('nan'), .14])])
def test_invalid_or_visible_evidence_keeps_the_original_prediction(change):
    proposal = dict(status='candidate', axis_camera=[0., -1., 0.],
                    point_camera_m=[0., 0., .14], extrapolation_m=.005)
    proposal.update(change)
    prediction = np.array([.004, -.008, .14])
    np.testing.assert_array_equal(fuse_extension(prediction, proposal), prediction)


def test_offline_and_single_sample_runtime_agree_for_a_real_fit_and_visible_segment():
    sample, view = frame()
    p = np.array([.005, -.009, .14])
    short = extend_stem(sample, view, p)
    view[2][2, 30:62, 46:54] = 3
    full = extend_stem(sample, view, p)
    proposals = [short, full]
    batch, used = fuse_extension_batch([p, p], [x['point_camera_m'] for x in proposals],
        [x['axis_camera'] for x in proposals], [x['extrapolation_m'] for x in proposals], [True]*2)
    assert used.tolist() == [True, False]
    np.testing.assert_allclose(batch, [fuse_extension(p, x) for x in proposals])
