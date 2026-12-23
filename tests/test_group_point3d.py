import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest

from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic
from fast_arm_stem_learning.deployment import deploy_checkpoint
from fast_arm_stem_learning.group_point3d import (
    CHANNELS, LAYERS, PREPROCESSING, SCHEMA, GroupPointCloudRegressor, make_group_points)
from fast_arm_stem_learning.spatial_data import unpack_spatial
from test_sample_store import sample


def group_sample():
    item = sample()
    item.update(input_mode='group_rgbd', fruit_component=0, candidate=None,
                stem_component=None, stem_association_verified=False,
                group_reference_camera_m=[0., 0., .3], image_width=30, image_height=30)
    with np.load(io.BytesIO(base64.b64decode(item['payload']))) as data:
        arrays = {key: data[key].copy() for key in data.files}
    arrays['labels'][0] = 0
    arrays['labels'][2] = 0
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    item['payload'] = base64.b64encode(buffer.getvalue()).decode()
    return item


def constant_checkpoint(path):
    state = dict(schema=SCHEMA, preprocessing=PREPROCESSING, channels=CHANNELS, training_samples=10)
    for index, (inputs, outputs) in enumerate(LAYERS, 1):
        state[f'w{index}'] = np.zeros((inputs, outputs)).tolist()
        state[f'b{index}'] = np.zeros(outputs).tolist()
    path.write_text(json.dumps(state))
    return state


def test_group_points_ignore_fruit_and_stem_labels_and_exclude_background():
    item = sample()
    inputs = unpack_spatial(item)
    original = make_group_points(item, inputs)
    modified = list(inputs)
    modified[2] = inputs[2].copy()
    modified[2][0] = 0
    modified[2][2] = 0
    modified[3] = 0
    current = make_group_points(item, modified)
    np.testing.assert_array_equal(current[0], original[0])
    np.testing.assert_array_equal(current[1], original[1])
    assert current[0].shape[1] == 11
    modified[1] = np.zeros_like(inputs[1])
    modified[1][inputs[2][1] == 0] = 300
    assert make_group_points(item, modified) is None


def test_group_only_sample_and_prediction_work_for_both_cameras(tmp_path):
    path = tmp_path / 'group.json'
    constant_checkpoint(path)
    primary = Path(__file__).resolve().parents[1] / 'models/stem_shared_candidate_20261117.json'
    predictor = FallbackDiagnostic(primary, path)
    item = group_sample()
    inputs = unpack_spatial(item)
    assert inputs is not None
    for arm in (1, 2):
        for stage in ('group', 'stem'):
            item['stage'] = stage
            prediction = predictor.estimate(arm, item)
            assert prediction is not None
            assert prediction['input_mode'] == 'group_rgbd'
            assert prediction['fruit_component'] == 0
            assert prediction['projection_in_image']
            assert prediction['point_count'] >= 24
            assert prediction['authorized_for_motion'] is False
    item['association_verified'] = False
    assert unpack_spatial(item) is None


def test_group_model_can_predict_hidden_point_outside_visible_mask(tmp_path):
    path = tmp_path / 'group.json'
    state = constant_checkpoint(path)
    state['b4'][0] = float(np.arctanh(.34))
    path.write_text(json.dumps(state))
    primary = Path(__file__).resolve().parents[1] / 'models/stem_shared_candidate_20261117.json'
    prediction = FallbackDiagnostic(primary, path).estimate(1, group_sample())
    assert prediction is not None
    assert prediction['projection_in_group'] is False
    assert prediction['projection_in_image'] is True


def test_overlapping_stems_are_flagged_at_the_exact_predicted_pixel(tmp_path):
    path = tmp_path / 'group.json'
    constant_checkpoint(path)
    primary = Path(__file__).resolve().parents[1] / 'models/stem_shared_candidate_20261117.json'
    model = FallbackDiagnostic(primary, path)
    item = group_sample()
    predicted = model.estimate(1, item)
    assert predicted['projection_ambiguous'] is False
    with np.load(io.BytesIO(base64.b64decode(item['payload']))) as data:
        arrays = {key: data[key].copy() for key in data.files}
    x0, y0, _, _ = item['roi_xyxy']
    u, v = np.rint(predicted['projection_pixel']).astype(int)
    arrays['labels'][2, v-y0, u-x0] = 65535
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    item['payload'] = base64.b64encode(buffer.getvalue()).decode()
    assert model.estimate(1, item)['projection_ambiguous'] is True


def test_hidden_prediction_cannot_land_on_another_detected_group(tmp_path, monkeypatch):
    path = tmp_path / 'group.json'
    state = constant_checkpoint(path)
    state['b4'][0] = float(np.arctanh(.34))
    path.write_text(json.dumps(state))
    primary = Path(__file__).resolve().parents[1] / 'models/stem_shared_candidate_20261117.json'
    model = FallbackDiagnostic(primary, path)
    item = group_sample()
    predicted = model.estimate(1, item)
    assert predicted is not None
    monkeypatch.setattr(model.group_model, 'predict', lambda *args: predicted)
    with np.load(io.BytesIO(base64.b64decode(item['payload']))) as data:
        arrays = {key: data[key].copy() for key in data.files}
    x0, y0, _, _ = item['roi_xyxy']
    u, v = np.rint(predicted['projection_pixel']).astype(int)
    arrays['labels'][1, v-y0, u-x0] = item['group_component'] + 1
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    item['payload'] = base64.b64encode(buffer.getvalue()).decode()
    assert model.estimate(1, item) is None


def test_bad_checkpoints_and_inputs_fail_explicitly(tmp_path):
    path = tmp_path / 'group.json'
    state = constant_checkpoint(path)
    model = GroupPointCloudRegressor(path)
    with pytest.raises(ValueError):
        model.predict(np.zeros((23, 11)), [0, 0, .3])
    state['w1'][0][0] = float('nan')
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError):
        GroupPointCloudRegressor(path)


def test_zero_fruit_id_requires_explicit_group_input_mode():
    item = group_sample()
    item.pop('input_mode')
    assert unpack_spatial(item) is None


def test_group_checkpoint_deployment_preserves_previous_model(tmp_path):
    candidate = tmp_path / 'candidate.json'
    target = tmp_path / 'group_point3d.json'
    backup = tmp_path / 'previous.json'
    state = constant_checkpoint(candidate)
    target.write_bytes(candidate.read_bytes())
    original = target.read_bytes()
    state['b4'][0] = .1
    candidate.write_text(json.dumps(state))
    result = deploy_checkpoint(candidate, target, backup)
    assert target.read_bytes() == candidate.read_bytes()
    assert backup.read_bytes() == original
    assert result['previous_sha256'] != result['sha256']
    model = GroupPointCloudRegressor(target)
    assert model.predict(np.zeros((24, CHANNELS)), [0., 0., .3]) is not None
