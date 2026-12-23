"""Boundary tests for the shared camera model and its independent ownership checks."""
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic
from fast_arm_stem_learning.group_point3d import GroupPointCloudRegressor
from fast_arm_stem_learning.point3d import PointCloudRegressor
from fast_arm_stem_learning.scene_refinement import scene_rejection, SceneRefinement
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.training_dataset import append_simulation
from test_sample_store import sample

MODELS = Path(__file__).resolve().parents[1] / 'models'


def peripheral_example(monkeypatch):
    """An identified berry and a small part of its neighbour at the far edge."""
    record = sample()
    record.update(reason='no_valid_cut_candidate', depth_stamp_ns=123, candidate=None,
                  stem_component=None, stem_association_verified=False,
                  camera_k=[300., 0., 50., 0., 300., 58., 0., 0., 1.])
    labels = np.zeros((3, 100, 100), dtype=np.uint16)
    labels[1, 5:95, 5:95] = 3
    labels[0, 31:91, 20:80] = 7
    labels[0, 85:90, 80:85] = 8
    depth = np.full((100, 100), 300, dtype=np.uint16)
    inputs = (np.zeros((100, 100, 3), np.uint8), depth, labels, 7, 3, .001, [0, 0, 100, 100])
    monkeypatch.setattr('fast_arm_stem_learning.fallback_diagnostic.unpack_spatial', lambda _: inputs)
    model = FallbackDiagnostic(MODELS/'stem_shared_candidate_20261117.json')
    point = [0., -.035, .3]
    peer = [.001, -.035, .3]
    model.model = SimpleNamespace(refinement=True, predict=lambda *_: dict(
        fruit_camera_m=[0., 0., .3], point_camera_m=point))
    model.group_model = SimpleNamespace(predict=lambda *_: dict(point_camera_m=peer))
    return record, inputs, model, peer


def test_near_overlap_requires_both_models_and_preserves_verified_point(monkeypatch):
    record, inputs, model, _ = peripheral_example(monkeypatch)
    audit = {}
    point = model.estimate(1, record, diagnostics=audit)
    assert audit['peripheral_overlap']['initial_reason'] == 'multiple_fruits'
    assert point['point_camera_m'] == [0., -.035, .3]
    assert point['projection_in_group'] and not point['projection_ambiguous']
    assert not point['authorized_for_motion']
    # Both models saw the full frame. No target/neighbor labels were rewritten.
    assert np.count_nonzero(inputs[2][0] == 8) == 25
    model.group_model = None
    assert model.estimate(1, record) is None


@pytest.mark.parametrize('problem', ['wrong_time', 'wrong_stage', 'wrong_reason', 'no_match',
                                     'large_overlap', 'nearby_overlap', 'second_surface',
                                     'foreground', 'depth_hole', 'second_stem', 'outside_group'])
def test_overlap_recheck_does_not_bypass_occlusion_or_identity(monkeypatch, problem):
    record, inputs, model, peer = peripheral_example(monkeypatch)
    depth, labels = inputs[1:3]
    if problem == 'wrong_time':
        record['depth_stamp_ns'] += 1
    elif problem == 'wrong_stage':
        record['stage'] = 'group'
    elif problem == 'wrong_reason':
        record['reason'] = 'reserved_fruit_group_ambiguous'
    elif problem == 'no_match':
        peer[0] = .005
    elif problem == 'large_overlap':
        labels[0, 80:90, 80:90] = 8
    elif problem == 'nearby_overlap':
        labels[0, 24, 53] = 8
    elif problem == 'second_surface':
        depth[:, :44] = 280
    elif problem == 'foreground':
        depth[20, 51] = 280
    elif problem == 'depth_hole':
        depth[22:25, 48:52] = 0
    elif problem == 'second_stem':
        labels[2, 12:22, 48] = 2
        labels[2, 12:22, 55] = 4
    elif problem == 'outside_group':
        labels[1, 23, 51] = 0
    assert model.estimate(1, record) is None


def test_guard_distinguishes_sensor_outlier_from_touching_surfaces():
    inputs = unpack_spatial(sample())
    pred = dict(fruit_camera_m=[0., 0., .3])
    inputs[1][13, 13] = 250
    assert scene_rejection(inputs, pred, group=False) is None
    inputs[1][:, :15] = 280
    assert scene_rejection(inputs, pred, group=False) == 'depth_discontinuity'


def test_unlabelled_foreground_even_when_red_pixels_have_no_depth_step():
    inputs = list(unpack_spatial(sample()))
    inputs[3] = 0
    inputs[2][[0, 2]] = 0
    inputs[0][:, 15:] = [174, 21, 28]
    inputs[0][:, :15] = [67, 129, 65]
    assert scene_rejection(inputs, dict(point_count=63), group=True) == 'insufficient_group_support'
    assert scene_rejection(inputs, dict(point_count=64), group=True) is None
    inputs[1][:, :15] = 270
    assert scene_rejection(inputs, dict(point_count=64), group=True) == 'multiple_group_surfaces'


@pytest.mark.parametrize('plane,reason', [(0, 'multiple_fruits'), (2, 'multiple_stems')])
def test_ownership_veto_before_estimate(monkeypatch, plane, reason):
    item = sample()
    item.update(candidate=None, stem_component=None, stem_association_verified=False)
    inputs = unpack_spatial(item)
    inputs[2][plane, 3:8, 4:9] = 8
    monkeypatch.setattr('fast_arm_stem_learning.fallback_diagnostic.unpack_spatial', lambda _: inputs)
    predictor = FallbackDiagnostic(MODELS/'stem_shared_candidate_20261117.json')
    audit = {}
    assert predictor.estimate(1, item, diagnostics=audit) is None
    assert audit == {'scene_rejection': reason}


def test_refinement_checkpoint_is_validated_and_shared(tmp_path):
    fruit = MODELS/'stem_shared_candidate_20261117.json'
    group = MODELS/'group_point3d.json'
    model = PointCloudRegressor(fruit)
    pts = np.zeros((64, 14), np.float32)
    assert model.predict(1, pts, [0, 0, .3]) == model.predict(2, pts, [0, 0, .3])
    for state in [None, [], {}, model.state['scene_refinement']]:
        with pytest.raises(ValueError):
            SceneRefinement(state, group=True)
    for file, cls in [(fruit, PointCloudRegressor), (group, GroupPointCloudRegressor)]:
        state = json.loads(file.read_text())
        del state['scene_refinement']['w1']
        path = tmp_path / 'malformed.json'
        path.write_text(json.dumps(state))
        with pytest.raises(ValueError):
            cls(path)


def test_simulation_import_deduplicates_and_rejects_split_leakage(tmp_path):
    dataset = tmp_path / 'curated.sqlite3'
    dataset.touch()
    archive = tmp_path / 'sim.sqlite3'
    with sqlite3.connect(archive) as db:
        db.execute('CREATE TABLE samples(id,arm,split,seed,metadata,arrays)')
        db.execute("INSERT INTO samples VALUES ('v1', 1, 'train', 55, '{}', x'01')")
    assert append_simulation(dataset, archive)['added'] == 1
    assert append_simulation(dataset, archive)['added'] == 0
    with sqlite3.connect(archive) as db:
        db.execute("INSERT INTO samples VALUES ('v2', 2, 'test', 55, '{}', x'01')")
    with pytest.raises(ValueError, match='crosses splits'):
        append_simulation(dataset, archive)
    with sqlite3.connect(dataset) as db:
        assert db.execute('SELECT count(*) FROM simulated_stems').fetchone() == (1,)
