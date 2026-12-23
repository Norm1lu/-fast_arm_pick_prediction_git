#!/usr/bin/env python3
"""Offline replay of fruit-branch fallback after removing the proximal 60% of a stem."""
import argparse
import base64
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

from evaluate_stem_extension import hide_base, summary
from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic
from fast_arm_stem_learning.point3d import fitted_xyz, transform_to_chassis
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.stem_extension import fuse_extension

from fast_arm_picking.stem_identity import _qualified_model_stem, verify_stem_identity, StemIdentityError


def failure_request(sample, view):
    """Keep exposure, association and camera parameters, remove every cut annotation."""
    rgb, depth, labels, _, _, _, roi = view
    buffer = io.BytesIO()
    np.savez_compressed(buffer, rgb=rgb, depth=depth, labels=labels)
    failed = dict(sample, stage='stem', reason='no_valid_cut_candidate', candidate=None,
                  stem_component=None, stem_association_verified=False, roi_xyxy=roi,
                  payload=base64.b64encode(buffer.getvalue()).decode('ascii'))
    failed.pop('fitted_stem', None)
    return failed


def admitted(prediction, arm, frame):
    if prediction is None:
        return False
    anchor = transform_to_chassis(frame, frame['fruit_point_camera_m'])
    if anchor is None:
        return False
    tf = frame['camera_to_chassis']
    row = dict(stem_association=dict(group=frame['group_component'], fruit=frame['fruit_component']),
               rejected=['stem_1:visible_segment_too_short'])
    data = dict(valid=False, outcome='quality_rejected', reason=frame['reason'],
                frame_diagnostics=[row], request_id=frame['request_id'],
                central_region_xyxy=[0, 0, frame['image_width']-1, frame['image_height']-1],
                processed_rgb_depth_stamps_ns=[[frame['capture_stamp_ns'], frame['depth_stamp_ns']]])
    stem = _qualified_model_stem(prediction, data, arm=arm, frame=frame['camera_frame'],
                                 anchor=anchor, offset=tf['translation_m'], matrix=tf['rotation'],
                                 association_radius=.05, max_cut_distance=.08)
    if stem is None:
        return False
    try:
        verify_stem_identity(dict(point=anchor), stem)
    except StemIdentityError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'fruit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    model = FallbackDiagnostic(args.fruit)
    if model.model.refinement is None:
        raise ValueError('Expected a scene-refined fruit model')
    counts, sources, reasons, paired = Counter(), Counter(), Counter(), defaultdict(list)
    frames = defaultdict(list)
    with sqlite3.connect(args.dataset.resolve().as_uri()+'?mode=ro', uri=True) as db:
        for arm, stamp, raw in db.execute("SELECT arm,stamp,payload FROM samples WHERE split='test'"):
            sample = json.loads(raw)
            if (stamp != sample['capture_stamp_ns'] or sample['association_verified'] is not True
                    or sample['camera_frame'] != f'rgbd405_{arm}_color_optical_frame'
                    or transform_to_chassis(sample, sample['fruit_point_camera_m']) is None):
                raise ValueError('Inconsistent original capture identity')
            counts['total'] += 1
            sources[sample['stage']] += 1
            original = unpack_spatial(sample)
            target = fitted_xyz(sample, original[-1])
            view = hide_base(original, .60)
            if view is None:
                reasons['no_stem'] += 1
                continue
            failed = failure_request(sample, view)
            diagnostics = {}
            prediction = model.estimate(arm, failed, diagnostics=diagnostics)
            if 'scene_rejection' in diagnostics:
                reasons[diagnostics['scene_rejection']] += 1
                continue
            proposal = diagnostics.get('stem_extension')
            if proposal is None:
                reasons['no_prediction'] += 1
                continue
            counts['after_scene_checks'] += 1
            applied = proposal['applied']
            counts['extended'] += int(applied)
            if prediction is not None:
                counts['projection_passed'] += 1
            passed = admitted(prediction, arm, failed)
            counts['static_passed'] += int(passed)
            counts['static_passed_extended'] += int(passed and applied)
            if not passed:
                reasons['projection' if prediction is None else 'static_identity'] += 1
            # Compare the exact same samples after all gates, including recropping.
            if applied:
                network = np.asarray(proposal['network_point_camera_m'])
                corrected = fuse_extension(network, proposal)
            elif passed:
                network = corrected = np.asarray(prediction['point_camera_m'])
            else:
                continue
            if prediction is not None:
                np.testing.assert_allclose(corrected, prediction['point_camera_m'], atol=1.e-12)
            errors = [1000*np.linalg.norm(p-target) for p in (network, corrected)]
            if applied:
                paired['extended'].append(errors)
            if passed:
                paired['static_passed'].append(errors)
                if applied:
                    paired['static_passed_extended'].append(errors)
                    frames[arm, stamp].append(errors)
    report = dict(model_sha256=model.checkpoint_sha256, dataset=str(args.dataset),
                  counts=counts, original_stages=sources, rejected=reasons,
                  protocol=('Test only. Remove the closest 60% of stem pixels by distance to the fruit '
                            'silhouette from RGB, depth and all mask planes. Keep original camera, request, '
                            'time, measured fruit anchor and TF. Replace cut supervision with an eligible '
                            'single-frame short-segment failure and run FallbackDiagnostic.estimate. '
                            'Apply _qualified_model_stem and verify_stem_identity using a full-image '
                            'region, same-frame anchor, 50 mm association and 80 mm cut distance. '
                            'No independent reservation, neighbours outside crop, live time, motion, '
                            'collision or ROS checks. Reference is the original geometric fit.'))
    for name in ('extended', 'static_passed', 'static_passed_extended'):
        errors = np.asarray(paired[name]).reshape(-1, 2)
        report[name] = dict(network=summary(errors[:, 0]), corrected=summary(errors[:, 1]))
    # A capture can have more than one weak label. Give each exposure one vote.
    report['extended_by_exposure'] = {}
    for arm in (1, 2, None):
        rows = np.asarray([np.mean(values, axis=0) for (a, _), values in frames.items()
                           if arm is None or arm == a]).reshape((-1, 2))
        gains = rows[:, 0] - rows[:, 1]
        report['extended_by_exposure'][str(arm or 'all')] = dict(
            network=summary(rows[:, 0]), corrected=summary(rows[:, 1]),
            improved=int((gains > 0).sum()), worsened=int((gains < 0).sum()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
