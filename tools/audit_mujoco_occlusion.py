#!/usr/bin/env python3
"""Paired, static stress tests on held-out MuJoCo wrist crops. No motion or fitting."""
from argparse import ArgumentParser
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import cv2
import numpy as np

from audit_scene import PACKAGE, ROOT, curve_error, iter_rows, metrics, model_pair
from audit_neighbour import donor_cloud, render
from evaluate_stem_extension import hide_base
from fast_arm_stem_learning.scene_occlusion import augment_scene

from fast_arm_fruit_perception.group_association import select_group, owned_stem_id
from fast_arm_fruit_perception.instance_masks import FrameMasks
from fast_arm_fruit_perception.target_stages import process_target_stage, group_prediction_inputs
from fast_arm_picking.stem_identity import _qualified_model_stem, verify_stem_identity, StemIdentityError

SALT = 'heldout/mujoco/occlusion/20261220/'
KINDS = ('original', 'leaf', 'stem', 'fruit', 'mixed', 'hidden60', 'separated', 'merged')


def texture(row):
    _, depth, masks, fid, gid, scale, _ = row['inputs']
    z = depth.astype(np.float32)*scale
    y, x = np.nonzero((masks[0] == fid) & (z >= .05) & (z <= .5))
    ids = np.unique(masks[2][(masks[1] == gid) & (masks[2] > 0) & (masks[2] < 65535)])
    result = dict(row, sample=dict(row['sample'], stem_component=int(ids[0]) if len(ids) == 1 else None),
                  depth=np.median(z[y, x]), xy=np.array([np.median(x), np.median(y)]), z=z,
                  span=np.maximum(1., np.ptp(np.array([x, y]), axis=1)))
    result['cloud'] = donor_cloud(result)
    return result


def variants(row, donors):
    sample, inputs = row['sample'], row['inputs']
    def rng(key):
        digest = hashlib.sha256((SALT+key+'/'+row['id']).encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    yield 'original', inputs, {'covered': 0.}, None
    for kind in ('leaf', 'stem', 'fruit', 'mixed'):
        diagnostic = {}
        view, fraction = augment_scene(sample, inputs, rng(kind), kind, diagnostics=diagnostic)
        yield kind, view, dict(covered=fraction, keep_group=diagnostic.get('keep_group')), None
    hidden = hide_base(inputs, .60)
    yield 'hidden60', hidden if hidden is not None else inputs, dict(no_visible_stem=hidden is None), None
    gen = rng('overlap')
    choices = [d for d in donors if d['seed'] != row['seed'] and .75 <= d['depth']/row['depth'] <= 1.25]
    for j in gen.permutation(len(choices))[:20]:
        other = choices[j]
        pair = render(row, other, gen)
        if pair is None:
            continue
        scenes, other_point, _, ratio = pair
        curve = other['curve'] + (other_point - other['target'])
        for name in ('separated', 'merged'):
            view = scenes[name]
            labels = view[2]
            # Keep independent synthetic IDs within the detector's bounded range.
            ident = int(labels[labels < 65534].max()) + 1
            if ident > 300:
                raise ValueError('Out of detector IDs')
            labels[labels == 65534] = ident
            yield name, view, dict(donor=other['id'], covered=ratio), curve
        return
    for name in ('separated', 'merged'):
        yield name, None, dict(no_donor=True), None


def associate(s, view, stamp):
    _, depth, labels, _, _, scale, roi = view
    cam = np.asarray(s['camera_k']).reshape(3, 3).copy()
    cam[:2, 2] -= roi[:2]
    info = NS(k=cam.ravel().tolist(), d=s['camera_d'], distortion_model=s['distortion_model'])
    image = NS(header=NS(frame_id=s['camera_frame'], stamp=NS(sec=0, nanosec=stamp)))
    masks = FrameMasks(tuple(p != 0 for p in labels), tuple(labels))
    target = dict(point_m=s['fruit_point_camera_m'], radius_m=.05)
    process_target_stage('group', masks, depth, scale, info, image, stamp,
                         NS(now=lambda: NS(nanoseconds=stamp)), 1., .05, .50)
    records = getattr(masks, 'group_records', {})
    rec, why = select_group(records, target, info, masks, .025, depth=depth, depth_scale=scale)
    conflicts = []
    groups = group_prediction_inputs(masks, depth, scale, info, image, .05, .50,
                                     target, .025, conflicts=conflicts)
    if rec is not None:
        _, why = owned_stem_id(masks, rec, reject_crossings=True)
        if why == 'selected_group_stem_ambiguous':
            rec = None
    # A reported identity conflict must inhibit both prediction paths.
    if conflicts:
        return None, conflicts[0], None, conflicts
    return rec, why, groups[0] if len(groups) == 1 else None, conflicts


def replay(row, view, model, stamp, other):
    s = dict(row['sample'])
    s.pop('stem_component', None)
    rec, why, group, conflicts = associate(s, view, stamp)
    rgb, depth, masks = view[:3]
    buffer = io.BytesIO()
    np.savez(buffer, rgb=rgb, depth=depth, labels=masks)
    # This simulated RGB and its registered depth come from a single render.
    s.update(schema_version=1, stage='stem', capture_stamp_ns=stamp, depth_stamp_ns=stamp, request_id=stamp,
             payload_format='npz-base64-v1', payload=base64.b64encode(buffer.getvalue()).decode(),
             reason='no_valid_cut_candidate', association_verified=True, stem_association_verified=False,
             candidate=None)
    anchor = s['fruit_point_camera_m']
    result = {}
    for branch, record in (('fruit', rec), ('group', group)):
        if record is None:
            result[branch] = dict(reason=(why or 'no_association') if branch == 'fruit'
                                  else (conflicts or ['no_group_match'])[0])
            continue
        diagnostic = dict(rejected=['stem_1:visible_segment_too_short'])
        if branch == 'fruit':
            sample = dict(s, fruit_point_camera_m=rec['fruit']['point_m'],
                          group_component=rec['group_id'], fruit_component=rec['fruit_id'])
            diagnostic['stem_association'] = dict(group=rec['group_id'], fruit=rec['fruit_id'])
        else:
            sample = dict(s, input_mode='group_rgbd', fruit_component=0,
                          group_component=group['group_component'],
                          group_reference_camera_m=group['reference_point_m'])
            diagnostic['model_association'] = group
        diag = {}
        prediction = model.estimate(row['arm'], sample, diagnostics=diag)
        entry = result[branch] = dict(reason='projection_or_missing_input',
                                      matched_group=sample['group_component'])
        if 'stem_extension' in diag:
            entry['extension_applied_before_projection'] = diag['stem_extension']['applied']
        if 'scene_rejection' in diag:
            entry['reason'] = diag['scene_rejection']
        if prediction is None:
            continue
        data = dict(valid=False, outcome='quality_rejected', reason=s['reason'], frame_diagnostics=[diagnostic],
                    request_id=stamp, central_region_xyxy=[0, 0, s['image_width']-1, s['image_height']-1],
                    processed_rgb_depth_stamps_ns=[[stamp, stamp]])
        stem = _qualified_model_stem(prediction, data, arm=row['arm'], frame=s['camera_frame'],
                                     anchor=anchor, offset=np.zeros(3), matrix=np.eye(3),
                                     association_radius=.025, max_cut_distance=.08)
        if stem is None:
            entry['reason'] = 'qualification'
            continue
        try:
            verify_stem_identity(dict(point=anchor), stem)
        except StemIdentityError as exc:
            entry['reason'] = str(exc)
            continue
        p = np.asarray(prediction['point_camera_m'])
        np.testing.assert_allclose(stem['point'], p, atol=1e-12)
        d = curve_error(p, row['curve'])
        near = row['neighbour_curves']
        if other is not None:
            near = np.concatenate([near, other[None]])
        proposal = diag.get('stem_extension', {})
        raw = np.asarray(proposal.get('network_point_camera_m', p))
        entry.update(reason='pass', point_camera_m=p.tolist(), error_mm=float(np.linalg.norm(p-row['target'])*1000),
                     network_mm=float(np.linalg.norm(raw-row['target'])*1000), extended=proposal.get('applied', False),
                     curve_mm=d, neighbour_mm=curve_error(p, near) if len(near) else None,
                     wrong_group=sample['group_component'] != s['group_component'],
                     closer_to_added=bool(other is not None and curve_error(p, other) < d))
    return result


def summarize(rows):
    scores = {}
    for name in ('first', 'fruit', 'group'):
        all_points = [r[name] for r in rows]
        passed = [p for p in all_points if p['reason'] == 'pass']
        ext = [p for p in passed if p['extended']]
        stats = metrics([p['error_mm'] for p in passed])
        stats.update(total=len(rows), rejected=Counter(p['reason'] for p in all_points if p['reason'] != 'pass'),
                     passed_rate=len(passed)/len(rows), curve=metrics([p['curve_mm'] for p in passed]),
                     within5=sum(p['error_mm'] <= 5 for p in passed), wrong_group=sum(p['wrong_group'] for p in passed),
                     with_neighbour=sum(p['neighbour_mm'] is not None for p in passed),
                     closer_to_neighbour=sum(p['neighbour_mm'] is not None and p['neighbour_mm'] < p['curve_mm'] for p in passed),
                     closer_to_added=sum(p['closer_to_added'] for p in passed),
                     extension=dict(applied_before_projection=sum(
                         p.get('extension_applied_before_projection', False) for p in all_points),
                                    before=metrics([p['network_mm'] for p in ext]),
                                    after=metrics([p['error_mm'] for p in ext]),
                                    improved=sum(p['network_mm'] > p['error_mm'] for p in ext),
                                    worsened=sum(p['network_mm'] < p['error_mm'] for p in ext)))
        scores[name] = stats
    coverage = [r['covered'] for r in rows if 'covered' in r]
    return dict(generated=sum(r['generated'] for r in rows),
                no_visible_stem=sum(r.get('no_visible_stem', False) for r in rows),
                mean_group_covered=float(np.mean(coverage)) if coverage else None, **scores)


def paired_summary(rows):
    """Evaluate all variants against the same capture, retaining both kinds of dropout."""
    base = {r['id']: r for r in rows if r['kind'] == 'original'}
    report = {}
    for kind in KINDS[1:]:
        subset = [r for r in rows if r['kind'] == kind]
        if len(subset) != len(base) or {r['id'] for r in subset} != base.keys():
            raise ValueError('Missing or duplicated held-out capture in ' + kind)
        valid = [r for r in subset if r['generated']]
        pairs = [(base[r['id']], r) for r in valid]
        common = [(a[a['selected']], b[b['selected']]) for a, b in pairs
                  if a['selected'] and b['selected']]
        transitions = Counter(('pass' if a['selected'] else 'reject') + '_to_'
                              + ('pass' if b['selected'] else 'reject') for a, b in pairs)
        stats = report[kind] = dict(
            total=len(subset), generated=len(valid), no_variant=len(subset)-len(valid),
            transitions=transitions, original_on_common_mm=metrics([a['error_mm'] for a, _ in common]),
            modified_on_common_mm=metrics([b['error_mm'] for _, b in common]),
            original_curve_on_common_mm=metrics([a['curve_mm'] for a, _ in common]),
            modified_curve_on_common_mm=metrics([b['curve_mm'] for _, b in common]),
            admitted_over_10mm=[r['id'] for r in valid
                                if r['selected'] and r[r['selected']]['error_mm'] > 10.],
        )
        for name, lo, hi in (('under_30pct', 0., .3), ('30_to_60pct', .3, .6),
                             ('at_least_60pct', .6, 1.01)):
            bucket = [r for r in valid if 'covered' in r and lo <= r['covered'] < hi]
            if bucket:
                points = [r[r['selected']] for r in bucket if r['selected']]
                stats[name] = dict(total=len(bucket), admitted=metrics([p['error_mm'] for p in points]),
                                   within5=sum(p['error_mm'] <= 5. for p in points))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/stem_learning/training.sqlite3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path, default=PACKAGE/'models')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    model = model_pair(args.models)
    data = [texture(row) for row in iter_rows(args.dataset, 'test')]
    donors = [d for d in data if d['cloud'] is not None]
    rows = []
    with (args.output/'replay.jsonl').open('w') as f:
        for i, row in enumerate(data):
            for kind, view, extra, other in variants(row, donors):
                entry = dict(id=row['id'], arm=row['arm'], seed=row['seed'], kind=kind,
                           generated=view is not None, **extra)
                if view is None:
                    entry.update(fruit=dict(reason='no_variant'), group=dict(reason='no_variant'))
                else:
                    entry.update(replay(row, view, model, len(rows)+1, other))
                entry['original_group'] = row['sample']['group_component']
                entry['selected'] = next((key for key in ('fruit', 'group')
                                          if entry[key]['reason'] == 'pass'), None)
                f.write(json.dumps(entry, allow_nan=False)+'\n')
                entry['first'] = entry[entry['selected'] or 'group']
                rows.append(entry)
            if i%25 == 0:
                f.flush()
                print(i+1, len(data), flush=True)
    report = dict(dataset=str(args.dataset), salt=SALT, fruit_sha256=model.checkpoint_sha256,
                group_sha256=model.group_sha256, frames=len(data), seeds=len({r['seed'] for r in data}),
                arms=Counter(r['arm'] for r in data), protocol=[
                    'Held-out, previously associated wrist crops. A seed may have two frames.',
                    'The archived measured fruit surface is the reserved anchor. Recompute visible surface, group association and group medoid per variant.',
                    'Synthetic short-segment failure. FallbackDiagnostic, _qualified_model_stem and verify_stem_identity with synthetic timestamps, identity transform and no external targets. Camera optical frame in metres.',
                    'These are static stress tests. No new YOLO inference, outside-crop competitors, temporal confirmation, motion planning or execution.',
                    'Use the 50-500 mm depth range, 25 mm match and 80 mm cut distance. Test-only anchor fixed to the unmodified measured surface.',
                    'first selects admitted fruit, otherwise admitted group. No-variant trials count as failures. Rejection reason for first is the final branch reason.',
                    'wrong_group marks a changed same-frame group ID. The matcher sees the instance masks and measured surface anchor, but no expected group ID or ground-truth point.',
                    'Leaf, stem, fruit and mixed use camera-space z-buffer overlays on the measured group. Keep or erase underlying group labels at random. No added stem reference for these overlays.',
                    'hidden60 removes the 60% of grouped stem pixels closest to the fruit outline. Frames with no such stem are retained unchanged.',
                    'Separated/merged use paired overlays of an observed fruit and stem from another test seed. Closer-to-neighbour compares shortest distance to 3-D distal curves including this added stem when present, not physical miscuts.',
                    'Error is Euclidean distance to the proxy 12 mm along the distal curve from the calyx, clipped to 75% of curve length. Extension comparisons use the same accepted subset.'],
                summary={})
    for kind in KINDS:
        subset = [r for r in rows if r['kind'] == kind]
        assert len(subset) == len(data)
        score = report['summary'][kind] = summarize(subset)
        score['by_arm'] = {arm:summarize([r for r in subset if r['arm'] == arm])['first'] for arm in (1, 2)}
        first = score['first']
        print(kind, first['count'], first.get('mean_mm'), first.get('p90_mm'),
              first.get('over10'), first['wrong_group'], first['closer_to_neighbour'])
    paired = paired_summary(rows)
    (args.output/'paired.json').write_text(json.dumps(paired, indent=2, allow_nan=False) + '\n')
    (args.output/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
