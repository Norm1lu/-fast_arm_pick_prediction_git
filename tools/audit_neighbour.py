#!/usr/bin/env python3
"""Held-out stress test with measured RGB-D neighbours. Never used by training."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.group_point3d import GroupPointCloudRegressor, make_group_points
from fast_arm_stem_learning.point3d import (
    PointCloudRegressor, _deproject, fitted_xyz, make_points, project_to_roi)
from fast_arm_stem_learning.scene_refinement import scene_rejection
from fast_arm_stem_learning.stem_extension import extend_stem, fuse_extension
from fast_arm_stem_learning.spatial_data import unpack_spatial

ARCHIVE = ROOT / 'results/validation/stem_prediction_20261128'
RUN = ROOT / 'results/validation/stem_scene_20261218'
FILES = {'fruit': 'stem_shared_candidate_20261117.json', 'group': 'group_point3d.json'}
SEED = 464735
GUARD_SEED = 1749321
WINDOW_NS = 600_000_000_000


def heldout(path):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as con:
        if con.execute('SELECT 1 FROM samples GROUP BY arm,stamp HAVING count(DISTINCT split)>1').fetchone():
            raise ValueError('Frame leakage')
        for ident, arm, stamp, captured, raw in con.execute(
                "SELECT sample_id,arm,stamp,captured_ns,payload FROM samples WHERE split='test' ORDER BY sample_id"):
            sample = json.loads(raw)
            inputs = unpack_spatial(sample)
            target = fitted_xyz(sample, inputs[-1])
            _, depth, labels, fruit, _, scale, _ = inputs
            z = depth.astype(np.float32) * scale
            valid = np.isfinite(z) & (z >= .05) & (z <= .5)
            ys, xs = np.nonzero(valid & (labels[0] == fruit))
            if len(xs) < 24:
                yield dict(id=ident, arm=arm, stamp=stamp, usable=False)
                continue
            # Only measured fruit surfaces set placement. No cut labels or predictions enter it.
            centre = np.median(z[ys, xs])
            yield dict(id=ident, arm=arm, stamp=stamp, window=captured // WINDOW_NS,
                       sample=sample, inputs=inputs, target=target, usable=True, z=z, depth=centre,
                       xy=np.array([np.median(xs), np.median(ys)]),
                       span=np.maximum(1., np.ptp(np.array([xs, ys]), axis=1)))


def donor_cloud(row):
    rgb, _, labels, fruit, group, _, roi = row['inputs']
    s = row['sample']
    stem = s.get('stem_component')
    if not stem:
        return None
    z = row['z']
    is_fruit = labels[0] == fruit
    is_stem = (labels[2] == stem) & (labels[1] == group)
    # Avoid importing spurious far background through the donor's weak segmentation.
    keep = np.isfinite(z) & (np.abs(z-row['depth']) < .038) & (is_fruit | is_stem)
    y, x = np.nonzero(keep)
    if is_stem[y, x].sum() < 8 or is_fruit[y, x].sum() < 24:
        return None
    xyz = _deproject(x+roi[0], y+roi[1], z[y, x], s)
    origin = np.median(xyz[is_fruit[y, x]], axis=0)
    return xyz, rgb[y, x], is_fruit[y, x], is_stem[y, x], origin


def render(target, donor, rng):
    sample = target['sample']
    rgb, depth, labels, fruit, group, scale, roi = target['inputs']
    xyz, colour, fruit_mask, stem_mask, origin = donor['cloud']
    # Put the second visible fruit surface 18–42 mm closer and partially across the first.
    uv = target['xy'] + target['span'] * [rng.choice([-1, 1])*rng.uniform(.14, .65),
                                          rng.uniform(-.42, .28)] + roi[:2]
    depth_m = max(.061, target['depth'] - rng.uniform(.018, .042))
    shift = _deproject([uv[0]], [uv[1]], np.array([depth_m]), sample)[0] - origin
    points = xyz + shift
    k = np.array(sample['camera_k'], np.float64).reshape(3, 3)
    dist = np.array(sample.get('camera_d', []), np.float64)
    if sample['distortion_model'] not in ('plumb_bob', 'rational_polynomial'):
        raise ValueError('Expected D405 calibration')
    uv = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, dist)[0].reshape(-1, 2) - roi[:2]
    # One measured point covers its source pixel footprint. Reprojection can magnify it.
    magnification = (k[0, 0] / donor['sample']['camera_k'][0]) * xyz[:, 2] / points[:, 2]
    half = .5 * np.clip(magnification, 1., 2.)
    height, width = depth.shape
    nearest = np.full(height*width, np.inf, np.float32)
    indices = np.full(height*width, -1, np.int32)
    floor = np.floor(uv).astype(np.int32)
    for dx, dy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        x, y = floor[:, 0]+dx, floor[:, 1]+dy
        valid = ((x >= 0) & (x < width) & (y >= 0) & (y < height)
                 & (np.abs(x-uv[:, 0]) <= half) & (np.abs(y-uv[:, 1]) <= half)
                 & (points[:, 2] >= .05) & (points[:, 2] <= .5))
        idx = np.flatnonzero(valid)
        pixels = y[idx]*width+x[idx]
        np.minimum.at(nearest, pixels, points[idx, 2])
        winning = points[idx, 2] == nearest[pixels]
        indices[pixels[winning]] = idx[winning]
    z = target['z']
    valid_depth = np.isfinite(z) & (z >= .05) & (z <= .5)
    front = (indices.reshape(z.shape) >= 0) & (~valid_depth | (nearest.reshape(z.shape) < z))
    chosen = indices.reshape(z.shape)[front]
    overlap = (labels[1] == group) & valid_depth
    ratio = np.count_nonzero(front & overlap) / max(1, overlap.sum())
    if not .12 <= ratio <= .80 or stem_mask[chosen].sum() < 8 or fruit_mask[chosen].sum() < 24:
        return None
    image, scene_depth = rgb.copy(), depth.astype(np.float32)
    image[front] = colour[chosen]
    scene_depth[front] = points[chosen, 2] / scale
    scenes = {}
    # Identical RGB-D, once with correct instance separation and once with a merged detection.
    for name in ('separated', 'merged'):
        masks = labels.copy()
        masks[:, front] = 0
        separate_id = 65534
        if np.any(labels == separate_id):
            raise ValueError('Synthetic instance ID collision')
        masks[1, front] = group if name == 'merged' else separate_id
        masks[0, front] = fruit_mask[chosen] * (fruit if name == 'merged' else separate_id)
        masks[2, front] = stem_mask[chosen] * separate_id
        scenes[name] = (image, scene_depth, masks, fruit, group, scale, roi)
        group_masks = masks.copy()
        group_masks[[0, 2]] = 0
        scenes[name+'_group_only'] = (image, scene_depth, group_masks, 0, group, scale, roi)
    return scenes, donor['target'] + shift, front, float(ratio)


def projection(s, scene, point, group_only, front):
    _, _, labels, fid, gid, _, roi = scene
    p = project_to_roi(s, roi, point, require_inside=not group_only)
    if p is None:
        return False, False
    x, y = np.rint((np.asarray(p)+1) * (np.array(front.shape[::-1])-1) / 2).astype(int)
    if not (0 <= y < front.shape[0] and 0 <= x < front.shape[1]):
        return False, False
    cls = labels[:, y, x]
    ok = cls[1] == gid and not np.any(cls == 65535) and (group_only or cls[0] in (0, fid))
    return bool(ok), bool(front[y, x])


def summarize(records):
    valid = [row for row in records if row is not None]
    passed = [row for row in valid if row['projection_ok']]
    guarded = [row for row in passed if row['veto'] is None]
    def metrics(rows):
        if not rows:
            return {'n': 0}
        err = np.array([row['error_mm'] for row in rows])
        wrong = sum(row['closer_to_neighbour'] for row in rows)
        front = sum(row['on_foreground'] for row in rows)
        return dict(n=len(rows), mean_mm=float(err.mean()), p90_mm=float(np.percentile(err, 90)),
                    p95_mm=float(np.percentile(err, 95)), max_mm=float(err.max()),
                    over10=int((err > 10).sum()), wrong_neighbour=wrong, wrong_rate=wrong/len(rows),
                    projected_on_foreground=front, foreground_rate=front/len(rows))
    return dict(attempts=len(records), unavailable=len(records)-len(valid), raw=metrics(valid),
                projection_pass_rate=len(passed)/len(records), projection_passed=metrics(passed),
                projection_rejected=len(valid)-len(passed),
                veto_counts=dict(Counter(r['veto'] for r in valid if r['veto'])),
                additional_veto_after_projection=dict(Counter(r['veto'] for r in passed if r['veto'])),
                guarded_rejected=len(valid)-len(guarded), guarded_passed=metrics(guarded),
                guarded_pass_rate=len(guarded)/len(records),
                guarded_wrong_neighbour=sum(r['closer_to_neighbour'] for r in guarded),
                guarded_total_over10=sum(r['error_mm'] > 10 for r in guarded),
                guarded_rejected_within5=sum(r['error_mm'] <= 5 and
                    (r['veto'] is not None or not r['projection_ok']) for r in valid))


def evaluate(rows, models, seed):
    donors = []
    counts = Counter()
    for row in rows:
        if row['usable']:
            cloud = donor_cloud(row)
            if cloud is not None:
                donors.append(dict(row, cloud=cloud))
    stats = defaultdict(list)
    pairs, overlaps = [], []
    for row in rows:
        if not row['usable']:
            counts['missing_target_depth'] += 1
            continue
        rng = np.random.default_rng(int(hashlib.sha256(f"{seed}/{row['id']}".encode()).hexdigest()[:16], 16))
        choices = [d for d in donors if d['window'] != row['window'] and d['stamp'] != row['stamp']
                   and .75 <= d['depth']/row['depth'] <= 1.25]
        for idx in rng.permutation(len(choices))[:12]:
            donor = choices[idx]
            result = render(row, donor, rng)
            if result is not None:
                break
        else:
            counts['no_eligible_overlap'] += 1
            continue
        scenes, other, front, ratio = result
        arm = row['arm']
        pairs.append((row['id'], donor['id']))
        overlaps.append(ratio)
        counts[f'arm{arm}'] += 1
        for condition, scene in scenes.items():
            for branch, builder in (('group', make_group_points), ('fruit', make_points)):
                if branch == 'fruit' and condition.endswith('_group_only'):
                    continue
                group = branch == 'group'
                inputs = (*scene[:3], 0, *scene[4:]) if group else scene
                features = builder(row['sample'], inputs)
                for name, model in models[branch].items():
                    output = None
                    if features is not None:
                        output = (model.predict(*features) if branch == 'group'
                                  else model.predict(arm, *features))
                    record = None
                    if output is not None:
                        point = np.array(output['point_camera_m'])
                        error = np.linalg.norm(point - row['target'])
                        neighbour_error = np.linalg.norm(point - other)
                        veto = scene_rejection(inputs, output, group=group)
                        if not group and not veto and model.refinement is not None:
                            point = fuse_extension(point, extend_stem(row['sample'], inputs, point))
                            error = np.linalg.norm(point - row['target'])
                            neighbour_error = np.linalg.norm(point - other)
                        ok, on_front = projection(row['sample'], inputs, point, group, front)
                        record = dict(error_mm=float(error*1000), projection_ok=ok, veto=veto,
                                      closer_to_neighbour=bool(neighbour_error < error), on_foreground=on_front)
                    for key in ('all', f'arm{arm}'):
                        stats[branch, condition, name, key].append(record)
    if not pairs:
        raise RuntimeError('No valid held-out neighbour scenes')
    metrics = {}
    for (branch, condition, name, key), records in stats.items():
        metrics.setdefault(branch, {}).setdefault(condition, {}).setdefault(name, {})[key] = summarize(records)
    return dict(heldout_samples=len(rows), heldout_frames=len({(r['arm'], r['stamp']) for r in rows}),
                scenes=len(pairs), counts=dict(counts), unique_donors=len({d for _, d in pairs}),
                mean_overlap=float(np.mean(overlaps)), pair_sha256=hashlib.sha256(json.dumps(pairs).encode()).hexdigest(),
                testing=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ARCHIVE/'prepared.sqlite3')
    parser.add_argument('--baseline', type=Path, default=PACKAGE/'models')
    parser.add_argument('--run', type=Path, default=RUN)
    parser.add_argument('--pair-only', action='store_true', help='Omit the fixed November comparator')
    parser.add_argument('--seed', type=int, default=GUARD_SEED,
                        help=f'Independent guard replay seed. Original raw stress seed was {SEED}.')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    models, digests = {}, {}
    meta = json.loads((args.run/'real/manifest.json').read_text())['branches']
    for branch, filename in FILES.items():
        cls = GroupPointCloudRegressor if branch == 'group' else PointCloudRegressor
        paths = {'installed': args.baseline/filename,
                 'nov28': ARCHIVE/branch/('point3d_shared_cpu.json' if branch == 'fruit' else filename),
                 'candidate': args.run/branch/filename}
        if args.pair_only:
            del paths['nov28']
        digests[branch] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
        if (digests[branch]['installed'] != meta[branch]['baseline_sha256']
                or not args.pair_only and digests[branch]['nov28'] != meta[branch]['sha256']):
            raise ValueError('Frozen baseline changed. Pass the original models in --baseline.')
        models[branch] = {name: cls(path) for name, path in paths.items()}
    report = evaluate(list(heldout(args.dataset)), models, args.seed)
    report.update(seed=args.seed, model_sha256=digests, dataset=str(args.dataset), method=[
        'Fixed test targets and measured test RGB-D donors from different 10-minute windows.',
        'Translate measured donor fruit and stem in camera XYZ. Calibrated projection and nearest-depth z-buffer.',
        'Admit 12-80% overlap of the valid target group, with at least 24 donor fruit pixels and 8 stem pixels.',
        'Preserve target camera-frame geometric label. Apply donor translation to its own geometric label.',
        'Wrong neighbour means the predicted XYZ is strictly closer to the donor cut than to the target cut.',
        'Projection requires an unambiguous target-group pixel, and compatible fruit ownership for the fruit model.',
        'Projection pass rate uses all eligible composites. Other metrics count valid predictions or passed cases.',
        'Guarded metrics apply scene_rejection plus projection to every model as a controlled comparison.',
        'Group inputs have fruit ID zero. Eligible refined fruit points include short extension fusion.',
        'The group_only controls erase all fruit and stem labels. RGB-D and group membership are unchanged.',
        'Guarded wrong counts use all cases surviving both checks. Rejected counts exclude unavailable predictions.',
    ], limitations=[
        'Real sensor crops are composited. No re-segmentation, physical collision simulation or fresh camera measurement.',
        'Fruit model conditions on the original measured fruit anchor. Segmentation errors may also disturb this anchor.',
        'Both labels are geometric estimates. Physical fruit identity may repeat across acquisition windows.',
        'Samples include multiple derivatives of the same exposure. Not a field failure rate or a full picking guard.',
    ])
    output = args.output or args.run/'neighbour_guarded.json'
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['scenes'], report['counts'], report['mean_overlap'])
    for branch, conditions in report['testing'].items():
        for condition, models in conditions.items():
            for name, report in models.items():
                stats = report['all']
                print(branch, condition, name, 'rejected', stats['guarded_rejected'],
                      'surviving_wrong', stats['guarded_wrong_neighbour'], 'surviving_over10',
                      stats['guarded_total_over10'], 'passed', stats['guarded_passed']['n'])


if __name__ == '__main__':
    main()
