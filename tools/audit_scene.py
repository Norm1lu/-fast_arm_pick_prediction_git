#!/usr/bin/env python3
"""Compare frozen camera-coordinate checkpoints on held-out captures only.

Use --model LABEL=DIR repeatedly. DIR can contain both package files, or the
fruit/ and group/ directories from training. No training or parameter selection.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic
from fast_arm_stem_learning.group_point3d import make_group_points
from fast_arm_stem_learning.point3d import _deproject, fitted_xyz, make_points, project_to_roi
from fast_arm_stem_learning.scene_refinement import scene_rejection
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.stem_extension import extend_stem, fuse_extension
from export_mujoco_stems import iter_rows

NOV = ROOT / 'results/validation/stem_prediction_20261128'
SCENE = ROOT / 'results/validation/stem_scene_20261218'


def model_pair(path):
    root = Path(path)
    def find(*options):
        for name in options:
            if (root / name).is_file():
                return root / name
        raise FileNotFoundError(f'Checkpoint missing under {root}: {options}')

    fruit = find('stem_shared_candidate_20261117.json', 'fruit/stem_shared_candidate_20261117.json',
                 'fruit/point3d_shared_cpu.json', 'point3d_shared_cpu.json')
    group = find('group_point3d.json', 'group/group_point3d.json')
    model = FallbackDiagnostic(fruit, group)
    if model.group_model is None:
        raise ValueError(f'Invalid group model: {model.group_error}')
    return model


def metrics(errors):
    if not errors:
        return {'count': 0}
    a = np.array(errors)
    return dict(count=len(a), mean_mm=float(a.mean()), p90_mm=float(np.percentile(a, 90)),
                max_mm=float(a.max()), over10=int((a > 10.).sum()), over80=int((a > 80.).sum()))


class Scores:
    def __init__(self):
        self.total = 0
        self.raw, self.usable = [], []
        self.by_index = {}
        self.fused = 0
        self.curve, self.usable_curve = [], []
        self.near = self.usable_near = self.wrong = self.usable_wrong = 0

    def add(self, prediction, target, ok, scene=None):
        self.total += 1
        if prediction is None:
            return
        point = np.asarray(prediction['point_camera_m'])
        raw = np.asarray(prediction.get('network_point_camera_m', point))
        self.fused += int('network_point_camera_m' in prediction)
        error = float(np.linalg.norm(point-target)*1000.)
        self.raw.append(float(np.linalg.norm(raw-target)*1000.))
        if ok:
            self.usable.append(error)
            self.by_index[self.total] = error
        if scene is not None:
            d = curve_error(point, scene['curve'])
            raw_d = curve_error(raw, scene['curve'])
            self.curve.append(raw_d)
            if ok:
                self.usable_curve.append(d)
            if len(scene['neighbour_curves']):
                self.near += 1
                self.usable_near += int(ok)
                self.wrong += int(curve_error(raw, scene['neighbour_curves']) < raw_d)
                self.usable_wrong += int(ok and curve_error(point, scene['neighbour_curves']) < d)

    def summary(self):
        result = dict(total=self.total, raw=metrics(self.raw), fused=self.fused,
                      static_passed=metrics(self.usable),
                      static_pass_rate=len(self.usable)/self.total if self.total else None)
        if self.curve:
            result.update(curve_mm=metrics(self.curve), static_curve_mm=metrics(self.usable_curve),
                          with_neighbours=self.near, closer_to_neighbour=self.wrong,
                          static_with_neighbours=self.usable_near,
                          static_closer_to_neighbour=self.usable_wrong)
        return result


def comparison(models):
    """Measure both members of each pair on the exact same accepted inputs."""
    result = {}
    for name, score in models.items():
        summary = score.summary()
        common = {}
        for other, baseline in models.items():
            if name == other:
                continue
            if baseline.total != score.total:
                raise ValueError('Unpaired replay')
            indices = sorted(score.by_index.keys() & baseline.by_index.keys())
            common[other] = metrics([score.by_index[i] for i in indices])
        result[name] = dict(summary, static_intersection_with=common)
    return result


def curve_error(point, curves):
    """Nearest distance to any line segment on one or more 3-D polylines, mm."""
    delta = np.diff(curves, axis=-2)
    offset = point-curves[..., :-1, :]
    frac = np.clip(np.sum(delta*offset, axis=-1) / np.sum(delta*delta, axis=-1), 0, 1)
    return float(np.linalg.norm(offset - delta*frac[..., None], axis=-1).min()*1000.)


def static_check(model, sample, inputs, prediction, reference, group):
    """Reproject exactly in the original ROI. This is a subset of motion admission."""
    if not prediction or reference is None:
        return False
    predictor = model.group_model if group else model.model
    if predictor.refinement is not None and scene_rejection(inputs, prediction, group=group):
        return False
    p = np.asarray(prediction['point_camera_m'])
    if np.linalg.norm(p-reference) > .08:
        return False
    labels, fid, gid, roi = inputs[2], inputs[3], inputs[4], inputs[-1]
    uv = project_to_roi(sample, roi, p, require_inside=not group)
    if uv is None:
        return False
    u, v = [int(np.rint((uv[j]+1)*(roi[j+2]-roi[j]-1)*.5)) for j in range(2)]
    return (0 <= u < labels.shape[2] and 0 <= v < labels.shape[1]
            and labels[1, v, u] == gid and not np.any(labels[:, v, u] == 65535)
            and (group or labels[0, v, u] in (0, fid)))


def mask_pixels(inputs):
    y, x = np.nonzero(inputs[2][1] == inputs[4])
    return set(((y+inputs[-1][1])*2048 + x+inputs[-1][0]).tolist())


def group_only(inputs, *, strip_instances=False):
    """The group recorder has no fruit ID, even when other masks are available."""
    rgb, depth, labels, _, gid, scale, roi = inputs
    if strip_instances:
        labels = labels.copy()
        labels[[0, 2]] = 0
    # Extra margins are irrelevant. Features, guard and projection use the
    # selected group's own bounding box, masks and absolute camera rays.
    return rgb, depth, labels, 0, gid, scale, roi


def predictions(models, arm, sample, inputs, group):
    values = (make_group_points if group else make_points)(sample, inputs)
    for name, model in models.items():
        pred = None if values is None else (model.group_model.predict(*values) if group
                                            else model.model.predict(arm, *values))
        if (pred and not group and model.model.refinement is not None
                and not scene_rejection(inputs, pred, group=False)):
            raw = pred['point_camera_m']
            corrected = fuse_extension(raw, extend_stem(sample, inputs, raw))
            if not np.array_equal(corrected, raw):
                pred = dict(pred, network_point_camera_m=raw, point_camera_m=corrected.tolist())
        yield name, pred


def heldout_misses(db, raw, models):
    """Run historical input masks, matched only by frame and visible group IoU."""
    refs = defaultdict(list)
    frames = set(db.execute("SELECT arm,stamp FROM frames WHERE split='test'"))
    for arm, stamp, payload in db.execute(
            "SELECT arm,stamp,payload FROM samples WHERE split='test' AND source='new_detector'"):
        s = json.loads(payload)
        inputs = unpack_spatial(s)
        refs[arm, stamp].append((mask_pixels(inputs), fitted_xyz(s, inputs[-1])))
    scores = defaultdict(lambda: defaultdict(Scores))
    exposures = set()
    counts = Counter()
    for arm, stamp, payload in raw.execute('SELECT arm,stamp,payload FROM samples'):
        if (arm, stamp) not in frames:
            continue
        s = json.loads(payload)
        if s.get('fitted_stem') or (s['stage']=='stem' and s.get('candidate') is not None):
            continue
        group = s.get('input_mode') == 'group_rgbd'
        kind = ('group' if group else 'fruit')+'_'+s['stage']
        counts[kind] += 1
        candidates = refs[arm, stamp]
        if not candidates:
            continue
        inputs = unpack_spatial(s)
        if inputs is None:
            continue
        pixels = mask_pixels(inputs)
        matches = sorted([(len(pixels&other)/len(pixels|other), i)
                          for i, (other, _) in enumerate(candidates)], reverse=True)
        if matches[0][0] < .70 or len(matches)>1 and matches[1][0] >= .20:
            continue
        target = candidates[matches[0][1]][1]
        exposures.add((arm, stamp))
        for name, pred in predictions(models, arm, s, inputs, group):
            # Run the installed frame/association checks as well as raw XYZ.
            result = models[name].estimate(arm, s)
            ref = result.get('reference_camera_m', result.get('fruit_camera_m')) if result else None
            ok = static_check(models[name], s, inputs, pred, ref, group)
            scores[kind][name].add(pred, target, ok)
    return dict(unfitted_observations=dict(counts), matched_exposures=len(exposures),
                by_input_and_stage={kind: comparison(d)
                                    for kind, d in scores.items()})


def extreme_inputs(inputs, rng, shape):
    """Reproduce the archived stress95/ seed, front edge or elliptical erasure."""
    rgb, depth, labels, fruit, group, scale, roi = inputs
    z = depth.astype(np.float32)*scale
    valid = (labels[1] == group) & np.isfinite(z) & (z >= .05) & (z <= 1.5)
    y, x = np.nonzero(valid)
    yy, xx = np.indices(depth.shape)
    angle = rng.uniform(-np.pi, np.pi)
    if shape == 0:
        rank = xx*np.cos(angle)+yy*np.sin(angle)
    else:
        i = int(rng.integers(len(x)))
        dx, dy = xx-x[i], yy-y[i]
        rx = max(2., float(np.ptp(x))*rng.uniform(.2, .6))
        ry = max(2., float(np.ptp(y))*rng.uniform(.2, .6))
        rank = ((dx*np.cos(angle)+dy*np.sin(angle))/rx)**2
        rank += ((-dx*np.sin(angle)+dy*np.cos(angle))/ry)**2
    drop = rank <= np.percentile(rank[valid], 95)
    colour, distance, masks = rgb.copy(), depth.copy(), labels.copy()
    colour[drop], distance[drop], masks[:, drop] = 114, 0, 0
    # Zeroed margins cannot affect the group's bounding box or selected pixels.
    return colour, distance, masks, fruit, group, scale, roi


def group_reference(sample, inputs):
    """Measured surface medoid as in target_stages, without ROS or motion guards."""
    _, depth, labels, _, gid, scale, roi = inputs
    y, x = np.nonzero(labels[1] == gid)
    if len(y) < 100:
        return None
    z = depth[y, x].astype(np.float32)*scale
    valid = np.isfinite(z) & (z >= .05) & (z <= .5)
    x, y, z = x[valid], y[valid], z[valid]
    if len(z) < 24:
        return None
    idx = np.linspace(0, len(z)-1, min(len(z), 512), dtype=np.int64)
    points = _deproject(x[idx]+roi[0], y[idx]+roi[1], z[idx], sample)
    return points[np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1))]


def real_geometry(db, models):
    """Tilt uses the measured 3-D stem axis versus chassis up, never as input."""
    slices = defaultdict(lambda: defaultdict(lambda: defaultdict(Scores)))
    reasons = defaultdict(lambda: defaultdict(Counter))
    for arm, payload in db.execute("SELECT arm,payload FROM samples WHERE split='test'"):
        s = json.loads(payload)
        inputs = unpack_spatial(s)
        target = fitted_xyz(s, inputs[-1])
        pose = s.get('camera_to_chassis')
        axis = (s.get('candidate') or {}).get('axis_away_from_fruit')
        groups = ['all']
        if (pose and axis and pose['stamp_ns'] == s['capture_stamp_ns']
                and pose['frame_id'] == s['camera_frame']):
            direction = np.asarray(pose['rotation']) @ np.asarray(axis)
            tilt = np.degrees(np.arccos(np.clip(direction[2]/np.linalg.norm(direction), -1, 1)))
            groups.append(('under15', '15to30', '30to45', '45plus')[np.searchsorted(
                [15., 30., 45.], tilt, side='right')])
        labels, fid, gid = inputs[2:5]
        if np.any((labels == 65535).any(axis=0) & (labels[1] == gid)):
            groups.append('overlap_in_group')
        if np.any((labels[0] > 0) & (labels[0] != 65535) & (labels[0] != fid) & (labels[1] == gid)):
            groups.append('other_fruit_pixels_in_group')
        original = inputs
        for branch, inputs in (('group', group_only(original)), ('fruit', original),
                               ('group_no_instances', group_only(original, strip_instances=True))):
            group = branch != 'fruit'
            for name, pred in predictions(models, arm, s, inputs, group):
                ref = group_reference(s, inputs) if group else pred.get('fruit_camera_m') if pred else None
                ok = static_check(models[name], s, inputs, pred, ref, group)
                model = models[name].group_model if group else models[name].model
                if pred is None:
                    reason = 'no_prediction'
                elif model.refinement is None:
                    reason = 'no_scene_guard'
                else:
                    reason = scene_rejection(inputs, pred, group=group) or 'scene_guard_passed'
                reasons[branch][name][reason] += 1
                for label in (['all'] if branch == 'group_no_instances' else groups):
                    slices[branch][label][name].add(pred, target, ok)
    result = {branch: {key: comparison(part)
                       for key, part in groups.items()} for branch, groups in slices.items()}
    return dict(result, scene_guard_counts=reasons)


def extreme(db, archived, models, seed='stress95/'):
    # Reuse only sensor surface measurements, not predictions, from the frozen audit.
    refs = {}
    if archived is not None:
        with gzip.open(archived, 'rt') as stream:
            refs = {(r['sample_id'], r['shape']): r for r in map(json.loads, stream)}
    scores = defaultdict(Scores)
    for ident, arm, payload in db.execute(
            "SELECT sample_id,arm,payload FROM samples WHERE split='test' ORDER BY captured_ns"):
        s = json.loads(payload)
        inputs = unpack_spatial(s)
        target = fitted_xyz(s, inputs[-1])
        rng = np.random.default_rng(int(hashlib.sha256((seed+ident).encode()).hexdigest()[:16], 16))
        for shape in (0, 1):
            scene = group_only(extreme_inputs(inputs, rng, shape))
            if archived is None:
                ref = group_reference(s, scene)
            else:
                rec = refs.pop((ident, shape))
                group = rec['measured_surface']
                ref = group['reference_point_m'] if group else None
                # Check parity with archived mask geometry, never filter by target error.
                v = make_group_points(s, scene)
                if v is None or not np.allclose(v[1], rec['feature_anchor_m'], rtol=0, atol=1e-6):
                    raise ValueError(f'Archived stress seed or point-cloud preprocessing changed: {ident}')
            for name, pred in predictions(models, arm, s, scene, True):
                scores[name].add(pred, target, static_check(models[name], s, scene, pred, ref, True))
    if refs:
        raise ValueError('Not all archived extreme samples were evaluated')
    return comparison(scores)


def simulation(path, models):
    scores = defaultdict(lambda: defaultdict(Scores))
    seeds = set()
    for scene in iter_rows(path, 'test'):
        seeds.add(scene['seed'])
        s = scene['sample']
        for group in (True, False):
            inputs = group_only(scene['inputs']) if group else scene['inputs']
            branch = 'group' if group else 'fruit'
            for name, pred in predictions(models, scene['arm'], s, inputs, group):
                ref = group_reference(s, inputs) if group else s.get('fruit_point_camera_m')
                ok = static_check(models[name], s, inputs, pred, ref, group)
                scores[branch][name].add(pred, scene['target'], ok, scene)
    return dict(seeds=len(seeds), **{b: comparison(d) for b, d in scores.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='append', required=True, metavar='LABEL=DIR')
    parser.add_argument('--simulation', type=Path, default=SCENE/'sim/stems.sqlite3')
    parser.add_argument('--prepared', type=Path, default=NOV/'prepared.sqlite3')
    parser.add_argument('--raw', type=Path, default=ROOT/'data/stem_learning/backups/20261128_052918/samples.sqlite3')
    parser.add_argument('--archive', type=Path, default=NOV/'group/extreme_predictions.jsonl.gz')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    models = {}
    for field in args.model:
        name, sep, path = field.partition('=')
        if not (sep and name and path) or name in models:
            parser.error('Provide unique labels with --model LABEL=DIR')
        models[name] = model_pair(path)
    runtime = PACKAGE / 'fast_arm_stem_learning'
    sources = [Path(__file__), runtime/'fallback_diagnostic.py', runtime/'scene_refinement.py',
               runtime/'point3d.py', runtime/'group_point3d.py', runtime/'stem_extension.py']
    report = dict(source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  models={k: {'fruit_sha256': m.checkpoint_sha256, 'group_sha256': m.group_sha256}
                          for k, m in models.items()},
                  new_extreme_seed='stem_scene_new_stress95/20261218/',
                  limits=['Static projection, overlap and 80 mm reference checks, plus scene guard for refined models.',
                          'Raw values precede short-extension fusion. Static metrics include eligible fused results.',
                          'All group replays use fruit ID 0. group_no_instances also removes fruit and stem masks.',
                          'No motion, timing, workspace, planning or full target ownership checks.',
                          'Real weak labels are new-detector fits from the same held-out image.',
                          'Measured tilt uses available fitted stem axes versus chassis +Z, in degrees.',
                          'Overlap subsets count the presence of ambiguous or other fruit pixels, not confirmed swaps.',
                          'Unmatched observations have unknown accuracy. Near/far crops may share a seed.',
                          'Fresh stress masks use a new seed on the same held-out frames, not new fruits.',
                          'Fresh and simulation group static checks use the nearest surface to the group median.',
                          'Simulation wrong-stem proxy compares distances to distal curves within 150 mm.'])
    def read(path):
        return closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True))
    with read(args.prepared) as db, read(args.raw) as raw:
        report['real_misses'] = heldout_misses(db, raw, models)
        report['real_geometry'] = real_geometry(db, models)
        report['extreme95'] = extreme(db, args.archive, models)
        report['extreme95_new_masks'] = extreme(db, None, models, report['new_extreme_seed'])
    report['simulation'] = simulation(args.simulation, models)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
