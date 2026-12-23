#!/usr/bin/env python3
"""Select a geometric cross-check on validation and score frozen held-out views."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_arm_stem_learning.point3d import fitted_xyz, make_points, PointCloudRegressor
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.scene_occlusion import augment_scene
from fast_arm_stem_learning.stem_extension import extend_stem, fuse_extension_batch


def hide_base(inputs, fraction):
    """Remove the proximal fraction by distance to the visible fruit silhouette."""
    rgb, depth, masks, fruit, group, scale, roi = inputs
    stem = (masks[1] == group) & (masks[2] != 0)
    if not fruit or not np.any(stem):
        return None
    dist = cv2.distanceTransform((masks[0] != fruit).astype(np.uint8), cv2.DIST_L2, 3)
    remove = stem & (dist <= np.quantile(dist[stem], fraction))
    colour, distance, labels = rgb.copy(), depth.copy(), masks.copy()
    colour[remove], distance[remove], labels[:, remove] = 0, 0, 0
    return colour, distance, labels, fruit, group, scale, roi


def frames(db, split):
    for ident, arm, raw in db.execute(
            'SELECT sample_id,arm,payload FROM samples WHERE split=? ORDER BY sample_id', (split,)):
        sample = json.loads(raw)
        inputs = unpack_spatial(sample)
        target = fitted_xyz(sample, inputs[-1])
        rng = np.random.default_rng(int(sha256(('extension/'+ident).encode()).hexdigest()[:16], 16))
        mixed, _ = augment_scene(sample, inputs, rng, 'mixed')
        for kind, view in (('original', inputs), ('hidden35', hide_base(inputs, .35)),
                           ('hidden60', hide_base(inputs, .60)), ('mixed', mixed)):
            yield ident, arm, kind, sample, view, target


def _group_pixels(inputs):
    y, x = np.nonzero(inputs[2][1] == inputs[4])
    return set(((y + inputs[-1][1])*2048 + x + inputs[-1][0]).tolist())


def misses(db, raw):
    """Unique same-exposure IoU matched re-detections are weak references only."""
    references = defaultdict(list)
    for arm, stamp, payload in db.execute(
            "SELECT arm,stamp,payload FROM samples WHERE split='test' AND source='new_detector'"):
        sample = json.loads(payload)
        inputs = unpack_spatial(sample)
        references[arm, stamp].append((_group_pixels(inputs), fitted_xyz(sample, inputs[-1])))
    for arm, stamp, payload in raw.execute('SELECT arm,stamp,payload FROM samples'):
        if (arm, stamp) not in references:
            continue
        sample = json.loads(payload)
        if sample.get('fitted_stem') or sample['stage'] == 'stem' and sample.get('candidate'):
            continue
        inputs = unpack_spatial(sample)
        if inputs is None or not inputs[3]:
            continue
        pixels = _group_pixels(inputs)
        scores = sorted(((len(pixels & other)/len(pixels | other), i) for i, (other, _)
                         in enumerate(references[arm, stamp])), reverse=True)
        if scores[0][0] >= .7 and (len(scores) == 1 or scores[1][0] < .2):
            yield (sample['sample_id'], arm, 'real_miss', sample, inputs,
                   references[arm, stamp][scores[0][1]][1])


def extract(rows, model):
    results = defaultdict(list)
    rejected = defaultdict(Counter)
    for key, arm, kind, sample, view, target in rows:
        if view is None:
            rejected[kind]['no_view'] += 1
            continue
        values = make_points(sample, view)
        pred = model.predict(arm, *values) if values is not None else None
        if pred is None:
            rejected[kind]['no_model'] += 1
            continue
        p = np.array(pred['point_camera_m'])
        proposal = extend_stem(sample, view, p)
        candidate = proposal['status'] == 'candidate'
        if not candidate:
            rejected[kind][proposal['reason']] += 1
        q = np.array(proposal['point_camera_m']) if candidate else p
        direction = np.array(proposal.get('axis_camera', [0.]*3))
        # Selected component is used only to score a possible identity switch.
        expected = (sample.get('stem_component') or (sample.get('fitted_stem') or {}).get('stem_component'))
        owner = proposal.get('stem_component')
        identity = (-1 if not expected or owner is None else int(owner != expected))
        results[kind].append((p, q, direction, target, candidate, proposal['extrapolation_m'] or 0.,
                              identity, key, arm))
    data = {kind: dict(zip(('p', 'q', 'axis', 'target', 'candidate', 'extension', 'identity',
                            'id', 'arm'), map(np.asarray, zip(*values)))) for kind, values in results.items()}
    return data, rejected


def predict(d, weight, limit_mm, axial, *, extension_only=False):
    return fuse_extension_batch(d['p'], d['q'], d['axis'], d['extension'], d['candidate'],
                                weight=weight, limit_mm=limit_mm, axial=axial,
                                extension_only=extension_only)


def errors(data, weight, limit_mm, axial, *, extension_only=False):
    fused, choose = predict(data, weight, limit_mm, axial, extension_only=extension_only)
    return 1000*np.linalg.norm(fused-data['target'], axis=1), choose


def select(data, *, extension_only=False):
    scores = []
    if extension_only:
        data = {kind: {k: v[d['extension'] > 0] for k, v in d.items()}
                for kind, d in data.items() if np.any(d['extension'] > 0)}
        if not data:
            return None, 0., 0., 0.
    for w in (0., .25, .5, .75, 1.):
        for limit in (3., 5., 8., 12.):
            for axis in (0., .5, 1.):
                values = [errors(d, w, limit, axis, extension_only=extension_only)[0] for d in data.values()]
                score = np.mean([e.mean() + .3*np.percentile(e, 90) for e in values])
                scores.append((float(score), w, limit, axis))
    return min(scores)


def summary(e):
    return dict(n=len(e), mean_mm=float(e.mean()), p90_mm=float(np.percentile(e, 90)),
                max_mm=float(e.max()), over_10=int((e > 10).sum())) if len(e) else dict(n=0)


def compare(data, rejected, choice, ext_choice):
    report = {}
    for kind, d in data.items():
        base, _ = errors(d, 0., 0., 0.)
        fused, used = errors(d, *choice)
        geometry = 1000*np.linalg.norm(d['target']-d['q'], axis=1)
        avail, beyond = d['candidate'], d['extension'] > 0
        visible = avail & ~beyond
        ext_fused, ext_used = errors(d, *ext_choice, extension_only=True)
        only_visible = np.where(visible, fused, base)
        report[kind] = dict(model=summary(base), fused=summary(fused), geometric=summary(geometry[avail]),
            model_paired=summary(base[avail]), extrapolated=summary(geometry[beyond]),
            model_on_extrapolated=summary(base[beyond]), fused_on_extrapolated=summary(fused[beyond]),
            visible_geometry=summary(geometry[visible]), model_on_visible=summary(base[visible]),
            fused_on_visible=summary(fused[visible]), visible_only_overall=summary(only_visible),
            extension_only_overall=summary(ext_fused), extension_only_paired=summary(ext_fused[beyond]),
            extension_applied=int((ext_used & beyond).sum()),
            pure_geometry_if_available=summary(geometry),
            applied=int(used.sum()), changed_over_10=int(((fused > 10) & (base <= 10)).sum()),
            known_instances=int((d['identity'] >= 0).sum()), wrong_stem=int((d['identity'] == 1).sum()),
            rejected=rejected[kind])
    return report


def simulator_audit(path, model, choice, ext_choice, hide_fraction=0.):
    """Measure nearest-stem identity against the held-out MuJoCo centrelines."""
    from export_mujoco_stems import iter_rows
    curves = {}

    def views():
        for row in iter_rows(path, split='test'):
            curves[row['id']] = (row['curve'], row['neighbour_curves'])
            inputs = hide_base(row['inputs'], hide_fraction) if hide_fraction else row['inputs']
            yield row['id'], row['arm'], 'sim', row['sample'], inputs, row['target']

    data, rejected = extract(views(), model)
    report = compare(data, rejected, choice, ext_choice)['sim']
    d = data['sim']
    report['hidden_fraction'] = hide_fraction
    selected = d['candidate']
    p, q = d['p'], d['q']
    fused, _ = predict(d, *choice)
    extension, _ = predict(d, *ext_choice, extension_only=True)
    for label, array in (('model', p), ('fused', fused), ('geometry', q), ('extension', extension)):
        offsets = []
        for ident, point in zip(d['id'][selected], array[selected]):
            target, others = curves[ident]
            def distance(curve):
                start = curve[..., :-1, :]
                delta = np.diff(curve, axis=-2)
                factor = np.sum((point-start)*delta, axis=-1)/np.maximum(1.e-12, np.sum(delta**2, axis=-1))
                foot = start + delta*np.clip(factor, 0., 1.)[..., None]
                return np.min(np.linalg.norm(point-foot, axis=-1))
            offsets.append((distance(target), distance(others) if len(others) else np.inf))
        if offsets:
            own, nearby = np.array(offsets).T
            beyond = d['extension'][selected] > 0
            report[label+'_curve'] = dict(paired=summary(1000*own),
                  on_extrapolated=summary(1000*own[beyond]),
                  with_neighbor=int(np.isfinite(nearby).sum()), nearer_neighbor=int((nearby < own).sum()))
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('dataset', 'fruit', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--sim', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    db = sqlite3.connect(args.dataset.resolve().as_uri()+'?mode=ro', uri=True)
    model = PointCloudRegressor(args.fruit)
    report = dict(model_sha256=sha256(args.fruit.read_bytes()).hexdigest(), dataset=str(args.dataset),
                  model=str(args.fruit), raw=str(args.raw) if args.raw else None)
    for split in ('val', 'test', 'misses'):
        if split == 'misses':
            if not args.raw:
                continue
            raw = sqlite3.connect(args.raw.resolve().as_uri()+'?mode=ro', uri=True)
            rows = misses(db, raw)
        else:
            rows = frames(db, split)
        data, rejected = extract(rows, model)
        if split == 'val':
            score, *choice = select(data)
            report['selection'] = dict(validation_score=score, weight=choice[0],
                                       limit_mm=choice[1], axial=choice[2])
            ext_score, *ext_choice = select(data, extension_only=True)
            report['extension_selection'] = dict(validation_score=ext_score, weight=ext_choice[0],
                                                 limit_mm=ext_choice[1], axial=ext_choice[2])
            print(report['selection'], flush=True)
        report[split] = compare(data, rejected, choice, ext_choice)
        for kind, d in data.items():
            np.savez_compressed(args.output/f'{split}_{kind}.npz', **d)
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(split, {k:(v['model'], v['fused'], v['geometric']['n'], v['extrapolated']['n'])
                      for k,v in report[split].items()}, flush=True)
    if args.sim:
        report['sim'] = simulator_audit(args.sim, model, choice, ext_choice)
        report['sim_hidden60'] = simulator_audit(args.sim, model, choice, ext_choice, .60)
        (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
