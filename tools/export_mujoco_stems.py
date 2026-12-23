#!/usr/bin/env python3
"""Recover independent camera-frame labels from archived MuJoCo wrist observations.

Run the exporter with the external simulator Python environment. Reading its compact
SQLite crops with iter_rows() only needs NumPy. The target is a defined point on
the cuttable Bézier centreline measured from the calyx, independent of the
archived sensor estimate. Keep the actual curve for transverse-error analysis.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIM = Path(os.environ.get('FAST_ARM_MUJOCO_DIR', ROOT / 'fast_arm_mujoco')).expanduser().resolve()
DATA = SIM / 'training/point-full-v2-20261208/dataset'
SPLITS = {'train': 'train', 'dagger-1': 'train', 'dagger-2': 'train',
          'dagger-3': 'val', 'validation': 'test'}
SCENE = ('<mujoco><worldbody><light/><geom name="floor"/></worldbody>'
         '<asset/><visual><global/><headlight/></visual></mujoco>')


def iter_rows(path, split=None):
    """Yield observed inputs, camera-frame labels and nearby alternative stems."""
    path = Path(path)
    if path.is_dir():
        path /= 'stems.sqlite3'
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        table = 'simulated_stems' if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='simulated_stems'").fetchone() else 'samples'
        query = f'SELECT id,arm,split,seed,metadata,arrays FROM {table}'
        rows = db.execute(query) if split is None else db.execute(query+' WHERE split=?', (split,))
        for ident, arm, part, seed, metadata, arrays in rows:
            row = json.loads(metadata)
            s = row['sample']
            with np.load(io.BytesIO(arrays), allow_pickle=False) as data:
                inputs = (data['rgb'], data['depth'], data['labels'], s['fruit_component'],
                          s['group_component'], s['depth_scale_m'], s['roi_xyxy'])
                row.update(id=ident, arm=arm, split=part, seed=seed, inputs=inputs,
                           target=data['target'], neighbours=data['neighbours'],
                           curve=data['curve'], neighbour_curves=data['neighbour_curves'])
            yield row


@lru_cache(maxsize=1)
def modules():
    sys.path.insert(0, str(SIM))
    import greenhouse_crop as crop
    import wrist_camera
    import cv2
    cv2.setNumThreads(1)
    return crop, wrist_camera


def geometry(spec):
    """Run Crop's original seeded scene generator, omitting only visual asset work."""
    mod, _ = modules()
    crop = mod.Crop(spec['seed'], spec['layout'], 'development', 'mixed',
                    'varied', .03, spec['density'])
    controls, splits = [], []
    split = mod.split_pedicel

    def remember(curve, length):
        controls.append(np.asarray(curve))
        splits.append(split(curve, length))
        return splits[-1]

    def element(parent, tag, **kwargs):
        return ET.Element(tag, name=kwargs.get('name', ''))

    # No mesh or contact arrays are used as features. These calls consume no
    # randomness. Keep the curve construction and RNG draw order unchanged.
    with patch.multiple(mod, split_pedicel=remember, node=element,
                        berry_assets=lambda *_: None, mesh=lambda *_: None,
                        tube=lambda *_: (np.empty((0, 3)), np.empty((0, 3))),
                        contact_spans=lambda *_: ()):
        crop.decorate(ET.fromstring(SCENE))
    if len(controls) != len(crop.fruits):
        raise ValueError('Unexpected crop geometry version')
    a, b, c, d = np.asarray(controls).transpose(1, 0, 2)[:, :, None, :]
    t = np.linspace(1., np.asarray(splits), 33).T[..., None]
    u = 1 - t
    curves = u**3*a + 3*u**2*t*b + 3*u*t**2*c + t**3*d
    return crop.fruits, curves


def reference(curves, offset_m):
    arc = np.cumsum(np.linalg.norm(np.diff(curves, axis=1), axis=2), axis=1)
    d = np.minimum(offset_m, .75*arc[:, -1])
    idx = np.minimum((arc < d[:, None]).sum(axis=1), arc.shape[1]-1)
    row = np.arange(len(idx))
    start = np.where(idx == 0, 0., arc[row, idx-1])
    fraction = (d-start)/(arc[row, idx]-start)
    return curves[row, idx] + fraction[:, None]*(curves[row, idx+1]-curves[row, idx])


def observed_owner(labels, depth, calib, center):
    """Match a measured fruit surface to the labelled fruit, never to a cut."""
    fx, fy, cx, cy = calib
    u, v = center[:2] * [fx, fy] / center[2] + [cx, cy]
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h and .05 <= center[2] <= .5):
        return None, 'fruit_outside'
    nearby = labels[0, max(0, int(v)-45):int(v)+46, max(0, int(u)-45):int(u)+46]
    candidates = []
    for fid in np.unique(nearby):
        if not 0 < fid < 65535:
            continue
        y, x = np.nonzero(labels[0] == fid)
        if len(x) < 100:
            continue
        z = depth[y, x]*.001
        good = (z >= .05) & (z <= .5)
        if good.mean() < .7:
            continue
        x, y, z = x[good], y[good], z[good]
        keep = abs(z - np.median(z)) < .018
        if keep.sum() < 40:
            continue
        x, y, z = x[keep], y[keep], z[keep]
        cloud = np.column_stack(((x-cx)*z/fx, (y-cy)*z/fy, z))
        mid = np.median(cloud, axis=0)
        radius = .5*(np.percentile(x, 95)-np.percentile(x, 5))*mid[2]/fx
        estimate = mid + np.clip(.8*radius, .004, .018)*mid/np.linalg.norm(mid)
        gap = np.linalg.norm(estimate-center)
        # Surface depth at a measured interior pixel, not the simulated centre.
        near = np.argmin((x - np.median(x))**2 + (y - np.median(y))**2)
        local = (abs(x-x[near]) <= 4) & (abs(y-y[near]) <= 4)
        if local.sum() < 16 or np.median(abs(z[local]-np.median(z[local]))) > .003:
            continue
        anchor = cloud[near] * (np.median(z[local])/z[near])
        candidates.append((gap, int(fid), anchor))
    candidates.sort(key=lambda item: item[0])
    if not candidates or candidates[0][0] > .015:
        return None, 'unmatched_fruit'
    if len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .008:
        return None, 'ambiguous_fruit'
    gap, fid, anchor = candidates[0]
    groups, counts = np.unique(labels[1][labels[0] == fid], return_counts=True)
    owners = groups[(groups > 0) & (groups < 65535) & (counts >= .8*counts.sum())]
    if len(owners) != 1:
        return None, 'missing_group'
    gid = int(owners[0])
    for other, n in zip(*np.unique(labels[0][labels[1] == gid], return_counts=True)):
        if other in (0, fid, 65535) or n < 20:
            continue
        area = np.count_nonzero(labels[0] == other)
        if area >= 100 and n >= .20*area:
            return None, 'multi_owner'
    return (fid, gid, anchor, gap), None


def extract_frame(archive, spec, frame, target_id, fruits, curves, points):
    prefix = f'frame{frame}_'
    arm, seed = spec['arm'], spec['seed']
    origin, rotation = archive[prefix+'origin'], archive[prefix+'rotation']
    calib = archive[prefix+'intrinsics']
    if frame == 0:
        mod, wrist = modules()
        pos, rot = mod.taught_cameras()[arm]
        if (not np.allclose(origin, pos, rtol=0, atol=1e-6)
                or not np.allclose(rotation, rot, rtol=0, atol=1e-6)
                or not np.allclose(calib, wrist.INTRINSICS[arm], rtol=0, atol=1e-5)):
            raise ValueError('Archive and crop calibration disagree')
    depth = archive[prefix+'depth']
    # point_sensor.Sensor stores fruit, stem, group. Learning expects fruit, group, stem.
    labels = archive[prefix+'masks'][[0, 2, 1]]
    center = (fruits[target_id].center-origin) @ rotation
    match, reason = observed_owner(labels, depth, calib, center)
    if reason:
        return None, reason
    fid, gid, anchor, gap = match
    y, x = np.nonzero((labels[0] == fid) | (labels[1] == gid))
    h, w = depth.shape
    x0, y0 = max(0, int(x.min())-8), max(0, int(y.min())-8)
    x1, y1 = min(w, int(x.max())+9), min(h, int(y.max())+9)
    roi = np.s_[y0:y1, x0:x1]
    if max(y1-y0, x1-x0) > 320:
        return None, 'oversized_roi'
    fx, fy, cx, cy = calib
    ident = f'mujoco:{seed}:arm{arm}:f{frame}:t{target_id}'
    sample = dict(sample_id=ident, camera_frame=f'arm{arm}_wrist_optical',
                  camera_k=[fx, 0., cx, 0., fy, cy, 0., 0., 1.], camera_d=[],
                  distortion_model='plumb_bob', image_width=w, image_height=h,
                  fruit_point_camera_m=anchor.tolist(), fruit_component=fid,
                  group_component=gid, roi_xyxy=[x0, y0, x1, y1], depth_scale_m=.001)
    local = (points-origin) @ rotation
    target = local[target_id]
    within = np.linalg.norm(points-points[target_id], axis=1) <= .15
    within[target_id] = False
    curve = (curves[target_id]-origin) @ rotation
    neighbour_curves = (curves[within]-origin) @ rotation
    sensor_error = np.linalg.norm(archive['center']-points[target_id])
    metadata = dict(sample=sample, frame=frame, target_id=target_id, layout=spec['layout'],
                    density=spec['density'], owner_gap_m=float(gap), sensor_error_m=float(sensor_error))
    buf = io.BytesIO()
    np.savez_compressed(buf, rgb=archive[prefix+'rgb'][roi], depth=depth[roi],
                        labels=labels[:, y0:y1, x0:x1], target=target, curve=curve,
                        neighbours=local[within], neighbour_curves=neighbour_curves)
    return (ident, arm, SPLITS[spec['split']], seed,
            json.dumps(metadata, separators=(',', ':')), buf.getvalue()), 'saved'


def process(item):
    path, offset = item
    details = json.loads(path.with_suffix('.json').read_text())
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata']))
        spec = meta['spec']
        if (spec != details['spec'] or spec['split'] != path.parent.name
                or spec['seed'] != int(archive['seed']) or spec['arm'] != int(archive['arm'])
                or meta['fingerprint'] != details['context_sha256']):
            raise ValueError(f'Archive provenance mismatch {path}')
        target_id = details['target_id']
        fruits, curves = geometry(spec)
        if fruits[target_id].stage != 'ripe' or fruits[target_id].side != (1 if spec['arm']==1 else -1):
            raise ValueError(f'Archive target mismatch {path}')
        points = reference(curves, offset)
        return [extract_frame(archive, spec, frame, target_id, fruits, curves, points)
                for frame in (0, 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--offset-mm', type=float, default=12.)
    args = parser.parse_args()
    if not 0 < args.offset_mm <= 30 or args.workers < 1:
        parser.error('Use 0 < offset-mm <= 30 and at least one worker')
    paths = [p for part in SPLITS for p in sorted((args.source/part).glob('*.npz'))]
    if not paths:
        parser.error('No source archives')
    if args.limit:
        paths = paths[:args.limit]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'stems.sqlite3'
    partial = destination.with_suffix('.partial')
    if destination.exists() or partial.exists():
        parser.error('Provide a fresh output directory')
    counts, by_part = Counter(), Counter()
    with closing(sqlite3.connect(partial)) as db, ProcessPoolExecutor(args.workers) as pool:
        db.execute('CREATE TABLE samples (id TEXT PRIMARY KEY, arm INTEGER, split TEXT,'
                   ' seed INTEGER, metadata TEXT, arrays BLOB)')
        for i, rows in enumerate(pool.map(process, ((p, args.offset_mm*.001) for p in paths)), 1):
            for row, reason in rows:
                counts[reason] += 1
                if row:
                    db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?)', row)
                    by_part[row[2]] += 1
            if i % 100 == 0:
                db.commit()
                print(i, dict(counts), flush=True)
        if db.execute('SELECT seed FROM samples GROUP BY seed HAVING count(DISTINCT split)>1').fetchone():
            raise ValueError('Seed split collision')
        seeds = dict(db.execute('SELECT split,count(DISTINCT seed) FROM samples GROUP BY split'))
        db.execute('CREATE INDEX sample_split ON samples(split)')
        db.commit()
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('Corrupt export')
    report = dict(archives=len(paths), counts=dict(counts), split=dict(by_part), seeds=seeds,
                  source=str(args.source), offset_mm=args.offset_mm, partitions=SPLITS,
                  label='Calyx plus arclength along distal Bezier, limited to 75% of the cuttable segment')
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    partial.replace(destination)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
