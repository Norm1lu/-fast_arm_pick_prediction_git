#!/usr/bin/env python3
"""Build deterministic frozen-encoder features for scene refinement experiments."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import cv2
import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.group_point3d import GroupPointCloudRegressor, make_group_points
from fast_arm_stem_learning.point3d import PointCloudRegressor, fitted_xyz, make_points, fruit_anchor
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.scene_occlusion import augment_scene, tilt_scene
from fast_arm_stem_learning.scene_refinement import describe

KINDS = ('clean', 'stem', 'fruit', 'leaf', 'mixed', 'tilt', 'hidden', 'partial')
BRANCHES = ('group', 'fruit')


def rng_for(seed, ident, kind):
    key = f'{seed}/{kind}/{ident}'.encode()
    return np.random.default_rng(int(hashlib.sha256(key).hexdigest()[:16], 16))


def versions(s, inputs, target, rng, kind):
    if kind == 'clean':
        return s, inputs, target
    if kind == 'tilt':
        return tilt_scene(s, inputs, target, rng)
    if kind in ('partial', 'hidden'):
        rgb, depth, labels, fruit, group, scale, roi = inputs
        if kind == 'hidden':
            drop = (labels[2] != 0) & (labels[1] == group)
        else:
            yy, xx = np.indices(depth.shape, dtype=np.float32)
            phi = rng.uniform(-np.pi, np.pi)
            rank = xx*np.cos(phi) + yy*np.sin(phi)
            visible = (labels[1] == group) & (depth > 0)
            if not visible.any():
                return None
            drop = rank <= np.quantile(rank[visible], .85)
        masks, z = labels.copy(), depth.copy()
        masks[:, drop] = 0
        z[drop] = 0
        return s, (rgb, z, masks, fruit, group, scale, roi), target
    for _ in range(3):
        new, _ = augment_scene(s, inputs, rng, kind)
        if new is not None:
            return s, new, target
    return None


def init(args):
    global models, seed, variants
    cv2.setNumThreads(1)
    seed = args.seed
    variants = args.train_variants
    models = [(GroupPointCloudRegressor(args.group), PointCloudRegressor(args.fruit)),
              (GroupPointCloudRegressor(args.baseline/'group_point3d.json'),
               PointCloudRegressor(args.baseline/'stem_shared_candidate_20261117.json'))]
    # Derive descriptors from the frozen backbone. The fully deployed
    # checkpoint remains the comparator, including any previous refinement.
    for model in models[0]:
        model.refinement = None


def one(row):
    if isinstance(row, tuple):
        ident, arm, raw, split, stamp = row
        sample = json.loads(raw)
        inputs = unpack_spatial(sample)
        target = fitted_xyz(sample, inputs[-1])
        kinds = (KINDS if split != 'train' else
                 ('clean',) + tuple(KINDS[1+i % (len(KINDS)-1)] for i in range(variants)))
        curve = None
    else:
        ident, arm, sample, inputs, target, split, stamp, curve = [
            row[key] for key in ('id', 'arm', 'sample', 'inputs', 'target', 'split', 'seed', 'curve')]
        kinds = ('sim',)
    result = []
    for i, kind in enumerate(kinds):
        key = kind if i < len(KINDS) else f'{kind}/{(i-1)//(len(KINDS)-1)}'
        version = versions(sample, inputs, target, rng_for(seed, ident, key),
                           'clean' if kind == 'sim' else kind)
        if version is None:
            continue
        s, scene, xyz = version
        for index, builder in enumerate((make_group_points, make_points)):
            values = builder(s, scene)
            if values is None:
                continue
            points, anchor = values
            def predict(pair):
                model = pair[index]
                return model.predict(arm, points, anchor) if index else model.predict(points, anchor)
            pred, base = map(predict, models)
            if pred is None:
                continue
            p = np.array(pred['point_camera_m'])
            old = np.array(base['point_camera_m']) if base else np.full(3, np.nan)
            features = describe(points, (p-anchor)/.12, group=index == 0)
            result.append((index, kind, features, p, old, xyz))
    original = fruit_anchor(sample)
    angle = np.nan if original is None else np.degrees(np.arctan2(
        abs(target[0]-original[0]), original[1]-target[1]))
    return ident, arm, split, stamp, angle, result, curve


def rows(args):
    if args.sim:
        from export_mujoco_stems import iter_rows
        yield from iter_rows(args.dataset)
        return
    with sqlite3.connect(args.dataset.resolve().as_uri()+'?mode=ro', uri=True) as db:
        yield from db.execute('SELECT sample_id,arm,payload,split,stamp FROM samples ORDER BY stamp,sample_id')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('dataset', 'group', 'fruit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=PACKAGE/'models')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--seed', type=int, default=121819)
    parser.add_argument('--train-variants', type=int, default=7, choices=range(1, 65))
    parser.add_argument('--sim', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    total = Counter()
    data = [[], []]
    curves = {}
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        # Bound memory for full-resolution sensor captures.
        import itertools
        stream = rows(args)
        while batch := list(itertools.islice(stream, 150)):
            for ident, arm, split, stamp, angle, result, curve in pool.map(one, batch, chunksize=6):
                total[split] += 1
                if curve is not None:
                    curves[ident] = curve
                for idx, kind, features, p, old, target in result:
                    data[idx].append((ident, arm, split, stamp, angle, kind, features, p, old, target))
            if sum(total.values()) % 600 == 0:
                print(sum(total.values()), 'rows', round(time.monotonic()-start, 1), 's', flush=True)
    if curves:
        np.savez(args.output/'curves.npz', **curves)
    meta = dict(seed=args.seed, train_variants=args.train_variants, input_rows=total,
                dataset=str(args.dataset), branches={})
    for branch, items, path, oldpath in zip(BRANCHES, data, (args.group, args.fruit),
            (args.baseline/'group_point3d.json', args.baseline/'stem_shared_candidate_20261117.json')):
        columns = dict(zip(('ident','arm','split','stamp','angle','kind','features','p','old','target'),
                           map(np.asarray, zip(*items))))
        np.savez(args.output/(branch+'.npz'), **columns)
        meta['branches'][branch] = dict(encoder=str(path), sha256=sha(path), baseline_sha256=sha(oldpath),
            available=Counter(f'{split}/{kind}' for split,kind in zip(columns['split'],columns['kind'])))
    (args.output/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta, flush=True)


if __name__ == '__main__':
    main()
