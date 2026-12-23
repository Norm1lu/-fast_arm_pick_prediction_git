#!/usr/bin/env python3
"""Train one camera-frame CPU shadow model from recorded samples, offline only."""
import argparse
import fcntl
import hashlib
import json
import random
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_arm_stem_learning.point3d import PointCloudRegressor, fitted_xyz, make_points
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.deployment import deploy_checkpoint


class SharedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(14, 24)
        self.last = torch.nn.Linear(48, 3)

    def forward(self, points):
        hidden = torch.relu(self.first(points))
        pooled = torch.cat((hidden.mean(dim=0), hidden.max(dim=0).values))
        return torch.tanh(self.last(pooled))


def load_samples(database):
    con = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    samples = []
    skipped = 0
    try:
        query = 'SELECT sample_id, arm, captured_ns, payload FROM samples ORDER BY captured_ns,sample_id'
        for sample_id, arm, stamp, raw in con.execute(query):
            try:
                item = json.loads(raw)
                inputs = unpack_spatial(item)
                if inputs is None:
                    skipped += 1
                    continue
                target = fitted_xyz(item, inputs[-1])
                values = make_points(item, inputs)
                if target is None or values is None:
                    skipped += 1
                    continue
                points, anchor = values
                if np.max(np.abs((target - anchor) / .12)) > 1:
                    skipped += 1
                    continue
                samples.append(dict(id=sample_id, arm=arm, stamp=stamp, points=points,
                                    anchor=anchor, target=target))
            except (KeyError, TypeError, ValueError, OverflowError):
                skipped += 1
    finally:
        con.close()
    return samples, skipped


def distances(model, samples):
    model.eval()
    errors = []
    with torch.no_grad():
        for sample in samples:
            delta = model(torch.from_numpy(sample['points'])).numpy() * .12
            errors.append(float(np.linalg.norm(sample['anchor'] + delta - sample['target']) * 1000))
    return np.asarray(errors)


def metrics(errors):
    if not len(errors):
        return None
    return dict(count=len(errors), mean_mm=float(np.mean(errors)),
                median_mm=float(np.median(errors)), p90_mm=float(np.percentile(errors, 90)),
                max_mm=float(np.max(errors)))


def train(samples, epochs, seed):
    a, b = int(len(samples) * .6), int(len(samples) * .8)
    training, validation, testing = samples[:a], samples[a:b], samples[b:]
    if min(len(training), len(validation), len(testing)) < 5:
        raise ValueError('At least 25 valid fitted samples are required for train/validation/test')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = SharedModel()
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    best, best_error, best_epoch = None, float('inf'), 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(training)
        rng.shuffle(order)
        for sample in order:
            points = torch.from_numpy(sample['points'])
            target = torch.tensor((sample['target'] - sample['anchor']) / .12, dtype=torch.float32)
            optim.zero_grad()
            loss = torch.nn.functional.smooth_l1_loss(model(points), target, beta=.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
        value = float(distances(model, validation).mean())
        if value < best_error - 1e-6:
            best_error, best_epoch = value, epoch
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= 25:
            break
    model.load_state_dict(best)
    arms = {}
    for arm in (1, 2):
        arms[str(arm)] = metrics(distances(model, [sample for sample in testing if sample['arm'] == arm]))
    report = dict(split='chronological 60/20/20', train_count=len(training),
                  validation_count=len(validation), test_count=len(testing),
                  validation=metrics(distances(model, validation)), test=metrics(distances(model, testing)),
                  test_per_camera=arms, best_epoch=best_epoch,
                  sample_sha256={key: [hashlib.sha256(s['id'].encode()).hexdigest() for s in part]
                                 for key, part in (('train', training), ('validation', validation), ('test', testing))},
                  caveats=['Geometric recognition points are used as reference labels.',
                           'Split by time, not physical fruit; the same fruit may appear in multiple splits.',
                           'No real-leaf augmentation or independent physical accuracy validation.',
                           'The picking workflow applies its configured same-frame and motion checks to model estimates.'])
    params = dict(w1=model.first.weight.detach().numpy().T.tolist(), b1=model.first.bias.detach().numpy().tolist(),
                  w2=model.last.weight.detach().numpy().T.tolist(), b2=model.last.bias.detach().numpy().tolist(),
                  count=len(training), seen=[hashlib.sha256(s['id'].encode()).hexdigest() for s in training][-4096:])
    state = dict(schema='fruit_relative_pointnet_xyz_v1_cpu', channels=14, hidden=24,
                 version=0, arms={'1': params, '2': params})
    return state, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('~/fast_arm_data/stem_learning').expanduser())
    parser.add_argument('--output', type=Path, required=True, help='New output directory for candidate and report')
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--seed', type=int, default=3817)
    parser.add_argument('--deploy-path', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'models' / 'stem_shared_candidate_20261117.json',
                        help='Shared fallback checkpoint to update after successful training')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000:
        parser.error('--epochs must be between 1 and 1000')
    root = args.data.expanduser().resolve()
    database = root / 'samples.sqlite3'
    if not database.is_file():
        parser.error(f'Sample database not found: {database}')
    torch.set_num_threads(1)
    with (root / '.learner.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('The sample recorder is running; stop picking before batch training')
        target = args.deploy_path.expanduser().resolve()
        if target.is_file() and 'scene_refinement' in json.loads(target.read_text()):
            parser.error('Use train_scene_batch.py to update an existing scene-refined checkpoint')
        samples, skipped = load_samples(database)
        state, report = train(samples, args.epochs, args.seed)
        report.update(skipped_samples=skipped, seed=args.seed, training='shared_camera_frame_cpu')
        args.output.mkdir(parents=True, exist_ok=False)
        checkpoint = args.output / 'point3d_shared_cpu.json'
        checkpoint.write_text(json.dumps(state, separators=(',', ':')) + '\n')
        loaded = PointCloudRegressor(checkpoint)
        for arm in (1, 2):
            if loaded.predict(arm, samples[-1]['points'], samples[-1]['anchor']) is None:
                raise RuntimeError('Saved model failed compatibility check')
        (args.output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
        deployment = deploy_checkpoint(checkpoint, args.deploy_path.expanduser().resolve(),
                                       args.output / 'previous_deployed.json')
        (args.output / 'deployment.json').write_text(json.dumps(deployment, indent=2, ensure_ascii=False) + '\n')
        print(json.dumps({key: value for key, value in report.items() if key != 'sample_sha256'}, ensure_ascii=False, indent=2))
        print(f'Candidate saved to {checkpoint}; deployed {deployment["deployed_path"]}; sha256={deployment["sha256"]}.')


if __name__ == '__main__':
    main()
