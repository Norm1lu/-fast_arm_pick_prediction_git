#!/usr/bin/env python3
"""Train and evaluate a group-only RGB-D regressor on the curated fixed splits."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.group_point3d import (
    CHANNELS, LAYERS, SCHEMA, PREPROCESSING, GroupPointCloudRegressor, make_group_points)
from fast_arm_stem_learning.point3d import NORMAL_SCALE_M
from fast_arm_stem_learning.deployment import deploy_checkpoint
from train_incremental import deployment_block, load_data
from train_batch import metrics


class GroupModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in LAYERS)

    def forward(self, points, mask):
        hidden = torch.relu(self.layers[0](points))
        hidden = torch.relu(self.layers[1](hidden))
        mean = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        peak = hidden.masked_fill(~mask[..., None], -torch.inf).max(1).values
        hidden = torch.relu(self.layers[2](torch.cat((mean, peak), dim=1)))
        return torch.tanh(self.layers[3](hidden))


def group_rows(rows, seed, variants):
    """Erase image regions and semantic classes while retaining the original label."""
    rng = np.random.default_rng(seed)
    result = []
    for row in rows:
        rgb, depth, labels, _, group, scale, roi = row['inputs']
        views = [make_group_points(row['sample'], row['inputs'])]
        height, width = depth.shape
        for _ in range(variants):
            modified = labels.copy()
            modified[0] = 0
            modified[2] = 0
            # Include partial groups at image borders and local leaf-shaped gaps.
            if rng.random() < .5:
                size = int(rng.uniform(.08, .3) * width)
                if rng.random() < .5:
                    modified[1, :, :size] = 0
                else:
                    modified[1, :, width - size:] = 0
            else:
                cy, cx = rng.integers(height), rng.integers(width)
                ry, rx = max(1, int(height * .15)), max(1, int(width * .15))
                modified[1, max(0, cy - ry):cy + ry, max(0, cx - rx):cx + rx] = 0
            view = make_group_points(row['sample'], (rgb, depth, modified, 0, group, scale, roi))
            if view is not None:
                views.append(view)
        if views[0] is None:
            continue
        if any(np.max(np.abs((row['target'] - anchor) / NORMAL_SCALE_M)) > 1
               for _, anchor in views):
            continue
        result.append(dict(id=row['id'], arm=row['arm'], target=row['target'], views=views))
    return result


def batch(rows, rng=None, partial=False):
    values = []
    for row in rows:
        index = int(rng.integers(len(row['views']))) if rng is not None else int(partial)
        values.append(row['views'][min(index, len(row['views']) - 1)])
    length = max(len(points) for points, _ in values)
    points = np.zeros((len(rows), length, CHANNELS), dtype=np.float32)
    mask = np.zeros((len(rows), length), dtype=bool)
    for index, (cloud, _) in enumerate(values):
        points[index, :len(cloud)] = cloud
        mask[index, :len(cloud)] = True
    anchors = np.array([anchor for _, anchor in values])
    target = np.array([row['target'] for row in rows])
    return torch.from_numpy(points), torch.from_numpy(mask), anchors, target


def evaluate(model, rows, offset=None):
    result = {}
    runtime = isinstance(model, GroupPointCloudRegressor)
    if not runtime:
        model.eval()
    with torch.no_grad():
        for kind in ('group', 'partial_group'):
            errors = {key: [] for key in ('all', '1', '2')}
            for start in range(0, len(rows), 32):
                part = rows[start:start + 32]
                if runtime:
                    distances = []
                    for row in part:
                        index = min(int(kind == 'partial_group'), len(row['views']) - 1)
                        prediction = model.predict(*row['views'][index])
                        if prediction is None:
                            raise ValueError(f"No valid group prediction for {row['id']}")
                        point = np.asarray(prediction['point_camera_m'])
                        distances.append(np.linalg.norm(point - row['target']) * 1000)
                else:
                    points, mask, anchors, targets = batch(part, partial=kind == 'partial_group')
                    delta = model(points, mask).numpy() * NORMAL_SCALE_M if offset is None else offset
                    distances = np.linalg.norm(anchors + delta - targets, axis=1) * 1000
                for row, error in zip(part, distances):
                    errors['all'].append(float(error))
                    errors[str(row['arm'])].append(float(error))
            result[kind] = {key: metrics(values) for key, values in errors.items()}
    return result


def checkpoint(model, samples):
    state = dict(schema=SCHEMA, channels=CHANNELS, training_samples=len(samples),
                 preprocessing=PREPROCESSING,
                 coordinate_frame='input_camera_optical_frame_m')
    for index, layer in enumerate(model.layers, 1):
        state[f'w{index}'] = layer.weight.detach().numpy().T.tolist()
        state[f'b{index}'] = layer.bias.detach().numpy().tolist()
    return state


def improves(baseline, candidate):
    return all(candidate[kind][arm][metric] <= baseline[kind][arm][metric]
               for kind in candidate for arm in ('1', '2', 'all') for metric in ('mean_mm', 'p90_mm'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/stem_learning/training.sqlite3'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--seed', type=int, default=3825)
    parser.add_argument('--deploy-path', type=Path, default=PACKAGE / 'models/group_point3d.json')
    parser.add_argument('--no-deploy', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000 or args.output.exists():
        parser.error('Choose 1..1000 epochs and a new output directory')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    parts = {key: group_rows(rows, args.seed + i, 4 if key == 'train' else 2)
             for i, (key, rows) in enumerate(load_data(args.dataset.resolve()).items())}
    if any(sum(row['arm'] == arm for row in rows) < 5
           for rows in parts.values() for arm in (1, 2)):
        parser.error('Need at least five valid group RGB-D samples per camera in every split')
    print('group samples', {key: len(rows) for key, rows in parts.items()}, flush=True)
    model = GroupModel()
    previous = None
    previous_hash = None
    saved = None
    if args.deploy_path.is_file():
        previous_hash = hashlib.sha256(args.deploy_path.read_bytes()).hexdigest()
        saved = GroupPointCloudRegressor(args.deploy_path)
        if hashlib.sha256(args.deploy_path.read_bytes()).hexdigest() != previous_hash:
            raise RuntimeError('Deployed group model changed while loading the baseline')
        with torch.no_grad():
            for layer, (weight, bias) in zip(model.layers, saved.weights):
                layer.weight.copy_(torch.from_numpy(weight.T))
                layer.bias.copy_(torch.from_numpy(bias))
        previous = evaluate(saved, parts['test'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    best, best_value, best_epoch = None, float('inf'), 0
    training = parts['train']
    # Equal camera weight prevents the larger arm1 data set dominating the fit.
    camera_counts = {arm: sum(row['arm'] == arm for row in training) for arm in (1, 2)}
    weights = np.array([1 / camera_counts[row['arm']] for row in training])
    weights /= weights.sum()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.choice(len(training), len(training), p=weights)
        for start in range(0, len(order), 16):
            rows = [training[index] for index in order[start:start + 16]]
            points, mask, anchors, targets = batch(rows, rng)
            targets = torch.tensor((targets - anchors) / NORMAL_SCALE_M, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.smooth_l1_loss(model(points, mask), targets, beta=.025)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        validation = evaluate(model, parts['val'])
        score = np.mean([validation[kind][arm]['mean_mm']
                         for kind in validation for arm in ('1', '2')])
        if score < best_value:
            best_value, best_epoch = float(score), epoch
            best = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f'epoch {epoch}, validation {score:.3f} mm, best {best_value:.3f} mm', flush=True)
        if epoch - best_epoch >= 30:
            break
    model.load_state_dict(best)
    offset = np.median([row['target'] - row['views'][0][1] for row in training], axis=0)
    baseline = evaluate(model, parts['test'], offset)
    args.output.mkdir(parents=True)
    path = args.output / 'group_point3d.json'
    path.write_text(json.dumps(checkpoint(model, training), separators=(',', ':')) + '\n')
    loaded = GroupPointCloudRegressor(path)
    testing = evaluate(loaded, parts['test'])
    passed = improves(baseline, testing) and (previous is None or improves(previous, testing))
    blocked = deployment_block(saved, loaded)
    points, anchor = parts['test'][0]['views'][0]
    expected = model(torch.from_numpy(points[None]), torch.ones((1, len(points)), dtype=torch.bool))
    np.testing.assert_allclose(loaded.predict(points, anchor)['point_camera_m'],
                               anchor + expected.detach().numpy()[0] * NORMAL_SCALE_M, atol=1e-7)
    report = dict(dataset=str(args.dataset.resolve()), seed=args.seed,
                  counts={key: len(rows) for key, rows in parts.items()}, best_epoch=best_epoch,
                  validation_mean_mm=best_value, baseline='training median offset from group centroid',
                  baseline_test=baseline, candidate_test=testing, passed_quality_gate=passed,
                  previous_model_test=previous, previous_model_sha256=previous_hash,
                  baseline_scene_refinement=saved is not None and saved.refinement is not None,
                  deployment_block=blocked,
                  model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  sample_sha256={key: [hashlib.sha256(row['id'].encode()).hexdigest() for row in rows]
                                 for key, rows in parts.items()},
                  reference='successful geometric fit',
                  limitations=['Repeated views of the same fruit may occur across acquisition windows.',
                               'Partial-group evaluation uses synthetic mask occlusion.',
                               'Physical grasp accuracy requires independent measurements.'])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    if blocked:
        print('Candidate saved but not deployed:', blocked)
    elif passed and not args.no_deploy:
        current_hash = (hashlib.sha256(args.deploy_path.read_bytes()).hexdigest()
                        if args.deploy_path.is_file() else None)
        if current_hash != previous_hash:
            raise RuntimeError('Deployed group model changed during training')
        deployment = deploy_checkpoint(path, args.deploy_path, args.output / 'previous_deployed.json')
        (args.output / 'deployment.json').write_text(json.dumps(deployment, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'sample_sha256'}, indent=2))


if __name__ == '__main__':
    main()
