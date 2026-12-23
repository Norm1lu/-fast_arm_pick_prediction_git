#!/usr/bin/env python3
"""Append samples and fine-tune the deployed shared camera-frame model."""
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

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.deployment import deploy_checkpoint
from fast_arm_stem_learning.leaf_augmentation import augment, load_donors
from fast_arm_stem_learning.point3d import PointCloudRegressor, fitted_xyz, make_points
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.training_dataset import sync_dataset, record_run
from consolidate_training import DEFAULT_DATASET, DEFAULT_MANIFEST, DEFAULT_CHECKPOINT
from train_batch import SharedModel, metrics


def load_data(path):
    result = {'train': [], 'val': [], 'test': []}
    con = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)
    try:
        for ident, arm, stamp, raw, split in con.execute(
                'SELECT sample_id,arm,captured_ns,payload,split FROM samples ORDER BY captured_ns,sample_id'):
            sample = json.loads(raw); inputs = unpack_spatial(sample)
            if inputs is None: raise ValueError(f'Invalid curated input: {ident}')
            target = fitted_xyz(sample, inputs[-1]); values = make_points(sample, inputs)
            if target is None or values is None: raise ValueError(f'Invalid curated label: {ident}')
            result[split].append(dict(id=ident, arm=arm, stamp=stamp, sample=sample, inputs=inputs,
                                      x=values[0], anchor=values[1], target=target))
    finally:
        con.close()
    return result


def from_checkpoint(path):
    # Only copy the encoder into this legacy trainer. Evaluate the complete
    # deployed predictor separately, including any frozen scene correction.
    state = PointCloudRegressor(path).state
    if state['arms'].get('1') != state['arms'].get('2') or not state['arms'].get('1'):
        raise ValueError('A single shared camera model is required')
    p = state['arms']['1']; model = SharedModel()
    with torch.no_grad():
        model.first.weight.copy_(torch.tensor(p['w1']).T); model.first.bias.copy_(torch.tensor(p['b1']))
        model.last.weight.copy_(torch.tensor(p['w2']).T); model.last.bias.copy_(torch.tensor(p['b2']))
    return model, p


def deployment_block(previous, candidate):
    if (previous is not None and previous.refinement is not None
            and candidate.refinement is None):
        return ('Candidate lacks the deployed scene refinement. '
                'Use tools/train_scene_batch.py to update the complete model.')
    return None


def evaluate(model, rows, augmented=False):
    errors = {'all': [], '1': [], '2': []}
    runtime = isinstance(model, PointCloudRegressor)
    if not runtime:
        model.eval()
    with torch.no_grad():
        for r in rows:
            for x in (r['leaf_variants'] if augmented else [r['x']]):
                if runtime:
                    prediction = model.predict(r['arm'], x, r['anchor'])
                    if prediction is None:
                        raise ValueError(f"No valid camera-frame prediction for {r['id']}")
                    p = np.asarray(prediction['point_camera_m'])
                else:
                    p = model(torch.from_numpy(x)).numpy() * .12 + r['anchor']
                e = float(np.linalg.norm(p-r['target'])*1000)
                errors['all'].append(e); errors[str(r['arm'])].append(e)
    return {k: metrics(v) for k,v in errors.items()}


def score(model, rows):
    clean, aug = evaluate(model, rows), evaluate(model, rows, True)
    if any(clean[a] is None or aug[a] is None for a in ('1','2')):
        raise ValueError('Both cameras need validation data and occlusion variants')
    return sum((2*clean[a]['mean_mm']+aug[a]['mean_mm'])/3 for a in ('1','2'))/2


def train(model, rows, validation, seed, epochs):
    torch.manual_seed(seed); rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=.001)
    best, best_epoch, best_score = None, 0, float('inf')
    for epoch in range(1, epochs+1):
        model.train(); order=list(rows); rng.shuffle(order)
        for r in order:
            x = rng.choice(r['leaf_variants']) if r['leaf_variants'] and rng.random() < .5 else r['x']
            target = torch.tensor((r['target']-r['anchor'])/.12, dtype=torch.float32)
            optimizer.zero_grad(); loss = torch.nn.functional.smooth_l1_loss(model(torch.from_numpy(x)), target, beta=.05)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        value=score(model, validation)
        if value < best_score-1e-6:
            best_score, best_epoch = value, epoch
            best={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch % 10 == 0: print(f'epoch {epoch}: validation={value:.3f} mm; best={best_score:.3f} mm',flush=True)
        if epoch-best_epoch >= 20: break
    model.load_state_dict(best)
    return dict(best_epoch=best_epoch, validation_score_mm=best_score)


def checkpoint(model, training, old):
    seen = list(dict.fromkeys(old.get('seen', []) + [hashlib.sha256(r['id'].encode()).hexdigest() for r in training]))[-4096:]
    p = dict(w1=model.first.weight.detach().numpy().T.tolist(), b1=model.first.bias.detach().numpy().tolist(),
             w2=model.last.weight.detach().numpy().T.tolist(), b2=model.last.bias.detach().numpy().tolist(),
             count=len(training), seen=seen)
    return dict(schema='fruit_relative_pointnet_xyz_v1_cpu', channels=14, hidden=24, version=0, arms={'1':p,'2':p})


def acceptable(old, new):
    for kind in ('clean', 'synthetic'):
        for camera in ('all','1','2'):
            if old[kind][camera] is None or new[kind][camera] is None:
                return False
            for key in ('mean_mm','p90_mm'):
                current, proposed = old[kind][camera][key], new[kind][camera][key]
                if not np.isfinite(current) or not np.isfinite(proposed) or proposed > current:
                    return False
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('~/fast_arm_data/stem_learning').expanduser())
    p.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--deploy-path',type=Path,default=DEFAULT_CHECKPOINT)
    p.add_argument('--epochs',type=int,default=150);p.add_argument('--seed',type=int,default=3817)
    p.add_argument('--train-variants',type=int,default=16,help='Leaf-shaped occlusions per training frame')
    p.add_argument('--no-deploy',action='store_true',help='Generate candidate and report without replacing the current model')
    args=p.parse_args()
    if not 1 <= args.epochs <= 1000: p.error('epochs must be between 1 and 1000')
    if not 1 <= args.train_variants <= 64: p.error('train-variants must be between 1 and 64')
    dataset=args.dataset.expanduser().resolve();source=args.data.expanduser().resolve()/'samples.sqlite3'
    deploy=args.deploy_path.expanduser().resolve();out=args.output.expanduser().resolve()
    if out.exists(): p.error('output directory already exists')
    if not deploy.is_file(): p.error('current shared model does not exist')
    lock_path=source.parent/'.learner.lock'
    if not lock_path.exists(): p.error('recorder lock file missing; verify data directory')
    torch.set_num_threads(1)
    with lock_path.open('r') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: p.error('The sample recorder is running; stop picking before batch training')
        sync=sync_dataset(dataset,[source],DEFAULT_MANIFEST,deploy,source_locked=True)
        parts=load_data(dataset)
        if any(sum(r['arm']==a for r in parts[k]) < 5 for k in parts for a in (1,2)):
            p.error('Need at least five curated samples per camera in each split')
        baseline_hash = hashlib.sha256(deploy.read_bytes()).hexdigest()
        baseline = PointCloudRegressor(deploy)
        model,old = from_checkpoint(deploy)
        if hashlib.sha256(deploy.read_bytes()).hexdigest() != baseline_hash:
            raise RuntimeError('Deployed checkpoint changed while loading the baseline')
        donors=load_donors(dataset);generation={}
        for i,key in enumerate(('train','val','test')):
            generation[key]=augment(parts[key],donors,args.train_variants if key=='train' else 3,args.seed+i)
            print('augmentation',key,generation[key],flush=True)
        if any(generation[k]['variants']==0 for k in parts): raise ValueError('No occlusion variants generated')
        summary=train(model,parts['train'],parts['val'],args.seed,args.epochs)
        original={k:evaluate(baseline,parts['test'],k=='synthetic') for k in ('clean','synthetic')}
        out.mkdir(parents=True,exist_ok=False);candidate_path=out/'point3d_shared_cpu.json'
        candidate_path.write_text(json.dumps(checkpoint(model,parts['train'],old),separators=(',',':'))+'\n')
        loaded = PointCloudRegressor(candidate_path)
        candidate={k:evaluate(loaded,parts['test'],k=='synthetic') for k in ('clean','synthetic')}
        blocked = deployment_block(baseline, loaded)
        report=dict(dataset=str(dataset),sync=sync,counts={k:len(v) for k,v in parts.items()},
                    augmentation_method='photo_depth_sepal_v2_rotation_90_scale_0.8_1.2',
                    augmentation_seed=args.seed, train_variants_per_sample=args.train_variants,
                    generation=generation,training=summary,baseline_sha256=baseline_hash,
                    baseline_scene_refinement=baseline.refinement is not None, deployment_block=blocked,
                    baseline_test=original,candidate_test=candidate,passed_quality_gate=acceptable(original,candidate),
                    caveats=['Weak reference labels from successful geometric fits, not independently measured truth.',
                             'Repeated views and fruit identity may cross acquisition windows.',
                             'Artificial-fruit sepal donors, approximate segmentation; not validated real leaves.',
                             'Synthetic evaluation uses shapes also used for training.',
                             'The existing model weights are continued; optimizer state is not preserved.'])
        (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
        record_run(dataset, report, {k:[r['id'] for r in v] for k,v in parts.items()})
        if blocked:
            print('Candidate saved but not deployed:', blocked)
        elif not args.no_deploy and report['passed_quality_gate']:
            if hashlib.sha256(deploy.read_bytes()).hexdigest()!=report['baseline_sha256']:
                raise RuntimeError('Deployed checkpoint changed during training; refusing to overwrite it')
            deployment=deploy_checkpoint(candidate_path,deploy,out/'previous_deployed.json')
            (out/'deployment.json').write_text(json.dumps(deployment,indent=2,ensure_ascii=False)+'\n')
            print('Deployed:',deployment['sha256'])
        else:
            print('Candidate saved but not deployed:', 'no-deploy requested' if args.no_deploy else 'test quality gate failed')
        print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
