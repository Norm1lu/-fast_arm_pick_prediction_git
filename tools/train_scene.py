#!/usr/bin/env python3
"""Compare frozen PointNet residuals, selecting only on camera and simulator validation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast_arm_stem_learning.scene_refinement import VERSION, LIMIT_M, SceneRefinement

# Relative mass per condition, divided equally between camera streams.
MASS = dict(clean=.33, hidden=.12, partial=.06, tilt=.13, fruit=.10,
            stem=.08, leaf=.08, mixed=.10, sim=.18)
FILENAMES = {'fruit': 'stem_shared_candidate_20261117.json', 'group': 'group_point3d.json'}


def load(path, branch):
    with np.load(path/(branch+'.npz'), allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def metrics(err):
    return dict(n=len(err), mean=float(err.mean()), median=float(np.median(err)),
                p90=float(np.percentile(err, 90)), p95=float(np.percentile(err, 95)),
                max=float(err.max()), over10=int((err > 10).sum()), over20=int((err > 20).sum()))


def report(d, split, pred):
    error = 1000*np.linalg.norm(pred-d['target'], axis=1)
    result = {}
    for name in MASS:
        mask = (d['split']==split) & (d['kind']==name)
        if not mask.any():
            continue
        result[name] = {}
        for arm in (1, 2, 0):
            subset = mask & ((d['arm']==arm) if arm else True)
            e = error[subset]
            z = pred[subset, 2]
            valid = np.isfinite(e) & (z >= .05) & (z <= 1.5)
            if not valid.any():
                raise ValueError(f'No predictions for {name}, arm {arm}')
            result[name][str(arm) if arm else 'all'] = dict(
                metrics(e[valid]), unavailable=int((~valid).sum()), attempted=len(e))
    return result


def weights(d, sim_mass, augmented=True):
    w = np.zeros(len(d['arm']), np.float32)
    # Downweight multiple labels for the same frame, preserving total mass.
    for name, mass in MASS.items():
        if name=='sim':
            mass = sim_mass
        elif not augmented and name!='clean':
            continue
        for arm in (1, 2):
            idx = np.flatnonzero((d['kind']==name) & (d['arm']==arm))
            if len(idx):
                _, inv, count = np.unique(d['stamp'][idx], return_inverse=True, return_counts=True)
                w[idx] = mass / (len(count)*count[inv])
    return w / w.sum()


def subset(d, select):
    return {k: v[select] for k,v in d.items()}


def network(n):
    net = nn.Sequential(nn.Linear(n,96), nn.ReLU(), nn.Linear(96,48), nn.ReLU(),
                        nn.Linear(48,3), nn.Tanh())
    nn.init.zeros_(net[4].weight)
    nn.init.zeros_(net[4].bias)
    return net


def train(train_rows, val, branch, name, sim_mass, augmented, seed, epochs, start=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_w = weights(train_rows, sim_mass, augmented)
    keep = train_w>0
    train_w = train_w[keep]
    train_w *= len(train_w)/train_w.sum()
    tr = subset(train_rows, keep)
    val_w = weights(val, MASS['sim'])
    mean = tr['features'].mean(0) if start is None else np.array(start['mean'], np.float32)
    scale = np.maximum(tr['features'].std(0), .001) if start is None else np.array(start['scale'], np.float32)
    def tensors(rows):
        x = np.clip((rows['features']-mean)/scale, -5., 5.)
        return torch.from_numpy(x), torch.tensor((rows['target']-rows['p'])*1000, dtype=torch.float32)
    x,y = tensors(tr)
    vx,vy = tensors(val)
    net = network(x.shape[1])
    if start is not None:
        with torch.no_grad():
            for i, layer in enumerate(net[::2]):
                layer.weight.copy_(torch.tensor(start['w'+str(i)]).T)
                layer.bias.copy_(torch.tensor(start['b'+str(i)]))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0007 if start is None else .00015, weight_decay=.003)
    wt = torch.from_numpy(train_w)
    def score():
        with torch.no_grad():
            err = torch.linalg.vector_norm(net(vx)*(1000*LIMIT_M)-vy, dim=1).numpy()
        # Penalise large misses as well as mean distance, but prevent a single
        # background depth in a near-empty crop dominating model selection.
        return float(val_w @ (np.minimum(err, 40.) + .5*np.clip(err-5.,0.,15.)))
    best, chosen, history = score(), 0, []
    saved = {k:v.clone() for k,v in net.state_dict().items()}
    patience = 9
    for epoch in range(1, epochs+1):
        order = torch.from_numpy(rng.permutation(len(x)))
        for idx in order.split(384):
            residual = net(x[idx])*(1000*LIMIT_M)-y[idx]
            loss = (torch.sqrt(torch.sum(residual**2, dim=1)+1.)*wt[idx]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            optimizer.step()
        value = score()
        history.append(value)
        if value < best - .003:
            best, chosen = value, epoch
            saved = {k:v.clone() for k,v in net.state_dict().items()}
        if epoch-chosen >= patience:
            break
    net.load_state_dict(saved)
    with torch.no_grad():
        val_pred = val['p']+net(vx).numpy()*LIMIT_M
    state = dict(schema=VERSION, branch=branch, mean=mean.tolist(), scale=scale.tolist())
    for i, layer in enumerate(net[::2]):
        state[f'w{i}'] = layer.weight.detach().numpy().T.tolist()
        state[f'b{i}'] = layer.bias.detach().numpy().tolist()
    trial = dict(name=name, validation_score=best, epoch=chosen, epochs_run=epoch, history=history,
                 validation=report(val, 'val', val_pred), seed=seed, sim_mass=sim_mass, n=len(x))
    print(branch, name, len(x), 'best', round(best,4), 'epoch',chosen,'of',epoch,
          'validation means', {k: round(v['all']['mean'],3) for k,v in trial['validation'].items()},flush=True)
    return trial,state


def predict(d, state):
    if state is None:
        return d['p']
    net = network(d['features'].shape[1])
    with torch.no_grad():
        for i, layer in enumerate(net[::2]):
            layer.weight.copy_(torch.tensor(state['w'+str(i)]).T)
            layer.bias.copy_(torch.tensor(state['b'+str(i)]))
        x = (d['features']-np.array(state['mean'],np.float32))/np.array(state['scale'],np.float32)
        return d['p'] + LIMIT_M*net(torch.from_numpy(np.clip(x,-5.,5.))).numpy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('real','sim','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--branch', choices=FILENAMES, required=True)
    parser.add_argument('--epochs',type=int,default=70)
    args=parser.parse_args()
    if not 1 <= args.epochs <= 1000:
        parser.error('Choose 1..1000 epochs')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    branch=args.branch
    args.output.mkdir(exist_ok=False,parents=True)
    real,sim=[load(p,branch) for p in (args.real,args.sim)]
    meta,second=[json.loads((p/'manifest.json').read_text())['branches'][branch] for p in (args.real,args.sim)]
    encoder=Path(meta['encoder'])
    if (meta['sha256']!=second['sha256'] or meta['baseline_sha256']!=second['baseline_sha256']
            or meta['sha256']!=hashlib.sha256(encoder.read_bytes()).hexdigest()):
        raise ValueError('Inconsistent model identity')
    d={k:np.concatenate([real[k],sim[k]]) for k in real}
    for source in (real, sim):
        ids = (list(zip(source['arm'],source['stamp'])) if source is real else source['stamp'])
        sets=[{i for i,split in zip(ids,source['split']) if split == key} for key in ('train','val','test')]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
            raise ValueError('Frame leakage')
    tr,val=[subset(d,d['split']==key) for key in ('train','val')]
    base=np.linalg.norm(val['target']-val['p'],axis=1)*1000
    best=float(weights(val,MASS['sim'])@(np.minimum(base,40.)+.5*np.clip(base-5.,0.,15.)))
    trials=[dict(name='frozen', validation_score=best, validation=report(val,'val',val['p']))]
    selected, state = 'frozen', None
    result=json.loads(encoder.read_text())
    previous = result.pop('scene_refinement', None)
    if previous is not None:
        SceneRefinement(previous, group=branch=='group')
        initial = predict(val, previous)
        err = np.linalg.norm(val['target']-initial,axis=1)*1000
        best = float(weights(val,MASS['sim'])@(np.minimum(err,40.)+.5*np.clip(err-5.,0.,15.)))
        selected, state = 'continued', previous
        trials.append(dict(name=selected, validation_score=best, sim_mass=MASS['sim'],
                           validation=report(val,'val',initial)))
    for i,(name, sim_mass, augmented) in enumerate([
            ('recorded_only',0.,False),('occlusions',0.,True),('blend_light',.045,True),
            ('blend',.18,True),('blend_heavy',.4,True)]):
        trial, candidate = train(tr,val,branch,name,sim_mass,augmented,4567,args.epochs)
        trials.append(trial)
        if trial['validation_score'] < best-.003:
            best,selected,state=trial['validation_score'],name,candidate
    for i in range(3):
        if state is None:
            break
        winning=next(item for item in trials if item['name']==selected)
        name='polish_'+str(i+1)
        trial,candidate=train(tr,val,branch,name,winning['sim_mass'],True,4580+i,args.epochs,start=state)
        trials.append(trial)
        if trial['validation_score']>=best-.003:
            break
        best,selected,state=trial['validation_score'],name,candidate
    if state is not None:
        SceneRefinement(state, group=branch=='group')
        result['scene_refinement']=state
    path=args.output/FILENAMES[branch]
    path.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    testing=subset(d,d['split']=='test')
    # The old predictions were computed by the NumPy runtime. Reuse those
    # exact values when validation kept the deployed checkpoint unchanged.
    pred = (testing['old'].copy() if selected == 'continued'
            and meta['sha256'] == meta['baseline_sha256'] else predict(testing,state))
    testing.pop('features')
    np.savez(args.output/'heldout.npz',**testing,pred=pred)
    reports={name:report(testing,'test',p) for name,p in
             [('installed',testing['old']),('encoder',testing['p']),('candidate',pred)]}
    violations=[]
    for kind,current in reports['candidate'].items():
        for arm in ('1','2','all'):
            for metric in ('mean','p90','unavailable'):
                if current[arm][metric]>reports['installed'][kind][arm].get(metric,0):
                    violations.append([kind,arm,metric])
    out=dict(branch=branch,selected=selected,validation=trials,testing=reports,
             baseline_sha256=meta['baseline_sha256'], encoder_sha256=meta['sha256'],
             sha256=hashlib.sha256(path.read_bytes()).hexdigest(),violations=violations,
             counts=Counter(d['split']),seconds=time.monotonic()-started)
    (args.output/'report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('FINISHED',branch,selected,'vs installed violations',violations,flush=True)


if __name__ == '__main__':
    main()
