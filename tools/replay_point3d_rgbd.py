#!/usr/bin/env python3
"""Read-only historical 3D shadow replay; never drives robot or trains model."""
import argparse
import os
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_arm_stem_learning.point3d import PointCloudRegressor,make_points
from fast_arm_stem_learning.npu_features import NPUPrototypeEncoder
from replay_historical_rgbd import DEFAULT,select_record


def replay(root,checkpoint,backend):
    model=PointCloudRegressor(checkpoint,use_npu=(backend=='npu'))
    npu_path = Path(os.environ.get('FAST_ARM_NPU_MODEL', ROOT / 'models/best_with_ai_label_416.rknn')).expanduser()
    encoder = NPUPrototypeEncoder(npu_path) if backend == 'npu' else None
    rows=defaultdict(lambda:dict(frames=0,unique_group=0,inputs=0,predictions=0,reasons=defaultdict(int),times=[]))
    try:
        for arm in (1,2):
            for path in sorted((root/f'arm{arm}'/'snapshots').glob('*.npz')):
                try:
                    with np.load(path,allow_pickle=False) as d:
                        status=json.loads(str(d['status']))
                        if status.get('stage')!='stem':continue
                        row=rows[(arm,'ready' if status.get('valid') is True else 'fit_failed')];row['frames']+=1
                        rgb,depth,labels=d['rgb'],d['depth'],d['labels'];scale=float(d['scale'])
                        info=NS(k=d['k'].tolist(),d=d['d'].tolist(),distortion_model=str(d['distortion_model']))
                        target=json.loads(str(d['target']))
                        record,reason=select_record(labels,depth,scale,info,status,target)
                        if record is None:
                            row['reasons'][reason or 'no_group']+=1;continue
                        row['unique_group']+=1
                        gid,fid=int(record['group_id']),int(record['fruit_id'])
                        ys,xs=np.nonzero((labels[1]==gid)|(labels[0]==fid))
                        if not len(xs):row['reasons']['empty_group']+=1;continue
                        h,w=depth.shape;x0,y0=max(0,int(xs.min())-8),max(0,int(ys.min())-8)
                        x1,y1=min(w,int(xs.max())+9),min(h,int(ys.max())+9)
                        if x1-x0>320 or y1-y0>320:row['reasons']['roi_too_large']+=1;continue
                        inputs=(rgb[y0:y1,x0:x1],depth[y0:y1,x0:x1],labels[:,y0:y1,x0:x1],fid,gid,scale,[x0,y0,x1,y1])
                        sample=dict(fruit_point_camera_m=record['fruit']['point_m'],camera_k=info.k,camera_d=info.d,distortion_model=info.distortion_model)
                        start=time.perf_counter(); features=encoder.extract(inputs[0]) if encoder else None
                        points=make_points(sample,inputs,npu_features=features)
                        if points is None:row['reasons']['no_fruit_or_points']+=1;continue
                        row['inputs']+=1; prediction=model.predict(arm,*points)
                        row['times'].append((time.perf_counter()-start)*1000)
                        if prediction is None:row['reasons']['model_not_ready']+=1;continue
                        if prediction['authorized_for_motion'] is not False:raise ValueError('motion unexpectedly authorized')
                        row['predictions']+=1
                except Exception as exc:
                    row=rows[(arm,'read_or_processing_error')];row['frames']+=1
                    row['reasons'][f'{type(exc).__name__}: {exc}']+=1
    finally:
        if encoder is not None:encoder.close()
    out=dict(backend=backend,checkpoint=str(checkpoint),groups={},caveat='Read-only historical frames; no independent 3D ground truth or harvest success; repeated frames can be the same fruit.')
    for (arm,stage),row in sorted(rows.items()):
        times=row.pop('times');row['reasons']=dict(row['reasons'])
        row['compute_ms']=None if not times else dict(count=len(times),p50=round(float(np.median(times)),2),p95=round(float(np.percentile(times,95)),2))
        out['groups'][f'arm{arm}_{stage}']=row
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--snapshot-root',type=Path,default=DEFAULT)
    parser.add_argument('--backend',choices=('cpu','npu'),default='cpu');parser.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(replay(args.snapshot_root,args.checkpoint,args.backend),indent=2,ensure_ascii=False))
