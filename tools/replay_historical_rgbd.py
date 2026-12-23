#!/usr/bin/env python3
"""Read-only replay of recorded RGB-D snapshots, no hardware or training.

The recorded geometry is not independent ground truth. Prediction is diagnostic
only; this tool never authorizes or publishes robot motion.
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fast_arm_stem_learning.spatial import make_tensor, SpatialHeatmap
from fast_arm_fruit_perception.instance_masks import FrameMasks
from fast_arm_fruit_perception.target_stages import process_target_stage
from fast_arm_fruit_perception.group_association import fruit_groups, select_group

DEFAULT = ROOT / 'results/validation/camera_retest/20261109_164429'

def select_record(labels, depth, scale, info, status, target):
    """Re-run production fruit/group association on the same recorded frame."""
    masks = FrameMasks(tuple(labels[i] != 0 for i in range(3)), labels)
    stamp = status.get('stamp') or {}
    sec, nanosec = int(stamp.get('sec',0)), int(stamp.get('nanosec',0))
    image = NS(header=NS(frame_id=status['frame_id'],stamp=NS(sec=sec,nanosec=nanosec)))
    stamp_ns = sec*1_000_000_000+nanosec
    clock = NS(now=lambda:NS(nanoseconds=stamp_ns))
    fruits,_ = process_target_stage('fruit',masks,depth,scale,info,image,
        status.get('request_id',0),clock,1.,.05,.5,components=masks.components_cache)
    records,reason=fruit_groups(masks,fruits)
    if not records:
        return None,reason or 'no_unique_group'
    return select_group(records,target,info,masks,.025,depth=depth,depth_scale=scale)

def crop_frame(rgb,depth,labels,record,status):
    group_id,fruit_id=int(record['group_id']),int(record['fruit_id'])
    required=(labels[1]==group_id)|(labels[0]==fruit_id)
    candidates=status.get('candidates') or []
    if status.get('valid') is True and len(candidates)==1:
        c=candidates[0]
        if (c.get('group_association_verified') is not True
                or c.get('group_component') != group_id or c.get('fruit_component') != fruit_id):
            return None,'recorded_association_mismatch'
        stem_id=c.get('component')
        if type(stem_id) is not int or not 0<stem_id<65535:
            return None,'missing_stem_instance'
        # Use the same fruit/group-only crop for success and failure.
    ys,xs=np.nonzero(required)
    if not len(xs): return None,'empty_group'
    h,w=depth.shape
    x0,y0=max(0,int(xs.min())-8),max(0,int(ys.min())-8)
    x1,y1=min(w,int(xs.max())+9),min(h,int(ys.max())+9)
    if x1-x0>320 or y1-y0>320:
        return None,'roi_exceeds_320'
    return (rgb[y0:y1,x0:x1],depth[y0:y1,x0:x1],labels[:,y0:y1,x0:x1],fruit_id,group_id),None

def quantiles(values):
    if not values: return None
    return dict(count=len(values),p50_ms=round(float(np.percentile(values,50)),3),
                p95_ms=round(float(np.percentile(values,95)),3),max_ms=round(max(values),3))

def replay(snapshot_root,checkpoint,benchmark_untrained=False):
    if not snapshot_root.is_dir():
        raise FileNotFoundError(f'snapshot root does not exist: {snapshot_root}')
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f'checkpoint does not exist: {checkpoint}')
    # Constructing without a checkpoint is deliberately a cold-start test.
    # update() is never called; original images, data and checkpoint stay untouched.
    model=SpatialHeatmap(checkpoint or Path('/nonexistent/no-spatial-checkpoint.json'),min_samples=5)
    rows=defaultdict(lambda:dict(frames=0,unique_group=0,tensor_ok=0,
        prediction_count=0,reasons=defaultdict(int),association_ms=[],tensor_ms=[],predict_ms=[],random_forward_ms=[]))
    for arm in (1,2):
        for path in sorted((snapshot_root/f'arm{arm}'/'snapshots').glob('*.npz')):
            try:
                data = np.load(path,allow_pickle=False)
                status=json.loads(str(data['status']))
            except Exception as exc:
                row=rows[(arm,'read_error')]; row['frames']+=1
                row['reasons'][f'error:{type(exc).__name__}:{exc}']+=1
                continue
            with data:
                if status.get('stage')!='stem': continue
                state='ready' if status.get('valid') is True else 'fit_failed'
                row=rows[(arm,state)]; row['frames']+=1
                rgb,depth,labels=data['rgb'],data['depth'],data['labels']
                info=NS(k=data['k'].tolist(),d=data['d'].tolist(),distortion_model=str(data['distortion_model']))
                target=json.loads(str(data['target']))
                scale=float(data['scale'])
                try:
                    t=time.perf_counter()
                    record,reason=select_record(labels,depth,scale,info,status,target)
                    row['association_ms'].append(1000*(time.perf_counter()-t))
                    if record is None:
                        row['reasons'][reason or 'no_record']+=1
                        continue
                    row['unique_group']+=1
                    crop,reason=crop_frame(rgb,depth,labels,record,status)
                    if crop is None:
                        row['reasons'][reason]+=1
                        continue
                    im,z,labs,fruit,group=crop
                    t=time.perf_counter()
                    tensor=make_tensor(im,z,labs,fruit,group,scale)
                    row['tensor_ms'].append(1000*(time.perf_counter()-t))
                    row['tensor_ok']+=1
                    if benchmark_untrained:
                        # Timing only: deterministic initial weights, no updates and no valid prediction.
                        random_weights=model._initial(str(arm))
                        t=time.perf_counter()
                        model._forward(random_weights,tensor)
                        row['random_forward_ms'].append(1000*(time.perf_counter()-t))
                    t=time.perf_counter()
                    result=model.predict(arm,tensor)
                    elapsed=1000*(time.perf_counter()-t)
                    if result is not None:
                        row['predict_ms'].append(elapsed)
                        row['prediction_count']+=1
                        if result.get('authorized_for_motion') is not False:
                            raise ValueError('prediction unexpectedly authorizes motion')
                    else:
                        row['reasons']['cold_model_no_prediction']+=1
                except Exception as exc:
                    row['reasons'][f'error:{type(exc).__name__}:{exc}']+=1
    output=dict(source=str(snapshot_root),checkpoint=str(checkpoint) if checkpoint else None,
        random_forward_benchmark=bool(benchmark_untrained),
        caveats=['Read-only replay: no image or controller execution was triggered.',
                 'No held-out frame was used for model training.',
                 'Historical geometry is not independent ground truth; accuracy and picking success cannot be measured.',
                 'Repeated frames may belong to the same fruit; they are not independent test cases.',
                 'Cold checkpoint produces no prediction; random-forward timing, when requested, measures computation only.'],groups={})
    for (arm,state),row in sorted(rows.items()):
        result={k:v for k,v in row.items() if not k.endswith('_ms') and k!='reasons'}
        result['reasons']=dict(row['reasons'])
        for key in ('association_ms','tensor_ms','predict_ms','random_forward_ms'):
            result[key]=quantiles(row[key])
        output['groups'][f'arm{arm}_{state}']=result
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot-root',type=Path,default=DEFAULT)
    parser.add_argument('--checkpoint',type=Path,help='Existing, pre-trained checkpoint; read only')
    parser.add_argument('--output',type=Path,help='Optional new report file; refuses to overwrite')
    parser.add_argument('--benchmark-untrained',action='store_true',help='Time random-weight forward computation only; not a prediction')
    args=parser.parse_args()
    report=replay(args.snapshot_root,args.checkpoint,args.benchmark_untrained)
    text=json.dumps(report,indent=2,ensure_ascii=False)
    if args.output:
        with args.output.open('x',encoding='utf8') as f: f.write(text+'\n')
    print(text)

if __name__=='__main__': main()
