"""Occlusion-trained point-cloud regressor for diagnostic XYZ, never motion."""
import copy
from pathlib import Path
import threading
import numpy as np
from .scorer import OnlineScorer, MAX_SEEN
from .spatial_data import weak_target

MAX_POINTS = 768
NORMAL_SCALE_M = .12
BASE_CHANNELS = 14
NPU_CHANNELS = 4
SCHEMA = 'fruit_relative_pointnet_xyz_v1'


def _xyz(value):
    try:
        xyz=np.asarray(value,dtype=np.float64)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or not .05<=xyz[2]<=1.5:
            return None
        return xyz
    except (TypeError,ValueError):
        return None


def fruit_anchor(sample):
    """The same measured fruit reference is used on fitted and failed frames."""
    anchor=_xyz(sample.get('fruit_point_camera_m'))
    if anchor is not None:
        return anchor
    candidate=sample.get('candidate') or {}
    if sample.get('stage')=='stem':
        return _xyz(candidate.get('association_fruit_point_m'))
    return _xyz(candidate.get('fruit_point_m'))


def fitted_xyz(sample,roi):
    """A qualified geometric 3D fit is a weak label, not a grasp outcome."""
    if weak_target(sample,roi) is None:
        return None
    if sample.get('stage')=='stem':
        return _xyz((sample.get('candidate') or {}).get('point_m'))
    return _xyz((sample.get('fitted_stem') or {}).get('point_camera_m'))


def _deproject(u,v,z,sample):
    import cv2
    k=np.asarray(sample['camera_k'],dtype=np.float64).reshape(3,3)
    d=np.asarray(sample.get('camera_d',[]),dtype=np.float64)
    if not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0 or not np.isfinite(d).all():
        raise ValueError('invalid camera calibration')
    uv=np.column_stack((u,v)).astype(np.float32).reshape(-1,1,2)
    if not d.size or not np.any(d):
        xy=uv[:,0].copy(); xy[:,0]=(xy[:,0]-k[0,2])/k[0,0]; xy[:,1]=(xy[:,1]-k[1,2])/k[1,1]
    elif sample.get('distortion_model') in ('plumb_bob','rational_polynomial'):
        xy=cv2.undistortPoints(uv,k,d).reshape(-1,2)
    elif sample.get('distortion_model')=='equidistant':
        xy=cv2.fisheye.undistortPoints(uv,k,d).reshape(-1,2)
    else:
        raise ValueError('unsupported distortion model')
    return np.column_stack((xy[:,0]*z,xy[:,1]*z,z)).astype(np.float32)


def _subset(indices,limit):
    if len(indices)<=limit:
        return indices
    return indices[np.linspace(0,len(indices)-1,limit,dtype=np.int64)]


def occlusion_bounds(inputs,seed):
    """Label-independent dropout rectangle shared by point cloud and NPU image."""
    rgb,depth,labels,fruit_id,group_id,scale,roi=inputs
    h,w=depth.shape
    z=depth.astype(np.float32)*float(scale)
    fruit=(labels[0]==fruit_id); group=(labels[1]==group_id)
    stem=(labels[2]>0)&(labels[2]<65535)&group
    valid=np.isfinite(z)&(z>=.05)&(z<=1.5)&(fruit|group)
    rng=np.random.default_rng(int(seed))
    candidates=np.flatnonzero(stem & valid)
    if len(candidates):
        cy,cx=divmod(int(candidates[int(rng.integers(len(candidates)))]),w)
    else:
        cy,cx=int(rng.integers(h)),int(rng.integers(w))
    rx=max(1,int(w*rng.uniform(.08,.22))); ry=max(1,int(h*rng.uniform(.08,.22)))
    return max(0,cx-rx),max(0,cy-ry),min(w,cx+rx+1),min(h,cy+ry+1)


def occluded_rgb(inputs,seed):
    """Synthetic missing patch, not a photorealistic leaf."""
    image=np.array(inputs[0],copy=True)
    x0,y0,x1,y1=occlusion_bounds(inputs,seed)
    image[y0:y1,x0:x1]=0
    return image


def make_points(sample,inputs,npu_features=None,occlusion_seed=None):
    """Return visible context point cloud with XYZ relative to fruit, masks and RGB.

    Missing depth is omitted, not guessed. Optional synthetic occlusion removes a
    rectangular region independent of the label and is used only while training.
    """
    rgb,depth,labels,fruit_id,group_id,scale,roi=inputs
    anchor=fruit_anchor(sample)
    if anchor is None:
        return None
    h,w=depth.shape
    z=depth.astype(np.float32)*float(scale)
    fruit=(labels[0]==fruit_id); group=(labels[1]==group_id)
    stem=(labels[2]>0)&(labels[2]<65535)&group
    valid=np.isfinite(z)&(z>=.05)&(z<=1.5)&(fruit|group)
    if occlusion_seed is not None:
        x0,y0,x1,y1=occlusion_bounds(inputs,occlusion_seed)
        valid[y0:y1,x0:x1]=False
    fruit_ix=np.flatnonzero(valid&fruit)
    stem_ix=np.flatnonzero(valid&stem&~fruit)
    other_ix=np.flatnonzero(valid&~fruit&~stem)
    chosen=np.concatenate((_subset(fruit_ix,MAX_POINTS//4),_subset(stem_ix,MAX_POINTS//4),
                           _subset(other_ix,MAX_POINTS//2)))
    if len(chosen)<24:
        return None
    ys,xs=np.divmod(chosen,w)
    xyz=_deproject(xs+roi[0],ys+roi[1],z[ys,xs],sample)
    xyz_rel=np.clip((xyz-anchor)/NORMAL_SCALE_M,-2,2).astype(np.float32)
    rgb_feat=rgb[ys,xs].astype(np.float32)/127.5-1
    masks=np.column_stack((fruit[ys,xs],group[ys,xs],stem[ys,xs])).astype(np.float32)
    uv=np.column_stack((2*xs/max(1,w-1)-1,2*ys/max(1,h-1)-1)).astype(np.float32)
    anchor_feat=np.tile(np.clip(anchor/np.array([.5,.5,1.]),-2,2),(len(chosen),1)).astype(np.float32)
    features=np.concatenate((xyz_rel,rgb_feat,masks,uv,anchor_feat),axis=1)
    if npu_features is not None:
        npu=np.asarray(npu_features,dtype=np.float32)
        if npu.shape!=(h,w,4) or not np.isfinite(npu).all() or np.abs(npu).max(initial=0)>1.0001:
            raise ValueError('invalid NPU feature alignment')
        features=np.concatenate((features,npu[ys,xs]),axis=1)
    if features.shape[1] not in (BASE_CHANNELS,BASE_CHANNELS+NPU_CHANNELS):
        raise ValueError('unexpected point feature count')
    return features.astype(np.float32),anchor.astype(np.float64)


def transform_to_chassis(sample,point):
    """Use only a valid image-time camera pose; never substitute current TF."""
    try:
        pose=sample['camera_to_chassis']
        if pose['stamp_ns']!=sample['capture_stamp_ns'] or pose['frame_id']!=sample['camera_frame']:
            return None
        r=np.asarray(pose['rotation'],dtype=float); t=np.asarray(pose['translation_m'],dtype=float)
        p=np.asarray(point,dtype=float)
        if (r.shape!=(3,3) or t.shape!=(3,) or p.shape!=(3,) or not np.isfinite(r).all()
                or not np.isfinite(t).all() or not np.isfinite(p).all()
                or not np.allclose(r.T@r,np.eye(3),atol=1e-3) or not np.isclose(np.linalg.det(r),1,atol=1e-3)):
            return None
        return (r@p+t).tolist()
    except (KeyError,TypeError,ValueError):
        return None


class PointCloudRegressor:
    """Tiny PointNet-style model predicting fruit-relative XYZ in metres.

    Predictions are uncalibrated shadow results and must not authorize motion.
    """
    def __init__(self,path,use_npu=False,hidden=24,min_samples=5):
        if type(use_npu) is not bool or not 4<=hidden<=64 or not 2<=min_samples:
            raise ValueError('invalid 3D model settings')
        self.path=Path(path); self.use_npu=use_npu; self.hidden=hidden; self.min_samples=min_samples
        self.channels=BASE_CHANNELS+(NPU_CHANNELS if use_npu else 0)
        self.schema=SCHEMA+('_npu' if use_npu else '_cpu')
        self._io=OnlineScorer(path,self.channels,self.schema,load_checkpoint=False)
        self.lock=threading.Lock()
        self.state=dict(schema=self.schema,channels=self.channels,hidden=hidden,version=0,arms={})
        if self.path.exists():
            import json
            with self.path.open(encoding='utf8') as f: self.state=json.load(f)
            self._check_state()
        self.refinement = None
        if 'scene_refinement' in self.state:
            from .scene_refinement import SceneRefinement
            if use_npu or self.state['arms'].get('1') != self.state['arms'].get('2'):
                raise ValueError('Scene refinement requires the shared CPU encoder')
            self.refinement = SceneRefinement(self.state['scene_refinement'], group=False)

    def _check_state(self):
        s=self.state
        if (s.get('schema')!=self.schema or s.get('channels')!=self.channels or s.get('hidden')!=self.hidden
                or type(s.get('version')) is not int or not isinstance(s.get('arms'),dict)):
            raise ValueError('invalid 3D checkpoint')
        for arm,m in s['arms'].items():
            if arm not in ('1','2') or type(m.get('count')) is not int or m['count']<0:
                raise ValueError('invalid arm checkpoint')
            for name,shape in (('w1',(self.channels,self.hidden)),('b1',(self.hidden,)),
                               ('w2',(2*self.hidden,3)),('b2',(3,))):
                a=np.asarray(m.get(name),dtype=np.float32)
                if a.shape!=shape or not np.isfinite(a).all() or np.abs(a).max(initial=0)>10:
                    raise ValueError('invalid 3D checkpoint weights')
            ids=m.get('seen')
            if not isinstance(ids,list) or len(ids)>MAX_SEEN or any(not isinstance(x,str) or not x or len(x)>128 for x in ids) or len(ids)!=len(set(ids)):
                raise ValueError('invalid sample history')

    @staticmethod
    def _arm(arm):
        if type(arm) is not int or arm not in (1,2): raise ValueError('invalid arm')
        return str(arm)

    def _initial(self,key):
        rng=np.random.default_rng(3807+int(key))
        return dict(w1=rng.normal(0,.09,(self.channels,self.hidden)).tolist(), b1=[0.0]*self.hidden,
                    w2=rng.normal(0,.01,(2*self.hidden,3)).tolist(),b2=[0.0]*3,count=0,seen=[])

    def _input(self,features):
        a=np.asarray(features,dtype=np.float32)
        if a.ndim!=2 or a.shape[1]!=self.channels or not 24<=len(a)<=MAX_POINTS or not np.isfinite(a).all() or np.abs(a).max(initial=0)>2.001:
            raise ValueError('invalid point-cloud features')
        return a

    def _forward(self,m,x):
        w1=np.asarray(m['w1'],np.float32); b1=np.asarray(m['b1'],np.float32)
        w2=np.asarray(m['w2'],np.float32); b2=np.asarray(m['b2'],np.float32)
        pre=x@w1+b1; h=np.maximum(pre,0)
        pooled=np.concatenate((h.mean(axis=0),h.max(axis=0)))
        prediction=np.tanh(pooled@w2+b2)
        return pre,h,pooled,prediction,w2

    def status(self,arm):
        m=self.state['arms'].get(self._arm(arm),{})
        return dict(version=self.state['version'],geometry_weak_count=m.get('count',0),
                    model=self.schema,channels=self.channels,output='xyz_camera_m',
                    calibrated=False,authorized_for_motion=False)

    def predict(self,arm,features,anchor):
        m=self.state['arms'].get(self._arm(arm)); x=self._input(features)
        a=_xyz(anchor)
        if a is None: raise ValueError('invalid fruit anchor')
        if m is None or m['count']<self.min_samples: return None
        _,_,_,delta,_=self._forward(m,x)
        point=a+NORMAL_SCALE_M*delta
        if self.refinement is not None:
            point += self.refinement.correction(x, delta)
        if not np.isfinite(point).all() or not .05<=point[2]<=1.5: return None
        return dict(point_camera_m=point.tolist(),fruit_camera_m=a.tolist(),
                    calibrated=False,authorized_for_motion=False,version=self.state['version'])

    def update(self,*,arm,sample_id,features,anchor,fit_camera_m,source,
               same_frame,association_valid,depth_valid,occluded_features=None):
        if self.refinement is not None:
            raise ValueError('Scene refinement requires an offline frozen encoder')
        key=self._arm(arm)
        if not isinstance(sample_id,str) or not sample_id or len(sample_id)>128:
            raise ValueError('invalid sample id')
        if source!='geometry_weak': raise ValueError('only geometry fits are accepted')
        if any(type(v) is not bool for v in (same_frame,association_valid,depth_valid)):
            raise ValueError('invalid evidence flags')
        if not (same_frame and association_valid and depth_valid): return False
        a,p=_xyz(anchor),_xyz(fit_camera_m)
        if a is None or p is None: return False
        target=((p-a)/NORMAL_SCALE_M).astype(np.float32)
        if not np.isfinite(target).all() or np.abs(target).max()>1:
            return False
        batches=[self._input(features)]
        if occluded_features is not None:
            batches.append(self._input(occluded_features))
        with self.lock:
            state=copy.deepcopy(self.state); m=state['arms'].setdefault(key,self._initial(key))
            if sample_id in m['seen']: return False
            for x in batches:
                pre,h,pooled,pred,w2=self._forward(m,x)
                grad=np.clip((2/3)*(pred-target)*(1-pred*pred),-.5,.5)
                gw2=np.outer(pooled,grad); gb2=grad
                gp=w2@grad
                gh=np.tile(gp[:self.hidden]/len(x),(len(x),1))
                argmax=np.argmax(h,axis=0)
                gh[argmax,np.arange(self.hidden)]+=gp[self.hidden:]
                gpre=gh*(pre>0)
                gw1=x.T@gpre; gb1=gpre.sum(axis=0)
                for name,g in (('w1',gw1),('b1',gb1),('w2',gw2),('b2',gb2)):
                    values=np.asarray(m[name],np.float32)-.07*np.clip(g,-.5,.5)
                    if not np.isfinite(values).all(): raise ValueError('non-finite 3D update')
                    m[name]=np.clip(values,-10,10).tolist()
            m['count']+=1; m['seen'].append(sample_id); del m['seen'][:-MAX_SEEN]
            state['version']+=1
            self._io._save(state); self.state=state
        return True


def project_to_roi(sample,roi,point, *, require_inside=True):
    """Optional overlay of already-predicted XYZ; never used to obtain depth."""
    try:
        import cv2
        p=_xyz(point)
        if p is None: return None
        k=np.asarray(sample['camera_k'],np.float64).reshape(3,3)
        d=np.asarray(sample.get('camera_d',[]),np.float64)
        if not np.isfinite(k).all() or not np.isfinite(d).all(): return None
        if not d.size or not np.any(d):
            uv=np.array([k[0,0]*p[0]/p[2]+k[0,2],k[1,1]*p[1]/p[2]+k[1,2]])
        elif sample.get('distortion_model') in ('plumb_bob','rational_polynomial'):
            uv=cv2.projectPoints(p.reshape(1,3),np.zeros(3),np.zeros(3),k,d)[0].reshape(2)
        elif sample.get('distortion_model')=='equidistant':
            uv=cv2.fisheye.projectPoints(p.reshape(1,1,3),np.zeros(3),np.zeros(3),k,d)[0].reshape(2)
        else:
            return None
        x0,y0,x1,y1=roi; x,y=float(uv[0])-x0,float(uv[1])-y0
        if require_inside and not (0<=x<x1-x0 and 0<=y<y1-y0): return None
        return [2*x/max(1,x1-x0-1)-1,2*y/max(1,y1-y0-1)-1]
    except (KeyError,TypeError,ValueError,ImportError):
        return None
