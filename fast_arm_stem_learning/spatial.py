"""Online geometry-weak spatial heatmap; diagnostic only, never motion approval."""
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import numpy as np

CHANNELS = 10
MAX_SEEN = 4096
SCHEMA = 'rgbd_group_multiscale_heatmap_v2'
NPU_CHANNELS = 4
NPU_SCHEMA = 'rgbd_group_npu_multiscale_heatmap_v1'


def make_tensor(rgb, depth, labels, fruit_id, group_id, depth_scale, size=160, npu_features=None):
    """Encode original RGB-D plus target masks; no fitted point or target label enters features."""
    rgb, depth, labels = np.asarray(rgb), np.asarray(depth), np.asarray(labels)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
            or depth.ndim != 2 or labels.shape != (3, *depth.shape)
            or rgb.shape[:2] != depth.shape or labels.dtype != np.uint16
            or depth.dtype.kind not in 'uf' or not 32 <= size <= 192
            or type(fruit_id) is not int or type(group_id) is not int
            or not 0 < fruit_id < 65535 or not 0 < group_id < 65535
            or not math.isfinite(depth_scale) or not 0 < depth_scale <= 1):
        raise ValueError('invalid RGB-D inputs')
    h,w = depth.shape
    if not h or not w or max(h,w) > 320:
        raise ValueError('invalid ROI size')
    fruit = labels[0] == fruit_id
    group = labels[1] == group_id
    if not fruit.any() or not group.any():
        raise ValueError('selected group or fruit missing')
    # Preserve all potentially relevant stem instances in the group. No ownership claim.
    stem = (labels[2] > 0) & (labels[2] < 65535) & group
    row = np.minimum((np.arange(size)+.5)*h/size, h-1).astype(int)
    col = np.minimum((np.arange(size)+.5)*w/size, w-1).astype(int)
    image = rgb[row[:,None],col[None,:],:].astype(np.float32)/127.5-1
    z = depth[row[:,None],col[None,:]].astype(np.float32)*depth_scale
    valid = np.isfinite(z) & (z >= .05) & (z <= 1.5)
    z = np.where(valid, np.clip(z/1.5,0,1), 0).astype(np.float32)
    # Max pooling keeps one-pixel-wide masks from disappearing when reducing ROI.
    yy = np.minimum((np.arange(h)*size//h),size-1)
    xx = np.minimum((np.arange(w)*size//w),size-1)
    index = (yy[:,None]*size+xx[None,:]).ravel()
    pooled = []
    for mask in (fruit,group,stem):
        out = mask[row[:,None],col[None,:]].astype(np.uint8).reshape(-1).copy()
        np.maximum.at(out,index,mask.ravel().astype(np.uint8))
        pooled.append(out.reshape(size,size).astype(np.float32))
    grid = np.linspace(-1,1,size,dtype=np.float32)
    xgrid,ygrid=np.meshgrid(grid,grid)
    tensor=np.concatenate((image,z[...,None],valid[...,None].astype(np.float32),
        *(a[...,None] for a in pooled),xgrid[...,None],ygrid[...,None]),axis=2)
    if npu_features is not None:
        npu=np.asarray(npu_features,dtype=np.float32)
        if (npu.shape!=(h,w,NPU_CHANNELS) or not np.isfinite(npu).all()
                or np.abs(npu).max(initial=0)>1.0001):
            raise ValueError('invalid NPU features')
        tensor=np.concatenate((tensor,npu[row[:,None],col[None,:],:]),axis=2)
    expected=CHANNELS+(NPU_CHANNELS if npu_features is not None else 0)
    if tensor.shape != (size,size,expected) or not np.isfinite(tensor).all():
        raise ValueError('invalid tensor')
    return tensor


def _patches(tensor):
    h,w=tensor.shape[:2]
    padded=np.pad(tensor,((8,8),(8,8),(0,0)))
    # Same 3x3 convolution at three receptive scales; image is never resampled.
    views=[padded[8+dy:8+dy+h,8+dx:8+dx+w,:]
           for dilation in (1,4,8)
           for dy in (-dilation,0,dilation)
           for dx in (-dilation,0,dilation)]
    return np.concatenate(views,axis=2).reshape(-1,tensor.shape[2]*27)


def _validated(tensor,size,channels):
    array=np.asarray(tensor,dtype=np.float32)
    if array.shape != (size,size,channels) or not np.isfinite(array).all() or np.abs(array).max(initial=0)>1.0001:
        raise ValueError('invalid tensor')
    return array


class SpatialHeatmap:
    """Multiscale 3x3 conv + ReLU + 1x1 heatmap; arms independent, weak labels, no motion authority."""
    def __init__(self,path,size=160,min_samples=20,hidden=4,use_npu=False):
        if type(size) is not int or not 32 <= size <= 192 or type(hidden) is not int or not 2<=hidden<=16:
            raise ValueError('invalid model size')
        if type(min_samples) is not int or min_samples<2:
            raise ValueError('invalid cold start threshold')
        if type(use_npu) is not bool:
            raise ValueError('invalid NPU mode')
        self.path=Path(path); self.size=size; self.hidden=hidden; self.min_samples=min_samples
        self.use_npu=use_npu
        self.channels=CHANNELS+(NPU_CHANNELS if use_npu else 0)
        self.schema=NPU_SCHEMA if use_npu else SCHEMA
        self.lock=threading.Lock()
        self.state=dict(schema=self.schema,channels=self.channels,size=size,hidden=hidden,version=0,arms={})
        if self.path.exists():
            with self.path.open(encoding='utf8') as stream: self.state=json.load(stream)
            self._validate_checkpoint()
            self.state.setdefault('channels',self.channels)

    def _validate_checkpoint(self):
        s=self.state
        if (s.get('schema')!=self.schema or s.get('channels',CHANNELS)!=self.channels or s.get('size')!=self.size or s.get('hidden')!=self.hidden
                or type(s.get('version')) is not int or not isinstance(s.get('arms'),dict)):
            raise ValueError('invalid spatial checkpoint')
        for key,m in s['arms'].items():
            if key not in ('1','2') or type(m.get('count')) is not int or m['count']<0:
                raise ValueError('invalid arm model')
            for name,shape in (('w',(self.channels*27,self.hidden)),('b',(self.hidden,)),('v',(self.hidden,))):
                a=np.asarray(m.get(name),dtype=np.float32)
                if a.shape!=shape or not np.isfinite(a).all() or np.abs(a).max(initial=0)>10:
                    raise ValueError('invalid model weights')
            seen=m.get('seen')
            if not isinstance(seen,list) or len(seen)>MAX_SEEN or any(not isinstance(i,str) or not i or len(i)>128 for i in seen) or len(set(seen))!=len(seen):
                raise ValueError('invalid sample identifiers')

    @staticmethod
    def _arm(arm):
        if type(arm) is not int or arm not in (1,2): raise ValueError('invalid arm')
        return str(arm)

    def _initial(self,key):
        rng=np.random.default_rng(1099+int(key))
        return dict(w=(rng.normal(0,.025,(self.channels*27,self.hidden))).tolist(),
                    b=[0.0]*self.hidden,v=(rng.normal(0,.025,self.hidden)).tolist(),count=0,seen=[])

    def status(self,arm):
        m=self.state['arms'].get(self._arm(arm),{})
        return dict(version=self.state['version'],geometry_weak_count=m.get('count',0),
                    feature_schema=self.schema,channels=self.channels,calibrated=False,authorized_for_motion=False,backend='cpu_numpy')

    def _forward(self,m,tensor):
        patches=_patches(tensor)
        w=np.asarray(m['w'],dtype=np.float32)
        b=np.asarray(m['b'],dtype=np.float32)
        v=np.asarray(m['v'],dtype=np.float32)
        pre=patches @ w + b
        hidden=np.maximum(pre,0)
        logits=hidden @ v
        logits-=logits.max()
        probs=np.exp(np.maximum(logits,-60))
        probs/=probs.sum()
        return patches,pre,hidden,v,probs

    def predict(self,arm,tensor,return_heatmap=False):
        key=self._arm(arm)
        x=_validated(tensor,self.size,self.channels)
        m=self.state['arms'].get(key)
        if m is None or m['count']<self.min_samples:
            return None
        _,_,_,_,probs=self._forward(m,x)
        index=int(np.argmax(probs)); y,xpos=divmod(index,self.size)
        result=dict(pixel_uv=[2*xpos/(self.size-1)-1,2*y/(self.size-1)-1],
                    peak=float(probs[index]),calibrated=False,authorized_for_motion=False,
                    version=self.state['version'])
        if return_heatmap:
            result['heatmap']=probs.reshape(self.size,self.size).copy()
        return result

    def update(self,*,arm,sample_id,tensor,center_uv,source,same_frame,association_valid,depth_valid):
        key=self._arm(arm)
        if not isinstance(sample_id,str) or not sample_id or len(sample_id)>128:
            raise ValueError('invalid sample id')
        if source!='geometry_weak': raise ValueError('only weak geometry labels accepted')
        if any(type(v) is not bool for v in (same_frame,association_valid,depth_valid)):
            raise ValueError('invalid evidence flags')
        if not (same_frame and association_valid and depth_valid): return False
        if (not isinstance(center_uv,(tuple,list)) or len(center_uv)!=2
                or any(type(c) not in (float,int) or not math.isfinite(c) or abs(c)>1 for c in center_uv)):
            raise ValueError('invalid point')
        x=_validated(tensor,self.size,self.channels)
        with self.lock:
            state=copy.deepcopy(self.state)
            m=state['arms'].setdefault(key,self._initial(key))
            if sample_id in m['seen']: return False
            patches,pre,h,v,probs=self._forward(m,x)
            # Gaussian supervision means geometry's chosen center, not success labels.
            c=(np.asarray(center_uv,dtype=np.float32)+1)*(self.size-1)/2
            yy,xx=np.indices((self.size,self.size),dtype=np.float32)
            sigma=max(1.5,self.size*.025)
            target=np.exp(-((xx-c[0])**2+(yy-c[1])**2)/(2*sigma*sigma)).reshape(-1)
            target/=target.sum()
            grad=probs-target
            gv=h.T @ grad
            gh=(grad[:,None]*v[None,:])*(pre>0)
            gw=patches.T @ gh
            gb=gh.sum(axis=0)
            for name,g in (('w',gw),('b',gb),('v',gv)):
                values=np.asarray(m[name],dtype=np.float32)-.02*np.clip(g,-.5,.5)
                if not np.isfinite(values).all(): raise ValueError('non-finite model update')
                m[name]=np.clip(values,-10,10).tolist()
            m['count']+=1
            m['seen'].append(sample_id); del m['seen'][:-MAX_SEEN]
            state['version']+=1
            self._save(state)
            self.state=state
        return True

    def _save(self,state):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='.heatmap-',dir=self.path.parent)
        try:
            with os.fdopen(fd,'w',encoding='utf8') as stream:
                json.dump(state,stream,separators=(',',':'),allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp,self.path)
            directory=os.open(self.path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
            try: os.fsync(directory)
            finally: os.close(directory)
        except BaseException:
            try: os.unlink(tmp)
            except FileNotFoundError: pass
            raise
