"""Strict bounded RGB-D decoding and separate spatial-model replay journal."""
import base64
import io
import json
import zipfile
import numpy as np
from .sample_store import validate_sample, weak_geometry, MAX_UNPACKED


def unpack_spatial(sample):
    """Read the exact capture. No candidate or future information enters the input."""
    validate_sample(sample)
    if sample.get('association_verified') is not True:
        return None
    group_only = sample.get('input_mode') == 'group_rgbd'
    if sample['stage'] in ('group','fruit') and not group_only:
        candidate=sample.get('candidate')
        if (not isinstance(candidate,dict) or candidate.get('group_association_verified') is not True
                or candidate.get('association_stamp_ns')!=sample.get('capture_stamp_ns')
                or candidate.get('association_frame_id')!=sample.get('camera_frame')
                or candidate.get('group_component')!=sample.get('group_component')
                or candidate.get('fruit_component')!=sample.get('fruit_component')):
            return None
    try:
        raw=base64.b64decode(sample['payload'],validate=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            entries=archive.infolist()
            limit = 5_000_000 if group_only else MAX_UNPACKED
            if (len(entries)!=3 or sum(v.file_size for v in entries)>limit
                    or {v.filename for v in entries}!={'rgb.npy','depth.npy','labels.npy'}):
                return None
        with np.load(io.BytesIO(raw),allow_pickle=False) as arrays:
            rgb,depth,labels=arrays['rgb'],arrays['depth'],arrays['labels']
        max_side = 640 if group_only else 320
        if (depth.ndim!=2 or not all(2<=d<=max_side for d in depth.shape)
                or rgb.shape!=(*depth.shape,3) or rgb.dtype!=np.uint8
                or depth.dtype.kind not in 'uf' or labels.shape!=(3,*depth.shape)
                or labels.dtype!=np.uint16):
            return None
        x0,y0,x1,y1=sample['roi_xyxy']
        if (x1-x0,y1-y0)!=(depth.shape[1],depth.shape[0]):
            return None
        fruit_id,group_id=sample['fruit_component'],sample['group_component']
        if (type(group_id) is not int or not 0 < group_id < 65535
                or type(fruit_id) is not int or not 0 <= fruit_id < 65535
                or fruit_id == 0 and not group_only):
            return None
        fruit = labels[0] == fruit_id if fruit_id else np.zeros(depth.shape, dtype=bool)
        group=(labels[1]==group_id)
        if not np.any(group) or not group_only and not np.any(fruit):
            return None
        # Re-crop both legacy and new records using only target fruit/group.
        # The fitted stem must not change the model input at training time.
        required=fruit|group
        rows=np.flatnonzero(required.any(axis=1))
        columns=np.flatnonzero(required.any(axis=0))
        left,top=max(0,int(columns[0])-8),max(0,int(rows[0])-8)
        right,bottom=min(depth.shape[1],int(columns[-1])+9),min(depth.shape[0],int(rows[-1])+9)
        roi=[x0+left,y0+top,x0+right,y0+bottom]
        scale=float(sample['depth_scale_m'])
        if not np.isfinite(scale) or not 0<scale<=1:
            return None
        return (rgb[top:bottom,left:right],depth[top:bottom,left:right],
                labels[:,top:bottom,left:right],fruit_id,group_id,scale,roi)
    except (KeyError,TypeError,ValueError,OverflowError,OSError,zipfile.BadZipFile):
        return None


def weak_target(sample,roi):
    """Fit point only: no dependency on a picking event or harvest outcome."""
    stage=sample.get('stage')
    if stage=='stem':
        fit_sample=sample
        candidate=sample.get('candidate') or {}
        point=candidate.get('cut_projection_pixel',candidate.get('pixel'))
    elif stage in ('group','fruit'):
        fitted=sample.get('fitted_stem')
        if not isinstance(fitted,dict):
            return None
        if (fitted.get('source')!='stem_backup'
                or fitted.get('stamp_ns')!=sample.get('capture_stamp_ns')
                or fitted.get('frame_id')!=sample.get('camera_frame')
                or fitted.get('group_component')!=sample.get('group_component')
                or fitted.get('fruit_component')!=sample.get('fruit_component')
                or fitted.get('group_association_verified') is not True
                or fitted.get('central_region_verified') is not True):
            return None
        point=fitted.get('pixel')
        candidate=dict(group_association_verified=True,central_region_verified=True,
            association_stamp_ns=fitted['stamp_ns'],association_frame_id=fitted['frame_id'],
            cut_projection_pixel=point)
        fit_sample=dict(sample,stage='stem',candidate=candidate,
                        stem_component=fitted.get('stem_component'))
    else:
        return None
    if weak_geometry(fit_sample) is None:
        return None
    try:
        x0,y0,x1,y1=roi
        x,y=float(point[0])-x0,float(point[1])-y0
        if not (0<=x<x1-x0 and 0<=y<y1-y0):
            return None
        return [2*x/max(x1-x0-1,1)-1,2*y/max(y1-y0-1,1)-1]
    except (TypeError,ValueError,IndexError):
        return None


class SpatialJournal:
    """Separate replay for CPU and NPU; never overwrites previous model output."""
    def __init__(self, connection, backend='cpu'):
        if backend not in ('cpu','npu','xyz_cpu','xyz_npu'):
            raise ValueError('invalid spatial backend')
        self.db=connection
        self.table={'cpu':'spatial_predictions_v2','npu':'spatial_npu_predictions_v2',
                    'xyz_cpu':'point3d_predictions_v1','xyz_npu':'point3d_npu_predictions_v2'}[backend]
        self.db.execute(f'CREATE TABLE IF NOT EXISTS {self.table} ('
            'sample_id TEXT PRIMARY KEY, arm INTEGER NOT NULL, payload TEXT NOT NULL)')
        self.db.commit()

    def pending(self):
        return self.db.execute(f'SELECT s.sample_id,s.arm,s.payload FROM samples s '
            f'LEFT JOIN {self.table} p ON p.sample_id=s.sample_id '
            'WHERE p.sample_id IS NULL ORDER BY s.captured_ns LIMIT 1').fetchone()

    def complete(self, sample_id, arm, status):
        payload=json.dumps(status,separators=(',',':'),allow_nan=False)
        self.db.execute(f'INSERT OR REPLACE INTO {self.table} VALUES(?,?,?)',
                        (sample_id,arm,payload))
        self.db.commit()
