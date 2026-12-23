"""Bounded RGB-D samples and weak geometry features, never motion authorization."""
import base64
import io
import json
import sqlite3
import time
import zipfile
from pathlib import Path
import numpy as np

MAX_PAYLOAD = 2_000_000
MAX_UNPACKED = 1_500_000
FEATURE_COUNT = 20

def validate_sample(sample):
    if not isinstance(sample, dict) or sample.get('schema_version') != 1:
        raise ValueError('invalid sample schema')
    if (sample.get('stage') not in ('stem', 'fruit', 'group')
            or not isinstance(sample.get('sample_id'), str)
            or not sample['sample_id'] or len(sample['sample_id']) > 512
            or type(sample.get('capture_stamp_ns')) is not int
            or sample['capture_stamp_ns'] <= 0
            or not isinstance(sample.get('camera_frame'), str)
            or sample.get('payload_format') != 'npz-base64-v1'):
        raise ValueError('invalid sample metadata')
    payload = sample.get('payload')
    if not isinstance(payload, str) or len(payload) > MAX_PAYLOAD:
        raise ValueError('invalid sample payload size')

def _features_and_geometry(sample, allow_unowned=False):
    if sample.get('stage') != 'stem' or sample.get('association_verified') is not True:
        return None
    candidate = sample.get('candidate')
    if not allow_unowned:
        if not isinstance(candidate, dict) or candidate.get('group_association_verified') is not True:
            return None
        if (candidate.get('central_region_verified') is not True
                or candidate.get('association_stamp_ns') != sample['capture_stamp_ns']
                or candidate.get('association_frame_id') != sample['camera_frame']):
            return None
    try:
        raw = base64.b64decode(sample['payload'], validate=True)
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            info = archive.infolist()
            if (len(info) != 3 or sum(i.file_size for i in info) > MAX_UNPACKED
                    or {i.filename for i in info} != {'rgb.npy','depth.npy','labels.npy'}):
                raise ValueError('unexpected sample arrays')
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            rgb, depth, labels = arrays['rgb'], arrays['depth'], arrays['labels']
        if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8
                or depth.ndim != 2 or labels.shape != (3, *depth.shape)
                or rgb.shape[:2] != depth.shape or max(depth.shape) > 320
                or labels.dtype != np.uint16 or depth.dtype.kind not in 'uf'):
            raise ValueError('invalid sample arrays')
        height, width = depth.shape
        x0, y0, x1, y1 = sample['roi_xyxy']
        if (x1-x0, y1-y0) != (width, height):
            raise ValueError('inconsistent ROI')
        fruit_id, group_id, stem_id = (sample.get('fruit_component'), sample.get('group_component'), sample.get('stem_component'))
        if type(fruit_id) is not int or type(group_id) is not int or min(fruit_id,group_id) <= 0:
            return None
        if stem_id is None and allow_unowned:
            # A tentative single stem within the target group is useful only for
            # shadow diagnostics; this does not prove actual fruit ownership.
            ids_all = np.unique(labels[2])
            eligible = []
            for ident in ids_all:
                if 0 < ident < 65535:
                    mask = labels[2] == ident
                    if mask.sum() >= 12 and np.mean((labels[1] == group_id)[mask]) >= .7:
                        eligible.append(int(ident))
            if len(eligible) != 1:
                return None
            stem_id = eligible[0]
        ids = (fruit_id, group_id, stem_id)
        if any(type(v) is not int or v <= 0 or v >= 65535 for v in ids):
            return None
        features = []
        for index, ident in enumerate(ids):
            ys, xs = np.nonzero(labels[index] == ident)
            if len(xs) < 2:
                return None
            features.extend([2*len(xs)/(width*height)-1,
                2*float(xs.mean())/max(width-1,1)-1, 2*float(ys.mean())/max(height-1,1)-1,
                2*(int(xs.max())-int(xs.min())+1)/width-1,
                2*(int(ys.max())-int(ys.min())+1)/height-1])
        features.extend((2*rgb.reshape(-1,3).mean(axis=0)/255-1).tolist())
        stem_depth = depth[labels[2] == ids[2]].astype(np.float64)
        stem_depth *= float(sample['depth_scale_m'])
        valid = stem_depth[np.isfinite(stem_depth) & (stem_depth > .05) & (stem_depth < 1.5)]
        if len(valid) < 12:
            return None
        features.extend([float(np.clip(2*np.median(valid)/1.5-1,-1,1)),
                         float(np.clip(2*np.std(valid)/.10-1,-1,1))])
        if allow_unowned:
            return features, None
        point = candidate.get('cut_projection_pixel', candidate.get('pixel'))
        if not isinstance(point, (list,tuple)) or len(point) != 2:
            return None
        u, v = float(point[0])-x0, float(point[1])-y0
        if not (0 <= u < width and 0 <= v < height):
            return None
        center = [2*u/max(width-1,1)-1, 2*v/max(height-1,1)-1]
        if len(features) != FEATURE_COUNT or not np.isfinite(features+center).all():
            return None
        return features, center
    except (KeyError, TypeError, ValueError, OverflowError, OSError, zipfile.BadZipFile):
        return None

def weak_geometry(sample):
    return _features_and_geometry(sample, allow_unowned=False)

def shadow_features(sample):
    result = _features_and_geometry(sample, allow_unowned=True)
    return result[0] if result is not None else None

class SampleStore:
    def __init__(self, root, max_bytes=2_000_000_000):
        root = Path(root).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / 'samples.sqlite3', timeout=2)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS samples ('
            'sample_id TEXT PRIMARY KEY, arm INTEGER NOT NULL, stamp INTEGER NOT NULL,'
            'stage TEXT NOT NULL, captured_ns INTEGER NOT NULL, payload TEXT NOT NULL,'
            'processed INTEGER NOT NULL DEFAULT 0)')
        if 'processed' not in {row[1] for row in self.db.execute('PRAGMA table_info(samples)')}:
            self.db.execute('ALTER TABLE samples ADD COLUMN processed INTEGER NOT NULL DEFAULT 0')
        self.db.execute('CREATE INDEX IF NOT EXISTS samples_stamp ON samples(arm,stamp)')
        self.db.execute('CREATE TABLE IF NOT EXISTS events ('
            'event_id TEXT PRIMARY KEY, arm INTEGER NOT NULL, stamp INTEGER,'
            'captured_ns INTEGER NOT NULL, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS predictions ('
            'sample_id TEXT PRIMARY KEY, arm INTEGER NOT NULL, payload TEXT NOT NULL)')
        self.db.commit()
        self.max_bytes = int(max_bytes)
        self.total_bytes = self.db.execute('SELECT COALESCE(SUM(length(payload)),0) FROM samples').fetchone()[0]

    def add_sample(self, arm, sample):
        validate_sample(sample)
        if arm not in (1,2):
            raise ValueError('invalid arm')
        data = json.dumps(sample, separators=(',',':'), allow_nan=False)
        size = len(data.encode('utf-8'))
        if self.total_bytes + size > self.max_bytes:
            return False
        cursor = self.db.execute('INSERT OR IGNORE INTO samples(sample_id,arm,stamp,stage,captured_ns,payload) VALUES(?,?,?,?,?,?)',
            (f"arm{arm}:{sample['sample_id']}",arm,sample['capture_stamp_ns'],sample['stage'],time.time_ns(),data))
        self.db.commit()
        if cursor.rowcount:
            self.total_bytes += size
            return True
        return False

    def save_prediction(self, sample_id, arm, status):
        data = json.dumps(status, separators=(',',':'), allow_nan=False)
        self.db.execute('INSERT OR REPLACE INTO predictions VALUES(?,?,?)', (sample_id, arm, data))
        self.db.commit()

    def pending(self):
        return self.db.execute('SELECT sample_id, arm, payload FROM samples WHERE processed=0 ORDER BY captured_ns LIMIT 1').fetchone()

    def mark_processed(self, sample_id):
        self.db.execute('UPDATE samples SET processed=1 WHERE sample_id=?', (sample_id,))
        self.db.commit()

    def add_event(self, arm, event):
        if (arm not in (1,2) or not isinstance(event,dict)
                or event.get('schema_version') != 1 or event.get('arm_id') != arm
                or event.get('outcome') != 'unknown'
                or not isinstance(event.get('event_id'),str)
                or not event['event_id'] or len(event['event_id']) > 512):
            raise ValueError('invalid workflow event')
        data = json.dumps(event,separators=(',',':'),allow_nan=False)
        if len(data) > 4096:
            raise ValueError('oversized workflow event')
        stamp = event.get('observed_stamp_ns')
        if type(stamp) is not int or stamp <= 0:
            stamp = None
        cursor = self.db.execute('INSERT OR IGNORE INTO events VALUES(?,?,?,?,?)',
            (event['event_id'],arm,stamp,time.time_ns(),data))
        self.db.commit()
        return bool(cursor.rowcount)

    def close(self):
        self.db.close()
