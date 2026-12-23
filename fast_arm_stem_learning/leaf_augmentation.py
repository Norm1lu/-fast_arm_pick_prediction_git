"""Photo/depth cutout augmentation; artificial-fruit sepals, not field leaves."""
import base64
import hashlib
import io
import json
import sqlite3

import cv2
import numpy as np

from .point3d import fruit_anchor, make_points

# Hand-traced source polygons from historical training frames.
DONORS = {
 'arm1:rgbd405_1_color_optical_frame:2:1794802914113688477': [[47,55],[66,53],[78,59],[79,69],[73,78],[68,84],[61,86],[55,80],[50,73]],
 'arm2:rgbd405_2_color_optical_frame:13:1794802933522918457': [[54,65],[68,66],[78,72],[83,84],[83,102],[79,110],[72,106],[65,100],[57,94],[54,84]],
 'arm1:rgbd405_1_color_optical_frame:9:1794808808802816895': [[52,48],[68,48],[76,58],[78,70],[70,81],[66,84],[60,80],[55,72],[52,64]],
 'arm1:rgbd405_1_color_optical_frame:10:1794882892251400146:g1:f6': [[28,48],[40,47],[48,53],[47,65],[41,72],[33,74],[27,70],[25,62]],
 'arm1:rgbd405_1_color_optical_frame:28:1794882907254617920:g1:f4': [[43,31],[48,28],[57,27],[63,28],[64,32],[60,36],[52,37],[46,38]],
 'arm2:rgbd405_2_color_optical_frame:13:1794882911030821777': [[61,30],[66,18],[70,15],[74,19],[78,35],[79,51],[73,59],[63,54]],
}


def load_donors(db_path):
    con = sqlite3.connect(db_path.as_uri() + '?mode=ro', uri=True)
    donors = []
    try:
        for ident, polygon in DONORS.items():
            row = con.execute("SELECT payload FROM samples WHERE sample_id=? AND split='train'", (ident,)).fetchone()
            if not row:
                continue
            item = json.loads(row[0]); anchor = fruit_anchor(item)
            with np.load(io.BytesIO(base64.b64decode(item['payload'])), allow_pickle=False) as data:
                rgb, depth = data['rgb'], data['depth']
            mask = np.zeros(depth.shape, np.uint8)
            cv2.fillPoly(mask, [np.asarray(polygon, np.int32)], 1)
            mask &= (np.isfinite(depth) & (depth > 0)).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(mask)
            if anchor is None or min(w, h) < 3:
                raise ValueError('Invalid augmentation donor')
            donors.append(dict(id=ident, rgb=rgb[y:y+h,x:x+w].copy(),
                               depth=depth[y:y+h,x:x+w].astype(np.float32)*item['depth_scale_m'],
                               mask=mask[y:y+h,x:x+w], z=float(anchor[2]), fx=float(item['camera_k'][0])))
    finally:
        con.close()
    if len(donors) < 2:
        raise ValueError('Need at least two known training-set occlusion donors')
    return donors


def _transform(donor, rng):
    # Approximate different leaf dimensions and in-plane orientations. The
    # *same* warp is applied to the measured RGB, depth and traced silhouette;
    # no independent random 3-D points or fabricated depth noise are added.
    h0, w0 = donor['mask'].shape
    w, h = max(2, round(w0 * rng.uniform(.8, 1.2))), max(2, round(h0 * rng.uniform(.8, 1.2)))
    side = int(np.ceil(np.hypot(w, h))) + 4
    matrix = cv2.getRotationMatrix2D((w/2, h/2), float(rng.uniform(-90, 90)), 1)
    matrix[:, 2] += np.array([(side-w)/2, (side-h)/2])
    result = dict(donor)
    for key in ('rgb', 'depth', 'mask'):
        resized = cv2.resize(donor[key], (w, h), interpolation=cv2.INTER_NEAREST)
        result[key] = cv2.warpAffine(resized, matrix, (side, side), flags=cv2.INTER_NEAREST,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if rng.random() < .5:
        for key in ('rgb', 'depth', 'mask'):
            result[key] = np.ascontiguousarray(np.flip(result[key], axis=1))
    return result


def _variant(row, donor, rng, preview=False):
    rgb, depth, labels, fid, gid, scale, roi = row['inputs']; anchor = row['anchor']
    h, w = depth.shape
    stem = (labels[2] > 0) & (labels[2] < 65535) & (labels[1] == gid)
    region = stem if stem.any() else labels[1] == gid
    ys, xs = np.nonzero(region & (depth > 0))
    if not len(xs): return None
    idx = int(rng.integers(len(xs))); tx, ty = int(xs[idx]), int(ys[idx])
    factor = (float(row['sample']['camera_k'][0])/donor['fx']) * (donor['z']/float(anchor[2]))
    if not np.isfinite(factor) or factor <= 0: return None
    dh, dw = donor['mask'].shape; nw, nh = max(1, round(dw*factor)), max(1, round(dh*factor))
    if nw > 4*w or nh > 4*h or min(nw, nh) < 2: return None
    patch = cv2.resize(donor['rgb'], (nw, nh), interpolation=cv2.INTER_LINEAR)
    dz = cv2.resize(donor['depth'], (nw, nh), interpolation=cv2.INTER_NEAREST) - donor['z'] + float(anchor[2])
    mask = cv2.resize(donor['mask'], (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
    x0, y0 = tx-nw//2, ty-nh//2
    xa, ya, xb, yb = max(0,x0), max(0,y0), min(w,x0+nw), min(h,y0+nh)
    if xa >= xb or ya >= yb: return None
    sl, dl = np.s_[ya:yb,xa:xb], np.s_[ya-y0:yb-y0,xa-x0:xb-x0]
    old, leaf = depth[sl].astype(np.float32)*scale, dz[dl]
    visible = mask[dl] & np.isfinite(leaf) & (leaf >= .05) & (leaf <= 1.5) & ((old <= 0) | (leaf < old))
    if np.count_nonzero(visible) < 8 or not np.any(visible & stem[sl]): return None
    r, d, lab = rgb.copy(), depth.copy(), labels.copy()
    r[sl][visible] = patch[dl][visible]; d[sl][visible] = (leaf[visible]/scale).astype(d.dtype)
    lab[0][sl][visible] = 0; lab[2][sl][visible] = 0
    result = make_points(row['sample'], (r,d,lab,fid,gid,scale,roi))
    return None if result is None else ((result[0], r) if preview else result[0])


def augment(rows, donors, n, seed):
    count = covered = 0
    for row in rows:
        rng = np.random.default_rng(int(hashlib.sha256((str(seed)+row['id']).encode()).hexdigest()[:16], 16))
        allowed = [d for d in donors if d['id'] != row['id']]; variants = []
        for _ in range(n * 8):
            x = _variant(row, _transform(allowed[int(rng.integers(len(allowed)))], rng), rng)
            if x is not None:
                variants.append(x)
                if len(variants) == n: break
        row['leaf_variants'] = variants
        count += len(variants); covered += bool(variants)
    return dict(frames=len(rows), frames_with_variants=covered, variants=count)
