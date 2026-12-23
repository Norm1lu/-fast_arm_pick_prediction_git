"""Optional per-request learning snapshots; never used for motion decisions."""
import base64
import io
import json
import cv2
import numpy as np

MAX_SIDE = 320
MAX_JSON = 2_000_000
_FRAME_CACHE_BYTES = MAX_JSON

def _encode_one(frame, identity_suffix='', *, payloads=None):
    status, masks = frame['status'], frame['masks']
    prediction = frame.get('prediction_input')
    if (not frame.get('requested') or masks.labels is None
            or status.get('roi_truncated') and prediction is None):
        return None
    image = frame['image']
    stamp_ns = int(image.header.stamp.sec)*1_000_000_000 + int(image.header.stamp.nanosec)
    candidates = frame['candidates']
    candidate = None
    stem_id = None
    if prediction is not None:
        if (prediction.get('input_mode') != 'group_rgbd'
                or prediction.get('association_stamp_ns') != stamp_ns
                or prediction.get('association_frame_id') != image.header.frame_id):
            return None
        group_id, fruit_id = prediction.get('group_component'), 0
    elif status.get('valid') is True and len(candidates) == 1:
        candidate = candidates[0]
        if (candidate.get('group_association_verified') is not True or
            candidate.get('association_stamp_ns') != stamp_ns or
            candidate.get('association_frame_id') != image.header.frame_id):
            return None
        group_id = candidate.get('group_component')
        fruit_id = candidate.get('fruit_component')
        stem_id = candidate.get('component') if status.get('stage') == 'stem' else None
    elif status.get('stage') == 'stem' and frame.get('target') is not None:
        # Only the group and fruit have been matched to the reserved target.
        # A failed stem fit does not establish ownership of any stem instance.
        association = status.get('stem_association') or {}
        group_id, fruit_id = association.get('group'), association.get('fruit')
        records = getattr(masks, 'group_records', {})
        record = records.get(group_id)
        if record is None or record.get('fruit_id') != fruit_id:
            return None
    else:
        return None
    if (type(group_id) is not int or not 0 < group_id < 65535
            or type(fruit_id) is not int or not 0 <= fruit_id < 65535
            or fruit_id == 0 and prediction is None):
        return None
    if isinstance(masks.labels, np.ndarray) and masks.labels.ndim != 3:
        return None
    labels = tuple(np.asarray(plane) for plane in masks.labels)
    rgb, depth = np.asarray(frame['rgb']), np.asarray(frame['depth'])
    if (depth.ndim != 2 or len(labels) != 3 or any(plane.shape != depth.shape for plane in labels)
            or rgb.shape != (*depth.shape, 3)):
        return None
    if rgb.dtype != np.uint8 or np.result_type(*(plane.dtype for plane in labels)) != np.uint16:
        return None
    # Whole group and whole fruit must fit, never truncate a detector instance.
    group_mask = labels[1] == group_id
    fruit_mask = labels[0] == fruit_id if fruit_id else np.zeros(depth.shape, dtype=bool)
    if stem_id is not None:
        if not isinstance(stem_id, int) or not 0 < stem_id < 65535:
            return None
        # Never let the fitted stem influence the input crop: failures must
        # have the same fruit/group-based view as successful fits.
    if not group_mask.any() or prediction is None and not fruit_mask.any():
        return None
    x, y, box_width, box_height = cv2.boundingRect((group_mask | fruit_mask).view(np.uint8))
    height, width = depth.shape
    x0, y0 = max(0, x-8), max(0, y-8)
    x1, y1 = min(width, x+box_width+8), min(height, y+box_height+8)
    max_side = 640 if prediction is not None else MAX_SIDE
    if x1-x0 > max_side or y1-y0 > max_side:
        return None
    # Only the array bytes depend solely on the crop. Validate each owner
    # above and keep separate sample IDs and evidence even on a cache hit.
    roi = (x0, y0, x1, y1)
    payload = payloads.get(roi) if payloads is not None else None
    if payload is None:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, rgb=rgb[y0:y1,x0:x1], depth=depth[y0:y1,x0:x1],
                            labels=np.stack([plane[y0:y1,x0:x1] for plane in labels]))
        payload = base64.b64encode(buffer.getvalue()).decode('ascii')
        if payloads is not None and len(payload) + sum(map(len, payloads.values())) <= _FRAME_CACHE_BYTES:
            payloads[roi] = payload
    info = frame['info']
    value = dict(schema_version=1, sample_id=f'{image.header.frame_id}:{status.get("request_id")}:{stamp_ns}{identity_suffix}',
        request_id=status.get('request_id'), stage=status.get('stage'), capture_stamp_ns=stamp_ns,
        camera_frame=image.header.frame_id, depth_stamp_ns=status.get('depth_stamp_ns'), association_verified=True,
        stem_association_verified=bool(candidate is not None and status.get('stage') == 'stem'),
        group_component=group_id, fruit_component=fruit_id, stem_component=stem_id,
        roi_xyxy=list(roi), roi_policy='fruit_group_v1', image_width=width, image_height=height,
        camera_k=list(info.k), camera_d=list(info.d), distortion_model=info.distortion_model,
        depth_scale_m=float(frame['scale']), rgb_encoding='rgb8',
        candidate={k:v for k,v in candidate.items() if k != 'centerline_pixels' and not k.startswith('_')} if candidate else None,
        reason=status.get('reason'), payload_format='npz-base64-v1', payload=payload)
    if prediction is not None:
        value.update(input_mode='group_rgbd', roi_policy='group_rgbd_v1',
                     group_reference_camera_m=prediction['reference_point_m'])
    # Fruit anchor and TF are from this captured frame, not a later robot pose.
    # They are optional: unavailable coordinates are never substituted.
    try:
        record = getattr(masks, 'group_records', {}).get(group_id) or {}
        fruit_point = (record.get('fruit') or {}).get('point_m')
        if fruit_point is None and candidate is not None:
            fruit_point = candidate.get('association_fruit_point_m', candidate.get('fruit_point_m'))
        fp = np.asarray(fruit_point, dtype=float)
        if fp.shape == (3,) and np.isfinite(fp).all() and fp[2] > 0:
            value['fruit_point_camera_m'] = fp.tolist()
    except (TypeError,ValueError):
        pass
    try:
        rotation, translation = frame.get('pose')
        rotation, translation = np.asarray(rotation,dtype=float), np.asarray(translation,dtype=float)
        if (rotation.shape == (3,3) and translation.shape == (3,)
                and np.isfinite(rotation).all() and np.isfinite(translation).all()
                and np.allclose(rotation.T@rotation,np.eye(3),atol=1e-3)
                and np.isclose(np.linalg.det(rotation),1,atol=1e-3)):
            value['camera_to_chassis'] = dict(rotation=rotation.tolist(),
                translation_m=translation.tolist(),stamp_ns=stamp_ns,frame_id=image.header.frame_id)
    except (TypeError,ValueError):
        pass
    # Only metadata produced after the confirmed backup's exact frame/TF
    # reprojection is eligible. An unavailable label never suppresses the sample.
    fitted = getattr(masks, 'learning_fitted_stems', {}).get(group_id)
    if candidate is not None and status.get('stage') in ('group', 'fruit') and isinstance(fitted, dict):
        try:
            px, py = map(float, fitted['pixel'])
            stem = fitted['stem_component']
            backup = candidate.get('stem_backup') or {}
            u, v = int(np.rint(px)), int(np.rint(py))
            if (np.isfinite([px, py]).all() and x0 <= px < x1 and y0 <= py < y1
                    and 0 <= u < width and 0 <= v < height and labels[1][v, u] == group_id
                    and fitted.get('stamp_ns') == stamp_ns and fitted.get('frame_id') == image.header.frame_id
                    and fitted.get('group_component') == group_id and fitted.get('fruit_component') == fruit_id
                    and fitted.get('group_association_verified') is True
                    and fitted.get('central_region_verified') is True and fitted.get('source') == 'stem_backup'
                    and backup.get('stamp_ns') == stamp_ns and backup.get('group_component') == group_id
                    and backup.get('group_association_verified') is True
                    and backup.get('central_region_verified') is True
                    and type(stem) is int and 0 < stem < 65535):
                region = labels[2][y0:y1, x0:x1] == stem
                z = depth[y0:y1, x0:x1][region].astype(np.float64) * float(frame['scale'])
                valid = np.isfinite(z) & (z >= .05) & (z <= 1.5)
                if np.count_nonzero(valid) >= 12:
                    value['fitted_stem'] = dict(fitted)
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    result = json.dumps(value, separators=(',', ':'), allow_nan=False)
    return result if len(result.encode('utf-8')) <= MAX_JSON else None


def encode_sample(frame):
    """Backward compatible single-candidate encoder."""
    return _encode_one(frame)


def encode_samples(frame):
    """Encode bounded per-fruit views on the existing asynchronous display worker."""
    status = frame.get('status') or {}
    candidates = frame.get('candidates') or []
    result, seen = [], set()
    payloads = {}  # Shallow per-owner views below share this frame's RGB, depth and label planes.
    if status.get('valid') is True and status.get('stage') in ('group','fruit') and len(candidates) > 1:
        for candidate in candidates[:32]:
            if not isinstance(candidate, dict):
                continue
            group, fruit = candidate.get('group_component'), candidate.get('fruit_component')
            if type(group) is not int or type(fruit) is not int or group <= 0 or fruit <= 0:
                continue
            if (group, fruit) in seen:
                continue
            seen.add((group, fruit))
            one = dict(frame, candidates=[candidate])
            try:
                encoded = _encode_one(one, f':g{group}:f{fruit}', payloads=payloads)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if encoded is not None:
                result.append(encoded)
    else:
        encoded = _encode_one(frame, payloads=payloads)
        if encoded is not None:
            result.append(encoded)
    groups = status.get('model_groups', [])
    if status.get('model_association'):
        groups = [status['model_association']]
    for entry in groups[:32]:
        group = entry.get('group_component')
        if (group, 0) in seen:
            continue
        seen.add((group, 0))
        encoded = _encode_one(dict(frame, prediction_input=entry), f':g{group}:group_rgbd',
                              payloads=payloads)
        if encoded is not None:
            result.append(encoded)
    return result
