"""Bind a measured fruit and stem to one detector group in the same RGB-D frame."""
from collections import Counter

import numpy as np
from .instance_masks import AMBIGUOUS, as_frame_masks, project, in_central_region, overlap_at


def overlapping_fruits(region, fruit_labels, fruit_areas):
    """Return fruit IDs with at least 20% overlap and the pixel counts by ID."""
    counts = np.bincount(fruit_labels[region], minlength=len(fruit_areas))
    # Label zero is the background.
    areas = fruit_areas[1:]
    ids = np.flatnonzero((areas >= 100) & (counts[1:] >= .20 * areas)) + 1
    return ids, counts


def _instance_mask(labels, stats, instance):
    """Keep full-frame coordinates but compare pixels only inside the instance bounds."""
    x, y, w, h = stats[instance, :4]
    region = np.s_[y:y+h, x:x+w]
    mask = np.zeros(labels.shape, dtype=bool)
    np.equal(labels[region], instance, out=mask[region])
    return mask


def fruit_groups(masks, fruits, *, diagnostics=None):
    masks = as_frame_masks(masks)
    if masks.labels is None:
        return {}, 'instance_masks_required'
    _, gl, gs, _ = masks.components(1)
    _, fl, fs, _ = masks.components(0)
    records = {}
    # The predictor also needs rejected groups' visible fruit IDs. Keep just
    # the IDs for this exposure, not a second collection of full-frame masks.
    masks.group_fruit_ids = {}
    by_id = {f['component']: f for f in fruits if f.get('position_valid')}
    for gid in np.flatnonzero(gs[:, 4] >= 100):
        if gid == 0:
            continue
        x, y, w, h = gs[gid, :4]
        region = gl[y:y+h, x:x+w] == gid
        overlaps, counts = overlapping_fruits(region, fl[y:y+h, x:x+w], fs[:, 4])
        masks.group_fruit_ids[int(gid)] = overlaps
        if len(overlaps) != 1:
            if diagnostics is not None:
                diagnostics.append(dict(group=int(gid), reason='multiple_fruits_in_group' if overlaps.size else
                    'no_fruit_in_group', fruits=overlaps.tolist()))
            continue
        fid = overlaps[0]
        if fid not in by_id or counts[fid] < .80 * fs[fid, 4]:
            if diagnostics is not None:
                diagnostics.append(dict(group=int(gid), fruit=int(fid),
                    reason='fruit_depth_or_border_rejected' if fid not in by_id else 'fruit_not_contained_in_group',
                    contained_fraction=round(float(counts[fid]/fs[fid,4]),4)))
            continue
        records[int(gid)] = dict(group_id=int(gid), fruit_id=int(fid),
            fruit=by_id[fid], stem_labels=masks.labels[2])
    # A fruit assigned to multiple group instances has no unique owner.
    counts = Counter(r['fruit_id'] for r in records.values())
    if diagnostics is not None:
        diagnostics.extend(dict(group=gid,fruit=r['fruit_id'],reason='fruit_has_multiple_groups')
                           for gid,r in records.items() if counts[r['fruit_id']] != 1)
    records = {gid: r for gid, r in records.items() if counts[r['fruit_id']] == 1}
    if not records:
        return {}, 'no_group_with_unique_fruit'
    for gid, record in records.items():
        record['fruit_mask'] = _instance_mask(fl, fs, record['fruit_id'])
        record['mask'] = _instance_mask(gl, gs, gid)
    return records, None


def _interior(labels, u, v, half_width, instance):
    height, width = labels.shape
    return (half_width <= u < width - half_width and half_width <= v < height - half_width
            and np.all(labels[v-half_width:v+half_width+1, u-half_width:u+half_width+1] == instance))


def _anchor_depth(depth, depth_scale, shape, u, v, expected):
    """Check a 5x5 depth patch after the larger fruit interior is confirmed."""
    try:
        scale = float(depth_scale)
        image = np.asarray(depth)
        if not np.isfinite(scale) or scale <= 0 or image.shape != shape:
            return None
        patch = image[v-2:v+3, u-2:u+3].astype(float) * scale
    except (TypeError, ValueError, OverflowError):
        return None
    usable = patch[np.isfinite(patch) & (patch > 0.)]
    if len(usable) < 16:
        return None
    median = float(np.median(usable))
    mad = float(np.median(np.abs(usable - median)))
    if abs(median - expected) <= .005 and mad <= .003:
        return dict(depth_m=median, depth_mad_m=mad)
    return None


def select_group(records, target, info, masks, match_radius=.025, *, depth=None, depth_scale=None):
    point = np.asarray(target['point_m'], float)
    pixel = project(point, info)
    height, width = masks[0].shape
    if pixel is None or not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
        return None, 'reserved_fruit_outside_image'
    u, v = np.rint(pixel).astype(int)
    u, v = min(u, width-1), min(v, height-1)
    # Connected-component labels erase overlaps to zero. An explicit overlap
    # at the reserved pixel is not empty space for depth-only reassignment.
    if masks.labels is not None and (overlap_at(masks.labels[0], u, v)
                                     or overlap_at(masks.labels[1], u, v)):
        return None, 'reserved_fruit_group_ambiguous'
    _, fl, _, _ = masks.components(0)
    # The saved point is a surface measurement from another view. Project the
    # EXISTING 3-D matching radius rather than imposing an unrelated 2 px gate.
    # Ownership and the unique 3-D match below remain mandatory.
    radius = min(match_radius, float(target['radius_m']))
    focal = max(float(info.k[0]), float(info.k[4]))
    pixels = max(2, int(np.ceil(focal*radius/max(point[2]-radius, .001))))
    # Only membership matters. A histogram avoids sorting the entire crop
    # and is unnecessary if there are no measurable fruit groups.
    if records:
        crop = fl[max(0, v-pixels):v+pixels+1, max(0, u-pixels):u+pixels+1]
        nearby = np.bincount(crop.ravel())
    ranked = []
    for record in records.values():
        fid = record['fruit_id']
        if not 0 < fid < len(nearby) or not nearby[fid]:
            continue
        distance = float(np.linalg.norm(np.asarray(record['fruit']['point_m'])-point))
        if distance <= radius:
            ranked.append((distance, record))
    ranked.sort(key=lambda x: x[0])
    # A fruit whose depth or group failed validation still occupies its image
    # pixels. An anchor clearly inside it must not jump to the only usable
    # neighbour, or to a depth-only group when *no* fruit validated.
    projected = int(fl[v, u])
    if (projected and (not ranked or projected != ranked[0][1]['fruit_id'])
            and _interior(fl, u, v, 2, projected)):
        return None, 'reserved_fruit_group_ambiguous'
    if not ranked:
        return None, 'reserved_fruit_group_not_observed'
    # A visible fruit without a usable group still competes for this anchor.
    # Filtering it out first can silently transfer the target to its neighbour.
    distance, best = ranked[0]
    for fruit in getattr(masks, 'fruit_candidates', ()):
        if (fruit.get('position_valid') and fruit['component'] != best['fruit_id']
                and np.linalg.norm(np.asarray(fruit['point_m']) - point) <= distance + .005):
            return None, 'reserved_fruit_group_ambiguous'
    if len(ranked) > 1:
        # Crowded view: resolve only if independent image and depth evidence
        # identify the same clearly separated closest owned fruit. Never pick
        # merely the nearest candidate when the anchor could hit a neighbour.
        margin = ranked[1][0] - distance
        if distance > .008 or margin < .010 or not _interior(fl, u, v, 5, best['fruit_id']):
            return None, 'reserved_fruit_group_ambiguous'
        evidence = _anchor_depth(depth, depth_scale, (height, width), u, v, point[2])
        if evidence is None:
            return None, 'reserved_fruit_group_ambiguous'
        evidence.update(method='interior_depth_and_separation',
                        anchor_pixel=[int(u), int(v)], distance_m=distance,
                        next_distance_m=ranked[1][0])
        return dict(best, anchor_match_evidence=evidence), None
    return best, None


def owned_stem_id(masks, record, *, reject_crossings=False):
    """Find one uniquely owned original stem, without copying its image plane."""
    if not hasattr(masks, 'stem_owners'):
        _, labels, stats, _ = masks.components(2)
        _, gl, gs, _ = masks.components(1)
        group_ids = [int(g) for g in np.flatnonzero(gs[:,4] >= 100) if g]
        masks.stem_owners = {}
        masks.crossing_stem_groups = set()
        masks.stem_owner_evidence = []
        for sid in np.flatnonzero(stats[:, 4] >= 40):
            if sid == 0:
                continue
            x, y, w, h = stats[sid, :4]
            region = labels[y:y+h, x:x+w] == sid
            overlaps = np.bincount(gl[y:y+h, x:x+w][region], minlength=len(gs))
            ratios = [(float(overlaps[gid]) / stats[sid,4], gid)
                      for gid in group_ids]
            ratios.sort(reverse=True)
            unique = bool(ratios and ratios[0][0] >= .70 and (len(ratios) == 1 or ratios[1][0] < .20))
            masks.stem_owner_evidence.append(dict(stem=int(sid), pixels=int(stats[sid,4]),
                owner=ratios[0][1] if unique else None,
                overlaps=[dict(group=gid, fraction=round(ratio, 4)) for ratio, gid in ratios[:3]]))
            if unique:
                masks.stem_owners.setdefault(ratios[0][1], []).append(int(sid))
            elif len(ratios) >= 2 and ratios[1][0] >= .20:
                masks.crossing_stem_groups.update(gid for ratio, gid in ratios if ratio >= .20)
    owned = masks.stem_owners.get(record['group_id'], [])
    if reject_crossings and record['group_id'] in masks.crossing_stem_groups:
        return None, 'selected_group_stem_ambiguous'
    if not owned:
        return None, 'no_stem_in_selected_group'
    if len(owned) > 1:
        return None, 'selected_group_stem_ambiguous'
    return int(owned[0]), None


def owned_stem_labels(masks, record):
    """Return only the unique owned stem; a crossing neighbour is never clipped in."""
    stem_id, reason = owned_stem_id(masks, record)
    if stem_id is None:
        return None, reason
    labels = masks.components(2)[1]
    return np.where(labels == stem_id, labels, 0), None


def verify_cut(candidate, record, target, info, shape, ratio, stamp_ns, frame_id):
    pixel = project(candidate['point_m'], info)
    if not in_central_region(pixel, shape, ratio):
        return None, 'stem_cut_outside_central_region'
    u, v = np.rint(pixel).astype(int)
    if not record['mask'][v, u]:
        return None, 'stem_cut_outside_selected_group'
    # Check the actual projected point, including any temporally fused point.
    # Fitting uses cleaned component labels, which drop overlapping pixels.
    if overlap_at(record.get('stem_labels'), u, v):
        return None, 'selected_group_stem_ambiguous'
    local = np.asarray(candidate.get('centerline_pixels', [candidate['pixel']]), float)
    if local.ndim != 2 or local.shape[1] != 2 or not np.isfinite(local).all():
        return None, 'invalid_stem_cut_pixels'
    local = local[np.linalg.norm(local-pixel, axis=1) <= 8]
    if not len(local):
        return None, 'no_local_stem_group_support'
    xy = np.rint(local).astype(int)
    height, width = shape
    if np.any((xy[:,0]<0)|(xy[:,0]>=width)|(xy[:,1]<0)|(xy[:,1]>=height)):
        return None, 'stem_cut_pixels_outside_image'
    if np.mean(record['mask'][xy[:,1], xy[:,0]]) < .80:
        return None, 'stem_cut_band_outside_selected_group'
    if not all(in_central_region(p, shape, ratio) for p in local):
        return None, 'stem_cut_band_outside_central_region'
    return dict(candidate, group_association_verified=True, central_region_verified=True,
        anchor_match_evidence=record.get('anchor_match_evidence'),
        group_component=record['group_id'], fruit_component=record['fruit_id'],
        association_stamp_ns=int(stamp_ns), association_frame_id=frame_id,
        reserved_fruit_point_m=list(target['point_m']),
        association_fruit_point_m=list(record['fruit']['point_m']),
        cut_projection_pixel=pixel.tolist()), None


def _foreground_fruit(fruit, fid, u, v, depth, scale, expected, radius):
    """A clipped berry can block the target even inside the sensor's blind range.

    Require a connected, depth-consistent foreground patch in the SAME contour
    as the projected anchor. This evidence only vetoes a cut and permits review.
    """
    import cv2
    if (depth is None or np.shape(depth) != fruit.shape or scale is None or not np.isfinite(scale)
            or scale <= 0 or not np.isfinite(expected) or expected <= radius):
        return False
    # One detector ID may include disconnected fragments.
    mask = (fruit == fid).view(np.uint8)
    _, _, _, (x, y, w, h) = cv2.floodFill(mask, None, (u, v), 2)
    region = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
    mask, fruit = mask[region], fruit[region]
    z = np.asarray(depth)[region].astype(np.float32, copy=False) * scale
    # Allow two pixels for depth registration on the occluding rim. Require
    # overlap inside the component and never borrow another instance's points.
    component = mask == 2
    rim = cv2.dilate(component.view(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    front = (component | (rim & (fruit == 0))) & (z >= .05) & (z < expected - radius)
    if np.count_nonzero(front) < 24:
        return False
    count, labels, stats, _ = cv2.connectedComponentsWithStats(front.view(np.uint8))
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < 24 or min(w, h) < 3:
            continue
        region = np.s_[y:y+h, x:x+w]
        patch = labels[region] == i
        if np.count_nonzero(patch & component[region]) < 3:
            continue
        values = z[region][patch]
        if np.median(np.abs(values - np.median(values))) <= .003:
            return True
    return False


def _anchor_obstruction(masks, anchor, info, u, v, depth, scale, radius):
    """Collect negative evidence only. No foreground depth can locate a cut."""
    import cv2
    fruit, groups, _ = masks.labels
    if (groups[v, u] or np.shape(depth) != fruit.shape or scale is None
            or not np.isfinite(scale) or scale <= 0 or anchor[2] <= radius):
        return None
    # Examine at most 8 mm on either side. This is a veto, never a replacement
    # for the depth measured at the projected anchor.
    r = min(32, int(round(min(info.k[0], info.k[4]) * .008 / anchor[2])))
    h, w = fruit.shape
    if r < 6 or not (r <= u < w-r and r <= v < h-r):
        return None
    crop = np.s_[v-r:v+r+1, u-r:u+r+1]
    z = depth[crop].astype(np.float32) * scale
    if not .05 <= z[r, r] < anchor[2] - max(radius, .025):
        return None
    owners = [c for c in getattr(masks, 'fruit_candidates', ())
              if c.get('position_valid') and not c.get('touches_image_border')
              and np.linalg.norm(np.asarray(c['point_m']) - anchor) <= radius]
    if len(owners) != 1:
        return None
    gap = float(np.linalg.norm(np.asarray(owners[0]['point_m']) - anchor))
    if gap > .010:
        return None
    fid = owners[0]['component']
    yy, xx = np.ogrid[-r:r+1, -r:r+1]
    disk = xx**2 + yy**2 <= r*r
    ids = fruit[crop]
    if np.any(disk & (ids != 0) & (ids != fid)) or np.any(groups[crop][disk]):
        return None
    front = (disk & (z >= .05) & (z < anchor[2] - max(radius, .025))
             & (np.abs(z - z[r, r]) <= .003)).view(np.uint8)
    if cv2.floodFill(front, None, (r, r), 2)[0] < 24 or np.count_nonzero(
            front[r-2:r+3, r-2:r+3] == 2) < 16:
        return None
    supported = disk & (ids == fid) & (np.abs(z - anchor[2]) <= .005)
    interior = cv2.erode(supported.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    # Require real, spatially supported returns on opposite sides of the
    # obstruction. A single nearby fragment cannot request a new approach.
    def straddles(x, y):
        band = interior & (np.abs(y) <= r // 3)
        return (np.count_nonzero(band & (x < -(r // 3))) >= 12
                and np.count_nonzero(band & (x > r // 3)) >= 12)
    if np.count_nonzero(interior) < 12:
        return None
    return dict(split=bool(straddles(xx, yy) or straddles(yy, xx)), gap_mm=gap * 1000.,
                front_mm=float(z[r, r]) * 1000., anchor_mm=float(anchor[2]) * 1000.)


def clearer_review_heading(anchor, info, depth, scale, rotation):
    """Rank the two permitted yaw changes by measured foreground parallax.

    The optical axis stays centred on the fruit. Reproject foreground returns
    relative to that pivot and count blockers within 6 mm of the stem search
    region. This is only a view preference, never a visibility certificate.
    """
    u, v = np.rint(project(anchor, info)).astype(int)
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    h, w = depth.shape
    left, top = max(u - 160, 0), max(v - 180, 0)
    crop = depth[top:min(v + 48, h):4, left:min(u + 160, w):4]
    z = crop.astype(float) * scale
    y, x = np.nonzero((z >= .05) & (z < anchor[2] - .025))
    if x.size < 16:
        return 12
    z = z[y, x]
    xyz = np.column_stack(((left + x*4 - cx)*z/fx, (top + y*4 - cy)*z/fy, z))
    up = rotation[2]
    shaft = anchor + np.arange(0., .041, .005)[:, None]*up

    def blockers(angle):
        c, s = np.cos(angle), np.sin(angle)
        yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        moved = anchor + (xyz-anchor) @ (rotation.T @ yaw @ rotation)
        moved = moved[moved[:, 2] > .01]
        rays = moved[:, :2] / moved[:, 2, None]
        return sum(np.count_nonzero((moved[:, 2] < p[2] - .010) &
                   (np.square(rays*p[2] - p[:2]).sum(axis=1) < .006**2)) for p in shaft)

    # Prefer the usual order on ties and weak evidence.
    return -12 if blockers(np.deg2rad(-12)) + 12 < blockers(np.deg2rad(12)) else 12


def blocked_anchor_depth(anchor, info, depth, scale):
    """Confirm a coherent foreground surface, never the position of the fruit."""
    pixel = project(anchor, info)
    if pixel is None or depth is None or scale is None or np.ndim(depth) != 2:
        return False
    x, y = map(int, np.rint(pixel))
    if not (2 <= x < depth.shape[1]-2 and 2 <= y < depth.shape[0]-2):
        return False
    z = depth[y-2:y+3, x-2:x+3].astype(float)*scale
    return bool(.05 <= z[2, 2] < anchor[2] - .025 and
                np.count_nonzero(np.abs(z - z[2, 2]) <= .003) >= 16)


def neighbouring_fruit_spans(masks, record, info, depth, scale, *, mixed_spans=None):
    """Exact neighbouring pixels for checking a later projection, never cut support.

    Return bounded [row, start, stop, instance] runs near the selected group.
    A label may cover a depth hole at a silhouette edge. Require measured depth
    on that same instance immediately around it, without filling the hole.
    """
    import cv2
    fruit = masks.labels[0]
    z0 = record['matched_reference_point_m'][2]
    pad = min(32, int(round(.008 * min(info.k[0], info.k[4]) / z0)))
    x, y, w, h = record['bbox_xywh']
    fid = masks.group_records[record['group_component']]['fruit_id']
    runs = []
    kernel = np.ones((3, 3), np.uint8)
    for candidate in masks.fruit_candidates:
        other = candidate['component']
        if other in (0, fid, AMBIGUOUS) or candidate.get('touches_image_border'):
            continue
        mixed = not candidate.get('position_valid')
        if mixed and (mixed_spans is None or candidate.get('depth_rejection') != 'mixed_or_unreliable_centre_depth'):
            continue
        # Restrict work to the intersection of two already computed boxes.
        a, b, width, height = candidate['bbox_xywh']
        left, top = max(a, x-pad), max(b, y-pad)
        right, bottom = min(a+width, x+w+pad), min(b+height, y+h+pad)
        if right <= left or bottom <= top:
            continue
        crop = np.s_[top:bottom, left:right]
        mask = fruit[crop] == other
        z = depth[crop].astype(np.float32) * scale
        if mixed:
            # A crossed centre is unusable for localisation. Only an exact
            # pixel with its own depth and independent fruit AND group masks
            # may veto a failed hint. Never assign this berry an XYZ centre.
            memberships = getattr(masks, 'group_fruit_ids', {})
            groups = [gid for gid, ids in memberships.items() if other in ids]
            if (len(groups) != 1 or groups[0] == record['group_component']
                    or len(memberships[groups[0]]) != 1):
                continue
            gid = groups[0]
            mask &= masks.labels[1][crop] == gid
            valid = (mask & (z >= z0 + .025) & (z <= 1.5)).view(np.uint8)
            if np.count_nonzero(valid) < 24:
                continue
            window = np.ones((11, 11), np.uint8)
            low = cv2.erode(np.where(valid, z, np.float32(2.)), window)
            high = cv2.dilate(np.where(valid, z, np.float32(0.)), window)
            # The exact projected pixel must be part of a contiguous 3x3
            # patch. Scattered returns elsewhere in the window cannot vote.
            patch = cv2.morphologyEx(valid, cv2.MORPH_OPEN, kernel,
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
            count = cv2.boxFilter(valid, -1, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT)
            witness = (patch != 0) & (high - low <= .010) & (count >= 24)
            edges = np.diff(witness.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
            rows, start = np.nonzero(edges == 1)
            if len(mixed_spans) + len(rows) <= 96:
                for row, lo, hi in zip(rows, start, np.nonzero(edges == -1)[1]):
                    mixed_spans.append([int(row)+top, int(lo)+left, int(hi)+left, int(other), int(gid),
                                        int(1000 * low[row, lo:hi].min())])
            continue
        valid = (mask & (z >= .05) & (z <= 1.5)
                 & (np.abs(z - candidate['point_m'][2]) <= .025)).view(np.uint8)
        # Reject isolated returns and high-frequency depth speckle, including
        # when the neighbouring instance has a valid centre far from this edge.
        inside = cv2.erode(valid, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        smooth = inside & ((cv2.dilate(z, kernel) - cv2.erode(z, kernel)) <= .006)
        supported = cv2.boxFilter(smooth, -1, (9, 9), normalize=False, borderType=cv2.BORDER_CONSTANT)
        close = cv2.boxFilter(valid, -1, (5, 5), normalize=False, borderType=cv2.BORDER_CONSTANT)
        witness = mask & (supported >= 8) & (close >= 4)
        edges = np.diff(witness.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
        rows, start = np.nonzero(edges == 1)
        if len(runs) + len(rows) > 96:
            return []
        stop = np.nonzero(edges == -1)[1]
        runs.extend([int(row)+top, int(lo)+left, int(hi)+left, int(other)]
                    for row, lo, hi in zip(rows, start, stop))
    return runs


def recheck_fruit(masks, target, info, depth, scale, match_radius):
    """Independently reidentify one measured berry, without using a proposed stem.

    A missing detector group is not evidence for a neighbour. A fruit with
    rejected depth or a clipped contour is still a competitor, never an owner.
    """
    def reject(reason, conflict=False):
        return dict(method='anchor_depth_contour', verified=False, conflict=conflict, reason=reason)

    if masks.labels is None:
        return reject('instance_masks_required')
    anchor = np.asarray(target['point_m'], float)
    pixel = project(anchor, info)
    shape = masks[0].shape
    if pixel is None or not np.isfinite(pixel).all() or not in_central_region(pixel, shape, 1.):
        return reject('anchor_outside_image')
    u, v = map(int, np.rint(pixel))
    fruit, groups, _ = masks.labels
    if overlap_at(fruit, u, v) or overlap_at(groups, u, v):
        return reject('overlapping_instances', True)
    fid = int(fruit[v, u])
    radius = min(float(target['radius_m']), float(match_radius))
    if not fid:
        obstruction = _anchor_obstruction(masks, anchor, info, u, v, depth, scale, radius)
        if obstruction and obstruction['split'] and obstruction['gap_mm'] <= 8.:
            return reject('occluded_fruit_at_anchor', True)
        evidence = reject('anchor_not_inside_contour')
        if obstruction:
            evidence['obstruction'] = obstruction
        return evidence
    if not _interior(fruit, u, v, 5, fid):
        return reject('anchor_not_inside_contour')
    candidates = getattr(masks, 'fruit_candidates', ())
    owner = next((f for f in candidates if f['component'] == fid), None)
    if owner is None or not owner.get('position_valid') or owner.get('touches_image_border'):
        if (owner is not None and owner.get('touches_image_border')
                and _foreground_fruit(fruit, fid, u, v, depth, scale, anchor[2], max(.025, radius))):
            return reject('foreground_fruit_at_anchor', True)
        return reject('invalid_fruit_surface')
    reference = np.asarray(owner['point_m'], float)
    gap = float(np.linalg.norm(reference - anchor))
    if not np.isfinite(gap) or gap > min(radius, .012):
        return reject('projected_fruit_is_distant', conflict=np.isfinite(gap) and gap > radius)
    # A merged group, a clipped co-owner or differing group assignments
    # cannot be resolved by simply choosing the closest surface.
    membership = getattr(masks, 'group_fruit_ids', {})
    containing = [gid for gid, ids in membership.items() if fid in ids]
    if any(len(membership[g]) != 1 for g in containing):
        return reject('multiple_fruits_in_group', True)
    if len(containing) > 1:
        return reject('fruit_has_multiple_groups', True)
    if groups[v, u] and int(groups[v, u]) not in containing:
        return reject('foreign_group_at_anchor', True)
    for other in candidates:
        if other['component'] == fid or not other.get('position_valid'):
            continue
        other_gap = float(np.linalg.norm(np.asarray(other['point_m'])-anchor))
        if other_gap <= radius and (other_gap - gap < .010 or gap > .008):
            return reject('competing_fruit_surface', True)
    evidence = _anchor_depth(depth, scale, shape, u, v, anchor[2])
    if evidence is None:
        return reject('anchor_depth_disagreement')
    return dict(method='anchor_depth_contour', verified=True, conflict=False, fruit=fid,
                fruit_point_m=reference.tolist(), anchor_pixel=[u, v], distance_m=gap,
                reserved_point_m=anchor.tolist(), **evidence)


def competing_surface(masks, record, depth, scale):
    """Find a second fruit, shaft or distinct surface inside the selected berry.

    Only used after both measurement attempts failed. In particular a hole,
    a smooth contour or a leaf outside the berry is not a second owner.
    """
    import cv2
    fruit, _, stems = masks.labels
    group = record['mask']
    x, y, w, h = cv2.boundingRect(group.view(np.uint8))
    if not w or not h:
        return None
    region = np.s_[y:y+h, x:x+w]
    fruit, stems, group, depth = fruit[region], stems[region], group[region], depth[region]
    other = (fruit != 0) & (fruit != record['fruit_id']) & group
    if np.count_nonzero(other) >= 24:
        return 'competing_fruit_in_group'
    ids, counts = np.unique(stems[group], return_counts=True)
    substantial = ids[(ids != 0) & (counts >= 5)]
    if len(substantial) > 1 or 65535 in substantial:
        return 'competing_stems_in_group'
    # Match the PointNet scene check. Only count edges with two smooth,
    # contiguous depth samples on BOTH sides, wholly inside the fruit.
    body = group & (fruit == record['fruit_id'])
    bounds = cv2.boundingRect(body.view(np.uint8))
    x, y, w, h = bounds
    if w < 4 or h < 4:
        return None
    z = depth[y:y+h, x:x+w].astype(np.float32) * scale
    valid = body[y:y+h, x:x+w] & np.isfinite(z) & (z >= .05) & (z <= 1.5)
    inner = cv2.erode(valid.view(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    def steps(mask):
        total = 0
        for surface, values in ((mask, z), (mask.T, z.T)):
            ok = surface[1:] & surface[:-1]
            delta = np.abs(np.diff(values, axis=0))
            smooth = ok & (delta < .004)
            total += np.count_nonzero(smooth[:-2] & (delta[1:-1] > .010) & smooth[2:])
        return total
    if steps(inner) >= 4 or steps(valid) >= 24:
        return 'distinct_fruit_depth_surfaces'
    return None
