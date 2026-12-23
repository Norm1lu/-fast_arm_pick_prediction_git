"""Fast group screening and fruit surface localization from selected mask pixels."""
import cv2
import numpy as np
from .stem_picking import deproject
from .target_selection import select_candidates
from .instance_masks import as_frame_masks, project
from .group_association import fruit_groups, overlapping_fruits, owned_stem_id, select_group


def _surface_reference(region, x0, y0, depth, scale, info, min_depth, max_depth):
    interior = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8))
    v, u = np.nonzero(interior)
    if len(u) < 40:
        return None, "insufficient_interior_pixels"
    u, v = u + x0, v + y0
    z = depth[v, u].astype(np.float32) * scale
    good = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    fraction = float(good.mean())
    if fraction < 0.70 or np.count_nonzero(good) < 40:
        return None, "insufficient_valid_depth"
    if fraction < 1.:
        u, v, z = u[good], v[good], z[good]
    # Select an actual interior pixel near the mask's robust image centre.
    # nonzero enumerates in row order, preserved by the valid-depth filter.
    # Read both middle rows to match np.median for even-sized masks.
    mid_row = (int(v[(len(v) - 1) // 2]) + int(v[len(v) // 2])) * .5
    middle = np.array([np.median(u), mid_row])
    index = int(np.argmin((u - middle[0]) ** 2 + (v - middle[1]) ** 2))
    px, py = int(u[index]), int(v[index])
    local = (np.abs(u - px) <= 4) & (np.abs(v - py) <= 4)
    zs = z[local]
    if len(zs) < 16:
        return None, "insufficient_centre_depth"
    median = float(np.median(zs))
    mad = float(np.median(np.abs(zs - median)))
    inliers = np.abs(zs - median) <= max(0.003, 3 * 1.4826 * mad)
    if inliers.mean() < 0.80 or mad > 0.003:
        return None, "mixed_or_unreliable_centre_depth"
    zz = median if inliers.all() else float(np.median(zs[inliers]))
    xyz = deproject([px], [py], [zz], info.k, info.d, info.distortion_model)[0]
    return {"point_m": xyz.astype(float).tolist(), "pixel": [px, py],
            "valid_depth_fraction": fraction, "depth_support_points": int(inliers.sum()),
            "local_depth_mad_mm": mad * 1000,
            "point_reference": "visible_surface_at_mask_centre"}, None


def group_prediction_inputs(masks, depth, scale, info, image, min_depth, max_depth,
                            target=None, match_radius=.025, *, conflicts=None):
    """Describe measured groups for the separate, explicitly enabled predictor."""
    _, labels, stats, _ = masks.components(1)
    if np.shape(depth) != labels.shape:
        return []
    stamp = image.header.stamp.sec * 10**9 + image.header.stamp.nanosec
    result = []
    selected = None
    records = getattr(masks, 'group_records', {})
    visible_fruits = getattr(masks, 'group_fruit_ids', {})
    if target is not None:
        selected, reason = select_group(records, target, info, masks, match_radius,
                                        depth=depth, depth_scale=scale)
        if reason not in (None, 'reserved_fruit_group_not_observed'):
            if conflicts is not None and reason == 'reserved_fruit_group_ambiguous':
                conflicts.append(reason)
            return []
        anchor = np.asarray(target['point_m'], dtype=float)
        radius = min(match_radius, float(target['radius_m']))
    for group_id in np.flatnonzero(stats[:, 4] >= 100):
        if group_id == 0 or (selected is not None and group_id != selected['group_id']):
            continue
        x, y, width, height = map(int, stats[group_id, :4])
        record = records.get(group_id)
        crop = np.s_[y:y + height, x:x + width]
        region = record['mask'][crop] if record is not None and 'mask' in record else labels[crop] == group_id
        fruits = visible_fruits.get(group_id)
        if fruits is None:
            _, fruit_labels, fruit_stats, _ = masks.components(0)
            fruits, _ = overlapping_fruits(region, fruit_labels[crop], fruit_stats[:, 4])
        # A visible fruit with unresolved ownership needs another view. Only
        # fruit-free groups may use the depth-only match to a reserved target.
        if len(fruits) and (len(fruits) != 1 or record is None
                            or record['fruit_id'] != fruits[0]
                            or target is not None and selected is None):
            continue
        rows, columns = np.nonzero(region)
        z = depth[rows + y, columns + x].astype(np.float32) * scale
        valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
        rows, columns, z = rows[valid], columns[valid], z[valid]
        if len(z) < 24:
            continue
        indices = np.linspace(0, len(z) - 1, min(512, len(z)), dtype=np.int64)
        xyz = deproject(columns[indices] + x, rows[indices] + y, z[indices],
                        info.k, info.d, info.distortion_model)
        match = {}
        if target is not None:
            distances = np.linalg.norm(xyz - anchor, axis=1)
            support = distances <= radius
            # One stray depth point must not bind a neighbouring group.
            support_count = int(np.count_nonzero(support))
            if support_count < min(24, max(8, len(xyz) // 10)):
                continue
            # Two supported groups make the reserved target ambiguous.
            if result:
                if conflicts is not None:
                    conflicts.append('reserved_fruit_group_ambiguous')
                return []
            match = dict(reserved_point_m=anchor.tolist(), matched_reserved_target=True,
                         anchor_distance_m=float(np.median(np.partition(distances, 7)[:8])),
                         matched_reference_point_m=(selected['fruit']['point_m'] if selected is not None
                                                    else np.median(xyz[support], axis=0).tolist()),
                         matched_support_points=support_count)
        _, stem_reason = owned_stem_id(masks, {'group_id': int(group_id)}, reject_crossings=True)
        if stem_reason == 'selected_group_stem_ambiguous' or (record and record.get('stem_overlap_at_cut')):
            if target is not None:
                if conflicts is not None:
                    conflicts.append('selected_group_stem_ambiguous')
                return []
            continue
        # Use a measured surface point even for a partly visible group.
        centre = np.median(xyz, axis=0)
        index = np.argmin(np.linalg.norm(xyz - centre, axis=1))
        reference = xyz[index].tolist()
        result.append(dict(group_component=int(group_id), fruit_component=0,
                           input_mode='group_rgbd', reference_point_m=reference,
                           pixel=project(reference, info).tolist(), bbox_xywh=[x, y, width, height],
                           association_stamp_ns=stamp, association_frame_id=image.header.frame_id,
                           depth_support_points=len(z), **match))
        if len(result) == 32:
            break
    return result


def process_target_stage(stage, masks, depth, scale, info, image, request_id,
                         clock, max_age, min_depth, max_depth, target=None, components=None):
    masks = as_frame_masks(masks)
    index, label = (1, "sb_group") if stage == "group" else (0, "sb")
    mask = masks[index]
    # This cache belongs to one frame only; recursive group/fruit work shares it.
    if components is None:
        components = masks.components_cache
    if index not in components:
        components[index] = masks.components(index)
    n, labels, stats, _ = components[index]
    stamp = image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec
    candidates, rejected = [], []
    eligible = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 100]
    for component in sorted(eligible, key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)[:32]:
        x, y, w, h, area = [int(value) for value in stats[component]]
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(mask.shape[1], x + w + 1), min(mask.shape[0], y + h + 1)
        region = labels[y0:y1, x0:x1] == component
        clipped = x <= 1 or y <= 1 or x + w >= mask.shape[1] - 1 or y + h >= mask.shape[0] - 1
        candidate = {
            "component": component, "class_name": label,
            "candidate_id": f"{image.header.frame_id}:{request_id}:{label}:{component}",
            "id_scope": "this_request_only", "bbox_xywh": [x, y, w, h],
            "pixel": [x + w / 2, y + h / 2], "mask_area_pixels": area,
            "touches_image_border": bool(clipped),
        }
        # Group masks establish ownership; only the owned fruit supplies XYZ.
        reference, error = (_surface_reference(region, x0, y0, depth, scale, info, min_depth, max_depth)
                            if stage == 'fruit' else (None, 'requires_unique_fruit'))
        if reference is not None:
            candidate.update(reference)
        else:
            candidate["depth_rejection"] = error
        if stage == "group":
            candidate.update(visual_candidate=not clipped,
                fruit_pixels=int(np.count_nonzero(region & masks[0][y0:y1, x0:x1])),
                stem_pixels=int(np.count_nonzero(region & masks[2][y0:y1, x0:x1])),
            )
        else:
            candidate["position_valid"] = bool(reference is not None and not clipped)
        candidates.append(candidate)
    if stage == 'fruit':
        masks.fruit_candidates = list(candidates)
    group_diagnostics = []
    if stage == 'group' and candidates:
        # Reuse this same inference for sb localization. Only one fully associated
        # fruit with valid depth may supply a surface reference for a group.
        fruits, _ = process_target_stage('fruit', masks, depth, scale, info, image,
                                        request_id, clock, max_age, min_depth, max_depth,
                                        components=components)
        records, _ = fruit_groups(masks, fruits, diagnostics=group_diagnostics)
        masks.group_records = records
        for candidate in candidates:
            record = records.get(candidate['component'])
            usable = record is not None and not candidate['touches_image_border']
            candidate.update(harvestable=usable, position_valid=usable,
                group_association_verified=usable,
                harvestability_reason='unique_fruit_in_group' if usable else 'group_fruit_ownership_unresolved')
            if usable:
                fruit = record['fruit']
                candidate.update(fruit_point_m=fruit['point_m'], point_m=fruit['point_m'],
                    fruit_component=record['fruit_id'], group_component=record['group_id'],
                    point_reference='group_owned_fruit_surface',
                    association_stamp_ns=stamp, association_frame_id=image.header.frame_id)
    candidates, selection_error = select_candidates(candidates, target)
    if selection_error:
        rejected.append(selection_error)
    if len(eligible) > 32:
        rejected.append("too_many_components_select_roi_required")
    age = (clock.now().nanoseconds - stamp) * 1e-9
    if stage == "group":
        valid = any(c["harvestable"] for c in candidates)
        reason = "group_candidates_ready" if valid else "no_group_with_unique_fruit"
    else:
        valid = len(candidates) == 1 and candidates[0]["position_valid"]
        reason = ("fruit_position_ready" if valid else "multiple_fruits_select_target_required"
                  if len(candidates) > 1 else "fruit_depth_or_border_rejected" if candidates else "no_fruit_observed")
    if rejected:
        valid, reason = False, rejected[0]
    if age < -0.05 or age > max_age:
        valid, reason = False, "stale_frame_or_clock_mismatch"
    status = {
        "stage": stage, "class_name": label, "valid": bool(valid), "reason": reason,
        "terminal": False, "request_id": request_id, "frame_id": image.header.frame_id,
        "stamp": {"sec": image.header.stamp.sec, "nanosec": image.header.stamp.nanosec},
        "units": "metres", "candidate_count": len(candidates), "candidates": candidates,
        "observation_present": bool(eligible),
        "rejected": rejected, "image_age_ms": age * 1000,
        "confirmation": "pending_temporal_confirmation",
        "stable_frames": 0, "temporal_std_mm": None,
        "target_identity_verified_across_robot_motion": False,
        "next_request_after_robot_stops": "fruit" if stage == "group" else "stem",
    }
    if stage == "group":
        # A fruit-only segmentation is an ownership failure, not an empty
        # view. Preserve that distinction; the coordinator separately counts
        # completed unusable views toward its bounded side-scan rounds.
        fruit_stats = masks.components(0)[2]
        fruit_count = int(np.count_nonzero(fruit_stats[1:,4] >= 100))
        status['observation_present'] = bool(eligible or fruit_count)
        status['detected_instances'] = dict(fruit=fruit_count, group=len(eligible))
        status['group_rejections'] = group_diagnostics[:32]
        if fruit_count and not eligible and reason == 'no_group_with_unique_fruit':
            status['reason'] = 'fruit_observed_without_group'
        status.update(harvestable=None, harvestability_reason="harvest_rule_not_configured",
                      selection_required=len(candidates) != 1)
    if valid and len(candidates) == 1 and candidates[0]["position_valid"]:
        status["group_reference_m" if stage == "group" else "fruit_point_m"] = candidates[0]["point_m"]
    return candidates, status


def confirm_target_frames(history, candidates, status, timestamp, world_point=None, confirm_stem_backup=None,
                          required_frames=3):
    """Confirm independent observations; compare in world when a TF callback is given."""
    key = "group_reference_m" if status["stage"] == "group" else "fruit_point_m"
    status.pop(key, None)
    observation_valid = status["valid"]
    status["valid"] = False
    frame_stamp_ns = status["stamp"]["sec"] * 10**9 + status["stamp"]["nanosec"]
    if world_point is not None:
        for candidate in candidates:
            point = candidate.get("point_m")
            world = world_point(point, frame_stamp_ns) if point is not None else None
            candidate["world_point_m"] = ([float(v) for v in world]
                                          if world is not None else None)
            fruit = candidate.get("fruit_point_m")
            if fruit is not None:
                world_fruit = world_point(fruit, frame_stamp_ns)
                candidate["fruit_world_point_m"] = ([float(v) for v in world_fruit]
                                                    if world_fruit is not None else None)
    if not observation_valid:
        history.clear()
    else:
        ordered = candidates
        if history:
            previous = history[-1][1]
            use_world = (world_point is not None and bool(previous) and bool(candidates)
                         and all(c.get("world_point_m") is not None for c in previous)
                         and all(c.get("world_point_m") is not None for c in candidates))
            mapping = []
            if use_world:
                for old in previous:
                    old_world = np.asarray(old["world_point_m"])
                    matches = [i for i, new in enumerate(candidates)
                               if np.linalg.norm(np.asarray(new["world_point_m"]) - old_world) <= 0.02]
                    mapping.append(matches[0] if len(matches) == 1 else -1)
            else:
                for old in previous:
                    x, y, w, h = old["bbox_xywh"]
                    matches = []
                    for i, new in enumerate(candidates):
                        xx, yy, ww, hh = new["bbox_xywh"]
                        intersection = max(0, min(x+w, xx+ww)-max(x, xx)) * max(0, min(y+h, yy+hh)-max(y, yy))
                        iou = intersection / max(1, w*h+ww*hh-intersection)
                        ratio = new["mask_area_pixels"] / old["mask_area_pixels"]
                        if iou >= 0.60 and 0.75 <= ratio <= 1.33:
                            matches.append(i)
                    mapping.append(matches[0] if len(matches) == 1 else -1)
            if (len(previous) != len(candidates) or -1 in mapping or len(set(mapping)) != len(mapping)
                    or not 0 < timestamp - history[-1][0] <= 0.30):
                history.clear()
            else:
                ordered = [candidates[i] for i in mapping]
        history.append((timestamp, ordered, frame_stamp_ns))
        while len(history) > required_frames:
            history.popleft()
        status["reason"] = "collecting_stable_frames"
        if len(history) == required_frames:
            stable = True
            fused = []
            for i, candidate in enumerate(ordered):
                observations = [entry[1][i] for entry in history]
                pixels = np.asarray([c["pixel"] for c in observations])
                pixel_spread = float(np.max(np.linalg.norm(pixels[:, None] - pixels[None, :], axis=2)))
                world_points = [c.get("world_point_m") for c in observations]
                use_world = world_point is not None and all(p is not None for p in world_points)
                if not use_world:
                    stable &= pixel_spread <= 6.0
                candidate = dict(candidate, pixel_spread_px=pixel_spread)
                position_valid = all(c["position_valid"] for c in observations)
                if position_valid:
                    points = np.asarray(world_points if use_world else [c["point_m"] for c in observations])
                    spread = float(np.max(np.linalg.norm(points[:, None] - points[None, :], axis=2)))
                    position_valid = spread <= 0.003
                    candidate.update(temporal_std_mm=(np.std(points, axis=0)*1000).tolist(),
                                     temporal_spread_mm=spread*1000)
                    if position_valid:
                        latest = observations[-1]
                        candidate.update(raw_latest_point_m=latest["point_m"],
                                         point_m=(latest["point_m"] if world_point is not None
                                                  else np.median(points, axis=0).tolist()))
                        if use_world:
                            candidate["world_point_m"] = np.median(points, axis=0).tolist()
                candidate["position_valid"] = bool(position_valid)
                if status['stage'] == 'group':
                    candidate['harvestable'] = bool(position_valid and candidate.get('harvestable'))
                    fruit_points = [c.get('fruit_point_m') for c in observations]
                    fruit_world = [c.get('fruit_world_point_m') for c in observations]
                    candidate.pop('fruit_point_m', None)
                    candidate.pop('fruit_world_point_m', None)
                    if all(p is not None for p in fruit_points):
                        if world_point is not None and all(p is not None for p in fruit_world):
                            fw = np.asarray(fruit_world)
                            if np.max(np.linalg.norm(fw[:, None]-fw[None, :], axis=2)) <= 0.003:
                                candidate['fruit_point_m'] = observations[-1]['fruit_point_m']
                                candidate['fruit_world_point_m'] = np.median(fw, axis=0).tolist()
                        else:
                            fp = np.asarray(fruit_points)
                            if np.max(np.linalg.norm(fp[:, None]-fp[None, :], axis=2)) <= 0.003:
                                candidate['fruit_point_m'] = np.median(fp, axis=0).tolist()
                # A backup cut point is optional. It must belong to this same
                # fruit in all three confirmed frames, expressed in the fixed
                # world frame so camera motion cannot manufacture agreement.
                backup_frames = [c.get('_stem_backup') for c in observations]
                candidate.pop('_stem_backup', None)
                fruit_world = (candidate.get('fruit_world_point_m', candidate.get('world_point_m')) if status['stage'] == 'group'
                               else candidate.get('world_point_m'))
                if (position_valid and fruit_world is not None
                        and all(b is not None and b.get('group_association_verified') is True
                                and b.get('central_region_verified') is True for b in backup_frames)):
                    points = np.asarray([b['point_world_m'] for b in backup_frames], dtype=float)
                    axes = np.asarray([b['axis_world'] for b in backup_frames], dtype=float)
                    lengths = np.asarray([b['visible_length_mm'] for b in backup_frames], dtype=float)
                    fruit_world = np.asarray(fruit_world, dtype=float)
                    if (np.isfinite(points).all() and np.isfinite(axes).all()
                            and np.isfinite(lengths).all()
                            and min(float(np.dot(a, b)) for a in axes for b in axes)
                                >= np.cos(np.deg2rad(10.0))
                            and np.ptp(lengths) <= 3.0
                            and all(np.linalg.norm(np.asarray(b['fruit_world_m'])-fruit_world) <= .003
                                    for b in backup_frames)
                            and np.linalg.norm(points[-1]-fruit_world) <= .08):
                        if required_frames == 1:
                            confirmed, rejection = points[-1].tolist(), None
                        elif confirm_stem_backup is not None:
                            confirmed, rejection = confirm_stem_backup(backup_frames)
                        else:
                            agreed = max(np.linalg.norm(a-b) for a in points for b in points) <= .001
                            confirmed, rejection = (points[-1].tolist(), None) if agreed else (None, 'cut_point_spread')
                        if confirmed is not None and np.linalg.norm(np.asarray(confirmed)-fruit_world) <= .08:
                            candidate['stem_backup'] = dict(
                                point_world_m=confirmed, fruit_world_m=fruit_world.tolist(),
                                axis_world=axes[-1].tolist(),
                                confirmation_stamps_ns=[entry[2] for entry in history],
                                stamp_ns=history[-1][2], confirmed_frames=required_frames,
                                group_association_verified=all(b.get('group_association_verified') is True for b in backup_frames),
                                central_region_verified=all(b.get('central_region_verified') is True for b in backup_frames),
                                group_component=backup_frames[-1]['group_component'])
                        else:
                            candidate['stem_backup_rejection'] = rejection or 'cut_too_far_from_fruit'
                    else:
                        candidate['stem_backup_rejection'] = 'backup_axis_length_or_fruit_changed'
                elif position_valid:
                    candidate['stem_backup_rejection'] = 'missing_per_frame_stem'
                if not position_valid:
                    candidate.pop("point_m", None)
                if status["stage"] == "fruit":
                    stable &= position_valid
                fused.append(candidate)
            if stable:
                candidates = fused
                ready = True
                ready_reason = f"{status['stage']}_{'single_frame' if required_frames == 1 else 'multiframe'}_ready"
                if status["stage"] == "group":
                    ready = any(c.get("position_valid") and c.get("harvestable")
                                for c in candidates)
                    if not ready:
                        ready_reason = "group_position_unavailable"
                status.update(valid=ready, reason=ready_reason,
                              confirmation=("single_frame" if required_frames == 1
                                            else "three_independent_frames_median_position"))
                if len(candidates) == 1 and candidates[0]["position_valid"]:
                    status[key] = candidates[0]["point_m"]
                    status["temporal_std_mm"] = candidates[0]["temporal_std_mm"]
            else:
                status["reason"] = "unstable_target"
    status.update(candidates=candidates, stable_frames=len(history),
                  confirmed_frames=len(history) if status["valid"] else 0,
                  required_confirmation_frames=required_frames,
                  confirmation_stamps_ns=[e[2] for e in history],
                  observation_span_ms=(history[-1][0]-history[0][0])*1000 if history else 0.0,
                  position_estimator=("single_rgbd_frame" if required_frames == 1
                                      else "coordinate_median_of_confirmed_frames"))
    status['backup_rejections'] = sorted({c['stem_backup_rejection'] for c in candidates
                                         if c.get('stem_backup_rejection')})
    return candidates, status
