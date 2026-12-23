"""Check that measured and predicted cuts belong to the reserved fruit."""
import re

import numpy as np

from .geometry import vector


class TargetObservationError(RuntimeError):
    """Fresh images contain no usable stem for this fruit; no cut was sent."""


class StemNotFound(TargetObservationError):
    """The near-view camera returned no confirmed stem for this fruit."""


class StemIdentityError(TargetObservationError):
    """The cut cannot be tied to the fruit selected before approach."""

    def __init__(self, message, capture=None):
        super().__init__(message)
        self.capture = capture


def model_prediction_key(record):
    """One identity for the subscription cache, near view and original fruit view."""
    if not isinstance(record, dict):
        return None
    key = tuple(record.get(name) for name in (
        'request_id', 'capture_stamp_ns', 'group_component', 'fruit_component'))
    if any(type(value) is not int for value in key):
        return None
    _, stamp, group, fruit = key
    if stamp <= 0 or group <= 0 or fruit < 0 or (fruit == 0) != (record.get('input_mode') == 'group_rgbd'):
        return None
    return key


def matches_independent_stem(candidate, evidence, refinement_accepted):
    """Bind a group-free cut to the independently verified final exposure."""
    return (evidence is not None and refinement_accepted is True
            and candidate.get('association_method') == 'anchor_depth_contour'
            and type(candidate.get('fruit_component')) is int
            and candidate.get('fruit_component') == evidence['fruit']
            and candidate.get('reserved_fruit_point_m') == evidence['reserved_point_m']
            and candidate.get('anchor_match_evidence') == evidence
            and candidate.get('association_fruit_point_m') == evidence['fruit_point_m'])


def verified_fruit_recheck(data, *, frame, stamp, request_id):
    """Only the final exposure may identify a berry independently of its group."""
    try:
        diagnostics, pairs = data['frame_diagnostics'], data['processed_rgb_depth_stamps_ns']
        if (not isinstance(diagnostics, list) or not diagnostics or not isinstance(diagnostics[-1], dict)
                or not isinstance(pairs, list)
                or len(diagnostics) != len(pairs) or not isinstance(pairs[-1], list)
                or len(pairs[-1]) != 2 or any(type(t) is not int or t <= 0 for t in pairs[-1])
                or pairs[-1][0] != stamp or abs(pairs[-1][1] - stamp) > 8_000_000
                or type(request_id) is not int or type(stamp) is not int or stamp <= 0
                or not isinstance(frame, str) or not frame or data['frame_id'] != frame
                or type(data['request_id']) is not int or data['request_id'] != request_id
                or _stem_identity_conflict(data)):
            return None
        evidence = diagnostics[-1]['fruit_recheck']
        if (not isinstance(evidence, dict) or evidence.get('method') != 'anchor_depth_contour'
                or evidence.get('verified') is not True or evidence.get('conflict') is not False
                or type(evidence['stamp_ns']) is not int or type(evidence['request_id']) is not int
                or evidence['stamp_ns'] != stamp or evidence['frame_id'] != frame
                or evidence['request_id'] != request_id or type(evidence['fruit']) is not int
                or not 0 < evidence['fruit'] < 65535):
            return None
        owner = vector(evidence['fruit_point_m'])
        anchor = vector(evidence['reserved_point_m'])
        depth, mad = float(evidence['depth_m']), float(evidence['depth_mad_m'])
        if (owner[2] <= 0 or anchor[2] <= 0 or not 0 < depth or not 0 <= mad <= .003
                or abs(depth - anchor[2]) > .005 or np.linalg.norm(owner-anchor) > .012):
            return None
        measured = diagnostics[-1].get('stem_association')
        if measured is not None and (not isinstance(measured, dict)
                         or type(measured.get('fruit')) is not int or measured['fruit'] != evidence['fruit']
                         or np.linalg.norm(vector(measured['fruit_point_m']) - owner) > .003):
            return None
        return evidence
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def _unambiguous_stem_absence(data):
    """Only an explicit empty observation permits an older same-fruit backup."""
    reason = data.get('reason', '')
    if data.get('outcome') != 'no_target' or not isinstance(reason, str) or _stem_identity_conflict(data):
        return False
    frames = data.get('frame_diagnostics', [])
    if not isinstance(frames, list):
        return False
    for frame in [data, *frames]:
        if not isinstance(frame, dict) or frame.get('observation_present') is not False:
            return False
        rejected = frame.get('rejected', [])
        if (rejected not in ([], ['no_stem_mask'], ['no_stem_in_selected_group'],
                             ['no_stem_in_selected_group', 'selected_target_not_observed'])
                or frame.get('quality_checks')):
            return False
    return True


_IDENTITY_CONFLICTS = {
    'reserved_fruit_group_ambiguous', 'selected_group_stem_ambiguous',
    'group_selection_required', 'stem_cut_outside_selected_group',
    'stem_cut_band_outside_selected_group', 'instance_masks_required',
    'ambiguous_fruit_stem_association', 'selected_target_ambiguous',
    'group_association_invalid', 'stem_group_target_mismatch',
    'multiple_candidates_select_target_required', 'multiple_fruits_select_target_required',
}

_REFINEMENT_CONFLICTS = {'reserved_fruit_group_ambiguous', 'selected_group_stem_ambiguous'}


def _stem_identity_conflict(data):
    """A request summary can hide the last exposure's specific ownership failure."""
    frames = data.get('frame_diagnostics')
    final = frames[-1] if isinstance(frames, list) and frames else None
    for record in (data, final):
        if not isinstance(record, dict):
            continue
        evidence = record.get('fruit_recheck')
        if isinstance(evidence, dict) and evidence.get('conflict') is True:
            return 'reserved_fruit_group_ambiguous'
        # A failed refinement may have proposed a poorly cropped mask. Only
        # conflicting owners from that proposal invalidate the original RGB-D.
        refined = record.get('refinement_rejected')
        if isinstance(refined, list):
            for code in refined:
                if isinstance(code, str) and code in _REFINEMENT_CONFLICTS:
                    return code
        codes = [record.get('reason')]
        if isinstance(record.get('rejected'), list):
            codes.extend(record['rejected'])
        for code in codes:
            if isinstance(code, str):
                reason = code.rsplit(':', 1)[-1].strip()
                if reason in _IDENTITY_CONFLICTS:
                    return reason
    if isinstance(final, dict):
        measured = final.get('stem_association')
        group = final.get('model_association')
        if (isinstance(measured, dict) and isinstance(group, dict)
                and group.get('matched_reserved_target') is True
                and measured.get('group') != group.get('group_component')):
            return 'stem_group_target_mismatch'
    return None


def _model_eligible_stem_failure(data, *, allow_missing_group=False, allow_group_input=True):
    """Permit a same-fruit estimate for selected stem-geometry failures."""
    if _unambiguous_stem_absence(data):
        return True
    outcome, reason = data.get('outcome'), data.get('reason')
    frames = data.get('frame_diagnostics')
    if (not isinstance(frames, list) or not frames or not isinstance(frames[-1], dict)
            or not isinstance(reason, str) or _stem_identity_conflict(data)):
        return False
    rejected = frames[-1].get('rejected', [])
    for record in (data, frames[-1]):
        codes = record.get('rejected', [])
        if not isinstance(codes, list) or any(not isinstance(code, str) for code in codes):
            return False
    association = frames[-1].get('model_association')
    group_input = (allow_group_input and isinstance(association, dict) and association.get('input_mode') == 'group_rgbd'
                   and association.get('matched_reserved_target') is True)
    if (group_input and data.get('valid') is False
            and outcome in ('quality_rejected', 'no_target')):
        return True
    if (data.get('valid') is not False
            or not (outcome == 'quality_rejected' and reason == 'no_valid_cut_candidate'
                    or allow_missing_group and outcome == 'no_target'
                    and reason in ('target_not_observed', 'target_not_observed_in_three_frames'))):
        return False
    # The recorder and model publish only the final capture. Earlier captures
    # can fail for unrelated reasons; they cannot authorize that prediction,
    # but must not veto a separately verified final frame either.
    for frame in frames:
        if (not isinstance(frame, dict) or not isinstance(frame.get('rejected'), list)
                or any(not isinstance(reason, str) for reason in frame['rejected'])):
            return False
    return bool(rejected) and all(
        reason in ('no_stem_mask', 'no_stem_in_selected_group', 'selected_target_not_observed')
        or allow_missing_group and reason in (
            'no_group_with_unique_fruit', 'reserved_fruit_group_not_observed')
        or re.fullmatch(r'stem_\d+:(?:visible_segment_too_short|'
                        r'insufficient_observed_axial_span|'
                        r'leaf_separation_ambiguous_shape|leaf_separation_no_supported_axis|'
                        r'disconnected_image_centerline|ambiguous_or_background_depth|'
                        r'no_distributed_sparse_depth_model|cut_not_bracketed_by_depth|'
                        r'curved_or_degenerate_local_segment)', reason)
        for reason in rejected)


def _neighbour_at_projection(prediction, association, evidence):
    """Check the actual pixel first, then a failed hint's 1.5 mm neighbourhood.

    A nearby silhouette can only request another view. It must form a patch
    on a distinct measured depth layer, next to a return at the predicted depth.
    """
    spans = association.get('neighbour_spans', [])
    if not isinstance(spans, list) or len(spans) > 96:
        return False
    x, y = map(float, prediction['projection_pixel'])
    u, v = round(x), round(y)
    point = vector(prediction['point_camera_m'])
    mixed = association.get('mixed_neighbour_spans')
    if (prediction.get('projection_in_group') is False
            and isinstance(mixed, list) and len(mixed) <= 96):
        for row, left, right, other, group, low_mm in mixed:
            if (all(type(i) is int for i in (row, left, right, other, group, low_mm))
                    and 0 < other < 65535 and other != evidence['fruit']
                    and 0 < group < 65535 and group != association['group_component']
                    and v == row and 0 <= left <= u < right
                    and 1000 * point[2] + 25 <= low_mm <= 1500):
                return True
    neighbours = []
    for row, left, right, other in spans:
        if (all(type(i) is int for i in (row, left, right, other))
                and 0 < other < 65535 and other != evidence['fruit'] and 0 <= left < right):
            if v == row and left <= u < right:
                return True
            neighbours.append((row, left, right, other))
    focal = association.get('projection_focal_px')
    if (prediction.get('projection_in_group') is not False or not neighbours
            or type(focal) not in (int, float) or not np.isfinite(focal) or focal <= 0):
        return False
    radius = .0015 * focal / point[2]
    if not 1 <= radius <= 16:
        return False
    # Each neighbour run required local depth within 25 mm of its measured
    # centre. Allow for rounding to whole mm and require another 25 mm gap.
    distant = {fid for fid, mm in association.get('neighbour_depth_mm', ())
               if type(fid) is int and type(mm) is int and 50 <= mm <= 1500
               and abs(mm - 1000 * point[2]) >= 51}
    pairs = set()
    for row, left, right, other in neighbours:
        if other not in distant or abs(row-y) > radius:
            continue
        half = max(0., radius**2 - (row-y)**2)**.5
        lo, hi = max(left, int(np.ceil(x-half))), min(right-1, int(np.floor(x+half)))
        pairs.update((other, row, start) for start in range(lo, hi))
    # Require connected two-pixel runs across three rows of the same instance.
    if not any(all(any((fid, row+dy, start+dx) in pairs for dx in (-1, 0, 1))
                   for dy in (-1, 1)) for fid, row, start in pairs):
        return False
    samples = evidence.get('surface_mm')
    if not isinstance(samples, list) or not 0 < len(samples) <= 4096:
        return False
    samples = np.asarray(samples, dtype=float)
    relative_mm = 1000 * (point - vector(evidence['reserved_point_m']))
    return (samples.shape == (len(samples), 3) and np.isfinite(samples).all()
            and bool(np.any(np.linalg.norm(samples-relative_mm, axis=1) <= 3.)))


def _projection_review_heading(prediction, evidence, matrix):
    """Rank alternate views by measured foreground in the predicted stem window."""
    samples = evidence.get('surface_mm')
    if not isinstance(samples, list) or not 0 < len(samples) <= 4096:
        return 12
    anchor = vector(evidence['reserved_point_m'])
    point = vector(prediction['point_camera_m'])
    xyz = np.asarray(samples, dtype=float)
    if xyz.shape != (len(samples), 3) or not np.isfinite(xyz).all():
        return 12
    xyz = anchor + xyz * .001
    xyz = xyz[(xyz[:, 2] >= .05) & (xyz[:, 2] < point[2] - .020)]
    if len(xyz) < 6:
        return 12
    rotation = np.asarray(matrix, dtype=float)
    def blockers(degrees):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        yaw = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        turn = rotation.T @ yaw @ rotation
        moved = anchor + (xyz-anchor) @ turn
        aim = anchor + (point-anchor) @ turn
        moved = moved[(moved[:, 2] >= .05) & (moved[:, 2] < aim[2] - .010)]
        offset = moved[:, :2] / moved[:, 2:] * aim[2] - aim[:2]
        return np.count_nonzero((np.abs(offset) <= .012).all(axis=1))
    return -12 if blockers(-12) + 6 <= blockers(12) else 12


def _qualified_model_stem(prediction, data, *, arm, frame, anchor, offset, matrix,
                          association_radius, max_cut_distance):
    """Bind a model estimate to the exact, uniquely associated camera frame."""
    try:
        if not isinstance(prediction, dict):
            return None
        group_only = prediction.get('input_mode') == 'group_rgbd'
        if not _model_eligible_stem_failure(data, allow_group_input=group_only):
            return None
        pairs, diagnostics = data['processed_rgb_depth_stamps_ns'], data['frame_diagnostics']
        if not pairs or len(diagnostics) != len(pairs):
            return None
        association = diagnostics[-1]['model_association' if group_only else 'stem_association']
        if not isinstance(association, dict):
            return None
        measured = diagnostics[-1].get('stem_association')
        if isinstance(measured, dict) and 'fruit_point_m' in measured:
            # The recorder uses this same measured fruit as its camera-frame
            # anchor. A model can be inside the reservation radius yet name
            # another close fruit. Compare before applying the capture TF.
            owner = vector(measured['fruit_point_m'])
            reference = vector(association['matched_reference_point_m'] if group_only
                               else prediction['fruit_camera_m'])
            if owner[2] <= 0 or np.linalg.norm(owner - reference) > .003:
                return None
        capture = dict(association if group_only else {},
            request_id=data['request_id'], capture_stamp_ns=pairs[-1][0],
            camera_frame=frame, group_component=association.get('group_component' if group_only else 'group'),
            fruit_component=association.get('fruit_component' if group_only else 'fruit'),
            central_region_xyxy=data['central_region_xyxy'], stage='stem')
        result = _qualified_model_point(prediction, capture, arm=arm, anchor=anchor,
            offset=offset, matrix=matrix, association_radius=association_radius,
            max_cut_distance=max_cut_distance)
        if (result and group_only and isinstance(measured, dict)
                and (association.get('neighbour_spans') or association.get('mixed_neighbour_spans'))):
            evidence = verified_fruit_recheck(
                data, frame=frame, stamp=pairs[-1][0], request_id=data['request_id'])
            if (evidence and measured.get('fruit') == evidence['fruit']
                    and np.linalg.norm(vector(evidence['reserved_point_m']) -
                                       vector(association['reserved_point_m'])) <= .003
                    and _neighbour_at_projection(prediction, association, evidence)):
                result['projection_owner_conflict'] = True
                result['review_yaw_deg'] = _projection_review_heading(prediction, evidence, matrix)
        return result
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def _qualified_model_point(prediction, capture, *, arm, anchor, offset, matrix,
                           association_radius, max_cut_distance):
    """Check model identity and coordinates against a previously verified capture."""
    try:
        if not isinstance(prediction, dict):
            return None
        group_id, fruit_id = capture['group_component'], capture['fruit_component']
        group_only = capture.get('input_mode') == 'group_rgbd'
        stamp = capture['capture_stamp_ns']
        model_hash = prediction.get('model_sha256')
        if (type(group_id) is not int or group_id <= 0 or type(fruit_id) is not int or fruit_id < 0
                or (fruit_id == 0) != group_only
                or (prediction.get('input_mode') == 'group_rgbd') != group_only
                or type(capture.get('request_id')) is not int
                or type(stamp) is not int or stamp <= 0 or prediction.get('arm') != arm
                or any(prediction.get(key) != capture[key] for key in (
                    'camera_frame', 'request_id', 'capture_stamp_ns', 'group_component', 'fruit_component'))
                or prediction.get('projection_in_image' if group_only else 'projection_in_group') is not True
                or not isinstance(model_hash, str) or len(model_hash) != 64
                or any(char not in '0123456789abcdef' for char in model_hash)):
            return None
        pixel = np.asarray(prediction['projection_pixel'], dtype=float)
        bounds = np.asarray(capture['central_region_xyxy'], dtype=float)
        if (pixel.shape != (2,) or bounds.shape != (4,) or not np.isfinite(pixel).all()
                or not np.isfinite(bounds).all()
                or not (bounds[0] <= pixel[0] <= bounds[2] and bounds[1] <= pixel[1] <= bounds[3])):
            return None
        point_camera = vector(prediction['point_camera_m'])
        fruit_camera = vector(prediction['reference_camera_m'] if group_only else prediction['fruit_camera_m'])
        if point_camera[2] <= 0 or fruit_camera[2] <= 0:
            return None
        offset, matrix, anchor = vector(offset), np.asarray(matrix, dtype=float), vector(anchor)
        point = vector(offset + matrix @ point_camera)
        fruit = vector(offset + matrix @ fruit_camera)
        if group_only:
            if (capture.get('association_stamp_ns') != stamp
                    or capture.get('association_frame_id') != capture['camera_frame']
                    or type(prediction.get('point_count')) is not int or prediction['point_count'] < 24
                    or type(capture.get('depth_support_points')) is not int or capture['depth_support_points'] < 24
                    or np.linalg.norm(fruit_camera - vector(capture['reference_point_m'])) > .003):
                return None
            if capture.get('stage') == 'stem':
                if (capture.get('matched_reserved_target') is not True
                        or not 0 <= float(capture['anchor_distance_m']) <= association_radius):
                    return None
                if np.linalg.norm(offset + matrix @ vector(capture['reserved_point_m']) - anchor) > .003:
                    return None
                fruit = offset + matrix @ vector(capture['matched_reference_point_m'])
            elif 'associated_fruit_component' in capture:
                # The verified view candidate supplies fruit ownership. The
                # group model retains its independently measured reference.
                if (type(capture['associated_fruit_component']) is not int
                        or capture['associated_fruit_component'] <= 0):
                    return None
                fruit = offset + matrix @ vector(capture['associated_fruit_point_m'])
                association_radius = .003
        if (np.linalg.norm(fruit-anchor) > association_radius
                or np.linalg.norm(point-anchor) > max_cut_distance):
            return None
        return dict(point=point.tolist(), association_fruit_point=fruit.tolist(),
            source='model_prediction', model_sha256=prediction['model_sha256'],
            prediction_input='group_rgbd' if group_only else 'fruit_rgbd',
            projection_in_group=prediction.get('projection_in_group') is True,
            projection_ambiguous=prediction.get('projection_ambiguous'),
            calibrated=False, observed_stamp_ns=stamp, group_association_verified=True,
            central_region_verified=True, camera_frame=capture['camera_frame'],
            request_id=capture['request_id'],
            camera_to_chassis=dict(rotation=matrix.tolist(), translation=offset.tolist()))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError):
        return None


def model_cut_projection_ok(stem):
    """A group hint may guide observation without providing a usable cut."""
    return (isinstance(stem, dict) and stem.get('projection_in_group') is True
            and stem.get('projection_ambiguous') is False
            and stem.get('projection_owner_conflict') is not True)


def require_model_cut_projection(stem):
    if stem.get('projection_owner_conflict') is True:
        raise StemIdentityError('stem: model_projection_owner_conflict', stem)
    if stem.get('projection_ambiguous') is not False:
        raise StemIdentityError('Predicted cut lacks an unambiguous projection', stem)
    if stem.get('projection_in_group') is not True:
        raise StemIdentityError('Predicted cut lies outside the selected group', stem)


def verify_stem_identity(fruit, stem):
    """Keep the reserved fruit exclusive across views, including lost neighbours."""
    if stem.get('source') == 'model_prediction':
        require_model_cut_projection(stem)
    anchor = vector(fruit['point'])
    owner = vector(stem.get('association_fruit_point', anchor))
    cut = vector(stem['point'])
    neighbours = fruit.get('neighbour_targets', ())
    if not neighbours:
        return
    own_backup = fruit.get('stem_backup')
    own_distance = (float(np.linalg.norm(cut - vector(own_backup['point'])))
                    if own_backup is not None else float('inf'))
    axis = None
    if stem.get('axis') is not None and any(n.get('stem_point') is None for n in neighbours):
        direction = vector(stem['axis'])
        length = np.linalg.norm(direction)
        if length > 1e-6:
            axis = direction / length
            max_back = np.linalg.norm(cut - owner) + .008
            own_gap = np.linalg.norm(cut - owner - np.dot(cut - owner, axis) * axis)
    for neighbour in neighbours:
        other = vector(neighbour['point'])
        separation = float(np.linalg.norm(other - anchor))
        if separation < .003:
            raise StemIdentityError('Reserved fruit overlaps a neighbouring target', stem)
        # Compare along the direction separating the two fruits. A shared
        # depth shift from a changed camera view does not change ownership.
        direction = (other - anchor) / separation
        if float(np.dot(owner - anchor, direction)) >= separation * .5 - .002:
            raise StemIdentityError('Near-view fruit moved into a neighbouring target', stem.get('near_capture') or stem)
        other_cut = neighbour.get('stem_point')
        if other_cut is not None:
            other_distance = float(np.linalg.norm(cut - vector(other_cut)))
            if other_distance < .008 and other_distance + .003 < own_distance:
                raise StemIdentityError('Cut point matches a neighbouring fruit stem', stem)
        elif axis is not None:
            # Trace the measured stem back towards its base. A neighbour can
            # lose its stem in the wide view but still sit under this segment.
            back = float(np.dot(cut - other, axis))
            if 0. < back <= max_back:
                other_gap = np.linalg.norm(cut - back * axis - other)
                if other_gap < .008 and other_gap + .003 < own_gap:
                    raise StemIdentityError('Stem axis points to a neighbouring fruit', stem)
