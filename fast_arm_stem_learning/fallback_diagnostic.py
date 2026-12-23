"""Frozen-model estimates from an associated fruit's RGB-D capture."""
import hashlib
from pathlib import Path
import numpy as np

from .point3d import PointCloudRegressor, make_points, project_to_roi
from .group_point3d import GroupPointCloudRegressor, make_group_points
from .spatial_data import unpack_spatial


class FallbackDiagnostic:
    """Emit an uncalibrated estimate; the caller independently validates its frame."""

    def __init__(self, checkpoint, group_checkpoint=None):
        path = Path(checkpoint)
        self.checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.model = PointCloudRegressor(path)
        group_path = Path(group_checkpoint) if group_checkpoint else path.with_name('group_point3d.json')
        self.group_model = None
        self.group_sha256 = None
        self.group_error = None
        try:
            if group_path.is_file():
                self.group_model = GroupPointCloudRegressor(group_path)
                self.group_sha256 = hashlib.sha256(group_path.read_bytes()).hexdigest()
        except (OSError, ValueError) as exc:
            self.group_model = None
            self.group_error = str(exc)

    def estimate(self, arm, sample, *, diagnostics=None):
        stage = sample.get('stage')
        if sample.get('association_verified') is not True:
            return None
        group_only = sample.get('input_mode') == 'group_rgbd'
        if group_only:
            if self.group_model is None or sample.get('fruit_component') != 0:
                return None
        elif stage == 'stem':
            if (sample.get('candidate') is not None
                    or sample.get('stem_association_verified') is not False):
                return None
        elif stage in ('group', 'fruit'):
            candidate = sample.get('candidate')
            if (not isinstance(candidate, dict)
                    or candidate.get('group_association_verified') is not True
                    or candidate.get('association_stamp_ns') != sample.get('capture_stamp_ns')
                    or candidate.get('association_frame_id') != sample.get('camera_frame')
                    or candidate.get('group_component') != sample.get('group_component')
                    or candidate.get('fruit_component') != sample.get('fruit_component')):
                return None
        else:
            return None
        inputs = unpack_spatial(sample)
        if inputs is None:
            return None
        points = make_group_points(sample, inputs) if group_only else make_points(sample, inputs)
        if points is None:
            return None
        prediction = self.group_model.predict(*points) if group_only else self.model.predict(arm, *points)
        if prediction is None:
            return None
        extension = None
        estimator = self.group_model if group_only else self.model
        if estimator.refinement is not None:
            from .scene_refinement import scene_rejection, verify_peripheral_overlap
            reason = scene_rejection(inputs, prediction, group=group_only)
            review = None
            if not group_only and reason in ('multiple_fruits', 'depth_discontinuity'):
                review = verify_peripheral_overlap(sample, inputs, prediction, self.group_model)
                if review is not None:
                    if diagnostics is not None:
                        diagnostics['peripheral_overlap'] = dict(review, initial_reason=reason)
                    reason = None
            if reason:
                if diagnostics is not None:
                    diagnostics['scene_rejection'] = reason
                return None
            # A reviewed point must remain exactly where both support checks ran.
            if not group_only and review is None:
                from .stem_extension import extend_stem, fuse_extension
                raw = prediction['point_camera_m']
                extension = extend_stem(sample, inputs, raw)
                corrected = fuse_extension(raw, extension)
                extension['applied'] = not np.array_equal(corrected, raw)
                if extension['applied']:
                    extension['network_point_camera_m'] = raw
                    prediction['point_camera_m'] = corrected.tolist()
                if diagnostics is not None:
                    diagnostics['stem_extension'] = extension
        projected = project_to_roi(sample, inputs[-1], prediction['point_camera_m'],
                                   require_inside=not group_only)
        if projected is None:
            return None
        x0, y0, x1, y1 = inputs[-1]
        u = x0 + (projected[0] + 1.) * max(x1-x0-1, 1) / 2.
        v = y0 + (projected[1] + 1.) * max(y1-y0-1, 1) / 2.
        x, y = int(np.rint(u-x0)), int(np.rint(v-y0))
        group = inputs[2][1]
        in_group = (0 <= y < group.shape[0] and 0 <= x < group.shape[1]
                    and int(group[y, x]) == sample['group_component'])
        ambiguous = False
        if 0 <= y < group.shape[0] and 0 <= x < group.shape[1]:
            group_at_point = int(group[y, x])
            fruit_at_point = int(inputs[2][0][y, x])
            # The instance codec marks same-class overlaps with uint16 max.
            # Preserve the estimate for analysis, but flag it for the cut gate.
            ambiguous = bool(np.any(inputs[2][:, y, x] == np.iinfo(np.uint16).max))
            if group_at_point not in (0, sample['group_component']):
                return None
            if not group_only and fruit_at_point not in (0, sample['fruit_component']):
                return None
        in_image = (0 <= u < sample['image_width'] and 0 <= v < sample['image_height']) if group_only else in_group
        if not in_image or not group_only and not in_group:
            return None
        result = dict(arm=arm, sample_id=sample['sample_id'], request_id=sample.get('request_id'),
                    capture_stamp_ns=sample['capture_stamp_ns'], camera_frame=sample['camera_frame'],
                    group_component=sample['group_component'], fruit_component=sample['fruit_component'],
                    reason=sample.get('reason'), point_camera_m=prediction['point_camera_m'],
                    model_sha256=self.group_sha256 if group_only else self.checkpoint_sha256,
                    projection_pixel=[u, v], projection_in_group=bool(in_group),
                    projection_ambiguous=ambiguous,
                    calibrated=False, authorized_for_motion=False)
        if group_only:
            result.update(input_mode='group_rgbd', reference_camera_m=sample['group_reference_camera_m'],
                          point_count=prediction['point_count'], projection_in_image=True)
        else:
            result['fruit_camera_m'] = prediction['fruit_camera_m']
            if extension is not None:
                result['extension_applied'] = extension['applied']
        return result
