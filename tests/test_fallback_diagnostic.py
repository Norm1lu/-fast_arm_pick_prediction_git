"""The same-frame model output remains diagnostic and cannot authorize motion."""
import unittest
from pathlib import Path
from test_sample_store import sample
from fast_arm_stem_learning.fallback_diagnostic import FallbackDiagnostic


class FallbackDiagnosticTest(unittest.TestCase):
    def test_verified_view_frame_produces_bound_model_point_for_each_arm(self):
        path = Path(__file__).resolve().parents[1] / 'models' / 'stem_shared_candidate_20261117.json'
        model = FallbackDiagnostic(path)
        for arm in (1, 2):
            for stage in ('group', 'fruit'):
                with self.subTest(arm=arm, stage=stage):
                    item = sample()
                    item.update(stage=stage, request_id=62, stem_association_verified=False)
                    result = model.estimate(arm, item)
                    self.assertIsNotNone(result)
                    self.assertEqual(result['request_id'], 62)
                    self.assertEqual(result['fruit_component'], item['fruit_component'])
                    self.assertEqual(result['capture_stamp_ns'], item['capture_stamp_ns'])
                    item['candidate']['association_stamp_ns'] += 1
                    self.assertIsNone(model.estimate(arm, item))

    def test_failed_stem_has_camera_prediction_but_no_motion_authority(self):
        path = Path(__file__).resolve().parents[1] / 'models' / 'stem_shared_candidate_20261117.json'
        model = FallbackDiagnostic(path)
        item = sample(); item.update(request_id=1, candidate=None, stem_component=None,
                                     stem_association_verified=False, reason='no_valid_cut_candidate')
        result = model.estimate(1, item)
        self.assertIsNotNone(result)
        self.assertEqual(result['capture_stamp_ns'], item['capture_stamp_ns'])
        self.assertEqual(result['camera_frame'], item['camera_frame'])
        self.assertEqual(result['group_component'], item['group_component'])
        self.assertEqual(len(result['point_camera_m']), 3)
        self.assertFalse(result['calibrated'])
        self.assertFalse(result['authorized_for_motion'])
        item['association_verified'] = False
        self.assertIsNone(model.estimate(1, item))
        item['association_verified'] = True; item.pop('fruit_point_camera_m')
        self.assertIsNone(model.estimate(1, item))

if __name__ == '__main__': unittest.main()
