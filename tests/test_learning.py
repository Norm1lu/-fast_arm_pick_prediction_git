import json
import tempfile
import unittest
from pathlib import Path
from fast_arm_stem_learning.scorer import OnlineScorer
from fast_arm_stem_learning.localizer import WeakLocalizer

class TestLearning(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def test_unknown_and_unverified_do_not_change(self):
        m = OnlineScorer(self.path/"score.json", 2, min_per_class=2)
        args = dict(arm=1, sample_id="s", features=[0.5, -0.5], executed=True)
        self.assertFalse(m.update(**args, outcome="unknown", verified=True))
        self.assertFalse(m.update(**args, outcome="success", verified=False))
        self.assertFalse(m.update(**args, outcome="failure", verified=True))
        self.assertFalse((self.path/"score.json").exists())
        self.assertEqual(m.status(1)["positive"], 0)
        self.assertIsNone(m.score(1, [0, 0]))

    def test_executed_only_and_arm_separation(self):
        m = OnlineScorer(self.path/"score.json", 2, min_per_class=2)
        args = dict(arm=1, sample_id="s", features=[0.5, 0.2], verified=True, outcome="success")
        self.assertFalse(m.update(**args, executed=False))
        self.assertTrue(m.update(**args, executed=True))
        self.assertFalse(m.update(**args, executed=True))
        self.assertEqual(m.status(1)["positive"], 1)
        self.assertEqual(m.status(2)["positive"], 0)
        self.assertIsNone(m.score(1, [0.5, 0.2]))
        m = OnlineScorer(self.path/"score.json", 2, min_per_class=2)
        self.assertFalse(m.update(**args, executed=True))
        self.assertEqual(m.status(1)["positive"], 1)

    def test_two_classes_still_not_authorized(self):
        m = OnlineScorer(self.path/"score.json", 1, min_per_class=2)
        for n in range(2):
            self.assertTrue(m.update(arm=1, sample_id="p"+str(n), features=[1], outcome="success",
                                     verified=True, executed=True))
            self.assertTrue(m.update(arm=1, sample_id="n"+str(n), features=[-1], outcome="failure",
                                     verified=True, executed=True, failure_attributable=True))
        self.assertIsNotNone(m.score(1, [0.2]))
        self.assertFalse(m.status(1)["calibrated"])
        self.assertFalse(m.status(1)["authorized_for_motion"])

    def test_geometry_shadow_and_recovery(self):
        p = self.path/"geometry.json"
        m = WeakLocalizer(p, 2, min_samples=2)
        args = dict(arm=1, features=[0.2, 0.3], center_uv=[0.1, -0.2], source="geometry_weak",
                    same_frame=True, association_valid=True, depth_valid=True)
        self.assertFalse(m.update(sample_id="x", **dict(args, association_valid=False)))
        self.assertTrue(m.update(sample_id="x", **args))
        self.assertFalse(m.update(sample_id="x", **args))
        self.assertIsNone(m.predict(1, [0.2, 0.3]))
        self.assertTrue(m.update(sample_id="y", **args))
        self.assertEqual(len(m.predict(1, [0.2, 0.3])), 2)
        self.assertFalse(m.status(1)["authorized_for_motion"])
        m = WeakLocalizer(p, 2, min_samples=2)
        self.assertEqual(m.status(1)["geometry_weak_count"], 2)
        self.assertFalse(m.update(sample_id="x", **args))
        self.assertIsNone(m.predict(2, [0.2, 0.3]))

    def test_write_failure_does_not_publish_new_state(self):
        from unittest.mock import patch
        m = OnlineScorer(self.path/"score.json", 1)
        with patch.object(m, "_save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                m.update(arm=1, sample_id="x", features=[0], outcome="success", verified=True, executed=True)
        self.assertEqual(m.status(1)["version"], 0)
        self.assertEqual(m.status(1)["positive"], 0)

    def test_weak_source_does_not_train_score(self):
        loc = WeakLocalizer(self.path/"geometry.json", 1)
        score = OnlineScorer(self.path/"score.json", 1)
        args = dict(arm=1, sample_id="x", features=[0.1], center_uv=[0.1, 0.2],
                    source="geometry_weak", same_frame=True, association_valid=True, depth_valid=True)
        self.assertFalse(loc.update(**dict(args, same_frame=False)))
        self.assertTrue(loc.update(**args))
        self.assertEqual(score.status(1)["positive"], 0)
        with self.assertRaises(ValueError):
            loc.update(**dict(args, sample_id="y", source="success"))

    def test_invalid_inputs_and_checkpoints_fail_closed(self):
        p = self.path/"score.json"
        m = OnlineScorer(p, 1)
        with self.assertRaises(ValueError):
            m.score(1, [float("nan")])
        with self.assertRaises(ValueError):
            m.score(True, [0])
        with self.assertRaises(ValueError):
            m.update(arm=1, sample_id="x", features=[2], outcome="success", verified=True, executed=True)
        p.write_text(json.dumps({"schema": 3}))
        with self.assertRaises(ValueError):
            OnlineScorer(p, 1)

if __name__ == "__main__":
    unittest.main()
