"""Legacy trainers must score the complete checkpoint and refuse to lose its scene layer."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from fast_arm_stem_learning.group_point3d import GroupPointCloudRegressor
from fast_arm_stem_learning.point3d import PointCloudRegressor
from fast_arm_stem_learning.scene_refinement import VERSION, describe


PACKAGE = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires offline training environment')
class LegacySceneBaselineTest(unittest.TestCase):
    def test_runtime_correction_in_both_metrics_and_no_automatic_downgrade(self):
        sys.path.insert(0, str(PACKAGE/'tools'))
        try:
            import train_group
            import train_incremental
        finally:
            sys.path.pop(0)
        for group in (False, True):
            with self.subTest(group=group), tempfile.TemporaryDirectory() as root:
                filename = 'group_point3d.json' if group else 'stem_shared_candidate_20261117.json'
                cls = GroupPointCloudRegressor if group else PointCloudRegressor
                state = json.loads((PACKAGE/'models'/filename).read_text())
                state.pop('scene_refinement', None)
                path = Path(root)/filename
                path.write_text(json.dumps(state))
                encoder = cls(path)
                points = np.zeros((30, 11 if group else 14), dtype=np.float32)
                size = len(describe(points, np.zeros(3), group=group))
                scene = dict(schema=VERSION, branch='group' if group else 'fruit',
                             mean=[0.] * size, scale=[1.] * size)
                for i, width in enumerate((96, 48, 3)):
                    scene[f'w{i}'] = np.zeros((size, width)).tolist()
                    scene[f'b{i}'] = [0.] * width
                    size = width
                scene['b2'][0] = .2  # Make a nonzero correction even on zero features.
                state['scene_refinement'] = scene
                path.write_text(json.dumps(state))
                complete = cls(path)
                anchor = np.array([0., 0., .25])
                output = complete.predict(points, anchor) if group else complete.predict(1, points, anchor)
                target = np.asarray(output['point_camera_m'])
                rows = [dict(id=str(arm), arm=arm, target=target, x=points, anchor=anchor,
                             leaf_variants=[points], views=[(points, anchor), (points, anchor)])
                        for arm in (1, 2)]
                for model in (complete, encoder):
                    if group:
                        results = train_group.evaluate(model, rows).values()
                    else:
                        results = [train_incremental.evaluate(model, rows, aug) for aug in (False, True)]
                    for result in results:
                        for split in ('1', '2', 'all'):
                            if model is complete:
                                self.assertLess(result[split]['mean_mm'], 1e-6)
                            else:
                                self.assertGreater(result[split]['mean_mm'], 5.)
                self.assertIn('train_scene_batch.py', train_incremental.deployment_block(complete, encoder))
                self.assertIsNone(train_incremental.deployment_block(encoder, encoder))
                self.assertIsNone(train_incremental.deployment_block(None, encoder))
                self.assertIsNone(train_incremental.deployment_block(complete, complete))
