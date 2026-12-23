#!/usr/bin/env python3
"""Check packaged weights, both cameras, both branches and rejection behaviour."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

from predict import DEMO, EXAMPLES, ROOT, infer, load_models, read_sample
from preview import write_preview


class OfflineReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_models()
        cls.expected = json.loads((EXAMPLES / 'expected.json').read_text())
        cls.records = {name: read_sample(EXAMPLES / (name + '.json')) for name in DEMO}

    def test_replay(self):
        self.assertEqual(set(DEMO), set(self.expected))
        for name, (arm, sample) in self.records.items():
            with self.subTest(sample=name):
                row = infer(self.model, arm, sample)
                expected = self.expected[name]
                point = row['prediction']
                if 'scene_rejection' in expected:
                    self.assertEqual(row['status'], 'rejected')
                    self.assertIsNone(point)
                    self.assertEqual(row['diagnostics']['scene_rejection'], expected['scene_rejection'])
                    continue
                self.assertEqual(row['status'], 'estimate')
                self.assertIs(point['calibrated'], False)
                self.assertIs(point['authorized_for_motion'], False)
                for key, value in expected.items():
                    if key in ('point_camera_m', 'projection_pixel'):
                        limit = 1e-5 if key == 'point_camera_m' else .05
                        self.assertLess(math.dist(point[key], value), limit)
                    else:
                        self.assertEqual(point[key], value)

    def test_same_frame(self):
        for arm in (1, 2):
            a = self.records[f'arm{arm}_fruit'][1]
            b = self.records[f'arm{arm}_group'][1]
            for key in ('camera_frame', 'capture_stamp_ns', 'request_id', 'group_component'):
                self.assertEqual(a[key], b[key])
            self.assertEqual(b['input_mode'], 'group_rgbd')
            self.assertEqual(b['fruit_component'], 0)

    def test_wrong_frame_or_unverified(self):
        arm, sample = self.records['arm1_fruit']
        wrong = dict(sample, candidate=dict(sample['candidate'], association_stamp_ns=1))
        for item in (wrong, dict(sample, association_verified=False)):
            self.assertIsNone(infer(self.model, arm, item)['prediction'])

    def test_raw_sample_and_arm_mismatch(self):
        arm, sample = self.records['arm2_fruit']
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'camera.json'
            path.write_text(json.dumps(sample))
            self.assertEqual(read_sample(path, arm), (arm, sample))
            with self.assertRaises(ValueError):
                read_sample(path, 1)
            with self.assertRaises(ValueError):
                read_sample(path)

    def test_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'page.html'
            rows = [infer(self.model, a, s) for a, s in self.records.values()]
            write_preview(path, rows, [s for a, s in self.records.values()])
            html = path.read_text()
            self.assertEqual(html.count('data:image/png;base64,'), 5)
            self.assertEqual(html.count('<g transform='), 4)
            self.assertIn('foreground_at_fruit', html)
            with self.assertRaises(FileExistsError):
                write_preview(path, [], [])

    def test_delivery(self):
        source = json.loads((ROOT / 'docs/SOURCE_MANIFEST.json').read_text())
        for record in source['files']:
            path = ROOT / record['path']
            self.assertTrue(path.is_file(), path)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             record.get('delivered_sha256', record['sha256']), path)
        self.assertEqual(Path(sys.modules['fast_arm_stem_learning'].__file__).resolve().parent,
                         ROOT / 'fast_arm_stem_learning')


if __name__ == '__main__':
    unittest.main(verbosity=2)
