"""A failed deployment never replaces the working shared checkpoint."""
import json
from pathlib import Path
import tempfile
import unittest

from fast_arm_stem_learning.deployment import deploy_checkpoint


class DeploymentTest(unittest.TestCase):
    def test_rejects_distinct_camera_models_before_replacement(self):
        source = Path(__file__).resolve().parents[1]/'models/stem_shared_candidate_20261117.json'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            working = root/'working.json'
            original = source.read_bytes()
            working.write_bytes(original)
            invalid = json.loads(original)
            invalid['arms']['2']['b2'][0] += .1
            candidate = root/'candidate.json'
            candidate.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                deploy_checkpoint(candidate, working, root/'backup.json')
            self.assertEqual(working.read_bytes(), original)
            self.assertFalse((root/'backup.json').exists())
