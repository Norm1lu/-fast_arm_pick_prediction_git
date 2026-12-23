"""Offline batch trainer keeps the source store and held-out data separate."""
import fcntl
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from test_sample_store import sample
from fast_arm_stem_learning.sample_store import SampleStore

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'train_batch.py'
DEFAULT_PYTHON = SCRIPT.parents[1] / '.venv-train' / 'bin' / 'python'
PYTHON = Path(os.environ.get('TRAIN_PYTHON', DEFAULT_PYTHON))

class BatchTest(unittest.TestCase):
    @unittest.skipUnless(PYTHON.is_file(), 'offline training environment unavailable')
    def test_shared_checkpoint_and_active_recorder_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); data = root / 'data'; store = SampleStore(data)
            for i in range(30):
                item=sample(); item['sample_id']=f'sample-{i}'; item['candidate']['point_m']=[.001,-.018,.32]
                store.add_sample(1 if i % 2 == 0 else 2, item)
            store.close()
            deployed = root/'deployed.json'
            shutil.copyfile(SCRIPT.parents[1]/'models/stem_shared_candidate_20261117.json', deployed)
            legacy = json.loads(deployed.read_text())
            legacy.pop('scene_refinement', None)
            deployed.write_text(json.dumps(legacy))
            previous = deployed.read_bytes()
            command=[str(PYTHON), str(SCRIPT), '--data', str(data), '--output', str(root/'candidate'),
                     '--deploy-path', str(deployed), '--epochs', '2']
            with (data/'.learner.lock').open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                denied=subprocess.run(command, text=True, capture_output=True, timeout=30)
                self.assertNotEqual(denied.returncode, 0)
                self.assertIn('recorder is running', denied.stderr)
                self.assertFalse((root/'candidate').exists())
                self.assertEqual(deployed.read_bytes(), previous)
            result=subprocess.run(command, text=True, capture_output=True, timeout=40)
            self.assertEqual(result.returncode, 0, result.stderr)
            state=json.loads((root/'candidate'/'point3d_shared_cpu.json').read_text())
            report=json.loads((root/'candidate'/'report.json').read_text())
            self.assertEqual(state['arms']['1'], state['arms']['2'])
            self.assertEqual((report['train_count'], report['validation_count'], report['test_count']), (18,6,6))
            ids=report['sample_sha256']
            self.assertFalse(set(ids['train']) & set(ids['test']))
            self.assertFalse((data/'checkpoints').exists())
            self.assertEqual(deployed.read_bytes(), (root/'candidate'/'point3d_shared_cpu.json').read_bytes())
            self.assertEqual((root/'candidate'/'previous_deployed.json').read_bytes(), previous)
            self.assertTrue((root/'candidate'/'deployment.json').exists())

if __name__ == '__main__': unittest.main()
