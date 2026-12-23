"""A picking-time recorder saves both cameras without training or using the NPU."""
import json
import os
import queue
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from test_sample_store import sample
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode


class RecordOnlyTest(unittest.TestCase):
    def test_storage_cap_or_duplicate_does_not_suppress_view_prediction(self):
        item = sample()
        item.update(stage='group', request_id=62)
        worker = SimpleNamespace(work=queue.Queue(), stopping=threading.Event(),
            dropped=0, state_pub=Mock(), get_logger=lambda: Mock())
        worker.stopping.set()
        worker.work.put(('sample', 1, json.dumps(item)))
        store = Mock()
        store.add_sample.return_value = False
        LearningNode.record_samples(worker, store)
        payload = json.loads(worker.state_pub.publish.call_args.args[0].data)
        self.assertFalse(payload['saved'])
        self.assertIsNotNone(payload['prediction'])
        self.assertEqual(payload['prediction']['request_id'], 62)
        self.assertEqual(worker.work.unfinished_tasks, 0)

    def test_collects_both_arms_and_never_trains(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
                'FAST_ARM_LEARNING_DATA': root, 'FAST_ARM_LEARNING_ENABLE_NPU': '1'}), \
                patch('learning_node.NPUPrototypeEncoder', side_effect=AssertionError('NPU loaded')):
            rclpy.init(domain_id=211)
            learner, source = LearningNode(), Node('recorder_test_source')
            qos = QoSProfile(depth=8, reliability=ReliabilityPolicy.BEST_EFFORT)
            cameras = [source.create_publisher(String, f'/camera{a}/rgbd405_{a}/picking/learning_sample', qos) for a in (1, 2)]
            events = source.create_publisher(String, '/arm1/picking/learning_event', qos)
            statuses = []
            source.create_subscription(String, '/stem_learning/status', lambda m: statuses.append(json.loads(m.data)), 10)
            db = None
            try:
                self.assertEqual(
                    [publisher.topic_name for publisher in learner.publishers
                     if '/stem_learning/' in publisher.topic_name],
                    ['/stem_learning/status'])
                self.assertEqual(len(learner.subscriptions_keep), 4)
                self.assertFalse(any(subscription.topic_name.endswith('/picking/status')
                                     for subscription in learner.subscriptions_keep))
                self.assertFalse(hasattr(learner, 'cut_offsets'))
                deadline = time.monotonic() + 15
                def spin_until(predicate):
                    while time.monotonic() < deadline:
                        rclpy.spin_once(learner, timeout_sec=.02)
                        rclpy.spin_once(source, timeout_sec=.02)
                        if predicate(): return
                    self.fail('Timed out waiting for recorder')
                spin_until(lambda: all(p.get_subscription_count() for p in cameras) and events.get_subscription_count())
                path = Path(root) / 'samples.sqlite3'
                spin_until(path.exists)
                db = sqlite3.connect(path)
                spin_until(lambda: {'samples', 'events'} <= {
                    row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
                item = sample()
                for pub in cameras:
                    pub.publish(String(data=json.dumps(item)))
                event = dict(schema_version=1, arm_id=1, event_id='evt', observed_stamp_ns=123, outcome='unknown')
                events.publish(String(data=json.dumps(event)))
                spin_until(lambda: db.execute('SELECT count(*) FROM samples').fetchone()[0] == 2 and
                           db.execute('SELECT count(*) FROM events').fetchone()[0] == 1 and len(statuses) >= 2)
                self.assertEqual(db.execute('SELECT arm FROM samples ORDER BY arm').fetchall(), [(1,), (2,)])
                self.assertTrue(all(s['mode'] == 'record_only' and not s['training_updated'] for s in statuses))
                self.assertFalse((Path(root) / 'checkpoints').exists())
                self.assertNotIn('point3d_predictions_v1', {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")})
                cameras[0].publish(String(data=json.dumps(item)))
                spin_until(lambda: any(s.get('saved') is False for s in statuses))
                self.assertEqual(db.execute('SELECT count(*) FROM samples').fetchone()[0], 2)
                missing = sample()
                missing.update(sample_id='missing-stem', candidate=None, stem_component=None,
                               stem_association_verified=False, reason='no_valid_cut_candidate')
                cameras[0].publish(String(data=json.dumps(missing)))
                spin_until(lambda: any(s.get('sample_id') == 'missing-stem' for s in statuses))
                result = next(s for s in statuses if s.get('sample_id') == 'missing-stem')
                self.assertIsNotNone(result['prediction'])
                self.assertEqual(result['prediction']['camera_frame'], missing['camera_frame'])
                self.assertEqual(result['prediction']['capture_stamp_ns'], missing['capture_stamp_ns'])
                self.assertFalse(result['prediction']['authorized_for_motion'])
                self.assertFalse(result['training_updated'])
                self.assertFalse((Path(root) / 'checkpoints').exists())
            finally:
                if db: db.close()
                learner.destroy_node(); source.destroy_node(); rclpy.shutdown()

if __name__ == '__main__': unittest.main()
