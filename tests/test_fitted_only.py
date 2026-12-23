"""Fitted frames train without picking-outcome events; no robot/camera nodes."""
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from test_sample_store import sample
from test_group_fit_learning import group_fit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode


class FittedOnlyTest(unittest.TestCase):
    def test_fit_without_outcome_failure_unknown_dedup_and_restart(self):
        with tempfile.TemporaryDirectory() as root:
            os.environ['FAST_ARM_LEARNING_DATA'] = root
            os.environ['FAST_ARM_LEARNING_ENABLE_NPU'] = '0'
            rclpy.init(domain_id=211)
            source = Node('fitted_only_mock_source')
            qos = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT)
            camera = source.create_publisher(String, '/camera1/rgbd405_1/picking/learning_sample', qos)
            events = source.create_publisher(String, '/arm1/picking/learning_event', qos)
            learner = None
            db = None
            try:
                learner = LearningNode(record_only=False)
                deadline = time.monotonic()+15
                def spin_until(predicate):
                    while time.monotonic() < deadline:
                        rclpy.spin_once(learner, timeout_sec=.025)
                        rclpy.spin_once(source, timeout_sec=.025)
                        if predicate():
                            return
                    self.fail('Timed out waiting for isolated ROS sample processing')
                def ready():
                    return camera.get_subscription_count()>0 and events.get_subscription_count()>0
                spin_until(ready)
                database = Path(root)/'samples.sqlite3'
                spin_until(database.exists)
                db = sqlite3.connect(database)
                def processed(name):
                    try:
                        return db.execute('select count(*) from point3d_predictions_v1 where sample_id=?',
                                          ('arm1:'+name,)).fetchone()[0] == 1
                    except sqlite3.OperationalError:
                        return False
                def count():
                    state = json.loads((Path(root)/'checkpoints/point3d_cpu_v1.json').read_text())
                    return state['arms']['1']['count']
                def send(item):
                    camera.publish(String(data=json.dumps(item)))
                    spin_until(lambda: processed(item['sample_id']))

                first = sample(); first['sample_id'] = 'successful-fit-no-outcome'
                send(first)
                self.assertEqual(count(),1)
                self.assertEqual(db.execute('select count(*) from events').fetchone()[0],0)

                failed = sample(); failed['sample_id'] = 'fit-failed'
                failed['candidate'] = None; failed['stem_component'] = None
                send(failed)
                self.assertEqual(count(),1)

                camera.publish(String(data=json.dumps(first)))
                event = dict(schema_version=1,arm_id=1,event_id='unknown-outcome',
                             observed_stamp_ns=123,outcome='unknown')
                events.publish(String(data=json.dumps(event)))
                spin_until(lambda: db.execute('select count(*) from events').fetchone()[0] == 1)
                second = sample(); second['sample_id'] = 'successful-fit-unknown-outcome'
                send(second)
                self.assertEqual(count(),2)
                self.assertEqual(db.execute('select count(*) from samples').fetchone()[0],3)

                learner.destroy_node()
                # Wait until the old subscriber disappears before requiring
                # discovery of the newly created one.
                while time.monotonic()<deadline and camera.get_subscription_count():
                    rclpy.spin_once(source,timeout_sec=.025)
                self.assertEqual(camera.get_subscription_count(),0)
                learner = LearningNode(record_only=False)
                spin_until(ready)
                # Duplicate after restart cannot be trained twice.
                camera.publish(String(data=json.dumps(first)))
                third = sample(); third['sample_id'] = 'successful-fit-after-restart'
                send(third)
                self.assertEqual(count(),3)
                self.assertEqual(db.execute('select count(*) from samples').fetchone()[0],4)
                self.assertEqual(db.execute('select count(*) from events').fetchone()[0],1)

                # A valid fruit-view backup is itself a geometric fit. It
                # trains even though no additional picking event was sent.
                group = group_fit(); group['sample_id'] = 'group-fit-no-picking-event'
                send(group)
                self.assertEqual(count(),4)
                self.assertEqual(db.execute('select count(*) from events').fetchone()[0],1)

                wrong_stamp = group_fit(); wrong_stamp['sample_id'] = 'group-bad-stamp'
                wrong_stamp['fitted_stem']['stamp_ns'] += 1
                send(wrong_stamp)
                wrong_fruit = group_fit(); wrong_fruit['sample_id'] = 'group-bad-fruit'
                wrong_fruit['fitted_stem']['fruit_component'] = 8
                send(wrong_fruit)
                self.assertEqual(count(),4)

                learner.destroy_node()
                while time.monotonic()<deadline and camera.get_subscription_count():
                    rclpy.spin_once(source,timeout_sec=.025)
                self.assertEqual(camera.get_subscription_count(),0)
                learner = LearningNode(record_only=False)
                spin_until(ready)
                camera.publish(String(data=json.dumps(group)))
                after = group_fit(); after['sample_id'] = 'new-group-fit-after-restart'
                send(after)
                self.assertEqual(count(),5)
                self.assertEqual(db.execute('select count(*) from events').fetchone()[0],1)
            finally:
                if db is not None:
                    db.close()
                if learner is not None:
                    learner.destroy_node()
                source.destroy_node()
                rclpy.shutdown()


    def test_group_fit_trains_with_no_picking_event_at_all(self):
        with tempfile.TemporaryDirectory() as root:
            os.environ['FAST_ARM_LEARNING_DATA']=root
            os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='0'
            rclpy.init(domain_id=211)
            learner=LearningNode(record_only=False)
            source=Node('group_fit_no_outcome_source')
            qos=QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT)
            camera=source.create_publisher(String,'/camera1/rgbd405_1/picking/learning_sample',qos)
            db=None
            try:
                deadline=time.monotonic()+12
                while time.monotonic()<deadline and not camera.get_subscription_count():
                    rclpy.spin_once(learner,timeout_sec=.025)
                self.assertGreater(camera.get_subscription_count(),0)
                good=group_fit(); good['sample_id']='only-group-fit'
                camera.publish(String(data=json.dumps(good)))
                model=Path(root)/'checkpoints/point3d_cpu_v1.json'
                while time.monotonic()<deadline and not model.exists():
                    rclpy.spin_once(learner,timeout_sec=.025)
                self.assertTrue(model.exists())
                self.assertEqual(json.loads(model.read_text())['arms']['1']['count'],1)
                db=sqlite3.connect(Path(root)/'samples.sqlite3')
                self.assertEqual(db.execute('select count(*) from events').fetchone()[0],0)
            finally:
                if db is not None: db.close()
                learner.destroy_node(); source.destroy_node(); rclpy.shutdown()


if __name__ == '__main__':
    unittest.main()
