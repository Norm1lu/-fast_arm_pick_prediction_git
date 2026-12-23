"""Isolated synthetic ROS messages; never starts camera or hardware nodes."""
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
from sensor_msgs.msg import Image
from test_sample_store import sample
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode

class TransportTest(unittest.TestCase):
    def test_mock_camera_and_unknown_event(self):
        with tempfile.TemporaryDirectory() as root:
            os.environ['FAST_ARM_LEARNING_DATA'] = root
            os.environ['FAST_ARM_LEARNING_ENABLE_NPU'] = '0'
            rclpy.init()
            learner = LearningNode(record_only=False)
            source = Node('test_fake_source')
            images=[]
            source.create_subscription(Image,'/arm1/stem_learning/overlay_cpu',images.append,10)
            qos=QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT)
            camera=source.create_publisher(String,'/camera1/rgbd405_1/picking/learning_sample',qos)
            events=source.create_publisher(String,'/arm1/picking/learning_event',qos)
            try:
                deadline=time.monotonic()+8
                while time.monotonic()<deadline and (camera.get_subscription_count()==0 or events.get_subscription_count()==0 or learner.overlays[(1,'cpu')].get_subscription_count()==0):
                    rclpy.spin_once(learner, timeout_sec=.05)
                self.assertGreater(camera.get_subscription_count(),0)
                self.assertGreater(events.get_subscription_count(),0)
                self.assertGreater(learner.overlays[(1,'cpu')].get_subscription_count(),0)
                event=dict(schema_version=1,arm_id=1,event_id='e1',observed_stamp_ns=123,outcome='unknown')
                camera.publish(String(data=json.dumps(sample())))
                events.publish(String(data=json.dumps(event)))
                model=Path(root)/'checkpoints/point3d_cpu_v1.json'
                while time.monotonic()<deadline and (not model.exists() or not images):
                    rclpy.spin_once(learner, timeout_sec=.03)
                    rclpy.spin_once(source, timeout_sec=.03)
                self.assertTrue(model.exists())
                self.assertTrue(images)
                self.assertEqual(images[0].encoding,'rgb8')
                state=json.loads(model.read_text())
                self.assertEqual(state['arms']['1']['count'],1)
                db=sqlite3.connect(Path(root)/'samples.sqlite3')
                self.assertEqual(db.execute('SELECT count(*) FROM samples').fetchone()[0],1)
                self.assertEqual(db.execute('SELECT count(*) FROM point3d_predictions_v1').fetchone()[0],1)
                self.assertEqual(db.execute('SELECT count(*) FROM events').fetchone()[0],1)
                self.assertEqual(json.loads(db.execute('SELECT payload FROM events').fetchone()[0])['outcome'],'unknown')
                db.close()
            finally:
                learner.destroy_node(); source.destroy_node(); rclpy.shutdown()

if __name__=='__main__': unittest.main()
