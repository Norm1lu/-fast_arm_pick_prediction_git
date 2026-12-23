"""Synthetic ROS test: a missing NPU never stops recording or CPU learning."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from std_msgs.msg import String
from test_sample_store import sample
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode

class NPUFallbackTest(unittest.TestCase):
    def test_failure_falls_back_without_fabricating_features(self):
        with tempfile.TemporaryDirectory() as root, patch('learning_node.NPUPrototypeEncoder',side_effect=RuntimeError('unavailable')):
            os.environ['FAST_ARM_LEARNING_DATA']=root
            os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='1'
            rclpy.init(); learner=LearningNode(record_only=False); source=Node('fake_npu_fallback_source')
            qos=QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT)
            pub=source.create_publisher(String,'/camera1/rgbd405_1/picking/learning_sample',qos)
            try:
                deadline=time.monotonic()+10
                while time.monotonic()<deadline and not pub.get_subscription_count():
                    rclpy.spin_once(learner,timeout_sec=.05)
                self.assertGreater(pub.get_subscription_count(),0)
                pub.publish(String(data=json.dumps(sample())))
                cpu=Path(root)/'checkpoints/point3d_cpu_v1.json'
                while time.monotonic()<deadline and not cpu.exists():
                    rclpy.spin_once(learner,timeout_sec=.05)
                self.assertTrue(cpu.exists())
                self.assertFalse((Path(root)/'checkpoints/spatial_npu_v2.json').exists())
                self.assertEqual(json.loads(cpu.read_text())['arms']['1']['count'],1)
                self.assertTrue(learner.worker.is_alive())
            finally:
                learner.destroy_node(); source.destroy_node(); rclpy.shutdown()
                os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='0'
if __name__=='__main__': unittest.main()
