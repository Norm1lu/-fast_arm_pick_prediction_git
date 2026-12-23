"""No hardware: NPU input must hide the same synthetic patch as the points."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from std_msgs.msg import String
from test_sample_store import sample
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode

class FakeEncoder:
    def __init__(self,*args): self.images=[]
    def extract(self,rgb):
        self.images.append(np.array(rgb,copy=True))
        return np.zeros((*rgb.shape[:2],4),dtype=np.float32)
    def close(self): pass

class NPUAugmentationTest(unittest.TestCase):
    def test_fitted_frame_reencodes_hidden_image(self):
        with tempfile.TemporaryDirectory() as root:
            encoder=FakeEncoder()
            with patch('learning_node.NPUPrototypeEncoder',return_value=encoder):
                os.environ['FAST_ARM_LEARNING_DATA']=root;os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='1'
                rclpy.init(domain_id=211);learner=LearningNode(record_only=False);sender=Node('fake_occlusion_sender')
                pub=sender.create_publisher(String,'/camera1/rgbd405_1/picking/learning_sample',
                    QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT))
                try:
                    deadline=time.monotonic()+12
                    while time.monotonic()<deadline and not pub.get_subscription_count():
                        rclpy.spin_once(learner,timeout_sec=.05)
                    self.assertGreater(pub.get_subscription_count(),0)
                    pub.publish(String(data=json.dumps(sample())))
                    cp=Path(root)/'checkpoints/point3d_npu_v2.json'
                    while time.monotonic()<deadline and not cp.exists():
                        rclpy.spin_once(learner,timeout_sec=.05)
                    self.assertTrue(cp.exists())
                    self.assertEqual(json.loads(cp.read_text())['arms']['1']['count'],1)
                    self.assertEqual(len(encoder.images),2)
                    self.assertGreater(int(np.count_nonzero(encoder.images[0])),int(np.count_nonzero(encoder.images[1])))
                finally:
                    learner.destroy_node();sender.destroy_node();rclpy.shutdown()
                    os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='0'
if __name__=='__main__':unittest.main()
