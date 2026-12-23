"""3D shadow output uses image-time TF, including when stem fitting fails."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
from test_point3d import geometry_sample
from fast_arm_stem_learning.spatial_data import unpack_spatial
from fast_arm_stem_learning.point3d import PointCloudRegressor,make_points,fitted_xyz
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from learning_node import LearningNode

class XYZShadowTest(unittest.TestCase):
    def test_xyz_on_failed_fit_and_capture_time_transform(self):
        with tempfile.TemporaryDirectory() as root:
            s=geometry_sample(); inputs=unpack_spatial(s); points,anchor=make_points(s,inputs)
            fit=fitted_xyz(s,inputs[-1]); path=Path(root)/'checkpoints/point3d_cpu_v1.json'
            model=PointCloudRegressor(path,min_samples=5)
            for i in range(5):
                model.update(arm=1,sample_id=str(i),features=points,anchor=anchor,fit_camera_m=fit,
                    source='geometry_weak',same_frame=True,association_valid=True,depth_valid=True)
            s['sample_id']='failed-visible-context'
            s['candidate']=None; s['stem_component']=None; s['reason']='no_valid_cut_candidate'
            s['camera_to_chassis']=dict(rotation=[[1,0,0],[0,1,0],[0,0,1]],
                translation_m=[.3,-.2,.1],stamp_ns=123,frame_id='camera1')
            os.environ['FAST_ARM_LEARNING_DATA']=root; os.environ['FAST_ARM_LEARNING_ENABLE_NPU']='0'
            rclpy.init(domain_id=211); learner=LearningNode(record_only=False); source=Node('xyz_shadow_test')
            pts=[]; cuts=[]; statuses=[]
            source.create_subscription(PointStamped,'/arm1/stem_learning/shadow_point_chassis_cpu',pts.append,10)
            source.create_subscription(PointStamped,'/arm1/stem_learning/shadow_cut_tcp_chassis_cpu',cuts.append,10)
            config_pub=source.create_publisher(String,'/arm1/picking/status',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
            source.create_subscription(String,'/stem_learning/status',lambda msg:statuses.append(json.loads(msg.data)),10)
            pub=source.create_publisher(String,'/camera1/rgbd405_1/picking/learning_sample',
                QoSProfile(depth=4,reliability=ReliabilityPolicy.BEST_EFFORT))
            try:
                end=time.monotonic()+12
                while time.monotonic()<end and (not pub.get_subscription_count() or not learner.points[(1,'cpu')].get_subscription_count()):
                    rclpy.spin_once(learner,timeout_sec=.03);rclpy.spin_once(source,timeout_sec=.03)
                self.assertGreater(pub.get_subscription_count(),0)
                self.assertGreater(learner.points[(1,'cpu')].get_subscription_count(),0)
                config_pub.publish(String(data=json.dumps(dict(arm_id=1,world_frame='chassis_link',cut_height_above_stem_m=.005))))
                while time.monotonic()<end and 1 not in learner.cut_offsets:
                    rclpy.spin_once(learner,timeout_sec=.03);rclpy.spin_once(source,timeout_sec=.03)
                self.assertEqual(learner.cut_offsets.get(1),.005)
                pub.publish(String(data=json.dumps(s)))
                while time.monotonic()<end and (not pts or not cuts or not statuses):
                    rclpy.spin_once(learner,timeout_sec=.03);rclpy.spin_once(source,timeout_sec=.03)
                self.assertTrue(pts); self.assertTrue(cuts); self.assertTrue(statuses)
                p=statuses[-1]['prediction']; self.assertFalse(p['authorized_for_motion'])
                self.assertFalse(statuses[-1]['training_updated'])
                self.assertTrue(np.allclose(p['point_chassis_m'],np.asarray(p['point_camera_m'])+[.3,-.2,.1]))
                self.assertTrue(np.allclose(p['cut_tcp_chassis_m'],np.asarray(p['point_chassis_m'])+[0,0,.005]))
                self.assertTrue(np.allclose([cuts[-1].point.x,cuts[-1].point.y,cuts[-1].point.z],p['cut_tcp_chassis_m']))
                self.assertEqual(pts[-1].header.frame_id,'chassis_link')
                self.assertEqual(pts[-1].header.stamp.nanosec,123)
                self.assertTrue(np.allclose([pts[-1].point.x,pts[-1].point.y,pts[-1].point.z],p['point_chassis_m']))
                # The fruit-view group can also provide context without any fit.
                prior=len(statuses)
                group=geometry_sample(); group['sample_id']='fruit-view-no-fit';group['stage']='group'
                group['camera_to_chassis']=s['camera_to_chassis'];group['reason']='group_ready'
                pub.publish(String(data=json.dumps(group)))
                while time.monotonic()<end and len(statuses)<=prior:
                    rclpy.spin_once(learner,timeout_sec=.03);rclpy.spin_once(source,timeout_sec=.03)
                self.assertGreater(len(statuses),prior)
                self.assertEqual(statuses[-1]['sample_id'],'fruit-view-no-fit')
                self.assertIsNotNone(statuses[-1]['prediction'])
                self.assertFalse(statuses[-1]['training_updated'])
            finally:
                learner.destroy_node();source.destroy_node();rclpy.shutdown()
if __name__=='__main__': unittest.main()
