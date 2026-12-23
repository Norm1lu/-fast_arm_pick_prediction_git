import base64
import io
import tempfile
import unittest
import numpy as np
from fast_arm_stem_learning.sample_store import SampleStore, weak_geometry, shadow_features


def sample():
    labels=np.zeros((3,30,30),np.uint16)
    labels[0,10:20,10:20]=7
    labels[1,2:28,2:28]=3
    labels[2,3:17,14:16]=5
    depth=np.full((30,30),300,np.uint16)
    rgb=np.full((30,30,3),100,np.uint8)
    b=io.BytesIO()
    np.savez_compressed(b,rgb=rgb,depth=depth,labels=labels)
    return dict(schema_version=1,sample_id='camera1:1:123',stage='stem',
        capture_stamp_ns=123,camera_frame='camera1', association_verified=True,
        fruit_point_camera_m=[0.,0.,.30],camera_k=[100.,0.,15.,0.,100.,15.,0.,0.,1.],camera_d=[],distortion_model='plumb_bob',
        payload_format='npz-base64-v1',payload=base64.b64encode(b.getvalue()).decode(),
        fruit_component=7,group_component=3,stem_component=5,roi_xyxy=[0,0,30,30],depth_scale_m=.001,
        candidate=dict(group_association_verified=True,central_region_verified=True,
            association_stamp_ns=123,association_frame_id='camera1',group_component=3,fruit_component=7,fruit_point_m=[0.,0.,.30],cut_projection_pixel=[15,10],point_m=[.001,-.018,.32]))

class StoreTest(unittest.TestCase):
    def test_valid_weak_label_is_not_pick_success(self):
        item=sample()
        features,center=weak_geometry(item)
        self.assertEqual(len(features),20)
        self.assertTrue(all(-1 <= x <= 1 for x in features+center))
        item['candidate']['association_stamp_ns']=124
        self.assertIsNone(weak_geometry(item))

    def test_missing_ownership_or_depth_never_trains(self):
        item=sample(); item['stem_component']=None
        self.assertIsNone(weak_geometry(item))
        item=sample(); item['association_verified']=False
        self.assertIsNone(weak_geometry(item))
        item=sample(); item['depth_scale_m']=0
        self.assertIsNone(weak_geometry(item))

    def test_failed_fit_only_gets_unverified_shadow_features(self):
        item=sample()
        item['candidate']=None
        item['stem_component']=None
        self.assertIsNone(weak_geometry(item))
        self.assertEqual(len(shadow_features(item)),20)
        item['association_verified']=False
        self.assertIsNone(shadow_features(item))

    def test_archive_is_bounded_idempotent_and_unknown_only(self):
        with tempfile.TemporaryDirectory() as root:
            s=SampleStore(root,max_bytes=500_000)
            item=sample()
            self.assertTrue(s.add_sample(1,item))
            pending=s.pending()
            self.assertIsNotNone(pending)
            s.mark_processed(pending[0])
            self.assertIsNone(s.pending())
            self.assertFalse(s.add_sample(1,item))
            event=dict(schema_version=1,arm_id=1,event_id='e1',observed_stamp_ns=123,outcome='unknown')
            self.assertTrue(s.add_event(1,event))
            self.assertFalse(s.add_event(1,event))
            event['outcome']='success'
            with self.assertRaises(ValueError): s.add_event(1,event)
            s.close()
            s=SampleStore(root,max_bytes=1)
            item['sample_id']='other'
            self.assertFalse(s.add_sample(1,item))
            s.close()

if __name__=='__main__': unittest.main()
