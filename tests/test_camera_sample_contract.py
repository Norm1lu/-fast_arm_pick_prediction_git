"""Cross-package encoder/learner contract with synthetic RGB-D only."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import numpy as np
from fast_arm_fruit_perception.learning_sample import encode_sample
from fast_arm_stem_learning.sample_store import weak_geometry, shadow_features
from fast_arm_stem_learning.localizer import WeakLocalizer

class ContractTest(unittest.TestCase):
    def test_valid_and_failed_stem_share_one_frame(self):
        labels=np.zeros((3,64,80),np.uint16)
        labels[0,20:30,30:40]=7
        labels[1,10:40,20:50]=3
        labels[2,12:25,35:37]=5
        candidate=dict(group_association_verified=True,central_region_verified=True,
            association_stamp_ns=1000000002,association_frame_id='camera1',
            group_component=3,fruit_component=7,component=5,point_m=[.01,.02,.3],
            cut_projection_pixel=[35,15])
        frame=dict(requested=True,status=dict(valid=True,stage='stem',request_id=42,reason='ok'),
            masks=NS(labels=labels,group_records={3:dict(fruit_id=7)}),
            rgb=np.zeros((64,80,3),np.uint8),depth=np.full((64,80),300,np.uint16),
            image=NS(header=NS(frame_id='camera1',stamp=NS(sec=1,nanosec=2))),
            candidates=[candidate],info=NS(k=[1.]*9,d=[],distortion_model='none'),
            scale=.001,target={'point_m':[.01,.02,.3]})
        valid=json.loads(encode_sample(frame))
        self.assertIsNotNone(weak_geometry(valid))
        frame['status']=dict(valid=False,stage='stem',request_id=43,
            reason='no_valid_cut_candidate',stem_association=dict(group=3,fruit=7))
        frame['candidates']=[]
        rejected=json.loads(encode_sample(frame))
        self.assertIsNone(weak_geometry(rejected))
        self.assertIsNotNone(shadow_features(rejected))
        self.assertFalse(rejected['stem_association_verified'])
        with tempfile.TemporaryDirectory() as root:
            model=WeakLocalizer(Path(root)/'weak.json',20)
            features,center=weak_geometry(valid)
            self.assertIsNone(model.predict(1,features))
            for i in range(10):
                model.update(arm=1,sample_id=str(i),features=features,center_uv=center,
                    source='geometry_weak',same_frame=True,association_valid=True,depth_valid=True)
            self.assertIsNotNone(model.predict(1,shadow_features(rejected)))
            self.assertFalse(model.status(1)['authorized_for_motion'])

if __name__=='__main__': unittest.main()
