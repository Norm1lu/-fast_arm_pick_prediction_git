"""Synthetic feature maps test alignment and isolation; no NPU required."""
import tempfile
import json
from pathlib import Path
import unittest
import numpy as np
from fast_arm_stem_learning.spatial import make_tensor,SpatialHeatmap


def fixtures():
    h,w=100,220
    rgb=np.zeros((h,w,3),np.uint8)
    depth=np.full((h,w),300,np.uint16)
    labels=np.zeros((3,h,w),np.uint16)
    labels[1,5:95,5:215]=2
    labels[0,55:80,90:120]=1
    labels[2,15:55,105:107]=3
    yy,xx=np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
    features=np.stack((xx/(w-1),yy/(h-1),np.full((h,w),-.5),np.zeros((h,w))),axis=2).astype(np.float32)
    return rgb,depth,labels,features


class NpuInputTest(unittest.TestCase):
    def test_npu_features_share_exact_roi_sampling_and_bounds(self):
        rgb,depth,labels,feature=fixtures()
        n=64
        cpu=make_tensor(rgb,depth,labels,1,2,.001,size=n)
        npu=make_tensor(rgb,depth,labels,1,2,.001,size=n,npu_features=feature)
        self.assertEqual(cpu.shape,(64,64,10))
        self.assertEqual(npu.shape,(64,64,14))
        np.testing.assert_array_equal(cpu,npu[:,:,:10])
        for y,x in ((0,0),(32,20),(63,63)):
            row=int(min((y+.5)*100/n,99)); col=int(min((x+.5)*220/n,219))
            np.testing.assert_allclose(npu[y,x,10:],feature[row,col,:])
        invalid=feature.copy(); invalid[0,0,0]=np.nan
        with self.assertRaises(ValueError): make_tensor(rgb,depth,labels,1,2,.001,size=n,npu_features=invalid)
        invalid=feature.copy(); invalid[0,0,0]=2
        with self.assertRaises(ValueError): make_tensor(rgb,depth,labels,1,2,.001,size=n,npu_features=invalid)
        with self.assertRaises(ValueError): make_tensor(rgb,depth,labels,1,2,.001,size=n,npu_features=feature[:,:-1])

    def test_models_have_independent_checkpoints_and_input_shape(self):
        rgb,depth,labels,feature=fixtures()
        cpu=make_tensor(rgb,depth,labels,1,2,.001,size=32)
        npu=make_tensor(rgb,depth,labels,1,2,.001,size=32,npu_features=feature)
        with tempfile.TemporaryDirectory() as folder:
            cpu_path=Path(folder)/'cpu.json'; npu_path=Path(folder)/'npu.json'
            a=SpatialHeatmap(cpu_path,size=32,min_samples=2)
            b=SpatialHeatmap(npu_path,size=32,min_samples=2,use_npu=True)
            for i in range(2):
                shared=dict(arm=1,sample_id=str(i),center_uv=[0.,-.2],source='geometry_weak',
                            same_frame=True,association_valid=True,depth_valid=True)
                a.update(tensor=cpu,**shared); b.update(tensor=npu,**shared)
            with self.assertRaises(ValueError): a.predict(1,npu)
            with self.assertRaises(ValueError): b.predict(1,cpu)
            with self.assertRaises(ValueError): SpatialHeatmap(cpu_path,size=32,min_samples=2,use_npu=True)
            with self.assertRaises(ValueError): SpatialHeatmap(npu_path,size=32,min_samples=2)
            c=SpatialHeatmap(npu_path,size=32,min_samples=2,use_npu=True)
            self.assertEqual(c.status(1)['channels'],14)
            self.assertEqual(c.status(1)['geometry_weak_count'],2)
            self.assertFalse(c.predict(1,npu)['authorized_for_motion'])
            self.assertIsNone(c.predict(2,npu))
            self.assertIsNotNone(a.predict(1,cpu))
            # Snapshots written by the previous CPU-only v2 implementation
            # did not persist channels; they remain valid only in CPU mode.
            old=json.loads(cpu_path.read_text())
            old.pop('channels')
            cpu_path.write_text(json.dumps(old))
            restored=SpatialHeatmap(cpu_path,size=32,min_samples=2)
            self.assertIsNotNone(restored.predict(1,cpu))
            restored.update(arm=1,sample_id='new',tensor=cpu,center_uv=[0.,-.2],source='geometry_weak',
                            same_frame=True,association_valid=True,depth_valid=True)
            self.assertEqual(json.loads(cpu_path.read_text())['channels'],10)
            with self.assertRaises(ValueError):
                SpatialHeatmap(cpu_path,size=32,min_samples=2,use_npu=True)

if __name__=='__main__': unittest.main()
