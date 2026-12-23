"""Synthetic vision fixtures only: no camera, robot or NPU access."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from fast_arm_stem_learning.spatial import make_tensor,SpatialHeatmap


def observation(size=64):
    rgb=np.zeros((size,size,3),np.uint8)
    depth=np.full((size,size),300,np.uint16)
    masks=np.zeros((3,size,size),np.uint16)
    masks[1,1:-1,1:-1]=2
    masks[0,size//2:size*4//5,size//3:size*2//3]=1
    masks[2,size//5:size//2,size//2:size//2+1]=3
    rgb[size//5:size//2,size//2:size//2+1]=[30,200,40]
    return rgb,depth,masks

class SpatialTest(unittest.TestCase):
    def test_spatial_features_preserve_thin_stem_and_missing_depth(self):
        rgb,d,m=observation(320)
        d[0,0]=0
        tensor=make_tensor(rgb,d,m,1,2,.001)
        self.assertEqual(tensor.shape,(160,160,10))
        self.assertGreater(tensor[:,:,7].sum(),0)
        self.assertGreater(tensor[:,:,6].sum(),0)
        self.assertTrue(np.isfinite(tensor).all())
        missing=np.zeros_like(d)
        tensor=make_tensor(rgb,missing,m,1,2,.001)
        self.assertEqual(float(tensor[:,:,4].sum()),0)
        with self.assertRaises(ValueError): make_tensor(rgb,d,m,4,2,.001)

    def test_weak_update_arm_isolation_dedupe_and_restore(self):
        rgb,d,m=observation()
        x=make_tensor(rgb,d,m,1,2,.001,size=32)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'heatmap.json'
            model=SpatialHeatmap(path,size=32,min_samples=2)
            kw=dict(arm=1,tensor=x,center_uv=[0.,-.35],source='geometry_weak',
                    same_frame=True,association_valid=True,depth_valid=True)
            self.assertIsNone(model.predict(1,x))
            self.assertTrue(model.update(sample_id='1',**kw))
            self.assertFalse(model.update(sample_id='1',**kw))
            self.assertFalse(model.update(sample_id='skipped',**dict(kw,same_frame=False)))
            self.assertTrue(model.update(sample_id='2',**kw))
            result=model.predict(1,x,return_heatmap=True)
            self.assertEqual(result['heatmap'].shape,(32,32))
            self.assertAlmostEqual(float(result['heatmap'].sum()),1,places=5)
            self.assertFalse(result['authorized_for_motion'])
            self.assertFalse(result['calibrated'])
            self.assertIsNone(model.predict(2,x))
            restored=SpatialHeatmap(path,size=32,min_samples=2)
            np.testing.assert_allclose(restored.predict(1,x)['pixel_uv'],result['pixel_uv'])
            self.assertEqual(restored.status(1)['geometry_weak_count'],2)
            self.assertFalse(restored.update(sample_id='1',**kw))
            with self.assertRaises(ValueError): model.update(sample_id='3',**dict(kw,source='success'))

    def test_synthetic_displacement_and_leaf_are_spatially_learnable(self):
        def scene(shift,side):
            n=64; rgb=np.zeros((n,n,3),np.uint8)
            depth=np.full((n,n),300,np.uint16); labels=np.zeros((3,n,n),np.uint16)
            x=32+shift
            labels[1,2:62,2:62]=2; labels[0,39:56,x-7:x+8]=1
            labels[2,12:40,x:x+2]=3; rgb[12:40,x:x+2]=[0,180,20]
            lo=max(2,x-15) if side<0 else x+3
            hi=x-3 if side<0 else min(62,x+15)
            labels[2,16:20,lo:hi]=4; rgb[16:20,lo:hi]=[0,160,0]
            return make_tensor(rgb,depth,labels,1,2,.001,size=32), [2*x/63-1,2*28/63-1]
        with tempfile.TemporaryDirectory() as folder:
            model=SpatialHeatmap(Path(folder)/'multi.json',size=32,min_samples=2)
            for i in range(200):
                x,c=scene([-10,-6,-2,2,6,10][i%6],-1 if i%2 else 1)
                model.update(arm=1,sample_id=str(i),tensor=x,center_uv=c,source='geometry_weak',
                             same_frame=True,association_valid=True,depth_valid=True)
            for shift in (-8,0,8):
                x,center=scene(shift,-1)
                predicted=model.predict(1,x)['pixel_uv']
                self.assertLess(float(np.linalg.norm(np.asarray(predicted)-center)),.18)

    def test_heatmap_learns_geometry_label_instead_of_copying_input(self):
        rgb,d,m=observation()
        x=make_tensor(rgb,d,m,1,2,.001,size=32)
        with tempfile.TemporaryDirectory() as folder:
            model=SpatialHeatmap(Path(folder)/'x.json',size=32,min_samples=2)
            kw=dict(arm=1,tensor=x,center_uv=[0.,-.35],source='geometry_weak',
                    same_frame=True,association_valid=True,depth_valid=True)
            for i in range(2): model.update(sample_id=str(i),**kw)
            before=model.predict(1,x,return_heatmap=True)['heatmap']
            for i in range(2,42): model.update(sample_id=str(i),**kw)
            after=model.predict(1,x,return_heatmap=True)['heatmap']
            target=(round((-.35+1)*31/2),round(31/2))
            self.assertGreater(float(after[target]),float(before[target]))

if __name__=='__main__': unittest.main()
