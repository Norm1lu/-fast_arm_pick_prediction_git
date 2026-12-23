"""Occlusion transforms preserve aligned silhouette, RGB and measured depth."""
import unittest

import cv2
import numpy as np

from fast_arm_stem_learning.leaf_augmentation import _transform


class LeafAugmentationShapeTest(unittest.TestCase):
    def test_transform_warps_depth_color_and_mask_together(self):
        mask=np.zeros((32,24),np.uint8)
        cv2.ellipse(mask,(12,16),(5,13),18,0,360,1,-1)
        depth=mask.astype(np.float32)*.125
        rgb=np.repeat((mask*100)[:,:,None],3,axis=2)
        donor=dict(mask=mask,depth=depth,rgb=rgb,id='leaf',z=.3,fx=400.)
        silhouettes=[]
        rng=np.random.default_rng(123)
        for _ in range(16):
            x=_transform(donor,rng)
            self.assertTrue(np.array_equal(x['mask']>0, x['depth']>0))
            self.assertTrue(np.array_equal(x['mask']>0, x['rgb'][:,:,0]>0))
            self.assertTrue(np.all(x['depth'][x['mask']>0]==.125))
            silhouettes.append((x['mask'].shape, int(x['mask'].sum())))
        self.assertGreater(len(set(silhouettes)),4)


if __name__=='__main__': unittest.main()
