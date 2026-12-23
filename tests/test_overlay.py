import unittest
import numpy as np
from fast_arm_stem_learning.overlay import draw_overlay

class OverlayTest(unittest.TestCase):
    def test_geometry_and_model_are_distinct_and_input_is_unchanged(self):
        image=np.zeros((41,41,3),dtype=np.uint8)
        out=draw_overlay(image,prediction=[.5,0],reference=[-.5,0])
        self.assertEqual(out.shape,image.shape)
        self.assertFalse(image.any())
        self.assertTrue((out[20,10]==[0,255,0]).all())
        self.assertTrue((out[20,34]==[255,0,0]).all())
    def test_invalid_prediction_is_not_drawn(self):
        image=np.zeros((10,10,3),dtype=np.uint8)
        self.assertFalse(draw_overlay(image,prediction=[float('nan'),2]).any())
        with self.assertRaises(ValueError): draw_overlay(np.zeros((10,10)))
if __name__=='__main__': unittest.main()
