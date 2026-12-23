"""Synthetic tests only: no NPU, cameras, or motors are started."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from fast_arm_stem_learning.npu_features import (FeatureUnavailable,
    NPUPrototypeEncoder, letterbox_rotated, prototype_to_roi)


class FakeRuntime:
    def __init__(self):
        self.released = False
        self.canvas = None
    def load_rknn(self, path): return 0
    def init_runtime(self, **kwargs): return 0
    def inference(self, *, inputs, data_format):
        self.canvas = inputs[0]
        assert data_format == 'nhwc'
        return [np.zeros((1,39,3549),np.float32),np.zeros((1,32,104,104),np.float32)]
    def release(self): self.released = True


class TestNPUFeatures(unittest.TestCase):
    def test_preprocess_rotates_and_letterboxes(self):
        image=np.zeros((40,80,3),np.uint8)
        image[:15,:15,0]=255
        canvas=letterbox_rotated(image)
        self.assertEqual(canvas.shape,(416,416,3))
        self.assertEqual(int(canvas[0,0,0]),114)
        self.assertGreater(int(canvas[300,380,0]),240)
        self.assertLess(int(canvas[120,35,0]),10)

    def test_unpad_flip_and_bounded_channels(self):
        p=np.zeros((1,32,104,104),np.float32)
        p[0,0]=np.arange(104,dtype=np.float32)[None,:]/20
        p[0,8]=np.arange(104,dtype=np.float32)[:,None]/20
        p[0,16,26:78,:]=1
        p[0,16,:26,:]=1000
        p[0,16,78:,:]=1000
        mapped=prototype_to_roi(p,40,80)
        self.assertEqual(mapped.shape,(40,80,4))
        self.assertEqual(mapped.dtype,np.float32)
        self.assertTrue(np.isfinite(mapped).all())
        self.assertLessEqual(float(np.abs(mapped).max()),1)
        self.assertGreater(float(mapped[0,0,0]),float(mapped[-1,-1,0]))
        self.assertGreater(float(mapped[0,0,1]),float(mapped[-1,-1,1]))
        self.assertTrue(np.allclose(mapped[:,:,2],np.tanh(.25),atol=1e-6))

    def test_errors_do_not_fabricate_features(self):
        with self.assertRaises(FeatureUnavailable): letterbox_rotated(np.zeros((1,3,3),np.uint8))
        with self.assertRaises(FeatureUnavailable): prototype_to_roi(np.zeros((1,31,104,104)),20,20)
        p=np.zeros((1,32,104,104),np.float32); p[0,0,0,0]=np.nan
        with self.assertRaises(FeatureUnavailable): prototype_to_roi(p,20,20)
        with self.assertRaises(FeatureUnavailable): NPUPrototypeEncoder('/nonexistent/model.rknn')

    def test_injected_runtime_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/'model.rknn'; model.write_bytes(b'fake')
            runtime=FakeRuntime()
            encoder=NPUPrototypeEncoder(model,runtime_factory=lambda:runtime)
            features=encoder.extract(np.zeros((40,80,3),np.uint8))
            self.assertEqual(features.shape,(40,80,4))
            self.assertEqual(runtime.canvas.shape,(1,416,416,3))
            encoder.close(); self.assertTrue(runtime.released)
            with self.assertRaises(FeatureUnavailable): encoder.extract(np.zeros((40,80,3),np.uint8))

    def test_failed_runtime_cleans_up(self):
        class BadLoad(FakeRuntime):
            def load_rknn(self, path): return -1
        class BadInfer(FakeRuntime):
            def inference(self, **kwargs): raise RuntimeError("offline")
        with tempfile.TemporaryDirectory() as tmp:
            model=Path(tmp)/'model.rknn'; model.write_bytes(b'fake')
            failed=BadLoad()
            with self.assertRaises(FeatureUnavailable):
                NPUPrototypeEncoder(model,runtime_factory=lambda:failed)
            self.assertTrue(failed.released)
            encoder=NPUPrototypeEncoder(model,runtime_factory=BadInfer)
            with self.assertRaises(FeatureUnavailable):
                encoder.extract(np.zeros((40,80,3),np.uint8))
            encoder.close()
