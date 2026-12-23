import tempfile
import unittest
from pathlib import Path
import numpy as np
from fast_arm_stem_learning.point3d import (make_points,PointCloudRegressor,
    transform_to_chassis,fitted_xyz,project_to_roi,occlusion_bounds,occluded_rgb)
from fast_arm_stem_learning.spatial_data import unpack_spatial
from test_sample_store import sample


def geometry_sample():
    s=sample()
    s.update(camera_k=[100.,0.,15.,0.,100.,15.,0.,0.,1.],camera_d=[],distortion_model='plumb_bob',
             camera_frame='camera1',fruit_point_camera_m=[0.,0.,.30])
    s['candidate']['point_m']=[.001,-.018,.32]
    return s


class Point3DTest(unittest.TestCase):
    def test_direct_xyz_target_and_occluded_points(self):
        s=geometry_sample(); inputs=unpack_spatial(s)
        self.assertIsNotNone(inputs)
        p,anchor=make_points(s,inputs)
        self.assertEqual(p.shape[1],14)
        # Target z is fitted 0.32m, not depth 0.30m at its projected pixel.
        self.assertTrue(np.allclose(fitted_xyz(s,inputs[-1]),[.001,-.018,.32]))
        masked=make_points(s,inputs,occlusion_seed=5)
        self.assertIsNotNone(masked)
        self.assertLess(len(masked[0]),len(p))
        self.assertTrue(np.allclose(masked[1],anchor))
        x0,y0,x1,y1=occlusion_bounds(inputs,5)
        image=occluded_rgb(inputs,5)
        self.assertFalse(image[y0:y1,x0:x1].any())
        self.assertGreater(np.count_nonzero(image),0)

    def test_unfitted_frame_can_supply_context_but_not_a_label(self):
        s=geometry_sample(); s['candidate']=None; s['stem_component']=None
        inputs=unpack_spatial(s)
        self.assertIsNotNone(make_points(s,inputs))
        self.assertIsNone(fitted_xyz(s,inputs[-1]))
        s.pop('fruit_point_camera_m')
        self.assertIsNone(make_points(s,inputs))

    def test_fruit_view_without_stem_fit_still_has_3d_context(self):
        s=geometry_sample(); s['stage']='group'; s.pop('fitted_stem',None)
        s['candidate']['point_m']=[0.,0.,.30]
        inputs=unpack_spatial(s)
        self.assertIsNotNone(inputs)
        self.assertIsNotNone(make_points(s,inputs))
        self.assertIsNone(fitted_xyz(s,inputs[-1]))

    def test_frame_stamped_transform_only(self):
        s=geometry_sample(); point=[.01,.02,.3]
        self.assertIsNone(transform_to_chassis(s,point))
        s['camera_to_chassis']=dict(rotation=[[1,0,0],[0,1,0],[0,0,1]],
            translation_m=[.3,-.2,.1],stamp_ns=s['capture_stamp_ns'],frame_id='camera1')
        self.assertTrue(np.allclose(transform_to_chassis(s,point),[.31,-.18,.4]))
        s['camera_to_chassis']['stamp_ns']+=1
        self.assertIsNone(transform_to_chassis(s,point))

    def test_synthetic_occlusion_training_improves_direct_3d_estimate(self):
        s=geometry_sample(); inputs=unpack_spatial(s); p,a=make_points(s,inputs)
        target=fitted_xyz(s,inputs[-1]); held_out=make_points(s,inputs,occlusion_seed=999)[0]
        with tempfile.TemporaryDirectory() as root:
            model=PointCloudRegressor(Path(root)/'model.json',min_samples=2)
            before=None
            for i in range(52):
                augmented=make_points(s,inputs,occlusion_seed=i)
                model.update(arm=1,sample_id=str(i),features=p,anchor=a,fit_camera_m=target,
                    source='geometry_weak',same_frame=True,association_valid=True,depth_valid=True,
                    occluded_features=augmented[0] if augmented is not None else None)
                if i==1:
                    before=np.linalg.norm(np.asarray(model.predict(1,held_out,a)['point_camera_m'])-target)
            after=np.linalg.norm(np.asarray(model.predict(1,held_out,a)['point_camera_m'])-target)
            self.assertLess(after,before)
            self.assertLess(after,.003)

    def test_npu_features_are_aligned_and_project_only_for_display(self):
        s=geometry_sample(); inputs=unpack_spatial(s); rgb,depth,labels,fruit,group,scale,roi=inputs
        features=np.zeros((*depth.shape,4),np.float32)
        features[:,:,0]=.75
        points,anchor=make_points(s,inputs,npu_features=features)
        self.assertEqual(points.shape[1],18)
        self.assertTrue(np.allclose(points[:,-4],.75))
        projected=project_to_roi(s,roi,[0.,0.,.30])
        self.assertIsNotNone(projected)
        with tempfile.TemporaryDirectory() as root:
            npu=PointCloudRegressor(Path(root)/'npu.json',use_npu=True,min_samples=2)
            self.assertIsNone(npu.predict(1,points,anchor))
            cpu=PointCloudRegressor(Path(root)/'cpu.json',min_samples=2)
            with self.assertRaises(ValueError): cpu.predict(1,points,anchor)

    def test_online_no_outcome_and_persistence(self):
        s=geometry_sample(); inputs=unpack_spatial(s); p,a=make_points(s,inputs)
        target=fitted_xyz(s,inputs[-1]); masked=make_points(s,inputs,occlusion_seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.json'; m=PointCloudRegressor(path,min_samples=2)
            self.assertIsNone(m.predict(1,p,a))
            args=dict(arm=1,sample_id='a',features=p,anchor=a,fit_camera_m=target,
                source='geometry_weak',same_frame=True,association_valid=True,depth_valid=True,
                occluded_features=masked[0])
            self.assertTrue(m.update(**args)); self.assertFalse(m.update(**args))
            args['sample_id']='b'; self.assertTrue(m.update(**args))
            pred=m.predict(1,p,a)
            self.assertEqual(len(pred['point_camera_m']),3)
            self.assertFalse(pred['authorized_for_motion'])
            self.assertIsNone(m.predict(2,p,a))
            m2=PointCloudRegressor(path,min_samples=2)
            self.assertEqual(m2.status(1)['geometry_weak_count'],2)
            self.assertFalse(m2.update(**args))
            with self.assertRaises(ValueError): PointCloudRegressor(path,use_npu=True)

if __name__=='__main__':unittest.main()
