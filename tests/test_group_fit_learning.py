"""A verified fruit-view backup is a fit label, not a harvest outcome."""
import unittest
from test_sample_store import sample
from fast_arm_stem_learning.spatial_data import unpack_spatial,weak_target


def group_fit():
    value=sample()
    value['stage']='group'
    value['fitted_stem']=dict(source='stem_backup',pixel=[15,10],point_camera_m=[.001,-.018,.32],stamp_ns=123,
        frame_id='camera1',group_component=3,fruit_component=7,stem_component=5,
        group_association_verified=True,central_region_verified=True)
    value['stem_component']=None
    return value

class GroupFitTest(unittest.TestCase):
    def test_valid_group_fit_needs_no_picking_result(self):
        value=group_fit()
        self.assertNotIn('outcome',value)
        inputs=unpack_spatial(value)
        self.assertIsNotNone(inputs)
        self.assertIsNotNone(weak_target(value,inputs[-1]))

    def test_cross_frame_or_other_fruit_are_not_fit_labels(self):
        for key,invalid in (('stamp_ns',124),('frame_id','other'),('fruit_component',8),
                            ('group_component',4),('stem_component',None),
                            ('group_association_verified',False),('central_region_verified',False)):
            value=group_fit(); value['fitted_stem'][key]=invalid
            inputs=unpack_spatial(value)
            self.assertIsNotNone(inputs)
            self.assertIsNone(weak_target(value,inputs[-1]),key)

    def test_missing_fit_not_a_training_example(self):
        value=group_fit(); value.pop('fitted_stem')
        self.assertIsNotNone(unpack_spatial(value))  # inference is allowed; no fit label
        self.assertIsNone(weak_target(value,[0,0,30,30]))

if __name__=='__main__': unittest.main()
