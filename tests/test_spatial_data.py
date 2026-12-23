import base64
import io
import tempfile
import unittest
import numpy as np
from test_sample_store import sample
from fast_arm_stem_learning.spatial_data import unpack_spatial,weak_target,SpatialJournal
from fast_arm_stem_learning.sample_store import SampleStore

class SpatialDataTest(unittest.TestCase):
    def test_crop_retains_disjoint_fruit_group_bounds_and_original_origin(self):
        item = sample()
        labels = np.zeros((3, 80, 80), np.uint16)
        labels[0, 45:50, 10:15] = 7
        labels[1, 20:30, 30:40] = 3
        labels[2, 2:75, 70:72] = 5
        rgb = np.arange(80 * 80 * 3, dtype=np.uint8).reshape(80, 80, 3)
        depth = np.full((80, 80), 300, np.uint16)
        buffer = io.BytesIO()
        np.savez_compressed(buffer, rgb=rgb, depth=depth, labels=labels)
        item['payload'] = base64.b64encode(buffer.getvalue()).decode()
        item['roi_xyxy'] = [100, 200, 180, 280]
        result = unpack_spatial(item)
        self.assertEqual(result[-1], [102, 212, 148, 258])
        np.testing.assert_array_equal(result[0], rgb[12:58, 2:48])
        np.testing.assert_array_equal(result[1], depth[12:58, 2:48])
        np.testing.assert_array_equal(result[2], labels[:, 12:58, 2:48])

    def test_crop_ignores_stem_outside_fruit_group(self):
        item=sample()
        raw=base64.b64decode(item['payload'])
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            rgb,depth,labels=z['rgb'],z['depth'],z['labels']
        labels[2,0:2,0:2]=5
        b=io.BytesIO(); np.savez_compressed(b,rgb=rgb,depth=depth,labels=labels)
        item['payload']=base64.b64encode(b.getvalue()).decode()
        original=unpack_spatial(item)
        self.assertIsNotNone(original)
        point=weak_target(item,original[-1])
        self.assertIsNotNone(point)
        item['stem_component']=None
        item['candidate']=None
        failed=unpack_spatial(item)
        self.assertEqual(original[-1],failed[-1])
        self.assertIsNone(weak_target(item,failed[-1]))
        self.assertTrue(np.array_equal(original[0],failed[0]))
    def test_spatial_replay_never_overwrites_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            store=SampleStore(folder)
            item=sample(); store.add_sample(1,item)
            legacy=store.pending(); store.mark_processed(legacy[0])
            journal=SpatialJournal(store.db)
            row=journal.pending(); self.assertEqual(row[0],legacy[0])
            journal.complete(row[0],row[1],{'prediction':None})
            self.assertIsNone(journal.pending())
            self.assertEqual(store.db.execute('select count(*) from samples').fetchone()[0],1)
            store.close()
if __name__=='__main__': unittest.main()
