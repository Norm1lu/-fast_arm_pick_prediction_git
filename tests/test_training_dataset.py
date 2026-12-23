"""Cumulative dataset retains holdouts, rejects collisions and appends once."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing

from test_sample_store import sample
from fast_arm_stem_learning.sample_store import SampleStore
from fast_arm_stem_learning.training_dataset import merge_prepared, record_run, sync_dataset


class TrainingDatasetTest(unittest.TestCase):
    def make_replay(self, root):
        source, old, replay = root/'raw'/'samples.sqlite3', root/'old.sqlite3', root/'replay.sqlite3'
        store = SampleStore(source.parent)
        item = sample()
        store.add_sample(1, item)
        store.close()
        sync_dataset(old, [source])
        record_run(old, {'epoch': 7}, {'train': [], 'val': [], 'test': []})
        with closing(sqlite3.connect(old)) as con:
            con.execute("UPDATE samples SET split='test'")
            con.commit()
            with closing(sqlite3.connect(replay)) as db:
                db.execute('CREATE TABLE frames (arm, stamp, captured_ns, split, report)')
                db.execute('CREATE TABLE samples (sample_id, arm, stamp, stage, captured_ns, '
                           'payload, split, payload_sha256, source, parent_ids)')
                row = con.execute('SELECT * FROM samples').fetchone()
                parents = json.dumps([row[0]])
                db.execute('INSERT INTO frames VALUES (?,?,?,?,?)', (1, row[2], row[4], 'test', '{}'))
                db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?)', (*row, 'historical', parents))
                item['sample_id'] += ':new_detector:g1'
                raw = json.dumps(item)
                db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (f"arm1:{item['sample_id']}", *row[1:5], raw, 'test',
                            hashlib.sha256(raw.encode()).hexdigest(), 'new_detector', parents))
                db.commit()
        return source, old, replay

    def test_merge_keeps_history_and_future_capture_holdouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, old, replay = self.make_replay(root)
            merged = root/'merged.sqlite3'
            summary = merge_prepared(old, replay, merged)
            self.assertEqual(summary['counts'], {'test': 2})
            self.assertEqual(summary['qualified_frames'], {'test': 1})
            with self.assertRaises(FileExistsError):
                merge_prepared(old, replay, merged)
            with closing(sqlite3.connect(old)) as con:
                self.assertEqual(con.execute('SELECT count(*) FROM samples').fetchone(), (1,))
                saved = con.execute('SELECT * FROM training_runs').fetchall()
            store = SampleStore(source.parent)
            item = sample()
            item['sample_id'] = 'later-export'
            store.add_sample(1, item)
            store.close()
            with closing(sqlite3.connect(source)) as con:
                # A later export can fall in a different acquisition window.
                con.execute("UPDATE samples SET captured_ns=1 WHERE sample_id='arm1:later-export'")
                con.commit()
            self.assertEqual(sync_dataset(merged, [source])['added'], 1)
            self.assertEqual(sync_dataset(merged, [source])['duplicates'], 2)
            with closing(sqlite3.connect(merged)) as con:
                self.assertEqual(con.execute('SELECT * FROM training_runs').fetchall(), saved)
                self.assertEqual(con.execute('SELECT DISTINCT split FROM samples').fetchall(), [('test',)])
                self.assertEqual(con.execute("SELECT count(*) FROM samples WHERE source='new_detector'").fetchone(), (1,))
                parent = con.execute("SELECT parent_ids FROM samples WHERE sample_id='arm1:later-export'").fetchone()
                self.assertEqual(json.loads(parent[0]), ['arm1:later-export'])

    def test_merge_rejects_changed_split_or_corrupt_replay_without_publishing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, old, replay = self.make_replay(root)
            merged = root/'merged.sqlite3'
            for change in ["UPDATE samples SET split='train' WHERE source='new_detector'",
                           "UPDATE samples SET split='test',payload_sha256='bad' WHERE source='new_detector'"]:
                with closing(sqlite3.connect(replay)) as con:
                    con.execute(change)
                    con.commit()
                with self.assertRaises(ValueError):
                    merge_prepared(old, replay, merged)
                self.assertFalse(merged.exists())

    def test_unrelated_capture_cannot_duplicate_encoded_holdout_in_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, old, replay = self.make_replay(root)
            merged = root/'merged.sqlite3'
            with self.assertRaisesRegex(ValueError, 'prepared'):
                sync_dataset(old, [replay])
            merge_prepared(old, replay, merged)
            store = SampleStore(root/'second-camera')
            item = sample()
            store.add_sample(2, item)
            store.close()
            source = root/'second-camera'/'samples.sqlite3'
            checkpoint = root/'checkpoint.json'
            seen = [hashlib.sha256(f"arm2:{item['sample_id']}".encode()).hexdigest()]
            checkpoint.write_text(json.dumps({'arms': {'1': {'seen': seen}}}))
            with self.assertRaisesRegex(ValueError, 'Conflicting curated split'):
                sync_dataset(merged, [source], checkpoint_path=checkpoint)
            with closing(sqlite3.connect(merged)) as con:
                self.assertEqual(con.execute('SELECT count(*) FROM samples').fetchone(), (2,))

    def test_append_dedup_and_preserve_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw = root/'raw'; store = SampleStore(raw)
            for i in range(3):
                item = sample(); item['sample_id'] = f'frame-{i}'
                item['candidate']['point_m'] = [.001,-.018,.32]
                store.add_sample(1 if i != 1 else 2, item)
            store.close()
            digests = [hashlib.sha256(f'arm{1 if i != 1 else 2}:frame-{i}'.encode()).hexdigest() for i in range(3)]
            manifest = root/'report.json'
            manifest.write_text(json.dumps({'sample_sha256': {'train': digests[:1], 'val': digests[1:2], 'test': digests[2:]}}))
            dest = root/'training.sqlite3'
            first = sync_dataset(dest, [raw/'samples.sqlite3'], manifest)
            self.assertEqual(first['added'], 3)
            again = sync_dataset(dest, [raw/'samples.sqlite3'], manifest)
            self.assertEqual((again['added'], again['duplicates']), (0,3))
            con = sqlite3.connect(dest)
            before = dict(con.execute('SELECT sample_id,split FROM samples'))
            self.assertEqual(before['arm1:frame-0'], 'train')
            self.assertEqual(before['arm2:frame-1'], 'val')
            self.assertEqual(before['arm1:frame-2'], 'test')
            con.close()
            store = SampleStore(raw); item = sample(); item['sample_id'] = 'frame-3'
            item['candidate']['point_m'] = [.001,-.018,.32]; store.add_sample(2,item); store.close()
            update = sync_dataset(dest,[raw/'samples.sqlite3'],manifest)
            self.assertEqual((update['added'],update['duplicates']),(1,3))
            con = sqlite3.connect(dest); after = dict(con.execute('SELECT sample_id,split FROM samples')); con.close()
            for key in before: self.assertEqual(before[key],after[key])

    def test_duplicate_id_with_changed_content_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=SampleStore(root/'raw');item=sample();item['sample_id']='frame'
            item['candidate']['point_m']=[.001,-.018,.32];store.add_sample(1,item);store.close()
            source=root/'raw/samples.sqlite3'; dest=root/'training.sqlite3'
            sync_dataset(dest,[source])
            con=sqlite3.connect(source);con.execute("UPDATE samples SET payload=payload || ' '");con.commit();con.close()
            with self.assertRaisesRegex(ValueError,'Conflicting payload'):
                sync_dataset(dest,[source])
            con=sqlite3.connect(dest);self.assertEqual(con.execute('SELECT count(*) FROM samples').fetchone()[0],1);con.close()


if __name__ == '__main__': unittest.main()
