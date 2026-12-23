"""One append-only, curated RGB-D dataset for both camera-frame models."""
import hashlib
import fcntl
import json
import os
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from .point3d import fitted_xyz, make_points
from .spatial_data import unpack_spatial


SCHEMA = 1
WINDOW_NS = 600_000_000_000


def _split(sample_id, arm, captured_ns, manifest, seen):
    digest = hashlib.sha256(sample_id.encode()).hexdigest()
    if digest in manifest:
        return manifest[digest]
    # Preserve existing training history when the older manifest is incomplete.
    if digest in seen:
        return 'train'
    # Stable acquisition windows keep nearby frames together on subsequent syncs.
    window = captured_ns // WINDOW_NS
    val = int(hashlib.sha256(f'{arm}:{window}'.encode()).hexdigest()[:8], 16) % 100
    return 'train' if val < 70 else ('val' if val < 85 else 'test')


def _manifest(path):
    if not path or not Path(path).is_file():
        return {}
    value = json.loads(Path(path).read_text())['sample_sha256']
    result = {}
    for split in ('train', 'val', 'test'):
        for digest in value[split]:
            if digest in result:
                raise ValueError('Manifest has overlapping splits')
            result[digest] = split
    return result


def _quality(raw):
    item = json.loads(raw)
    inputs = unpack_spatial(item)
    if inputs is None:
        return False
    target = fitted_xyz(item, inputs[-1])
    result = make_points(item, inputs)
    if target is None or result is None:
        return False
    return bool(np.max(np.abs((target - result[1]) / .12)) <= 1)


def _remember_split(mapping, key, split):
    if mapping.setdefault(key, split) != split:
        raise ValueError(f'Conflicting curated split for {key!r}')


def _capture_splits(con):
    """Inherit the held-out assignments of reprocessed captures, including empty frames."""
    frames, windows = {}, {}
    for arm, stamp, captured, split in con.execute(
            'SELECT arm,stamp,captured_ns,split FROM samples UNION ALL '
            'SELECT arm,stamp,captured_ns,split FROM frames'):
        _remember_split(frames, (arm, stamp), split)
        _remember_split(windows, (arm, captured // WINDOW_NS), split)
    return frames, windows


def _encoding_digest(sample):
    return hashlib.sha256(sample['payload'].encode()).hexdigest()


def _verify_snapshot(con):
    """Check capture identity, labels and split isolation before publishing a merged file."""
    _capture_splits(con)
    encodings = {}
    for ident, arm, stamp, stage, raw, split, digest, source, parents in con.execute(
            'SELECT sample_id,arm,stamp,stage,payload,split,payload_sha256,source,parent_ids FROM samples'):
        sample = json.loads(raw)
        parents = json.loads(parents)
        if (arm not in (1, 2) or ident != f"arm{arm}:{sample['sample_id']}"
                or stamp != sample['capture_stamp_ns'] or stage != sample['stage']
                or hashlib.sha256(raw.encode()).hexdigest() != digest
                or not isinstance(source, str) or not source
                or not isinstance(parents, list) or not parents
                or any(not isinstance(p, str) or not p.startswith(f'arm{arm}:') for p in parents)
                or not _quality(raw)):
            raise ValueError(f'Invalid curated sample: {ident}')
        _remember_split(encodings, _encoding_digest(sample), split)
    if con.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
        raise ValueError('Merged dataset failed SQLite integrity check')


def append_simulation(dataset, archive):
    """Keep synthetic labels separate from measured captures in the same file."""
    archive = Path(archive).resolve(strict=True)
    with closing(sqlite3.connect(Path(dataset).resolve(strict=True).as_uri()+'?mode=rw', uri=True)) as db:
        db.execute('ATTACH DATABASE ? AS sim', (archive.as_uri()+'?mode=ro',))
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE IF NOT EXISTS simulated_stems (id TEXT PRIMARY KEY, '
                       'arm INTEGER NOT NULL CHECK(arm IN (1,2)), split TEXT NOT NULL '
                       "CHECK(split IN ('train','val','test')), seed INTEGER NOT NULL, "
                       'metadata TEXT NOT NULL, arrays BLOB NOT NULL)')
            if db.execute('SELECT 1 FROM simulated_stems a JOIN sim.samples b USING(id) '
                          'WHERE (a.arm,a.split,a.seed,a.metadata,a.arrays) IS NOT '
                          '(b.arm,b.split,b.seed,b.metadata,b.arrays) LIMIT 1').fetchone():
                raise ValueError('Conflicting simulated frame')
            db.execute('INSERT INTO simulated_stems SELECT id,arm,split,seed,metadata,arrays '
                       'FROM sim.samples WHERE true ON CONFLICT(id) DO NOTHING')
            added = db.execute('SELECT changes()').fetchone()[0]
            if db.execute('SELECT 1 FROM simulated_stems GROUP BY seed '
                          'HAVING count(DISTINCT split)>1 LIMIT 1').fetchone():
                raise ValueError('Simulation seed crosses splits')
            return dict(added=added, counts=dict(db.execute(
                'SELECT split,count(*) FROM simulated_stems GROUP BY split')))


def merge_prepared(dataset, prepared, output):
    """Merge an offline detector replay into a new cumulative DB, preserving both inputs."""
    dataset, prepared = (Path(p).expanduser().resolve(strict=True) for p in (dataset, prepared))
    output = Path(output).expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / 'merged.sqlite3'
        with closing(sqlite3.connect(staged.as_uri(), uri=True)) as con:
            with closing(sqlite3.connect(dataset.as_uri() + '?mode=ro', uri=True)) as original:
                original.backup(con)
            if con.execute("SELECT value FROM meta WHERE key='schema'").fetchone() != (str(SCHEMA),):
                raise ValueError('Unsupported cumulative dataset')
            con.execute('PRAGMA journal_mode=DELETE')
            con.execute('ATTACH DATABASE ? AS replay', (prepared.as_uri() + '?mode=ro',))
            con.execute('BEGIN')
            existing = con.execute('SELECT count(*) FROM main.samples').fetchone()[0]
            columns = {row[1] for row in con.execute('PRAGMA main.table_info(samples)')}
            if 'source' not in columns:
                con.execute("ALTER TABLE main.samples ADD COLUMN source TEXT NOT NULL DEFAULT 'historical'")
                con.execute("ALTER TABLE main.samples ADD COLUMN parent_ids TEXT NOT NULL DEFAULT '[]'")
                con.execute('UPDATE main.samples SET parent_ids=json_array(sample_id)')
            con.execute('CREATE TABLE IF NOT EXISTS main.frames (arm INTEGER NOT NULL, stamp INTEGER NOT NULL, '
                        'captured_ns INTEGER NOT NULL, split TEXT NOT NULL CHECK(split IN (\'train\',\'val\',\'test\')), '
                        'report TEXT NOT NULL, PRIMARY KEY(arm,stamp))')
            conflict = con.execute(
                'SELECT s.sample_id FROM main.samples s JOIN replay.samples r USING(sample_id) WHERE '
                '(s.arm,s.stamp,s.stage,s.captured_ns,s.payload,s.split,s.payload_sha256,s.source,s.parent_ids) IS NOT '
                '(r.arm,r.stamp,r.stage,r.captured_ns,r.payload,r.split,r.payload_sha256,r.source,r.parent_ids) LIMIT 1'
            ).fetchone()
            if conflict:
                raise ValueError(f'Conflicting replay sample: {conflict[0]}')
            if con.execute('SELECT 1 FROM replay.samples s LEFT JOIN replay.frames f USING(arm,stamp) '
                           'WHERE f.split IS NOT s.split OR f.stamp IS NULL LIMIT 1').fetchone():
                raise ValueError('Missing or conflicting replay frame')
            if con.execute('SELECT 1 FROM main.frames f JOIN replay.frames r USING(arm,stamp) WHERE '
                           '(f.split,f.captured_ns,f.report) IS NOT (r.split,r.captured_ns,r.report) LIMIT 1').fetchone():
                raise ValueError('Conflicting replay frame metadata')
            con.execute('INSERT INTO main.frames(arm,stamp,captured_ns,split,report) '
                        'SELECT arm,stamp,captured_ns,split,report FROM replay.frames WHERE true '
                        'ON CONFLICT(arm,stamp) DO NOTHING')
            fields = 'sample_id,arm,stamp,stage,captured_ns,payload,split,payload_sha256,source,parent_ids'
            con.execute(f'INSERT INTO main.samples({fields}) SELECT {fields} FROM replay.samples WHERE true '
                        'ON CONFLICT(sample_id) DO NOTHING')
            _verify_snapshot(con)
            counts = dict(con.execute('SELECT split,count(*) FROM main.samples GROUP BY split'))
            frames = dict(con.execute('SELECT split,count(*) FROM (SELECT DISTINCT split,arm,stamp '
                                      'FROM main.samples) GROUP BY split'))
            summary = dict(dataset=str(output), previous=existing, added=sum(counts.values()) - existing,
                           prepared=str(prepared), counts=counts, qualified_frames=frames)
            con.execute("INSERT OR REPLACE INTO main.meta VALUES ('prepared_snapshot',?)", (json.dumps(summary),))
            con.commit()
        # Atomic publication with no overwrite even if another writer won the race.
        os.link(staged, output)
    return summary


def sync_dataset(destination, sources, manifest_path=None, checkpoint_path=None, source_locked=False):
    destination = Path(destination).expanduser().resolve()
    sources = [Path(p).expanduser().resolve() for p in sources]
    if not sources or any(not p.is_file() for p in sources):
        raise ValueError('Every source sample database must exist')
    if destination in sources:
        raise ValueError('Dataset and source database must be different')
    seen = set()
    if checkpoint_path and Path(checkpoint_path).is_file():
        state = json.loads(Path(checkpoint_path).read_text())
        seen = set(state.get('arms', {}).get('1', {}).get('seen', []))
    destination.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(destination, timeout=10)
    added = skipped = duplicate = 0
    try:
        con.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        con.execute('CREATE TABLE IF NOT EXISTS samples ('
                    'sample_id TEXT PRIMARY KEY, arm INTEGER NOT NULL, stamp INTEGER NOT NULL, '
                    'stage TEXT NOT NULL, captured_ns INTEGER NOT NULL, payload TEXT NOT NULL, '
                    'split TEXT NOT NULL CHECK(split IN (\'train\',\'val\',\'test\')), '
                    'payload_sha256 TEXT NOT NULL)')
        con.execute('CREATE INDEX IF NOT EXISTS samples_split ON samples(split,arm,captured_ns)')
        con.execute('CREATE TABLE IF NOT EXISTS training_runs ('
                    'run_id TEXT PRIMARY KEY, recorded_ns INTEGER NOT NULL, payload TEXT NOT NULL)')
        existing = con.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
        if existing and int(existing[0]) != SCHEMA:
            raise ValueError('Unsupported dataset schema')
        is_new = existing is None
        merged = con.execute("SELECT 1 FROM meta WHERE key='prepared_snapshot'").fetchone()
        if merged:
            frames, windows = _capture_splits(con)
            encodings = None
        manifest = _manifest(manifest_path) if is_new else {}
        if is_new:
            con.executemany('INSERT INTO meta VALUES (?,?)', [
                ('schema', str(SCHEMA)), ('coordinate_frame', 'input_camera_optical_frame_m'),
                ('reference_label', 'successful_geometric_fit_weak_label'),
                ('split_policy', 'initial manifest; later deterministic arm and 10-minute acquisition window'),
                ('initial_manifest', str(manifest_path) if manifest else 'none')])
        # Preserve the prior run's complete split manifest and augmentation
        # settings inside the dataset, including when upgrading an existing DB.
        if manifest_path and Path(manifest_path).is_file():
            raw_report = Path(manifest_path).read_bytes()
            if Path(manifest_path).name == 'report.json' and 'stem_learning_retrain_20261118' in str(manifest_path):
                prior = dict(source_report=str(manifest_path), augmentation_method='photo_depth_sepal_v1',
                             augmentation_seed=1742, report=json.loads(raw_report))
                con.execute('INSERT OR IGNORE INTO training_runs VALUES (?,?,?)',
                            ('historical:' + hashlib.sha256(raw_report).hexdigest(), time.time_ns(),
                             json.dumps(prior, ensure_ascii=False, separators=(',', ':'))))
        for source in sources:
            # SQLite in WAL mode normally needs writable -shm files even for a
            # reader. If there is no WAL and the recorder is locked out, an
            # immutable read is safe and does not write beside the source DB.
            guard = None
            immutable = False
            lock_path = source.parent / '.learner.lock'
            if not Path(str(source)+'-wal').exists() and lock_path.is_file():
                if source_locked:
                    immutable = True
                else:
                    guard = lock_path.open('r')
                    try:
                        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        immutable = True
                    except BlockingIOError:
                        guard.close()
                        raise RuntimeError('Recorder is running; cannot safely read a WAL-free source')
                if Path(str(source)+'-wal').exists():
                    immutable = False
            try:
                db = sqlite3.connect(source.as_uri() + ('?mode=ro&immutable=1' if immutable else '?mode=ro'), uri=True)
            except BaseException:
                if guard is not None: guard.close()
                raise
            try:
                # One SQLite read transaction per source gives a consistent snapshot.
                db.execute('BEGIN')
                if 'parent_ids' in {r[1] for r in db.execute('PRAGMA table_info(samples)')}:
                    raise ValueError('Use --prepared and --merged-output for a detector replay')
                for ident, arm, stamp, stage, captured, raw in db.execute(
                        'SELECT sample_id,arm,stamp,stage,captured_ns,payload FROM samples ORDER BY captured_ns,sample_id'):
                    digest = hashlib.sha256(raw.encode()).hexdigest()
                    prior = con.execute('SELECT payload_sha256 FROM samples WHERE sample_id=?', (ident,)).fetchone()
                    if prior:
                        if prior[0] != digest:
                            raise ValueError(f'Conflicting payload for existing sample: {ident}')
                        duplicate += 1
                        continue
                    try:
                        valid = arm in (1, 2) and _quality(raw)
                    except (KeyError, TypeError, ValueError, OverflowError, OSError):
                        valid = False
                    if not valid:
                        skipped += 1
                        continue
                    split = _split(ident, arm, captured, manifest, seen)
                    if merged:
                        sample = json.loads(raw)
                        if (stamp != sample['capture_stamp_ns'] or stage != sample['stage']
                                or ident != f"arm{arm}:{sample['sample_id']}"):
                            raise ValueError(f'Conflicting capture metadata: {ident}')
                        # Compute this index only when importing a new qualified sample.
                        if encodings is None:
                            encodings = {_encoding_digest(json.loads(p)): s for p, s in con.execute(
                                'SELECT payload,split FROM samples')}
                        frame_key, window_key = (arm, stamp), (arm, captured // WINDOW_NS)
                        split = frames.get(frame_key, windows.get(window_key, split))
                        if split != 'train' and hashlib.sha256(ident.encode()).hexdigest() in seen:
                            raise ValueError(f'Already trained sample belongs to a holdout: {ident}')
                        _remember_split(frames, frame_key, split)
                        _remember_split(windows, window_key, split)
                        _remember_split(encodings, _encoding_digest(sample), split)
                        con.execute('INSERT INTO samples(sample_id,arm,stamp,stage,captured_ns,payload,'
                                    'split,payload_sha256,source,parent_ids) VALUES (?,?,?,?,?,?,?,?,?,?)',
                                    (ident, arm, stamp, stage, captured, raw, split, digest,
                                     'historical', json.dumps([ident])))
                    else:
                        con.execute('INSERT INTO samples(sample_id,arm,stamp,stage,captured_ns,payload,'
                                    'split,payload_sha256) VALUES (?,?,?,?,?,?,?,?)',
                                    (ident, arm, stamp, stage, captured, raw, split, digest))
                    added += 1
            finally:
                db.close()
                if guard is not None: guard.close()
        con.commit()
        counts = con.execute('SELECT split,arm,count(*) FROM samples GROUP BY split,arm ORDER BY split,arm').fetchall()
        return dict(dataset=str(destination), added=added, duplicates=duplicate, skipped_invalid=skipped,
                    counts=[dict(split=s, arm=a, count=n) for s, a, n in counts])
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


def record_run(destination, report, sample_ids):
    """Store run settings and split identities in the same cumulative file."""
    run = dict(report=report, sample_sha256={k: [hashlib.sha256(i.encode()).hexdigest() for i in ids]
                                             for k, ids in sample_ids.items()})
    payload = json.dumps(run, ensure_ascii=False, separators=(',', ':'))
    recorded_ns = time.time_ns()
    with sqlite3.connect(destination, timeout=10) as con:
        con.execute('INSERT INTO training_runs VALUES (?,?,?)',
                    (hashlib.sha256((str(recorded_ns) + payload).encode()).hexdigest(), recorded_ns, payload))
