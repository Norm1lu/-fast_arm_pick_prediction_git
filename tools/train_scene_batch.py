#!/usr/bin/env python3
"""Refresh the shared camera models under the recorder lock and deploy qualified checkpoints."""
import argparse
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

from consolidate_training import DEFAULT_DATASET, DEFAULT_MANIFEST, DEFAULT_CHECKPOINT, DEFAULT_SOURCE
from fast_arm_stem_learning.deployment import deploy_checkpoint
from fast_arm_stem_learning.training_dataset import sync_dataset, record_run

TOOLS = Path(__file__).resolve().parent
FILES = {'fruit': DEFAULT_CHECKPOINT.name, 'group': 'group_point3d.json'}
CONDITIONS = {'clean', 'partial', 'hidden', 'stem', 'leaf', 'tilt', 'mixed', 'fruit', 'sim'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def sample_ids(dataset):
    with closing(sqlite3.connect(dataset.as_uri()+'?mode=ro', uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='simulated_stems'").fetchone():
            raise ValueError('Import the MuJoCo export with consolidate_training.py --simulation first')
        return {part: [row[0] for row in db.execute(
            'SELECT sample_id FROM samples WHERE split=? UNION ALL '
            'SELECT id FROM simulated_stems WHERE split=? ORDER BY 1', (part, part))]
            for part in ('train', 'val', 'test')}


def qualifies(report, stress, branch):
    if report['branch'] != branch or report['violations'] or report['selected'] == 'frozen':
        return False
    old, new = (report['testing'][key] for key in ('installed', 'candidate'))
    if set(new) != CONDITIONS or set(old) != CONDITIONS:
        return False
    for k in CONDITIONS:
        for camera in ('1', '2', 'all'):
            a, b = old[k][camera], new[k][camera]
            if not (b['n'] > 0 and b['mean'] <= a['mean'] and b['p90'] <= a['p90']
                    and b.get('unavailable', 0) <= a.get('unavailable', 0)):
                return False
    for kind in (['merged', 'separated'] if branch == 'fruit' else
                 ['merged', 'separated', 'merged_group_only', 'separated_group_only']):
        pair = stress['testing'][branch][kind]
        before, after = (pair[name]['all'] for name in ('installed', 'candidate'))
        if (not after['attempts'] or after['guarded_wrong_neighbour']
                or after['guarded_total_over10'] > before['guarded_total_over10']):
            return False
        if kind.startswith('separated') and (not after['guarded_passed']['n'] or
                after['guarded_passed']['n'] < before['guarded_passed']['n']):
            return False
    return True


def finish(out, dataset, targets, sync, *, no_deploy):
    """Call while holding the recorder lock. Match all reports to the files being promoted."""
    stress = read(out/'neighbour_runtime.json')
    real, sim = (read(out/name/'manifest.json') for name in ('real', 'rendered'))
    ids = sample_ids(dataset)
    if any(len(ids[k]) != real['input_rows'][k] + sim['input_rows'][k] for k in ids):
        raise ValueError('Dataset counts changed during training')
    reports = {branch: read(out/branch/'report.json') for branch in FILES}
    ready = {}
    for branch, filename in FILES.items():
        candidate, target = out/branch/filename, targets[branch]
        report, comparison = reports[branch], stress['model_sha256'][branch]
        if (digest(candidate) != report['sha256'] or report['sha256'] != comparison['candidate']
                or digest(target) != report['baseline_sha256']
                or report['baseline_sha256'] != comparison['installed']):
            raise ValueError('Checkpoint changed since evaluation')
        ready[branch] = (qualifies(report, stress, branch) and
                         read(candidate).get('scene_refinement') is not None and
                         report['baseline_sha256'] != report['sha256'])
    summary = dict(sync=sync, output=str(out), camera_frame='input_camera_optical_frame_m',
                   real=real, simulated=sim, reports=reports, neighbour_seed=stress['seed'],
                   neighbour_report_sha256=digest(out/'neighbour_runtime.json'),
                   passed_quality_gate=ready, no_deploy=no_deploy)
    (out/'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    record_run(dataset, summary, ids)
    deployed = {}
    if not no_deploy and any(ready.values()):
        backup = out/'previous_models'
        backup.mkdir()
        for branch, filename in FILES.items():
            if ready[branch]:
                if digest(targets[branch]) != reports[branch]['baseline_sha256']:
                    raise RuntimeError('Deployed model changed before replacement')
                deployed[branch] = deploy_checkpoint(out/branch/filename, targets[branch], backup/filename)
            else:
                (backup/filename).write_bytes(targets[branch].read_bytes())
            (out/'deployment.json').write_text(json.dumps(deployed, indent=2)+'\n')
    print(json.dumps(dict(passed=ready, deployed=deployed), indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_SOURCE.parent)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deploy-path', type=Path, default=DEFAULT_CHECKPOINT,
                   help='Shared fruit checkpoint, with group_point3d.json beside it')
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--seed', type=int, default=121819)
    p.add_argument('--train-variants', type=int, default=7)
    p.add_argument('--no-deploy', action='store_true')
    args = p.parse_args()
    if not (1 <= args.epochs <= 1000 and 1 <= args.train_variants <= 64 and args.workers > 0):
        p.error('Use 1..1000 epochs, 1..64 training variants and positive workers')
    out, dataset = args.output.expanduser().resolve(), args.dataset.expanduser().resolve()
    source = args.data.expanduser().resolve()/'samples.sqlite3'
    fruit = args.deploy_path.expanduser().resolve()
    targets = dict(fruit=fruit, group=fruit.with_name(FILES['group']))
    if out.exists() or not all(path.is_file() for path in (*targets.values(), source, dataset)):
        p.error('Use a new output directory, the cumulative database and an existing model pair')
    if targets['fruit'] == targets['group']:
        p.error('Fruit and group checkpoints must have distinct paths')
    def run(script, *options):
        subprocess.run([sys.executable, str(TOOLS/script), *map(str, options)], check=True)
    with (source.parent/'.learner.lock').open('r') as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error('The sample recorder is running. Stop picking before offline training')
        sync = sync_dataset(dataset, [source], DEFAULT_MANIFEST, fruit, source_locked=True)
        ids = sample_ids(dataset)
        snapshot = out/'baseline'
        snapshot.mkdir(parents=True, exist_ok=False)
        for key, filename in FILES.items():
            (snapshot/filename).write_bytes(targets[key].read_bytes())
        for folder, flags in [('real', []), ('rendered', ['--sim'])]:
            run('scene_features.py', '--dataset', dataset, '--fruit', snapshot/FILES['fruit'],
                '--group', snapshot/FILES['group'], '--baseline', snapshot, '--output', out/folder,
                '--seed', args.seed, '--train-variants', args.train_variants, '--workers', args.workers, *flags)
        for branch in FILES:
            run('train_scene.py', '--real', out/'real', '--sim', out/'rendered', '--branch', branch,
                '--output', out/branch, '--epochs', args.epochs)
        run('audit_neighbour.py', '--pair-only', '--run', out, '--dataset', dataset,
            '--baseline', snapshot, '--seed', 9664501, '--output', out/'neighbour_runtime.json')
        if ids != sample_ids(dataset):
            raise RuntimeError('Cumulative dataset changed during training')
        finish(out, dataset, targets, sync, no_deploy=args.no_deploy)


if __name__ == '__main__':
    main()
