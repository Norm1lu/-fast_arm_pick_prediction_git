#!/usr/bin/env python3
"""Append qualified RGB-D samples to the persistent shared training dataset."""
import argparse
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE
sys.path.insert(0, str(PACKAGE))
from fast_arm_stem_learning.training_dataset import append_simulation, merge_prepared, sync_dataset

DEFAULT_DATASET = ROOT / 'data/stem_learning/training.sqlite3'
DEFAULT_SOURCE = Path('~/fast_arm_data/stem_learning/samples.sqlite3').expanduser()
DEFAULT_MANIFEST = ROOT / 'results/validation/stem_learning_retrain_20261118/report.json'
DEFAULT_CHECKPOINT = PACKAGE / 'models/stem_shared_candidate_20261117.json'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--source', type=Path, action='append', help='Sample database; may be repeated')
    p.add_argument('--simulation', type=Path, help='Append a MuJoCo stems.sqlite3 export')
    p.add_argument('--prepared', type=Path, help='Detector replay with frozen splits and frame provenance')
    p.add_argument('--merged-output', type=Path, help='New cumulative database for the replay merge')
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    args = p.parse_args()
    if args.simulation:
        if args.prepared or args.merged_output or args.source:
            p.error('Import simulation as a separate operation')
        print(json.dumps(append_simulation(args.dataset, args.simulation), indent=2))
        return
    if args.prepared or args.merged_output:
        if not (args.prepared and args.merged_output) or args.source:
            p.error('Use --prepared and --merged-output together, separately from --source')
        print(json.dumps(merge_prepared(args.dataset, args.prepared, args.merged_output), indent=2))
        return
    print(json.dumps(sync_dataset(args.dataset, args.source or [DEFAULT_SOURCE],
                                  args.manifest, args.checkpoint), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
