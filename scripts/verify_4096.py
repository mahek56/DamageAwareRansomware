import argparse
from pathlib import Path

import numpy as np

from damageaware.contracts import default_checkpoints, load_json, load_meta, load_trace


def verify(old_dir, new_dir):
    old_dir, new_dir = Path(old_dir), Path(new_dir)
    old_meta, new_meta = load_meta(old_dir), load_meta(new_dir)
    ids = old_meta.sample_id.astype(str).to_numpy()
    new_ids = new_meta.sample_id.astype(str).to_numpy()
    if not np.array_equal(ids, new_ids):
        raise ValueError('sample IDs or row order differ between datasets')
    for column in ('label', 'split', 'split_random', 'cluster_id'):
        if not old_meta[column].equals(new_meta[column]):
            raise ValueError(f'{column} changed between datasets')
    if load_json(old_dir, 'vocab.json') != load_json(new_dir, 'vocab.json'):
        raise ValueError('vocab.json differs between datasets')
    if load_json(new_dir, 'checkpoints.json') != default_checkpoints(4096):
        raise ValueError('new dataset does not have the requested 4096-event checkpoints')

    mismatches = []
    longer_count = 0
    late_damage_count = 0
    for i, sample_id in enumerate(ids):
        old_trace = load_trace(old_dir, sample_id)
        new_trace = load_trace(new_dir, sample_id)
        old_n = len(old_trace['tok'])
        new_n = len(new_trace['tok'])
        if int(old_meta.iloc[i].n_events) != old_n:
            raise ValueError(f'old meta n_events differs from trace length for {sample_id}')
        if int(new_meta.iloc[i].n_events) != new_n:
            raise ValueError(f'new meta n_events differs from trace length for {sample_id}')
        if old_n > 1024:
            raise ValueError(f'old trace {sample_id} exceeds its 1024-event cap')
        same_prefix = (
            new_n >= old_n
            and np.array_equal(old_trace['tok'], new_trace['tok'][:old_n])
            and np.array_equal(old_trace['dmg'], new_trace['dmg'][:old_n])
        )
        if not same_prefix:
            mismatches.append(sample_id)
        longer_count += new_n > 1024
        late_damage_count += bool(np.any(new_trace['dmg'][1024:4096] > 0))
        if (i + 1) % 500 == 0:
            print(f'verified prefixes for {i + 1}/{len(ids)} traces', flush=True)

    total = len(ids)
    print(f'traces: {total}')
    print(f'first-1024 token/damage mismatches: {len(mismatches)}')
    if mismatches:
        print(f'mismatch sample IDs (first 10): {mismatches[:10]}')
    print(f'longer than 1024: {longer_count}/{total} ({longer_count / total:.12f})')
    print(f'damage in events 1025-4096: {late_damage_count}/{total} ({late_damage_count / total:.12f})')
    return 1 if mismatches else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-dir', default='data/processed')
    ap.add_argument('--new-dir', default='data/processed_4096')
    args = ap.parse_args()
    raise SystemExit(verify(args.old_dir, args.new_dir))


if __name__ == '__main__':
    main()
