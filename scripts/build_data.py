import argparse, collections as C, gzip, hashlib, json, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
from damageaware import splits
from damageaware.contracts import LABELS, N_CAP, default_checkpoints, load_meta, load_trace
from damageaware.parse import build_lenproc_features, build_trace, extract_compact, load_compact, load_damage_rules, save_compact


def read_manifest(path):
    if not path.exists(): return {}
    return {r['id']: r for r in map(json.loads, path.read_text().splitlines()) if r}


def write_manifest(path, recs):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in sorted(recs.values(), key=lambda r: r['id'])))
    tmp.replace(path)


def extract(a):
    src, out = Path(a.src), Path(a.out) / a.cls
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / '_manifest.jsonl'
    man = read_manifest(man_path)
    t0, n_ok, aborted = time.time(), 0, False
    try:
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            sid, dst = d.name, out / f'{d.name}.json.gz'
            if dst.exists():
                man.setdefault(sid, {'id': sid, 'status': 'ok', 'out_bytes': dst.stat().st_size})
                continue
            rep = d / 'report.json'
            if not rep.exists():
                man[sid] = {'id': sid, 'status': 'empty'}; continue
            need = a.min_free_mb * 1e6 + 4 * rep.stat().st_size
            if shutil.disk_usage(out).free < need:
                print(f'STOP at {sid[:12]}: free {shutil.disk_usage(out).free / 1e6:.0f} MB < needed {need / 1e6:.0f} MB (swap headroom)', file=sys.stderr)
                aborted = True; break
            try:
                rec = extract_compact(rep)
            except ValueError as e:
                man[sid] = {'id': sid, 'status': 'invalid', 'raw_bytes': rep.stat().st_size, 'error': str(e)[:120]}; continue
            nb = save_compact(rec, dst); n_ok += 1
            man[sid] = {'id': sid, 'status': 'ok', 'raw_bytes': rec['raw_bytes'], 'out_bytes': nb,
                        'n_calls': sum(p['n'] for p in rec['procs']), 'n_procs': len(rec['procs'])}
            if a.limit and n_ok >= a.limit: break
    finally:
        write_manifest(man_path, man)
    c = {}
    for r in man.values(): c[r['status']] = c.get(r['status'], 0) + 1
    ok = [r for r in man.values() if r['status'] == 'ok' and 'raw_bytes' in r]
    print(f'{a.cls}: {c}  new_ok={n_ok}  {time.time() - t0:.0f}s  aborted={aborted}')
    if ok: print(f'raw {sum(r["raw_bytes"] for r in ok) / 1e6:.0f} MB -> compact {sum(r["out_bytes"] for r in ok) / 1e6:.1f} MB')
    return 1 if aborted else 0


def archive_sizes(archive):
    out = subprocess.run(['bsdtar', '-tvf', archive], capture_output=True, text=True, check=True).stdout
    sizes, top = {}, None
    for line in out.splitlines():
        parts = line.split(None, 8)
        path = parts[-1]
        if path.endswith('/report.json'):
            top = path.split('/')[0]; sizes[path.split('/')[1]] = int(parts[4])
    return sizes, top


def extract_archive(a):
    man_path = Path(a.out) / a.cls / '_manifest.jsonl'
    sizes, top = archive_sizes(a.archive)
    man = read_manifest(man_path)
    todo = sorted(i for i in sizes if man.get(i, {}).get('status') != 'ok')
    tmp = Path(a.tmp)
    if tmp.exists() and any(tmp.iterdir()):
        print(f'refusing: {tmp} exists and is not empty', file=sys.stderr); return 2
    batches, cur, cur_b = [], [], 0
    for i in todo:
        if cur and cur_b + sizes[i] > a.batch_gb * 1e9: batches.append(cur); cur, cur_b = [], 0
        cur.append(i); cur_b += sizes[i]
    if cur: batches.append(cur)
    print(f'{a.cls}: {len(todo)} of {len(sizes)} reports to extract in {len(batches)} batches')
    unresolved = []
    for n, ids in enumerate(batches, 1):
        tmp.parent.mkdir(parents=True, exist_ok=True)
        need = sum(sizes[i] for i in ids) + a.min_free_mb * 1e6 + 4 * max(sizes[i] for i in ids)
        if shutil.disk_usage(tmp.parent).free < need:
            print(f'STOP before batch {n}: free {shutil.disk_usage(tmp.parent).free / 1e9:.1f} GB < needed {need / 1e9:.1f} GB', file=sys.stderr); return 1
        tmp.mkdir(exist_ok=True)
        lst = tmp / '_members.txt'
        lst.write_text(''.join(f'{top}/{i}/report.json\n' for i in ids))
        subprocess.run(['bsdtar', '-xf', a.archive, '-C', str(tmp), '-T', str(lst)], check=True)
        print(f'batch {n}/{len(batches)}: {len(ids)} reports, {sum(sizes[i] for i in ids) / 1e9:.1f} GB')
        rc = extract(argparse.Namespace(cls=a.cls, src=str(tmp / top), out=a.out, min_free_mb=a.min_free_mb, limit=0))
        man = read_manifest(man_path)
        bad = [i for i in ids if man.get(i, {}).get('status') != 'ok']
        if rc: print('extract aborted, batch folder kept for inspection', file=sys.stderr); return rc
        shutil.rmtree(tmp)
        if bad: print(f'  {len(bad)} not ok in this batch (invalid in the source archive)'); unresolved += bad
    print(f'done. not ok after archive extraction: {len(unresolved)}')
    return 0


def events_cache(a, rules, n_cap=N_CAP):
    key = hashlib.md5(Path(a.damage_cfg).read_bytes()).hexdigest()[:8]
    suffix = '' if n_cap == N_CAP else f'_n{n_cap}'
    path = Path(a.interim) / f'_events_{key}{suffix}.jsonl.gz'
    done = {}
    if path.exists():
        with gzip.open(path, 'rt') as f:
            for l in f:
                r = json.loads(l); done[(r['cls'], r['id'])] = r
    n, t0 = 0, time.time()
    with gzip.open(path, 'at') as f:
        for cls in LABELS:
            for r in read_manifest(Path(a.interim) / cls / '_manifest.jsonl').values():
                if r['status'] != 'ok' or (cls, r['id']) in done: continue
                names, dmg, total, n_full, n_calls, n_procs = build_trace(load_compact(Path(a.interim) / cls / f"{r['id']}.json.gz"), rules, n_cap)
                rec = {'id': r['id'], 'cls': cls, 'names': names, 'dmg': dmg.tolist(), 'total': total, 'n_full': n_full, 'n_calls': n_calls, 'n_procs': n_procs}
                f.write(json.dumps(rec) + '\n'); done[(cls, r['id'])] = rec; n += 1
                if n % 500 == 0: print(f'  events {n} {time.time() - t0:.0f}s', flush=True)
    print(f'events cache: {len(done)} samples ({n} new, {time.time() - t0:.0f}s)')
    return sorted(done.values(), key=lambda r: (LABELS.index(r['cls']), r['id']))


def write_dataset(out, recs, tokmap, meta, vocab, extra, n_cap=N_CAP):
    out = Path(out); (out / 'traces').mkdir(parents=True, exist_ok=True)
    keep = {r['id'] for r in recs}
    for f in (out / 'traces').glob('*.npz'):
        if f.stem not in keep: f.unlink()
    for r in recs:
        np.savez(out / 'traces' / f"{r['id']}.npz", tok=np.array([tokmap.get(t, 1) for t in r['names']], np.int32), dmg=np.array(r['dmg'], np.int32))
    meta.to_csv(out / 'meta.csv', index=False); extra.to_csv(out / 'meta_extra.csv', index=False)
    json.dump(vocab, open(out / 'vocab.json', 'w')); json.dump(default_checkpoints(n_cap), open(out / 'checkpoints.json', 'w'))


def validate(d, n_cap=N_CAP):
    d = Path(d); meta = load_meta(d); vocab = json.load(open(d / 'vocab.json')); V = len(vocab)
    for c in ['sample_id', 'label', 'split', 'split_random', 'cluster_id', 'n_events', 'total_damage_full']: assert c in meta.columns, c
    assert set(meta.label) <= set(LABELS) and set(meta.split) <= {'train', 'val', 'test'} and set(meta.split_random) <= {'train', 'val', 'test'}
    assert (meta.groupby('cluster_id').split.nunique() == 1).all(), 'cluster crosses splits'
    assert json.load(open(d / 'checkpoints.json')) == default_checkpoints(n_cap)
    assert vocab['<pad>'] == 0 and vocab['<unk>'] == 1 and len(set(vocab.values())) == V
    files = {p.stem for p in (d / 'traces').glob('*.npz')}
    assert files == set(meta.sample_id), f'trace files vs meta mismatch: {len(files)} vs {len(meta)}'
    for _, r in meta.iterrows():
        t = load_trace(d, r.sample_id); n = len(t['tok'])
        assert t['tok'].shape == t['dmg'].shape and n == r.n_events and 0 < n <= n_cap, r.sample_id
        assert t['tok'].min() >= 1 and t['tok'].max() < V, r.sample_id
        assert t['dmg'].min() >= 0 and t['dmg'].sum() <= r.total_damage_full, r.sample_id
    return len(meta)


def build_lenproc(a, n_cap=N_CAP):
    data_dir, compact_dir = Path(a.processed_data_dir), Path(a.interim)
    meta = load_meta(data_dir)
    checkpoints = default_checkpoints(n_cap)
    saved_checkpoints = json.load(open(data_dir / 'checkpoints.json'))
    if saved_checkpoints != checkpoints:
        sys.exit(f'{data_dir} checkpoints differ from the required N_CAP={N_CAP} schedule')
    if meta.sample_id.duplicated().any():
        sys.exit(f'{data_dir}/meta.csv contains duplicate sample_id values')
    if not set(meta.label) <= set(LABELS):
        sys.exit(f'{data_dir}/meta.csv contains an unsupported label')

    output = Path(a.lenproc_out) / 'lenproc_features.npz'
    if output.exists():
        sys.exit(f'refusing to overwrite existing feature file: {output}')
    sample_ids = np.asarray(meta.sample_id.astype(str).tolist(), dtype=str)
    features = np.empty((len(meta), len(checkpoints), 2), dtype=np.int32)
    prefix_n_procs = np.zeros((len(meta), n_cap), dtype=np.uint16)
    for i, row in enumerate(meta.itertuples(index=False)):
        compact_path = compact_dir / str(row.label) / f'{row.sample_id}.json.gz'
        if not compact_path.is_file():
            sys.exit(f'missing compact record for {row.sample_id}: {compact_path}')
        rec = load_compact(compact_path)
        if rec.get('sample_id') != str(row.sample_id):
            sys.exit(f'compact record sample_id mismatch: expected {row.sample_id}, got {rec.get("sample_id")}')
        features[i], prefix_n_procs[i] = build_lenproc_features(rec, checkpoints, n_cap)
    expected_events = meta.n_events.to_numpy(dtype=np.int32)
    if not np.array_equal(features[:, -1, 0], expected_events):
        mismatch = np.flatnonzero(features[:, -1, 0] != expected_events)
        examples = [(sample_ids[i], int(features[i, -1, 0]), int(expected_events[i])) for i in mismatch[:5]]
        sys.exit(f'last-checkpoint event counts differ from meta.csv for {len(mismatch)} traces; examples: {examples}')

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        np.savez_compressed(
            f,
            sample_ids=sample_ids,
            checkpoints=np.asarray(checkpoints, dtype=np.int32),
            features=features,
            prefix_n_procs=prefix_n_procs,
        )
    print(f'wrote {output}: features={features.shape}, prefix_n_procs={prefix_n_procs.shape}')
    print(f'verified final-checkpoint n_events for all {len(meta)} traces')
    return 0


def extend_dataset(a, rules, n_cap):
    source, out = Path(a.processed_data_dir), Path(a.out)
    if source.resolve() == out.resolve():
        sys.exit('source and output data directories must differ')
    if out.exists():
        sys.exit(f'refusing to overwrite existing output directory: {out}')
    if rules['status'] != 'frozen':
        sys.exit(f'{a.damage_cfg} is not frozen (D10); refusing to build')

    source_meta = load_meta(source)
    source_checkpoints = json.load(open(source / 'checkpoints.json'))
    if source_checkpoints != default_checkpoints(N_CAP):
        sys.exit(f'{source} must use the original N_CAP={N_CAP} checkpoint schedule')
    if source_meta.sample_id.duplicated().any():
        sys.exit(f'{source}/meta.csv contains duplicate sample_id values')
    if not set(source_meta.label) <= set(LABELS):
        sys.exit(f'{source}/meta.csv contains an unsupported label')
    vocab = json.load(open(source / 'vocab.json'))
    if vocab.get('<pad>') != 0 or vocab.get('<unk>') != 1:
        sys.exit(f'{source}/vocab.json does not satisfy the existing vocabulary contract')

    recs, extra_rows = [], []
    for row in source_meta.itertuples(index=False):
        compact_path = Path(a.interim) / str(row.label) / f'{row.sample_id}.json.gz'
        if not compact_path.is_file():
            sys.exit(f'missing compact record for {row.sample_id}: {compact_path}')
        rec = load_compact(compact_path)
        if rec.get('sample_id') != str(row.sample_id):
            sys.exit(f'compact record sample_id mismatch for {row.sample_id}')
        names, dmg, total, n_full, n_calls, n_procs = build_trace(rec, rules, n_cap)
        if total != int(row.total_damage_full):
            sys.exit(f'full-trace damage changed for {row.sample_id}: source={row.total_damage_full}, rebuilt={total}')
        recs.append({
            'id': str(row.sample_id), 'cls': str(row.label), 'names': names,
            'dmg': dmg.tolist(), 'total': total, 'n_full': n_full,
        })
        extra_rows.append({
            'sample_id': str(row.sample_id), 'n_calls': n_calls,
            'n_procs': n_procs, 'n_events_full': n_full,
        })

    meta = source_meta.copy()
    meta['n_events'] = [len(rec['names']) for rec in recs]
    extra = pd.DataFrame(extra_rows)
    write_dataset(out, recs, vocab, meta, vocab, extra, n_cap)
    n = validate(out, n_cap)
    info = {
        'built': time.strftime('%Y-%m-%d %H:%M:%S'),
        'git_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None,
        'damage_cfg': a.damage_cfg,
        'damage_cfg_md5': hashlib.md5(Path(a.damage_cfg).read_bytes()).hexdigest(),
        'level': rules['level'],
        'n_cap': n_cap,
        'source_data_dir': str(source),
        'samples': n,
        'vocab_size': len(vocab),
    }
    json.dump(info, open(out / 'build_info.json', 'w'), indent=1)
    print(f'built {n} cap-extended samples in {out}; n_cap={n_cap}; vocab {len(vocab)}')
    print('sample IDs, labels, splits, and source vocabulary were copied without recomputing splits or vocabulary')
    return 0


def build(a):
    config = yaml.safe_load(open(a.config))
    n_cap = int(config.get('n_cap', N_CAP))
    if n_cap <= 0:
        sys.exit(f'invalid n_cap in {a.config}: {n_cap}')
    if a.build_lenproc:
        if a.extend_cap:
            sys.exit('--build-lenproc and --extend-cap cannot be used together')
        return build_lenproc(a, n_cap)
    rules = load_damage_rules(a.damage_cfg)
    if a.extend_cap:
        return extend_dataset(a, rules, n_cap)
    if rules['status'] != 'frozen': sys.exit(f'{a.damage_cfg} is not frozen (D10); refusing to build')
    seed = config['seeds'][0]
    recs = events_cache(a, rules, n_cap)
    groups = {}
    for i, r in enumerate(recs): groups.setdefault(hashlib.md5(','.join(r['names']).encode()).hexdigest(), []).append(i)
    keep, conflict, dup = [], 0, 0
    for g in groups.values():
        if len({recs[i]['cls'] for i in g}) > 1: conflict += len(g); continue
        keep.append(g[0]); dup += len(g) - 1
    recs = [recs[i] for i in sorted(keep)]
    labels = [r['cls'] for r in recs]
    cl = splits.near_dup_clusters(splits.minhash_all([r['names'] for r in recs], seed))
    strata = [r['cls'] if r['cls'] != 'ransomware' else ('ransomware_damage' if r['total'] > 0 else 'ransomware_none') for r in recs]
    sp, rsp = splits.assign_splits(cl, strata, seed), splits.random_split(labels, seed)
    cnt = C.Counter(t for r, s in zip(recs, sp) if s == 'train' for t in r['names'])
    vocab = {'<pad>': 0, '<unk>': 1} | {t: i + 2 for i, (t, _) in enumerate(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])))}
    meta = pd.DataFrame({'sample_id': [r['id'] for r in recs], 'label': labels, 'split': sp, 'split_random': rsp, 'cluster_id': cl,
                         'n_events': [len(r['names']) for r in recs], 'total_damage_full': [r['total'] for r in recs]})
    extra = pd.DataFrame({'sample_id': meta.sample_id, 'n_calls': [r['n_calls'] for r in recs], 'n_procs': [r['n_procs'] for r in recs], 'n_events_full': [r['n_full'] for r in recs]})
    write_dataset(a.out, recs, vocab, meta, vocab, extra, n_cap)
    n = validate(a.out, n_cap)
    info = {'built': time.strftime('%Y-%m-%d %H:%M:%S'), 'git_commit': None, 'seed': seed, 'damage_cfg': a.damage_cfg, 'damage_cfg_md5': hashlib.md5(Path(a.damage_cfg).read_bytes()).hexdigest(),
            'level': rules['level'], 'n_cap': n_cap, 'dropped_exact_duplicates': dup, 'dropped_label_conflicts': conflict, 'samples': n, 'vocab_size': len(vocab)}
    json.dump(info, open(Path(a.out) / 'build_info.json', 'w'), indent=1)
    print(f'built {n} samples in {a.out} (dropped {dup} exact duplicates, {conflict} conflicting); vocab {len(vocab)}; clusters {len(set(cl.tolist()))}')
    print(pd.crosstab(meta.label, meta.split).to_string()); print('random split:'); print(pd.crosstab(meta.label, meta.split_random).to_string())
    big = meta.groupby('cluster_id').size().sort_values(ascending=False); print('largest clusters:', big.head(5).tolist())
    unk = {s: np.mean([t == 1 for r, x in zip(recs, sp) if x == s for t in [vocab.get(q, 1) for q in r['names']]]) for s in ('val', 'test')}
    print('UNK token rate val/test:', {k: round(float(v), 5) for k, v in unk.items()})
    if a.mini:
        rng = np.random.default_rng(seed); pick = []
        for lab in LABELS:
            for sname, k in (('train', 8), ('val', 2), ('test', 2)):
                g = [i for i, r in enumerate(recs) if r['cls'] == lab and sp[i] == sname]
                g = sorted(g, key=lambda i: (sum(recs[i]['dmg']) == 0, rng.random())) if lab == 'ransomware' else rng.permutation(g).tolist()
                pick += g[:k]
        pick = sorted(set(pick)); sub = [recs[i] for i in pick]
        mm, ee = meta.iloc[pick].reset_index(drop=True), extra.iloc[pick].reset_index(drop=True)
        write_dataset(a.mini_out, sub, vocab, mm, vocab, ee, n_cap); validate(a.mini_out, n_cap)
        print(f'mini dataset: {len(sub)} traces in {a.mini_out}'); print(pd.crosstab(mm.label, mm.split).to_string())
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--cls', required=True)
    e.add_argument('--src', required=True)
    e.add_argument('--out', default='data/interim')
    e.add_argument('--min-free-mb', type=int, default=300)
    e.add_argument('--limit', type=int, default=0)
    x = sub.add_parser('extract-archive')
    x.add_argument('--cls', required=True)
    x.add_argument('--archive', required=True)
    x.add_argument('--tmp', required=True)
    x.add_argument('--out', default='data/interim')
    x.add_argument('--batch-gb', type=float, default=2.5)
    x.add_argument('--min-free-mb', type=int, default=300)
    b = sub.add_parser('build')
    b.add_argument('--interim', default='data/interim')
    b.add_argument('--out', default='data/processed')
    b.add_argument('--mini-out', default='data/processed_mini')
    b.add_argument('--mini', type=int, default=50)
    b.add_argument('--damage-cfg', default='configs/damaging_apis.yaml')
    b.add_argument('--config', default='configs/default.yaml')
    b.add_argument('--build-lenproc', action='store_true')
    b.add_argument('--processed-data-dir', default='data/processed')
    b.add_argument('--lenproc-out', default='data/processed_lenproc')
    b.add_argument('--extend-cap', action='store_true')
    a = ap.parse_args()
    sys.exit({'extract': extract, 'extract-archive': extract_archive, 'build': build}[a.cmd](a))
