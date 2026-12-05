import argparse, collections as C, hashlib, json, re, sys, time
from pathlib import Path
import numpy as np
from damageaware.parse import load_compact, merge_order, collapse_index

CLASSES = ['benign', 'ransomware', 'rat', 'spyware']
N_CAP = 1024
OUT = Path('results/audit')
KINDS = 'WRDC'


def candidate(api, a):
    if api == 'NtWriteFile': return 'W', a.get('HandleName')
    if api.startswith('MoveFile'): return 'R', a.get('ExistingFileName')
    if api.startswith('DeleteFile') or api == 'NtDeleteFile': return 'D', a.get('FileName')
    if api.startswith('CopyFile'): return 'C', a.get('NewFileName')
    if api == 'NtSetInformationFile':
        fic = a.get('FileInformationClass')
        if fic == '10': return 'R', a.get('HandleName')
        if fic in ('13', '64'): return 'D', a.get('HandleName')
    return None, None


def sample_stats(rec, cls):
    m = merge_order(rec)
    A, N = rec['apis'], len(m['api'])
    ev, starts = collapse_index(m)
    offs = np.concatenate([[0], np.cumsum([p['n'] for p in rec['procs']])])
    pos = np.empty(N, np.int64); pos[m['order']] = np.arange(N)
    files = {k: {} for k in KINDS}; calls = {k: 0 for k in KINDS}; rep_dmg = 0
    nonfile = unresolved = 0; fsapi = C.defaultdict(lambda: [0, 0]); dpos, dw = [], []
    for pi, p in enumerate(rec['procs']):
        for ci, args in p['fs'].items():
            api = A[p['api'][ci]]; ok = p['st'][ci] == 1
            fsapi[api][0 if ok else 1] += 1
            if not ok: continue
            a = {x[0]: x[1] for x in args}
            kind, path = candidate(api, a)
            if kind is None: continue
            if not path: unresolved += 1; continue
            if path.startswith('\\Device\\'): nonfile += 1; continue
            g = pos[offs[pi] + ci]; w = 1 + p['rep'][ci]; rep_dmg += p['rep'][ci]
            calls[kind] += w; dpos.append(g); dw.append(w)
            key = path.lower(); e = int(ev[g])
            files[kind][key] = min(files[kind].get(key, e), e)
    union = {}
    for k in KINDS:
        for f, e in files[k].items(): union[f] = min(union.get(f, e), e)
    dpos, dw = np.asarray(dpos, np.int64), np.asarray(dw, np.int64)
    first_call = int(dpos.min()) if len(dpos) else -1
    first_ev = int(ev[dpos].min()) if len(dpos) else -1
    d2 = int(dw.sum())
    d2_cap_ev = int(dw[ev[dpos] < N_CAP].sum()) if len(dpos) else 0
    d2_cap_call = int(dw[dpos < N_CAP].sum()) if len(dpos) else 0
    seq = [A[i] for i in m['api'][starts][:N_CAP]]
    ts = m['ts']; tie = int((np.diff(ts) == 0).sum()) if N > 1 else 0
    cnt = np.bincount(m['api'], minlength=len(A)) if N else np.zeros(len(A), int)
    top = rec['top']; info = top.get('info', {}); tf = top.get('target', {}).get('file', {}) if isinstance(top.get('target'), dict) else {}
    det = top.get('detections') or []
    return {
        'id': rec['sample_id'], 'cls': cls, 'n_calls': N, 'n_procs': len(rec['procs']), 'n_events': int(len(starts)),
        'bad_ts': m['bad_ts'], 'ts_neg': int((ts < 0).sum()), 'ts_ties': tie,
        'rep_calls': int((m['rep'] > 0).sum()), 'rep_sum': int(m['rep'].sum()), 'rep_dmg': int(rep_dmg),
        'id_nonconsec': sum(int((np.diff(np.asarray(p['id'])) != 1).sum()) for p in rec['procs'] if p['n'] > 1),
        'files': {k: len(files[k]) for k in KINDS}, 'calls': calls, 'union_files': len(union),
        'union_in_cap': int(sum(e < N_CAP for e in union.values())), 'd2': d2, 'd2_cap_ev': d2_cap_ev, 'd2_cap_call': d2_cap_call,
        'first_call': first_call, 'first_ev': first_ev, 'nonfile': nonfile, 'unresolved': unresolved,
        'seq_md5': hashlib.md5(','.join(seq).encode()).hexdigest(), 'seq_len': len(seq),
        'fsapi': dict(fsapi), 'api_counts': {A[i]: int(c) for i, c in enumerate(cnt) if c},
        'info': {k: v for k, v in info.items() if not isinstance(v, (dict, list))} | {'machine': (info.get('machine') or {}).get('name') if isinstance(info.get('machine'), dict) else info.get('machine')},
        'tfile': {'type': tf.get('type'), 'size': tf.get('size'), 'name_ext': Path(tf.get('name') or '').suffix.lower()},
        'families': [d.get('family') for d in det if isinstance(d, dict)], 'malscore': top.get('malscore'),
        'sig_n': len(top.get('signatures') or []), 'duration': info.get('duration'), 'timeout': info.get('timeout'),
        'raw_bytes': rec['raw_bytes'],
    }


def collect(a):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'per_sample.jsonl'
    done = set()
    if path.exists():
        for l in path.read_text().splitlines():
            r = json.loads(l); done.add((r['cls'], r['id']))
    t0 = time.time(); n = 0
    with open(path, 'a') as f:
        for cls in CLASSES:
            mp = Path(a.interim) / cls / '_manifest.jsonl'
            if not mp.exists(): print('skip', cls, '(no manifest yet)'); continue
            for r in map(json.loads, mp.read_text().splitlines()):
                if r['status'] != 'ok' or (cls, r['id']) in done: continue
                f.write(json.dumps(sample_stats(load_compact(Path(a.interim) / cls / f"{r['id']}.json.gz"), cls)) + '\n'); n += 1
                if n % 200 == 0: f.flush(); print(cls, n, f'{time.time() - t0:.0f}s', flush=True)
    print(f'collected {n} new samples, {time.time() - t0:.0f}s')


def pct(x, ps=(10, 50, 90, 100)):
    x = np.asarray([v for v in x if v is not None and v == v], float)
    return '/'.join(str(int(np.percentile(x, q))) for q in ps) if len(x) else '-'


def md(rows, header):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def report(a):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import normalized_mutual_info_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    rows = [json.loads(l) for l in (OUT / 'per_sample.jsonl').read_text().splitlines()]
    df = pd.DataFrame(rows)
    L = ['# AUDIT (generated by scripts/audit.py report; numbers come from results/audit/per_sample.jsonl)', '']
    L += ['Percentile cells read p10/p50/p90/max. "Cap" means the first 1024 events after merging processes by timestamp (tie: process id, original index) and collapsing consecutive same-process same-API calls into one event.', '']
    man = {c: [json.loads(l) for l in (Path(a.interim) / c / '_manifest.jsonl').read_text().splitlines()] for c in CLASSES}
    L += ['## 1. Class counts', md([[c, len(man[c]), sum(r['status'] == 'ok' for r in man[c]), sum(r['status'] == 'invalid' for r in man[c]), sum(r['status'] == 'empty' for r in man[c])] for c in CLASSES], ['class', 'folders', 'ok', 'invalid', 'empty']), '']
    g = df.groupby('cls')
    L += ['## 2. Trace length', md([[c, pct(d.n_calls), pct(d.n_events), pct(d.n_procs), int((d.n_calls < 100).sum())] for c, d in g], ['class', 'calls', 'events (collapsed)', 'processes', 'traces under 100 calls']), '']
    L += ['## 3. Timestamps and order', md([[c, int(d.bad_ts.sum()), int(d.ts_neg.sum()), f'{100 * d.ts_ties.sum() / max(1, (d.n_calls - 1).sum()):.1f}%'] for c, d in g], ['class', 'traces with bad timestamps (fallback order)', 'unparsable timestamps', 'adjacent merged pairs with equal ms']), '']
    L += ['## 4. The `repeated` field', md([[c, f'{100 * d.rep_calls.sum() / d.n_calls.sum():.1f}%', int(d.rep_sum.sum()), int(d.id_nonconsec.sum())] for c, d in g], ['class', 'calls with repeated>0', 'sum of repeated', 'id gaps (id not previous+1)']), '',
          'Zero id gaps means suppressed repeats are not in the call list; occurrences = 1 + repeated per recorded call (consistent with CAPE, not checked against its source).', '']
    fsr = C.defaultdict(lambda: [0, 0])
    for r in rows:
        if r['cls'] == 'ransomware':
            for k, (o, f) in r['fsapi'].items(): fsr[k][0] += o; fsr[k][1] += f
    top = sorted(fsr.items(), key=lambda kv: -sum(kv[1]))[:25]
    L += ['## 5. Filesystem APIs in ransomware traces (top 25 by calls)', md([[k, o, f, f'{100 * o / max(1, o + f):.0f}%'] for k, (o, f) in top], ['api', 'success', 'fail', 'success %']), '']
    pat = re.compile(r'(write|delete|move|rename|copy|encrypt|setfile|truncate|replace)', re.I)
    ac = {c: C.Counter() for c in CLASSES}
    for r in rows: ac[r['cls']].update({k: v for k, v in r['api_counts'].items() if pat.search(k)})
    names = sorted({k for c in CLASSES for k in ac[c]}, key=lambda k: -sum(ac[c][k] for c in CLASSES))[:30]
    L += ['## 6. APIs whose name suggests write/delete/move/rename/copy/encrypt (all categories, calls)', md([[k] + [ac[c][k] for c in CLASSES] for k in names], ['api'] + CLASSES), '']
    L += ['## 7. Candidate damaging calls: can the file be resolved?', 'Candidates (NOT frozen): NtWriteFile, MoveFile*, DeleteFile*, NtDeleteFile, CopyFile*, NtSetInformationFile with class 10 (rename) or 13/64 (delete). Successful calls only.',
          md([[c, int(sum(sum(x.values()) for x in d.calls)), int(d.nonfile.sum()), int(d.unresolved.sum())] for c, d in g], ['class', 'resolved (counted, weighted by 1+repeated)', 'device or pipe path (excluded)', 'no path argument']), '']
    for c in ('ransomware',):
        d = df[df.cls == c]; zero = d[d.union_files == 0]; nz = d[d.union_files > 0]
        L += ['## 8. Distinct files modified per ransomware trace (D1 candidate)',
              md([['all traces', len(d), pct(d.union_files), pct(d.d2)], ['without zero-file traces', len(nz), pct(nz.union_files), pct(nz.d2)]], ['set', 'traces', 'distinct files', 'D2 weighted calls']), '',
              md([[k, pct([f[k] for f in d.files])] for k in KINDS], ['kind (W write, R rename or move source, D delete, C copy target)', 'distinct files']), '',
              f'Zero files: {len(zero)}; at most 3: {int((d.union_files <= 3).sum())}; at least 20: {int((d.union_files >= 20).sum())}.', '']
        wd = nz
        L += ['## 9. Does the damage fit inside the 1024-event cap? (ransomware, traces with damage)',
              md([['first damaging event index', pct(wd.first_ev)], ['first damaging raw call index', pct(wd.first_call)],
                  ['distinct files first touched inside cap', pct(wd.union_in_cap)], ['share of D2 inside cap (events)', pct(100 * wd.d2_cap_ev / wd.d2)],
                  ['traces with damage but none inside cap', int((wd.union_in_cap == 0).sum())], ['traces with all damage inside cap', int((wd.union_in_cap == wd.union_files).sum())]], ['quantity', 'value']), '']
        dud = d[(d.union_files == 0)]
        L += ['## 10. Dud candidates (ransomware)',
              md([['no distinct file modified', len(dud), pct(dud.n_calls)], ['no distinct file modified and under 500 calls', int((dud.n_calls < 500).sum()), '-'], ['under 100 calls', int((d.n_calls < 100).sum()), '-']], ['rule', 'traces', 'calls p10/p50/p90/max']), '']
    dup = []
    for c, d in g:
        vc = d.seq_md5.value_counts(); dup.append([c, len(d), int((vc > 1).sum()), int(vc[vc > 1].sum()), int((vc - 1).clip(lower=0).sum())])
    x = df.groupby('seq_md5').cls.nunique(); conflict = int((x > 1).sum())
    L += ['## 11. Duplicate capped sequences (exact)', md(dup, ['class', 'traces', 'duplicate groups', 'traces in groups', 'removable (keep one)']), '', f'Sequences shared by more than one class: {conflict}. Traces with capped sequence under 8 events: {int((df.seq_len < 8).sum())}.', '']
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    def probe(pos, neg, cols):
        d = df[df.cls.isin([pos] + neg)]; y = (d.cls == pos).astype(int)
        X = d[cols].to_numpy(float)
        p = cross_val_predict(HistGradientBoostingClassifier(max_depth=3, random_state=0), X, y, cv=cv, method='predict_proba')[:, 1]
        return roc_auc_score(y, p)
    df['log_calls'] = np.log1p(df.n_calls); df['events_capped'] = df.n_events.clip(upper=N_CAP)
    sp = [[f'ransomware vs {"+".join(neg)}', f'{probe("ransomware", neg, ["log_calls", "n_procs"]):.3f}', f'{probe("ransomware", neg, ["events_capped", "n_procs"]):.3f}'] for neg in (['benign'], ['rat', 'spyware'], ['benign', 'rat', 'spyware'])]
    L += ['## 12. Shortcut probe: classifier on length and process count only (5-fold CV AUC, random split)', md(sp, ['task', 'full call count + processes', 'capped events + processes']), '']
    inf = pd.DataFrame([{**r['info'], **{'tfile_' + k: v for k, v in r['tfile'].items()}, 'started_date': str(r['info'].get('started'))[:10], 'cls': r['cls']} for r in rows])
    irows = []
    for col in inf.columns:
        if col == 'cls': continue
        v = inf[col].map(str)
        if v.nunique() < 2: continue
        irows.append([col, v.nunique(), f'{normalized_mutual_info_score(inf.cls, v):.3f}'])
    irows.sort(key=lambda r: -float(r[2]))
    L += ['## 13. CAPE info and target fields vs class (NMI high with few distinct values = shortcut; high with many distinct values = near-unique id)', md(irows[:15], ['field', 'distinct values', 'NMI with class']), '']
    for col in ('started_date', 'package', 'machine', 'route', 'timeout'):
        t = inf.groupby('cls')[col].agg(lambda s: ', '.join(f'{k}:{v}' for k, v in s.map(str).value_counts().head(6).items()) if col != 'started_date' else f'{s.min()} to {s.max()}')
        L += [f'**{col} by class:** ' + '; '.join(f'{k}: {v}' for k, v in t.items()), '']
    fam = {c: C.Counter(f for r in rows if r['cls'] == c for f in r['families'] if f) for c in CLASSES}
    L += ['## 14. Family labels (top-level `detections`)', md([[c, f'{int(sum(1 for r in rows if r["cls"] == c and r["families"]))}/{int((df.cls == c).sum())}', ', '.join(f'{k}:{v}' for k, v in fam[c].most_common(8))] for c in CLASSES], ['class', 'traces with a family', 'top families']), '']
    shared = sorted(set.intersection(*[set(fam[c]) for c in ('ransomware', 'rat')]) | set(fam['ransomware']) & (set(fam['rat']) | set(fam['spyware']) | set(fam['benign'])))
    L += [f'Families appearing in ransomware and in another class: {", ".join(shared) if shared else "none"}.', '']
    Path(a.out).write_text('\n'.join(L) + '\n'); print('wrote', a.out, len(L), 'lines')



if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect'); c.add_argument('--interim', default='data/interim')
    r = sub.add_parser('report'); r.add_argument('--interim', default='data/interim'); r.add_argument('--out', default='docs/AUDIT.md')
    a = ap.parse_args()
    collect(a) if a.cmd == 'collect' else report(a)
