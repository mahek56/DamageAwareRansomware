import calendar, fnmatch, gzip, json, os, time
from pathlib import Path

SCHEMA = 1
CAP = 260
ARG_CAPS = {'Buffer': 64, 'FileInformation': 64}
SMALL = 64 * 1024
LIST_CAP = 2000
ENH_CAP = 50000
ANOMALY_CAP = 200
SIG_KEYS = ('name', 'description', 'severity', 'confidence', 'weight', 'families', 'ttp', 'categories')
_epoch = {}


def ts_ms(s):
    try:
        e = _epoch.get(s[:19])
        if e is None:
            e = _epoch[s[:19]] = calendar.timegm(time.strptime(s[:19], '%Y-%m-%d %H:%M:%S'))
        if s[19] != ',': return -1
        return e * 1000 + int(s[20:23])
    except (ValueError, IndexError, TypeError):
        return -1


def _int(v):
    try: return int(v)
    except (ValueError, TypeError): return -1


def _size(o): return len(json.dumps(o, separators=(',', ':')))


def _clip(v, n=CAP): return v[:n] if isinstance(v, str) else v


def _clip_deep(o):
    if isinstance(o, str): return o[:CAP]
    if isinstance(o, list): return [_clip_deep(x) for x in o]
    if isinstance(o, dict): return {k: _clip_deep(v) for k, v in o.items()}
    return o


def _proc(p, ai, ci):
    cols = {k: [] for k in ('ts', 'tid', 'api', 'cat', 'st', 'rep', 'id')}
    fs = {}
    for i, c in enumerate(p.get('calls', [])):
        cols['ts'].append(ts_ms(c.get('timestamp', '')))
        cols['tid'].append(_int(c.get('thread_id')))
        cols['api'].append(ai(c.get('api', '')))
        cat = c.get('category', '')
        cols['cat'].append(ci(cat))
        st = c.get('status')
        cols['st'].append(1 if st is True else 0 if st is False else -1)
        cols['rep'].append(_int(c.get('repeated', 0)))
        cols['id'].append(_int(c.get('id')))
        if cat == 'filesystem':
            fs[i] = [[a.get('name'), _clip(a.get('value'), ARG_CAPS.get(a.get('name'), CAP)), _clip(a.get('pretty_value'))]
                     for a in c.get('arguments', [])]
    meta = {k: p.get(k) for k in ('process_id', 'process_name', 'parent_id', 'module_path', 'first_seen')}
    return {**meta, 'n': len(cols['ts']), **cols, 'fs': fs}


def extract_compact(path):
    with open(path) as f: d = json.load(f)
    return compact_from_report(d, Path(path).parent.name, os.path.getsize(path))


def compact_from_report(d, sample_id, raw_bytes):
    apis, cats = {}, {}
    ai = lambda s: apis.setdefault(s, len(apis))
    ci = lambda s: cats.setdefault(s, len(cats))
    b = d.get('behavior', {})
    procs = [_proc(p, ai, ci) for p in b.get('processes', [])]
    top, dropped = {}, {}
    for k, v in d.items():
        if k == 'behavior': continue
        if k == 'signatures' and isinstance(v, list):
            top[k] = [{kk: s.get(kk) for kk in SIG_KEYS if kk in s} for s in v if isinstance(s, dict)]
        elif k == 'debug' and isinstance(v, dict):
            top[k] = {'errors': _clip_deep(v.get('errors', []))[:ANOMALY_CAP], 'log_bytes': _size(v.get('log'))}
        elif _size(v) <= SMALL:
            top[k] = v
        else:
            dropped[k] = {'bytes': _size(v)}
    summary = {k: {'n': len(v), 'items': _clip_deep(v[:LIST_CAP])} if isinstance(v, list) else v
               for k, v in b.get('summary', {}).items()}
    enh = b.get('enhanced', [])
    tree = b.get('processtree', [])
    anomaly = b.get('anomaly', [])
    return {
        'v': SCHEMA, 'sample_id': sample_id, 'raw_bytes': raw_bytes,
        'apis': list(apis), 'cats': list(cats), 'procs': procs,
        'summary': summary,
        'enhanced': {'n': len(enh), 'items': _clip_deep(enh[:ENH_CAP])},
        'processtree': tree if _size(tree) <= SMALL else {'dropped_bytes': _size(tree)},
        'anomaly': {'n': len(anomaly), 'items': _clip_deep(anomaly[:ANOMALY_CAP])},
        'encryptedbuffers_n': len(b.get('encryptedbuffers', [])),
        'top': top, 'dropped': dropped,
    }


def save_compact(rec, path):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    with gzip.open(tmp, 'wt', compresslevel=6) as f: json.dump(rec, f, separators=(',', ':'))
    tmp.replace(path)
    return path.stat().st_size


def load_compact(path):
    with gzip.open(path, 'rt') as f: rec = json.load(f)
    for p in rec['procs']: p['fs'] = {int(k): v for k, v in p['fs'].items()}
    return rec


def merge_order(rec):
    import numpy as np
    P = rec['procs']
    n = [p['n'] for p in P]
    N = sum(n)
    cat = lambda k, dt: np.concatenate([np.asarray(p[k], dt) for p in P]) if N else np.zeros(0, dt)
    ts = cat('ts', np.int64)
    pid = np.repeat([p['process_id'] if isinstance(p['process_id'], int) else -1 for p in P], n).astype(np.int64)
    bad = bool((ts < 0).any()) or any(len(p['ts']) > 1 and bool((np.diff(np.asarray(p['ts'])) < 0).any()) for p in P)
    order = np.arange(N) if bad else np.lexsort((np.arange(N), pid, ts))
    proc = np.repeat(np.arange(len(P)), n)
    call = np.concatenate([np.arange(k) for k in n]) if N else np.zeros(0, np.int64)
    g = lambda a: a[order]
    return {'order': order, 'bad_ts': bad, 'ts': g(ts), 'proc': g(proc), 'call': g(call),
            'api': g(cat('api', np.int32)), 'cat': g(cat('cat', np.int32)), 'st': g(cat('st', np.int8)), 'rep': g(cat('rep', np.int64))}


def collapse_index(m):
    import numpy as np
    api, proc = m['api'], m['proc']
    new = np.ones(len(api), bool)
    new[1:] = (api[1:] != api[:-1]) | (proc[1:] != proc[:-1])
    return np.cumsum(new) - 1, np.flatnonzero(new)


def load_damage_rules(path):
    import yaml
    with open(path) as f: cfg = yaml.safe_load(f)
    rules = [(it['api'], set(it['file_information_class']) if 'file_information_class' in it else None, it['path_arg'], kind)
             for kind, items in cfg['calls'].items() for it in items]
    return {'rules': rules, 'exclude': tuple(cfg.get('exclude_path_prefix', [])), 'status': cfg.get('status'), 'level': cfg.get('level')}


def damage_path(api, args, rules):
    a = None
    for pat, fic, parg, _ in rules['rules']:
        if not fnmatch.fnmatchcase(api, pat): continue
        if a is None: a = {x[0]: x[1] for x in args}
        if fic is not None and a.get('FileInformationClass') not in fic: continue
        path = a.get(parg)
        return path if path and not path.startswith(rules['exclude']) else None
    return None


def build_trace(rec, rules, n_cap=1024):
    import numpy as np
    m = merge_order(rec)
    ev, starts = collapse_index(m)
    A, N = rec['apis'], len(m['api'])
    offs = np.concatenate([[0], np.cumsum([p['n'] for p in rec['procs']])])
    pos = np.empty(N, np.int64); pos[m['order']] = np.arange(N)
    first = {}
    for pi, p in enumerate(rec['procs']):
        for ci, args in p['fs'].items():
            if p['st'][ci] != 1: continue
            path = damage_path(A[p['api'][ci]], args, rules)
            if path is None: continue
            e, k = int(ev[pos[offs[pi] + ci]]), path.lower()
            if k not in first or e < first[k]: first[k] = e
    n_ev = min(len(starts), n_cap)
    dmg = np.zeros(n_ev, np.int32)
    for e in first.values():
        if e < n_ev: dmg[e] += 1
    return [A[i] for i in m['api'][starts][:n_cap]], dmg, len(first), int(len(starts)), N, len(rec['procs'])


def build_lenproc_features(rec, checkpoints, n_cap=1024):
    import numpy as np
    m = merge_order(rec)
    _, starts = collapse_index(m)
    process_ids = np.asarray([
        p['process_id'] if isinstance(p['process_id'], int) else -1
        for p in rec['procs']
    ], dtype=np.int64)
    event_process_ids = process_ids[m['proc'][starts[:n_cap]]]
    prefix_n_procs = np.zeros(n_cap, dtype=np.uint16)
    seen = set()
    for i, process_id in enumerate(event_process_ids):
        seen.add(int(process_id))
        prefix_n_procs[i] = len(seen)
    features = np.zeros((len(checkpoints), 2), dtype=np.int32)
    for i, checkpoint in enumerate(checkpoints):
        n_events = min(int(checkpoint), len(starts), n_cap)
        n_procs = int(prefix_n_procs[n_events - 1]) if n_events else 0
        features[i] = (n_events, n_procs)
    return features, prefix_n_procs
