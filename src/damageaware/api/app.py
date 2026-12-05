import hashlib, json, os
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from damageaware.contracts import LABELS, default_checkpoints, load_meta, load_scores, load_trace
from damageaware.eval.core import first_alert
from damageaware.models import registry
from damageaware.parse import build_trace, compact_from_report, load_damage_rules

ROOT = Path(os.environ.get('DAMAGEAWARE_ROOT', Path(__file__).resolve().parents[3]))
CFG = yaml.safe_load(open(ROOT / 'configs/default.yaml'))
DATA = Path(os.environ.get('DAMAGEAWARE_DATA', ROOT / CFG['data_dir']))
RES = Path(os.environ.get('DAMAGEAWARE_RESULTS', ROOT / 'results'))
SFX = {'benign': '', 'nonransom': '_nonransom'}
CPS = default_checkpoints(CFG['n_cap'])
MAX_UPLOAD = int(float(os.environ.get('DAMAGEAWARE_MAX_UPLOAD_MB', 250)) * 1e6)

app = FastAPI(title='DamageAware API', version='1.0')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'], allow_methods=['GET', 'POST'], allow_headers=['*'])


def records(df):
    return json.loads(df.to_json(orient='records'))


def cal_ok(cal):
    if cal not in SFX: raise HTTPException(400, f'calibration must be one of {list(SFX)}')
    return cal


@lru_cache(maxsize=None)
def table(name, cal='benign'):
    p = RES / 'tables' / f'{name}{SFX[cal]}.csv'
    if not p.exists(): raise HTTPException(404, f'{p.name} not found; run scripts/evaluate.py')
    return pd.read_csv(p)


@lru_cache(maxsize=None)
def run_info(cal='benign'):
    p = RES / 'tables' / f'run_info{SFX[cal]}.json'
    if not p.exists(): raise HTTPException(404, f'{p.name} not found; run scripts/evaluate.py')
    return json.load(open(p))


@lru_cache(maxsize=None)
def meta():
    m = load_meta(DATA).set_index('sample_id')
    if (DATA / 'meta_extra.csv').exists(): m = m.join(pd.read_csv(DATA / 'meta_extra.csv').set_index('sample_id'))
    return m


@lru_cache(maxsize=None)
def vocab_inv():
    return {v: k for k, v in json.load(open(DATA / 'vocab.json')).items()}


@lru_cache(maxsize=None)
def scores(model, split, seed):
    p = RES / 'scores' / f'{model}_{split}_seed{seed}.npz'
    if not p.exists(): return None
    z = load_scores(p); return z['scores'], {s: i for i, s in enumerate(z['sample_ids'])}


def alpha_ok(alpha, cal='benign'):
    al = run_info(cal)['alphas']
    for a in al:
        if abs(a - alpha) < 1e-9: return a
    raise HTTPException(400, f'alpha must be one of {al}')


def subset_ok(subset):
    if subset not in ('all', 'damaging'): raise HTTPException(400, 'subset must be all or damaging')
    return subset


@app.get('/api/health')
def health(): return {'ok': True, 'data_dir': str(DATA), 'results_dir': str(RES)}


@app.get('/api/overview')
def overview():
    m = meta(); ri = run_info('benign')
    counts = pd.crosstab(m.label, m.split).reindex(index=LABELS, columns=['train', 'val', 'test'], fill_value=0)
    bi = DATA / 'build_info.json'
    return {'models': ri['models'], 'alphas': ri['alphas'], 'seeds': ri['seeds_used'], 'n_test': ri['n_test'], 'n_test_ransomware': ri['n_test_ransomware'],
            'calibrations': [c for c in SFX if (RES / 'tables' / f'run_info{SFX[c]}.json').exists()], 'bootstrap': ri['bootstrap'], 'damage_level': CFG.get('damage_level'), 'n_cap': CFG['n_cap'],
            'counts': {l: {s: int(counts.loc[l, s]) for s in counts.columns} for l in LABELS}, 'build_info': json.load(open(bi)) if bi.exists() else None}


@app.get('/api/results')
def results(calibration: str = 'benign', alpha: float | None = None, subset: str | None = None):
    cal_ok(calibration); t = table('main', calibration)
    if alpha is not None: a = alpha_ok(alpha, calibration); t = t[t.alpha.isna() | np.isclose(t.alpha, a)]
    if subset is not None: t = t[t.subset == subset_ok(subset)]
    return {'rows': records(t), 'models': run_info(calibration)['models']}


@app.get('/api/rankings')
def rankings(calibration: str = 'benign'):
    cal_ok(calibration); return {'rows': records(table('rankings', calibration))}


@app.get('/api/per_class')
def per_class(calibration: str = 'benign'):
    cal_ok(calibration); return {'rows': records(table('per_class', calibration))}


@app.get('/api/cdf')
def cdf(calibration: str = 'benign', alpha: float = 0.05, subset: str = 'all'):
    cal_ok(calibration); a = alpha_ok(alpha, calibration); subset_ok(subset); pt = table('per_trace', calibration)
    d = pt[(pt.label == 'ransomware') & np.isclose(pt.alpha, a)]
    if subset == 'damaging': d = d[d.total_damage_full > 0]
    top = max(float(d.damage_before_alert.max()), 1.0); grid = np.unique(np.concatenate([[0], np.round(np.geomspace(1, top + 1, 140))])).astype(int)
    curves = {}
    for m in run_info(calibration)['models']:
        ys = []
        for _, g in d[d.model == m].groupby('seed'):
            v = np.sort(g.damage_before_alert.to_numpy()); ys.append(np.searchsorted(v, grid, side='right') / len(v))
        curves[m] = np.round(np.mean(ys, axis=0), 4).tolist()
    return {'grid': grid.tolist(), 'curves': curves, 'n_traces': int(d[d.seed == d.seed.min()].sample_id.nunique())}


@app.get('/api/traces')
def traces(split: str = 'test', label: str | None = None, q: str | None = None, sort: str = 'total_damage_full', limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
           calibration: str = 'benign', alpha: float = 0.05):
    cal_ok(calibration); a = alpha_ok(alpha, calibration); m = meta()
    if split != 'all': m = m[m.split == split]
    if label: m = m[m.label == label]
    if q: m = m[m.index.str.startswith(q.lower())]
    m = m.sort_values([sort, 'n_events'], ascending=False) if sort in ('total_damage_full', 'n_events') else m.sort_index()
    pt = table('per_trace', calibration); s0 = int(pt.seed.min()); sub = pt[np.isclose(pt.alpha, a) & (pt.seed == s0)]
    look = {(r.model, r.sample_id): (bool(r.flagged), None if pd.isna(r.damage_before_alert) else float(r.damage_before_alert)) for r in sub.itertuples()}
    items = []
    for sid, r in m.iloc[offset:offset + limit].iterrows():
        al = {mod: {'flagged': look[(mod, sid)][0], 'damage': look[(mod, sid)][1]} for mod in run_info(calibration)['models'] if (mod, sid) in look}
        items.append({'id': sid, 'label': r.label, 'split': r.split, 'cluster_id': int(r.cluster_id), 'n_events': int(r.n_events), 'total_damage_full': int(r.total_damage_full), 'alerts': al})
    return {'total': int(len(m)), 'items': items, 'seed_shown': s0}


def detector_result(row, tau, n, cum, total):
    idx = int(first_alert(row[None], tau)[0]); caught = idx >= 0; seen = int(min(CPS[idx], n)) if caught else n
    return {'scores': np.round(np.asarray(row, float), 4).tolist(), 'tau': tau, 'caught': caught, 'alert_checkpoint': CPS[idx] if caught else None,
            'events_seen': seen if caught else None, 'damage_before_alert': int(cum[seen - 1]) if caught else int(total)}


@app.get('/api/trace/{sid}')
def trace(sid: str, calibration: str = 'benign', alpha: float = 0.05):
    cal_ok(calibration); a = alpha_ok(alpha, calibration); m = meta()
    if sid not in m.index: raise HTTPException(404, 'unknown sample_id')
    r = m.loc[sid]; t = load_trace(DATA, sid); inv = vocab_inv(); cum = np.cumsum(t['dmg']); n = len(t['tok'])
    out = {'id': sid, 'label': r.label, 'split': r.split, 'cluster_id': int(r.cluster_id), 'n_events': n, 'n_events_full': int(r.get('n_events_full', n)), 'total_damage_full': int(r.total_damage_full),
           'tokens': [inv.get(int(x), '?') for x in t['tok']], 'dmg': t['dmg'].tolist(), 'cum_damage': cum.tolist(), 'checkpoints': CPS, 'tau_alpha': a, 'detectors': {}}
    if r.split not in ('val', 'test'): return out | {'note': 'train split: detectors were fit on this trace, no scores are shown'}
    taus = table('taus', calibration); taus = taus[np.isclose(taus.alpha, a)]; ri = run_info(calibration)
    for mod in ri['models']:
        out['detectors'][mod] = {}
        for s in ri['seeds_used']:
            sc = scores(mod, r.split, s)
            if sc is None or sid not in sc[1]: continue
            tau = float(taus[(taus.model == mod) & (taus.seed == s)].tau.iloc[0])
            out['detectors'][mod][str(s)] = detector_result(sc[0][sc[1][sid]], tau, n, cum, int(r.total_damage_full))
    return out


@lru_cache(maxsize=None)
def damage_rules(): return load_damage_rules(ROOT / 'configs/damaging_apis.yaml')


@lru_cache(maxsize=None)
def vocab_ids(): return json.load(open(DATA / 'vocab.json'))


@lru_cache(maxsize=None)
def _load_detector(model, seed): return registry.load(RES / 'models', model, seed)


def detector(model, seed):
    return _load_detector(model, seed) if Path(registry.model_path(RES / 'models', model, seed)).exists() else None


def analyze_bytes(raw, filename, calibration, alpha):
    try: d = json.loads(raw)
    except ValueError: raise HTTPException(400, 'The file is not valid JSON. Upload a CAPE sandbox report (report.json).')
    procs = d.get('behavior', {}).get('processes') if isinstance(d, dict) and isinstance(d.get('behavior'), dict) else None
    if not isinstance(procs, list) or not all(isinstance(p, dict) and isinstance(p.get('calls'), list) for p in procs):
        raise HTTPException(400, 'This does not look like a CAPE report: expected behavior.processes[].calls. Executables cannot be analysed here, only sandbox reports.')
    tf = (d.get('target') or {}).get('file') or {} if isinstance(d.get('target'), dict) else {}
    sha = tf.get('sha256') if isinstance(tf.get('sha256'), str) and len(tf['sha256']) == 64 else hashlib.sha256(raw).hexdigest()
    det_meta = [x.get('family') for x in (d.get('detections') or []) if isinstance(x, dict)] if isinstance(d.get('detections'), list) else []
    rec = compact_from_report(d, sha, len(raw)); del d
    names, dmg, total, n_full, n_calls, n_procs = build_trace(rec, damage_rules(), CFG['n_cap'])
    if not names: raise HTTPException(400, 'No API calls found in this report.')
    voc = vocab_ids(); tok = np.array([voc.get(x, 1) for x in names], np.int32); n = len(tok); cum = np.cumsum(dmg)
    ri = run_info(calibration); taus = table('taus', calibration); taus = taus[np.isclose(taus.alpha, alpha)]; m = meta()
    out = {'filename': filename, 'sha256': sha, 'n_calls': n_calls, 'n_procs': n_procs, 'n_events': n, 'n_events_full': n_full, 'total_damage_full': int(total), 'unknown_tokens': int((tok == 1).sum()),
           'tokens': names, 'dmg': dmg.tolist(), 'cum_damage': cum.tolist(), 'checkpoints': CPS, 'tau_alpha': alpha, 'target': {'name': tf.get('name'), 'type': tf.get('type')}, 'cape_families': [f for f in det_meta if f],
           'in_dataset': {'split': m.loc[sha].split, 'label': m.loc[sha].label} if sha in m.index else None, 'classes': LABELS, 'detectors': {}, 'final_probs': {}, 'missing_models': []}
    for mod in ri['models']:
        out['detectors'][mod], out['final_probs'][mod] = {}, {}
        for s in ri['seeds_used']:
            det = detector(mod, s)
            if det is None: out['missing_models'].append(f'{mod}_seed{s}'); continue
            tau = float(taus[(taus.model == mod) & (taus.seed == s)].tau.iloc[0])
            out['detectors'][mod][str(s)] = detector_result(det.score_prefixes(tok, CPS), tau, n, cum, total)
            out['final_probs'][mod][str(s)] = np.round(det.final_probs(tok).astype(float), 4).tolist()
    return out


@app.post('/api/analyze')
async def analyze(request: Request, calibration: str = 'benign', alpha: float = 0.05, filename: str | None = None):
    cal_ok(calibration); a = alpha_ok(alpha, calibration); size, chunks = 0, []
    async for ch in request.stream():
        size += len(ch)
        if size > MAX_UPLOAD: raise HTTPException(413, f'File larger than {MAX_UPLOAD // 10**6} MB; set DAMAGEAWARE_MAX_UPLOAD_MB to raise the limit.')
        chunks.append(ch)
    if not size: raise HTTPException(400, 'Empty upload.')
    return await run_in_threadpool(analyze_bytes, b''.join(chunks), (filename or 'report.json')[:200], calibration, a)


@app.get('/api/audit')
def audit():
    p = RES / 'audit' / 'per_sample.jsonl'
    if not p.exists(): raise HTTPException(404, 'results/audit/per_sample.jsonl not found; run scripts/audit.py collect')
    df = pd.DataFrame([json.loads(l) for l in p.read_text().splitlines()]); pc = lambda s: [int(np.percentile(s, q)) for q in (10, 50, 90, 100)]
    classes = [{'label': c, 'n': int(len(d)), 'calls_p10_p50_p90_max': pc(d.n_calls), 'events_p10_p50_p90_max': pc(d.n_events), 'procs_p10_p50_p90_max': pc(d.n_procs),
                'zero_file_traces': int((d.union_files == 0).sum())} for c, d in df.groupby('cls')]
    r = df[(df.cls == 'ransomware') & (df.union_files > 0)]
    cover = [{'cap': c, 'share_first_damage_inside': float((r.first_ev < c).mean())} for c in (1024, 2048, 4096, 8192, 16384)]
    return {'classes': classes, 'ransomware_with_damage': int(len(r)), 'cap_coverage': cover, 'distinct_files_ransomware_p10_p50_p90_max': pc(df[df.cls == 'ransomware'].union_files)}


@app.get('/api/audit/markdown', response_class=PlainTextResponse)
def audit_md():
    p = ROOT / 'docs/AUDIT.md'; return p.read_text() if p.exists() else PlainTextResponse('docs/AUDIT.md not found', 404)


_demo = ROOT / 'demo_reports'
if _demo.exists(): app.mount('/demo', StaticFiles(directory=_demo), name='demo')
_dist = ROOT / 'frontend' / 'dist'
if _dist.exists(): app.mount('/', StaticFiles(directory=_dist, html=True), name='ui')
