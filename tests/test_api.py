from pathlib import Path
import numpy as np, pandas as pd, pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / 'results/tables/main.csv').exists() or not (ROOT / 'data/processed/meta.csv').exists(), reason='needs real results and data/processed')


@pytest.fixture(scope='module')
def c():
    from damageaware.api.app import app
    return TestClient(app)


def test_overview_and_results(c):
    o = c.get('/api/overview').json(); assert o['models'] == ['bag', 'gru', 'cnn', 'transformer'] and o['seeds'] == [0, 1, 2, 3, 4] and set(o['counts']) == {'benign', 'ransomware', 'rat', 'spyware'}
    r = c.get('/api/results', params={'calibration': 'nonransom', 'alpha': 0.05, 'subset': 'all'}).json()['rows']; assert any(x['metric'] == 'recall' for x in r)
    assert c.get('/api/results', params={'alpha': 0.5}).status_code == 400 and c.get('/api/results', params={'calibration': 'x'}).status_code == 400


def test_cdf_monotone_and_ends_at_one(c):
    j = c.get('/api/cdf', params={'alpha': 0.05}).json()
    for m, y in j['curves'].items(): assert np.all(np.diff(y) >= -1e-9) and y[-1] > 0.99 and len(y) == len(j['grid'])


@pytest.mark.parametrize('cal', ['benign', 'nonransom'])
def test_trace_replay_matches_evaluator_output(c, cal):
    pt = pd.read_csv(ROOT / f'results/tables/per_trace{"" if cal == "benign" else "_nonransom"}.csv'); d = pt[(pt.label == 'ransomware') & (pt.alpha == 0.05) & (pt.seed == 0) & (pt.model == 'gru')].head(25)
    for r in d.itertuples():
        j = c.get(f'/api/trace/{r.sample_id}', params={'calibration': cal, 'alpha': 0.05}).json(); x = j['detectors']['gru']['0']
        assert x['caught'] == bool(r.flagged) and x['damage_before_alert'] == int(r.damage_before_alert)
        if r.flagged: assert x['alert_checkpoint'] == r.alert_checkpoint and x['events_seen'] == r.events_seen
        assert len(j['tokens']) == len(j['dmg']) == len(j['cum_damage']) == j['n_events']


def test_trace_list_and_train_trace_has_no_scores(c):
    j = c.get('/api/traces', params={'split': 'test', 'label': 'ransomware', 'limit': 5}).json(); assert j['total'] > 0 and len(j['items']) == 5 and set(j['items'][0]['alerts']) == {'bag', 'gru', 'cnn', 'transformer'}
    tr = c.get('/api/traces', params={'split': 'train', 'limit': 1}).json()['items'][0]['id']; assert c.get(f'/api/trace/{tr}').json()['detectors'] == {}
    assert c.get('/api/trace/nope').status_code == 404


def test_rankings_audit_and_per_class(c):
    assert len(c.get('/api/rankings').json()['rows']) == 12 and len(c.get('/api/per_class').json()['rows']) == 16
    a = c.get('/api/audit').json(); assert len(a['classes']) == 4 and a['cap_coverage'][0]['cap'] == 1024
    assert c.get('/api/audit/markdown').text.startswith('# AUDIT')


DEMO = ROOT / 'demo_reports'
needs_models = pytest.mark.skipif(not all((ROOT / 'results/models' / f'{m}_seed{s}.{e}').exists() for m, e in (('bag', 'npz'), ('gru', 'pt'), ('cnn', 'pt'), ('transformer', 'pt')) for s in range(5)) or not (DEMO / 'index.json').exists(),
                                  reason='needs saved models and demo reports')


@needs_models
@pytest.mark.parametrize('cal', ['benign', 'nonransom'])
def test_analyze_uploaded_report_reproduces_stored_results(c, cal):
    import json
    for item in json.loads((DEMO / 'index.json').read_text()):
        r = c.post('/api/analyze', params={'calibration': cal, 'alpha': 0.05, 'filename': item['file']}, content=(DEMO / item['file']).read_bytes()); assert r.status_code == 200, r.text[:300]
        up = r.json(); st = c.get(f"/api/trace/{item['sample_id']}", params={'calibration': cal, 'alpha': 0.05}).json()
        assert up['sha256'] == item['sample_id'] and up['in_dataset'] == {'split': item['split'], 'label': item['label']}
        assert up['tokens'] == st['tokens'] and up['dmg'] == st['dmg'] and up['total_damage_full'] == st['total_damage_full'] and up['n_events_full'] == st['n_events_full']
        for m, bySeed in st['detectors'].items():
            for s, d in bySeed.items():
                u = up['detectors'][m][s]
                assert np.allclose(u['scores'], d['scores'], atol=2e-4), (m, s)
                assert u['caught'] == d['caught'] and u['damage_before_alert'] == d['damage_before_alert'] and u['alert_checkpoint'] == d['alert_checkpoint']
        assert set(up['final_probs']) == {'bag', 'gru', 'cnn', 'transformer'} and all(abs(sum(p) - 1) < 1e-3 for m in up['final_probs'].values() for p in m.values())


def test_analyze_rejects_bad_uploads(c, monkeypatch):
    from damageaware.api import app as appmod
    assert c.post('/api/analyze', content=b'').status_code == 400
    assert c.post('/api/analyze', content=b'not json at all').status_code == 400
    assert c.post('/api/analyze', content=b'{"behavior": {"summary": {}}}').status_code == 400
    assert c.post('/api/analyze', content=b'[1,2,3]').status_code == 400
    monkeypatch.setattr(appmod, 'MAX_UPLOAD', 100)
    assert c.post('/api/analyze', content=b'{"a": "' + b'x' * 500 + b'"}').status_code == 413
