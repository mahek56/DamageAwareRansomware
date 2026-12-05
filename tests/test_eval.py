import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, 'scripts')
import make_stub_data as m
from damageaware.contracts import default_checkpoints
from damageaware.eval.core import choose_tau, evaluate_run, first_alert


def test_choose_tau_smallest_with_flagged_at_most_alpha():
    rng = np.random.default_rng(0); val = rng.random((40, 5)).astype(np.float32); mx = val.max(1)
    for a in (0.0, 0.05, 0.10, 0.25):
        tau = choose_tau(val, a); k = int(np.floor(a * 40))
        assert (mx >= np.float32(tau)).sum() <= k
        lower = np.float32(np.sort(mx)[::-1][k]) if k < 40 else None
        assert (mx >= lower).sum() > k


def test_alert_and_damage_hand_computed():
    cps = [8, 16, 24]; dmg = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 14)
    ev = {'ids': np.array(['r0', 'r1', 'r2', 'b0']), 'y': np.array([1, 1, 1, 0]), 'n': np.array([40, 12, 40, 40]), 'n_full': np.array([4000, 12, 40, 40]), 'total': np.array([11, 7, 5, 0]),
          'cum': {'r0': np.cumsum(dmg), 'r1': np.cumsum(np.array([0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0])), 'r2': np.zeros(40)}}
    test = np.array([[.1, .4, .9], [.1, .2, .3], [.1, .1, .1], [.1, .1, .1]], np.float32)
    val = np.array([[.1, .2, .3], [.0, .1, .2], [.2, .2, .2], [.1, .1, .1]], np.float32); val_y = np.zeros(4, int)
    r = evaluate_run(val, test, ev, cps, 0.25, val_y)
    assert np.isclose(r['tau'], 0.2, atol=1e-6) and r['tau'] > np.float32(0.2) and np.isclose(r['val_fpr'], 0.25)
    assert (r['alert_idx'] == [1, 2, -1, -1]).all()
    assert (r['damage'] == [6, 7, 5]).all()
    assert np.allclose(r['frac'], [16 / 40, 1.0, 1.0]) and np.isclose(r['frac_full'][0], 16 / 4000) and (r['pos'] == [True, True, True]).all()


def test_nonransom_calibration_is_stricter_and_bounded():
    val = np.array([[.1, .2], [.1, .1], [.1, .15], [.2, .2], [.8, .9], [.1, .7], [.9, .95]], np.float32); y = np.array([0, 0, 0, 0, 2, 3, 1])
    ev = {'ids': np.array(['r0']), 'y': np.array([1]), 'n': np.array([20]), 'n_full': np.array([20]), 'total': np.array([3]), 'cum': {'r0': np.arange(20)}}
    test = np.array([[.5, .6]], np.float32); b = evaluate_run(val, test, ev, [8, 16], 0.2, y, 'benign'); n = evaluate_run(val, test, ev, [8, 16], 0.2, y, 'nonransom')
    assert n['tau'] > b['tau'] and n['val_fpr'] <= 0.2 and (np.where(y != 1, val.max(1), 0) >= np.float32(n['tau'])).sum() / (y != 1).sum() <= 0.2


def test_first_alert_trace_level_any_checkpoint():
    s = np.array([[.2, .8, .1], [.1, .1, .1]], np.float32); assert (first_alert(s, 0.5) == [1, -1]).all()


def test_end_to_end_on_stub_scores(tmp_path, monkeypatch):
    d = tmp_path / 'stub'; m.make(d, n=500); monkeypatch.chdir(tmp_path); m.make_scores(d)
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / 'scripts/evaluate.py'), '--data-dir', str(d), '--models', 'stubA', 'stubB', '--seeds', '0', '--boot', '60', '--config', str(root / 'configs/default.yaml')],
                       cwd=tmp_path, env={'PYTHONPATH': str(root / 'src'), 'PATH': '/usr/bin:/bin'}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    t = pd.read_csv(tmp_path / 'results/tables/main.csv'); g = lambda mod, k: t[(t.model == mod) & (t.alpha == 0.1) & (t.subset == 'all') & (t.metric == k)]['mean'].item()
    assert g('stubA', 'median_damage') <= g('stubB', 'median_damage') and g('stubA', 'recall') > 0
    r2 = subprocess.run([sys.executable, str(root / 'scripts/evaluate.py'), '--data-dir', str(d), '--models', 'stubA', 'stubB', '--seeds', '0', '--boot', '30', '--calibrate-on', 'nonransom', '--config', str(root / 'configs/default.yaml')],
                        cwd=tmp_path, env={'PYTHONPATH': str(root / 'src'), 'PATH': '/usr/bin:/bin'}, capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr[-800:]
    tn = pd.read_csv(tmp_path / 'results/tables/main_nonransom.csv'); assert len(tn) > 0 and (tmp_path / 'results/figures/fpr_check_nonransom.png').exists()
    assert (pd.read_csv(tmp_path / 'results/tables/taus_nonransom.csv').val_fpr_calibration_set <= 0.1 + 1e-9).all()
    assert (tmp_path / 'results/figures/damage_cdf_alpha0.1.png').exists() and (tmp_path / 'results/tables/per_trace.csv').exists()
    assert (pd.read_csv(tmp_path / 'results/tables/taus.csv').val_fpr_calibration_set <= 0.1 + 1e-9).all()
