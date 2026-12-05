from pathlib import Path
import numpy as np, pandas as pd
from damageaware.contracts import LABELS, load_meta, load_scores, load_trace

RANSOM = LABELS.index('ransomware')


def choose_tau(benign_val_scores, alpha):
    m = np.asarray(benign_val_scores).max(axis=1); n = len(m); k = int(np.floor(alpha * n))
    if k >= n: return 0.0
    return float(np.nextafter(np.float32(np.sort(m)[::-1][k]), np.float32(np.inf)))


def first_alert(scores, tau):
    hit = np.asarray(scores) >= np.float32(tau)
    return np.where(hit.any(1), hit.argmax(1), -1)


def load_eval_set(data_dir, ids):
    d = Path(data_dir); meta = load_meta(d).set_index('sample_id').loc[list(ids)]
    n_full = meta.n_events.to_numpy()
    if (d / 'meta_extra.csv').exists(): n_full = pd.read_csv(d / 'meta_extra.csv').set_index('sample_id').loc[list(ids)].n_events_full.to_numpy()
    y = np.array([LABELS.index(l) for l in meta.label])
    cum = {i: np.cumsum(load_trace(d, i)['dmg']) for i, yy in zip(ids, y) if yy == RANSOM}
    return {'ids': np.asarray(ids), 'y': y, 'n': meta.n_events.to_numpy(), 'n_full': n_full, 'total': meta.total_damage_full.to_numpy(), 'cum': cum}


def evaluate_run(val, test, ev, cps, alpha, val_y, calib='benign'):
    cal = (val_y == 0) if calib == 'benign' else (val_y != RANSOM)
    tau = choose_tau(val[cal], alpha); idx = first_alert(test, tau); caught = idx >= 0; cps = np.asarray(cps)
    seen = np.where(caught, np.minimum(cps[np.maximum(idx, 0)], ev['n']), ev['n'])
    r = np.flatnonzero(ev['y'] == RANSOM); damage, frac, frac_full = [], [], []
    for j in r:
        n = int(ev['n'][j]); c = caught[j]
        damage.append(float(ev['cum'][ev['ids'][j]][seen[j] - 1]) if c and seen[j] > 0 else float(ev['total'][j]) if not c else 0.0)
        frac.append(seen[j] / n if c else 1.0); frac_full.append(seen[j] / ev['n_full'][j] if c else 1.0)
    return {'tau': tau, 'val_fpr': float((val[cal].max(1) >= np.float32(tau)).mean()), 'flag': caught, 'alert_idx': idx, 'events_seen': seen,
            'r': r, 'damage': np.array(damage), 'frac': np.array(frac), 'frac_full': np.array(frac_full), 'pos': ev['total'][r] > 0}
