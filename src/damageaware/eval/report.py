import numpy as np
from scipy.stats import kendalltau, rankdata
from damageaware.eval.core import RANSOM

METRICS = ['recall', 'median_damage', 'p90_damage', 'mean_damage', 'never_caught', 'caught_zero_damage', 'median_frac', 'median_frac_full']


def ransom_metrics(R, ir):
    ir = np.asarray(ir)
    if len(ir) == 0: return {m: np.nan for m in METRICS}
    c = R['flag'][R['r']][ir]; d = R['damage'][ir]
    return {'recall': c.mean(), 'median_damage': np.median(d), 'p90_damage': np.percentile(d, 90), 'mean_damage': d.mean(), 'never_caught': 1 - c.mean(),
            'caught_zero_damage': (c & (d == 0)).mean(), 'median_frac': np.median(R['frac'][ir]), 'median_frac_full': np.median(R['frac_full'][ir])}


def point(R, y, subset):
    ir = np.arange(len(R['r'])); ir = ir[R['pos']] if subset == 'damaging' else ir
    out = ransom_metrics(R, ir); b = y == 0; o = y != RANSOM
    out['fpr_benign'] = R['flag'][b].mean(); out['fpr_nonransom'] = R['flag'][o].mean(); return out


def draw(rng, y):
    nr, b, o = (y == RANSOM).sum(), np.flatnonzero(y == 0), np.flatnonzero(y != RANSOM)
    return rng.integers(0, nr, nr), rng.choice(b, len(b)), rng.choice(o, len(o))


def boot_metrics(R, y, ir, ib, io, subset):
    sel = ir[R['pos'][ir]] if subset == 'damaging' else ir
    out = ransom_metrics(R, sel); out['fpr_benign'] = R['flag'][ib].mean(); out['fpr_nonransom'] = R['flag'][io].mean(); return out


def aggregate(runs, y, models, alphas, seeds, B, rng):
    names = METRICS + ['fpr_benign', 'fpr_nonransom']; rows = []; draws = [draw(rng, y) for _ in range(B)]; dist = {}
    for m in models:
        for a in alphas:
            for subset in ('all', 'damaging'):
                pts = [point(runs[(m, s, a)], y, subset) for s in seeds]
                bs = [[boot_metrics(runs[(m, s, a)], y, *dr, subset) for s in seeds] for dr in draws]
                for k in names:
                    if subset == 'damaging' and k.startswith('fpr'): continue
                    v = np.array([p[k] for p in pts]); bm = np.array([np.mean([x[k] for x in b]) for b in bs])
                    dist[(m, a, subset, k)] = bm
                    rows.append({'model': m, 'alpha': a, 'subset': subset, 'metric': k, 'mean': float(np.mean(v)), 'sd_seeds': float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                                 'ci_lo': float(np.nanpercentile(bm, 2.5)), 'ci_hi': float(np.nanpercentile(bm, 97.5)), 'n_seeds': len(v),
                                 'n_ransomware': int((y == RANSOM).sum()) if subset == 'all' else int(runs[(m, seeds[0], a)]['pos'].sum()), 'n_benign': int((y == 0).sum())})
    return rows, dist


def order_str(models, v):
    o = np.argsort(v, kind='stable'); out = models[o[0]]
    for i, j in zip(o, o[1:]): out += (' = ' if np.isclose(v[i], v[j], atol=1e-9) else ' < ') + models[j]
    return out


def discordant(d, f):
    n = len(d); return sum(1 for i in range(n) for j in range(i + 1, n) if np.sign(d[i] - d[j]) * np.sign(f[i] - f[j]) < 0)


def rankings(rows, dist, models, alphas, damage_metrics=('median_damage', 'p90_damage', 'mean_damage'), frac_metric='median_frac'):
    out = []; ms = np.array(models)
    for a in alphas:
        for subset in ('all', 'damaging'):
            get = lambda k: np.array([next(r['mean'] for r in rows if r['model'] == m and r['alpha'] == a and r['subset'] == subset and r['metric'] == k) for m in models])
            bf = np.array([dist[(m, a, subset, frac_metric)] for m in models]); pf = get(frac_metric)
            for dm in damage_metrics:
                bd = np.array([dist[(m, a, subset, dm)] for m in models]); pdm = get(dm)
                ok = np.flatnonzero(~(np.isnan(bd).any(0) | np.isnan(bf).any(0)))
                p_any = float(np.mean([discordant(bd[:, i], bf[:, i]) > 0 for i in ok])) if len(ok) else np.nan
                out.append({'alpha': a, 'subset': subset, 'damage_metric': dm, 'order_by_damage': order_str(ms, pdm), 'order_by_median_trace_fraction': order_str(ms, pf),
                            'discordant_pairs_point': discordant(pdm, pf), 'p_any_discordant_bootstrap': p_any})
    return out
