import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
from damageaware.contracts import LABELS, default_checkpoints, load_meta, load_scores
from damageaware.eval.core import RANSOM, evaluate_run, load_eval_set
from damageaware.eval.report import aggregate, rankings


def macro_f1_parts(y, p):
    cm = np.bincount(y * 4 + p, minlength=16).reshape(4, 4); tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(4), where=cm.sum(0) > 0); rec = np.divide(tp, cm.sum(1), out=np.zeros(4), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(4), where=(prec + rec) > 0); return prec, rec, f1


def git_commit():
    try: return subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError): return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir'); ap.add_argument('--models', nargs='+', required=True); ap.add_argument('--alphas', nargs='+', type=float)
    ap.add_argument('--seeds', nargs='+', type=int); ap.add_argument('--scores-dir', default='results/scores'); ap.add_argument('--out-dir', default='results')
    ap.add_argument('--calibrate-on', choices=['benign', 'nonransom'], default='benign'); ap.add_argument('--boot', type=int, default=1000); ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--no-plots', action='store_true')
    a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); data_dir = a.data_dir or cfg['data_dir']; alphas = a.alphas or cfg['alphas']
    sd = Path(a.scores_dir); cps = default_checkpoints(cfg['n_cap']); meta = load_meta(data_dir).set_index('sample_id'); runs, fin, ms = {}, {}, {}; sfx = '' if a.calibrate_on == 'benign' else '_nonransom'; ev = None; val_ids = test_ids = None
    seeds = [s for s in (a.seeds or cfg['seeds']) if all((sd / f'{m}_{sp}_seed{s}.npz').exists() for m in a.models for sp in ('val', 'test'))]
    if not seeds: sys.exit('no seed has val and test score files for all models')
    for m in a.models:
        for s in seeds:
            zv, zt = load_scores(sd / f'{m}_val_seed{s}.npz'), load_scores(sd / f'{m}_test_seed{s}.npz')
            assert list(zv['checkpoints']) == cps and list(zt['checkpoints']) == cps, f'{m} seed {s}: checkpoints differ from D04'
            if ev is None: val_ids, test_ids = zv['sample_ids'], zt['sample_ids']; ev = load_eval_set(data_dir, test_ids); val_y = np.array([LABELS.index(meta.label[i]) for i in val_ids])
            assert (zv['sample_ids'] == val_ids).all() and (zt['sample_ids'] == test_ids).all(), f'{m} seed {s}: sample order differs'
            assert set(meta.loc[val_ids].split) == {'val'} and set(meta.loc[test_ids].split) == {'test'}
            for al in alphas: runs[(m, s, al)] = evaluate_run(zv['scores'], zt['scores'], ev, cps, al, val_y, a.calibrate_on)
            if 'final_probs' in zt: fin[(m, s)] = zt['final_probs'].argmax(1)
            lg = sd / f'{m}_seed{s}.log.json'
            if lg.exists(): ms[(m, s)] = json.load(open(lg)).get('test_ms_per_event_offline')
    y = ev['y']; rng = np.random.default_rng(cfg['seeds'][0]); rows, dist = aggregate(runs, y, a.models, alphas, seeds, a.boot, rng); ranks = rankings(rows, dist, a.models, alphas)
    nan = float('nan'); pc = []
    for m in a.models:
        if all((m, s) in fin for s in seeds):
            f1s = np.array([macro_f1_parts(y, fin[(m, s)])[2].mean() for s in seeds]); parts = np.mean([macro_f1_parts(y, fin[(m, s)]) for s in seeds], axis=0)
            bs = np.array([np.mean([macro_f1_parts(y[i], fin[(m, s)][i])[2].mean() for s in seeds]) for i in (rng.integers(0, len(y), len(y)) for _ in range(a.boot))])
            rows.append({'model': m, 'alpha': nan, 'subset': 'all', 'metric': 'macro_f1_full', 'mean': float(f1s.mean()), 'sd_seeds': float(f1s.std(ddof=1)) if len(f1s) > 1 else nan, 'ci_lo': float(np.percentile(bs, 2.5)), 'ci_hi': float(np.percentile(bs, 97.5)), 'n_seeds': len(seeds), 'n_ransomware': int((y == RANSOM).sum()), 'n_benign': int((y == 0).sum())})
            pc += [{'model': m, 'class': LABELS[k], 'precision': parts[0][k], 'recall': parts[1][k], 'f1': parts[2][k]} for k in range(4)]
        v = np.array([ms[(m, s)] for s in seeds if ms.get((m, s)) is not None])
        if len(v): rows.append({'model': m, 'alpha': nan, 'subset': 'all', 'metric': 'ms_per_event_offline', 'mean': float(v.mean()), 'sd_seeds': float(v.std(ddof=1)) if len(v) > 1 else nan, 'ci_lo': nan, 'ci_hi': nan, 'n_seeds': len(v), 'n_ransomware': nan, 'n_benign': nan})
    out = Path(a.out_dir); (out / 'tables').mkdir(parents=True, exist_ok=True); (out / 'figures').mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f'tables/main{sfx}.csv', index=False); pd.DataFrame(ranks).to_csv(out / f'tables/rankings{sfx}.csv', index=False); pd.DataFrame(pc).to_csv(out / f'tables/per_class{sfx}.csv', index=False)
    pd.DataFrame([{'model': m, 'seed': s, 'alpha': al, 'tau': r['tau'], 'calibration_set': 'benign' if not sfx else 'benign+rat+spyware', 'val_fpr_calibration_set': r['val_fpr']} for (m, s, al), r in runs.items()]).to_csv(out / f'tables/taus{sfx}.csv', index=False)
    pt = []
    for (m, s, al), r in runs.items():
        dm = {int(j): k for k, j in enumerate(r['r'])}
        for j, sid in enumerate(ev['ids']):
            k = dm.get(j); caught = bool(r['flag'][j])
            pt.append((m, s, al, sid, LABELS[y[j]], caught, int(cps[r['alert_idx'][j]]) if caught else -1, int(r['events_seen'][j]) if caught else -1, float(r['damage'][k]) if k is not None else nan, int(ev['total'][j]), int(ev['n'][j])))
    pd.DataFrame(pt, columns=['model', 'seed', 'alpha', 'sample_id', 'label', 'flagged', 'alert_checkpoint', 'events_seen', 'damage_before_alert', 'total_damage_full', 'n_events']).to_csv(out / f'tables/per_trace{sfx}.csv', index=False)
    bi = Path(data_dir) / 'build_info.json'
    json.dump({'run': time.strftime('%Y-%m-%d %H:%M:%S'), 'calibrate_on': a.calibrate_on, 'git_commit': git_commit(), 'config': cfg, 'models': a.models, 'alphas': alphas, 'seeds_used': seeds, 'bootstrap': {'draws': a.boot, 'rng_seed': cfg['seeds'][0]},
               'data_dir': str(data_dir), 'n_test': int(len(y)), 'n_test_ransomware': int((y == RANSOM).sum()), 'damage_cfg_md5': json.load(open(bi)).get('damage_cfg_md5') if bi.exists() else None,
               'score_files_md5': hashlib.md5(b''.join((sd / f'{m}_test_seed{s}.npz').read_bytes() for m in a.models for s in seeds)).hexdigest()}, open(out / f'tables/run_info{sfx}.json', 'w'), indent=1)
    if not a.no_plots:
        from damageaware.eval import plots
        for al in alphas: plots.damage_cdf(runs, a.models, seeds, al, out / f'figures/damage_cdf_alpha{al}{sfx}.png'); plots.summary(rows, a.models, al, out / f'figures/summary_alpha{al}{sfx}.png')
        plots.rank_comparison(rows, a.models, alphas, out / f'figures/rank_comparison{sfx}.png'); plots.fpr_check(rows, a.models, alphas, out / f'figures/fpr_check{sfx}.png', 'fpr_benign' if not sfx else 'fpr_nonransom')
    t = pd.DataFrame(rows); t = t[(t.subset == 'all') & t.metric.isin(['fpr_benign', 'recall', 'median_damage', 'p90_damage', 'never_caught', 'median_frac'])]
    print(t.pivot_table(index=['alpha', 'model'], columns='metric', values='mean').round(3).to_string()); print(pd.DataFrame(ranks).to_string(index=False))


if __name__ == '__main__':
    main()
