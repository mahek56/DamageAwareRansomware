"""Experiments 1, 2 and Task 3 part A. Read-only on saved scores; no model is retrained, no number is edited by hand.
Run:  PYTHONPATH=src python scripts/experiments_1_2_3.py
Writes to results/experiments/: thresholds_per_seed.csv, replay_checks.csv, seed_mean_metrics.csv,
paired_bootstrap_differences.csv, cost_split.csv, experiments_1_2_3_summary.json"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml
from damageaware.contracts import LABELS, default_checkpoints, load_meta, load_scores
from damageaware.eval.core import RANSOM, choose_tau, first_alert, evaluate_run, load_eval_set

MODELS = ['bag', 'gru', 'cnn', 'transformer']   # Bag first on purpose (Task 1)
F32 = np.float32

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', default='configs/default.yaml'); ap.add_argument('--scores-dir', default='results/scores')
    ap.add_argument('--out-dir', default='results/experiments'); ap.add_argument('--boot', type=int, default=1000); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); data_dir = cfg['data_dir']; alphas = cfg['alphas']; seeds = cfg['seeds']; cps = default_checkpoints(cfg['n_cap'])
    sd = Path(a.scores_dir); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True); meta = load_meta(data_dir).set_index('sample_id')
    ev = val_y = None; thr, rc, met, cost = [], [], [], []; per = {}   # per[(calib,alpha,model)] -> list over seeds of dict arrays
    for m in MODELS:
        for s in seeds:
            zv, zt = load_scores(sd / f'{m}_val_seed{s}.npz'), load_scores(sd / f'{m}_test_seed{s}.npz'); assert list(zt['checkpoints']) == cps
            if ev is None:
                ev = load_eval_set(data_dir, zt['sample_ids']); val_y = np.array([LABELS.index(meta.label[i]) for i in zv['sample_ids']]); y = ev['y']
            V, T = zv['scores'], zt['scores']
            for calib in ('benign', 'nonransom'):
                cal = (val_y == 0) if calib == 'benign' else (val_y != RANSOM); mx = V[cal].max(1); n = len(mx)
                for al in alphas:
                    k = int(np.floor(al * n)); srt = np.sort(mx)[::-1]; mk = srt[k]; tau = choose_tau(V[cal], al); t32 = F32(tau)
                    ge_tau, gt_tau, gt_mk, ge_mk = int((mx >= t32).sum()), int((mx > t32).sum()), int((mx > mk).sum()), int((mx >= mk).sum())
                    thr.append(dict(model=m, seed=s, alpha=al, calibration_set='benign' if calib == 'benign' else 'benign+rat+spyware', n_calibration_traces=n, budget_k=k,
                                    m_k_kth_plus1_largest_val_max=float(mk), tau_recorded=tau, val_alarms_at_tau=ge_tau, val_traces_tied_at_m_k=int((mx == mk).sum()),
                                    val_traces_max_score_eq_1=int((mx == 1.0).sum()), tau_above_1_no_alert_possible=bool(tau > 1.0)))
                    r = evaluate_run(V, T, ev, cps, al, val_y, calib); a_ge = first_alert(T, tau); a_gt = np.where((T > t32).any(1), (T > t32).argmax(1), -1); a_mk = np.where((T >= mk).any(1), (T >= mk).argmax(1), -1)
                    rm = ev['y'][:, None] == RANSOM
                    rc.append(dict(model=m, seed=s, alpha=al, calibration_set=thr[-1]['calibration_set'], rule_in_code='score >= tau, tau = nextafter(m_k, +inf)',
                                   val_alarms_ge_tau=ge_tau, val_alarms_gt_tau=gt_tau, val_alarms_gt_m_k=gt_mk, equivalent_to_strict_gt_on_m_k=bool(ge_tau == gt_mk), budget_k=k, within_budget=bool(ge_tau <= k),
                                   val_alarms_if_naive_ge_m_k=ge_mk, test_traces_alert_changed_ge_tau_vs_gt_tau=int((a_ge != a_gt).sum()), test_traces_alert_changed_ge_tau_vs_naive_ge_m_k=int((a_ge != a_mk).sum()),
                                   test_score_cells_eq_1=int((T == 1.0).sum()), ransomware_test_traces_with_a_score_eq_1=int(((T == 1.0).any(1) & (y == RANSOM)).sum()),
                                   benign_test_traces_with_a_score_eq_1=int(((T == 1.0).any(1) & (y == 0)).sum()), val_traces_max_score_eq_1=int((mx == 1.0).sum()), tau_above_1_no_alert_possible=bool(tau > 1.0)))
                    rr = r['r']; flag = r['flag']; fr = flag[rr]; dm = r['damage']; pos = r['pos']
                    cum_in = np.array([ev['cum'][ev['ids'][j]][-1] for j in rr], float); tot = ev['total'][rr].astype(float)
                    per.setdefault((calib, al, m), []).append(dict(frac=r['frac'], frac_full=r['frac_full'], dmg=dm, pos=pos))
                    for sub, mask in (('all', np.ones(len(rr), bool)), ('damaging', pos)):
                        met.append(dict(model=m, seed=s, alpha=al, calibration=calib, subset=sub, n_ransomware=int(mask.sum()), recall=float(fr[mask].mean()), never_caught=float(1 - fr[mask].mean()),
                                        caught_zero_damage=float(((dm == 0) & fr)[mask].mean()), mean_trace_fraction=float(r['frac'][mask].mean()), mean_trace_fraction_full=float(r['frac_full'][mask].mean()),
                                        mean_files_modified=float(dm[mask].mean()), tau=tau, fpr_benign=float(flag[y == 0].mean()), fpr_nonransom=float(flag[y != RANSOM].mean())))
                    d_det, d_mis = dm[fr].sum(), dm[~fr].sum(); w_mis = cum_in[~fr].sum()
                    cost.append(dict(model=m, seed=s, alpha=al, calibration=calib, n_ransomware=len(rr), n_detected=int(fr.sum()), n_missed=int((~fr).sum()),
                                     cost_detected=float(d_det), cost_missed_full_trace=float(d_mis), cost_total=float(d_det + d_mis), share_missed=float(d_mis / (d_det + d_mis)) if d_det + d_mis else np.nan,
                                     cost_missed_in_window_only=float(w_mis), cost_total_window_only=float(d_det + w_mis), share_missed_window_only=float(w_mis / (d_det + w_mis)) if d_det + w_mis else np.nan,
                                     missed_traces_with_damage_only_outside_window=int(((~fr) & (tot > 0) & (cum_in == 0)).sum()), mean_files_all=float(dm.mean()), mean_files_window_only=float(((np.where(fr, dm, cum_in))).mean())))
    pd.DataFrame(thr).to_csv(out / 'thresholds_per_seed.csv', index=False); pd.DataFrame(rc).to_csv(out / 'replay_checks.csv', index=False)
    M = pd.DataFrame(met); num = [c for c in M.columns if c not in ('model', 'seed', 'alpha', 'calibration', 'subset')]; g = M.groupby(['model', 'alpha', 'calibration', 'subset'])
    mean = g[num].mean().reset_index().assign(seed='mean'); sdv = g[num].std(ddof=1).reset_index().assign(seed='sd'); pd.concat([M.assign(seed=M.seed.astype(str)), mean, sdv]).to_csv(out / 'seed_mean_metrics.csv', index=False)
    pd.DataFrame(cost).groupby(['model', 'alpha', 'calibration']).mean(numeric_only=True).drop(columns='seed').reset_index().to_csv(out / 'cost_split.csv', index=False)
    rng = np.random.default_rng(cfg['seeds'][0]); rows = []
    for calib, al in itertools.product(('benign', 'nonransom'), alphas):
        pos = per[(calib, al, MODELS[0])][0]['pos']; n = len(pos)
        for sub, mask in (('all', np.ones(n, bool)), ('damaging', pos)):
            idx_all = np.flatnonzero(mask); B = rng.integers(0, len(idx_all), (a.boot, len(idx_all))); draws = idx_all[B]   # same traces for every detector
            mv = {}
            for m in MODELS:
                for key, nm in (('frac', 'mean_trace_fraction'), ('frac_full', 'mean_trace_fraction_full'), ('dmg', 'mean_files_modified')):
                    v = np.mean([p[key] for p in per[(calib, al, m)]], axis=0); mv[(m, nm)] = (v[idx_all].mean(), v[draws].mean(1))
            for (ma, mb) in itertools.combinations(MODELS, 2):
                for nm in ('mean_trace_fraction', 'mean_trace_fraction_full', 'mean_files_modified'):
                    pa, ba = mv[(ma, nm)]; pb, bb = mv[(mb, nm)]; d = ba - bb
                    rows.append(dict(calibration=calib, alpha=al, subset=sub, metric=nm, detector_a=ma, detector_b=mb, mean_a=pa, mean_b=pb, diff_a_minus_b=pa - pb, ci95_lo=np.percentile(d, 2.5), ci95_hi=np.percentile(d, 97.5),
                                     interval_excludes_zero=bool(np.percentile(d, 2.5) > 0 or np.percentile(d, 97.5) < 0), share_draws_a_lower=float((d < 0).mean()), n_traces=len(idx_all), n_boot=a.boot))
                df = mv[(ma, 'mean_trace_fraction')][1] - mv[(mb, 'mean_trace_fraction')][1]; dd = mv[(ma, 'mean_files_modified')][1] - mv[(mb, 'mean_files_modified')][1]
                p0 = np.sign(mv[(ma, 'mean_trace_fraction')][0] - mv[(mb, 'mean_trace_fraction')][0]) != np.sign(mv[(ma, 'mean_files_modified')][0] - mv[(mb, 'mean_files_modified')][0])
                rows.append(dict(calibration=calib, alpha=al, subset=sub, metric='sign_disagreement_fraction_vs_damage', detector_a=ma, detector_b=mb, mean_a=np.nan, mean_b=np.nan, diff_a_minus_b=float(p0),
                                 ci95_lo=np.nan, ci95_hi=np.nan, interval_excludes_zero=np.nan, share_draws_a_lower=float((np.sign(df) != np.sign(dd)).mean()), n_traces=len(idx_all), n_boot=a.boot))
    pd.DataFrame(rows).to_csv(out / 'paired_bootstrap_differences.csv', index=False)
    R = pd.DataFrame(rc); T = pd.DataFrame(thr)
    summ = dict(runs=len(R), all_within_budget=bool(R.within_budget.all()), all_equivalent_to_strict_gt_on_m_k=bool(R.equivalent_to_strict_gt_on_m_k.all()), runs_with_tau_above_1=int(R.tau_above_1_no_alert_possible.sum()),
                max_test_alert_changes_ge_vs_gt_tau=int(R.test_traces_alert_changed_ge_tau_vs_gt_tau.max()), runs_where_naive_ge_mk_differs=int((R.test_traces_alert_changed_ge_tau_vs_naive_ge_m_k > 0).sum()),
                runs_where_naive_ge_mk_exceeds_budget=int((R.val_alarms_if_naive_ge_m_k > R.budget_k).sum()), runs_with_val_ties_at_m_k=int((T.val_traces_tied_at_m_k > 1).sum()), runs_with_any_val_max_eq_1=int((T.val_traces_max_score_eq_1 > 0).sum()))
    json.dump(summ, open(out / 'experiments_1_2_3_summary.json', 'w'), indent=1); print(json.dumps(summ, indent=1))

if __name__ == '__main__': main()
