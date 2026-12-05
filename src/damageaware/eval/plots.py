import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#ff7f0e']


def damage_cdf(runs, models, seeds, alpha, path):
    allv = np.concatenate([runs[(m, s, alpha)]['damage'] for m in models for s in seeds]); grid = np.unique(np.concatenate([[0], allv]))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for c, m in zip(COLORS, models):
        y = np.mean([np.searchsorted(np.sort(runs[(m, s, alpha)]['damage']), grid, side='right') / len(runs[(m, s, alpha)]['damage']) for s in seeds], axis=0)
        ax.step(grid, y, where='post', color=c, label=m)
    ax.set_xscale('symlog', linthresh=1); ax.set_xlabel('files modified before the alert (never caught = full-trace damage)'); ax.set_ylabel('share of ransomware test traces')
    ax.set_title(f'Damage before alert, FPR budget {alpha:.0%} (mean over seeds)'); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def summary(rows, models, alpha, path):
    panels = [('median_damage', 'median files modified'), ('p90_damage', '90th percentile files modified'), ('recall', 'ransomware recall'), ('never_caught', 'never caught')]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (k, t) in zip(axs, panels):
        r = {x['model']: x for x in rows if x['alpha'] == alpha and x['subset'] == 'all' and x['metric'] == k}
        v = np.array([r[m]['mean'] for m in models]); lo = np.array([r[m]['ci_lo'] for m in models]); hi = np.array([r[m]['ci_hi'] for m in models])
        ax.bar(models, v, color=COLORS[:len(models)], yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], capsize=4); ax.set_title(t, fontsize=10); ax.grid(axis='y', alpha=.3)
    fig.suptitle(f'FPR budget {alpha:.0%}, 95% bootstrap intervals', fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def rank_comparison(rows, models, alphas, path, damage_metric='p90_damage'):
    from scipy.stats import rankdata
    fig, axs = plt.subplots(1, len(alphas), figsize=(4.4 * len(alphas), 3.8), squeeze=False)
    for ax, a in zip(axs[0], alphas):
        get = lambda k: np.array([next(r['mean'] for r in rows if r['model'] == m and r['alpha'] == a and r['subset'] == 'all' and r['metric'] == k) for m in models])
        rd, rf = rankdata(get(damage_metric), method='min'), rankdata(get('median_frac'), method='min')
        for c, m, x, y in zip(COLORS, models, rd, rf): ax.plot([0, 1], [x, y], 'o-', color=c, label=m)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f'by {damage_metric.replace("_", " ")}', 'by median trace fraction'], fontsize=8); ax.set_yticks(range(1, len(models) + 1)); ax.invert_yaxis(); ax.set_ylabel('rank (1 = best, ties share a rank)')
        ax.set_title(f'FPR budget {a:.0%}'); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fpr_check(rows, models, alphas, path, metric='fpr_benign'):
    fig, ax = plt.subplots(figsize=(5, 4)); w = 0.8 / len(models)
    for i, (c, m) in enumerate(zip(COLORS, models)):
        r = [next(x for x in rows if x['model'] == m and x['alpha'] == a and x['subset'] == 'all' and x['metric'] == metric) for a in alphas]
        v = np.array([x['mean'] for x in r]); xs = np.arange(len(alphas)) + i * w
        ax.bar(xs, v, w, color=c, label=m, yerr=[np.maximum(v - [x['ci_lo'] for x in r], 0), np.maximum([x['ci_hi'] for x in r] - v, 0)], capsize=3)
    for j, a in enumerate(alphas): ax.hlines(a, j - .1, j + .8, colors='k', linestyles='--', linewidth=1)
    ax.set_xticks(np.arange(len(alphas)) + w * (len(models) - 1) / 2); ax.set_xticklabels([f'{a:.0%}' for a in alphas]); ax.set_ylabel(f'realized test FPR ({metric[4:]} traces)'); ax.set_xlabel('target FPR (dashed)')
    ax.legend(); ax.grid(axis='y', alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
