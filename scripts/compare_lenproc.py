import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODELS = ('lenproc', 'bag', 'gru', 'cnn', 'transformer')
METRICS = (
    'recall', 'never_caught', 'caught_zero_damage', 'p90_damage',
    'mean_damage', 'fpr_benign', 'fpr_nonransom',
)


def metric_value(frame, model, alpha, subset, metric):
    rows = frame[
        (frame.model == model) & (frame.alpha == alpha)
        & (frame.subset == subset) & (frame.metric == metric)
    ]
    if len(rows) != 1:
        raise ValueError(f'expected one row for {(model, alpha, subset, metric)}, found {len(rows)}')
    return float(rows.iloc[0]['mean'])


def read_table(path):
    frame = pd.read_csv(path)
    required = {'model', 'alpha', 'subset', 'metric', 'mean'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'{path} is missing columns: {sorted(missing)}')
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-dir', default='results')
    ap.add_argument('--lenproc-dir', default='results_lenproc')
    ap.add_argument('--data-dir', default='data/processed')
    ap.add_argument('--features-file', default='data/processed_lenproc/lenproc_features.npz')
    a = ap.parse_args()
    baseline, output = Path(a.baseline_dir) / 'tables', Path(a.lenproc_dir) / 'tables'

    table_specs = (
        ('benign', baseline / 'main.csv', output / 'main.csv'),
        ('benign+rat+spyware', baseline / 'main_nonransom.csv', output / 'main_nonransom.csv'),
    )
    tables = {}
    for calibration, baseline_path, lenproc_path in table_specs:
        old, new = read_table(baseline_path), read_table(lenproc_path)
        missing_baseline = set(MODELS) - {'lenproc'} - set(old.model.dropna())
        if missing_baseline:
            raise ValueError(f'baseline table {baseline_path} missing models: {sorted(missing_baseline)}')
        if 'lenproc' not in set(new.model.dropna()):
            raise ValueError(f'LenProc table {lenproc_path} has no lenproc results')
        tables[calibration] = (old, new)

    alphas = sorted(tables['benign'][1].alpha.dropna().unique().tolist())
    if not np.allclose(alphas, [0.05, 0.10]):
        raise ValueError(f'LenProc comparison requires both configured alphas, found {alphas}')
    if not np.array_equal(
        alphas,
        sorted(tables['benign+rat+spyware'][1].alpha.dropna().unique().tolist()),
    ):
        raise ValueError('LenProc benign and non-ransomware tables use different alphas')
    rows = []
    for calibration, (baseline_frame, lenproc_frame) in tables.items():
        for alpha in alphas:
            for subset in ('all', 'damaging'):
                for model in MODELS:
                    frame = lenproc_frame if model == 'lenproc' else baseline_frame
                    row = {'model': model, 'alpha': alpha, 'calibration': calibration, 'subset': subset}
                    for metric in METRICS:
                        source_subset = 'all' if metric.startswith('fpr_') else subset
                        row[metric] = metric_value(frame, model, alpha, source_subset, metric)
                    rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(Path(a.lenproc_dir) / 'lenproc_vs_detectors.csv', index=False)
    tau_paths = (output / 'taus.csv', output / 'taus_nonransom.csv')
    thresholds = []
    for path in tau_paths:
        frame = pd.read_csv(path)
        if not {'model', 'seed', 'alpha', 'tau', 'calibration_set'} <= set(frame.columns):
            raise ValueError(f'{path} does not contain the expected threshold columns')
        thresholds.append(frame[frame.model == 'lenproc'])
    pd.concat(thresholds, ignore_index=True).to_csv(output / 'thresholds_per_seed.csv', index=False)

    with np.load(a.features_file, allow_pickle=False) as z:
        ids, features, checkpoints = z['sample_ids'], z['features'], z['checkpoints']
    capped = int(np.count_nonzero(features[:, -1, 0] == checkpoints[-1]))
    print(f'comparison rows: {len(rows)}; feature traces: {len(ids)}; traces saturated at N_CAP: {capped}')
    labels = pd.read_csv(Path(a.data_dir) / 'meta.csv').set_index('sample_id').label
    for path in sorted((Path(a.lenproc_dir) / 'scores').glob('lenproc_val_seed*.npz')):
        with np.load(path, allow_pickle=False) as z:
            val_ids, scores = z['sample_ids'].astype(str), z['scores']
        val_labels = labels.loc[val_ids].to_numpy()
        maxima = scores.max(axis=1)
        benign_ties = len(maxima[val_labels == 'benign']) - len(np.unique(maxima[val_labels == 'benign']))
        other_ties = len(maxima[val_labels != 'ransomware']) - len(np.unique(maxima[val_labels != 'ransomware']))
        print(f'{path.name}: repeated validation max-score entries, benign={benign_ties}, non-ransomware={other_ties}')
    for path in (output / 'taus.csv', output / 'taus_nonransom.csv'):
        taus = pd.read_csv(path)
        print(f'{path}: {len(taus[taus.model == "lenproc"])} lenproc thresholds')


if __name__ == '__main__':
    main()
