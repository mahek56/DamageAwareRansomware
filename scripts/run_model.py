import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, yaml
from damageaware.contracts import default_checkpoints, load_meta, load_trace, save_scores
from damageaware.models.lenproc import load_feature_file
from damageaware.models.registry import MODELS, model_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=MODELS)
    ap.add_argument('--data-dir')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--features-file', default='data/processed_lenproc/lenproc_features.npz')
    ap.add_argument('--config', default='configs/default.yaml')
    ap.add_argument('--out', default='results/scores')
    ap.add_argument('--models-dir', default='results/models')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); data_dir = a.data_dir or cfg['data_dir']
    if a.seed not in cfg['seeds']: print(f'warning: seed {a.seed} not in config seeds {cfg["seeds"]}', file=sys.stderr)
    meta = load_meta(data_dir); ids = {s: meta[meta.split == s].sample_id.tolist() for s in ('train', 'val', 'test')}
    kw = {'epochs': a.epochs} if a.epochs else {}
    if a.model == 'lenproc':
        kw['features_file'] = a.features_file
    t0 = time.time(); det = MODELS[a.model](**kw).fit(ids['train'], ids['val'], data_dir, a.seed); fit_s = time.time() - t0
    Path(a.models_dir).mkdir(parents=True, exist_ok=True); det.save(model_path(a.models_dir, a.model, a.seed))
    cps = default_checkpoints(cfg['n_cap']); log = {'model': a.model, 'seed': a.seed, 'data_dir': data_dir, 'config': cfg, 'fit_seconds': round(fit_s, 1), 'platform': platform.platform(),
                                                    'val_loss': float(det.val_loss), 'val_macro_f1_prefix': float(det.val_macro_f1), 'best_epoch': getattr(det, 'best_epoch', None)}
    if a.model == 'lenproc':
        log['selected_C'] = float(det.C)
        sample_ids, feature_checkpoints, feature_rows, _ = load_feature_file(a.features_file)
        if not np.array_equal(feature_checkpoints, cps):
            sys.exit('lenproc feature checkpoints differ from the configured checkpoint schedule')
        feature_index = {sid: i for i, sid in enumerate(sample_ids)}
        missing = sorted(set(ids['val'] + ids['test']) - set(feature_index))
        if missing:
            sys.exit(f'lenproc feature file missing {len(missing)} validation/test IDs: {missing[:5]}')
        log['features_file'] = a.features_file
    for split in ('val', 'test'):
        S, P, n_ev = [], [], 0; t1 = time.time()
        for sid in ids[split]:
            if a.model == 'lenproc':
                features = feature_rows[feature_index[sid]]
                S.append(det.score_prefixes(features, cps)); P.append(det.final_probs(features)); n_ev += int(features[-1, 0])
            else:
                tok = load_trace(data_dir, sid)['tok']; S.append(det.score_prefixes(tok, cps)); P.append(det.final_probs(tok)); n_ev += len(tok)
        dt = time.time() - t1; save_scores(Path(a.out) / f'{a.model}_{split}_seed{a.seed}.npz', ids[split], cps, np.array(S), np.array(P))
        log[f'{split}_score_seconds'] = round(dt, 2); log[f'{split}_events'] = n_ev; log[f'{split}_ms_per_event_offline'] = round(1000 * dt / n_ev, 4)
    json.dump(log, open(Path(a.out) / f'{a.model}_seed{a.seed}.log.json', 'w'), indent=1)
    print(f"{a.model} seed {a.seed}: fit {fit_s:.0f}s, val loss {det.val_loss:.4f}, val macro-F1 (prefix cuts) {det.val_macro_f1:.3f}, best epoch {log['best_epoch']}")


if __name__ == '__main__':
    main()
