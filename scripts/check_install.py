import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['bag', 'gru', 'cnn', 'transformer']


def main():
    missing = [f'{m}_seed{s}' for m in MODELS for s in range(5) if not Path(f'{ROOT}/results/models/{m}_seed{s}.{"npz" if m == "bag" else "pt"}').exists()]
    if missing: sys.exit(f'Missing saved weights: {missing}')
    for p in ('data/processed/meta.csv', 'data/processed/vocab.json', 'results/tables/main.csv', 'configs/damaging_apis.yaml'):
        if not (ROOT / p).exists(): sys.exit(f'Missing file: {p}')
    from damageaware.api.app import analyze_bytes
    sample = ROOT / 'demo_reports' / 'ransomware_caught_early.json'
    r = analyze_bytes(sample.read_bytes(), sample.name, 'benign', 0.05)
    assert set(r['detectors']) == set(MODELS) and all(len(v) == 5 for v in r['detectors'].values()), 'detectors missing from the analysis'
    assert not r['missing_models'], r['missing_models']
    print(f"OK  {len(MODELS)} detectors x 5 seeds loaded. Sample '{sample.name}': {r['n_events']} events, {r['total_damage_full']} files modified in the full trace.")
    for m, bySeed in r['detectors'].items():
        d = bySeed['0']; print(f"    {m:12s} seed 0: " + (f"alerts at event {d['events_seen']}, {d['damage_before_alert']} files modified before the alert" if d['caught'] else 'never alerts'))


if __name__ == '__main__':
    main()
