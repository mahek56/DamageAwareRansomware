import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, 'scripts')
import make_stub_data
from damageaware.contracts import N_CAP, default_checkpoints, load_meta, load_trace
from damageaware.models.lenproc import LenProc, load_feature_file
from damageaware.parse import build_lenproc_features


def test_lenproc_prefix_features_follow_merge_and_collapse():
    rec = {
        'procs': [
            {'process_id': 2, 'n': 3, 'ts': [1, 2, 3], 'api': [0, 0, 1], 'cat': [0] * 3, 'st': [-1] * 3, 'rep': [0] * 3},
            {'process_id': 1, 'n': 1, 'ts': [1], 'api': [0], 'cat': [0], 'st': [-1], 'rep': [0]},
        ],
    }
    features, prefix_n_procs = build_lenproc_features(rec, [1, 2, 4], n_cap=4)
    assert features.tolist() == [[1, 1], [2, 2], [3, 2]]
    assert prefix_n_procs.tolist() == [1, 2, 2, 0]


def test_lenproc_fit_scores_and_roundtrips(tmp_path):
    data_dir = tmp_path / 'processed'
    make_stub_data.make(data_dir, n=120)
    meta = load_meta(data_dir)
    sample_ids = np.asarray(meta.sample_id.astype(str).tolist(), dtype=str)
    checkpoints = default_checkpoints()
    features = np.zeros((len(meta), len(checkpoints), 2), dtype=np.int32)
    prefix_n_procs = np.zeros((len(meta), N_CAP), dtype=np.uint16)
    for i, sid in enumerate(sample_ids):
        n = len(load_trace(data_dir, sid)['tok'])
        prefix_n_procs[i, :n] = np.minimum(np.arange(1, n + 1), 5)
        for j, checkpoint in enumerate(checkpoints):
            seen = min(checkpoint, n)
            features[i, j] = (seen, prefix_n_procs[i, seen - 1])
    feature_file = tmp_path / 'lenproc_features.npz'
    np.savez_compressed(
        feature_file, sample_ids=sample_ids, checkpoints=checkpoints,
        features=features, prefix_n_procs=prefix_n_procs,
    )
    loaded_ids, loaded_checkpoints, _, _ = load_feature_file(feature_file)
    assert np.array_equal(loaded_ids, sample_ids)
    assert np.array_equal(loaded_checkpoints, checkpoints)

    train_ids = meta.loc[meta.split == 'train', 'sample_id'].tolist()
    val_ids = meta.loc[meta.split == 'val', 'sample_id'].tolist()
    detector = LenProc(per_trace=4, features_file=feature_file).fit(train_ids, val_ids, data_dir, 0)
    assert detector.C in (0.01, 0.1, 1.0) and np.isfinite(detector.val_loss)
    feature_index = {sid: i for i, sid in enumerate(sample_ids)}
    scored = features[feature_index[meta.loc[meta.split == 'test', 'sample_id'].iloc[0]]]
    scores = detector.score_prefixes(scored, checkpoints)
    probs = detector.final_probs(scored)
    assert scores.shape == (len(checkpoints),)
    assert np.all((scores >= 0) & (scores <= 1))
    assert probs.shape == (4,) and np.isclose(probs.sum(), 1)

    model_path = tmp_path / 'lenproc.npz'
    detector.save(model_path)
    loaded = LenProc.load(model_path)
    assert np.allclose(scores, loaded.score_prefixes(scored, checkpoints), atol=1e-6)
    assert np.allclose(probs, loaded.final_probs(scored), atol=1e-6)
