import numpy as np, pytest
from damageaware.contracts import default_checkpoints, load_meta, load_trace, N_CAP
from damageaware.models.common import val_cuts
import sys; sys.path.insert(0, 'scripts')
import make_stub_data as m
@pytest.fixture(scope='module')
def d(tmp_path_factory):
    p = tmp_path_factory.mktemp('stub'); m.make(p, n=120); return p
def test_meta_columns(d):
    meta = load_meta(d)
    for c in ['sample_id', 'label', 'split', 'split_random', 'cluster_id', 'n_events', 'total_damage_full']: assert c in meta.columns
def test_trace_shapes(d):
    meta = load_meta(d)
    for sid in meta.sample_id[:10]:
        t = load_trace(d, sid); assert t['tok'].shape == t['dmg'].shape and len(t['tok']) <= N_CAP
def test_no_cluster_crosses_splits(d):
    meta = load_meta(d); assert (meta.groupby('cluster_id').split.nunique() == 1).all()
def test_checkpoints():
    c = default_checkpoints(); assert c == sorted(c) and c[0] == 8 and c[-1] == N_CAP
def test_checkpoints_and_validation_cuts_scale_with_cap():
    c = default_checkpoints(4096)
    assert len(c) == 140 and c[-1] == 4096
    assert c == list(range(8, 129, 8)) + list(range(160, 4097, 32))
    assert val_cuts(1024) == [16, 64, 256, 1024]
    assert val_cuts(4096, 4096) == [16, 64, 256, 4096]
def test_total_damage_matches_trace(d):
    meta = load_meta(d)
    for _, r in meta.head(10).iterrows(): assert load_trace(d, r.sample_id)['dmg'].sum() == r.total_damage_full
