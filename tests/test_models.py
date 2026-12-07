import sys
import numpy as np, pytest
sys.path.insert(0, 'scripts')
import make_stub_data as m
from damageaware.contracts import default_checkpoints, load_meta, load_trace
from damageaware.models.bag import Bag
from damageaware.models.cnn import CNN
from damageaware.models.gru import GRU
from damageaware.models.transformer import Net, Transformer


@pytest.fixture(scope='module')
def d(tmp_path_factory):
    p = tmp_path_factory.mktemp('stub'); m.make(p, n=120); return p


def split_ids(d, s, k): return load_meta(d)[lambda x: x.split == s].sample_id.tolist()[:k]


@pytest.mark.parametrize('det', [Bag(per_trace=4), GRU(epochs=1), CNN(epochs=1), Transformer(epochs=1)], ids=['bag', 'gru', 'cnn', 'transformer'])
def test_shapes_and_causality(d, det):
    det.fit(split_ids(d, 'train', 30), split_ids(d, 'val', 10), d, 0)
    cps = default_checkpoints(); tok = load_trace(d, split_ids(d, 'test', 1)[0])['tok']
    s = det.score_prefixes(tok, cps)
    assert s.shape == (len(cps),) and np.all((s >= 0) & (s <= 1))
    p = det.final_probs(tok); assert p.shape == (4,) and abs(p.sum() - 1) < 1e-4
    for c in (24, 200, 512):
        if c >= len(tok): continue
        t2 = tok.copy(); t2[c:] = (t2[c:] + 7) % 50 + 4
        s2 = det.score_prefixes(t2, cps)
        k = [i for i, x in enumerate(cps) if x <= c]
        assert np.allclose(s[k], s2[k], atol=1e-5), f'future tokens leaked into score at checkpoint <= {c}'


def test_cnn_fast_scoring_matches_naive(d):
    det = CNN(epochs=1).fit(split_ids(d, 'train', 30), split_ids(d, 'val', 10), d, 0); cps = default_checkpoints()
    for sid in split_ids(d, 'test', 6):
        tok = load_trace(d, sid)['tok']
        assert np.allclose(det.score_prefixes(tok, cps), det.score_prefixes_naive(tok, cps), atol=1e-5)
    short = load_trace(d, split_ids(d, 'test', 1)[0])['tok'][:11]
    assert np.allclose(det.score_prefixes(short, cps), det.score_prefixes_naive(short, cps), atol=1e-5)


def test_transformer_position_embedding_uses_configured_cap():
    assert Net(V=8, maxlen=4096).pos.num_embeddings == 4096


@pytest.mark.parametrize('det', [Bag(per_trace=4), GRU(epochs=1), CNN(epochs=1), Transformer(epochs=1)], ids=['bag', 'gru', 'cnn', 'transformer'])
def test_save_load_roundtrip_gives_identical_scores(d, det, tmp_path):
    det.fit(split_ids(d, 'train', 30), split_ids(d, 'val', 10), d, 0); cps = default_checkpoints(); tok = load_trace(d, split_ids(d, 'test', 1)[0])['tok']
    p = tmp_path / 'm.bin'; det.save(p); d2 = type(det).load(p)
    assert np.allclose(det.score_prefixes(tok, cps), d2.score_prefixes(tok, cps), atol=1e-6) and np.allclose(det.final_probs(tok), d2.final_probs(tok), atol=1e-6)
