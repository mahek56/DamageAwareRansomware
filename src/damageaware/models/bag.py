import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from damageaware.models.base import Detector
from damageaware.models.common import RANSOM, data_n_cap, load_set, macro_f1, sample_cuts, val_cuts, vocab_size


class Bag(Detector):
    name = 'bag'

    def __init__(self, per_trace=24, cs=(0.01, 0.1, 1.0), **_): self.per_trace, self.cs = per_trace, cs

    def _feats(self, tok, lens):
        F = np.stack([np.bincount(tok[:c], minlength=self.V) for c in lens])
        return np.log1p(F)

    def _rows(self, toks, y, cuts_fn):
        X, Y = [], []
        for t, yy in zip(toks, y):
            lens = cuts_fn(len(t)); X.append(self._feats(t, lens)); Y += [yy] * len(lens)
        return np.vstack(X), np.array(Y)

    def fit(self, train_ids, val_ids, data_dir, seed):
        rng = np.random.default_rng(seed); self.V = vocab_size(data_dir); self.n_cap = data_n_cap(data_dir)
        tr, ytr = load_set(data_dir, train_ids); va, yva = load_set(data_dir, val_ids)
        X, y = self._rows(tr, ytr, lambda n: sample_cuts(n, self.per_trace, rng))
        Xv, yv = self._rows(va, yva, lambda n: val_cuts(n, self.n_cap))
        self.scaler = StandardScaler().fit(X); Xs, Xvs = self.scaler.transform(X), self.scaler.transform(Xv)
        best = None
        for C in self.cs:
            clf = LogisticRegression(C=C, max_iter=400, class_weight='balanced', random_state=seed).fit(Xs, y)
            loss = log_loss(yv, clf.predict_proba(Xvs), labels=list(range(4)))
            if best is None or loss < best[0]: best = (loss, C, clf)
        self.val_loss, self.C, self.clf = best
        self.val_macro_f1 = macro_f1(yv, self.clf.predict(Xvs))
        assert list(self.clf.classes_) == [0, 1, 2, 3]
        self.mean, self.scale, self.coef, self.bias = self.scaler.mean_, self.scaler.scale_, self.clf.coef_, self.clf.intercept_
        return self

    def _proba(self, tok, lens):
        z = ((self._feats(tok, lens) - self.mean) / self.scale) @ self.coef.T + self.bias
        e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

    def save(self, path):
        with open(path, 'wb') as f: np.savez(f, mean=self.mean, scale=self.scale, coef=self.coef, bias=self.bias, V=self.V)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False); d = cls(); d.mean, d.scale, d.coef, d.bias, d.V = z['mean'], z['scale'], z['coef'], z['bias'], int(z['V']); return d

    def score_prefixes(self, tok, checkpoints):
        return self._proba(tok, [min(c, len(tok)) for c in checkpoints])[:, RANSOM].astype(np.float32)

    def final_probs(self, tok): return self._proba(tok, [len(tok)])[0].astype(np.float32)
