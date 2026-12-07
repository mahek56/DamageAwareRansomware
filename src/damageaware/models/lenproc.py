import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from damageaware.models.base import Detector
from damageaware.models.common import RANSOM, data_n_cap, load_set, macro_f1, sample_cuts, val_cuts


def load_feature_file(path):
    with np.load(path, allow_pickle=False) as z:
        sample_ids = z['sample_ids'].astype(str)
        checkpoints = z['checkpoints'].astype(np.int32)
        features = z['features'].astype(np.int32)
        prefix_n_procs = z['prefix_n_procs'].astype(np.uint16)
    if sample_ids.ndim != 1 or len(np.unique(sample_ids)) != len(sample_ids):
        raise ValueError('lenproc feature file must have unique one-dimensional sample_ids')
    if features.shape != (len(sample_ids), len(checkpoints), 2):
        raise ValueError('lenproc features must have shape (traces, checkpoints, 2)')
    if prefix_n_procs.ndim != 2 or prefix_n_procs.shape[0] != len(sample_ids):
        raise ValueError('prefix_n_procs must have shape (traces, n_cap)')
    if len(checkpoints) == 0 or prefix_n_procs.shape[1] == 0:
        raise ValueError('lenproc feature file has no checkpoints or prefix counts')
    return sample_ids, checkpoints, features, prefix_n_procs


class LenProc(Detector):
    name = 'lenproc'

    def __init__(self, per_trace=24, cs=(0.01, 0.1, 1.0), features_file=None, **_):
        self.per_trace, self.cs, self.features_file = per_trace, cs, features_file

    @staticmethod
    def _rows(ids, y, index, features, prefix_n_procs, cuts_fn):
        X, Y = [], []
        for sid, label in zip(ids, y):
            i = index[sid]
            n = int(features[i, -1, 0])
            if n < 1:
                raise ValueError(f'cannot train on an empty trace: {sid}')
            cuts = np.asarray(cuts_fn(n), dtype=np.int32)
            cuts = np.minimum(cuts, n)
            X.append(np.column_stack((cuts, prefix_n_procs[i, cuts - 1])).astype(np.float64))
            Y.extend([label] * len(cuts))
        return np.vstack(X), np.asarray(Y)

    def fit(self, train_ids, val_ids, data_dir, seed):
        if self.features_file is None:
            raise ValueError('features_file is required for LenProc.fit')
        sample_ids, self.checkpoints, features, prefix_n_procs = load_feature_file(self.features_file)
        self.n_cap = data_n_cap(data_dir)
        if int(self.checkpoints[-1]) != self.n_cap:
            raise ValueError(f'LenProc feature cap {int(self.checkpoints[-1])} differs from data cap {self.n_cap}')
        index = {sid: i for i, sid in enumerate(sample_ids)}
        missing = sorted((set(train_ids) | set(val_ids)) - set(index))
        if missing:
            raise ValueError(f'lenproc features missing {len(missing)} train/validation IDs: {missing[:5]}')
        _, ytr = load_set(data_dir, train_ids)
        _, yv = load_set(data_dir, val_ids)
        rng = np.random.default_rng(seed)
        X, y = self._rows(
            train_ids, ytr, index, features, prefix_n_procs,
            lambda n: sample_cuts(n, self.per_trace, rng),
        )
        Xv, yv = self._rows(
            val_ids, yv, index, features, prefix_n_procs,
            lambda n: val_cuts(n, self.n_cap),
        )
        self.scaler = StandardScaler().fit(np.log1p(X))
        Xs, Xvs = self.scaler.transform(np.log1p(X)), self.scaler.transform(np.log1p(Xv))
        best = None
        for C in self.cs:
            clf = LogisticRegression(C=C, max_iter=400, class_weight='balanced', random_state=seed).fit(Xs, y)
            loss = log_loss(yv, clf.predict_proba(Xvs), labels=list(range(4)))
            if best is None or loss < best[0]:
                best = (loss, C, clf)
        self.val_loss, self.C, self.clf = best
        self.val_macro_f1 = macro_f1(yv, self.clf.predict(Xvs))
        if list(self.clf.classes_) != [0, 1, 2, 3]:
            raise ValueError(f'LenProc expected all four classes, got {list(self.clf.classes_)}')
        self.mean, self.scale = self.scaler.mean_, self.scaler.scale_
        self.coef, self.bias = self.clf.coef_, self.clf.intercept_
        return self

    def _proba(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError('LenProc expects an array with shape (prefixes, 2)')
        z = ((np.log1p(x) - self.mean) / self.scale) @ self.coef.T + self.bias
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def score_prefixes(self, features, checkpoints):
        checkpoints = np.asarray(checkpoints, dtype=np.int32)
        if not np.array_equal(checkpoints, self.checkpoints):
            raise ValueError('LenProc feature rows must match the fitted checkpoint schedule')
        if np.asarray(features).shape != (len(checkpoints), 2):
            raise ValueError('LenProc scoring expects one (n_prefixes, 2) feature matrix')
        return self._proba(features)[:, RANSOM].astype(np.float32)

    def final_probs(self, features):
        x = np.asarray(features)
        if x.ndim != 2 or x.shape[1] != 2 or len(x) == 0:
            raise ValueError('LenProc final_probs expects a non-empty (n_prefixes, 2) feature matrix')
        return self._proba(x[-1:])[0].astype(np.float32)

    def save(self, path):
        with open(path, 'wb') as f:
            np.savez(
                f, mean=self.mean, scale=self.scale, coef=self.coef, bias=self.bias,
                checkpoints=self.checkpoints,
            )

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        det = cls()
        det.mean, det.scale, det.coef, det.bias = z['mean'], z['scale'], z['coef'], z['bias']
        det.checkpoints = z['checkpoints'].astype(np.int32)
        return det
