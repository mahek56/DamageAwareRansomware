import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from damageaware.models.base import Detector
from damageaware.contracts import DEFAULT_N_CAP
from damageaware.models.common import RANSOM, BestKeeper, class_weights, data_n_cap, load_set, macro_f1, sample_cuts, seed_all, val_cuts, vocab_size


class Net(nn.Module):
    def __init__(self, V, d=128, layers=2, heads=4, drop=0.1, maxlen=DEFAULT_N_CAP):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d, padding_idx=0), nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=drop, activation='gelu', batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 4)

    def forward(self, x):
        T = x.shape[1]; h = self.emb(x) + self.pos(torch.arange(T))[None]
        h = self.enc(h, mask=torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1), is_causal=True)
        return self.head(self.norm(h))


def pad(toks):
    T = max(len(t) for t in toks); x = np.zeros((len(toks), T), np.int64)
    for i, t in enumerate(toks): x[i, :len(t)] = t
    return torch.from_numpy(x)


class Transformer(Detector):
    name = 'transformer'

    def __init__(self, epochs=20, patience=4, batch=32, lr=1e-3, cuts=6, warmup=100, **_): self.epochs, self.patience, self.batch, self.lr, self.k, self.warmup = epochs, patience, batch, lr, cuts, warmup

    def _val(self, toks, y, w):
        self.net.eval(); num = den = 0.0; preds, ys = [], []
        order = np.argsort([len(t) for t in toks])
        with torch.no_grad():
            for s in range(0, len(order), 32):
                idx = order[s:s + 32]; lg = self.net(pad([toks[i] for i in idx]))
                for b, i in enumerate(idx):
                    cs = val_cuts(len(toks[i]), self.n_cap); l = lg[b, [c - 1 for c in cs]]; yy = int(y[i])
                    num += w[yy].item() * F.cross_entropy(l, torch.full((len(cs),), yy), reduction='sum').item(); den += w[yy].item() * len(cs)
                    preds += l.argmax(1).tolist(); ys += [yy] * len(cs)
        return num / den, macro_f1(np.array(ys), np.array(preds))

    def fit(self, train_ids, val_ids, data_dir, seed):
        seed_all(seed); rng = np.random.default_rng(seed); self.n_cap = data_n_cap(data_dir)
        tr, ytr = load_set(data_dir, train_ids); va, yva = load_set(data_dir, val_ids)
        self.V = vocab_size(data_dir); self.net = Net(self.V, maxlen=self.n_cap); w = torch.tensor(class_weights(ytr), dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2); keep = BestKeeper(self.patience); self.history = []; step = 0
        for ep in range(self.epochs):
            self.net.train(); S = [(i, int(sample_cuts(len(t), 1, rng)[0])) for i, t in enumerate(tr)]; tot = 0.0
            S = [S[j] for j in np.argsort(np.array([L for _, L in S]) + rng.random(len(S)))]; starts = rng.permutation(range(0, len(S), self.batch))
            for s in starts:
                part = S[s:s + self.batch]; toks = [tr[i][:L] for i, L in part]
                pos = [np.unique(np.append(sample_cuts(L, self.k, rng), L)) - 1 for _, L in part]
                for g in opt.param_groups: g['lr'] = self.lr * min(1.0, (step + 1) / self.warmup)
                lg = self.net(pad(toks)); sel = torch.cat([lg[b, torch.from_numpy(p)] for b, p in enumerate(pos)])
                tgt = torch.from_numpy(np.concatenate([np.full(len(p), ytr[i]) for (i, _), p in zip(part, pos)])).long()
                loss = F.cross_entropy(sel, tgt, weight=w)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step(); tot += loss.item() * len(part); step += 1
            vl, vf = self._val(va, yva, w); self.history.append((ep, tot / len(tr), vl, vf))
            if keep.update(vl, self.net, ep): break
        self.net.load_state_dict(keep.state); self.net.eval(); self.best_epoch, self.val_loss = keep.epoch, keep.best; self.val_macro_f1 = self.history[keep.epoch][3]
        return self

    def save(self, path): torch.save({'V': self.V, 'n_cap': self.n_cap, 'state': self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        z = torch.load(path, weights_only=True); d = cls(); d.V = int(z['V']); d.n_cap = int(z.get('n_cap', DEFAULT_N_CAP)); d.net = Net(d.V, maxlen=d.n_cap); d.net.load_state_dict(z['state']); d.net.eval(); return d

    def _probs(self, tok):
        with torch.no_grad(): return F.softmax(self.net(torch.from_numpy(np.asarray(tok, np.int64))[None])[0], dim=-1).numpy()

    def score_prefixes(self, tok, checkpoints):
        return self._probs(tok)[[min(c, len(tok)) - 1 for c in checkpoints], RANSOM].astype(np.float32)

    def final_probs(self, tok): return self._probs(tok)[-1].astype(np.float32)
