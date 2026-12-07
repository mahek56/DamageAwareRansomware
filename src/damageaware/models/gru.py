import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from damageaware.models.base import Detector
from damageaware.models.common import RANSOM, BestKeeper, class_weights, data_n_cap, load_set, macro_f1, sample_cuts, seed_all, val_cuts, vocab_size


class Net(nn.Module):
    def __init__(self, V, emb=64, hid=128, drop=0.2):
        super().__init__()
        self.emb, self.gru = nn.Embedding(V, emb, padding_idx=0), nn.GRU(emb, hid, batch_first=True)
        self.drop, self.head = nn.Dropout(drop), nn.Linear(hid, 4)

    def forward(self, x):
        o, _ = self.gru(self.emb(x))
        return self.head(self.drop(o))


def pad(toks):
    T = max(len(t) for t in toks); x = np.zeros((len(toks), T), np.int64)
    for i, t in enumerate(toks): x[i, :len(t)] = t
    return torch.from_numpy(x)


class GRU(Detector):
    name = 'gru'

    def __init__(self, epochs=20, patience=4, batch=32, lr=2e-3, cuts=8, **_): self.epochs, self.patience, self.batch, self.lr, self.k = epochs, patience, batch, lr, cuts

    def _val(self, toks, y, w):
        self.net.eval(); num = den = 0.0; preds, ys = [], []
        order = np.argsort([len(t) for t in toks])
        with torch.no_grad():
            for s in range(0, len(order), 64):
                idx = order[s:s + 64]; lg = self.net(pad([toks[i] for i in idx]))
                for b, i in enumerate(idx):
                    cs = val_cuts(len(toks[i]), self.n_cap); l = lg[b, [c - 1 for c in cs]]; yy = int(y[i])
                    num += w[yy].item() * F.cross_entropy(l, torch.full((len(cs),), yy), reduction='sum').item(); den += w[yy].item() * len(cs)
                    preds += l.argmax(1).tolist(); ys += [yy] * len(cs)
        return num / den, macro_f1(np.array(ys), np.array(preds))

    def fit(self, train_ids, val_ids, data_dir, seed):
        seed_all(seed); rng = np.random.default_rng(seed); self.n_cap = data_n_cap(data_dir)
        tr, ytr = load_set(data_dir, train_ids); va, yva = load_set(data_dir, val_ids)
        self.V = vocab_size(data_dir); self.net = Net(self.V); w = torch.tensor(class_weights(ytr), dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4); keep = BestKeeper(self.patience); self.history = []
        for ep in range(self.epochs):
            self.net.train(); perm = rng.permutation(len(tr)); tot = 0.0
            for s in range(0, len(perm), self.batch):
                idx = perm[s:s + self.batch]; toks = [tr[i] for i in idx]
                pos = [sample_cuts(len(t), self.k, rng) - 1 for t in toks]
                lg = self.net(pad(toks)); sel = torch.stack([lg[b, torch.from_numpy(p)] for b, p in enumerate(pos)])
                tgt = torch.from_numpy(np.repeat(ytr[idx], self.k)).long()
                loss = F.cross_entropy(sel.reshape(-1, 4), tgt, weight=w)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step(); tot += loss.item() * len(idx)
            vl, vf = self._val(va, yva, w); self.history.append((ep, tot / len(tr), vl, vf))
            if keep.update(vl, self.net, ep): break
        self.net.load_state_dict(keep.state); self.net.eval(); self.best_epoch, self.val_loss = keep.epoch, keep.best; self.val_macro_f1 = self.history[keep.epoch][3]
        return self

    def save(self, path): torch.save({'V': self.V, 'state': self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        z = torch.load(path, weights_only=True); d = cls(); d.V = int(z['V']); d.net = Net(d.V); d.net.load_state_dict(z['state']); d.net.eval(); return d

    def _probs(self, tok):
        with torch.no_grad(): return F.softmax(self.net(torch.from_numpy(np.asarray(tok, np.int64))[None])[0], dim=-1).numpy()

    def score_prefixes(self, tok, checkpoints):
        return self._probs(tok)[[min(c, len(tok)) - 1 for c in checkpoints], RANSOM].astype(np.float32)

    def final_probs(self, tok): return self._probs(tok)[-1].astype(np.float32)
