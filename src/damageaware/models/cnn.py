import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from damageaware.models.base import Detector
from damageaware.models.common import RANSOM, BestKeeper, class_weights, data_n_cap, load_set, macro_f1, sample_cuts, seed_all, val_cuts, vocab_size


class Net(nn.Module):
    def __init__(self, V, emb=64, ch=128, k=5, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, emb, padding_idx=0)
        self.c1, self.c2 = nn.Conv1d(emb, ch, k, padding=k // 2), nn.Conv1d(ch, ch, k, padding=k // 2)
        self.drop, self.head = nn.Dropout(drop), nn.Linear(ch, 4)

    def forward(self, x, lens):
        mask = (torch.arange(x.shape[1])[None] < lens[:, None])[:, None, :]
        h = F.relu(self.c1(self.emb(x).transpose(1, 2))) * mask
        h = F.relu(self.c2(h)).masked_fill(~mask, -1e9).max(dim=2).values
        return self.head(self.drop(h))


def batch_prefix(toks, lens):
    T = int(max(lens)); x = np.zeros((len(toks), T), np.int64)
    for i, (t, c) in enumerate(zip(toks, lens)): x[i, :c] = t[:c]
    return torch.from_numpy(x), torch.tensor(lens, dtype=torch.long)


class CNN(Detector):
    name = 'cnn'

    def __init__(self, epochs=20, patience=4, batch=64, lr=2e-3, cuts=4, **_): self.epochs, self.patience, self.batch, self.lr, self.k = epochs, patience, batch, lr, cuts

    def _val(self, toks, y, w):
        self.net.eval(); S = sorted(((i, c) for i, t in enumerate(toks) for c in val_cuts(len(t), self.n_cap)), key=lambda ic: ic[1]); num = den = 0.0; preds, ys = [], []
        with torch.no_grad():
            for s in range(0, len(S), 128):
                part = S[s:s + 128]; x, ln = batch_prefix([toks[i] for i, _ in part], [c for _, c in part]); lg = self.net(x, ln)
                yy = torch.tensor([int(y[i]) for i, _ in part]); num += (w[yy] * F.cross_entropy(lg, yy, reduction='none')).sum().item(); den += w[yy].sum().item()
                preds += lg.argmax(1).tolist(); ys += yy.tolist()
        return num / den, macro_f1(np.array(ys), np.array(preds))

    def fit(self, train_ids, val_ids, data_dir, seed):
        seed_all(seed); rng = np.random.default_rng(seed); self.n_cap = data_n_cap(data_dir)
        tr, ytr = load_set(data_dir, train_ids); va, yva = load_set(data_dir, val_ids)
        self.V = vocab_size(data_dir); self.net = Net(self.V); w = torch.tensor(class_weights(ytr), dtype=torch.float32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4); keep = BestKeeper(self.patience); self.history = []
        for ep in range(self.epochs):
            self.net.train(); S = [(i, int(c)) for i, t in enumerate(tr) for c in sample_cuts(len(t), self.k, rng)]; tot = 0.0
            S = [S[j] for j in np.argsort(np.array([c for _, c in S]) + rng.random(len(S)))]; starts = rng.permutation(range(0, len(S), self.batch))
            for s in starts:
                part = S[s:s + self.batch]; x, ln = batch_prefix([tr[i] for i, _ in part], [c for _, c in part])
                loss = F.cross_entropy(self.net(x, ln), torch.tensor([int(ytr[i]) for i, _ in part]), weight=w)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 1.0); opt.step(); tot += loss.item() * len(part)
            vl, vf = self._val(va, yva, w); self.history.append((ep, tot / len(S), vl, vf))
            if keep.update(vl, self.net, ep): break
        self.net.load_state_dict(keep.state); self.net.eval(); self.best_epoch, self.val_loss = keep.epoch, keep.best; self.val_macro_f1 = self.history[keep.epoch][3]
        return self

    def save(self, path): torch.save({'V': self.V, 'state': self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        z = torch.load(path, weights_only=True); d = cls(); d.V = int(z['V']); d.net = Net(d.V); d.net.load_state_dict(z['state']); d.net.eval(); return d

    def _probs(self, tok, lens):
        with torch.no_grad():
            x, ln = batch_prefix([tok] * len(lens), lens); return F.softmax(self.net(x, ln), dim=-1).numpy()

    def score_prefixes(self, tok, checkpoints):
        n = len(tok); lens = [min(c, n) for c in checkpoints]; uniq = sorted(set(lens)); net = self.net; W = 8
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(tok, np.int64))[None]
            h2 = F.relu(net.c2(F.relu(net.c1(net.emb(x).transpose(1, 2)))))
            cum = torch.cummax(h2[0], dim=1).values
            wt = [np.asarray(tok[max(0, c - W):c], np.int64) for c in uniq]; wl = torch.tensor([len(w) for w in wt])
            xw = torch.zeros(len(uniq), W, dtype=torch.long)
            for i, w in enumerate(wt): xw[i, :len(w)] = torch.from_numpy(w)
            mask = (torch.arange(W)[None] < wl[:, None])[:, None, :]
            hw = F.relu(net.c2(F.relu(net.c1(net.emb(xw).transpose(1, 2))) * mask))
            keep = (torch.arange(W)[None] >= (wl - 4).clamp(min=0)[:, None])[:, None, :] & mask
            pooled = hw.masked_fill(~keep, -1e9).max(dim=2).values
            main = torch.stack([cum[:, c - 5] if c >= 5 else torch.full((cum.shape[0],), -1e9) for c in uniq])
            p = F.softmax(net.head(torch.maximum(main, pooled)), dim=-1)[:, RANSOM].numpy()
        pm = dict(zip(uniq, p)); return np.array([pm[c] for c in lens], np.float32)

    def score_prefixes_naive(self, tok, checkpoints):
        lens = [min(c, len(tok)) for c in checkpoints]; uniq = sorted(set(lens)); p = dict(zip(uniq, self._probs(tok, uniq)[:, RANSOM]))
        return np.array([p[c] for c in lens], np.float32)

    def final_probs(self, tok): return self._probs(tok, [len(tok)])[0].astype(np.float32)
