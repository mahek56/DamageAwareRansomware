import copy, json, random
from pathlib import Path
import numpy as np
from damageaware.contracts import LABELS, load_meta, load_trace

RANSOM = LABELS.index('ransomware')
VAL_CUTS = (16, 64, 256, 1024)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed)


def vocab_size(data_dir):
    with open(Path(data_dir) / 'vocab.json') as f: return max(json.load(f).values()) + 1


def load_set(data_dir, ids):
    lab = load_meta(data_dir).set_index('sample_id').label
    return [load_trace(data_dir, i)['tok'] for i in ids], np.array([LABELS.index(lab[i]) for i in ids])


def class_weights(y):
    c = np.bincount(y, minlength=len(LABELS)).astype(float)
    return len(y) / (len(LABELS) * np.maximum(c, 1))


def sample_cuts(n, k, rng, lo=8):
    lo = min(lo, n)
    return np.clip(np.exp(rng.uniform(np.log(lo), np.log(max(n, lo)), size=k)).round().astype(int), lo, n)


def val_cuts(n): return sorted({min(c, n) for c in VAL_CUTS})


def macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average='macro', labels=list(range(len(LABELS))), zero_division=0))


class BestKeeper:
    def __init__(self, patience): self.best, self.state, self.bad, self.patience, self.epoch = float('inf'), None, 0, patience, -1
    def update(self, loss, model, epoch):
        if loss < self.best - 1e-4:
            self.best, self.state, self.bad, self.epoch = loss, copy.deepcopy(model.state_dict()), 0, epoch
        else: self.bad += 1
        return self.bad >= self.patience
