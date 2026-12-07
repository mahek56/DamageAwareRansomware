import copy, json, random
from pathlib import Path
import numpy as np
from damageaware.contracts import DEFAULT_N_CAP, LABELS, load_meta, load_trace

RANSOM = LABELS.index('ransomware')
VAL_CUTS = (16, 64, 256)


def data_n_cap(data_dir):
    p = Path(data_dir)
    info_path = p / 'build_info.json'
    if info_path.exists():
        with open(info_path) as f:
            info = json.load(f)
        if 'n_cap' in info:
            n_cap = int(info['n_cap'])
            if n_cap > 0:
                return n_cap
            raise ValueError(f'{info_path} has invalid n_cap: {n_cap}')
    with open(p / 'checkpoints.json') as f:
        checkpoints = json.load(f)
    if not checkpoints or int(checkpoints[-1]) <= 0:
        raise ValueError(f'{p}/checkpoints.json has no valid final checkpoint')
    return int(checkpoints[-1])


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


def val_cuts(n, n_cap=DEFAULT_N_CAP):
    return sorted({min(c, n) for c in (*VAL_CUTS, n_cap)})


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
