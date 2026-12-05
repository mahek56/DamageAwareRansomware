import zlib
import numpy as np

P, K, ROWS = 4294967311, 128, 8


def shingles(names, n=3):
    if len(names) < n: return np.array([zlib.crc32(' '.join(names).encode())], np.uint64)
    return np.unique(np.array([zlib.crc32(' '.join(names[i:i + n]).encode()) for i in range(len(names) - n + 1)], np.uint64))


def minhash(names, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 32 - 1, K, dtype=np.uint64); b = rng.integers(0, 2 ** 32, K, dtype=np.uint64)
    return ((shingles(names)[:, None] * a + b) % np.uint64(P)).min(axis=0)


def minhash_all(seqs, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2 ** 32 - 1, K, dtype=np.uint64); b = rng.integers(0, 2 ** 32, K, dtype=np.uint64)
    return np.stack([((shingles(s)[:, None] * a + b) % np.uint64(P)).min(axis=0) for s in seqs])


def near_dup_clusters(sigs, thresh=0.8, bucket_cap=50):
    n = len(sigs); parent = list(range(n))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for j in range(K // ROWS):
        buckets = {}
        for i in range(n): buckets.setdefault(sigs[i, j * ROWS:(j + 1) * ROWS].tobytes(), []).append(i)
        for mem in buckets.values():
            if len(mem) < 2: continue
            for x, i in enumerate(mem):
                for k in mem[:min(x, bucket_cap)]:
                    if find(i) != find(k) and (sigs[i] == sigs[k]).mean() >= thresh: parent[find(i)] = find(k)
    roots = {}; out = np.zeros(n, np.int64)
    for i in range(n): out[i] = roots.setdefault(find(i), len(roots))
    return out


def assign_splits(clusters, labels, seed=0, shares=(('train', .70), ('val', .15), ('test', .15))):
    rng = np.random.default_rng(seed)
    labs = sorted(set(labels)); total = {l: sum(1 for x in labels if x == l) for l in labs}
    by = {}
    for i, c in enumerate(clusters): by.setdefault(int(c), []).append(i)
    order = sorted(by, key=lambda c: (-len(by[c]), rng.random()))
    cur = {s: {l: 0 for l in labs} for s, _ in shares}; out = {}
    for c in order:
        cnt = {l: sum(1 for i in by[c] if labels[i] == l) for l in labs}
        best = min(shares, key=lambda sh: sum(cnt[l] * cur[sh[0]][l] / (sh[1] * total[l]) for l in labs if cnt[l]))[0]
        for l in labs: cur[best][l] += cnt[l]
        out[c] = best
    return [out[int(c)] for c in clusters]


def random_split(labels, seed=0, shares=(('train', .70), ('val', .15), ('test', .15))):
    rng = np.random.default_rng(seed); out = [None] * len(labels)
    for l in sorted(set(labels)):
        idx = [i for i, x in enumerate(labels) if x == l]; rng.shuffle(idx)
        a, b = int(round(shares[0][1] * len(idx))), int(round((shares[0][1] + shares[1][1]) * len(idx)))
        for k, i in enumerate(idx): out[i] = 'train' if k < a else 'val' if k < b else 'test'
    return out
