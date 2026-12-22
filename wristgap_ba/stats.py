"""Paired cluster bootstrap (10,000 resamples, seed 20261222), rates, ROC curves and exact sign-flip tests.

Whole clusters are resampled with replacement. The statistic is the window-weighted mean of the paired difference."""
import itertools

import numpy as np

SEED = 20261222
NB = 10000
_INDEX = {}


def _index(n_clusters):
    if n_clusters not in _INDEX:
        _INDEX[n_clusters] = np.random.default_rng(SEED).integers(0, n_clusters, size=(NB, n_clusters))
    return _INDEX[n_clusters]


def paired(a, b, clusters):
    """Mean of a - b with its 95 % interval. Pairs with a missing value are dropped."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    if len(d) == 0:
        return dict(n=0, diff=float("nan"), ci=[float("nan")] * 2)
    u, inv = np.unique(np.asarray(clusters)[ok], return_inverse=True)
    S, N = np.bincount(inv, d), np.bincount(inv).astype(float)
    ix = _index(len(u))
    bm = S[ix].sum(1) / N[ix].sum(1)
    return dict(n=len(d), n_clusters=len(u), mean_a=float(a[ok].mean()), mean_b=float(b[ok].mean()), diff=float(d.mean()),
                median=float(np.median(d)), ci=[float(np.percentile(bm, q)) for q in (2.5, 97.5)])


def mean_ci(x, clusters):
    return paired(x, np.zeros(len(x)), clusters)


def _multiplicity(clusters):
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    ix = _index(len(u))
    M = np.zeros((NB, len(u)), np.float32)
    for j in range(len(u)):
        M[:, j] = (ix == j).sum(1)
    return M, inv


def _interval(r):
    r = r[np.isfinite(r)]
    return [float(np.percentile(r, q)) for q in (2.5, 97.5)] if len(r) > 100 else [float("nan")] * 2


def ratio_ci(num, den, clusters):
    """sum(num) / sum(den), for rates and conditional means."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    M, inv = _multiplicity(clusters)
    with np.errstate(all="ignore"):
        r = (M @ np.bincount(inv, num, M.shape[1])) / (M @ np.bincount(inv, den, M.shape[1]))
    return dict(v=float(num.sum() / den.sum()) if den.sum() else float("nan"), ci=_interval(r))


def _roc_groups(score):
    """Order of the cases by falling score and the start of every group of ties."""
    _, g = np.unique(-np.asarray(score), return_inverse=True)
    order = np.argsort(g, kind="stable")
    return order, np.r_[0, np.flatnonzero(np.diff(g[order])) + 1]


def _auc(W, y, groups):
    order, start = groups
    P = np.add.reduceat(W[:, order] * y[order], start, 1)
    N = np.add.reduceat(W[:, order] * ~y[order], start, 1)
    cp = P.cumsum(1)
    with np.errstate(all="ignore"):
        return ((cp - P / 2) * N).sum(1) / (cp[:, -1] * N.sum(1))


def _auc_boot(scores, y, clusters, combine, batch=250):
    y = np.asarray(y, bool)
    M, inv = _multiplicity(clusters)
    groups = [_roc_groups(s) for s in scores]
    f = lambda W: combine(*[_auc(W, y, g) for g in groups])
    b = np.concatenate([f(M[i:i + batch][:, inv].astype(float)) for i in range(0, NB, batch)])
    return dict(v=float(f(np.ones((1, len(y))))[0]), ci=[float(np.nanpercentile(b, q)) for q in (2.5, 97.5)])


def auc(score, y, clusters):
    """Area under the ROC curve; a higher score predicts y, ties count one half."""
    return _auc_boot([score], y, clusters, lambda a: a)


def auc_difference(s1, s2, y, clusters):
    return _auc_boot([s1, s2], y, clusters, lambda a, b: a - b)


def sign_flip(d, blocks):
    """Exact two-sided sign-flip test on block sums. Returns (p, number of blocks)."""
    _, inv = np.unique(np.asarray(blocks), return_inverse=True)
    s = np.bincount(inv, np.asarray(d, float))
    signs = np.array(list(itertools.product([1, -1], repeat=len(s))))
    t = np.abs(signs @ s)
    return float(np.mean(t >= abs(s.sum()) - 1e-9)), len(s)
