#!/usr/bin/env python3
"""DLT V1: reproducible research; outputs historical metrics only, no picks."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit

SEED = 20261219
ROOT = Path(__file__).resolve().parent


def load(path):
    d = pd.read_csv(path, dtype={"issue": str})
    cols = ["f1", "f2", "f3", "f4", "f5", "b1", "b2"]
    if d[["issue", "date"] + cols].isna().any().any():
        raise ValueError("Missing data")
    d = d.sort_values("date").reset_index(drop=True)
    if not d.issue.is_unique or not d.date.is_unique:
        raise ValueError("Duplicate issue/date")
    for year, g in d.groupby(d.issue.str[:2]):
        observed = g.issue.str[2:].astype(int).tolist()
        if observed != list(range(1, max(observed) + 1)):
            raise ValueError(f"Issue gap {year}")
    for c, m, k in [(cols[:5], 35, 5), (cols[5:], 12, 2)]:
        arr = d[c].to_numpy(dtype=int)
        if not ((arr >= 1) & (arr <= m)).all() or not (np.diff(arr, axis=1) > 0).all():
            raise ValueError("Invalid/unsorted balls")
    return d


def indicator(arr, m):
    x = np.zeros((len(arr), m), dtype=np.int8)
    np.put_along_axis(x, arr - 1, 1, axis=1)
    return x


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    z = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty(len(p))
    out[order] = np.minimum(z, 1)
    return out


def features(x, k):
    n, m = x.shape
    p = k / m
    cum = np.vstack([np.zeros(m), np.cumsum(x, axis=0)])
    feat = []
    rules = {key: [] for key in ["Bayes_all", "Hot30", "Cold30", "Omission", "Markov"]}
    miss = np.zeros(m)
    last = np.zeros(m)
    trans_count = np.zeros((2, m))
    trans_hits = np.zeros((2, m))
    for t in range(n):
        fr = [
            (cum[t] - cum[max(0, t - w)] + 20 * p) / (min(w, t) + 20)
            for w in [10, 30, 50, 100, 300]
        ]
        bay = (cum[t] + 100 * p) / (t + 100)
        idx = last.astype(int)
        j = np.arange(m)
        mark = (trans_hits[idx, j] + 100 * p) / (trans_count[idx, j] + 100)
        past = [x[t - l] if t >= l else np.zeros(m) for l in [1, 2, 3, 4, 5, 10, 20]]
        feat.append(np.column_stack([*fr, bay, mark, np.log1p(miss), *past]))
        rules["Bayes_all"].append(bay)
        rules["Hot30"].append(p + 0.5 * (fr[1] - p))
        rules["Cold30"].append(p - 0.5 * (fr[1] - p))
        # Explicit gambler's-fallacy heuristic to test, not endorsed.
        rules["Omission"].append(
            expit(logit(p) + 0.15 * (np.log1p(miss) - np.log1p(miss).mean()))
        )
        rules["Markov"].append(mark)
        if t > 0:
            trans_count[idx, j] += 1
            trans_hits[idx, j] += x[t]
        miss = np.where(x[t] == 1, 0, miss + 1)
        last = x[t]
    return np.array(feat), {key: np.asarray(val) for key, val in rules.items()}


def calibrate(p, k):
    # Shift log-odds to enforce the exact sum of marginal probabilities each draw.
    a = logit(np.clip(p, 0.00001, 0.99999))
    low = np.full((len(p), 1), -30.0)
    high = -low
    for _ in range(40):
        mid = (low + high) / 2
        s = expit(a + mid).sum(axis=1, keepdims=True)
        low = np.where(s < k, mid, low)
        high = np.where(s >= k, mid, high)
    return expit(a + (low + high) / 2)


def hit(p, x, k):
    # diagnostic only: rank historical probabilities; no output of ticket numbers.
    inds = np.argsort(-p, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(x, inds, axis=1).sum(axis=1)


def baseline_sim(n=500, trials=100000):
    rng = np.random.default_rng(SEED)
    pf = stats.hypergeom.pmf(np.arange(6), 35, 5, 5)
    pb = stats.hypergeom.pmf(np.arange(3), 12, 2, 2)
    prob = np.convolve(pf, pb)
    values = np.arange(len(prob))
    samples = rng.multinomial(n, prob, size=trials) @ values
    return samples / n
