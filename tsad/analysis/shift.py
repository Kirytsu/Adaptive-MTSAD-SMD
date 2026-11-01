"""Does a machine's test period contain behaviour its train period does not? Compare whole days, from the data alone.

A day is the set of its minutes, each a feature vector. Two days are compared with the energy distance (Szekely & Rizzo),
an MMD with a distance-induced kernel (Sejdinovic et al. 2013, Theorem 22):

    E(P, Q) = 2 * mean |p - q|  -  mean |p - p'|  -  mean |q - q'|

with |.| the Euclidean distance between two minutes, over all pairs (self pairs included, so E(P, P) = 0 exactly).

A day's novelty is its distance to the nearest train day. A train day gets the same score against the other train days,
leaving out itself and its neighbouring days (daily means of neighbouring days correlate, so they would make train look
tighter than it is). A test day is novel when its score exceeds every train day's: for n train days that happens by
chance with probability 1/(n+1). A machine is shifted when more test days are novel than that rate explains (one-sided
binomial test). The claim is about the two periods: the test contains behaviour the train period does not."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import binomtest

DAY = 1440   # SMD records one row per minute
MIN_KEPT = 0.5   # a test day that keeps less than this share of its rows after the anomalies go is left out


def days(x, day=DAY, keep=None):
    """Split rows into whole days (a trailing piece shorter than half a day is dropped), with the `keep` rows of each
    day and the share of the day's rows that was kept."""
    keep = np.ones(len(x), bool) if keep is None else keep
    cuts = [slice(i * day, (i + 1) * day) for i in range(len(x) // day + (len(x) % day >= day // 2))]
    return [x[c][keep[c]] for c in cuts], [keep[c].mean() for c in cuts]


def energy_matrix(sets):
    """Energy distance between every pair of point sets."""
    within = [cdist(s, s).mean() for s in sets]
    m = np.zeros((len(sets), len(sets)))
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            m[i, j] = m[j, i] = 2 * cdist(sets[i], sets[j]).mean() - within[i] - within[j]
    return m


def novelty(m, n_train, gap):
    """Scores from the all-days matrix `m` (train days first): each train day against the train days more than `gap`
    days away (gap 0 leaves out only itself), each test day against every train day."""
    idx = np.arange(n_train)
    train = m[:n_train, :n_train] + np.where(abs(idx[:, None] - idx[None, :]) <= gap, np.inf, 0)
    return train.min(axis=1), m[n_train:, :n_train].min(axis=1)


def novel_p(novel, n_test, n_train):
    """One-sided binomial p-value of `novel` shifted test days, each shifted by chance with probability 1/(n_train + 1)."""
    return binomtest(novel, n_test, 1 / (n_train + 1), alternative="greater").pvalue


def verdict(p):
    return "shifted" if p < 0.05 else "borderline" if p < 0.10 else "not shifted"


def day_means(sets, n_features):
    """The mean of every feature on each day, as a feature-by-day array (NaN for a day with no rows left)."""
    return np.array([s.mean(0) if len(s) else np.full(n_features, np.nan) for s in sets]).T


def screen(train, test, label, day=DAY):
    """The shift screen of one machine: `train` and `test` are row-by-feature arrays, `label` marks test anomalies.
    Features are standardised by the train mean and standard deviation, so a few high-variance features do not decide
    the distance, and features constant in train are dropped. `band` is the highest train score; `*_no_gap` is the same
    with only the day itself left out of its train band. `grid` is each day's mean of each feature (train days, then
    every test day, NaN for one left out), `features` their numbers in the data, largest test-against-train mean move
    first, and `status` marks each day: 0 train, 1 test day, 2 shifted test day, NaN left out."""
    mu, sd = train.mean(0), train.std(0)   # standardise by train, dropping features constant in train
    ok = sd > 0
    train, test = (train[:, ok] - mu[ok]) / sd[ok], (test[:, ok] - mu[ok]) / sd[ok]
    normal = np.asarray(label) == 0
    tr, _ = days(train, day)
    te_all, kept = days(test, day, normal)
    shown = np.array(kept) >= MIN_KEPT
    te = [d for d, u in zip(te_all, shown) if u]
    m = energy_matrix(tr + te)
    s_tr, s_te = novelty(m, len(tr), gap=1)
    s0_tr, _ = novelty(m, len(tr), gap=0)
    shifted = s_te > s_tr.max()
    novel, novel0 = int(shifted.sum()), int((s_te > s0_tr.max()).sum())
    p = novel_p(novel, len(te), len(tr))
    status = np.r_[np.zeros(len(tr)), np.full(len(te_all), np.nan)]
    status[len(tr) + np.flatnonzero(shown)] = 1 + shifted
    grid = np.hstack([day_means(tr, train.shape[1]), day_means(te_all, train.shape[1])])
    grid[:, len(tr) + np.flatnonzero(~shown)] = np.nan
    order = np.argsort(-abs(test[normal].mean(0)))
    return dict(n_train=len(tr), n_test=len(te), excluded=len(te_all) - len(te), anomaly_share=float(np.mean(label)),
                novel=novel, share=novel / len(te), ratio=float(np.median(s_te / s_tr.max())), p=p, verdict=verdict(p),
                novel_no_gap=novel0, p_no_gap=novel_p(novel0, len(te), len(tr)), band=float(s_tr.max()),
                band_no_gap=float(s0_tr.max()), train_scores=s_tr, test_scores=s_te, grid=grid[order],
                features=np.flatnonzero(ok)[order], n_features=len(ok), status=status)
