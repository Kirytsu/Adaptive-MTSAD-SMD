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


def screen_periods(fit, val, test, label, day=DAY):
    """The screen against the period a model is fit on. `fit` is the reference; validation and test days are each
    scored against the fit days, so a shift that already starts in the validation tail is seen (the screen above folds
    that tail into train). Features are standardised by the fit mean and standard deviation. Returns per period the
    day scores and shifted flags, the band (largest fit-to-fit score, neighbours left out), the binomial p-values, and
    the feature-by-day grid of daily means (fit, validation, test days) for a heatmap."""
    mu, sd = fit.mean(0), fit.std(0)
    ok = sd > 0
    # The heatmap shows every feature: one constant in fit is shown as its sign of change (+-1e6, i.e. off the colour
    # scale) and 0 where it stays at its fit value. The distance uses the non-constant features only, as `screen` does.
    shown_scale = np.where(ok, sd, 1e-6)
    full = [(x - mu) / shown_scale for x in (fit, val, test)]
    fit, val, test = ((x[:, ok] - mu[ok]) / sd[ok] for x in (fit, val, test))
    normal = np.asarray(label) == 0
    f_days, _ = days(fit, day)
    v_days, _ = days(val, day)
    t_all, kept = days(test, day, normal)
    shown = np.array(kept) >= MIN_KEPT
    t_days = [d for d, u in zip(t_all, shown) if u]
    m = energy_matrix(f_days + v_days + t_days)
    s_fit, s_rest = novelty(m, len(f_days), gap=1)
    band = s_fit.max()
    s_val, s_test = s_rest[:len(v_days)], s_rest[len(v_days):]
    test_scores = np.full(len(t_all), np.nan)
    test_scores[np.flatnonzero(shown)] = s_test
    n_all = len(ok)
    grid = np.hstack([day_means(days(full[0], day)[0], n_all), day_means(days(full[1], day)[0], n_all),
                      day_means(days(full[2], day, normal)[0], n_all)])
    grid[:, len(f_days) + len(v_days) + np.flatnonzero(~shown)] = np.nan
    grid[~ok] = np.sign(np.round(grid[~ok], 6)) * 1e6        # constant in fit: only the sign of a change is shown
    out = dict(fit_scores=s_fit, val_scores=s_val, test_scores=test_scores, band=float(band), grid=grid,
               features=np.arange(n_all), constant_in_fit=~ok)
    for name, s in (("val", s_val), ("test", s_test)):
        novel = int((s > band).sum())
        out[f"{name}_novel"], out[f"{name}_days"] = novel, len(s)
        out[f"{name}_p"] = novel_p(novel, len(s), len(f_days))
        out[f"{name}_verdict"] = verdict(out[f"{name}_p"])
    return out


SCORE_BAND = (5, 95)        # a day's median score outside the validation q5..q95 is a shifted day (this project's rule)
SCORE_SHARE = 0.25          # and a quarter of the days shifted makes the machine's score shifted (4 of 16, as above)


def score_shift(val, test, label, day=DAY):
    """Does a detector's score on normal test windows leave where its validation scores sit? Test windows labelled
    anomalous are dropped; the rest is cut into days, a day keeping under half its windows is left out. Returns per
    period the daily quartiles of the score, the validation band, the shifted flags and the machine verdict. The band
    and the share are this project's choices, not taken from a reference."""
    lo, hi = np.percentile(val, SCORE_BAND)
    label = np.asarray(label)
    v_days, _ = days(np.asarray(val)[:, None], day)
    t_all, kept = days(np.asarray(test)[:, None], day, label == 0)
    anom, _ = days(np.asarray(test)[:, None], day, label == 1)
    pct = lambda ds: np.array([np.percentile(d, [5, 25, 50, 75, 95]) if len(d) else [np.nan] * 5 for d in ds])
    q_val = pct(v_days)
    q_test = pct(t_all)
    q_test[np.array(kept) < MIN_KEPT] = np.nan
    anomaly_max = np.array([d.max() if len(d) else np.nan for d in anom])
    med = q_test[:, 2]
    up, down = med > hi, med < lo
    used = int(np.isfinite(med).sum())
    share = (up | down).sum() / used
    return dict(val_percentiles=q_val, test_percentiles=q_test, anomaly_max=anomaly_max,
                band=(float(lo), float(hi)), up=up, down=down,
                shifted=up | down, days=used, novel=int((up | down).sum()), share=float(share),
                verdict="shifted" if share >= SCORE_SHARE else "not shifted",
                direction="up" if up.any() and not down.any() else "down" if down.any() and not up.any()
                else "both" if up.any() else "-")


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
