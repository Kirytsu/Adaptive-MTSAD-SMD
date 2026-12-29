"""The shift screen on synthetic machines (days of 60 rows, so the pairwise distances stay cheap). Train alternates between
two states, so it is not static. A test day in one of those states is no further from every train day than train days are
from each other; a test day in a new state (shifted mean, or flipped correlation with each feature alone unchanged) is.
Plain script: `python tests/test_shift.py`."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tsad.analysis.shift import SHIFT_RUN, input_shift, score_shift, screen, shift_class  # noqa: E402
from tsad.analysis.shift_plots import plot_heatmap, plot_screen  # noqa: E402

D = 3
LEN = 60   # rows in a synthetic day
N_DAYS = 16
RNG = np.random.default_rng(0)


def cov(r):
    c = np.eye(D)
    c[0, 1] = c[1, 0] = r
    return c


def day(mean, r=0.9):
    return RNG.multivariate_normal(np.full(D, mean), cov(r), LEN)


def machine(test_mean=None, test_r=0.9, n_test=N_DAYS):
    """Train: 16 days alternating between two states. Test: 16 days in those states, or all in one new state."""
    train = np.vstack([day(m) for m in (0, 2) * (N_DAYS // 2)])
    test = np.vstack([day(m if test_mean is None else test_mean, test_r) for m in (0, 2) * (n_test // 2)])
    return train, test, np.zeros(len(test))


def run(train, test, label, **kw):
    return screen(train, test, label, day=LEN, **kw)


def test_known_states_are_not_flagged():
    r = run(*machine())
    assert r["n_train"] == r["n_test"] == N_DAYS
    assert r["novel"] < N_DAYS // 2, r   # about 1 in 17 by chance; far from half


def test_false_novel_rate_is_one_over_n_plus_one():
    # the rule's stated rate for a test day that really is like train: 1/17 = 0.059 for 16 train days
    novel = sum(run(*machine())["novel"] for _ in range(30))
    assert novel / (30 * N_DAYS) < 0.12, novel


def test_new_mean_is_shifted():
    r = run(*machine(test_mean=5))
    assert r["novel"] == N_DAYS, r


def test_flipped_correlation_is_shifted():
    r = run(*machine(test_mean=0, test_r=-0.9))
    assert r["novel"] == N_DAYS, r


def with_anomalies(share, days_hit=range(N_DAYS)):
    """A machine without shift whose test days carry far-off minutes, labelled anomalous in `label`."""
    train, test, label = machine()
    for d in days_hit:
        hit = d * LEN + RNG.choice(LEN, int(share * LEN), replace=False)
        test[hit] += 50
        label[hit] = 1
    return train, test, label


def test_labelled_anomalies_do_not_pass_for_shift():
    train, test, label = with_anomalies(0.2)
    assert run(train, test, np.zeros(len(test)))["novel"] == N_DAYS   # kept in, they look like shift
    r = run(train, test, label)
    assert r["novel"] < N_DAYS // 2 and abs(r["anomaly_share"] - 0.2) < 0.02, r


def test_mostly_anomalous_test_day_is_excluded():
    train, test, label = with_anomalies(0.7, days_hit=[3])
    r = run(train, test, label)
    assert r["n_test"] == N_DAYS - 1 and r["excluded"] == 1, r


def test_standardising_keeps_a_small_feature_from_drowning():
    train, test, label = machine()
    train[:, 0] *= 30   # feature 0 is noisy; the shift is in feature 1 (sd 1, shifted by 3)
    test[:, 0] *= 30
    test[:, 1] += 3
    assert run(train, test, label)["novel"] == N_DAYS


def test_feature_constant_in_train_is_dropped():
    train, test, label = machine()
    train, test = np.c_[train, np.full(len(train), 0.5)], np.c_[test, np.full(len(test), 0.7)]
    r = run(train, test, label)
    assert np.isfinite(r["test_scores"]).all() and r["novel"] < N_DAYS // 2, r


def score_days(medians, kept=None, n=20):
    """A score_shift input: validation scores in [0, 1], one test day per median (windows of that value), a day with
    kept[i] False has every window labelled anomalous."""
    kept = [True] * len(medians) if kept is None else kept
    val = np.random.default_rng(0).uniform(0, 1, 5 * n)
    test = np.repeat(np.array(medians, float), n)
    label = np.repeat(np.array([0 if k else 1 for k in kept]), n)
    return score_shift(val, test, label, day=n)


def test_single_spike_day_is_not_a_score_shift():
    assert score_days([.5, .5, 3, .5, .5, .5])["verdict"] == "not shifted"


def test_two_day_run_is_not_a_score_shift():
    r = score_days([.5, 3, 3, .5, .5])
    assert r["verdict"] == "not shifted" and r["longest_run"] == 2 and not r["persistent"].any()


def test_run_of_score_run_days_is_a_score_shift():
    r = score_days([.5, 3, 3, 3, .5])
    assert SHIFT_RUN == 3 and r["verdict"] == "shifted" and r["longest_run"] == 3
    assert r["persistent"].tolist() == [False, True, True, True, False] and r["direction"] == "up"


def test_downward_run_counts():
    r = score_days([.5, -3, -3, -3, .5])
    assert r["verdict"] == "shifted" and r["direction"] == "down"


def test_left_out_days_do_not_break_or_count():
    r = score_days([3, 3, .5, 3], kept=[True, True, False, True])   # the left-out day joins the runs around it
    assert r["verdict"] == "shifted" and r["days"] == 3 and r["persistent"].tolist() == [True, True, False, True]
    assert score_days([3, .5, .5, 3, 3], kept=[True, False, False, True, True])["verdict"] == "shifted"
    assert score_days([3, 3, .5, .5, .5], kept=[True, True, False, True, True])["verdict"] == "not shifted"


def test_class_names_which_of_input_and_score_moved():
    moved, still = score_days([.5, 3, 3, 3, .5]), score_days([.5] * 5)
    assert shift_class(moved, True) == "Input + score shift" and shift_class(moved, False) == "Score shift"
    assert shift_class(still, True) == "Input shift" and shift_class(still, False) == "–"


def test_input_shift_needs_a_run_over_validation_then_test():
    raw = lambda val, test: dict(val_scores=np.array(val, float), test_scores=np.array(test, float), band=1.0)
    assert input_shift(raw([0, 2, 2], [2, 0, 0]))                       # the run crosses from validation into test
    assert not input_shift(raw([0, 0, 2], [0, 2, 0, 2, 0]))             # scattered novel days
    assert input_shift(raw([0, 0, 0], [2, np.nan, 2, 2]))               # a left-out day is skipped, not a break


def test_neighbour_exclusion_widens_the_train_band_when_train_drifts():
    train = np.vstack([day(0.8 * i) for i in range(N_DAYS)])   # the mean climbs by 0.8 a day
    test = np.vstack([day(0.8 * (N_DAYS + i)) for i in range(N_DAYS)])
    r = run(train, test, np.zeros(len(test)))
    assert r["band_no_gap"] < r["band"] and r["novel_no_gap"] >= r["novel"], r


def test_grid_has_a_column_per_day_and_marks_each_day():
    r = run(*machine(test_mean=5))
    assert r["grid"].shape == (D, 2 * N_DAYS) and sorted(r["features"]) == [0, 1, 2], r["grid"].shape
    assert (r["status"][:N_DAYS] == 0).all() and (r["status"][N_DAYS:] == 2).all()   # train, then shifted test days
    assert (r["grid"][:, N_DAYS:] > 2).all()   # a mean of 5 on train features of sd about 1.3 and mean 1, in train SD


def test_a_left_out_day_is_blank_in_the_grid():
    r = run(*with_anomalies(0.7, days_hit=[3]))
    assert np.isnan(r["grid"][:, N_DAYS + 3]).all() and np.isnan(r["status"][N_DAYS + 3])
    assert not np.isnan(r["grid"][:, N_DAYS + 4]).any()


def test_heatmap_titles_the_machine_and_the_count():
    r = run(*machine(test_mean=5))
    assert plot_heatmap("9-9", r)._suptitle.get_text() == "Mesin 9-9 | 16 dari 16 hari test dengan shift"


def test_plot_has_one_panel_per_machine():
    rs = [("a", run(*machine())), ("b", run(*machine(test_mean=5)))]
    assert len(plot_screen(rs).axes) == 2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
