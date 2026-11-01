"""DSPOT: streaming peaks-over-threshold with the local drift removed.
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy.stats import binom

from tsad.config import ThresholdConfig

from .base import ThresholdPolicy
from .gpd import back_mean, fit_gpd, gpd_quantile


class DspotPolicy(ThresholdPolicy):
    """DSPOT: SPOT on values with the local drift removed (Siffer et al., KDD 2017).

    Follows `dSPOT` in `reference/OmniAnomaly/omni_anomaly/spot.py:1039`. The calibration
    batch is the validation split; the drift depth `d` is `cfg.dspot_depth`; the risk is
    `cfg.target_fpr`. Each step compares `x_i - mean(W)` against the fitted extreme quantile,
    where `W` holds the last `d` values judged normal, so the reported threshold is
    `extreme_quantile + mean(W)` and follows a drifting stream.

    Parameters as the thesis runs use them (`configs/thesis.py`): initial quantile 0.95
    (`pot_init_quantile`), risk 0.01 (`target_fpr`), depth 1440 (`dspot_depth`, one day of SMD minutes). Calibrated on the validation
    split only; the initial threshold t is never refreshed on the stream.

    Three divergences from the reference, all deliberate:

    - The GPD is fitted by SciPy's numerical MLE rather than Grimshaw's solver. The same
      estimator in intent, but `spot.py:290` has a sign error in its gamma=0 candidate that
      makes it pick gamma=0 on heavy-tailed peaks (see `gpd.fit_gpd`); this is the correct fit.
    - The threshold recorded for a step is the one its alarm decision used; `spot.py`
      records the value *after* a refit, so its own trace does not reproduce its alarms.
    - Alarms feed neither the fit nor the drift window, matching `run(with_alarm=True)`. So a level
      shift that stays high leaves the window below the new level and every point alarms.
    """

    name = "dspot"
    streaming = True

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.depth = int(cfg.dspot_depth)
        self.init_quantile = cfg.pot_init_quantile
        self.risk = cfg.target_fpr
        self.init_threshold: float | None = None
        self.extreme_quantile: float | None = None
        self._peaks: list[float] = []
        self._n = 0
        self._window: deque[float] = deque(maxlen=self.depth)

    @property
    def level(self) -> float:
        """The normal level: the median of the drift window (the memory's measure of level; DSPOT's own threshold
        still rides on the mean)."""
        return float(np.median(self._window))

    @property
    def drift_level(self) -> float:
        """The level as moved by drift alone; plain DSPOT's level only drifts."""
        return self.level

    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        d = self.depth
        if len(val) <= d + 20:   # this project's guard (no reference value): 20 points beyond the depth to fit on
            raise ValueError(
                f"dspot needs a calibration batch longer than its drift depth ({d}); "
                f"got {len(val)} validation scores."
            )
        relative = val[d:] - back_mean(val, d)[:-1]
        t = float(np.sort(relative)[int(self.init_quantile * len(relative))])

        self.init_threshold = t
        self._peaks = list(relative[relative > t] - t)
        self._n = len(relative)
        self._window = deque(val[-d:], maxlen=d)
        self.extreme_quantile = self._refit()
        print(f"    [DSPOT] d={d} t={t:.4f} peaks={len(self._peaks)} "
              f"-> extreme quantile {self.extreme_quantile:.4f}")
        return self._set(self.extreme_quantile + float(np.mean(self._window)))

    def _refit(self) -> float:
        peaks = np.asarray(self._peaks, dtype=np.float64)
        if len(peaks) < 10:   # this project's guard (no reference value): too few peaks for a stable GPD fit
            return float(self.init_threshold)
        gamma, sigma = fit_gpd(peaks)
        return gpd_quantile(
            self.init_threshold, gamma, sigma,
            n=self._n, n_peaks=len(peaks), risk=self.risk,
        )

    def update(self, score: float) -> float:
        drift = float(np.mean(self._window))
        threshold = self.extreme_quantile + drift      # what this step is judged by
        self._current = threshold
        relative = float(score) - drift

        if relative > self.extreme_quantile:           # alarm: excluded from the fit
            return threshold
        if relative > self.init_threshold:
            self._peaks.append(relative - self.init_threshold)
            self._n += 1
            self.extreme_quantile = self._refit()
        else:
            self._n += 1
        self._window.append(float(score))
        return threshold


TUKEY_FENCE = 1.5   # Tukey 1977, Exploratory Data Analysis: the upper fence is Q3 + 1.5 x IQR
TUKEY_FAR_OUT = 3.0   # Tukey 1977: beyond 3 x IQR is "far out"; a threshold further than that above a quiet day's peak is too high


class DspotRecalPolicy(DspotPolicy):
    """DSPOT with a memory that recalibrates it when it no longer fits the data, without learning from anomalies.
    This project's own addition (the user, 2026-10-28 to 2026-10-31), not Siffer's. Every step plain DSPOT decides the
    alarm. An alarm a little over the threshold is the tail, usually a false positive: it stays in the drift window W
    and the peaks, so the threshold follows it smoothly. One above Q3 + 3 x IQR of the peaks is an anomaly and is cut
    (the user, 2026-10-31).

    The memory works in hours of `dspot_recal_hour` steps and days of `dspot_depth` steps. It keeps:
    - the last day of completed hours (median, highest score, alarms, the threshold, relative spread (Q3 - Q1) / median);
    - the memory of normal: the hourly medians and median relative spread of the last day whose alarms stayed within
      DSPOT's promise (`bound`, below) and that held no suspected hour; at calibration, the validation's last day;
    - the peak-window memory: the step each of DSPOT's peaks came from, and the stretches the memory suspected.

    There are two triggers and no other recalibration (the user, 2026-10-31). Each is checked at every completed hour,
    once a day has passed since the last recalibration, and each first asks why the threshold is wrong.

    Too low: more alarms in the last day than DSPOT's promise allows (`bound`: the count whose probability under the
    promise, binomial(`dspot_depth`, risk), is that of a day without any alarm, (1 - risk)^`dspot_depth`, so both
    triggers need the same evidence). Before raising the threshold the memory reads the
    signs of an anomaly (the user's rules 2, 4, 5 and 9). How far the data sits from the threshold is the first sign
    (the user, 2026-10-31: "high peak could be anomaly but how far it is from threshold"): an hour is raised when its
    median, not only its peaks, is over the threshold.
    - Some hours raised, others not: a burst, or a jump not yet held for a day.
    - Every hour raised: a level shift, fitted only if the level is constant, its hourly medians' IQR / median at most
      that of the memory of normal (a decay or a ramp is not), and not noisier than normal (the day's median relative
      spread at most the normal day's: rule 9, a shift with a higher spread is a suspected anomaly).
    - No hour raised: no shift, nothing is fitted, the peaks follow the tail; unless the day's level is above Tukey's
      upper fence of the normal hourly medians and noisier than normal (rule 9 again: a shift with a higher spread that
      stays under the threshold), which is suspected.
    Any sign: a suspected anomaly. Nothing is fitted, the threshold keeps alarming, the stretch joins the peak-window
    memory, and its alarm hours are spike hours for the model's gate; the check repeats every hour, so a new level is
    fitted once a whole day of it is steady. A level shift with no sign is fitted on the newest day alone (t, GPD and
    W), since old peaks describe the old level; hours far out among the day's (peak excess or median above Q3 + 3 x IQR)
    are dropped first. The result must lie between the kept day's (1 - bound / day) quantile (under it, the fitted day
    would itself be too low) and day_max + 3 x day IQR; otherwise nothing is changed ("refused_range").

    Too high: no alarm in the last day and the threshold above day_max + 3 x day IQR (Tukey's "far out"). Peaks that
    came from a suspected stretch (the peak-window memory) are dropped first; if that is not enough, the newest day is
    fitted alone.
    A too-high recalibration never raises the threshold, and a too-low one never lowers it.

    After a fit the level moved: the following hours are held from the model (`hour_held`) until one is judged normal
    against the fit (no alarm, the median inside Tukey's fences), at most
    `dspot_depth` steps. `drift_level` is the level with every recalibration's
    jump taken out, for the gradient clip. With fewer than 10 peaks a refit is skipped ("skipped").
    """

    name = "dspot_recal"

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.hour = int(cfg.dspot_recal_hour)
        self.per_day = max(1, self.depth // self.hour)
        # alarms a day DSPOT's promise allows: as improbable under it as a day without any alarm ((1 - risk)^depth,
        # the too-high trigger), so both triggers fire at the same evidence (36 a day at risk 0.01, depth 1440)
        self.bound = int(binom.isf((1 - self.risk) ** self.depth, self.depth, self.risk))
        self.events: list[tuple[int, str]] = []
        self.path: list[str] = []
        self.hours_dropped: list[int] = []
        self.hour_spikes: list[bool] = []          # per completed hour: not for the model (suspected)
        self.hour_held: list[bool] = []            # per completed hour: inside the day after a level-moving refit
        self._t = 0
        self._last_recal = 0
        self._hold_end = 0
        self._jump = 1.0
        self._current = float("nan")
        self._scores: deque[float] = deque(maxlen=self.depth)
        self._alarms: deque[int] = deque(maxlen=self.depth)
        self._hours: deque[dict] = deque(maxlen=self.per_day)
        self._peak_steps: list[int] = []
        self._normal: dict | None = None
        self._suspect: list[list[int]] = []        # [start, end) steps of suspected stretches
        self._open_suspect = False

    # -- measures ---------------------------------------------------------
    @staticmethod
    def _steadiness(meds) -> float:
        q1, m, q3 = np.percentile(meds, [25, 50, 75])
        return float((q3 - q1) / m) if m > 0 else float("inf")

    @staticmethod
    def _hour_stats(x, start, alarms=0, thr=float("nan")) -> dict:
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        return {"start": start, "med": float(med), "max": float(np.max(x)), "alarms": int(alarms), "thr": float(thr),
                "spread": float((q3 - q1) / med) if med > 0 else float("nan")}

    def _fences(self) -> tuple[float, float]:
        q1, q3 = np.percentile(self._normal["meds"], [25, 75])
        return q1 - TUKEY_FENCE * (q3 - q1), q3 + TUKEY_FENCE * (q3 - q1)

    def _limit(self, x) -> float:
        """day_max + 3 x day_IQR: the highest the threshold may sit above a day's scores before it is too high."""
        q1, q3 = np.percentile(x, [25, 75])
        return float(np.max(x)) + TUKEY_FAR_OUT * float(q3 - q1)

    @property
    def threshold_now(self) -> float:
        return self.extreme_quantile + float(np.mean(self._window))

    @property
    def drift_level(self) -> float:
        """The level with every recalibration's jump taken out: it moves only with the drift inside W."""
        return self.level / self._jump

    def _set_window(self, values) -> None:
        """Replace W at a recalibration; the jump in level it makes is kept out of `drift_level`."""
        before = self.level if self._window else float("nan")
        self._window = deque(values, maxlen=self.depth)
        after = self.level
        if np.isfinite(before) and np.isfinite(after) and before > 0 and after > 0:
            self._jump *= after / before

    # -- calibration ------------------------------------------------------
    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        thr = super().calibrate(val_scores)
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        d = self.depth
        relative = val[d:] - back_mean(val, d)[:-1]
        self._peak_steps = list(np.flatnonzero(relative > self.init_threshold) + d - len(val))
        day = val[-d:]
        hours = [self._hour_stats(day[i:i + self.hour], i - d) for i in range(0, len(day) - self.hour + 1, self.hour)]
        self._normal = {"meds": [h["med"] for h in hours], "spread": float(np.nanmedian([h["spread"] for h in hours]))}
        # the validation's own suspected hours (a median above the fence of its hourly medians) join the peak-window memory
        starts = range(0, len(val) - self.hour + 1, self.hour)
        meds = np.array([np.median(val[i:i + self.hour]) for i in starts])
        q1, q3 = np.percentile(meds, [25, 75])
        for i, m in zip(starts, meds):
            if m > q3 + TUKEY_FENCE * (q3 - q1):
                self._suspect.append([i - len(val), i - len(val) + self.hour])
        return thr

    # -- the stream -------------------------------------------------------
    def update(self, score: float) -> float:
        score = float(score)
        drift = float(np.mean(self._window))
        threshold = self.extreme_quantile + drift
        self._current = threshold
        relative = score - drift
        alarm = relative > self.extreme_quantile
        if not alarm or relative - self.init_threshold <= self._peak_fence():
            if relative > self.init_threshold:
                self._peaks.append(relative - self.init_threshold)
                self._peak_steps.append(self._t)
                self._n += 1
                self.extreme_quantile = self._refit()
            else:
                self._n += 1
            self._window.append(score)
        self._scores.append(score)
        self._alarms.append(int(alarm))
        self._t += 1
        if self._t % self.hour == 0:
            self._close_hour(self.hour, check=True)
        return threshold

    def _peak_fence(self) -> float:
        """Q3 + 3 x IQR of the peaks: an alarm up to here is the distribution's tail, usually a false positive, and is
        kept in the peaks and W so the threshold follows it smoothly; above it, the alarm is cut as an anomaly."""
        q1, q3 = np.percentile(self._peaks, [25, 75])
        return float(q3 + TUKEY_FAR_OUT * (q3 - q1))

    def judge_open_hour(self) -> None:
        """Stream end: judge the last partial hour as it stands (no recalibration)."""
        if self._t % self.hour:
            self._close_hour(self._t % self.hour, check=False)

    def _close_hour(self, n: int, check: bool) -> None:
        x = np.asarray(self._scores)[-n:]
        h = self._hour_stats(x, self._t - n, sum(list(self._alarms)[-n:]), self._current)
        self._hours.append(h)
        lo, hi = self._fences()
        if h["start"] < self._hold_end and not h["alarms"] and lo <= h["med"] <= hi and not self._open_suspect:
            self._hold_end = 0                     # the new level is confirmed: the model may learn it
        self.hour_held.append(h["start"] < self._hold_end)
        if check:
            if self._open_suspect and h["alarms"] == 0 and h["med"] <= hi:
                self._open_suspect = False         # the suspected stretch is over: back within normal, no alarm
            if len(self._hours) == self.per_day:
                n_alarm = int(np.sum(self._alarms))
                if n_alarm <= self.bound and not self._open_suspect:
                    self._remember_normal()
                if self._t - self._last_recal >= self.depth:
                    if n_alarm > self.bound:
                        self._too_low()
                    elif n_alarm == 0:
                        self._too_high()
            _, hi = self._fences()
        self.hour_spikes.append(bool(h["alarms"]) and (h["med"] > hi or self._open_suspect))

    def _remember_normal(self) -> None:
        hours = list(self._hours)
        if any(self._in_suspect(h["start"]) for h in hours):
            return
        self._normal = {"meds": [h["med"] for h in hours], "spread": float(np.nanmedian([h["spread"] for h in hours]))}

    def _in_suspect(self, step) -> bool:
        return any(a <= step < b for a, b in self._suspect)

    def _suspect_stretch(self, why: str, start=None) -> None:
        start = self._hours[0]["start"] if start is None else start
        if self._suspect and self._suspect[-1][1] >= start:
            self._suspect[-1][1] = self._t        # the same stretch goes on
        else:
            self._suspect.append([start, self._t])
            self.events.append((self._t, "suspected"))
            print(f"    [DSPOT-RECAL] step {self._t}: too low, suspected anomaly ({why}); not fitted")
        self._open_suspect = True

    # -- too low ------------------------------------------------------------
    def _too_low(self) -> None:
        hours = list(self._hours)
        raised = [h["med"] > h["thr"] for h in hours]            # the hour's level itself over the threshold
        signs = []
        if any(raised) and not all(raised):
            signs.append("level over the threshold in a burst")   # a burst, or a jump not held for a day yet
        elif all(raised):
            if self._steadiness([h["med"] for h in hours]) > self._steadiness(self._normal["meds"]):
                signs.append("raised level not constant")       # a decay or a ramp, not a new level
            if np.nanmedian([h["spread"] for h in hours]) > self._normal["spread"]:
                signs.append("raised and noisier than normal")  # rule 9
        elif np.median([h["med"] for h in hours]) > self._fences()[1]                 and np.nanmedian([h["spread"] for h in hours]) > self._normal["spread"]:
            signs.append("level above normal and noisier")          # rule 9, a shift that stays under the threshold
        if signs:
            self._suspect_stretch(", ".join(signs))
            return
        if not all(raised):
            return                                 # no shift: the tail already follows through the peaks
        excess = np.array([h["max"] - h["thr"] for h in hours if h["alarms"]])
        far_cut = np.inf
        if len(excess) >= 4:
            q1, q3 = np.percentile(excess, [25, 75])
            far_cut = q3 + TUKEY_FAR_OUT * (q3 - q1)
        mq1, mq3 = np.percentile([h["med"] for h in hours], [25, 75])
        burst = mq3 + TUKEY_FAR_OUT * (mq3 - mq1)                 # hours far above the rest of the day (case c)
        far = [bool(h["alarms"]) and (h["max"] - h["thr"] > far_cut or h["med"] > burst) for h in hours]
        for h, f in zip(hours, far):
            if f:
                self._suspect.append([h["start"], h["start"] + self.hour])
        day = np.asarray(self._scores)
        kept = np.concatenate([day[i * self.hour:(i + 1) * self.hour] for i, f in enumerate(far) if not f])
        steps = np.concatenate([np.arange(h["start"], h["start"] + self.hour) for h, f in zip(hours, far) if not f])
        self._refit_on(kept, steps, "too_low", dropped=sum(far))

    # -- too high -----------------------------------------------------------
    def _too_high(self) -> None:
        day = np.asarray(self._scores)
        cap = self._limit(day)
        if self.threshold_now <= cap:
            self._last_recal = self._t             # already inside the day's range: look again after another day
            return
        # 1. peaks that came from a suspected stretch are not this data's tail
        keep = [i for i, s in enumerate(self._peak_steps) if not self._in_suspect(s)]
        if len(keep) < len(self._peaks) and len(keep) >= 10:
            peaks = [self._peaks[i] for i in keep]
            g, s = fit_gpd(np.asarray(peaks))
            q = gpd_quantile(self.init_threshold, g, s, n=self._n, n_peaks=len(peaks), risk=self.risk)
            new = q + float(np.mean(self._window))
            if float(np.quantile(day, 1 - self.bound / len(day))) <= new <= cap and new < self.threshold_now:
                self._apply(self._window, peaks, [self._peak_steps[i] for i in keep], self.init_threshold, self._n, q,
                            "too_high", f"suspected peaks dropped {len(self._peaks) - len(keep)}", held=False)
                return
        steps = np.arange(self._t - len(day), self._t)
        self._refit_on(day, steps, "too_high", dropped=0)

    # -- refits -------------------------------------------------------------
    def _refit_on(self, kept, steps, why: str, dropped: int) -> None:
        """Fit DSPOT on `kept` alone (t, GPD and W): the old peaks describe an older level."""
        kept = window = np.asarray(kept, dtype=np.float64)
        # floor: a refit under the kept day's (1 - bound / day) quantile would leave that day itself too low
        cap, floor = self._limit(kept), float(np.quantile(kept, 1 - self.bound / len(kept)))
        path = "newest_day"
        relative = kept - float(np.mean(kept))
        t = float(np.sort(relative)[int(self.init_quantile * len(relative))])
        above = relative > t
        peaks, peak_steps, n = list(relative[above] - t), list(np.asarray(steps)[above]), len(relative)
        if len(peaks) < 10:
            self.events.append((self._t, "skipped"))
            self._last_recal = self._t
            print(f"    [DSPOT-RECAL] step {self._t}: {why}; only {len(peaks)} peaks, recalibration skipped")
            return
        g, s = fit_gpd(np.asarray(peaks))
        q = gpd_quantile(t, g, s, n=n, n_peaks=len(peaks), risk=self.risk)
        new = q + float(np.mean(window[-self.depth:]))
        if not floor <= new <= cap or (why == "too_high" and new >= self.threshold_now)                 or (why == "too_low" and new <= self.threshold_now):
            self.events.append((self._t, "refused_range"))
            self._last_recal = self._t
            print(f"    [DSPOT-RECAL] step {self._t}: {why}; refit {new:.4f} outside [{floor:.4f}, {cap:.4f}] "
                  f"or the wrong way, kept")
            return
        self._apply(window, peaks, peak_steps, t, n, q, why, path, held=True)
        self.hours_dropped.append(dropped)
        if why == "too_low":   # the fitted hours are the memory of normal now
            hours = [self._hour_stats(kept[i:i + self.hour], 0) for i in range(0, len(kept) - self.hour + 1, self.hour)]
            self._normal = {"meds": [h["med"] for h in hours],
                            "spread": float(np.nanmedian([h["spread"] for h in hours]))}

    def _apply(self, window, peaks, peak_steps, t, n, q, why: str, path: str, held: bool) -> None:
        self._set_window(np.asarray(window)[-self.depth:])
        self.init_threshold, self._peaks, self._peak_steps, self._n = t, list(peaks), list(peak_steps), n
        self.extreme_quantile = q
        self._last_recal = self._t
        if held:
            self._hold_end = self._t + self.depth   # the model does not learn the new level until an hour confirms it
        self.events.append((self._t, why))
        self.path.append(path)
        print(f"    [DSPOT-RECAL] step {self._t}: {why}; {path} -> threshold {self.threshold_now:.4f}")
