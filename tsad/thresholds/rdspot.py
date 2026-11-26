"""DSPOT with recalibration: plain DSPOT (`dspot.py`) plus an hourly CUSUM and two refit triggers.
This project's own addition, not Siffer's.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np

from tsad.config import ThresholdConfig

from .dspot import DspotPolicy
from .gpd import back_mean, fit_gpd, gpd_quantile


TUKEY_FAR_OUT = 3.0   # Tukey 1977: beyond Q3 + 3 x IQR is "far out"
HAMPEL_K = 3.0        # Hampel identifier: beyond median + 3 x MAD is an outlier (Leys et al. 2013)


def far_out(x) -> float:
    """Tukey's far-out fence, Q3 + 3 x IQR, for the cuts on many values (the GPD peaks, the hours of a day). These are
    right-skewed tails; a symmetric median + 3 x MAD cut would land inside the normal tail."""
    q1, q3 = np.percentile(np.asarray(x, dtype=np.float64), [25, 75])
    return float(q3 + TUKEY_FAR_OUT * (q3 - q1))


def normal_peak(peaks) -> float:
    """The highest of the daily peaks once those above median + 3 x MAD (scaled by 1.4826) are dropped: one day whose
    peak is far out of the others (an event the first fit absorbed) does not set the normal range. With 3 to 7 daily
    peaks the IQR is stretched by that outlier itself; the MAD is not."""
    peaks = np.asarray(peaks, dtype=np.float64)
    med = float(np.median(peaks))
    mad = 1.4826 * float(np.median(np.abs(peaks - med)))
    return float(peaks[peaks <= med + HAMPEL_K * mad].max())


class RDspotPolicy(DspotPolicy):
    """DSPOT that recalibrates itself when the stream shows its false-alarm promise is broken.
    This project's own addition, not Siffer's. DSPOT promises alarms at `risk`; the
    policy corrects the threshold only on evidence that the promise no longer holds, by the size of the error. It has no
    anomaly signs and no suspected stretches.

    Small error, every hour: the threshold is mean(W) + q * exp(s), with s a one-sided CUSUM (Page 1954) of the hours
    holding a near alarm,
        s = max(0, s + `rdspot_eta` * (near alarm in the hour - p))
    p is the validation's share of alarm hours under the first fit: an allowance, not a target, so a quiet machine is
    never pushed to alarm and s = 0 is plain DSPOT. Near: an excess up to the peaks' far-out fence (Q3 + 3 x IQR), since
    far-out alarms say nothing about the threshold. A fit sets s back to 0.

    Big error: two triggers, checked at every completed hour of `rdspot_hour` steps on the last day of `dspot_depth`
    steps, once a day has passed since the last recalibration.
    - Too low: every hour's median in the last day over the threshold: the level itself moved past it. A burst raises
      only some hours. Refit on the newest day alone (t, GPD and W), since the old peaks describe the old level, after
      dropping the alarm hours far out among the day's (peak excess or median past Q3 + 3 x IQR of the day's hours). Fewer
      than 10 peaks: skipped. (No binomial bound on alarm hours: it would assume independent hours, and
      every hour raised already means every hour alarmed.)
    - Too high: no alarm in the last day, the day's median under the median of the 7 days before (moved down), and the
      threshold above the normal range: the highest daily peak of the last 7 days (the day's own included) once the
      peaks above median + 3 x MAD of the others are dropped, + 3 x the day's IQR. A threshold a recent day's normal peak reached is
      still in range; one day whose peak is far out (an event the first fit absorbed) does not set the range. The
      refit is on the newest day alone, as for too low.

    A refit is DSPOT again, so its result is not range-checked (a floor and cap never refused a refit on the 28 SMD
    machines). Only the direction is: too low only raises the threshold,
    too high only lowers it; otherwise nothing is changed ("refused").
    """

    name = "rdspot"

    def __init__(self, cfg: ThresholdConfig):
        super().__init__(cfg)
        self.hour = int(cfg.rdspot_hour)
        self.eta = cfg.rdspot_eta
        self.per_day = max(1, self.depth // self.hour)
        self.week = int(cfg.peak_fence_days)
        # (step, outcome, trigger): outcome "applied", "refused" or "skipped"; trigger "too_low" or "too_high"
        self.events: list[tuple[int, str, str]] = []
        self._t = 0
        self._last_recal = 0
        self._current = float("nan")
        self._scores: deque[float] = deque(maxlen=self.depth)
        self._alarms: deque[int] = deque(maxlen=self.depth)
        self._hours: deque[dict] = deque(maxlen=self.per_day)
        self._day_max: list[float] = []
        self._day_top = float("-inf")
        self._s = 0.0
        self._near_alarm = False
        self._alarm_share = 0.0
        self._week: deque[float] = deque()

    @property
    def recalibrations(self) -> int:
        """Refits applied; `recal_s` is the time of every attempt, the refused and skipped ones too."""
        return sum(outcome == "applied" for _, outcome, _ in self.events)

    @property
    def recal_counts(self) -> dict:
        """Every refit attempt counted by outcome and trigger: applied, refused (moved the threshold the wrong way) and
        skipped (fewer than 10 peaks on the day), each for too low (raises) and too high (lowers)."""
        return {f"{outcome}_{why}": sum(o == outcome and w == why for _, o, w in self.events)
                for outcome in ("applied", "refused", "skipped") for why in ("too_low", "too_high")}

    @property
    def threshold_now(self) -> float:
        return self.extreme_quantile * float(np.exp(self._s)) + float(np.mean(self._window))

    # -- calibration ------------------------------------------------------
    def calibrate(self, val_scores, test_scores=None, test_labels=None) -> float:
        thr = super().calibrate(val_scores)
        val = np.asarray(val_scores, dtype=np.float64).ravel()
        d = self.depth
        relative = val[d:] - back_mean(val, d)[:-1]
        # p, the CUSUM's allowance: the validation's share of hours with an alarm under the first fit (rule of succession,
        # for a validation without any)
        n_hours = len(relative) // self.hour
        hit = sum((relative[i * self.hour:(i + 1) * self.hour] > self.extreme_quantile).any() for i in range(n_hours))
        self._alarm_share = (hit + 1) / (n_hours + 2)
        calm = val.copy()                          # a daily peak is the highest score that did not alarm, as on the stream
        calm[d:][relative > self.extreme_quantile] = -np.inf
        self._day_max = [float(calm[i:i + d].max()) for i in range(len(val) % d, len(val) - d + 1, d)]
        self._week = deque(val[-self.week * d:], maxlen=(self.week + 1) * d)
        return thr

    # -- the stream -------------------------------------------------------
    def update(self, score: float) -> float:
        score = float(score)
        drift = float(np.mean(self._window))
        top = self.extreme_quantile * float(np.exp(self._s))
        threshold = top + drift
        self._current = threshold
        relative = score - drift
        alarm = relative > top
        if alarm:
            if relative - self.init_threshold <= self._peak_fence():
                self._near_alarm = True
        else:
            self._day_top = max(self._day_top, score)
            if relative > self.init_threshold:
                self._peaks.append(relative - self.init_threshold)
                self._n += 1
                self.extreme_quantile = self._refit()
            else:
                self._n += 1
            self._window.append(score)
        self._scores.append(score)
        self._week.append(score)
        self._alarms.append(int(alarm))
        self._t += 1
        if self._t % self.hour == 0:
            self._s = max(0.0, self._s + self.eta * (self._near_alarm - self._alarm_share))
            self._near_alarm = False
            self._close_hour()
        return threshold

    def _peak_fence(self) -> float:
        """The peaks' far-out cut: an alarm up to here is the distribution's tail, which `s` may follow; above it, an anomaly."""
        return far_out(self._peaks)

    def _close_hour(self) -> None:
        x = np.asarray(self._scores)[-self.hour:]
        self._hours.append({"med": float(np.median(x)), "max": float(np.max(x)), "alarms": sum(list(self._alarms)[-self.hour:]),
                            "thr": self._current})
        if self._t % self.depth == 0:
            self._day_max.append(self._day_top)
            self._day_top = float("-inf")
        if len(self._hours) == self.per_day and self._t - self._last_recal >= self.depth:
            if not any(h["alarms"] for h in self._hours):
                self._too_high()
            else:
                self._too_low()

    def _refused(self, why: str) -> None:
        self.events.append((self._t, "refused", why))
        self._last_recal = self._t

    # -- too low ------------------------------------------------------------
    def _too_low(self) -> None:
        if not all(h["med"] > h["thr"] for h in self._hours):
            return                                 # the level itself did not move: `s` follows it
        # DSPOT's calibration takes every score, so hours far out among the day's are dropped first: an alarm hour whose
        # peak excess, or whose median, is past Q3 + 3 x IQR of the day's, so one spike does not set the
        # fitted tail
        hours = list(self._hours)
        excess = np.array([h["max"] - h["thr"] for h in hours if h["alarms"]])
        far_cut = np.inf
        if len(excess) >= 4:
            far_cut = far_out(excess)
        med_cut = far_out([h["med"] for h in hours])
        far = [bool(h["alarms"]) and (h["max"] - h["thr"] > far_cut or h["med"] > med_cut) for h in hours]
        scores = np.asarray(self._scores, dtype=np.float64)
        day = np.concatenate([scores[i * self.hour:(i + 1) * self.hour] for i, f in enumerate(far) if not f])
        self._refit_day(day, "too_low")

    # -- too high -----------------------------------------------------------
    def _too_high(self) -> None:
        day = np.asarray(self._scores)
        if np.median(day) >= np.median(np.asarray(self._week)[:-self.depth]):
            return                                 # a day that moved up, towards the threshold, does not say it is too high
        q1, q3 = np.percentile(day, [25, 75])
        cap = max(float(np.max(day)), normal_peak(self._day_max[-self.week:])) + TUKEY_FAR_OUT * float(q3 - q1)
        if self.threshold_now <= cap:
            return
        self._refit_day(day, "too_high")

    def _refit_day(self, day, why: str) -> None:
        """Refit DSPOT on `day` alone: t, the peaks and the window all come from it, because the stored peaks are
        excesses over an older level and would carry that level into the new threshold. A refit must move the
        threshold the way its trigger says (up for too low, down for too high), or it is refused."""
        t0 = time.perf_counter()
        try:
            self._refit_day_timed(day, why)
        finally:
            self.recal_s += time.perf_counter() - t0

    def _refit_day_timed(self, day, why: str) -> None:
        day = np.asarray(day, dtype=np.float64)
        relative = day - float(np.mean(day))
        t = float(np.sort(relative)[int(self.init_quantile * len(relative))])
        peaks = list(relative[relative > t] - t)
        if len(peaks) < 10:
            self.events.append((self._t, "skipped", why))
            self._last_recal = self._t
            return
        g, s = fit_gpd(np.asarray(peaks))
        q = gpd_quantile(t, g, s, n=len(relative), n_peaks=len(peaks), risk=self.risk)
        new = q + float(np.mean(day[-self.depth:]))
        if (why == "too_low" and new <= self.threshold_now) or (why == "too_high" and new >= self.threshold_now):
            return self._refused(why)
        self._apply(day, peaks, t, len(relative), q, why)

    def _apply(self, window, peaks, t, n, q, why: str) -> None:
        self._window = deque(np.asarray(window)[-self.depth:], maxlen=self.depth)
        self.init_threshold, self._peaks, self._n = t, list(peaks), n
        self.extreme_quantile = q
        self._s = 0.0
        self._last_recal = self._t
        self.events.append((self._t, "applied", why))
        print(f"    [R-DSPOT] step {self._t}: {why} -> threshold {self.threshold_now:.4f}")
