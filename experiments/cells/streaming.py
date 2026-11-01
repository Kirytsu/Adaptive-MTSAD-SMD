"""
Streaming cells S2, S3 and S4 — one loop, two switches.

    tta_manager   policies   cell
    -----------   --------   ------------------------------------------------------
    given         None       S2: weights adapt, thresholds are static and applied
                             post-hoc by the runner (as in S1).
    None          given      S3: weights frozen, a streaming threshold policy
                             predicts per window.
    given         given      S4-gate: both. The streaming policy's own prediction
                             decides which points the update trusts, where S2 uses
                             the frozen `tau`.

Per batch and per detector the order is fixed: observe, score, predict, adapt. S1 is
not a streaming cell and stays in `s1_offline.py`.

References:
  Kim et al., "When Model Meets New Normals", AAAI 2024 (M2N2) for the adaptation.
  Siffer et al., "Anomaly Detection in Streams with Extreme Value Theory", KDD 2017
  (DSPOT) for the streaming threshold.
"""
import copy
import time

import numpy as np

from experiments.cells.result import CellResult, Scenario
from tsad.data import sliding_windows
from tsad.evaluation import cap_scores
from tsad.detectors.registry import detector_input


class _UpdateStats:
    """What one detector's adaptation did over the stream: time, how many points it
    chose to update on, how many of those were anomalous, and how many of the stream's
    anomalies it let the model learn from."""

    def __init__(self):
        self.elapsed_s = 0.0
        self.selected = 0
        self.seen = 0
        self.contaminated = 0
        self.anomalous = 0

    def add(self, update_result, batch_labels: np.ndarray) -> None:
        self.elapsed_s += update_result.elapsed_s
        self.selected += int(update_result.selected_count)
        self.seen += int(update_result.total_count)
        # Every anomaly in the batch, counted in the unit `total_count` counts in: one per
        # window when the strategy judges windows, one per time step otherwise.
        everything = np.asarray(batch_labels) == 1
        if everything.ndim == 2 and len(everything) == update_result.total_count:
            everything = everything.any(axis=1)
        if update_result.total_count > 0:
            self.anomalous += int(np.sum(everything))
        if update_result.selected_count > 0:
            mask = np.asarray(update_result.update_mask, dtype=bool)
            labels = np.asarray(batch_labels) == 1
            if mask.ndim == 1 and labels.ndim == 2 and len(mask) == len(labels):
                labels = labels.any(axis=1)      # a per-window mask: a window is anomalous if any step is
            if mask.shape != labels.shape:
                raise ValueError(f"update mask {mask.shape} does not line up with labels {labels.shape}")
            self.contaminated += int(np.sum(labels[mask]))

    @property
    def contamination(self) -> float:
        """Share of the selected updates that were anomalous (a log line only; the CSV column is `Anomalies_Trained_On`)."""
        return self.contaminated / self.selected if self.selected > 0 else 0.0

    @property
    def anomalies_admitted(self) -> float:
        """Share of the stream's anomalies the model was updated on."""
        return self.contaminated / self.anomalous if self.anomalous > 0 else 0.0

    @property
    def update_ratio(self) -> float:
        return self.selected / self.seen if self.seen > 0 else 0.0


def _level_ratio(policy, start) -> float:
    """Current drift level / start level of the gating policy's DSPOT window (a recalibration's jump in level does not
    count, `drift_level`); 1 for a policy without a level or one that is not positive and finite."""
    now = getattr(policy, "drift_level", None)
    if any(v is None or not np.isfinite(v) or v <= 0 for v in (start, now)):
        return 1.0
    return now / start


class _HourHold:
    """Windows of an S4-gate stream whose hour the threshold policy has not judged yet (`dspot_recal`).

    Each window is one policy step. A window leaves once its hour is complete, with its mask cleared if the policy
    flagged that hour a spike or held it (the day after a shift or a recovery); the rest stay for a later batch."""

    def __init__(self):
        self.rows = None    # (x, point scores, mask, labels, step) of the waiting windows
        self.n = 0

    def push(self, batch, policy, stale=()) -> list:
        x, point_scores, mask, labels = batch
        step = np.arange(self.n, self.n + len(x))
        self.n += len(x)
        new = (x, point_scores, mask, labels, step)
        self.rows = new if self.rows is None else tuple(np.concatenate(pair) for pair in zip(self.rows, new))
        return self.release(policy, stale)

    def release(self, policy, stale=()) -> list:
        """The windows of judged hours. A spike or held hour is not learned; a `stale` hour always is, alarms included:
        the frozen model does not see what the adapted one alarms on, so the model is behind the data and only learning
        can bring it back (1-6, 2026-10-31: after the anomaly every window alarmed, nothing was learned, the scores
        stayed up and the threshold was fitted to them)."""
        if self.rows is None:
            return []
        x, point_scores, mask, labels, step = self.rows
        hour = step // policy.hour
        ready = hour < len(policy.hour_spikes)
        if not ready.any():
            return []
        self.rows = None if ready.all() else tuple(a[~ready] for a in self.rows)
        spike = (np.asarray(policy.hour_spikes) | np.asarray(policy.hour_held))[hour[ready]]
        behind = np.array([h < len(stale) and stale[h] for h in hour[ready]], dtype=bool)
        return [(x[ready], point_scores[ready], (mask[ready] & ~spike[:, None]) | behind[:, None], labels[ready])]


class _ScoreCheck:
    """S4-gate behind `dspot_recal`: adaptation should bring the scores down, never far up and stay there (the user,
    2026-10-31: "if it looks like new normal then expect the weight and score to come down not the vice versa"). A
    frozen copy of the detector, the S3 model, scores every window. Each hour (`policy.hour` windows) the adapted median
    is compared with Tukey's far-out fence of the frozen scores on the same windows (Q3 + 3 x IQR), on every window, so
    an hour the gate rejected whole is judged too. High for a while is a transition: only a run of failing hours a day
    long whose newer half has not fallen below the lower quartile of its older half is wrong. Then the detector goes back to the checkpoint, its
    momentum is cleared, and learning waits until an hour passes, at most `depth` windows. Weights become the checkpoint
    only after a whole later hour passed, since the hour just judged was scored by older weights."""

    def __init__(self, detector, frozen, hour: int, depth: int):
        self.frozen, self.hour, self.depth = frozen, int(hour), int(depth)
        self.state = self.pending = detector.adapted_state()
        self.n, self.pause_until, self.rollbacks, self.stale = 0, 0, [], []
        self._adapted, self._frozen, self._failing = [], [], []

    @property
    def paused(self) -> bool:
        return self.n < self.pause_until

    def observe(self, detector, manager, x, adapted, normal) -> None:
        frozen = cap_scores(self.frozen.score(x)[0])
        per_window = lambda v: np.asarray(v, dtype=np.float64).reshape(len(x), -1).mean(axis=1)
        for a, f in zip(per_window(adapted), per_window(frozen)):
            self._adapted.append(float(a))
            self._frozen.append(float(f))
            self.n += 1
            if self.n % self.hour == 0:
                self._judge(detector, manager)

    def _judge(self, detector, manager) -> None:
        adapted, frozen = self._adapted, self._frozen
        self._adapted, self._frozen = [], []
        q1, q3 = np.percentile(frozen, [25, 75])
        median = float(np.median(adapted))
        self.stale.append(median > q3 + 3.0 * (q3 - q1))
        if median <= q3 + 3.0 * (q3 - q1):
            self._failing, self.pause_until = [], 0
            self.state, self.pending = self.pending, detector.adapted_state()
            return
        if self.paused:
            return
        self._failing.append(median)
        half = len(self._failing) // 2
        if len(self._failing) * self.hour >= self.depth \
                and np.median(self._failing[half:]) >= np.percentile(self._failing[:half], 25):
            detector.load_adapted_state(self.state)
            manager.forget_momentum(detector)
            self.pending = self.state
            self.pause_until = self.n + self.depth
            self.rollbacks.append(self.n)
            self._failing = []


def run_streaming(
    detectors,
    views: dict,
    scores: dict,
    train_s: dict,
    alignments: dict,
    batch_size: int,
    tta_manager=None,
    policies: dict = None,
    gate_policies: dict = None,
) ->list[CellResult]:
    """
    Stream the test windows through every detector once, in batches of `batch_size`.

    Parameters
    ----------
    scores : dict
        Model name -> the scores the runner computed offline (`["train"]` is carried
        into the result).
    train_s : dict
        Model name -> the fit time the runner measured, carried into the result.
    alignments : dict
        Model name -> its `PointAlignment`; a streaming policy is fed `rows` of each batch,
        one score per evaluated row in time order.
    tta_manager : TTAManager or None
        None switches adaptation off (S3).
    policies : dict or None
        Model name -> the streaming `ThresholdPolicy` the runner calibrated for it.
        None switches the streaming threshold off (S2).
    gate_policies : dict or None
        S4-gate only: a second set of policies whose decisions, instead of `policies`', gate the
        update; `policies` still makes the reported predictions. None: `policies` does both.
    """
    if policies is not None and not policies:
        raise ValueError("A streaming threshold needs a calibrated policy per model.")
    if tta_manager is None and policies is None:
        raise ValueError("A streaming cell adapts, thresholds, or both; this one does neither.")

    n_windows = len(views["y_test"])
    batch_size = max(1, int(batch_size))
    window = views["meta"]["window"]

    method_tag = tta_manager.method.upper() if tta_manager is not None else None
    dyn_method = next(iter(policies.values())).name if policies is not None else None
    if tta_manager is not None and policies is not None:
        tag = "S4"
        scenario = Scenario.S4_GATE
        scenario_name = f"S4-GATE+DYN_{dyn_method.upper()}+{method_tag}"
    elif tta_manager is not None:
        tag, scenario, scenario_name = "S2", Scenario.S2, f"S2+{method_tag}"
    else:
        tag, scenario, scenario_name = "S3", Scenario.S3, f"S3+DYN_{dyn_method.upper()}"

    names = [e.model_name for e in detectors]
    streaming_scores = {n: [] for n in names}
    streaming_dims = {n: [] for n in names}
    streaming_preds = {n: [] for n in names}
    streaming_ths = {n: [] for n in names}
    stats = {n: _UpdateStats() for n in names}
    infer_ms = {n: 0.0 for n in names}
    n_capped = {n: 0 for n in names}

    print(
        f"  [{tag}] Streaming {n_windows} windows | batch={batch_size} | "
        f"TTA={method_tag or 'disabled'}"
        + (f" | dyn_method={dyn_method}" if dyn_method else "")
    )

    # The raw point labels windowed like the inputs, shaped like the point scores, for the
    # contamination diagnostic: a window the strategy trusted counts every position of it.
    window_labels = (
        sliding_windows(views["y_test_raw"].reshape(-1, 1), window, views["meta"]["stride"])[:, :, 0]
        if tta_manager is not None else None
    )

    # The frozen copies are taken before `prepare`, which attaches CANDI's side-networks: they score as the S3 model.
    gating = gate_policies or policies
    frozen = {}
    if tta_manager is not None and policies is not None:
        frozen = {e.model_name: copy.deepcopy(e) for e in detectors if hasattr(gating[e.model_name], "hour_spikes")}
    if tta_manager is not None:
        for detector in detectors:
            tta_manager.prepare(detector)

    # `dspot_recal` judges whole hours, so its S4-gate windows wait in a hold until their hour is judged; a spike hour is
    # not learned from. Any other policy (and a second gate policy) updates on each batch as it arrives.
    hold, check = {}, {}
    if tta_manager is not None and policies is not None:
        hold = {n: _HourHold() for n in names if hasattr(gating[n], "hour_spikes")}
        check = {e.model_name: _ScoreCheck(e, frozen[e.model_name], gating[e.model_name].hour,
                                           gating[e.model_name].depth) for e in detectors if e.model_name in frozen}

    # `tta.clip_scale == "level"`: each update's gradient-norm limit is scaled by the gating policy's normal level when the
    # update runs over its level at calibration.
    level_start = ({n: getattr(gating[n], "drift_level", None) for n in names}
                   if tta_manager is not None and policies is not None and tta_manager.tta.clip_scale == "level" else {})

    def learn(detector, batches):
        """Gate the trend, then the update, on each (windows, point scores, mask, labels) it is given. A rejected window
        moves neither."""
        for x, point_scores, mask, labels in batches:
            if detector.model_name in check and check[detector.model_name].paused:
                mask = np.zeros_like(mask)              # rolled back: no learning until an hour passes
            if tta_manager.detrend_gated:
                mask = tta_manager.gate(detector, point_scores, mask)
                detector.observe(x, mask)
            name = detector.model_name
            scale = {"clip_factor": _level_ratio(gating[name], level_start[name])} if name in level_start else {}
            update_result = tta_manager.update(detector, x, point_scores, external_mask=mask, **scale)
            if update_result is not None:
                stats[detector.model_name].add(update_result, labels)

    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        batch_labels = window_labels[start:end] if tta_manager is not None else None

        for detector in detectors:
            name = detector.model_name
            input_x = detector_input(detector, views, "test")[start:end]

            # The trend estimate sees the batch before the model does, as in
            # `reference/M2N2/Exp/MLP.py:196`. Detrending is part of M2N2's adaptation, so
            # a cell that does not adapt (S3) never feeds it: its trend stays zero and the
            # detector scores exactly as it does offline. Under `tta.protocol="candi"` the batch
            # is scored first and observed just before its update (`predictor.py:78-84`).
            gated_trend = tta_manager is not None and tta_manager.detrend_gated
            if tta_manager is not None and not tta_manager.observe_after_score and not gated_trend:
                detector.observe(input_x)

            t0 = time.perf_counter()
            batch_scores, batch_dims = detector.score(input_x)
            infer_ms[name] += (time.perf_counter() - t0) * 1000
            # Capped before the policy, the gate and the reported scores read it.
            n_capped[name] += int(np.sum(~np.isfinite(batch_scores)))
            batch_scores = cap_scores(batch_scores)

            streaming_scores[name].append(batch_scores)
            if batch_dims is not None:
                streaming_dims[name].append(batch_dims)

            batch_preds = gate_preds = None
            if policies is not None:
                batch_preds, batch_th_trace = policies[name].predict(
                    alignments[name].rows(batch_scores))
                streaming_preds[name].append(batch_preds)
                streaming_ths[name].append(batch_th_trace)
                gate_preds = batch_preds
                if gate_policies is not None:
                    gate_preds, _ = gate_policies[name].predict(alignments[name].rows(batch_scores))

            if tta_manager is None:
                continue

            # The strategy gates per timestep, so it is given the per-timestep scores; a
            # window with one bad timestep still contributes its clean ones. Without a
            # streaming policy (S2) no mask is passed and the strategy falls back to its
            # own frozen `tau`. With one (S4-gate) the streaming prediction is passed as
            # an explicit mask; a decision per window covers every timestep under it, which
            # is what a window-level threshold claims, and tiled timestep decisions keep theirs.
            external_mask = None
            if policies is not None:
                normal = (np.asarray(gate_preds).reshape(-1) == 0)
                external_mask = np.broadcast_to(
                    normal.reshape(len(input_x), -1), (len(input_x), window)).copy()
            if gated_trend:
                point_scores = cap_scores(detector.point_scores(input_x))
            else:
                if tta_manager.observe_after_score:
                    detector.observe(input_x)
                point_scores = cap_scores(detector.point_scores(input_x))
            batch = (input_x, point_scores, external_mask, batch_labels)
            if name in hold and np.size(gate_preds) != len(input_x):
                raise ValueError("the hour gate needs one policy step per window")
            if name in check:
                check[name].observe(detector, tta_manager, input_x, batch_scores, np.asarray(gate_preds).reshape(-1) == 0)
            learn(detector, hold[name].push(batch, gating[name], check[name].stale) if name in hold else [batch])

    for name, held in hold.items():   # the stream's last, partial hour is judged as it stands
        gating[name].judge_open_hour()
        learn(next(d for d in detectors if d.model_name == name), held.release(gating[name], check[name].stale))
        spikes = gating[name].hour_spikes
        print(f"    [{name}] {sum(spikes)} of {len(spikes)} hours were spikes, {sum(gating[name].hour_held)} held after "
              f"a recalibration (not learned)")
    for name, c in check.items():
        print(f"    [{name}] score check: {len(c.rollbacks)} rollback(s)" + (f" at window {c.rollbacks}" if c.rollbacks else ""))

    results = []
    for detector in detectors:
        name = detector.model_name
        model_stats = stats[name]

        final_scores = (np.concatenate(streaming_scores[name], axis=0)
                        if streaming_scores[name] else np.zeros(0))
        final_dims = (np.concatenate(streaming_dims[name], axis=0)
                      if streaming_dims[name] else None)

        # Without a policy the threshold is static and applied post-hoc, so no prediction.
        final_preds = final_ths = None
        line = f"  - [{name}] {tag}"
        if tta_manager is not None:
            line += (f" Update_Ratio={model_stats.update_ratio:.2%}"
                     f" | Contamination={model_stats.contamination:.2%}"
                      f" | Anomalies_Trained_On={model_stats.anomalies_admitted:.2%}")
        if policies is not None:
            final_ths = np.concatenate(streaming_ths[name])
            final_preds = policies[name].finalize(
                final_scores, np.concatenate(streaming_preds[name])
            )
            line += (f"{' |' if tta_manager is not None else ''}"
                     f" DynTh Mean={np.mean(final_ths):.4f} | Flag Rate={np.mean(final_preds):.2%}")
        print(line)
        if n_capped[name]:
            print(f"    [WARN] {n_capped[name]} non-finite scores were capped (`cap_scores`).")

        if tta_manager is not None:
            note = tta_manager.summary(detector)
            if note:
                print(f"    [{method_tag}] {note}")

        results.append(CellResult(
            scenario=scenario,
            label=scenario_name,
            model_name=name,
            anomaly_score_train=scores[name]["train"],
            anomaly_score_test=final_scores,
            anomaly_score_dim=final_dims,
            train_s=train_s[name],
            update_s=model_stats.elapsed_s,
            infer_ms=infer_ms[name],
            anomalies_trained_on=model_stats.anomalies_admitted,
            update_ratio=model_stats.update_ratio,
            prediction_dyn=final_preds,
            threshold_trace=final_ths,
        ))

    return results
