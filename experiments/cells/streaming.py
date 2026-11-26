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
import time

import numpy as np

from experiments.cells.result import CellResult, Scenario, StepClock, threshold_timing
from tsad.data import sliding_windows
from tsad.evaluation import cap_scores
from tsad.detectors.registry import detector_input
from tsad.utils.timing import sync, timed


class _UpdateStats:
    """What one detector's adaptation did over the stream: time, how many points it
    chose to update on, how many of those were anomalous, and how many of the stream's
    anomalies it let the model learn from."""

    def __init__(self):
        self.elapsed_s = 0.0
        self.update_s = []          # seconds of each update that ran (an unflushed buffer or an empty mask is none)
        self.selected = 0
        self.seen = 0
        self.contaminated = 0
        self.anomalous = 0

    def add(self, update_result, batch_labels: np.ndarray) -> None:
        self.elapsed_s += update_result.elapsed_s
        if update_result.elapsed_s > 0:
            self.update_s.append(update_result.elapsed_s)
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


def run_streaming(
    detectors,
    views: dict,
    scores: dict,
    timing: dict,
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
    timing : dict
        Model name -> the fit, validation and offline-inference times the runner measured, carried
        into the result; the cell overwrites the inference ones with its own and adds the TTA and threshold ones.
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
    infer_clock = {n: StepClock() for n in names}
    tta_clock = {n: StepClock() for n in names}
    threshold_clock = {n: StepClock() for n in names}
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

    if tta_manager is not None:
        for detector in detectors:
            tta_manager.prepare(detector)

    def learn(detector, batches):
        """Gate the trend, then the update, on each (windows, point scores, mask, labels) it is given. A rejected window
        moves neither."""
        for x, point_scores, mask, labels in batches:
            if tta_manager.detrend_gated:
                mask = tta_manager.gate(detector, point_scores, mask)
                detector.observe(x, mask)
            update_result = tta_manager.update(detector, x, point_scores, external_mask=mask)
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

            (batch_scores, batch_dims), score_s = timed(detector.score, input_x)
            # Capped before the policy, the gate and the reported scores read it.
            n_capped[name] += int(np.sum(~np.isfinite(batch_scores)))
            batch_scores = cap_scores(batch_scores)
            batch_rows = alignments[name].rows(batch_scores)
            infer_clock[name].add(score_s, len(batch_rows))

            streaming_scores[name].append(batch_scores)
            if batch_dims is not None:
                streaming_dims[name].append(batch_dims)

            batch_preds = gate_preds = None
            if policies is not None:
                t0 = time.perf_counter()
                batch_preds, batch_th_trace = policies[name].predict(batch_rows)
                threshold_clock[name].add(time.perf_counter() - t0, len(batch_rows))
                streaming_preds[name].append(batch_preds)
                streaming_ths[name].append(batch_th_trace)
                gate_preds = batch_preds
                if gate_policies is not None:
                    gate_preds, _ = gate_policies[name].predict(batch_rows)

            if tta_manager is None:
                continue

            # The strategy gates per timestep, so it is given the per-timestep scores; a
            # window with one bad timestep still contributes its clean ones. Without a
            # streaming policy (S2) no mask is passed and the strategy falls back to its
            # own frozen `tau`. With one (S4-gate) the streaming prediction is passed as
            # an explicit mask; a decision per window covers every timestep under it, which
            # is what a window-level threshold claims, and tiled timestep decisions keep theirs.
            # The adaptation's whole cost per batch: the gate mask, the per-timestep gate scores, the trend update and
            # the strategy's selection and steps (`stats.update_s` keeps the steps alone, one value per update).
            sync()
            adapt_t0 = time.perf_counter()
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
            learn(detector, [(input_x, point_scores, external_mask, batch_labels)])
            sync()
            tta_clock[name].add(time.perf_counter() - adapt_t0, len(batch_rows))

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
            line += (f" Update ratio={model_stats.update_ratio:.2%}"
                     f" | Contamination={model_stats.contamination:.2%}"
                      f" | Anomalies trained on={model_stats.anomalies_admitted:.2%}")
        if policies is not None:
            final_ths = np.concatenate(streaming_ths[name])
            final_preds = policies[name].finalize(
                final_scores, np.concatenate(streaming_preds[name])
            )
            line += (f"{' |' if tta_manager is not None else ''}"
                     f" Mean threshold={np.mean(final_ths):.4f} | Alarm rate={np.mean(final_preds):.2%}")
        print(line)
        if n_capped[name]:
            print(f"    [WARN] {n_capped[name]} non-finite scores were capped (`cap_scores`).")

        if tta_manager is not None:
            note = tta_manager.summary(detector)
            if note:
                print(f"    [{method_tag}] {note}")

        run_timing = {**timing[name],
                      "Inference time (ms/timestep)": infer_clock[name].mean * 1000,
                      "Inference time (ms/timestep) max": infer_clock[name].max * 1000}
        if tta_manager is not None:
            updates = model_stats.update_s
            run_timing.update({
                "TTA update time (ms/update)": float(np.mean(updates)) * 1000 if updates else float("nan"),
                "TTA update time (ms/update) max": max(updates) * 1000 if updates else float("nan"),
                "TTA time (ms/timestep)": tta_clock[name].mean * 1000,
                "TTA time (ms/timestep) max": tta_clock[name].max * 1000,
                "TTA updates": len(updates),
            })
        if policies is not None:
            run_timing = threshold_timing(run_timing, policies[name], threshold_clock[name])

        results.append(CellResult(
            scenario=scenario,
            label=scenario_name,
            model_name=name,
            anomaly_score_train=scores[name]["train"],
            anomaly_score_test=final_scores,
            anomaly_score_dim=final_dims,
            timing=run_timing,
            anomalies_trained_on=model_stats.anomalies_admitted,
            update_ratio=model_stats.update_ratio,
            prediction_dyn=final_preds,
            threshold_trace=final_ths,
            adaptation=({"stream": model_stats.seen, "stream_anomalous": model_stats.anomalous,
                         "updated": model_stats.selected, "updated_anomalous": model_stats.contaminated}
                        if tta_manager is not None else {}),
        ))

    return results
