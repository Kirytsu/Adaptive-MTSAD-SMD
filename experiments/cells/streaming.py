"""
Streaming cells S2, S3 and S4 — one loop, two switches.

    tta_manager   policies   cell
    -----------   --------   ------------------------------------------------------
    given         None       S2: weights adapt, thresholds are static and applied
                             post-hoc by the runner (as in S1).
    None          given      S3: weights frozen, a streaming threshold policy
                             predicts per window.
    given         given      S4: both. `gate` picks what decides which points the
                             update trusts: "frozen" is S4-pred (the same frozen
                             `tau` S2 gates on), "dynamic" is S4-gate (the streaming
                             policy's own prediction); never both, so the scenario
                             name can say which one truthfully
                             (`2026-09-21-claim-is-the-threshold-by-adaptation-grid`).

Per batch and per detector the order is fixed: observe, score, predict, adapt. S1 is
not a streaming cell and stays in `s1_offline.py`.

References:
  Kim et al., "When Model Meets New Normals", AAAI 2024 (M2N2) for the adaptation.
  Siffer et al., "Anomaly Detection in Streams with Extreme Value Theory", KDD 2017
  (DSPOT) for the streaming threshold.
"""
import time

import numpy as np

from experiments.cells.result import CellResult, Scenario
from tsad.detectors.base import ScoreResolution
from tsad.evaluation import cap_scores
from tsad.detectors.registry import detector_input


class _UpdateStats:
    """What one detector's adaptation did over the stream: time, how many points it
    chose to update on, and how many of those were truly anomalous."""

    def __init__(self):
        self.elapsed_s = 0.0
        self.selected = 0
        self.seen = 0
        self.contaminated = 0

    def add(self, update_result, batch_labels: np.ndarray) -> None:
        self.elapsed_s += update_result.elapsed_s
        self.selected += int(update_result.selected_count)
        self.seen += int(update_result.total_count)
        if update_result.selected_count > 0:
            bl = batch_labels.ravel()
            sm = update_result.update_mask.ravel()
            n_common = min(len(bl), len(sm))
            self.contaminated += int(np.sum(bl[:n_common][sm[:n_common]] == 1))

    @property
    def contamination(self) -> float:
        return self.contaminated / self.selected if self.selected > 0 else 0.0

    @property
    def update_ratio(self) -> float:
        return self.selected / self.seen if self.seen > 0 else 0.0


def run_streaming(
    executors,
    views: dict,
    scores: dict,
    train_s: dict,
    batch_size: int,
    tta_manager=None,
    policies: dict = None,
    gate: str = "frozen",
) -> list[CellResult]:
    """
    Stream the test windows through every detector once, in batches of `batch_size`.

    Parameters
    ----------
    scores : dict
        Model name -> the scores the runner computed offline (`["train"]` is carried
        into the result).
    train_s : dict
        Model name -> the fit time the runner measured, carried into the result.
    tta_manager : TTAManager or None
        None switches adaptation off (S3).
    policies : dict or None
        Model name -> the streaming `ThresholdPolicy` the runner calibrated for it.
        None switches the streaming threshold off (S2).
    gate : "frozen" | "dynamic"
        Only meaningful with both switches on (S4); see the module docstring.
    """
    if gate not in ("frozen", "dynamic"):
        raise ValueError(f"gate must be 'frozen' or 'dynamic', got {gate!r}.")
    if policies is not None and not policies:
        raise ValueError("A streaming threshold needs a calibrated policy per model.")
    if tta_manager is None and policies is None:
        raise ValueError("A streaming cell adapts, thresholds, or both; this one does neither.")
    if gate == "dynamic" and (tta_manager is None or policies is None):
        raise ValueError("The dynamic gate is the streaming threshold gating the update; "
                         "it needs both a policy and a TTA manager.")

    n_windows = len(views["y_test"])
    batch_size = max(1, int(batch_size))
    window = views["meta"]["window"]

    method_tag = tta_manager.method.upper() if tta_manager is not None else None
    dyn_method = next(iter(policies.values())).name if policies is not None else None
    if tta_manager is not None and policies is not None:
        tag = "S4"
        scenario = Scenario.S4_GATE if gate == "dynamic" else Scenario.S4_PRED
        scenario_name = f"S4-{'GATE' if gate == 'dynamic' else 'PRED'}+DYN_{dyn_method.upper()}+{method_tag}"
    elif tta_manager is not None:
        tag, scenario, scenario_name = "S2", Scenario.S2, f"S2+{method_tag}"
    else:
        tag, scenario, scenario_name = "S3", Scenario.S3, f"S3+DYN_{dyn_method.upper()}"

    names = [e.model_name for e in executors]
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

    y_test = views["y_test"]
    y_point = views["y_test_point"] if tta_manager is not None else None

    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        batch_labels = None
        if tta_manager is not None:
            # Point labels for the same span, shaped like the point scores. `y_point` is
            # only ever built when test windows tile the series (`Preprocessor.process`);
            # a `window_native` detector (CANDI's own protocol, overlapping test windows)
            # has no point-level labels to slice, so this diagnostic falls back to the
            # window-level "any" labels every stride has (`views["y_test"]`) —
            # contamination is reported per window rather than per timestep, which is
            # what CANDI reports too.
            batch_labels = (
                y_point[start * window:end * window].reshape(end - start, window)
                if len(y_point) else y_test[start:end].reshape(end - start, 1)
            )

        for executor in executors:
            name = executor.model_name
            input_x = detector_input(executor, views, "test")[start:end]

            # The trend estimate sees the batch before the model does, as in
            # `reference/M2N2/Exp/MLP.py:196`.
            executor.observe(input_x)

            t0 = time.perf_counter()
            batch_scores, batch_dims = executor.score(input_x)
            infer_ms[name] += (time.perf_counter() - t0) * 1000
            # Capped before the policy, the gate and the reported scores read it.
            n_capped[name] += int(np.sum(~np.isfinite(batch_scores)))
            batch_scores = cap_scores(batch_scores)

            streaming_scores[name].append(batch_scores)
            if batch_dims is not None:
                streaming_dims[name].append(batch_dims)

            batch_preds = None
            if policies is not None:
                batch_preds, batch_th_trace = policies[name].predict(batch_scores)
                streaming_preds[name].append(batch_preds)
                streaming_ths[name].append(batch_th_trace)

            if tta_manager is None:
                continue

            # The strategy gates per timestep, so it is given the per-timestep scores; a
            # window with one bad timestep still contributes its clean ones. With the
            # frozen gate no mask is passed and the strategy falls back to its own frozen
            # `tau` — the exact call S2 makes. With the dynamic gate the streaming
            # prediction is passed as an explicit mask; the window-level decision covers
            # every timestep under it, which is what a window-level threshold claims.
            external_mask = None
            if gate == "dynamic":
                normal = (np.asarray(batch_preds).reshape(-1) == 0)
                external_mask = (normal.reshape(len(input_x), window)
                                 if executor.score_resolution == ScoreResolution.TIMESTEP
                                 else np.repeat(normal[:, None], window, axis=1))
            update_result = tta_manager.update(
                executor, input_x, cap_scores(executor.point_scores(input_x)), external_mask=external_mask
            )
            if update_result is not None:
                stats[name].add(update_result, batch_labels)

    results = []
    for executor in executors:
        name = executor.model_name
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
                     f" | TTA_Contamination={model_stats.contamination:.2%}")
        if policies is not None:
            final_ths = np.concatenate(streaming_ths[name])
            final_preds = policies[name].finalize(
                final_scores, np.concatenate(streaming_preds[name])
            )
            line += (f"{' |' if tta_manager is not None else ''}"
                     f" DynTh Mean={np.mean(final_ths):.4f} | Anom Rate={np.mean(final_preds):.2%}")
        print(line)
        if n_capped[name]:
            print(f"    [WARN] {n_capped[name]} non-finite scores were capped (`cap_scores`).")

        if tta_manager is not None:
            note = tta_manager.summary(executor)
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
            tta_contamination=model_stats.contamination,
            update_ratio=model_stats.update_ratio,
            prediction_dyn=final_preds,
            threshold_trace=final_ths,
        ))

    return results
