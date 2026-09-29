"""
Scenario 4: Test-Time Adaptation + Dynamic Thresholding.

Combines S2's model weight updates with S3's per-window adaptive threshold.
Only applicable to deep learning models (is_adaptive=True).

Protocol:
1. Take the threshold policy the runner calibrated on the validation split.
2. For each test window:
   a. Score the window with the current model.
   b. Feed the score to the policy → get (prediction, threshold_t).
   c. Apply TTA update on predicted-normal windows (the streaming threshold gates).
3. Let the policy make its final pass over the stream (NDT prunes here).
4. Return per-window predictions AND per-window threshold trace.

Reference:
  - TTA: Kim et al., "When Model Meets New Normals: Test-time Adaptation for
    Unsupervised Time-series Anomaly Detection", AAAI 2024 (M2N2).
  - Dynamic Threshold: Siffer et al., "Anomaly Detection in Streams with
    Extreme Value Theory", KDD 2017 (DSPOT).
"""
from tsad.detectors.registry import input_key
import numpy as np


def _executor_input(pack: dict, executor, start: int, end: int) -> np.ndarray:
    key = input_key(executor, "test")
    return pack[key][start:end]


def run_s4_tta_dynamic(
    executors,
    pack: dict,
    tta_manager,
    batch_size: int = 1,
    policies: dict = None,
    gate: str = "dynamic",
    scores: dict = None,
) -> list[dict]:
    """
    Scenario 4: Streaming inference with TTA + per-window dynamic thresholding.
    DL models only.

    Parameters
    ----------
    policies : dict
        Model name -> the streaming `ThresholdPolicy` the runner calibrated for it.
    gate : "dynamic" | "frozen"
        Which threshold gates the TTA update — never both, so the scenario name below
        can say which one truthfully (`2026-09-21-claim-is-the-threshold-by-adaptation-grid`):
        "dynamic" is S4-gate (the streaming threshold's own prediction, the coupling
        condition under test); "frozen" is S4-pred (the same frozen `tau` S2 gates on,
        the controlled comparison that changes only the reported threshold from S2).
    """
    if not policies:
        raise ValueError("S4 needs a calibrated threshold policy per model.")
    if gate not in ("dynamic", "frozen"):
        raise ValueError(f"S4 gate must be 'dynamic' or 'frozen', got {gate!r}.")
    y_test = pack["y_test"]
    n_windows = len(y_test)
    batch_size = max(1, int(batch_size))

    method_tag = tta_manager.method.upper()
    dyn_method = next(iter(policies.values())).name
    cell_tag = "GATE" if gate == "dynamic" else "PRED"
    scenario_name = f"S4-{cell_tag}+DYN_{dyn_method.upper()}+{method_tag}"

    streaming_scores = {e.model_name: [] for e in executors}
    streaming_dims = {e.model_name: [] for e in executors}
    streaming_preds = {e.model_name: [] for e in executors}
    streaming_ths = {e.model_name: [] for e in executors}

    infer_start_ms = {e.model_name: e.infer_ms for e in executors}
    stats = {
        e.model_name: {"elapsed_s": 0.0, "selected": 0, "seen": 0, "contaminated": 0}
        for e in executors
    }

    print(
        f"  [S4] Streaming {n_windows} windows | batch={batch_size} | "
        f"TTA={method_tag} | dyn_method={dyn_method}"
    )

    window = pack["meta"]["window"]
    y_point = pack["y_test_point"]

    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        batch_labels = y_point[start * window:end * window].reshape(end - start, window)

        for executor in executors:
            input_x = _executor_input(pack, executor, start, end)
            executor.observe(input_x)

            # 1. Score with current model
            with executor.time_inference():
                batch_scores, batch_dims = executor.score(input_x)

            streaming_scores[executor.model_name].append(batch_scores)
            if batch_dims is not None:
                streaming_dims[executor.model_name].append(batch_dims)

            # 2. Streaming threshold: per-window prediction
            batch_preds, batch_th_trace = policies[executor.model_name].predict(batch_scores)
            streaming_preds[executor.model_name].append(batch_preds)
            streaming_ths[executor.model_name].append(batch_th_trace)

            # 3. TTA update. S4-gate passes the streaming prediction as an explicit mask,
            # bypassing the strategy's own gate; S4-pred passes none, so the strategy
            # falls back to its frozen `tau` — the exact call S2 makes.
            if gate == "dynamic":
                # The window-level decision covers every timestep under it, which is
                # what a window-level threshold claims.
                normal = (np.asarray(batch_preds).reshape(-1) == 0)
                normal_mask = (normal.reshape(len(input_x), window)
                               if executor.score_resolution == "timestep"
                               else np.repeat(normal[:, None], window, axis=1))
                update_result = tta_manager.update(
                    executor, input_x, executor.point_scores(input_x), external_mask=normal_mask
                )
            else:
                update_result = tta_manager.update(executor, input_x, executor.point_scores(input_x))

            if update_result is not None:
                stats[executor.model_name]["elapsed_s"] += update_result.elapsed_s
                stats[executor.model_name]["selected"] += int(update_result.selected_count)
                stats[executor.model_name]["seen"] += int(update_result.total_count)
                if update_result.selected_count > 0:
                    bl = batch_labels.ravel()
                    sm = update_result.update_mask.ravel()
                    n_common = min(len(bl), len(sm))
                    stats[executor.model_name]["contaminated"] += int(
                        np.sum(bl[:n_common][sm[:n_common]] == 1)
                    )

    results = []
    for executor in executors:
        model_stats = stats[executor.model_name]
        selected = model_stats["selected"]
        seen = model_stats["seen"]
        contamination = model_stats["contaminated"] / selected if selected > 0 else 0.0
        update_ratio = selected / seen if seen > 0 else 0.0

        final_scores = np.concatenate(streaming_scores[executor.model_name])
        final_dims = (
            np.concatenate(streaming_dims[executor.model_name])
            if streaming_dims[executor.model_name]
            else None
        )
        final_ths = np.concatenate(streaming_ths[executor.model_name])
        final_preds = policies[executor.model_name].finalize(
            final_scores, np.concatenate(streaming_preds[executor.model_name])
        )

        print(
            f"  - [{executor.model_name}] S4 Update_Ratio={update_ratio:.2%} "
            f"| TTA_Contamination={contamination:.2%} "
            f"| DynTh Mean={np.mean(final_ths):.4f} "
            f"| Anom Rate={np.mean(final_preds):.2%}"
        )
        note = tta_manager.summary(executor)
        if note:
            print(f"    [{tta_manager.method.upper()}] {note}")

        results.append({
            "scenario": scenario_name,
            "model_name": executor.model_name,
            "anomaly_score_train": scores[executor.model_name]["train"],
            "anomaly_score_test": final_scores,
            "anomaly_score_dim": final_dims,
            "prediction_dyn": final_preds,
            "threshold_trace": final_ths,
            "train_s": executor.train_s,
            "update_s": model_stats["elapsed_s"],
            "infer_ms": executor.infer_ms - infer_start_ms[executor.model_name],
            "tta_contamination": contamination,
            "update_ratio": update_ratio,
        })

    return results
