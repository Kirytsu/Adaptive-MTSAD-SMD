"""
Scenario 2: Streaming with Test-Time Adaptation (TTA), Static Threshold.

The model weights are updated on predicted-normal windows using the TTA
strategy (M2N2/CANDI). Thresholding is done STATICALLY post-hoc
via the Evaluator (same as S1).

Only applicable to DL models (is_adaptive=True).

Reference:
  Kim et al., "When Model Meets New Normals: Test-time Adaptation for
  Unsupervised Time-series Anomaly Detection", AAAI 2024 (M2N2).
"""
from tsad.detectors.registry import input_key
import numpy as np


def _executor_input(pack: dict, executor, start: int, end: int) -> np.ndarray:
    key = input_key(executor, "test")
    return pack[key][start:end]


def run_s2_streaming(
    executors,
    pack: dict,
    tta_manager,
    tta_enabled: bool,
    batch_size: int = 256,
    scores: dict = None,
) -> list[dict]:
    """
    Scenario 2: Sequential inference with Test-Time Adaptation (TTA).
    Each batch of windows is scored, then the TTA manager decides whether to
    update model weights based on predicted-normal windows.

    Thresholding is applied post-hoc (static), same as S1.
    """
    y_test = pack["y_test"]
    n_windows = len(y_test)
    batch_size = max(1, int(batch_size))
    method_tag = tta_manager.method.upper() if tta_enabled else ""
    scenario_name = f"S2+{method_tag}" if tta_enabled else "S2"

    streaming_scores = {executor.model_name: [] for executor in executors}
    streaming_dims = {executor.model_name: [] for executor in executors}

    infer_start_ms = {executor.model_name: executor.infer_ms for executor in executors}
    stats = {
        executor.model_name: {
            "elapsed_s": 0.0,
            "selected": 0,
            "seen": 0,
            "contaminated": 0,
        }
        for executor in executors
    }

    print(f"  [S2] Streaming {n_windows} windows | batch={batch_size} | tta={tta_enabled}")

    window = pack["meta"]["window"]
    y_point = pack["y_test_point"]

    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        # Point labels for the same span, shaped like the point scores. `y_point` is only
        # ever built when test windows tile the series (`Preprocessor.process`); a
        # `window_native` detector (CANDI's own protocol, overlapping test windows) has no
        # point-level labels to slice, so this diagnostic falls back to the window-level
        # "any" labels every stride has (`pack["y_test"]`) — contamination is reported per
        # window rather than per timestep, which is what CANDI reports too.
        batch_labels = (
            y_point[start * window:end * window].reshape(end - start, window)
            if len(y_point) else y_test[start:end].reshape(end - start, 1)
        )

        for executor in executors:
            input_x = _executor_input(pack, executor, start, end)

            # The trend estimate sees the batch before the model does, as in
            # `reference/M2N2/Exp/MLP.py:196`.
            executor.observe(input_x)

            with executor.time_inference():
                batch_anomaly_score, batch_dim_score = executor.score(input_x)

            streaming_scores[executor.model_name].append(batch_anomaly_score)
            if batch_dim_score is not None:
                streaming_dims[executor.model_name].append(batch_dim_score)

            # TTA update: the strategy gates per timestep, so it is given the per-timestep
            # scores; a window with one bad timestep still contributes its clean ones.
            update_result = (
                tta_manager.update(executor, input_x, executor.point_scores(input_x))
                if tta_enabled else None
            )

            if update_result is None:
                continue

            selected_mask = update_result.update_mask
            selected_count = int(update_result.selected_count)
            stats[executor.model_name]["elapsed_s"] += update_result.elapsed_s
            stats[executor.model_name]["selected"] += selected_count
            stats[executor.model_name]["seen"] += int(update_result.total_count)
            if selected_count > 0:
                bl = batch_labels.ravel()
                sm = selected_mask.ravel()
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

        final_scores = np.concatenate(streaming_scores[executor.model_name], axis=0) if streaming_scores[executor.model_name] else np.zeros(0)
        final_dims = np.concatenate(streaming_dims[executor.model_name], axis=0) if streaming_dims[executor.model_name] else None

        print(
            f"  - [{executor.model_name}] Update_Ratio={update_ratio:.2%} "
            f"| TTA_Contamination={contamination:.2%}"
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
            "prediction_dyn": None,   # S2 uses static threshold (applied post-hoc)
            "train_s": executor.train_s,
            "update_s": model_stats["elapsed_s"],
            "infer_ms": executor.infer_ms - infer_start_ms[executor.model_name],
            "tta_contamination": contamination,
            "update_ratio": update_ratio,
        })

    return results
