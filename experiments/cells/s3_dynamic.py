"""
Scenario 3: Streaming with Dynamic Thresholding (No TTA).

Unlike S1/S2 which apply a static post-hoc threshold,
S3 computes a per-window adaptive threshold that evolves with the score
distribution over time. No model weight updates are performed.

Applicable to all 5 models (statistical + DL).

Protocol:
1. Take the threshold policy the runner calibrated on the validation split.
2. For each test window:
   a. Score the window with the current (frozen) model.
   b. Feed the score to the policy → get (prediction, threshold_t).
3. Let the policy make its final pass over the stream (NDT prunes here).
4. Return per-window predictions AND per-window threshold trace.

Reference:
  Siffer et al., "Anomaly Detection in Streams with Extreme Value Theory",
  KDD 2017 (DSPOT algorithm for streaming thresholding).
"""
from tsad.detectors.registry import input_key
import numpy as np


def _executor_input(pack: dict, executor, start: int, end: int) -> np.ndarray:
    key = input_key(executor, "test")
    return pack[key][start:end]


def run_s3_dynamic(
    executors,
    pack: dict,
    tta_manager,
    tta_enabled: bool,   # Ignored — S3 never uses TTA
    batch_size: int = 1,
    policies: dict = None,
    scores: dict = None,
) -> list[dict]:
    """
    Scenario 3: Streaming inference with per-window dynamic thresholding.
    No TTA — model weights are frozen.

    Parameters
    ----------
    policies : dict
        Model name -> the streaming `ThresholdPolicy` the runner calibrated for it.
    """
    if not policies:
        raise ValueError("S3 needs a calibrated threshold policy per model.")
    y_test = pack["y_test"]
    n_windows = len(y_test)
    batch_size = max(1, int(batch_size))

    dyn_method = next(iter(policies.values())).name
    scenario_name = f"S3+DYN_{dyn_method.upper()}"

    streaming_scores = {e.model_name: [] for e in executors}
    streaming_dims = {e.model_name: [] for e in executors}
    streaming_preds = {e.model_name: [] for e in executors}
    streaming_ths = {e.model_name: [] for e in executors}

    infer_start_ms = {e.model_name: e.infer_ms for e in executors}

    print(
        f"  [S3] Streaming {n_windows} windows | batch={batch_size} | "
        f"dyn_method={dyn_method} | TTA=disabled"
    )

    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)

        for executor in executors:
            input_x = _executor_input(pack, executor, start, end)
            executor.observe(input_x)

            # 1. Score with current (frozen) model
            with executor.time_inference():
                batch_scores, batch_dims = executor.score(input_x)

            streaming_scores[executor.model_name].append(batch_scores)
            if batch_dims is not None:
                streaming_dims[executor.model_name].append(batch_dims)

            # 2. Streaming threshold: per-window prediction
            batch_preds, batch_th_trace = policies[executor.model_name].predict(batch_scores)
            streaming_preds[executor.model_name].append(batch_preds)
            streaming_ths[executor.model_name].append(batch_th_trace)

            # No TTA update in S3

    results = []
    for executor in executors:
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
            f"  - [{executor.model_name}] S3 "
            f"DynTh Mean={np.mean(final_ths):.4f} "
            f"| Anom Rate={np.mean(final_preds):.2%}"
        )

        results.append({
            "scenario": scenario_name,
            "model_name": executor.model_name,
            "anomaly_score_train": scores[executor.model_name]["train"],
            "anomaly_score_test": final_scores,
            "anomaly_score_dim": final_dims,
            "prediction_dyn": final_preds,
            "threshold_trace": final_ths,
            "train_s": executor.train_s,
            "update_s": 0.0,            # No TTA updates
            "infer_ms": executor.infer_ms - infer_start_ms[executor.model_name],
            "tta_contamination": 0.0,   # No TTA
            "update_ratio": 0.0,        # No TTA
        })

    return results
