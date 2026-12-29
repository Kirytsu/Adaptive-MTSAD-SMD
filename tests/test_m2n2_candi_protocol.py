"""M2N2 as the CANDI paper ran it: M2N2's loss and gate inside CANDI's pipeline.

`TTAConfig(protocol="candi")` is the reproduction's switch; every default keeps M2N2's own
protocol. The three things it changes, each against the reference line it copies:

- the optimizer is SGD with momentum 0.9, Nesterov and weight decay 1e-4
  (`reference/CANDI/config.py:90-98`, `models/optimizer.py:9-16`), not plain SGD;
- the gate is the alpha percentile of the validation *window-mean* scores
  (`threshold.py:32`), compared with per-timestep errors (`tta/m2n2/adapter_m2n2.py:26-27`);
- a batch is scored before its statistics enter the trend estimate
  (`predictor.py:78-84`: `get_anomaly_scores`, then `adapt`, which updates them first).

Run: python tests/test_m2n2_candi_protocol.py
"""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.cells.streaming import run_streaming  # noqa: E402
from experiments.gate import calibrate_gate  # noqa: E402
from tsad.adaptation import TTAManager  # noqa: E402
from tsad.adaptation.m2n2 import M2N2Strategy  # noqa: E402
from tsad.config import (  # noqa: E402
    CandiConfig, MLPParams, ThresholdConfig, TrainConfig, TTAConfig,
)
from tsad.detectors.registry import build_detector, input_key  # noqa: E402
from tsad.evaluation import PointAlignment  # noqa: E402

N_FEAT, WINDOW = 3, 6
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)


def _detector(tta, protocol="window_mean", n=60):
    torch.manual_seed(0)
    x = np.random.default_rng(0).normal(size=(n, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("mlp", MLPParams(latent_dim=8), TRAIN, tta, n_feat=N_FEAT, window=WINDOW)
    detector.set_score_protocol(protocol)
    detector.build_detrender(N_FEAT)
    detector.fit(x)
    detector.snapshot()
    return detector, x


def test_the_candi_protocol_adapts_with_nesterov_momentum_and_weight_decay():
    detector, _ = _detector(TTAConfig(detrend=False))
    strategy = M2N2Strategy(np.zeros(10), threshold=1.0, lr=0.03,
                            momentum=0.9, nesterov=True, weight_decay=1e-4)
    group = strategy.optimizer_for(detector).param_groups[0]
    assert (group["lr"], group["momentum"], group["nesterov"], group["weight_decay"]) == (
        0.03, 0.9, True, 1e-4), group


def test_the_default_protocol_still_adapts_with_plain_sgd():
    detector, _ = _detector(TTAConfig(detrend=False))
    group = M2N2Strategy(np.zeros(10), threshold=1.0, lr=0.03).optimizer_for(
        detector).param_groups[0]
    assert (group["momentum"], group["nesterov"], group["weight_decay"]) == (0, False, 0), group


def _grad_norm_after_a_huge_step(detector, optimizer):
    """Backward a loss far too large, step, and return the gradient norm the step used."""
    x = torch.full((4, WINDOW, N_FEAT), 1e3)
    optimizer.zero_grad()
    detector.adaptation_loss(x).backward()
    optimizer.step()
    return float(torch.norm(torch.stack([p.grad.norm() for p in detector.model_obj.parameters()
                                         if p.grad is not None])))


def test_the_candi_protocol_clips_the_test_time_gradient_at_the_papers_norm():
    """The CANDI paper clips the test-time gradient at norm 0.5; the baseline shares the optimizer."""
    detector, x = _detector(TTAConfig(method="m2n2", enabled=True, protocol="candi", detrend=False))
    cal = calibrate_gate(detector, x, detector.score(x).scores, ThresholdConfig(),
                         TTAConfig(protocol="candi"))
    manager = TTAManager(TTAConfig(method="m2n2", enabled=True, protocol="candi"),
                         CandiConfig(), WINDOW, {detector.model_name: cal})
    optimizer = manager._get_strategy(detector).optimizer_for(detector)
    assert CandiConfig().grad_clip == 0.5
    assert _grad_norm_after_a_huge_step(detector, optimizer) <= 0.5 + 1e-5


def test_m2n2s_own_protocol_does_not_clip():
    """`reference/M2N2/Exp/MLP.py:184`: plain SGD, no clip."""
    detector, _ = _detector(TTAConfig(detrend=False))
    optimizer = M2N2Strategy(np.zeros(10), threshold=1.0, lr=1e-6).optimizer_for(detector)
    assert _grad_norm_after_a_huge_step(detector, optimizer) > 0.5


def test_the_manager_builds_the_candi_baseline_from_the_protocol():
    """The solver numbers come from one place, the CANDI section of the config."""
    detector, x = _detector(TTAConfig(method="m2n2", enabled=True, protocol="candi", lr=0.1,
                                      detrend=False))
    cal = calibrate_gate(detector, x, detector.score(x).scores, ThresholdConfig(),
                         TTAConfig(protocol="candi"))
    manager = TTAManager(TTAConfig(method="m2n2", enabled=True, protocol="candi", lr=0.1),
                         CandiConfig(weight_decay=1e-4), WINDOW, {detector.model_name: cal})
    group = manager._get_strategy(detector).optimizer_for(detector).param_groups[0]
    assert (group["lr"], group["momentum"], group["nesterov"], group["weight_decay"]) == (
        0.1, 0.9, True, 1e-4), group


def test_the_gate_is_a_percentile_of_validation_window_means():
    """tau = the 100 - alpha percentile of the window-mean validation scores, alpha 5 here; the
    default protocol reads the same percentile off the per-timestep scores, a different number.
    The threshold policies take the `higher` order statistic where `np.percentile` interpolates
    (`quantile_threshold`), which is under 1e-3 apart at SMD's 4730 validation windows."""
    detector, x = _detector(TTAConfig(detrend=False))
    threshold = ThresholdConfig(static=["quantile"], dynamic=[], target_fpr=0.05)
    per_timestep = detector.point_scores(x)
    assert per_timestep.shape == (len(x), WINDOW), "the stream gates on per-timestep errors"

    candi = calibrate_gate(detector, x, detector.score(x).scores, threshold,
                           TTAConfig(protocol="candi"))
    default = calibrate_gate(detector, x, detector.score(x).scores, threshold, TTAConfig())

    assert np.isclose(candi.gate_tau, np.quantile(per_timestep.mean(axis=1), 0.95, method="higher"),
                      rtol=1e-5)
    assert np.isclose(default.gate_tau, np.quantile(per_timestep.reshape(-1), 0.95, method="higher"),
                      rtol=1e-5)
    assert not np.isclose(candi.gate_tau, default.gate_tau)


def _stream(tta, gamma_batches=2):
    """Stream `gamma_batches` batches of a level-shifted series through run_streaming and
    return (reported scores per window, offline scores per window)."""
    detector, x = _detector(tta)
    shifted = (x + 2.0).astype("float32")
    offline = detector.score(shifted).scores.copy()
    cal = calibrate_gate(detector, x, detector.score(x).scores,
                         ThresholdConfig(static=["quantile"], dynamic=[], target_fpr=0.05), tta)
    manager = TTAManager(tta, CandiConfig(), WINDOW, {detector.model_name: cal})
    n = len(shifted)
    views = {input_key(detector, "test"): shifted, "y_test": np.zeros(n, dtype=int),
             "y_test_raw": np.zeros(n + WINDOW - 1, dtype=int),
             "meta": {"window": WINDOW, "stride": 1}}
    alignment = PointAlignment.for_resolution(
        detector.score_resolution, WINDOW, 1, y_point=views["y_test_raw"], y_window=views["y_test"])
    detector.restore()
    result, = run_streaming(
        [detector], views, {detector.model_name: {"train": np.zeros(1)}},
        {detector.model_name: {}}, {detector.model_name: alignment},
        batch_size=n // gamma_batches, tta_manager=manager)
    return np.asarray(result.anomaly_score_test), offline, n // gamma_batches


def test_the_candi_protocol_scores_a_batch_before_its_statistics_enter_the_trend():
    """Batch 0 is reported with the trend still at zero, so it equals the offline score; the
    default order folds the batch in first, so a level-shifted batch is reported differently."""
    candi, offline, half = _stream(TTAConfig(method="m2n2", enabled=True, protocol="candi",
                                             detrend=True, gamma=0.5, lr=0.0))
    assert np.allclose(candi[:half], offline[:half], atol=1e-5)

    default, offline, half = _stream(TTAConfig(method="m2n2", enabled=True, detrend=True,
                                               gamma=0.5, lr=0.0))
    assert not np.allclose(default[:half], offline[:half], atol=1e-5)


def main() -> int:
    failures = []
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_"):
            continue
        print(f"{name}:")
        try:
            fn()
            print("  PASS")
        except Exception as exc:
            failures.append(f"{name}: {exc}")
            print(f"  FAIL: {type(exc).__name__}: {exc}")
    if failures:
        print(f"\n{len(failures)} failing")
        return 1
    print("\nall M2N2-in-CANDI checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
