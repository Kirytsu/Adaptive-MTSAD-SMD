"""The M2N2 arm carries both halves of its method: the trend estimate and the masked update.

M2N2's ablation (Table 3) is the reason both halves matter: adaptation without detrending
collapses, because the model chases the new level instead of the new shape. The update is
masked per timestep, not per window — `A = E.mean(dim=2)` is `(B, L)` in
`reference/M2N2/Exp/MLP.py:201`, and the mask that follows has the same shape.

Run: python tests/test_adaptation.py
"""
import dataclasses
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.adaptation.detrend import Detrender  # noqa: E402
from tsad.config import LSTMAEParams, MLPParams, TrainConfig, TTAConfig, USADParams  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 4, 8
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)
TTA = TTAConfig(detrend=False)


def test_the_trend_estimate_is_an_exponential_average_of_the_batch_mean():
    """`mean.lerp_(mu, 1 - gamma)` from `reference/M2N2/models/Normalizer.py:29`,
    worked by hand: from 0, one batch of constant 10 at gamma 0.9 gives 1.0, and a
    second gives 1.0 + 0.9 = 1.9."""
    detrender = Detrender(num_features=3, gamma=0.9)
    batch = torch.full((2, 5, 3), 10.0)

    detrender.observe(batch)
    assert torch.allclose(detrender.mean, torch.full((1, 1, 3), 1.0)), detrender.mean
    detrender.observe(batch)
    assert torch.allclose(detrender.mean, torch.full((1, 1, 3), 1.9)), detrender.mean


def test_detrending_is_undone_exactly():
    detrender = Detrender(num_features=3, gamma=0.5)
    detrender.observe(torch.full((2, 5, 3), 4.0))
    x = torch.arange(30, dtype=torch.float32).reshape(2, 5, 3)
    assert torch.allclose(detrender.denormalize(detrender.normalize(x)), x)


def test_an_untouched_detrender_changes_nothing():
    """The trend starts at zero and is only updated while streaming, so a model trained
    with a detrender sees exactly what it would have seen without one."""
    detrender = Detrender(num_features=3, gamma=0.99)
    x = torch.randn(2, 5, 3)
    assert torch.allclose(detrender.normalize(x), x)


def test_a_deep_detector_scores_every_timestep():
    """Gating per timestep needs a score per timestep, not one per window."""
    x = np.random.default_rng(0).normal(size=(6, WINDOW, N_FEAT)).astype("float32")
    params = {"usad": USADParams(latent_size=4),
              "ae_lstm": LSTMAEParams(hidden=8, n_layers=1, dropout=0.0),
              "mlp": MLPParams(latent_dim=4)}
    for key in ("usad", "ae_lstm", "mlp"):
        detector = build_detector(key, params[key], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
        detector.fit(x)
        detector.calibrate(x)              # LSTM-AE's score is a Mahalanobis distance and needs its statistics
        points = detector.point_scores(x)
        assert points.shape == (6, WINDOW), f"{key}: point scores are {points.shape}"
        assert np.isfinite(points).all()


def test_a_window_with_one_bad_timestep_still_contributes_its_clean_ones():
    """With a window-level mask the whole window is dropped and nothing is learned from
    it. With a point-level mask the clean timesteps still produce an update."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(24, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("usad", USADParams(latent_size=4), TRAIN, TTA,
                              n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)

    batch = x[:2].copy()
    batch[0, 3, :] = 50.0                      # one bad timestep in window 0
    mask = np.ones((2, WINDOW), dtype=bool)
    mask[0, 3] = False                         # every other timestep is usable

    before = [p.detach().clone() for p in detector.model_obj.parameters()]
    optimizer = torch.optim.SGD(detector.model_obj.parameters(), lr=1e-2)
    detector.update(batch, mask, optimizer=optimizer)
    after = list(detector.model_obj.parameters())

    assert any(not torch.allclose(b, a) for b, a in zip(before, after)), (
        "nothing was learned from a batch whose windows were only partly clean"
    )


def test_the_masked_timesteps_do_not_reach_the_loss():
    """A masked-out timestep must not move the model: masking everything is a no-op."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(24, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("usad", USADParams(latent_size=4), TRAIN, TTA,
                              n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)

    before = [p.detach().clone() for p in detector.model_obj.parameters()]
    optimizer = torch.optim.SGD(detector.model_obj.parameters(), lr=1e-2)
    detector.update(x[:2], np.zeros((2, WINDOW), dtype=bool), optimizer=optimizer)
    after = list(detector.model_obj.parameters())
    assert all(torch.allclose(b, a) for b, a in zip(before, after))


def test_a_restored_detector_scores_as_it_did_before_adapting():
    """A second streaming cell must not inherit the first one's adaptation."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(24, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("usad", USADParams(latent_size=4), TRAIN, TTAConfig(detrend=True),
                              n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)
    detector.snapshot()
    before = detector.score(x).scores.copy()

    detector.observe(x[:4])
    optimizer = torch.optim.SGD(detector.model_obj.parameters(), lr=1e-1)
    detector.update(x[:4], np.ones((4, WINDOW), dtype=bool), optimizer=optimizer)
    assert not np.allclose(before, detector.score(x).scores), "the update did nothing"

    detector.restore()
    assert np.allclose(before, detector.score(x).scores), "restore left the stream's mark"
    assert float(detector.detrender.mean.abs().sum()) == 0.0, "the trend estimate survived"


def test_the_strategy_gates_per_timestep():
    from tsad.adaptation.m2n2 import M2N2Strategy

    strategy = M2N2Strategy(np.zeros(100), threshold=1.0, lr=1e-3)
    scores = np.array([[0.5, 2.0, 0.1], [3.0, 3.0, 3.0]])
    mask, threshold = strategy.select(scores)
    assert mask.shape == scores.shape, f"mask is {mask.shape}, scores are {scores.shape}"
    assert mask.tolist() == [[True, False, True], [False, False, False]]
    assert threshold == 1.0


def test_adaptation_uses_plain_sgd_at_the_configured_rate():
    """M2N2 adapts with `torch.optim.SGD(params, lr=ttlr)`, one step per batch
    (`reference/M2N2/Exp/MLP.py:184`). Adam would carry its own state across the stream."""
    from tsad.adaptation.m2n2 import M2N2Strategy

    detector = build_detector("usad", USADParams(latent_size=4), TRAIN, TTA,
                              n_feat=N_FEAT, window=WINDOW)
    strategy = M2N2Strategy(np.zeros(100), threshold=1.0, lr=0.007)
    optimizer = strategy.optimizer_for(detector)
    assert isinstance(optimizer, torch.optim.SGD), type(optimizer).__name__
    assert optimizer.param_groups[0]["lr"] == 0.007
    assert optimizer is strategy.optimizer_for(detector), "a new optimizer per batch"


def test_the_gate_threshold_is_calibrated_on_the_quantity_the_stream_gates_on():
    """The stream compares `detector.point_scores` (plain squared error for the recurrent
    autoencoders) against the gate threshold, `reference/M2N2/Exp/MLP.py:201-202`. The
    reported score of those detectors is a Mahalanobis distance on a different scale, so a
    threshold calibrated on it would admit almost every window."""
    from experiments.gate import calibrate_gate
    from tsad.config import ThresholdConfig
    from tsad.detectors.base import ScoreResolution

    class Fake:
        model_name, is_adaptive = "fake", True
        score_resolution = ScoreResolution.TIMESTEP

        def point_scores(self, x):
            return np.random.default_rng(0).random((len(x), WINDOW))      # squared-error scale

    x_val = np.zeros((50, WINDOW, N_FEAT), dtype="float32")
    mahalanobis_like = 1000.0 * np.random.default_rng(1).random((50, WINDOW))
    calibration = calibrate_gate(Fake(), x_val, mahalanobis_like, ThresholdConfig(), TTA)
    assert calibration.gate_tau <= 1.0, (
        f"gate tau {calibration.gate_tau} was calibrated on the reported score, not on the "
        "per-timestep scores the stream gates on")


def test_the_detrender_folds_only_the_positions_that_passed_the_gate():
    """Gated detrending: an anomalous window must not move the trend estimate. With a mask the batch mean is taken
    over the passing positions only, and a batch where nothing passed leaves the trend where it was."""
    from tsad.adaptation.detrend import Detrender

    x = torch.zeros(4, 3, 2)
    x[2:] = 100.0                                       # two anomalous windows
    mask = torch.tensor([[True] * 3, [True] * 3, [False] * 3, [False] * 3])

    gated = Detrender(2, gamma=0.5)
    gated.observe(x, mask)
    assert torch.allclose(gated.mean, torch.zeros(1, 1, 2)), gated.mean       # the clean windows only

    plain = Detrender(2, gamma=0.5)
    plain.observe(x)
    assert torch.allclose(plain.mean, torch.full((1, 1, 2), 25.0)), plain.mean   # (1 - gamma) * mean 50

    empty = Detrender(2, gamma=0.5)
    empty.mean.fill_(3.0)
    empty.observe(x, torch.zeros(4, 3, dtype=torch.bool))
    assert torch.allclose(empty.mean, torch.full((1, 1, 2), 3.0)), "nothing passed: the trend must stay"


def test_the_gated_trend_is_updated_from_the_gate_not_from_the_whole_batch():
    """With `tta.detrend_gated` the streaming loop scores a batch, takes the gate's mask, folds only the passing
    positions into the trend and updates on that same mask. The manager exposes the gate decision as `gate`."""
    import dataclasses

    from tsad.adaptation import TTACalibration, TTAManager
    from tsad.config import CandiConfig

    scores = np.array([[0.1, 5.0, 0.2], [0.3, 0.1, 9.0]])
    calibration = {"mlp": TTACalibration(point_scores=np.linspace(0, 1, 50), windows=np.zeros((50, 3, 2), "float32"),
                                         scores=np.linspace(0, 1, 50), gate_tau=1.0)}
    tta = TTAConfig(method="m2n2", enabled=True, detrend=True, detrend_gated=True)
    manager = TTAManager(tta, CandiConfig(), 3, calibration)

    class Fake:
        model_name, is_adaptive = "mlp", True

    assert manager.detrend_gated
    assert np.array_equal(manager.gate(Fake(), scores), scores < 1.0)
    external = np.array([[True, False, True], [True, True, False]])
    assert np.array_equal(manager.gate(Fake(), scores, external), external), "an external mask is the gate"
    assert not TTAManager(dataclasses.replace(tta, detrend_gated=False), CandiConfig(), 3, calibration).detrend_gated


def test_the_gate_follows_gate_risk_when_it_is_set_and_target_fpr_when_not():
    """S2's gate is a frozen quantile of the validation scores. `gate_risk` (the S4 gate's looser
    level) sets it too, so one setting makes both adapting cells gate at the same, stricter level;
    without it the gate stays at `target_fpr`."""
    from experiments.gate import calibrate_gate
    from tsad.config import ThresholdConfig
    from tsad.detectors.base import ScoreResolution

    scores = np.random.default_rng(0).random((200, WINDOW))

    class Fake:
        model_name, is_adaptive = "fake", True
        score_resolution = ScoreResolution.TIMESTEP

        def point_scores(self, x):
            return scores

    x_val = np.zeros((200, WINDOW, N_FEAT), dtype="float32")
    ungated = calibrate_gate(Fake(), x_val, scores, ThresholdConfig(target_fpr=0.01), TTA)
    gated = calibrate_gate(Fake(), x_val, scores, ThresholdConfig(target_fpr=0.01, gate_risk=0.05), TTA)
    assert np.isclose(ungated.gate_tau, np.quantile(scores, 0.99, method="higher"))
    assert np.isclose(gated.gate_tau, np.quantile(scores, 0.95, method="higher")), gated.gate_tau
    assert gated.gate_tau < ungated.gate_tau, "a larger risk must lower the gate, so it rejects more windows"


def test_the_s2_gate_can_be_each_static_threshold():
    """`gate_tau_for` calibrates the named static policy on the gate's own scores: q95 is the quantile, POT its own
    threshold, and best_f1 the labelled ceiling on the frozen test scores (it needs the window-level protocol)."""
    from experiments.gate import gate_tau_for
    from tsad.adaptation import TTACalibration
    from tsad.config import ThresholdConfig

    rng = np.random.default_rng(1)
    val = rng.exponential(1.0, 400)
    cal = TTACalibration(point_scores=np.repeat(val[:, None], WINDOW, axis=1).reshape(-1),
                         windows=np.zeros((400, WINDOW, N_FEAT), dtype="float32"), scores=val, gate_tau=0.0)
    tta = dataclasses.replace(TTA, protocol="candi")
    th = ThresholdConfig(pot_init_quantile=0.95)
    test = np.concatenate([rng.exponential(1.0, 300), rng.exponential(1.0, 50) + 6.0])
    labels = np.r_[np.zeros(300), np.ones(50)].astype(int)
    q95 = gate_tau_for("q95", cal, tta, th)
    best = gate_tau_for("best_f1", cal, tta, th, test_scores=test, test_labels=labels)
    pot = gate_tau_for("pot", cal, tta, th)
    assert np.isclose(q95, np.quantile(val, 0.95, method="higher"))
    assert best > q95 and pot > q95, "the labelled ceiling and POT at risk 0.01 sit above q95 on exponential scores"
    try:
        gate_tau_for("best_f1", cal, dataclasses.replace(TTA, protocol="m2n2"), th, test_scores=test, test_labels=labels)
    except ValueError:
        return
    raise AssertionError("best_f1 must refuse a per-timestep gate")


def test_candi_s2_gate_reads_window_mean_scores_under_any_protocol():
    """CANDI curates whole windows, so a static row's gate for it is calibrated on window-mean scores even when
    `tta.protocol` is left at "m2n2", and best_f1 (which needs window-level scores) is allowed."""
    from experiments.gate import gate_tau_for
    from tsad.adaptation import TTACalibration
    from tsad.config import ThresholdConfig

    val = np.random.default_rng(2).exponential(1.0, 400)
    cal = TTACalibration(point_scores=np.repeat(val[:, None], WINDOW, axis=1).reshape(-1),
                         windows=np.zeros((400, WINDOW, N_FEAT), dtype="float32"), scores=val, gate_tau=0.0)
    candi_tta = TTAConfig(method="candi", enabled=True, detrend=False)     # protocol left at "m2n2"
    tau = gate_tau_for("q95", cal, candi_tta, ThresholdConfig())
    assert np.isclose(tau, np.quantile(val, 0.95, method="higher")), "CANDI's gate reads window-mean scores"
    test = np.concatenate([val[:300], val[:50] + 6.0])
    best = gate_tau_for("best_f1", cal, candi_tta, ThresholdConfig(), test_scores=test,
                        test_labels=np.r_[np.zeros(300), np.ones(50)].astype(int))
    assert best > 0, "best_f1 is allowed for CANDI: its gate is window-level"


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
    print("\nall adaptation checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
