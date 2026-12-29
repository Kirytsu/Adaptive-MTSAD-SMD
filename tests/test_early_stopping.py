"""Early stopping on the calibration tail: the stopper alone, its wiring into the shared
fit loop (MLP), USAD ignoring the tail, and the tail reaching `fit` from the pipeline.

The monitored loss is scripted so each test knows which epoch is best without training
anything of real size.

Run: python tests/test_early_stopping.py
"""
import contextlib
import copy
import dataclasses
import io
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import DEVICE, MLPParams, TrainConfig, TTAConfig, USADParams  # noqa: E402
from tsad.detectors.base import EarlyStopping  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402
from experiments.fitting import fit_detectors  # noqa: E402

N_FEAT, WINDOW = 3, 8
TRAIN = TrainConfig(epochs=30, batch_size=32, lr=1e-3, weight_decay=0.0, seed=0,
                    patience=2, min_delta=1e-4)
TTA = TTAConfig(detrend=False)


def _stopper_run(losses, patience=5, min_delta=1e-4):
    """Feeds `losses` to a stopper over a one-weight model whose weight is the epoch
    number. Returns (stopper, model, stop flags)."""
    model = nn.Linear(1, 1, bias=False)
    stopper = EarlyStopping(patience, min_delta)
    stops = []
    for epoch, loss in enumerate(losses, start=1):
        with torch.no_grad():
            model.weight.fill_(float(epoch))
        stops.append(stopper.step(epoch, loss, model))
    return stopper, model, stops


def test_stops_only_once_patience_is_used_up():
    _, _, stops = _stopper_run([1.0, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8], patience=5)
    assert stops == [False] * 7 + [True], stops


def test_best_epoch_is_restored():
    stopper, model, _ = _stopper_run([1.0, 0.9, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8], patience=5)
    assert stopper.best_epoch == 3
    stopper.restore(model)
    assert model.weight.item() == 3.0


def test_gain_below_min_delta_is_no_improvement():
    stopper, _, stops = _stopper_run([1.0, 1.0 - 5e-5, 1.0 - 9e-5], patience=2, min_delta=1e-4)
    assert stopper.best_epoch == 1 and stops == [False, False, True], stops


def _tiny(key, params, train=TRAIN):
    return build_detector(key, params, train, TTA, n_feat=N_FEAT, window=WINDOW)


def _windows(n, seed):
    return np.random.default_rng(seed).uniform(size=(n, WINDOW, N_FEAT)).astype("float32")


def _fit_with_scripted_validation(detector, losses, x_val):
    """Fits `detector` with `_validation_mse` replaced by `losses`; returns the log, the
    weights recorded at each call and how many epochs ran."""
    states = []

    def scripted(_x_val, _reconstruct):
        states.append(copy.deepcopy(detector.model_obj.state_dict()))
        return losses[min(len(states), len(losses)) - 1]

    detector._validation_mse = scripted
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        detector.fit(_windows(96, 1), x_val)
    return out.getvalue(), states


def _assert_restored_to(detector, state):
    for name, value in detector.model_obj.state_dict().items():
        assert torch.equal(value, state[name]), name


def test_mlp_stops_after_patience_and_restores_best_epoch():
    detector = _tiny("mlp", MLPParams(latent_dim=4))
    log, states = _fit_with_scripted_validation(detector, [0.5, 0.4, 0.6, 0.6, 0.6, 0.6], _windows(40, 2))
    assert len(states) == 4, len(states)   # best at epoch 2, then two epochs without gain
    _assert_restored_to(detector, states[1])
    assert "Early stopped at epoch 4/30 | best epoch 2" in log, log


def test_usad_ignores_the_tail_and_runs_every_epoch():
    detector = _tiny("usad", USADParams(latent_size=4), dataclasses.replace(TRAIN, epochs=3))
    calls = []
    detector._validation_mse = lambda *a: calls.append(a)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        detector.fit(_windows(96, 1), _windows(40, 2))
    assert not calls
    assert out.getvalue().count("[USAD] Epoch") == 3 and "Early stopped" not in out.getvalue()


def test_without_a_tail_or_patience_every_epoch_runs():
    for patience, with_tail in [(2, False), (None, True)]:
        train = dataclasses.replace(TRAIN, epochs=3, patience=patience)
        detector = _tiny("mlp", MLPParams(latent_dim=4), train)
        calls = []
        detector._validation_mse = lambda *a: calls.append(a)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            detector.fit(_windows(96, 1), _windows(40, 2) if with_tail else None)
        log = out.getvalue()
        assert not calls
        assert log.count("Epoch ") == 3   # fewer than 5 epochs logs every one
        assert "Early stopping off: 3 epochs, last epoch kept" in log, log
        assert "Early stopped" not in log and "Ran all" not in log


def test_fit_receives_the_tail_that_calibrate_receives():
    class Stub:
        model_name, registry_key = "stub", "mlp"

        def fit(self, x_train, x_val=None):
            self.fit_val = x_val

        def calibrate(self, x_val):
            self.calibrate_val = x_val

        def snapshot(self):
            pass

    views = {"x_train_seq": _windows(10, 1), "x_val_seq": _windows(5, 2)}
    stub = Stub()
    with contextlib.redirect_stdout(io.StringIO()):
        fit_detectors([stub], views)
    assert stub.fit_val is stub.calibrate_val is views["x_val_seq"]


def test_a_non_finite_validation_loss_fails_the_fit_loudly():
    """A NaN loss never counts as an improvement, so an unchecked stopper would keep the NaN
    weights (nothing saved, nothing restored) and the run would score garbage in silence."""
    for bad in (float("nan"), float("inf")):
        try:
            _stopper_run([bad])
        except FloatingPointError as exc:
            assert "epoch 1" in str(exc), exc
        else:
            raise AssertionError(f"a validation loss of {bad} was accepted")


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
    print("\nall early stopping checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
