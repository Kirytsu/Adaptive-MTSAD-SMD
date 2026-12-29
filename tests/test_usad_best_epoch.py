"""USAD keeps the epoch with the lowest mean training `loss_AE1 + loss_AE2`, as M2N2's trainer does
(`reference/M2N2/Exp/USAD.py:47-53`), not the last epoch.

An epoch's weights depend only on the epochs before it (the adversarial weight is 1/epoch, the seed fixes the order), so a
fit stopped at epoch k holds exactly the weights a longer fit passed through at k.

Run: python tests/test_usad_best_epoch.py
"""
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import TTAConfig, TrainConfig, USADParams  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 3, 4
X = np.random.default_rng(0).uniform(size=(200, WINDOW, N_FEAT)).astype("float32")


def _fit(epochs, lr=1e-3):
    torch.manual_seed(0)
    train = TrainConfig(epochs=epochs, batch_size=32, lr=lr, weight_decay=0.0, seed=0, patience=None)
    detector = build_detector("usad", USADParams(latent_size=4), train, TTAConfig(detrend=False), n_feat=N_FEAT, window=WINDOW)
    detector.fit(X, X)
    return detector


def _state(detector):
    return {k: v.detach().clone() for k, v in detector.model_obj.state_dict().items()}


def test_the_kept_epoch_is_the_one_with_the_lowest_training_summary():
    detector = _fit(6)
    assert len(detector.epoch_summaries) == 6
    assert detector.best_epoch == 1 + int(np.argmin(detector.epoch_summaries))


def test_the_weights_are_that_epochs_not_the_last():
    long = _fit(8, lr=0.5)          # a lr this large makes the summary rise again after epoch 6
    assert long.best_epoch < 8, "the check needs a best epoch before the last"
    short = _fit(long.best_epoch, lr=0.5)
    for key, value in _state(long).items():
        assert torch.equal(value, _state(short)[key]), key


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
    print("\nall USAD best-epoch checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
