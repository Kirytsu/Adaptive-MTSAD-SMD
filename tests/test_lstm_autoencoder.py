"""The LSTM autoencoder reconstructs the way Malhotra's does, or it is not that model.

Reference: `reference/M2N2/models/LSTMEncDec.py:79-90`. The decoder starts from a zero
vector in *feature* space, feeds each output back as the next input, and the collected
sequence is reversed before it is compared with the input. Our decoder used to consume the
last encoder state broadcast across every timestep, which is a different model with the
same name.

Run: python tests/test_lstm_autoencoder.py
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.detectors.ae_lstm import RecurrentAutoencoder  # noqa: E402
from tsad.config import LSTMAEParams, TrainConfig, TTAConfig  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 3, 6
PARAMS = LSTMAEParams(hidden=8, n_layers=1, dropout=0.0)
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)
TTA = TTAConfig(detrend=False)


def test_the_reconstruction_keeps_the_shape_of_its_input():
    model = RecurrentAutoencoder(nn.LSTM, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)
    x = torch.randn(4, WINDOW, N_FEAT)
    assert model(x).shape == x.shape


def test_the_decoder_consumes_feature_space_inputs():
    """It is fed its own previous output, so its input width is the feature count."""
    model = RecurrentAutoencoder(nn.LSTM, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)
    assert model.reconstruct_decoder.rnn.input_size == N_FEAT


def test_the_decoder_runs_once_per_timestep_and_its_output_is_reversed():
    """With a decoder that just counts its calls, the reconstruction must come back as
    [L-1, L-2, ..., 0]: one call per timestep, collected in order, then reversed."""
    model = RecurrentAutoencoder(nn.LSTM, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)

    class _Counter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x, hidden):
            step = torch.full((x.shape[0], 1, N_FEAT), float(self.calls))
            self.calls += 1
            return step, hidden

    counter = _Counter()
    model.reconstruct_decoder = counter
    out = model(torch.randn(2, WINDOW, N_FEAT))

    assert counter.calls == WINDOW, f"{counter.calls} decoder steps for {WINDOW} timesteps"
    assert out[0, :, 0].tolist() == list(reversed(range(WINDOW))), out[0, :, 0].tolist()


def test_the_score_is_the_mahalanobis_distance_of_the_absolute_error():
    """Malhotra et al. 2016 (Sec 2.2): e = |x - x'|, with mu
    and Sigma fitted on validation by `calibrate`, scores (e - mu)' Sigma^-1 (e - mu) per
    timestep; the per-feature score is the mean absolute error."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("ae_lstm", PARAMS, TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)
    detector.calibrate(rng.normal(size=(20, WINDOW, N_FEAT)).astype("float32"))

    offset = np.array([2.0, -3.0, 5.0], dtype="float32")[:N_FEAT]
    detector._reconstruct = lambda b: b + torch.from_numpy(offset).to(b.device)

    r = np.abs(offset) - detector.error_mu
    expected = r @ detector.error_ic @ r
    assert np.allclose(detector.point_scores(x), expected, rtol=1e-4), (detector.point_scores(x), expected)
    assert np.allclose(detector.score(x).dim_scores, np.abs(offset), atol=1e-4), detector.score(x).dim_scores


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
    print("\nall LSTM autoencoder checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
