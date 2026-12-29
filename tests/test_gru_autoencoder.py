"""The GRU autoencoder is ae_lstm's sibling: same autoregressive reverse-order decoder,
same Mahalanobis-on-absolute-error scoring, GRU cells instead of LSTM (a single hidden
state, no separate cell state). Not a port of any paper — this project's own design,
matching ae_lstm's already-established conventions rather than inventing new ones.

Run: python tests/test_gru_autoencoder.py
"""
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.detectors.ae_lstm import RecurrentAutoencoder  # noqa: E402
from tsad.config import GRUAEParams, TrainConfig, TTAConfig  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 3, 6
PARAMS = GRUAEParams(hidden=8, n_layers=1, dropout=0.0)
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)
TTA = TTAConfig(detrend=False)


def test_the_reconstruction_keeps_the_shape_of_its_input():
    model = RecurrentAutoencoder(nn.GRU, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)
    x = torch.randn(4, WINDOW, N_FEAT)
    assert model(x).shape == x.shape


def test_the_decoder_consumes_feature_space_inputs():
    """It is fed its own previous output, so its input width is the feature count."""
    model = RecurrentAutoencoder(nn.GRU, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)
    assert model.reconstruct_decoder.rnn.input_size == N_FEAT


def test_the_decoder_runs_once_per_timestep_and_its_output_is_reversed():
    """With a decoder that just counts its calls, the reconstruction must come back as
    [L-1, L-2, ..., 0]: one call per timestep, collected in order, then reversed."""
    model = RecurrentAutoencoder(nn.GRU, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)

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


def test_gru_has_no_cell_state_only_a_hidden_state():
    """The one real GRU-vs-LSTM plumbing difference: the encoder hands the decoder a
    single hidden tensor, not an (h, c) tuple."""
    model = RecurrentAutoencoder(nn.GRU, n_feat=N_FEAT, hidden=8, n_layers=1, dropout=0.0)
    x = torch.randn(2, WINDOW, N_FEAT)
    _, hidden = model.encoder(x)
    assert isinstance(hidden, torch.Tensor), f"expected a tensor hidden state, got {type(hidden)}"
    assert hidden.shape == (1, 2, 8)


def test_the_score_is_the_mahalanobis_distance_of_the_absolute_error():
    """Malhotra et al. 2016 (Sec 2.2): e = |x - x'|, with mu
    and Sigma fitted on validation by `calibrate`, scores (e - mu)' Sigma^-1 (e - mu) per
    timestep; the per-feature score is the mean absolute error."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector("ae_gru", PARAMS, TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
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
    print("\nall GRU autoencoder checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
