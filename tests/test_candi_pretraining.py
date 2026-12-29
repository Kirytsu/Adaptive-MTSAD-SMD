"""CANDI's pretraining recipe: Adam with L2 weight decay, a per-iteration learning rate that
warms up for 5 epochs and then follows a cosine to zero, and the best validation epoch of
those checked every 5 (`reference/CANDI/trainer.py:46-66,101-110`, `models/optimizer.py:12-23`,
`utils/lr_policy.py`, `config.py:105-116`).

The expected learning rates are worked by hand from the reference's formula, not computed
with the function under test.

Run: python tests/test_candi_pretraining.py
"""
import contextlib
import copy
import dataclasses
import io
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import MLPParams, TrainConfig, TTAConfig  # noqa: E402
from tsad.detectors.base import candi_lr, make_optimizer  # noqa: E402
from tsad.detectors.registry import build_detector  # noqa: E402
from tsad.configs import candi as repro_candi  # noqa: E402

N_FEAT, WINDOW = 3, 8


def test_lr_warms_up_linearly_from_1e_4_to_the_base_lr_over_five_epochs():
    # slope (1e-3 - 1e-4) / 5 = 1.8e-4 per epoch
    assert abs(candi_lr(0.0, 1e-3, 30) - 1e-4) < 1e-12
    assert abs(candi_lr(2.5, 1e-3, 30) - 5.5e-4) < 1e-12
    assert abs(candi_lr(4.0, 1e-3, 30) - 8.2e-4) < 1e-12


def test_lr_follows_a_cosine_to_zero_after_the_warmup():
    assert abs(candi_lr(5.0, 1e-3, 30) - 1e-3) < 1e-12
    assert abs(candi_lr(17.5, 1e-3, 30) - 5e-4) < 1e-12    # halfway through 25 epochs
    assert abs(candi_lr(30.0, 1e-3, 30)) < 1e-12


def test_adam_with_weight_decay_is_adam_not_adamw():
    layer = torch.nn.Linear(2, 2)
    optimizer = make_optimizer(layer.parameters(), TrainConfig(optimizer="adam", weight_decay=1e-4))
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.param_groups[0]["weight_decay"] == 1e-4
    assert type(make_optimizer(layer.parameters(), TrainConfig())) is torch.optim.AdamW


def _tiny(train):
    return build_detector("mlp", MLPParams(latent_dim=4), train, TTAConfig(detrend=False),
                          n_feat=N_FEAT, window=WINDOW)


def _windows(n, seed):
    return np.random.default_rng(seed).uniform(size=(n, WINDOW, N_FEAT)).astype("float32")


def test_fit_sets_the_lr_at_every_iteration():
    train = TrainConfig(epochs=6, batch_size=32, lr=1e-3, seed=0, patience=None,
                        optimizer="adam", lr_schedule="candi")
    detector = _tiny(train)
    seen = []
    original = torch.optim.Adam.step

    def spy(self, *args, **kwargs):
        seen.append(self.param_groups[0]["lr"])
        return original(self, *args, **kwargs)

    torch.optim.Adam.step = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            detector.fit(_windows(96, 1), None)          # 3 batches per epoch
    finally:
        torch.optim.Adam.step = original
    assert len(seen) == 18, len(seen)
    # first iteration: epoch 0 + 1/3 of the warm-up slope (1e-3 - 1e-4) / 5 = 1.8e-4
    assert abs(seen[0] - (1e-4 + 1.8e-4 / 3)) < 1e-12, seen[0]
    # last iteration of epoch 6 = epoch float 6.0: cosine one epoch past the warm-up (offset 5,
    # 1 of 1 epochs of cosine when max is 6): the end of the schedule, 0
    assert abs(seen[-1]) < 1e-12, seen[-1]


def test_flat_schedule_keeps_the_lr():
    train = TrainConfig(epochs=2, batch_size=32, lr=1e-3, seed=0, patience=None)
    detector = _tiny(train)
    seen = []
    original = torch.optim.AdamW.step

    def spy(self, *args, **kwargs):
        seen.append(self.param_groups[0]["lr"])
        return original(self, *args, **kwargs)

    torch.optim.AdamW.step = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            detector.fit(_windows(96, 1), None)
    finally:
        torch.optim.AdamW.step = original
    assert set(seen) == {1e-3}, set(seen)


def test_best_validation_epoch_among_those_checked_every_n_is_kept():
    train = TrainConfig(epochs=6, batch_size=32, lr=1e-3, seed=0, patience=None, best_every=2)
    detector = _tiny(train)
    states = []

    def scripted(_x_val, _reconstruct):
        states.append(copy.deepcopy(detector.model_obj.state_dict()))
        return [0.5, 0.4, 0.6][len(states) - 1]

    detector._validation_mse = scripted
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        detector.fit(_windows(96, 1), _windows(40, 2))
    assert len(states) == 3, len(states)             # epochs 2, 4 and the last, 6; no early stop
    for name, value in detector.model_obj.state_dict().items():
        assert torch.equal(value, states[1][name]), name
    assert "best epoch 4" in out.getvalue(), out.getvalue()


def test_candi_preset_pretrains_as_candi_does():
    for cfg in (repro_candi.build("2-1", 5.0), repro_candi.build_pretrained("2-1")):
        train = cfg.train
        assert (train.optimizer, train.weight_decay, train.lr) == ("adam", 1e-4, 1e-3)
        assert (train.lr_schedule, train.best_every, train.patience, train.epochs) == ("candi", 5, None, 30)


def test_candi_preset_takes_f1_at_the_alpha_percentile():
    # `threshold.py:32`: percentile(val, 100 - alpha); the quantile policy takes 1 - target_fpr
    for alpha in (0.5, 1.0, 5.0):
        assert abs(repro_candi.build("2-1", alpha).threshold.target_fpr - alpha / 100) < 1e-12
    assert abs(repro_candi.build_pretrained("2-1", alpha=5.0).threshold.target_fpr - 0.05) < 1e-12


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
    print("\nall CANDI pretraining checks pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
