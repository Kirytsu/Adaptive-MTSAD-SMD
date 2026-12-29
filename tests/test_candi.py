"""CANDI is curation plus a side-network, not a gate that shares its name.

Two halves, and the paper ships them together: false-positive mining decides which windows
are safe to learn from by their distance to reference sets built from the validation split,
and SANA learns while the backbone stays frozen. Reference:
`reference/CANDI/tta/candi/adapter_candi.py:136-285`.

Run: python tests/test_candi.py
"""
import pathlib
import sys

from types import SimpleNamespace

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.adaptation.candi import CANDIStrategy, ReferenceSets  # noqa: E402
from tsad.adaptation.sana import SANA  # noqa: E402
from tsad.config import (  # noqa: E402
    CandiConfig, GRUAEParams, LSTMAEParams, MLPParams, TrainConfig, TTAConfig, USADParams,
)
from tsad.detectors.registry import build_detector  # noqa: E402

N_FEAT, WINDOW = 3, 6
PARAMS = {"mlp": MLPParams(latent_dim=8), "usad": USADParams(latent_size=8),
          "ae_lstm": LSTMAEParams(hidden=8, n_layers=1, dropout=0.0),
          "ae_gru": GRUAEParams(hidden=8, n_layers=1, dropout=0.0)}
TRAIN = TrainConfig(epochs=1, batch_size=16, lr=1e-3, weight_decay=0.0, seed=2023)
TTA = TTAConfig(detrend=False)
DEEP = ("mlp", "usad", "ae_lstm", "ae_gru")
CFG = CandiConfig()


def _fitted_detector(n=40, key="mlp"):
    # Seeded: an unseeded USAD encoder ends in a ReLU that, about one run in a hundred, gives a
    # dead (all-zero) output for a window, so its L2-normalised representation has norm 0.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, WINDOW, N_FEAT)).astype("float32")
    detector = build_detector(key, PARAMS[key], TRAIN, TTA, n_feat=N_FEAT, window=WINDOW)
    detector.fit(x)
    detector.calibrate(x)
    return detector, x


def test_the_reference_sets_split_the_validation_split_by_score():
    """Hard is the top `anomaly_ratio` percent; moderate is the inter-quartile band
    (`adapter_candi.py:136-149`)."""
    scores = np.arange(1000, dtype=float)
    representations = np.random.default_rng(0).normal(size=(1000, 4))

    sets = ReferenceSets.build(scores, representations, anomaly_ratio=0.5)

    assert len(sets.hard_indices) == 5, len(sets.hard_indices)      # 1000 * 0.5 / 100
    assert scores[sets.hard_indices].min() >= 995
    assert 490 <= len(sets.moderate_indices) <= 510
    assert scores[sets.moderate_indices].min() > np.percentile(scores, 25)
    assert scores[sets.moderate_indices].max() < np.percentile(scores, 75)


def test_directions_the_reference_drops_do_not_inflate_the_distance():
    """The reference inverts the float32 covariance with `torch.linalg.pinv`, whose default
    cut-off (relative 128 * 1.19e-7) drops directions with under 1.5e-5 of the largest
    variance (`adapter_candi.py:132-133`). Its L2-normalised, ReLU-clipped latents have such
    near-null directions; inverting them instead divides by variances near 1e-9 and rejects
    windows the reference admits. Here two of six dimensions have variance 1e-8: a window moved
    by 1e-3 along one of them is the same window for the reference, and 10 sigma away if the
    direction is kept."""
    rng = np.random.default_rng(3)
    representations = rng.normal(size=(500, 6))
    representations[:, 4:] *= 1e-4
    scores = rng.normal(size=500)
    sets = ReferenceSets.build(scores, representations, anomaly_ratio=0.5)

    moved = representations[sets.moderate_indices][:1].copy()
    moved[0, 4] += 1e-3

    assert sets.admits(moved, "moderate", level=0.05).all()


def test_the_distance_matches_the_pairwise_definition():
    """`admits` computes (q - r)' C (q - r) for every query and reference pair. It is done as
    matrix products, not by building the (B, R, D) difference tensor (about 600 MB per batch at
    SMD's size); the two must agree, including for a covariance that is not symmetric."""
    from scipy.stats import chi2

    rng = np.random.default_rng(5)
    representations = rng.normal(size=(300, 8))
    sets = ReferenceSets.build(rng.normal(size=300), representations, anomaly_ratio=1.0)
    sets.cov_inv = sets.cov_inv + 0.01 * rng.normal(size=sets.cov_inv.shape)
    query = rng.normal(size=(40, 8)) * 1.5
    reference = representations[sets.moderate_indices]

    delta = query[:, None, :] - reference[None, :, :]
    distance = np.einsum("brd,de,bre->br", delta, sets.cov_inv, delta)
    expected = (distance < chi2.ppf(0.05, df=8)).any(axis=1)

    assert 0 < expected.sum() < len(expected), "the fixture must admit some and reject some"
    assert (sets.admits(query, "moderate", level=0.05) == expected).all()


def test_a_window_far_from_every_reference_is_not_admitted():
    """Admission is a chi-squared test on the Mahalanobis distance to the reference
    representations; something far from all of them fails it."""
    rng = np.random.default_rng(1)
    representations = rng.normal(size=(200, 4))
    scores = rng.normal(size=200)
    sets = ReferenceSets.build(scores, representations, anomaly_ratio=0.5)

    near = representations[sets.moderate_indices][:1]
    far = np.full((1, 4), 50.0)

    assert sets.admits(near, "moderate", level=0.05).all()
    assert not sets.admits(far, "moderate", level=0.05).any()


def test_the_score_side_decides_which_reference_set_a_window_is_tested_against():
    """Hard candidates sit above the threshold, moderate below it
    (`adapter_candi.py:195` and `:216`)."""
    detector, x = _fitted_detector()
    scores = np.zeros(len(x))
    strategy = _strategy(detector, x, scores_below=True)

    hard, moderate = strategy.curate(x, np.full(len(x), -1e6))   # far below the threshold
    assert not hard.any(), "a window below the threshold was curated as hard"

    hard, moderate = strategy.curate(x, np.full(len(x), 1e6))    # far above it
    assert not moderate.any(), "a window above the threshold was curated as moderate"


def test_nothing_is_learned_until_the_buffer_fills():
    """Updates run once MIN_SAMPLES have accumulated, then the buffer clears
    (`adapter_candi.py:248-267`)."""
    detector, x = _fitted_detector()
    strategy = _strategy(detector, x)
    strategy.min_samples = 8

    before = _params(detector)
    strategy.update(detector, x[:3], np.zeros(3))
    assert _unchanged(before, _params(detector)), "adapted on three samples, minimum eight"

    for start in range(0, 16, 4):
        strategy.update(detector, x[start:start + 4], np.zeros(4))
    assert not _unchanged(before, _params(detector)), "the buffer filled and nothing was learned"
    assert strategy.buffered("moderate") < strategy.min_samples, "the buffer was not cleared"


def test_the_backbone_is_frozen_while_the_side_networks_learn():
    """SANA trains; the model it wraps does not (`adapter_candi.py:110-118`). Every deep
    detector adapts under CANDI, not only the MLP CANDI itself ran."""
    for key in DEEP:
        detector, x = _fitted_detector(key=key)
        strategy = _strategy(detector, x)
        strategy.min_samples = 4

        backbone = [p.detach().clone() for p in detector.model_obj.parameters()]
        side = [p.detach().clone() for p in detector.sana_in.parameters()]

        for start in range(0, len(x), 4):
            strategy.update(detector, x[start:start + 4], np.zeros(4))
        assert sum(strategy.admitted.values()) >= strategy.min_samples, \
            f"{key}: mining admitted {strategy.admitted}, the buffer never filled"

        assert all(torch.allclose(b, p)
                   for b, p in zip(backbone, detector.model_obj.parameters())), \
            f"{key}: the frozen backbone moved"
        assert any(not torch.allclose(b, p)
                   for b, p in zip(side, detector.sana_in.parameters())), \
            f"{key}: the side network did not learn"


def test_every_deep_detector_offers_a_unit_length_representation():
    """FPM measures distance in the backbone's latent space, L2-normalised
    (`reference/CANDI/models/mlp/modeling_mlp.py:60-72`): the encoder output for the MLP
    and USAD, the encoder's last hidden state for the LSTM autoencoder."""
    for key in DEEP:
        detector, x = _fitted_detector(key=key)
        z = detector.representations(x[:5])
        assert z.shape == (5, 8), f"{key}: representation is {z.shape}"
        assert np.allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-5), f"{key}: not unit length"


def test_the_side_networks_reach_every_deep_detectors_scores():
    """Attached at gating 0 they change nothing; once the gate opens, both the scores and
    the representation FPM curates on move."""
    for key in DEEP:
        detector, x = _fitted_detector(key=key)
        scores, z = detector.point_scores(x), detector.representations(x)

        detector.attach_side_networks(SANA, gating_init=0.0)
        assert np.allclose(scores, detector.point_scores(x), atol=1e-6), f"{key}: not a no-op"

        with torch.no_grad():
            detector.sana_in.gating.fill_(0.5)
            detector.sana_out.gating.fill_(0.5)
        assert not np.allclose(scores, detector.point_scores(x)), f"{key}: SANA never reached it"
        assert not np.allclose(z, detector.representations(x)), f"{key}: FPM never sees sana_in"


def test_a_gated_side_network_starts_as_a_no_op():
    """`dec_out * tanh(gating)` with gating initialised to 0 means SANA contributes
    nothing until it has learned something (`adapter_candi.py:54`)."""
    from tsad.adaptation.sana import SANA

    sana = SANA(n_var=N_FEAT, window=WINDOW, gating_init=0.0)
    x = torch.randn(4, WINDOW, N_FEAT)
    assert torch.allclose(sana(x), torch.zeros_like(x))


def test_sana_computes_what_candis_own_sana_computes():
    """Differential test against the reference class itself: CANDI's `TCN_iTrans` SANA
    (`reference/CANDI/tta/candi/adapter_candi.py:15-101`, the variant its paper describes
    as temporal convolution plus inter-variable attention) with its default sizes
    (`reference/CANDI/config.py:133-141`). Its weights must load into ours unchanged, and
    the two must produce the same output."""
    from tsad.adaptation.sana import SANA

    reference_sana = _reference_sana_class()
    n_var, window, gating = 4, 10, 0.5
    cfg = SimpleNamespace(
        SANA=SimpleNamespace(TYPE="TCN_iTrans", d_model=512, n_heads=8, e_layers=1, d_ff=512,
                             dropout=0.0, activation="gelu", output_attention=True),
        DATA=SimpleNamespace(N_VAR=n_var, WIN_SIZE=window),
        TEST=SimpleNamespace(TTA=SimpleNamespace(CANDI=SimpleNamespace(GATING_INIT=gating))),
    )
    torch.manual_seed(0)
    theirs = reference_sana(cfg).eval()
    with torch.no_grad():   # freshly initialised LayerNorms are identities; perturb them all
        for param in theirs.parameters():
            param.add_(0.1 * torch.randn_like(param))
    ours = SANA(n_var=n_var, window=window, gating_init=gating).eval()
    ours.load_state_dict(theirs.state_dict(), strict=True)

    x = torch.randn(3, window, n_var)
    with torch.no_grad():
        assert torch.allclose(ours(x), theirs(x), atol=1e-5), "SANA diverges from CANDI's"


def test_candi_and_m2n2_each_adapt_at_their_own_learning_rate():
    """The two methods' own untuned settings differ (M2N2 SGD 1e-3,
    `reference/M2N2/cfgs/test_defaults.yaml`; CANDI 0.01,
    `reference/CANDI/TSB-AD/TSB_AD/HP_list.py:122`), so one shared `tta.lr` cannot hold
    both."""
    import dataclasses

    from tsad.adaptation import TTACalibration, TTAManager
    from tsad.config import ExperimentConfig

    base = ExperimentConfig()
    cfg = dataclasses.replace(
        base,
        preprocess=dataclasses.replace(base.preprocess, window=WINDOW),
        tta=dataclasses.replace(base.tta, lr=1e-3),
        candi=dataclasses.replace(base.candi, lr=0.01),
    )
    for method, expected in (("m2n2", 1e-3), ("candi", 0.01)):
        detector, x = _fitted_detector()
        point_scores = detector.point_scores(x)
        calibration = {detector.model_name: TTACalibration(
            point_scores=point_scores, windows=x, scores=point_scores.ravel(),
            gate_tau=float(np.quantile(point_scores, 0.99)),
        )}
        manager = TTAManager(
            dataclasses.replace(cfg.tta, method=method), cfg.candi, WINDOW, calibration
        )
        strategy = manager._get_strategy(detector)
        lr = strategy.optimizer_for(detector).param_groups[0]["lr"]
        assert lr == expected, f"{method} adapts at {lr}, expected {expected}"


def test_restore_detaches_the_side_networks_and_unfreezes_the_backbone():
    """A scenario after a CANDI one must score the fitted detector, not one still wrapped in
    the last scenario's trained side-networks."""
    detector, x = _fitted_detector()
    fitted = detector.point_scores(x)
    strategy = _strategy(detector, x)
    strategy.min_samples = 4
    for start in range(0, len(x), 4):
        strategy.update(detector, x[start:start + 4], np.zeros(4))
    assert not np.allclose(fitted, detector.point_scores(x)), "adaptation changed nothing"

    detector.restore()

    assert detector.sana_in is None and detector.sana_out is None
    assert all(p.requires_grad for p in detector.model_obj.parameters())
    assert np.allclose(fitted, detector.point_scores(x)), "restore left the detector adapted"


def test_the_reference_sets_are_built_through_the_attached_side_network():
    """The reference attaches SANA, then takes the validation representations through it
    (`adapter_candi.py:109-125`); the test windows are measured in that same space."""
    detector, x = _fitted_detector()
    plain = detector.representations(x)
    strategy = CANDIStrategy(
        calibration_scores=np.linspace(0.0, 1.0, len(x)), threshold=0.5, lr=1e-2,
        cfg=CandiConfig(gating_init=1.0), detector=detector, val_inputs=x,
        val_scores=np.linspace(0.0, 1.0, len(x)),
    )
    assert not np.allclose(strategy.references.representations, plain),         "the reference sets were built without the side-network"
    assert np.allclose(strategy.references.representations, detector.representations(x))


def test_the_side_networks_are_attached_before_the_first_batch_is_scored():
    """The reference builds the adapter, and with it SANA, before the stream starts
    (`predictor.py:55-67`), so batch 0 is scored through the side networks. A manager that
    builds its strategy on the first update scores that batch without them."""
    from tsad.adaptation.manager import TTACalibration, TTAManager

    detector, x = _fitted_detector()
    point = np.asarray(detector.point_scores(x))
    calibration = {detector.model_name: TTACalibration(
        point_scores=point, windows=x, scores=point.reshape(-1), gate_tau=float(np.median(point)))}
    manager = TTAManager(TTAConfig(method="candi", enabled=True, detrend=False),
                         CandiConfig(gating_init=0.5), WINDOW, calibration)
    assert detector.sana_in is None

    manager.prepare(detector)

    assert detector.sana_in is not None and detector.sana_out is not None


def test_mining_is_off_only_for_the_detectors_named_in_fpm_off_for():
    from tsad.adaptation.manager import TTACalibration, TTAManager

    for off, expected in (([], True), (["not this one"], True), (None, False)):
        detector, x = _fitted_detector()
        point = np.asarray(detector.point_scores(x))
        calibration = {detector.model_name: TTACalibration(
            point_scores=point, windows=x, scores=point.reshape(-1), gate_tau=float(np.median(point)))}
        names = [detector.model_name] if off is None else off
        manager = TTAManager(TTAConfig(method="candi", enabled=True, detrend=False),
                             CandiConfig(fpm_off_for=names), WINDOW, calibration)
        assert manager._get_strategy(detector).cfg.use_fpm is expected, (names, expected)


def test_a_frozen_row_gate_replaces_candis_own_curation_threshold():
    """S2 with one stream per static threshold: the row's `gate_tau` is CANDI's score threshold. Left unset, CANDI keeps
    its own (100 - anomaly_ratio)th percentile of the validation scores."""
    from tsad.adaptation.manager import TTACalibration, TTAManager

    detector, x = _fitted_detector()
    point = np.asarray(detector.point_scores(x))
    own = float(np.percentile(point.mean(axis=1), 100.0 - CandiConfig().anomaly_ratio))
    for replaces, expected in ((False, own), (True, 123.0)):
        detector.restore()
        calibration = {detector.model_name: TTACalibration(
            point_scores=point, windows=x, scores=point.reshape(-1), gate_tau=123.0, gate_replaces_curation=replaces)}
        manager = TTAManager(TTAConfig(method="candi", enabled=True, detrend=False), CandiConfig(), WINDOW, calibration)
        assert np.isclose(manager._get_strategy(detector).threshold, expected), (replaces, expected)


def test_an_outside_decision_replaces_the_score_side_of_curation():
    """S4-gate: the streaming threshold's call decides which side a window is on, not the
    strategy's own score threshold."""
    detector, x = _fitted_detector()
    strategy = _strategy(detector, x)
    low_scores = np.full(len(x), -1e6)          # every window is far below CANDI's own threshold

    _, moderate = strategy.curate(x, low_scores)
    assert moderate.any(), "no window was curated as moderate by score alone"

    hard, moderate = strategy.curate(x, low_scores, normal=np.zeros(len(x), dtype=bool))
    assert not moderate.any(), "an outside 'anomalous' call still produced moderate windows"
    assert hard.any(), "an outside 'anomalous' call produced no hard candidates"

    result = strategy.update(detector, x[:4], np.zeros((4, WINDOW)),
                             external_mask=np.zeros((4, WINDOW), dtype=bool))
    assert result.update_mask.shape == (4,)


def test_the_test_time_optimizer_carries_candis_weight_decay():
    """`reference/CANDI/config.py:91-96`, `models/optimizer.py:9-16`: SGD, momentum 0.9,
    Nesterov, weight decay 1e-4; the shipped `results/SMD_*/MLP/*/config.txt` agree."""
    detector, x = _fitted_detector()
    strategy = _strategy(detector, x)
    group = strategy.optimizer_for(detector).param_groups[0]
    assert group["weight_decay"] == CFG.weight_decay == 1e-4, group["weight_decay"]
    assert group["momentum"] == 0.9 and group["nesterov"]


def test_the_or_rule_admits_every_normal_window_and_latent_near_flagged_ones():
    """`moderate_rule="or"`: moderate = gate says normal OR latent near the moderate set;
    "and" (CANDI's own) needs both. The hard side is the same under both rules."""
    from dataclasses import replace
    detector, x = _fitted_detector()
    strategy = _strategy(detector, x)
    normal = np.arange(len(x)) % 2 == 0
    near = strategy.references.admits(strategy._detector_representations(x), "moderate", CFG.chi2_level)

    hard_and, moderate_and = strategy.curate(x, np.zeros(len(x)), normal=normal)
    strategy.cfg = replace(CFG, moderate_rule="or")
    hard_or, moderate_or = strategy.curate(x, np.zeros(len(x)), normal=normal)
    assert CFG.moderate_rule == "and"
    assert (moderate_and == (near & normal)).all()
    assert (moderate_or == (near | normal)).all()
    assert (hard_and == hard_or).all()


def test_the_test_time_gradient_is_clipped_at_the_papers_norm():
    """The CANDI paper clips the test-time gradient at norm 0.5 (`reference/CANDI/config.py:97-98`
    declares it; the released adapter never applies it)."""
    detector, x = _fitted_detector()
    strategy = _strategy(detector, x)
    optimizer = strategy.optimizer_for(detector)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    optimizer.zero_grad()
    (sum((p * 1e6).sum() for p in params)).backward()
    optimizer.step()
    norm = float(torch.norm(torch.stack([p.grad.norm() for p in params])))
    assert CFG.grad_clip == 0.5 and norm <= 0.5 + 1e-5, norm


def test_contamination_counts_a_per_window_mask_against_window_labels():
    """CANDI's mask has one entry per window; the labels have one per time step. A selected
    window is contaminated if any of its steps is anomalous, not only its first."""
    from experiments.cells.streaming import _UpdateStats
    from tsad.adaptation.base import TTAUpdateResult

    labels = np.zeros((2, WINDOW), dtype=int)
    labels[0, -1] = 1                               # window 0: anomaly on its last step only
    stats = _UpdateStats()
    stats.add(TTAUpdateResult(selected_count=2, total_count=2,
                              update_mask=np.array([True, True])), labels)
    assert stats.contamination == 0.5, stats.contamination      # 1 of the 2 selected windows
    assert stats.anomalies_admitted == 1.0, stats.anomalies_admitted   # the one anomaly was used

    labels2 = np.zeros((4, WINDOW), dtype=int)
    labels2[0, -1] = 1
    labels2[3, 0] = 1                               # two anomalous windows, one of them not selected
    stats = _UpdateStats()
    stats.add(TTAUpdateResult(selected_count=3, total_count=4,
                              update_mask=np.array([True, True, True, False])), labels2)
    assert abs(stats.contamination - 1 / 3) < 1e-12, stats.contamination   # 1 of 3 selected
    assert stats.anomalies_admitted == 0.5, stats.anomalies_admitted        # 1 of 2 anomalies

    stats = _UpdateStats()                          # a per-timestep mask still lines up per step
    mask = np.zeros((2, WINDOW), dtype=bool)
    mask[0, -1] = True
    stats.add(TTAUpdateResult(selected_count=1, total_count=2 * WINDOW, update_mask=mask), labels)
    assert stats.contamination == 1.0, stats.contamination      # the one selected step is anomalous
    assert stats.anomalies_admitted == 1.0, stats.anomalies_admitted


def _reference_sana_class():
    """Import CANDI's SANA without writing into `reference/`. Its attention module imports
    `reformer_pytorch` at module level for a class SANA never uses, so that is stubbed."""
    import types

    sys.dont_write_bytecode = True
    candi_root = str(ROOT / "reference" / "CANDI")
    if candi_root not in sys.path:
        sys.path.append(candi_root)
    sys.modules.setdefault("reformer_pytorch", types.SimpleNamespace(LSHSelfAttention=None))
    from tta.candi.adapter_candi import SANA as ReferenceSANA
    return ReferenceSANA


def _strategy(detector, x_val, scores_below=False):
    scores = np.linspace(0.0, 1.0, len(x_val))
    return CANDIStrategy(
        calibration_scores=scores,
        threshold=0.5,
        lr=1e-2,
        cfg=CFG,
        detector=detector,
        val_inputs=x_val,
        val_scores=scores,
    )


def _params(detector):
    return [p.detach().clone() for p in detector.sana_in.parameters()]


def _unchanged(before, after):
    return all(torch.allclose(b, a) for b, a in zip(before, after))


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
    print("\nall CANDI checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
