"""`--set path=value` walks the typed config tree, coerces by field type, and fails loudly.

The tests speak through `apply_override` (one override) and `apply_overrides` (a list, the
way `run.py` hands over the repeated flag), against the real baseline preset so a renamed
field breaks a test here rather than a run.

Run: python tests/test_config_override.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ExperimentConfig, LSTMAEParams  # noqa: E402
from tsad.configs.m2n2 import cfg as BASE  # noqa: E402
from tsad.overrides import OverrideError, apply_override, apply_overrides  # noqa: E402


def fails(cfg, text):
    try:
        apply_override(cfg, text)
    except OverrideError as exc:
        return str(exc)
    raise AssertionError(f"{text!r} should have been rejected")


def test_a_dotted_path_reaches_a_section_field_and_leaves_the_input_untouched():
    new = apply_override(BASE, "threshold.pot_init_quantile=0.95")
    assert new.threshold.pot_init_quantile == 0.95
    assert BASE.threshold.pot_init_quantile == 0.98, "the input config was mutated"
    assert new.threshold.dspot_depth == BASE.threshold.dspot_depth


def test_values_are_coerced_by_the_field_type():
    assert apply_override(BASE, "train.epochs=3").train.epochs == 3
    assert isinstance(apply_override(BASE, "train.lr=1").train.lr, float)
    assert apply_override(BASE, "train.lr=1e-4").train.lr == 1e-4
    assert apply_override(BASE, "preprocess.scaler=minmax").preprocess.scaler == "minmax"
    assert apply_override(BASE, "data.dataset=ASD").data.dataset == "ASD"


def test_booleans_accept_true_and_false_in_any_case():
    assert apply_override(BASE, "tta.enabled=true").tta.enabled is True
    assert apply_override(BASE, "tta.detrend=False").tta.detrend is False


def test_optional_fields_take_none_or_a_value():
    assert apply_override(BASE, "threshold.score_norm=zscore").threshold.score_norm == "zscore"
    assert apply_override(BASE, "threshold.score_norm=none").threshold.score_norm is None


def test_a_list_is_comma_separated_with_optional_brackets():
    assert apply_override(BASE, "scenarios=s1,s2").scenarios == ["s1", "s2"]
    assert apply_override(BASE, "scenarios=[s1, s3]").scenarios == ["s1", "s3"]
    assert apply_override(BASE, "data.machines=3-4").data.machines == ["3-4"]
    assert apply_override(BASE, "threshold.static=q99.5,pot").threshold.static == ["q99.5", "pot"]


def test_a_detector_key_and_its_typed_params_are_reachable():
    new = apply_override(BASE, "models.ae_lstm.params.hidden=32")
    assert new.models["ae_lstm"].params == LSTMAEParams(hidden=32)
    assert new.models["ae_lstm"].enabled == BASE.models["ae_lstm"].enabled
    assert BASE.models["ae_lstm"].params.hidden == 64
    assert apply_override(BASE, "models.mlp.enabled=true").models["mlp"].enabled is True


def test_detector_sizes_are_the_ones_chosen_2026_10_13():
    """LSTM-AE hidden 64 (inside Malhotra's 40 to 90; AUROC 0.941 and 0.867 on 1-1 and 1-4, `scratch/results/lstm_hidden.csv`),
    USAD latent 38 (the USAD paper's SMD value, Table 7, and M2N2's SMD scripts)."""
    from tsad.config import USADParams
    assert LSTMAEParams().hidden == 64
    assert USADParams().latent_size == 38


def test_repeated_overrides_apply_in_order_and_the_last_one_wins():
    new = apply_overrides(BASE, ["train.epochs=2", "train.lr=0.5", "train.epochs=7"])
    assert (new.train.epochs, new.train.lr) == (7, 0.5)
    assert apply_overrides(BASE, []) == BASE


def test_a_value_may_contain_an_equals_sign_only_after_the_first():
    assert apply_override(BASE, "threshold.static=a=b").threshold.static == ["a=b"]


def test_an_unknown_path_fails_and_names_the_choices():
    msg = fails(BASE, "threshold.pot_init_quantil=0.95")
    assert "pot_init_quantil" in msg and "pot_init_quantile" in msg, msg
    assert "nosuch" in fails(BASE, "nosuch.field=1")
    assert "nosuch" in fails(BASE, "models.nosuch.enabled=true")
    assert "bogus" in fails(BASE, "models.ae_lstm.params.bogus=1"), "a field of another detector"


def test_a_value_that_does_not_convert_fails():
    assert "train.epochs" in fails(BASE, "train.epochs=ten")
    assert "train.epochs" in fails(BASE, "train.epochs=1.5")
    assert "tta.enabled" in fails(BASE, "tta.enabled=maybe")
    assert "minmaxx" in fails(BASE, "preprocess.scaler=minmaxx")
    assert "train.lr" in fails(BASE, "train.lr=")


def test_a_path_must_end_at_a_leaf_value():
    assert "section" in fails(BASE, "threshold=1")
    assert "section" in fails(BASE, "models=1")
    assert "section" in fails(BASE, "models.mlp=1")
    assert "train.epochs" in fails(BASE, "train.epochs.deeper=1"), "descended into an int"


def test_malformed_overrides_fail():
    assert "=" in fails(BASE, "train.epochs")
    assert "path" in fails(BASE, "=3")
    assert "path" in fails(BASE, "train..epochs=3")


def test_every_leaf_of_the_config_tree_is_reachable():
    """A field the walker cannot reach breaks the promise that nothing needs a code edit."""
    import dataclasses

    def leaves(obj, prefix):
        if dataclasses.is_dataclass(obj):
            for f in dataclasses.fields(obj):
                yield from leaves(getattr(obj, f.name), f"{prefix}{f.name}.")
        elif isinstance(obj, dict):
            for key, value in obj.items():
                yield from leaves(value, f"{prefix}{key}.")
        else:
            yield prefix[:-1], obj

    def text(value):
        if isinstance(value, list):
            return ",".join(map(str, value))
        return "none" if value is None else str(value)

    count = 0
    for path, value in leaves(BASE, ""):
        assert apply_override(BASE, f"{path}={text(value)}") == BASE, path
        count += 1
    assert count > 40, count
    assert isinstance(BASE, ExperimentConfig)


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
    print("\nall config override checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
