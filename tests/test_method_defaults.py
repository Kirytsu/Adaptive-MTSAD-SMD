"""Each adaptation method has its own stream batch and detrender default: M2N2 streams at
batch 1 with the detrender on, CANDI at 256 with it off. The batch is read through
`ExperimentPipeline.stream_batch`, the detrender default is set by `--tta candi` in
`experiments.overrides.build_config`, and the CANDI reproduction preset keeps its values.

Run: python tests/test_method_defaults.py
"""
import argparse
import dataclasses
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.overrides import build_config  # noqa: E402
from tsad.configs import candi as repro_candi  # noqa: E402
from experiments.runner import ExperimentPipeline  # noqa: E402
from tsad.config import CandiConfig, ExperimentConfig, TTAConfig  # noqa: E402


def _batch(cfg: ExperimentConfig) -> int:
    return ExperimentPipeline(cfg, "SMD", "x").stream_batch


def _cli(**flags) -> ExperimentConfig:
    ns = dict(preset="m2n2", machine=None, machines=None, scenario=None, tta=None,
              detrend=None, seed=None, target_fpr=None, models=None, overrides=[])
    ns.update(flags)
    return build_config(argparse.Namespace(**ns))


def test_stream_batch_follows_the_method():
    m2n2 = ExperimentConfig(tta=TTAConfig(method="m2n2", batch_size=3))
    assert _batch(m2n2) == 3
    candi = ExperimentConfig(tta=TTAConfig(method="candi"))
    assert _batch(candi) == 256
    assert _batch(dataclasses.replace(candi, candi=CandiConfig(batch_size=5))) == 5


def test_stream_batch_ignores_enabled():
    for method, expected in (("m2n2", 1), ("candi", 256)):
        for enabled in (True, False):
            cfg = ExperimentConfig(tta=TTAConfig(method=method, enabled=enabled))
            assert _batch(cfg) == expected, (method, enabled)


def test_defaults_are_each_methods_own():
    assert TTAConfig().batch_size == 1
    assert CandiConfig().batch_size == 256
    assert re.search(r"_C\.TEST\.BATCH_SIZE\s*=\s*256",
                     (ROOT / "reference" / "CANDI" / "config.py").read_text(encoding="utf-8"))


def test_the_candi_reproduction_keeps_its_batch_and_detrender():
    candi = repro_candi.build("2-1", 5.0)
    assert _batch(candi) == 256 and candi.tta.detrend is False


def test_tta_candi_turns_the_detrender_off():
    cfg = _cli(tta="candi")
    assert cfg.tta.method == "candi" and cfg.tta.enabled and cfg.tta.detrend is False
    assert _batch(cfg) == 256


def test_explicit_flags_win_over_the_method_rule():
    assert _cli(tta="candi", detrend="on").tta.detrend is True
    assert _cli(tta="candi", overrides=["tta.detrend=true"]).tta.detrend is True
    assert _cli(tta="m2n2", detrend="off").tta.detrend is False


def test_tta_m2n2_and_baseline_keep_the_detrender_on():
    assert _cli(tta="m2n2").tta.detrend is True
    base = _cli()
    assert base.tta.method == "m2n2" and base.tta.detrend is True
    assert _batch(_cli(tta="m2n2")) == 1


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
    print("\nall method default checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
