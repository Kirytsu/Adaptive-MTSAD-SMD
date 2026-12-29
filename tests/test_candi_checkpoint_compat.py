"""Can CANDI's own published MLP checkpoints load into this project's MLP port?

Same architecture (`reference/CANDI/models/mlp/modeling_mlp.py`'s `Encoder`/`Decoder` are
three `Linear`+`ReLU` stages at the same sizes as `tsad/detectors/mlp.py`'s `_Encoder`/
`_Decoder`), but named submodules there (`linear1`, `linear2`, `linear3`) versus a
`nn.Sequential` here (`net.0`, `net.2`, `net.4`) — so `load_state_dict` needs a key rename,
never a weight change. This test remaps the keys and checks the two models agree on the
same input, which only holds if the remap lines up every weight with its rightful layer.

Run: python tests/test_candi_checkpoint_compat.py
"""
import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.configs.m2n2 import cfg as baseline_cfg  # noqa: E402
from tsad.detectors.mlp import MLPModel  # noqa: E402

CHECKPOINT = ROOT / "reference" / "CANDI" / "results" / "SMD_2-1" / "MLP" / "checkpoint_best.pth"


def _reference_mlp_class():
    path = ROOT / "reference" / "CANDI" / "models" / "mlp" / "modeling_mlp.py"
    spec = importlib.util.spec_from_file_location("_reference_modeling_mlp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MLP


def _remap(reference_state: dict) -> dict:
    """`{encoder,decoder}.linear{1,2,3}` -> `{encoder,decoder}.net.{0,2,4}` (the `ReLU`
    between them takes the odd Sequential indices and owns no parameters)."""
    index = {"linear1": 0, "linear2": 2, "linear3": 4}
    remapped = {}
    for key, value in reference_state.items():
        stage, linear, suffix = key.split(".")
        remapped[f"{stage}.net.{index[linear]}.{suffix}"] = value
    return remapped


def _load_cfg(ckpt: dict) -> dict:
    """The checkpoint stores its yacs config as a YAML dump (`str`), not a live object."""
    return yaml.safe_load(ckpt["cfg"])


def test_the_published_checkpoints_config_matches_the_thesis_preset():
    """The checkpoint was trained at CANDI's own window/latent/variable-count — the values
    the thesis grid's baseline preset independently settled on for SMD."""
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    trained_cfg = _load_cfg(ckpt)
    assert trained_cfg["DATA"]["WIN_SIZE"] == baseline_cfg.preprocess.window
    assert trained_cfg["MLP"]["Z_SIZE"] == baseline_cfg.models["mlp"].params.latent_dim
    n_var = trained_cfg["DATA"]["N_VAR"]
    assert n_var == 38, "SMD's variable count changed underneath this test"


def test_the_checkpoint_loads_into_our_port_and_agrees_with_candis_own_model():
    ReferenceMLP = _reference_mlp_class()
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    trained_cfg = _load_cfg(ckpt)
    window = trained_cfg["DATA"]["WIN_SIZE"]
    n_var = trained_cfg["DATA"]["N_VAR"]
    latent = trained_cfg["MLP"]["Z_SIZE"]

    reference_cfg = SimpleNamespace(
        DATA=SimpleNamespace(WIN_SIZE=window, N_VAR=n_var),
        MLP=SimpleNamespace(Z_SIZE=latent),
    )
    reference_model = ReferenceMLP(reference_cfg).eval()
    reference_model.load_state_dict(ckpt["model_state"], strict=True)

    ours = MLPModel(input_size=window * n_var, latent_size=latent).eval()
    ours.load_state_dict(_remap(ckpt["model_state"]), strict=True)

    x = torch.randn(4, window, n_var)
    with torch.no_grad():
        theirs_out = reference_model(x)
        ours_out = ours(x.reshape(x.shape[0], -1)).reshape(x.shape)
    assert torch.allclose(ours_out, theirs_out, atol=1e-5), \
        "loaded checkpoint diverges from CANDI's own model — the key remap is wrong"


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
    print("\nall CANDI checkpoint compatibility checks pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
