"""Every field declared in ExperimentConfig must be read by the code it configures.

A field nobody reads looks like a decided experimental choice but changes nothing, which
is how six parameters silently drifted from their documented values. This test reads the
package as data, so it does not depend on any module's internals.

Config is read as `<something>.<section>.<field>`, through a local alias, or through a
parameter annotated with the section's own type:

    window = self.ctx.cfg.preprocess.window      # direct
    pre = self.ctx.cfg.preprocess; pre.window    # one-level alias
    def __init__(self, cfg: ThresholdConfig)     # a section handed to a module

Each detector's own params dataclass (`ModelParams` subclass, `tsad/config.py`) is a section
too, named by its class: a module that annotates a parameter with it and reads
`params.<field>` counts, and the pair is matched per file, so `LSTMAEParams.hidden` is not
covered by `GRUAEParams.hidden` being read.

One limitation, stated rather than papered over: a field that is read and then discarded
(assigned into a dict nobody consumes) counts as read here.

Run: python tests/test_config_coverage.py
"""
import ast
import dataclasses
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tsad.config import ExperimentConfig  # noqa: E402
from tsad.detectors.registry import DETECTORS  # noqa: E402

# Where config is declared rather than consumed.
DECLARATION_ONLY = {ROOT / "tsad" / "config.py", *(ROOT / "tsad" / "configs").glob("*.py")}

# Fields whose consumer is not written yet. Each must say what removes the
# waiver; an entry without one is a dead field wearing a disguise.
WAIVERS: dict[str, str] = {}
SEARCH_ROOTS = [ROOT / "tsad", ROOT / "experiments", ROOT / "run.py"]


def params_classes() -> dict[str, type]:
    """Class name -> detector params dataclass, one per class the registry names."""
    return {entry[4].__name__: entry[4] for entry in DETECTORS.values()}


def config_fields() -> dict[str, set[str]]:
    """Section name -> leaf field names, from the dataclass tree itself."""
    sections: dict[str, set[str]] = {
        name: {f.name for f in dataclasses.fields(cls)} for name, cls in params_classes().items()
    }
    for field in dataclasses.fields(ExperimentConfig):
        if dataclasses.is_dataclass(field.type) or hasattr(field.type, "__dataclass_fields__"):
            sections[field.name] = {f.name for f in dataclasses.fields(field.type)}
        else:
            sections.setdefault("", set()).add(field.name)
    return sections


def section_types() -> dict[str, str]:
    """Section type name -> section name, e.g. 'ThresholdConfig' -> 'threshold'. A detector's
    params class is its own section, named by the class."""
    types = {
        field.type if isinstance(field.type, str) else field.type.__name__: field.name
        for field in dataclasses.fields(ExperimentConfig)
        if dataclasses.is_dataclass(field.type) or hasattr(field.type, "__dataclass_fields__")
    }
    return {**types, **{name: name for name in params_classes()}}


def _chain(node: ast.Attribute) -> list[str]:
    """Attribute chain as names, e.g. self.cfg.train.lr -> ['self','cfg','train','lr']."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def accessed_pairs() -> set[tuple[str, str]]:
    """(section, field) pairs read anywhere outside the declaration files."""
    pairs: set[tuple[str, str]] = set()
    files = []
    for root in SEARCH_ROOTS:
        files.extend([root] if root.is_file() else root.rglob("*.py"))

    for path in files:
        if path in DECLARATION_ONLY:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))

        # alias -> section, for `pre = ...cfg.preprocess` and for a parameter annotated
        # with the section's type, which is how a module is handed one section.
        aliases: dict[str, str] = {}
        types = section_types()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
                    annotation = arg.annotation
                    name = getattr(annotation, "id", None) or getattr(annotation, "attr", None)
                    if name in types:
                        aliases[arg.arg] = types[name]
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
                chain = _chain(node.value)
                if "cfg" in chain and chain[-1] != "cfg":
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            aliases[target.id] = chain[-1]

        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            chain = _chain(node)
            if len(chain) >= 2:
                head, field = chain[-2], chain[-1]
                pairs.add((head, field))
                if head in aliases:
                    pairs.add((aliases[head], field))
                if head == "cfg":
                    pairs.add(("", field))
    return pairs


def main() -> int:
    pairs = accessed_pairs()
    dead = []
    for section, fields in config_fields().items():
        for field in sorted(fields):
            name = f"{section + '.' if section else ''}{field}"
            if (section, field) not in pairs and name not in WAIVERS:
                dead.append(name)

    if dead:
        print(f"FAIL: {len(dead)} config field(s) declared but never read:")
        for name in dead:
            print(f"  - {name}")
        return 1
    print(f"OK: every ExperimentConfig field is read ({len(pairs)} attribute pairs scanned)")
    for name, why in WAIVERS.items():
        print(f"  waived: {name} -> {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
