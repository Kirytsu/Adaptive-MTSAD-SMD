"""`--set path=value`: override one field of an `ExperimentConfig`, by dotted path.

The path walks the dataclass tree (`threshold.pot_init_quantile`) and the `models` dict by
detector name (`models.ae_lstm.params.hidden`); each step is resolved from the instance in
hand, so a detector's params are checked against that detector's own class. The value is
coerced by the target field's type hint: int, float, bool, str, Literal, Optional (`none`
sets None) and list (comma-separated, optional brackets). An unknown path, a value that
does not convert, or a path that stops at a section instead of a value raises
`OverrideError`, before any run starts. Nothing is mutated; each call returns a new config.
"""
from __future__ import annotations

import dataclasses
import types
import typing
from typing import Any

from tsad.config import ExperimentConfig


class OverrideError(ValueError):
    pass


_TRUE, _FALSE = {"true", "yes", "on", "1"}, {"false", "no", "off", "0"}


def _coerce(hint: Any, raw: str, path: str) -> Any:
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    try:
        if origin in (typing.Union, types.UnionType):
            if raw.lower() in ("none", "null") and type(None) in args:
                return None
            (inner,) = [a for a in args if a is not type(None)]
            return _coerce(inner, raw, path)
        if origin is typing.Literal:
            for choice in args:
                if str(choice) == raw:
                    return choice
            raise ValueError(f"{raw!r} is not one of {list(args)}")
        if hint is bool:
            if raw.lower() in _TRUE:
                return True
            if raw.lower() in _FALSE:
                return False
            raise ValueError(f"{raw!r} is not a boolean (true/false)")
        if hint in (int, float, str):
            return hint(raw)
        if hint is list or origin is list:
            item = args[0] if args else str
            body = raw.strip()
            if body.startswith("[") and body.endswith("]"):
                body = body[1:-1]
            return [_coerce(item, part.strip(), path) for part in body.split(",") if part.strip()]
    except ValueError as exc:
        raise OverrideError(f"{path}: cannot read {raw!r} as {getattr(hint, '__name__', hint)}: {exc}") from None
    raise OverrideError(f"{path}: fields of type {hint} cannot be set from the command line")


def _set(obj: Any, parts: list[str], raw: str, path: str) -> Any:
    here = f"{path}.{parts[0]}" if path else parts[0]
    if dataclasses.is_dataclass(obj):
        fields = {f.name for f in dataclasses.fields(obj)}
        if parts[0] not in fields:
            raise OverrideError(f"{here}: unknown field; {type(obj).__name__} has {sorted(fields)}")
        child = getattr(obj, parts[0])
        if len(parts) == 1:
            if dataclasses.is_dataclass(child) or isinstance(child, dict):
                raise OverrideError(f"{here} is a section, not a value; set one of its fields")
            return dataclasses.replace(
                obj, **{parts[0]: _coerce(typing.get_type_hints(type(obj))[parts[0]], raw, here)}
            )
        return dataclasses.replace(obj, **{parts[0]: _set(child, parts[1:], raw, here)})
    if isinstance(obj, dict):
        if parts[0] not in obj:
            raise OverrideError(f"{here}: unknown entry; {path} has {sorted(obj)}")
        if len(parts) == 1:
            raise OverrideError(f"{here} is a section, not a value; set one of its fields")
        return {**obj, parts[0]: _set(obj[parts[0]], parts[1:], raw, here)}
    raise OverrideError(f"{path} is a {type(obj).__name__} value and has no field {parts[0]!r}")


def apply_override(cfg: ExperimentConfig, text: str) -> ExperimentConfig:
    """Apply one `path=value` override."""
    path, eq, raw = text.partition("=")
    if not eq:
        raise OverrideError(f"{text!r}: expected path=value")
    parts = path.strip().split(".")
    if not all(parts):
        raise OverrideError(f"{text!r}: empty path segment")
    return _set(cfg, parts, raw.strip(), "")


def apply_overrides(cfg: ExperimentConfig, texts: list[str]) -> ExperimentConfig:
    """Apply `path=value` overrides in order; a later one wins over an earlier."""
    for text in texts:
        cfg = apply_override(cfg, text)
    return cfg
