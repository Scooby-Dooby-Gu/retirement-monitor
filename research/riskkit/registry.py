"""Strategies register themselves on import, so the CLI and the contract tests find every one."""
from __future__ import annotations

_REGISTRY: dict[str, type] = {}


def register(cls):
    if not getattr(cls, "name", None) or not getattr(cls, "paper", None):
        raise TypeError(f"{cls.__name__} needs a `name` and a `paper` before it can be registered")
    if cls.name in _REGISTRY:
        raise ValueError(f"duplicate strategy name {cls.name!r}")
    _REGISTRY[cls.name] = cls
    return cls


def _load():
    from . import strategies  # noqa: F401  (imports every module in strategies/)


def get(name: str):
    _load()
    return _REGISTRY[name]


def all_strategies() -> dict[str, type]:
    _load()
    return dict(sorted(_REGISTRY.items()))
