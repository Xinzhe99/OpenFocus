"""Lightweight stdlib-only runtime hook registry for optional desktop Qt bridges.

Keeping these registries in a stdlib-only leaf avoids eagerly importing heavy
imaging modules (NumPy, OpenCV, Pillow) when desktop startup wires Qt adapters.
"""
from __future__ import annotations

from typing import Any

_display_color_backend: tuple[Any, Any, Any] | None = None
_display_color_listeners: list[Any] = []
_value_codecs: dict[str, tuple[type, Any, Any]] = {}
_standard_location_resolver: Any = None


def register_standard_location_resolver(resolver: Any) -> None:
    """Register a desktop standard-location resolver (e.g. Qt QStandardPaths)."""
    global _standard_location_resolver
    _standard_location_resolver = resolver


def get_standard_location_resolver() -> Any:
    return _standard_location_resolver


def register_display_color_backend(is_available: Any, make_transform: Any, apply_transform: Any) -> None:
    """Register an accelerated desktop display color backend (e.g. Qt 6.8+ QColorSpace)."""
    global _display_color_backend
    _display_color_backend = (is_available, make_transform, apply_transform)
    for listener in list(_display_color_listeners):
        listener()


def get_display_color_backend() -> tuple[Any, Any, Any] | None:
    return _display_color_backend


def add_display_color_listener(listener: Any) -> None:
    if listener not in _display_color_listeners:
        _display_color_listeners.append(listener)


def register_value_codec(kind: str, cls: type, encode_fn: Any, decode_fn: Any) -> None:
    """Register an external value codec (e.g. Qt QRect/QRectF) for cross-process transfer."""
    _value_codecs[kind] = (cls, encode_fn, decode_fn)


def get_value_codecs() -> dict[str, tuple[type, Any, Any]]:
    return _value_codecs


def match_value_codec(value: Any) -> tuple[str, Any] | None:
    for kind, (cls, encode_fn, _decode_fn) in _value_codecs.items():
        if isinstance(value, cls):
            return kind, encode_fn
    return None
