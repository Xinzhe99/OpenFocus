"""Lazy JSON catalog loader for OpenFocus localization tables."""
from __future__ import annotations

from functools import cache
import json
from pathlib import Path
from typing import Any

_CATALOG_DIR = Path(__file__).resolve().parent / "catalog"


def load_catalog(name: str) -> Any:
    """Return the parsed JSON payload from ``locales/catalog/{name}.json``."""
    return json.loads((_CATALOG_DIR / f"{name}.json").read_text(encoding="utf-8"))


@cache
def _shared_catalog(name: str) -> dict[str, Any]:
    return load_catalog(name)


def load_base_pack(code: str) -> dict[str, str]:
    """Load a core language pack dictionary from ``locales/catalog/base/``."""
    return load_catalog(f"base/{code}")


def load_gallery_pack(code: str) -> dict[str, str]:
    """Load a Gallery/Community language dictionary from ``locales/catalog/gallery/``."""
    return load_catalog(f"gallery/{code}")


def load_feature(name: str) -> Any:
    """Return a cached feature localization section from ``locales/catalog/features.json``."""
    return _shared_catalog("features")[name]


def load_context_help() -> dict[str, Any]:
    """Return cached context-help topic catalogs from ``locales/catalog/context_help.json``."""
    return _shared_catalog("context_help")
