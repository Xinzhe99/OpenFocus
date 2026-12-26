"""Lightweight live-preview constants shared by CLI parsers and the engine."""
from __future__ import annotations

PREVIEW_SIZES: dict[str, int] = {"small": 480, "medium": 720, "large": 1024}
DEFAULT_PREVIEW_SIZE: str = "medium"
LIVE_PREVIEW_METHODS: tuple[str, ...] = ("openfocus_a", "openfocus_b", "openfocus_c")
LIVE_PREVIEW_CLASSIC_METHODS: tuple[str, ...] = ("guided_filter", "gfgfgf", "dct", "dtcwt")
