"""Precision contract shared by render, registration and fusion paths.

``fast`` is the universal default across GUI, CLI, batch, watch-folder, and
Python API workflows, enabling single-pass streaming alignment+fusion, GPU
zero-copy device ingest, reduced-DCT JPEG decode/exposure proxies, half-res
depth estimation, and hardware GPU division. ``bit-exact`` is an internal
diagnostic/regression mode (selected via ``precision_scope(BIT_EXACT)`` or
``OPENFOCUS_PRECISION=bit-exact``) that keeps legacy 0-LSB reference paths.
The mode travels in a context variable so every stage sees it without widening
constructor signatures, and in an environment variable so render subprocesses
inherit it.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

FAST = 'fast'
BIT_EXACT = 'bit-exact'
MODES = (FAST, BIT_EXACT)
ENV_VAR = 'OPENFOCUS_PRECISION'

_current: ContextVar[str | None] = ContextVar('openfocus_precision', default=None)


def normalize_precision(value: str | None) -> str:
    """Return a canonical mode name; ``None`` means the default ``fast``."""
    if value is None:
        return FAST
    mode = str(value).strip().lower()
    if mode not in MODES:
        raise ValueError(f"Unknown precision mode {value!r}; expected one of {MODES}")
    return mode


def precision_mode() -> str:
    """The active mode: explicit scope first, then the inherited environment."""
    mode = _current.get()
    return mode if mode is not None else normalize_precision(os.environ.get(ENV_VAR))


def is_fast() -> bool:
    return precision_mode() == FAST


@contextmanager
def precision_scope(mode: str | None):
    """Set the mode for this context without touching the environment."""
    token = _current.set(normalize_precision(mode))
    try:
        yield
    finally:
        _current.reset(token)


@contextmanager
def precision_environment(mode: str | None):
    """Set the mode for this process and its children, restoring both after."""
    previous = os.environ.get(ENV_VAR)
    os.environ[ENV_VAR] = normalize_precision(mode)
    try:
        with precision_scope(mode):
            yield
    finally:
        if previous is None:
            os.environ.pop(ENV_VAR, None)
        else:
            os.environ[ENV_VAR] = previous
