"""Shared lightweight test factories, clocks, stubs, and wait helpers for OpenFocus tests."""
from __future__ import annotations

from pathlib import Path
import time
import types
from typing import Any, Callable

import cv2
import numpy as np
import pytest


class FakeClock:
    """Deterministic monotonic/wall clock for timeout and rate-limit tests."""

    def __init__(self, initial: float = 1_000.0) -> None:
        self.now = float(initial)

    def __call__(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class DummySignal:
    """Minimal Qt-like signal stand-in for headless unit tests."""

    def __init__(self) -> None:
        self.slots: list[Callable[..., Any]] = []
        self.slot: Callable[..., Any] | None = None

    def connect(self, slot: Callable[..., Any]) -> None:
        self.slot = slot
        self.slots.append(slot)

    def disconnect(self, slot: Callable[..., Any] | None = None) -> None:
        if slot is None:
            self.slots.clear()
            self.slot = None
        else:
            self.slots = [s for s in self.slots if s is not slot]
            self.slot = self.slots[-1] if self.slots else None

    def emit(self, *args: Any, **kwargs: Any) -> None:
        for fn in list(self.slots):
            fn(*args, **kwargs)


class DummyStatusBar:
    """Minimal statusBar stand-in recording status messages."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, int]] = []

    def showMessage(self, text: str, timeout: int = 0) -> None:
        self.messages.append((text, timeout))

    def clearMessage(self) -> None:
        self.messages.clear()


def opencl_gpu_has_exact_fp64() -> bool:
    """True when the OpenCL GPU OpenFocus picks has fp64 with round-to-nearest.

    The device Lanczos4 warp and the device ECC solve need it. GPUs without it,
    such as many integrated GPUs, run those steps on the CPU instead.
    """
    try:
        import pyopencl as cl

        from fusion_methods._openfocus_gpu import _device
        from fusion_methods._openfocus_gpu_lanczos import supports_exact_lanczos
        return supports_exact_lanczos(_device(cl))
    except Exception:
        return False


def write_tiff_stack(path: Path, frames: list[np.ndarray] | tuple[np.ndarray, ...]) -> Path:
    """Write a multi-page TIFF file cleanly."""
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(str(path)) as tw:
        for frame in frames:
            tw.write(frame)
    return path


@pytest.fixture
def isolated_update_manager(qapp, monkeypatch, tmp_path):
    from PyQt6.QtCore import QSettings
    from controllers.update_manager import UpdateManager
    from utils import settings_store

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: settings)
    host = types.SimpleNamespace(_shutting_down=False, prepare_for_update_restart=lambda: True)
    manager = UpdateManager(host)
    try:
        yield manager
    finally:
        manager._idle_timer.stop()
        manager._check_timer.stop()
        manager.deleteLater()
        qapp.processEvents()


def wait_until(
    predicate: Callable[[], Any],
    *,
    timeout: float = 2.0,
    interval: float = 0.01,
    qapp: Any = None,
    message: str = "condition did not become true within timeout",
) -> Any:
    """Poll ``predicate`` until truthy, optionally pumping Qt events."""
    deadline = time.monotonic() + timeout
    while True:
        val = predicate()
        if val:
            return val
        if time.monotonic() >= deadline:
            raise AssertionError(message)
        if qapp is not None:
            qapp.processEvents()
        time.sleep(interval)


def make_textured_frame(
    shape: tuple[int, ...] = (64, 80, 3),
    dtype: Any = np.uint8,
    *,
    seed: int = 0,
    bgr_rev: bool = False,
) -> np.ndarray:
    """Create a deterministic high-frequency textured synthetic image."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    if dt == np.uint8:
        arr = rng.integers(16, 240, size=shape, dtype=np.uint8)
    elif dt == np.uint16:
        arr = rng.integers(512, 65000, size=shape, dtype=np.uint16)
    else:
        arr = rng.uniform(0.05, 0.95, size=shape).astype(dt)
    if bgr_rev and arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., ::-1]
    return arr


def make_synthetic_stack(
    dtype: Any = np.uint8,
    channels: int = 3,
    shape: tuple[int, int] = (48, 64),
    count: int = 3,
    *,
    seed: int = 42,
    bgr_rev: bool = False,
) -> list[np.ndarray]:
    """Build a stack of synthetic frames with spatially varying focus bands."""
    h, w = shape
    full_shape = (h, w) if channels == 1 else (h, w, channels)
    base = make_textured_frame(full_shape, dtype=dtype, seed=seed)
    blur = cv2.GaussianBlur(base, (9, 9), 2.0)
    frames: list[np.ndarray] = []
    band_w = max(1, w // max(1, count))
    for i in range(count):
        frame = blur.copy()
        x0 = i * band_w
        x1 = w if i == count - 1 else min(w, (i + 1) * band_w)
        frame[:, x0:x1] = base[:, x0:x1]
        if bgr_rev and frame.ndim == 3 and frame.shape[2] >= 3:
            frame = frame[..., ::-1]
        frames.append(frame)
    return frames


def write_stack_images(
    directory: Path,
    count: int = 3,
    *,
    shape: tuple[int, int] = (48, 64),
    ext: str = ".png",
    prefix: str = "frame_",
    dtype: Any = np.uint8,
    seed: int = 42,
) -> list[str]:
    """Write a synthetic focus stack to ``directory`` and return ordered path strings."""
    directory.mkdir(parents=True, exist_ok=True)
    frames = make_synthetic_stack(dtype=dtype, shape=shape, count=count, seed=seed)
    paths: list[str] = []
    for idx, frame in enumerate(frames):
        p = directory / f"{prefix}{idx:02d}{ext}"
        assert cv2.imwrite(str(p), frame), f"Failed to write {p}"
        paths.append(str(p))
    return paths


def write_tree(root: Path, files: dict[str, str]) -> Path:
    """Write relative text files under ``root``."""
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root
