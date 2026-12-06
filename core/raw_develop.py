"""Camera RAW develop configuration, LibRaw parameter mapping, and external DNG fallback.

Provides a QSettings-backed ``RawDevelopSettings`` model for OpenFocus RAW
decoding, maps develop choices cleanly onto ``rawpy``/LibRaw ``postprocess``
arguments, renders fast half-size previews for interactive tuning, and supports
an optional user-configured external DNG Converter CLI fallback when LibRaw
cannot open a newly released camera RAW format natively.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator, Mapping, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

WB_MODES: tuple[str, ...] = ("camera", "auto", "daylight", "custom")
HIGHLIGHT_MODES: tuple[str, ...] = ("clip", "unclip", "blend", "rebuild")
DEMOSAIC_ALGORITHMS: tuple[str, ...] = ("ahd", "dcb", "vng", "ppg", "linear")
OUTPUT_COLOR_SPACES: tuple[str, ...] = ("srgb", "adobe", "prophoto", "wide")

WB_SHIFT_MIN = -1.0
WB_SHIFT_MAX = 1.0
EXPOSURE_EV_MIN = -2.0
EXPOSURE_EV_MAX = 2.0

RAW_DEVELOP_SETTINGS_KEYS: dict[str, str] = {
    "wb_mode": "raw_develop/wb_mode",
    "wb_temp_shift": "raw_develop/wb_temp_shift",
    "wb_tint_shift": "raw_develop/wb_tint_shift",
    "highlight_mode": "raw_develop/highlight_mode",
    "demosaic": "raw_develop/demosaic",
    "exposure_ev": "raw_develop/exposure_ev",
    "auto_bright": "raw_develop/auto_bright",
    "output_color": "raw_develop/output_color",
    "external_dng_converter_path": "raw_develop/external_dng_converter_path",
}

_HIGHLIGHT_INT_CODES: dict[str, int] = {
    "clip": 0,
    "unclip": 1,
    "blend": 2,
    "rebuild": 5,
}

_HIGHLIGHT_ENUM_NAMES: dict[str, str] = {
    "clip": "Clip",
    "unclip": "Ignore",
    "blend": "Blend",
    "rebuild": "ReconstructDefault",
}

_DEMOSAIC_ENUM_NAMES: dict[str, str] = {
    "ahd": "AHD",
    "dcb": "DCB",
    "vng": "VNG",
    "ppg": "PPG",
    "linear": "LINEAR",
}

_COLOR_SPACE_ENUM_NAMES: dict[str, str] = {
    "srgb": "sRGB",
    "adobe": "Adobe",
    "prophoto": "ProPhoto",
    "wide": "Wide",
}

_COLOR_SPACE_GAMMA: dict[str, tuple[float, float]] = {
    "srgb": (2.4, 12.92),
    "adobe": (2.2, 0.0),
    "prophoto": (1.8, 0.0),
    "wide": (2.2, 0.0),
}

_COLOR_SPACE_RGB_TO_XYZ: dict[str, tuple[tuple[float, float, float], ...]] = {
    "srgb": (
        (0.4124564, 0.3575761, 0.1804375),
        (0.2126729, 0.7151522, 0.0721750),
        (0.0193339, 0.1191920, 0.9503041),
    ),
    "adobe": (
        (0.5767309, 0.1855540, 0.1881852),
        (0.2973769, 0.6273491, 0.0752741),
        (0.0270343, 0.0706872, 0.9911085),
    ),
    "prophoto": (
        (0.7976749, 0.1351917, 0.0313534),
        (0.2880402, 0.7118741, 0.0000857),
        (0.0000000, 0.0000000, 0.8252100),
    ),
    "wide": (
        (0.7161046, 0.1009296, 0.1471858),
        (0.2581874, 0.7249378, 0.0168748),
        (0.0000000, 0.0517813, 0.7734287),
    ),
}

_TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
_EXIF_ORIENTATION_CODES: dict[int, int] = {
    1: 0,
    2: -1,  # flip horizontal
    3: cv2.ROTATE_180,
    4: -2,  # flip vertical
    5: -3,  # transpose
    6: cv2.ROTATE_90_CLOCKWISE,
    7: -4,  # transverse
    8: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _clamp_finite(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return max(low, min(high, number))


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return default


@dataclass
class RawDevelopSettings:
    """User-configurable camera RAW development settings."""

    wb_mode: str = "camera"
    wb_temp_shift: float = 0.0
    wb_tint_shift: float = 0.0
    highlight_mode: str = "clip"
    demosaic: str = "ahd"
    exposure_ev: float = 0.0
    auto_bright: bool = False
    output_color: str = "srgb"
    external_dng_converter_path: str = ""

    def normalized(self) -> "RawDevelopSettings":
        """Return a sanitized copy with every field within its valid domain."""
        wb = str(self.wb_mode or "camera").strip().lower()
        if wb not in WB_MODES:
            wb = "camera"
        hl = str(self.highlight_mode or "clip").strip().lower()
        if hl not in HIGHLIGHT_MODES:
            hl = "clip"
        dm = str(self.demosaic or "ahd").strip().lower()
        if dm not in DEMOSAIC_ALGORITHMS:
            dm = "ahd"
        cs = str(self.output_color or "srgb").strip().lower()
        if cs not in OUTPUT_COLOR_SPACES:
            cs = "srgb"
        converter = str(self.external_dng_converter_path or "").strip()
        return RawDevelopSettings(
            wb_mode=wb,
            wb_temp_shift=round(_clamp_finite(self.wb_temp_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0), 4),
            wb_tint_shift=round(_clamp_finite(self.wb_tint_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0), 4),
            highlight_mode=hl,
            demosaic=dm,
            exposure_ev=round(_clamp_finite(self.exposure_ev, EXPOSURE_EV_MIN, EXPOSURE_EV_MAX, 0.0), 4),
            auto_bright=_coerce_bool(self.auto_bright, False),
            output_color=cs,
            external_dng_converter_path=converter,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized fields to a plain JSON-safe dictionary."""
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "RawDevelopSettings":
        """Build a normalized ``RawDevelopSettings`` from a dictionary."""
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            wb_mode=data.get("wb_mode", "camera"),
            wb_temp_shift=data.get("wb_temp_shift", 0.0),
            wb_tint_shift=data.get("wb_tint_shift", 0.0),
            highlight_mode=data.get("highlight_mode", "clip"),
            demosaic=data.get("demosaic", "ahd"),
            exposure_ev=data.get("exposure_ev", 0.0),
            auto_bright=data.get("auto_bright", False),
            output_color=data.get("output_color", "srgb"),
            external_dng_converter_path=data.get("external_dng_converter_path", ""),
        ).normalized()

    def is_default(self) -> bool:
        """Whether all develop parameters (ignoring converter path) equal defaults."""
        norm = self.normalized()
        default = RawDevelopSettings()
        return (
            norm.wb_mode == default.wb_mode
            and norm.wb_temp_shift == default.wb_temp_shift
            and norm.wb_tint_shift == default.wb_tint_shift
            and norm.highlight_mode == default.highlight_mode
            and norm.demosaic == default.demosaic
            and norm.exposure_ev == default.exposure_ev
            and norm.auto_bright == default.auto_bright
            and norm.output_color == default.output_color
        )


_ACTIVE_DEVELOP_OVERRIDES: list[RawDevelopSettings] = []
_ACTIVE_DEVELOP_LOCK = threading.Lock()


@contextmanager
def override_raw_develop_settings(config: Optional[RawDevelopSettings]) -> Iterator[Optional[RawDevelopSettings]]:
    """Temporarily override ``load_raw_develop_settings()`` across worker threads.

    Used by headless CLI runs so explicit ``--raw-*`` options govern LibRaw /
    linear develop without reading or mutating persistent GUI ``QSettings``.
    """
    if config is None:
        yield None
        return
    normalized = config.normalized() if isinstance(config, RawDevelopSettings) else RawDevelopSettings.from_dict(config)
    with _ACTIVE_DEVELOP_LOCK:
        _ACTIVE_DEVELOP_OVERRIDES.append(normalized)
    try:
        yield normalized
    finally:
        with _ACTIVE_DEVELOP_LOCK:
            for idx in range(len(_ACTIVE_DEVELOP_OVERRIDES) - 1, -1, -1):
                if _ACTIVE_DEVELOP_OVERRIDES[idx] is normalized:
                    _ACTIVE_DEVELOP_OVERRIDES.pop(idx)
                    break


def _get_store(settings=None):
    if settings is not None:
        return settings
    from utils.settings_store import get_settings
    return get_settings()


def load_raw_develop_settings(settings=None) -> RawDevelopSettings:
    """Load active or persisted ``RawDevelopSettings`` (defaults on missing)."""
    if settings is None:
        with _ACTIVE_DEVELOP_LOCK:
            if _ACTIVE_DEVELOP_OVERRIDES:
                return _ACTIVE_DEVELOP_OVERRIDES[-1]
    try:
        store = _get_store(settings)
    except Exception:
        logger.debug("Using default RawDevelopSettings when store is unavailable", exc_info=True)
        return RawDevelopSettings()
    defaults = RawDevelopSettings()
    raw: dict[str, Any] = {}
    for field_name, key in RAW_DEVELOP_SETTINGS_KEYS.items():
        if store.contains(key):
            raw[field_name] = store.value(key)
        else:
            raw[field_name] = getattr(defaults, field_name)
    return RawDevelopSettings.from_dict(raw)


def save_raw_develop_settings(config: RawDevelopSettings, settings=None) -> RawDevelopSettings:
    """Persist normalized ``RawDevelopSettings`` to QSettings."""
    normalized = config.normalized() if isinstance(config, RawDevelopSettings) else RawDevelopSettings.from_dict(config)
    store = _get_store(settings)
    for field_name, key in RAW_DEVELOP_SETTINGS_KEYS.items():
        store.setValue(key, getattr(normalized, field_name))
    store.sync()
    return normalized


def reset_raw_develop_settings(settings=None) -> RawDevelopSettings:
    """Clear stored RAW develop keys and return defaults."""
    store = _get_store(settings)
    for key in RAW_DEVELOP_SETTINGS_KEYS.values():
        store.remove(key)
    store.sync()
    return RawDevelopSettings()


def compute_custom_wb_multipliers(
    temp_shift: float,
    tint_shift: float,
    camera_wb: Optional[Sequence[float]] = None,
) -> list[float]:
    """Compute 4-channel LibRaw ``user_wb`` multipliers from Temp/Tint shifts.

    * ``temp_shift`` in ``[-1.0, +1.0]``: positive warms (boosts R, reduces B),
      negative cools (reduces R, boosts B).
    * ``tint_shift`` in ``[-1.0, +1.0]``: positive shifts magenta (reduces G),
      negative shifts green (boosts G).
    """
    temp = _clamp_finite(temp_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0)
    tint = _clamp_finite(tint_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0)

    base = [1.0, 1.0, 1.0, 1.0]
    if camera_wb is not None:
        try:
            vals = [float(v) for v in camera_wb]
            if len(vals) >= 3 and all(math.isfinite(v) and v > 0 for v in vals[:3]):
                g = vals[1]
                g2 = vals[3] if len(vals) >= 4 and math.isfinite(vals[3]) and vals[3] > 0 else g
                base = [vals[0] / g, 1.0, vals[2] / g, g2 / g]
        except (TypeError, ValueError):
            base = [1.0, 1.0, 1.0, 1.0]

    r_mul = 2.0 ** (temp * 0.55)
    b_mul = 2.0 ** (-temp * 0.55)
    g_mul = 2.0 ** (-tint * 0.40)

    return [
        round(base[0] * r_mul, 6),
        round(base[1] * g_mul, 6),
        round(base[2] * b_mul, 6),
        round(base[3] * g_mul, 6),
    ]


def _resolve_rawpy(rawpy_module=None):
    if rawpy_module is not None:
        return rawpy_module
    try:
        import rawpy
        return rawpy
    except ImportError:
        return None


def _resolve_demosaic(name: str, rawpy_mod):
    enum_cls = getattr(rawpy_mod, "DemosaicAlgorithm", None) if rawpy_mod is not None else None
    if enum_cls is None:
        return None
    attr = _DEMOSAIC_ENUM_NAMES.get(name, "AHD")
    candidate = getattr(enum_cls, attr, None)
    if candidate is not None and getattr(candidate, "isSupported", True):
        return candidate
    fallback = getattr(enum_cls, "AHD", None)
    if fallback is not None and getattr(fallback, "isSupported", True):
        return fallback
    return None


def _resolve_highlight_mode(name: str, rawpy_mod):
    enum_cls = getattr(rawpy_mod, "HighlightMode", None) if rawpy_mod is not None else None
    if enum_cls is not None:
        attr = _HIGHLIGHT_ENUM_NAMES.get(name, "Clip")
        member = getattr(enum_cls, attr, None)
        if member is not None:
            return member
    return _HIGHLIGHT_INT_CODES.get(name, 0)


def _resolve_color_space(name: str, rawpy_mod):
    enum_cls = getattr(rawpy_mod, "ColorSpace", None) if rawpy_mod is not None else None
    if enum_cls is None:
        return None
    attr = _COLOR_SPACE_ENUM_NAMES.get(name, "sRGB")
    return getattr(enum_cls, attr, getattr(enum_cls, "sRGB", None))


def build_rawpy_postprocess_kwargs(
    settings: Optional[RawDevelopSettings],
    *,
    bps: int = 16,
    half_size: bool = False,
    camera_wb: Optional[Sequence[float]] = None,
    rawpy_module=None,
) -> dict[str, Any]:
    """Translate ``RawDevelopSettings`` into ``rawpy.RawPy.postprocess`` kwargs.

    When ``settings`` is ``None``, default OpenFocus settings are used (camera
    WB, 16-bit sRGB gamma, ``no_auto_bright=True``, AHD demosaic, clip
    highlights), matching the original decoder output.
    """
    cfg = settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()
    rawpy_mod = _resolve_rawpy(rawpy_module)

    kwargs: dict[str, Any] = {
        "output_bps": 8 if int(bps) == 8 else 16,
        "no_auto_bright": not cfg.auto_bright,
        "gamma": _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92)),
        "half_size": bool(half_size),
    }

    if cfg.wb_mode == "camera":
        kwargs["use_camera_wb"] = True
        kwargs["use_auto_wb"] = False
    elif cfg.wb_mode == "auto":
        kwargs["use_camera_wb"] = False
        kwargs["use_auto_wb"] = True
    elif cfg.wb_mode == "daylight":
        kwargs["use_camera_wb"] = False
        kwargs["use_auto_wb"] = False
    elif cfg.wb_mode == "custom":
        kwargs["use_camera_wb"] = False
        kwargs["use_auto_wb"] = False
        kwargs["user_wb"] = compute_custom_wb_multipliers(
            cfg.wb_temp_shift, cfg.wb_tint_shift, camera_wb=camera_wb
        )

    highlight_value = _resolve_highlight_mode(cfg.highlight_mode, rawpy_mod)
    kwargs["highlight_mode"] = highlight_value

    demosaic_value = _resolve_demosaic(cfg.demosaic, rawpy_mod)
    if demosaic_value is not None:
        kwargs["demosaic_algorithm"] = demosaic_value

    color_space_value = _resolve_color_space(cfg.output_color, rawpy_mod)
    if color_space_value is not None:
        kwargs["output_color"] = color_space_value

    if abs(cfg.exposure_ev) > 1e-6:
        kwargs["exp_shift"] = round(float(2.0 ** cfg.exposure_ev), 6)

    return kwargs


def build_linear_rawpy_postprocess_kwargs(
    settings: Optional[RawDevelopSettings],
    *,
    half_size: bool = False,
    rawpy_module=None,
) -> dict[str, Any]:
    """Postprocess kwargs for camera-linear decoding (``utils/linear_dng.py``).

    Preserves camera-linear color, unity multipliers, and no-auto-scale while
    honoring the configured demosaic algorithm and highlight mode when
    ``settings`` is provided.
    """
    rawpy_mod = _resolve_rawpy(rawpy_module)
    kwargs: dict[str, Any] = {
        "user_wb": [1, 1, 1, 1],
        "no_auto_scale": True,
        "no_auto_bright": True,
        "gamma": (1, 1),
        "output_bps": 16,
        "half_size": bool(half_size),
    }
    if rawpy_mod is not None and hasattr(rawpy_mod, "ColorSpace"):
        kwargs["output_color"] = rawpy_mod.ColorSpace.raw
    if settings is not None:
        cfg = settings.normalized()
        demosaic_value = _resolve_demosaic(cfg.demosaic, rawpy_mod)
        if demosaic_value is not None:
            kwargs["demosaic_algorithm"] = demosaic_value
        if cfg.highlight_mode != "clip":
            kwargs["highlight_mode"] = _resolve_highlight_mode(cfg.highlight_mode, rawpy_mod)
    return kwargs


# ---------------------------------------------------------------------------
# Optional External DNG Converter CLI support (zero bundled binaries)
# ---------------------------------------------------------------------------

def _candidate_dng_converter_paths() -> list[str]:
    candidates: list[str] = []
    if sys.platform == "win32":
        for root in (
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
        ):
            if root:
                candidates.append(
                    os.path.join(root, "Adobe", "Adobe DNG Converter", "Adobe DNG Converter.exe")
                )
        for name in ("Adobe DNG Converter.exe", "dng_converter.exe"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    elif sys.platform == "darwin":
        candidates.extend([
            "/Applications/Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter",
            os.path.expanduser(
                "~/Applications/Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter"
            ),
        ])
        for name in ("Adobe DNG Converter", "dng_converter"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    else:
        for name in ("adobe-dng-converter", "dng_converter", "Adobe DNG Converter"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
    return candidates


def detect_external_dng_converter() -> str:
    """Return the path to an installed system DNG Converter CLI, or ``""``."""
    for candidate in _candidate_dng_converter_paths():
        ok, _reason = validate_dng_converter_path(candidate)
        if ok:
            return os.path.abspath(candidate)
    return ""


def validate_dng_converter_path(path: str) -> tuple[bool, str]:
    """Validate a user-supplied external DNG Converter executable path."""
    cleaned = str(path or "").strip()
    if not cleaned:
        return False, "empty"
    # macOS users may pick the .app bundle; resolve the inner binary automatically.
    resolved = cleaned
    if sys.platform == "darwin" and resolved.endswith(".app") and os.path.isdir(resolved):
        inner = os.path.join(resolved, "Contents", "MacOS", "Adobe DNG Converter")
        if os.path.isfile(inner):
            resolved = inner
    if not os.path.exists(resolved):
        return False, "not_found"
    if not os.path.isfile(resolved):
        return False, "not_file"
    if os.name != "nt" and not os.access(resolved, os.X_OK):
        return False, "not_executable"
    return True, resolved


def build_dng_converter_command(
    converter_path: str,
    input_path: str,
    output_dir: str,
    output_name: str,
) -> list[str]:
    """Build a safe argv list (no shell interpolation) for the external DNG Converter."""
    ok, resolved = validate_dng_converter_path(converter_path)
    if not ok:
        raise FileNotFoundError(f"External DNG Converter executable is invalid ({resolved}): {converter_path}")
    return [
        resolved,
        "-u",
        "-p0",
        "-d",
        os.fspath(output_dir),
        "-o",
        str(output_name),
        os.fspath(input_path),
    ]


def _raw_temp_parent() -> str:
    from core.frame_storage import storage_directory

    parent = storage_directory()
    os.makedirs(parent, exist_ok=True)
    return parent


def convert_raw_via_external_dng(
    input_path: str,
    converter_path: str,
    *,
    output_dir: Optional[str] = None,
    timeout: float = 120.0,
    should_cancel=None,
) -> str:
    """Invoke the configured external DNG Converter CLI to produce a readable DNG."""
    source = os.path.abspath(os.fspath(input_path))
    if not os.path.isfile(source):
        raise FileNotFoundError(f"RAW source not found: {source}")
    target_dir = (
        os.path.abspath(output_dir)
        if output_dir
        else tempfile.mkdtemp(prefix="openfocus-dng-", dir=_raw_temp_parent())
    )
    os.makedirs(target_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(source))[0] or "converted"
    output_name = f"{stem}.dng"
    output_path = os.path.join(target_dir, output_name)

    cmd = build_dng_converter_command(converter_path, source, target_dir, output_name)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    if should_cancel is None:
        proc = subprocess.run(
            cmd, shell=False, capture_output=True, text=True, timeout=timeout,
            check=False, creationflags=creationflags,
        )
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    else:
        _check_develop_cancel(should_cancel)
        deadline = time.monotonic() + timeout
        with subprocess.Popen(
            cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, creationflags=creationflags,
        ) as proc:
            try:
                while True:
                    _check_develop_cancel(should_cancel)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                    try:
                        stdout, stderr = proc.communicate(timeout=min(0.1, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.communicate()
                raise
            returncode = proc.returncode
    if returncode != 0 or not os.path.isfile(output_path):
        stderr = (stderr or stdout or "").strip()
        raise RuntimeError(
            f"External DNG Converter failed (exit {returncode})"
            + (f": {stderr}" if stderr else "")
        )
    return output_path


def _check_develop_cancel(should_cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("RAW development cancelled")


def _resolve_converter_for_fallback(settings: Optional[RawDevelopSettings]) -> str:
    if settings is not None and settings.external_dng_converter_path:
        ok, resolved = validate_dng_converter_path(settings.external_dng_converter_path)
        if ok:
            return resolved
    return ""


@contextmanager
def open_raw_with_dng_fallback(
    path: str,
    settings: Optional[RawDevelopSettings] = None,
    *,
    rawpy_module=None,
    should_cancel=None,
) -> Iterator[tuple[Any, str]]:
    """Open a RAW file with LibRaw, falling back to an external DNG Converter if configured.

    Yields ``(raw, opened_path)``. Any temporary DNG produced by the fallback is
    cleaned up automatically on exit.
    """
    rawpy_mod = _resolve_rawpy(rawpy_module)
    if rawpy_mod is None:
        raise ImportError("Camera RAW support is unavailable (rawpy/LibRaw).")

    _check_develop_cancel(should_cancel)
    source_path = os.fspath(path)
    with ExitStack() as stack:
        raw = stack.enter_context(rawpy_mod.RawPy())
        opened_path = source_path
        try:
            raw.open_file(source_path)
        except Exception as first_exc:
            _check_develop_cancel(should_cancel)
            converter = _resolve_converter_for_fallback(settings)
            if not converter or not os.path.isfile(source_path):
                raise
            # Release the failed handle before invoking the external converter.
            stack.close()
            logger.info(
                "Native LibRaw open failed for %s (%s); attempting external DNG fallback.",
                source_path,
                first_exc,
            )
            temp_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="openfocus-dng-", dir=_raw_temp_parent())
            )
            try:
                converted = convert_raw_via_external_dng(
                    source_path, converter, output_dir=temp_dir, should_cancel=should_cancel,
                )
            except InterruptedError:
                raise
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"LibRaw failed ({first_exc}) and external DNG fallback failed ({fallback_exc})"
                ) from fallback_exc
            _check_develop_cancel(should_cancel)
            raw = stack.enter_context(rawpy_mod.RawPy())
            raw.open_file(converted)
            opened_path = converted
        _check_develop_cancel(should_cancel)
        yield raw, opened_path


@dataclass
class _LinearPreviewEntry:
    """Bounded camera-linear RGB preview buffer + color metadata for instant re-rendering."""

    linear_rgb: np.ndarray  # float32 (H, W, 3) in normalized camera-linear RGB
    xyz_to_cam: np.ndarray  # float64 (3, 3)
    camera_wb: np.ndarray   # float64 (3,) normalized so G == 1.0
    daylight_wb: np.ndarray # float64 (3,) normalized so G == 1.0
    auto_wb: np.ndarray     # float64 (3,) gray-world normalized so G == 1.0

    @property
    def nbytes(self) -> int:
        return int(self.linear_rgb.nbytes)


_RAW_PREVIEW_CACHE: OrderedDict[tuple[Any, ...], _LinearPreviewEntry] = OrderedDict()
_RAW_PREVIEW_CACHE_LOCK = threading.Lock()
_RAW_PREVIEW_CACHE_MAX_ENTRIES = 6
_RAW_PREVIEW_CACHE_MAX_BYTES = 32 * 1024 * 1024

# Bounded single-entry cache for 1:1 full-resolution RAW inspect panning.
_RAW_REGION_CACHE_LOCK = threading.Lock()
_RAW_REGION_CACHE_ENTRY: Optional[tuple[tuple[Any, ...], np.ndarray, Any]] = None


def clear_raw_develop_region_cache() -> None:
    """Evict the bounded single-entry 1:1 RAW inspect full-frame cache."""
    global _RAW_REGION_CACHE_ENTRY
    with _RAW_REGION_CACHE_LOCK:
        _RAW_REGION_CACHE_ENTRY = None


def clear_raw_develop_preview_cache() -> None:
    """Clear the bounded RAW Develop preview and 1:1 region caches."""
    with _RAW_PREVIEW_CACHE_LOCK:
        _RAW_PREVIEW_CACHE.clear()
    clear_raw_develop_region_cache()


def _preview_file_stamp(path: str) -> tuple[str, int, int]:
    resolved = os.path.abspath(os.fspath(path))
    try:
        st = os.stat(resolved)
        return resolved, int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return resolved, -1, -1


def _preview_cache_key(
    path: str,
    cfg: RawDevelopSettings,
    max_edge: int,
) -> tuple[Any, ...]:
    resolved, size, mtime_ns = _preview_file_stamp(path)
    return (
        resolved,
        size,
        mtime_ns,
        cfg.demosaic,
        cfg.highlight_mode,
        int(max_edge),
        cfg.external_dng_converter_path,
    )


def has_cached_raw_develop_preview(
    path: str,
    settings: Optional[RawDevelopSettings] = None,
    *,
    max_side: int = 720,
) -> bool:
    """Return True when the bounded linear preview for ``path`` is already cached."""
    if not path:
        return False
    max_edge = max(64, int(max_side))
    cfg = settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()
    key = _preview_cache_key(path, cfg, max_edge)
    with _RAW_PREVIEW_CACHE_LOCK:
        return key in _RAW_PREVIEW_CACHE


def _normalize_wb_triplet(values: Any) -> Optional[np.ndarray]:
    if values is None:
        return None
    try:
        arr = np.asarray([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size < 3:
        return None
    wb = arr[:3].copy()
    if not np.isfinite(wb).all() or np.any(wb <= 0):
        return None
    wb /= wb[1]
    return wb


def _compute_auto_wb(linear_rgb: np.ndarray) -> np.ndarray:
    means = linear_rgb.reshape(-1, 3).mean(axis=0, dtype=np.float64)
    if np.all(np.isfinite(means)) and np.all(means > 1e-6):
        wb = means[1] / means
        return np.clip(wb, 0.25, 4.0)
    return np.ones(3, dtype=np.float64)


def _apply_exif_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation <= 1 or orientation > 8:
        return image
    if orientation == 2:
        return np.ascontiguousarray(cv2.flip(image, 1))
    if orientation == 3:
        return np.ascontiguousarray(cv2.rotate(image, cv2.ROTATE_180))
    if orientation == 4:
        return np.ascontiguousarray(cv2.flip(image, 0))
    if orientation == 5:
        return np.ascontiguousarray(cv2.transpose(image))
    if orientation == 6:
        return np.ascontiguousarray(cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))
    if orientation == 7:
        return np.ascontiguousarray(cv2.flip(cv2.transpose(image), -1))
    if orientation == 8:
        return np.ascontiguousarray(cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE))
    return image


def _resize_rgb_to_max_edge(rgb: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_edge:
        return rgb
    scale = max_edge / float(longest)
    target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(rgb, target, interpolation=cv2.INTER_AREA)


def _read_dng_rationals(tag_value: Any, count: int, signed: bool = False) -> Optional[np.ndarray]:
    if tag_value is None:
        return None
    arr = np.asarray(tag_value, dtype=np.float64).reshape(-1)
    if arr.size == count:
        return arr if np.isfinite(arr).all() else None
    if arr.size != count * 2:
        return None
    num = arr[::2]
    den = arr[1::2]
    if np.any(den <= 0):
        return None
    out = num / den
    if not np.isfinite(out).all():
        return None
    if not signed and np.any(out < 0):
        return None
    return out


def _read_dng_tag_floats(tag, *, signed: bool = False) -> Optional[np.ndarray]:
    if tag is None:
        return None
    dtype_name = str(getattr(getattr(tag, "dtype", None), "name", "") or "").upper()
    arr = np.asarray(tag.value, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return None
    if "RATIONAL" in dtype_name:
        if arr.size % 2 != 0:
            return None
        num = arr[::2]
        den = arr[1::2]
        if np.any(den <= 0):
            return None
        out = num / den
    else:
        count = int(getattr(tag, "count", arr.size) or arr.size)
        if arr.size == count * 2 and count > 0:
            num = arr[::2]
            den = arr[1::2]
            if np.any(den <= 0):
                return None
            out = num / den
        else:
            out = arr
    if not np.isfinite(out).all():
        return None
    if not signed and np.any(out < 0):
        return None
    return out


def _try_extract_linear_dng_preview_entry(
    path: str,
    max_edge: int,
) -> Optional[_LinearPreviewEntry]:
    """Fast downsampled reader for uncompressed/tiled LinearRaw DNGs via tifffile."""
    try:
        with open(path, "rb") as stream:
            if stream.read(4) not in _TIFF_SIGNATURES:
                return None
    except OSError:
        return None

    try:
        import tifffile
    except ImportError:
        return None

    try:
        with tifffile.TiffFile(path) as tif:
            if not getattr(tif, "is_dng", False) or len(tif.pages) != 1:
                return None
            root = tif.pages[0]
            tags = root.tags
            pages = [root] + (list(root.pages) if root.pages else [])
            # Skip complex profile tags (LinearizationTable/HueSatMap/LookTable/opcodes).
            complex_tags = (50712, 50934, 50937, 50938, 50939, 50981, 50982, 51008, 51009, 51022)
            if any(code in directory.tags for directory in pages for code in complex_tags):
                return None
            raw_pages = [
                p for p in pages
                if p.photometric.value == 34892 and p.samplesperpixel == 3
            ]
            if len(raw_pages) != 1:
                return None
            raw_page = raw_pages[0]
            if raw_page.dtype != np.uint16 or raw_page.ndim != 3:
                return None

            scale_tag = raw_page.tags.get(50718) or tags.get(50718)
            if scale_tag is not None:
                dscale = _read_dng_tag_floats(scale_tag, signed=False)
                if dscale is None or dscale.size < 2 or not np.allclose(dscale[:2], (1.0, 1.0), atol=1e-4):
                    return None

            repeat_tag = raw_page.tags.get(50713) or tags.get(50713)
            if repeat_tag is not None:
                rdim = tuple(int(v) for v in np.asarray(repeat_tag.value).reshape(-1))
                if rdim != (1, 1):
                    return None

            illuminant1 = tags.get(50778)
            illuminant2 = tags.get(50779)
            if illuminant1 is not None and illuminant1.value == 21:
                matrix_tag = tags.get(50721)
            elif illuminant2 is not None and illuminant2.value == 21:
                matrix_tag = tags.get(50722)
            else:
                matrix_tag = tags.get(50721)
            matrix_vals = _read_dng_rationals(
                matrix_tag.value if matrix_tag is not None else None, 9, signed=True
            )
            if matrix_vals is None:
                return None
            xyz_to_cam = matrix_vals.reshape(3, 3)

            neutral_tag = tags.get(50728)
            neutral = _read_dng_rationals(
                neutral_tag.value if neutral_tag is not None else None, 3, signed=False
            )
            if neutral is None or np.any(neutral <= 0):
                return None
            camera_wb = 1.0 / neutral
            camera_wb /= camera_wb.min()

            black = np.zeros(3, dtype=np.float32)
            black_tag = raw_page.tags.get(50714) or tags.get(50714)
            if black_tag is not None:
                b_vals = _read_dng_tag_floats(black_tag, signed=True)
                if b_vals is None:
                    return None
                if b_vals.size == 1:
                    black[:] = float(b_vals[0])
                elif b_vals.size >= 3:
                    black[:] = b_vals[:3].astype(np.float32)
                else:
                    return None

            white = np.full(3, 65535.0, dtype=np.float32)
            white_tag = raw_page.tags.get(50717) or tags.get(50717)
            if white_tag is not None:
                w_vals = _read_dng_tag_floats(white_tag, signed=False)
                if w_vals is None:
                    return None
                if w_vals.size == 1:
                    white[:] = float(w_vals[0])
                elif w_vals.size >= 3:
                    white[:] = w_vals[:3].astype(np.float32)
                else:
                    return None
            span = white - black
            if np.any(span <= 0.0):
                return None
            inv_span = (1.0 / span).astype(np.float32)

            orientation_tag = raw_page.tags.get("Orientation") or tags.get("Orientation")
            orientation = int(orientation_tag.value) if orientation_tag is not None else 1

            h, w = int(raw_page.shape[0]), int(raw_page.shape[1])
            y0, x0, y1, x1 = 0, 0, h, w
            area_tag = raw_page.tags.get(50829) or tags.get(50829)
            if area_tag is not None:
                aa = [int(v) for v in np.asarray(area_tag.value).reshape(-1)]
                if len(aa) != 4:
                    return None
                top, left, bottom, right = aa
                if not (0 <= top < bottom <= h and 0 <= left < right <= w):
                    return None
                y0, x0, y1, x1 = top, left, bottom, right

            origin_tag = raw_page.tags.get(50719) or tags.get(50719)
            size_tag = raw_page.tags.get(50720) or tags.get(50720)
            if origin_tag is not None or size_tag is not None:
                ox = oy = 0
                if origin_tag is not None:
                    ov = _read_dng_tag_floats(origin_tag, signed=False)
                    if ov is None or ov.size < 2:
                        return None
                    ox, oy = int(round(float(ov[0]))), int(round(float(ov[1])))
                cw, ch = (x1 - x0) - ox, (y1 - y0) - oy
                if size_tag is not None:
                    sv = _read_dng_tag_floats(size_tag, signed=False)
                    if sv is None or sv.size < 2:
                        return None
                    cw, ch = int(round(float(sv[0]))), int(round(float(sv[1])))
                nx0, ny0 = x0 + ox, y0 + oy
                nx1, ny1 = nx0 + cw, ny0 + ch
                if not (x0 <= nx0 < nx1 <= x1 and y0 <= ny0 < ny1 <= y1):
                    return None
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1

            ch, cw = y1 - y0, x1 - x0
            if raw_page.is_memmappable:
                mapped = raw_page.asarray(out="memmap")
                view = mapped[y0:y1, x0:x1]
                # Downscale in contiguous chunks if cropped or huge to preserve INTER_AREA accuracy cleanly.
                if (x0, y0, x1, y1) != (0, 0, w, h) or max(ch, cw) <= max_edge:
                    sampled = np.ascontiguousarray(view)
                else:
                    sampled = _resize_rgb_to_max_edge(view, max_edge)
                del view, mapped
            else:
                full = raw_page.asarray(maxworkers=4)
                sampled = np.ascontiguousarray(full[y0:y1, x0:x1])
                del full
    except Exception:
        return None

    sampled = _apply_exif_orientation(sampled, orientation)
    sampled = _resize_rgb_to_max_edge(sampled, max_edge)
    linear_rgb = sampled.astype(np.float32)
    if np.any(black != 0.0):
        linear_rgb -= black[None, None, :]
        np.maximum(linear_rgb, 0.0, out=linear_rgb)
    linear_rgb *= inv_span[None, None, :]
    linear_rgb = np.ascontiguousarray(linear_rgb, dtype=np.float32)
    return _LinearPreviewEntry(
        linear_rgb=linear_rgb,
        xyz_to_cam=xyz_to_cam,
        camera_wb=camera_wb,
        daylight_wb=camera_wb.copy(),
        auto_wb=_compute_auto_wb(linear_rgb),
    )


def _try_extract_rawpy_linear_preview_entry(
    path: str,
    cfg: RawDevelopSettings,
    max_edge: int,
    *,
    should_cancel=None,
) -> Optional[_LinearPreviewEntry]:
    """Decode a half-size camera-linear preview buffer via rawpy for instant re-rendering."""
    with open_raw_with_dng_fallback(path, cfg, should_cancel=should_cancel) as (raw, _opened):
        raw.unpack()
        _check_develop_cancel(should_cancel)
        xyz_raw = getattr(raw, "rgb_xyz_matrix", None)
        if xyz_raw is None:
            return None
        xyz_to_cam = np.asarray(xyz_raw, dtype=np.float64)[:3, :3]
        if xyz_to_cam.shape != (3, 3) or not np.isfinite(xyz_to_cam).all():
            return None
        if abs(float(np.linalg.det(xyz_to_cam))) < 1e-8:
            return None

        camera_wb = _normalize_wb_triplet(getattr(raw, "camera_whitebalance", None))
        if camera_wb is None:
            camera_wb = np.ones(3, dtype=np.float64)
        daylight_wb = _normalize_wb_triplet(getattr(raw, "daylight_whitebalance", None))
        if daylight_wb is None:
            daylight_wb = camera_wb.copy()

        black_vals = getattr(raw, "black_level_per_channel", None)
        white_val = getattr(raw, "white_level", None)
        try:
            black_min = 0.0
            if black_vals is not None:
                black = np.asarray(black_vals, dtype=np.float64)
                black_min = float((black[:1] if getattr(raw, "num_colors", None) == 1 else black).min())
            white_num = float(white_val) if white_val is not None else 65535.0
            white_range = white_num - black_min
            if not math.isfinite(white_range) or white_range <= 0.0:
                white_range = 65535.0
        except (TypeError, ValueError):
            white_range = 65535.0

        kwargs = build_linear_rawpy_postprocess_kwargs(cfg, half_size=True)
        try:
            rgb = raw.postprocess(**kwargs)
        except Exception:
            _check_develop_cancel(should_cancel)
            kwargs["half_size"] = False
            rgb = raw.postprocess(**kwargs)
    _check_develop_cancel(should_cancel)

    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    rgb = _resize_rgb_to_max_edge(rgb, max_edge)
    if rgb.dtype == np.uint16:
        linear_rgb = np.ascontiguousarray(rgb, dtype=np.float32) * np.float32(1.0 / white_range)
    elif rgb.dtype == np.uint8:
        linear_rgb = np.ascontiguousarray(rgb, dtype=np.float32) * np.float32(1.0 / 255.0)
    else:
        linear_rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    return _LinearPreviewEntry(
        linear_rgb=linear_rgb,
        xyz_to_cam=xyz_to_cam,
        camera_wb=camera_wb,
        daylight_wb=daylight_wb,
        auto_wb=_compute_auto_wb(linear_rgb),
    )


def _render_from_linear_entry(entry: _LinearPreviewEntry, cfg: RawDevelopSettings) -> np.ndarray:
    """Apply WB, EV, auto-bright, 3x3 color transform, and gamma in memory (<5 ms)."""
    if cfg.wb_mode == "camera":
        wb = entry.camera_wb
    elif cfg.wb_mode == "daylight":
        wb = entry.daylight_wb
    elif cfg.wb_mode == "auto":
        wb = entry.auto_wb
    elif cfg.wb_mode == "custom":
        wb = np.asarray(
            compute_custom_wb_multipliers(
                cfg.wb_temp_shift, cfg.wb_tint_shift, camera_wb=entry.camera_wb
            )[:3],
            dtype=np.float64,
        )
    else:
        wb = entry.camera_wb

    rgb_to_xyz = np.asarray(
        _COLOR_SPACE_RGB_TO_XYZ.get(cfg.output_color, _COLOR_SPACE_RGB_TO_XYZ["srgb"]),
        dtype=np.float64,
    )
    conv = entry.xyz_to_cam @ rgb_to_xyz
    row_sums = conv.sum(axis=1)
    if np.all(np.abs(row_sums) > 1e-8) and abs(float(np.linalg.det(conv))) > 1e-8:
        conv = conv / row_sums[:, None]
        cam_to_out = np.linalg.inv(conv)
    else:
        cam_to_out = np.eye(3, dtype=np.float64)

    gain = float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0
    cam_scale = (wb * gain).astype(np.float32)
    cam = entry.linear_rgb * cam_scale[None, None, :]
    if cfg.highlight_mode == "clip":
        np.clip(cam, 0.0, 1.0, out=cam)
    out = cv2.transform(cam, cam_to_out.astype(np.float32))
    np.maximum(out, 0.0, out=out)

    if cfg.auto_bright and out.size:
        p99 = float(np.percentile(out, 99.0))
        if math.isfinite(p99) and p99 > 1e-4:
            out *= np.float32(min(8.0, 0.98 / p99))

    np.clip(out, 0.0, 1.0, out=out)
    gamma_pow, toe_slope = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
    inv_gamma = np.float32(1.0 / gamma_pow)
    if toe_slope > 0.0:
        low = out <= np.float32(0.0031308)
        linear_part = np.float32(toe_slope) * out[low]
        np.power(out, inv_gamma, out=out)
        out *= np.float32(1.055)
        out -= np.float32(0.055)
        out[low] = linear_part
    else:
        np.power(out, inv_gamma, out=out)

    np.clip(out, 0.0, 1.0, out=out)
    out *= np.float32(255.0)
    np.rint(out, out=out)
    u8_rgb = out.astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR))


def _store_raw_preview_entry(key: tuple[Any, ...], entry: _LinearPreviewEntry) -> None:
    with _RAW_PREVIEW_CACHE_LOCK:
        _RAW_PREVIEW_CACHE.pop(key, None)
        _RAW_PREVIEW_CACHE[key] = entry
        total_bytes = sum(item.nbytes for item in _RAW_PREVIEW_CACHE.values())
        while len(_RAW_PREVIEW_CACHE) > _RAW_PREVIEW_CACHE_MAX_ENTRIES or (
            len(_RAW_PREVIEW_CACHE) > 1 and total_bytes > _RAW_PREVIEW_CACHE_MAX_BYTES
        ):
            _, evicted = _RAW_PREVIEW_CACHE.popitem(last=False)
            total_bytes -= evicted.nbytes


def render_raw_develop_preview(
    path: str,
    settings: Optional[RawDevelopSettings] = None,
    *,
    max_side: int = 720,
    should_cancel=None,
) -> np.ndarray:
    """Fast half-size RAW preview renderer returning contiguous 8-bit BGR pixels.

    Caches the bounded unpacked/demosaiced linear RGB buffer per
    ``(path, size, mtime, demosaic, highlight_mode, max_side, converter)`` so
    WB Temp/Tint, Exposure EV, Auto-Bright, and Output Color Space changes run
    as an instant in-memory 3x3 + gamma pass without re-opening the RAW file.
    """
    _check_develop_cancel(should_cancel)
    max_edge = max(64, int(max_side))
    cfg = settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()
    key = _preview_cache_key(path, cfg, max_edge)
    with _RAW_PREVIEW_CACHE_LOCK:
        cached = _RAW_PREVIEW_CACHE.get(key)
        if cached is not None:
            _RAW_PREVIEW_CACHE.move_to_end(key)
            return _render_from_linear_entry(cached, cfg)

    entry = _try_extract_linear_dng_preview_entry(path, max_edge)
    _check_develop_cancel(should_cancel)
    if entry is None:
        entry = _try_extract_rawpy_linear_preview_entry(path, cfg, max_edge, should_cancel=should_cancel)
    if entry is not None:
        _store_raw_preview_entry(key, entry)
        return _render_from_linear_entry(entry, cfg)

    with open_raw_with_dng_fallback(path, cfg, should_cancel=should_cancel) as (raw, _opened):
        raw.unpack()
        _check_develop_cancel(should_cancel)
        cam_wb = getattr(raw, "camera_whitebalance", None)
        kwargs = build_rawpy_postprocess_kwargs(
            cfg, bps=8, half_size=True, camera_wb=cam_wb
        )
        try:
            rgb = raw.postprocess(**kwargs)
        except Exception:
            _check_develop_cancel(should_cancel)
            # Some exotic non-CFA RAWs reject half_size; retry full resolution.
            kwargs["half_size"] = False
            rgb = raw.postprocess(**kwargs)
    _check_develop_cancel(should_cancel)

    if rgb.dtype != np.uint8:
        if rgb.dtype == np.uint16:
            rgb = (rgb >> 8).astype(np.uint8)
        else:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    rgb = _resize_rgb_to_max_edge(rgb, max_edge)
    return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _region_cache_key(path: str, cfg: RawDevelopSettings, *, linear: bool) -> tuple[Any, ...]:
    return (_preview_file_stamp(path), cfg, bool(linear))


def has_cached_raw_develop_region(
    path: str,
    settings: Optional[RawDevelopSettings] = None,
    *,
    linear: bool = False,
) -> bool:
    """Return True when the bounded single-entry 1:1 frame for *path* + *settings* is cached."""
    if not path:
        return False
    cfg = settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()
    key = _region_cache_key(path, cfg, linear=linear)
    with _RAW_REGION_CACHE_LOCK:
        return _RAW_REGION_CACHE_ENTRY is not None and _RAW_REGION_CACHE_ENTRY[0] == key


def render_raw_develop_region(path, settings, *, size, position, linear_frame=None,
                              should_cancel=None, on_full_decode=None, use_cache=True):
    """Return one owned 16-bit BGR patch, its oriented origin and the full image size.

    LibRaw exposes a full-frame postprocess. Retain a bounded single-entry
    cache keyed by ``(path_stamp, normalized_settings, linear)`` while 1:1
    inspect is active so X/Y panning slices in-memory without re-demosaicing.
    A directly readable LinearRaw source reads only the selected pixels.
    """
    global _RAW_REGION_CACHE_ENTRY
    from core.image_loader import _read_raw, linear_raw_metadata_matches
    from core.resource_policy import require_memory

    def bounds(shape):
        height, width = shape[:2]
        patch_width, patch_height = min(size[0], width), min(size[1], height)
        left = round((width - patch_width) * position[0])
        top = round((height - patch_height) * position[1])
        return left, top, patch_width, patch_height

    origin = full_size = None

    def copy_patch(pixels):
        nonlocal origin, full_size
        _check_develop_cancel(should_cancel)
        x, y, w, h = bounds(pixels.shape)
        origin = x, y
        full_size = pixels.shape[1], pixels.shape[0]
        crop = pixels[y:y + h, x:x + w]
        require_memory(crop.nbytes)
        return crop.copy(order='C')

    _check_develop_cancel(should_cancel)
    cfg = settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()
    stamp = _preview_file_stamp(path)
    if linear_frame is not None:
        from core.source_frames import (
            _is_uncompressed_contiguous_linear_dng, _read_direct_linear_dng_region,
        )
        from utils.linear_dng import develop_linear, load_linear_raw

        source = linear_frame
        source.validate_source()
        if source._raw_kind == 'linear_direct' and (source.scale != 1 or source.transforms):
            source = replace(source, shape=source.native_shape, scale=1, transforms=())
        if _is_uncompressed_contiguous_linear_dng(source):
            x, y, w, h = bounds(source.shape)
            patch = _read_direct_linear_dng_region(source, x, y, w, h, should_cancel=should_cancel)
            if patch is not None:
                patch = develop_linear(patch, source.linear_metadata, develop_settings=settings,
                                       should_cancel=should_cancel)
                return patch, (x, y), (source.shape[1], source.shape[0])

    cache_key = (stamp, cfg, linear_frame is not None)
    if use_cache:
        cached_img = cached_meta = None
        with _RAW_REGION_CACHE_LOCK:
            if _RAW_REGION_CACHE_ENTRY is not None and _RAW_REGION_CACHE_ENTRY[0] == cache_key:
                _, cached_img, cached_meta = _RAW_REGION_CACHE_ENTRY
        if cached_img is not None:
            if linear_frame is None:
                patch = copy_patch(cached_img)
                _check_develop_cancel(should_cancel)
                if _preview_file_stamp(path) != stamp:
                    clear_raw_develop_region_cache()
                    raise OSError(f"RAW source changed while developing: {path}")
                return patch, origin, full_size
            if linear_raw_metadata_matches(cached_meta, linear_frame.linear_metadata):
                patch = copy_patch(cached_img)
                patch = develop_linear(patch, cached_meta, develop_settings=settings,
                                       should_cancel=should_cancel)
                _check_develop_cancel(should_cancel)
                if _preview_file_stamp(path) != stamp:
                    clear_raw_develop_region_cache()
                    raise OSError(f"RAW source changed while developing: {path}")
                return patch, origin, full_size

    # Evict any prior single-entry full frame before allocating a new decode.
    clear_raw_develop_region_cache()
    if on_full_decode is not None:
        on_full_decode()
    if linear_frame is None:
        if use_cache:
            full = _read_raw(path, settings=settings, should_cancel=should_cancel)
            if full is None:
                raise ValueError("No full-resolution RAW decoder could read this source")
            _check_develop_cancel(should_cancel)
            if _preview_file_stamp(path) != stamp:
                raise OSError(f"RAW source changed while developing: {path}")
            patch = copy_patch(full)
            with _RAW_REGION_CACHE_LOCK:
                _RAW_REGION_CACHE_ENTRY = (cache_key, full, None)
        else:
            patch = _read_raw(path, settings=settings, should_cancel=should_cancel, select_pixels=copy_patch)
            if patch is None:
                raise ValueError("No full-resolution RAW decoder could read this source")
            _check_develop_cancel(should_cancel)
            if _preview_file_stamp(path) != stamp:
                raise OSError(f"RAW source changed while developing: {path}")
    else:
        full, metadata = load_linear_raw(
            path, develop_settings=settings, should_cancel=should_cancel, use_implicit_default=True,
        )
        if not linear_raw_metadata_matches(metadata, linear_frame.linear_metadata):
            raise ValueError(f"Camera calibration changed: {path}")
        _check_develop_cancel(should_cancel)
        if _preview_file_stamp(path) != stamp:
            raise OSError(f"RAW source changed while developing: {path}")
        patch = copy_patch(full)
        if use_cache:
            with _RAW_REGION_CACHE_LOCK:
                _RAW_REGION_CACHE_ENTRY = (cache_key, full, metadata)
        else:
            del full
        patch = develop_linear(patch, metadata, develop_settings=settings, should_cancel=should_cancel)

    _check_develop_cancel(should_cancel)
    return patch, origin, full_size


_BRADFORD_M = np.asarray(
    [
        [0.8951000, 0.2664000, -0.1614000],
        [-0.7502000, 1.7135000, 0.0367000],
        [0.0389000, -0.0685000, 1.0296000],
    ],
    dtype=np.float64,
)
_BRADFORD_INV = np.linalg.inv(_BRADFORD_M)
_D50_XYZ = np.asarray([0.9642029, 1.0000000, 0.8249054], dtype=np.float64)


def _s15fixed16(value: float) -> int:
    return int(round(float(value) * 65536.0))


def _xyz_tag_bytes(xyz: Sequence[float]) -> bytes:
    return struct.pack(">4sIiii", b"XYZ ", 0, *(_s15fixed16(v) for v in xyz[:3]))


def _curv_gamma_tag_bytes(gamma: float) -> bytes:
    # ICC 'curv' count=1 stores u8Fixed8 gamma (e.g. 2.2 -> 563, 1.8 -> 461).
    return struct.pack(">4sIIH2x", b"curv", 0, 1, max(1, int(round(float(gamma) * 256.0))))


def _text_tag_bytes(label: str) -> bytes:
    raw = label.encode("ascii", "replace") + b"\x00"
    return struct.pack(">4sI", b"text", 0) + raw


def _desc_tag_bytes(label: str) -> bytes:
    raw = label.encode("ascii", "replace") + b"\x00"
    # v2 'desc' type: signature + reserved + ascii count + ascii + unicode(0,0) + script(0,0,67B)
    return struct.pack(">4sII", b"desc", 0, len(raw)) + raw + b"\x00" * 78


def _build_matrix_icc_profile(name: str, rgb_to_xyz: Sequence[Sequence[float]], gamma: float) -> bytes:
    mat = np.asarray(rgb_to_xyz, dtype=np.float64)
    src_wp = mat.sum(axis=1)
    if not np.allclose(src_wp, _D50_XYZ, atol=2e-3):
        cone_src = _BRADFORD_M @ src_wp
        cone_dst = _BRADFORD_M @ _D50_XYZ
        adapt = _BRADFORD_INV @ np.diag(cone_dst / cone_src) @ _BRADFORD_M
        mat = adapt @ mat

    trc = _curv_gamma_tag_bytes(gamma)
    tags: list[tuple[bytes, bytes]] = [
        (b"cprt", _text_tag_bytes("OpenFocus RAW Develop")),
        (b"desc", _desc_tag_bytes(name)),
        (b"wtpt", _xyz_tag_bytes(_D50_XYZ)),
        (b"rXYZ", _xyz_tag_bytes(mat[:, 0])),
        (b"gXYZ", _xyz_tag_bytes(mat[:, 1])),
        (b"bXYZ", _xyz_tag_bytes(mat[:, 2])),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
    ]

    header_size = 128
    table_size = 4 + len(tags) * 12
    offset = header_size + table_size
    body = bytearray()
    entries = bytearray(struct.pack(">I", len(tags)))
    for sig, payload in tags:
        padded_len = (len(payload) + 3) & ~3
        entries.extend(struct.pack(">4sII", sig, offset, len(payload)))
        body.extend(payload)
        body.extend(b"\x00" * (padded_len - len(payload)))
        offset += padded_len

    total_size = offset
    return _assemble_icc_v2(total_size, bytes(entries), bytes(body))


def _assemble_icc_v2(total_size: int, entries: bytes, body: bytes) -> bytes:
    header = bytearray(128)
    struct.pack_into(">I4sI4s4s4s", header, 0, total_size, b"OFCS", 0x02100000, b"mntr", b"RGB ", b"XYZ ")
    struct.pack_into(">HHHHHH", header, 24, 2026, 1, 1, 0, 0, 0)
    struct.pack_into(">4s4sII", header, 36, b"acsp", b"MSFT", 0, 0)
    struct.pack_into(
        ">iii",
        header,
        68,
        _s15fixed16(_D50_XYZ[0]),
        _s15fixed16(_D50_XYZ[1]),
        _s15fixed16(_D50_XYZ[2]),
    )
    return bytes(header) + entries + body


@lru_cache(maxsize=8)
def icc_profile_for_output_color(output_color: str = "srgb") -> bytes:
    """Return a valid embedded ICC profile matching ``RawDevelopSettings.output_color``."""
    color = str(output_color or "srgb").strip().lower()
    if color not in OUTPUT_COLOR_SPACES or color == "srgb":
        from utils.image_utils import srgb_icc_profile
        return srgb_icc_profile()
    labels = {
        "adobe": "Adobe RGB (1998)",
        "prophoto": "ProPhoto RGB",
        "wide": "Wide Gamut RGB",
    }
    gamma = _COLOR_SPACE_GAMMA.get(color, (2.2, 0.0))[0]
    matrix = _COLOR_SPACE_RGB_TO_XYZ[color]
    return _build_matrix_icc_profile(labels[color], matrix, gamma)
