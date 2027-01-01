"""Camera RAW develop configuration, LibRaw parameter mapping, and external DNG fallback."""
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
WB_SHIFT_MIN, WB_SHIFT_MAX = -1.0, 1.0
EXPOSURE_EV_MIN, EXPOSURE_EV_MAX = -2.0, 2.0
RAW_DEVELOP_SETTINGS_KEYS: dict[str, str] = {
    n: f"raw_develop/{n}" for n in (
        "wb_mode", "wb_temp_shift", "wb_tint_shift", "highlight_mode", "demosaic",
        "exposure_ev", "auto_bright", "output_color", "external_dng_converter_path",
    )
}
_HIGHLIGHT_INT_CODES = {"clip": 0, "unclip": 1, "blend": 2, "rebuild": 5}
_HIGHLIGHT_ENUM_NAMES = {"clip": "Clip", "unclip": "Ignore", "blend": "Blend", "rebuild": "ReconstructDefault"}
_DEMOSAIC_ENUM_NAMES = {"ahd": "AHD", "dcb": "DCB", "vng": "VNG", "ppg": "PPG", "linear": "LINEAR"}
_COLOR_SPACE_ENUM_NAMES = {"srgb": "sRGB", "adobe": "Adobe", "prophoto": "ProPhoto", "wide": "Wide"}
_COLOR_SPACE_GAMMA = {"srgb": (2.4, 12.92), "adobe": (2.2, 0.0), "prophoto": (1.8, 0.0), "wide": (2.2, 0.0)}
_COLOR_SPACE_RGB_TO_XYZ = {
    "srgb": ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041)),
    "adobe": ((0.5767309, 0.1855540, 0.1881852), (0.2973769, 0.6273491, 0.0752741), (0.0270343, 0.0706872, 0.9911085)),
    "prophoto": ((0.7976749, 0.1351917, 0.0313534), (0.2880402, 0.7118741, 0.0000857), (0.0000000, 0.0000000, 0.8252100)),
    "wide": ((0.7161046, 0.1009296, 0.1471858), (0.2581874, 0.7249378, 0.0168748), (0.0000000, 0.0517813, 0.7734287)),
}
_TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")
_WB_KWARGS = {"camera": (True, False), "auto": (False, True), "daylight": (False, False), "custom": (False, False)}

def _clamp_finite(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number)) if math.isfinite(number) else default

def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or isinstance(value, (int, float)):
        return default if value is None else bool(value)
    text = str(value).strip().lower()
    return True if text in ("true", "1", "yes", "on") else (False if text in ("false", "0", "no", "off") else default)

def _pick_choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or default).strip().lower()
    return text if text in allowed else default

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
        return RawDevelopSettings(
            wb_mode=_pick_choice(self.wb_mode, WB_MODES, "camera"),
            wb_temp_shift=round(_clamp_finite(self.wb_temp_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0), 4),
            wb_tint_shift=round(_clamp_finite(self.wb_tint_shift, WB_SHIFT_MIN, WB_SHIFT_MAX, 0.0), 4),
            highlight_mode=_pick_choice(self.highlight_mode, HIGHLIGHT_MODES, "clip"),
            demosaic=_pick_choice(self.demosaic, DEMOSAIC_ALGORITHMS, "ahd"),
            exposure_ev=round(_clamp_finite(self.exposure_ev, EXPOSURE_EV_MIN, EXPOSURE_EV_MAX, 0.0), 4),
            auto_bright=_coerce_bool(self.auto_bright, False),
            output_color=_pick_choice(self.output_color, OUTPUT_COLOR_SPACES, "srgb"),
            external_dng_converter_path=str(self.external_dng_converter_path or "").strip(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize normalized fields to a plain JSON-safe dictionary."""
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "RawDevelopSettings":
        """Build a normalized ``RawDevelopSettings`` from a dictionary."""
        if not isinstance(data, Mapping):
            return cls()
        defaults = cls()
        return cls(**{k: data.get(k, getattr(defaults, k)) for k in RAW_DEVELOP_SETTINGS_KEYS}).normalized()

    def is_default(self) -> bool:
        """Whether all develop parameters (ignoring converter path) equal defaults."""
        norm, default = self.normalized(), RawDevelopSettings()
        return all(getattr(norm, k) == getattr(default, k) for k in RAW_DEVELOP_SETTINGS_KEYS if k != "external_dng_converter_path")

def _norm_settings(settings: Optional[RawDevelopSettings]) -> RawDevelopSettings:
    return settings.normalized() if isinstance(settings, RawDevelopSettings) else RawDevelopSettings()

_ACTIVE_DEVELOP_OVERRIDES: list[RawDevelopSettings] = []
_ACTIVE_DEVELOP_LOCK = threading.Lock()

@contextmanager
def override_raw_develop_settings(config: Optional[RawDevelopSettings]) -> Iterator[Optional[RawDevelopSettings]]:
    """Temporarily override ``load_raw_develop_settings()`` across worker threads."""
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
    return RawDevelopSettings.from_dict({
        f: store.value(k) if store.contains(k) else getattr(defaults, f) for f, k in RAW_DEVELOP_SETTINGS_KEYS.items()
    })

def load_saved_raw_develop_settings() -> RawDevelopSettings:
    """The user's own settings, also while a background job such as Watch Folder develops with others."""
    try:
        store = _get_store()
    except Exception:
        logger.debug("Using default RawDevelopSettings when store is unavailable", exc_info=True)
        return RawDevelopSettings()
    return load_raw_develop_settings(store)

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
    temp_shift: float, tint_shift: float, camera_wb: Optional[Sequence[float]] = None,
) -> list[float]:
    """Compute 4-channel LibRaw ``user_wb`` multipliers from Temp/Tint shifts."""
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
    r_mul, b_mul, g_mul = 2.0 ** (temp * 0.55), 2.0 ** (-temp * 0.55), 2.0 ** (-tint * 0.40)
    return [round(base[0] * r_mul, 6), round(base[1] * g_mul, 6), round(base[2] * b_mul, 6), round(base[3] * g_mul, 6)]

def _resolve_rawpy(rawpy_module=None):
    if rawpy_module is not None:
        return rawpy_module
    try:
        import rawpy
        return rawpy
    except ImportError:
        return None

def _resolve_rawpy_enum(rawpy_mod, cls_name: str, mapping: dict[str, str], name: str,
                        default_attr: str, *, check_supported: bool = False):
    enum_cls = getattr(rawpy_mod, cls_name, None) if rawpy_mod is not None else None
    if enum_cls is None:
        return None
    for attr in (mapping.get(name, default_attr), default_attr):
        member = getattr(enum_cls, attr, None)
        if member is not None and (not check_supported or getattr(member, "isSupported", True)):
            return member
    return None

def _apply_develop_enums(kwargs: dict[str, Any], cfg: RawDevelopSettings, rawpy_mod, *, include_color: bool) -> None:
    if include_color or cfg.highlight_mode != "clip":
        member = _resolve_rawpy_enum(rawpy_mod, "HighlightMode", _HIGHLIGHT_ENUM_NAMES, cfg.highlight_mode, "Clip")
        kwargs["highlight_mode"] = member if member is not None else _HIGHLIGHT_INT_CODES.get(cfg.highlight_mode, 0)
    if (demosaic := _resolve_rawpy_enum(rawpy_mod, "DemosaicAlgorithm", _DEMOSAIC_ENUM_NAMES,
                                        cfg.demosaic, "AHD", check_supported=True)) is not None:
        kwargs["demosaic_algorithm"] = demosaic
    if include_color and (cs := _resolve_rawpy_enum(rawpy_mod, "ColorSpace", _COLOR_SPACE_ENUM_NAMES,
                                                    cfg.output_color, "sRGB")) is not None:
        kwargs["output_color"] = cs

def build_rawpy_postprocess_kwargs(
    settings: Optional[RawDevelopSettings], *, bps: int = 16, half_size: bool = False,
    camera_wb: Optional[Sequence[float]] = None, rawpy_module=None,
) -> dict[str, Any]:
    """Translate ``RawDevelopSettings`` into ``rawpy.RawPy.postprocess`` kwargs."""
    cfg, rawpy_mod = _norm_settings(settings), _resolve_rawpy(rawpy_module)
    use_cam_wb, use_auto_wb = _WB_KWARGS.get(cfg.wb_mode, (True, False))
    kwargs: dict[str, Any] = {
        "output_bps": 8 if int(bps) == 8 else 16, "no_auto_bright": not cfg.auto_bright,
        "gamma": _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92)), "half_size": bool(half_size),
        "use_camera_wb": use_cam_wb, "use_auto_wb": use_auto_wb,
    }
    if cfg.wb_mode == "custom":
        kwargs["user_wb"] = compute_custom_wb_multipliers(cfg.wb_temp_shift, cfg.wb_tint_shift, camera_wb=camera_wb)
    _apply_develop_enums(kwargs, cfg, rawpy_mod, include_color=True)
    if abs(cfg.exposure_ev) > 1e-6:
        kwargs["exp_shift"] = round(float(2.0 ** cfg.exposure_ev), 6)
    return kwargs

def build_linear_rawpy_postprocess_kwargs(
    settings: Optional[RawDevelopSettings], *, half_size: bool = False, rawpy_module=None,
) -> dict[str, Any]:
    """Postprocess kwargs for camera-linear decoding (``utils/linear_dng.py``)."""
    rawpy_mod = _resolve_rawpy(rawpy_module)
    kwargs: dict[str, Any] = {
        "user_wb": [1, 1, 1, 1], "no_auto_scale": True, "no_auto_bright": True,
        "gamma": (1, 1), "output_bps": 16, "half_size": bool(half_size),
    }
    if rawpy_mod is not None and hasattr(rawpy_mod, "ColorSpace"):
        kwargs["output_color"] = rawpy_mod.ColorSpace.raw
    if settings is not None:
        _apply_develop_enums(kwargs, settings.normalized(), rawpy_mod, include_color=False)
    return kwargs

_MOST_BALANCE = 8.0         # largest gain between two colours; more would leave the weaker one too few codes

def linear_demosaic_balance(neutral: Sequence[float], post_kwargs: Mapping[str, Any], *, rawpy_module=None):
    """RGB factors, at most 1, to scale a camera-linear mosaic by before demosaicing; ``None`` for no scaling.

    Demosaicing takes red and blue detail from green, which only holds when gray gives the three equal
    values. Without white balance the detail comes out too strong and leaves green and magenta fringes.
    Callers pass mosaics only and divide the factors out again with :func:`undo_linear_balance`.
    """
    if post_kwargs.get("half_size"):
        return None         # each output pixel already has all three colours
    rawpy_mod = _resolve_rawpy(rawpy_module)
    bilinear = getattr(getattr(rawpy_mod, "DemosaicAlgorithm", None), "LINEAR", None)
    if bilinear is not None and post_kwargs.get("demosaic_algorithm") == bilinear:
        return None         # colours are interpolated one by one
    gains = 1.0 / np.asarray(neutral, dtype=np.float64)
    if gains.shape != (3,) or not np.isfinite(gains).all() or np.any(gains <= 0):
        return None
    gains = np.minimum(gains / gains.min(), _MOST_BALANCE)
    return None if gains.max() < 1.001 else gains / gains.max()

def balanced_linear_kwargs(post_kwargs: Mapping[str, Any], balance, *, rawpy_module=None) -> dict[str, Any]:
    """Postprocess kwargs that scale the mosaic by ``balance`` and its sensor range to 65535."""
    kwargs = dict(post_kwargs)
    red, green, blue = (float(value) for value in balance)
    # A maximum taken from the photo itself would give each photo of a stack its own brightness.
    kwargs.update(user_wb=[red, green, blue, green], no_auto_scale=False, adjust_maximum_thr=0.0)
    # Any mode but clipping scales the strongest colour by 1, so nothing saturates before the sensor does.
    modes = _resolve_rawpy(rawpy_module).HighlightMode
    if kwargs.get("highlight_mode", modes.Clip) == modes.Clip:
        kwargs["highlight_mode"] = modes.Ignore
    return kwargs

def undo_linear_balance(rgb: np.ndarray, balance, *, bgr: bool, should_cancel=None) -> np.ndarray:
    """Divide ``balance`` out of balanced RGB codes, in place where possible, optionally giving BGR."""
    matrix = np.zeros((3, 4), np.float32)
    inv = [0.0, 0.0, 0.0]
    off = [0.0, 0.0, 0.0]
    for channel, factor in enumerate(balance):
        row = 2 - channel if bgr else channel
        inv[channel] = 1.0 / factor
        matrix[row, channel] = inv[channel]
        # LibRaw cuts codes off below the point; aim for the middle of what each code stands for.
        off[channel] = 0.0 if factor == 1 else 0.5 / factor
        matrix[row, 3] = off[channel]
    out = rgb if rgb.flags.writeable else np.empty_like(rgb)
    native = None
    if rgb.dtype == np.uint16 and rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.flags.c_contiguous:
        try:
            from core import _native
        except ImportError:
            _native = None
        module = _native.load_native() if _native is not None else None
        native = getattr(module, "of_raw_undo_linear_balance_u16", None)
    rows = max(1, (4 << 20) // max(1, rgb.shape[1] * 6))
    for start in range(0, rgb.shape[0], rows):
        _check_develop_cancel(should_cancel)
        band = rgb[start:start + rows]
        if native is not None:
            native(band, out[start:start + rows], inv[0], inv[1], inv[2],
                   off[0], off[1], off[2], bgr)
            continue
        restored = cv2.transform(band, matrix)
        if band.min() == 0:         # black stays black
            restored[(band == 0)[..., ::-1] if bgr else band == 0] = 0
        out[start:start + rows] = restored
    return out

def _candidate_dng_converter_paths() -> list[str]:
    candidates: list[str] = []
    if sys.platform == "win32":
        for root in (os.environ.get("PROGRAMFILES", r"C:\Program Files"),
                     os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")):
            if root:
                candidates.append(os.path.join(root, "Adobe", "Adobe DNG Converter", "Adobe DNG Converter.exe"))
        which_names = ("Adobe DNG Converter.exe", "dng_converter.exe")
    elif sys.platform == "darwin":
        app_bin = "Adobe DNG Converter.app/Contents/MacOS/Adobe DNG Converter"
        candidates.extend([f"/Applications/{app_bin}", os.path.expanduser(f"~/Applications/{app_bin}")])
        which_names = ("Adobe DNG Converter", "dng_converter")
    else:
        which_names = ("adobe-dng-converter", "dng_converter", "Adobe DNG Converter")
    candidates.extend(found for name in which_names if (found := shutil.which(name)))
    return candidates

def detect_external_dng_converter() -> str:
    """Return the path to an installed system DNG Converter CLI, or ``""``."""
    return next((os.path.abspath(c) for c in _candidate_dng_converter_paths() if validate_dng_converter_path(c)[0]), "")

def validate_dng_converter_path(path: str) -> tuple[bool, str]:
    """Validate a user-supplied external DNG Converter executable path."""
    resolved = str(path or "").strip()
    if not resolved:
        return False, "empty"
    if sys.platform == "darwin" and resolved.endswith(".app") and os.path.isdir(resolved):
        if os.path.isfile(inner := os.path.join(resolved, "Contents", "MacOS", "Adobe DNG Converter")):
            resolved = inner
    if not os.path.exists(resolved):
        return False, "not_found"
    if not os.path.isfile(resolved):
        return False, "not_file"
    return (False, "not_executable") if os.name != "nt" and not os.access(resolved, os.X_OK) else (True, resolved)

def build_dng_converter_command(converter_path: str, input_path: str, output_dir: str, output_name: str) -> list[str]:
    """Build a safe argv list (no shell interpolation) for the external DNG Converter."""
    ok, resolved = validate_dng_converter_path(converter_path)
    if not ok:
        raise FileNotFoundError(f"External DNG Converter executable is invalid ({resolved}): {converter_path}")
    return [resolved, "-u", "-p0", "-d", os.fspath(output_dir), "-o", str(output_name), os.fspath(input_path)]

def _raw_temp_parent() -> str:
    from core.frame_storage import storage_directory
    parent = storage_directory()
    os.makedirs(parent, exist_ok=True)
    return parent

def convert_raw_via_external_dng(
    input_path: str, converter_path: str, *, output_dir: Optional[str] = None,
    timeout: float = 120.0, should_cancel=None,
) -> str:
    """Invoke the configured external DNG Converter CLI to produce a readable DNG."""
    source = os.path.abspath(os.fspath(input_path))
    if not os.path.isfile(source):
        raise FileNotFoundError(f"RAW source not found: {source}")
    target_dir = os.path.abspath(output_dir) if output_dir else tempfile.mkdtemp(prefix="openfocus-dng-", dir=_raw_temp_parent())
    os.makedirs(target_dir, exist_ok=True)
    output_name = f"{os.path.splitext(os.path.basename(source))[0] or 'converted'}.dng"
    output_path = os.path.join(target_dir, output_name)
    cmd = build_dng_converter_command(converter_path, source, target_dir, output_name)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    if should_cancel is None:
        proc = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=timeout, check=False, creationflags=creationflags)
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    else:
        _check_develop_cancel(should_cancel)
        deadline = time.monotonic() + timeout
        with subprocess.Popen(cmd, shell=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, creationflags=creationflags) as proc:
            try:
                while True:
                    _check_develop_cancel(should_cancel)
                    if (remaining := deadline - time.monotonic()) <= 0:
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
        msg = (stderr or stdout or "").strip()
        raise RuntimeError(f"External DNG Converter failed (exit {returncode})" + (f": {msg}" if msg else ""))
    return output_path

def _check_develop_cancel(should_cancel) -> None:
    if should_cancel is not None and should_cancel():
        raise InterruptedError("RAW development cancelled")

@contextmanager
def open_raw_with_dng_fallback(
    path: str, settings: Optional[RawDevelopSettings] = None, *, rawpy_module=None, should_cancel=None,
) -> Iterator[tuple[Any, str]]:
    """Open a RAW file with LibRaw, falling back to an external DNG Converter if configured."""
    if (rawpy_mod := _resolve_rawpy(rawpy_module)) is None:
        raise ImportError("Camera RAW support is unavailable (rawpy/LibRaw).")
    _check_develop_cancel(should_cancel)
    source_path = os.fspath(path)
    with ExitStack() as stack:
        raw, opened_path = stack.enter_context(rawpy_mod.RawPy()), source_path
        try:
            raw.open_file(source_path)
        except Exception as first_exc:
            _check_develop_cancel(should_cancel)
            ok, converter = (validate_dng_converter_path(settings.external_dng_converter_path)
                             if settings is not None and settings.external_dng_converter_path else (False, ""))
            if not ok or not os.path.isfile(source_path):
                raise
            stack.close()
            logger.info("Native LibRaw open failed for %s (%s); attempting external DNG fallback.", source_path, first_exc)
            temp_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="openfocus-dng-", dir=_raw_temp_parent()))
            try:
                converted = convert_raw_via_external_dng(source_path, converter, output_dir=temp_dir, should_cancel=should_cancel)
            except InterruptedError:
                raise
            except Exception as fallback_exc:
                raise RuntimeError(f"LibRaw failed ({first_exc}) and external DNG fallback failed ({fallback_exc})") from fallback_exc
            _check_develop_cancel(should_cancel)
            raw = stack.enter_context(rawpy_mod.RawPy())
            raw.open_file(converted)
            opened_path = converted
        _check_develop_cancel(should_cancel)
        yield raw, opened_path

@dataclass
class _LinearPreviewEntry:
    linear_rgb: np.ndarray
    xyz_to_cam: np.ndarray
    camera_wb: np.ndarray
    daylight_wb: np.ndarray
    auto_wb: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(self.linear_rgb.nbytes)

_RAW_PREVIEW_CACHE: OrderedDict[tuple[Any, ...], _LinearPreviewEntry] = OrderedDict()
_RAW_PREVIEW_CACHE_LOCK = threading.Lock()
_RAW_PREVIEW_CACHE_MAX_ENTRIES = 6
_RAW_PREVIEW_CEILING_MIN_BYTES = 32 * 1024 * 1024
_RAW_PREVIEW_CEILING_MAX_BYTES = 512 * 1024 * 1024
_RAW_REGION_CACHE_LOCK = threading.Lock()
_RAW_REGION_CACHE_ENTRY: Optional[tuple[tuple[Any, ...], np.ndarray, Any]] = None

def _raw_preview_cache_ceiling() -> int:
    """Dynamic preview-cache ceiling: the 32 MiB floor unless more frame RAM is
    available, capped at 512 MiB so one huge 8K frame cannot monopolise memory."""
    try:
        from core.resource_policy import frame_ram_budget, probe_memory
        budget = frame_ram_budget(probe_memory())
    except Exception:
        budget = 0
    return max(_RAW_PREVIEW_CEILING_MIN_BYTES,
               min(_RAW_PREVIEW_CEILING_MAX_BYTES, int(budget) // 8))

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

def _preview_cache_key(path: str, cfg: RawDevelopSettings, max_edge: int) -> tuple[Any, ...]:
    resolved, size, mtime_ns = _preview_file_stamp(path)
    return (resolved, size, mtime_ns, cfg.demosaic, cfg.highlight_mode, int(max_edge), cfg.external_dng_converter_path)

def has_cached_raw_develop_preview(
    path: str, settings: Optional[RawDevelopSettings] = None, *, max_side: int = 720,
) -> bool:
    """Return True when the bounded linear preview for ``path`` is already cached."""
    if not path:
        return False
    key = _preview_cache_key(path, _norm_settings(settings), max(64, int(max_side)))
    with _RAW_PREVIEW_CACHE_LOCK:
        return key in _RAW_PREVIEW_CACHE

def _normalize_wb_triplet(values: Any) -> Optional[np.ndarray]:
    if values is None:
        return None
    try:
        arr = np.asarray([float(v) for v in values], dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size < 3 or not np.isfinite(wb := arr[:3].copy()).all() or np.any(wb <= 0):
        return None
    wb /= wb[1]
    return wb

def _compute_auto_wb(linear_rgb: np.ndarray) -> np.ndarray:
    means = linear_rgb.reshape(-1, 3).mean(axis=0, dtype=np.float64)
    return np.clip(means[1] / means, 0.25, 4.0) if np.all(np.isfinite(means)) and np.all(means > 1e-6) else np.ones(3, dtype=np.float64)

def _apply_exif_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    ops = {
        2: lambda img: cv2.flip(img, 1), 3: lambda img: cv2.rotate(img, cv2.ROTATE_180),
        4: lambda img: cv2.flip(img, 0), 5: cv2.transpose, 6: lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        7: lambda img: cv2.flip(cv2.transpose(img), -1), 8: lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
    }
    return np.ascontiguousarray(op(image)) if (op := ops.get(orientation)) is not None else image

def _resize_rgb_to_max_edge(rgb: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if (longest := max(h, w)) <= max_edge:
        return rgb
    scale = max_edge / float(longest)
    return cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

def _decode_dng_floats(arr: np.ndarray, *, as_rational: bool, signed: bool) -> Optional[np.ndarray]:
    if as_rational:
        if arr.size % 2 != 0 or np.any((den := arr[1::2]) <= 0):
            return None
        out = arr[::2] / den
    else:
        out = arr
    return out if np.isfinite(out).all() and (signed or not np.any(out < 0)) else None

def _read_dng_rationals(tag_value: Any, count: int, signed: bool = False) -> Optional[np.ndarray]:
    if tag_value is None:
        return None
    try:
        if isinstance(tag_value, (bytes, bytearray)):
            arr = np.asarray(np.frombuffer(tag_value, dtype=np.uint8), dtype=np.float64).reshape(-1)
        else:
            arr = np.asarray(tag_value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    return _decode_dng_floats(arr, as_rational=(arr.size == count * 2), signed=signed) if arr.size in (count, count * 2) else None

def _read_dng_tag_floats(tag, *, signed: bool = False) -> Optional[np.ndarray]:
    if tag is None:
        return None
    try:
        value = getattr(tag, "value", tag)
        dtype_name = str(getattr(getattr(tag, "dtype", None), "name", "") or "").upper()
        if isinstance(value, (bytes, bytearray)):
            arr = np.asarray(np.frombuffer(value, dtype=np.uint8), dtype=np.float64).reshape(-1)
        else:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    if arr.size == 0:
        return None
    count = int(getattr(tag, "count", arr.size) or arr.size)
    return _decode_dng_floats(arr, as_rational=("RATIONAL" in dtype_name) or (arr.size == count * 2 > 0), signed=signed)

def _read_dng_level(raw_page, tags, tag_id: int, default: float, *, signed: bool) -> Optional[np.ndarray]:
    level = np.full(3, default, dtype=np.float32)
    if (tag := raw_page.tags.get(tag_id) or tags.get(tag_id)) is None:
        return level
    if (vals := _read_dng_tag_floats(tag, signed=signed)) is None or (vals.size != 1 and vals.size < 3):
        return None
    level[:] = float(vals[0]) if vals.size == 1 else vals[:3].astype(np.float32)
    return level

def _try_extract_linear_dng_preview_entry(path: str, max_edge: int) -> Optional[_LinearPreviewEntry]:
    """Fast downsampled reader for uncompressed/tiled LinearRaw DNGs via tifffile."""
    try:
        with open(path, "rb") as stream:
            if stream.read(4) not in _TIFF_SIGNATURES:
                return None
        import tifffile
        from core._source_frame_raw import _is_auxiliary_tiff_page
        with tifffile.TiffFile(path) as tif:
            if not getattr(tif, "is_dng", False):
                return None
            top_pages = [p for p in tif.pages if not _is_auxiliary_tiff_page(p)]
            if not top_pages:
                return None
            full_top = [p for p in top_pages if not getattr(p, "is_reduced", False)]
            if len(full_top) == 1:
                root = full_top[0]
            elif not full_top and len(top_pages) == 1:
                root = top_pages[0]
            else:
                return None
            tags = root.tags
            pages = [root] + [c for p in top_pages for c in (p.pages or ()) if not _is_auxiliary_tiff_page(c)]
            if any(code in d.tags for d in pages for code in (50712, 50934, 50937, 50938, 50939, 50981, 50982, 51008, 51009, 51022)):
                return None
            raw_pages = [p for p in pages if not _is_auxiliary_tiff_page(p)
                         and int(p.photometric.value) == 34892 and int(p.samplesperpixel) == 3]
            if len(raw_pages) != 1 or raw_pages[0].dtype != np.uint16 or raw_pages[0].ndim != 3:
                return None
            raw_page = raw_pages[0]
            if (scale_tag := raw_page.tags.get(50718) or tags.get(50718)) is not None:
                dscale = _read_dng_tag_floats(scale_tag, signed=False)
                if dscale is None or dscale.size < 2 or not np.allclose(dscale[:2], (1.0, 1.0), atol=1e-4):
                    return None
            if (repeat_tag := raw_page.tags.get(50713) or tags.get(50713)) is not None:
                repeat = _read_dng_tag_floats(repeat_tag, signed=False)
                if repeat is None or repeat.size != 2 or not np.allclose(repeat[:2], (1.0, 1.0), atol=1e-4):
                    return None
            ill1, ill2 = tags.get(50778), tags.get(50779)
            ill1_val = _read_dng_tag_floats(ill1, signed=False) if ill1 is not None else None
            ill2_val = _read_dng_tag_floats(ill2, signed=False) if ill2 is not None else None
            ill1_id = int(round(float(ill1_val[0]))) if ill1_val is not None and ill1_val.size == 1 else None
            ill2_id = int(round(float(ill2_val[0]))) if ill2_val is not None and ill2_val.size == 1 else None
            matrix_tag = tags.get(50722 if (ill1_id is None or ill1_id != 21) and ill2_id == 21 else 50721)
            neutral_tag = tags.get(50728)
            matrix_vals = _read_dng_rationals(matrix_tag.value if matrix_tag is not None else None, 9, signed=True)
            neutral = _read_dng_rationals(neutral_tag.value if neutral_tag is not None else None, 3, signed=False)
            if matrix_vals is None or neutral is None or np.any(neutral <= 0):
                return None
            xyz_to_cam, camera_wb = matrix_vals.reshape(3, 3), 1.0 / neutral
            camera_wb /= camera_wb.min()
            black = _read_dng_level(raw_page, tags, 50714, 0.0, signed=True)
            white = _read_dng_level(raw_page, tags, 50717, 65535.0, signed=False)
            if black is None or white is None or np.any((span := white - black) <= 0.0):
                return None
            inv_span = (1.0 / span).astype(np.float32)
            orient_tag = raw_page.tags.get("Orientation") or tags.get("Orientation")
            orientation = 1
            if orient_tag is not None:
                orient = _read_dng_tag_floats(orient_tag, signed=False)
                if orient is None or orient.size != 1:
                    return None
                orientation = int(round(float(orient[0])))
            h, w = int(raw_page.shape[0]), int(raw_page.shape[1])
            y0, x0, y1, x1 = 0, 0, h, w
            if (area_tag := raw_page.tags.get(50829) or tags.get(50829)) is not None:
                area = _read_dng_tag_floats(area_tag, signed=False)
                if area is None or area.size != 4:
                    return None
                aa = [int(round(float(v))) for v in area]
                if not (0 <= aa[0] < aa[2] <= h and 0 <= aa[1] < aa[3] <= w):
                    return None
                y0, x0, y1, x1 = aa
            origin_tag, size_tag = raw_page.tags.get(50719) or tags.get(50719), raw_page.tags.get(50720) or tags.get(50720)
            if origin_tag is not None or size_tag is not None:
                ov = _read_dng_tag_floats(origin_tag, signed=False) if origin_tag is not None else np.zeros(2)
                if ov is None or ov.size < 2:
                    return None
                ox, oy = int(round(float(ov[0]))), int(round(float(ov[1])))
                sv = _read_dng_tag_floats(size_tag, signed=False) if size_tag is not None else None
                if size_tag is not None and (sv is None or sv.size < 2):
                    return None
                cw, ch = (int(round(float(sv[0]))), int(round(float(sv[1])))) if sv is not None else ((x1 - x0) - ox, (y1 - y0) - oy)
                nx0, ny0, nx1, ny1 = x0 + ox, y0 + oy, x0 + ox + cw, y0 + oy + ch
                if not (x0 <= nx0 < nx1 <= x1 and y0 <= ny0 < ny1 <= y1):
                    return None
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1
            ch, cw = y1 - y0, x1 - x0
            if raw_page.is_memmappable:
                mapped = raw_page.asarray(out="memmap")
                view = mapped[y0:y1, x0:x1]
                # Retain the sliced view (no contiguous crop copy) except for the
                # full-frame memmap case, which downsamples before orientation.
                sampled = (view if (x0, y0, x1, y1) != (0, 0, w, h) or max(ch, cw) <= max_edge
                           else _resize_rgb_to_max_edge(view, max_edge))
                del view, mapped
            else:
                sampled = raw_page.asarray(maxworkers=4)[y0:y1, x0:x1]
    except Exception:
        logger.debug("Linear DNG preview extraction failed", exc_info=True)
        return None
    oriented = _apply_exif_orientation(sampled, orientation)
    resized = _resize_rgb_to_max_edge(oriented, max_edge)
    del sampled, oriented
    linear_rgb = resized.astype(np.float32)
    if np.any(black != 0.0):
        linear_rgb -= black[None, None, :]
        np.maximum(linear_rgb, 0.0, out=linear_rgb)
    linear_rgb *= inv_span[None, None, :]
    linear_rgb = np.ascontiguousarray(linear_rgb, dtype=np.float32)
    return _LinearPreviewEntry(linear_rgb, xyz_to_cam, camera_wb, camera_wb.copy(), _compute_auto_wb(linear_rgb))

def _postprocess_half_or_full(raw, kwargs: dict[str, Any], should_cancel):
    try:
        return raw.postprocess(**kwargs)
    except Exception:
        _check_develop_cancel(should_cancel)
        kwargs["half_size"] = False
        return raw.postprocess(**kwargs)

def _try_extract_rawpy_linear_preview_entry(
    path: str, cfg: RawDevelopSettings, max_edge: int, *, should_cancel=None,
) -> Optional[_LinearPreviewEntry]:
    with open_raw_with_dng_fallback(path, cfg, should_cancel=should_cancel) as (raw, _opened):
        raw.unpack()
        _check_develop_cancel(should_cancel)
        if (xyz_raw := getattr(raw, "rgb_xyz_matrix", None)) is None:
            return None
        xyz_to_cam = np.asarray(xyz_raw, dtype=np.float64)[:3, :3]
        if xyz_to_cam.shape != (3, 3) or not np.isfinite(xyz_to_cam).all() or abs(float(np.linalg.det(xyz_to_cam))) < 1e-8:
            return None
        camera_wb = _normalize_wb_triplet(getattr(raw, "camera_whitebalance", None))
        camera_wb = np.ones(3, dtype=np.float64) if camera_wb is None else camera_wb
        daylight_wb = _normalize_wb_triplet(getattr(raw, "daylight_whitebalance", None))
        daylight_wb = camera_wb.copy() if daylight_wb is None else daylight_wb
        black_vals, white_val = getattr(raw, "black_level_per_channel", None), getattr(raw, "white_level", None)
        try:
            black_min = 0.0
            if black_vals is not None:
                black = np.asarray(black_vals, dtype=np.float64)
                black_min = float((black[:1] if getattr(raw, "num_colors", None) == 1 else black).min())
            white_range = (float(white_val) if white_val is not None else 65535.0) - black_min
            if not math.isfinite(white_range) or white_range <= 0.0:
                white_range = 65535.0
        except (TypeError, ValueError):
            white_range = 65535.0
        rgb = _postprocess_half_or_full(raw, build_linear_rawpy_postprocess_kwargs(cfg, half_size=True), should_cancel)
    _check_develop_cancel(should_cancel)
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        return None
    rgb = _resize_rgb_to_max_edge(rgb, max_edge)
    scale = np.float32(1.0 / white_range) if rgb.dtype == np.uint16 else (np.float32(1.0 / 255.0) if rgb.dtype == np.uint8 else np.float32(1.0))
    linear_rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    if scale != 1.0:
        linear_rgb *= scale
    return _LinearPreviewEntry(linear_rgb, xyz_to_cam, camera_wb, daylight_wb, _compute_auto_wb(linear_rgb))

def _render_from_linear_entry(entry: _LinearPreviewEntry, cfg: RawDevelopSettings) -> np.ndarray:
    """Apply WB, EV, auto-bright, 3x3 color transform, and gamma in memory (<5 ms)."""
    wb = (np.asarray(compute_custom_wb_multipliers(cfg.wb_temp_shift, cfg.wb_tint_shift, camera_wb=entry.camera_wb)[:3], dtype=np.float64)
          if cfg.wb_mode == "custom" else {"daylight": entry.daylight_wb, "auto": entry.auto_wb}.get(cfg.wb_mode, entry.camera_wb))
    conv = entry.xyz_to_cam @ np.asarray(_COLOR_SPACE_RGB_TO_XYZ.get(cfg.output_color, _COLOR_SPACE_RGB_TO_XYZ["srgb"]), dtype=np.float64)
    row_sums = conv.sum(axis=1)
    cam_to_out = (np.linalg.inv(conv / row_sums[:, None])
                  if np.all(np.abs(row_sums) > 1e-8) and abs(float(np.linalg.det(conv))) > 1e-8 else np.eye(3, dtype=np.float64))
    gain = float(2.0 ** cfg.exposure_ev) if abs(cfg.exposure_ev) > 1e-6 else 1.0
    cam = entry.linear_rgb * (wb * gain).astype(np.float32)[None, None, :]
    if cfg.highlight_mode == "clip":
        np.clip(cam, 0.0, 1.0, out=cam)
    out = cv2.transform(cam, cam_to_out.astype(np.float32))
    np.maximum(out, 0.0, out=out)
    if cfg.auto_bright and out.size and math.isfinite(p99 := float(np.percentile(out, 99.0))) and p99 > 1e-4:
        out *= np.float32(min(8.0, 0.98 / p99))
    np.clip(out, 0.0, 1.0, out=out)
    gamma_pow, toe_slope = _COLOR_SPACE_GAMMA.get(cfg.output_color, (2.4, 12.92))
    inv_gamma = np.float32(1.0 / gamma_pow)
    from core._native import load_native
    native = load_native()
    gamma_fn = getattr(native, "of_lp_raw_preview_gamma_bgr", None) if native is not None else None
    if (gamma_fn is not None and out.dtype == np.float32 and out.ndim == 3 and out.shape[2] == 3
            and out.flags.c_contiguous):
        result = np.empty(out.shape, dtype=np.uint8)
        gamma_fn(out, result, float(inv_gamma), float(toe_slope), 0)
        return result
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
    return np.ascontiguousarray(cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_RGB2BGR))

def _store_raw_preview_entry(key: tuple[Any, ...], entry: _LinearPreviewEntry) -> None:
    max_bytes = _raw_preview_cache_ceiling()
    with _RAW_PREVIEW_CACHE_LOCK:
        _RAW_PREVIEW_CACHE.pop(key, None)
        _RAW_PREVIEW_CACHE[key] = entry
        total_bytes = sum(item.nbytes for item in _RAW_PREVIEW_CACHE.values())
        while len(_RAW_PREVIEW_CACHE) > _RAW_PREVIEW_CACHE_MAX_ENTRIES or (
            len(_RAW_PREVIEW_CACHE) > 1 and total_bytes > max_bytes
        ):
            total_bytes -= _RAW_PREVIEW_CACHE.popitem(last=False)[1].nbytes

def render_raw_develop_preview(
    path: str, settings: Optional[RawDevelopSettings] = None, *, max_side: int = 720, should_cancel=None,
) -> np.ndarray:
    """Fast half-size RAW preview renderer returning contiguous 8-bit BGR pixels."""
    _check_develop_cancel(should_cancel)
    max_edge, cfg = max(64, int(max_side)), _norm_settings(settings)
    key = _preview_cache_key(path, cfg, max_edge)
    with _RAW_PREVIEW_CACHE_LOCK:
        if (cached := _RAW_PREVIEW_CACHE.get(key)) is not None:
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
        kwargs = build_rawpy_postprocess_kwargs(cfg, bps=8, half_size=True, camera_wb=getattr(raw, "camera_whitebalance", None))
        rgb = _postprocess_half_or_full(raw, kwargs, should_cancel)
    _check_develop_cancel(should_cancel)
    if rgb.dtype != np.uint8:
        rgb = (rgb >> 8).astype(np.uint8) if rgb.dtype == np.uint16 else np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(_resize_rgb_to_max_edge(rgb, max_edge), cv2.COLOR_RGB2BGR))

def has_cached_raw_develop_region(
    path: str, settings: Optional[RawDevelopSettings] = None, *, linear: bool = False,
) -> bool:
    """Return True when the bounded single-entry 1:1 frame for *path* + *settings* is cached."""
    if not path:
        return False
    key = (_preview_file_stamp(path), _norm_settings(settings), bool(linear))
    with _RAW_REGION_CACHE_LOCK:
        return _RAW_REGION_CACHE_ENTRY is not None and _RAW_REGION_CACHE_ENTRY[0] == key

def render_raw_develop_region(path, settings, *, size, position, linear_frame=None,
                              should_cancel=None, on_full_decode=None, use_cache=True):
    """Return one owned 16-bit BGR patch, its oriented origin and the full image size."""
    global _RAW_REGION_CACHE_ENTRY
    from core.image_loader import _read_raw, linear_raw_metadata_matches
    from core.resource_policy import require_memory

    def bounds(shape):
        height, width = shape[:2]
        pw, ph = min(size[0], width), min(size[1], height)
        return round((width - pw) * position[0]), round((height - ph) * position[1]), pw, ph

    origin = full_size = None

    def copy_patch(pixels):
        nonlocal origin, full_size
        _check_develop_cancel(should_cancel)
        x, y, w, h = bounds(pixels.shape)
        origin, full_size = (x, y), (pixels.shape[1], pixels.shape[0])
        crop = pixels[y:y + h, x:x + w]
        require_memory(crop.nbytes)
        return crop.copy(order='C')

    def check_stamp(*, clear_on_change: bool = False) -> None:
        _check_develop_cancel(should_cancel)
        if _preview_file_stamp(path) != stamp:
            if clear_on_change:
                clear_raw_develop_region_cache()
            raise OSError(f"RAW source changed while developing: {path}")

    _check_develop_cancel(should_cancel)
    cfg, stamp = _norm_settings(settings), _preview_file_stamp(path)
    if linear_frame is not None:
        from core.source_frames import _is_uncompressed_contiguous_linear_dng, _read_direct_linear_dng_region
        from utils.linear_dng import develop_linear, load_linear_raw
        source = linear_frame
        source.validate_source()
        if source._raw_kind == 'linear_direct' and (source.scale != 1 or source.transforms):
            source = replace(source, shape=source.native_shape, scale=1, transforms=())
        if _is_uncompressed_contiguous_linear_dng(source):
            x, y, w, h = bounds(source.shape)
            if (patch := _read_direct_linear_dng_region(source, x, y, w, h, should_cancel=should_cancel)) is not None:
                return (develop_linear(patch, source.linear_metadata, develop_settings=settings, should_cancel=should_cancel),
                        (x, y), (source.shape[1], source.shape[0]))
    cache_key = (stamp, cfg, linear_frame is not None)
    if use_cache:
        cached_img = cached_meta = None
        with _RAW_REGION_CACHE_LOCK:
            if _RAW_REGION_CACHE_ENTRY is not None and _RAW_REGION_CACHE_ENTRY[0] == cache_key:
                _, cached_img, cached_meta = _RAW_REGION_CACHE_ENTRY
        if cached_img is not None and (linear_frame is None or linear_raw_metadata_matches(cached_meta, linear_frame.linear_metadata)):
            patch = copy_patch(cached_img)
            if linear_frame is not None:
                patch = develop_linear(patch, cached_meta, develop_settings=settings, should_cancel=should_cancel)
            check_stamp(clear_on_change=True)
            return patch, origin, full_size
    clear_raw_develop_region_cache()
    if on_full_decode is not None:
        on_full_decode()
    if linear_frame is None:
        if use_cache:
            if (full := _read_raw(path, settings=settings, should_cancel=should_cancel)) is None:
                raise ValueError("No full-resolution RAW decoder could read this source")
            check_stamp()
            patch = copy_patch(full)
            with _RAW_REGION_CACHE_LOCK:
                _RAW_REGION_CACHE_ENTRY = (cache_key, full, None)
        else:
            if (patch := _read_raw(path, settings=settings, should_cancel=should_cancel, select_pixels=copy_patch)) is None:
                raise ValueError("No full-resolution RAW decoder could read this source")
            check_stamp()
    else:
        full, metadata = load_linear_raw(path, develop_settings=settings, should_cancel=should_cancel, use_implicit_default=True)
        if not linear_raw_metadata_matches(metadata, linear_frame.linear_metadata):
            raise ValueError(f"Camera calibration changed: {path}")
        check_stamp()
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
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]], dtype=np.float64)
_BRADFORD_INV = np.linalg.inv(_BRADFORD_M)
_D50_XYZ = np.asarray([0.9642029, 1.0000000, 0.8249054], dtype=np.float64)

def _build_matrix_icc_profile(name: str, rgb_to_xyz: Sequence[Sequence[float]], gamma: float) -> bytes:
    mat = np.asarray(rgb_to_xyz, dtype=np.float64)
    if not np.allclose(src_wp := mat.sum(axis=1), _D50_XYZ, atol=2e-3):
        mat = (_BRADFORD_INV @ np.diag((_BRADFORD_M @ _D50_XYZ) / (_BRADFORD_M @ src_wp)) @ _BRADFORD_M) @ mat

    def s15(v: float) -> int:
        return int(round(float(v) * 65536.0))

    def xyz_tag(v):
        return struct.pack(">4sIiii", b"XYZ ", 0, *(s15(x) for x in v[:3]))

    trc = struct.pack(">4sIIH2x", b"curv", 0, 1, max(1, int(round(float(gamma) * 256.0))))
    desc_raw = name.encode("ascii", "replace") + b"\x00"
    tags = [
        (b"cprt", struct.pack(">4sI", b"text", 0) + b"OpenFocus RAW Develop\x00"),
        (b"desc", struct.pack(">4sII", b"desc", 0, len(desc_raw)) + desc_raw + b"\x00" * 78),
        (b"wtpt", xyz_tag(_D50_XYZ)), (b"rXYZ", xyz_tag(mat[:, 0])),
        (b"gXYZ", xyz_tag(mat[:, 1])), (b"bXYZ", xyz_tag(mat[:, 2])),
        (b"rTRC", trc), (b"gTRC", trc), (b"bTRC", trc),
    ]
    offset = 128 + 4 + len(tags) * 12
    body, entries = bytearray(), bytearray(struct.pack(">I", len(tags)))
    for sig, payload in tags:
        padded_len = (len(payload) + 3) & ~3
        entries.extend(struct.pack(">4sII", sig, offset, len(payload)))
        body.extend(payload)
        body.extend(b"\x00" * (padded_len - len(payload)))
        offset += padded_len
    header = bytearray(128)
    struct.pack_into(">I4sI4s4s4s", header, 0, offset, b"OFCS", 0x02100000, b"mntr", b"RGB ", b"XYZ ")
    struct.pack_into(">HHHHHH", header, 24, 2026, 1, 1, 0, 0, 0)
    struct.pack_into(">4s4sII", header, 36, b"acsp", b"MSFT", 0, 0)
    struct.pack_into(">iii", header, 68, *(s15(v) for v in _D50_XYZ[:3]))
    return bytes(header) + bytes(entries) + bytes(body)

def raw_photo(frame):
    """The RAW photo that ``frame`` develops when it is read, or None; kept pixels are developed already."""
    from core.source_frames import ProcessedFrame, RetainedFrame
    while isinstance(frame, ProcessedFrame) and not isinstance(frame, RetainedFrame):
        frame = frame.source
    return frame if getattr(frame, "_raw_kind", "") else None

def developed_profiles(frames, profiles, develop) -> tuple:
    """``profiles``, renewed for RAW photos: their colors follow the settings pinned to them, else ``develop``."""
    from core.image_loader import _raw_output_icc_profile

    def renewed(frame, profile):
        photo = raw_photo(frame)
        if photo is None or photo.linear_metadata is not None:
            return profile
        return _raw_output_icc_profile((photo._raw_develop_override or develop).output_color)

    return tuple(renewed(frame, profile) for frame, profile in zip(frames, profiles))

@lru_cache(maxsize=8)
def icc_profile_for_output_color(output_color: str = "srgb") -> bytes:
    """Return a valid embedded ICC profile matching ``RawDevelopSettings.output_color``."""
    color = str(output_color or "srgb").strip().lower()
    if color not in OUTPUT_COLOR_SPACES or color == "srgb":
        from utils.image_utils import srgb_icc_profile
        return srgb_icc_profile()
    labels = {"adobe": "Adobe RGB (1998)", "prophoto": "ProPhoto RGB", "wide": "Wide Gamut RGB"}
    return _build_matrix_icc_profile(labels[color], _COLOR_SPACE_RGB_TO_XYZ[color], _COLOR_SPACE_GAMMA.get(color, (2.2, 0.0))[0])
