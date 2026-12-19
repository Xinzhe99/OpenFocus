"""EXIF-based exposure bucketing for mixed focus-bracketed and HDR stacks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from typing import Any, Mapping, Optional, Sequence

try:
    from PIL import Image as PILImage
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

from utils.image_utils import read_image_exif
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_TAG_EXIF_IFD = 0x8769
_TAG_EXPOSURE_TIME = 33434
_TAG_FNUMBER = 33437
_TAG_ISO_SPEED = 34855
_TAG_REC_EXPOSURE_INDEX = 34866
_TAG_EXPOSURE_BIAS = 37380
DEFAULT_EV_STEP = 1.0 / 3.0


@dataclass(frozen=True)
class ExposureInfo:
    """Extracted EXIF exposure values for a single image frame."""

    path: str
    exposure_time: Optional[float] = None
    f_number: Optional[float] = None
    iso: Optional[float] = None
    exposure_bias: Optional[float] = None
    ev100: Optional[float] = None

    @property
    def has_exif(self) -> bool:
        return self.ev100 is not None or self.exposure_bias is not None


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            out = float(value[0]) / float(value[1]) if value[1] else math.nan
            return out if math.isfinite(out) else None
        return _to_float(value[0]) if value else None
    try:
        out = float(value)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def _positive_or(value: Optional[float], default: Optional[float] = None) -> Optional[float]:
    return value if (value is not None and math.isfinite(value) and value > 0.0) else default


def compute_ev100(
    exposure_time: Optional[float], f_number: Optional[float] = None, iso: Optional[float] = None,
) -> Optional[float]:
    """Compute APEX EV at ISO 100: ``log2(N^2 / t) - log2(ISO / 100)``."""
    if _positive_or(exposure_time) is None:
        return None
    n_val, iso_val = _positive_or(f_number, 1.0), _positive_or(iso, 100.0)
    try:
        ev = math.log2((n_val * n_val) / exposure_time) - math.log2(iso_val / 100.0)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return ev if math.isfinite(ev) else None


def quantize_ev(ev: float, step: float = DEFAULT_EV_STEP) -> float:
    """Quantize an EV offset to the nearest multiple of *step*."""
    ev_val = float(ev)
    if not math.isfinite(ev_val):
        return 0.0
    try:
        step_val = float(step)
    except (TypeError, ValueError):
        step_val = DEFAULT_EV_STEP
    if not math.isfinite(step_val) or step_val <= 0.0:
        step_val = DEFAULT_EV_STEP
    ratio = ev_val / step_val
    buckets = math.copysign(math.floor(abs(ratio) + 0.5 + 1e-12), ratio)
    rounded = round(buckets * step_val, 2)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def _extract_from_exif_obj(exif_obj: Any, path: str) -> ExposureInfo:
    if exif_obj is None:
        return ExposureInfo(path=path)
    try:
        sub_ifd = exif_obj.get_ifd(_TAG_EXIF_IFD) or {}
    except Exception:
        sub_ifd = {}

    def _get(tag: int) -> Any:
        val = sub_ifd.get(tag)
        if val is not None:
            return val
        try:
            return exif_obj.get(tag)
        except Exception:
            logger.debug("EXIF tag %s lookup failed", tag, exc_info=True)
            return None

    exp_time = _positive_or(_to_float(_get(_TAG_EXPOSURE_TIME)))
    f_num = _positive_or(_to_float(_get(_TAG_FNUMBER)))
    iso = _positive_or(_to_float(_get(_TAG_ISO_SPEED))) or _positive_or(_to_float(_get(_TAG_REC_EXPOSURE_INDEX)))
    bias = _to_float(_get(_TAG_EXPOSURE_BIAS))
    return ExposureInfo(path=path, exposure_time=exp_time, f_number=f_num, iso=iso,
                        exposure_bias=bias, ev100=compute_ev100(exp_time, f_num, iso))


def read_exposure_info(path: str) -> ExposureInfo:
    """Read exposure EXIF fields for a single image file without decoding pixels."""
    if not path or not _PIL_AVAILABLE or not os.path.isfile(path):
        return ExposureInfo(path=path or "")
    try:
        with PILImage.open(path) as img:
            info = _extract_from_exif_obj(read_image_exif(img), path)
            if info.has_exif:
                return info
    except Exception:
        logger.debug("EXIF exposure read from image container failed", exc_info=True)
    try:
        from core.image_loader import _read_exif_bytes
        raw_bytes = _read_exif_bytes(path)
        if raw_bytes:
            exif_obj = PILImage.Exif()
            exif_obj.load(raw_bytes)
            return _extract_from_exif_obj(exif_obj, path)
    except Exception:
        logger.debug("EXIF exposure read from raw bytes failed", exc_info=True)
    return ExposureInfo(path=path)


def read_exposure_infos(paths: Sequence[str], *, max_workers: int = 8) -> dict[str, ExposureInfo]:
    """Read EXIF exposure metadata across *paths* in parallel."""
    unique_paths = list(dict.fromkeys(str(p) for p in paths if p))
    if not unique_paths:
        return {}
    workers = max(1, min(int(max_workers or 1), len(unique_paths)))
    if workers == 1:
        return {path: read_exposure_info(path) for path in unique_paths}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(zip(unique_paths, pool.map(read_exposure_info, unique_paths)))


def _entry_path(entry: Any) -> str:
    return str(entry[0] or "") if isinstance(entry, (tuple, list)) and entry else str(entry or "")


def _format_ev_label(ev: Optional[float]) -> str:
    if ev is None:
        return "NoEXIF"
    if abs(ev) < 1e-6:
        return "EV+0.0"
    return f"EV{'+' if ev > 0 else ''}{ev:.2f}".rstrip("0").rstrip(".")


def split_by_exposure_with_labels(
    entries: Sequence[Any], *, ev_step: float = DEFAULT_EV_STEP,
    max_workers: int = 8, exposure_map: Mapping[str, ExposureInfo] | None = None,
) -> list[tuple[str, list[Any]]]:
    """Group *entries* by EXIF exposure bucket, returning ``(label, group)`` pairs."""
    items = list(entries)
    if not items:
        return []
    paths = [_entry_path(item) for item in items]
    infos = dict(exposure_map) if exposure_map is not None else read_exposure_infos(paths, max_workers=max_workers)
    per_item = [infos.get(p, ExposureInfo(path=p)) for p in paths]
    ev100s = [info.ev100 for info in per_item if info.ev100 is not None]
    biases = [info.exposure_bias for info in per_item if info.exposure_bias is not None]
    if not ev100s and not biases:
        return [("NoEXIF", items)]

    thresh = max(1e-3, float(ev_step or DEFAULT_EV_STEP) * 0.5)
    varies = lambda vals: len(vals) > 1 and (max(vals) - min(vals)) >= thresh
    use_measured = bool(ev100s) and (varies(ev100s) or not varies(biases))
    ref_ev: Optional[float] = None
    if use_measured:
        s_evs = sorted(ev100s)
        mid = len(s_evs) // 2
        ref_ev = s_evs[mid] if len(s_evs) % 2 else 0.5 * (s_evs[mid - 1] + s_evs[mid])

    buckets: dict[Optional[float], list[Any]] = {}
    for item, info in zip(items, per_item):
        if use_measured and info.ev100 is not None and ref_ev is not None:
            key: Optional[float] = quantize_ev(ref_ev - info.ev100, ev_step)
        elif info.exposure_bias is not None:
            key = quantize_ev(info.exposure_bias, ev_step)
        else:
            key = None
        buckets.setdefault(key, []).append(item)

    ordered = [(_format_ev_label(k), buckets[k]) for k in sorted(k for k in buckets if k is not None)]
    if None in buckets:
        ordered.append((_format_ev_label(None), buckets[None]))
    return ordered


def split_by_exposure(
    entries: Sequence[Any], *, ev_step: float = DEFAULT_EV_STEP,
    max_workers: int = 8, exposure_map: Mapping[str, ExposureInfo] | None = None,
) -> list[list[Any]]:
    """Split *entries* into separate focus stacks grouped by EXIF exposure level."""
    return [group for _, group in split_by_exposure_with_labels(
        entries, ev_step=ev_step, max_workers=max_workers, exposure_map=exposure_map)]
