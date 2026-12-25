"""Dynamic output filename template formatting for OpenFocus exports."""
from __future__ import annotations

import datetime
import os
import re
from typing import Any, Mapping, Optional, Sequence

from utils.export_paths import prefix_output_name

TEMPLATE_TOKENS: tuple[str, ...] = (
    "[SOURCE_FILE_NAME]", "[FIRST_FILE]", "[LAST_FILE]", "[FOLDER]", "[METHOD]", "[ALIGN]",
    "[FRAMES]", "[DATE]", "[TIME]", "[WIDTH]", "[HEIGHT]", "[RADIUS]", "[SMOOTHING]", "[PARAMS]",
)
DEFAULT_FILENAME_TEMPLATE = "[DATE]_[TIME]_[METHOD]_[PARAMS]"

_TOKEN_PATTERN = re.compile(r"\[([A-Za-z0-9_]+)\]")
_ILLEGAL_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_MULTI_UNDERSCORE = re.compile(r"_{2,}")
_MULTI_HYPHEN = re.compile(r"-{2,}")
_MULTI_SPACE = re.compile(r"\s{2,}")
_MAX_STEM_LENGTH = 180
_WINDOWS_RESERVED = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def _clean_path_base(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return os.path.basename(text.replace("\\", "/").rstrip("/")) if text else ""


def _strip_file_stem(value: Any) -> str:
    base = _clean_path_base(value)
    if not base:
        return ""
    stem, _ext = os.path.splitext(base)
    return stem or base


def _format_number(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value != value:
            return ""
        return str(int(value)) if value.is_integer() else f"{value:g}"
    return str(value).strip()


def sanitize_filename_component(text: str, *, max_length: int = _MAX_STEM_LENGTH) -> str:
    """Sanitize a filename stem so it is portable across Windows, macOS, and Linux."""
    if not text:
        return ""
    cleaned = str(text).replace("..", "_")
    cleaned = _ILLEGAL_CHARS.sub("_", cleaned)
    cleaned = _MULTI_SPACE.sub(" ", cleaned)
    cleaned = re.sub(r"\s*_\s*", "_", cleaned)
    cleaned = _MULTI_UNDERSCORE.sub("_", cleaned)
    cleaned = _MULTI_HYPHEN.sub("-", cleaned)
    cleaned = re.sub(r"[-_]{2,}", lambda m: m.group(0)[0], cleaned).strip(" ._-")
    if not cleaned:
        return ""
    if max_length > 0 and len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip(" ._-")
    return f"{cleaned}_file" if cleaned.upper() in _WINDOWS_RESERVED else cleaned


def _lookup_ci(mapping: Mapping[str, Any], *keys: str) -> Any:
    if not mapping:
        return None
    lower_map = {str(k).lower(): v for k, v in mapping.items()}
    for key in keys:
        val = lower_map.get(key.lower())
        if val is not None and val != "":
            return val
    return None


def format_fusion_params_tag(method_id: Any, fusion_params: Mapping[str, Any] | None) -> str:
    """Concise parameter tag (e.g. ``R8_S4``) for export names; empty when not applicable."""
    if not method_id or str(method_id).strip().lower() == "none":
        return ""
    if not isinstance(fusion_params, Mapping) or not fusion_params:
        return ""
    parts: list[str] = []
    radius = _format_number(_lookup_ci(fusion_params, "radius"))
    if radius:
        parts.append(f"R{radius}")
    smoothing_raw = _lookup_ci(fusion_params, "smoothing", "depth_smoothing", "blend_smoothing")
    method_lower = str(method_id).strip().lower()
    is_zero_ai_smoothing = (
        method_lower.startswith("stackmff")
        and isinstance(smoothing_raw, (int, float))
        and not isinstance(smoothing_raw, bool)
        and float(smoothing_raw) == 0.0
    )
    smoothing = "" if is_zero_ai_smoothing else _format_number(smoothing_raw)
    if smoothing:
        parts.append(f"S{smoothing}")
    else:
        kernel = _format_number(_lookup_ci(fusion_params, "kernel_size"))
        if kernel:
            parts.append(f"K{kernel}")
    levels = _format_number(_lookup_ci(fusion_params, "N", "levels"))
    if levels:
        parts.append(f"N{levels}")
    mode = _lookup_ci(fusion_params, "mode")
    if mode is not None and str(mode).strip():
        parts.append(str(mode).strip())
    scale = _lookup_ci(fusion_params, "inference_scale")
    if scale is not None and str(scale).strip().lower() == "dual":
        parts.append("dual")
    return sanitize_filename_component("_".join(part for part in parts if part))


def build_default_output_filename(
    now: datetime.datetime,
    method_tag: str,
    align_tag: str = "",
    *,
    method_id: str = "",
    fusion_params: Mapping[str, Any] | None = None,
) -> str:
    """Default export stem ``<date>_<time>_<method>[_<params>]``."""
    del align_tag
    stamp = now.strftime("%Y%m%d_%H%M%S")
    params_tag = format_fusion_params_tag(method_id, fusion_params)
    if params_tag:
        return f"{stamp}_{method_tag}_{params_tag}"
    return f"{stamp}_{method_tag}"


def _resolve_token_values(context: Mapping[str, Any] | None) -> dict[str, str]:
    ctx = context or {}
    now = _lookup_ci(ctx, "now", "timestamp")
    if not isinstance(now, datetime.datetime):
        now = datetime.datetime.now()
    source_files = _lookup_ci(ctx, "source_files", "filenames", "source_paths")
    has_list = isinstance(source_files, (list, tuple)) and bool(source_files)
    first_from_list = _strip_file_stem(source_files[0]) if has_list else ""
    last_from_list = _strip_file_stem(source_files[-1]) if has_list else ""
    first_file = _strip_file_stem(_lookup_ci(ctx, "FIRST_FILE", "first_file")) or first_from_list
    last_file = _strip_file_stem(_lookup_ci(ctx, "LAST_FILE", "last_file")) or last_from_list or first_file
    source_file = _strip_file_stem(
        _lookup_ci(ctx, "SOURCE_FILE_NAME", "source_file_name", "source_file")) or first_file
    frames_val = _lookup_ci(ctx, "FRAMES", "frames", "frame_count")
    if frames_val is None and isinstance(source_files, (list, tuple)):
        frames_val = len(source_files)
    date_val = _lookup_ci(ctx, "DATE", "date")
    time_val = _lookup_ci(ctx, "TIME", "time")
    fusion_params = _lookup_ci(ctx, "fusion_params", "fusion_parameters")
    params = fusion_params if isinstance(fusion_params, Mapping) else {}
    radius_val = _lookup_ci(ctx, "RADIUS", "radius")
    if radius_val is None:
        radius_val = _lookup_ci(params, "radius", "kernel_size")
    smoothing_val = _lookup_ci(ctx, "SMOOTHING", "smoothing")
    if smoothing_val is None:
        smoothing_val = _lookup_ci(params, "smoothing", "depth_smoothing", "blend_smoothing")
    method_id = _lookup_ci(ctx, "method_id", "METHOD", "method", "fusion_method")
    explicit_params = _lookup_ci(ctx, "PARAMS", "params")
    params_tag = str(explicit_params).strip() if explicit_params is not None else ""
    if not params_tag:
        params_tag = format_fusion_params_tag(method_id, params)
    if not params_tag and not params:
        # Legacy previews only carry top-level RADIUS/SMOOTHING tokens.
        legacy_params = {}
        top_radius = _lookup_ci(ctx, "RADIUS", "radius")
        top_smoothing = _lookup_ci(ctx, "SMOOTHING", "smoothing")
        if top_radius is not None:
            legacy_params["radius"] = top_radius
        if top_smoothing is not None:
            legacy_params["smoothing"] = top_smoothing
        params_tag = format_fusion_params_tag(method_id, legacy_params)
    return {
        "SOURCE_FILE_NAME": source_file,
        "FIRST_FILE": first_file,
        "LAST_FILE": last_file,
        "FOLDER": _clean_path_base(_lookup_ci(ctx, "FOLDER", "folder", "folder_name", "folder_path")),
        "METHOD": str(method_id or "").strip(),
        "ALIGN": str(_lookup_ci(ctx, "ALIGN", "align", "alignment", "align_method") or "").strip(),
        "FRAMES": _format_number(frames_val),
        "DATE": str(date_val).strip() if date_val is not None else now.strftime("%Y%m%d"),
        "TIME": str(time_val).strip() if time_val is not None else now.strftime("%H%M%S"),
        "WIDTH": _format_number(_lookup_ci(ctx, "WIDTH", "width")),
        "HEIGHT": _format_number(_lookup_ci(ctx, "HEIGHT", "height")),
        "RADIUS": _format_number(radius_val),
        "SMOOTHING": _format_number(smoothing_val),
        "PARAMS": params_tag,
    }


def format_output_filename(
    template: str,
    context: Mapping[str, Any] | None = None,
    *,
    fallback: str = "",
) -> str:
    """Render *template* with *context* into a safe, portable filename stem."""
    values = _resolve_token_values(context)
    raw_template = (template or "").strip() if isinstance(template, str) else ""
    if raw_template:
        rendered = _TOKEN_PATTERN.sub(lambda m: values.get(m.group(1).upper(), ""), raw_template)
        stem, ext = os.path.splitext(rendered)
        if ext.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".dng"):
            rendered = stem
        if sanitized := sanitize_filename_component(rendered):
            return sanitized
    if fallback and (sanitized_fallback := sanitize_filename_component(fallback)):
        return sanitized_fallback
    return sanitize_filename_component(f"OpenFocus_{values['DATE']}_{values['TIME']}") or "OpenFocus_result"


def apply_output_naming(
    default_name: str,
    *,
    template: str = "",
    prefix: str = "",
    context: Mapping[str, Any] | None = None,
) -> str:
    """Apply optional dynamic template and/or legacy prefix cleanly."""
    tpl = (template or "").strip() if isinstance(template, str) else ""
    base = format_output_filename(tpl, context, fallback=default_name) if tpl else default_name
    return prefix_output_name(prefix, base)


def build_template_context(
    *,
    filenames: Sequence[str] | None = None,
    folder_path: str = "",
    method: str = "",
    align: str = "",
    frame_count: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fusion_params: Mapping[str, Any] | None = None,
    now: Optional[datetime.datetime] = None,
) -> dict[str, Any]:
    """Assemble a canonical context mapping for :func:`format_output_filename`."""
    files = [str(f) for f in (filenames or ()) if f]
    ts = now if isinstance(now, datetime.datetime) else datetime.datetime.now()
    return {
        "source_files": files,
        "folder": folder_path,
        "method": method,
        "align": align,
        "frames": frame_count if frame_count is not None else (len(files) if files else ""),
        "date": ts.strftime("%Y%m%d"),
        "time": ts.strftime("%H%M%S"),
        "width": width if width is not None else "",
        "height": height if height is not None else "",
        "fusion_params": dict(fusion_params) if fusion_params else {},
        "now": ts,
    }


def example_template_context() -> dict[str, Any]:
    """Deterministic sample context used for live settings previews."""
    return {
        "SOURCE_FILE_NAME": "IMG_0001.JPG", "FIRST_FILE": "IMG_0001.JPG", "LAST_FILE": "IMG_0015.JPG",
        "FOLDER": "Specimen_01", "METHOD": "OpenFocusB", "ALIGN": "ECC", "FRAMES": 15,
        "DATE": "20261015", "TIME": "120000", "WIDTH": 4000, "HEIGHT": 3000, "RADIUS": 8, "SMOOTHING": 4,
    }
