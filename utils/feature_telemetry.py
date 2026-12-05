"""Anonymous, non-PII feature and algorithm usage telemetry.

Design constraints:
- Strictly zero PII: no filenames, paths, EXIF/camera serials, pixels, hashes,
  user/installation/device IDs, or free-text exception messages.
- Honors the shared ``usage/enabled`` preference. When disabled, recording is
  an O(1) no-op, any buffered events are cleared immediately, and zero network
  requests are sent.
- Pure-Python & headless-safe: never imports PyQt6 at module level and never
  touches QSettings from background threads.
- Bounded memory & non-blocking I/O: events are pre-aggregated in memory,
  batched to <= 50 events and <= 32 KiB UTF-8 JSON per request, flushed on a
  daemon thread, and silently dropped on any network/HTTP error or shutdown
  timeout.
"""
from __future__ import annotations

from collections import OrderedDict
import configparser
import json
import os
from pathlib import Path
import re
import sys
import threading
import urllib.parse
import urllib.request
from typing import Any, Callable, Iterable, Mapping

from constants import APP_VERSION, app_display_version
from utils.logging_setup import get_logger
from utils.tls import open_url

_logger = get_logger(__name__)

ENABLED_KEY = "usage/enabled"
TELEMETRY_PATH = "/v1/telemetry/events"
TELEMETRY_MAX_EVENTS_PER_BATCH = 50
TELEMETRY_MAX_BODY_BYTES = 32768
TELEMETRY_MAX_COUNT = 1000
TELEMETRY_MAX_BUFFER_KEYS = 500
TELEMETRY_FLUSH_THRESHOLD = 20
TELEMETRY_FLUSH_INTERVAL_SECONDS = 15.0 * 60.0
TELEMETRY_HTTP_TIMEOUT_SECONDS = 5.0
TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS = 2.0

TELEMETRY_MIN_DIM = 1
TELEMETRY_MAX_DIM = 100000
TELEMETRY_MIN_LAYERS = 1
TELEMETRY_MAX_LAYERS = 10000
TELEMETRY_MIN_DURATION_MS = 0
TELEMETRY_MAX_DURATION_MS = 86400000

_APP_VERSION_RE = re.compile(
    r"^[0-9]+(?:\.[0-9]+){1,3}(?:-[A-Za-z0-9._-]{1,24})?$"
)

ALLOWED_PLATFORMS = frozenset({"windows", "macos", "linux"})

ALLOWED_FEATURES = frozenset({
    "fusion", "align", "compare_all", "retouch", "crop", "export",
    "batch", "watch_folder", "stitch", "depth_map", "import",
    "flat_field", "other",
})

ALLOWED_OUTCOMES = frozenset({"success", "failed", "cancelled"})

ALLOWED_SOURCES = frozenset({"gui", "cli", "batch", "watch"})

ALLOWED_FUSION_METHODS = frozenset({
    "stackmffv4", "stackmffv3", "stackmffv2", "stackmff",
    "guided_filter", "dct", "dtcwt", "gfgfgf",
    "openfocus_a", "openfocus_b", "openfocus_c", "other",
})

ALLOWED_ALIGN_METHODS = frozenset({
    "none", "homography", "ecc", "homography_ecc",
    "similarity", "openfocus", "both", "other",
})

ALLOWED_INPUT_FORMATS = frozenset({
    "raw", "standard_lossless", "standard_lossy", "heif",
    "multipage_tiff", "video", "mixed", "unknown",
})

ALLOWED_RAW_SUBTYPES = frozenset({
    "dng", "cr2", "cr3", "nef", "arw", "raf", "orf",
    "rw2", "pef", "srw", "other",
})

ALLOWED_BIT_DEPTHS = frozenset({"8bit", "16bit", "32bit_float", "unknown"})

ALLOWED_COMPUTE_BACKENDS = frozenset({
    "cuda", "directml", "mps", "opencl", "cpu", "unknown",
})

ALLOWED_ERROR_CODES = frozenset({
    "oom", "alignment_failed", "decode_failed", "gpu_error",
    "worker_crash", "io_error", "unsupported_format", "timeout",
    "cancelled", "other",
})

_FUSION_ALIASES: dict[str, str] = {
    "stackmffv4": "stackmffv4",
    "stackmff_v4": "stackmffv4",
    "stackmff4": "stackmffv4",
    "stackmff_4": "stackmffv4",
    "stackmffv3": "stackmffv3",
    "stackmff_v3": "stackmffv3",
    "stackmff3": "stackmffv3",
    "stackmff_3": "stackmffv3",
    "stackmffv2": "stackmffv2",
    "stackmff_v2": "stackmffv2",
    "stackmff2": "stackmffv2",
    "stackmff_2": "stackmffv2",
    "stackmff": "stackmff",
    "stackmffv1": "stackmff",
    "stackmff_v1": "stackmff",
    "stackmff1": "stackmff",
    "stackmff_1": "stackmff",
    "stack_mff": "stackmff",
    "guided_filter": "guided_filter",
    "guidedfilter": "guided_filter",
    "guided": "guided_filter",
    "gff": "guided_filter",
    "dct": "dct",
    "dtcwt": "dtcwt",
    "gfgfgf": "gfgfgf",
    "gfg_fgf": "gfgfgf",
    "gfg": "gfgfgf",
    "openfocus_a": "openfocus_a",
    "openfocusa": "openfocus_a",
    "of_a": "openfocus_a",
    "ofa": "openfocus_a",
    "openfocus_b": "openfocus_b",
    "openfocusb": "openfocus_b",
    "of_b": "openfocus_b",
    "ofb": "openfocus_b",
    "openfocus_c": "openfocus_c",
    "openfocusc": "openfocus_c",
    "of_c": "openfocus_c",
    "ofc": "openfocus_c",
    "other": "other",
}

_ALIGN_ALIASES: dict[str, str] = {
    "none": "none",
    "homography": "homography",
    "sift": "homography",
    "sift_homography": "homography",
    "feature": "homography",
    "perspective": "homography",
    "ecc": "ecc",
    "homography_ecc": "homography_ecc",
    "homography_then_ecc": "homography_ecc",
    "homography_and_ecc": "homography_ecc",
    "sift_ecc": "homography_ecc",
    "similarity": "similarity",
    "affine": "similarity",
    "rigid": "similarity",
    "euclidean": "similarity",
    "openfocus": "openfocus",
    "openfocus_align": "openfocus",
    "openfocusalign": "openfocus",
    "of": "openfocus",
    "of_align": "openfocus",
    "both": "both",
    "other": "other",
}

# Mirrors core.image_loader.RAW_FORMATS without importing OpenCV/NumPy/rawpy.
_RAW_EXT_TO_SUBTYPE: dict[str, str] = {
    ".dng": "dng",
    ".cr2": "cr2",
    ".cr3": "cr3",
    ".nef": "nef",
    ".arw": "arw",
    ".raf": "raf",
    ".orf": "orf",
    ".rw2": "rw2",
    ".pef": "pef",
    ".srw": "srw",
    ".3fr": "other",
    ".bay": "other",
    ".cap": "other",
    ".crw": "other",
    ".dc2": "other",
    ".dcr": "other",
    ".erf": "other",
    ".fff": "other",
    ".iiq": "other",
    ".k25": "other",
    ".kc2": "other",
    ".kdc": "other",
    ".mdc": "other",
    ".mef": "other",
    ".mos": "other",
    ".mrw": "other",
    ".nrw": "other",
    ".raw": "other",
    ".rdc": "other",
    ".rwl": "other",
    ".srf": "other",
    ".sr2": "other",
    ".sti": "other",
    ".x3f": "other",
}

_LOSSLESS_EXTS = frozenset({".png", ".bmp", ".tif", ".tiff", ".jp2", ".psd"})
_TIFF_EXTS = frozenset({".tif", ".tiff"})
_LOSSY_EXTS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".webp"})
_HEIF_EXTS = frozenset({".heic", ".heif", ".avif"})
_VIDEO_EXTS = frozenset({
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mts", ".m2ts",
    ".wmv", ".flv", ".3gp", ".mpg", ".mpeg",
})

_DEFAULT_BASE_URL = "https://account.openfocus.top"


def detect_platform() -> str | None:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    if sys.platform.startswith("linux"):
        return "linux"
    return None


def normalize_app_version(version: str | None = None) -> str:
    raw = app_display_version() if version is None else str(version)
    cleaned = raw.strip().lstrip("vV")
    if len(cleaned) <= 32 and _APP_VERSION_RE.fullmatch(cleaned):
        return cleaned
    fallback = str(APP_VERSION).strip().lstrip("vV")
    if len(fallback) <= 32 and _APP_VERSION_RE.fullmatch(fallback):
        return fallback
    return "0.0.0"


def _canonical_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"[\s+\-]+", "_", value.strip().lower()).strip("_")


def normalize_feature(feature: Any) -> str:
    token = _canonical_token(feature)
    return token if token in ALLOWED_FEATURES else "other"


def normalize_outcome(outcome: Any) -> str:
    token = _canonical_token(outcome)
    if token in ALLOWED_OUTCOMES:
        return token
    if token in ("cancel", "canceled", "aborted"):
        return "cancelled"
    if token in ("ok", "succeeded", "completed", "done"):
        return "success"
    return "failed"


def normalize_source(source: Any) -> str:
    token = _canonical_token(source)
    return token if token in ALLOWED_SOURCES else "gui"


def normalize_fusion_method(method: Any) -> str | None:
    if method is None:
        return None
    token = _canonical_token(str(method))
    if not token or token == "none":
        return None
    if token in _FUSION_ALIASES:
        return _FUSION_ALIASES[token]
    return "other"


def normalize_align_method(method: Any) -> str | None:
    if method is None:
        return None
    token = _canonical_token(str(method))
    if not token:
        return None
    if token in _ALIGN_ALIASES:
        return _ALIGN_ALIASES[token]
    return "other"


def normalize_input_format(value: Any) -> str:
    if value is None:
        return "unknown"
    token = _canonical_token(str(value))
    return token if token in ALLOWED_INPUT_FORMATS else "unknown"


def normalize_raw_subtype(value: Any, *, input_format: str) -> str | None:
    if input_format != "raw":
        return None
    if value is None:
        return "other"
    token = _canonical_token(str(value)).lstrip(".")
    return token if token in ALLOWED_RAW_SUBTYPES else "other"


def normalize_bit_depth(value: Any) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "unknown"
    if isinstance(value, int):
        if value == 8:
            return "8bit"
        if value == 16:
            return "16bit"
        if value in (32, 64):
            return "32bit_float"
        return "unknown"
    # Handle numpy.dtype objects without importing numpy eagerly.
    name = getattr(value, "name", None)
    text = str(name if isinstance(name, str) else value).strip().lower()
    if text in ("8bit", "8", "uint8", "int8", "u1", "|u1", "b"):
        return "8bit"
    if text in ("16bit", "16", "uint16", "int16", "u2", "<u2", ">u2"):
        return "16bit"
    if text in ("32bit_float", "32bit", "32", "float32", "float64", "float16", "f4", "f8", "<f4", ">f4"):
        return "32bit_float"
    return "unknown"


def normalize_compute_backend(backend: Any) -> str:
    if backend is None:
        return "unknown"
    text = str(backend).strip().lower()
    if not text:
        return "unknown"
    if "cuda" in text or "tensorrt" in text:
        return "cuda"
    if "directml" in text or "dml" in text:
        return "directml"
    if "mps" in text or "coreml" in text or "metal" in text:
        return "mps"
    if "opencl" in text or "ocl" in text or text == "cl":
        return "opencl"
    if "cpu" in text:
        return "cpu"
    return "unknown"


def classify_error_code(exc_or_msg: Any) -> str:
    """Map an exception or error string to a strict allowlisted error code.

    Never preserves or transmits any free-text exception content.
    """
    if exc_or_msg is None:
        return "other"
    if isinstance(exc_or_msg, str):
        token = _canonical_token(exc_or_msg)
        if token in ALLOWED_ERROR_CODES:
            return token

    exc_type_name = ""
    if isinstance(exc_or_msg, BaseException):
        if isinstance(exc_or_msg, MemoryError):
            return "oom"
        if isinstance(exc_or_msg, TimeoutError):
            return "timeout"
        exc_type_name = type(exc_or_msg).__name__.lower()
        if "cancel" in exc_type_name:
            return "cancelled"
        if "unsupported" in exc_type_name:
            return "unsupported_format"
        if "memory" in exc_type_name or "oom" in exc_type_name:
            return "oom"
        if "timeout" in exc_type_name:
            return "timeout"
        text = f"{exc_type_name} {exc_or_msg}".lower()
    else:
        text = str(exc_or_msg).lower()

    if any(k in text for k in ("cancelled", "canceled", "aborted by user", "user cancelled")):
        return "cancelled"
    if any(k in text for k in (
        "out of memory", "oom", "memoryerror", "cannot allocate", "unable to allocate",
        "insufficient memory", "memory budget", "memory allowance", "commit headroom",
        "not enough memory",
    )):
        return "oom"
    if any(k in text for k in (
        "alignment", "registration failed", "homography", "ecc ", "ecc:", "did not converge",
        "failed to align", "align failed",
    )):
        return "alignment_failed"
    if any(k in text for k in (
        "unsupported", "transparent", "cmyk", "unsupported format", "unsupported depth",
        "unsupported color", "not supported",
    )):
        return "unsupported_format"
    if any(k in text for k in (
        "cuda", "directml", "dml", "opencl", "mps", "coreml", "onnxruntime",
        "gpu ", "gpu:", "vram", "tensorrt", "device error", "accelerator",
    )):
        return "gpu_error"
    if any(k in text for k in (
        "worker crash", "worker exited", "worker terminated", "subprocess",
        "exit code", "segfault", "broken pipe", "process died", "crashed",
    )):
        return "worker_crash"
    if any(k in text for k in ("timeout", "timed out")):
        return "timeout"
    if any(k in text for k in (
        "decode", "libraw", "rawpy", "corrupt", "imread", "tifffile",
        "unreadable", "failed to load", "failed to read", "cannot identify image",
    )):
        return "decode_failed"
    if isinstance(exc_or_msg, OSError) or any(k in text for k in (
        "no space", "disk full", "permission denied", "no such file", "read-only",
        "ioerror", "oserror", "errno", "write failed", "save failed", "cannot write",
    )):
        return "io_error"
    return "other"


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return int(round(value))
    try:
        # Handle numpy integer scalars without importing numpy.
        if hasattr(value, "item") and callable(value.item):
            scalar = value.item()
            if isinstance(scalar, bool):
                return None
            if isinstance(scalar, int):
                return int(scalar)
    except (AttributeError, TypeError, ValueError):
        return None
    return None


def _duration_bucket(duration_ms: int | None) -> str:
    if duration_ms is None:
        return "none"
    if duration_ms < 1000:
        return "<1s"
    if duration_ms < 5000:
        return "1-5s"
    if duration_ms < 15000:
        return "5-15s"
    if duration_ms < 60000:
        return "15-60s"
    if duration_ms < 300000:
        return "1-5m"
    return "5m+"


def _extract_extension(path: Any) -> str:
    if not path:
        return ""
    try:
        text = os.fspath(path)
    except TypeError:
        text = str(path)
    if not isinstance(text, str):
        return ""
    dot = text.rfind(".")
    if dot < 0:
        return ""
    sep = max(text.rfind("/"), text.rfind("\\"))
    if dot < sep:
        return ""
    return text[dot:].lower()


def profile_stack_inputs(
    frames: Iterable[Any] | None = None,
    paths: Iterable[Any] | None = None,
    *,
    is_video: bool = False,
) -> dict[str, Any]:
    """Extract non-PII stack input profile in O(N) without decoding pixels.

    Reads only in-memory frame metadata (``.shape``, ``.dtype``, ``.path``,
    ``.page``, ``._raw_kind``) and path extensions. Never opens files or
    triggers ``resolve_frame``.
    """
    frame_list = list(frames) if frames is not None else []
    path_list = list(paths) if paths is not None else []

    count = len(frame_list) if frame_list else len(path_list)
    layer_count: int | None = None
    if count >= TELEMETRY_MIN_LAYERS:
        layer_count = min(count, TELEMETRY_MAX_LAYERS)

    image_width: int | None = None
    image_height: int | None = None
    bit_depth = "unknown"

    categories: set[str] = set()
    raw_subtypes: set[str] = set()
    tiff_paths_seen: set[str] = set()
    saw_multipage_tiff = False

    for frame in frame_list:
        if image_width is None:
            shape = getattr(frame, "shape", None)
            if isinstance(shape, (tuple, list)) and len(shape) >= 2:
                h = _strict_int(shape[0])
                w = _strict_int(shape[1])
                if (
                    w is not None
                    and h is not None
                    and TELEMETRY_MIN_DIM <= w <= TELEMETRY_MAX_DIM
                    and TELEMETRY_MIN_DIM <= h <= TELEMETRY_MAX_DIM
                ):
                    image_width = w
                    image_height = h
        if bit_depth == "unknown":
            dtype = getattr(frame, "dtype", None)
            if dtype is not None:
                bit_depth = normalize_bit_depth(dtype)

        if is_video:
            continue

        fpath = getattr(frame, "path", None)
        if fpath is None and isinstance(frame, (str, os.PathLike)):
            fpath = frame
        raw_kind = getattr(frame, "_raw_kind", "") or ""
        linear_meta = getattr(frame, "linear_metadata", None)
        page = getattr(frame, "page", 0)
        ext = _extract_extension(fpath)

        if raw_kind or linear_meta is not None:
            categories.add("raw")
            subtype = _RAW_EXT_TO_SUBTYPE.get(ext)
            if subtype is None:
                subtype = "dng" if ext in _TIFF_EXTS else "other"
            raw_subtypes.add(subtype)
            continue

        if not ext:
            continue
        if ext in _RAW_EXT_TO_SUBTYPE:
            categories.add("raw")
            raw_subtypes.add(_RAW_EXT_TO_SUBTYPE[ext])
        elif ext in _TIFF_EXTS:
            norm_path = str(fpath)
            if (isinstance(page, int) and page > 0) or norm_path in tiff_paths_seen:
                saw_multipage_tiff = True
            else:
                tiff_paths_seen.add(norm_path)
            categories.add("standard_lossless")
        elif ext in _LOSSLESS_EXTS:
            categories.add("standard_lossless")
        elif ext in _LOSSY_EXTS:
            categories.add("standard_lossy")
        elif ext in _HEIF_EXTS:
            categories.add("heif")
        elif ext in _VIDEO_EXTS:
            categories.add("video")

    # If frame_list had no paths (e.g. numpy arrays alongside separate path list), inspect paths too.
    if not is_video and not categories and path_list:
        for p in path_list:
            ext = _extract_extension(p)
            if not ext:
                continue
            if ext in _RAW_EXT_TO_SUBTYPE:
                categories.add("raw")
                raw_subtypes.add(_RAW_EXT_TO_SUBTYPE[ext])
            elif ext in _TIFF_EXTS:
                norm_path = str(p)
                if norm_path in tiff_paths_seen:
                    saw_multipage_tiff = True
                else:
                    tiff_paths_seen.add(norm_path)
                categories.add("standard_lossless")
            elif ext in _LOSSLESS_EXTS:
                categories.add("standard_lossless")
            elif ext in _LOSSY_EXTS:
                categories.add("standard_lossy")
            elif ext in _HEIF_EXTS:
                categories.add("heif")
            elif ext in _VIDEO_EXTS:
                categories.add("video")

    if saw_multipage_tiff:
        # Replace pure TIFF lossless classification with multipage_tiff when all
        # non-multipage frames weren't a distinct lossless format.
        if categories == {"standard_lossless"}:
            categories = {"multipage_tiff"}
        else:
            categories.add("multipage_tiff")

    if is_video:
        input_format = "video"
        raw_subtype: str | None = None
    elif not categories:
        input_format = "unknown"
        raw_subtype = None
    elif len(categories) > 1:
        input_format = "mixed"
        raw_subtype = None
    else:
        input_format = next(iter(categories))
        if input_format == "raw":
            raw_subtype = next(iter(raw_subtypes)) if len(raw_subtypes) == 1 else "other"
        else:
            raw_subtype = None

    return {
        "image_width": image_width,
        "image_height": image_height,
        "layer_count": layer_count,
        "input_format": input_format,
        "raw_subtype": raw_subtype,
        "bit_depth": bit_depth,
    }


def normalize_event(
    *,
    feature: Any,
    outcome: Any,
    source: Any = "gui",
    fusion_method: Any = None,
    align_method: Any = None,
    image_width: Any = None,
    image_height: Any = None,
    layer_count: Any = None,
    input_format: Any = "unknown",
    raw_subtype: Any = None,
    bit_depth: Any = "unknown",
    compute_backend: Any = "unknown",
    gpu_fallback: Any = False,
    duration_ms: Any = None,
    error_code: Any = None,
    count: Any = 1,
) -> dict[str, Any]:
    """Build a strictly allowlisted, PII-free telemetry event dictionary."""
    norm_feature = normalize_feature(feature)
    norm_outcome = normalize_outcome(outcome)
    norm_source = normalize_source(source)
    norm_fusion = normalize_fusion_method(fusion_method)
    norm_align = normalize_align_method(align_method)

    w = _strict_int(image_width)
    h = _strict_int(image_height)
    if (
        w is None
        or h is None
        or not (TELEMETRY_MIN_DIM <= w <= TELEMETRY_MAX_DIM)
        or not (TELEMETRY_MIN_DIM <= h <= TELEMETRY_MAX_DIM)
    ):
        w, h = None, None

    layers = _strict_int(layer_count)
    if layers is None or layers < TELEMETRY_MIN_LAYERS:
        layers = None
    elif layers > TELEMETRY_MAX_LAYERS:
        layers = TELEMETRY_MAX_LAYERS

    norm_format = normalize_input_format(input_format)
    norm_raw_subtype = normalize_raw_subtype(raw_subtype, input_format=norm_format)
    norm_bit_depth = normalize_bit_depth(bit_depth)
    norm_backend = normalize_compute_backend(compute_backend)
    norm_fallback = bool(gpu_fallback)

    dur = _strict_int(duration_ms)
    if dur is not None:
        dur = max(TELEMETRY_MIN_DURATION_MS, min(dur, TELEMETRY_MAX_DURATION_MS))

    if norm_outcome == "failed":
        norm_error: str | None = (
            classify_error_code(error_code) if error_code is not None else "other"
        )
    else:
        norm_error = None

    cnt = _strict_int(count)
    if cnt is None or cnt < 1:
        cnt = 1
    elif cnt > TELEMETRY_MAX_COUNT:
        cnt = TELEMETRY_MAX_COUNT

    return {
        "feature": norm_feature,
        "outcome": norm_outcome,
        "source": norm_source,
        "fusion_method": norm_fusion,
        "align_method": norm_align,
        "image_width": w,
        "image_height": h,
        "layer_count": layers,
        "input_format": norm_format,
        "raw_subtype": norm_raw_subtype,
        "bit_depth": norm_bit_depth,
        "compute_backend": norm_backend,
        "gpu_fallback": norm_fallback,
        "duration_ms": dur,
        "error_code": norm_error,
        "count": cnt,
    }


def _resolve_base_url(base_url: str | None = None) -> str:
    candidate = base_url
    if not candidate:
        env_url = (os.environ.get("OPENFOCUS_ACCOUNT_BASE_URL") or "").strip()
        if env_url:
            candidate = env_url
    if not candidate:
        try:
            from utils import account_client
            candidate = getattr(account_client, "BASE_URL", _DEFAULT_BASE_URL)
        except ImportError:
            candidate = _DEFAULT_BASE_URL
    candidate = str(candidate or _DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme == "https" and parsed.netloc:
        return candidate
    if parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost", "::1"):
        return candidate
    return _DEFAULT_BASE_URL


def _send(
    payload: Mapping[str, Any],
    *,
    base_url: str | None = None,
    timeout: float = TELEMETRY_HTTP_TIMEOUT_SECONDS,
) -> bool:
    """POST one telemetry batch to ``/v1/telemetry/events``. Never raises."""
    try:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(body) > TELEMETRY_MAX_BODY_BYTES:
            return False
        url = _resolve_base_url(base_url) + TELEMETRY_PATH
        request = urllib.request.Request(
            url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "User-Agent": f"OpenFocus/{app_display_version()}",
            },
            method="POST",
        )
        with open_url(urllib.request.urlopen, request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            if status != 200:
                return False
            raw = response.read(4096)
            if not raw:
                return True
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            return isinstance(parsed, dict) and bool(parsed.get("ok"))
    except Exception as exc:
        _logger.debug("feature telemetry send dropped (%s)", type(exc).__name__)
        return False


def _parse_bool_setting(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "on")


def _settings_ini_candidates() -> list[Path]:
    """Locate the OpenFocus INI settings file without importing PyQt6."""
    candidates: list[Path] = []
    try:
        from utils import app_paths
        if os.environ.get("OPENFOCUS_DATA_DIR"):
            candidates.append(app_paths.user_data_dir() / "settings.ini")
        elif app_paths.is_portable_mode():
            candidates.append(Path(app_paths.portable_data_dir()) / "settings.ini")
    except (ImportError, OSError, RuntimeError) as exc:
        _logger.debug("feature telemetry settings path probe skipped (%s)", type(exc).__name__)
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            candidates.append(Path(appdata) / "OpenFocus" / "OpenFocus.ini")
    elif sys.platform == "darwin":
        candidates.append(
            Path.home() / ".config" / "OpenFocus" / "OpenFocus.ini"
        )
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        base = Path(xdg) if xdg else (Path.home() / ".config")
        candidates.append(base / "OpenFocus" / "OpenFocus.ini")
    return candidates


def _read_enabled_setting_safely() -> bool:
    """Read ``usage/enabled`` safely in both GUI and headless/CLI contexts."""
    # Only touch QSettings if PyQt6 is already imported and we are on the main thread.
    if (
        "PyQt6.QtCore" in sys.modules
        and threading.current_thread() is threading.main_thread()
    ):
        try:
            from utils.settings_store import get_settings
            return _parse_bool_setting(get_settings().value(ENABLED_KEY, True), True)
        except Exception as exc:
            _logger.debug("feature telemetry QSettings probe skipped (%s)", type(exc).__name__)

    for path in _settings_ini_candidates():
        try:
            if not path.is_file():
                continue
            parser = configparser.RawConfigParser(interpolation=None)
            parser.read(path, encoding="utf-8")
            if parser.has_option("usage", "enabled"):
                return _parse_bool_setting(parser.get("usage", "enabled"), True)
            if parser.has_option("General", "usage%2Fenabled"):
                return _parse_bool_setting(parser.get("General", "usage%2Fenabled"), True)
        except (OSError, configparser.Error, UnicodeError):
            continue
    return True


def build_batches(
    events: list[dict[str, Any]],
    *,
    app_version: str | None = None,
    platform_name: str | None = None,
    max_events: int = TELEMETRY_MAX_EVENTS_PER_BATCH,
    max_body_bytes: int = TELEMETRY_MAX_BODY_BYTES,
) -> list[dict[str, Any]]:
    """Split normalized events into valid payloads respecting count & byte limits."""
    plat = platform_name if platform_name is not None else detect_platform()
    if plat not in ALLOWED_PLATFORMS:
        return []
    ver = normalize_app_version(app_version)
    max_n = max(1, min(int(max_events), TELEMETRY_MAX_EVENTS_PER_BATCH))
    max_bytes = max(256, min(int(max_body_bytes), TELEMETRY_MAX_BODY_BYTES))

    batches: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def _encode_size(evts: list[dict[str, Any]]) -> int:
        payload = {"app_version": ver, "platform": plat, "events": evts}
        return len(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8"))

    for event in events:
        if len(current) >= max_n:
            batches.append({"app_version": ver, "platform": plat, "events": current})
            current = []
        candidate = [*current, event]
        if _encode_size(candidate) <= max_bytes:
            current = candidate
        else:
            if current:
                batches.append({"app_version": ver, "platform": plat, "events": current})
                current = []
            if _encode_size([event]) <= max_bytes:
                current = [event]
            # A single oversized event is silently dropped rather than violating contract.

    if current:
        batches.append({"app_version": ver, "platform": plat, "events": current})
    return batches


class FeatureTelemetry:
    """Thread-safe, pre-aggregating, non-blocking feature telemetry reporter."""

    def __init__(
        self,
        *,
        sender: Callable[[Mapping[str, Any]], bool] | None = None,
        base_url: str | None = None,
        flush_interval: float = TELEMETRY_FLUSH_INTERVAL_SECONDS,
        flush_threshold: int = TELEMETRY_FLUSH_THRESHOLD,
        max_buffer_keys: int = TELEMETRY_MAX_BUFFER_KEYS,
        enabled: bool | None = None,
        platform_provider: Callable[[], str | None] | None = None,
        version_provider: Callable[[], str] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._sender = sender
        self._base_url = base_url
        self._flush_interval = max(0.05, float(flush_interval))
        self._flush_threshold = max(1, int(flush_threshold))
        self._max_buffer_keys = max(1, int(max_buffer_keys))
        self._enabled: bool | None = enabled
        self._platform_provider = platform_provider or detect_platform
        self._version_provider = version_provider or normalize_app_version
        self._buffer: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._timer: threading.Timer | None = None
        self._flush_thread: threading.Thread | None = None
        self._closed = False
        self._generation = 0

    def is_enabled(self) -> bool:
        with self._lock:
            if self._enabled is not None:
                return self._enabled
        resolved = _read_enabled_setting_safely()
        with self._lock:
            if self._enabled is None:
                self._enabled = resolved
            return self._enabled

    def set_enabled(self, enabled: bool, *, reopen: bool = False) -> None:
        flag = bool(enabled)
        timer_to_cancel: threading.Timer | None = None
        with self._lock:
            self._enabled = flag
            if reopen:
                self._closed = False
            if not flag:
                self._generation += 1
                self._buffer.clear()
                timer_to_cancel = self._timer
                self._timer = None
        if timer_to_cancel is not None:
            timer_to_cancel.cancel()

    def clear(self) -> None:
        timer_to_cancel: threading.Timer | None = None
        with self._lock:
            self._generation += 1
            self._buffer.clear()
            timer_to_cancel = self._timer
            self._timer = None
        if timer_to_cancel is not None:
            timer_to_cancel.cancel()

    def reset(self, *, enabled: bool | None = None) -> None:
        """Reset runtime state (primarily for test isolation)."""
        timer_to_cancel: threading.Timer | None = None
        with self._lock:
            self._generation += 1
            self._buffer.clear()
            self._closed = False
            self._enabled = enabled
            timer_to_cancel = self._timer
            self._timer = None
            self._flush_thread = None
        if timer_to_cancel is not None:
            timer_to_cancel.cancel()

    def pending_count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def _agg_key(self, event: Mapping[str, Any], chunk: int = 0) -> tuple[Any, ...]:
        return (
            event["feature"],
            event["outcome"],
            event["source"],
            event["fusion_method"],
            event["align_method"],
            event["image_width"],
            event["image_height"],
            event["layer_count"],
            event["input_format"],
            event["raw_subtype"],
            event["bit_depth"],
            event["compute_backend"],
            event["gpu_fallback"],
            event["error_code"],
            _duration_bucket(event["duration_ms"]),
            chunk,
        )

    def _arm_timer_locked(self) -> None:
        if self._closed or self._timer is not None or not self._enabled:
            return
        timer = threading.Timer(self._flush_interval, self._on_timer)
        timer.daemon = True
        timer.name = "feature-telemetry-timer"
        self._timer = timer
        try:
            timer.start()
        except RuntimeError:
            self._timer = None

    def _on_timer(self) -> None:
        with self._lock:
            self._timer = None
            if self._closed or not self._enabled or not self._buffer:
                return
        self.flush_async()

    def record(
        self,
        *,
        feature: Any,
        outcome: Any,
        source: Any = "gui",
        fusion_method: Any = None,
        align_method: Any = None,
        image_width: Any = None,
        image_height: Any = None,
        layer_count: Any = None,
        input_format: Any = "unknown",
        raw_subtype: Any = None,
        bit_depth: Any = "unknown",
        compute_backend: Any = "unknown",
        gpu_fallback: Any = False,
        duration_ms: Any = None,
        error_code: Any = None,
        count: Any = 1,
    ) -> bool:
        """Record one normalized event. O(1) no-op when telemetry is disabled."""
        if not self.is_enabled():
            return False
        event = normalize_event(
            feature=feature,
            outcome=outcome,
            source=source,
            fusion_method=fusion_method,
            align_method=align_method,
            image_width=image_width,
            image_height=image_height,
            layer_count=layer_count,
            input_format=input_format,
            raw_subtype=raw_subtype,
            bit_depth=bit_depth,
            compute_backend=compute_backend,
            gpu_fallback=gpu_fallback,
            duration_ms=duration_ms,
            error_code=error_code,
            count=count,
        )
        should_flush = False
        with self._lock:
            if self._closed or not self._enabled:
                return False
            chunk = 0
            key = self._agg_key(event, chunk)
            while key in self._buffer and self._buffer[key]["event"]["count"] + event["count"] > TELEMETRY_MAX_COUNT:
                chunk += 1
                key = self._agg_key(event, chunk)
                if chunk >= 16:
                    break
            existing = self._buffer.get(key)
            if existing is not None:
                entry = existing["event"]
                new_count = min(TELEMETRY_MAX_COUNT, entry["count"] + event["count"])
                if event["duration_ms"] is not None:
                    existing["dur_sum"] += event["duration_ms"] * event["count"]
                    existing["dur_n"] += event["count"]
                    entry["duration_ms"] = int(round(existing["dur_sum"] / existing["dur_n"]))
                entry["count"] = new_count
                self._buffer.move_to_end(key)
            else:
                if len(self._buffer) >= self._max_buffer_keys:
                    self._buffer.popitem(last=False)
                dur_ms = event["duration_ms"]
                self._buffer[key] = {
                    "event": event,
                    "dur_sum": (dur_ms * event["count"]) if dur_ms is not None else 0,
                    "dur_n": event["count"] if dur_ms is not None else 0,
                }
            if len(self._buffer) >= self._flush_threshold:
                should_flush = True
            else:
                self._arm_timer_locked()

        if should_flush:
            self.flush_async()
        return True

    def _drain_locked(self) -> tuple[list[dict[str, Any]], int]:
        events = [dict(item["event"]) for item in self._buffer.values()]
        self._buffer.clear()
        return events, self._generation

    def _send_batches(self, events: list[dict[str, Any]], generation: int) -> bool:
        if not events:
            return True
        plat = self._platform_provider()
        if plat not in ALLOWED_PLATFORMS:
            return False
        ver = normalize_app_version(self._version_provider())
        batches = build_batches(events, app_version=ver, platform_name=plat)
        if not batches:
            return False
        all_ok = True
        for batch in batches:
            with self._lock:
                if not self._enabled or self._generation != generation:
                    return False
            try:
                if self._sender is not None:
                    ok = bool(self._sender(batch))
                else:
                    ok = _send(batch, base_url=self._base_url)
            except Exception as exc:
                _logger.debug("feature telemetry batch send failed (%s)", type(exc).__name__)
                ok = False
            if not ok:
                all_ok = False
                # Silent drop on 503/429/4xx/5xx/network error: do not retry
                # aggressively or keep hitting an unavailable/rate-limited server.
                break
        return all_ok

    def flush_async(self) -> threading.Thread | None:
        """Start a daemon flush thread if enabled and events are buffered."""
        timer_to_cancel: threading.Timer | None = None
        with self._lock:
            if not self._enabled or not self._buffer:
                return None
            if self._flush_thread is not None and self._flush_thread.is_alive():
                return self._flush_thread
            events, generation = self._drain_locked()
            timer_to_cancel = self._timer
            self._timer = None

            def run() -> None:
                try:
                    self._send_batches(events, generation)
                finally:
                    with self._lock:
                        if self._flush_thread is threading.current_thread():
                            self._flush_thread = None
                        if self._buffer and self._enabled and not self._closed:
                            self._arm_timer_locked()

            thread = threading.Thread(
                target=run, daemon=True, name="feature-telemetry-flush"
            )
            self._flush_thread = thread

        if timer_to_cancel is not None:
            timer_to_cancel.cancel()
        try:
            thread.start()
        except RuntimeError:
            with self._lock:
                if self._flush_thread is thread:
                    self._flush_thread = None
            return None
        return thread

    def flush_sync(self, timeout: float = TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS) -> bool:
        """Flush buffered events on a bounded daemon thread, waiting at most ``timeout`` seconds."""
        thread = self.flush_async()
        if thread is None:
            with self._lock:
                thread = self._flush_thread
        if thread is None:
            return True
        try:
            thread.join(timeout=max(0.0, float(timeout)))
            return not thread.is_alive()
        except RuntimeError as exc:
            _logger.debug("feature telemetry flush join failed (%s)", type(exc).__name__)
            return False

    def shutdown(self, timeout: float = TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Stop periodic flushes and perform one bounded final flush."""
        timer_to_cancel: threading.Timer | None = None
        events: list[dict[str, Any]] = []
        generation = 0
        active_thread: threading.Thread | None = None

        with self._lock:
            self._closed = True
            timer_to_cancel = self._timer
            self._timer = None
            active_thread = self._flush_thread
            if self._enabled and self._buffer:
                events, generation = self._drain_locked()
            else:
                self._buffer.clear()

        if timer_to_cancel is not None:
            timer_to_cancel.cancel()

        if events:
            def final_run() -> None:
                self._send_batches(events, generation)

            thread = threading.Thread(
                target=final_run, daemon=True, name="feature-telemetry-shutdown"
            )
            try:
                thread.start()
                thread.join(timeout=max(0.0, float(timeout)))
            except RuntimeError as exc:
                _logger.debug("feature telemetry shutdown flush skipped (%s)", type(exc).__name__)
        elif active_thread is not None and active_thread.is_alive():
            try:
                active_thread.join(timeout=max(0.0, float(timeout)))
            except RuntimeError as exc:
                _logger.debug("feature telemetry shutdown join skipped (%s)", type(exc).__name__)


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: FeatureTelemetry | None = None


def get_feature_telemetry() -> FeatureTelemetry:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = FeatureTelemetry()
    return _SINGLETON


def record_feature_event(**kwargs: Any) -> bool:
    """Best-effort, exception-safe wrapper around ``get_feature_telemetry().record``."""
    try:
        return get_feature_telemetry().record(**kwargs)
    except Exception as exc:
        _logger.debug("feature telemetry record failed (%s)", type(exc).__name__)
        return False
