"""Anonymous, non-PII feature and algorithm usage telemetry.

Honors ``usage/enabled`` and ``OPENFOCUS_DISABLE_TELEMETRY``; headless-safe (no PyQt6).
"""
from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping

if TYPE_CHECKING:
    import urllib.request

from constants import APP_VERSION, app_display_version
from utils.logging_setup import get_logger

_logger = get_logger(__name__)
_THREAD_LOCAL = threading.local()


def __getattr__(name):
    """Expose the transport seams (``open_url``, ``urllib``) lazily; import stays network-free."""
    if name == "open_url":
        from utils.tls import open_url as value
    elif name == "urllib":
        import urllib.request
        value = urllib
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


class _SendCancelled(Exception):
    """Internal abort raised when consent/shutdown cancels a send before socket open."""


ENABLED_KEY = "usage/enabled"
DISABLE_ENV_VAR = "OPENFOCUS_DISABLE_TELEMETRY"
TELEMETRY_PATH = "/v1/telemetry/events"
TELEMETRY_MAX_EVENTS_PER_BATCH = 50
TELEMETRY_MAX_BODY_BYTES = 32768
TELEMETRY_MAX_COUNT = 1000
TELEMETRY_MAX_BUFFER_KEYS = 500
TELEMETRY_FLUSH_THRESHOLD = 8
TELEMETRY_FLUSH_INTERVAL_SECONDS = 60.0
TELEMETRY_HTTP_TIMEOUT_SECONDS = 5.0
TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS = 2.0
TELEMETRY_COOLDOWN_MIN_SECONDS = 60.0
TELEMETRY_COOLDOWN_MAX_SECONDS = 86400.0
TELEMETRY_COOLDOWN_429_DEFAULT_SECONDS = 600.0
TELEMETRY_COOLDOWN_503_DEFAULT_SECONDS = 900.0
TELEMETRY_MIN_DIM, TELEMETRY_MAX_DIM = 1, 100000
TELEMETRY_MIN_LAYERS, TELEMETRY_MAX_LAYERS = 1, 10000
TELEMETRY_MIN_DURATION_MS, TELEMETRY_MAX_DURATION_MS = 0, 86400000

_APP_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}(?:-[A-Za-z0-9._-]{1,24})?$")
ALLOWED_PLATFORMS = frozenset({"windows", "macos", "linux"})
ALLOWED_FEATURES = frozenset({
    "fusion", "align", "crop_only", "compare_all", "flat_field", "live_preview", "wipe_compare",
    "retouch", "auto_background", "raw_develop", "roi", "crop", "label", "scale_bar", "watermark",
    "exposure_match", "sharpness_curve", "depth_map", "depth_measurement", "stitch", "import",
    "demo_stack", "project_save", "project_open", "render_queue", "render_substacks", "batch",
    "batch_converter", "watch_folder", "export", "export_image", "export_layered_tiff",
    "export_video", "export_gif", "export_turntable", "export_stereo_3d", "export_html_3d",
    "export_html_anim", "export_mesh_3d", "other",
})
ALLOWED_OUTCOMES = frozenset({"success", "failed", "cancelled"})
ALLOWED_SOURCES = frozenset({"gui", "cli", "batch", "watch", "control"})
ALLOWED_FUSION_METHODS = frozenset({
    "stackmffv4", "stackmffv3", "stackmffv2", "stackmff", "guided_filter",
    "dct", "dtcwt", "gfgfgf", "openfocus_a", "openfocus_b", "openfocus_c", "other",
})
ALLOWED_ALIGN_METHODS = frozenset({
    "none", "homography", "ecc", "homography_ecc", "similarity", "openfocus", "both", "other",
})
ALLOWED_INPUT_FORMATS = frozenset({
    "raw", "standard_lossless", "standard_lossy", "heif", "multipage_tiff", "video", "mixed", "unknown",
})
ALLOWED_RAW_SUBTYPES = frozenset({
    "dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2", "pef", "srw", "other",
})
ALLOWED_BIT_DEPTHS = frozenset({"8bit", "16bit", "32bit_float", "unknown"})
ALLOWED_COMPUTE_BACKENDS = frozenset({"cuda", "directml", "mps", "opencl", "cpu", "unknown"})
ALLOWED_ERROR_CODES = frozenset({
    "oom", "alignment_failed", "decode_failed", "gpu_error", "worker_crash",
    "io_error", "unsupported_format", "timeout", "cancelled", "other",
})
_FUSION_ALIASES: dict[str, str] = {
    "stackmffv4": "stackmffv4", "stackmff_v4": "stackmffv4", "stackmff4": "stackmffv4", "stackmff_4": "stackmffv4",
    "stackmffv3": "stackmffv3", "stackmff_v3": "stackmffv3", "stackmff3": "stackmffv3", "stackmff_3": "stackmffv3",
    "stackmffv2": "stackmffv2", "stackmff_v2": "stackmffv2", "stackmff2": "stackmffv2", "stackmff_2": "stackmffv2",
    "stackmff": "stackmff", "stackmffv1": "stackmff", "stackmff_v1": "stackmff", "stackmff1": "stackmff",
    "stackmff_1": "stackmff", "stack_mff": "stackmff", "guided_filter": "guided_filter",
    "guidedfilter": "guided_filter", "guided": "guided_filter", "gff": "guided_filter", "dct": "dct",
    "dtcwt": "dtcwt", "gfgfgf": "gfgfgf", "gfg_fgf": "gfgfgf", "gfg": "gfgfgf",
    "openfocus_a": "openfocus_a", "openfocusa": "openfocus_a", "of_a": "openfocus_a", "ofa": "openfocus_a",
    "openfocus_b": "openfocus_b", "openfocusb": "openfocus_b", "of_b": "openfocus_b", "ofb": "openfocus_b",
    "openfocus_c": "openfocus_c", "openfocusc": "openfocus_c", "of_c": "openfocus_c", "ofc": "openfocus_c",
    "other": "other",
}
_ALIGN_ALIASES: dict[str, str] = {
    "none": "none", "homography": "homography", "sift": "homography", "sift_homography": "homography",
    "feature": "homography", "perspective": "homography", "ecc": "ecc", "homography_ecc": "homography_ecc",
    "homography_then_ecc": "homography_ecc", "homography_and_ecc": "homography_ecc",
    "sift_ecc": "homography_ecc", "similarity": "similarity", "affine": "similarity",
    "rigid": "similarity", "euclidean": "similarity", "openfocus": "openfocus",
    "openfocus_align": "openfocus", "openfocusalign": "openfocus", "of": "openfocus",
    "of_align": "openfocus", "both": "both", "other": "other",
}
_RAW_EXT_TO_SUBTYPE: dict[str, str] = {
    **{f".{e}": "other" for e in (
        "3fr", "bay", "cap", "crw", "dc2", "dcr", "erf", "fff", "iiq", "k25", "kc2", "kdc",
        "mdc", "mef", "mos", "mrw", "nrw", "raw", "rdc", "rwl", "srf", "sr2", "sti", "x3f",
    )},
    **{f".{e}": e for e in ("dng", "cr2", "cr3", "nef", "arw", "raf", "orf", "rw2", "pef", "srw")},
}
_LOSSLESS_EXTS = frozenset({".png", ".bmp", ".tif", ".tiff", ".jp2", ".psd"})
_TIFF_EXTS = frozenset({".tif", ".tiff"})
_LOSSY_EXTS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".webp"})
_HEIF_EXTS = frozenset({".heic", ".heif", ".avif"})
_VIDEO_EXTS = frozenset({
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mts", ".m2ts", ".wmv", ".flv", ".3gp", ".mpg", ".mpeg",
})
_DEFAULT_BASE_URL = "https://account.openfocus.top"
_ERROR_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cancelled", ("cancelled", "canceled", "aborted by user", "user cancelled")),
    ("oom", ("out of memory", "oom", "memoryerror", "cannot allocate", "unable to allocate",
             "insufficient memory", "memory budget", "memory allowance", "commit headroom", "not enough memory")),
    ("alignment_failed", ("alignment", "registration failed", "homography", "ecc ", "ecc:", "did not converge",
                          "failed to align", "align failed")),
    ("unsupported_format", ("unsupported", "transparent", "cmyk", "unsupported format", "unsupported depth",
                            "unsupported color", "not supported")),
    ("gpu_error", ("cuda", "directml", "dml", "opencl", "mps", "coreml", "onnxruntime",
                   "gpu ", "gpu:", "vram", "tensorrt", "device error", "accelerator")),
    ("worker_crash", ("worker crash", "worker exited", "worker terminated", "subprocess",
                      "exit code", "segfault", "broken pipe", "process died", "crashed")),
    ("timeout", ("timeout", "timed out")),
    ("decode_failed", ("decode", "libraw", "rawpy", "corrupt", "imread", "tifffile",
                       "unreadable", "failed to load", "failed to read", "cannot identify image")),
    ("io_error", ("no space", "disk full", "permission denied", "no such file", "read-only",
                  "ioerror", "oserror", "errno", "write failed", "save failed", "cannot write")),
)


def normalize_app_version(version: str | None = None) -> str:
    for candidate in (app_display_version() if version is None else str(version), str(APP_VERSION)):
        cleaned = candidate.strip().lstrip("vV")
        if len(cleaned) <= 32 and _APP_VERSION_RE.fullmatch(cleaned):
            return cleaned
    return "0.0.0"


def _canonical_token(value: Any) -> str:
    return re.sub(r"[\s+\-]+", "_", value.strip().lower()).strip("_") if isinstance(value, str) else ""


def _allow_token(value: Any, allowed: frozenset[str], default: str) -> str:
    token = _canonical_token(value)
    return token if token in allowed else default


def normalize_feature(feature: Any) -> str:
    return _allow_token(feature, ALLOWED_FEATURES, "other")


def normalize_outcome(outcome: Any) -> str:
    token = _canonical_token(outcome)
    if token in ALLOWED_OUTCOMES:
        return token
    if token in ("cancel", "canceled", "aborted"):
        return "cancelled"
    return "success" if token in ("ok", "succeeded", "completed", "done") else "failed"


def normalize_source(source: Any) -> str:
    return _allow_token(source, ALLOWED_SOURCES, "gui")


def normalize_fusion_method(method: Any) -> str | None:
    if method is None:
        return None
    token = _canonical_token(str(method))
    return None if not token or token == "none" else _FUSION_ALIASES.get(token, "other")


def normalize_align_method(method: Any) -> str | None:
    if method is None:
        return None
    token = _canonical_token(str(method))
    return _ALIGN_ALIASES.get(token, "other") if token else None


def normalize_input_format(value: Any) -> str:
    return "unknown" if value is None else _allow_token(str(value), ALLOWED_INPUT_FORMATS, "unknown")


def normalize_raw_subtype(value: Any, *, input_format: str) -> str | None:
    if input_format != "raw":
        return None
    if value is None:
        return "other"
    token = _canonical_token(str(value)).lstrip(".")
    return token if token in ALLOWED_RAW_SUBTYPES else "other"


def normalize_bit_depth(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "unknown"
    if isinstance(value, int):
        return {8: "8bit", 16: "16bit", 32: "32bit_float", 64: "32bit_float"}.get(value, "unknown")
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
    if backend is None or not (text := str(backend).strip().lower()):
        return "unknown"
    for needles, label in ((("cuda", "tensorrt"), "cuda"), (("directml", "dml"), "directml"),
                           (("mps", "coreml", "metal"), "mps"), (("opencl", "ocl"), "opencl")):
        if any(n in text for n in needles):
            return label
    return "opencl" if text == "cl" else ("cpu" if "cpu" in text else "unknown")


def classify_error_code(exc_or_msg: Any) -> str:
    """Map an exception or error string to a strict allowlisted error code."""
    if exc_or_msg is None:
        return "other"
    if isinstance(exc_or_msg, str) and (token := _canonical_token(exc_or_msg)) in ALLOWED_ERROR_CODES:
        return token
    if isinstance(exc_or_msg, BaseException):
        if isinstance(exc_or_msg, MemoryError):
            return "oom"
        if isinstance(exc_or_msg, TimeoutError):
            return "timeout"
        exc_type_name = type(exc_or_msg).__name__.lower()
        for needle, code in (("cancel", "cancelled"), ("unsupported", "unsupported_format"),
                             ("memory", "oom"), ("oom", "oom"), ("timeout", "timeout")):
            if needle in exc_type_name:
                return code
        text = f"{exc_type_name} {exc_or_msg}".lower()
    else:
        text = str(exc_or_msg).lower()
    for code, keywords in _ERROR_KEYWORD_RULES:
        if any(k in text for k in keywords):
            return code
    return "io_error" if isinstance(exc_or_msg, OSError) else "other"


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return None if (value != value or value in (float("inf"), float("-inf"))) else int(round(value))
    try:
        if hasattr(value, "item") and callable(value.item):
            scalar = value.item()
            if isinstance(scalar, int) and not isinstance(scalar, bool):
                return int(scalar)
    except (AttributeError, TypeError, ValueError):
        return None
    return None


def _duration_bucket(duration_ms: int | None) -> str:
    if duration_ms is None:
        return "none"
    for limit, label in ((1000, "<1s"), (5000, "1-5s"), (15000, "5-15s"), (60000, "15-60s"), (300000, "1-5m")):
        if duration_ms < limit:
            return label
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
    return "" if dot < 0 or dot < max(text.rfind("/"), text.rfind("\\")) else text[dot:].lower()


def _classify_extension(ext: str, path_obj: Any, page: Any, categories: set[str],
                        raw_subtypes: set[str], tiff_paths_seen: set[str]) -> bool:
    if not ext:
        return False
    if ext in _RAW_EXT_TO_SUBTYPE:
        categories.add("raw")
        raw_subtypes.add(_RAW_EXT_TO_SUBTYPE[ext])
    elif ext in _TIFF_EXTS:
        norm_path = str(path_obj)
        categories.add("standard_lossless")
        if (isinstance(page, int) and page > 0) or norm_path in tiff_paths_seen:
            return True
        tiff_paths_seen.add(norm_path)
    elif ext in _LOSSLESS_EXTS:
        categories.add("standard_lossless")
    elif ext in _LOSSY_EXTS:
        categories.add("standard_lossy")
    elif ext in _HEIF_EXTS:
        categories.add("heif")
    elif ext in _VIDEO_EXTS:
        categories.add("video")
    return False


def profile_stack_inputs(frames: Iterable[Any] | None = None, paths: Iterable[Any] | None = None,
                         *, is_video: bool = False) -> dict[str, Any]:
    """Extract non-PII stack input profile in O(N) without decoding pixels."""
    frame_list = list(frames) if frames is not None else []
    path_list = list(paths) if paths is not None else []
    count = len(frame_list) if frame_list else len(path_list)
    layer_count = min(count, TELEMETRY_MAX_LAYERS) if count >= TELEMETRY_MIN_LAYERS else None
    image_width = image_height = None
    bit_depth, saw_multipage_tiff = "unknown", False
    categories, raw_subtypes, tiff_paths_seen = set(), set(), set()

    for frame in frame_list:
        if image_width is None and isinstance(shape := getattr(frame, "shape", None), (tuple, list)) and len(shape) >= 2:
            h, w = _strict_int(shape[0]), _strict_int(shape[1])
            if (w is not None and h is not None and TELEMETRY_MIN_DIM <= w <= TELEMETRY_MAX_DIM
                    and TELEMETRY_MIN_DIM <= h <= TELEMETRY_MAX_DIM):
                image_width, image_height = w, h
        if bit_depth == "unknown" and (dtype := getattr(frame, "dtype", None)) is not None:
            bit_depth = normalize_bit_depth(dtype)
        if is_video:
            continue
        fpath = getattr(frame, "path", None)
        if fpath is None and isinstance(frame, (str, os.PathLike)):
            fpath = frame
        ext = _extract_extension(fpath)
        if (getattr(frame, "_raw_kind", "") or "") or getattr(frame, "linear_metadata", None) is not None:
            categories.add("raw")
            raw_subtypes.add(_RAW_EXT_TO_SUBTYPE.get(ext, "dng" if ext in _TIFF_EXTS else "other"))
            continue
        saw_multipage_tiff |= _classify_extension(
            ext, fpath, getattr(frame, "page", 0), categories, raw_subtypes, tiff_paths_seen)
    if not is_video and not categories and path_list:
        for p in path_list:
            saw_multipage_tiff |= _classify_extension(
                _extract_extension(p), p, 0, categories, raw_subtypes, tiff_paths_seen)
    if saw_multipage_tiff:
        categories = {"multipage_tiff"} if categories == {"standard_lossless"} else (categories | {"multipage_tiff"})
    raw_subtype: str | None = None
    if is_video:
        input_format = "video"
    elif not categories:
        input_format = "unknown"
    elif len(categories) > 1:
        input_format = "mixed"
    else:
        input_format = next(iter(categories))
        if input_format == "raw":
            raw_subtype = next(iter(raw_subtypes)) if len(raw_subtypes) == 1 else "other"
    return {"image_width": image_width, "image_height": image_height, "layer_count": layer_count,
            "input_format": input_format, "raw_subtype": raw_subtype, "bit_depth": bit_depth}


def normalize_event(
    *, feature: Any, outcome: Any, source: Any = "gui", fusion_method: Any = None,
    align_method: Any = None, image_width: Any = None, image_height: Any = None,
    layer_count: Any = None, input_format: Any = "unknown", raw_subtype: Any = None,
    bit_depth: Any = "unknown", compute_backend: Any = "unknown", gpu_fallback: Any = False,
    duration_ms: Any = None, error_code: Any = None, count: Any = 1,
) -> dict[str, Any]:
    """Build a strictly allowlisted, PII-free telemetry event dictionary."""
    norm_outcome = normalize_outcome(outcome)
    w, h = _strict_int(image_width), _strict_int(image_height)
    if (w is None or h is None or not (TELEMETRY_MIN_DIM <= w <= TELEMETRY_MAX_DIM)
            or not (TELEMETRY_MIN_DIM <= h <= TELEMETRY_MAX_DIM)):
        w = h = None
    layers = _strict_int(layer_count)
    layers = None if layers is None or layers < TELEMETRY_MIN_LAYERS else min(layers, TELEMETRY_MAX_LAYERS)
    norm_format = normalize_input_format(input_format)
    dur = _strict_int(duration_ms)
    if dur is not None:
        dur = max(TELEMETRY_MIN_DURATION_MS, min(dur, TELEMETRY_MAX_DURATION_MS))
    cnt = _strict_int(count)
    cnt = 1 if cnt is None or cnt < 1 else min(cnt, TELEMETRY_MAX_COUNT)
    return {
        "feature": normalize_feature(feature), "outcome": norm_outcome, "source": normalize_source(source),
        "fusion_method": normalize_fusion_method(fusion_method), "align_method": normalize_align_method(align_method),
        "image_width": w, "image_height": h, "layer_count": layers, "input_format": norm_format,
        "raw_subtype": normalize_raw_subtype(raw_subtype, input_format=norm_format),
        "bit_depth": normalize_bit_depth(bit_depth), "compute_backend": normalize_compute_backend(compute_backend),
        "gpu_fallback": bool(gpu_fallback), "duration_ms": dur, "count": cnt,
        "error_code": (classify_error_code(error_code) if error_code is not None else "other") if norm_outcome == "failed" else None,
    }


def _resolve_base_url(base_url: str | None = None) -> str:
    import urllib.parse
    from utils._http_client import LOOPBACK_HOSTS

    candidate = base_url or (os.environ.get("OPENFOCUS_ACCOUNT_BASE_URL") or "").strip()
    if not candidate:
        try:
            from utils import account_client
            candidate = getattr(account_client, "BASE_URL", _DEFAULT_BASE_URL)
        except ImportError:
            candidate = _DEFAULT_BASE_URL
    candidate = str(candidate or _DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlsplit(candidate)
    if (parsed.scheme == "https" and parsed.netloc) or (parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS):
        return candidate
    return _DEFAULT_BASE_URL


def _env_telemetry_disabled() -> bool:
    raw = os.environ.get(DISABLE_ENV_VAR)
    return raw is not None and raw.strip().lower() in ("1", "true", "yes", "on")


def _send_aborted(should_send: Callable[[], bool] | None) -> bool:
    return _env_telemetry_disabled() or (should_send is not None and not should_send())


def _parse_retry_after(header_value: str | None, *, now: float | None = None,
                       default_seconds: float = TELEMETRY_COOLDOWN_429_DEFAULT_SECONDS) -> float:
    import email.utils

    delay: float | None = None
    if isinstance(header_value, str) and (text := header_value.strip()):
        try:
            delay = float(text)
        except ValueError:
            try:
                delay = email.utils.parsedate_to_datetime(text).timestamp() - (time.time() if now is None else now)
            except (TypeError, ValueError, OverflowError):
                delay = None
    if delay is None or delay != delay or delay in (float("inf"), float("-inf")):
        delay = default_seconds
    return max(TELEMETRY_COOLDOWN_MIN_SECONDS, min(float(delay), TELEMETRY_COOLDOWN_MAX_SECONDS))


def _record_status_cooldown(status: Any, headers: Any) -> None:
    if status in (429, 503):
        default = TELEMETRY_COOLDOWN_429_DEFAULT_SECONDS if status == 429 else TELEMETRY_COOLDOWN_503_DEFAULT_SECONDS
        ra = headers.get("Retry-After") if headers is not None else None
        _THREAD_LOCAL.last_send = (status, _parse_retry_after(ra, default_seconds=default))
    else:
        _THREAD_LOCAL.last_send = (status, None)


def _open_with_tls_guard(request: urllib.request.Request, *, timeout: float,
                         should_send: Callable[[], bool] | None) -> Any:
    import urllib.request
    from utils import tls as _tls

    def _guard() -> None:
        if _send_aborted(should_send):
            raise _SendCancelled()

    sender = globals().get("open_url", _tls.open_url)
    if sender is not _tls.open_url:
        _guard()
        return sender(urllib.request.urlopen, request, timeout=timeout)
    raw = urllib.request.getproxies()
    routes = _tls._proxy_routes(raw)
    if ("all" in raw or "socks" in raw
            or any(not isinstance(v, str) or not _tls._is_supported_http_proxy(v) for v in routes.values())):
        opener = urllib.request.build_opener(_tls._HTTPProxyHandler(routes), _tls.https_handler())
        _guard()
        return opener.open(request, timeout=timeout)
    ctx = _tls.create_ssl_context()
    _guard()
    return urllib.request.urlopen(request, timeout=timeout, context=ctx)


def _send(payload: Mapping[str, Any], *, base_url: str | None = None, timeout: float = TELEMETRY_HTTP_TIMEOUT_SECONDS,
          should_send: Callable[[], bool] | None = None) -> bool:
    import urllib.error
    import urllib.request
    from utils._http_client import user_agent

    _THREAD_LOCAL.last_send = None
    if _send_aborted(should_send):
        return False
    try:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        if len(body) > TELEMETRY_MAX_BODY_BYTES:
            return False
        request = urllib.request.Request(
            _resolve_base_url(base_url) + TELEMETRY_PATH, data=body,
            headers={"Content-Type": "application/json", "User-Agent": user_agent()}, method="POST",
        )
        if _send_aborted(should_send):
            return False
        with _open_with_tls_guard(request, timeout=timeout, should_send=should_send) as response:
            status = getattr(response, "status", None)
            if status != 200:
                _record_status_cooldown(status, getattr(response, "headers", None))
                return False
            raw = response.read(4096)
            _THREAD_LOCAL.last_send = (200, None)
            if not raw:
                return True
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            return isinstance(parsed, dict) and bool(parsed.get("ok"))
    except _SendCancelled:
        return False
    except urllib.error.HTTPError as exc:
        status = getattr(exc, "code", None)
        _record_status_cooldown(status, getattr(exc, "headers", None))
        _logger.debug("feature telemetry HTTP %s dropped", status)
        return False
    except Exception as exc:
        _logger.debug("feature telemetry send dropped (%s)", type(exc).__name__)
        return False


def _parse_bool_setting(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    return value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1", "yes", "on")


def _split_config_dirs(raw: str) -> list[str]:
    if not raw:
        return []
    parts = raw.split(":") if os.name != "nt" else (raw.split(";") if ";" in raw else re.split(r"(?<!^[A-Za-z]):", raw))
    return [d for d in parts if d]


def _ini_pair(root: Path, *, conf: bool = False) -> list[Path]:
    exts = ("ini", "conf") if conf else ("ini",)
    return [p for ext in exts for p in (root / "OpenFocus" / f"OpenFocus.{ext}", root / f"OpenFocus.{ext}")]


def _ini_candidates_for_dir(root: Path) -> list[Path]:
    return [root / "settings.ini", root / "OpenFocus" / "OpenFocus.ini", root / "OpenFocus.ini"]


def _settings_ini_candidates() -> list[Path]:
    """Locate OpenFocus INI settings files in exact Qt QSettings precedence order."""
    explicit_dir = os.environ.get("OPENFOCUS_DATA_DIR")
    try:
        from utils import app_paths
        if explicit_dir:
            return _ini_candidates_for_dir(app_paths.user_data_dir())
        if app_paths.is_portable_mode():
            return _ini_candidates_for_dir(Path(app_paths.portable_data_dir()))
    except (ImportError, OSError, RuntimeError) as exc:
        _logger.debug("feature telemetry settings path probe skipped (%s)", type(exc).__name__)
        if explicit_dir:
            return _ini_candidates_for_dir(Path(explicit_dir))
    candidates: list[Path] = []
    if sys.platform == "win32":
        for root_str in (os.environ.get("APPDATA"), os.environ.get("PROGRAMDATA") or "C:/ProgramData"):
            if root_str:
                candidates.extend(_ini_pair(Path(root_str)))
    elif sys.platform == "darwin":
        home = Path.home()
        if xdg := os.environ.get("XDG_CONFIG_HOME"):
            candidates.extend(_ini_pair(Path(xdg)))
        candidates.extend(_ini_pair(home / ".config"))
        candidates.extend(_ini_pair(home / "Library" / "Preferences"))
        for sys_dir in [*_split_config_dirs(os.environ.get("XDG_CONFIG_DIRS") or ""), "/Library/Preferences", "/etc/xdg"]:
            candidates.extend(_ini_pair(Path(sys_dir)))
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        candidates.extend(_ini_pair(Path(xdg) if xdg else (Path.home() / ".config"), conf=True))
        for sys_dir in (_split_config_dirs(os.environ.get("XDG_CONFIG_DIRS") or "") or ["/etc/xdg"]):
            candidates.extend(_ini_pair(Path(sys_dir), conf=True))
    return candidates


def _read_enabled_from_ini_file(path: Path) -> bool | None:
    import configparser

    try:
        if not path.is_file():
            return None
        try:
            parser = configparser.RawConfigParser(interpolation=None, strict=False)
            parser.read(path, encoding="utf-8")
            for sec, opt in (("usage", "enabled"), ("General", "usage%2Fenabled"), ("General", "usage/enabled")):
                if parser.has_option(sec, opt):
                    return _parse_bool_setting(parser.get(sec, opt), True)
            return None
        except (configparser.Error, UnicodeError):
            section = ""
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith(("#", ";")):
                        continue
                    if line.startswith("[") and line.endswith("]"):
                        section = line[1:-1].strip().lower()
                        continue
                    if "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key_norm = key.strip().lower()
                    if (section == "usage" and key_norm == "enabled") or (
                            section in ("general", "") and key_norm in ("usage%2fenabled", "usage/enabled")):
                        return _parse_bool_setting(value, True)
    except OSError:
        return None
    return None


def _read_enabled_from_ini_candidates() -> bool:
    if _env_telemetry_disabled():
        return False
    for path in _settings_ini_candidates():
        if (found := _read_enabled_from_ini_file(path)) is not None:
            return found
    return True


def build_batches(events: list[dict[str, Any]], *, app_version: str | None = None,
                  platform_name: str | None = None, max_events: int = TELEMETRY_MAX_EVENTS_PER_BATCH,
                  max_body_bytes: int = TELEMETRY_MAX_BODY_BYTES) -> list[dict[str, Any]]:
    from utils._http_client import detect_platform

    plat = platform_name if platform_name is not None else detect_platform()
    if plat not in ALLOWED_PLATFORMS:
        return []
    ver = normalize_app_version(app_version)
    max_n = max(1, min(int(max_events), TELEMETRY_MAX_EVENTS_PER_BATCH))
    max_bytes = max(256, min(int(max_body_bytes), TELEMETRY_MAX_BODY_BYTES))
    batches: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def _encode_size(evts: list[dict[str, Any]]) -> int:
        return len(json.dumps({"app_version": ver, "platform": plat, "events": evts},
                              separators=(",", ":"), allow_nan=False).encode("utf-8"))

    def _flush() -> None:
        if current:
            batches.append({"app_version": ver, "platform": plat, "events": list(current)})
            current.clear()

    for event in events:
        if len(current) >= max_n:
            _flush()
        candidate = [*current, event]
        if _encode_size(candidate) <= max_bytes:
            current = candidate
        else:
            _flush()
            if _encode_size([event]) <= max_bytes:
                current = [event]
    _flush()
    return batches


def _cancel_handles(timer: threading.Timer | None, cancel: threading.Event | None) -> None:
    if cancel is not None:
        cancel.set()
    if timer is not None:
        timer.cancel()


class FeatureTelemetry:
    """Thread-safe, pre-aggregating, non-blocking feature telemetry reporter."""

    def __init__(
        self, *, sender: Callable[[Mapping[str, Any]], bool] | None = None, base_url: str | None = None,
        flush_interval: float = TELEMETRY_FLUSH_INTERVAL_SECONDS,
        flush_threshold: int = TELEMETRY_FLUSH_THRESHOLD, max_buffer_keys: int = TELEMETRY_MAX_BUFFER_KEYS,
        enabled: bool | None = None, platform_provider: Callable[[], str | None] | None = None,
        version_provider: Callable[[], str] | None = None, clock: Callable[[], float] | None = None,
    ) -> None:
        from utils._http_client import detect_platform

        self._lock = threading.Lock()
        self._state_cond = threading.Condition(self._lock)
        self._sender, self._base_url = sender, base_url
        self._flush_interval = max(0.05, float(flush_interval))
        self._flush_threshold = max(1, int(flush_threshold))
        self._max_buffer_keys = max(1, int(max_buffer_keys))
        self._enabled, self._explicit_enabled = enabled, enabled is not None
        self._remote_enabled = True
        self._platform_provider = platform_provider or detect_platform
        self._version_provider = version_provider or normalize_app_version
        self._clock = clock or time.monotonic
        self._buffer: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()
        self._timer: threading.Timer | None = None
        self._flush_thread: threading.Thread | None = None
        self._flush_thread_started = self._closed = False
        self._active_cancel: threading.Event | None = None
        self._generation, self._cooldown_until = 0, 0.0

    def _can_collect_locked(self) -> bool:
        return bool(self._enabled and self._remote_enabled and not self._closed)

    def is_enabled(self) -> bool:
        if _env_telemetry_disabled():
            return False
        with self._lock:
            if not self._remote_enabled or self._closed:
                return False
            if self._enabled is not None:
                return self._can_collect_locked()
        resolved = _read_enabled_from_ini_candidates()
        with self._lock:
            if self._enabled is None:
                self._enabled = resolved
            return self._can_collect_locked()

    def _invalidate_active_locked(self) -> tuple[threading.Timer | None, threading.Event | None]:
        self._generation += 1
        self._buffer.clear()
        timer_to_cancel, self._timer = self._timer, None
        active_cancel = self._active_cancel
        if self._flush_thread is not None and not self._flush_thread_started:
            self._flush_thread = self._active_cancel = None
            self._flush_thread_started = False
        self._state_cond.notify_all()
        return timer_to_cancel, active_cancel

    def set_enabled(self, enabled: bool, *, reopen: bool = False) -> None:
        flag = bool(enabled)
        timer_to_cancel = active_cancel = None
        with self._lock:
            self._enabled, self._explicit_enabled = flag, True
            if reopen:
                self._closed = False
            if not flag:
                timer_to_cancel, active_cancel = self._invalidate_active_locked()
            else:
                self._state_cond.notify_all()
        _cancel_handles(timer_to_cancel, active_cancel)

    def set_remote_telemetry_enabled(self, enabled: bool) -> None:
        """Apply the server gate without modifying the user's local preference."""
        with self._lock:
            if self._remote_enabled == enabled:
                return
            self._remote_enabled = enabled
            if enabled:
                return
            timer_to_cancel, active_cancel = self._invalidate_active_locked()
        _cancel_handles(timer_to_cancel, active_cancel)

    def _refresh_headless_enabled(self) -> bool:
        if _env_telemetry_disabled():
            return False
        with self._lock:
            if not self._remote_enabled:
                return False
            if self._explicit_enabled:
                return bool(self._enabled)
        fresh = _read_enabled_from_ini_candidates()
        if not fresh:
            with self._lock:
                if self._explicit_enabled:
                    return bool(self._enabled and self._remote_enabled)
                self._enabled = False
                timer_to_cancel, active_cancel = self._invalidate_active_locked()
            _cancel_handles(timer_to_cancel, active_cancel)
            return False
        with self._lock:
            if not self._explicit_enabled:
                self._enabled = True
            return bool(self._enabled and self._remote_enabled)

    def clear(self) -> None:
        with self._lock:
            timer_to_cancel, active_cancel = self._invalidate_active_locked()
        _cancel_handles(timer_to_cancel, active_cancel)

    def reset(self, *, enabled: bool | None = None) -> None:
        with self._lock:
            self._closed, self._enabled, self._explicit_enabled = False, enabled, enabled is not None
            self._remote_enabled = True
            self._cooldown_until, self._flush_thread, self._flush_thread_started = 0.0, None, False
            timer_to_cancel, active_cancel = self._invalidate_active_locked()
            self._active_cancel = None
        _cancel_handles(timer_to_cancel, active_cancel)

    def has_pending(self) -> bool:
        if _env_telemetry_disabled():
            return False
        with self._lock:
            return self._can_collect_locked() and bool(self._buffer)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def _agg_key(self, event: Mapping[str, Any], chunk: int = 0) -> tuple[Any, ...]:
        return (
            event["feature"], event["outcome"], event["source"], event["fusion_method"], event["align_method"],
            event["image_width"], event["image_height"], event["layer_count"], event["input_format"],
            event["raw_subtype"], event["bit_depth"], event["compute_backend"], event["gpu_fallback"],
            event["error_code"], _duration_bucket(event["duration_ms"]), chunk,
        )

    def _cooldown_remaining_locked(self) -> float:
        return max(0.0, self._cooldown_until - self._clock()) if self._cooldown_until > 0.0 else 0.0

    def _arm_timer_locked(self) -> None:
        if self._timer is not None or not self._can_collect_locked() or _env_telemetry_disabled():
            return
        timer = threading.Timer(max(self._flush_interval, self._cooldown_remaining_locked()), self._on_timer)
        timer.daemon, timer.name = True, "feature-telemetry-timer"
        self._timer = timer
        try:
            timer.start()
        except RuntimeError:
            self._timer = None

    def _on_timer(self) -> None:
        with self._lock:
            self._timer = None
            if not self._can_collect_locked() or not self._buffer or _env_telemetry_disabled():
                return
            if self._cooldown_remaining_locked() > 0.0:
                self._arm_timer_locked()
                return
        self.flush_async()

    def record(
        self, *, feature: Any, outcome: Any, source: Any = "gui", fusion_method: Any = None,
        align_method: Any = None, image_width: Any = None, image_height: Any = None,
        layer_count: Any = None, input_format: Any = "unknown", raw_subtype: Any = None,
        bit_depth: Any = "unknown", compute_backend: Any = "unknown", gpu_fallback: Any = False,
        duration_ms: Any = None, error_code: Any = None, count: Any = 1,
    ) -> bool:
        """Record one normalized event. O(1) no-op when telemetry is disabled."""
        if not self.is_enabled():
            return False
        event = normalize_event(
            feature=feature, outcome=outcome, source=source, fusion_method=fusion_method,
            align_method=align_method, image_width=image_width, image_height=image_height,
            layer_count=layer_count, input_format=input_format, raw_subtype=raw_subtype,
            bit_depth=bit_depth, compute_backend=compute_backend, gpu_fallback=gpu_fallback,
            duration_ms=duration_ms, error_code=error_code, count=count,
        )
        should_flush = False
        with self._lock:
            if not self._can_collect_locked():
                return False
            chunk = 0
            key = self._agg_key(event, chunk)
            while key in self._buffer and self._buffer[key]["event"]["count"] + event["count"] > TELEMETRY_MAX_COUNT:
                chunk += 1
                key = self._agg_key(event, chunk)
                if chunk >= 16:
                    break
            if (existing := self._buffer.get(key)) is not None:
                entry = existing["event"]
                if event["duration_ms"] is not None:
                    existing["dur_sum"] += event["duration_ms"] * event["count"]
                    existing["dur_n"] += event["count"]
                    entry["duration_ms"] = int(round(existing["dur_sum"] / existing["dur_n"]))
                entry["count"] = min(TELEMETRY_MAX_COUNT, entry["count"] + event["count"])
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
            if len(self._buffer) >= self._flush_threshold and self._cooldown_remaining_locked() <= 0.0:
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

    def _send_batches(self, events: list[dict[str, Any]], generation: int, *,
                      cancel_event: threading.Event | None = None, deadline: float | None = None) -> bool:
        if not events or _env_telemetry_disabled():
            return True
        if (plat := self._platform_provider()) not in ALLOWED_PLATFORMS:
            return False
        batches = build_batches(events, app_version=normalize_app_version(self._version_provider()), platform_name=plat)
        if not batches:
            return False

        def should_send() -> bool:
            if (_env_telemetry_disabled() or (cancel_event is not None and cancel_event.is_set())
                    or (deadline is not None and self._clock() >= deadline) or not self._refresh_headless_enabled()):
                return False
            with self._lock:
                return (
                    bool(self._enabled and self._remote_enabled)
                    and self._generation == generation
                    and self._cooldown_remaining_locked() <= 0.0
                )

        all_ok = True
        for batch in batches:
            if not should_send():
                return False
            _THREAD_LOCAL.last_send = None
            try:
                ok = bool(self._sender(batch)) if self._sender is not None else _send(
                    batch, base_url=self._base_url, should_send=should_send)
            except Exception as exc:
                _logger.debug("feature telemetry batch send failed (%s)", type(exc).__name__)
                ok = False
            if not ok:
                all_ok = False
                last = getattr(_THREAD_LOCAL, "last_send", None)
                if isinstance(last, tuple) and len(last) == 2 and last[1] is not None:
                    with self._lock:
                        self._cooldown_until = max(self._cooldown_until, self._clock() + float(last[1]))
                break
        return all_ok

    def flush_async(self) -> threading.Thread | None:
        if not self._refresh_headless_enabled():
            return None
        with self._lock:
            if not self._can_collect_locked() or not self._buffer:
                return None
            if self._cooldown_remaining_locked() > 0.0:
                self._arm_timer_locked()
                return None
            if self._flush_thread is not None:
                return self._flush_thread
            events, generation = self._drain_locked()
            timer_to_cancel, self._timer = self._timer, None
            cancel_event = self._active_cancel = threading.Event()

            def run() -> None:
                sent = False
                with self._lock:
                    if self._flush_thread is threading.current_thread():
                        self._flush_thread_started = True
                        self._state_cond.notify_all()
                try:
                    sent = self._send_batches(events, generation, cancel_event=cancel_event)
                finally:
                    continue_flush = False
                    with self._lock:
                        if self._flush_thread is threading.current_thread():
                            self._flush_thread, self._flush_thread_started = None, False
                            if self._active_cancel is cancel_event:
                                self._active_cancel = None
                            if self._buffer and self._can_collect_locked():
                                continue_flush = (
                                    sent and len(self._buffer) >= self._flush_threshold
                                    and self._cooldown_remaining_locked() <= 0.0
                                )
                                if not continue_flush:
                                    self._arm_timer_locked()
                            self._state_cond.notify_all()
                    if continue_flush:
                        self.flush_async()

            thread = threading.Thread(target=run, daemon=True, name="feature-telemetry-flush")
            self._flush_thread, self._flush_thread_started = thread, False
        if timer_to_cancel is not None:
            timer_to_cancel.cancel()
        started = False
        try:
            thread.start()
            started = True
        except RuntimeError:
            return None
        finally:
            if not started:
                with self._lock:
                    if self._flush_thread is thread:
                        self._flush_thread, self._flush_thread_started = None, False
                    if self._active_cancel is cancel_event:
                        self._active_cancel = None
                    self._state_cond.notify_all()
        return thread

    def flush_sync(self, timeout: float = TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS) -> bool:
        deadline, first = time.monotonic() + max(0.0, float(timeout)), True
        while True:
            with self._lock:
                has_work = bool(self._buffer) or self._flush_thread is not None
            if not has_work or not self._refresh_headless_enabled():
                return True
            if not first and time.monotonic() >= deadline:
                with self._lock:
                    active = self._flush_thread
                    active_pending = active is not None and (not self._flush_thread_started or active.is_alive())
                    has_more = (
                        bool(self._buffer) and self._can_collect_locked()
                        and self._cooldown_remaining_locked() <= 0.0
                    )
                return not (active_pending or has_more)
            first = False
            thread = self.flush_async()
            if thread is None:
                with self._lock:
                    thread = self._flush_thread
            if thread is None:
                return True
            with self._lock:
                while (
                    self._flush_thread is thread and not self._flush_thread_started
                    and self._can_collect_locked() and not _env_telemetry_disabled()
                ):
                    if (remaining := deadline - time.monotonic()) <= 0.0:
                        return False
                    self._state_cond.wait(timeout=remaining)
                if not self._can_collect_locked() or _env_telemetry_disabled():
                    return True
                should_join = self._flush_thread is thread and self._flush_thread_started
            if not should_join:
                continue
            try:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            except RuntimeError as exc:
                _logger.debug("feature telemetry flush join failed (%s)", type(exc).__name__)
                return False
            if thread.is_alive():
                return False

    def shutdown(self, timeout: float = TELEMETRY_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        events, shutdown_gen, bounded_timeout = [], 0, max(0.0, float(timeout))
        headless_ok = self._refresh_headless_enabled()
        with self._lock:
            self._closed = True
            timer_to_cancel, self._timer = self._timer, None
            active_thread, prior_cancel = self._flush_thread, self._active_cancel
            can_flush = (
                headless_ok and self._enabled and self._remote_enabled and not _env_telemetry_disabled()
                and self._cooldown_remaining_locked() <= 0.0 and bool(self._buffer)
            )
            if can_flush:
                self._generation += 1
                events, shutdown_gen = self._drain_locked()
            else:
                self._buffer.clear()
                if active_thread is None or not active_thread.is_alive():
                    self._generation += 1
                    self._flush_thread = self._active_cancel = None
                    self._flush_thread_started = False
            self._state_cond.notify_all()
        if timer_to_cancel is not None:
            timer_to_cancel.cancel()
        cancel_to_clear = None
        if events:
            if prior_cancel is not None:
                prior_cancel.set()
            cancel_to_clear = threading.Event()
            deadline = self._clock() + bounded_timeout
            with self._lock:
                self._active_cancel = cancel_to_clear
            target_thread = threading.Thread(
                target=lambda: self._send_batches(events, shutdown_gen, cancel_event=cancel_to_clear, deadline=deadline),
                daemon=True, name="feature-telemetry-shutdown",
            )
            try:
                target_thread.start()
                target_thread.join(timeout=bounded_timeout)
            except RuntimeError as exc:
                _logger.debug("feature telemetry shutdown flush skipped (%s)", type(exc).__name__)
        elif active_thread is not None and active_thread.is_alive():
            cancel_to_clear = prior_cancel
            try:
                active_thread.join(timeout=bounded_timeout)
            except RuntimeError as exc:
                _logger.debug("feature telemetry shutdown join skipped (%s)", type(exc).__name__)
        elif prior_cancel is not None:
            prior_cancel.set()
            return
        else:
            return
        if cancel_to_clear is not None:
            cancel_to_clear.set()
        with self._lock:
            self._generation += 1
            if cancel_to_clear is not None and self._active_cancel is cancel_to_clear:
                self._active_cancel = None


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: FeatureTelemetry | None = None


def get_feature_telemetry() -> FeatureTelemetry:
    global _SINGLETON
    if _SINGLETON is None:
        with _SINGLETON_LOCK:
            if _SINGLETON is None:
                _SINGLETON = FeatureTelemetry()
    return _SINGLETON


def set_remote_telemetry_enabled(enabled: bool) -> None:
    """Apply the server's feature telemetry gate for the current process."""
    get_feature_telemetry().set_remote_telemetry_enabled(enabled)


def is_feature_telemetry_enabled() -> bool:
    try:
        return get_feature_telemetry().is_enabled()
    except Exception as exc:
        _logger.debug("feature telemetry enabled check failed (%s)", type(exc).__name__)
        return False


def record_feature_event(**kwargs: Any) -> bool:
    try:
        return get_feature_telemetry().record(**kwargs)
    except Exception as exc:
        _logger.debug("feature telemetry record failed (%s)", type(exc).__name__)
        return False
