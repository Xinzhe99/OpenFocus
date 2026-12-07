"""Shared utilities, encoding helpers, and viewer scaffolding for HTML5 exports."""
from __future__ import annotations

import io
import json
import os
import tempfile
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from utils.file_modes import apply_destination_mode
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))


def normalize_image_format(image_format: Any) -> str:
    """Normalize requested web image format to ``'jpeg'`` or ``'webp'``."""
    fmt = str(image_format or "webp").strip().lower()
    return "jpeg" if fmt in ("jpg", "jpeg") else "webp"


def normalize_max_width(value: Any) -> int:
    """Normalize web texture/frame width cap (0 for full size, >= 64 otherwise)."""
    width = int(value)
    if width < 0:
        return 0
    return 64 if 0 < width < 64 else width


def normalize_choice(value: Any, allowed: Sequence[str], default: str) -> str:
    """Normalize a string enum choice against ``allowed`` values."""
    cleaned = str(value or default).strip().lower()
    return cleaned if cleaned in allowed else default


def normalize_title(title: Any, default: str) -> str:
    """Return stripped title or fallback default."""
    return (str(title or "")).strip() or default


def check_cancel(should_cancel: Optional[Callable[[], bool]], exc_cls: type[Exception]) -> None:
    """Raise ``exc_cls('cancelled')`` if cancellation callback returns True."""
    if should_cancel is not None and should_cancel():
        raise exc_cls("cancelled")


def safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safe to embed inside an HTML ``<script>`` tag."""
    return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")


def cache_get_or_compute(cache: Optional[dict], key: Any, compute_fn: Callable[[], Any]) -> Any:
    """Return cached value for ``key`` when available, otherwise compute and store."""
    if cache is not None and key in cache:
        return cache[key]
    value = compute_fn()
    if cache is not None:
        cache[key] = value
    return value


def _pil_save_bytes(arr_rgb_or_rgba: np.ndarray, mode: str, fmt: str, **kwargs: Any) -> bytes:
    from PIL import Image

    bio = io.BytesIO()
    Image.fromarray(arr_rgb_or_rgba, mode=mode).save(bio, format=fmt, **kwargs)
    return bio.getvalue()


def encode_image_bytes(bgr: np.ndarray, quality: int, image_format: str) -> tuple[bytes | memoryview, str]:
    """Encode a BGR uint8 array to WebP or JPEG bytes with Pillow fallback."""
    q = max(1, min(100, int(quality)))
    fmt = normalize_image_format(image_format)
    if fmt == "webp":
        try:
            ok, buf = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), q])
            if ok and buf is not None and buf.size > 0:
                return memoryview(buf), "image/webp"
        except (cv2.error, OSError, ValueError) as exc:
            _logger.debug("OpenCV WebP encode failed, trying Pillow: %s", exc)
        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return _pil_save_bytes(rgb, "RGB", "WEBP", quality=q), "image/webp"
        except (OSError, ValueError, ImportError) as exc:
            _logger.debug("Pillow WebP encode unavailable, falling back to JPEG: %s", exc)

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok and buf is not None and buf.size > 0:
        return memoryview(buf), "image/jpeg"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return _pil_save_bytes(rgb, "RGB", "JPEG", quality=q), "image/jpeg"


def encode_png_rgba(bgra: np.ndarray) -> bytes:
    """Encode a BGRA uint8 array to lossless PNG bytes with Pillow fallback."""
    ok, buf = cv2.imencode(".png", bgra, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
    if ok and buf is not None and buf.size > 0:
        return buf.tobytes()
    rgba = bgra[:, :, [2, 1, 0, 3]]
    return _pil_save_bytes(rgba, "RGBA", "PNG", compress_level=9)


def try_fast_reduced_jpeg(frame: Any, max_width: int) -> Optional[np.ndarray]:
    """Decode an uncached large JPEG ``SourceFrame`` via libjpeg IDCT scaling."""
    if max_width <= 0:
        return None
    from core.source_frames import SourceFrame

    if not isinstance(frame, SourceFrame) or (
        frame.transforms
        or frame.linear_metadata is not None
        or frame._rgb_tiff_offset is not None
        or frame.scale != 1.0
        or frame.dtype != np.uint8
        or len(frame.shape) < 2
        or os.path.splitext(frame.path)[1].lower() not in JPEG_EXTS
    ):
        return None

    frame.validate_source()
    cached = frame.cached_pixels()
    if cached is not None:
        return cached

    src_h, src_w = int(frame.shape[0]), int(frame.shape[1])
    if src_w >= max_width * 10:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_8, 8
    elif src_w >= max_width * 5:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_4, 4
    elif src_w >= max_width * 2.5:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_2, 2
    else:
        return None

    try:
        raw = np.fromfile(frame.path, dtype=np.uint8)
        decoded = cv2.imdecode(raw, flag) if raw.size > 0 else None
    except (OSError, cv2.error, ValueError) as exc:
        _logger.debug("Reduced JPEG fast decode fell back: %s", exc)
        return None
    if decoded is None or decoded.ndim < 2 or decoded.size == 0:
        return None

    exp_h = max(1, (src_h + factor - 1) // factor)
    exp_w = max(1, (src_w + factor - 1) // factor)
    if abs(decoded.shape[0] - exp_h) > 4 or abs(decoded.shape[1] - exp_w) > 4:
        return None
    return decoded


def atomic_write_text(
    path: str | os.PathLike[str],
    write_fn: Callable[[io.TextIOBase], None],
    *,
    prefix: str,
    suffix: str,
    overwrite: bool = True,
    should_cancel: Optional[Callable[[], bool]] = None,
    cancel_exc: type[Exception] = RuntimeError,
) -> str:
    """Stream UTF-8 text into a staging temp file and atomically replace ``path``."""
    target = os.path.abspath(os.fspath(path))
    if not overwrite and os.path.exists(target):
        raise FileExistsError(f"Output file already exists: {target}")
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)
    check_cancel(should_cancel, cancel_exc)

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=prefix,
            suffix=suffix,
            dir=parent,
            delete=False,
        ) as handle:
            tmp_path = handle.name
            write_fn(handle)
        check_cancel(should_cancel, cancel_exc)
        apply_destination_mode(tmp_path, target)
        os.replace(tmp_path, target)
        tmp_path = None
        return target
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as exc:
                _logger.debug("Cleanup of temp HTML export file failed: %s", exc)


COMMON_VIEWER_CSS = (
    '*{box-sizing:border-box;-webkit-tap-highlight-color:transparent;}'
    'html,body{margin:0;padding:0;height:100%;background:var(--bg);color:var(--text);'
    'font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;'
    '-webkit-font-smoothing:antialiased;}'
    'input[type="range"]{accent-color:var(--accent);cursor:pointer;}'
)


COMMON_VIEWER_JS = r"""
function clampVal(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
function createViewerI18n(data, onApply) {
  var curLang = (data.i18n && data.i18n[data.lang]) ? data.lang : "en";
  function t(k) {
    return (data.i18n && data.i18n[curLang] && data.i18n[curLang][k]) || (data.i18n && data.i18n.en && data.i18n.en[k]) || k;
  }
  function applyLang(lang) {
    curLang = (data.i18n && data.i18n[lang]) ? lang : "en";
    document.documentElement.setAttribute("lang", curLang);
    var sel = document.getElementById("selLang");
    if (sel && sel.value !== curLang) sel.value = curLang;
    document.querySelectorAll("[data-i18n]").forEach(function(el) { el.textContent = t(el.getAttribute("data-i18n")); });
    document.querySelectorAll("[data-i18n-title]").forEach(function(el) { el.title = t(el.getAttribute("data-i18n-title")); });
    document.querySelectorAll("[data-i18n-aria]").forEach(function(el) { el.setAttribute("aria-label", t(el.getAttribute("data-i18n-aria"))); });
    if (onApply) onApply(curLang);
  }
  function initLangSelect() {
    var sel = document.getElementById("selLang");
    if (!sel) return;
    var names = data.langNames || { en: "English" };
    Object.keys(names).forEach(function(code) {
      if (!data.i18n || !data.i18n[code]) return;
      var opt = document.createElement("option");
      opt.value = code;
      opt.textContent = names[code];
      sel.appendChild(opt);
    });
    sel.addEventListener("change", function() { applyLang(sel.value); });
  }
  return { t: t, applyLang: applyLang, initLangSelect: initLangSelect, getLang: function() { return curLang; } };
}
"""
