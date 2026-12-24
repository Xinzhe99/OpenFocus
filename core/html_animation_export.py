"""Self-contained single-file HTML5 interactive focus-stack animation exporter.

Produces a standalone offline ``.html`` viewer with zero external CDN or network
dependencies. Frames are decoded, resized, and WebP/JPEG base64-encoded in
parallel across CPU threads (preserving exact frame order and using fast IDCT
scaled JPEG decoding for large ``SourceFrame`` inputs).
"""
from __future__ import annotations

import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import html
import io
from itertools import chain
import os
import threading
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from core._html_export_common import (
    COMMON_VIEWER_CSS,
    COMMON_VIEWER_JS,
    atomic_write_text,
    cache_get_or_compute,
    check_cancel,
    encode_image_bytes,
    normalize_choice,
    normalize_image_format,
    normalize_max_width,
    normalize_title,
    safe_json_for_script as _safe_json_for_script,
    try_fast_reduced_jpeg as _try_fast_reduced_jpeg,
)
from core.html_viewer_i18n import HTML_ANIM_VIEWER_I18N, VIEWER_LANG_NAMES, normalize_viewer_lang


class HtmlAnimationExportCancelled(Exception):
    """Raised when an HTML focus-stack animation export is cancelled."""


@dataclass(frozen=True)
class HtmlAnimationOptions:
    """Configuration for generating an interactive HTML5 focus-stack viewer."""

    max_width: int = 1280
    quality: int = 85
    image_format: str = "webp"
    fps: float = 10.0
    ping_pong: bool = True
    autoplay: bool = False
    include_fused_frame: bool = False
    title: str = "OpenFocus Interactive Focus Stack"
    show_footer: bool = True
    theme: str = "auto"
    language: str = "en"
    frame_range: tuple[int, int] | None = None

    def normalized(self) -> "HtmlAnimationOptions":
        return HtmlAnimationOptions(
            max_width=normalize_max_width(self.max_width),
            quality=max(1, min(100, int(self.quality))),
            image_format=normalize_image_format(self.image_format),
            fps=max(1.0, min(60.0, float(self.fps))),
            ping_pong=bool(self.ping_pong),
            autoplay=bool(self.autoplay),
            include_fused_frame=bool(self.include_fused_frame),
            title=normalize_title(self.title, "OpenFocus Interactive Focus Stack"),
            show_footer=bool(self.show_footer),
            theme=normalize_choice(self.theme, ("auto", "dark", "light"), "auto"),
            language=normalize_viewer_lang(self.language),
            frame_range=self.frame_range,
        )


def _to_bgr_uint8(
    frame,
    *,
    max_width: int = 0,
    linear_dng_metadata=None,
    should_cancel: Optional[Callable[[], bool]] = None,
    annotations: Optional[dict] = None,
    source_index: int = 0,
    label_lock: Optional[threading.Lock] = None,
) -> np.ndarray:
    """Resolve a frame or ndarray into a contiguous 3-channel BGR uint8 array."""
    ann = annotations or {}
    label_mgr = ann.get("label_manager")
    scale_cfg = ann.get("scale_cfg")
    wm_cfg = ann.get("watermark_cfg")
    has_annotations = bool(label_mgr is not None or scale_cfg or wm_cfg)
    img = None if has_annotations else _try_fast_reduced_jpeg(frame, max_width)
    if img is None:
        from core.source_frames import resolve_frame

        img = resolve_frame(frame, should_cancel=should_cancel)
    if img is None:
        raise ValueError("Frame image is None")
    arr = np.asarray(img)
    if arr.ndim < 2 or arr.size == 0:
        raise ValueError("Frame image must be a non-empty 2D or 3D array")
    if linear_dng_metadata is not None and arr.dtype == np.uint16 and arr.ndim == 3 and arr.shape[2] == 3:
        from utils.linear_dng import develop_linear

        arr = develop_linear(arr, linear_dng_metadata)
    if label_mgr is not None:
        target = ann.get("target_type", "registered")
        output_id = ann.get("output_id")
        if label_lock is not None:
            with label_lock:
                arr = (label_mgr.prepare_bgr_image(target, arr, source_index, output_id=output_id)
                       if output_id is not None else label_mgr.prepare_bgr_image(target, arr, source_index))
        else:
            arr = (label_mgr.prepare_bgr_image(target, arr, source_index, output_id=output_id)
                   if output_id is not None else label_mgr.prepare_bgr_image(target, arr, source_index))
    if scale_cfg:
        from utils import scalebar

        arr = scalebar.burn(arr, scale_cfg, strict=True)
    if wm_cfg:
        from utils import watermark

        wm_ctx = ann.get("watermark_context")
        exif, value = wm_ctx(source_index) if callable(wm_ctx) else (ann.get("watermark_exif"), 1)
        try:
            arr = watermark.burn(arr, wm_cfg, exif_meta=exif, value=value, should_cancel=should_cancel)
        except watermark.WatermarkCancelled as exc:
            raise HtmlAnimationExportCancelled() from exc
    if arr.dtype != np.uint8:
        from utils.image_utils import to_display_uint8

        arr = to_display_uint8(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.shape[2] == 1:
        arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(arr)


def _resize_for_web(image_bgr: np.ndarray, max_width: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    if max_width > 0 and w > max_width:
        new_h = max(1, int(round(h * (max_width / float(w)))))
        return cv2.resize(image_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)
    return image_bgr


def encode_frame_data_uri(
    frame,
    *,
    max_width: int = 1280,
    quality: int = 85,
    image_format: str = "webp",
    linear_dng_metadata=None,
    should_cancel: Optional[Callable[[], bool]] = None,
    annotations: Optional[dict] = None,
    source_index: int = 0,
    label_lock: Optional[threading.Lock] = None,
) -> tuple[str, int, int]:
    """Encode a single BGR/grayscale/16-bit frame into a base64 data URI."""
    encoded, mime, w, h = _encode_frame(
        frame, max_width, quality, image_format, linear_dng_metadata, should_cancel,
        annotations=annotations, source_index=source_index, label_lock=label_lock,
    )
    return f"data:{mime};base64,{base64.b64encode(encoded).decode('ascii')}", w, h


def _encode_frame(
    frame, max_width, quality, image_format, linear_dng_metadata, should_cancel,
    *, annotations=None, source_index: int = 0, label_lock=None,
):
    max_w = int(max_width)
    bgr = _resize_for_web(
        _to_bgr_uint8(
            frame, max_width=max_w, linear_dng_metadata=linear_dng_metadata, should_cancel=should_cancel,
            annotations=annotations, source_index=source_index, label_lock=label_lock,
        ),
        max_w,
    )
    h, w = bgr.shape[:2]
    encoded_bytes, mime = encode_image_bytes(bgr, quality, image_format)
    return encoded_bytes, mime, w, h


def _default_html_workers(task_count: int, max_workers: Optional[int] = None) -> int:
    if max_workers is not None:
        return max(1, min(int(max_workers), task_count))
    return max(1, min(16, os.cpu_count() or 4, task_count))


_UNSET_FUSED_METADATA = object()


def build_html_animation(
    frames: Sequence,
    *,
    labels: Optional[Sequence[str]] = None,
    fused_image=None,
    options: Optional[HtmlAnimationOptions] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    max_workers: Optional[int] = None,
    linear_dng_metadata=None,
    fused_linear_dng_metadata=_UNSET_FUSED_METADATA,
    annotations: Optional[dict] = None,
    fused_annotations: Optional[dict] = None,
) -> str:
    """Build a self-contained viewer string subject to the available RAM."""
    with io.StringIO() as handle:
        _write_html_animation(
            handle, frames, labels, fused_image, options,
            progress_callback, should_cancel, max_workers, linear_dng_metadata,
            annotations=annotations, fused_annotations=fused_annotations,
            fused_linear_dng_metadata=fused_linear_dng_metadata,
        )
        return handle.getvalue()


def _frame_encoding_bytes(frame, opts, develop):
    from core.source_frames import frame_resolution_bytes

    resolution_bytes = frame_resolution_bytes(frame, metadata_only=True)
    if not hasattr(frame, "shape"):
        frame = np.asarray(frame)
    height, width = frame.shape[:2]
    web_pixels = height * width
    if 0 < opts.max_width < width:
        web_pixels = opts.max_width * max(1, round(height * opts.max_width / width))
    develop_bytes = 0
    if develop and frame.dtype == np.uint16 and frame.ndim == 3 and frame.shape[2] == 3:
        from utils.linear_dng import _DEVELOP_STRIP_ROWS

        develop_bytes = frame.nbytes + min(height, _DEVELOP_STRIP_ROWS) * width * 80
    codec_bytes = web_pixels * (64 if opts.image_format == "webp" else 32)
    return 4 * 1024 ** 2 + resolution_bytes + height * width * 8 + codec_bytes + develop_bytes


def _frame_indices(count, opts):
    start, stop = opts.frame_range if opts.frame_range is not None else (0, count)
    if not 0 <= start < stop <= count:
        raise ValueError("HTML export requires a non-empty range within the focus stack.")
    return range(start, stop)


def _label_json(labels, index):
    label = labels[index] if labels is not None and index < len(labels) else None
    return _safe_json_for_script(str(label) if label else f"Plane {index + 1}")


def _settings_json(opts, width, height):
    return _safe_json_for_script({
        "fps": opts.fps,
        "pingPong": opts.ping_pong,
        "autoplay": opts.autoplay,
        "width": width,
        "height": height,
        "theme": opts.theme,
        "lang": opts.language,
        "langNames": VIEWER_LANG_NAMES,
        "i18n": HTML_ANIM_VIEWER_I18N,
    })


def _estimate_frame_identity(frame):
    """Build a lightweight cache key for an animation frame."""
    path = getattr(frame, "path", None)
    if path is not None:
        transforms = tuple(
            tuple(sorted(op.items())) if isinstance(op, dict) else op
            for op in (getattr(frame, "transforms", ()) or ())
        )
        return (
            "source", path, getattr(frame, "page", 0),
            getattr(frame, "scale", 1.0), transforms, getattr(frame, "fingerprint", ()),
        )
    return ("obj", id(frame), getattr(frame, "shape", None), str(getattr(frame, "dtype", "")))


def _estimate_sample_strata(indices: range):
    """Return ``(first, strata)`` where each stratum is ``(count, sample_index)``."""
    first = indices.start
    remaining = len(indices) - 1
    samples = min(remaining, 12)
    strata = []
    for sample in range(samples):
        lo = first + 1 + sample * remaining // samples
        hi = first + 1 + (sample + 1) * remaining // samples
        strata.append((hi - lo, (lo + hi - 1) // 2))
    return first, strata


def _estimate_cache_keys(
    frames, fused_image, opts: HtmlAnimationOptions, linear_dng_metadata,
    fused_linear_dng_metadata=_UNSET_FUSED_METADATA,
):
    indices = _frame_indices(len(frames), opts)
    first, strata = _estimate_sample_strata(indices)
    sample_ids = tuple(_estimate_frame_identity(frames[idx]) for idx in (first, *(idx for _, idx in strata)))
    linear_key = id(linear_dng_metadata) if linear_dng_metadata is not None else None
    fused_meta = linear_dng_metadata if fused_linear_dng_metadata is _UNSET_FUSED_METADATA else fused_linear_dng_metadata
    fused_linear_key = id(fused_meta) if fused_meta is not None else None
    frames_key = (
        "frames", sample_ids, indices.start, indices.stop,
        opts.max_width, opts.image_format, opts.quality, linear_key,
    )
    fused_key = (
        ("fused", _estimate_frame_identity(fused_image), opts.max_width, opts.image_format, opts.quality, fused_linear_key)
        if opts.include_fused_frame and fused_image is not None
        else None
    )
    return indices, first, strata, frames_key, fused_key


def has_cached_html_animation_estimate(
    frames, *, fused_image=None, options=None, linear_dng_metadata=None,
    fused_linear_dng_metadata=_UNSET_FUSED_METADATA, cache=None,
) -> bool:
    """Return True when all encoded-frame bytes for *options* are already cached."""
    if cache is None or not frames:
        return False
    opts = (options or HtmlAnimationOptions()).normalized()
    _, _, _, frames_key, fused_key = _estimate_cache_keys(
        frames, fused_image, opts, linear_dng_metadata, fused_linear_dng_metadata,
    )
    return frames_key in cache and (fused_key is None or fused_key in cache)


def estimate_html_animation_size(
    frames, *, labels=None, fused_image=None, options=None,
    should_cancel=None, linear_dng_metadata=None,
    fused_linear_dng_metadata=_UNSET_FUSED_METADATA, cache=None,
) -> int:
    """Estimate UTF-8 output size with at most 13 focus frames and one comparison frame."""
    from core.resource_policy import probe_memory, require_memory
    from core.source_frames import without_source_cache_growth

    opts = (options or HtmlAnimationOptions()).normalized()
    fused_meta = linear_dng_metadata if fused_linear_dng_metadata is _UNSET_FUSED_METADATA else fused_linear_dng_metadata
    indices, first, strata, frames_key, fused_key = _estimate_cache_keys(
        frames, fused_image, opts, linear_dng_metadata, fused_meta,
    )
    include_fused = fused_key is not None
    snapshot = None

    def measure(frame, meta=linear_dng_metadata):
        nonlocal snapshot
        check_cancel(should_cancel, HtmlAnimationExportCancelled)
        if snapshot is None:
            snapshot = probe_memory()
        require_memory(_frame_encoding_bytes(frame, opts, meta is not None), snapshot)
        with without_source_cache_growth():
            encoded, mime, width, height = _encode_frame(
                frame, opts.max_width, opts.quality, opts.image_format, meta, should_cancel,
            )
        return len(f"data:{mime};base64,") + 4 * ((len(encoded) + 2) // 3), width, height

    def compute_frames():
        total, w, h = measure(frames[first])
        for weight, index in strata:
            total += weight * measure(frames[index])[0]
        return total, w, h

    encoded_frames_size, width, height = cache_get_or_compute(cache, frames_key, compute_frames)
    size = encoded_frames_size + len(_label_json(labels, first))
    size += sum(weight * len(_label_json(labels, index)) for weight, index in strata)

    prefix, suffix = _animation_template(opts, len(indices), width, height, include_fused)
    size += len(prefix.encode("utf-8")) + len(suffix.encode("utf-8"))
    size += len('{"frames":[') + len(indices) * len('{"src":"","label":}') + (len(indices) - 1)
    if include_fused:
        uri_size = cache_get_or_compute(cache, fused_key, lambda: measure(fused_image, fused_meta)[0])
        size += len('],"fused":{"src":""}') + uri_size
    else:
        size += len('],"fused":null')
    return size + len(_settings_json(opts, width, height))


def _ordered_encodings(frames, encode, workers, check_cancel_fn):
    if workers == 1:
        for frame in frames:
            check_cancel_fn()
            yield encode(frame)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        try:
            for frame in frames:
                check_cancel_fn()
                pending.append(pool.submit(encode, frame))
                if len(pending) == workers:
                    yield pending.popleft().result()
            while pending:
                check_cancel_fn()
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def _write_html_animation(
    handle, frames, labels, fused_image, options, progress_callback,
    should_cancel, max_workers, linear_dng_metadata,
    *, annotations=None, fused_annotations=None, fused_linear_dng_metadata=_UNSET_FUSED_METADATA,
):
    from core.resource_policy import probe_memory, require_memory
    from core.source_frames import without_source_cache_growth

    def cancel_guard():
        check_cancel(should_cancel, HtmlAnimationExportCancelled)

    if frames is not None and not hasattr(frames, "__len__"):
        frames = tuple(frames)
    cancel_guard()
    opts = (options or HtmlAnimationOptions()).normalized()
    indices = _frame_indices(len(frames) if frames is not None else 0, opts)
    n_frames = len(indices)
    fused_meta = linear_dng_metadata if fused_linear_dng_metadata is _UNSET_FUSED_METADATA else fused_linear_dng_metadata

    def selected_frames():
        return (frames[index] for index in indices) if opts.frame_range is not None else iter(frames)

    extras = (fused_image,) if opts.include_fused_frame and fused_image is not None else ()
    total_steps = n_frames + len(extras)
    per_frame_bytes = 0
    for frame in selected_frames():
        cancel_guard()
        per_frame_bytes = max(per_frame_bytes, _frame_encoding_bytes(frame, opts, linear_dng_metadata is not None))
    for frame in extras:
        cancel_guard()
        per_frame_bytes = max(per_frame_bytes, _frame_encoding_bytes(frame, opts, fused_meta is not None))
    snapshot = probe_memory()
    budget = require_memory(per_frame_bytes, snapshot)
    workers = min(_default_html_workers(total_steps, max_workers), max(1, budget // per_frame_bytes))

    write = handle.write
    if isinstance(handle, io.StringIO):
        def write(text):
            require_memory(workers * per_frame_bytes + 8 * (handle.tell() + len(text)), snapshot)
            handle.write(text)

    label_lock = threading.Lock()
    work_items = chain(
        ((frames[idx], idx, annotations, linear_dng_metadata) for idx in indices),
        ((fused_image, 0, fused_annotations, fused_meta),) if extras else (),
    )

    def encode(item):
        frame, src_idx, item_ann, item_meta = item
        cancel_guard()
        with without_source_cache_growth():
            return encode_frame_data_uri(
                frame, max_width=opts.max_width, quality=opts.quality,
                image_format=opts.image_format, linear_dng_metadata=item_meta,
                should_cancel=should_cancel, annotations=item_ann,
                source_index=src_idx, label_lock=label_lock,
            )

    with closing(_ordered_encodings(work_items, encode, workers, cancel_guard)) as encodings:
        for index, (uri, frame_width, frame_height) in enumerate(encodings):
            cancel_guard()
            if index == 0:
                width, height = frame_width, frame_height
                prefix, suffix = _animation_template(opts, n_frames, width, height, bool(extras))
                write(prefix)
                write('{"frames":[')
            if index == n_frames:
                write(f'],"fused":{{"src":"{uri}"}}')
            else:
                if index:
                    write(",")
                write(f'{{"src":"{uri}","label":{_label_json(labels, indices[index])}}}')
            del uri
            if progress_callback is not None:
                progress_callback(index + 1, total_steps)
    cancel_guard()
    if not extras:
        write('],"fused":null')
    write("," + _settings_json(opts, width, height)[1:])
    write(suffix)


_LIGHT_VARS = (
    '--bg:#f5f6f8;--surface:#fff;--surface-hover:#f3f4f6;--border:#e5e7eb;--text:#111827;'
    '--muted:#6b7280;--accent:#2563eb;--accent-soft:#eff6ff;--canvas:#edeff2;'
    '--badge-bg:rgba(255,255,255,.86);--shadow:0 8px 24px rgba(17,24,39,.08);'
)
_ANIM_CSS = (
    ':root{--bg:#0f1115;--surface:#161a20;--surface-hover:#1e232b;--border:#262c35;'
    '--text:#e6e9ef;--muted:#9aa4b2;--accent:#4c8dff;--accent-soft:#16243d;--canvas:#0b0d10;'
    '--badge-bg:rgba(15,17,21,.76);--shadow:0 8px 28px rgba(0,0,0,.28);}'
    f'@media (prefers-color-scheme:light){{html[data-theme="auto"]{{{_LIGHT_VARS}}}}}'
    f'html[data-theme="light"]{{{_LIGHT_VARS}}}'
    + COMMON_VIEWER_CSS
    + '.app{min-height:100%;display:flex;flex-direction:column;max-width:1440px;margin:0 auto;padding:16px;gap:12px;}'
    '.header,.toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;}'
    '.toolbar{gap:8px;}.title{margin:0;font-size:1.05rem;font-weight:600;letter-spacing:-.01em;}'
    '.header-meta,.btn-group{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:.85rem;}'
    '.btn-group{gap:6px;flex-wrap:wrap;}'
    '.stage-wrap{position:relative;flex:1 1 auto;min-height:280px;display:flex;align-items:center;justify-content:center;'
    'background:var(--canvas);border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);overflow:hidden;cursor:ew-resize;user-select:none;-webkit-user-select:none;touch-action:pan-y;}'
    '.stage-wrap.loupe-on{cursor:crosshair;touch-action:none;}.stage-wrap.dragging{cursor:grabbing;}'
    '.stage-canvas{display:block;max-width:100%;max-height:75vh;width:auto;height:auto;pointer-events:none;}'
    '.hud{transition:opacity .35s ease,transform .35s ease;}.stage-wrap.hud-idle .badge{opacity:.22;}'
    '.stage-wrap.hud-idle .hint-pill{opacity:0;transform:translateY(4px);}.stage-wrap:hover .badge{opacity:1;}'
    '.badge,.hint-pill{position:absolute;background:var(--badge-bg);border:1px solid var(--border);border-radius:999px;backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px);pointer-events:none;}'
    '.badge{top:12px;left:12px;color:var(--text);padding:5px 12px;font-size:.82rem;font-variant-numeric:tabular-nums;}'
    '.hint-pill{bottom:12px;right:12px;color:var(--muted);padding:4px 10px;font-size:.76rem;}'
    '.controls{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px 14px;display:flex;flex-direction:column;gap:10px;}'
    '.scrubber-row{display:flex;align-items:center;gap:10px;}.scrubber{flex:1 1 auto;height:6px;}'
    '.counter{min-width:72px;text-align:right;font-size:.84rem;color:var(--muted);font-variant-numeric:tabular-nums;}'
    '.btn,.select{appearance:none;background:var(--surface);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:6px 12px;font-size:.85rem;cursor:pointer;transition:background .15s,border-color .15s;}'
    '.btn:hover,.select:hover{background:var(--surface-hover);border-color:var(--accent);}.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600;}'
    '.btn.active{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);font-weight:600;}'
    '.footer{display:flex;align-items:center;justify-content:center;gap:8px;flex-wrap:wrap;font-size:.78rem;color:var(--muted);padding-bottom:4px;}'
    '@media (max-width:640px){.app{padding:10px;gap:8px;}.stage-wrap{min-height:220px;border-radius:10px;}'
    '.controls{padding:10px 12px;border-radius:10px;}.btn,.select{padding:6px 9px;font-size:.8rem;}.hint-pill{display:none;}}'
)

_ANIM_JS_BODY = r"""
    var frames = DATA.frames || [], fused = DATA.fused || null, count = frames.length;
    var currentIndex = 0, showingFused = false, playing = false, pingPong = !!DATA.pingPong;
    var direction = 1, fps = Number(DATA.fps) || 10, rafId = 0, paintRaf = 0, lastTick = 0, hudTimer = 0, hintDismissed = false;
    var $ = function(id) { return document.getElementById(id); };
    var stage = $("stage"), canvas = $("viewerCanvas"), badge = $("frameBadge"), counter = $("frameCounter");
    var dragHint = $("dragHint"), scrubber = $("scrubber"), btnPlay = $("btnPlay"), btnMode = $("btnMode");
    var btnFused = $("btnFused"), btnLoupe = $("btnLoupe"), btnLoupeShape = $("btnLoupeShape"), fpsSelect = $("fpsSelect");
    var metaDims = $("metaDims"), selLang = $("selLang");
    var ctx = canvas && canvas.getContext ? canvas.getContext("2d", { alpha: false }) : null;
    var nativeW = Math.max(1, Number(DATA.width) || 1), nativeH = Math.max(1, Number(DATA.height) || 1);

    var LOUPE_MIN_SIZE = 120, LOUPE_MAX_SIZE = 520, LOUPE_MIN_ZOOM = 0.5, LOUPE_MAX_ZOOM = 16.0;
    var loupePinned = false, loupePeek = false, loupeRightDown = false, loupeShape = "square";
    var loupeSize = 280, loupeZoom = 2.0, loupeZoomInitialized = false, loupeHasPos = false;
    var loupeCssX = 0, loupeCssY = 0, lastPointerClientX = null, lastPointerClientY = null;

    var i18n = createViewerI18n(DATA, function() {
      if (metaDims) metaDims.textContent = nativeW + "\u00d7" + nativeH + " \u00b7 " + count + " " + t("framesUnit");
      updateModeButton(); updateLoupeUi(); setPlaying(playing); render();
    });
    var t = i18n.t;

    function isLoupeActive() { return loupePinned || loupePeek; }
    function ensureNativeLoupe(srcImg) {
      if (loupeZoomInitialized || !srcImg || !srcImg.naturalWidth) return;
      var fitScale = ((canvas && (canvas.clientWidth || canvas.width)) || nativeW) / srcImg.naturalWidth;
      loupeZoom = clampVal(loupeZoom, 1.0 / Math.max(1e-6, fitScale), LOUPE_MAX_ZOOM);
      loupeZoomInitialized = true;
    }
    function syncLoupePosition(cx, cy) {
      if (!canvas) return;
      var r = canvas.getBoundingClientRect();
      if (!r || r.width <= 0 || r.height <= 0) return;
      loupeCssX = cx - r.left; loupeCssY = cy - r.top; loupeHasPos = true;
    }
    function updateLoupeUi() {
      var active = isLoupeActive();
      stage.classList.toggle("loupe-on", active);
      if (btnLoupe) { btnLoupe.classList.toggle("active", loupePinned); btnLoupe.setAttribute("aria-pressed", loupePinned ? "true" : "false"); }
      if (btnLoupeShape) { btnLoupeShape.hidden = !loupePinned; btnLoupeShape.textContent = t(loupeShape === "circle" ? "loupeCircle" : "loupeSquare"); }
      if (dragHint) dragHint.textContent = t(active ? "hintLoupe" : "hintDefault");
    }
    function setLoupePinned(next) {
      loupePinned = !!next;
      if (loupePinned && !loupeHasPos && canvas) {
        var r = canvas.getBoundingClientRect();
        loupeCssX = (r.width || canvas.width) * 0.5; loupeCssY = (r.height || canvas.height) * 0.5; loupeHasPos = true;
      }
      updateLoupeUi(); schedulePaint();
    }
    function resizeCanvas() {
      if (!canvas) return;
      var dpr = Math.min(2, window.devicePixelRatio || 1), rect = stage.getBoundingClientRect();
      var availW = Math.max(1, rect.width || nativeW), availH = Math.max(1, Math.min(window.innerHeight * 0.75, rect.height || nativeH));
      var scale = Math.min(availW / nativeW, availH / nativeH, 1.0);
      var cssW = Math.max(1, Math.round(nativeW * scale)), cssH = Math.max(1, Math.round(nativeH * scale));
      canvas.style.width = cssW + "px"; canvas.style.height = cssH + "px";
      var tw = Math.min(nativeW, Math.max(1, Math.round(cssW * dpr))), th = Math.min(nativeH, Math.max(1, Math.round(cssH * dpr)));
      if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
      schedulePaint();
    }
    function wakeHud() {
      stage.classList.remove("hud-idle");
      if (hudTimer) window.clearTimeout(hudTimer);
      hudTimer = window.setTimeout(function() { stage.classList.add("hud-idle"); }, 2400);
    }

    var decodedImages = new Array(count), fusedImage = null;
    function loadImage(src, onReady) {
      var el = new Image();
      el.decoding = "async";
      el.onload = function() { onReady(el); };
      el.src = src;
      if (el.complete && el.naturalWidth > 0) onReady(el);
      return el;
    }
    for (var i = 0; i < count; i++) {
      (function(idx) {
        decodedImages[idx] = loadImage(frames[idx].src, function() { if (idx === currentIndex && !showingFused) schedulePaint(); });
      })(i);
    }
    if (fused) fusedImage = loadImage(fused.src, function() { if (showingFused) schedulePaint(); });

    function traceLoupePath(x, y, size) {
      ctx.beginPath();
      if (loupeShape === "circle") ctx.arc(x + size * 0.5, y + size * 0.5, size * 0.5, 0, Math.PI * 2);
      else ctx.rect(x, y, size, size);
    }
    function drawLoupe(srcImg) {
      if (!ctx || !srcImg || !srcImg.complete || !srcImg.naturalWidth || !isLoupeActive() || !loupeHasPos) return;
      var dispW = Math.max(1, canvas.clientWidth || canvas.width), dispH = Math.max(1, canvas.clientHeight || canvas.height);
      var dpr = canvas.width / dispW, lensCss = Math.min(loupeSize, Math.max(96, Math.min(dispW, dispH) * 0.92));
      if (loupeCssX < -lensCss * 0.35 || loupeCssY < -lensCss * 0.35 || loupeCssX > dispW + lensCss * 0.35 || loupeCssY > dispH + lensCss * 0.35) return;
      ensureNativeLoupe(srcImg);

      var natW = srcImg.naturalWidth, natH = srcImg.naturalHeight, fitScale = dispW / natW;
      var patchSrc = lensCss / (loupeZoom * fitScale);
      var sx = (loupeCssX / dispW) * natW - patchSrc * 0.5, sy = (loupeCssY / dispH) * natH - patchSrc * 0.5;
      var lensPx = lensCss * dpr, tx = loupeCssX * dpr - lensPx * 0.5, ty = loupeCssY * dpr - lensPx * 0.5;
      var deviceScale = lensPx / Math.max(1e-6, patchSrc);

      ctx.save();
      traceLoupePath(tx, ty, lensPx);
      ctx.clip();
      ctx.fillStyle = "#181818"; ctx.fillRect(tx, ty, lensPx, lensPx);

      var cx0 = Math.max(0, sx), cy0 = Math.max(0, sy), cx1 = Math.min(natW, sx + patchSrc), cy1 = Math.min(natH, sy + patchSrc);
      if (cx1 > cx0 && cy1 > cy0) {
        ctx.imageSmoothingEnabled = deviceScale < 1.0;
        if (ctx.imageSmoothingEnabled) ctx.imageSmoothingQuality = "high";
        ctx.drawImage(srcImg, cx0, cy0, cx1 - cx0, cy1 - cy0, tx + (cx0 - sx) * deviceScale, ty + (cy0 - sy) * deviceScale, (cx1 - cx0) * deviceScale, (cy1 - cy0) * deviceScale);
      }

      var mx = loupeCssX * dpr, my = loupeCssY * dpr, arm = 6 * dpr;
      ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.lineWidth = Math.max(1, dpr);
      ctx.beginPath(); ctx.moveTo(mx - arm, my); ctx.lineTo(mx + arm, my); ctx.moveTo(mx, my - arm); ctx.lineTo(mx, my + arm); ctx.stroke();

      var caption = Math.round(deviceScale * 100) + "% (" + loupeZoom.toFixed(1) + "\u00d7)";
      ctx.font = "600 " + Math.round(11 * dpr) + "px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      var pillW = ctx.measureText(caption).width + 16 * dpr, pillH = 20 * dpr;
      var pillX = tx + (lensPx - pillW) * 0.5, pillY = ty + lensPx - pillH - 6 * dpr;
      ctx.fillStyle = "rgba(18,20,26,0.84)";
      if (ctx.roundRect) { ctx.beginPath(); ctx.roundRect(pillX, pillY, pillW, pillH, 999); ctx.fill(); }
      else ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = "#fff"; ctx.fillText(caption, pillX + pillW * 0.5, pillY + pillH * 0.52);
      ctx.restore();

      ctx.save();
      traceLoupePath(tx + dpr * 0.5, ty + dpr * 0.5, lensPx - dpr);
      ctx.strokeStyle = "rgba(0,0,0,0.45)"; ctx.lineWidth = 3 * dpr; ctx.stroke();
      ctx.strokeStyle = "rgba(255,255,255,0.92)"; ctx.lineWidth = 1.75 * dpr; ctx.stroke();
      ctx.restore();
    }
    function drawCurrentFrame() {
      paintRaf = 0;
      if (!ctx || count === 0) return;
      var srcImg = (showingFused && fusedImage) ? fusedImage : decodedImages[currentIndex];
      if (!srcImg || !srcImg.complete || srcImg.naturalWidth === 0) return;
      ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
      ctx.drawImage(srcImg, 0, 0, canvas.width, canvas.height);
      drawLoupe(srcImg);
    }
    function schedulePaint() { if (!paintRaf) paintRaf = window.requestAnimationFrame(drawCurrentFrame); }
    function render() {
      if (count === 0) return;
      if (showingFused && fused) {
        badge.textContent = fused.label || t("showFused"); counter.textContent = t("fusedBadge");
      } else {
        var lbl = frames[currentIndex].label ? (" \u00b7 " + frames[currentIndex].label) : "";
        badge.textContent = (currentIndex + 1) + " / " + count + lbl; counter.textContent = (currentIndex + 1) + " / " + count;
      }
      scrubber.value = String(currentIndex);
      if (btnFused) {
        btnFused.classList.toggle("active", showingFused); btnFused.setAttribute("aria-pressed", showingFused ? "true" : "false");
        btnFused.textContent = t(showingFused ? "showStack" : "showFused");
      }
      schedulePaint();
    }
    function setIndex(idx) { showingFused = false; currentIndex = count <= 1 ? 0 : clampVal(idx, 0, count - 1); render(); }
    function stepFrame(delta) {
      if (count <= 1) return;
      showingFused = false; currentIndex = (currentIndex + delta + count) % count; render();
    }
    function advancePlayback() {
      if (count <= 1) return;
      if (pingPong) {
        var next = currentIndex + direction;
        if (next >= count) { direction = -1; next = Math.max(0, count - 2); }
        else if (next < 0) { direction = 1; next = Math.min(count - 1, 1); }
        currentIndex = next;
      } else currentIndex = (currentIndex + 1) % count;
      render();
    }
    function tick(ts) {
      if (!playing) return;
      var interval = 1000 / Math.max(1, fps);
      if (!lastTick) lastTick = ts;
      if (ts - lastTick >= interval) { lastTick = ts - ((ts - lastTick) % interval); advancePlayback(); }
      rafId = window.requestAnimationFrame(tick);
    }
    function setPlaying(state) {
      playing = !!state && count > 1;
      btnPlay.textContent = t(playing ? "pause" : "play");
      if (playing) { showingFused = false; lastTick = 0; if (!rafId) rafId = window.requestAnimationFrame(tick); }
      else if (rafId) { window.cancelAnimationFrame(rafId); rafId = 0; }
    }
    function updateModeButton() { btnMode.textContent = t(pingPong ? "modePingPong" : "modeLoop"); btnMode.classList.toggle("active", pingPong); }

    function stopAnd(fn) { wakeHud(); setPlaying(false); fn(); }
    [
      [btnPlay, function() { wakeHud(); setPlaying(!playing); }],
      [$("btnPrev"), function() { stopAnd(function() { stepFrame(-1); }); }],
      [$("btnNext"), function() { stopAnd(function() { stepFrame(1); }); }],
      [btnMode, function() { pingPong = !pingPong; updateModeButton(); }],
      [btnFused, function() { stopAnd(function() { showingFused = !showingFused; render(); }); }],
      [$("btnTheme"), function() {
        var root = document.documentElement, cur = root.getAttribute("data-theme") || "auto";
        var isLight = cur === "light" || (cur === "auto" && window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches);
        root.setAttribute("data-theme", isLight ? "dark" : "light");
      }],
      [btnLoupe, function() { wakeHud(); setLoupePinned(!loupePinned); }],
      [btnLoupeShape, function() { wakeHud(); loupeShape = loupeShape === "square" ? "circle" : "square"; updateLoupeUi(); schedulePaint(); }],
    ].forEach(function(pair) { if (pair[0]) pair[0].addEventListener("click", pair[1]); });
    fpsSelect.addEventListener("change", function() { fps = clampVal(Number(fpsSelect.value) || 10, 1, 60); });
    scrubber.addEventListener("input", function() { stopAnd(function() { setIndex(Number(scrubber.value)); }); });

    var wheelAccum = 0;
    stage.addEventListener("wheel", function(e) {
      var active = isLoupeActive();
      if (!active && (e.ctrlKey || e.metaKey)) return;
      e.preventDefault(); wakeHud(); syncLoupePosition(e.clientX, e.clientY);
      var dy = Math.abs(e.deltaY) >= Math.abs(e.deltaX) ? e.deltaY : e.deltaX;
      if (active && !e.shiftKey) {
        var norm = clampVal(e.deltaMode === 1 ? dy / 3.0 : dy / 120.0, -4.0, 4.0);
        if (norm === 0) return;
        if (e.ctrlKey || e.metaKey) loupeSize = clampVal(loupeSize * Math.pow(1.1, -norm), LOUPE_MIN_SIZE, LOUPE_MAX_SIZE);
        else loupeZoom = clampVal(loupeZoom * Math.pow(1.2, -norm), LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM);
        schedulePaint(); return;
      }
      if (count <= 1) return;
      setPlaying(false);
      var threshold = e.deltaMode === 1 ? 1 : 28;
      wheelAccum += dy;
      var steps = Math.trunc(wheelAccum / threshold);
      if (steps !== 0) { wheelAccum -= steps * threshold; setIndex(currentIndex + (steps > 0 ? 1 : -1) * Math.min(Math.abs(steps), 4)); }
    }, { passive: false });

    var dragging = false, dragStartX = 0, dragStartY = 0, dragStartIndex = 0, touchAxis = null;
    function beginDrag(cx, cy) {
      if (count <= 1) return;
      dragging = true; dragStartX = cx; dragStartY = cy || 0; dragStartIndex = currentIndex; touchAxis = null;
      setPlaying(false); stage.classList.add("dragging"); wakeHud();
      if (!hintDismissed && dragHint) { hintDismissed = true; dragHint.style.opacity = "0"; }
    }
    function moveDrag(cx) {
      if (!dragging || count <= 1) return;
      var span = Math.max(120, stage.getBoundingClientRect().width * 0.72);
      setIndex(dragStartIndex + Math.round(((cx - dragStartX) / span) * (count - 1))); wakeHud();
    }
    function endDrag() { if (!dragging) return; dragging = false; touchAxis = null; stage.classList.remove("dragging"); }

    stage.addEventListener("contextmenu", function(e) { if (isLoupeActive() || loupeRightDown) e.preventDefault(); });
    stage.addEventListener("pointerdown", function(e) {
      if (e.pointerType === "touch") return;
      lastPointerClientX = e.clientX; lastPointerClientY = e.clientY; syncLoupePosition(e.clientX, e.clientY);
      if (e.button === 2) {
        e.preventDefault(); loupeRightDown = true; loupePeek = true; updateLoupeUi(); wakeHud(); schedulePaint();
        if (stage.setPointerCapture) try { stage.setPointerCapture(e.pointerId); } catch (_e) {}
        return;
      }
      if (loupePinned) { wakeHud(); schedulePaint(); return; }
      if (e.button !== 0 && e.pointerType === "mouse") return;
      beginDrag(e.clientX, e.clientY);
      if (stage.setPointerCapture) try { stage.setPointerCapture(e.pointerId); } catch (_e) {}
    });
    stage.addEventListener("pointermove", function(e) {
      if (e.pointerType === "touch") return;
      wakeHud(); lastPointerClientX = e.clientX; lastPointerClientY = e.clientY;
      if (isLoupeActive()) { syncLoupePosition(e.clientX, e.clientY); schedulePaint(); }
      if (dragging) moveDrag(e.clientX);
    });
    function endPointer(e) {
      if (e && e.button === 2 && loupeRightDown) { loupeRightDown = false; loupePeek = !!e.altKey; updateLoupeUi(); schedulePaint(); }
      endDrag();
    }
    stage.addEventListener("pointerup", endPointer);
    stage.addEventListener("pointercancel", endPointer);
    stage.addEventListener("pointerleave", function() {
      lastPointerClientX = lastPointerClientY = null; loupeHasPos = false;
      if (loupePeek && !loupeRightDown) { loupePeek = false; updateLoupeUi(); }
      if (isLoupeActive() || loupeRightDown) schedulePaint();
    });

    stage.addEventListener("touchstart", function(e) {
      if (!e.touches || e.touches.length !== 1) return;
      if (loupePinned) { syncLoupePosition(e.touches[0].clientX, e.touches[0].clientY); wakeHud(); schedulePaint(); return; }
      beginDrag(e.touches[0].clientX, e.touches[0].clientY);
    }, { passive: true });
    stage.addEventListener("touchmove", function(e) {
      if (!e.touches || e.touches.length !== 1) return;
      var tx = e.touches[0].clientX, ty = e.touches[0].clientY;
      if (loupePinned) { e.preventDefault(); syncLoupePosition(tx, ty); wakeHud(); schedulePaint(); return; }
      if (!dragging) return;
      if (touchAxis === null && (Math.abs(tx - dragStartX) > 6 || Math.abs(ty - dragStartY) > 6)) {
        touchAxis = Math.abs(tx - dragStartX) >= Math.abs(ty - dragStartY) ? "x" : "y";
      }
      if (touchAxis === "x") { e.preventDefault(); moveDrag(tx); }
      else if (touchAxis === "y") endDrag();
    }, { passive: false });
    stage.addEventListener("touchend", endDrag, { passive: true });
    stage.addEventListener("touchcancel", endDrag, { passive: true });

    window.addEventListener("keydown", function(e) {
      var tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
      if (tag === "select" || tag === "input" || tag === "textarea") return;
      var k = e.key.toLowerCase();
      if (e.key === "Alt" && !loupePeek) {
        if (lastPointerClientX !== null && lastPointerClientY !== null) {
          syncLoupePosition(lastPointerClientX, lastPointerClientY); loupePeek = true; updateLoupeUi(); schedulePaint();
        }
        return;
      }
      if (k === "m") { e.preventDefault(); wakeHud(); setLoupePinned(!loupePinned); }
      else if (k === "l") { e.preventDefault(); loupeShape = loupeShape === "square" ? "circle" : "square"; updateLoupeUi(); schedulePaint(); }
      else if (e.key === "Escape" && (loupePinned || loupePeek)) {
        e.preventDefault(); loupePinned = loupePeek = loupeRightDown = false; updateLoupeUi(); schedulePaint();
      } else if (isLoupeActive() && (e.key === "[" || e.key === "]")) {
        e.preventDefault(); loupeSize = clampVal(loupeSize * (e.key === "]" ? 1.1 : 1 / 1.1), LOUPE_MIN_SIZE, LOUPE_MAX_SIZE); schedulePaint();
      } else if (isLoupeActive() && (e.key === "+" || e.key === "=" || e.key === "-" || e.key === "_")) {
        e.preventDefault(); loupeZoom = clampVal(loupeZoom * ((e.key === "+" || e.key === "=") ? 1.2 : 1 / 1.2), LOUPE_MIN_ZOOM, LOUPE_MAX_ZOOM); schedulePaint();
      } else if (e.key === "ArrowLeft") { e.preventDefault(); wakeHud(); setPlaying(false); stepFrame(-1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); wakeHud(); setPlaying(false); stepFrame(1); }
      else if (e.key === " " || e.code === "Space") { e.preventDefault(); wakeHud(); setPlaying(!playing); }
      else if (e.key === "Home") { e.preventDefault(); wakeHud(); setPlaying(false); setIndex(0); }
      else if (e.key === "End") { e.preventDefault(); wakeHud(); setPlaying(false); setIndex(count - 1); }
      else if (k === "f" && fused) { e.preventDefault(); wakeHud(); setPlaying(false); showingFused = !showingFused; render(); }
    });
    window.addEventListener("keyup", function(e) {
      if (e.key === "Alt" && loupePeek && !loupeRightDown) { loupePeek = false; updateLoupeUi(); schedulePaint(); }
    });
    window.addEventListener("resize", resizeCanvas);
    if (window.ResizeObserver) try { new window.ResizeObserver(resizeCanvas).observe(stage); } catch (_e) {}

    i18n.initLangSelect();
    i18n.applyLang(i18n.getLang());
    resizeCanvas();
    wakeHud();
    if (DATA.autoplay && count > 1) setPlaying(true);
  })();
  </script>
</body>
</html>
"""


def _animation_template(opts, n_frames, width, height, include_fused):
    safe_title = html.escape(opts.title)
    strings = HTML_ANIM_VIEWER_I18N[opts.language]
    fps_choices = sorted({4, 8, 10, 15, 24, 30, int(round(opts.fps))})
    fps_options_html = "\n".join(
        f'          <option value="{v}"{" selected" if v == int(round(opts.fps)) else ""}>{v} FPS</option>'
        for v in fps_choices
    )
    fused_btn_html = (
        '        <button id="btnFused" class="btn" type="button" data-i18n="showFused" '
        'data-i18n-title="fusedTitle" title="Compare against final stacked image" '
        'aria-pressed="false">Show Fused</button>\n'
        if include_fused else ""
    )
    footer_html = (
        '    <footer class="footer"><span data-i18n="footer">OpenFocus Interactive Focus Stack</span></footer>\n'
        if opts.show_footer else ""
    )
    prefix = f"""<!DOCTYPE html>
<html lang="{html.escape(opts.language)}" data-theme="{html.escape(opts.theme)}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0, user-scalable=yes">
  <title>{safe_title}</title>
  <style>{_ANIM_CSS}</style>
</head>
<body>
  <main class="app">
    <header class="header">
      <h1 class="title">{safe_title}</h1>
      <div class="header-meta">
        <span id="metaDims">{width}&times;{height} &middot; {n_frames} frames</span>
        <select id="selLang" class="select" aria-label="{html.escape(strings['langTip'])}" data-i18n-aria="langTip" data-i18n-title="langTip"></select>
        <button id="btnTheme" class="btn" type="button" data-i18n="themeBtn" data-i18n-title="themeTitle" title="Toggle light/dark theme">Theme</button>
      </div>
    </header>
    <section id="stage" class="stage-wrap" aria-label="{html.escape(strings['viewerAria'])}" data-i18n-aria="viewerAria">
      <canvas id="viewerCanvas" class="stage-canvas" width="{max(1, width)}" height="{max(1, height)}" aria-label="{html.escape(strings['frameAria'])}" data-i18n-aria="frameAria"></canvas>
      <div id="frameBadge" class="badge hud">1 / {n_frames}</div>
      <div id="dragHint" class="hint-pill hud" data-i18n="hintDefault">&larr; Drag or wheel to focus &middot; M or Right-Click for Loupe &rarr;</div>
    </section>
    <section class="controls" aria-label="{html.escape(strings['controlsAria'])}" data-i18n-aria="controlsAria">
      <div class="scrubber-row">
        <input id="scrubber" class="scrubber" type="range" min="0" max="{n_frames - 1}" value="0" step="1" aria-label="{html.escape(strings['sliderAria'])}" data-i18n-aria="sliderAria">
        <span id="frameCounter" class="counter">1 / {n_frames}</span>
      </div>
      <div class="toolbar">
        <div class="btn-group">
          <button id="btnPrev" class="btn" type="button" data-i18n-title="prevTitle" title="Previous focus plane (Left Arrow)">&larr;</button>
          <button id="btnPlay" class="btn primary" type="button" data-i18n="play" data-i18n-title="playTitle" title="Play / Pause (Space)">Play</button>
          <button id="btnNext" class="btn" type="button" data-i18n-title="nextTitle" title="Next focus plane (Right Arrow)">&rarr;</button>
        </div>
        <div class="btn-group">
          <button id="btnLoupe" class="btn" type="button" data-i18n="loupeBtn" data-i18n-title="loupeTitle" title="Toggle Magnifier Loupe (M) or hold Right-Click / Alt (Wheel: zoom, Ctrl+Wheel or [ ]: size, Shift+Wheel: focus)" aria-pressed="false">Loupe</button>
          <button id="btnLoupeShape" class="btn" type="button" data-i18n-title="loupeShapeTitle" title="Toggle Square / Circle Loupe (L)" hidden>Square</button>
          <button id="btnMode" class="btn" type="button" data-i18n-title="modeTitle" title="Toggle Ping-Pong / Loop playback">Ping-Pong</button>
          <select id="fpsSelect" class="select" aria-label="{html.escape(strings['fpsAria'])}" data-i18n-aria="fpsAria" data-i18n-title="fpsAria">
{fps_options_html}
          </select>
{fused_btn_html}        </div>
      </div>
    </section>
{footer_html}  </main>
  <script>
  (function() {{
    "use strict";
    var DATA = """
    suffix = f";\n{COMMON_VIEWER_JS}{_ANIM_JS_BODY}"
    return prefix, suffix


def build_fused_html_annotations(window, fused_img) -> dict:
    """Snapshot scalebar, watermark, and label annotations for the optional fused comparison frame."""
    from utils import scalebar, watermark

    om = getattr(window, "output_manager", None)
    rec = om.record_for_image(fused_img) if om is not None else None
    baked = bool(rec and getattr(rec, "annotations_baked", False))
    lm = getattr(window, "label_manager", None)
    wm = watermark.export_cfg(window, target="output", record=rec)
    return {
        "label_manager": None if (baked or lm is None) else lm.snapshot(),
        "target_type": "output",
        "output_id": getattr(rec, "output_id", None),
        "scale_cfg": None if baked else scalebar.export_cfg(window, target="output", record=rec),
        "watermark_cfg": wm,
        "watermark_exif": watermark.context_exif_meta(window, target="output", record=rec) if wm else None,
    }


def export_html_animation(
    path: str,
    frames: Sequence,
    *,
    labels: Optional[Sequence[str]] = None,
    fused_image=None,
    options: Optional[HtmlAnimationOptions] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    max_workers: Optional[int] = None,
    linear_dng_metadata=None,
    fused_linear_dng_metadata=_UNSET_FUSED_METADATA,
    annotations: Optional[dict] = None,
    fused_annotations: Optional[dict] = None,
) -> str:
    """Export a self-contained single-file HTML5 focus-stack viewer to ``path``."""
    return atomic_write_text(
        path,
        lambda handle: _write_html_animation(
            handle, frames, labels, fused_image, options,
            progress_callback, should_cancel, max_workers, linear_dng_metadata,
            annotations=annotations, fused_annotations=fused_annotations,
            fused_linear_dng_metadata=fused_linear_dng_metadata,
        ),
        prefix=".openfocus-htmlanim-",
        suffix=".html",
        should_cancel=should_cancel,
        cancel_exc=HtmlAnimationExportCancelled,
    )
