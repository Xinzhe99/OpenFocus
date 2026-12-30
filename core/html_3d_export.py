"""Self-contained single-file HTML5 / WebGL 3D depth-surface exporter.

Generates a standalone offline ``.html`` interactive 3D model viewer that
requires zero external CDN or network resources: despiked heightfield geometry
is quantized into a lossless 16-bit RGBA PNG paired with a WebP/JPEG surface
texture encoded via ``core.html_animation_export``.
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import html
import math
import os
import re
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from core._html_3d_runtime import JS_3D_RUNTIME
from core._html_3d_template import build_html_3d_template
from core._html_export_common import (
    COMMON_VIEWER_JS,
    atomic_write_text,
    cache_get_or_compute,
    check_cancel,
    encode_png_rgba,
    normalize_choice,
    normalize_image_format,
    normalize_max_width,
    normalize_title,
    safe_json_for_script,
)
from core.html_animation_export import encode_frame_data_uri
from core.html_viewer_i18n import HTML_3D_VIEWER_I18N, VIEWER_LANG_NAMES, normalize_viewer_lang
from core.stereo_3d_export import LightingSettings, RENDER_MODES


HTML_3D_MOTION_MODES: Tuple[str, ...] = ("off", "turntable_360", "rock_25", "orbit_pitch")
HTML_3D_GRID_PRESETS: Tuple[int, ...] = (256, 384, 512, 768)
HTML_3D_SURFACE_QUALITIES: Tuple[str, ...] = ("low", "medium", "high", "ultra")
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_HTML_3D_TEMPLATE = build_html_3d_template(COMMON_VIEWER_JS, JS_3D_RUNTIME)


class Html3DExportCancelled(Exception):
    """Raised when an HTML5 WebGL 3D export is cancelled."""


def _normalize_hex_color(value: str, default: str = "#000000") -> str:
    raw = str(value or "").strip()
    return raw.lower() if _HEX_COLOR_RE.match(raw) else default


def _load_html3d_native():
    """Return the compiled native module when available, else None."""
    try:
        from core import _native

        return _native.load_native()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def despike_heightfield(height: np.ndarray, *, smoothing: float = 0.0) -> np.ndarray:
    """Despike (and optionally smooth) a 2D heightfield while preserving NaNs.

    Uses ``core._surface_smooth.smooth_height_field`` when available, falling
    back to a fast built-in OpenCV median + MAD outlier clamp + separable
    normalized Gaussian blur so standalone callers remain self-contained.
    """
    arr = np.asarray(height, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return arr.copy()
    try:
        from core._surface_smooth import smooth_height_field

        return np.asarray(
            smooth_height_field(arr, smoothing=float(smoothing), despike=True),
            dtype=np.float32,
        )
    except ImportError:
        pass

    valid = np.isfinite(arr)
    if not valid.any():
        return arr.copy()
    med_fill = float(np.median(arr[valid]))
    filled = np.where(valid, arr, np.float32(med_fill)).astype(np.float32)
    # 5x5 median filter removes isolated needle spikes without smearing domes.
    med5 = cv2.medianBlur(filled, 5)
    out = None
    native = _load_html3d_native()
    if native is not None:
        despike_kernel = getattr(native, "of_html3d_despike_mad_f32", None)
        if despike_kernel is not None:
            cand = np.empty_like(filled)
            rc = despike_kernel(
                np.ascontiguousarray(filled, dtype=np.float32),
                np.ascontiguousarray(med5, dtype=np.float32),
                np.ascontiguousarray(valid, dtype=np.uint8),
                cand,
            )
            if rc == 0:
                out = cand
    if out is None:
        diff = np.abs(filled - med5)
        mad = float(np.median(diff[valid]))
        thresh = max(0.06, 3.5 * 1.4826 * mad)
        out = np.where(diff > thresh, med5, filled).astype(np.float32)
        # Suppress extreme p1..p99 perimeter spikes.
        p1, p99 = np.percentile(out[valid], (1.0, 99.0))
        if p99 > p1 + 1e-5:
            out = np.clip(out, float(p1), float(p99)).astype(np.float32)
    sm = max(0.0, min(100.0, float(smoothing)))
    if sm > 0.5:
        s_norm = sm / 100.0
        sigma = max(0.5, max(out.shape) * (0.002 + 0.038 * (s_norm ** 1.45)))
        w_f = valid.astype(np.float32)
        num = cv2.GaussianBlur(out * w_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        den = cv2.GaussianBlur(w_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
        out = np.where(den > 1e-5, num / np.maximum(den, 1e-5), out).astype(np.float32)
    return np.where(valid, out, np.float32(np.nan))


@dataclass(frozen=True)
class Html3DOptions:
    """Configuration for generating a single-file interactive WebGL 3D viewer."""

    max_grid_size: int = 384
    max_texture_width: int = 1280
    image_format: str = "webp"
    quality: int = 86
    render_mode: str = "textured"
    relief: float = 0.15
    smoothing: float = 50.0
    despike: bool = True
    surface_quality: str = "high"
    show_bbox: bool = False
    bg_color: str = "#000000"
    rotation_angle: float = 15.0
    rotation_speed: int = 30
    initial_yaw: float = -35.0
    initial_pitch: float = 42.0
    initial_zoom: float = 1.0
    auto_motion: str = "off"
    lighting: LightingSettings = field(default_factory=LightingSettings)
    title: str = "OpenFocus Interactive 3D Model"
    theme: str = "dark"
    show_footer: bool = True
    invert_depth: bool = False
    physical_z_range_um: Optional[Tuple[float, float]] = None
    pixel_size_um: Optional[float] = None
    colormap_name: str = ""
    language: str = "en"
    pan: Tuple[float, float] = (0.0, 0.0)

    def normalized(self) -> "Html3DOptions":
        z_range = None
        if self.physical_z_range_um is not None and len(self.physical_z_range_um) == 2:
            z0, z1 = float(self.physical_z_range_um[0]), float(self.physical_z_range_um[1])
            if np.isfinite(z0) and np.isfinite(z1):
                z_range = (z0, z1)
        px_um = None
        if self.pixel_size_um is not None:
            val = float(self.pixel_size_um)
            if np.isfinite(val) and val > 0:
                px_um = val
        pitch = float(self.initial_pitch)
        return Html3DOptions(
            max_grid_size=max(32, min(1024, int(self.max_grid_size))),
            max_texture_width=normalize_max_width(self.max_texture_width),
            image_format=normalize_image_format(self.image_format),
            quality=max(1, min(100, int(self.quality))),
            render_mode=normalize_choice(self.render_mode, RENDER_MODES, "textured"),
            relief=max(0.01, min(2.0, float(self.relief))),
            smoothing=max(0.0, min(100.0, float(self.smoothing))),
            despike=bool(self.despike),
            surface_quality=normalize_choice(self.surface_quality, HTML_3D_SURFACE_QUALITIES, "high"),
            show_bbox=bool(self.show_bbox),
            bg_color=_normalize_hex_color(self.bg_color, "#000000"),
            rotation_angle=max(0.0, min(180.0, float(self.rotation_angle))),
            rotation_speed=max(0, min(100, int(self.rotation_speed))),
            initial_yaw=float(self.initial_yaw),
            initial_pitch=math.remainder(pitch, 360.0) if math.isfinite(pitch) else 42.0,
            initial_zoom=max(0.25, min(6.0, float(self.initial_zoom))),
            auto_motion=normalize_choice(self.auto_motion, HTML_3D_MOTION_MODES, "off"),
            lighting=self.lighting.normalized(),
            title=normalize_title(self.title, "OpenFocus Interactive 3D Model"),
            theme=normalize_choice(self.theme, ("dark", "light", "auto"), "dark"),
            show_footer=bool(self.show_footer),
            invert_depth=bool(self.invert_depth),
            physical_z_range_um=z_range,
            pixel_size_um=px_um,
            colormap_name=str(self.colormap_name or "").strip(),
            language=normalize_viewer_lang(self.language),
            pan=self.pan,
        )


def _check_cancel(should_cancel: Optional[Callable[[], bool]]) -> None:
    check_cancel(should_cancel, Html3DExportCancelled)


def _compute_grid_shape(
    src_h: int,
    src_w: int,
    max_grid_size: int,
    extent: Optional[Tuple[int, int]] = None,
) -> Tuple[int, int, float, float]:
    eh, ew = extent or (max(1, src_h - 1), max(1, src_w - 1))
    aspect = float(max(1, ew)) / float(max(1, eh))
    if aspect >= 1.0:
        grid_w = max(2, min(src_w, int(max_grid_size)))
        grid_h = max(2, min(src_h, int(round(grid_w / aspect))))
        half_w, half_h = 1.0, 1.0 / aspect
    else:
        grid_h = max(2, min(src_h, int(max_grid_size)))
        grid_w = max(2, min(src_w, int(round(grid_h * aspect))))
        half_w, half_h = aspect, 1.0
    return int(grid_w), int(grid_h), float(half_w), float(half_h)


def encode_heightfield_png_data_uri(
    height: np.ndarray,
    *,
    max_grid_size: int = 384,
    invert_depth: bool = False,
    despike: bool = False,
    extent: Optional[Tuple[int, int]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Tuple[str, int, int, float, float]:
    """Encode a 2D height field into a lossless 16-bit RGBA PNG data URI."""
    _check_cancel(should_cancel)
    h_arr = np.asarray(height, dtype=np.float32)
    if h_arr.ndim != 2 or min(h_arr.shape) < 2:
        raise ValueError("Height field must be a non-empty 2D array (>= 2x2)")
    src_h, src_w = h_arr.shape
    grid_w, grid_h, half_w, half_h = _compute_grid_shape(
        src_h, src_w, max(32, min(1024, int(max_grid_size))), extent=extent,
    )

    valid_src = np.isfinite(h_arr)
    if (grid_w, grid_h) != (src_w, src_h):
        interp = cv2.INTER_AREA if (grid_w < src_w or grid_h < src_h) else cv2.INTER_LINEAR
        if valid_src.all():
            z01 = cv2.resize(h_arr, (grid_w, grid_h), interpolation=interp)
            valid_ds = np.ones((grid_h, grid_w), dtype=bool)
        else:
            num = cv2.resize(np.where(valid_src, h_arr, np.float32(0.0)), (grid_w, grid_h), interpolation=interp)
            den = cv2.resize(valid_src.astype(np.float32), (grid_w, grid_h), interpolation=interp)
            valid_ds = den >= 0.5
            z01 = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
    else:
        valid_ds = valid_src
        z01 = np.where(valid_ds, h_arr, np.float32(0.0))

    _check_cancel(should_cancel)
    if despike:
        z_masked = np.where(valid_ds, z01, np.float32(np.nan))
        z01 = np.nan_to_num(despike_heightfield(z_masked, smoothing=0.0), nan=0.0)
    bgra = np.empty((grid_h, grid_w, 4), dtype=np.uint8)
    packed = False
    native = _load_html3d_native()
    if native is not None:
        pack_kernel = getattr(native, "of_html3d_pack_heightfield_bgra", None)
        if pack_kernel is not None:
            rc = pack_kernel(
                np.ascontiguousarray(z01, dtype=np.float32),
                np.ascontiguousarray(valid_ds, dtype=np.uint8),
                bgra,
                bool(invert_depth),
            )
            packed = rc == 0
    if not packed:
        z01 = np.clip(np.asarray(z01, dtype=np.float32), 0.0, 1.0)
        if invert_depth:
            z01 = 1.0 - z01

        quant = np.where(valid_ds, np.rint(z01 * 65534.0) + 1.0, 0.0).astype(np.uint16)
        bgra[:, :, 0] = np.where(valid_ds, 255, 0)
        bgra[:, :, 1] = (quant & np.uint16(0xFF)).astype(np.uint8)
        bgra[:, :, 2] = (quant >> np.uint16(8)).astype(np.uint8)
        bgra[:, :, 3] = 255
    b64 = base64.b64encode(encode_png_rgba(bgra)).decode("ascii")
    return f"data:image/png;base64,{b64}", grid_w, grid_h, half_w, half_h


def encode_lut_hex(depth_lut_bgr: Optional[np.ndarray]) -> str:
    """Encode a (256, 3) uint8 BGR LUT into a 1536-character RGB hex string."""
    if depth_lut_bgr is None:
        from utils import colormap as cmap

        lut_bgr = cmap.get_lut("turbo")
    else:
        lut_bgr = np.asarray(depth_lut_bgr, dtype=np.uint8)
        if lut_bgr.shape != (256, 3):
            raise ValueError("depth_lut_bgr must have shape (256, 3)")
    return np.ascontiguousarray(lut_bgr[:, ::-1]).tobytes().hex()


def _encode_texture_uri(texture, opts, should_cancel=None):
    if texture is None:
        tex = np.full((16, 16, 3), 210, dtype=np.uint8)
        return encode_frame_data_uri(tex, max_width=64, quality=85, image_format="webp")
    return encode_frame_data_uri(
        texture, max_width=opts.max_texture_width, quality=opts.quality,
        image_format=opts.image_format, should_cancel=should_cancel,
    )


def _estimate_texture_uri_bytes(texture, opts, should_cancel=None):
    _check_cancel(should_cancel)
    if texture is None:
        uri, width, height = _encode_texture_uri(texture, opts, should_cancel=should_cancel)
        return len(uri), width, height

    src_h, src_w = texture.shape[:2]
    width = min(src_w, opts.max_texture_width or src_w)
    height = max(1, round(src_h * width / src_w))
    if width * height <= 2_000_000:
        uri, width, height = _encode_texture_uri(texture, opts, should_cancel=should_cancel)
        return len(uri), width, height

    sample_w, sample_h = min(384, width), min(384, height)
    sample_opts = replace(opts, max_texture_width=sample_w)
    scale = width / src_w
    crop_w, crop_h = min(src_w, round(sample_w / scale)), min(src_h, round(sample_h / scale))
    base64_per_pixel = 0.0
    prefix_bytes = 0
    for position in (0.2, 0.5, 0.8):
        _check_cancel(should_cancel)
        x, y = round((src_w - crop_w) * position), round((src_h - crop_h) * position)
        uri, sw, sh = _encode_texture_uri(texture[y:y + crop_h, x:x + crop_w], sample_opts, should_cancel=should_cancel)
        prefix_bytes = uri.index(",") + 1
        base64_per_pixel += (len(uri) - prefix_bytes) / (sw * sh)
    return prefix_bytes + 4 * round((base64_per_pixel / 3) * width * height / 4), width, height


def _html_3d_estimate_keys(height: np.ndarray, texture: Optional[np.ndarray],
                           extent: Optional[Tuple[int, int]], opts: Html3DOptions):
    return (
        ("height", id(height), height.shape, opts.max_grid_size, opts.invert_depth, opts.despike, extent),
        ("texture", id(texture) if texture is not None else None,
         texture.shape if texture is not None else None, opts.max_texture_width, opts.image_format, opts.quality),
    )


def has_cached_html_3d_estimate(
    height: Optional[np.ndarray], texture: Optional[np.ndarray] = None, *,
    extent: Optional[Tuple[int, int]] = None, options: Optional[Html3DOptions] = None, cache: Optional[dict] = None,
) -> bool:
    """Return True when both heightfield and texture byte estimates are cached."""
    if cache is None or height is None:
        return False
    opts = (options or Html3DOptions()).normalized()
    height_key, tex_key = _html_3d_estimate_keys(height, texture, extent, opts)
    return height_key in cache and tex_key in cache


def estimate_html_3d_size(
    height: np.ndarray, texture: Optional[np.ndarray] = None, *,
    extent: Optional[Tuple[int, int]] = None, options: Optional[Html3DOptions] = None,
    should_cancel: Optional[Callable[[], bool]] = None, cache: Optional[dict] = None,
) -> Tuple[int, int, int]:
    """Return grid dimensions and estimated total UTF-8 bytes without writing a file."""
    _check_cancel(should_cancel)
    opts = (options or Html3DOptions()).normalized()
    height_key, tex_key = _html_3d_estimate_keys(height, texture, extent, opts)

    def compute_height():
        uri, gw, gh, hw, hh = encode_heightfield_png_data_uri(
            height, max_grid_size=opts.max_grid_size, invert_depth=opts.invert_depth,
            despike=opts.despike, extent=extent, should_cancel=should_cancel,
        )
        return len(uri), gw, gh, hw, hh

    height_bytes, grid_w, grid_h, half_w, half_h = cache_get_or_compute(cache, height_key, compute_height)
    texture_bytes, tex_w, tex_h = cache_get_or_compute(
        cache, tex_key, lambda: _estimate_texture_uri_bytes(texture, opts, should_cancel=should_cancel),
    )
    _check_cancel(should_cancel)
    shell = _render_viewer(opts, "", "", texture is not None, "0" * 1536, grid_w, grid_h, half_w, half_h, tex_w, tex_h)
    return grid_w, grid_h, len(shell.encode("utf-8")) + height_bytes + texture_bytes


def build_html_3d_viewer(
    height: np.ndarray, texture: Optional[np.ndarray] = None, *,
    extent: Optional[Tuple[int, int]] = None, depth_lut_bgr: Optional[np.ndarray] = None,
    options: Optional[Html3DOptions] = None, progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Tuple[str, dict]:
    """Build a standalone single-file HTML5 / WebGL 3D interactive model viewer."""
    _check_cancel(should_cancel)
    opts = (options or Html3DOptions()).normalized()
    h_arr = np.asarray(height, dtype=np.float32)
    if h_arr.ndim != 2 or min(h_arr.shape) < 2:
        raise ValueError("Height field must be a 2D array (>= 2x2)")
    if progress_callback is not None:
        progress_callback(0, 4)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="openfocus-html3d") as pool:
        fut_h = pool.submit(
            encode_heightfield_png_data_uri, h_arr,
            max_grid_size=opts.max_grid_size, invert_depth=opts.invert_depth,
            despike=opts.despike, extent=extent, should_cancel=should_cancel,
        )
        fut_t = pool.submit(_encode_texture_uri, texture, opts, should_cancel)
        height_uri, grid_w, grid_h, half_w, half_h = fut_h.result()
        if progress_callback is not None:
            progress_callback(2, 4)
        tex_uri, tex_w, tex_h = fut_t.result()
        if progress_callback is not None:
            progress_callback(3, 4)

    _check_cancel(should_cancel)
    html_text = _render_viewer(
        opts, height_uri, tex_uri, texture is not None,
        encode_lut_hex(depth_lut_bgr), grid_w, grid_h, half_w, half_h, tex_w, tex_h,
    )
    if progress_callback is not None:
        progress_callback(4, 4)
    return html_text, {
        "grid_w": grid_w, "grid_h": grid_h,
        "vertex_count": grid_w * grid_h, "triangle_count": (grid_w - 1) * (grid_h - 1) * 2,
        "texture_w": tex_w, "texture_h": tex_h, "html_bytes": len(html_text.encode("utf-8")),
    }


def _render_viewer(opts: Html3DOptions, height_uri, tex_uri, has_photo_texture, lut_hex,
                   grid_w, grid_h, half_w, half_h, tex_w, tex_h):
    effective_mode = opts.render_mode
    if not has_photo_texture and effective_mode in ("textured", "textured_wireframe"):
        effective_mode = "shaded_clay"
    payload = {
        "title": opts.title, "heightUri": height_uri, "textureUri": tex_uri,
        "hasTexture": bool(has_photo_texture), "lutHex": lut_hex,
        "gridW": grid_w, "gridH": grid_h, "halfW": round(half_w, 6), "halfH": round(half_h, 6),
        "texW": tex_w, "texH": tex_h, "mode": effective_mode, "relief": round(float(opts.relief), 4),
        "smoothing": round(float(opts.smoothing), 1), "surfaceQuality": opts.surface_quality,
        "showBBox": bool(opts.show_bbox), "bgColor": opts.bg_color, "invertDepth": False,
        "rotationAngle": round(float(opts.rotation_angle), 1), "rotationSpeed": int(opts.rotation_speed),
        "yaw": round(float(opts.initial_yaw), 2), "pitch": round(float(opts.initial_pitch), 2),
        "zoom": round(float(opts.initial_zoom), 3), "pan": [round(float(v), 6) for v in opts.pan],
        "motion": opts.auto_motion, "theme": opts.theme, "showFooter": bool(opts.show_footer),
        "lang": opts.language, "langNames": VIEWER_LANG_NAMES, "i18n": HTML_3D_VIEWER_I18N,
        "light": {
            "azimuth": round(float(opts.lighting.key_azimuth), 1),
            "elevation": round(float(opts.lighting.key_elevation), 1),
            "key": round(float(opts.lighting.key_intensity), 2),
            "fill": round(float(opts.lighting.fill_intensity), 2),
            "ambient": round(float(opts.lighting.ambient), 2),
            "specular": round(float(opts.lighting.specular), 2),
            "shininess": round(float(opts.lighting.shininess), 1),
        },
        "physicalZ": (
            [round(opts.physical_z_range_um[0], 3), round(opts.physical_z_range_um[1], 3)]
            if opts.physical_z_range_um is not None else None
        ),
        "pixelSizeUm": round(opts.pixel_size_um, 4) if opts.pixel_size_um is not None else None,
        "colormapName": opts.colormap_name,
    }
    return (
        _HTML_3D_TEMPLATE.replace("__LANG__", html.escape(opts.language, quote=True))
        .replace("__TITLE__", html.escape(opts.title, quote=True))
        .replace("__PAYLOAD_JSON__", safe_json_for_script(payload))
    )


def export_html_3d(
    path: str, height: np.ndarray, texture: Optional[np.ndarray] = None, *,
    extent: Optional[Tuple[int, int]] = None, depth_lut_bgr: Optional[np.ndarray] = None,
    options: Optional[Html3DOptions] = None, overwrite: bool = True,
    source_paths: Tuple[str, ...] = (), progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> dict:
    """Export an interactive single-file HTML5 / WebGL 3D viewer atomically to disk."""
    out_path = os.path.abspath(os.fspath(path))
    if not out_path.lower().endswith((".html", ".htm")):
        out_path = f"{out_path}.html"
    if source_paths:
        from utils.layered_tiff import protect_sources

        protect_sources((out_path,), source_paths)
    if not overwrite and os.path.exists(out_path):
        raise FileExistsError(f"Output file already exists: {out_path}")

    html_text, stats = build_html_3d_viewer(
        height, texture, extent=extent, depth_lut_bgr=depth_lut_bgr,
        options=options, progress_callback=progress_callback, should_cancel=should_cancel,
    )
    atomic_write_text(
        out_path, lambda handle: handle.write(html_text),
        prefix=".openfocus-html3d-", suffix=".tmp", overwrite=overwrite,
        should_cancel=should_cancel, cancel_exc=Html3DExportCancelled,
    )
    return {"files": [out_path], **stats}
