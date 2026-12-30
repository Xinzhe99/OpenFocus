"""3D heightfield shading/wireframe rendering, stereoscopic synthesis, and turntable video export."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import errno
import math
import os
import tempfile
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from core.opencv_video_validation import validate_opencv_video
from utils.export_paths import publish_noreplace
from utils.file_modes import apply_default_mode, apply_destination_mode
from utils.layered_tiff import protect_sources, source_paths

RENDER_MODES: Tuple[str, ...] = ("textured", "shaded_clay", "depth_color", "wireframe", "textured_wireframe")
ANAGLYPH_MODES: Tuple[str, ...] = ("red_cyan", "red_green")
STEREO_PAIR_MODES: Tuple[str, ...] = ("parallel", "cross_eyed")
TURNTABLE_MOTIONS: Tuple[str, ...] = ("turntable_360", "rock_25", "orbit_pitch")


class Stereo3DExportCancelled(Exception):
    """Raised when a stereoscopic or 3D turntable video export is cancelled."""


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _clamp_rgb(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return tuple(int(_clamp(c, 0, 255)) for c in rgb)


@dataclass(frozen=True)
class LightingSettings:
    """Multi-light studio parameters for 3D heightfield shading."""

    key_azimuth: float = 315.0
    key_elevation: float = 50.0
    key_intensity: float = 0.75
    fill_intensity: float = 0.25
    ambient: float = 0.35
    specular: float = 0.16
    shininess: float = 24.0

    def normalized(self) -> "LightingSettings":
        return LightingSettings(
            key_azimuth=float(self.key_azimuth) % 360.0,
            key_elevation=_clamp(self.key_elevation, 5.0, 90.0),
            key_intensity=_clamp(self.key_intensity, 0.0, 1.5),
            fill_intensity=_clamp(self.fill_intensity, 0.0, 1.0),
            ambient=_clamp(self.ambient, 0.0, 1.0),
            specular=_clamp(self.specular, 0.0, 1.0),
            shininess=_clamp(self.shininess, 2.0, 128.0),
        )


@dataclass(frozen=True)
class TurntableOptions:
    """Options for 3D turntable rotation video / animated GIF export."""

    output_format: str = "mp4"
    width: int = 800
    height: int = 600
    frame_count: int = 48
    fps: int = 24
    motion_mode: str = "turntable_360"
    start_yaw: float = -35.0
    base_pitch: float = 45.0
    pitch_amplitude: float = 12.0
    zoom: float = 1.0
    relief: float = 0.15
    invert: bool = False
    mesh_step: int = 80
    render_mode: str = "textured"
    lighting: LightingSettings = field(default_factory=LightingSettings)
    background_rgb: Tuple[int, int, int] = (18, 22, 27)
    accent_rgb: Tuple[int, int, int] = (76, 141, 255)
    wireframe_rgb: Optional[Tuple[int, int, int]] = None
    pan: Tuple[float, float] = (0.0, 0.0)

    def normalized(self) -> "TurntableOptions":
        fmt = str(self.output_format or "mp4").strip().lower().lstrip(".")
        motion = str(self.motion_mode or "turntable_360").strip().lower()
        mode = str(self.render_mode or "textured").strip().lower()
        pitch = float(self.base_pitch)
        return TurntableOptions(
            output_format=fmt if fmt in ("mp4", "gif", "avi") else "mp4",
            width=max(64, int(self.width)), height=max(64, int(self.height)),
            frame_count=max(2, min(360, int(self.frame_count))), fps=max(1, min(60, int(self.fps))),
            motion_mode=motion if motion in TURNTABLE_MOTIONS else "turntable_360",
            start_yaw=float(self.start_yaw),
            base_pitch=math.remainder(pitch, 360.0) if math.isfinite(pitch) else 45.0,
            pitch_amplitude=_clamp(self.pitch_amplitude, 0.0, 40.0), zoom=_clamp(self.zoom, 0.2, 6.0),
            relief=_clamp(self.relief, 0.01, 2.0), invert=bool(self.invert),
            mesh_step=max(20, min(100, int(self.mesh_step))),
            render_mode=mode if mode in RENDER_MODES else "textured", lighting=self.lighting.normalized(),
            background_rgb=_clamp_rgb(self.background_rgb), accent_rgb=_clamp_rgb(self.accent_rgb),
            wireframe_rgb=_clamp_rgb(self.wireframe_rgb) if self.wireframe_rgb is not None else None,
            pan=self.pan,
        )


def _normalize_bgr_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim < 2 or arr.size == 0:
        raise ValueError("Image must be a non-empty 2D or 3D array")
    if arr.dtype != np.uint8:
        from utils.image_utils import to_display_uint8
        arr = to_display_uint8(arr)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def _normalize_depth01(depth_map: np.ndarray, target_hw: Tuple[int, int], invert: bool = False) -> np.ndarray:
    d = np.asarray(depth_map, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        raise ValueError("Depth map must be a non-empty 2D array")
    th, tw = target_hw
    if d.shape[:2] != (th, tw):
        d = cv2.resize(d, (tw, th), interpolation=cv2.INTER_LINEAR)
    valid = np.isfinite(d)
    if not valid.any():
        return np.full((th, tw), 0.5, dtype=np.float32)
    d_clean = np.where(valid, d, float(np.nanmedian(d[valid])))
    dmin, dmax = float(d_clean.min()), float(d_clean.max())
    if dmin < -1e-4 or dmax > 1.0 + 1e-4:
        d_clean = (d_clean - dmin) / max(1e-6, dmax - dmin)
    d_clean = np.clip(d_clean, 0.0, 1.0)
    return np.ascontiguousarray(1.0 - d_clean if invert else d_clean, dtype=np.float32)


def _light_vector(azimuth_deg: float, elevation_deg: float) -> np.ndarray:
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    ce = math.cos(el)
    vec = np.array([ce * math.cos(az), ce * math.sin(az), math.sin(el)], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _default_depth_lut() -> np.ndarray:
    from utils.colormap import get_lut
    return get_lut("turbo")


def compute_heightfield_normals(
    z: np.ndarray, relief: float, *, gradients: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit surface normals ``(nx, ny, nz)`` flattened for a heightfield grid."""
    if gradients is None:
        from core._native import load_native
        z_arr = np.ascontiguousarray(z, dtype=np.float32)
        native = getattr(load_native(), "of_heightfield_normals", None)
        if (native is not None and z_arr.ndim == 2 and z_arr.shape[0] >= 2 and z_arr.shape[1] >= 2
                and z_arr.dtype == np.float32):
            n = int(z_arr.size)
            nx_o, ny_o, nz_o = (np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32),
                                np.empty(n, dtype=np.float32))
            try:
                ok = native(z_arr, nx_o, ny_o, nz_o, float(relief), 1.0, 0) >= 0
            except Exception:
                ok = False
            if ok:
                return nx_o, ny_o, nz_o
        z_smooth = cv2.GaussianBlur(z_arr, (0, 0), 1.0)
        dz_dx, dz_dy = (np.gradient(z_smooth, axis=1).reshape(-1).astype(np.float32, copy=False),
                        np.gradient(z_smooth, axis=0).reshape(-1).astype(np.float32, copy=False))
    else:
        dz_dx, dz_dy = gradients
    strength = np.float32(2.4 * float(relief) + 0.35)
    nx, ny = -dz_dx * strength, dz_dy * strength
    inv_norm = (1.0 / np.sqrt(nx * nx + ny * ny + np.float32(1.0))).astype(np.float32, copy=False)
    return (np.ascontiguousarray(nx * inv_norm, dtype=np.float32),
            np.ascontiguousarray(ny * inv_norm, dtype=np.float32),
            np.ascontiguousarray(inv_norm, dtype=np.float32))


class PreparedHeightfield:
    """Reusable cached geometry, normals, albedo, and shaded vertex colors."""

    def __init__(
        self, height: np.ndarray, *, mesh_step: int = 60,
        invert: bool = False, extent: Optional[Tuple[int, int]] = None,
    ) -> None:
        height_arr = np.asarray(height, dtype=np.float32)
        if height_arr.ndim != 2 or height_arr.size == 0:
            raise ValueError("Height field must be a non-empty 2D array")
        hh, ww = height_arr.shape[:2]
        ratio = _clamp(int(mesh_step) / 100.0, 0.2, 1.0)
        target_h, target_w = max(2, min(hh, int(hh * ratio))), max(2, min(ww, int(ww * ratio)))
        z = (height_arr.copy() if (target_h, target_w) == (hh, ww)
             else cv2.resize(height_arr, (target_w, target_h), interpolation=cv2.INTER_AREA))
        valid = np.isfinite(z)
        z = np.where(valid, z, np.float32(0.0)).astype(np.float32, copy=False)
        if invert:
            z = (np.float32(1.0) - z).astype(np.float32, copy=False)
        self.ratio, self.mesh_step, self.invert = float(ratio), int(mesh_step), bool(invert)
        self.target_h, self.target_w = int(target_h), int(target_w)
        self.z = np.ascontiguousarray(z, dtype=np.float32)
        self.valid = np.ascontiguousarray(valid, dtype=bool)
        self.valid_flat, self.all_valid, self.extent = self.valid.ravel(), bool(self.valid.all()), extent
        eh, ew = extent or (max(1, hh - 1), max(1, ww - 1))
        aspect = ew / float(max(1, eh))
        half_w, half_h = (1.0, 1.0 / aspect) if aspect >= 1.0 else (aspect, 1.0)
        gx, gy = np.meshgrid(np.linspace(-half_w, half_w, target_w, dtype=np.float32),
                             np.linspace(half_h, -half_h, target_h, dtype=np.float32))
        self._gx_flat = np.ascontiguousarray(gx.ravel(), dtype=np.float32)
        self._gy_flat = np.ascontiguousarray(gy.ravel(), dtype=np.float32)
        self._z_centered_flat = np.ascontiguousarray((self.z - np.float32(0.5)) * np.float32(2.0)).ravel()
        self._gradients = self._relief_key = self._verts = self._normals = None
        self._albedo_key = self._albedo = self._shaded_key = self._shaded = None

    def _ensure_gradients(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._gradients is None:
            z_s = cv2.GaussianBlur(self.z, (0, 0), 1.0)
            self._gradients = (np.ascontiguousarray(np.gradient(z_s, axis=1).reshape(-1), dtype=np.float32),
                               np.ascontiguousarray(np.gradient(z_s, axis=0).reshape(-1), dtype=np.float32))
        return self._gradients

    def vertices(self, relief: float) -> np.ndarray:
        r = float(relief)
        if self._relief_key != r or self._verts is None:
            self._relief_key = r
            verts = np.empty((self._gx_flat.size, 3), dtype=np.float32)
            verts[:, 0], verts[:, 1], verts[:, 2] = self._gx_flat, self._gy_flat, self._z_centered_flat * np.float32(r)
            self._verts, self._normals, self._shaded_key, self._shaded = verts, None, None, None
        return self._verts

    def normals(self, relief: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = float(relief)
        if self._relief_key != r:
            self.vertices(r)
        if self._normals is None:
            self._normals = compute_heightfield_normals(self.z, r, gradients=self._ensure_gradients())
            self._shaded_key = self._shaded = None
        return self._normals

    def albedo(
        self, mode: str, texture: Optional[np.ndarray],
        accent_rgb: Tuple[int, int, int], colormap_lut: Optional[np.ndarray],
    ) -> np.ndarray:
        tex_key = (id(texture), texture.shape, str(texture.dtype)) if texture is not None else None
        lut_key = id(colormap_lut) if colormap_lut is not None else None
        key = (mode, tex_key if mode in ("textured", "textured_wireframe") else None,
               lut_key if mode == "depth_color" else None,
               accent_rgb if (mode in ("textured", "textured_wireframe") and texture is None) else None)
        if self._albedo_key == key and self._albedo is not None:
            return self._albedo
        n = self.target_h * self.target_w
        if mode == "shaded_clay":
            colours = np.full((n, 3), (214, 218, 224), dtype=np.uint8)
        elif mode == "depth_color":
            lut = colormap_lut if colormap_lut is not None else _default_depth_lut()
            z = self.z
            z_min = float(z[self.valid].min()) if self.valid.any() else 0.0
            z_max = float(z[self.valid].max()) if self.valid.any() else 1.0
            z_norm = (z - z_min) / max(1e-6, z_max - z_min) if z_max > z_min else np.clip(z, 0.0, 1.0)
            colours = np.ascontiguousarray(
                lut[np.clip(z_norm * 255.0, 0, 255).astype(np.uint8)].reshape(-1, 3)[:, ::-1], dtype=np.uint8)
        elif texture is not None:
            tex = (texture if texture.shape[:2] == (self.target_h, self.target_w)
                   else cv2.resize(texture, (self.target_w, self.target_h), interpolation=cv2.INTER_AREA))
            colours = np.ascontiguousarray(_normalize_bgr_uint8(tex).reshape(-1, 3)[:, ::-1], dtype=np.uint8)
        else:
            colours = np.tile(np.array(accent_rgb, dtype=np.uint8), (n, 1))
        self._albedo_key, self._albedo, self._shaded_key, self._shaded = key, colours, None, None
        return colours

    def shaded_colors(
        self, mode: str, relief: float, lighting: LightingSettings, texture: Optional[np.ndarray],
        accent_rgb: Tuple[int, int, int], colormap_lut: Optional[np.ndarray],
    ) -> np.ndarray:
        albedo, (nx, ny, nz) = self.albedo(mode, texture, accent_rgb, colormap_lut), self.normals(relief)
        key = (self._albedo_key, self._relief_key, mode, lighting)
        if self._shaded_key == key and self._shaded is not None:
            return self._shaded
        l_key = _light_vector(lighting.key_azimuth, lighting.key_elevation)
        l_fill = _light_vector((lighting.key_azimuth + 150.0) % 360.0, max(15.0, lighting.key_elevation * 0.55))
        from core._native import load_native
        shade_native = getattr(load_native(), "of_heightfield_shade_colors", None)
        if shade_native is not None:
            spec_gain_native = np.float32(float(lighting.specular) * (1.8 if mode == "shaded_clay" else 0.65)
                                          * lighting.key_intensity * 255.0)
            half_vec_native = l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if (half_norm := float(np.linalg.norm(half_vec_native))) > 1e-6:
                half_vec_native /= half_norm
            shaded_out = np.empty(albedo.shape, dtype=np.uint8)
            try:
                shade_rc = shade_native(
                    np.ascontiguousarray(albedo, dtype=np.uint8),
                    np.ascontiguousarray(nx, dtype=np.float32),
                    np.ascontiguousarray(ny, dtype=np.float32),
                    np.ascontiguousarray(nz, dtype=np.float32),
                    int(albedo.shape[0]),
                    float(l_key[0]), float(l_key[1]), float(l_key[2]),
                    float(l_fill[0]), float(l_fill[1]), float(l_fill[2]),
                    float(lighting.ambient), float(lighting.key_intensity),
                    float(lighting.fill_intensity),
                    float(spec_gain_native) if float(spec_gain_native) > 1e-4 else 0.0,
                    float(half_vec_native[0]), float(half_vec_native[1]), float(half_vec_native[2]),
                    float(lighting.shininess), shaded_out, 0,
                )
            except Exception:
                shade_rc = -1
            if shade_rc == 0:
                self._shaded_key, self._shaded = key, shaded_out
                return shaded_out
        ndotl_key = np.clip(nx * l_key[0] + ny * l_key[1] + nz * l_key[2], np.float32(0.0), np.float32(1.0))
        ndotl_fill = np.clip(nx * l_fill[0] + ny * l_fill[1] + nz * l_fill[2], np.float32(0.0), np.float32(1.0))
        diffuse = (np.float32(lighting.ambient) + np.float32(lighting.key_intensity) * ndotl_key
                   + np.float32(lighting.fill_intensity) * ndotl_fill)
        shaded_f = albedo.astype(np.float32) * diffuse[:, None]
        spec_gain = np.float32(float(lighting.specular) * (1.8 if mode == "shaded_clay" else 0.65)
                               * lighting.key_intensity * 255.0)
        if spec_gain > 1e-4:
            half_vec = l_key + np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if (half_norm := float(np.linalg.norm(half_vec))) > 1e-6:
                half_vec /= half_norm
            ndoth = np.clip(nx * half_vec[0] + ny * half_vec[1] + nz * half_vec[2], np.float32(0.0), np.float32(1.0))
            shaded_f += (np.power(ndoth, np.float32(lighting.shininess)) * spec_gain)[:, None]
        np.clip(shaded_f, np.float32(0.0), np.float32(255.0), out=shaded_f)
        self._shaded_key, self._shaded = key, np.ascontiguousarray(shaded_f.astype(np.uint8))
        return self._shaded


def prepare_heightfield(
    height: np.ndarray, *, mesh_step: int = 60, invert: bool = False, extent: Optional[Tuple[int, int]] = None,
) -> PreparedHeightfield:
    """Create a reusable :class:`PreparedHeightfield` cache for fast repeated renders."""
    return PreparedHeightfield(height, mesh_step=mesh_step, invert=invert, extent=extent)


def _draw_wireframe_grid(
    canvas: np.ndarray, px_grid: np.ndarray, py_grid: np.ndarray, valid_grid: np.ndarray,
    color_rgb: Tuple[int, int, int], *, alpha: float = 1.0, max_lines: int = 32,
) -> np.ndarray:
    th, tw = px_grid.shape
    if th < 2 or tw < 2:
        return canvas
    rows = sorted({*range(0, th, max(1, (th - 1) // max(2, max_lines))), th - 1})
    cols = sorted({*range(0, tw, max(1, (tw - 1) // max(2, max_lines))), tw - 1})
    target, (h, w), polys = (canvas.copy() if alpha < 0.999 else canvas), canvas.shape[:2], []

    def collect(xs, ys, mask):
        ok = mask & (xs >= -w) & (xs < 2 * w) & (ys >= -h) & (ys < 2 * h)
        if not ok.any():
            return
        if ok.all():
            if xs.size >= 2:
                polys.append(np.column_stack((xs, ys)).astype(np.int32, copy=False).reshape(-1, 1, 2))
            return
        padded = np.empty(ok.size + 2, dtype=np.int8)
        padded[0], padded[1:-1], padded[-1] = 0, ok, 0
        diff = np.diff(padded)
        for s, e in zip(np.nonzero(diff == 1)[0], np.nonzero(diff == -1)[0]):
            if e - s >= 2:
                polys.append(np.column_stack((xs[s:e], ys[s:e])).astype(np.int32, copy=False).reshape(-1, 1, 2))

    for r in rows:
        collect(px_grid[r, :], py_grid[r, :], valid_grid[r, :])
    for c in cols:
        collect(px_grid[:, c], py_grid[:, c], valid_grid[:, c])
    if polys:
        cv2.polylines(target, polys, False, tuple(int(c) for c in color_rgb), 1, cv2.LINE_AA)
    if alpha < 0.999:
        a = _clamp(alpha, 0.0, 1.0)
        cv2.addWeighted(target, a, canvas, 1.0 - a, 0.0, dst=canvas)
    return canvas


def _fill_zbuf_holes(
    zbuf_roi: np.ndarray, px_grid: np.ndarray, py_grid: np.ndarray,
    x0: int, y0: int, ratio: float, *, fast_fill: bool = False,
) -> None:
    rh, rw = zbuf_roi.shape
    if rh < 2 or rw < 2 or (written_roi := zbuf_roi > 0).all():
        return
    stride = max(1, min(px_grid.shape) // 48)
    edge_x = np.concatenate((px_grid[0, :], px_grid[-1, :], px_grid[:, 0], px_grid[:, -1], px_grid[::stride, ::stride].ravel()))
    edge_y = np.concatenate((py_grid[0, :], py_grid[-1, :], py_grid[:, 0], py_grid[:, -1], py_grid[::stride, ::stride].ravel()))
    hull = cv2.convexHull(np.column_stack((edge_x - x0, edge_y - y0)).astype(np.int32, copy=False))
    inside_surface = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillConvexPoly(inside_surface, hull, 1)
    holes = (~written_roi) & (inside_surface != 0)
    if not holes.any():
        return
    max_passes = min(3 if fast_fill else 6, max(1, int(math.ceil(max(2.0, 6.0 / max(0.2, ratio)) * 0.5))))
    from core._native import load_native
    native = getattr(load_native(), "of_zbuf_fill_holes", None)
    if native is not None:
        try:
            ok = native(zbuf_roi, inside_surface, int(max_passes)) >= 0
        except Exception:
            ok = False
        if ok:
            return
    nb_h, nb_v = np.empty_like(zbuf_roi), np.empty_like(zbuf_roi)
    for _ in range(max_passes):
        np.copyto(nb_h, zbuf_roi)
        np.maximum(nb_h[:, 1:], zbuf_roi[:, :-1], out=nb_h[:, 1:])
        np.maximum(nb_h[:, :-1], zbuf_roi[:, 1:], out=nb_h[:, :-1])
        np.copyto(nb_v, nb_h)
        np.maximum(nb_v[1:, :], nb_h[:-1, :], out=nb_v[1:, :])
        np.maximum(nb_v[:-1, :], nb_h[1:, :], out=nb_v[:-1, :])
        fill_mask = holes & (nb_v > 0)
        if not fill_mask.any():
            break
        zbuf_roi[fill_mask] = nb_v[fill_mask]
        holes &= ~fill_mask
        if not holes.any():
            break


def render_heightfield(
    height: np.ndarray, texture: Optional[np.ndarray], width: int, height_px: int, *,
    yaw: float = -35.0, pitch: float = 45.0, zoom: float = 1.0, pan: Tuple[float, float] = (0.0, 0.0),
    relief: float = 0.15, invert: bool = False, extent: Optional[Tuple[int, int]] = None,
    mesh_step: int = 60, render_mode: str = "textured", lighting: Optional[LightingSettings] = None,
    background_rgb: Tuple[int, int, int] = (18, 22, 27), accent_rgb: Tuple[int, int, int] = (76, 141, 255),
    wireframe_rgb: Optional[Tuple[int, int, int]] = None, colormap_lut: Optional[np.ndarray] = None,
    prepared: Optional[PreparedHeightfield] = None, fast_fill: bool = False,
) -> Optional[np.ndarray]:
    """Render a 3D heightfield to an RGB uint8 canvas ``(height_px, width, 3)``."""
    if prepared is None:
        if height is None:
            return None
        height_arr = np.asarray(height, dtype=np.float32)
        if height_arr.ndim != 2 or height_arr.size == 0:
            return None
        geom = PreparedHeightfield(height_arr, mesh_step=mesh_step, invert=invert, extent=extent)
    else:
        geom = prepared
    mode = str(render_mode or "textured").strip().lower()
    mode = mode if mode in RENDER_MODES else "textured"
    light = (lighting or LightingSettings()).normalized()
    w, h = max(1, int(width)), max(1, int(height_px))
    cy, sy, cp, sp = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    v = geom.vertices(relief) @ np.array([[cy, cp * sy, sp * sy], [-sy, cp * cy, sp * cy], [0.0, -sp, cp]], dtype=np.float32)
    short_edge = min(w, h)
    scale = np.float32(short_edge * 0.5 / 1.25 * float(zoom))
    px_all = np.rint(np.float32(w * 0.5 + pan[0] * short_edge) + v[:, 0] * scale).astype(np.int32)
    py_all = np.rint(np.float32(h * 0.5 + pan[1] * short_edge) - v[:, 1] * scale).astype(np.int32)
    canvas = np.empty((h, w, 3), dtype=np.uint8)
    canvas[:, :] = tuple(int(c) for c in background_rgb)
    px_grid, py_grid = px_all.reshape(geom.target_h, geom.target_w), py_all.reshape(geom.target_h, geom.target_w)
    if mode == "wireframe":
        _draw_wireframe_grid(canvas, px_grid, py_grid, geom.valid,
                             wireframe_rgb if wireframe_rgb is not None else accent_rgb, alpha=1.0, max_lines=36)
        return np.ascontiguousarray(canvas)
    inside = geom.valid_flat & (px_all >= 0) & (px_all < w) & (py_all >= 0) & (py_all < h)
    if not inside.any():
        return None
    shaded_all = geom.shaded_colors(mode, relief, light, texture, accent_rgb, colormap_lut)
    inside_idx = np.nonzero(inside)[0]
    px, py, depth = px_all[inside_idx], py_all[inside_idx], v[inside_idx, 2]
    x0, x1, y0, y1 = int(px.min()), int(px.max()) + 1, int(py.min()), int(py.max()) + 1
    rw, rh, dmin, dmax = x1 - x0, y1 - y0, float(depth.min()), float(depth.max())
    zbuf_flat = np.zeros(rh * rw, dtype=np.uint64)
    from core._native import load_native
    native = getattr(load_native(), "of_heightfield_scatter_zbuf", None)
    scattered = False
    if native is not None:
        try:
            scattered = native(
                px_all, py_all, np.ascontiguousarray(v[:, 2], dtype=np.float32),
                np.ascontiguousarray(inside, dtype=np.uint8),
                x0, y0, rw, rh, dmin, dmax, zbuf_flat,
            ) >= 0
        except Exception:
            scattered = False
    if not scattered:
        q = (np.rint((depth - np.float32(dmin)) * np.float32(65534.0 / (dmax - dmin))).astype(np.uint64) + np.uint64(1)
             if dmax > dmin else np.ones(depth.size, dtype=np.uint64))
        zbuf_flat.fill(0)
        np.maximum.at(zbuf_flat, (py - y0) * rw + (px - x0), (q << np.uint64(32)) | inside_idx.astype(np.uint64))
    zbuf_roi = zbuf_flat.reshape(rh, rw)
    if geom.all_valid:
        _fill_zbuf_holes(zbuf_roi, px_grid, py_grid, x0, y0, geom.ratio, fast_fill=fast_fill)
    resolve_native = getattr(load_native(), "of_heightfield_resolve_canvas", None)
    resolved = False
    if resolve_native is not None:
        try:
            resolved = resolve_native(
                np.ascontiguousarray(zbuf_roi, dtype=np.uint64),
                np.ascontiguousarray(shaded_all, dtype=np.uint8),
                int(shaded_all.shape[0]),
                canvas, int(canvas.shape[1]), int(x0), int(y0), int(rw), int(rh),
            ) == 0
        except Exception:
            resolved = False
    if not resolved:
        hit = zbuf_roi > 0
        canvas[y0:y1, x0:x1][hit] = shaded_all[(zbuf_roi[hit] & np.uint64(0xFFFFFFFF)).astype(np.intp)]
    if mode == "textured_wireframe":
        luma = 0.299 * background_rgb[0] + 0.587 * background_rgb[1] + 0.114 * background_rgb[2]
        wf_color = wireframe_rgb if wireframe_rgb is not None else ((24, 34, 48) if luma > 160 else (232, 240, 255))
        _draw_wireframe_grid(canvas, px_grid, py_grid, geom.valid, wf_color, alpha=0.42, max_lines=28)
    return np.ascontiguousarray(canvas)


def _warp_eye_stripe(
    img_sub: np.ndarray, depth_sub: np.ndarray, shift_sign: float, max_disparity_px: float,
    convergence: float, xs_f32: np.ndarray, xs_u64: np.ndarray, xs_i32: np.ndarray,
) -> np.ndarray:
    sh, w = depth_sub.shape
    dst_x = np.rint(xs_f32 + (depth_sub - np.float32(convergence)) * np.float32(max_disparity_px * shift_sign)).astype(np.int32)
    valid = (dst_x >= 0) & (dst_x < w)
    packed = ((depth_sub.view(np.uint32).astype(np.uint64) + np.uint64(1)) << np.uint64(32)) | xs_u64
    local_rows, zbuf = np.arange(sh, dtype=np.int32)[:, None], np.zeros(sh * w, dtype=np.uint64)
    flat_dst = local_rows * w + dst_x
    np.maximum.at(zbuf, flat_dst.ravel() if valid.all() else flat_dst[valid],
                  packed.ravel() if valid.all() else packed[valid])
    zbuf2d = zbuf.reshape(sh, w)
    filled, src_x = zbuf2d > 0, (zbuf2d & np.uint64(0xFFFFFFFF)).astype(np.int32)
    if not filled.all():
        idx_grid = np.broadcast_to(xs_i32, (sh, w))
        left_nearest = np.maximum.accumulate(np.where(filled, idx_grid, -1), axis=1)
        right_nearest = np.minimum.accumulate(np.where(filled, idx_grid, w)[:, ::-1], axis=1)[:, ::-1]
        chosen = (np.where(left_nearest >= 0, left_nearest, right_nearest) if shift_sign > 0
                  else np.where(right_nearest < w, right_nearest, left_nearest))
        np.clip(chosen, 0, w - 1, out=chosen)
        my, mx = np.nonzero(~filled)
        src_x[my, mx] = src_x[my, chosen[my, mx]]
    return img_sub[local_rows, src_x]


def synthesize_stereo_views(
    image_bgr: np.ndarray, depth_map: np.ndarray, *, separation: float = 0.03,
    max_disparity_px: Optional[float] = None, convergence: float = 0.5, invert_depth: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate ``(left_bgr, right_bgr)`` stereoscopic eye views from image + depth."""
    bgr = _normalize_bgr_uint8(image_bgr)
    h, w = bgr.shape[:2]
    d01 = _normalize_depth01(depth_map, (h, w), invert=invert_depth)
    d_smooth = np.ascontiguousarray(cv2.GaussianBlur(d01, (0, 0), 0.8) if min(h, w) >= 8 else d01, dtype=np.float32)
    if max_disparity_px is None:
        sep = _clamp(separation, 0.0, 0.25)
        disp_px = max(1.0, sep * float(w)) if sep > 0.0 else 0.0
    else:
        disp_px = max(0.0, float(max_disparity_px))
    conv = _clamp(convergence, 0.0, 1.0)
    if disp_px <= 1e-6:
        return bgr.copy(), bgr.copy()
    from core._native import load_native
    native = getattr(load_native(), "of_stereo_warp_eye", None)
    if native is not None:
        bgr_c = np.ascontiguousarray(bgr, dtype=np.uint8)
        d_c = np.ascontiguousarray(d_smooth, dtype=np.float32)
        if bgr_c.ndim == 3 and bgr_c.shape[2] == 3:
            left_out, right_out = np.empty_like(bgr_c), np.empty_like(bgr_c)
            workers = min(16, max(2, os.cpu_count() or 4))
            try:
                ok = (native(bgr_c, d_c, left_out, +0.5, float(disp_px), float(conv), int(workers)) >= 0
                      and native(bgr_c, d_c, right_out, -0.5, float(disp_px), float(conv), int(workers)) >= 0)
            except Exception:
                ok = False
            if ok:
                return np.ascontiguousarray(left_out), np.ascontiguousarray(right_out)
    grids = (np.arange(w, dtype=np.float32)[None, :],
             np.arange(w, dtype=np.uint64)[None, :],
             np.arange(w, dtype=np.int32)[None, :])
    if h * w < 200_000:
        return (np.ascontiguousarray(_warp_eye_stripe(bgr, d_smooth, +0.5, disp_px, conv, *grids)),
                np.ascontiguousarray(_warp_eye_stripe(bgr, d_smooth, -0.5, disp_px, conv, *grids)))
    workers = min(16, max(2, os.cpu_count() or 4))
    stripes_per_eye = max(2, min(workers // 2, h // 64))
    bounds = np.linspace(0, h, stripes_per_eye + 1, dtype=np.int32)
    left_out, right_out = np.empty_like(bgr), np.empty_like(bgr)
    tasks = [(dst, sign, int(bounds[i]), int(bounds[i + 1])) for i in range(stripes_per_eye)
             if int(bounds[i + 1]) > int(bounds[i]) for dst, sign in ((left_out, +0.5), (right_out, -0.5))]
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        list(pool.map(lambda t: t[0][t[2]:t[3]].__setitem__(slice(None), _warp_eye_stripe(
            bgr[t[2]:t[3]], d_smooth[t[2]:t[3]], t[1], disp_px, conv, *grids)), tasks))
    return np.ascontiguousarray(left_out), np.ascontiguousarray(right_out)


def _synthesize_for_mode(image_bgr, depth_map, mode, default_mode, valid_modes, label, kw):
    mode_norm = str(mode or default_mode).strip().lower()
    if mode_norm not in valid_modes:
        raise ValueError(f"Unsupported {label} mode: {mode!r}; expected one of {valid_modes}")
    left_bgr, right_bgr = synthesize_stereo_views(image_bgr, depth_map, **kw)
    return mode_norm, left_bgr, right_bgr


def render_anaglyph(
    image_bgr: np.ndarray, depth_map: np.ndarray, *, mode: str = "red_cyan",
    separation: float = 0.03, max_disparity_px: Optional[float] = None,
    convergence: float = 0.5, invert_depth: bool = False,
) -> np.ndarray:
    """Create a 3-channel BGR uint8 Anaglyph 3D image (``red_cyan`` or ``red_green``)."""
    mode_norm, left_bgr, right_bgr = _synthesize_for_mode(
        image_bgr, depth_map, mode, "red_cyan", ANAGLYPH_MODES, "anaglyph",
        dict(separation=separation, max_disparity_px=max_disparity_px,
             convergence=convergence, invert_depth=invert_depth))
    out = np.empty_like(left_bgr)
    out[:, :, 2], out[:, :, 1] = left_bgr[:, :, 2], right_bgr[:, :, 1]
    out[:, :, 0] = right_bgr[:, :, 0] if mode_norm == "red_cyan" else 0
    return np.ascontiguousarray(out)


def render_stereo_pair(
    image_bgr: np.ndarray, depth_map: np.ndarray, *, mode: str = "parallel",
    separation: float = 0.03, max_disparity_px: Optional[float] = None,
    convergence: float = 0.5, invert_depth: bool = False,
    divider_width: int = 0, divider_bgr: Tuple[int, int, int] = (24, 24, 24),
) -> np.ndarray:
    """Create a side-by-side Stereo Pair image (``parallel`` or ``cross_eyed``)."""
    mode_norm, left_bgr, right_bgr = _synthesize_for_mode(
        image_bgr, depth_map, mode, "parallel", STEREO_PAIR_MODES, "stereo pair",
        dict(separation=separation, max_disparity_px=max_disparity_px,
             convergence=convergence, invert_depth=invert_depth))
    first, second = (left_bgr, right_bgr) if mode_norm == "parallel" else (right_bgr, left_bgr)
    if (div_w := max(0, int(divider_width))) == 0:
        return np.ascontiguousarray(np.concatenate([first, second], axis=1))
    divider = np.empty((first.shape[0], div_w, 3), dtype=np.uint8)
    divider[:, :] = _clamp_rgb(divider_bgr)
    return np.ascontiguousarray(np.concatenate([first, divider, second], axis=1))


def turntable_camera_angles(frame_index: int, options: TurntableOptions) -> Tuple[float, float]:
    """Compute ``(yaw_deg, pitch_deg)`` for a turntable animation frame."""
    t = float(frame_index) / float(max(1, options.frame_count))
    if options.motion_mode == "rock_25":
        return options.start_yaw + 25.0 * math.sin(2.0 * math.pi * t), options.base_pitch
    yaw, pitch = options.start_yaw + 360.0 * t, options.base_pitch
    if options.motion_mode == "orbit_pitch":
        pitch += options.pitch_amplitude * math.sin(2.0 * math.pi * t)
        if abs(options.base_pitch) <= 85.0:
            pitch = _clamp(pitch, -85.0, 85.0)
    return yaw, pitch


def _remove_quiet(path: Optional[str]) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _open_video_writer(base_path: str, fps: int, size: Tuple[int, int], *, strict_container: bool = False):
    root, ext = os.path.splitext(base_path)
    ext_low = ext.lower()
    candidates = ([(".avi", "MJPG"), (".avi", "XVID"), (".mp4", "mp4v")] if ext_low == ".avi"
                  else [(".mp4", "mp4v"), (".mp4", "avc1"), (".avi", "MJPG"), (".avi", "XVID")])
    if strict_container:
        candidates = [(e, c) for e, c in candidates if e == ext_low]
    parent = os.path.dirname(os.path.abspath(base_path))
    for cand_ext, fourcc_str in candidates:
        fd, temp_path = tempfile.mkstemp(suffix=cand_ext, dir=parent or None)
        os.close(fd)
        writer, opened = None, False
        try:
            writer = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*fourcc_str), float(fps), size)
            opened = writer.isOpened()
            if opened:
                return writer, temp_path, base_path if cand_ext == ext_low else root + cand_ext
        except cv2.error:
            continue
        finally:
            if not opened:
                if writer is not None:
                    writer.release()
                _remove_quiet(temp_path)
    if strict_container:
        codecs = "/".join(codec for _, codec in candidates)
        raise RuntimeError(f"No OpenCV codec ({codecs}) is available for {ext_low[1:].upper()} turntable export.")
    raise RuntimeError("No supported OpenCV video codec (mp4v/avc1/MJPG/XVID) is available.")


def _default_turntable_workers(frame_count: int, max_workers: Optional[int] = None) -> int:
    if max_workers is not None:
        return max(1, min(int(max_workers), frame_count))
    return max(1, min(12, os.cpu_count() or 4, frame_count))


def _open_turntable_gif(parent, opts, check_cancelled, render_rgb, write_frames):
    from PIL import GifImagePlugin, Image
    duration_ms = max(20, int(round(1000.0 / opts.fps)))
    fd, temp_path = tempfile.mkstemp(suffix=".gif", dir=parent or None)

    def render_gif(idx):
        rgb = render_rgb(idx)
        check_cancelled()
        with Image.fromarray(rgb) as image:
            return image.quantize(colors=256)

    try:
        with os.fdopen(fd, "wb") as stream:
            def write_gif(idx, frame):
                with frame:
                    if idx == 0:
                        stream.writelines(GifImagePlugin.getheader(frame, info={"loop": 0, "optimize": False})[0])
                    stream.writelines(GifImagePlugin.getdata(frame, duration=duration_ms, include_color_table=idx > 0))

            write_frames(render_gif, write_gif)
            stream.write(b";")
        check_cancelled()
        return temp_path
    except BaseException:
        _remove_quiet(temp_path)
        raise


def export_turntable_video(
    path: str, height_field: np.ndarray, texture: Optional[np.ndarray] = None, *,
    extent: Optional[Tuple[int, int]] = None, colormap_lut: Optional[np.ndarray] = None,
    options: Optional[TurntableOptions] = None, progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None, max_workers: Optional[int] = None,
    protected_sources=(), strict_container: bool = False,
) -> str:
    """Render and export a 3D turntable rotation animation as ``.mp4``/``.avi`` or ``.gif``."""
    if height_field is None:
        raise ValueError("Height field is required for 3D turntable export.")
    opts = (options or TurntableOptions()).normalized()
    check_cancelled = lambda: (_ for _ in ()).throw(Stereo3DExportCancelled("cancelled")) if (should_cancel and should_cancel()) else None
    check_cancelled()
    target = os.path.abspath(str(path))
    parent, sources = os.path.dirname(target), source_paths(protected_sources)
    protect_sources((target,), sources)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(target)[1].lower()
    if strict_container and ext != "." + opts.output_format:
        raise ValueError(f"Turntable export path must end in .{opts.output_format} for the selected format.")
    is_gif = opts.output_format == "gif" or ext == ".gif"
    if not is_gif and (opts.width % 2 or opts.height % 2):
        raise ValueError("Video export requires an even width and height.")

    def check_dest(dest):
        protect_sources((dest,), sources)
        if dest != target and os.path.lexists(dest):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), dest)

    def publish(staging, dest):
        check_dest(dest)
        if dest == target:
            apply_destination_mode(staging, dest)
            protect_sources((dest,), sources)
            os.replace(staging, dest)
            return True
        apply_default_mode(staging, dest)
        return publish_noreplace(staging, dest)

    gif_path = (target if ext == ".gif" else os.path.splitext(target)[0] + ".gif") if is_gif else None
    if gif_path is not None:
        check_dest(gif_path)
    prepared = prepare_heightfield(height_field, mesh_step=opts.mesh_step, invert=opts.invert, extent=extent)
    prepared.vertices(opts.relief)
    if opts.render_mode != "wireframe":
        prepared.shaded_colors(opts.render_mode, opts.relief, opts.lighting, texture, opts.accent_rgb, colormap_lut)
    workers = min(_default_turntable_workers(opts.frame_count, max_workers=max_workers),
                  max(1, (384 * 1024**2) // (40 * opts.width * opts.height + 64 * prepared.target_w * prepared.target_h)))
    frame_count = opts.frame_count

    def render_rgb(idx: int) -> np.ndarray:
        check_cancelled()
        yaw, pitch = turntable_camera_angles(idx, opts)
        rgb = render_heightfield(
            height_field, texture, opts.width, opts.height, yaw=yaw, pitch=pitch, zoom=opts.zoom,
            pan=opts.pan, relief=opts.relief, invert=opts.invert, extent=extent, mesh_step=opts.mesh_step,
            render_mode=opts.render_mode, lighting=opts.lighting, background_rgb=opts.background_rgb,
            accent_rgb=opts.accent_rgb, wireframe_rgb=opts.wireframe_rgb, colormap_lut=colormap_lut, prepared=prepared)
        return np.full((opts.height, opts.width, 3), opts.background_rgb, dtype=np.uint8) if rgb is None else rgb

    def write_frames(render, write):
        def write_one(idx, frame):
            check_cancelled()
            write(idx, frame)
            if progress_callback is not None:
                progress_callback(idx + 1, frame_count)

        if workers == 1:
            for idx in range(frame_count):
                write_one(idx, render(idx))
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending, next_submit = {}, 0
            try:
                for idx in range(frame_count):
                    while next_submit < frame_count and len(pending) < 2 * workers:
                        check_cancelled()
                        pending[next_submit] = pool.submit(render, next_submit)
                        next_submit += 1
                    check_cancelled()
                    write_one(idx, pending.pop(idx).result())
            finally:
                for future in pending.values():
                    future.cancel()

    if is_gif:
        temp_path = _open_turntable_gif(parent, opts, check_cancelled, render_rgb, write_frames)
        try:
            if publish(temp_path, gif_path):
                temp_path = None
            return gif_path
        finally:
            _remove_quiet(temp_path)
    writer, temp_path, final_path = _open_video_writer(target, opts.fps, (opts.width, opts.height), strict_container=strict_container)
    try:
        check_dest(final_path)
        write_frames(lambda idx: cv2.cvtColor(render_rgb(idx), cv2.COLOR_RGB2BGR), lambda _, f: writer.write(f))
        writer.release()
        writer = None
        validate_opencv_video(temp_path, (opts.width, opts.height), frame_count, check_cancel=check_cancelled)
        check_cancelled()
        if publish(temp_path, final_path):
            temp_path = None
        return final_path
    finally:
        if writer is not None:
            writer.release()
        _remove_quiet(temp_path)
