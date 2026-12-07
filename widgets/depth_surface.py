"""Interactive 3D heightfield preview with cached geometry and adaptive LOD."""
from __future__ import annotations

from dataclasses import replace
import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtWidgets import QSizePolicy, QWidget

from core.stereo_3d_export import (
    LightingSettings,
    PreparedHeightfield,
    RENDER_MODES,
    prepare_heightfield,
    render_heightfield,
)


class DepthSurface(QWidget):
    """Software-rasterised 3D view of a height field with multi-light shading."""

    _TARGET_INTERACTIVE_MS = 16.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._height = self._texture = self._extent = self._colormap_lut = self._cache = None
        self._yaw, self._pitch, self._zoom, self._pan_offset = -35.0, 45.0, 1.0, (0.0, 0.0)
        self._relief, self._invert, self._interactive = 0.15, False, False
        self._drag, self._drag_button = None, Qt.MouseButton.NoButton
        self._mesh_step, self._render_mode, self._lighting = 60, "textured", LightingSettings()
        self._prepared_cache: Dict[Tuple[int, bool], PreparedHeightfield] = {}
        self._last_render_ms, self._adaptive_lod_step = 0.0, None
        self._refine_timer = QTimer(self, singleShot=True, interval=140)
        self._refine_timer.timeout.connect(self._finish_interactive_refine)

    def _invalidate(self) -> None:
        self._cache = None
        self.update()

    def _end_interactive(self) -> None:
        self._interactive = False
        self._refine_timer.stop()
        self._invalidate()

    def set_surface(self, height, texture=None, extent=None) -> None:
        """`height` is (h, w) in [0, 1]; `texture` is optional BGR uint8."""
        self._height = None if height is None else np.asarray(height, np.float32)
        self._texture, self._extent = texture, extent
        self._prepared_cache.clear()
        self._adaptive_lod_step = None
        self._invalidate()

    def set_colormap_lut(self, lut: Optional[np.ndarray]) -> None:
        self._colormap_lut = None if lut is None else np.asarray(lut, np.uint8)
        self._invalidate()

    def set_relief(self, relief: float) -> None:
        if (val := float(relief)) != self._relief:
            self._relief = val
            self._invalidate()

    def set_invert(self, invert: bool) -> None:
        if (flag := bool(invert)) != self._invert:
            self._invert = flag
            self._invalidate()

    def set_render_mode(self, mode: str) -> None:
        norm = str(mode or "textured").strip().lower()
        norm = norm if norm in RENDER_MODES else "textured"
        if norm != self._render_mode:
            self._render_mode = norm
            self._invalidate()

    def render_mode(self) -> str:
        return self._render_mode

    def lighting(self) -> LightingSettings:
        return self._lighting

    def set_lighting(self, lighting: LightingSettings) -> None:
        if (norm := lighting.normalized()) != self._lighting:
            self._lighting = norm
            self._invalidate()

    def set_key_azimuth(self, degrees: float) -> None:
        self.set_lighting(replace(self._lighting, key_azimuth=float(degrees)))

    def set_key_elevation(self, degrees: float) -> None:
        self.set_lighting(replace(self._lighting, key_elevation=float(degrees)))

    def set_key_intensity(self, intensity: float) -> None:
        self.set_lighting(replace(self._lighting, key_intensity=float(intensity)))

    def set_fill_intensity(self, intensity: float) -> None:
        self.set_lighting(replace(self._lighting, fill_intensity=float(intensity)))

    def set_ambient(self, ambient: float) -> None:
        self.set_lighting(replace(self._lighting, ambient=float(ambient)))

    def set_interactive(self, active: bool) -> None:
        if (flag := bool(active)) == self._interactive:
            return
        self._interactive = flag
        if not flag:
            self._end_interactive()

    def is_interactive(self) -> bool:
        return self._drag is not None or self._interactive

    def _finish_interactive_refine(self) -> None:
        if self._interactive and self._drag is None:
            self._end_interactive()

    def camera_state(self) -> tuple[float, float, float]:
        return (float(self._yaw), float(self._pitch), float(self._zoom))

    def pan_offset(self) -> tuple[float, float]:
        return self._pan_offset

    def set_camera_state(self, yaw: float, pitch: float, zoom: float, pan: tuple[float, float] = (0.0, 0.0)) -> None:
        if not all(map(math.isfinite, (yaw, pitch, zoom, *pan))):
            return
        self._yaw, self._pitch = math.remainder(yaw, 360.0), math.remainder(pitch, 360.0)
        self._zoom, self._pan_offset = max(0.2, min(6.0, zoom)), pan
        self._invalidate()

    def reset_view(self) -> None:
        self._interactive = False
        self._refine_timer.stop()
        self.set_camera_state(-35.0, 45.0, 1.0)

    def mousePressEvent(self, event):  # noqa: N802
        if (button := event.button()) not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return event.ignore()
        self._drag, self._drag_button = event.position(), button
        self._refine_timer.stop()
        event.accept()

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._drag is None:
            return
        d, self._drag = event.position() - self._drag, event.position()
        if self._drag_button == Qt.MouseButton.MiddleButton or (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            edge = max(1, min(self.width(), self.height()))
            self._pan_offset = (self._pan_offset[0] + d.x() / edge, self._pan_offset[1] + d.y() / edge)
        else:
            self._yaw = math.remainder(self._yaw + d.x() * 0.6, 360.0)
            self._pitch = math.remainder(self._pitch + d.y() * 0.6, 360.0)
        self.update()

    def mouseReleaseEvent(self, event):  # noqa: N802
        if self._drag is None or event.button() != self._drag_button:
            return event.ignore()
        self._drag, self._drag_button = None, Qt.MouseButton.NoButton
        self._end_interactive()
        event.accept()

    def wheelEvent(self, event):  # noqa: N802
        if (delta := event.angleDelta().y()) == 0:
            return event.ignore()
        if (zoom := max(0.2, min(6.0, self._zoom * (1.15 if delta > 0 else 1 / 1.15)))) != self._zoom:
            self._zoom, self._interactive = zoom, True
            self._refine_timer.start()
            self._invalidate()
        event.accept()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._cache = None
        if self._height is not None and self.isVisible():
            self._interactive = True
            self._refine_timer.start()
        self.update()

    def paintEvent(self, event):  # noqa: N802
        from ui.styles import tokens

        theme = tokens()
        background, wireframe = theme["inspectionCanvas"], theme.get("curveLine", theme["accent"])
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(background))
        if self._height is None:
            from locales import trans

            p.setPen(QColor(theme["canvasText"]))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, trans.t("depth_no_map_yet"))
        elif (image := self._render_cached(background, theme["accent"], wireframe)) is not None and not image.isNull():
            p.drawImage(self.rect(), image)
        p.end()

    def set_detail(self, percent: int) -> None:
        if (step := max(20, min(100, int(percent)))) != self._mesh_step:
            self._mesh_step, self._adaptive_lod_step = step, None
            self._invalidate()

    def _interactive_mesh_step(self) -> int:
        base = max(20, min(self._mesh_step, max(20, self._mesh_step // 2)))
        if self._adaptive_lod_step is not None:
            return max(20, min(base, self._adaptive_lod_step))
        if self._height is not None and (pixels := self._height.shape[0] * self._height.shape[1]) > 0:
            return max(20, min(base, int(round(((32_000.0 / float(pixels)) ** 0.5) * 100.0 / 5.0) * 5)))
        return base

    def _get_prepared(self, mesh_step: int) -> Optional[PreparedHeightfield]:
        if self._height is None:
            return None
        key = (int(mesh_step), bool(self._invert))
        if (prep := self._prepared_cache.get(key)) is None:
            if len(self._prepared_cache) >= 4:
                self._prepared_cache.pop(next(iter(self._prepared_cache)))
            prep = self._prepared_cache[key] = prepare_heightfield(
                self._height, mesh_step=mesh_step, invert=self._invert, extent=self._extent,
            )
        return prep

    def _camera_key(self, background, accent, wireframe):
        l = self._lighting
        return (
            round(self._yaw, 1), round(self._pitch, 1), round(self._zoom, 3), self._pan_offset,
            self.width(), self.height(), round(self._relief, 4), bool(self._invert),
            id(self._texture), id(self._colormap_lut), self._mesh_step, self.is_interactive(),
            self._render_mode, round(l.key_azimuth, 1), round(l.key_elevation, 1),
            round(l.key_intensity, 3), round(l.fill_intensity, 3), round(l.ambient, 3),
            background, accent, wireframe,
        )

    def _render_cached(self, background, accent, wireframe=None):
        wf = wireframe or accent
        key = self._camera_key(background, accent, wf)
        if (cached := getattr(self, "_cache", None)) is not None and cached[0] == key:
            return cached[1]
        interactive = self.is_interactive()
        step = self._interactive_mesh_step() if interactive else self._mesh_step
        t0 = time.perf_counter()
        image, buf = self._rasterise_with_buf(background, accent, wireframe=wf, mesh_step=step, fast_fill=interactive)
        self._last_render_ms = (time.perf_counter() - t0) * 1000.0
        if interactive:
            if self._last_render_ms > self._TARGET_INTERACTIVE_MS * 1.4 and step > 20:
                self._adaptive_lod_step = max(20, step - 5)
        else:
            self._cache = (key, image, buf)
        return image

    def _rasterise(self, background, accent, wireframe=None, mesh_step: int = None):
        return self._rasterise_with_buf(
            background, accent, wireframe=wireframe, mesh_step=mesh_step, fast_fill=self.is_interactive(),
        )[0]

    def _rasterise_with_buf(self, background, accent, wireframe=None, mesh_step: int = None, fast_fill: bool = False):
        w, h = max(1, self.width()), max(1, self.height())
        step = self._mesh_step if mesh_step is None else int(mesh_step)
        if (prep := self._get_prepared(step)) is None:
            return None, None
        bg_c, ac_c, wf_c = QColor(background), QColor(accent), QColor(wireframe or accent)
        rgb = render_heightfield(
            self._height, self._texture, w, h, yaw=self._yaw, pitch=self._pitch, zoom=self._zoom,
            pan=self._pan_offset, relief=self._relief, invert=self._invert, extent=self._extent,
            mesh_step=step, render_mode=self._render_mode, lighting=self._lighting,
            background_rgb=(bg_c.red(), bg_c.green(), bg_c.blue()),
            accent_rgb=(ac_c.red(), ac_c.green(), ac_c.blue()),
            wireframe_rgb=(wf_c.red(), wf_c.green(), wf_c.blue()) if self._render_mode == "wireframe" else None,
            colormap_lut=self._colormap_lut, prepared=prep, fast_fill=fast_fill,
        )
        if rgb is None:
            return None, None
        img = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
        img._backing_buffer = rgb
        return img, rgb
