"""Sharpness, depth-map, missing-data tint, and preview-hold overlay mixin for RetouchDialog."""
from __future__ import annotations

import weakref

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import QComboBox, QGridLayout, QLabel, QSpinBox, QWidget

from dialogs._retouch_ui import _retouch_attr
from dialogs._retouch_widgets import _ensure_bgr
from dialogs._retouch_workers import _DepthMapWorker, _SharpnessWorker
from locales import trans
from ui._qt_builders import repolish
from ui.styles import tokens
from utils.colormap import get_lut, lut_preview_bgr
from utils.design_tokens import SPACE


class _RetouchOverlaysMixin:
    """Before/source hold preview, sharpness/depth overlay workers, and missing-data tinting."""

    def _set_preview_state(self, mode: str | None) -> None:
        self.preview_mode = self._preview_owner = mode
        self.btn_before.setDown(mode == "before")
        self.result_canvas.update()
        self._update_controls()

    def _press_preview(self, mode: str) -> None:
        if not self._stroke_busy and self.preview_mode is None:
            self._set_preview_state(mode)

    def _release_preview(self, mode: str) -> None:
        if self.preview_mode == mode:
            self._set_preview_state(None)

    def _clear_preview(self) -> None:
        self._held_keys.discard(Qt.Key.Key_Tab)
        self._held_keys.discard(Qt.Key.Key_Alt)
        if self.preview_mode is not None:
            self._set_preview_state(None)

    @property
    def preview_active(self) -> bool:
        return self.preview_mode is not None

    def _set_overlay_state(self, label, state: str, prefix: str) -> None:
        if label is None:
            return
        key = {"computing": f"{prefix}_computing", "failed": f"{prefix}_failed"}.get(state)
        if key is None:
            label.setVisible(False)
            label.setText("")
            return
        label.setText(trans.t(key))
        label.setProperty("overlayState", "failed" if state == "failed" else "")
        repolish(label)
        label.setVisible(True)

    def _launch_overlay_worker(self, worker, worker_attr: str, req_attr: str, cb_attr: str,
                               registry: set, ready_slot, failed_slot, finished_slot,
                               progress_slot=None) -> None:
        setattr(self, worker_attr, worker)
        worker.ready.connect(ready_slot)
        worker.failed.connect(failed_slot)
        if progress_slot is not None:
            worker.progress.connect(progress_slot)
        registry.add(worker)
        worker.finished.connect(lambda w=worker: registry.discard(w))
        dialog_ref, request = weakref.ref(self), getattr(self, req_attr)

        def finished():
            dialog = dialog_ref()
            if dialog is not None and not dialog._closing:
                finished_slot(request)

        setattr(self, cb_attr, finished)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_overlay_failed(self, req_attr: str, state_fn, label, request: int, error: str) -> None:
        if not self._closing and request == getattr(self, req_attr):
            state_fn("failed")
            label.setToolTip(error)

    def _on_overlay_finished(self, req_attr: str, worker_attr: str, started_attr: str,
                             has_data: bool, checked: bool, state_fn, request: int) -> None:
        if self._closing or request != getattr(self, req_attr):
            return
        setattr(self, worker_attr, None)
        if not has_data:
            setattr(self, started_attr, False)
            state_fn("failed")
        else:
            state_fn("ready" if checked else "")

    def _toggle_sharpness(self, checked: bool) -> None:
        if checked and not self._sharpness_started:
            self._start_sharpness_worker()
        self._set_sharp_state("computing" if checked and not self._sharpness_maps
                              else ("ready" if checked else ""))
        self._render_source_overlay()

    def _set_sharp_state(self, state: str) -> None:
        """Show computing or failure; a finished overlay needs no extra label."""
        self._set_overlay_state(self.lbl_sharp_state, state, "retouch_sharp")

    def _start_sharpness_worker(self) -> None:
        self._sharpness_started = True
        self._sharpness_request += 1
        worker_cls = _retouch_attr("_SharpnessWorker", _SharpnessWorker)
        registry = _retouch_attr("_SHARPNESS_WORKERS")
        worker = worker_cls(
            self.doc.frames, self._sharpness_request,
            navigation_previews=getattr(self.doc, "source_navigation_previews", None),
            linear_dng_metadata=getattr(getattr(self.doc, "context", None), "linear_dng_metadata", None))
        self._launch_overlay_worker(
            worker, "_sharpness_worker", "_sharpness_request", "_sharpness_finished_callback",
            registry, self._on_sharpness_ready,
            lambda req, err: self._on_overlay_failed(
                "_sharpness_request", self._set_sharp_state, self.lbl_sharp_state, req, err),
            lambda req: self._on_overlay_finished(
                "_sharpness_request", "_sharpness_worker", "_sharpness_started",
                bool(self._sharpness_maps), self.chk_sharp.isChecked(), self._set_sharp_state, req),
            self._on_sharpness_progress)

    def _on_sharpness_progress(self, request: int, done: int, total: int) -> None:
        if (not self._closing and request == self._sharpness_request
                and self.chk_sharp.isChecked() and not self._sharpness_maps
                and self.lbl_sharp_state is not None):
            self.lbl_sharp_state.setText(f"{trans.t('retouch_sharp_computing')} ({done}/{total})")
            self.lbl_sharp_state.setProperty("overlayState", "")
            repolish(self.lbl_sharp_state)
            self.lbl_sharp_state.setVisible(True)

    def _on_sharpness_ready(self, request: int, maps) -> None:
        if self._closing or request != self._sharpness_request:
            return
        self._sharpness_maps = maps or {}
        if self.chk_sharp.isChecked() and self._source_display is not None:
            self._set_sharp_state("ready")
            self._render_source_overlay()

    def _build_depth_overlay_controls(self) -> QWidget:
        from utils.settings_store import get_settings

        colormap_key = _retouch_attr("_DEPTH_COLORMAP_KEY", "retouch/depth_colormap")
        opacity_key = _retouch_attr("_DEPTH_OPACITY_KEY", "retouch/depth_opacity_percent")
        opacity_default = _retouch_attr("_DEPTH_OPACITY_DEFAULT", 45)
        settings, table = get_settings(), trans.translations.get(trans.current_lang, {})
        self.depth_colormap = QComboBox()
        for name in ("turbo", "viridis", "plasma", "inferno", "magma"):
            rgb = cv2.cvtColor(lut_preview_bgr(get_lut(name), width=40, height=10), cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                          QImage.Format.Format_RGB888).copy()
            self.depth_colormap.addItem(
                QIcon(QPixmap.fromImage(qimg)), str(table.get(f"depth_colormap_{name}") or name.title()), name)
        self.depth_colormap.setCurrentIndex(
            max(0, self.depth_colormap.findData(settings.value(colormap_key, "turbo"))))

        self.depth_opacity = QSpinBox()
        self.depth_opacity.setRange(0, 100)
        self.depth_opacity.setSingleStep(5)
        self.depth_opacity.setSuffix("%")
        self.depth_opacity.setKeyboardTracking(False)
        try:
            opacity = settings.value(opacity_key, opacity_default, type=int)
        except (TypeError, ValueError):
            opacity = opacity_default
        self.depth_opacity.setValue(opacity)

        controls = QWidget()
        rows = QGridLayout(controls)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(SPACE["xs"])
        rows.setColumnStretch(1, 1)
        for row, (key, widget) in enumerate((("depth_colormap", self.depth_colormap),
                                             ("watermark_opacity", self.depth_opacity))):
            label = QLabel(trans.t(key))
            label.setWordWrap(True)
            label.setBuddy(widget)
            rows.addWidget(label, row, 0)
            rows.addWidget(widget, row, 1)
        self.depth_colormap.currentIndexChanged.connect(
            lambda _i=0: (get_settings().setValue(colormap_key, self.depth_colormap.currentData()),
                          self._depth_style_timer.start()))
        self.depth_opacity.valueChanged.connect(
            lambda v=0: (get_settings().setValue(opacity_key, v), self.result_canvas.update()))
        controls.hide()
        return controls

    def _toggle_depth_map(self, checked: bool) -> None:
        if checked and self._depth_overlay_pixmap is None:
            overlay = self.doc.overlay_depth_index(max_side=1024)
            if overlay is not None:
                self._apply_depth_map_data(*overlay)
            elif not self._depth_map_started:
                self._start_depth_map_worker()
        self._set_depth_state("computing" if checked and self._depth_overlay_pixmap is None
                              else ("ready" if checked else ""))
        self.result_canvas.update()
        self._update_status()

    def _set_depth_state(self, state: str) -> None:
        label = getattr(self, "lbl_depth_state", None)
        if label is not None:
            self.depth_overlay_controls.setVisible(state == "ready")
            self._set_overlay_state(label, state, "retouch_depth")

    def _apply_depth_map_data(self, idx_map, origin, valid_mask) -> None:
        if idx_map is None or self.doc is None:
            return
        ih, iw = idx_map.shape[:2]
        step = max(1, (max(ih, iw) + 1023) // 1024)
        idx_small = idx_map[::step, ::step] if step > 1 else idx_map
        valid_small = valid_mask[::step, ::step] if (valid_mask is not None and step > 1) else valid_mask
        n = max(1, self.doc.frame_count)
        norm = (np.zeros(idx_small.shape[:2], dtype=np.uint8) if n <= 1
                else np.clip(idx_small.astype(np.float32) * np.float32(255.0 / float(n - 1)),
                             np.float32(0.0), np.float32(255.0)).astype(np.uint8))
        ox, oy = int(origin[0]), int(origin[1])
        if getattr(self.doc.context, "rendered_depth", None) is not None and self.doc.frames:
            target_w, target_h = self.doc.frames[0].width, self.doc.frames[0].height
        else:
            target_w, target_h = self.doc.width - ox, self.doc.height - oy
        ch, cw = norm.shape
        if valid_small is not None and valid_small.shape[:2] != (ch, cw):
            valid_small = cv2.resize(valid_small.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST)
        self._depth_overlay_levels = norm
        self._depth_overlay_valid = None if valid_small is None else np.ascontiguousarray(valid_small, dtype=bool)
        self._depth_overlay_bounds = (ox, oy, int(target_w), int(target_h))
        self._render_depth_overlay()

    def _render_depth_overlay(self) -> None:
        levels = self._depth_overlay_levels
        if levels is None or self._closing:
            return
        palette_id = self.depth_colormap.currentData()
        if self._depth_overlay_pixmap is not None and self._depth_overlay_palette == palette_id:
            self.result_canvas.update()
            return
        ch, cw = levels.shape
        image = QImage(cw, ch, QImage.Format.Format_RGBA8888)
        pixels = image.bits()
        pixels.setsize(image.sizeInBytes())
        rgba = np.frombuffer(pixels, dtype=np.uint8).reshape(ch, cw, 4)
        color = cv2.applyColorMap(levels, get_lut(palette_id).reshape(256, 1, 3))
        cv2.cvtColor(color, cv2.COLOR_BGR2RGBA, dst=rgba)
        if self._depth_overlay_valid is None:
            rgba[..., 3] = 255
        else:
            np.multiply(self._depth_overlay_valid, np.uint8(255), out=rgba[..., 3])
        self._depth_overlay_pixmap = QPixmap.fromImage(image)
        self._depth_overlay_palette = palette_id
        self.result_canvas.update()

    def _start_depth_map_worker(self) -> None:
        self._depth_map_started = True
        self._depth_map_request += 1
        worker_cls = _retouch_attr("_DepthMapWorker", _DepthMapWorker)
        registry = _retouch_attr("_DEPTH_MAP_WORKERS")
        worker = worker_cls(self.doc, self._depth_map_request)
        self._launch_overlay_worker(
            worker, "_depth_map_worker", "_depth_map_request", "_depth_map_finished_callback",
            registry, self._on_depth_map_ready,
            lambda req, err: self._on_overlay_failed(
                "_depth_map_request", self._set_depth_state, self.lbl_depth_state, req, err),
            lambda req: self._on_overlay_finished(
                "_depth_map_request", "_depth_map_worker", "_depth_map_started",
                self._depth_overlay_pixmap is not None, self.chk_depth_map.isChecked(),
                self._set_depth_state, req))

    def _on_depth_map_ready(self, request: int, idx_map, origin, valid_mask) -> None:
        if self._closing or request != self._depth_map_request:
            return
        self._apply_depth_map_data(idx_map, origin, valid_mask)
        if self.chk_depth_map.isChecked():
            self._set_depth_state("ready")
            self._update_status()

    def _tint_missing(self, display, region=None):
        """Tint the missing-data classes into an 8-bit display patch."""
        fill = self.doc.background_fill
        if fill is None or not self.chk_missing.isChecked():
            return display
        y0, y1, x0, x1 = region or (0, display.shape[0], 0, display.shape[1])
        out = display.astype(np.float32)
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        for _name, layer, colour in fill.missing.layers():
            amount = layer[y0:y1, x0:x1].astype(np.float32) * (0.6 / 255.0)
            if amount.any():
                out += (np.array(colour, np.float32) - out) * amount[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def _tint(self, display, region=None):
        """The result with the missing data and the changed places marked, where that is switched on."""
        display = self._tint_missing(display, region)
        if not self.chk_changes.isChecked():
            return display
        from utils._retouch_changes import tint_changes
        accent = QColor(tokens()["accent"])
        y0, y1, x0, x1 = region or (0, self.doc.height, 0, self.doc.width)
        return tint_changes(_ensure_bgr(display), self.doc, (slice(y0, y1), slice(x0, x1)), self._display_image,
                            (accent.blue(), accent.green(), accent.red()))

    def _toggle_changes(self, _checked: bool) -> None:
        self._refresh_result_display()

    def _toggle_missing(self, _checked: bool) -> None:
        self._refresh_result_display()
        self._update_controls()
