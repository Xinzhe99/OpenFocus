"""Options dialog for exporting a single-file interactive HTML5 / WebGL 3D viewer."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from PyQt6.QtCore import QLocale
from PyQt6.QtWidgets import QCheckBox, QDialog, QLabel, QLineEdit

from core.html_3d_export import (
    HTML_3D_MOTION_MODES,
    Html3DExportCancelled,
    Html3DOptions,
    estimate_html_3d_size,
    has_cached_html_3d_estimate,
)
from core.stereo_3d_export import LightingSettings, RENDER_MODES
from dialogs.html_animation import AsyncEstimator, add_combo_row, add_ok_cancel_buttons, init_export_form
from locales import trans
from ui._qt_builders import make_slider_row

_DEFAULT_3D_ESTIMATOR = estimate_html_3d_size


class Html3DExportDialog(QDialog):
    """Configure geometry, texture, and initial viewer options for HTML5 3D export."""

    def __init__(
        self, parent=None, *, source_shape: Optional[Tuple[int, int]] = None,
        has_texture: bool = True, height: Optional[np.ndarray] = None,
        texture: Optional[np.ndarray] = None, extent: Optional[Tuple[int, int]] = None,
        default_render_mode: str = "textured", default_title: str = "OpenFocus Interactive 3D Model",
    ):
        super().__init__(parent)
        self._height, self._texture, self._extent = height, texture, extent
        self._source_shape = height.shape if height is not None else source_shape
        self._has_texture = texture is not None if height is not None else has_texture
        self._estimator = AsyncEstimator(self, 150, self._build_estimate_task, self._on_estimate_finished)

        layout, form = init_export_form(self, "html_3d_dialog_title", 450, "html_3d_dialog_hint")
        self.grid_combo = add_combo_row(
            form, "html_3d_mesh_detail",
            [(trans.t(f"html_3d_detail_{p}"), p) for p in (256, 384, 512, 768)], current_index=1,
        )
        self.lbl_mesh_estimate = QLabel("", wordWrap=True)
        self.lbl_mesh_estimate.setObjectName("mutedLabel")
        self.tex_width_combo = add_combo_row(
            form, "html_3d_texture_width",
            [("1024 px", 1024), ("1280 px", 1280), ("1920 px", 1920), (trans.t("html_anim_original_size"), 0)],
            current_index=1,
        )
        self.format_combo = add_combo_row(form, "html_anim_format", [("WebP", "webp"), ("JPEG", "jpeg")])

        q_row, self.quality_slider, self.quality_value = make_slider_row(
            70, 96, 86, format_value=lambda v: f"{v}%", label_width=38,
        )
        form.addRow(trans.t("html_anim_quality"), q_row)
        form.addRow("", self.lbl_mesh_estimate)

        self.mode_combo = add_combo_row(
            form, "depth_3d_render_mode",
            [(trans.t(k), m) for m, k in (
                ("textured", "depth_3d_mode_textured"), ("shaded_clay", "depth_3d_mode_clay"),
                ("depth_color", "depth_3d_mode_depth_color"), ("wireframe", "depth_3d_mode_wireframe"),
                ("textured_wireframe", "depth_3d_mode_textured_wireframe"),
            )],
            current_data=default_render_mode,
        )
        self.motion_combo = add_combo_row(
            form, "depth_3d_motion_mode",
            [(trans.t(k), m) for m, k in (
                ("off", "html_3d_motion_off"), ("turntable_360", "depth_3d_motion_360"),
                ("rock_25", "depth_3d_motion_rock"), ("orbit_pitch", "depth_3d_motion_orbit_pitch"),
            )],
        )
        self.theme_combo = add_combo_row(
            form, "html_3d_theme_label",
            [(trans.t(f"html_3d_theme_{t}"), t) for t in ("dark", "light", "auto")],
        )
        self.title_edit = QLineEdit(default_title or "OpenFocus Interactive 3D Model")
        form.addRow(trans.t("html_anim_title_label"), self.title_edit)
        self.footer_chk = QCheckBox(trans.t("html_anim_show_footer"), checked=True)
        form.addRow("", self.footer_chk)

        if not self._has_texture:
            for w in (self.tex_width_combo, self.format_combo, self.quality_slider):
                w.setEnabled(False)
        for sig in (
            self.grid_combo.currentIndexChanged, self.tex_width_combo.currentIndexChanged,
            self.format_combo.currentIndexChanged, self.quality_slider.valueChanged,
            self.title_edit.textChanged, self.footer_chk.toggled,
        ):
            sig.connect(self._queue_estimate)
        add_ok_cancel_buttons(self, layout, accept_key="html_anim_export_btn", help_topic="depth_export")
        self._queue_estimate()

    def showEvent(self, event):
        super().showEvent(event)
        self._queue_estimate()

    def hideEvent(self, event):
        self._estimator.cancel()
        super().hideEvent(event)

    def done(self, result):
        self._estimator.cancel()
        self._estimator.cache.clear()
        super().done(result)

    def _apply_estimate(self, gw: int, gh: int, size: int) -> None:
        tris = (gw - 1) * (gh - 1) * 2
        self.lbl_mesh_estimate.setText(f"{gw} × {gh} · {tris:,} △ · ≈ {QLocale().formattedDataSize(size, 1)}")

    def _queue_estimate(self) -> None:
        self._estimator.cancel()
        if self._height is None:
            self._show_grid_dimensions()
            return
        if not self.isVisible():
            return
        opts = self.build_options()
        if (estimate_html_3d_size is _DEFAULT_3D_ESTIMATOR
                and has_cached_html_3d_estimate(
                    self._height, self._texture, extent=self._extent, options=opts, cache=self._estimator.cache,
                )):
            try:
                gw, gh, size = estimate_html_3d_size(
                    self._height, self._texture, extent=self._extent, options=opts, cache=self._estimator.cache,
                )
            except (cv2.error, ValueError, OSError, RuntimeError, MemoryError):
                self._show_grid_dimensions()
            else:
                self._apply_estimate(gw, gh, size)
            return
        self.lbl_mesh_estimate.setText("…")
        self._estimator.schedule()

    def _build_estimate_task(self):
        if self._height is None:
            return None
        return (
            estimate_html_3d_size, (self._height, self._texture),
            {"extent": self._extent, "options": self.build_options()}, False, (Html3DExportCancelled,),
        )

    def _on_estimate_finished(self, result, error) -> None:
        if error is not None or result is None:
            self._show_grid_dimensions()
            return
        gw, gh, size = result
        self._apply_estimate(int(gw), int(gh), int(size))

    def _show_grid_dimensions(self) -> None:
        preset = int(self.grid_combo.currentData() or 384)
        if self._source_shape and min(self._source_shape) >= 2:
            sh, sw = self._source_shape[:2]
            if sw >= sh:
                gw, gh = min(sw, preset), max(2, min(sh, int(round(min(sw, preset) * (sh / float(sw))))))
            else:
                gh, gw = min(sh, preset), max(2, min(sw, int(round(min(sh, preset) * (sw / float(sh))))))
            self.lbl_mesh_estimate.setText(f"{gw} × {gh} · {(gw - 1) * (gh - 1) * 2:,} △")
        else:
            self.lbl_mesh_estimate.setText(f"≤ {preset} × {preset}")

    def build_options(
        self, *, initial_yaw: float = -35.0, initial_pitch: float = 42.0, initial_zoom: float = 1.0,
        relief: float = 0.15, invert_depth: bool = False, lighting: Optional[LightingSettings] = None,
        physical_z_range_um: Optional[Tuple[float, float]] = None, pixel_size_um: Optional[float] = None,
        colormap_name: str = "", pan: Tuple[float, float] = (0.0, 0.0),
    ) -> Html3DOptions:
        mode = str(self.mode_combo.currentData() or "textured")
        motion = str(self.motion_combo.currentData() or "off")
        return Html3DOptions(
            max_grid_size=int(self.grid_combo.currentData() or 384),
            max_texture_width=int(self.tex_width_combo.currentData() or 0),
            image_format=str(self.format_combo.currentData() or "webp"),
            quality=int(self.quality_slider.value()),
            render_mode=mode if mode in RENDER_MODES else "textured",
            relief=float(relief), initial_yaw=float(initial_yaw),
            initial_pitch=float(initial_pitch), initial_zoom=float(initial_zoom),
            auto_motion=motion if motion in HTML_3D_MOTION_MODES else "off",
            lighting=lighting or LightingSettings(),
            title=self.title_edit.text().strip() or "OpenFocus Interactive 3D Model",
            theme=str(self.theme_combo.currentData() or "dark"),
            show_footer=self.footer_chk.isChecked(), invert_depth=bool(invert_depth),
            physical_z_range_um=physical_z_range_um, pixel_size_um=pixel_size_um,
            colormap_name=colormap_name, language=trans.current_lang, pan=pan,
        ).normalized()
