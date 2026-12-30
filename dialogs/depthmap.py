"""Depth-map viewer/exporter with pseudo-color customization.

Computes a focus-position map with the selected algorithm's own activity
measure (core.depth_map), previews it colorized, and exports visualizations,
frame indices, or an image assembled from the selected source frames. Custom
color schemes are interpolated from user color stops and persisted in QSettings.
"""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import QDialog, QLabel

from constants import RESOURCE_PREFERENCE_DEFAULT
from controllers.output_manager import workspace_fusions
from core.algorithms import (
    FUSION_DEFAULT, alignment_steps, depth_algorithms, desktop_registration_parameters,
    get_fusion, get_fusion_or_none, registration_parameter_specs, resolve_fusion_parameters,
)
from core.depth_measurement import measure_step, sample_profile
from dialogs._depthmap_calibration import _DepthMapCalibrationMixin
from dialogs._depthmap_export import (
    DepthImageExportWorker, DepthProductExportWorker, Html3DExportWorker, MeshExportWorker,
    Stereo3DExportWorker, TurntableExportWorker, _DepthMapExportMixin, _Surface3DExportWorker,
)
from dialogs._depthmap_widgets import (
    _CustomSchemeDialog, _DEFAULT_METHOD_COLORMAP, _DepthMapUiBuilderMixin, _GradientBar,
    _cfg_widget, _contrasting_text_color, _draw_depth_export_pixmap, _lut_to_pixmap,
    _make_depth_export_icon,
)
from dialogs._depthmap_workers import (
    DepthVisualWorker, DepthWorker, _BaseWorker, _ORPHAN_WORKERS, _depth_color_pixels,
    _downsample_depth_inputs, _orphan_worker, _paste_roi_canvas, _stereo_color_texture,
)
from locales import trans
from ui._qt_builders import make_vbox
from ui.algorithm_combo import apply_method_availability, desktop_alignment_lock_reason, selected_item_enabled
from ui.file_dialogs import FileDialog
from ui.ui_utils import ask_confirmation
from utils import colormap as cmap
from utils.image_utils import imwrite_auto
from utils.layered_tiff import source_paths
from utils.logging_setup import log_action
from utils.settings_store import get_settings, image_save_dir, remember_image_save
from widgets.stepper import StepperSpinBox
from widgets.workspace import WorkspaceSplitter

__all__ = [
    "DepthMapDialog",
    "DepthWorker",
    "DepthVisualWorker",
    "MeshExportWorker",
    "Stereo3DExportWorker",
    "TurntableExportWorker",
    "Html3DExportWorker",
    "DepthProductExportWorker",
    "DepthImageExportWorker",
    "FileDialog",
    "ask_confirmation",
    "get_settings",
    "image_save_dir",
    "remember_image_save",
    "imwrite_auto",
    "measure_step",
    "sample_profile",
    "_DEFAULT_METHOD_COLORMAP",
    "_ORPHAN_WORKERS",
    "_orphan_worker",
    "_BaseWorker",
    "_Surface3DExportWorker",
    "_GradientBar",
    "_CustomSchemeDialog",
    "_depth_color_pixels",
    "_stereo_color_texture",
    "_downsample_depth_inputs",
    "_paste_roi_canvas",
    "_draw_depth_export_pixmap",
    "_make_depth_export_icon",
    "_lut_to_pixmap",
    "_cfg_widget",
    "_contrasting_text_color",
]


class DepthMapDialog(_DepthMapUiBuilderMixin, _DepthMapCalibrationMixin, _DepthMapExportMixin, QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("depth_dialog_title"))
        self.window_main = parent
        self._index01 = self._map_method = self._worker = self._worker_outcome = self._export_worker = None
        self._export_outcome = self._visual_worker = self._visual_outcome = self._measurement_worker = None
        self._measurement_result = self._mesh_height = self._mesh_texture = self._surface_height = None
        self._surface_texture = self._surface_extent = self._surface_lut = self._map_valid_mask = None
        self._map_context = self._map_output_texture = self._map_source_mode = self._map_source_id = None
        self._texture_identity = None
        self._map_rendered = self._stale = self._cancelling = self._closing = False
        self._calibration_dirty = self._export_after_surface = self._overlay_available = False
        self._map_request = self._request = self._visual_revision = 0
        self._visual_ready_revision = -1
        self._measurement_message = self._map_output_label = self._texture_description = ""
        self._map_frames, self._map_indices, self._map_names, self._map_source_paths = [], [], [], ()
        self._calibration_keys, self._visual_cache = {}, {}
        self._method_drafts, self._registration_drafts, self._edited_method_parameters = {}, {}, set()
        self._capture_sources()
        self._custom = self._load_custom_schemes()
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(120)
        self._resize_timer.timeout.connect(self._start_visual)

        layout = make_vbox(self, margins=(14, 10, 14, 10))
        splitter = WorkspaceSplitter()
        self._splitter = splitter
        splitter.splitterMoved.connect(lambda _pos, _idx: self._refresh_preview())
        splitter.addWidget(self._build_preview_pane())
        export_lay = self._build_side_tabs()
        splitter.addWidget(self._side_controls)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter, 1)
        self.status_lbl = _cfg_widget(QLabel(trans.t("depth_no_map_yet")), wrap=True)
        layout.addWidget(self.status_lbl)
        layout.addLayout(self._build_footer(export_lay))

        for w in (self.map_combo, self.invert_chk, self.gamma_spin,
                  self.smooth_spin, self.opacity_spin, self.relief_spin):
            sig = getattr(w, "currentIndexChanged", None) or getattr(w, "valueChanged", None) or getattr(w, "toggled", None)
            if sig:
                sig.connect(self._refresh_preview)
        self.tabs.currentChanged.connect(self._refresh_preview)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.align_combo.currentIndexChanged.connect(self._on_alignment_changed)
        self.fusion_parameter_panel.valuesChanged.connect(self._on_parameter_changed)

        self._restore_calibration()
        self._load_prefs()
        self._update_overlay_availability()
        self._update_source_summary()
        self._reconcile_controls()
        for ctrl in (
            "method_combo", "align_combo", "compute_btn", "cancel_btn", "btn_fullscreen",
            "btn_lighting_toggle", "btn_save_color", "btn_save_raw", "btn_save_3d",
            "btn_save_html_3d", "btn_export_html_3d", "btn_save_indices", "btn_save_render",
            "fusion_parameter_panel", "registration_parameter_panel", "measurement_x_spacing",
            "measurement_y_spacing", "btn_measure_profile", "btn_measure_step",
            "btn_measure_clear", "btn_measure_csv",
        ):
            if (widget := getattr(self, ctrl, None)) is not None:
                widget.setProperty("controlId", ctrl)
        self._load_rendered_depth()
        self._register_context_help()
        splitter.fit_dialog(1120, 740)
        if (revision_changed := getattr(parent, "source_revision_changed", None)) is not None:
            revision_changed.connect(self._reconcile_controls)

    def _capture_sources(self):
        win = self.window_main
        if callable(effective := getattr(win, "effective_stack", None)):
            images, names, indices = effective()
        else:
            images = getattr(win, "raw_images", None) or []
            names = getattr(win, "image_filenames", None) or []
            indices = range(len(images))
        self._current_images, self._current_names, self._current_indices = list(images), list(names), list(indices)
        self._current_source_revision = getattr(win, "source_revision", 0)
        self._workspace_outputs = tuple(workspace_fusions(win))
        self._current_source_paths = source_paths(
            getattr(win, "image_source_paths", ()), getattr(getattr(win, "image_loader", None), "image_paths", ()))
        from core.image_loader import stack_icc_profile
        from utils.scalebar import effective_px_um

        self._current_icc_profile = stack_icc_profile(win, self._current_indices)
        self._current_linear_dng_metadata = getattr(win, "linear_dng_metadata", None)
        self._total_frames = len(getattr(win, "raw_images", None) or [])
        self._reverse_order = bool(getattr(win, "stack_reverse_order", False))
        self._use_gpu = bool(getattr(win, "use_gpu", False))
        self._registration_settings = {
            "thread_count": int(getattr(win, "thread_count", 4)),
            "resource_preference": getattr(win, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            "use_gpu": self._use_gpu,
            "reg_downscale_width": int(getattr(win, "reg_downscale_width", 1024)),
            "exposure_match": bool(getattr(win, "exposure_match", False)),
        }
        self._current_pixel_size = effective_px_um(win)
        output_list = getattr(win, "output_list", None)
        selected = output_list.selectedItems() if output_list is not None else []
        self._output_selected = bool(selected)
        manager = getattr(win, "output_manager", None)
        self._source_record = manager.record_for_item(selected[0]) if manager is not None and len(selected) == 1 else None
        self._output_context = getattr(self._source_record, "context", None)
        self._output_texture = getattr(self._source_record, "image", None)
        self._source_mode = "output" if selected else "current"

    def _source_context(self):
        return self._output_context if self._source_mode == "output" else None

    def _on_source_changed(self):
        confirmed = self.z_mapping.isChecked()
        self._save_calibration()
        self._source_mode = self.source_combo.currentData()
        self._restore_calibration()
        self._sync_registration_controls()
        self._sync_method_controls()
        self._invalidate_computation()
        self._fill_textures()
        self._update_source_summary()
        self._update_overlay_availability()
        if confirmed and not self.z_mapping.isChecked():
            self.status_lbl.setText(trans.t("depth_z_mapping_source_changed"))
        self._load_rendered_depth()

    def _fill_textures(self):
        choice = self.texture_combo.currentData()
        with QSignalBlocker(self.texture_combo):
            self.texture_combo.clear()
            self.texture_combo.addItem(trans.t("depth_texture_auto"), "auto")
            if self._has_current_map():
                if self._matching_texture() is not None:
                    self.texture_combo.addItem(trans.t("depth_source_from_output"), "output")
                for index, capture_index in enumerate(self._map_indices):
                    name = self._map_names[index] if index < len(self._map_names) else ""
                    self.texture_combo.addItem(
                        trans.t("compare_frame_of").format(i=index + 1, n=len(self._map_frames), name=name),
                        ("frame", self._map_source_id, capture_index),
                    )
            self.texture_combo.addItem(trans.t("depth_texture_colormap"), "color")
            self.texture_combo.setCurrentIndex(max(0, self.texture_combo.findData(choice)))
        if hasattr(self, "lbl_texture_source") and not self._has_current_map():
            self.lbl_texture_source.setText(trans.t("depth_no_map_yet"))

    def _domain_metadata(self):
        frame = self._map_context.frames[0] if self._map_context is not None and self._map_context.frames else None
        return {
            "offset": [frame.offset_x, frame.offset_y] if frame else [0, 0],
            "shape": list(self._index01.shape) if self._index01 is not None else None,
        }

    def _map_provenance(self):
        ctx = self._map_context
        return {
            "method": self._map_method, "parameters": dict(self._map_parameters),
            "focus_source": "render" if self._map_rendered else "compute",
            "source_indices": list(self._map_indices), "source_names": list(self._map_names),
            "alignment": self._map_alignment, "alignment_steps": list(self._map_alignment_steps),
            "registration_parameters": self._map_registration_parameters,
            "domain": self._domain_metadata(), "roi_rect": ctx.roi_rect if ctx else None,
            "roi_mode": ctx.roi_mode if ctx and ctx.roi_rect else "full",
        }

    def _apply_method_availability(self):
        """Keep unavailable methods visible with their explanations."""
        from core.multi_focus_fusion import is_ai_fusion_available
        apply_method_availability(self.method_combo, depth_algorithms(), self.window_main,
                                  ai_available=bool(is_ai_fusion_available()))

    def _current_window_method(self):
        keys = {spec.id for spec in depth_algorithms()}
        if (context := self._source_context()) is not None and context.algorithm in keys:
            return context.algorithm
        if callable(helper := getattr(self.window_main, "current_fusion_method", None)) and (code := helper()) in keys:
            return code
        return FUSION_DEFAULT

    def _load_custom_schemes(self):
        try:
            raw = get_settings().value("depthmap/custom_schemes", "")
            return {s["name"]: [(float(p), c) for p, c in s["stops"]] for s in (json.loads(raw) if raw else [])}
        except (TypeError, ValueError, KeyError, AttributeError):
            return {}

    def _save_custom_schemes(self):
        get_settings().setValue("depthmap/custom_schemes", json.dumps([{"name": k, "stops": v} for k, v in self._custom.items()]))

    def _fill_colormaps(self):
        with QSignalBlocker(self.map_combo):
            self.map_combo.clear()
            for cid, _rev in [("gray", False), ("gray_r", False)] + cmap.builtin_choices():
                self.map_combo.addItem(QIcon(_lut_to_pixmap(cmap.get_lut(cid))), cid, cid)
            for name in sorted(self._custom):
                self.map_combo.addItem(QIcon(_lut_to_pixmap(cmap.build_lut_from_stops(self._custom[name]))), name, f"custom:{name}")

    def _selected_colormap(self):
        cid = self.map_combo.currentData()
        return (cid or _DEFAULT_METHOD_COLORMAP,
                self._custom.get(cid.split(":", 1)[1]) if cid and cid.startswith("custom:") else None)

    def _edit_custom_scheme(self):
        dlg = _CustomSchemeDialog(trans.t("depth_new_scheme_default"), cmap.default_stops(), self)
        dlg.listw.itemDoubleClicked.connect(dlg._edit_stop)
        if dlg.exec():
            name = dlg.name_edit.text().strip() or trans.t("depth_new_scheme_default")
            self._custom[name] = [(float(p), c) for p, c in dlg.stops]
            self._save_custom_schemes()
            self._fill_colormaps()
            if (i := self.map_combo.findData(f"custom:{name}")) >= 0:
                self.map_combo.setCurrentIndex(i)
            self._refresh_preview()

    def _update_source_summary(self) -> None:
        """Show the frames and output the current map is based on."""
        if (label := getattr(self, "lbl_source", None)) is None:
            return
        record = self._saved_output(self.method_combo.currentData(), self._parameters_for(self.method_combo.currentData()))
        context = self._source_context()
        images = ([f.image for f in context.frames] if context is not None
                  else self._current_images if self._source_mode == "current" else [])
        source = trans.t("depth_source_from_output" if self._source_mode == "output" else "depth_source_current")
        total = self._total_frames if self._source_mode == "current" else len(images)
        parts = [source, f"{len(images)}/{total}"]
        if self._source_mode == "current":
            parts.append(self.align_combo.currentText())
        if context is not None:
            parts.extend((self._source_record.label, context.alignment))
            if record is None and self._source_record.kind == "fusion":
                parts.append(trans.t("depth_estimate_only"))
            label.setToolTip("\n".join(frame.name for frame in context.frames))
        else:
            label.setToolTip("\n".join(self._current_names))
        if record is not None:
            parts.append(trans.t("depth_saved_measure").format(method=trans.t(get_fusion(record.context.algorithm).label_key)))
            if record is not self._source_record:
                parts.append(record.label)
        label.setText(" · ".join(parts) if len(images) >= 2 else trans.t("depth_need_two_frames").format(n=len(images)))
        if self._source_mode == "output" and context is None:
            label.setText(trans.t("retouch_source_not_recorded"))

    def _clear_surface_data(self):
        self._mesh_height = self._mesh_texture = None
        self._surface_height = self._surface_texture = self._surface_extent = self._surface_lut = None
        self.surface.set_surface(None, None)

    def _mark_stale(self):
        self._export_after_surface = False
        self._visual_revision += 1
        self._visual_ready_revision = -1
        if self._visual_worker is not None:
            self._visual_worker.cancel()
        if self._index01 is not None:
            self._stale = True
            self.status_lbl.setText(trans.t("depth_stale"))
        self.preview_lbl.set_domain_shape(None)
        self._clear_measurement()
        self._clear_surface_data()

    def _on_method_changed(self):
        self._sync_method_controls()
        self._update_source_summary()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _invalidate_computation(self):
        self._request += 1
        self._mark_stale()
        if self._worker is not None:
            self._cancelling = True
            self._worker.cancel()
            self.status_lbl.setText(trans.t("depth_cancelling"))
        elif self._index01 is None:
            self.status_lbl.setText(trans.t("depth_no_map_yet"))
        self._reconcile_controls()

    def _parameters_for(self, method):
        key = (self._source_mode, method)
        if key not in self._method_drafts:
            getter = getattr(self.window_main, "fusion_parameters_for", None)
            parameters = getter(method, depth=True) if callable(getter) else resolve_fusion_parameters(method, depth=True)
            record = self._saved_output(method)
            context = record.context if record is not None else self._source_context()
            if context is not None and context.algorithm == method:
                saved = (context.rendered_depth.parameters if record is not None
                         else context.parameters.get("fusion_parameters", context.parameters))
                allowed = {spec.key for spec in get_fusion(method).depth.parameters}
                parameters.update({k: v for k, v in saved.items() if k in allowed})
            self._method_drafts[key] = resolve_fusion_parameters(method, parameters, depth=True)
        return self._method_drafts[key]

    def _sync_method_controls(self):
        method = self.method_combo.currentData()
        self.fusion_parameter_panel.set_parameters(get_fusion(method).depth.parameters, self._parameters_for(method))

    def _on_parameter_changed(self, values):
        key = (self._source_mode, self.method_combo.currentData())
        if self._method_drafts[key] != values:
            self._edited_method_parameters.add(key)
            self._method_drafts[key] = dict(values)
            self._invalidate_computation()
            self._update_source_summary()
            self._load_rendered_depth()

    def _sync_registration_controls(self):
        method = self.align_combo.currentData()
        if method not in self._registration_drafts:
            getter = getattr(self.window_main, "registration_parameters_for", None)
            self._registration_drafts[method] = (
                getter(method) if callable(getter) else desktop_registration_parameters(method))
        self.registration_parameter_panel.set_parameters(
            registration_parameter_specs(method), self._registration_drafts[method],
            visible_parameters=("failure_policy",) if method == "openfocus" else None,
        )
        self.registration_parameter_panel.setVisible(bool(self.registration_parameter_panel.editors))

    def _on_alignment_changed(self):
        self._sync_registration_controls()
        self._reset_saved_parameters()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _on_registration_parameter_changed(self, values):
        self._registration_drafts[self.align_combo.currentData()] = dict(values)
        self._reset_saved_parameters()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _update_overlay_availability(self):
        self._overlay_available = self._matching_texture() is not None
        if not self._overlay_available and self.overlay_chk.isChecked():
            with QSignalBlocker(self.overlay_chk):
                self.overlay_chk.setChecked(False)
        self.overlay_chk.setEnabled(self._overlay_available)
        self.overlay_chk.setToolTip(trans.t("depth_overlay_hint" if self._overlay_available else "depth_overlay_missing"))
        self._sync_progressive_controls()

    def _sync_progressive_controls(self) -> None:
        """Show dependent rows only while the mode that uses them is active."""
        physical = self.physical_chk.isChecked()
        self.physical_panel.setVisible(physical)
        self.btn_save_physical.setVisible(physical)
        self.relief_row.setVisible(not physical)
        self.relief_spin.setEnabled(not physical)
        show_opacity = self._overlay_available and self.overlay_chk.isChecked()
        self.opacity_spin.setVisible(show_opacity)
        self.opacity_spin.setEnabled(show_opacity)

    def _sync_and_refresh(self, *_args) -> None:
        self._sync_progressive_controls()
        self._refresh_preview()

    def _set_lighting_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if hasattr(self, "btn_lighting_toggle"):
            self.btn_lighting_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        if hasattr(self, "lighting_group"):
            self.lighting_group.setVisible(expanded)
        if hasattr(self, "surface"):
            self.surface.update()

    def set_fullscreen(self, enabled: bool) -> None:
        """Toggle fullscreen mode on the depth-map workspace."""
        if (ctl := getattr(self, "_workspace_window_ctl", None)) is not None:
            ctl.set_fullscreen(enabled)

    def toggle_fullscreen(self) -> None:
        """Flip between windowed/maximized and fullscreen mode."""
        self.set_fullscreen(not self.isFullScreen())

    def _on_window_state_changed(self) -> None:
        if hasattr(self, "_resize_timer") and hasattr(self, "btn_save_3d"):
            self._refresh_preview()
        if hasattr(self, "surface"):
            self.surface.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_resize_timer") and hasattr(self, "btn_save_3d"):
            self._refresh_preview()

    def _images(self):
        if self._source_mode == "output":
            context = self._source_context()
            frames = [frame.image for frame in context.frames] if context else []
        else:
            frames = self._current_images
        return frames if len(frames) >= 2 else None

    def _source_revision_matches(self):
        return self._current_source_revision == getattr(self.window_main, "source_revision", 0)

    def _require_source_revision(self):
        if self._source_revision_matches():
            return not self._closing
        self._reconcile_controls()
        return False

    def _has_current_map(self):
        return (
            self._source_revision_matches() and self._index01 is not None and not self._stale
            and self._map_request == self._request and not self._closing
            and self._worker is None and self._export_worker is None
        )

    def _reconcile_controls(self):
        busy = self._worker is not None or self._export_worker is not None
        self.compute_btn.setVisible(True)
        index = self.method_combo.currentIndex()
        item = self.method_combo.model().item(index)
        available = (item is not None and item.isEnabled()) or (self._map_rendered and self._has_current_map())
        reason = self.method_combo.itemData(index, Qt.ItemDataRole.ToolTipRole) if not available else ""
        self.compute_btn.setEnabled(
            self._source_revision_matches() and not self._closing and not busy and bool(self._images()) and available)
        self.compute_btn.setToolTip("\n\n".join(text for text in (trans.t("depth_manual_compute_hint"), reason) if text))
        if reason and not busy and not self._closing and not self._has_current_map():
            self.status_lbl.setText(reason)
        self.cancel_btn.setVisible(busy and not self._closing)
        self.cancel_btn.setEnabled(not self._closing and busy and not self._cancelling)
        self._side_controls.setEnabled(not self._closing and self._export_worker is None)
        uses_alignment = self._source_mode == "current"
        self.align_combo.setEnabled(uses_alignment)
        self._source_form.setRowVisible(self.align_combo, uses_alignment)
        self.registration_parameter_panel.setEnabled(uses_alignment)
        if not uses_alignment:
            self.registration_parameter_panel.hide()
        self.texture_combo.setEnabled(self._has_current_map())
        self.lbl_map_state.setVisible(self._index01 is not None and (self._stale or self._map_request != self._request))
        self._update_overlay_availability()
        self._update_export_state()
        self._update_measurement_controls()
        self.btn_save_contrast.setEnabled(self._source_revision_matches() and not self._closing)
        if not self._source_revision_matches():
            self.status_lbl.setText(trans.t("msg_dialog_stack_changed"))

    def _compute(self):
        if not self._require_source_revision() or self._worker is not None or self._export_worker is not None:
            return
        for panel in (self.fusion_parameter_panel, self.registration_parameter_panel):
            for editor in panel.editors.values():
                if isinstance(editor, StepperSpinBox):
                    editor.interpretText()
        if self._load_rendered_depth():
            return
        self._apply_method_availability()
        uses_alignment = self._source_context() is None
        if uses_alignment and (reason := desktop_alignment_lock_reason(self.window_main, self.align_combo.currentData())):
            return self.status_lbl.setText(reason)
        for combo in ((self.method_combo, self.align_combo) if uses_alignment else (self.method_combo,)):
            if not selected_item_enabled(combo):
                return self.status_lbl.setText(combo.currentData(Qt.ItemDataRole.ToolTipRole) or "")
        self._start_depth()

    def _reset_saved_parameters(self):
        for key in tuple(self._method_drafts):
            if key[0] == "current" and key not in self._edited_method_parameters:
                del self._method_drafts[key]
        self._sync_method_controls()
        self._update_source_summary()

    def _saved_output(self, method, parameters=None):
        """Prefer the selected output, then use the newest matching history entry."""
        from core.workers import _ordered_openfocus_registration

        context = self._source_context()
        if self._source_mode == "output" and context is None:
            return None
        for record in (*((self._source_record,) if context is not None else ()), *self._workspace_outputs):
            candidate = record.context
            depth = candidate.rendered_depth if parameters is None else candidate.matching_depth(method, parameters)
            if depth is None or candidate.algorithm != method:
                continue
            if record is self._source_record and context is not None:
                if record.kind == "fusion":
                    return record
                continue
            if context is not None:
                if candidate.same_depth_domain(context):
                    return record
                continue
            if (not self._current_images or candidate.roi_rect is not None
                    or depth.index.shape != self._current_images[0].shape[:2]
                    or not candidate.matches_stack(self._current_source_revision, self._current_indices)
                    or candidate.parameters.get("defect_mask_path")
                    or candidate.parameters.get("sensor_denoise")
                    or candidate.parameters.get("auto_defect_repair")):
                continue
            reverse = get_fusion(method).sort_frames and self._reverse_order
            alignment = self.align_combo.currentData()
            if depth.reverse_order == reverse and candidate.matches_registration(
                alignment, self._registration_drafts[alignment],
                self._registration_settings["reg_downscale_width"],
                _ordered_openfocus_registration(alignment, method, "desc" if reverse else "asc"),
            ):
                return record
        return None

    def _load_rendered_depth(self):
        method = self.method_combo.currentData()
        if (record := self._saved_output(method, self._parameters_for(method))) is None:
            return False
        if not (self._has_current_map() and self._map_rendered):
            self._start_depth(saved_output=record)
        return True

    def _start_depth(self, saved_output=None):
        if not self._require_source_revision() or self._worker is not None or self._export_worker is not None:
            return
        method, imgs = self.method_combo.currentData(), self._images()
        if not imgs:
            self.status_lbl.setText(trans.t("depth_need_stack"))
            return self._reconcile_controls()
        record = saved_output or (self._source_record if self._source_mode == "output" else None)
        context = record.context if record is not None else None
        rendered_depth = context.rendered_depth if saved_output is not None else None
        if saved_output is not None:
            imgs = [frame.image for frame in context.frames]
        parameters = dict(self._parameters_for(method))
        reverse = context.parameters.get("sort_mode") == "desc" if context is not None else self._reverse_order
        self._request += 1
        self._mark_stale()
        self._cancelling, self._worker_outcome = False, None
        worker = DepthWorker(imgs, method, self._use_gpu, parameters, self)
        worker.reverse_order = (rendered_depth.reverse_order if rendered_depth is not None
                                else (get_fusion(method).sort_frames and reverse))
        worker.rendered_depth, worker.source_frames = rendered_depth, context.frames if context is not None else ()
        worker.alignment = self.align_combo.currentData() if context is None else "none"
        worker.registration_settings = {**self._registration_settings,
                                        "registration_parameters": self.registration_parameter_panel.values()}
        worker.request, worker.parameters, worker.context = self._request, parameters, context
        worker.source_paths = (
            source_paths(getattr(record, "source_paths", ()), getattr(context, "source_paths", ()))
            if record is not None else (self._current_source_paths if self._source_mode == "current" else ())
        )
        worker.output_texture = record.image if context is not None else None
        worker.output_label = record.label if context is not None else ""
        worker.source_mode, worker.source_id = self._source_mode, (context.context_id if context is not None else "current")
        worker.source_indices = list(context.source_indices if context is not None else self._current_indices)
        worker.icc_profile = getattr(context, "icc_profile", b"") if context is not None else self._current_icc_profile
        worker.linear_dng_metadata = (
            getattr(context, "linear_dng_metadata", None) if context is not None
            else (self._current_linear_dng_metadata if self._source_mode == "current" else None)
        )
        names = [frame.name for frame in context.frames] if context else self._current_names
        worker.source_names = [names[i] if i < len(names) else "" for i in range(len(imgs))]
        if worker.reverse_order:
            worker.source_indices.reverse()
            worker.source_names.reverse()
        self._worker = worker
        self._bind_worker(worker, (
            (worker.progress, lambda i, n, w=worker: self._progress(i, n, w)),
            (worker.ok, lambda index, w=worker: self._computed(index, w)),
            (worker.failed, lambda message, w=worker: self._failed(message, w)),
            (worker.finished, lambda w=worker: self._worker_finished(w)),
        ))
        if rendered_depth is not None:
            self.status_lbl.setText(trans.t("depth_rendered_preparing"))
            self.preview_lbl.setText(trans.t("depth_rendered_preparing"))
        else:
            self.status_lbl.setText(trans.t("depth_computing_ai") if get_fusion(method).neural
                                    else trans.t("depth_computing").format(i=0, n=len(imgs)))
        self._reconcile_controls()
        try:
            worker.start()
        except Exception as exc:
            self._worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _cancel(self):
        if (worker := self._export_worker or self._worker) is not None and not self._closing:
            self._cancelling = True
            worker.cancel()
            self.status_lbl.setText(trans.t("depth_cancelling"))
            self._reconcile_controls()

    def _accepts_worker(self, worker):
        return (not self._closing and not self._cancelling and worker is not None
                and worker is self._worker and worker.request == self._request)

    def _progress(self, i, n, worker):
        if self._accepts_worker(worker):
            self.status_lbl.setText(trans.t("depth_computing_ai") if get_fusion(worker._method).neural
                                    else trans.t("depth_computing").format(i=i, n=n))

    def _computed(self, index01, worker):
        if self._accepts_worker(worker):
            self._worker_outcome = ("ok", np.asarray(index01, np.float32))

    def _failed(self, msg, worker):
        if self._accepts_worker(worker):
            self._worker_outcome = ("failed", msg)

    def _worker_finished(self, worker):
        if worker is not self._worker:
            return
        self._worker = None
        worker.deleteLater()
        if self._closing:
            return
        outcome, self._worker_outcome = self._worker_outcome, None
        cancelled = self._cancelling or worker._cancelled or worker.request != self._request
        self._cancelling = False
        try:
            from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event

            dm_profile = (profile_stack_inputs(frames=getattr(worker, "_images", None), paths=getattr(worker, "source_paths", ()))
                          if is_feature_telemetry_enabled() else {})
            align_name = getattr(worker, "alignment", None)
            extra = {}
            if not cancelled and outcome is not None and outcome[0] == "ok":
                self._index01, self._map_valid_mask = outcome[1], worker.valid_mask
                self._map_frames, self._map_indices, self._map_names = list(worker._images), worker.source_indices, worker.source_names
                self._map_parameters = {**worker.parameters, "reverse_order": worker.reverse_order}
                self._map_rendered, self._map_context = worker.rendered_depth is not None, worker.context
                self._map_source_paths = getattr(worker, "source_paths", ())
                self._map_linear_dng_metadata = getattr(worker, "linear_dng_metadata", None)
                self._map_icc_profile, self._map_output_texture, self._map_output_label = worker.icc_profile, worker.output_texture, worker.output_label
                self._map_source_mode, self._map_source_id = worker.source_mode, worker.source_id
                self._map_alignment = worker.context.alignment if worker.context else worker.alignment
                self._map_alignment_steps = worker.context.alignment_steps if worker.context else alignment_steps(worker.alignment)
                self._map_registration_parameters = (
                    worker.context.parameters.get("registration_parameters", {}) if worker.context
                    else worker.registration_settings.get("registration_parameters", {})
                )
                self.z_mapping.setToolTip(trans.t("depth_axis_hint") + "\n" + ", ".join(str(i + 1) for i in self._map_indices))
                self._map_method, self._map_request, self._stale = worker._method, worker.request, False
                self.status_lbl.setText(trans.t("depth_rendered_preparing" if self._map_rendered else "depth_ready"))
                self._fill_textures()
                self._refresh_preview()
                outcome_name, align_name = "success", self._map_alignment
            elif cancelled or outcome == ("failed", "cancelled"):
                self.status_lbl.setText(trans.t("depth_cancelled"))
                outcome_name = "cancelled"
            else:
                err_msg = outcome[1] if (outcome is not None and outcome[0] == "failed") else None
                self.status_lbl.setText(err_msg if err_msg is not None else trans.t("depth_no_outcome"))
                outcome_name, extra["error_code"] = "failed", (err_msg if err_msg is not None else "other")
            record_feature_event(feature="depth_map", outcome=outcome_name, source="gui",
                                 fusion_method=getattr(worker, "_method", None), align_method=align_name,
                                 **extra, **dm_profile)
        finally:
            self._reconcile_controls()
        if worker.request != self._request:
            self._load_rendered_depth()

    def _update_export_state(self):
        current = self._has_current_map()
        for name in ("btn_save_color", "btn_save_raw", "btn_save_3d", "btn_save_indices", "btn_save_render"):
            getattr(self, name).setEnabled(current)
        surface_ready = (current and self._visual_ready_revision == self._visual_revision
                         and (self._mesh_height is not None or self._map_only_view()))
        for name in ("btn_save_3d", "btn_save_html_3d", "btn_export_anaglyph",
                     "btn_export_stereo_pair", "btn_export_turntable", "btn_export_html_3d"):
            if (btn := getattr(self, name, None)) is not None:
                btn.setEnabled(surface_ready)
        self.btn_save_physical.setEnabled(current and self.physical_chk.isChecked())

    def _matching_texture_metadata(self):
        """Linear metadata for the texture _matching_texture() selected."""
        if self._index01 is not None:
            metadata = getattr(self, "_map_linear_dng_metadata", None)
            return metadata if metadata is not None else getattr(self._map_context, "linear_dng_metadata", None)
        if (context := self._source_context()) is not None:
            return getattr(context, "linear_dng_metadata", None)
        return None if self._source_mode == "output" else getattr(self, "_current_linear_dng_metadata", None)

    def _matching_texture_profile(self):
        """Color profile for the texture _matching_texture() selected."""
        if self._index01 is not None:
            return getattr(self, "_map_icc_profile", b"")
        context = self._source_context()
        return getattr(context, "icc_profile", b"") if context is not None else getattr(self, "_current_icc_profile", b"")

    def _refresh_preview(self):
        if self._closing:
            return
        self._visual_revision += 1
        self._visual_ready_revision = -1
        if self._visual_worker is not None:
            self._visual_worker.cancel()
        self._refresh_visuals()
        self._resize_timer.start()
        self._reconcile_controls()

    def _refresh_visuals(self):
        if self._stale:
            return
        try:
            cid, stops = self._selected_colormap()
            lut = cmap.colorize(np.linspace(0, 1, 256, dtype=np.float32)[None, :], cid,
                                invert=self.invert_chk.isChecked(), gamma=self.gamma_spin.value(), custom_stops=stops)[0]
        except Exception:
            lut = cmap.get_lut(_DEFAULT_METHOD_COLORMAP)
        frames = self._map_frames if self._index01 is not None else ()
        labels = ["1", f"{(len(frames) + 1) / 2:g}", str(len(frames))] if len(frames) >= 2 else None
        if labels is not None and (self.physical_chk.isChecked() and self.z_mapping.isChecked()
                and self.z_step.value() > 0 and len(self._map_indices) >= 2):
            z0, step, direction = self._z_axis_params()
            positions = z0 + np.asarray(self._map_indices) * step * direction
            labels = [f"{v:g} µm" for v in np.interp([0, (len(positions) - 1) / 2, len(positions) - 1],
                                                     np.arange(len(positions)), positions)]
        if labels is None:
            self.legend.set_lut(lut)  # no depth map yet: gradient only, no fabricated scale
        else:
            self.legend.set_lut(lut, labels[2], labels[0], labels[1])
        self._surface_lut = lut
        self.surface.set_colormap_lut(lut)

    def _map_only_view(self):
        return self._map_rendered and self.tabs.currentIndex() == 0

    def _visual_snapshot(self):
        options, choice = self._color_options(), self.texture_combo.currentData()
        texture, texture_color = None, choice == "color"
        if texture_color:
            self._texture_description = trans.t("depth_texture_colormap")
            self._texture_identity = {"kind": "colormap", "colormap": options["colormap"]}
        elif (texture := self._matching_texture() if choice in ("auto", "output") else None) is not None:
            self._texture_description = trans.t("depth_texture_output_resolved").format(name=self._map_output_label)
            self._texture_identity = {"kind": "output", "context_id": self._map_source_id, "name": self._map_output_label}
        else:
            frame_index = 0 if choice == "auto" and self._map_frames else None
            if isinstance(choice, tuple) and choice[:2] == ("frame", self._map_source_id):
                try:
                    frame_index = self._map_indices.index(choice[2])
                except ValueError:
                    frame_index = None
            if frame_index is not None:
                texture = self._map_frames[frame_index]
                name = self._map_names[frame_index] if frame_index < len(self._map_names) else ""
                self._texture_description = trans.t("depth_texture_frame_resolved").format(
                    i=frame_index + 1, n=len(self._map_frames), name=name)
                self._texture_identity = {"kind": "frame", "source_id": self._map_source_id,
                                          "capture_index": self._map_indices[frame_index], "name": name}
        z0, step, direction = self._z_axis_params()
        target = self.preview_lbl.size()
        return {
            "index": self._index01, "mask": self._map_valid_mask, "color": options,
            "map_only": self._map_only_view(), "map_key": (self._map_request, id(self._index01)),
            "overlay_identity": (id(self._map_output_texture), bool(options["overlay"] is not None)),
            "texture": texture, "texture_color": texture_color,
            "texture_identity": (repr(self._texture_identity), id(self._map_output_texture), tuple(id(f) for f in self._map_frames)),
            "texture_metadata": getattr(self, "_map_linear_dng_metadata", None),
            "texture_profile": getattr(self, "_map_icc_profile", b""),
            "physical": self.physical_chk.isChecked(), "z_enabled": self.z_mapping.isChecked(),
            "indices": tuple(self._map_indices), "z0": z0, "step": step, "direction": direction,
            "pixel_size": self._pixel_size(), "mesh_size": self.mesh_size.value(),
            "relief": self.relief_spin.value() / 100.0, "preview_dpr": self.preview_lbl.devicePixelRatioF(),
            "preview_size": (max(1, target.width()), max(1, target.height())),
        }

    def _start_visual(self):
        if (self._closing or self._index01 is None or self._stale
                or self._map_request != self._request or self._visual_worker is not None):
            return
        worker = None
        try:
            worker = DepthVisualWorker(self._visual_snapshot(), self._visual_cache, self)
            worker.revision, worker.map_request = self._visual_revision, self._map_request
            self._visual_outcome, self._visual_worker = None, worker
            self._bind_worker(worker, (
                (worker.ok, lambda res, w=worker: self._visual_result(w, res, None)),
                (worker.failed, lambda err, w=worker: self._visual_result(w, None, err)),
                (worker.finished, lambda w=worker: self._visual_finished(w)),
            ))
            worker.start()
        except Exception as exc:
            if worker is not None:
                self._disconnect_worker(worker)
                worker.deleteLater()
            self._visual_worker = None
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _visual_result(self, worker, result, error):
        if (not self._closing and worker is self._visual_worker
                and worker.revision == self._visual_revision and worker.map_request == self._map_request):
            self._visual_outcome = (result, error)

    def _visual_finished(self, worker):
        if worker is not self._visual_worker:
            return
        self._visual_worker = None
        worker.deleteLater()
        if self._closing:
            return
        outcome, self._visual_outcome = self._visual_outcome, None
        if worker.revision != self._visual_revision or worker.map_request != self._map_request:
            return self._resize_timer.start(0)
        if outcome is None or outcome[1]:
            err = outcome[1] if outcome else trans.t("depth_no_outcome")
            self._export_after_surface = False
            self.status_lbl.setText(err)
            if not self._map_only_view() and hasattr(self, "lbl_surface_state"):
                self.lbl_surface_state.setText(trans.t("depth_3d_failed").format(error=err))
            return self._reconcile_controls()
        result = outcome[0]
        self._visual_cache = result["cache"]
        if self._map_rendered and self._export_worker is None:
            self.status_lbl.setText(trans.t(spec.depth_ready_label_key if (spec := get_fusion_or_none(self._map_method)) is not None else "depth_rendered_ready"))
        self._mesh_height, self._mesh_texture, self._visual_ready_revision = result.get("mesh"), result.get("texture"), worker.revision
        rgb = cv2.cvtColor(result["preview"], cv2.COLOR_BGR2RGB)
        self.preview_lbl.setPixmap(QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888)))
        self.preview_lbl.set_domain_shape(self._index01.shape)
        if self._map_only_view():
            log_action("depth_map.preview_ready", method=self._map_method, context=self._map_source_id, shape=list(result["preview"].shape[:2]))
            self.lbl_texture_source.setText(self._texture_description)
            self._export_after_surface = False
            return self._reconcile_controls()
        if result["error"]:
            self.lbl_texture_source.setText(trans.t("depth_texture_unavailable"))
            self.lbl_surface_state.setText(trans.t("depth_3d_failed").format(error=result["error"]))
            self._surface_height = self._surface_texture = self._surface_extent = None
            self.surface.set_surface(None, None)
        else:
            self.lbl_texture_source.setText(self._texture_description)
            self._surface_height, self._surface_texture, self._surface_extent = result["surface"], result["surface_texture"], result["extent"]
            self.surface.set_relief(result["relief"])
            self.surface.set_surface(result["surface"], result["surface_texture"], extent=result["extent"])
            valid = np.isfinite(self._mesh_height)
            cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
            self.lbl_surface_state.setText(f"{valid.shape[1]}×{valid.shape[0]} · V {int(valid.sum())} · △ {int(cells.sum()) * 2}")
        self._reconcile_controls()
        if (pending := self._export_after_surface):
            self._export_after_surface = False
            if pending == "html3d" and self._surface_height is not None:
                self._export_html_3d()
            elif self._mesh_height is not None:
                self._export_3d()

    def _on_render_mode_changed(self):
        mode = str(self.render_mode_combo.currentData() or "textured")
        self.surface.set_render_mode(mode)
        if hasattr(self, "chk_surface_texture"):
            with QSignalBlocker(self.chk_surface_texture):
                self.chk_surface_texture.setChecked(mode in ("textured", "textured_wireframe"))
        if hasattr(self, "lighting_group"):
            self.lighting_group.setEnabled(mode != "wireframe")

    def _on_surface_texture_toggled(self, checked: bool):
        target = "textured" if checked else "shaded_clay"
        if (idx := self.render_mode_combo.findData(target)) >= 0:
            self.render_mode_combo.setCurrentIndex(idx)

    def _on_surface_quality_changed(self):
        from widgets.depth_surface import SURFACE_QUALITY_STEPS

        q = str(self.surface_quality_combo.currentData() or "high")
        self.surface.set_surface_quality(q)
        step = SURFACE_QUALITY_STEPS.get(q, 75)
        with QSignalBlocker(self.detail_slider):
            self.detail_slider.setValue(step)
        self.detail_value.setText(f"{step / 100.0:.2f}x")

    def _apply_surface_bg_swatch(self, hex_color: str):
        from PyQt6.QtGui import QColor
        from ui.styles import depth_color_swatch_qss

        col = QColor(hex_color)
        default_bg = QColor(0, 0, 0).name().upper()
        norm = col.name().upper() if col.isValid() else default_bg
        self.surface.set_bg_color(norm)
        if hasattr(self, "btn_surface_bg"):
            self.btn_surface_bg.setText(norm)
            self.btn_surface_bg.setStyleSheet(depth_color_swatch_qss(norm, _contrasting_text_color(QColor(norm))))

    def _pick_surface_bg_color(self):
        from PyQt6.QtGui import QColor
        from PyQt6.QtWidgets import QColorDialog

        col = QColorDialog.getColor(QColor(self.surface.bg_color()), self, trans.t("depth_3d_bg_color"))
        if col.isValid():
            self._apply_surface_bg_swatch(col.name().upper())

    def _reset_lighting(self):
        from core.stereo_3d_export import LightingSettings

        defaults = LightingSettings()
        for slider, val in (
            (self.light_azimuth_slider, int(round(defaults.key_azimuth))),
            (self.light_elevation_slider, int(round(defaults.key_elevation))),
            (self.light_key_slider, int(round(defaults.key_intensity * 100))),
            (self.light_fill_slider, int(round(defaults.fill_intensity * 100))),
            (self.light_ambient_slider, int(round(defaults.ambient * 100))),
        ):
            slider.setValue(val)
        self.surface.set_lighting(defaults)

    def _matching_texture(self):
        if self._index01 is not None:
            if self._stale or self._map_request != self._request:
                return None
            context, result = self._map_context, self._map_output_texture
        else:
            context, result = self._source_context(), self._output_texture
        if context is None or not context.frames or result is None:
            return None
        frame = context.frames[0]
        if any((f.offset_x, f.offset_y, f.width, f.height) !=
               (frame.offset_x, frame.offset_y, frame.width, frame.height) for f in context.frames):
            return None
        x, y, width, height = frame.offset_x, frame.offset_y, frame.width, frame.height
        if x < 0 or y < 0 or x + width > result.shape[1] or y + height > result.shape[0]:
            return None
        texture = result[y:y + height, x:x + width]
        return None if (self._index01 is not None and texture.shape[:2] != self._index01.shape) else texture

    def _surface_preference_sliders(self):
        return (
            ("detail", self.detail_slider), ("smoothing", self.surface_smooth_slider),
            ("azimuth", self.light_azimuth_slider), ("elevation", self.light_elevation_slider),
            ("key", self.light_key_slider), ("fill", self.light_fill_slider), ("ambient", self.light_ambient_slider),
        )

    def _load_prefs(self):
        s = get_settings()
        if (i := self.map_combo.findData(s.value("depthmap/colormap", _DEFAULT_METHOD_COLORMAP))) >= 0:
            self.map_combo.setCurrentIndex(i)
        try:
            gamma = float(s.value("depthmap/gamma", 1.0))
        except (TypeError, ValueError, OverflowError):
            gamma = 1.0
        self.gamma_spin.setValue(gamma if math.isfinite(gamma) else 1.0)
        try:
            smooth = int(s.value("depthmap/smooth", 0))
        except (TypeError, ValueError, OverflowError):
            smooth = 0
        self.smooth_spin.setValue(smooth)
        try:
            invert = s.value("depthmap/invert", False, type=bool)
        except (TypeError, ValueError, OverflowError):
            invert = False
        self.invert_chk.setChecked(invert)
        try:
            relief = int(s.value("depthmap/relief", 15))
        except (TypeError, ValueError, OverflowError):
            relief = 15
        self.relief_spin.setValue(relief)
        if isinstance(view := s.value("depthmap/surface_view", {}), dict) and view:
            try:
                yaw, pitch, zoom = map(float, view.get("camera", self.surface.camera_state()))
                x, y = map(float, view.get("pan", self.surface.pan_offset()))
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                self.surface.set_camera_state(yaw, pitch, zoom, (x, y))
            for name, slider in self._surface_preference_sliders():
                try:
                    value = int(view.get(name, slider.value()))
                except (TypeError, ValueError, OverflowError):
                    continue
                slider.setValue(max(slider.minimum(), min(slider.maximum(), value)))
            if isinstance(q := view.get("quality"), str) and (qi := self.surface_quality_combo.findData(q)) >= 0:
                with QSignalBlocker(self.surface_quality_combo):
                    self.surface_quality_combo.setCurrentIndex(qi)
                self.surface._surface_quality = q
            if "show_bbox" in view:
                self.chk_surface_bbox.setChecked(bool(view.get("show_bbox")))
            self._apply_surface_bg_swatch(str(view.get("bg_color", QColor(0, 0, 0).name())))
        else:
            self._apply_surface_bg_swatch(QColor(0, 0, 0).name())
        self._refresh_preview()

    def _save_prefs(self):
        s = get_settings()
        s.setValue("depthmap/colormap", self.map_combo.currentData())
        s.setValue("depthmap/gamma", self.gamma_spin.value())
        s.setValue("depthmap/smooth", self.smooth_spin.value())
        s.setValue("depthmap/invert", self.invert_chk.isChecked())
        s.setValue("depthmap/relief", self.relief_spin.value())
        s.setValue("depthmap/surface_view", {
            **{name: slider.value() for name, slider in self._surface_preference_sliders()},
            "quality": self.surface.surface_quality(),
            "show_bbox": self.surface.show_bbox(),
            "bg_color": self.surface.bg_color(),
            "camera": list(self.surface.camera_state()), "pan": list(self.surface.pan_offset()),
        })

    @staticmethod
    def _bind_worker(worker, bindings):
        worker._dialog_bindings = bindings
        for signal, slot in bindings:
            signal.connect(slot)

    @staticmethod
    def _disconnect_worker(worker):
        if worker is None:
            return
        for signal, slot in getattr(worker, "_dialog_bindings", ()):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        worker._dialog_bindings = ()

    def _orphan_worker_attr(self, attr: str):
        worker = getattr(self, attr, None)
        setattr(self, attr, None)
        self._disconnect_worker(worker)
        _orphan_worker(worker)

    def done(self, result):
        if self._closing:
            return
        self._closing = True
        self._request += 1
        self._resize_timer.stop()
        self._orphan_worker_attr("_visual_worker")
        self._visual_cache, self._visual_outcome = {}, None
        self._clear_measurement()
        self._orphan_worker_attr("_export_worker")
        self._orphan_worker_attr("_worker")
        self._save_calibration()
        self._save_prefs()
        self._index01 = self._map_valid_mask = self._map_context = self._map_output_texture = None
        self._map_linear_dng_metadata = self._current_linear_dng_metadata = None
        self._output_context = self._output_texture = self._source_record = self._worker_outcome = self._export_outcome = None
        self._map_frames, self._map_indices, self._map_names, self._current_images = [], [], [], []
        self._map_source_paths = self._workspace_outputs = ()
        self._map_icc_profile = self._current_icc_profile = b""
        self._clear_surface_data()
        self.preview_lbl.clear()
        super().done(result)
        self.deleteLater()

    def reject(self):
        self.done(QDialog.DialogCode.Rejected)

    def closeEvent(self, event):
        self.done(QDialog.DialogCode.Rejected)
        event.accept()
