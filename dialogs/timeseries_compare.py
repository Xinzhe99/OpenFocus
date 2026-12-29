"""Standalone dialog for comparing time-series raw focus layers against batch-fused results."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
from PyQt6 import sip
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, QThreadPool, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog, QDoubleSpinBox, QLineEdit, QMessageBox, QPlainTextEdit, QSpinBox, QWidget,
)

from core import stack_video_export as sve
from core import timeseries_compare as tc
from dialogs._timeseries_quality import _TimeseriesQualityMixin
from dialogs._timeseries_tabs import _TimeseriesTabsMixin
from dialogs._timeseries_widgets import (
    _PREVIEW_CANCELLED, _ExportWorker, _MismatchDetailsDialog,
    _PreviewSignals, _PreviewTask, _ScaleBarHost, _ScanWorker, _WatermarkHost,
    _dedupe_folders, _format_folder_text, _parse_folder_text, _theme_of,
)
from locales import trans
from ui.context_help import register_help_target
from ui.file_dialogs import FileDialog
from ui.qt_image_utils import cv2_to_pixmap
from ui.styles import timeseries_compare_qss
from utils.logging_setup import get_logger
from utils.settings_store import get_last_dialog_dir, get_settings, set_last_dialog_dir
from widgets.workspace import bind_fullscreen_button, enable_workspace_window

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Main Dialog
# ---------------------------------------------------------------------------

class TimeseriesCompareDialog(_TimeseriesTabsMixin, _TimeseriesQualityMixin, QDialog):
    """Interactive time-series raw-layer vs. fused-result comparison and video exporter."""

    def __init__(self, parent: Optional[QWidget] = None, *, settings=None) -> None:
        super().__init__(parent)
        self.setObjectName("timeseriesCompareDialog")
        self.setWindowTitle(trans.t("ts_dialog_title"))
        self.setMinimumSize(980, 680)
        self._window = parent
        self._settings = settings
        self._raw_report = tc.MatchReport()
        self._report = tc.MatchReport()
        self._excluded_tps: set[int] = set()
        self._init_quality_filter_state()
        self._confirmed_signature: Optional[tuple] = None
        self._panel_size: Optional[tuple[int, int]] = None
        self._last_sample_bgr: Optional[np.ndarray] = None
        self._last_export_dir: str = ""
        self._cache = tc.SourceCache(max_bytes=48 * 1024 * 1024, max_entries=16)
        self._video_pool = tc.VideoReaderPool(max_open=2)
        self._scan_gen = 0
        self._scan_worker: Optional[_ScanWorker] = None
        self._preview_gen = 0
        self._preview_busy = False
        self._preview_is_full_res = False
        self._preview_signals: set[_PreviewSignals] = set()
        self._export_worker: Optional[_ExportWorker] = None
        self._playing = False
        self._closing = False

        self._scale_bar_cfg = self._init_scale_bar_from_window()
        self._watermark_cfg = self._init_watermark_from_window()

        self._preview_debounce = QTimer(self)
        self._preview_debounce.setSingleShot(True)
        self._preview_debounce.setInterval(40)
        self._preview_debounce.timeout.connect(self._request_preview)

        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._advance_playback)

        self._build_ui()
        enable_workspace_window(self)
        bind_fullscreen_button(self, self.fullscreen_btn)
        self._fit_to_screen()
        self._load_preferences()
        self._apply_theme()
        self._wire_signals()
        self._sync_controls()
        register_help_target(self, "timeseries_compare")

    def _fit_to_screen(self) -> None:
        screen = (self._window.window().screen() if self._window is not None else None) or self.screen()
        if screen is None:
            self.resize(1240, 780)
            return
        avail = screen.availableGeometry()
        w = max(self.minimumWidth(), min(1320, avail.width() - 32))
        h = max(self.minimumHeight(), min(840, avail.height() - 48))
        self.resize(w, h)
        if hasattr(self, "_main_splitter"):
            right_w = min(420, max(350, int(w * 0.30)))
            self._main_splitter.setSizes([max(480, w - right_w - 36), right_w])

    def _get_settings(self):
        return self._settings if self._settings is not None else get_settings()

    def _apply_theme(self) -> None:
        self.setStyleSheet(timeseries_compare_qss(_theme_of(self._window or self)))

    # -- Signals & preferences --

    # -- Path picking, multi-folder management, drag-drop & async scan --

    def _folders_for(self, kind: str) -> list[str]:
        edit = self.raw_path_edit if kind == "raw" else self.fused_path_edit
        return _parse_folder_text(edit.text())

    def _set_folders(self, kind: str, folders: list[str], *, scan: bool = True) -> None:
        edit = self.raw_path_edit if kind == "raw" else self.fused_path_edit
        chips = self.raw_chips_bar if kind == "raw" else self.fused_chips_bar
        deduped = _dedupe_folders(folders)
        with QSignalBlocker(edit):
            edit.setText(_format_folder_text(deduped))
        chips.set_folders(deduped)
        if scan:
            self._start_scan()

    def _add_folders(self, kind: str, incoming: list[str], *, scan: bool = True) -> None:
        self._set_folders(kind, [*self._folders_for(kind), *incoming], scan=scan)

    def _remove_folder(self, kind: str, path: str) -> None:
        target = os.path.normcase(os.path.abspath(path))
        remaining = [p for p in self._folders_for(kind) if os.path.normcase(os.path.abspath(p)) != target]
        self._set_folders(kind, remaining, scan=True)

    def _sync_chips_from_text(self, kind: str) -> None:
        chips = self.raw_chips_bar if kind == "raw" else self.fused_chips_bar
        chips.set_folders(self._folders_for(kind))

    def _browse_start_dir(self, kind: str, *, prefer_parent: bool = False) -> str:
        folders = self._folders_for(kind)
        if folders:
            last = folders[-1]
            if prefer_parent:
                parent = os.path.dirname(os.path.normpath(last))
                if parent and os.path.isdir(parent):
                    return parent
            if os.path.isdir(last):
                return last
        return get_last_dialog_dir()

    def _pick_folder(self, kind: str, *, append: bool) -> None:
        title_key = "ts_raw_folder_label" if kind == "raw" else "ts_fused_folder_label"
        start = self._browse_start_dir(kind, prefer_parent=append)
        if folder := FileDialog.getExistingDirectory(self, trans.t(title_key), start):
            set_last_dialog_dir(folder)
            if append:
                self._add_folders(kind, [folder])
            else:
                self._set_folders(kind, [folder])

    def _on_path_edited(self) -> None:
        if self._closing:
            return
        self._sync_chips_from_text("raw")
        self._sync_chips_from_text("fused")
        if self._folders_for("raw") and self._folders_for("fused"):
            self._start_scan()

    def _swap_paths(self) -> None:
        raw_p, fused_p = self._folders_for("raw"), self._folders_for("fused")
        self._set_folders("raw", fused_p, scan=False)
        self._set_folders("fused", raw_p, scan=False)
        if raw_p or fused_p:
            self._start_scan()

    def _stop_scan(self) -> None:
        self._scan_gen += 1
        worker, self._scan_worker = self._scan_worker, None
        if worker is not None and not sip.isdeleted(worker):
            worker.requestInterruption()
            if worker.isRunning():
                worker.wait(1500)

    def _start_scan(self) -> None:
        if self._closing:
            return
        raw_dirs = self._folders_for("raw")
        fused_dirs = self._folders_for("fused")
        if not raw_dirs or not fused_dirs:
            self.match_status_label.setText(trans.t("ts_status_select_folders"))
            return
        if any(not os.path.isdir(p) for p in (*raw_dirs, *fused_dirs)):
            self.match_status_label.setText(trans.t("ts_status_invalid_folder"))
            return
        self._stop_playback()
        self._stop_scan()
        self._scan_gen += 1
        gen = self._scan_gen
        self.match_status_label.setText(trans.t("ts_status_scanning"))
        self.export_btn.setEnabled(False)
        self.save_frame_btn.setEnabled(False)
        worker = _ScanWorker(gen, tuple(raw_dirs), tuple(fused_dirs), self)
        worker.progress.connect(self._on_scan_progress)
        worker.completed.connect(self._on_scan_completed)
        worker.finished.connect(lambda w=worker: self._on_scan_thread_finished(w))
        self._scan_worker = worker
        worker.start()

    def _on_scan_thread_finished(self, worker: _ScanWorker) -> None:
        if self._scan_worker is worker:
            self._scan_worker = None
        if not sip.isdeleted(worker):
            worker.deleteLater()

    def _on_scan_progress(self, generation: int, done: int, total: int) -> None:
        if not self._closing and generation == self._scan_gen and total > 0:
            self.match_status_label.setText(f"{trans.t('ts_status_scanning')} ({done}/{total})")

    def _apply_report_filter(self, *, preserve_selection: bool = False) -> None:
        current_name = self._current_pair().name if preserve_selection and self._current_pair() is not None else ""
        prev_excluded_names = (
            {self._report.pairs[i - 1].name for i in self._excluded_tps if 1 <= i <= len(self._report.pairs)}
            if preserve_selection else set()
        )
        self._report = self._raw_report.with_size_outliers_excluded(self.exclude_outliers_chk.isChecked())
        self._panel_size = tc.common_panel_size(
            self._report.pairs, str(self.align_combo.currentData() or "center_crop"),
        )
        n = len(self._report.pairs)
        self._excluded_tps = (
            {idx for idx, pair in enumerate(self._report.pairs, 1) if pair.name in prev_excluded_names}
            if prev_excluded_names else set()
        )
        target_idx = 1
        if current_name and n > 0:
            for idx, pair in enumerate(self._report.pairs, 1):
                if pair.name == current_name:
                    target_idx = idx
                    break
            else:
                target_idx = min(n, max(1, self.tp_spin.value()))
        with QSignalBlocker(self.tp_slider), QSignalBlocker(self.tp_spin), QSignalBlocker(self.start_tp_spin), QSignalBlocker(self.end_tp_spin):
            self.tp_slider.setRange(1, max(1, n))
            self.tp_spin.setRange(1, max(1, n))
            self.tp_slider.setValue(target_idx)
            self.tp_spin.setValue(target_idx)
            self.start_tp_spin.setRange(1, max(1, n))
            self.end_tp_spin.setRange(1, max(1, n))
            self.start_tp_spin.setValue(1)
            self.end_tp_spin.setValue(max(1, n))
        self._update_match_status()
        self._sync_controls()

    def _on_exclude_outliers_toggled(self) -> None:
        if not self._raw_report.pairs and not self._raw_report.size_outliers:
            return
        self._apply_report_filter(preserve_selection=True)
        if self._report.pairs:
            self._schedule_preview()

    def _on_scan_completed(self, generation: int, report: object, error: str) -> None:
        if self._closing or generation != self._scan_gen:
            return
        if error or not isinstance(report, tc.MatchReport):
            self._raw_report = tc.MatchReport()
            self._report = tc.MatchReport()
            self._panel_size = None
            self.match_status_label.setText(trans.t("ts_status_scan_failed").format(error=error))
            self.canvas.set_pixmap(None, status=error)
            self._sync_controls()
            return
        self._raw_report = report
        self._cache.clear()
        self._confirmed_signature = None
        self._reset_quality_state_for_new_dataset()
        self._apply_report_filter(preserve_selection=False)
        self._sync_quality_after_scan()
        if self._report.pairs:
            self._request_preview()
            if (self._report.skipped_raw or self._report.size_outliers) and self.isVisible():
                self._confirm_mismatches()
        else:
            self.canvas.set_pixmap(None, status=trans.t("ts_status_no_matches"))

    def _update_match_status(self) -> None:
        rep = self._report
        matched = len(rep.pairs)
        skipped_raw = len(rep.skipped_raw)
        ignored_fused = len(rep.ignored_fused)
        outliers = len(rep.size_outliers)
        if not matched:
            self.match_status_label.setText(trans.t("ts_status_no_matches"))
        else:
            if skipped_raw or ignored_fused:
                text = trans.t("ts_status_matched_with_skips").format(
                    matched=matched, skipped_raw=skipped_raw, ignored_fused=ignored_fused,
                )
            else:
                text = trans.t("ts_status_matched_clean").format(matched=matched)
            if outliers:
                text = f"{text} · {trans.t('ts_status_outliers_excluded').format(count=outliers)}"
            self.match_status_label.setText(text)
        self.mismatch_btn.setEnabled(rep.has_mismatches)

    def _show_mismatches(self) -> None:
        _MismatchDetailsDialog(self._report, self).exec()

    def _confirm_mismatches(self) -> bool:
        rep = self._report
        if not rep.skipped_raw and not rep.size_outliers:
            return True
        sig = rep.signature()
        if self._confirmed_signature == sig:
            return True
        outlier_sample = ", ".join(
            f"{p.fused.name} ({p.fused.width}\u00d7{p.fused.height})"
            for p in rep.size_outliers[:5]
        )
        if len(rep.size_outliers) > 5:
            outlier_sample += ", …"
        if not rep.skipped_raw:
            msg = trans.t("ts_outliers_notice_body").format(
                count=len(rep.size_outliers), matched=len(rep.pairs), sample=outlier_sample,
            )
            QMessageBox.information(self, trans.t("ts_outliers_notice_title"), msg)
            self._confirmed_signature = sig
            return True
        sample = ", ".join(r.name for r in rep.skipped_raw[:5])
        if len(rep.skipped_raw) > 5:
            sample += ", …"
        msg = trans.t("ts_mismatch_confirm_body").format(
            skipped=len(rep.skipped_raw), matched=len(rep.pairs), sample=sample,
        )
        if rep.size_outliers:
            msg += "\n\n" + trans.t("ts_outliers_combined_note").format(
                count=len(rep.size_outliers), sample=outlier_sample,
            )
        ans = QMessageBox.question(
            self, trans.t("ts_mismatch_confirm_title"), msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self._confirmed_signature = sig
            return True
        return False

    # -- Controls sync & preview rendering --

    def _current_pair(self) -> Optional[tc.MatchedPair]:
        pairs = self._report.pairs
        if not pairs:
            return None
        return pairs[min(len(pairs) - 1, max(0, self.tp_spin.value() - 1))]

    def _build_render_settings(self) -> tc.RenderSettings:
        mode = str(self.layer_mode_combo.currentData() or "index")
        val = float(self.layer_percent_spin.value()) if mode == "percent" else float(self.layer_index_spin.value())
        label = tc.LabelStyle(
            enabled=self.label_chk.isChecked(),
            text=self.label_text_edit.text(),
            position=str(self.label_pos_combo.currentData() or "top-left"),
            size_percent=float(self.label_size_spin.value()),
            transparent_bg=not self.label_bg_chk.isChecked(),
        )
        badges = tc.BadgeStyle(
            enabled=self.badges_chk.isChecked(),
            raw_text=self.raw_badge_edit.text(),
            fused_text=self.fused_badge_edit.text(),
            position=str(self.badge_pos_combo.currentData() or "auto"),
        )
        annotations = tc.AnnotationSettings(
            scale_bar=dict(self._scale_bar_cfg) if self.scale_bar_chk.isChecked() and self._scale_bar_cfg else None,
            label=label,
            badges=badges,
            timestamp_source=str(self.ts_source_combo.currentData() or "auto"),
            watermark=dict(self._watermark_cfg) if self.watermark_chk.isChecked() and self._watermark_cfg else None,
        )
        return tc.RenderSettings(
            layout=str(self.layout_combo.currentData() or "side_by_side"),
            layer_mode=mode,
            layer_value=val,
            align_mode=str(self.align_combo.currentData() or "center_crop"),
            annotations=annotations,
            wipe_motion=str(self.wipe_motion_combo.currentData() or "ping_pong"),
            wipe_period=float(self.wipe_period_spin.value()),
            wipe_split=self.wipe_split_slider.value() / 100.0,
            swap_sides=self.swap_sides_chk.isChecked(),
        ).normalized()

    def _sync_controls(self) -> None:
        has_pairs = bool(self._report.pairs)
        busy = self._export_worker is not None and self._export_worker.isRunning()
        for w in (self.prev_tp_btn, self.play_btn, self.next_tp_btn, self.tp_slider, self.tp_spin,
                  self.set_in_btn, self.set_out_btn, self.exclude_tp_btn, self.manage_excluded_btn,
                  self.layer_slider, self.save_frame_btn):
            w.setEnabled(has_pairs and not busy)
        selected_pairs = self._selected_export_pairs()
        self.export_btn.setEnabled(bool(selected_pairs) and not busy)
        self._sync_curation_controls(has_pairs, busy, len(selected_pairs))

        is_pct = self.layer_mode_combo.currentData() == "percent"
        self.layer_index_spin.setVisible(not is_pct)
        self.layer_percent_spin.setVisible(is_pct)
        pair = self._current_pair()
        max_layers = max(1, pair.raw.frame_count if pair is not None else max(1, self._report.max_layers))
        with QSignalBlocker(self.layer_slider):
            if is_pct:
                self.layer_slider.setRange(0, 100)
                self.layer_slider.setValue(int(round(self.layer_percent_spin.value())))
            else:
                self.layer_slider.setRange(1, max_layers)
                self.layer_slider.setValue(min(max_layers, self.layer_index_spin.value()))

        is_wipe = self.layout_combo.currentData() == "wipe"
        self._layout_form.setRowVisible(self.wipe_motion_combo, is_wipe)
        self._layout_form.setRowVisible(self.wipe_period_spin, is_wipe and self.wipe_motion_combo.currentData() != "fixed")
        self._layout_form.setRowVisible(self.wipe_split_slider, is_wipe)
        self.canvas.set_wipe_state(is_wipe, self.wipe_split_slider.value() / 100.0)

        px_um = float(self._scale_bar_cfg.get("px_um") or 0.0) if self._scale_bar_cfg else 0.0
        self.scale_bar_state_lbl.setText(
            trans.t("ts_scalebar_active_meta").format(px=f"{px_um:g}", pos=self._scale_bar_cfg.get("position", "bottom-right"))
            if self.scale_bar_chk.isChecked() and px_um > 0 else trans.t("ts_scalebar_disabled_meta")
        )
        self._update_layer_readout()
        self._update_export_summary()

    def _sync_curation_controls(self, has_pairs: bool, busy: bool, kept_count: int) -> None:
        total = len(self._report.pairs)
        cur = self.tp_spin.value()
        lo, hi = self.start_tp_spin.value(), self.end_tp_spin.value()
        effective = self._effective_excluded_tps()
        is_excluded = has_pairs and cur in effective
        with QSignalBlocker(self.exclude_tp_btn):
            self.exclude_tp_btn.setChecked(is_excluded)
        self.exclude_tp_btn.setText(trans.t("ts_restore_frame_btn" if is_excluded else "ts_exclude_frame_btn"))
        excl_count = len(effective)
        self.manage_excluded_btn.setText(
            trans.t("ts_manage_excluded_count_btn").format(count=excl_count) if excl_count else trans.t("ts_manage_excluded_btn")
        )
        trimmed = has_pairs and (lo > 1 or hi < total)
        self.reset_selection_btn.setEnabled(has_pairs and not busy and (trimmed or len(self._excluded_tps) > 0 or len(self._force_keep_tps) > 0))
        if not has_pairs:
            self.selection_status_label.setText("")
            self.canvas.set_overlay_notice("")
        else:
            if trimmed or excl_count:
                self.selection_status_label.setText(
                    trans.t("ts_selection_status_filtered").format(kept=kept_count, total=total, start=lo, end=hi, excluded=excl_count)
                )
            else:
                self.selection_status_label.setText(trans.t("ts_selection_status_all").format(total=total))
            self.selection_status_label.setToolTip(self.selection_status_label.text())
            self.canvas.set_overlay_notice(self._overlay_notice_for_tp(cur))
        self._update_timeline_strip()

    def _on_range_changed(self) -> None:
        lo, hi = self.start_tp_spin.value(), self.end_tp_spin.value()
        if lo > hi:
            if self.sender() is self.start_tp_spin:
                with QSignalBlocker(self.end_tp_spin):
                    self.end_tp_spin.setValue(lo)
            else:
                with QSignalBlocker(self.start_tp_spin):
                    self.start_tp_spin.setValue(hi)
        self._sync_controls()

    def _set_current_as_start(self) -> None:
        if not self._report.pairs:
            return
        cur = self.tp_spin.value()
        with QSignalBlocker(self.start_tp_spin), QSignalBlocker(self.end_tp_spin):
            self.start_tp_spin.setValue(cur)
            if self.end_tp_spin.value() < cur:
                self.end_tp_spin.setValue(cur)
        self._sync_controls()

    def _set_current_as_end(self) -> None:
        if not self._report.pairs:
            return
        cur = self.tp_spin.value()
        with QSignalBlocker(self.start_tp_spin), QSignalBlocker(self.end_tp_spin):
            self.end_tp_spin.setValue(cur)
            if self.start_tp_spin.value() > cur:
                self.start_tp_spin.setValue(cur)
        self._sync_controls()

    def _active_timepoints(self) -> list[int]:
        n = len(self._report.pairs)
        if not n:
            return []
        lo = min(n, max(1, self.start_tp_spin.value()))
        hi = min(n, max(lo, self.end_tp_spin.value()))
        step = max(1, self.stride_spin.value())
        excluded = self._effective_excluded_tps()
        return [i for i in range(lo, hi + 1, step) if i not in excluded]

    def _update_layer_readout(self) -> None:
        pair = self._current_pair()
        if pair is None:
            self.tp_info_label.setText("")
            self.tp_info_label.setToolTip("")
            self.layer_readout.setText("")
            return
        idx = self.tp_spin.value()
        total = len(self._report.pairs)
        mode = str(self.layer_mode_combo.currentData() or "index")
        val = float(self.layer_percent_spin.value()) if mode == "percent" else float(self.layer_index_spin.value())
        layer = tc.resolve_layer(pair.raw.frame_count, mode, val) + 1
        info = f"{pair.name} ({idx}/{total})"
        if idx in self._effective_excluded_tps():
            info = f"[{trans.t('ts_tag_excluded')}] {info}"
        elif idx < self.start_tp_spin.value() or idx > self.end_tp_spin.value():
            info = f"[{trans.t('ts_tag_out_of_range')}] {info}"
        self.tp_info_label.setText(info)
        self.tp_info_label.setToolTip(info)
        self.layer_readout.setText(trans.t("ts_layer_readout").format(layer=layer, layers=pair.raw.frame_count))

    def _selected_export_pairs(self) -> tuple[tc.MatchedPair, ...]:
        return tc.slice_pairs(
            self._report.pairs,
            start=self.start_tp_spin.value(),
            end=self.end_tp_spin.value(),
            stride=self.stride_spin.value(),
            excluded=self._effective_excluded_tps(),
        )

    def _video_options(self) -> sve.VideoExportOptions:
        return sve.VideoExportOptions(
            fps=float(self.fps_spin.value()),
            container=str(self.format_combo.currentData() or "mp4"),
            quality=str(self.quality_combo.currentData() or "balanced"),
            resolution=str(self.resolution_combo.currentData() or "original"),
        ).normalized()

    def _update_export_summary(self) -> None:
        pairs = self._selected_export_pairs()
        if not pairs:
            self.export_summary_label.setText(trans.t("ts_export_empty_selection") if self._report.pairs else "")
            return
        try:
            plan = tc.plan_export(pairs, self._build_render_settings(), self._video_options(), hold_frames=self.hold_spin.value())
        except ValueError:
            self.export_summary_label.setText("")
            return
        w, h = plan.frame_size
        base = trans.t("ts_export_summary").format(
            width=w, height=h, frames=plan.frames, fps=f"{plan.fps:g}", duration=f"{plan.duration:.1f}",
        )
        if self.layout_combo.currentData() == "dual_streams":
            base += " · " + trans.t("ts_dual_stream_note")
        self.export_summary_label.setText(base)

    def _on_tp_slider_changed(self, value: int) -> None:
        with QSignalBlocker(self.tp_spin):
            self.tp_spin.setValue(value)
        self._sync_controls()
        self._schedule_preview()

    def _on_tp_spin_changed(self, value: int) -> None:
        with QSignalBlocker(self.tp_slider):
            self.tp_slider.setValue(value)
        self._sync_controls()
        self._schedule_preview()

    def _on_layer_mode_changed(self) -> None:
        self._sync_controls()
        self._schedule_preview()

    def _on_layer_slider_changed(self, value: int) -> None:
        if self.layer_mode_combo.currentData() == "percent":
            with QSignalBlocker(self.layer_percent_spin):
                self.layer_percent_spin.setValue(float(value))
        else:
            with QSignalBlocker(self.layer_index_spin):
                self.layer_index_spin.setValue(value)
        self._update_layer_readout()
        self._schedule_preview()

    def _on_layer_index_changed(self, value: int) -> None:
        if self.layer_mode_combo.currentData() != "percent":
            with QSignalBlocker(self.layer_slider):
                self.layer_slider.setValue(min(self.layer_slider.maximum(), value))
        self._update_layer_readout()
        self._schedule_preview()

    def _on_layer_percent_changed(self, value: float) -> None:
        if self.layer_mode_combo.currentData() == "percent":
            with QSignalBlocker(self.layer_slider):
                self.layer_slider.setValue(int(round(value)))
        self._update_layer_readout()
        self._schedule_preview()

    def _on_canvas_wipe_drag(self, ratio: float) -> None:
        with QSignalBlocker(self.wipe_split_slider):
            self.wipe_split_slider.setValue(int(round(ratio * 100.0)))
        self._schedule_preview()

    def _on_visual_option_changed(self) -> None:
        if self._report.pairs:
            self._panel_size = tc.common_panel_size(self._report.pairs, str(self.align_combo.currentData() or "center_crop"))
        self._sync_controls()
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        if self._report.pairs and not self._closing:
            self._preview_debounce.start()

    def _request_preview(self) -> None:
        pair = self._current_pair()
        if pair is None or self._closing:
            return
        self._preview_gen += 1
        gen = self._preview_gen
        self._preview_busy = True
        settings = self._build_render_settings()
        if not self.canvas.is_fit():
            max_edge: Optional[int] = None
        else:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            max_edge = max(tc.PREVIEW_EDGE, min(2560, int(max(self.canvas.width(), self.canvas.height()) * dpr)))
        task = _PreviewTask(
            gen, pair, settings, self.tp_spin.value(), len(self._report.pairs),
            self._panel_size, settings.wipe_split, self._video_pool, self._cache,
            lambda: self._closing or gen != self._preview_gen, max_edge=max_edge,
        )
        self._preview_signals.add(task.signals)
        task.signals.finished.connect(self._on_preview_finished, Qt.ConnectionType.QueuedConnection)
        QThreadPool.globalInstance().start(task)

    def _on_preview_finished(self, generation: int, payload: object, error: str) -> None:
        if isinstance(sender := self.sender(), _PreviewSignals):
            self._preview_signals.discard(sender)
        if self._closing or generation != self._preview_gen or payload is _PREVIEW_CANCELLED:
            return
        self._preview_busy = False
        if error or payload is None:
            self.canvas.set_pixmap(None, status=error)
            return
        frame, _info, panel_size, is_full_res = payload
        self._last_sample_bgr = frame
        self._preview_is_full_res = bool(is_full_res)
        if self._panel_size is None:
            self._panel_size = panel_size
        self.canvas.set_pixmap(cv2_to_pixmap(frame))
        if self._playing:
            interval = max(40, int(round(1000.0 / max(1.0, float(self.fps_spin.value())))))
            self._play_timer.start(interval)

    # -- Playback, zoom, keyboard shortcuts --

    def _step_timepoint(self, delta: int) -> None:
        if not self._report.pairs:
            return
        n = len(self._report.pairs)
        nxt = ((self.tp_spin.value() - 1 + delta) % n) + 1
        self.tp_spin.setValue(nxt)

    def _step_layer(self, delta: int) -> None:
        if not self._report.pairs:
            return
        if self.layer_mode_combo.currentData() == "percent":
            self.layer_percent_spin.setValue(min(100.0, max(0.0, self.layer_percent_spin.value() + delta * 5.0)))
        else:
            self.layer_index_spin.setValue(min(self.layer_slider.maximum(), max(1, self.layer_index_spin.value() + delta)))

    def _toggle_playback(self) -> None:
        if self._playing:
            self._stop_playback()
        elif self._report.pairs:
            self._playing = True
            self.play_btn.setText("⏸")
            if not self._preview_busy:
                self._play_timer.start(40)

    def _stop_playback(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self.play_btn.setText("▶")

    def _advance_playback(self) -> None:
        if not self._playing or not self._report.pairs or self._preview_busy:
            return
        active = self._active_timepoints()
        if not active:
            self._stop_playback()
            return
        cur = self.tp_spin.value()
        nxt = next((i for i in active if i > cur), active[0])
        if nxt == cur:
            self._stop_playback()
            return
        self.tp_spin.setValue(nxt)

    def _fit_zoom(self) -> None:
        self.canvas.set_fit_view()

    def _toggle_zoom(self, checked: bool) -> None:
        self.canvas.set_actual_size(checked)

    def _on_canvas_zoom_changed(self, scale: float, is_fit: bool) -> None:
        with QSignalBlocker(self.zoom_btn):
            self.zoom_btn.setChecked(not is_fit and abs(scale - 1.0) < 0.03)
        has_img = self._last_sample_bgr is not None
        self.zoom_readout_label.setText(f"{int(round(scale * 100.0))}%" if has_img else "")
        if not is_fit and not self._preview_is_full_res and self._report.pairs and not self._preview_busy:
            self._schedule_preview()

    def keyPressEvent(self, event) -> None:
        focus = self.focusWidget()
        if not isinstance(focus, (QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit)):
            key = event.key()
            if key == Qt.Key.Key_Left:
                self._step_timepoint(-1)
                event.accept()
                return
            if key == Qt.Key.Key_Right:
                self._step_timepoint(1)
                event.accept()
                return
            if key == Qt.Key.Key_Up:
                self._step_layer(1)
                event.accept()
                return
            if key == Qt.Key.Key_Down:
                self._step_layer(-1)
                event.accept()
                return
            if key == Qt.Key.Key_Space:
                self._toggle_playback()
                event.accept()
                return
            if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.canvas.zoom_by(1.25)
                event.accept()
                return
            if key == Qt.Key.Key_Minus:
                self.canvas.zoom_by(1.0 / 1.25)
                event.accept()
                return
            if key in (Qt.Key.Key_0, Qt.Key.Key_F):
                self.canvas.set_fit_view()
                event.accept()
                return
            if key == Qt.Key.Key_1:
                self.canvas.set_actual_size(True)
                event.accept()
                return
            if key == Qt.Key.Key_BracketLeft:
                self._set_current_as_start()
                event.accept()
                return
            if key == Qt.Key.Key_BracketRight:
                self._set_current_as_end()
                event.accept()
                return
            if key in (Qt.Key.Key_X, Qt.Key.Key_Delete):
                self._toggle_exclude_current()
                event.accept()
                return
        super().keyPressEvent(event)

    # -- Native Scale Bar & Watermark configuration --

    def _clean_panel_sample(self) -> Optional[np.ndarray]:
        """Single unannotated panel at true panel_size so ScaleBar/Watermark preview matches 1:1."""
        pair = self._current_pair()
        if pair is None:
            return None
        try:
            scale = str(self.align_combo.currentData() or "center_crop") == "scale_fill"
            if str(self.layout_combo.currentData() or "side_by_side") == "raw_only":
                mode = str(self.layer_mode_combo.currentData() or "index")
                val = float(self.layer_percent_spin.value()) if mode == "percent" else float(self.layer_index_spin.value())
                img = tc.read_raw_layer(pair.raw, tc.resolve_layer(pair.raw.frame_count, mode, val), self._video_pool)
            else:
                img = tc.decode_still(pair.fused.path)
            panel = self._panel_size or (img.shape[1], img.shape[0])
            return tc.fit_panel(img, *panel, scale=scale)
        except (OSError, ValueError, RuntimeError) as exc:
            logger.debug("Could not prepare clean panel sample: %s", exc)
            return None

    def _configure_scale_bar(self) -> None:
        from dialogs.scalebar import ScaleBarDialog
        host = _ScaleBarHost(self, self._scale_bar_cfg, self._clean_panel_sample())
        dlg = ScaleBarDialog(host)
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                updated = host.to_cfg()
                if updated is not None:
                    self._scale_bar_cfg = updated
                    self.scale_bar_chk.setChecked(True)
                else:
                    self.scale_bar_chk.setChecked(False)
                self._sync_controls()
                self._schedule_preview()
        finally:
            dlg.deleteLater()
            host.deleteLater()

    def _configure_watermark(self) -> None:
        from dialogs.watermark import WatermarkDialog
        host = _WatermarkHost(self, self._watermark_cfg, self._clean_panel_sample())
        dlg = WatermarkDialog(host)
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                updated = host.to_cfg()
                self._watermark_cfg = updated
                self.watermark_chk.setChecked(updated is not None)
                self._schedule_preview()
        finally:
            dlg.deleteLater()
            host.deleteLater()

    # -- Save current frame & streaming video export --

    def _save_current_frame(self) -> None:
        pair = self._current_pair()
        if pair is None:
            return
        default = os.path.join(get_last_dialog_dir(), f"{pair.name}_compare.png")
        filters = "PNG (*.png);;TIFF (*.tif *.tiff);;JPEG (*.jpg *.jpeg)"
        path, _ = FileDialog.getSaveFileName(self, trans.t("ts_save_frame_btn"), default, filters)
        if not path:
            return
        set_last_dialog_dir(os.path.dirname(path))
        try:
            saved = tc.save_comparison_frame(
                pair, path, self._build_render_settings(),
                number=self.tp_spin.value(), total=len(self._report.pairs),
                panel_size=self._panel_size, pool=self._video_pool,
            )
            self._last_export_dir = os.path.dirname(saved)
            self.open_output_btn.setVisible(True)
            self.export_summary_label.setText(trans.t("ts_frame_saved").format(name=os.path.basename(saved)))
        except Exception as exc:
            QMessageBox.warning(self, trans.t("ts_dialog_title"), str(exc))

    def _start_export(self) -> None:
        pairs = self._selected_export_pairs()
        if not pairs:
            return
        if not self._confirm_mismatches():
            return
        self._stop_playback()
        settings = self._build_render_settings()
        vopts = self._video_options()
        spec = vopts.format_spec
        default_name = os.path.join(get_last_dialog_dir(), f"timeseries_compare{spec.extension}")
        path, _ = FileDialog.getSaveFileName(self, trans.t("ts_export_btn"), default_name, spec.file_filter)
        if not path:
            return
        if not path.lower().endswith(spec.extension):
            path += spec.extension
        set_last_dialog_dir(os.path.dirname(path))

        # Dual-stream explicit overwrite confirmation for both derived files
        if settings.layout == "dual_streams":
            targets = tc.output_paths(path, settings.layout)
            existing = [p for p in targets if os.path.exists(p)]
            if existing:
                ans = QMessageBox.question(
                    self, trans.t("ts_dual_overwrite_title"),
                    trans.t("ts_dual_overwrite_body").format(first=targets[0], second=targets[1]),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return

        self.save_preferences()
        self.progress_bar.setRange(0, len(pairs) * self.hold_spin.value())
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.open_output_btn.setVisible(False)
        self.cancel_btn.setText(trans.t("btn_cancel"))
        worker = _ExportWorker(
            pairs, path, settings, vopts, self.hold_spin.value(), self,
            save_frames=self.save_frames_chk.isChecked(),
            frame_format=str(self.frame_format_combo.currentData() or "png"),
        )
        worker.progress.connect(self._on_export_progress)
        worker.completed.connect(self._on_export_completed)
        self._export_worker = worker
        self._sync_controls()
        worker.start()

    def _on_export_progress(self, done: int, total: int) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)

    def _on_export_completed(self, ok: bool, result: object, error: str) -> None:
        self._export_worker = None
        self.progress_bar.setVisible(False)
        self.cancel_btn.setText(trans.t("btn_close"))
        self._sync_controls()
        if ok and isinstance(result, tc.ExportResult):
            self._last_export_dir = os.path.dirname(result.paths[0])
            self.open_output_btn.setVisible(True)
            names = ", ".join(os.path.basename(p) for p in result.paths)
            self.export_summary_label.setText(
                trans.t("ts_export_done").format(names=names, frames=result.frames, width=result.width, height=result.height)
            )
            detail = trans.t("ts_export_done_detail").format(
                paths="\n".join(result.paths), frames=result.frames, fps=f"{result.fps:g}",
            )
            if result.frames_dir:
                detail += "\n\n" + trans.t("ts_export_done_frames_note").format(
                    count=result.saved_frames, folder=result.frames_dir,
                )
            box = QMessageBox(QMessageBox.Icon.Information, trans.t("ts_dialog_title"), detail, QMessageBox.StandardButton.Ok, self)
            open_btn = box.addButton(trans.t("ts_open_output_btn"), QMessageBox.ButtonRole.ActionRole)
            open_frames_btn = (
                box.addButton(trans.t("ts_open_frames_dir_btn"), QMessageBox.ButtonRole.ActionRole)
                if result.frames_dir else None
            )
            box.exec()
            if box.clickedButton() is open_btn:
                self._reveal_path(result.paths[0])
            elif open_frames_btn is not None and box.clickedButton() is open_frames_btn:
                self._reveal_path(result.frames_dir)
        elif error == "cancelled":
            self.export_summary_label.setText(trans.t("ts_export_cancelled"))
        else:
            QMessageBox.warning(self, trans.t("ts_dialog_title"), error or trans.t("msg_save_failed_text"))

    def _open_output_folder(self) -> None:
        if self._last_export_dir and os.path.isdir(self._last_export_dir):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._last_export_dir))

    # -- Shutdown & cleanup --

    def _on_cancel_or_close(self) -> None:
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.requestInterruption()
            self.export_summary_label.setText(trans.t("ts_export_cancelling"))
            return
        self.reject()

    def _shutdown(self) -> None:
        self._closing = True
        self._stop_playback()
        self._preview_debounce.stop()
        self._preview_gen += 1
        self._stop_scan()
        self._stop_quality_scans()
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.requestInterruption()
            self._export_worker.wait(5000)
        QThreadPool.globalInstance().waitForDone(2000)
        self._video_pool.close()
        self._cache.clear()
        self.save_preferences()
        for child in self.findChildren(QThread):
            if not sip.isdeleted(child) and child.isRunning():
                child.requestInterruption()
                child.wait(5000)

    def reject(self) -> None:
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.requestInterruption()
            return
        self._shutdown()
        super().reject()

    def closeEvent(self, event) -> None:
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.requestInterruption()
            event.ignore()
            return
        self._shutdown()
        super().closeEvent(event)
