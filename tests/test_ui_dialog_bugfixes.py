"""Regression tests for verified UI, dialog, and control-channel bug fixes."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QPointF, QSettings
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QGraphicsItem, QPushButton, QVBoxLayout

from core.adaptive_split import compute_frame_descriptor
from core.algorithms import FUSION_DEFAULT, default_base_frame, fusion_algorithms
from core.control.protocol import ControlError
from dialogs.batch import BatchProcessingDialog
from dialogs.live_preview import LivePreviewDialog
from dialogs.mosaic import MosaicDialog
from dialogs.raw_develop import RawDevelopDialog
from dialogs.render_settings import RenderSettingsDialog
from dialogs.watch_folder import WatchFolderDialog
from main import OpenFocus
from ui.algorithm_combo import desktop_fusion_lock_reason, selected_item_enabled
from ui.control.server import ControlServer


@pytest.fixture
def window(qapp, monkeypatch, tmp_path):
    from utils import recovery, settings_store

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.clear()
    settings.setValue("ui/first_run_done", True)
    settings.setValue("updates/last_check_epoch", 9999999999)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(recovery, "_base_dir", lambda: str(tmp_path / "recovery"))
    monkeypatch.setenv("OPENFOCUS_CONTROL_FILE", str(tmp_path / "control.json"))

    win = OpenFocus()
    yield win
    win._project_dirty = False
    win.project_path = None
    win._force_quit = True
    win.close()
    deadline = time.monotonic() + 5.0
    while not getattr(win, "_shutdown_complete", False) and time.monotonic() < deadline:
        QTest.qWait(10)
    win.deleteLater()
    qapp.processEvents()


def test_clear_alignment_roi_buttons_invalidate_and_refresh_preview(window, monkeypatch):
    """Bug 1: QPushButton.clicked(bool) must not clobber clear_alignment_roi(refresh=True)."""
    calls: list[dict] = []
    monkeypatch.setattr(window, "_invalidate_aligned_preview", lambda **kw: calls.append(kw))

    window.alignment_roi = (10, 10, 50, 50)
    window._show_aligned_active = True
    window.btn_clear_align_area.setEnabled(True)
    window.btn_clear_align_area.click()
    assert window.alignment_roi is None
    assert calls == [{"refresh": True}]

    if getattr(window, "btn_reg_clear_align_area", None) is not None:
        calls.clear()
        window.alignment_roi = (10, 10, 50, 50)
        window.btn_reg_clear_align_area.setEnabled(True)
        window.btn_reg_clear_align_area.click()
        assert window.alignment_roi is None
        assert calls == [{"refresh": True}]


def test_live_preview_forwards_base_frame_and_sort_mode_from_window(window, monkeypatch):
    """Bug 2: LivePreviewDialog must forward workspace base_frame and stack_reverse_order."""
    images = [np.full((32, 32, 3), 80 + i * 20, dtype=np.uint8) for i in range(3)]
    window.set_fusion_method(FUSION_DEFAULT)
    window.set_brightness_option("base_correct", FUSION_DEFAULT, True)
    window.set_reverse_order(True)

    dlg = LivePreviewDialog(
        window,
        images=images,
        filenames=[f"f{i}.png" for i in range(3)],
        source_indices=[0, 1, 2],
        initial_method=FUSION_DEFAULT,
    )
    try:
        captured: dict = {}
        dlg._session_ready = True
        monkeypatch.setattr(dlg._worker, "request_render", lambda *a, **kw: captured.update(kw))
        dlg._submit_render(draft=False)
        assert captured["base_frame"] == default_base_frame(FUSION_DEFAULT, True)
        assert captured["sort_mode"] == "desc"
    finally:
        dlg.close()
        if getattr(dlg, "_worker", None) is not None and dlg._worker.isRunning():
            dlg._worker.wait(2000)
        dlg.deleteLater()


def test_set_brightness_option_syncs_checkboxes_and_render_settings(window):
    """Bug 3: Adopting brightness options must keep checkboxes and RenderSettingsDialog in sync."""
    method = FUSION_DEFAULT
    window.set_fusion_method(method)
    window.set_brightness_option("exposure_match", method, True)
    window.set_brightness_option("base_correct", method, False)

    with window._restore_scope():
        window.set_fusion_method(method)
        window.set_brightness_option("exposure_match", method, False)
        window.set_brightness_option("base_correct", method, True)

    assert window.exposure_match is False
    assert window.chk_exposure_match.isChecked() is False
    assert window.base_frame_correct is True
    assert window.chk_base_correct.isChecked() is True

    rsd = RenderSettingsDialog(window)
    try:
        rsd._load_draft()
        assert rsd._exposure_match.isChecked() is False
        assert rsd._workspace_options[window.chk_base_correct].isChecked() is True
    finally:
        rsd.close()
        rsd.deleteLater()


def test_control_dialog_accept_does_not_double_accept_or_bypass_btn_apply_validation(window, qapp):
    """Bug 4: dialog.accept must not call dialog.accept() after btn_apply on apply-primary dialogs."""
    srv = ControlServer(window)
    try:
        # Invalid DNG converter path: _apply() rejects and keeps dialog open; control must fail.
        rdlg = RawDevelopDialog(window, sample_paths=[])
        rdlg.edit_dng_path.setText("/nonexistent/invalid_dng_converter.exe")
        rdlg.show()
        srv._dialogs["raw_develop"] = rdlg
        with pytest.raises(ControlError) as exc_info:
            srv._cmd_dialog_accept({"title": rdlg.windowTitle()})
        assert exc_info.value.code == "invalid_argument"
        assert rdlg.applied_settings is None
        assert rdlg.isVisible()
        rdlg.close()
        rdlg.deleteLater()

        # Valid btn_apply dialog: accept() must be invoked once, never twice.
        accept_calls: list[int] = []

        class _ApplyOnlyDialog(QDialog):
            def __init__(self, parent):
                super().__init__(parent)
                self.setWindowTitle("Apply Only Test")
                self.btn_apply = QPushButton("Apply", self)
                self.btn_apply.clicked.connect(self._on_apply)
                QVBoxLayout(self).addWidget(self.btn_apply)

            def _on_apply(self):
                self.accept()

            def accept(self):
                accept_calls.append(1)
                super().accept()

        dlg = _ApplyOnlyDialog(window)
        dlg.show()
        srv._dialogs["apply_only"] = dlg
        res = srv._cmd_dialog_accept({"title": "Apply Only Test"})
        assert res["accepted"] is True
        assert len(accept_calls) == 1
        dlg.deleteLater()

        # Dialog with BOTH btn_apply and QDialogButtonBox.Ok still clicks both.
        events: list[str] = []

        class _ApplyAndOkDialog(QDialog):
            def __init__(self, parent):
                super().__init__(parent)
                self.setWindowTitle("Apply And OK Test")
                self.btn_apply = QPushButton("Apply", self)
                self.btn_apply.clicked.connect(lambda: events.append("apply"))
                box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok, self)
                box.accepted.connect(self.accept)
                lay = QVBoxLayout(self)
                lay.addWidget(self.btn_apply)
                lay.addWidget(box)

            def accept(self):
                events.append("ok")
                super().accept()

        dlg2 = _ApplyAndOkDialog(window)
        dlg2.show()
        srv._dialogs["apply_ok"] = dlg2
        res2 = srv._cmd_dialog_accept({"title": "Apply And OK Test"})
        assert res2["accepted"] is True
        assert events == ["apply", "ok"]
        dlg2.deleteLater()
    finally:
        srv.close()


def test_control_dialog_open_enforces_crop_and_rgba_gates(window):
    """Bug 5: dialog.open must enforce _stack_crop_active() and RGBA gates like GUI launchers."""
    srv = ControlServer(window)
    try:
        # RGBA frames rejected for depth and compare
        window.raw_images = [np.zeros((24, 24, 4), dtype=np.uint8) for _ in range(2)]
        window.image_filenames = ["a.png", "b.png"]
        for name in ("depth", "compare"):
            with pytest.raises(ControlError) as exc_info:
                srv._cmd_dialog_open({"name": name})
            assert exc_info.value.code == "invalid_argument"

        # Stack crop mode rejected for depth and compare even on RGB frames
        window.raw_images = [np.zeros((24, 24, 3), dtype=np.uint8) for _ in range(2)]
        crop_idx = window.combo_align.findData("center_crop")
        assert crop_idx >= 0
        window.combo_align.setCurrentIndex(crop_idx)
        assert window._stack_crop_active()
        for name in ("depth", "compare"):
            with pytest.raises(ControlError) as exc_info:
                srv._cmd_dialog_open({"name": name})
            assert exc_info.value.code == "invalid_argument"

        # RGBA output rejected for retouch
        rgba_record = SimpleNamespace(image=np.zeros((24, 24, 4), dtype=np.uint8), retouchable=True)
        window.output_list.addItem("rgba_out")
        window.output_list.setCurrentRow(0)
        orig_rec = window.output_manager.record_for_item
        window.output_manager.record_for_item = lambda _item: rgba_record
        try:
            with pytest.raises(ControlError) as exc_info:
                srv._cmd_dialog_open({"name": "retouch"})
            assert exc_info.value.code == "invalid_argument"
        finally:
            window.output_manager.record_for_item = orig_rec
            window.output_list.clear()
    finally:
        window.set_alignment_method("openfocus")
        window.raw_images = []
        window.image_filenames = []
        srv.close()


def test_watch_folder_enforces_fusion_lock_and_refreshes_on_flag_toggle(window, tmp_path, monkeypatch):
    """Bug 6: WatchFolderDialog must refresh fusion availability and block locked fusion methods."""
    import PyQt6.QtWidgets as qt_widgets

    warnings: list[str] = []
    monkeypatch.setattr(qt_widgets.QMessageBox, "warning", lambda _p, _t, msg: warnings.append(msg))

    in_dir, out_dir = tmp_path / "wf_in", tmp_path / "wf_out"
    in_dir.mkdir()
    out_dir.mkdir()

    wdlg = WatchFolderDialog(window)
    window._watch_folder_dialog = wdlg
    try:
        window.experimental_features = True
        window.apply_experimental_features()
        exp_ids = {a.id for a in fusion_algorithms() if a.experimental and not a.legacy}
        exp_idx = next(
            (i for i in range(wdlg.fusion_combo.count())
             if wdlg.fusion_combo.itemData(i) in exp_ids
             and not desktop_fusion_lock_reason(window, wdlg.fusion_combo.itemData(i))),
            -1,
        )
        assert exp_idx >= 0
        wdlg.fusion_combo.setCurrentIndex(exp_idx)
        assert selected_item_enabled(wdlg.fusion_combo) is True

        # Disabling experimental features in MainWindow must update the open WatchFolderDialog
        window.experimental_features = False
        window.apply_experimental_features(fallback_to_stable=True)
        assert selected_item_enabled(wdlg.fusion_combo) is False

        wdlg.watch_dir_edit.setText(str(in_dir))
        wdlg.output_dir_edit.setText(str(out_dir))
        started = MagicMock()
        wdlg.engine.start = started

        assert wdlg.start_monitoring() is False
        started.assert_not_called()
        assert warnings
    finally:
        window._watch_folder_dialog = None
        wdlg.close()
        wdlg.deleteLater()


def test_batch_adaptive_split_syncs_frame_range_controls(window, tmp_path):
    """Bug 7: Cached and <=1-frame adaptive split branches must sync frame_range_controls."""
    img_path = str(tmp_path / "sample.png")
    cv2.imwrite(img_path, np.full((32, 32, 3), 128, dtype=np.uint8))
    entries = [(img_path, None, float(i), f"img_{i}.png") for i in range(6)]
    desc = compute_frame_descriptor(entries[0])

    bdlg = BatchProcessingDialog(window)
    try:
        for e in entries:
            bdlg._adaptive_descriptor_cache[bdlg._adaptive_entry_key(e)] = desc
        bdlg.rb_single_folder.setChecked(True)
        bdlg.single_folder_images_with_times = entries

        bdlg.split_method_combo.setCurrentIndex(bdlg.split_method_combo.findData("count"))
        bdlg.param_spinbox.setValue(3)
        bdlg.update_single_folder_preview()
        assert bdlg.frame_range_controls.btn_preview.isEnabled() is True

        # Switch to cached adaptive split (6 frames in 1 stack) -> sync_for_dialog must run after stacks update
        seen_stacks: list[list[int]] = []
        orig_sync = bdlg.frame_range_controls.sync_for_dialog
        bdlg.frame_range_controls.sync_for_dialog = lambda d: (
            seen_stacks.append([len(s) for s in d.single_folder_stacks]),
            orig_sync(d),
        )[-1]
        bdlg.split_method_combo.setCurrentIndex(bdlg.split_method_combo.findData("adaptive"))
        assert seen_stacks[-1] == [6]

        # Empty single-folder list must disable frame range preview
        bdlg.frame_range_controls.sync_for_dialog = orig_sync
        bdlg.single_folder_images_with_times = []
        bdlg.update_single_folder_preview()
        assert bdlg.frame_range_controls.btn_preview.isEnabled() is False

        # Adaptive split hitting cache from empty state must re-enable frame range preview
        bdlg.single_folder_images_with_times = entries
        bdlg.update_single_folder_preview()
        assert bdlg.frame_range_controls.btn_preview.isEnabled() is True
    finally:
        bdlg.close()
        bdlg.deleteLater()


def test_render_settings_sensor_cleanup_marks_project_dirty(window, tmp_path):
    """Bug 8: Changing sensor_denoise / defect_mask_path in RenderSettingsDialog must dirty open project."""
    window.project_path = str(tmp_path / "demo.ofproj")
    window._project_dirty = False
    rsd = RenderSettingsDialog(window)
    try:
        rsd._load_draft()
        rsd.sensor_cleanup.denoise.setChecked(not bool(getattr(window, "sensor_denoise", False)))
        rsd.accept()
        assert window._project_dirty is True
    finally:
        rsd.close()
        rsd.deleteLater()


def test_raw_develop_selects_active_display_frame_sample(window, tmp_path):
    """Bug 9: RawDevelopDialog must resolve initial sample from current_display_index, not stale current_img_index."""
    jpg0 = str(tmp_path / "frame0.jpg")
    raw1 = str(tmp_path / "frame1.dng")
    raw2 = str(tmp_path / "frame2.dng")
    for p in (jpg0, raw1, raw2):
        open(p, "wb").close()

    window.image_source_paths = [jpg0, raw1, raw2]
    window.current_display_index = 2
    window.current_img_index = -1

    dlg = RawDevelopDialog(window)
    try:
        assert os.path.normcase(dlg._sample_path) == os.path.normcase(raw2)
    finally:
        dlg.close()
        dlg.deleteLater()


def test_mosaic_item_drag_preserves_mask_indicator(window):
    """Bug 10: Dragging a tile in MosaicDialog must preserve the mask-present indicator in list labels."""
    from locales import trans

    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    dlg = MosaicDialog(window)
    try:
        frame0 = SimpleNamespace(name="tile_0", image=img, preview=img, mask=mask, source_path="")
        frame1 = SimpleNamespace(name="tile_1", image=img, preview=img, mask=mask, source_path="")
        dlg.frames = [frame0, frame1]
        dlg.transforms = [np.eye(3, dtype=np.float64), np.eye(3, dtype=np.float64)]
        dlg.connected = [True, True]
        dlg._placed = [False, False]
        dlg.preview_opacities = [1.0, 1.0]
        dlg._rebuild()

        dlg.items[1].setPos(QPointF(5.0, 5.0))
        dlg._item_changed(dlg.items[1], QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged)

        mask_tag = trans.t("mosaic_mask_present")
        assert mask_tag in dlg.list.item(0).text()
        assert mask_tag in dlg.list.item(1).text()
    finally:
        dlg.close()
        dlg.deleteLater()
