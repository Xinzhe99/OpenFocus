"""Regression tests for PR 2 dialog layouts, styling, and settings sync."""
from __future__ import annotations

from types import SimpleNamespace

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QDialog, QWidget

from core.render_queue import RenderQueueItem
from ui.render_queue_manager import RenderQueueManager
from dialogs.advanced_settings import AdvancedSettingsDialog
from dialogs.render_queue import RenderQueueDialog
from ui import styles
from utils import settings_store


def test_render_queue_dialog_theme_fallback_and_compact_empty_size(qapp):
    old_theme = styles.CURRENT_THEME
    try:
        styles.set_current_theme("dark")
        queue = RenderQueueManager()
        dialog = RenderQueueDialog(queue)
        try:
            assert dialog._theme == "dark"
            assert dialog.minimumWidth() == 520
            assert dialog.minimumHeight() == 260
            assert dialog.height() <= 300
            assert dialog.btn_enqueue_current.objectName() == "primaryButton"
            assert dialog.btn_pause_resume.objectName() == "secondaryButton"

            queue.enqueue(RenderQueueItem(
                label="OpenFocus - B · 24 frames",
                method="openfocus_b",
                align_method="ecc",
            ))
            qapp.processEvents()
            assert dialog.height() >= 360
        finally:
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()
    finally:
        styles.set_current_theme(old_theme)


def test_advanced_settings_ecc_syncs_both_and_copy_path_not_dirty(qapp, tmp_path, monkeypatch):
    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: store)

    window = QWidget()
    settings_store.load_window_settings(window)
    settings_store.load_parameter_memories(window)
    dirty_calls: list[bool] = []
    window._mark_project_dirty = lambda: dirty_calls.append(True)
    window.persist_settings = lambda: (
        settings_store.save_window_settings(window),
        settings_store.save_parameter_memories(window),
    )

    try:
        # 1. Changing export_copy_path must persist without marking .ofproj dirty
        dialog = AdvancedSettingsDialog(window)
        try:
            combo = dialog.combo_export_copy_path
            combo.setCurrentIndex(combo.findData("never"))
            dialog._apply()
            assert dialog.result() == QDialog.DialogCode.Accepted
            assert window.export_copy_path == "never"
            assert dirty_calls == []
        finally:
            dialog.close()
            dialog.deleteLater()
            qapp.processEvents()

        # 2. ECC convergence edits sync across both 'ecc' and 'both' methods
        dialog2 = AdvancedSettingsDialog(window)
        try:
            panel = dialog2.ecc_registration_panel
            panel.editors["iterations"].setValue(12)
            panel.editors["epsilon"].setValue(0.002)
            dialog2._apply()
            assert dialog2.result() == QDialog.DialogCode.Accepted
        finally:
            dialog2.close()
            dialog2.deleteLater()
            qapp.processEvents()

        store.sync()
        reloaded = QSettings(store.fileName(), QSettings.Format.IniFormat)
        monkeypatch.setattr(settings_store, "get_settings", lambda: reloaded)
        restored = SimpleNamespace()
        settings_store.load_parameter_memories(restored)
        assert restored._registration_parameters_by_method["ecc"]["iterations"] == 12
        assert restored._registration_parameters_by_method["ecc"]["epsilon"] == 0.002
        assert restored._registration_parameters_by_method["both"]["iterations"] == 12
        assert restored._registration_parameters_by_method["both"]["epsilon"] == 0.002
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()
