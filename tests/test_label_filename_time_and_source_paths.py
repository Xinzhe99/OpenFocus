"""Tests for filename timestamp extraction in labels and source context menu path/folder actions."""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from core.exif_macros import (
    EXIF_MACRO_TOKENS,
    expand_exif_macros,
    extract_exif_metadata,
    parse_filename_timestamp,
)
from utils.label_model import Label, LabelSet
from utils.validators import LabelConfig, build_label_text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_exif(date_str: str = "2026:11:27 14:30:00", subsec: str = "") -> bytes:
    exif = Image.Exif()
    exif[271] = "OpenCam"
    exif[272] = "OpenCam M1"
    exif[306] = date_str
    sub = {36867: date_str}
    if subsec:
        sub[37521] = subsec
    exif[0x8769] = sub
    return exif.tobytes()


# ---------------------------------------------------------------------------
# 1. Filename Timestamp Parser
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename,expected",
    [
        # Exact user microscope/timelapse pattern (earliest valid timestamp wins over trailing IDs & suffix).
        (
            "20261203T133634_343487_187bd2b6_000277_202612031500.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203T133634_343487_187bd2b6_000277_20261203150012.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        # ISO compact with T variants.
        (
            "20261203T133634.png",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203T133634_343487.png",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203T133634.343.png",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203T133634.5",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.500",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203T133634Z.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        # ISO separated variants.
        (
            "2026-12-03_13-36-34.jpg",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "2026-12-03 13.36.34.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "2026-12-03T13-36-34.343.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "2026_12_03_13_36_34_343.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "2026.12.03_13.36.34_343487.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        # Camera/phone compact variants.
        (
            "IMG_20261203_133634.jpg",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "DSC_20261203-133634.nef",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203_133634.png",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "20261203133634.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        (
            "IMG20261203133634.jpg",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
        # Leap year valid date.
        (
            "2024-02-29_08-05-09.tif",
            {
                "date": "2024-02-29",
                "time": "08:05:09",
                "time_ms": "08:05:09",
                "datetime": "2024-02-29 08:05:09",
            },
        ),
        # Time-only fallbacks.
        ("scan_13-36-34.tif", {"time": "13:36:34", "time_ms": "13:36:34"}),
        ("00001234_13-36-34.tif", {"time": "13:36:34", "time_ms": "13:36:34"}),
        ("scan_13_36_34.tif", {"time": "13:36:34", "time_ms": "13:36:34"}),
        ("scan_13.36.34.tif", {"time": "13:36:34", "time_ms": "13:36:34"}),
        ("T133634.tif", {"time": "13:36:34", "time_ms": "13:36:34"}),
        ("frame_T133634_343487.tif", {"time": "13:36:34", "time_ms": "13:36:34.343"}),
        # Date-only fallbacks.
        ("specimen_2026-12-03.tif", {"date": "2026-12-03"}),
        ("specimen_2026_12_03.tif", {"date": "2026-12-03"}),
        ("specimen_20261203_0001.tif", {"date": "2026-12-03"}),
        # Full paths use only basename stem (ignore parent directory timestamps).
        (
            r"C:\captures\20250101_000000\20261203T133634_343487.tif",
            {
                "date": "2026-12-03",
                "time": "13:36:34",
                "time_ms": "13:36:34.343",
                "datetime": "2026-12-03 13:36:34",
            },
        ),
    ],
)
def test_parse_filename_timestamp_valid_patterns(filename, expected):
    assert parse_filename_timestamp(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "",
        "   ",
        "frame_000277.tif",
        "187bd2b6.tif",
        "hash_187bd2b6_000277.png",
        "a20261203133634b.tif",
        "202612031500.tif",  # 12 digits: neither 8-digit date nor 14-digit datetime
        "2026-02-30_13-36-34.tif",  # Feb 30 invalid
        "20260230T133634.tif",  # Feb 30 invalid
        "2025-02-29_10-00-00.tif",  # Non-leap-year Feb 29 invalid
        "2026-13-01_10-00-00.tif",  # Month 13 invalid
        "2026-12-03_25-00-00.tif",  # Hour 25 invalid
        "2026-12-03_13-60-00.tif",  # Minute 60 invalid
        "2026-12-03_13-00-60.tif",  # Second 60 invalid
        "1899-12-31_12-00-00.tif",  # Year < 1900 invalid
        "2200-01-01_12-00-00.tif",  # Year > 2199 invalid
        "frame_25-36-34.tif",  # Invalid time-only hour
        "/data/20261203_133634/frame_001.tif",  # Timestamp only in directory name
    ],
)
def test_parse_filename_timestamp_rejects_invalid_and_ids(filename):
    assert parse_filename_timestamp(filename) == {}


def test_macro_extraction_filename_vs_exif_and_toggle():
    assert {"{time}", "{time_ms}", "{datetime}"} <= set(EXIF_MACRO_TOKENS)
    fn = "20261203T133634_343487_187bd2b6_000277_202612031500.tif"
    exif_bytes = _make_exif("2026:11:27 14:30:00", subsec="75")

    # Filename enabled, no EXIF -> filename fills time, time_ms, datetime, and fallback date.
    meta_fn_only = extract_exif_metadata(b"", filename=fn, extract_time_from_filename=True)
    assert meta_fn_only["date"] == "2026-12-03"
    assert meta_fn_only["time"] == "13:36:34"
    assert meta_fn_only["time_ms"] == "13:36:34.343"
    assert meta_fn_only["datetime"] == "2026-12-03 13:36:34"

    # Filename enabled + EXIF present -> filename populates time/time_ms/datetime, EXIF date preserved.
    meta_both = extract_exif_metadata(exif_bytes, filename=fn, extract_time_from_filename=True)
    assert meta_both["date"] == "2026-11-27 14:30:00"
    assert meta_both["time"] == "13:36:34"
    assert meta_both["time_ms"] == "13:36:34.343"
    assert meta_both["datetime"] == "2026-12-03 13:36:34"

    # Filename enabled, filename has NO timestamp -> EXIF DateTimeOriginal serves as fallback.
    meta_exif_fallback = extract_exif_metadata(
        exif_bytes, filename="frame_0001.tif", extract_time_from_filename=True
    )
    assert meta_exif_fallback["date"] == "2026-11-27 14:30:00"
    assert meta_exif_fallback["time"] == "14:30:00"
    assert meta_exif_fallback["time_ms"] == "14:30:00.750"
    assert meta_exif_fallback["datetime"] == "2026-11-27 14:30:00"

    # Filename extraction disabled -> filename timestamp is ignored completely.
    meta_disabled_no_exif = extract_exif_metadata(b"", filename=fn, extract_time_from_filename=False)
    assert "time" not in meta_disabled_no_exif
    assert "time_ms" not in meta_disabled_no_exif
    assert "datetime" not in meta_disabled_no_exif
    assert "date" not in meta_disabled_no_exif

    meta_disabled_with_exif = extract_exif_metadata(
        exif_bytes, filename=fn, extract_time_from_filename=False
    )
    assert meta_disabled_with_exif["time"] == "14:30:00"
    assert meta_disabled_with_exif["time_ms"] == "14:30:00.750"
    assert meta_disabled_with_exif["datetime"] == "2026-11-27 14:30:00"

    # Direct expand_exif_macros toggle.
    assert (
        expand_exif_macros("{datetime} ({time_ms})", None, filename=fn, extract_time_from_filename=True)
        == "2026-12-03 13:36:34 (13:36:34.343)"
    )
    assert (
        expand_exif_macros("{datetime} ({time_ms})", None, filename=fn, extract_time_from_filename=False)
        == " ()"
    )
    # Direct mapping with fractional seconds in `date` preserves subseconds in `{time_ms}`.
    assert expand_exif_macros("{time_ms}", {"date": "2026-12-03 13:36:34.750"}) == "13:36:34.750"
    assert expand_exif_macros("{time}", {"date": "2026-12-03 13:36:34.750"}) == "13:36:34"


# ---------------------------------------------------------------------------
# 2. LabelConfig / Label Model Persistence & Backward Compatibility
# ---------------------------------------------------------------------------

def test_label_model_extract_time_from_filename_roundtrip_and_legacy_default():
    cfg = LabelConfig()
    assert cfg.extract_time_from_filename is True

    cfg.format = "{time_ms}"
    cfg.extract_time_from_filename = False
    label = Label(cfg, label_id="lbl-time")
    raw = label.to_dict()
    assert raw["extract_time_from_filename"] is False

    restored = Label.from_dict(raw)
    assert restored.config.extract_time_from_filename is False
    assert restored.config.format == "{time_ms}"

    # Legacy .ofproj entry lacking extract_time_from_filename defaults to True.
    legacy = dict(raw)
    legacy.pop("extract_time_from_filename")
    restored_legacy = Label.from_dict(legacy)
    assert restored_legacy.config.extract_time_from_filename is True


# ---------------------------------------------------------------------------
# 3. Per-Frame Resolution, Snapshot Thread Safety & Add Label Dialog UX
# ---------------------------------------------------------------------------

def _make_label_manager(qapp, monkeypatch, filenames):
    from PyQt6.QtWidgets import QWidget
    from controllers.label_manager import LabelManager
    from utils import recovery

    monkeypatch.setattr(recovery, "write_snapshot", lambda _w: None)
    window = QWidget()
    window.raw_images = [np.full((180, 320, 3), 30, dtype=np.uint8) for _ in filenames]
    window.stack_images = []
    window.registration_results = [np.full((180, 320, 3), 40, dtype=np.uint8) for _ in filenames]
    window.image_filenames = list(filenames)
    window.registration_filenames = list(filenames)
    window.image_source_paths = [f"/captures/{name}" for name in filenames]
    window.current_display_index = 0
    window.current_result_index = 0
    window.fusion_result = np.full((180, 320, 3), 50, dtype=np.uint8)
    window.undo = []
    window.dirty = 0
    window.refreshes = 0
    window.push_label_undo = window.undo.append
    window._mark_project_dirty = lambda: setattr(window, "dirty", window.dirty + 1)
    window.refresh_annotation_views = lambda: setattr(window, "refreshes", window.refreshes + 1)
    window.statusBar = lambda: SimpleNamespace(showMessage=lambda *_a: None)
    return window, LabelManager(window)


def test_per_frame_filename_timestamps_and_thread_safe_snapshot(qapp, monkeypatch):
    filenames = [
        "20261203T133634_343487_187bd2b6_000277_202612031500.tif",
        "20261203T133635_512000_187bd2b6_000278_202612031500.tif",
        "20261203T133636_999000_187bd2b6_000279_202612031500.tif",
    ]
    window, manager = _make_label_manager(qapp, monkeypatch, filenames)
    try:
        cfg = LabelConfig()
        cfg.target = "input"
        cfg.format = "{time_ms}"
        cfg.font_size = 24
        cfg.x_location = 10
        cfg.y_location = 60
        manager.labels.add(Label(cfg))

        # Per-frame metadata resolves distinct timestamps.
        assert manager._exif_meta_for("input", 0)["time_ms"] == "13:36:34.343"
        assert manager._exif_meta_for("input", 1)["time_ms"] == "13:36:35.512"
        assert manager._exif_meta_for("input", 2)["time_ms"] == "13:36:36.999"

        # Snapshot captures filenames & metadata immutably so worker threads never touch GUI window.
        snap = manager.snapshot()

        class _NoGuiAccess:
            def __getattr__(self, name):
                raise AssertionError(f"Worker thread touched GUI window attribute: {name}")

        snap.window = _NoGuiAccess()

        results: list[np.ndarray] = []
        errors: list[Exception] = []

        def _worker():
            try:
                for idx in range(3):
                    meta = snap._exif_meta_for("input", idx)
                    assert meta["time_ms"] in ("13:36:34.343", "13:36:35.512", "13:36:36.999")
                    img = np.full((180, 320, 3), 20, dtype=np.uint8)
                    drawn = snap.prepare_bgr_image("input", img, idx)
                    results.append(drawn)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t = threading.Thread(target=_worker)
        t.start()
        t.join(timeout=5)
        assert not errors
        assert len(results) == 3
        # Each frame received visibly distinct burned pixels.
        assert not np.array_equal(results[0], results[1])
        assert not np.array_equal(results[1], results[2])
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_add_label_dialog_filename_time_controls_live_preview_and_chips(qapp, monkeypatch):
    from PyQt6.QtWidgets import QDialog

    filenames = [
        "20261203T133634_343487_187bd2b6_000277_202612031500.tif",
        "frame_without_time.tif",
    ]
    window, manager = _make_label_manager(qapp, monkeypatch, filenames)
    try:
        def _interact(dialog):
            # New chips are present and carry live sample tooltips.
            assert "{time}" in manager.macro_bar.buttons
            assert "{time_ms}" in manager.macro_bar.buttons
            assert "{datetime}" in manager.macro_bar.buttons
            assert "13:36:34.343" in manager.macro_bar.buttons["{time_ms}"].toolTip()
            assert manager.macro_bar.buttons["{time_ms}"].property("hasSample") is True

            # Checkbox checked by default & live detection readout shows full timestamp.
            assert manager.extract_filename_time_checkbox.isChecked() is True
            assert "2026-12-03 13:36:34.343" in manager.filename_time_status_label.text()

            # 1-click quick button switches default {value} to {time} and previews immediately.
            manager.use_filename_time_button.click()
            qapp.processEvents()
            assert manager.format_edit.text() == "{time}"
            assert "13:36:34" in manager.macro_preview_label.text()
            assert manager._ok_button.isEnabled() is True

            # Toggling extraction OFF clears filename time sample and disables apply when no text resolves.
            manager.extract_filename_time_checkbox.setChecked(False)
            qapp.processEvents()
            assert manager.macro_bar.buttons["{time}"].property("hasSample") is False
            assert manager._ok_button.isEnabled() is False

            # Clicking 1-click button re-enables extraction automatically.
            manager.use_filename_time_button.click()
            qapp.processEvents()
            assert manager.extract_filename_time_checkbox.isChecked() is True
            assert manager._ok_button.isEnabled() is True

            # Clicking {time_ms} chip inserts it cleanly.
            manager.format_edit.setText("")
            manager.macro_bar.buttons["{time_ms}"].click()
            qapp.processEvents()
            assert manager.format_edit.text() == "{time_ms}"
            assert "13:36:34.343" in manager.macro_preview_label.text()

            # Stepping to frame 2 (no timestamp in filename) updates readout cleanly.
            manager._preview_index.setValue(2)
            qapp.processEvents()
            assert "13:36:34" not in manager.filename_time_status_label.text()

            # Apply succeeds (frame 1 resolves to 13:36:34.343) and saves extract_time_from_filename=True.
            manager._ok_button.click()
            assert dialog.result() == QDialog.DialogCode.Accepted

        monkeypatch.setattr(QDialog, "exec", lambda dlg: (_interact(dlg), dlg.result())[1])
        manager.show_add_label_dialog()

        assert len(manager.labels) == 1
        saved = manager.labels.all()[0]
        assert saved.config.format == "{time_ms}"
        assert saved.config.extract_time_from_filename is True
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. Source List Context Menu: Copy File Path & Open in Folder
# ---------------------------------------------------------------------------

def _make_source_manager(qapp, names, paths=None, raw_images=None):
    from PyQt6.QtGui import QPixmap
    from PyQt6.QtWidgets import QMainWindow
    from controllers.source_manager import SourceManager
    from main import OpenFocus
    from tests.test_gui_units import _source_window
    from ui.right_panel import create_right_panel
    from ui.status_bar import WorkspaceStatusBar

    window = _source_window(names)
    panel = create_right_panel()
    window.right_panel_components = panel
    window.file_list = panel.file_list
    window.source_images_label = panel.source_images_label
    window.raw_images = (
        list(raw_images)
        if raw_images is not None
        else [np.zeros((16, 16, 3), dtype=np.uint8) for _ in names]
    )
    window.image_source_paths = list(paths) if paths is not None else []
    window.current_folder_path = ""
    window.excluded_frames = set()
    manager = SourceManager(window)
    window.included_indices = OpenFocus.included_indices.__get__(window)
    window.effective_stack = OpenFocus.effective_stack.__get__(window)
    window._status_host = QMainWindow()
    bar = WorkspaceStatusBar(window._status_host)
    window._status_host.setStatusBar(bar)
    window._review_status = bar._message_label
    window.statusBar = window._status_host.statusBar
    window.source_manager = manager
    manager.bind_source_actions(window.file_list)
    thumbs = [QPixmap(8, 8) for _ in names]
    manager.update_file_list(names, thumbs)
    return window, manager, panel


def _action_by_control_id(menu, control_id: str):
    for action in menu.actions():
        if action.property("controlId") == control_id:
            return action
    return None


def test_source_context_menu_copy_file_path_single_multi_and_pathless(qapp, tmp_path):
    from PyQt6.QtWidgets import QApplication
    from locales import trans

    f1 = tmp_path / "img_01.tif"
    f2 = tmp_path / "img_02.tif"
    f3 = tmp_path / "img_03.tif"
    for f in (f1, f2, f3):
        f.write_bytes(b"data")

    window, manager, panel = _make_source_manager(
        qapp,
        ["img_01.tif", "img_02.tif", "img_03.tif"],
        paths=[str(f1), str(f2), str(f3)],
    )
    try:
        # Single selection copies normalized file path and shows status confirmation.
        window.file_list.item(1).setSelected(True)
        menu = manager._build_source_context_menu({1}, clicked_row=1)
        copy_action = _action_by_control_id(menu, "source_copy_file_path")
        assert copy_action is not None
        assert copy_action.isEnabled() is True
        copy_action.trigger()
        assert QApplication.clipboard().text() == os.path.normpath(str(f2))
        assert window.statusBar().currentMessage() == trans.t("source_file_path_copied")
        menu.deleteLater()

        # Multi-selection copies newline-joined normalized paths in row order.
        window.file_list.clearSelection()
        window.file_list.item(0).setSelected(True)
        window.file_list.item(2).setSelected(True)
        menu_multi = manager._build_source_context_menu({0, 2}, clicked_row=2)
        copy_multi = _action_by_control_id(menu_multi, "source_copy_file_path")
        assert copy_multi is not None and copy_multi.isEnabled() is True
        copy_multi.trigger()
        assert QApplication.clipboard().text() == "\n".join(
            [os.path.normpath(str(f1)), os.path.normpath(str(f3))]
        )
        menu_multi.deleteLater()

        # Pathless in-memory frames disable both Copy File Path and Open in Folder.
        window.image_source_paths = []
        window.current_folder_path = ""
        menu_mem = manager._build_source_context_menu({0}, clicked_row=0)
        copy_mem = _action_by_control_id(menu_mem, "source_copy_file_path")
        open_mem = _action_by_control_id(menu_mem, "source_open_in_folder")
        assert copy_mem is not None and copy_mem.isEnabled() is False
        assert open_mem is not None and open_mem.isEnabled() is False
        menu_mem.deleteLater()
    finally:
        panel.widget.close()
        window._status_host.close()
        qapp.processEvents()


def test_source_context_menu_open_in_folder_exact_parent_and_missing(qapp, tmp_path, monkeypatch):
    import utils.file_manager as file_manager

    calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        file_manager,
        "select_in_file_manager",
        lambda path, *, parent, on_finished, **_k: (calls.append((path, parent)), on_finished(True)),
    )

    existing = tmp_path / "existing.tif"
    existing.write_bytes(b"ok")
    missing_in_existing_dir = tmp_path / "deleted.tif"
    missing_everywhere = tmp_path / "no_such_dir_999" / "missing.tif"

    window, manager, panel = _make_source_manager(
        qapp,
        ["existing.tif", "deleted.tif", "missing.tif"],
        paths=[str(existing), str(missing_in_existing_dir), str(missing_everywhere)],
    )
    try:
        # Existing file invokes select_in_file_manager with exact normalized file path.
        menu_ok = manager._build_source_context_menu({0}, clicked_row=0)
        open_ok = _action_by_control_id(menu_ok, "source_open_in_folder")
        assert open_ok is not None and open_ok.isEnabled() is True
        open_ok.trigger()
        assert calls == [(os.path.normpath(str(existing)), window)]
        menu_ok.deleteLater()

        # Deleted file whose parent directory exists is enabled and opens parent directory.
        calls.clear()
        menu_parent = manager._build_source_context_menu({1}, clicked_row=1)
        open_parent = _action_by_control_id(menu_parent, "source_open_in_folder")
        assert open_parent is not None and open_parent.isEnabled() is True
        open_parent.trigger()
        assert calls == [(os.path.normpath(str(tmp_path)), window)]
        menu_parent.deleteLater()

        # Missing file and missing parent directory disables Open in Folder.
        calls.clear()
        menu_missing = manager._build_source_context_menu({2}, clicked_row=2)
        open_missing = _action_by_control_id(menu_missing, "source_open_in_folder")
        assert open_missing is not None and open_missing.isEnabled() is False
        assert calls == []
        menu_missing.deleteLater()

        # Frame with .path attribute (SourceFrame-style) works even when image_source_paths is empty.
        calls.clear()
        window.image_source_paths = []
        window.raw_images[0] = SimpleNamespace(path=str(existing))
        menu_frame_path = manager._build_source_context_menu({0}, clicked_row=0)
        open_frame = _action_by_control_id(menu_frame_path, "source_open_in_folder")
        assert open_frame is not None and open_frame.isEnabled() is True
        open_frame.trigger()
        assert calls == [(os.path.normpath(str(existing)), window)]
        menu_frame_path.deleteLater()
    finally:
        panel.widget.close()
        window._status_host.close()
        qapp.processEvents()
