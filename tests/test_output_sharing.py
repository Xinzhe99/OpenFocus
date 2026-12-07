"""Behavioral coverage for output sharing, clipboard payloads, reveal, and atomic publication."""
import gc
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QLocale, QMimeData, QPoint, QTimer
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QAbstractItemView, QLabel, QMessageBox, QPushButton, QSlider, QWidget

from controllers.export_manager import ExportManager, _read_image_any
from controllers.label_manager import LabelManager
from controllers.output_manager import OutputManager, OutputRecord
import controllers.output_manager as output_module
from locales import trans
from tests._support import DummyStatusBar
from ui.status_bar import WorkspaceStatusBar
from utils.export_paths import publish_unique
from utils.image_utils import imwrite_auto
from utils.label_model import Label
from utils.output_share import (
    clipboard_mime_matches,
    encode_jpeg_preview,
    file_urls_mime_data,
    jpeg_mime_data,
    set_clipboard_payload,
)
from utils.validators import LabelConfig
from widgets.output_list import OutputListWidget


@pytest.fixture(autouse=True)
def nonblocking_share_errors(qapp, isolated_clipboard, monkeypatch):
    monkeypatch.setattr(output_module, "show_error_box", lambda *args, **kwargs: pytest.fail(f"Unexpected error: {args[1:]}"))
    yield
    gc.collect()
    qapp.processEvents()


class RecordingLabels:
    """Snapshot-compatible label renderer leaving a green top-left mark."""

    def __init__(self) -> None:
        self.labels, self.calls = [], []

    def snapshot(self, *, frame_ids_override=None):
        return self

    def applicable_labels(self, target, index, output_id=None):
        return []

    def prepare_bgr_image(self, target, image, index, output_id=None):
        self.calls.append((target, index, output_id))
        out = image.copy()
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        out[0:6, 0:6] = (0, 255, 0)
        return out


def host(qapp):
    window = QWidget()
    window.output_list = OutputListWidget(window)
    window.output_list.setGeometry(0, 0, 320, 240)
    window.output_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    window.output_list.set_window(window)
    window.output_label, window.lbl_result_info = QLabel(window), QLabel(window)
    window.result_slider, window.result_control_bar = QSlider(window), QWidget(window)
    window.fusion_results, window.fusion_result, window.registration_results = [], None, []
    window.image_filenames, window.image_source_paths = [], []
    window.label_manager = RecordingLabels()
    window.current_folder_path, window.scale_bar_enabled = "", False
    window.status = DummyStatusBar()
    window.statusBar = lambda: window.status
    window.output_manager = OutputManager(window)
    window.export_manager = ExportManager(window)
    return window


def add_record(window, image, label, *, kind="fusion", **attrs):
    record = OutputRecord.create(image, label, kind=kind)
    for name, value in attrs.items():
        setattr(record, name, value)
    if record.exported and record.exported_image is None and image is not None:
        record.exported_image = image
    return window.output_manager._insert_output(image, label, record), record


def _saved_item(window, path: Path, label: str = "saved", *, pixels=None, annotations_baked: bool = True, **attrs):
    img = pixels if pixels is not None else np.zeros((4, 4, 3), np.uint8)
    assert imwrite_auto(str(path), img, [])
    return add_record(window, img, label, exported=True, export_path=str(path), annotations_baked=annotations_baked, **attrs)


def _status_msgs(window) -> list[str]:
    return [msg for msg, _ in window.status.messages]


def menu_action(menu, text):
    return next(action for action in menu.actions() if action.text() == text)


def share_actions(window, target):
    menu = window.output_manager._build_output_context_menu(target)
    return [a for a in menu_action(menu, trans.t("menu_share")).menu().actions() if not a.isSeparator()]


def item_position(qapp, window, item):
    window.show()
    qapp.processEvents()
    return window.output_list.visualItemRect(item).center()


def clipboard_mime(qapp):
    qapp.processEvents()
    return qapp.clipboard().mimeData()


def clipboard_text(qapp):
    mime = clipboard_mime(qapp)
    return mime.text() if mime is not None else ""


def _decode_clipboard_jpeg(qapp) -> np.ndarray:
    payload = bytes(clipboard_mime(qapp).data("image/jpeg"))
    return cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)


def test_file_urls_round_trip_on_qt_clipboard(tmp_path):
    paths = [tmp_path / "结果 一.png", tmp_path / "second image.png"]
    code = (
        "import sys\nfrom pathlib import Path\nfrom PyQt6.QtWidgets import QApplication\n"
        "from utils.output_share import file_urls_mime_data, set_clipboard_payload\n"
        "app = QApplication([])\npaths = [Path(v) for v in sys.argv[1:]]\n"
        "assert set_clipboard_payload(file_urls_mime_data(paths))\n"
        "mime = app.clipboard().mimeData()\n"
        "assert [Path(u.toLocalFile()) for u in mime.urls()] == paths\n"
        "assert mime.text().replace('\\r\\n', '\\n').splitlines() == [str(p) for p in paths]\n"
    )
    res = subprocess.run([sys.executable, "-c", code, *(str(p) for p in paths)],
                         env=dict(os.environ, QT_QPA_PLATFORM="offscreen"), capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, res.stdout + res.stderr


def test_right_click_selection_blank_and_menu_state(qapp):
    window = host(qapp)
    first, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "first")
    second, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "second")
    window.output_list.clearSelection()
    first.setSelected(True)
    second.setSelected(True)
    qapp.processEvents()

    assert window.output_manager._prepare_output_context_selection(item_position(qapp, window, first)) is first
    assert window.output_list.currentItem() is first
    assert {i.text() for i in window.output_list.selectedItems()} == {"first", "second"}

    window.output_list.clearSelection()
    first.setSelected(True)
    assert window.output_manager._prepare_output_context_selection(item_position(qapp, window, second)) is second
    assert [i.text() for i in window.output_list.selectedItems()] == ["second"]

    assert window.output_manager._prepare_output_context_selection(QPoint(315, 235)) is None
    blank_actions = share_actions(window, None)
    assert [a.text() for a in blank_actions] == [trans.t("share_copy_preview"), trans.t("share_copy_paths"), trans.t("share_reveal")]
    assert not any(a.isEnabled() for a in blank_actions)
    qapp.clipboard().setText("sentinel")
    window.output_manager.share_copy_paths(None)
    assert qapp.clipboard().text() == "sentinel"


def test_share_menu_state_follows_selection_and_record_kind(qapp):
    window = host(qapp)
    first, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "stack_aligned")
    second, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "second")
    aligned, _ = add_record(window, None, "folder", kind="aligned", exported=True, export_path="")
    batch, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "stack_aligned", kind="batch")

    for selected, target, expected in [
        ([first, second], first, [True, True, True]),
        ([first, aligned], first, [True, False, True]),
        ([aligned], aligned, [False, False, False]),
        ([batch], batch, [True, True, True]),
    ]:
        window.output_list.clearSelection()
        for item in selected:
            item.setSelected(True)
        assert [a.isEnabled() for a in share_actions(window, target)] == expected


def test_save_as_and_retouch_follow_the_right_click_target(qapp):
    window = host(qapp)
    first, first_rec = add_record(window, np.zeros((8, 8, 3), np.uint8), "first", context=SimpleNamespace(source_count=1))
    second, _ = add_record(window, np.zeros((8, 8, 3), np.uint8), "second")
    window.output_list.clearSelection()
    first.setSelected(True)
    second.setSelected(True)
    saved, retouched = [], []
    window.output_manager.save_output_image_as, window.show_retouch_dialog = saved.append, retouched.append

    menu = window.output_manager._build_output_context_menu(first)
    menu_action(menu_action(menu, trans.t("output_export_menu")).menu(), trans.t("action_save_as")).trigger()
    menu_action(menu, trans.t("action_retouch")).trigger()
    assert saved == [first] and retouched == [first] and first_rec.retouchable
    assert {i.text() for i in window.output_list.selectedItems()} == {"first", "second"}


def test_copy_preview_places_real_jpeg_qimage_and_handles_modes(qapp):
    window = host(qapp)
    image = np.full((48, 64, 3), (200, 40, 20), np.uint8)
    image[8:24, 8:24] = (0, 0, 255)
    item, record = add_record(window, image, "preview")

    window.output_manager.share_copy_preview(item)
    mime = clipboard_mime(qapp)
    assert mime.hasFormat("image/jpeg")
    payload = bytes(mime.data("image/jpeg"))
    assert payload[:2] == b"\xff\xd8" and payload[-2:] == b"\xff\xd9"
    decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == image.shape
    assert int(decoded[16, 16, 2]) > int(decoded[16, 16, 0]) and int(decoded[40, 50, 0]) > int(decoded[40, 50, 2])
    qimage = mime.imageData()
    assert mime.hasImage() and isinstance(qimage, QImage) and not qimage.isNull() and (qimage.width(), qimage.height()) == (64, 48)
    assert _status_msgs(window) == [trans.t("msg_share_preview_copied")]
    assert not record.exported and record.export_path == ""

    gray_item, _ = add_record(window, np.tile(np.arange(32, dtype=np.uint8), (24, 1)), "gray")
    window.output_manager.share_copy_preview(gray_item)
    assert _decode_clipboard_jpeg(qapp).shape == (24, 32, 3)

    alpha = np.zeros((24, 32, 4), np.uint8)
    alpha[:, :, :3] = 200
    alpha_item, _ = add_record(window, alpha, "alpha")
    window.output_manager.share_copy_preview(alpha_item)
    alpha_dec = _decode_clipboard_jpeg(qapp)
    assert alpha_dec.shape == (24, 32, 3) and int(alpha_dec.mean()) > 80


def test_copy_preview_annotations_freeze_and_reentry(qapp, monkeypatch):
    window = host(qapp)
    item, record = add_record(window, np.full((40, 40, 3), 90, np.uint8), "annotated")
    window.output_manager.share_copy_preview(item)
    assert int(_decode_clipboard_jpeg(qapp)[2, 2, 1]) > 140
    assert window.label_manager.calls == [("output", 0, record.output_id)]

    window.label_manager.calls.clear()
    record.annotations_baked = True
    window.output_manager.share_copy_preview(item)
    assert int(_decode_clipboard_jpeg(qapp)[2, 2, 1]) < 120 and window.label_manager.calls == []

    window2 = host(qapp)
    item2, rec2 = add_record(window2, np.full((40, 40, 3), 90, np.uint8), "annotated")
    calls = []

    def fake_worker(parent, title, operation, *, show_progress=True):
        calls.append(show_progress)
        rec2.annotations_baked = True
        window2.output_manager.share_copy_preview(item2)
        return operation()

    monkeypatch.setattr(output_module, "run_pixel_worker", fake_worker)
    window2.output_manager.share_copy_preview(item2)
    assert calls == [True] and rec2.annotations_baked
    assert window2.label_manager.calls == [("output", 0, rec2.output_id)]
    assert int(_decode_clipboard_jpeg(qapp)[2, 2, 1]) > 140
    assert _status_msgs(window2) == [trans.t("msg_share_preview_copied")]


def test_copy_preview_failures_and_clipboard_validation(qapp, tmp_path, monkeypatch):
    window = host(qapp)
    empty_item, _ = add_record(window, np.zeros((0, 0, 3), np.uint8), "empty")
    item, _ = add_record(window, np.zeros((40, 40, 3), np.uint8), "preview")
    errors = []
    monkeypatch.setattr(output_module, "show_error_box", lambda *args: errors.append(args))
    qapp.clipboard().setText("sentinel")
    window.output_manager.share_copy_preview(empty_item)
    assert errors and errors[-1][1] == trans.t("msg_share_failed_title")
    assert qapp.clipboard().text() == "sentinel" and not window.status.messages and not window.output_manager._share_preview_active

    errors.clear()
    monkeypatch.setattr(output_module, "set_clipboard_payload", lambda mime: False)
    window.output_manager.share_copy_preview(item)
    assert errors and errors[0][1] == trans.t("msg_share_failed_title") and errors[0][2] == trans.t("msg_share_clipboard_failed")
    assert qapp.clipboard().text() == "sentinel" and not window.status.messages and not window.output_manager._share_preview_active

    with pytest.raises(ValueError):
        encode_jpeg_preview(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ValueError):
        encode_jpeg_preview(np.zeros(8, np.uint8))

    path = tmp_path / "file.png"
    path.write_bytes(b"x")
    expected_urls = file_urls_mime_data([path])
    assert not clipboard_mime_matches(expected_urls, QMimeData())
    assert not clipboard_mime_matches(expected_urls, file_urls_mime_data([tmp_path / "other.png"]))
    assert not clipboard_mime_matches(jpeg_mime_data(encode_jpeg_preview(np.full((4, 4, 3), 30, np.uint8))), QMimeData())

    class RejectingClipboard:
        def setMimeData(self, mime):
            pass

        def mimeData(self):
            return QMimeData()

    assert not set_clipboard_payload(expected_urls, RejectingClipboard())


def test_copy_paths_selection_unsaved_and_clipboard_rejection(qapp, tmp_path, monkeypatch):
    window = host(qapp)
    first_path, second_path = tmp_path / "结果 一.png", tmp_path / "second image.png"
    first, _ = _saved_item(window, first_path, "one")
    second, _ = _saved_item(window, second_path, "two")
    window.output_list.clearSelection()
    first.setSelected(True)
    second.setSelected(True)
    window.output_manager.share_copy_paths(first)
    mime = clipboard_mime(qapp)
    assert mime.hasUrls()
    assert {Path(u.toLocalFile()) for u in mime.urls()} == {first_path.resolve(), second_path.resolve()}
    assert set(clipboard_text(qapp).splitlines()) == {str(first_path.resolve()), str(second_path.resolve())}
    assert all(Path(u.toLocalFile()).is_file() for u in mime.urls())
    assert _status_msgs(window)[-1] == trans.t("msg_share_files_copied").format(n=2)

    single_win = host(qapp)
    only = tmp_path / "only.png"
    s_first, _ = _saved_item(single_win, only, "one")
    _saved_item(single_win, only, "two")
    single_win.output_list.clearSelection()
    s_first.setSelected(True)
    single_win.output_manager.share_copy_paths(s_first)
    assert [Path(u.toLocalFile()) for u in clipboard_mime(qapp).urls()] == [only.resolve()]

    monkeypatch.setattr(output_module.FileDialog, "getExistingDirectory",
                        lambda *a, **k: pytest.fail("copying a path opened a picker"))
    unsaved_item, unsaved_rec = add_record(single_win, np.full((12, 16, 3), 1200, np.uint16), "unsaved")
    qapp.clipboard().setText("sentinel")
    single_win.output_manager.share_copy_paths(unsaved_item)
    assert clipboard_text(qapp) == "sentinel" and _status_msgs(single_win)[-1] == trans.t("msg_share_save_first")
    assert not unsaved_rec.exported and not unsaved_rec.export_path

    s_first.setSelected(True)
    unsaved_item.setSelected(True)
    qapp.clipboard().setText("sentinel")
    single_win.output_manager.share_copy_paths(s_first)
    assert clipboard_text(qapp) == "sentinel" and _status_msgs(single_win)[-1] == trans.t("msg_share_save_first")

    err_win = host(qapp)
    err_item, _ = _saved_item(err_win, tmp_path / "saved.png", "saved")
    errors = []
    monkeypatch.setattr(output_module, "show_error_box", lambda *args: errors.append(args))
    monkeypatch.setattr(output_module, "set_clipboard_payload", lambda mime: False)
    qapp.clipboard().setText("sentinel")
    err_win.output_manager.share_copy_paths(err_item)
    assert errors and errors[0][1] == trans.t("msg_share_failed_title") and errors[0][2] == trans.t("msg_share_clipboard_failed")
    assert qapp.clipboard().text() == "sentinel" and not err_win.status.messages


def test_save_as_copies_actual_written_unicode_path(qapp, tmp_path, monkeypatch):
    window = host(qapp)
    item, record = add_record(window, np.full((12, 16, 3), 1200, np.uint16), "result")
    target = tmp_path / "融合 结果"
    monkeypatch.setattr(output_module.FileDialog, "getSaveFileName", lambda *a, **k: (str(target), "TIFF (*.tif *.tiff)"))
    window.output_manager.save_output_image_as(item)
    written = target.with_suffix(".tif")
    assert written.is_file() and record.export_path == str(written) and _read_image_any(str(written)).dtype == np.uint16
    assert clipboard_text(qapp) == str(written.resolve())
    assert [Path(u.toLocalFile()) for u in clipboard_mime(qapp).urls()] == [written.resolve()]
    message = _status_msgs(window)[-1]
    assert trans.t("export_path_copied") in message
    assert trans.t("export_saved_bytes").format(size=QLocale().toString(written.stat().st_size)) in message


@pytest.mark.parametrize("mode", ["default", "never"])
def test_save_as_feedback_copy_action_and_preference(qapp, tmp_path, monkeypatch, mode):
    window = host(qapp)
    bar = WorkspaceStatusBar(window)
    window.status, window.export_copy_path = bar, mode
    item, _ = add_record(window, np.zeros((12, 16, 3), np.uint8), "result")
    target = tmp_path / "结果.png"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(output_module.FileDialog, "getSaveFileName", lambda *a: (target.name, ""))
    clock = iter([10.0, 10.125])
    monkeypatch.setattr(output_module, "monotonic", lambda: next(clock))
    monkeypatch.setattr("controllers.export_manager.monotonic", lambda: next(clock))
    qapp.clipboard().setText("previous")

    window.output_manager.save_output_image_as(item)
    assert target.is_file() and qapp.clipboard().text() == (str(target) if mode == "default" else "previous")
    locale, message = QLocale(), bar.currentMessage()
    assert str(target) in message
    assert trans.t("export_saved_files").format(count=locale.toString(1)) in message
    assert trans.t("export_saved_bytes").format(size=locale.toString(target.stat().st_size)) in message
    assert trans.t("export_saved_elapsed").format(seconds=locale.toString(0.125, "f", 3)) in message
    copy_button = bar.findChild(QPushButton, "statusCopyPathButton")
    assert not copy_button.isHidden()
    copy_button.click()
    assert qapp.clipboard().text() == str(target)
    assert [Path(u.toLocalFile()) for u in qapp.clipboard().mimeData().urls()] == [target]
    bar.showMessage("different operation")
    assert copy_button.isHidden()


def _click_export_copy_action(qapp, window, export):
    observed = []

    def drive_dialog():
        box = qapp.activeModalWidget()
        if isinstance(box, QMessageBox):
            observed.append((box.icon(), box.informativeText(), qapp.clipboard().text()))
            button = next((b for b in box.buttons() if b.text() == trans.t("export_copy_path")), None)
            (button or box.button(QMessageBox.StandardButton.Ok)).click()

    timer = QTimer(window, interval=5)
    timer.timeout.connect(drive_dialog)
    timer.start()
    try:
        result = export()
    finally:
        timer.stop()
    [feedback] = observed
    return result, feedback


@pytest.mark.parametrize("mode", ["default", "always"])
def test_multipage_export_clipboard_modes(qapp, tmp_path, monkeypatch, mode):
    window = host(qapp)
    window.status, window.export_copy_path = WorkspaceStatusBar(window), mode
    window.raw_images = [np.zeros((12, 16, 3), np.uint16)] * 2
    path = tmp_path / "stack.tif"
    monkeypatch.setattr(output_module.FileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    clock = iter([5.0, 5.25])
    monkeypatch.setattr("controllers.export_manager.monotonic", lambda: next(clock))
    qapp.clipboard().setText("previous")

    _, (icon, info, clipboard_before) = _click_export_copy_action(
        qapp, window, lambda: window.export_manager.save_stack_as_multipage_tiff("input"),
    )
    assert path.is_file() and icon == QMessageBox.Icon.Information
    assert clipboard_before == (str(path) if mode == "always" else "previous") and qapp.clipboard().text() == str(path)
    locale = QLocale()
    assert trans.t("export_saved_files").format(count=locale.toString(1)) in info
    assert trans.t("export_saved_bytes").format(size=locale.toString(path.stat().st_size)) in info
    assert trans.t("export_saved_elapsed").format(seconds=locale.toString(0.25, "f", 3)) in info and str(path) in info


@pytest.mark.parametrize("fail_all", [False, True])
def test_selected_export_feedback_uses_only_actual_publications(qapp, tmp_path, monkeypatch, fail_all):
    from utils.ui_utils import show_error_box

    monkeypatch.setattr(output_module, "show_error_box", show_error_box)
    window = host(qapp)
    window.status, window.export_copy_path = WorkspaceStatusBar(window), "always"
    image = np.zeros((12, 16, 3), np.uint8)
    _, first = add_record(window, image, "New output")
    _, second = add_record(window, image, "Failed output")
    existing = tmp_path / "New output.png"
    existing.write_bytes(b"existing file")
    monkeypatch.setattr(output_module.FileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    write = window.output_manager._write_record_pixels
    monkeypatch.setattr(
        window.output_manager, "_write_record_pixels",
        lambda rec, *a, **kw: (_ for _ in ()).throw(OSError("write failed"))
        if (fail_all or rec.label == second.label) else write(rec, *a, **kw),
    )
    qapp.clipboard().setText("previous")
    success, (icon, info, clipboard_before) = _click_export_copy_action(
        qapp, window, lambda: window.output_manager.export_records([first, second]),
    )
    assert not success
    if fail_all:
        assert not first.exported and not second.exported and list(tmp_path.iterdir()) == [existing]
        assert icon == QMessageBox.Icon.Critical and "write failed" in info
        assert clipboard_before == qapp.clipboard().text() == "previous"
        return

    published = Path(first.export_path)
    assert published != existing and published.is_file() and not second.exported and existing.read_bytes() == b"existing file"
    assert icon == QMessageBox.Icon.Warning and clipboard_before == "previous"
    assert trans.t("export_saved_files").format(count=QLocale().toString(1)) in info
    assert trans.t("export_saved_bytes").format(size=QLocale().toString(published.stat().st_size)) in info
    assert "write failed" in info and qapp.clipboard().text() == str(published)


def test_cancelled_stack_reports_only_published_frames(qapp, tmp_path, monkeypatch):
    from utils import export_paths
    from utils.frame_pixels import PixelProgress

    window = host(qapp)
    bar = WorkspaceStatusBar(window)
    window.status, window.export_copy_path = bar, "always"
    progress, publish = PixelProgress(), export_paths.publish_unique
    monkeypatch.setattr(export_paths, "publish_unique", lambda *a, **kw: (p := publish(*a, **kw), progress.cancel(), p)[0])
    qapp.clipboard().setText("previous")
    image = np.zeros((12, 16, 3), np.uint8)
    assert window.export_manager.save_aligned_frames_as((image, image), ("first.png", "second.png"), "aligned", destination=tmp_path, progress=progress) is None
    [published] = list(tmp_path.rglob("*.png"))
    assert trans.t("compare_cancelled") in bar.currentMessage()
    assert trans.t("export_saved_files").format(count=QLocale().toString(1)) in bar.currentMessage()
    assert qapp.clipboard().text() == "previous"
    bar.findChild(QPushButton, "statusCopyPathButton").click()
    assert qapp.clipboard().text() == str(published)


@pytest.mark.parametrize("cancel", [True, False])
def test_save_as_cancel_or_failure_does_not_change_clipboard(qapp, tmp_path, monkeypatch, cancel):
    window = host(qapp)
    item, record = add_record(window, np.zeros((8, 8, 3), np.uint8), "result")
    monkeypatch.setattr(output_module.FileDialog, "getSaveFileName", lambda *a, **k: ("" if cancel else str(tmp_path / "fail.png"), ""))
    monkeypatch.setattr(output_module, "show_error_box", lambda *args: None)
    if not cancel:
        monkeypatch.setattr(window.output_manager, "_write_record", lambda *a, **k: (_ for _ in ()).throw(OSError("write failed")))
    qapp.clipboard().setText("sentinel")
    window.output_manager.save_output_image_as(item)
    assert clipboard_text(qapp) == "sentinel" and not record.exported


def test_saved_file_reuse_missing_and_aligned_folder_guards(qapp, tmp_path, monkeypatch):
    from utils import output_share
    window = host(qapp)
    item, record = add_record(window, np.zeros((8, 8, 3), np.uint8), "result")
    path = tmp_path / "saved.png"
    monkeypatch.setattr(output_module.FileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(output_share, "set_clipboard_payload", lambda mime: False)
    window.output_manager.save_output_image_as(item)
    assert path.is_file() and record.exported and record.export_path == str(path)
    assert trans.t("msg_share_clipboard_failed") in _status_msgs(window)[-1]

    jpg = tmp_path / "already.jpg"
    assert imwrite_auto(str(jpg), np.full((8, 8, 3), 70, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    before = jpg.read_bytes()
    j_item, j_rec = add_record(window, np.full((8, 8, 3), 70, np.uint8), "saved", exported=True, export_path=str(jpg))
    j_rec.exported_image, j_rec.exported_annotations = j_rec.image, window.output_manager._annotation_state(j_rec)
    monkeypatch.setattr(output_module.FileDialog, "getExistingDirectory", lambda *a, **k: pytest.fail("valid file must be reused"))
    window.output_manager.share_copy_paths(j_item)
    assert jpg.read_bytes() == before and [Path(u.toLocalFile()) for u in clipboard_mime(qapp).urls()] == [jpg.resolve()]

    saved = tmp_path / "saved_copy.png"
    c_item, c_rec = _saved_item(window, saved, "changed", pixels=np.full((8, 8, 3), 10, np.uint8), annotations_baked=False)
    c_rec.annotations_changed = True
    original = saved.read_bytes()
    window.output_manager.share_copy_paths(c_item)
    assert clipboard_text(qapp) == str(saved.resolve()) and saved.read_bytes() == original
    saved.unlink()
    qapp.clipboard().setText("sentinel")
    window.output_manager.share_copy_paths(c_item)
    assert clipboard_text(qapp) == "sentinel" and _status_msgs(window)[-1] == trans.t("msg_share_save_first")

    folder = tmp_path / "stack_aligned"
    folder.mkdir()
    a_item, _ = add_record(window, None, "stack_aligned", kind="aligned", exported=True, export_path=str(folder), annotations_baked=True)
    qapp.clipboard().setText("sentinel")
    window.output_manager.share_copy_paths(a_item)
    assert qapp.clipboard().text() == "sentinel"
    window.output_manager.share_copy_preview(a_item)
    assert qapp.clipboard().text() == "sentinel"


def test_reveal_persistent_temp_disappearing_and_failures(qapp, tmp_path, monkeypatch):
    window = host(qapp)
    saved = tmp_path / "saved.png"
    item, _ = _saved_item(window, saved, "saved")
    called = []
    monkeypatch.setattr(output_module, "select_in_file_manager", lambda p, **kw: (called.append(p), kw["on_finished"](True)))
    window.output_manager.share_reveal(item)
    assert called == [str(saved)]

    errors = []
    monkeypatch.setattr(output_module, "show_error_box", lambda *args: errors.append(args))
    monkeypatch.setattr(output_module, "select_in_file_manager", lambda p, **kw: kw["on_finished"](False))
    window.output_manager.share_reveal(item)
    assert errors and errors[-1][1] == trans.t("msg_share_failed_title") and errors[-1][2] == trans.t("msg_share_reveal_failed")

    errors.clear()
    monkeypatch.setattr(output_module, "select_in_file_manager", lambda p, **kw: (_ for _ in ()).throw(RuntimeError("no file manager")))
    window.output_manager.share_reveal(item)
    assert errors and errors[-1][1] == trans.t("msg_share_failed_title") and "no file manager" in errors[-1][3]

    vanish = tmp_path / "vanishing.png"
    v_item, v_rec = _saved_item(window, vanish, "saved")
    getsize = output_module.os.path.getsize
    monkeypatch.setattr(output_module.os.path, "getsize",
                        lambda p: (_ for _ in ()).throw(OSError("file disappeared")) if str(p) == str(vanish) else getsize(p))
    assert window.output_manager._share_persistent_path(v_rec) == ""
    errors.clear()
    window.output_manager._share_temp_dir = str(tmp_path)
    opened = []
    monkeypatch.setattr(output_module, "select_in_file_manager", lambda p, **kw: (opened.append(p), kw["on_finished"](True)))
    window.output_manager.share_reveal(v_item)
    assert not errors and v_rec.export_path == str(vanish) and len(opened) == 1 and Path(opened[0]) != vanish.resolve()

    unsaved_win = host(qapp)
    temp_dir = tmp_path / "temp_reveal"
    temp_dir.mkdir()
    unsaved_win.output_manager._share_temp_dir = str(temp_dir)
    u_item, u_rec = add_record(unsaved_win, np.zeros((6, 8, 3), np.uint8), "reveal")
    monkeypatch.setattr(output_module.FileDialog, "getExistingDirectory", lambda *a, **k: pytest.fail("no folder picker"))
    u_called = []
    monkeypatch.setattr(output_module, "select_in_file_manager", lambda p, **kw: (u_called.append(p), kw["on_finished"](True)))
    unsaved_win.output_manager.share_reveal(u_item)
    expected = str(temp_dir / "reveal.png")
    assert u_called == [expected] and Path(expected).is_file() and not u_rec.exported and u_rec.export_path == ""


def test_linux_selection_falls_back_only_when_selection_fails(qapp, tmp_path):
    from utils.file_manager import _LinuxReveal
    path, parent = str(tmp_path / "结果 一.png"), QWidget()
    fallback, results = [], []
    opener = lambda directory: fallback.append(directory) or True
    req = _LinuxReveal(path, parent, results.append, opener)
    req._finished(0, req.process.ExitStatus.NormalExit)
    assert results == [True] and fallback == []
    req = _LinuxReveal(path, parent, results.append, opener)
    req._finished(1, req.process.ExitStatus.NormalExit)
    req._error(None)
    assert results == [True, True] and fallback == [str(tmp_path)]


def test_jpeg_preview_watermark_freeze_and_transparent_flattening(qapp, monkeypatch):
    from utils import watermark
    from utils.image_utils import composite_transparent_for_display, to_display_uint8

    window = host(qapp)
    image = np.full((320, 480, 3), 12345, np.uint16)
    before = image.copy()
    config = watermark.WatermarkConfig(text="Frozen creator", size_percent=6.0)
    item, record = add_record(window, image, "watermarked", watermark_config=config.to_dict(), watermark_initialized=True)
    labelled = window.label_manager.prepare_bgr_image("output", image, 0, output_id=record.output_id)
    expected = encode_jpeg_preview(to_display_uint8(watermark.burn(labelled, config)))
    original_worker = output_module.run_pixel_worker

    def edit_before_work(parent, title, operation, **kwargs):
        record.watermark_config["text"] = "Later edit"
        return original_worker(parent, title, operation, **kwargs)

    monkeypatch.setattr(output_module, "run_pixel_worker", edit_before_work)
    window.output_manager.share_copy_preview(item)
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(bytes(clipboard_mime(qapp).data("image/jpeg")), np.uint8), cv2.IMREAD_UNCHANGED),
        cv2.imdecode(np.frombuffer(expected, np.uint8), cv2.IMREAD_UNCHANGED),
    )
    np.testing.assert_array_equal(record.image, before)
    assert not record.exported

    t_img = np.full((320, 480, 4), 12345, np.uint16)
    t_img[..., 3] = 65535
    t_img[:, :160, 3], t_img[:, 160:320, 3] = 0, 32767
    t_before = t_img.copy()
    t_cfg = watermark.WatermarkConfig(text="Creator", size_percent=6.0)
    t_item, t_rec = add_record(window, t_img, "transparent", watermark_config=t_cfg.to_dict(), watermark_initialized=True)
    decorated = t_img.copy()
    decorated[..., :3] = window.label_manager.prepare_bgr_image("output", t_img[..., :3], 0, output_id=t_rec.output_id)
    t_expected = encode_jpeg_preview(composite_transparent_for_display(watermark.burn(decorated, t_cfg)))
    window.output_manager.share_copy_preview(t_item)
    np.testing.assert_array_equal(
        cv2.imdecode(np.frombuffer(bytes(clipboard_mime(qapp).data("image/jpeg")), np.uint8), cv2.IMREAD_UNCHANGED),
        cv2.imdecode(np.frombuffer(t_expected, np.uint8), cv2.IMREAD_UNCHANGED),
    )
    np.testing.assert_array_equal(t_rec.image, t_before)


def _publish_concurrently(path, barrier, queue, data):
    def write(staging):
        Path(staging).write_bytes(data)
        barrier.wait(timeout=15)
    try:
        queue.put((publish_unique(path, write), data))
    except BaseException as exc:
        queue.put((None, repr(exc)))


def test_concurrent_publications_and_label_scope_validation(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    barrier, queue = ctx.Barrier(2), ctx.Queue()
    destination = str(tmp_path / "result.png")
    processes = [ctx.Process(target=_publish_concurrently, args=(destination, barrier, queue, v)) for v in (b"first", b"second")]
    for p in processes:
        p.start()
    results = [queue.get(timeout=30) for _ in processes]
    for p in processes:
        p.join(30)
        assert p.exitcode == 0
    assert len({path for path, _ in results}) == 2
    for path, expected in results:
        assert path is not None and Path(path).read_bytes() == expected
    assert not list(tmp_path.glob(".openfocus-staging-*"))

    window = SimpleNamespace(registration_frame_ids=["B", "A"])
    manager = LabelManager(window)
    cfg = LabelConfig()
    cfg.target, cfg.frame_ids, cfg.range = "registered", ["A"], "3"
    manager.labels.add(Label(cfg))
    frozen = manager.snapshot(frame_ids_override={"registered": ["A", "B"]})
    window.registration_frame_ids = ["C"]
    assert len(frozen.applicable_labels("registered", 0)) == 1 and frozen.applicable_labels("registered", 1) == []
    pixels = np.ones((3, 4, 4), dtype=np.uint16)
    manager._draw_errors["registered"] = "old error"
    assert manager.prepare_bgr_image("registered", pixels, 0) is pixels and manager._draw_errors["registered"] == ""
    with pytest.raises(ValueError):
        frozen.prepare_bgr_image("registered", pixels, 0)

    bad_mgr = LabelManager(SimpleNamespace())
    bad_cfg = LabelConfig()
    bad_cfg.target, bad_cfg.range = "output", "bad"
    bad_mgr.labels.add(Label(bad_cfg))
    with pytest.raises(ValueError, match="range"):
        bad_mgr.prepare_bgr_image("output", np.zeros((2, 2, 4), np.uint8), 0)
