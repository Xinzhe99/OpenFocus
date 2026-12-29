"""Focused UX tests for pixel progress modal, output drag-out, and list batching."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt, QThread
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QProgressBar,
    QSlider,
    QWidget,
)

from controllers.output_manager import ALIGNED_DIR_ROLE, OUTPUT_RECORD_ROLE, OutputManager, OutputRecord
from locales import trans
from ui import styles as ui_styles
from ui.frame_pixels import PixelProgress, _PixelProgress, run_pixel_worker
from widgets.output_list import OutputListWidget


def test_pixel_progress_is_styled_indeterminate_and_delayed(qapp, monkeypatch):
    parent = QWidget()
    shown_events = []
    orig_show = _PixelProgress.show

    def track_show(self):
        shown_events.append((self.styleSheet(), self.maximum(), self.findChild(QProgressBar)))
        orig_show(self)

    monkeypatch.setattr(_PixelProgress, "show", track_show)
    try:
        # Fast operation finishes well under 250ms: modal must never flash.
        res = run_pixel_worker(parent, "Quick Save", lambda: 42, delay_ms=250)
        assert res == 42
        assert shown_events == []

        # Slow operation past delay_ms shows styled dialog with indeterminate QProgressBar.
        progress = PixelProgress()
        def slow_op():
            time.sleep(0.08)
            progress.update(1, 2)
            time.sleep(0.08)
            progress.update(2, 2)
            return "done"

        res2 = run_pixel_worker(parent, "Slow Save", slow_op, progress=progress, delay_ms=20)
        assert res2 == "done"
        assert shown_events
        stylesheet, _, bar = shown_events[0]
        assert stylesheet == ui_styles.PROGRESS_DIALOG_STYLE
        assert bar is not None
    finally:
        parent.close()
        parent.deleteLater()
        qapp.processEvents()


def test_pixel_progress_cancel_sets_flag(qapp):
    parent = QWidget()
    progress = PixelProgress()
    dialog = _PixelProgress(parent, "Export", cancellable=True)
    try:
        dialog.canceled.connect(progress.cancel)
        from ui.progress import is_waiting
        assert is_waiting(dialog)
        dialog.reject()
        assert progress.cancelled
    finally:
        dialog.finish()
        dialog.deleteLater()
        parent.close()
        parent.deleteLater()
        qapp.processEvents()


def test_add_batch_outputs_and_export_records_collapse_into_single_worker_run(qapp, tmp_path, monkeypatch):
    import controllers.output_manager as output_mod
    from ui.file_dialogs import FileDialog
    from utils import scalebar

    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.output_list.set_window(window)
    window.fusion_results = []
    window.fusion_result = None
    window.result_control_bar = QWidget(window)
    window.result_slider = QSlider(window)
    window.lbl_result_img = SimpleNamespace(clear=lambda: None, setText=lambda _t: None,
                                            set_display_pixmap=lambda _p: None)
    window.lbl_result_info = SimpleNamespace(setText=lambda _t: None)
    window.output_label = SimpleNamespace(setText=lambda _t: None)
    window.label_manager = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(
            labels=(),
            prepare_bgr_image=lambda _target, img, _idx, **kw: img,
        ),
        display_bgr_image=lambda _target, img, _idx, **kw: img,
    )
    window.export_manager = SimpleNamespace(
        filename_from_label=lambda label: label,
        _safe_export_path=lambda path, extra=(): path,
    )
    manager = OutputManager(window)
    window.output_manager = manager
    monkeypatch.setattr(scalebar, "export_cfg", lambda *a, **kw: None)
    monkeypatch.setattr(scalebar, "calibration_px_um", lambda *a, **kw: None)
    monkeypatch.setattr(scalebar, "burn", lambda img, cfg: img)

    paths = []
    for i in range(4):
        p = tmp_path / f"batch_{i}.png"
        assert cv2.imwrite(str(p), np.full((16, 16, 3), 30 + i * 20, np.uint8))
        paths.append(str(p))

    worker_calls = []
    orig_worker = output_mod.run_pixel_worker

    def spy_worker(parent, title, op, **kwargs):
        worker_calls.append((title, kwargs.get("progress") is not None))
        return orig_worker(parent, title, op, **kwargs)

    monkeypatch.setattr(output_mod, "run_pixel_worker", spy_worker)
    try:
        added = manager.add_batch_outputs(paths)
        assert added == 4
        # Collapsed into ONE worker call with a loading title (not 'Save').
        assert len(worker_calls) == 1
        assert worker_calls[0][0] == trans.t("msg_loading_stack")

        worker_calls.clear()
        out_dir = tmp_path / "exported"
        out_dir.mkdir()
        monkeypatch.setattr(FileDialog, "getExistingDirectory", lambda *a, **kw: str(out_dir))
        records = [manager.record_for_row(r) for r in range(window.output_list.count())]
        assert manager.export_records(records)
        assert len(worker_calls) == 1
        assert worker_calls[0][0] == trans.t("action_save")
        assert len(list(out_dir.glob("*.png"))) == 4
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_aligned_stack_click_uses_loading_title_not_retouch(qapp, tmp_path, monkeypatch):
    import controllers.output_manager as output_mod

    aligned_dir = tmp_path / "stack_aligned"
    aligned_dir.mkdir()
    assert cv2.imwrite(str(aligned_dir / "f0.png"), np.full((16, 16, 3), 80, np.uint8))

    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.fusion_results = []
    window.fusion_result = None
    window.registration_results = []
    window.result_slider = QSlider(window)
    window.result_control_bar = QWidget(window)
    window.lbl_result_info = QLabel(window)
    manager = OutputManager(window)
    window.output_manager = manager
    monkeypatch.setattr(manager, "show_registration_result", lambda _idx: None)

    record = OutputRecord.create(None, "stack_aligned", kind="aligned", exported=True)
    record.export_path = str(aligned_dir)
    record.aligned_names = ("f0.png",)
    item = QListWidgetItem("stack_aligned")
    item.setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.addItem(item)
    window.output_list.setCurrentItem(item)

    titles = []
    monkeypatch.setattr(
        output_mod, "run_pixel_worker",
        lambda parent, title, op, **kw: titles.append(title) or op(),
    )
    try:
        manager.display_output_image_in_result_view(item)
        assert titles == [trans.t("msg_loading_stack")]
        assert titles[0] != trans.t("retouch_title")
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_drag_reuses_persistent_export_and_resolves_source_frames_off_ui_thread(qapp, tmp_path, monkeypatch):
    import ui.frame_pixels as frame_pixels
    import widgets.output_list as output_list_mod
    from core.source_frames import PREVIEW_CACHE, ensure_preview, scan_source
    from utils import scalebar

    src_png = tmp_path / "batch_out.png"
    assert cv2.imwrite(str(src_png), np.full((800, 1000, 3), 140, np.uint8))
    frame = scan_source(str(src_png))[0]
    preview = ensure_preview(frame)
    assert preview.shape[:2] != frame.shape[:2]

    # Case 1: up-to-date PNG matches drag_export_format='.png' -> reused directly without temp file.
    record_reuse = OutputRecord.create(frame, "batch_out.png", kind="batch", exported=True)
    record_reuse.annotations_baked = True
    record_reuse.watermark_baked = True
    record_reuse.watermark_initialized = True
    record_reuse.export_path = str(src_png)
    record_reuse.exported_image = frame

    # Case 2: SourceFrame batch output dragged as '.jpg' -> resolved via resolve_frame off UI thread.
    record_encode = OutputRecord.create(frame, "batch_encode", kind="batch", exported=True)
    record_encode.annotations_baked = True
    record_encode.watermark_baked = True
    record_encode.watermark_initialized = True
    record_encode.export_path = str(src_png)
    record_encode.exported_image = frame

    labels = SimpleNamespace(prepare_bgr_image=lambda _t, img, _i, **kw: img)
    monkeypatch.setattr(scalebar, "export_cfg", lambda *a, **kw: None)
    monkeypatch.setattr(scalebar, "burn", lambda img, cfg: img)

    dragged = []

    class FakeDrag:
        def __init__(self, _w):
            pass

        def setMimeData(self, mime):
            dragged.extend(url.toLocalFile() for url in mime.urls())

        def exec(self, actions):
            assert actions == Qt.DropAction.CopyAction

    monkeypatch.setattr(output_list_mod, "QDrag", FakeDrag)

    # First verify reuse when format matches '.png'
    widget = OutputListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    widget.addItem("batch_out.png")
    window = SimpleNamespace(
        fusion_results=[frame], fusion_result=frame, drag_export_format=".png",
        label_manager=SimpleNamespace(snapshot=lambda: labels),
        output_manager=SimpleNamespace(
            record_for_item=lambda _it: record_reuse,
            record_for_row=lambda _r: record_reuse,
        ),
    )
    manager = OutputManager(window)
    window.output_manager._share_persistent_path = manager._share_persistent_path
    widget.set_window(window)
    widget.item(0).setSelected(True)
    widget.startDrag(Qt.DropAction.CopyAction | Qt.DropAction.MoveAction)
    assert [os.path.normpath(p) for p in dragged] == [os.path.normpath(str(src_png))]
    assert widget._temp_files == []

    # Second verify SourceFrame encodes off the GUI thread when format differs ('.jpg')
    dragged.clear()
    threads = []
    orig_worker = frame_pixels.run_pixel_worker

    def spy_worker(parent, title, op, **kwargs):
        def wrapped():
            threads.append(QThread.currentThread() is not qapp.thread())
            return op()
        return orig_worker(parent, title, wrapped, **kwargs)

    monkeypatch.setattr(frame_pixels, "run_pixel_worker", spy_worker)
    window.drag_export_format = ".jpg"
    window.output_manager = SimpleNamespace(
        record_for_item=lambda _it: record_encode,
        record_for_row=lambda _r: record_encode,
        _share_persistent_path=manager._share_persistent_path,
    )
    window.fusion_results = [preview]
    PREVIEW_CACHE.clear()
    try:
        widget.startDrag(Qt.DropAction.CopyAction)
        assert len(dragged) == 1
        assert dragged[0].lower().endswith(".jpg")
        assert os.path.isfile(dragged[0])
        saved = cv2.imdecode(np.fromfile(dragged[0], dtype=np.uint8), cv2.IMREAD_COLOR)
        assert saved.shape == frame.shape
        np.testing.assert_array_equal(saved, np.full(frame.shape, 140, np.uint8))
        assert threads == [True]
        assert [os.path.normpath(p) for p in widget._temp_files] == [os.path.normpath(dragged[0])]
    finally:
        widget.cleanup_temp_files()
        assert not os.path.isfile(dragged[0])
        assert os.path.isfile(src_png)
    src_png.write_bytes(b'externally replaced')
    assert manager._share_persistent_path(record_reuse) == ''


@pytest.mark.parametrize('button_released', [False, True])
def test_drag_cleanup_waits_for_native_handoff(qapp, tmp_path, monkeypatch, button_released):
    from PyQt6.QtCore import QUrl
    import widgets.output_list as output_list_mod

    path = tmp_path / 'drag.png'
    path.touch()
    widget = OutputListWidget()
    widget.set_window(SimpleNamespace())
    widget.addItem('drag')
    widget.item(0).setSelected(True)
    prepared = []

    def prepare(_items):
        prepared.append(True)
        assert len(prepared) == 1
        widget._temp_files.append(str(path))
        return [QUrl.fromLocalFile(str(path))]

    class Drag:
        def __init__(self, _widget):
            assert not button_released

        def setMimeData(self, mime):
            assert os.path.samefile(mime.urls()[0].toLocalFile(), path)

        def exec(self, actions):
            widget.startDrag(actions)
            widget.cleanup_temp_files()
            assert path.is_file()

    monkeypatch.setattr(widget, '_prepare_drag_urls', prepare)
    monkeypatch.setattr(output_list_mod, 'QDrag', Drag)
    if button_released:
        buttons = iter((Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton))
        monkeypatch.setattr(output_list_mod, 'QApplication', SimpleNamespace(
            mouseButtons=lambda: next(buttons),
            keyboardModifiers=lambda: Qt.KeyboardModifier.NoModifier,
        ))
    widget.startDrag(Qt.DropAction.CopyAction)
    assert not path.exists()


def test_drag_unexported_aligned_stack_stages_to_temp_without_modal_picker(qapp, tmp_path):
    calls = []

    class FakeExporter:
        def save_aligned_frames_as(self, frames, names, label, *, destination=None, extension=None,
                                   record=None, progress=None, show_status=True):
            assert not show_status
            calls.append((destination, extension))
            assert destination is not None, "unexported aligned drag must stage to temp dir, not prompt"
            out = os.path.join(destination, f"{label}_aligned")
            os.makedirs(out, exist_ok=True)
            assert cv2.imwrite(os.path.join(out, "f0.png"), frames[0])
            return out

    widget = OutputListWidget()
    widget.set_window(SimpleNamespace(export_manager=FakeExporter()))
    record = OutputRecord.create(None, "aligned_mem", kind="aligned", exported=False)
    record.aligned_frames = (np.full((12, 12, 3), 90, np.uint8),)
    record.aligned_names = ("f0.png",)

    folder = widget._aligned_drag_folder(None, record)
    try:
        assert folder and os.path.isdir(folder)
        assert len(widget._temp_dirs) == 1
        assert calls == [(widget._temp_dirs[0], "png")]
    finally:
        stage = widget._temp_dirs[0]
        widget.cleanup_temp_files()
        assert not os.path.exists(stage)

    stale_export = tmp_path / 'old_export'
    current_export = tmp_path / 'current_export'
    stale_export.mkdir()
    current_export.mkdir()
    record.exported = True
    record.export_path = str(current_export)
    assert widget._aligned_drag_folder(str(stale_export), record) == str(current_export)
    record.annotations_changed = True
    try:
        assert widget._aligned_drag_folder(str(stale_export), record) != str(current_export)
        assert len(widget._temp_dirs) == 1
    finally:
        widget.cleanup_temp_files()


def test_file_list_uniform_item_sizes_and_updates_batching(qapp):
    from controllers.source_manager import SourceManager
    from PyQt6.QtGui import QPixmap

    class TrackingList(QListWidget):
        def __init__(self):
            super().__init__()
            self.update_states = []

        def setUpdatesEnabled(self, enabled):
            self.update_states.append(bool(enabled))
            super().setUpdatesEnabled(enabled)

    file_list = TrackingList()
    window = SimpleNamespace(
        file_list=file_list,
        raw_images=[],
        excluded_frames=set(),
        source_images_label=SimpleNamespace(setText=lambda _t: None),
    )
    manager = SourceManager(window)
    thumb = QPixmap(40, 40)
    manager.update_file_list(["a.png", "b.png"], [thumb, thumb])
    assert file_list.count() == 2
    assert file_list.update_states == [False, True]


def test_pixel_progress_cancel_disables_button_and_blocks_repeated_reject(qapp):
    from PyQt6 import sip
    from locales import trans
    from ui.frame_pixels import _PixelProgress

    dialog = _PixelProgress(None, "Exporting", cancellable=True)
    canceled_count = []

    def _on_canceled():
        canceled_count.append(True)
        dialog.mark_cancelling()

    dialog.canceled.connect(_on_canceled)
    try:
        dialog.show()
        btn = dialog._cancel_btn
        assert btn is not None and btn.isEnabled()
        btn.click()
        qapp.processEvents()
        # Cancel button stays alive (no mid-signal deletion) and is disabled.
        assert dialog.isVisible()
        assert not sip.isdeleted(btn)
        assert not btn.isEnabled()
        assert dialog.labelText() == trans.t("depth_cancelling")
        assert len(canceled_count) == 1

        # Repeated reject() calls do not re-emit canceled, and progress updates preserve the label.
        dialog.reject()
        dialog.set_progress(2, 5)
        assert len(canceled_count) == 1
        assert dialog.labelText() == trans.t("depth_cancelling")
        dialog.set_progress(6, 5)
        assert dialog.maximum() == dialog.value() == 6
    finally:
        dialog.finish()
        dialog.deleteLater()
        qapp.processEvents()


def test_pixel_progress_has_no_pending_auto_show(qapp):
    # QProgressDialog's built-in 4 s auto-show timer would re-show a dialog
    # that finished before its reveal delay if a nested event loop (such as
    # QDrag.exec()) holds back its deleteLater(). The modal dialog then blocks
    # all input and cannot be closed.
    from PyQt6.QtCore import QTimer

    for cancellable in (False, True):
        dialog = _PixelProgress(None, "Save", cancellable=cancellable)
        try:
            assert not any(timer.isActive() for timer in dialog.findChildren(QTimer))
            dialog.finish()
            assert not dialog.isVisible()
        finally:
            dialog.deleteLater()
            qapp.processEvents()


def _drag_event(source, urls):
    from PyQt6.QtCore import QUrl

    calls = []
    event = SimpleNamespace(
        source=lambda: source,
        mimeData=lambda: SimpleNamespace(
            hasUrls=lambda: bool(urls),
            urls=lambda: [QUrl.fromLocalFile(path) for path in urls]),
        acceptProposedAction=lambda: calls.append("accept"),
        ignore=lambda: calls.append("ignore"))
    return event, calls


def test_main_window_ignores_drops_from_its_own_output_list(qapp, tmp_path, monkeypatch):
    from controllers.source_manager import SourceManager
    import ui.app as app_module

    result = tmp_path / "result.jpg"
    result.write_bytes(b"")
    output_list = OutputListWidget()
    manager = SourceManager.__new__(SourceManager)
    opened = []
    monkeypatch.setattr(app_module, "dispatch_project_open",
                        lambda window, paths: opened.append(paths) or False)
    try:
        event, calls = _drag_event(output_list, [str(result)])
        assert not SourceManager.can_accept_drag(manager, event)
        SourceManager.handle_drop_event(manager, event)
        assert calls == ["ignore"]
        assert opened == []

        # Drags from other applications (no Qt source widget) still import.
        event, _ = _drag_event(None, [str(result)])
        assert SourceManager.can_accept_drag(manager, event)
    finally:
        output_list.deleteLater()
        qapp.processEvents()


def test_mixed_image_drop_reports_skipped_items_and_decode_errors(qapp, tmp_path, monkeypatch):
    from controllers import source_manager
    from core import resource_policy
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    snapshot = resource_policy.ResourceSnapshot(available_ram=4 << 30, total_ram=8 << 30)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: snapshot)
    dialogs = []
    monkeypatch.setattr(source_manager, "show_warning_box", lambda *args: dialogs.append(args[1:]))
    monkeypatch.setattr(source_manager, "show_message_box", lambda *args: dialogs.append(args[1:]))
    image = tmp_path / "valid.png"
    assert cv2.imwrite(str(image), np.zeros((48, 64, 3), np.uint8))
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"bad image")
    ignored = tmp_path / "notes.txt"
    ignored.touch()
    directory = tmp_path / "stack"
    directory.mkdir()
    event, calls = _drag_event(None, [str(path) for path in (image, ignored, corrupt, directory)])
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window.set_language("en")
    monkeypatch.setattr(window.source_manager, "_ask_load_scale", lambda **kwargs: 1.0)
    try:
        window.source_manager.handle_drop_event(event)
        assert calls == ["accept"]
        assert wait_until(lambda: window.source_manager._load_worker is None)
        assert not dialogs
        assert len(window.raw_images) == 1
        notice = window.statusBar().currentMessage()
        assert "Skipped 2 dropped" in notice
        assert "1 unreadable file" in notice
    finally:
        _destroy_main_window(qapp, window)


@pytest.mark.parametrize("cancelled", [False, True])
def test_unimported_drop_keeps_existing_feedback(qapp, tmp_path, monkeypatch, cancelled):
    from controllers import source_manager

    window = QMainWindow()
    manager = source_manager.SourceManager(window)
    image = tmp_path / "valid.png"
    image.touch()
    ignored = tmp_path / "notes.txt"
    ignored.touch()
    warnings = []
    monkeypatch.setattr(manager, "_ask_load_scale", lambda **kwargs: None)
    monkeypatch.setattr(source_manager, "show_warning_box", lambda *args: warnings.append(args[-1]))
    paths = [str(ignored), str(image)] if cancelled else [str(ignored)]
    event, calls = _drag_event(None, paths)
    try:
        manager.handle_drop_event(event)
        assert calls == ["ignore"]
        assert window.statusBar().currentMessage() == ""
        assert warnings == ([] if cancelled else [trans.t("msg_drop_no_supported_images_text")])
    finally:
        window.deleteLater()
        qapp.processEvents()


def test_batch_outputs_and_aligned_stacks_are_not_capped_by_max_history(qapp, tmp_path, monkeypatch):
    from utils import scalebar, watermark

    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.output_list.set_window(window)
    window.fusion_results = []
    window.fusion_result = None
    window.result_control_bar = QWidget(window)
    window.result_slider = QSlider(window)
    window.lbl_result_img = SimpleNamespace(clear=lambda: None, setText=lambda _t: None,
                                            set_display_pixmap=lambda _p: None)
    window.lbl_result_info = SimpleNamespace(setText=lambda _t: None)
    window.output_label = SimpleNamespace(setText=lambda _t: None)
    window.label_manager = SimpleNamespace(
        _labels=SimpleNamespace(any_enabled=lambda _t: False),
        display_bgr_image=lambda _target, img, _idx, **kw: img,
    )
    manager = OutputManager(window)
    window.output_manager = manager
    monkeypatch.setattr(scalebar, "export_cfg", lambda *a, **kw: None)
    monkeypatch.setattr(watermark, "export_cfg", lambda *a, **kw: None)

    row_changes = []
    window.output_list.currentRowChanged.connect(row_changes.append)
    display_calls = []
    monkeypatch.setattr(manager, "display_specific_fusion_result", lambda img: display_calls.append(img))
    queued_thumbs = []
    monkeypatch.setattr(manager, "_start_stack_thumbnail", lambda: queued_thumbs.append(len(manager._stack_thumbnail_queue)))

    batch_count = OutputManager.MAX_HISTORY + 15
    paths = []
    for i in range(batch_count):
        p = tmp_path / f"batch_{i:03d}.png"
        assert cv2.imwrite(str(p), np.full((16, 16, 3), (i * 7) % 255, np.uint8))
        paths.append(str(p))

    try:
        added = manager.add_batch_outputs(paths)
        assert added == batch_count
        assert window.output_list.count() == batch_count
        assert len(window.fusion_results) == batch_count
        assert row_changes == []
        assert len(display_calls) == 1
        assert window.output_list.currentRow() == 0

        # Subsequent interactive fusion history is still bounded by MAX_HISTORY without evicting batch outputs
        manager.MAX_HISTORY = 3
        for i in range(5):
            window.fusion_result = np.full((16, 16, 3), 20 + i * 10, np.uint8)
            manager.update_output_list_for_fusion(f"interactive {i}")
        records = [manager.record_for_row(r) for r in range(window.output_list.count())]
        batch_records = [r for r in records if r is not None and r.kind == "batch"]
        fusion_records = [r for r in records if r is not None and r.kind == "fusion"]
        assert len(batch_records) == batch_count
        assert len(fusion_records) == 3

        # Batch aligned stacks also bypass MAX_HISTORY and retain all thumbnail queue entries
        stacks = []
        for i in range(25):
            stack_dir = tmp_path / f"aligned_{i:02d}"
            stack_dir.mkdir()
            frame_path = stack_dir / "f0.png"
            assert cv2.imwrite(str(frame_path), np.full((16, 16, 3), 80, np.uint8))
            stacks.append({"path": str(stack_dir), "files": [str(frame_path)]})
        added_stacks = manager.add_batch_aligned_stacks(stacks)
        assert added_stacks == 25
        aligned_records = [
            manager.record_for_row(r) for r in range(window.output_list.count())
            if manager.record_for_row(r) is not None and manager.record_for_row(r).kind == "aligned"
        ]
        assert len(aligned_records) == 25
        assert len(manager._stack_thumbnail_queue) == 25
    finally:
        manager._stack_thumbnail_queue.clear()
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_add_batch_outputs_is_cancellable_and_stops_scanning(qapp, tmp_path, monkeypatch):
    import controllers.output_manager as output_mod
    import core.source_frames as sf

    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.output_list.set_window(window)
    window.fusion_results = []
    window.fusion_result = None
    manager = OutputManager(window)
    window.output_manager = manager

    paths = []
    for i in range(6):
        p = tmp_path / f"batch_cancel_{i}.png"
        assert cv2.imwrite(str(p), np.full((16, 16, 3), 20 + i * 10, np.uint8))
        paths.append(str(p))

    captured = {}
    scanned_paths = []
    real_scan = sf.scan_source

    def spy_scan(path, *args, **kwargs):
        scanned_paths.append(path)
        if len(scanned_paths) == 2:
            captured["progress"].cancel()
        return real_scan(path, *args, **kwargs)

    def spy_worker(parent, title, op, *, progress=None, cancellable=False, **kwargs):
        captured["title"] = title
        captured["progress"] = progress
        captured["cancellable"] = cancellable
        return op()

    monkeypatch.setattr(output_mod, "run_pixel_worker", spy_worker)
    monkeypatch.setattr(output_mod, "invoke_pixel_worker",
                        lambda fn, parent, title, op, **kw: fn(parent, title, op, **kw),
                        raising=False)
    monkeypatch.setattr(sf, "scan_source", spy_scan)
    import ui.frame_pixels as fp_mod
    monkeypatch.setattr(fp_mod, "invoke_pixel_worker",
                        lambda fn, parent, title, op, **kw: fn(parent, title, op, **kw))
    try:
        added = manager.add_batch_outputs(paths)
        assert captured["title"] == trans.t("msg_loading_stack")
        assert captured["cancellable"] is True
        assert captured["progress"] is not None
        assert added == 0
        assert len(scanned_paths) == 2
        assert window.output_list.count() == 0
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_aligned_stack_click_is_cancellable(qapp, tmp_path, monkeypatch):
    import controllers.output_manager as output_mod
    import core.source_frames as sf
    import ui.frame_pixels as fp_mod

    aligned_dir = tmp_path / "stack_aligned_cancel"
    aligned_dir.mkdir()
    names = tuple(f"f{i}.png" for i in range(5))
    for i, name in enumerate(names):
        assert cv2.imwrite(str(aligned_dir / name), np.full((16, 16, 3), 40 + i * 10, np.uint8))

    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.fusion_results = []
    window.fusion_result = None
    window.registration_results = []
    window.result_slider = QSlider(window)
    window.result_control_bar = QWidget(window)
    window.lbl_result_info = QLabel(window)
    manager = OutputManager(window)
    window.output_manager = manager

    record = OutputRecord.create(None, "stack_aligned_cancel", kind="aligned", exported=True)
    record.export_path = str(aligned_dir)
    record.aligned_names = names
    item = QListWidgetItem("stack_aligned_cancel")
    item.setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.addItem(item)
    window.output_list.setCurrentItem(item)

    captured = {}
    scanned = []
    real_scan = sf.scan_source

    def spy_scan(path, *args, **kwargs):
        scanned.append(path)
        if len(scanned) == 1:
            captured["progress"].cancel()
        return real_scan(path, *args, **kwargs)

    def spy_worker(parent, title, op, *, progress=None, cancellable=False, **kwargs):
        captured["cancellable"] = cancellable
        captured["progress"] = progress
        return op()

    monkeypatch.setattr(output_mod, "run_pixel_worker", spy_worker)
    monkeypatch.setattr(fp_mod, "invoke_pixel_worker",
                        lambda fn, parent, title, op, **kw: fn(parent, title, op, **kw))
    monkeypatch.setattr(sf, "scan_source", spy_scan)
    try:
        manager.display_output_image_in_result_view(item)
        assert captured["cancellable"] is True
        assert len(scanned) == 1
        assert window.registration_results == []
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()
