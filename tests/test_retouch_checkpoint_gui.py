"""Retouch checkpoint actions in the workspace."""
import os

import numpy as np
import pytest

from locales import trans
from tests.test_retouch import _dialog


def _ready_dialog(qapp):
    return _dialog(qapp)


def _answer_summary(qapp, *, restore, during=None):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QMessageBox

    seen = []
    timer = QTimer()

    def answer():
        box = qapp.activeModalWidget()
        if not isinstance(box, QMessageBox):
            return
        timer.stop()
        cancel = box.button(QMessageBox.StandardButton.Cancel)
        seen.append((box.text(), box.defaultButton() == cancel))
        if during is not None:
            during(box)
        button = (next(button for button in box.buttons()
                       if box.buttonRole(button) == QMessageBox.ButtonRole.AcceptRole)
                  if restore else cancel)
        button.click()

    timer.timeout.connect(answer)
    timer.start(5)
    return timer, seen


def test_checkpoint_buttons_round_trip_and_refresh(qapp, monkeypatch, tmp_path):
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    checkpoint = tmp_path / "edits.ofretouch"
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (str(checkpoint), ""))
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(checkpoint), ""))
    try:
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        edited = dlg.doc.working.copy()
        dlg.btn_save_checkpoint.click()
        assert checkpoint.is_file()
        dlg._undo()
        assert not dlg.doc.is_dirty
        timer, summaries = _answer_summary(qapp, restore=True)
        dlg.btn_load_checkpoint.click()
        timer.stop()
        assert summaries == [(trans.t("retouch_checkpoint_summary").format(operations=1, undo=1, redo=0)
                              + "\n\n" + trans.t("retouch_checkpoint_sources_match"), True)]
        np.testing.assert_array_equal(dlg.doc.working, edited)
        np.testing.assert_array_equal(dlg._result_display, edited)
        assert dlg.doc.is_dirty and dlg.btn_apply.isEnabled() and dlg.btn_undo.isEnabled()
        dlg._undo()
        assert not dlg.doc.is_dirty and dlg.btn_redo.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_archive_checkpoint_summary_uses_metadata_without_pixels(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox
    from utils import retouch_checkpoint
    from utils.file_dialogs import FileDialog

    original, _ = _ready_dialog(qapp)
    path = tmp_path / "archive.ofretouch"
    try:
        original.doc.initialize_checkpoint()
        for x in (30, 70):
            assert original.begin_stroke(x, 40)
            original.end_stroke()
        original._undo()
        retouch_checkpoint._save_checkpoint(original.doc, path, None, project_snapshot=True)
    finally:
        original._allow_close = True
        original.close()

    dlg, _ = _ready_dialog(qapp)
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(path), ""))

    def reject_pixel_io(*args):
        raise AssertionError("summary read pixels")

    monkeypatch.setattr(retouch_checkpoint, "_fingerprint", reject_pixel_io)
    monkeypatch.setattr(retouch_checkpoint, "_read_payload", reject_pixel_io)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: pytest.fail(a[-1]))
    try:
        assert not dlg.doc.checkpoint_ready
        timer, summaries = _answer_summary(qapp, restore=False)
        dlg.btn_load_checkpoint.click()
        timer.stop()
        counts = trans.t("retouch_checkpoint_summary").format(operations=2, undo=1, redo=1)
        assert summaries == [(counts + "\n\n" + trans.t("retouch_checkpoint_sources_match"), True)]
        assert not dlg.doc.checkpoint_ready and not dlg.doc.is_dirty
    finally:
        dlg._allow_close = True
        dlg.close()


@pytest.mark.parametrize("project_dirty", [False, True])
def test_checkpoint_cancel_preserves_pixels_and_project_history(qapp, monkeypatch, tmp_path,
                                                               project_dirty):
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    path = tmp_path / "edits.ofretouch"
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    try:
        dlg.doc.initialize_checkpoint()
        dlg.doc.save_checkpoint(path)
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        if project_dirty:
            dlg._project_saved_operations = dlg.doc._operations
            dlg._undo()
            assert not dlg.doc.is_dirty and dlg._has_unsaved_changes() and dlg.doc.can_redo
        pixels = dlg.doc.working.copy()
        operations = dlg.doc._operations
        timer, summaries = _answer_summary(qapp, restore=False)
        dlg.btn_load_checkpoint.click()
        timer.stop()
        assert len(summaries) == 1 and summaries[0][1]
        assert trans.t("retouch_checkpoint_replace") in summaries[0][0]
        np.testing.assert_array_equal(dlg.doc.working, pixels)
        assert dlg.doc._operations is operations
        assert dlg.doc.can_redo if project_dirty else dlg.doc.can_undo
    finally:
        dlg._allow_close = True
        dlg.close()


@pytest.mark.parametrize("corruption", ["invalid_json", "metadata_mismatch", "changed_pixels"])
def test_checkpoint_failure_keeps_current_edits(qapp, monkeypatch, tmp_path, corruption):
    import json
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    path = tmp_path / "edits.ofretouch"
    errors = []
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    try:
        dlg.doc.initialize_checkpoint()
        dlg.doc.save_checkpoint(path)
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        edited = dlg.doc.working.copy()
        if corruption == "invalid_json":
            path.write_text("invalid checkpoint")
        elif corruption == "metadata_mismatch":
            record = json.loads(path.read_bytes())
            record["frames"][0]["offset_x"] += 1
            path.write_text(json.dumps(record))
        else:
            dlg.doc.frames[0].image[:] = 240
        timer, summaries = _answer_summary(qapp, restore=True)
        dlg.btn_load_checkpoint.click()
        timer.stop()
        assert len(errors) == 1
        if corruption == "invalid_json":
            assert not summaries
        else:
            status = ("retouch_checkpoint_sources_differ" if corruption == "metadata_mismatch"
                      else "retouch_checkpoint_sources_match")
            assert len(summaries) == 1 and trans.t(status) in summaries[0][0]
        np.testing.assert_array_equal(dlg.doc.working, edited)
        assert dlg.doc.can_undo and dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


@pytest.mark.parametrize(("archive", "change"), [
    (False, "replace"), (True, "rewrite"), (False, "remove"), (True, "during_replay"),
])
def test_checkpoint_file_changes_preserve_unsaved_session(qapp, monkeypatch, tmp_path, archive, change):
    from PyQt6.QtWidgets import QMessageBox
    from utils import retouch_checkpoint
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    path = tmp_path / "selected.ofretouch"
    other = tmp_path / "replacement.ofretouch"
    errors = []
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))

    def change_while_confirming(_):
        if change == "replace":
            os.replace(other, path)
        elif change == "rewrite":
            path.write_bytes(other.read_bytes())
        elif change == "remove":
            path.unlink()

    try:
        dlg.doc.initialize_checkpoint()
        assert dlg.begin_stroke(24, 40)
        dlg.end_stroke()
        retouch_checkpoint._save_checkpoint(dlg.doc, path, None, project_snapshot=archive)
        assert dlg.begin_stroke(76, 40)
        dlg.end_stroke()
        retouch_checkpoint._save_checkpoint(dlg.doc, other, None, project_snapshot=archive)
        dlg._undo()
        dlg._undo()
        assert dlg.begin_stroke(48, 40)
        dlg.end_stroke()
        working = dlg.doc.working.copy()
        operations = dlg.doc._operations
        if change == "during_replay":
            replay_checkpoint = retouch_checkpoint._replay_checkpoint

            def replay(*args):
                restored = replay_checkpoint(*args)
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
                return restored

            monkeypatch.setattr(retouch_checkpoint, "_replay_checkpoint", replay)
        timer, summaries = _answer_summary(qapp, restore=True, during=change_while_confirming)
        try:
            dlg.btn_load_checkpoint.click()
        finally:
            timer.stop()
        summary = trans.t("retouch_checkpoint_summary").format(operations=1, undo=1, redo=0)
        assert len(summaries) == 1 and summary in summaries[0][0]
        assert errors == [trans.t("retouch_checkpoint_changed")]
        np.testing.assert_array_equal(dlg.doc.working, working)
        assert dlg.doc._operations is operations and dlg.doc.can_undo and dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_refuses_input_and_hardlink(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog

    source = tmp_path / "input.png"
    source.write_bytes(b"original")
    alias = tmp_path / "alias.ofretouch"
    os.link(source, alias)
    dlg, _ = _ready_dialog(qapp)
    dlg.input_paths = (str(source),)
    target = [source]
    errors = []
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (str(target[0]), ""))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    try:
        dlg.btn_save_checkpoint.click()
        target[0] = alias
        dlg.btn_save_checkpoint.click()
        assert len(errors) == 2
        assert source.read_bytes() == alias.read_bytes() == b"original"
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_actions_disabled_during_stroke_and_preview(qapp):
    dlg, _ = _ready_dialog(qapp)
    try:
        assert dlg.begin_stroke(40, 40)
        assert not dlg.btn_save_checkpoint.isEnabled()
        assert not dlg.btn_load_checkpoint.isEnabled()
        dlg.end_stroke()
        dlg._press_preview("before")
        assert not dlg.btn_save_checkpoint.isEnabled()
        assert not dlg.btn_load_checkpoint.isEnabled()
        dlg._release_preview("before")
        assert dlg.btn_save_checkpoint.isEnabled()
        assert dlg.btn_load_checkpoint.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_translations_exist_for_each_locale():
    from locales import trans

    keys = ("retouch_checkpoint_save", "retouch_checkpoint_load",
            "retouch_checkpoint_loading", "retouch_checkpoint_load_failed",
            "retouch_checkpoint_filter", "retouch_checkpoint_input",
            "retouch_checkpoint_replace", "retouch_checkpoint_saving",
            "retouch_checkpoint_save_failed",
            "retouch_checkpoint_record_limit")
    keys += ("retouch_checkpoint_reading", "retouch_checkpoint_summary",
             "retouch_checkpoint_sources_match", "retouch_checkpoint_sources_differ",
             "retouch_checkpoint_restore", "retouch_checkpoint_changed")
    for language in trans.PACK_ORDER:
        for key in keys:
            assert trans.translations[language].get(key), (language, key)
        summary = trans.translations[language]["retouch_checkpoint_summary"]
        assert all(value in summary.format(operations=17, undo=23, redo=31)
                   for value in ("17", "23", "31"))


def test_checkpoint_replay_runs_off_gui_thread_and_cancels(qapp, monkeypatch, tmp_path):
    import threading
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    checkpoint = tmp_path / "edit.ofretouch"
    dlg.doc.initialize_checkpoint()
    dlg.doc.save_checkpoint(checkpoint)
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (str(checkpoint), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    gui_thread = threading.get_ident()
    replay_thread = []
    entered = threading.Event()
    pause = threading.Event()

    def replay(_path, cancelled, *, approved):
        replay_thread.append(threading.get_ident())
        entered.set()
        while not cancelled():
            pause.wait(0.01)
        raise ValueError("Retouch replay cancelled")

    monkeypatch.setattr(dlg.doc, "load_checkpoint", replay)
    ticks = []
    def cancel_when_started():
        if not entered.is_set():
            QTimer.singleShot(10, cancel_when_started)
            return
        ticks.append(True)
        dlg._checkpoint_dialog.cancel_button.click()

    try:
        before = dlg.doc.working.copy()
        timer, summaries = _answer_summary(qapp, restore=True)
        QTimer.singleShot(10, cancel_when_started)
        dlg.btn_load_checkpoint.click()
        timer.stop()
        assert len(summaries) == 1
        assert ticks and replay_thread[0] != gui_thread
        assert not errors and not dlg.doc.is_dirty
        np.testing.assert_array_equal(dlg.doc.working, before)
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_shortcuts_respect_focus_stroke_preview_and_modal(qapp, monkeypatch, tmp_path):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    path = tmp_path / "edits.ofretouch"
    dlg.input_paths = (str(tmp_path / "source.png"),)
    dlg.doc.initialize_checkpoint()
    dlg.doc.save_checkpoint(path)
    picks = []
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (picks.append(a[2]) or "", ""))
    monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a: (picks.append(str(path)) or str(path), ""))
    modifiers = Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier

    def press(widget):
        QTest.keyClick(widget, Qt.Key.Key_K, modifiers)
        QTest.keyClick(widget, Qt.Key.Key_L, modifiers)

    try:
        widget = dlg.num_diameter.spin
        widget.setFocus()
        qapp.processEvents()
        assert widget.hasFocus()
        press(widget)
        dlg.result_canvas.setFocus()
        qapp.processEvents()
        assert dlg.result_canvas.hasFocus()
        assert dlg.begin_stroke(40, 40)
        press(dlg.result_canvas)
        dlg.end_stroke()
        dlg._press_preview("before")
        press(dlg.result_canvas)
        dlg._release_preview("before")
        assert not picks
        # Send keys directly in the modal and try the actions while it is open.
        def modal(box):
            press(box)
            dlg._save_checkpoint()
            dlg._load_checkpoint()

        timer, summaries = _answer_summary(qapp, restore=False, during=modal)
        press(dlg.result_canvas)
        timer.stop()
        assert picks == [str(tmp_path / "demo-retouch.ofretouch"), str(path)]
        assert len(summaries) == 1
    finally:
        dlg._allow_close = True
        dlg.close()


def test_open_and_edits_do_not_scan_sources_and_changed_source_fails_save(qapp, monkeypatch, tmp_path):
    import threading
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from utils import retouch_checkpoint

    original = retouch_checkpoint.provenance
    calls = []
    def recording_provenance(*args, **kwargs):
        calls.append(threading.get_ident())
        return original(*args, **kwargs)
    monkeypatch.setattr(retouch_checkpoint, "provenance", recording_provenance)
    path = tmp_path / "history.ofretouch"
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (str(path), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    dlg, _ = _dialog(qapp)
    try:
        assert calls == []
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        before = dlg.doc.working.copy()
        assert calls == []
        dlg.doc.frames[0].image[:] = 240
        dlg.btn_save_checkpoint.click()
        assert calls and all(ident != threading.get_ident() for ident in calls)
        assert errors and not path.exists()
        np.testing.assert_array_equal(dlg.doc.working, before)
        assert dlg.doc.can_undo and dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_first_save_can_cancel_source_verification(qapp, monkeypatch, tmp_path):
    import threading
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from utils import retouch_checkpoint

    entered = threading.Event()
    pause = threading.Event()
    def slow_provenance(_doc, cancelled):
        entered.set()
        while not cancelled():
            pause.wait(0.01)
        raise ValueError('Retouch replay cancelled')
    monkeypatch.setattr(retouch_checkpoint, 'provenance', slow_provenance)
    path = tmp_path / 'history.ofretouch'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *args: (str(path), ''))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[-1]))
    dlg, _ = _dialog(qapp)
    def cancel():
        if entered.is_set():
            dlg._checkpoint_dialog.cancel_button.click()
        else:
            QTimer.singleShot(10, cancel)
    try:
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        before = dlg.doc.working.copy()
        QTimer.singleShot(10, cancel)
        dlg.btn_save_checkpoint.click()
        assert not path.exists() and not errors and not dlg.doc.checkpoint_ready
        np.testing.assert_array_equal(dlg.doc.working, before)
        assert dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_save_runs_off_gui_thread_and_cancels(qapp, monkeypatch, tmp_path):
    import threading
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog

    dlg, _ = _ready_dialog(qapp)
    checkpoint = tmp_path / "edit.ofretouch"
    checkpoint.write_bytes(b"previous checkpoint")
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (str(checkpoint), ""))
    errors, threads = [], []
    entered = threading.Event()
    pause = threading.Event()
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    def save(_path, cancelled):
        threads.append(threading.get_ident())
        entered.set()
        while not cancelled():
            pause.wait(0.01)
        raise ValueError("Retouch checkpoint saving cancelled")
    monkeypatch.setattr(dlg.doc, "save_checkpoint", save)
    def cancel_when_started():
        if entered.is_set():
            dlg._checkpoint_dialog.cancel_button.click()
        else:
            QTimer.singleShot(10, cancel_when_started)
    try:
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        QTimer.singleShot(10, cancel_when_started)
        dlg.btn_save_checkpoint.click()
        assert threads and threads[0] != threading.get_ident()
        assert not errors and checkpoint.read_bytes() == b"previous checkpoint"
        assert dlg.doc.is_dirty and dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()


def test_checkpoint_record_limit_warns_and_keeps_apply_available(qapp, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from dialogs.retouch import _ToneDialog
    from locales import trans

    dlg, _ = _ready_dialog(qapp)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: QMessageBox.StandardButton.Yes)
    try:
        assert dlg.begin_stroke(40, 40)
        dlg.end_stroke()
        edited = dlg.doc.working.copy()
        dlg.doc._point_count = 249999
        assert dlg.begin_stroke(50, 50)
        dlg.stroke_to(51, 51)
        dlg.end_stroke()
        np.testing.assert_array_equal(dlg.doc.working, edited)
        dlg.doc._cursor = 100000
        assert not dlg.begin_stroke(40, 40)
        dlg._restore_all()
        tone = _ToneDialog(dlg.doc, dlg)
        tone.exposure.spin.setValue(100)
        tone._apply()
        worker = tone.worker
        assert worker.wait(5000)
        qapp.processEvents()
        assert warnings == [trans.t("retouch_checkpoint_record_limit")] * 4
        np.testing.assert_array_equal(dlg.doc.working, edited)
        assert dlg.btn_apply.isEnabled()
    finally:
        dlg._allow_close = True
        dlg.close()



def test_background_worker_close_cancels_without_closing_or_mutating_workspace(qapp, monkeypatch):
    import threading
    from PyQt6.QtCore import QTimer

    dlg, published = _ready_dialog(qapp)
    entered = threading.Event()
    pause = threading.Event()
    worker_threads = []
    outcomes = []

    def compute(_preset, _clean, cancelled, _progress, **_kwargs):
        worker_threads.append(threading.get_ident())
        entered.set()
        for _ in range(500):
            if cancelled():
                return "cancelled"
            pause.wait(0.01)
        return "cancelled"

    monkeypatch.setattr(dlg.doc, "auto_background", compute)
    assert dlg.begin_stroke(40, 40)
    dlg.end_stroke()
    edited = dlg.doc.working.copy()

    def drive():
        operation = dlg._edit_dialog
        if operation.worker is None:
            operation._run()
        if not entered.is_set():
            QTimer.singleShot(10, drive)
            return
        dlg._undo()
        outcomes.extend((dlg._apply(), dlg.begin_stroke(45, 45), dlg.close()))

    try:
        QTimer.singleShot(0, drive)
        dlg._auto_background()
        assert outcomes == [False, False, False]
        assert worker_threads and worker_threads[0] != threading.get_ident()
        assert dlg.isVisible() and not published
        assert dlg.doc.can_undo and dlg.doc.is_dirty
        np.testing.assert_array_equal(dlg.doc.working, edited)
    finally:
        dlg._allow_close = True
        dlg.close()


def test_background_progress_uses_worker_stage_and_cancels_from_visible_button(qapp):
    from types import SimpleNamespace
    from threading import Event
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from dialogs.retouch import _AutoBackgroundDialog
    from ui.progress import is_waiting

    advance = Event()
    release = Event()

    def compute(_preset, _clean, cancelled, progress, **_kwargs):
        progress(0, "waiting for processing")
        if not advance.wait(5):
            return "cancelled"
        progress(0.25, "finding the subject's outline")
        release.wait(5)
        progress(0.5, "cleaning edge flaws")
        return "cancelled" if cancelled() else "empty"

    dialog = _AutoBackgroundDialog(SimpleNamespace(auto_background=compute))
    try:
        dialog.show()
        assert dialog.options_scroll.isVisible() and dialog.progress_box.isHidden()
        assert dialog.cancel_button.text() == trans.t("dialog_close")
        qapp.processEvents()
        options_size = dialog.size()
        QTest.mouseClick(dialog.run_button, Qt.MouseButton.LeftButton)
        for _ in range(100):
            if dialog.stage_label.text() == trans.t("retouch_auto_bg_waiting"):
                break
            QTest.qWait(10)
        assert dialog.stage_label.text() == trans.t("retouch_auto_bg_waiting")
        assert dialog.progress.isVisible() and dialog.options_scroll.isHidden()
        assert is_waiting(dialog.progress)
        assert not dialog.lbl_progress.text()
        # Run swaps the options for the progress card without resizing the
        # window, and the card keeps its own height at the top.
        qapp.processEvents()
        assert dialog.size() == options_size
        box = dialog.progress_box
        assert box.height() == box.layout().totalHeightForWidth(box.width()) < options_size.height() // 2
        assert dialog.progress_box.y() <= dialog.layout().contentsMargins().top()
        advance.set()
        for _ in range(100):
            if dialog.lbl_progress.text():
                break
            QTest.qWait(10)
        assert dialog.stage_label.text() == trans.t("retouch_auto_bg_outline")
        assert dialog.lbl_progress.text() == "25%"
        assert dialog.cancel_button.text() == trans.t("btn_cancel")
        QTest.mouseClick(dialog.cancel_button, Qt.MouseButton.LeftButton)
        assert dialog.isVisible() and not dialog.cancel_button.isEnabled()
        release.set()
        assert dialog.worker.wait(5000)
        qapp.processEvents()
        assert dialog.stage_label.text() == trans.t("depth_cancelling")
        assert dialog.status == "cancelled" and not dialog.isVisible()
    finally:
        advance.set()
        release.set()
        if dialog.worker is not None:
            dialog.reject()
            assert dialog.worker.wait(5000)
            qapp.processEvents()
        dialog.close()


def test_background_worker_error_can_retry_without_losing_the_dialog(qapp, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialog, QMessageBox
    from dialogs.retouch import _AutoBackgroundDialog

    attempts = []
    def compute(*_args, **_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError()
        return "empty"

    dialog = _AutoBackgroundDialog(SimpleNamespace(auto_background=compute))
    options_size = dialog.size()
    errors = []
    def show_error(*args):
        errors.append(args[-1])
        assert dialog.size() == options_size
        assert dialog.run_button.isVisible() and dialog.run_button.text() == trans.t("btn_retry")
        assert dialog.options_scroll.isVisible() and dialog.progress_box.isHidden()
        QTimer.singleShot(0, dialog.run_button.click)
    monkeypatch.setattr(QMessageBox, "critical", show_error)
    try:
        QTimer.singleShot(0, dialog.run_button.click)
        assert dialog.exec() == QDialog.DialogCode.Accepted
        assert len(attempts) == 2 and len(errors) == 1
        assert errors[0].strip() and dialog.status == "empty"
        assert dialog.worker is None
    finally:
        dialog.deleteLater()


def test_background_noop_refreshes_maps_without_enabling_apply(qapp, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QDialog
    from dialogs.retouch import _AutoBackgroundDialog

    dlg, _ = _ready_dialog(qapp)
    diagnostic = [None]
    mask = np.zeros(dlg.doc.base.shape[:2], np.uint8)
    missing = SimpleNamespace(layers=lambda: [("hidden", mask, (0, 0, 255))])
    monkeypatch.setattr(type(dlg.doc), "background_fill", property(lambda _doc: diagnostic[0]))
    def no_change(dialog):
        diagnostic[0] = SimpleNamespace(changed=False, missing=missing)
        dialog.status = "empty"
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(_AutoBackgroundDialog, "exec", no_change)
    try:
        dlg._auto_background()
        assert not dlg.chk_missing.isHidden()
        assert not dlg.doc.is_dirty and not dlg.doc.can_undo
        assert not dlg.btn_apply.isEnabled()
        dlg.chk_missing.setChecked(True)
        assert not dlg.btn_save_missing.isHidden()
        diagnostic[0] = None
        dlg._update_controls()
        assert dlg.chk_missing.isHidden() and dlg.btn_save_missing.isHidden()
    finally:
        dlg._allow_close = True
        dlg.close()


@pytest.mark.parametrize("alias_kind", ["primary", "sibling", "hardlink"])
def test_missing_map_export_protects_every_source_before_generating_outputs(
        qapp, monkeypatch, tmp_path, alias_kind):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    import core.background_fill as background

    dlg, _ = _ready_dialog(qapp)
    target = tmp_path / "map.png"
    source = target if alias_kind == "primary" else tmp_path / "map-hidden.png"
    if alias_kind == "hardlink":
        source = tmp_path / "input.png"
        source.write_bytes(b"original source")
        os.link(source, tmp_path / "map-hidden.png")
    else:
        source.write_bytes(b"original source")
    dlg.input_paths = (str(source),)
    mask = np.zeros(dlg.doc.base.shape[:2], np.uint8)
    fill = SimpleNamespace(missing=SimpleNamespace(layers=lambda: [("hidden", mask, (0, 0, 255))]))
    monkeypatch.setattr(type(dlg.doc), "background_fill", property(lambda _doc: fill))
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a: (str(target), ""))
    generated = []
    monkeypatch.setattr(background, "missing_data_overlay", lambda *a: generated.append(True))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: errors.append(a[-1]))
    try:
        dlg._save_missing()
        assert errors and generated == []
        assert source.read_bytes() == b"original source"
        if target != source:
            assert not target.exists()
    finally:
        dlg._allow_close = True
        dlg.close()
