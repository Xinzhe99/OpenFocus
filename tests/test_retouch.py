"""Retouch provenance, stroke transactions, and workspace behavior."""
import dataclasses
import gc
import threading
import time
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
import pytest

from core.registration import PerspectiveWarp, RegistrationCancelled
from core.render_context import SourceFrame, build_render_context
from locales import trans
from tests._support import DummyStatusBar
from utils.retouch import RetouchDocument, StrokeCoverage, TileHistory, adjust_tones, apply_dab, brush_mask


def _context(frames, result, **kwargs):
    return build_render_context(frames, result, filenames=[f"f{i}.png" for i in range(len(frames))], algorithm="test", **kwargs)


def _document(frames=None, result=None, **kwargs):
    frames = frames or [np.full((64, 64, 3), v, np.uint8) for v in (60, 220)]
    result = result if result is not None else np.full((64, 64, 3), 120, np.uint8)
    return RetouchDocument(result, _context(frames, result), **kwargs)


def _release_call_before_error(raised):
    # Python 3.10 can collect a MemoryError recursively during tile finalization.
    raised.value.__traceback__ = None


def _wait_until(predicate, message):
    from PyQt6.QtTest import QTest

    for _ in range(500):
        if predicate():
            return
        QTest.qWait(10)
    raise AssertionError(message)


def _wait_for_source(qapp, dialog):
    _wait_until(lambda: dialog._source_ready and not dialog._source_loading,
                "Retouch source did not become ready")


def _dialog(qapp, monkeypatch=None, apply_result=True, *, record=None):
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog

    if record is None:
        frames = [np.full((96, 120, 3), value, np.uint8) for value in (20, 80, 180)]
        result = np.full_like(frames[0], 110)
        record = OutputRecord.create(result, "demo.png", context=_context(frames, result))
    published = []

    def publish(record, image):
        published.append((record, image))
        return apply_result, "" if apply_result else "publish failed"

    dlg = RetouchDialog(None, record=record, apply_callback=publish)
    dlg.show()
    _wait_for_source(qapp, dlg)
    return dlg, published


def _close_dlg(dlg):
    dlg._allow_close = True
    dlg.close()


@pytest.fixture
def workspace(qapp):
    from PyQt6 import sip

    dialogs = []

    def open_dialog(**kwargs):
        dialog, published = _dialog(qapp, **kwargs)
        dialogs.append(dialog)
        return dialog, published

    yield open_dialog
    for dialog in reversed(dialogs):
        if not sip.isdeleted(dialog):
            _close_dlg(dialog)
    qapp.processEvents()


def _entry_host(qapp, *, extended=True):
    from PyQt6.QtWidgets import QAbstractItemView, QLabel, QListWidget, QListWidgetItem
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputManager, OutputRecord

    w = SimpleNamespace(
        output_list=QListWidget(), output_label=QLabel(), fusion_results=[], fusion_result=None,
        _apply_retouch_output=lambda *_a: (True, ""),
        export_manager=SimpleNamespace(generate_default_filename=lambda: "out"),
    )
    if extended:
        w.output_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    w.output_manager = OutputManager(w)
    if extended:
        image = np.zeros((16, 16, 3), np.uint8)
        for label in ("older", "newer"):
            rec = OutputRecord.create(image, label, context=_context([image], image))
            it = QListWidgetItem(label)
            it.setData(OUTPUT_RECORD_ROLE, rec)
            w.output_list.addItem(it)
            w.fusion_results.append(image)
        batch = OutputRecord.create(image, "batch", kind="batch")
        bit = QListWidgetItem("batch")
        bit.setData(OUTPUT_RECORD_ROLE, batch)
        w.output_list.addItem(bit)
        w.fusion_results.append(image)
    return w


def _apply_tone_dialog(dialog):
    from PyQt6.QtCore import QEventLoop, QTimer
    dialog._apply()
    loop = QEventLoop()
    dialog.worker.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    loop.exec()


def test_brush_dab_coverage_and_tile_history():
    one = brush_mask(1, 1.0)
    assert one.shape == (1, 1) and one[0, 0] == 1.0
    mask = brush_mask(9, 0.5)
    assert mask.shape == (9, 9) and mask[4, 4] == 1.0 and mask[0, 0] == 0.0 and np.all(np.diff(mask[4, 4:]) <= 1e-6)
    hard = brush_mask(9, 1.0)
    assert hard[4, 4] == 1.0 and hard[4, 8] == 1.0 and hard[0, 0] == 0.0

    tgt = np.zeros((50, 60, 3), np.uint8)
    assert apply_dab(tgt, np.full((50, 60, 3), 200, np.uint8), 30, 25, 8, hardness=0.8) == (26, 21, 34, 29)
    assert (tgt[25, 30] == 200).all() and (tgt[0, 0] == 0).all()

    tgt16 = np.zeros((20, 20, 3), np.uint16)
    apply_dab(tgt16, np.full((20, 20, 3), 255, np.uint8), 10, 10, 4, hardness=0.9)
    assert tgt16.dtype == np.uint16 and tgt16[10, 10, 0] == 65535

    src = np.full((30, 30, 3), 100, np.uint8)
    once, many, cov = np.zeros((30, 30, 3), np.uint8), np.zeros((30, 30, 3), np.uint8), StrokeCoverage(30, 30)
    apply_dab(once, src, 15, 15, 6, 0.5, opacity=0.5, coverage=StrokeCoverage(30, 30))
    for _ in range(10):
        apply_dab(many, src, 15, 15, 6, 0.5, opacity=0.5, coverage=cov)
    assert np.abs(once.astype(int) - many.astype(int)).max() <= 1 and abs(int(many[15, 15, 0]) - 50) <= 1

    t16 = np.random.default_rng(0).integers(0, 65535, (300, 300, 1), dtype=np.uint16)
    base16, s16 = t16.copy(), np.zeros_like(t16)
    hist = TileHistory(t16, base16)
    hist.begin()
    for x in range(20, 280, 5):
        apply_dab(t16, s16, x, 150, 20, history=hist)
    assert hist.end() == "committed"
    assert not np.array_equal(t16, base16)
    painted = t16.copy()
    assert hist.undo() and (t16 == base16).all() and hist.redo() and (t16 == painted).all()


def test_global_tones_preserve_precision_and_are_one_history_step():
    image = np.full((160, 180, 3), 10001, np.uint16)
    frame = np.full_like(image, 23456)
    doc = _document(frames=[frame], result=image)
    assert doc.adjust_tones(1.0, 0.0) == "committed" and doc.working.dtype == np.uint16
    assert (doc.working == 20002).all() and (image == 10001).all() and (frame == 23456).all()
    changed = doc.working.copy()
    assert doc.undo() and np.array_equal(doc.working, image) and not doc.can_undo
    assert doc.redo() and np.array_equal(doc.working, changed)


def test_global_tones_cancel_and_history_limit_leave_result_untouched():
    img8 = np.full((256, 256, 3), 100, np.uint8)
    doc8 = _document(frames=[img8.copy()], result=img8)
    calls = iter([False, True])
    assert doc8.adjust_tones(1.0, 0.0, lambda: next(calls, True)) == "cancelled"
    assert np.array_equal(doc8.working, img8) and not doc8.can_undo and not doc8.is_dirty
    small = _document(frames=[img8.copy()], result=img8, max_bytes=100)
    assert small.adjust_tones(1.0, 0.0) == "oversize" and np.array_equal(small.working, img8) and not small.can_undo


def test_tone_cancellation_during_history_commit_preserves_redo(monkeypatch):
    img_c = np.full((256, 256, 3), 10000, np.uint16)
    doc_c = _document(frames=[img_c.copy()], result=img_c)
    assert doc_c.adjust_tones(1.0, 0.0) == "committed"
    painted_c = doc_c.working.copy()
    assert doc_c.undo() and doc_c.can_redo
    cancelled = False
    end = TileHistory.end
    tile_slice = doc_c.history._tile_slice

    def commit_interrupt(history, *args, **kwargs):
        def cancel_during_slice(key):
            nonlocal cancelled
            cancelled = True
            return tile_slice(key)

        monkeypatch.setattr(history, "_tile_slice", cancel_during_slice)
        return end(history, *args, **kwargs)

    monkeypatch.setattr(TileHistory, "end", commit_interrupt)
    assert doc_c.adjust_tones(-1.0, 0.0, lambda: cancelled) == "cancelled"
    np.testing.assert_array_equal(doc_c.working, img_c)
    assert doc_c.can_redo and not doc_c.can_undo and not doc_c.is_dirty and doc_c.redo()
    np.testing.assert_array_equal(doc_c.working, painted_c)


def test_global_tones_contrast_and_alpha():
    adjusted = adjust_tones(np.array([[[10000, 32768, 50000, 12345]]], dtype=np.uint16), 0.0, 1.0)
    assert adjusted.dtype == np.uint16 and tuple(adjusted[0, 0]) == (0, 32768, 65535, 12345)


def test_exposure_brush_is_local_undoable_and_preserves_16bit():
    base = np.full((64, 64, 3), 12001, np.uint16)
    frames = [np.full_like(base, 25000)]
    source = frames[0].copy()
    doc = _document(frames=frames, result=base)
    assert doc.set_tool("exposure")
    doc.exposure = 1.0
    doc.set_brush(diameter=12, hardness=1.0, opacity=1.0)
    assert doc.begin_stroke(30, 30)
    doc.stroke_to(31, 30)
    assert doc.end_stroke() == "committed" and (doc.working[30, 30] == 24002).all() and (doc.working[0, 0] == 12001).all()
    assert doc.working.dtype == np.uint16
    painted = doc.working.copy()
    assert doc.undo() and np.array_equal(doc.working, base) and doc.redo() and np.array_equal(doc.working, painted)
    assert np.array_equal(frames[0], source) and (base == 12001).all()


def test_zero_exposure_stroke_preserves_redo():
    base = np.full((64, 64, 3), 12001, np.uint16)
    doc = _document(frames=[np.full_like(base, 25000)], result=base)
    doc.set_tool("exposure")
    doc.exposure = 1.0
    assert doc.begin_stroke(30, 30) and doc.end_stroke() == "committed"
    painted = doc.working.copy()
    assert doc.undo()
    doc.exposure = 0.0
    assert doc.begin_stroke(30, 30)
    doc.stroke_to(35, 30)
    assert doc.end_stroke() == "empty"
    assert doc.can_redo and not doc.can_undo and not doc.is_dirty
    np.testing.assert_array_equal(doc.working, base)
    assert doc.redo()
    np.testing.assert_array_equal(doc.working, painted)


def test_exposure_brush_locks_amount_and_cancels():
    doc_lk = _document()
    doc_lk.set_tool("exposure")
    doc_lk.exposure = -1.0
    doc_lk.set_brush(diameter=12, hardness=1.0, opacity=1.0)
    assert doc_lk.begin_stroke(30, 30)
    doc_lk.exposure = 1.0
    doc_lk.stroke_to(36, 30)
    assert (doc_lk.working[30, 36] == 60).all() and doc_lk.cancel_stroke()
    assert np.array_equal(doc_lk.working, doc_lk.base) and not doc_lk.can_undo and not doc_lk.is_dirty


def test_stroke_locks_the_source_frame_and_settings():
    d_lock = _document()
    d_lock.set_frame(0)
    assert d_lock.begin_stroke(32, 32)
    assert d_lock.set_frame(1) is False and d_lock.set_tool("restore") is False and d_lock.set_brush(diameter=200) is False
    d_lock.stroke_to(40, 40)
    assert d_lock.end_stroke() == "committed" and (d_lock.working[32, 32] == 60).all()

    d_rest = _document()
    d_rest.set_frame(1)
    d_rest.set_brush(diameter=8, hardness=1.0, opacity=1.0)
    assert d_rest.begin_stroke(32, 32)
    d_rest.end_stroke()
    assert (d_rest.working[32, 32] == 220).all()
    d_rest.set_tool("restore")
    assert d_rest.begin_stroke(32, 32)
    d_rest.end_stroke()
    assert (d_rest.working[32, 32] == 120).all()
    assert d_rest.undo() and (d_rest.working[32, 32] == 220).all() and d_rest.undo() and (d_rest.working[32, 32] == 120).all()
    assert d_rest.is_dirty is False

    d_noop = _document(frames=[np.full((64, 64, 3), 120, np.uint8)], result=np.full((64, 64, 3), 120, np.uint8))
    d_noop.set_brush(diameter=8, hardness=1.0, opacity=1.0)
    assert d_noop.begin_stroke(32, 32)
    d_noop.end_stroke()
    assert d_noop.is_dirty is False and d_noop.history.end() == "idle"


@pytest.mark.parametrize("tool", ["source", "restore", "exposure"])
def test_unchanged_brush_strokes_preserve_redo_and_checkpoint(tmp_path, tool):
    base = np.full((64, 64, 3), 255, np.uint8)
    frames = [base.copy(), np.full_like(base, 80)]
    doc = _document(frames=frames, result=base)
    doc.initialize_checkpoint()
    doc.set_frame(1)
    doc.set_brush(diameter=8, hardness=1.0, opacity=1.0)
    assert doc.begin_stroke(16, 16) and doc.end_stroke() == "committed"
    painted = doc.working.copy()
    assert doc.undo()
    doc.set_frame(0)
    doc.set_tool(tool)
    doc.exposure = 1.0  # Saturated white stays unchanged.
    assert doc.begin_stroke(40, 40)
    doc.stroke_to(45, 40)
    assert doc.end_stroke() == "empty"
    assert not doc.can_undo and doc.can_redo and not doc.is_dirty
    np.testing.assert_array_equal(doc.working, base)
    path = tmp_path / "unchanged.ofretouch"
    doc.save_checkpoint(path)
    restored = _document(frames=frames, result=base)
    restored.initialize_checkpoint()
    restored.load_checkpoint(path)
    assert restored.can_redo and not restored.can_undo
    np.testing.assert_array_equal(restored.working, base)
    assert restored.redo()
    np.testing.assert_array_equal(restored.working, painted)


def test_restore_all_is_a_single_undoable_step():
    d_all = _document()
    d_all.set_brush(diameter=12, hardness=1.0, opacity=1.0)
    assert d_all.begin_stroke(20, 20)
    assert d_all.end_stroke() == "committed"
    painted = d_all.working.copy()
    assert d_all.is_dirty and d_all.restore_all() and not d_all.is_dirty
    np.testing.assert_array_equal(d_all.working, d_all.base)
    assert d_all.undo() and d_all.is_dirty
    np.testing.assert_array_equal(d_all.working, painted)


def test_oversized_stroke_rolls_back_entirely():
    d_ov = _document(max_bytes=1)
    d_ov.set_brush(diameter=16, hardness=1.0, opacity=1.0)
    assert d_ov.begin_stroke(32, 32) and d_ov.end_stroke() == "oversize"
    assert np.array_equal(d_ov.working, d_ov.base) and not d_ov.can_undo and not d_ov.is_dirty


def test_stroke_limit_evicts_oldest_and_keeps_pixels():
    d_lim = _document(max_strokes=2)
    d_lim.set_brush(diameter=4, hardness=1.0, opacity=1.0)
    for centre in (10, 30, 50):
        assert d_lim.begin_stroke(centre, 10)
        d_lim.end_stroke()
    assert d_lim.history.evicted and d_lim.can_undo and d_lim.undo() and d_lim.undo() and not d_lim.can_undo
    assert (d_lim.working[10, 10] == 60).all()
    assert (d_lim.working[10, (30, 50)] == 120).all()


def test_16bit_color_document_keeps_depth_and_precision():
    f16 = [np.full((32, 32, 3), 20000, np.uint16), np.full((32, 32, 3), 40000, np.uint16)]
    r16 = np.full((32, 32, 3), 30000, np.uint16)
    doc16 = RetouchDocument(r16, _context(f16, r16))
    doc16.set_frame(1)
    doc16.set_brush(diameter=8, hardness=1.0, opacity=1.0)
    assert doc16.begin_stroke(16, 16)
    doc16.end_stroke()
    assert doc16.working.dtype == np.uint16 and (doc16.working[16, 16] == 40000).all()
    assert doc16.undo() and (doc16.working[16, 16] == 30000).all() and doc16.redo() and (doc16.working[16, 16] == 40000).all()


def test_context_masks_roi_and_output_records(qapp):
    from PyQt6.QtWidgets import QListWidgetItem
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord

    frames = [np.full((100, 120, 3), 50, np.uint8)]
    assert _context(frames, np.full((96, 112, 3), 60, np.uint8)).frames[0].image.shape == (96, 112, 3)
    roi_ctx = _context(frames, frames[0], roi_rect=(20, 10, 40, 30), roi_mode="paste")
    rf = roi_ctx.frames[0]
    assert rf.image.shape == (30, 40, 3) and (rf.offset_x, rf.offset_y) == (20, 10)
    assert rf.contains(25, 15) and not rf.contains(5, 5)

    img = np.full((40, 40, 3), 128, np.uint8)
    img[:8, :] = 0
    img[20:26, 20:26] = 0
    mask = _context([img], img, aligned=True).frames[0].valid_mask()
    assert mask is not None and mask[0, 0] == 0 and mask[10, 10] == 1 and mask[22, 22] == 1

    f_fill = np.full((40, 40, 3), 200, np.uint8)
    f_fill[:8, :] = 0
    r_fill = np.full((40, 40, 3), 100, np.uint8)
    doc_f = RetouchDocument(r_fill, _context([f_fill], r_fill, aligned=True))
    assert not doc_f.source_valid_at(10, 2) and doc_f.source_valid_at(20, 20) and not doc_f.begin_stroke(10, 2)
    assert (doc_f.working[:8] == 100).all() and doc_f.begin_stroke(20, 20)
    doc_f.end_stroke()
    assert (doc_f.working[20, 20] == 200).all()

    result = np.full_like(frames[0], 100)
    roi_doc = RetouchDocument(result, roi_ctx)
    assert not roi_doc.source_valid_at(5, 5) and roi_doc.source_valid_at(40, 25)
    assert not roi_doc.begin_stroke(5, 5) and roi_doc.begin_stroke(40, 25)
    assert roi_doc.end_stroke() == "committed"
    assert (roi_doc.working[25, 40] == 50).all()
    np.testing.assert_array_equal(roi_doc.working[5, 5], result[5, 5])

    w = _entry_host(qapp, extended=False)
    mgr, z = w.output_manager, np.zeros((8, 8, 3), np.uint8)
    base = OutputRecord.create(z, "Base · DCT")
    it = QListWidgetItem("Base · DCT")
    it.setData(OUTPUT_RECORD_ROLE, base)
    w.output_list.addItem(it)
    w.fusion_results.append(z)
    label = mgr.next_retouch_label("Base · DCT")
    assert label.startswith("Base · DCT · ") and label.rstrip().endswith("1") and mgr.record_for_row(0) is base
    prot = OutputRecord.create(z, label, kind="retouch", exported=False)
    assert prot.protected
    prot.exported = True
    assert not prot.protected

    w2 = _entry_host(qapp, extended=False)
    mgr2 = w2.output_manager
    mgr2.MAX_HISTORY = 1
    p_rec = OutputRecord.create(z, "retouched", kind="retouch", exported=False)
    for lbl, rec in (("retouched", p_rec), ("normal", OutputRecord.create(z, "normal"))):
        item = QListWidgetItem(lbl)
        item.setData(OUTPUT_RECORD_ROLE, rec)
        w2.output_list.addItem(item)
        w2.fusion_results.append(z)
    mgr2._trim_history()
    assert w2.output_list.count() == 1 and w2.output_list.item(0).text() == "retouched" and p_rec.protected


def test_closed_parented_dialog_releases_document_without_deleting_worker(qapp, monkeypatch):
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QWidget
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog, _SharpnessWorker

    entered, release = threading.Event(), threading.Event()

    def run_until_released(_worker):
        entered.set()
        release.wait(5)

    monkeypatch.setattr(_SharpnessWorker, "run", run_until_released)
    parent = QWidget()
    image = np.full((96, 120, 3), 100, np.uint8)
    record = OutputRecord.create(image, "result", context=_context([np.full_like(image, 180)], image))
    dialog = RetouchDialog(parent, record=record, apply_callback=lambda *_: (True, ""))
    document, working, base = weakref.ref(dialog.doc), weakref.ref(dialog.doc.working), weakref.ref(dialog.doc.base)
    dialog.show()
    _wait_for_source(qapp, dialog)
    assert dialog.begin_stroke(60, 48)
    dialog.end_stroke()
    dialog._start_sharpness_worker()
    worker = dialog._sharpness_worker
    try:
        assert entered.wait(2) and not dialog.close()
        dialog._confirm_box.reject()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert not sip.isdeleted(dialog) and worker.isRunning()
        _close_dlg(dialog)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(dialog) and worker.isRunning() and not sip.isdeleted(worker)
        assert document() is None and working() is None and base() is None
        del dialog
        gc.collect()
        assert document() is None
    finally:
        release.set()
        assert worker.wait(5000)


def test_global_tone_dialog_previews_cancels_and_applies(qapp, workspace):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QSignalSpy, QTest
    from PyQt6.QtWidgets import QDialog
    from dialogs.retouch import _ToneDialog

    parent, published = workspace()
    dialog = None
    try:
        dialog = _ToneDialog(parent.doc, parent)
        dialog.show()
        qapp.processEvents()
        spy = QSignalSpy(dialog._preview_timer.timeout)
        dialog.exposure.spin.setValue(100)
        assert spy.wait(5000), "Tone preview did not update"
        preview = dialog.preview
        rect = preview._target_rect()
        y = int(rect.top() + rect.height() * .7)
        left = int(rect.left() + rect.width() * .25)
        right = int(rect.left() + rect.width() * .75)

        def red_at(image, x, y):
            ratio = image.devicePixelRatio()
            return image.pixelColor(round(x * ratio), round(y * ratio)).red()

        img = preview.grab().toImage()
        assert red_at(img, left, y) == 220 and red_at(img, right, y) == 220

        dialog.compare_box.setChecked(True)
        qapp.processEvents()
        img2 = preview.grab().toImage()
        assert red_at(img2, left, y) == 110 and red_at(img2, right, y) == 220
        start, end = QPoint(preview.width() // 2, preview.height() // 2), QPoint(int(preview.width() * .85), preview.height() // 2)
        QTest.mousePress(preview, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(preview, end, 10)
        QTest.mouseRelease(preview, Qt.MouseButton.LeftButton, pos=end)
        qapp.processEvents()
        assert red_at(preview.grab().toImage(), right, y) == 110
        dialog.reset_button.click()
        assert all(row.value() == 0 for row in dialog.tone_rows) and red_at(preview.grab().toImage(), right, y) == 110
        dialog.reject()
        assert (parent.doc.working == 110).all() and not parent.doc.can_undo

        dialog = _ToneDialog(parent.doc, parent)
        dialog.exposure.spin.setValue(100)
        _apply_tone_dialog(dialog)
        assert dialog.result() == QDialog.DialogCode.Accepted and (parent.doc.working == 220).all()
        parent._update_dirty_ui()
        assert parent._apply() and (published[0][1] == 220).all()
    finally:
        if dialog is not None:
            dialog.reject()


def test_global_tone_controls_preview_and_commit(workspace):
    from dialogs.retouch import _ToneDialog

    parent, _ = workspace()
    original = parent.doc.working.copy()
    dialog = _ToneDialog(parent.doc, parent)
    settings = {"highlights": 30, "shadows": -20, "saturation": 40, "temperature": -50}
    for name, value in settings.items():
        getattr(dialog, name).spin.setValue(value)
    expected = adjust_tones(original, 0, 0, **{name: value / 100 for name, value in settings.items()})
    assert not np.array_equal(expected, original)
    _apply_tone_dialog(dialog)
    np.testing.assert_array_equal(parent.doc.working, expected)
    assert parent.doc.undo()
    np.testing.assert_array_equal(parent.doc.working, original)


def test_dialog_exposure_preview_undo_and_publish(qapp, workspace):
    dlg, published = workspace()
    assert not dlg.num_exposure.isVisible()
    dlg.rb_exposure.setChecked(True)
    qapp.processEvents()
    assert dlg.num_exposure.isVisible() and dlg.num_exposure.isEnabled()
    dlg.num_exposure.spin.setValue(100)
    assert dlg.begin_stroke(60, 48)
    dlg.end_stroke()
    assert (dlg.doc.working[48, 60] == 220).all()
    dlg._undo()
    assert (dlg.doc.working[48, 60] == 110).all()
    dlg._redo()
    assert (dlg.doc.working[48, 60] == 220).all()
    dlg.rb_restore.setChecked(True)
    qapp.processEvents()
    assert not dlg.num_exposure.isVisible()
    assert dlg._apply() and (published[0][1][48, 60] == 220).all() and (published[0][0].image[48, 60] == 110).all()


def test_dialog_view_navigation_and_layout(qapp, workspace):
    from PyQt6.QtCore import QPointF

    dlg, _ = workspace()
    dlg.view.scale, dlg.view.center, dlg.view.fit = 2.25, QPointF(37.0, 41.0), False
    dlg._select_frame(1)
    qapp.processEvents()
    assert dlg.doc.frame_index == 1 and dlg.frame_list.count() == 3
    assert dlg.view.scale == pytest.approx(2.25)
    assert dlg.view.center == QPointF(37.0, 41.0)

    dlg.view.fit, dlg.view.scale = False, 1.5
    for fullscreen in (True, False):
        dlg._toggle_fullscreen()
        qapp.processEvents()
        qapp.processEvents()
        assert dlg.isFullScreen() == fullscreen
        assert dlg.view.scale == pytest.approx(1.5)

    assert dlg.frame_slider.maximum() == 2
    dlg.frame_slider.setValue(2)
    qapp.processEvents()
    assert dlg.doc.frame_index == 2 and dlg.frame_spin.value() == 3
    dlg._select_frame(0)
    assert dlg.frame_slider.value() == 0

    assert dlg.left_panel.isVisible()
    dlg.resize(900, 600)
    qapp.processEvents()
    assert dlg.left_panel.isVisible() and dlg.btn_shortcuts.isVisible()


def test_retouch_status_changes_keep_workspace_geometry(qapp, workspace):
    from controllers.output_manager import OutputRecord

    image = np.full((96, 120, 3), 120, np.uint8)
    context = _context([image], image, roi_rect=(12, 12, 96, 72), roi_mode="paste")
    dlg, _ = workspace(record=OutputRecord.create(image, "ROI", context=context))
    dlg.resize(900, 600)
    dlg.set_cursor(60, 48)
    qapp.processEvents()
    widgets = (dlg.source_canvas, dlg.result_canvas, dlg.side_container, dlg.frame_list)
    geometry = [widget.geometry() for widget in widgets]

    dlg.set_cursor(6, 48)
    qapp.processEvents()
    assert trans.t("retouch_source_unavailable") in (dlg.lbl_state.toolTip() or dlg.lbl_state.text())
    assert [widget.geometry() for widget in widgets] == geometry

    notice = "Could not load the selected source frame. " * 15
    dlg._set_notice(notice)
    qapp.processEvents()
    assert dlg.lbl_state.toolTip() == notice
    assert [widget.geometry() for widget in widgets] == geometry

    dlg._clear_notice()
    dlg.clear_cursor()
    qapp.processEvents()
    assert dlg.lbl_state.text() == trans.t("retouch_tool_source")
    assert [widget.geometry() for widget in widgets] == geometry


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_retouch_number_fields_show_complete_values(qapp, workspace, theme):
    from ui.styles import get_theme_style

    dlg, _ = workspace()
    dlg.setStyleSheet(get_theme_style(theme))
    spins = (dlg.num_diameter.spin, dlg.num_opacity.spin, dlg.frame_spin)
    for spin, value in zip(spins, (2048, 100, 3)):
        spin.setValue(value)
    qapp.processEvents()
    for spin in spins:
        field = spin.lineEdit()
        assert field.contentsRect().width() >= field.fontMetrics().horizontalAdvance(field.text()) + 8


def test_zoom_indicator_tracks_wheel_and_keeps_canvases_aligned(qapp, workspace):
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtTest import QTest
    from ui.styles import get_theme_style

    prev_style = qapp.styleSheet()
    qapp.setStyleSheet(get_theme_style("light"))
    try:
        dlg3, _ = workspace()
        dlg3.resize(1280, 820)
        qapp.processEvents()
        assert dlg3.source_canvas.mapTo(dlg3, QPoint()).y() == dlg3.result_canvas.mapTo(dlg3, QPoint()).y()
        assert dlg3.source_canvas.height() == dlg3.result_canvas.height()
        dlg3.result_canvas.setFocus()
        qapp.processEvents()
        QTest.keyClick(dlg3.result_canvas, Qt.Key.Key_1)
        assert dlg3.lbl_zoom.text() == trans.t("retouch_zoom_level").format(percent=100)
        pt = QPointF(dlg3.result_canvas.rect().center())
        qapp.sendEvent(dlg3.result_canvas, QWheelEvent(pt, pt, QPoint(), QPoint(0, 120),
                       Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
        assert dlg3.lbl_zoom.text() == trans.t("retouch_zoom_level").format(percent=125)
    finally:
        qapp.setStyleSheet(prev_style)


@pytest.mark.parametrize(("dtype", "value"), [(np.uint8, 20), (np.uint16, 40003)])
def test_dialog_stroke_and_apply_publish_once(qapp, workspace, dtype, value):
    from controllers.output_manager import OutputRecord

    record = None
    if dtype == np.uint16:
        result = np.full((96, 120, 3), 30000, dtype)
        frames = [np.full_like(result, 10000), np.full_like(result, value)]
        record = OutputRecord.create(result, "deep", context=_context(frames, result))
    dlg, published = workspace(record=record)
    if record is not None:
        dlg._select_frame(1)
        _wait_for_source(qapp, dlg)
    assert dlg.begin_stroke(60, 48)
    assert dlg.doc.set_frame(0) is False
    dlg.stroke_to(70, 48)
    dlg.end_stroke()
    assert dlg.doc.is_dirty and dlg.btn_apply.isEnabled()
    shape = dlg.doc.base.shape
    assert dlg._apply() is True and len(published) == 1
    image = published[0][1]
    assert image.shape == shape and image.dtype == dtype
    assert (image[48, 60] == value).all()


@pytest.mark.parametrize("raises", [False, True], ids=["refused", "raised"])
def test_dialog_failed_apply_keeps_the_buffer(workspace, monkeypatch, raises):
    from PyQt6.QtWidgets import QMessageBox

    dlg, published = workspace(apply_result=False)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_kw: None)
    reentry = []

    if raises:
        def fail_callback(record, image):
            published.append((record, image))
            if len(published) == 1:
                reentry.append(dlg._apply())
            raise RuntimeError("display failed")

        dlg.apply_callback = fail_callback

    assert dlg.begin_stroke(60, 48)
    dlg.end_stroke()
    before = dlg.doc.working.copy()
    assert dlg._apply() is False
    assert len(published) == 1 and not dlg._applied
    assert dlg.doc.is_dirty and dlg.btn_apply.isEnabled()
    np.testing.assert_array_equal(dlg.doc.working, before)
    if raises:
        assert reentry == [False]
        dlg.apply_callback = lambda *_a: (True, "")
        assert dlg._apply() is True


def test_apply_is_refused_during_preview(workspace):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    dlg, published = workspace()
    assert dlg.doc.adjust_tones(0.2, 0) == "committed"
    expected = dlg.doc.working.copy()
    dlg._update_controls()
    dlg._press_preview("before")
    QTest.keyClick(dlg, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
    assert not published and not dlg._applied
    np.testing.assert_array_equal(dlg.doc.working, expected)
    dlg._release_preview("before")
    dlg.btn_apply.click()
    assert len(published) == 1
    np.testing.assert_array_equal(published[0][1], expected)


def test_diameter_shortcut_updates_the_document(workspace):
    from dialogs.retouch import RetouchDialog, _NumberRow

    row = _NumberRow("Diameter", 1, 2048, 64)
    applied = []
    host = SimpleNamespace(doc=SimpleNamespace(stroke_active=False), _stroke_busy=False, num_diameter=row,
                           _on_brush_changed=lambda: applied.append(row.value()))
    try:
        for factor, expected in ((1.25, 80), (0.8, 64)):
            RetouchDialog._bump_diameter(host, factor)
            assert row.value() == expected
        assert applied == [80, 64]
    finally:
        row.deleteLater()

    dlg, _ = workspace()
    dlg.num_diameter.setValue(16)
    dlg.num_hardness.setValue(100)
    dlg._on_brush_changed()
    dlg._bump_diameter(2.0)
    assert dlg.num_diameter.value() == dlg.doc.diameter == 32
    assert dlg.begin_stroke(50, 45)
    dlg.end_stroke()
    assert np.all(dlg.doc.working[45, 63] == 20) and np.all(dlg.doc.working[45, 68] == 110)
    dlg._undo()
    assert not dlg.doc.is_dirty


def test_entry_provenance_publication_and_filename(qapp, monkeypatch):
    import main as main_module
    from controllers.output_manager import OUTPUT_RECORD_ROLE
    from dialogs import retouch as retouch_module

    # 1. Entry selection, warnings, multi-select, missing provenance
    w = _entry_host(qapp)
    seen, warnings = [], []
    monkeypatch.setattr(retouch_module, "RetouchDialog", lambda _w, *, record, apply_callback: SimpleNamespace(
        exec=lambda: (seen.append(record.label), 0)[1]))
    main_module.OpenFocus.show_retouch_dialog(w, w.output_list.item(0))
    assert seen == ["older"]
    w.output_list.clearSelection()
    w.output_list.setCurrentRow(1)
    main_module.OpenFocus.show_retouch_dialog(w)
    assert seen == ["older", "newer"]
    w.output_list.clearSelection()
    monkeypatch.setattr(main_module, "show_warning_box", lambda *a: warnings.append(a))
    main_module.OpenFocus.show_retouch_dialog(w)
    assert warnings[0][2] == main_module.trans.t("retouch_select_result") and seen == ["older", "newer"]

    dialogs = []
    monkeypatch.setattr(retouch_module, "RetouchDialog", lambda *a, **kw: dialogs.append(kw["record"].label))
    warnings.clear()
    w.output_list.item(0).setSelected(True)
    w.output_list.item(1).setSelected(True)
    main_module.OpenFocus.show_retouch_dialog(w)
    assert warnings and not dialogs
    warnings.clear()
    w.output_list.clearSelection()
    w.output_list.item(2).setSelected(True)
    main_module.OpenFocus.show_retouch_dialog(w)
    assert warnings and not dialogs

    # 2. Retouch publication inherits context, rolls back on failure, owns noncontiguous, keeps view on storage failure
    w_pub = _entry_host(qapp)
    mgr = w_pub.output_manager
    with monkeypatch.context() as m:
        m.setattr(mgr, "display_specific_fusion_result", lambda _img: None)
        base = mgr.record_for_row(0)
        img = base.image.copy()
        img[0, 0] = (7, 7, 7)
        cnt = w_pub.output_list.count()
        rec = mgr.add_retouched_output(base, img)
        assert rec.kind == "retouch" and rec.parent_id == base.output_id and rec.context is base.context
        assert rec.exported is False and rec.protected and w_pub.output_list.count() == cnt + 1
        assert w_pub.output_list.item(0).data(OUTPUT_RECORD_ROLE) is rec
        assert w_pub.fusion_results[0] is rec.image and w_pub.fusion_result is rec.image and "1" in rec.label


def test_failed_retouch_publication_rolls_back(qapp, monkeypatch):
    host = _entry_host(qapp)
    manager = host.output_manager
    base = manager.record_for_row(0)

    def fail_display(_image):
        raise RuntimeError("boom")

    monkeypatch.setattr(manager, "display_specific_fusion_result", fail_display)
    before_count, before_result = host.output_list.count(), host.fusion_result
    with pytest.raises(RuntimeError, match="boom"):
        manager.add_retouched_output(base, base.image.copy())
    assert host.output_list.count() == before_count and host.fusion_result is before_result
    assert not any(manager.record_for_row(row).kind == "retouch" for row in range(before_count))


def test_retouched_publication_owns_noncontiguous_input(qapp, monkeypatch):
    from core import frame_storage

    w_nc = _entry_host(qapp)
    with monkeypatch.context() as m:
        m.setattr(w_nc.output_manager, "display_specific_fusion_result", lambda _i: None)
        m.setattr(frame_storage, "_try_ram_frame", lambda *_a: None)
        src_nc = np.full((16, 32, 3), 42, np.uint8)
        rec_nc = w_nc.output_manager.add_retouched_output(w_nc.output_manager.record_for_row(0), src_nc[:, ::2])
        assert isinstance(rec_nc.image, np.memmap)
        src_nc[:] = 9
        assert np.all(rec_nc.image == 42)


def test_retouched_publication_storage_failure_keeps_view(qapp, monkeypatch):
    from core import frame_storage

    w_sf = _entry_host(qapp)
    rows, results, cur = [w_sf.output_list.item(i) for i in range(w_sf.output_list.count())], list(w_sf.fusion_results), w_sf.fusion_result
    with monkeypatch.context() as m:
        m.setattr(frame_storage, "store_frame", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("storage unavailable")))
        with pytest.raises(OSError):
            w_sf.output_manager.add_retouched_output(w_sf.output_manager.record_for_row(0), w_sf.output_manager.record_for_row(0).image)
    assert [w_sf.output_list.item(i) for i in range(w_sf.output_list.count())] == rows
    assert all(a is b for a, b in zip(w_sf.fusion_results, results)) and w_sf.fusion_result is cur


def test_render_completion_attaches_provenance(qapp, monkeypatch):
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QApplication, QLabel, QListWidget, QSlider, QWidget
    from controllers.label_manager import LabelManager
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputManager
    from controllers.render_manager import RenderManager
    import utils.recovery as recovery

    with monkeypatch.context() as m:
        m.setattr(recovery, "write_snapshot", lambda _w: None)
        msgs = []
        m.setattr("controllers.render_manager.show_message_box", lambda *a, **_kw: msgs.append(a))
        m.setattr("controllers.output_manager.show_message_box", lambda *a, **_kw: msgs.append(a))
        m.setattr("controllers.render_manager.show_warning_box", lambda *a, **_kw: msgs.append(a))
        m.setattr(QApplication, "alert", staticmethod(lambda *_a: None))

        class W(QWidget):
            def __init__(self):
                super().__init__()
                self.raw_images = [np.full((24, 32, 3), 20, np.uint8), np.full((24, 32, 3), 200, np.uint8)]
                self.image_filenames = ["a.png", "b.png"]
                self.fusion_result, self.fusion_results, self.registration_results = None, [], []
                self.current_result_index, self.wipe_active = -1, False
                self.output_list, self.output_label, self.lbl_result_img, self.lbl_result_info = QListWidget(), QLabel(), QLabel(), QLabel()
                self.lbl_result_img.set_display_pixmap = self.lbl_result_img.setPixmap
                self.label_manager = LabelManager(self)
                self.result_control_bar, self.result_slider, self.add_label_action = QWidget(), QSlider(), QAction()
                self._status = DummyStatusBar()
                self.export_manager = SimpleNamespace(generate_default_filename=lambda *, fusion_method: "render.png")
                self.output_manager = OutputManager(self)
            def included_indices(self):
                return [0, 1]
            def statusBar(self):
                return self._status
            def current_fusion_method(self):
                return "guided_filter"

        rw = W()
        rm = RenderManager(rw)
        rm._hide_progress_bar = lambda *, produced_output=False: None
        rm._restore_ui_controls = rm._dispose_worker = lambda: None
        rm._compare_mode = False
        rm._render_context = {"source": rw.raw_images, "source_ref": rw.raw_images, "alignment_options": (),
                              "preview": False, "roi": False, "roi_rect": None, "roi_mode": None, "roi_base_index": 0,
                              "algorithm": "guided_filter", "aligned": False, "filenames": list(rw.image_filenames), "included": [0, 1]}
        rm.on_render_finished(rw.raw_images, np.full((24, 32, 3), 100, np.uint8), False, 0.0, 0.1, "CPU")
        assert not msgs and rw.lbl_result_img.pixmap() is not None and not rw.lbl_result_img.pixmap().isNull()
        assert (rw.lbl_result_img.pixmap().size().width(), rw.lbl_result_img.pixmap().size().height()) == (32, 24)
        c = rw.lbl_result_img.pixmap().toImage().pixelColor(0, 0)
        assert (c.red(), c.green(), c.blue()) == (100, 100, 100)
        rec_r = rw.output_list.item(0).data(OUTPUT_RECORD_ROLE)
        assert rec_r is not None and rec_r.retouchable and rec_r.context.source_count == 2
        assert (rec_r.context.width, rec_r.context.height) == (32, 24) and rec_r.image is rw.fusion_results[0]


@pytest.mark.parametrize(("label", "filename"), [
    ("OpenFocus_20261015_GuidedFilter_ECC — DCT", "OpenFocus_20261015_GuidedFilter_ECC_DCT"),
    ('a/b:c*?"<>|', "a_b_c_"),
    ("", "OpenFocus_result"),
])
def test_output_label_to_filename(label, filename):
    from controllers.export_manager import ExportManager

    assert ExportManager.filename_from_label(label) == filename


def test_hints_shortcuts_tooltips_and_preview(qapp, workspace):
    from PyQt6.QtWidgets import QLabel, QApplication, QPushButton, QScrollArea
    from PyQt6.QtCore import QTimer
    from dialogs.retouch import _AutoBackgroundDialog

    dlg, _ = workspace()
    auto = _AutoBackgroundDialog(dlg.doc, dlg)
    try:
        dlg._sharpness_started = True
        dlg._sharpness_maps = {0: np.full((96, 120, 3), (0, 0, 255), np.uint8)}
        dlg.chk_sharp.setChecked(True)
        dlg._press_preview("source")
        assert dlg.canvas_image("result")[0].pixelColor(40, 40).red() == 20
        assert dlg.canvas_image("source")[0].pixelColor(40, 40).red() > 20 and not dlg.doc.is_dirty
        dlg._release_preview("source")

        auto.show()
        qapp.processEvents()
        vis_txt = {lbl.text() for lbl in auto.findChildren(QLabel) if lbl.isVisible()}
        for ctrl, key in ((auto.chk_clean, "retouch_auto_bg_clean_hint"), (auto.chk_soft_parts, "retouch_auto_bg_soft_parts_hint")):
            assert trans.t(key) in ctrl.toolTip() and trans.t(key) not in vis_txt
        auto.reject()
        assert trans.t("retouch_sharpness_legend") in dlg.chk_sharp.toolTip()
        dlg._set_sharp_state("ready")
        assert dlg.lbl_sharp_state.isHidden()
        dlg._set_sharp_state("failed")
        assert not dlg.lbl_sharp_state.isHidden() and dlg.lbl_sharp_state.text() == trans.t("retouch_sharp_failed")

        assert "Ctrl+Z" in dlg.btn_undo.toolTip() and "Ctrl+Y" in dlg.btn_redo.toolTip() and "Tab" in dlg.btn_before.toolTip()
        assert trans.t("retouch_shortcut_scope") in dlg.btn_before.toolTip()
        assert "Ctrl+Shift+K" in dlg.btn_save_checkpoint.toolTip() and "Ctrl+Shift+L" in dlg.btn_load_checkpoint.toolTip()
        assert "(T)" in dlg.btn_tones.toolTip() and "Esc" in dlg.btn_cancel.toolTip()
        assert all(trans.t("retouch_no_shortcut") in b.toolTip() for b in (dlg.btn_shortcuts, dlg.btn_restore_all))
        assert dlg.rb_source.toolTip() and dlg.rb_restore.toolTip() and dlg.num_diameter.spin.toolTip() == dlg.num_diameter.toolTip()

        # Shortcut help modal
        errors, inspected = [], []
        pairs = (("F", "retouch_fit"), ("1", "retouch_zoom_100"), ("+ / −", "retouch_shortcut_zoom"), (", / .", "retouch_shortcut_frames"),
                 ("F11", "compare_fullscreen"), ("B", "retouch_tool_source"), ("E", "retouch_tool_restore"), ("[ / ]", "retouch_diameter"),
                 (trans.t("retouch_shortcut_ctrl_wheel"), "retouch_diameter"), (trans.t("retouch_shortcut_left_drag"), "retouch_shortcut_paint"),
                 ("Tab", "retouch_shortcut_before"), ("Alt", "retouch_shortcut_source"), (trans.t("retouch_shortcut_wheel"), "retouch_shortcut_zoom"),
                 (trans.t("retouch_shortcut_pan_keys"), "retouch_shortcut_pan"), ("Ctrl+Z", "retouch_undo"),
                 ("Ctrl+Y / Ctrl+Shift+Z", "retouch_redo"), ("Ctrl+Shift+K", "retouch_checkpoint_save"),
                 ("Ctrl+Shift+L", "retouch_checkpoint_load"), ("Ctrl+Enter", "retouch_apply"), ("Esc", "retouch_shortcut_escape"))

        def inspect():
            hd = QApplication.activeModalWidget()
            try:
                assert hd is not None and hd.isVisible()
                hd.resize(680, 350)
                qapp.processEvents()
                scroll = hd.findChild(QScrollArea)
                assert scroll is not None
                labels = scroll.findChildren(QLabel)
                for shortcut, dkey in pairs:
                    key = [lbl for lbl in labels if lbl.text() == shortcut][0]
                    kr = key.rect().translated(key.mapTo(scroll.widget(), key.rect().topLeft()))
                    desc = [lbl for lbl in labels if lbl.text() == trans.t(dkey) and
                            lbl.rect().translated(lbl.mapTo(scroll.widget(), lbl.rect().topLeft())).intersects(
                                kr.adjusted(0, 0, scroll.widget().width(), 0))][0]
                    assert not kr.intersects(desc.rect().translated(desc.mapTo(scroll.widget(), desc.rect().topLeft())))
                    for lbl in (key, desc):
                        scroll.ensureWidgetVisible(lbl)
                        qapp.processEvents()
                        assert lbl.isVisible() and scroll.viewport().rect().intersects(
                            lbl.rect().translated(lbl.mapTo(scroll.viewport(), lbl.rect().topLeft())))
                scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
                qapp.processEvents()
                assert scroll.verticalScrollBar().value() == scroll.verticalScrollBar().maximum()
                inspected.append(True)
                next(b for b in hd.findChildren(QPushButton) if b.text() == trans.t("dialog_close")).click()
                assert not hd.isVisible()
            except BaseException as exc:
                errors.append(exc)
                if hd is not None:
                    hd.close()

        QTimer.singleShot(0, inspect)
        dlg.btn_shortcuts.click()
        if errors:
            raise errors[0]
        assert inspected
    finally:
        auto.reject()


def test_wrapped_option_indicators_align_with_the_first_text_line(qapp):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtWidgets import QCheckBox, QLabel, QRadioButton, QStyle, QStyleOptionButton, QVBoxLayout, QWidget
    from dialogs.retouch import _add_wrapped_option
    from ui.styles import get_theme_style

    old_style = qapp.styleSheet()
    try:
        for theme in ("light", "dark"):
            qapp.setStyleSheet(get_theme_style(theme))
            host = QWidget()
            layout = QVBoxLayout(host)
            for ctrl in (QRadioButton, QCheckBox):
                _add_wrapped_option(layout, ctrl("A long background option label that must wrap onto several readable lines")).setFixedWidth(260)
            host.show()
            qapp.processEvents()
            for opt in [*host.findChildren(QRadioButton), *host.findChildren(QCheckBox)]:
                lbl = next(l for l in opt.parentWidget().findChildren(QLabel) if l.buddy() is opt)
                so = QStyleOptionButton()
                opt.initStyleOption(so)
                el = QStyle.SubElement.SE_RadioButtonIndicator if isinstance(opt, QRadioButton) else QStyle.SubElement.SE_CheckBoxIndicator
                ind = opt.style().subElementRect(el, so, opt)
                assert opt.rect().contains(ind) and lbl.height() > lbl.fontMetrics().height()
                assert abs(opt.mapTo(host, ind.center()).y() - (lbl.mapTo(host, QPoint()).y() + lbl.fontMetrics().height() / 2)) <= 2
            host.close()
            host.deleteLater()
    finally:
        qapp.setStyleSheet(old_style)


def test_retouch_native_events_during_preparation_wait_have_initialized_state(qapp, workspace):
    from PyQt6.QtCore import QEvent, QSize, QTimer
    from PyQt6.QtGui import QResizeEvent, QShowEvent
    from dialogs.retouch import RetouchDialog

    early, ev_errors = [], []

    def prepare_events():
        d = next(w for w in qapp.topLevelWidgets() if isinstance(w, RetouchDialog) and not getattr(w, "_ui_ready", False))
        early.append(getattr(d, "_ui_ready", None))
        for cb, ev in ((d.resizeEvent, QResizeEvent(QSize(950, 650), QSize(1280, 820))),
                       (d.showEvent, QShowEvent()), (d.changeEvent, QEvent(QEvent.Type.ActivationChange))):
            try:
                cb(ev)
            except Exception as exc:
                ev_errors.append(exc)
        try:
            d.canvas_resized()
        except Exception as exc:
            ev_errors.append(exc)

    QTimer.singleShot(0, prepare_events)
    dialog, _ = workspace()
    assert early == [False] and ev_errors == [] and dialog._ui_ready and dialog._source_ready
    for size in ((950, 650), (1280, 820)):
        dialog.resize(*size)
        qapp.processEvents()
        assert not dialog.left_panel.isHidden()


def test_lazy_roi_source_resolves_and_honors_cancellation(tmp_path):
    from core.render_context import _source_region
    from core.source_frames import resolve_frame, scan_source

    px = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    roi_p = tmp_path / "roi.png"
    assert cv2.imwrite(str(roi_p), px)
    region = _source_region(scan_source(str(roi_p))[0], 4, 5, 9, 7)
    np.testing.assert_array_equal(resolve_frame(region), px[5:12, 4:13])
    with pytest.raises(RegistrationCancelled):
        resolve_frame(region, should_cancel=lambda: True)


def test_dialog_opens_before_lazy_stack_and_loads_only_selected_frame(qapp):
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent
    from controllers.output_manager import OutputRecord
    from core.source_frames import process_frame
    from dialogs.retouch import RetouchDialog

    res16 = np.full((64, 64, 3), 10001, np.uint16)
    src16 = np.full_like(res16, 40003)
    entered, release, calls = [threading.Event(), threading.Event()], [threading.Event(), threading.Event()], []

    def load(image, index):
        calls.append(index)
        if index < len(entered):
            entered[index].set()
            assert release[index].wait(5)
        return image

    context = _context([src16] * 14, res16)
    context = dataclasses.replace(context, frames=tuple(dataclasses.replace(
        frame, image=process_frame(src16, lambda image, index=index: load(image, index)))
        for index, frame in enumerate(context.frames)))
    record = OutputRecord.create(res16, "result", context=context)
    d_lazy = RetouchDialog(None, record=record, apply_callback=lambda *_: (True, ""))
    assert calls == []
    doc_ref, worker = weakref.ref(d_lazy.doc), None
    d_lazy.show()
    try:
        _wait_until(entered[0].is_set, "Initial source did not start loading")
        assert d_lazy.isVisible() and calls == [0] and not d_lazy.begin_stroke(32, 32)
        release[0].set()
        _wait_for_source(qapp, d_lazy)
        assert calls == [0] and d_lazy.begin_stroke(32, 32)
        d_lazy.end_stroke()
        assert np.all(d_lazy.doc.working[32, 32] == 40003)
        d_lazy._select_frame(1)
        _wait_until(entered[1].is_set, "Selected source did not start loading")
        worker = d_lazy._source_worker
        _close_dlg(d_lazy)
        assert not d_lazy.isVisible() and worker.isInterruptionRequested()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(d_lazy) and worker.isRunning() and doc_ref() is None and calls == [0, 1]
    finally:
        for ev in release:
            ev.set()
        if not sip.isdeleted(d_lazy) and d_lazy.isVisible():
            _close_dlg(d_lazy)
        if worker is not None:
            assert worker.wait(5000)


def test_frame_navigation_has_no_window_and_coalesces_stale_pixel_work(qapp, monkeypatch):
    from PyQt6.QtWidgets import QApplication, QDialog
    from dialogs.retouch import _SourceWorker

    d_nav, _ = _dialog(qapp)
    ent_n, rel_n, owner, nav_calls = threading.Event(), threading.Event(), threading.get_ident(), []
    orig_sw = _SourceWorker.run
    with monkeypatch.context() as m:
        def delayed(w):
            nav_calls.append((w.index, threading.get_ident()))
            orig_sw(w)
            if w.index == 1:
                ent_n.set()
                assert rel_n.wait(5)
        m.setattr(_SourceWorker, "run", delayed)
        try:
            d_nav._select_frame(1)
            _wait_until(ent_n.is_set, "Selected source did not start loading")
            assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible() and w is not d_nav]
            assert QApplication.activeModalWidget() in (None, d_nav)
            assert not d_nav.btn_auto_bg.isEnabled() and d_nav.frame_slider.isEnabled()
            assert d_nav.num_diameter.isEnabled() and d_nav.rb_restore.isEnabled()
            assert d_nav.canvas_image("source")[0].pixelColor(0, 0).red() == 80
            d_nav.frame_slider.setValue(2)
            assert d_nav.canvas_image("source")[0].pixelColor(0, 0).red() == 180
            d_nav.frame_spin.setValue(1)
            assert d_nav.canvas_image("source")[0].pixelColor(0, 0).red() == 20
            d_nav.frame_list.setCurrentRow(2)
            d_nav.set_cursor(60, 48)
            assert not d_nav.cursor_source_valid() and not d_nav.doc.is_dirty and not d_nav.begin_stroke(60, 48)
            rel_n.set()
            _wait_for_source(qapp, d_nav)
            assert [idx for idx, _ in nav_calls] == [1, 2] and all(t != owner for _, t in nav_calls)
            assert d_nav.doc.frame_index == 2 and np.all(d_nav._source_display == 180) and d_nav.begin_stroke(60, 48)
            d_nav.end_stroke()
            assert np.all(d_nav.doc.working[48, 60] == 180)
        finally:
            rel_n.set()
            _close_dlg(d_nav)


def test_retouch_navigation_keeps_lazy_descriptors_and_copies_exact_pixels(qapp, workspace, tmp_path):
    import constants
    from controllers.output_manager import OutputRecord
    from core.source_frames import scan_source

    base_n = np.full((128, 256, 3), 12001, np.uint16)
    srcs_n = []
    for idx in range(4):
        im = np.full_like(base_n, 1001 * (idx + 1))
        im[:, 0] = 0
        p = tmp_path / f"source-{idx}.png"
        assert cv2.imwrite(str(p), im)
        srcs_n.append(scan_source(str(p))[0])
    context = build_render_context(srcs_n, base_n, aligned=True)
    d_ld, _ = workspace(record=OutputRecord.create(base_n, "result", context=context))
    budget = constants.FRAME_RAM_BUDGET_BYTES
    for idx, source in enumerate(srcs_n):
        d_ld.frame_slider.setValue(idx)
        _wait_for_source(qapp, d_ld)
        assert d_ld.doc.active_frame.image is source
        assert sum(f.nbytes for f in d_ld.doc._source_cache.values()) <= budget
        assert sum(m.nbytes for m in d_ld.doc._mask_cache.values() if m is not None) <= max(1, budget // 3)
    assert len(d_ld.doc._source_cache) == 4 and len(d_ld.doc._mask_cache) == 4
    assert d_ld.begin_stroke(0, 48)
    d_ld.end_stroke()
    np.testing.assert_array_equal(d_ld.doc.working[48, 0], [0] * 3)

    assert d_ld.begin_stroke(60, 48)
    d_ld.end_stroke()
    assert d_ld.doc.working.dtype == np.uint16
    np.testing.assert_array_equal(d_ld.doc.working[48, 60], [4004] * 3)


def test_retouch_filmstrip_fits_64px_thumbnails_labels_and_scrollbar(workspace):
    from PyQt6.QtCore import QSize

    dialog, _ = workspace()
    view = dialog.frame_list
    assert view.iconSize() == QSize(64, 64)
    grid = view.gridSize()
    font_height = view.fontMetrics().height()
    label_height = max(18, font_height + 4)
    scrollbar_height = max(14, view.horizontalScrollBar().sizeHint().height())
    assert grid.width() == 80 and grid.height() >= 64 + label_height + 10
    assert view.height() >= grid.height() + scrollbar_height
    assert dialog.btn_prev.width() >= 32 and dialog.btn_next.width() >= 32
    assert all(view.sizeHintForRow(row) >= 64 + font_height + 8 for row in range(view.count()))


def test_filmstrip_wheel_resizes_captured_detail_and_saves_preference(qapp, workspace, tmp_path, monkeypatch):
    from PyQt6.QtCore import QPoint, QPointF, QSettings, QSize, Qt
    from PyQt6.QtGui import QWheelEvent
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from utils import retouch, settings_store

    ini_path = str(tmp_path / "filmstrip.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    px_fs = np.empty((224, 224, 3), np.uint8)
    px_fs[:, 0::4] = px_fs[:, 1::4] = (15, 30, 235)
    px_fs[:, 2::4] = px_fs[:, 3::4] = (245, 30, 20)
    monkeypatch.setattr(retouch, "_NAVIGATION_PREVIEW_BYTES", 8 * 64 * 64 * 3)
    rec_fs = OutputRecord.create(px_fs, "filmstrip.png", context=_context([px_fs] * 8, px_fs))

    d_w, _ = workspace(record=rec_fs)
    try:
        view = d_w.frame_list
        assert view.iconSize().width() == 64 and d_w.doc.source_navigation_previews[0].shape == (64, 64, 3)
        d_w._next_frame()
        _wait_for_source(qapp, d_w)
        pos, vp = view.visualItemRect(view.item(1)).center(), view.viewport()

        def wheel(delta, modifiers):
            qapp.sendEvent(vp, QWheelEvent(QPointF(pos), QPointF(vp.mapToGlobal(pos)), QPoint(), QPoint(0, delta),
                                           Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False))
            qapp.processEvents()

        wheel(120, Qt.KeyboardModifier.NoModifier)
        assert view.iconSize().width() == 64
        wheel(360, Qt.KeyboardModifier.ControlModifier)
        wheel(120, Qt.KeyboardModifier.ControlModifier)
        assert view.iconSize() == QSize(112, 112) and d_w.doc.frame_index == view.currentRow() == 1
        assert view.visualItemRect(view.item(1)).height() <= vp.height()
        dpr, delegate = vp.devicePixelRatioF(), view.itemDelegate()
        deadline = time.monotonic() + 4
        while not (1 in delegate._icons and delegate._icons[1][2]) and time.monotonic() < deadline:
            QTest.qWait(10)
        im_fs = delegate._icons[1][0].pixmap(QSize(112, 112), dpr).toImage()
        assert im_fs.width() >= round(112 * min(dpr, 2))
        reds = [im_fs.pixelColor(x, im_fs.height() // 2).red() for x in range(8, 40)]
        assert min(reds) < 40 and max(reds) > 200
        qapp.setActiveWindow(d_w)
        d_w.source_canvas.setFocus()
        qapp.processEvents()
        assert d_w.source_canvas.hasFocus()
        QTest.keyClick(d_w.source_canvas, Qt.Key.Key_Period)
        _wait_for_source(qapp, d_w)
        assert d_w.doc.frame_index == 2
        QTest.mouseClick(vp, Qt.MouseButton.LeftButton, pos=view.visualItemRect(view.item(1)).center())
        _wait_for_source(qapp, d_w)
        assert d_w.doc.frame_index == 1
    finally:
        _close_dlg(d_w)
        qapp.processEvents()

    settings.sync()
    monkeypatch.setattr(settings_store, "_settings_singleton", QSettings(ini_path, QSettings.Format.IniFormat))
    reopened, _ = workspace(record=rec_fs)
    assert reopened.frame_list.iconSize() == QSize(112, 112)


def test_active_stroke_capacity_rejects_before_copy_and_preserves_redo(monkeypatch):
    img = np.full((128, 256, 3), 20, np.uint8)
    doc = _document(frames=[np.full_like(img, 200)], result=img, max_bytes=128 * 128 * 3)
    doc.set_brush(diameter=8, hardness=1)
    assert doc.begin_stroke(30, 30) and doc.end_stroke() == "committed"
    painted = doc.working.copy()
    assert doc.undo()
    copied, orig_copy = [], doc.history._tile_copy
    with monkeypatch.context() as m:
        m.setattr(doc.history, "_tile_copy", lambda im, k: (copied.append(k), orig_copy(im, k))[1])
        assert doc.begin_stroke(30, 30) and doc.stroke_start_rect is not None
        doc.stroke_to(200, 30)
        assert copied == [(0, 0)] and doc.stroke_start_rect is None and doc.end_stroke() == "oversize"
        np.testing.assert_array_equal(doc.working, img)
        assert doc.can_redo and doc.redo()
        np.testing.assert_array_equal(doc.working, painted)


def test_stroke_copy_failure_aborts_and_allows_retry(monkeypatch):
    img = np.full((128, 256, 3), 20, np.uint8)
    doc_cf = _document(frames=[np.full_like(img, 200)], result=img)
    doc_cf.set_brush(diameter=8, hardness=1)
    copied, original = [], doc_cf.history._tile_copy

    def fail_second(image, key):
        copied.append(key)
        if len(copied) == 2:
            raise MemoryError("injected tile")
        return original(image, key)
    with monkeypatch.context() as m:
        m.setattr(doc_cf.history, "_tile_copy", fail_second)
        assert doc_cf.begin_stroke(30, 30)
        with pytest.raises(MemoryError) as raised:
            doc_cf.stroke_to(200, 30)
        _release_call_before_error(raised)
        np.testing.assert_array_equal(doc_cf.working, img)
        assert not doc_cf.stroke_active and not doc_cf.can_undo
    assert doc_cf.begin_stroke(30, 30) and doc_cf.end_stroke() == "committed"


def test_history_swap_rolls_back_partial_write_and_can_retry(monkeypatch):
    base = np.full((128, 256, 3), 10, np.uint16)
    target = base.copy()
    hist = TileHistory(target, base)
    hist.begin()
    hist.remember(target, 0, 0, 256, 128)
    target[:] = 200
    assert hist.end() == "committed"
    orig_w, w_calls = hist._write_tile, []

    def fail_once(im, key, data):
        w_calls.append(key)
        if len(w_calls) == 2:
            im[hist._tile_slice(key)][0] = data[0]
            raise OSError("injected partial write")
        orig_w(im, key, data)

    with monkeypatch.context() as m:
        m.setattr(hist, "_write_tile", fail_once)
        with pytest.raises(OSError):
            hist.undo()
        assert np.all(target == 200) and hist.can_undo and not hist.can_redo
    assert hist.undo()
    np.testing.assert_array_equal(target, base)
    assert hist.redo() and np.all(target == 200)


def test_undo_metadata_failure_preserves_pixels_and_history(monkeypatch):
    d_um = _document()
    assert d_um.begin_stroke(20, 20) and d_um.end_stroke() == "committed"
    px_um, undo_um, cur_um, ops_um = d_um.working.copy(), d_um.history._undo, d_um._cursor, d_um._operations

    def fail_metadata(_document, _first_removed):
        raise MemoryError("injected meta")

    with monkeypatch.context() as m:
        m.setattr(RetouchDocument, "_drop_operations_from", fail_metadata)
        with pytest.raises(MemoryError, match="injected meta") as raised:
            d_um.undo()
        _release_call_before_error(raised)
    np.testing.assert_array_equal(d_um.working, px_um)
    assert d_um.history._undo is undo_um and not d_um.can_redo and d_um._cursor == cur_um and d_um._operations is ops_um


def test_grayscale_dab_converts_only_clipped_source(monkeypatch):
    g_src = np.arange(256 * 256, dtype=np.uint16).reshape(256, 256)[:, ::2]
    g_tgt, g_calls, orig_cvt = np.zeros((256, 128), np.uint16), [], cv2.cvtColor
    with monkeypatch.context() as m:
        m.setattr(cv2, "cvtColor", lambda im, code, *a, **kw: (
            g_calls.append(im.shape) if code == cv2.COLOR_GRAY2BGR else None, orig_cvt(im, code, *a, **kw))[1])
        apply_dab(g_tgt, g_src, 64, 128, 8, hardness=1)
        assert g_calls == [(8, 8)] and g_tgt[128, 64] == g_src[128, 64]


def test_sharpness_worker_handles_flat_frames_without_dividing_by_zero(qapp):
    from dialogs.retouch import _SharpnessWorker

    flat_w = _SharpnessWorker([
        SourceFrame("0:a", "a.png", np.zeros((20, 24, 3), np.uint8)),
        SourceFrame("1:b", "b.png", np.full((20, 24, 3), 127, np.uint8)),
    ], 7)
    got_f = []
    flat_w.ready.connect(lambda req, maps: got_f.append((req, maps)))
    flat_w.run()
    assert got_f and got_f[0][0] == 7 and set(got_f[0][1]) == {0, 1}
    assert all(m.shape == (20, 24, 3) and m.dtype == np.uint8 for m in got_f[0][1].values())


def test_sharpness_worker_uses_bounded_preview_and_emits_progress(qapp, monkeypatch, tmp_path):
    import core.source_frames as sf
    from core.source_frames import ProcessedFrame, scan_source
    from dialogs.retouch import _SharpnessWorker

    s_frames = []
    for idx in range(2):
        p = tmp_path / f"slice_{idx}.png"
        im = np.zeros((120, 160, 3), dtype=np.uint8)
        im[20:100, 30:130] = 60 + idx * 80
        assert cv2.imwrite(str(p), im)
        raw = scan_source(str(p))[0]
        warped = ProcessedFrame(raw, PerspectiveWarp(raw, (1., 0., 0., 0., 1., 0., 0., 0., 1.), "float32", (160, 120)),
                                (120, 160), raw.dtype)
        s_frames.append(SourceFrame(frame_id=f"{idx}", name=f"slice_{idx}.png", image=warped))
    with monkeypatch.context() as m:
        m.setattr(sf, "resolve_frame", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("resolved full")))
        sw = _SharpnessWorker(s_frames, request_id=7, preview_side=96)
        prog, maps, errs = [], [], []
        sw.progress.connect(lambda r, d, t: prog.append((r, d, t)))
        sw.ready.connect(lambda r, mp: maps.append((r, mp)))
        sw.failed.connect(lambda r, e: errs.append((r, e)))
        sw.run()
        assert errs == [] and prog == [(7, 1, 2), (7, 2, 2)] and len(maps) == 1 and set(maps[0][1]) == {0, 1}
        assert all(max(mp.shape[:2]) <= 96 for mp in maps[0][1].values())


def test_retouch_source_cache_evicts_by_ram_budget(monkeypatch):
    import constants

    c_frames = [np.full((64, 64, 3), i, np.uint8) for i in range(4)]
    c_doc = RetouchDocument(c_frames[0].copy(), build_render_context(c_frames, c_frames[0], aligned=True))
    monkeypatch.setattr(constants, "FRAME_RAM_BUDGET_BYTES", c_frames[0].nbytes * 2)
    for i, f in enumerate(c_frames):
        c_doc._remember_pixels(i, f)
    assert list(c_doc._source_cache.keys()) == [2, 3] and sum(f.nbytes for f in c_doc._source_cache.values()) <= c_frames[0].nbytes * 2
    mask = np.ones((64, 64), dtype=bool)
    monkeypatch.setattr(constants, "FRAME_RAM_BUDGET_BYTES", mask.nbytes * 6)
    for i in range(4):
        c_doc._remember_mask(i, mask.copy())
    assert list(c_doc._mask_cache.keys()) == [2, 3]


def test_retouch_cache_incremental_bytes_and_caps_none_masks(monkeypatch):
    import constants

    c_doc = _document()
    tiny = np.ones((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(constants, "FRAME_RAM_BUDGET_BYTES", 1024 * 1024)
    t0 = time.perf_counter()
    for i in range(4096):
        c_doc._remember_pixels(i, tiny)
    for i in range(1000):
        c_doc._remember_mask(i, None)
    assert (time.perf_counter() - t0) < 0.5
    assert c_doc._source_cache_bytes == sum(f.nbytes for f in c_doc._source_cache.values())
    assert len(c_doc._mask_cache) == c_doc._MAX_MASK_CACHE_ENTRIES and c_doc._mask_cache_bytes == 0
    c_doc._remember_pixels(4095, np.ones((8, 8, 3), dtype=np.uint8))
    assert c_doc._source_cache_bytes == sum(f.nbytes for f in c_doc._source_cache.values())
    m8 = np.ones((8, 8), dtype=bool)
    c_doc._remember_mask(999, m8)
    assert c_doc._mask_cache_bytes == m8.nbytes
    c_doc._remember_mask(999, None)
    assert c_doc._mask_cache_bytes == 0


@pytest.mark.parametrize("with_masks", [False, True])
def test_retouch_source_index_map_native_matches_fallback(monkeypatch, with_masks):
    import utils.retouch as retouch_mod

    if retouch_mod._native_retouch_kernel("of_retouch_source_index_update") is None:
        pytest.skip("native source index update kernel unavailable")
    rng = np.random.default_rng(20261109)
    frames = [rng.integers(0, 255, (96, 112, 3), dtype=np.uint8) for _ in range(4)]
    result = rng.integers(0, 255, (96, 112, 3), dtype=np.uint8)

    def build():
        doc = _document(frames=[f.copy() for f in frames], result=result.copy())
        if with_masks:
            for frame in doc.frames:
                frame.aligned = True
            m_a = np.zeros((96, 112), dtype=bool)
            m_a[4:84, 6:96] = True
            m_b = np.zeros((96, 112), dtype=bool)
            m_b[10:88, 16:100] = True
            masks = {0: m_a, 1: m_b, 2: m_a, 3: m_b}
            monkeypatch.setattr(doc, "mask_for", lambda i: masks.get(i))
        return doc

    native_doc = build()
    native_idx, native_origin, native_valid = native_doc.source_index_map()

    fallback_doc = build()
    monkeypatch.setattr(retouch_mod, "_native_retouch_kernel", lambda name: None)
    fallback_idx, fallback_origin, fallback_valid = fallback_doc.source_index_map()

    assert native_origin == fallback_origin
    np.testing.assert_array_equal(native_idx, fallback_idx)
    if fallback_valid is None:
        assert native_valid is None
    else:
        np.testing.assert_array_equal(native_valid, fallback_valid)
    if with_masks:
        assert fallback_valid is not None and not fallback_valid.all()
