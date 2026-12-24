"""Regression coverage for the R1 desktop/export bug sweep.

Pins the repaired behaviors: batch stacks no longer inherit the workspace
exposure-reference row, multi-page TIFF export is cancellable end to end,
DNG record export honors its cancel predicate, HTML-animation export feeds
real progress to its dialog, gallery-cache scan/clear failures are reported
instead of masquerading as success, `_pad_seq` repairs short per-frame
sequences, the wipe-bar retranslation survives a deleted window, and the
depth-map legend stops fabricating a frame scale before a map exists.
"""
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QComboBox, QLabel, QWidget

from locales import trans
from tests.test_batch_export_contract import export_window  # noqa: F401  fixture
from tests.test_depth_dialog import _click_and_finish, depth_dialog  # noqa: F401  fixture
from tests.test_settings_tools import settings_window  # noqa: F401  fixture


def _wait_for(predicate, timeout=10.0):
    from PyQt6.QtTest import QTest
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, 'Qt condition did not settle'
        QTest.qWait(5)


def test_batch_settings_never_carry_the_workspace_exposure_reference(qapp):
    """The workspace reference row is meaningless per batch stack: pass Auto."""
    from PyQt6.QtCore import QCoreApplication, QEvent

    from dialogs.batch import BatchProcessingDialog

    window = QWidget()
    window.exposure_reference_index = 7
    window.use_gpu = False
    window.current_fusion_method = lambda: 'openfocus_a'
    window.current_alignment_method = lambda: 'none'
    dialog = BatchProcessingDialog(window)
    try:
        dialog.format_combo.setCurrentText('PNG')
        dialog.chk_exposure_match.setChecked(True)
        settings = dialog.get_processing_settings()
        assert settings['runtime_settings']['exposure_reference_index'] is None
    finally:
        dialog.close()
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_multipage_tiff_export_is_cancellable(qapp, tmp_path, monkeypatch, export_window):
    """The modal export offers Cancel, and cancelling skips the error box."""
    from PyQt6.QtCore import QTimer

    import ui.frame_pixels as frame_pixels
    from controllers import export_manager

    window = export_window
    window.raw_images = tuple(np.full((12, 16, 3), 40 + 10 * index, np.uint8) for index in range(4))
    window.image_filenames = [f'frame_{index}.tif' for index in range(4)]
    destination = tmp_path / 'stack.tif'
    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', lambda *a: (str(destination), ''))
    errors = []
    monkeypatch.setattr(export_manager, 'show_error_box', lambda *a: errors.append(a))

    def slow_resolve(frame, should_cancel=None):
        time.sleep(0.35)
        return frame

    monkeypatch.setattr(export_manager, 'resolve_frame', slow_resolve)
    dialogs = []
    real_progress = frame_pixels._PixelProgress

    class SpyProgress(real_progress):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            dialogs.append(self)

    monkeypatch.setattr(frame_pixels, '_PixelProgress', SpyProgress)
    offered_cancel = []

    def cancel_export():
        dialog = dialogs[-1] if dialogs else None
        offered_cancel.append(dialog is not None and dialog._cancel_btn is not None)
        if dialog is not None and dialog._cancel_btn is not None:
            dialog._cancel_btn.click()

    QTimer.singleShot(450, cancel_export)
    window.export_manager.save_stack_as_multipage_tiff('input')
    assert offered_cancel == [True], 'the export dialog must offer a Cancel button'
    assert not errors, errors
    assert window.status.messages and window.status.messages[-1] == trans.t('compare_cancelled')
    assert not destination.exists(), 'a cancelled atomic write must not publish the TIFF'


def _dng_record(image):
    from controllers.output_manager import OutputRecord
    from tests.test_linear_desktop_integration import _metadata

    return OutputRecord.create(image, 'result', context=SimpleNamespace(
        linear_dng_metadata=_metadata(), source_paths=()))


def _dng_manager():
    from controllers.output_manager import OutputManager

    return OutputManager(SimpleNamespace(
        export_manager=SimpleNamespace(_safe_export_path=lambda *a: None)))


def test_dng_record_export_honors_the_cancel_predicate(tmp_path):
    """Both DNG write steps receive should_cancel: annotate and write_linear_dng."""
    manager = _dng_manager()

    def annotate(target, img, index, **kwargs):
        return img.copy()

    labels = SimpleNamespace(prepare_bgr_image=annotate)
    record = _dng_record(np.full((16, 16, 3), 8000, np.uint16))
    annotated = tmp_path / 'annotated.dng'
    with pytest.raises(ValueError):
        manager._write_record_pixels(record, str(annotated), labels, None, None,
                                     {'labels': labels, 'scale': None, 'watermark': None},
                                     should_cancel=lambda: True)
    assert not annotated.exists()

    plain = tmp_path / 'plain.dng'
    with pytest.raises(OSError):
        manager._write_record_pixels(record, str(plain), labels, None, None,
                                     {'labels': None, 'scale': None, 'watermark': None},
                                     should_cancel=lambda: True)
    assert not plain.exists()


def test_html_animation_progress_reaches_the_dialog(qapp, tmp_path, monkeypatch):
    """The worker's per-frame progress feeds the dialog instead of the void."""
    from controllers import export_manager
    from ui import frame_pixels

    window = QWidget()
    window.raw_images = (np.full((8, 8, 3), 100, np.uint8), np.full((8, 8, 3), 150, np.uint8))
    manager = export_manager.ExportManager(window)
    monkeypatch.setattr(manager, 'selected_output', lambda: None)
    monkeypatch.setattr(manager, 'generate_default_filename', lambda: 'stack')
    destination = tmp_path / 'stack.html'
    monkeypatch.setattr(manager, '_prompt_guarded_dest', lambda *a, **k: str(destination))
    saved = []
    monkeypatch.setattr(export_manager, '_show_saved_box_with_open_folder', lambda *a, **k: saved.append(a))

    class FakeHtmlDialog:
        def __init__(self, parent, *, sources, fused_image, default_title):
            self.sources = sources

        def exec(self):
            return 1

        def options(self):
            return SimpleNamespace(include_fused_frame=False, frame_range=None)

        def selected_source(self):
            return 'input'

        def deleteLater(self):
            pass

    class FakeHtmlWorker(QThread):
        progress = pyqtSignal(int, int)
        completed = pyqtSignal(bool, str, int)

        def __init__(self, path, frames, labels, fused_image, options, linear_dng_metadata=None, **_kwargs):
            super().__init__()
            self.path = path

        def run(self):
            self.progress.emit(1, 5)
            self.progress.emit(2, 5)
            self.completed.emit(True, self.path, 2)

    monkeypatch.setattr(export_manager, 'HtmlAnimationDialog', FakeHtmlDialog)
    monkeypatch.setattr(export_manager, 'HtmlAnimationWorker', FakeHtmlWorker)
    progress_calls = []
    original_set_progress = frame_pixels._PixelProgress.set_progress

    def spy(self, done, total, message=None):
        progress_calls.append((done, total))
        return original_set_progress(self, done, total, message)

    monkeypatch.setattr(frame_pixels._PixelProgress, 'set_progress', spy)
    try:
        manager.export_html_animation()
        worker = manager.html_anim_worker
        assert worker is not None
        assert worker.wait(10000)
        for _ in range(10):
            qapp.processEvents()
            if manager.html_anim_worker is None:
                break
        assert progress_calls == [(1, 5), (2, 5)]
        assert saved and saved[0][4] == str(destination)
    finally:
        window.deleteLater()
        qapp.processEvents()


def test_gallery_cache_scan_failure_unlatches_for_retry(qapp, settings_window):
    """A failed usage scan shows the placeholder and stays retryable."""
    from dialogs.advanced_settings import AdvancedSettingsDialog

    window = settings_window
    dialog = AdvancedSettingsDialog(window)
    try:
        window.gallery_controller = SimpleNamespace(cache_usage_bytes=lambda: 4096)
        dialog._refresh_gallery_cache_usage()
        _wait_for(lambda: dialog._gallery_cache_usage_bytes == 4096)
        assert dialog._gallery_cache_scanned is True

        def broken_usage():
            raise OSError('cache locked')

        window.gallery_controller = SimpleNamespace(cache_usage_bytes=broken_usage)
        dialog._refresh_gallery_cache_usage()
        _wait_for(lambda: dialog._gallery_cache_usage_bytes is None)
        assert dialog._gallery_cache_scanned is False
        assert '...' in dialog.lbl_gallery_cache_usage.text()
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_gallery_cache_clear_failure_reports_failure(qapp, settings_window):
    """A failed clear says so and leaves the usage display untouched."""
    from dialogs.advanced_settings import AdvancedSettingsDialog

    window = settings_window
    dialog = AdvancedSettingsDialog(window)
    try:
        dialog._gallery_cache_usage_bytes = 4096

        def locked_clear():
            raise OSError('cache locked')

        window.gallery_controller = SimpleNamespace(clear_disk_cache=locked_clear)
        dialog._clear_gallery_cache()
        _wait_for(lambda: dialog.btn_clear_gallery_cache.isEnabled())
        assert dialog.status.text() == trans.t('gallery_settings_cache_clear_failed')
        assert dialog._gallery_cache_usage_bytes == 4096

        window.gallery_controller = SimpleNamespace(clear_disk_cache=lambda: (3, 2048))
        dialog._clear_gallery_cache()
        _wait_for(lambda: dialog._gallery_cache_usage_bytes == 0)
        assert dialog.status.text() == trans.t('gallery_settings_cache_cleared').format(
            files=3, size_mb=2048 / (1024 * 1024))
    finally:
        dialog.deleteLater()
        qapp.processEvents()


def test_pad_seq_repairs_length_mismatches_instead_of_blanking():
    from controllers.source_manager import _pad_seq

    assert _pad_seq([b'a', b'b'], 4) == [b'a', b'b', b'', b'']
    assert _pad_seq([b'a', b'b', b'c'], 2) == [b'a', b'b']
    assert _pad_seq(None, 3, fill=b'x') == [b'x', b'x', b'x']
    assert _pad_seq([], 0) == []


def test_load_options_pad_a_short_exif_run(qapp):
    from controllers.source_manager import SourceManager

    window = QWidget()
    window.image_loader = SimpleNamespace(source_exifs=(b'exif-0', b'exif-1'), source_icc_profiles=(b'icc',))
    manager = SourceManager(window)
    options = manager._build_load_options(
        [np.zeros((4, 4, 3), np.uint8) for _ in range(3)], ['a', 'b', 'c'], 1.0)
    assert options.source_exifs == [b'exif-0', b'exif-1', b'']
    assert options.source_icc_profiles == [b'icc', b'', b'']
    manager.deleteLater()
    window.deleteLater()
    qapp.processEvents()


def test_wipe_bar_retranslate_guards_a_deleted_window(qapp):
    """A language switch racing window teardown must not raise on the timer."""
    from PyQt6 import sip

    from ui.image_panels import _WipeBar

    calls = []

    class WipeWindow(QWidget):
        wipe_active = True

        def _update_wipe_images(self):
            self.isVisible()
            calls.append(True)

    window = WipeWindow()
    bar = _WipeBar(QLabel(window), QLabel(window), window, QLabel(window), QComboBox(window), QComboBox(window))
    bar.retranslate()  # schedules the deferred wipe refresh
    errors = []
    previous_hook = sys.excepthook
    sys.excepthook = lambda *exc_info: errors.append(exc_info)
    try:
        sip.delete(window)  # the window dies before the deferred refresh fires
        qapp.processEvents()
    finally:
        sys.excepthook = previous_hook
        bar.deleteLater()
        qapp.processEvents()
    assert calls == []
    assert not errors


def test_depthmap_legend_defers_its_scale_until_a_map_exists(qapp, depth_dialog):
    dialog, window = depth_dialog()
    assert dialog._index01 is None
    assert (dialog.legend._left, dialog.legend._middle, dialog.legend._right) == ('1', '', 'N')


def test_depthmap_legend_single_frame_stack_has_no_fabricated_scale(qapp, depth_dialog):
    dialog, window = depth_dialog(frames=[np.full((48, 64, 3), 120, np.uint8)])
    assert dialog._index01 is None
    assert (dialog.legend._left, dialog.legend._middle, dialog.legend._right) == ('1', '', 'N')


def test_depthmap_legend_shows_the_real_frame_scale_after_computing(qapp, depth_dialog):
    dialog, window = depth_dialog()
    _click_and_finish(qapp, dialog)
    assert (dialog.legend._left, dialog.legend._middle, dialog.legend._right) == ('1', '2', '3')