"""Reliability & lifecycle polish: orphan batch joins, batch failure logs, atomic profile export, off-GUI stack develop."""
import logging
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QMainWindow, QSlider, QWidget

from controllers.output_manager import OutputManager, OutputRecord
from widgets.output_list import OutputListWidget

LOGGER_NAME = "openfocus.controllers.output_manager"


class _FakeThread:
    def __init__(self, finishes=True):
        self.running, self.finishes, self.calls = True, finishes, []

    def isRunning(self):
        return self.running

    def quit(self):
        self.calls.append('quit')

    def wait(self, timeout):
        self.calls.append(('wait', timeout))
        if self.finishes:
            self.running = False
        return self.finishes


class _FakeWorker:
    def __init__(self):
        self.calls = []

    def cancel(self):
        self.calls.append('cancel')


def _fake_window():
    window = QMainWindow()
    window.output_list = OutputListWidget(window)
    window.output_list.set_window(window)
    window.fusion_results = []
    window.fusion_result = None
    window.result_control_bar = QWidget(window)
    window.result_slider = QSlider(window)
    window.lbl_result_img = SimpleNamespace(clear=lambda: None, setText=lambda _t: None, set_display_pixmap=lambda _p: None)
    window.lbl_result_info = SimpleNamespace(setText=lambda _t: None)
    window.output_label = SimpleNamespace(setText=lambda _t: None)
    window.label_manager = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(labels=(), prepare_bgr_image=lambda _target, img, _idx, **kw: img),
        display_bgr_image=lambda _target, img, _idx, **kw: img,
    )
    window.export_manager = SimpleNamespace(
        filename_from_label=lambda label: label,
        _safe_export_path=lambda path, extra=(): path,
    )
    manager = OutputManager(window)
    window.output_manager = manager
    return window, manager


def test_wait_orphan_workers_cancels_joins_and_cleans():
    import controllers.batch_manager as bm

    thread, stuck = _FakeThread(), _FakeThread(finishes=False)
    worker, stuck_worker = _FakeWorker(), _FakeWorker()
    bm._ORPHAN_WORKERS.append((thread, worker))
    bm._ORPHAN_WORKERS.append((stuck, stuck_worker))
    try:
        assert bm.wait_orphan_workers(1500) == 2
        assert worker.calls == ['cancel'] and thread.calls == ['quit', ('wait', 1500)]
        assert stuck_worker.calls == ['cancel'] and stuck.calls == ['quit', ('wait', 1500)]
        assert bm._ORPHAN_WORKERS == [(stuck, stuck_worker)]
    finally:
        bm._ORPHAN_WORKERS.clear()


def test_batch_manager_hooks_orphan_join_into_about_to_quit(qapp):
    import controllers.batch_manager as bm
    from controllers.batch_manager import BatchManager

    thread, worker = _FakeThread(), _FakeWorker()
    bm._ORPHAN_WORKERS.append((thread, worker))
    try:
        BatchManager(object())
        qapp.aboutToQuit.emit()
        assert thread.calls == ['quit', ('wait', 3000)] and worker.calls == ['cancel']
        assert bm._ORPHAN_WORKERS == []
    finally:
        bm._ORPHAN_WORKERS.clear()


def test_add_batch_outputs_logs_bad_paths(qapp, tmp_path, caplog):
    _, manager = _fake_window()
    good = []
    for index, level in enumerate((40, 90)):
        path = tmp_path / f"good_{index}.png"
        assert cv2.imwrite(str(path), np.full((16, 16, 3), level, np.uint8))
        good.append(str(path))
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"")
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        added = manager.add_batch_outputs(good + [str(broken)])
    assert added == 2
    assert any(rec.levelno == logging.WARNING and "broken.png" in rec.getMessage() for rec in caplog.records)


def test_insert_output_logs_failed_linear_thumbnail(qapp, caplog, monkeypatch):
    import utils.linear_dng as linear_dng

    window, manager = _fake_window()
    image = np.full((16, 16, 3), 77, np.uint8)
    record = OutputRecord.create(image, "linear")
    record.linear_dng_metadata = SimpleNamespace()

    def boom(_pixels, _metadata, **_kwargs):
        raise RuntimeError("develop exploded")

    monkeypatch.setattr(linear_dng, "develop_linear", boom)
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        manager._insert_output(image, "linear", record)
    assert window.output_list.count() == 1
    assert any(rec.levelno == logging.DEBUG and "develop exploded" in rec.getMessage() for rec in caplog.records)


def test_profile_export_replaces_atomically(tmp_path, monkeypatch):
    import dialogs.advanced_settings_profile as profile

    target = tmp_path / "profile.json"
    original = b'{"version": 1, "settings": {}}\n'
    target.write_bytes(original)

    def failing_replace(_source, _destination):
        raise OSError("disk full")

    monkeypatch.setattr(profile.os, "replace", failing_replace)
    with pytest.raises(profile.ProfileError):
        profile._write_profile(target, {})
    assert target.read_bytes() == original
    assert [path.name for path in tmp_path.iterdir()] == ["profile.json"]

    monkeypatch.undo()
    other = tmp_path / "second.json"
    profile._write_profile(other, {})
    assert b'"version": 1' in other.read_bytes()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["profile.json", "second.json"]


def test_start_stack_outputs_develops_off_gui_thread(qapp, monkeypatch):
    import core.substack_utils as substack
    import utils.linear_dng as linear_dng
    from controllers.render_manager import RenderManager

    threads = []

    def develop(pixels, _metadata, **_kwargs):
        threads.append(("develop", QThread.currentThread()))
        return pixels

    def prepare(images):
        threads.append(("prepare", QThread.currentThread()))
        return list(images), False

    monkeypatch.setattr(linear_dng, "develop_linear", develop)
    monkeypatch.setattr(substack, "prepare_output_images_for_stacking", prepare)

    class _Window(SimpleNamespace):
        def __getattr__(self, name):
            return None

    window = _Window(
        current_fusion_method=lambda: "openfocus_b",
        current_alignment_method=lambda: "none",
        statusBar=lambda: SimpleNamespace(showMessage=lambda *_args: None),
    )
    captured = {}
    manager = SimpleNamespace(
        window=window, _render_pending=False, _render_after_load=None, _pending_storage=None,
        context_worker=None, _compare_mode=False, _substack_mode=False,
        _render_worker_active=lambda: False, algo_display_name=lambda method: method,
        start_render=lambda **kwargs: captured.update(kwargs) or "started",
    )
    images = [np.full((8, 8, 3), level, np.uint8) for level in (1, 2)]
    linear_record = OutputRecord.create(images[0], "a")
    linear_record.linear_dng_metadata = SimpleNamespace()
    plain_record = OutputRecord.create(images[1], "b")

    result = RenderManager.start_stack_outputs(manager, [linear_record, plain_record], interactive=False, confirmed=True)
    assert result == "started"
    assert [kind for kind, _ in threads] == ["develop", "prepare"]
    assert all(thread is not QThread.currentThread() for _, thread in threads)
    assert captured["_stack_outputs"]["images"] is not None