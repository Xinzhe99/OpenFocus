"""Tests for multi-page TIFF support and crash auto-recovery."""
import os
from pathlib import Path
import shutil
from threading import Event, current_thread
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

from tests._support import write_tiff_stack

cv2 = pytest.importorskip("cv2")


def test_multipage_tiff_read_and_write(tmp_path):
    from core.image_loader import ImageStackLoader, _read_tiff_pages
    from utils.image_utils import imwrite_multi_tiff

    mp = tmp_path / "zstack.tif"
    pages = [(np.arange(i, i + 30 * 40 * 3).reshape(30, 40, 3) % 255).astype(np.uint8) for i in range(3)]
    write_tiff_stack(mp, pages)
    ok, msg, imgs, names = ImageStackLoader().load_from_folder(str(tmp_path))
    assert ok, msg
    assert len(imgs) == 3 and names[0] == "zstack_page_001.tif" and names[2] == "zstack_page_003.tif"

    ok, _msg, imgs2, names2 = ImageStackLoader().load_from_filepaths([str(mp)])
    assert ok and len(imgs2) == 3 and "page_001" in names2[0]

    single = str(tmp_path / "one.tif")
    write_tiff_stack(Path(single), [np.zeros((10, 10, 3), np.uint8)])
    assert _read_tiff_pages(single) is None
    ok, _m, imgs3, names3 = ImageStackLoader().load_from_filepaths([single])
    assert ok and len(imgs3) == 1 and names3[0] == "one.tif"

    u16_dir = tmp_path / "u16"
    u16_pages = [(np.random.rand(20, 30, 3) * 65535).astype(np.uint16) for _ in range(3)]
    write_tiff_stack(u16_dir / "u16.tif", u16_pages)
    ok, _m, imgs4, _n4 = ImageStackLoader().load_from_folder(str(u16_dir))
    assert ok and imgs4[0].dtype == np.uint16

    target_u8 = str(tmp_path / "导出栈.tif")
    assert imwrite_multi_tiff(target_u8, [(np.random.rand(30, 40, 3) * 255).astype(np.uint8) for _ in range(4)])
    ok, back = cv2.imdecodemulti(np.fromfile(target_u8, dtype=np.uint8), flags=cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    assert ok and len(back) == 4 and back[0].dtype == np.uint8

    target_u16 = str(tmp_path / "u16_out.tif")
    assert imwrite_multi_tiff(target_u16, u16_pages[:2])
    ok, back16 = cv2.imreadmulti(target_u16, flags=cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    assert ok and back16[0].dtype == np.uint16
    assert not imwrite_multi_tiff(str(tmp_path / "x.tif"), [])


class TestRecovery:
    @pytest.fixture(autouse=True)
    def recovery_mod(self, tmp_path, monkeypatch):
        import utils.recovery as rec
        base = str(tmp_path / "data")
        os.makedirs(base, exist_ok=True)
        monkeypatch.setattr(rec, "_base_dir", lambda: base)
        return rec

    def _fake_window(self, stack_dir, n=2):
        from core.algorithms import resolve_fusion_parameters

        w = SimpleNamespace(
            raw_images=[np.zeros((10, 10, 3), np.uint8) for _ in range(n)],
            _fusion="guided_filter", _alignment="ecc", current_display_index=0,
            image_filenames=[f"f{i}.png" for i in range(n)], current_folder_path=stack_dir,
            current_scale_factor=1.0, thread_count=4, tile_enabled=True,
            tile_block_size=1024, tile_overlap=256, tile_threshold=2048,
            reg_downscale_width=1024, ai_batch_size=2,
            label_manager=SimpleNamespace(export_state=lambda: {}, import_state=lambda s: None),
        )
        w.current_fusion_method = lambda: w._fusion
        w.current_alignment_method = lambda: w._alignment
        w.set_fusion_method = lambda code: setattr(w, "_fusion", code)
        w.set_alignment_method = lambda code: setattr(w, "_alignment", code)
        w.fusion_parameters_for = lambda method, depth=False: resolve_fusion_parameters(
            method, {"kernel_size": 21} if method == "guided_filter" and not depth else None, depth=depth)
        for name in w.image_filenames:
            cv2.imwrite(os.path.join(stack_dir, name), np.zeros((5, 5, 3), np.uint8))
        return w

    def test_snapshot_lock_cycle_and_missing_sources(self, tmp_path, recovery_mod):
        rec = recovery_mod
        stack = str(tmp_path / "stack")
        os.makedirs(stack)
        w = self._fake_window(stack)
        w.sharpen_strength = 145
        assert rec.crash_snapshot_path() is None and rec.write_snapshot(w)
        rec.init_lock()
        path = rec.crash_snapshot_path()
        assert path == rec.session_path()
        state = rec.load_snapshot_state(path)
        assert rec.snapshot_frame_count(state) == 2
        assert state["settings"]["sharpen_strength"] == 145 and state["settings"]["sharpen_output"] is False
        rec.mark_clean_exit()
        assert rec.crash_snapshot_path() is None and os.path.isfile(rec.session_path())

        gone = str(tmp_path / "gone")
        os.makedirs(gone)
        assert rec.write_snapshot(self._fake_window(gone))
        rec.init_lock()
        shutil.rmtree(gone)
        assert rec.crash_snapshot_path() == rec.session_path() and rec.load_snapshot_state(rec.crash_snapshot_path()) is None

    @pytest.mark.parametrize("project_path,dirty", [("A.ofproj", True), ("A.ofproj", False), (None, True)])
    def test_snapshot_records_document_state(self, tmp_path, recovery_mod, project_path, dirty):
        stack = str(tmp_path / "stack")
        os.makedirs(stack)
        window = self._fake_window(stack)
        window.project_path, window._project_dirty = project_path, dirty
        assert recovery_mod.write_snapshot(window)
        assert recovery_mod.load_snapshot_state()["recovery_document"] == {
            "version": 1, "project_path": project_path or "", "dirty": dirty,
        }

    def test_override_avoids_portable_probe_and_clear_removes_snapshot(self, tmp_path, monkeypatch, recovery_mod):
        from controllers.source_manager import SourceManager
        import utils.recovery as rec
        from utils import settings_store

        stack = str(tmp_path / "stack")
        os.makedirs(stack)
        window = self._fake_window(stack)
        window.transform_manager = SimpleNamespace(invalidate_processing_results=lambda **kw: None,
                                                   reload_image_stack=lambda **kw: None)
        window.label_manager.reset_labels = lambda: None
        assert recovery_mod.write_snapshot(window)
        recovery_mod.init_lock()
        assert recovery_mod.snapshot_frame_count(recovery_mod.load_snapshot_state(recovery_mod.crash_snapshot_path())) == 2
        SourceManager(window).clear_image_stack()
        assert window.raw_images == [] and recovery_mod.crash_snapshot_path() is None
        assert not os.path.exists(recovery_mod.session_path())

        monkeypatch.undo()
        monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "isolated"))
        monkeypatch.setattr(rec.app_paths, "is_portable_mode", lambda: pytest.fail("portable probe"))
        monkeypatch.setattr(settings_store, "_settings_singleton", None)
        assert os.path.normpath(settings_store.get_settings().fileName()) == os.path.normpath(
            str(tmp_path / "isolated" / "settings.ini"))
        assert rec._base_dir() == str(tmp_path / "isolated")
        for fn in (rec.session_path, rec.lock_path, rec.pending_restore_path):
            assert fn().startswith(str(tmp_path / "isolated"))

    @pytest.mark.parametrize("restore", [False, True], ids=["start-fresh", "restore"])
    def test_recovery_choice_during_source_probe(self, qapp, tmp_path, recovery_mod, monkeypatch, restore):
        from PyQt6.QtCore import QTimer, Qt
        from PyQt6.QtTest import QTest
        from PyQt6.QtWidgets import QMessageBox, QProgressBar, QWidget
        from locales import trans
        from ui.progress import is_waiting
        from ui.session_recovery import prompt_crash_recovery

        rec = recovery_mod
        stack = tmp_path / "stack"
        stack.mkdir()
        saved = self._fake_window(str(stack))
        saved.project_path, saved._project_dirty = str(tmp_path / "original.ofproj"), True
        assert rec.write_snapshot(saved)
        rec.init_lock()
        snapshot = Path(rec.session_path())
        original_bytes = snapshot.read_bytes()

        slow_path = os.path.join(stack, saved.image_filenames[0])
        release, returned, workers, isfile = Event(), Event(), [], os.path.isfile

        def delayed_isfile(path):
            if os.fspath(path) == slow_path:
                workers.append(current_thread())
                release.wait(5)
                returned.set()
            return isfile(path)

        monkeypatch.setattr(os.path, "isfile", delayed_isfile)
        parent = QWidget()
        observed, clicked, driver, watchdog = [], [], QTimer(), QTimer()
        watchdog.setSingleShot(True)

        def drive_prompt():
            box = qapp.activeModalWidget()
            if not workers or not isinstance(box, QMessageBox) or box.parentWidget() is not parent:
                return
            buttons = {b.text(): b for b in box.buttons()}
            r_btn, f_btn = buttons.get(trans.t("btn_restore")), buttons.get(trans.t("btn_start_fresh"))
            if r_btn is None or f_btn is None:
                return
            if not observed:
                progress = box.findChild(QProgressBar)
                observed.append((box.text(), r_btn.isEnabled(), f_btn.isEnabled(), returned.is_set(),
                                 progress is not None and progress.isVisible() and is_waiting(progress)))
                if restore:
                    release.set()
            button = r_btn if restore else f_btn
            if button.isEnabled():
                clicked.append(button.text())
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)

        watchdog.timeout.connect(lambda: qapp.activeModalWidget().reject()
                                 if isinstance(qapp.activeModalWidget(), QMessageBox)
                                 and qapp.activeModalWidget().parentWidget() is parent else None)
        watchdog.start(5000)
        driver.timeout.connect(drive_prompt)
        driver.start(10)
        try:
            state = prompt_crash_recovery(parent)
            assert observed == [(trans.t("recovery_checking"), False, True, False, True)]
            assert clicked == [trans.t("btn_restore" if restore else "btn_start_fresh")]
            if restore:
                assert rec.snapshot_frame_count(state) == 2
                assert state["recovery_document"]["project_path"] == saved.project_path
                assert state["recovery_document"]["dirty"] is True
            else:
                assert state is None and not returned.is_set()
        finally:
            driver.stop()
            watchdog.stop()
            release.set()
            for worker in workers:
                if worker is not current_thread():
                    worker.join(5)
                    assert not worker.is_alive()

        qapp.processEvents()
        assert qapp.activeModalWidget() is None and snapshot.read_bytes() == original_bytes
        assert rec.crash_snapshot_path() == str(snapshot)

    @pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
    def test_startup_replay_reports_progress_and_keeps_snapshot(self, qapp, tmp_path, recovery_mod, monkeypatch, cancel):
        from PyQt6.QtCore import QSettings, QTimer, Qt
        from PyQt6.QtTest import QTest
        from PyQt6.QtWidgets import QMessageBox
        from core import source_frames
        from locales import trans
        from main import OpenFocus
        from ui.progress import is_waiting
        from ui.session_recovery import restore_crash_session
        from utils import settings_store

        stack = tmp_path / "stack"
        stack.mkdir()
        saved = self._fake_window(str(stack))
        saved.project_path, saved._project_dirty = str(tmp_path / "original.ofproj"), True
        saved.source_transforms = [{"operation": "flip", "code": 0}]
        assert recovery_mod.write_snapshot(saved)
        recovery_mod.init_lock()
        snapshot = Path(recovery_mod.session_path())
        original_bytes = snapshot.read_bytes()

        settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
        monkeypatch.setattr(settings_store, "_settings_singleton", settings)
        window = OpenFocus()
        manager, previous_images = window.source_manager, window.image_loader.images
        release, replay_threads, gui_thread = Event(), [], current_thread()
        transform_frame = source_frames.transform_frame

        def delayed_transform(frame, operation, **kwargs):
            if operation == "flip":
                replay_threads.append(current_thread())
                release.wait(15)
            return transform_frame(frame, operation, **kwargs)

        monkeypatch.setattr(source_frames, "transform_frame", delayed_transform)
        driver, choice_deadline = QTimer(), monotonic() + 10

        def choose_restore():
            box = qapp.activeModalWidget()
            if isinstance(box, QMessageBox) and box.parentWidget() is window:
                if monotonic() >= choice_deadline:
                    box.reject()
                    return
                for btn in box.buttons():
                    if btn.text() == trans.t("btn_restore") and btn.isEnabled():
                        QTest.mouseClick(btn, Qt.MouseButton.LeftButton)
                        break

        def wait_pred(predicate):
            deadline = monotonic() + 10
            while not predicate() and monotonic() < deadline:
                QTest.qWait(10)
            assert predicate()

        driver.timeout.connect(choose_restore)
        driver.start(10)
        try:
            assert restore_crash_session(window)
            driver.stop()
            window.show()
            status = manager._load_status_label
            wait_pred(lambda: replay_threads and status.text() == trans.t("update_restore_running"))
            assert len(replay_threads) == 1 and replay_threads[0] is not gui_thread
            assert qapp.activeModalWidget() is None and not window.raw_images
            progress, button = manager._load_progress_bar, manager._load_cancel_button
            assert progress.isVisible() and is_waiting(progress) and button.isVisible() and button.isEnabled()
            if cancel:
                QTest.mouseClick(button, Qt.MouseButton.LeftButton)
                assert not button.isEnabled() and status.text() == trans.t("depth_cancelling")
            release.set()
            wait_pred(lambda: manager._load_worker is None)
            assert not progress.isVisible() and qapp.activeModalWidget() is None
            if cancel:
                assert len(replay_threads) == 1 and not window.raw_images
                assert getattr(window, "project_path", None) is None and window.image_loader.images is previous_images
            else:
                assert window.image_filenames == saved.image_filenames and window.source_transforms == saved.source_transforms
                assert window.project_path == saved.project_path and window._project_dirty
            assert snapshot.read_bytes() == original_bytes
        finally:
            driver.stop()
            release.set()
            window._force_quit = True
            window.close()
            window.deleteLater()
            qapp.processEvents()
