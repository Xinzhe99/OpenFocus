import json
import os
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent
from PyQt6.QtWidgets import QApplication

from tests._support import wait_until
from tests.test_control_channel import _destroy_main_window, _new_main_window


@pytest.fixture
def append_window(qapp, tmp_path, monkeypatch):
    from controllers import source_manager
    from core import resource_policy

    memory = resource_policy.ResourceSnapshot(available_ram=4 << 30, total_ram=8 << 30)
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: memory)
    dialogs = []
    monkeypatch.setattr(source_manager, "show_message_box", lambda *args: dialogs.append(args[1:]))
    monkeypatch.setattr(source_manager, "show_warning_box", lambda *args: dialogs.append(args[1:]))
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    window.set_language("en")
    window.ask_load_scale = False
    window.load_scale_default = 1.0
    try:
        yield window
        assert not dialogs
    finally:
        _destroy_main_window(qapp, window)


def _drop(window, paths, qapp):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    args = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier)
    enter = QDragEnterEvent(QPoint(10, 10), *args)
    QApplication.sendEvent(window, enter)
    assert enter.isAccepted()
    drop = QDropEvent(QPointF(10, 10), *args)
    QApplication.sendEvent(window, drop)
    assert drop.isAccepted()
    wait_until(lambda: getattr(window.source_manager, "_load_worker", None) is None, qapp=qapp)


def _spy_header_scans(monkeypatch, source_frames):
    scanned = []
    scan_source = source_frames.scan_source

    def scan(path, *args, **kwargs):
        if kwargs.get("header_only"):
            scanned.append(Path(path).name)
        return scan_source(path, *args, **kwargs)

    monkeypatch.setattr(source_frames, "scan_source", scan)
    return scanned


def _write_tiff(path):
    with tifffile.TiffWriter(path) as writer:
        for value in (27, 91):
            writer.write(np.full((48, 64), value, np.uint8), photometric="minisblack")


def test_qt_drop_deduplicates_sources_before_decode(append_window, qapp, tmp_path, monkeypatch):
    from core import source_frames

    window = append_window
    first = tmp_path / "first.png"
    container = tmp_path / "pages.tif"
    last = tmp_path / "last.png"
    alias = tmp_path / "alias.png"
    ignored = tmp_path / "notes.txt"
    corrupt = tmp_path / "corrupt.png"
    assert cv2.imwrite(str(first), np.zeros((48, 64, 3), np.uint8))
    last.write_bytes(first.read_bytes())
    os.link(first, alias)
    _write_tiff(container)
    ignored.touch()
    corrupt.write_bytes(b"bad image")

    scanned = _spy_header_scans(monkeypatch, source_frames)
    prepare = []
    ask_scale = window.source_manager._ask_load_scale

    def scale(**kwargs):
        prepare.append([Path(path).name for path in kwargs["paths"]])
        return ask_scale(**kwargs)

    monkeypatch.setattr(window.source_manager, "_ask_load_scale", scale)

    _drop(window, [first, alias, first], qapp)
    assert window.image_filenames == ["first.png"]
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 2"
    original = window.raw_images[0]

    _drop(window, [alias, last, ignored, container, corrupt, last, container], qapp)
    assert window.image_filenames == ["first.png", "last.png", "pages_page_001.tif", "pages_page_002.tif"]
    assert window.raw_images[0] is original
    assert window.raw_images[-2].page == 0
    assert window.raw_images[-1].page == 1
    assert list(map(Path, window.image_source_paths)) == [first, last, container, container]
    assert prepare == [["first.png"], ["last.png", "pages.tif", "corrupt.png"]]
    assert Counter(scanned) == Counter(["first.png", "last.png", "pages.tif", "corrupt.png"])
    notice = window.statusBar().currentMessage()
    assert "Skipped 1 dropped" in notice
    assert "Duplicate sources skipped: 3" in notice
    assert "1 unreadable file" in notice

    stack = window.raw_images
    revision = window.source_revision
    worker_generation = window.source_manager._load_generation
    equivalent = str(first.parent) + "/./" + first.name
    _drop(window, [equivalent, alias, container, ignored], qapp)
    assert window.raw_images is stack
    assert window.source_revision == revision
    assert window.source_manager._load_generation == worker_generation
    assert len(prepare) == 2 and len(scanned) == 4
    assert "Duplicate sources skipped: 3" in window.statusBar().currentMessage()
    assert "Skipped 1 dropped" in window.statusBar().currentMessage()

    _drop(window, [first, container], qapp)
    assert window.raw_images is stack
    assert window.source_manager._load_generation == worker_generation
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 2"


@pytest.mark.parametrize("crash_restore", [False, True])
def test_project_replays_explicit_duplicate_pages_then_append_skips_container(
        append_window, qapp, tmp_path, crash_restore):
    from utils.project_file import apply_project, save_project, validate_project

    window = append_window
    container = tmp_path / "container.tiff"
    _write_tiff(container)
    _drop(window, [container], qapp)
    project = tmp_path / "pages.ofproj"
    ok, error = save_project(window, str(project))
    assert ok, error
    state = json.loads(project.read_text(encoding="utf-8"))
    first, second = state["frame_order"]
    state["frame_order"] = [second, first, second]
    project.write_text(json.dumps(state), encoding="utf-8")

    if crash_restore:
        ok, error, state = validate_project(str(project))
        assert ok, error
        apply_project(window, state, crash_restore=True)
    else:
        window._load_project_path(str(project))
    wait_until(lambda: window.source_manager._load_worker is None, qapp=qapp)
    stack = window.raw_images
    assert [frame.page for frame in stack] == [1, 0, 1]
    assert list(map(Path, window.image_source_paths)) == [container] * 3

    window.source_manager.load_image_files_from_icon([str(container)])
    assert window.raw_images is stack
    assert window.source_manager._load_worker is None
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 1"


def test_folder_append_skips_existing_sources_and_keeps_natural_order(append_window, qapp, tmp_path, monkeypatch):
    from core import source_frames

    window = append_window
    folder = tmp_path / "append"
    folder.mkdir()
    first = tmp_path / "original.png"
    alias = folder / "alias.png"
    assert cv2.imwrite(str(first), np.zeros((48, 64, 3), np.uint8))
    os.link(first, alias)
    _drop(window, [first], qapp)
    original_stack = window.raw_images
    original_loader_images = window.image_loader.images
    revision = window.source_revision

    scans = _spy_header_scans(monkeypatch, source_frames)
    window.source_manager.load_image_stack(str(folder), append=True)
    wait_until(lambda: window.source_manager._load_worker is None, qapp=qapp)
    assert window.raw_images is original_stack
    assert window.image_loader.images is original_loader_images
    assert window.source_revision == revision
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 1"
    assert not scans

    for name in ("frame10.png", "frame2.png"):
        (folder / name).write_bytes(first.read_bytes())
    window.source_manager.load_image_stack(str(folder), append=True)
    wait_until(lambda: window.source_manager._load_worker is None, qapp=qapp)
    assert window.image_filenames == ["original.png", "frame2.png", "frame10.png"]
    assert window.raw_images[0] is original_stack[0]
    assert Counter(scans) == Counter(["frame2.png", "frame10.png"])
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 1"


def test_video_drop_reuses_existing_container_identity(append_window, qapp, tmp_path):
    window = append_window
    video = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    try:
        if not writer.isOpened():
            pytest.skip("MJPG encoder unavailable")
        for value in (60, 100):
            writer.write(np.full((48, 64, 3), value, np.uint8))
    finally:
        writer.release()

    _drop(window, [video], qapp)
    assert window.image_filenames == ["video_frame_0000.png", "video_frame_0001.png"]
    stack = window.raw_images
    worker_generation = window.source_manager._load_generation
    alias = tmp_path / "video-alias.avi"
    os.link(video, alias)
    _drop(window, [alias], qapp)
    assert window.raw_images is stack
    assert window.source_manager._load_generation == worker_generation
    assert window.statusBar().currentMessage() == "Duplicate sources skipped: 1"
