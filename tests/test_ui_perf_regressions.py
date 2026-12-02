"""Regression tests for startup, source/output preview, and event-dispatch latency."""

import ast
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QSizeF
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from tests.test_control_channel import control_window  # noqa: F401


def test_output_thumbnail_resizes_before_tonemap(monkeypatch):
    import controllers.output_manager as output_manager
    from utils import image_utils

    seen_shapes = []
    real_to_display_uint8 = image_utils.to_display_uint8

    def spy_to_display_uint8(arr, *args, **kwargs):
        seen_shapes.append(arr.shape)
        return real_to_display_uint8(arr, *args, **kwargs)

    monkeypatch.setattr(image_utils, "to_display_uint8", spy_to_display_uint8)
    image = np.full((1200, 1600, 3), 32000, dtype=np.uint16)

    thumb = output_manager._thumbnail_bgr(image, 96)

    assert thumb.dtype == np.uint8
    assert thumb.shape == (72, 96, 3)
    assert seen_shapes
    assert all(max(shape[:2]) <= 96 for shape in seen_shapes)


def test_display_specific_fusion_result_uses_bounded_preview_and_serves_region(
    control_window, monkeypatch  # noqa: F811
):
    from controllers.output_manager import OutputRecord

    window = control_window
    manager = window.output_manager
    image = np.zeros((1400, 1800, 3), dtype=np.uint16)
    image[300:700, 400:900] = (0, 26000, 52000)

    record = OutputRecord.create(image, "fusion_big")
    window.fusion_results = [image]
    window.fusion_result = image
    manager._records = [record]
    window.output_list.addItem("fusion_big")
    window.output_list.setCurrentRow(0)

    view = window.lbl_result_img
    manager.display_specific_fusion_result(image)

    assert view._base_pixmap is not None
    assert max(view._base_pixmap.width(), view._base_pixmap.height()) <= 1024
    assert view._source_size == QSizeF(1800, 1400)
    assert view._source_key is not None and view._source_key[0] == "output"

    delivered = []
    orig_set_region = view.set_source_region

    def spy_region(pixmap, rect, *, source_key=None, request=None):
        delivered.append((source_key, request, pixmap, rect))
        return orig_set_region(pixmap, rect, source_key=source_key, request=request)

    monkeypatch.setattr(view, "set_source_region", spy_region)
    req = ("viewport", 1, (450, 350, 128, 128), (128, 128))
    manager._request_registration_region(view._source_key, req)

    app = QApplication.instance()
    deadline = time.monotonic() + 5.0
    while not delivered and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    worker = getattr(manager, "_registration_region_worker", None)
    if worker is not None:
        worker.request_cancel()
        worker.wait(1000)

    assert delivered, "Expected 1:1 zoomed region delivery for large fusion result"
    _k, completed_req, region_pix, rect = delivered[-1]
    assert completed_req == req
    assert rect == (450, 350, 128, 128)
    assert region_pix.width() == 128 and region_pix.height() == 128
    pixel = region_pix.toImage().pixelColor(64, 64)
    assert pixel.red() > pixel.green() > pixel.blue()


def test_large_non_source_frame_defers_thumbnail_and_sharpness_off_thread(
    control_window, monkeypatch  # noqa: F811
):
    import cv2
    from core.source_frames import PREVIEW_EDGE
    import core.source_previews as source_previews

    window = control_window
    frames = []
    for i, val in enumerate((40, 120, 200)):
        arr = np.zeros((900, 1100, 3), dtype=np.uint8)
        if i == 1:
            arr[::2, ::2] = val
        else:
            arr[:, :] = val
        frames.append(arr)

    main_thread_laplacian = []
    orig_laplacian = cv2.Laplacian

    def spy_laplacian(src, *args, **kwargs):
        if threading.current_thread() is threading.main_thread():
            main_thread_laplacian.append(src.shape)
        return orig_laplacian(src, *args, **kwargs)

    captured_workers = []
    orig_worker_cls = source_previews.SourcePreviewWorker

    class RecordingWorker(orig_worker_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_workers.append(self)

    monkeypatch.setattr(cv2, "Laplacian", spy_laplacian)
    monkeypatch.setattr(source_previews, "SourcePreviewWorker", RecordingWorker)

    window.raw_images = list(frames)
    window.image_filenames = ["a.tif", "b.tif", "c.tif"]
    assert window.transform_manager.reload_image_stack(initial_index=0)

    # Heavy (> 768 px) non-SourceFrame reload must skip main-thread sharpness work.
    assert main_thread_laplacian == []
    assert window.sharpness_curve.isHidden()
    assert captured_workers

    app = QApplication.instance()
    for worker in list(captured_workers):
        worker.wait(5000)
    app.processEvents()

    assert not window.sharpness_curve.isHidden()
    assert len(window.sharpness_curve._values) == 3
    assert window.sharpness_curve._values[1] > window.sharpness_curve._values[0]
    cache = window._bounded_source_previews
    assert len(cache) == 3
    for frame in frames:
        cached_frame, preview_768, score = cache[id(frame)]
        assert cached_frame is frame
        assert max(preview_768.shape[:2]) <= PREVIEW_EDGE
        assert isinstance(score, float)

    # Stale revision results from an earlier reload must not clobber newer cache entries.
    expected_score = cache[id(frames[0])][2]
    stale_worker = captured_workers[0]
    stale_req = stale_worker.request
    window.source_revision = getattr(window, "source_revision", 0) + 1
    stale_worker.bounded_results[0] = (frames[0], np.zeros((10, 10, 3), np.uint8), 9999.0)
    stale_worker.ready.emit(stale_req, 0, id(frames[0]), np.zeros((16, 16, 3), dtype=np.uint8))
    app.processEvents()
    assert window._bounded_source_previews[id(frames[0])][2] == expected_score


def test_source_pixmap_lru_retains_bounded_window(control_window):  # noqa: F811
    window = control_window
    frames = [np.full((400, 500, 3), i * 10, dtype=np.uint8) for i in range(16)]
    window.raw_images = frames
    window.image_filenames = [f"frame_{i:02d}.png" for i in range(16)]
    assert window.transform_manager.reload_image_stack(initial_index=0)

    for i in range(16):
        pix = window.get_or_create_source_pixmap(i)
        assert pix is not None and not pix.isNull()

    resident = [i for i, pix in enumerate(window.stack_images) if pix is not None]
    assert len(resident) == 12
    assert resident == list(range(4, 16))


def test_application_has_no_python_notify_and_activity_caches_identifiers(qapp):
    from core.app import OpenFocusApplication
    from ui.activity import _ActivityLogger

    assert "notify" not in OpenFocusApplication.__dict__

    root = QWidget()
    root.setObjectName("root")
    other = QWidget()
    other.setObjectName("other")
    btn = QPushButton(root)
    root.btn_ok = btn
    logger = _ActivityLogger(root)

    ident1 = logger._cached_identifier(btn)
    assert ident1 == "QWidget.btn_ok"
    assert btn in logger._identifier_cache
    assert logger._cached_identifier(btn) == "QWidget.btn_ok"

    # Re-parenting invalidates the cached tuple because parent reference changes.
    other.btn_moved = btn
    btn.setParent(other)
    ident2 = logger._cached_identifier(btn)
    assert ident2 == "QWidget.btn_moved"
    assert logger._identifier_cache[btn][0] is other

    root.deleteLater()
    other.deleteLater()


def _top_level_imported_names(path: str) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_main_and_menus_defer_heavy_imports():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main_imports = _top_level_imported_names(os.path.join(repo_root, "main.py"))
    menu_imports = _top_level_imported_names(os.path.join(repo_root, "ui", "menus.py"))

    for forbidden in ("cv2", "controllers.render_manager", "controllers.update_manager", "controllers.batch_manager"):
        assert forbidden not in main_imports
    assert "cv2" not in menu_imports

    code = (
        "import sys; "
        "import main; "
        "assert 'controllers.update_manager' not in sys.modules"
    )
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr + result.stdout
