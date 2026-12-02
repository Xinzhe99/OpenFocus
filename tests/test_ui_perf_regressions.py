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
    from PyQt6.QtCore import QCoreApplication, QEvent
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

    try:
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
    finally:
        logger.stop()
        for window in (root, other):
            window.deleteLater()
            QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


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


def test_output_region_worker_matches_watermark_macros_and_transparent_bgra(
    control_window, monkeypatch  # noqa: F811
):
    from types import SimpleNamespace
    from PIL import Image
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord
    from utils import watermark

    window = control_window
    manager = window.output_manager

    exif = Image.Exif()
    exif[0x0110] = "MacroTestCam"
    exif_bytes = exif.tobytes()

    image = np.zeros((1400, 1800, 4), dtype=np.uint8)
    # Top-left opaque colored patch, remaining pixels alpha=0 transparent
    image[100:500, 100:600] = (30, 160, 220, 255)

    cfg = watermark.WatermarkConfig(text="Cam {camera} #{value}", opacity=0.8, size_percent=4.0)
    monkeypatch.setattr(watermark, "export_cfg", lambda *args, **kwargs: cfg)

    window.image_source_exifs = [exif_bytes]
    ctx = SimpleNamespace(source_exif=exif_bytes, algorithm="openfocus_b", frames=[1, 2])
    record = OutputRecord.create(image, "transparent_wm", context=ctx)
    window.fusion_results = [image]
    window.fusion_result = image
    manager._records = [record]
    window.output_list.addItem("transparent_wm")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.setCurrentRow(0)

    view = window.lbl_result_img
    manager.display_specific_fusion_result(image)
    assert view._source_key is not None and view._source_key[0] == "output"

    captured_tiles = []
    orig_request = manager._request_registration_region
    delivered = []
    orig_set_region = view.set_source_region

    def spy_region(pixmap, rect, *, source_key=None, request=None):
        delivered.append((source_key, request, pixmap, rect))
        return orig_set_region(pixmap, rect, source_key=source_key, request=request)

    monkeypatch.setattr(view, "set_source_region", spy_region)
    req = ("viewport", 1, (0, 0, 700, 700), (700, 700))
    orig_request(view._source_key, req)

    # Intercept worker ready pixels directly for pixel-exact comparison with display_bgr_image.
    worker = manager._registration_region_worker
    worker.ready.connect(lambda _k, _r, pixels, rect: captured_tiles.append((pixels.copy(), rect)))

    app = QApplication.instance()
    deadline = time.monotonic() + 5.0
    while (not delivered or not captured_tiles) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    worker.request_cancel()
    worker.wait(1000)

    assert delivered and captured_tiles
    tile_bgr, tile_rect = captured_tiles[-1]
    assert tile_rect == (0, 0, 700, 700)

    expected_full = window.label_manager.display_bgr_image(
        "output", image, 0,
        output_id=record.output_id,
        scale_cfg=None,
        source_shape=image.shape,
        watermark_cfg=cfg,
        watermark_canvas=image.shape,
        annotations_baked=False,
    )
    expected_crop = expected_full[0:700, 0:700]
    np.testing.assert_array_equal(tile_bgr, expected_crop)


def test_bounded_source_previews_memory_is_strictly_capped(
    control_window, monkeypatch  # noqa: F811
):
    import core.source_previews as source_previews

    window = control_window
    captured_workers = []
    orig_worker_cls = source_previews.SourcePreviewWorker

    class RecordingWorker(orig_worker_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_workers.append(self)

    monkeypatch.setattr(source_previews, "SourcePreviewWorker", RecordingWorker)

    frames = [np.full((900, 1200, 3), i % 250, dtype=np.uint8) for i in range(48)]
    window.raw_images = list(frames)
    window.image_filenames = [f"m_{i:03d}.png" for i in range(48)]
    assert window.transform_manager.reload_image_stack(initial_index=0)

    app = QApplication.instance()
    for worker in list(captured_workers):
        worker.wait(10000)
    app.processEvents()

    assert len(window._bounded_source_previews) <= window._BOUNDED_SOURCE_PREVIEW_MAX_ENTRIES
    assert window._bounded_source_preview_bytes <= window._BOUNDED_SOURCE_PREVIEW_MAX_BYTES
    assert len(window._bounded_source_scores) == 48
    assert not window.sharpness_curve.isHidden()
    assert len(window.sharpness_curve._values) == 48


def test_in_place_mutated_ndarray_reload_invalidates_preview_and_sharpness(
    control_window, monkeypatch  # noqa: F811
):
    import core.source_previews as source_previews

    window = control_window
    captured_workers = []
    orig_worker_cls = source_previews.SourcePreviewWorker

    class RecordingWorker(orig_worker_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_workers.append(self)

    monkeypatch.setattr(source_previews, "SourcePreviewWorker", RecordingWorker)

    arr = np.full((960, 1280, 3), 29, dtype=np.uint8)
    window.raw_images = [arr]
    window.image_filenames = ["mut.tif"]
    assert window.transform_manager.reload_image_stack(initial_index=0)

    app = QApplication.instance()
    for worker in list(captured_workers):
        worker.wait(5000)
    app.processEvents()

    pix1 = window.get_or_create_source_pixmap(0)
    assert pix1.toImage().pixelColor(10, 10).red() == 29
    assert window.sharpness_curve._values == [0.0]
    rev_before = window.source_revision

    # Mutate the exact same NumPy array in place and reload.
    arr[:, :] = 88
    arr[::2, ::2] = 200
    captured_workers.clear()
    assert window.transform_manager.reload_image_stack(initial_index=0)
    assert window.source_revision > rev_before

    for worker in list(captured_workers):
        worker.wait(5000)
    app.processEvents()

    pix2 = window.get_or_create_source_pixmap(0)
    assert pix2.toImage().pixelColor(0, 0).red() >= 88
    assert window.sharpness_curve._values[0] > 50.0


def test_linear_dng_reload_enqueues_sharpness_even_with_existing_icons(
    control_window, monkeypatch  # noqa: F811
):
    import core.source_previews as source_previews
    from utils.linear_dng import LinearDNGMetadata

    window = control_window
    captured_workers = []
    orig_worker_cls = source_previews.SourcePreviewWorker

    class RecordingWorker(orig_worker_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured_workers.append(self)

    monkeypatch.setattr(source_previews, "SourcePreviewWorker", RecordingWorker)

    meta = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1.0, 1.0, 1.0),
        "Example", "Example Cam",
    )
    window.linear_dng_metadata = meta
    f1 = np.full((900, 1100, 3), 10000, dtype=np.uint16)
    f2 = np.zeros((900, 1100, 3), dtype=np.uint16)
    f2[::2, ::2] = 40000
    window.raw_images = [f1, f2]
    window.image_filenames = ["dng_1.dng", "dng_2.dng"]

    assert window.transform_manager.reload_image_stack(initial_index=0)
    # Thumbnails were built synchronously for Linear DNG, yet worker must still enqueue sharpness.
    assert not window.file_list.item(0).icon().isNull()
    assert captured_workers

    app = QApplication.instance()
    for worker in list(captured_workers):
        worker.wait(5000)
    app.processEvents()

    assert not window.sharpness_curve.isHidden()
    assert len(window.sharpness_curve._values) == 2
    assert window.sharpness_curve._values[1] > window.sharpness_curve._values[0] == 0.0


@pytest.fixture
def activity_window(qapp):
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QMainWindow

    window = QMainWindow()
    yield window
    logger = getattr(window, "_activity_logger", None)
    if logger is not None:
        logger.stop()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_activity_logs_nested_dialog_shortcut_and_menu_mnemonics(qapp, activity_window, monkeypatch):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtGui import QAction, QKeySequence
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDialog
    import ui.activity as activity

    events = []
    monkeypatch.setattr(activity, "log_action", lambda ev, **kw: events.append((ev, kw)))

    win = activity_window
    a_short = QAction("&Open", win)
    a_short.setShortcut("Ctrl+O")
    win.a_short = a_short

    def open_modal():
        dlg = QDialog(win)
        QTimer.singleShot(5, dlg.accept)
        dlg.exec()

    a_short.triggered.connect(open_modal)
    win.addAction(a_short)

    menubar = win.menuBar()
    menubar.setNativeMenuBar(False)
    menu = menubar.addMenu("&File")
    a_mnem = QAction("&TestAction", win)
    win.a_mnem = a_mnem
    menu.addAction(a_mnem)

    activity.install_activity_logging(win)
    win.show()
    qapp.processEvents()

    QTest.keyClick(win, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()
    assert [kw["control"] for ev, kw in events if ev == "ui.action"] == ["QMainWindow.a_short"]

    events.clear()
    menu.popup(win.mapToGlobal(win.rect().center()))
    try:
        qapp.processEvents()
        if QKeySequence.mnemonic(a_mnem.text()).isEmpty():
            # Qt disables automatic menu mnemonics on macOS by default.
            QTest.keyClick(menu, Qt.Key.Key_Down)
            QTest.keyClick(menu, Qt.Key.Key_Return)
        else:
            QTest.keyClick(menu, Qt.Key.Key_T)
        qapp.processEvents()
        assert [kw["control"] for ev, kw in events if ev == "ui.action"] == ["QMainWindow.a_mnem"]
    finally:
        menu.close()


def test_activity_logger_is_collected_with_menu_window(qapp, monkeypatch):
    import gc
    import weakref
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QAction
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMainWindow
    import ui.activity as activity

    errors = []
    events = []
    monkeypatch.setattr(sys, "excepthook", lambda _type, exc, _tb: errors.append(exc))
    monkeypatch.setattr(activity, "log_action", lambda ev, **kw: events.append((ev, kw)))

    def exercise_window():
        win = QMainWindow()
        menu = win.menuBar().addMenu("&File")
        win.open_action = QAction("&Open", win)
        win.open_action.setShortcut("Ctrl+O")
        menu.addAction(win.open_action)
        win.addAction(win.open_action)
        activity.install_activity_logging(win)
        win.show()
        qapp.processEvents()
        QTest.keyClick(win, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
        return weakref.ref(win), weakref.ref(win._activity_logger)

    window_ref, logger_ref = exercise_window()
    gc.collect()

    assert [kw["control"] for ev, kw in events if ev == "ui.action"] == ["QMainWindow.open_action"]
    assert not errors
    assert window_ref() is None
    assert logger_ref() is None


def test_clear_stack_releases_frames_and_scratch(control_window, tmp_path):  # noqa: F811
    import gc
    import weakref
    from pathlib import Path
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtTest import QTest
    from core.frame_storage import scratch_directory, store_frame

    window = control_window

    def drain_source_workers():
        deadline = time.monotonic() + 10.0
        while (getattr(window, "_source_preview_workers", None)
               or getattr(window, "_source_decode_workers", None)):
            assert time.monotonic() < deadline, "Source preview workers did not finish"
            QTest.qWait(10)
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    with scratch_directory(explicit_directory=tmp_path):
        arr = np.full((768, 1024, 3), 64, dtype=np.uint8)
        refs = []
        paths = []
        frames = []
        for _ in range(128):
            mapped = store_frame(arr, prefer_ram=False)
            refs.append(weakref.ref(mapped))
            paths.append(Path(mapped.filename))
            frames.append(mapped)

        window.raw_images = frames
        window.base_images = list(frames)
        window.image_filenames = [f"v_{i:03d}.png" for i in range(128)]
        assert window.transform_manager.reload_image_stack(initial_index=0)

        drain_source_workers()
        assert window._bounded_source_previews
        assert all(path.is_file() for path in paths)

        del frames, mapped
        window.source_manager.clear_image_stack()
        drain_source_workers()
        gc.collect()

        assert not getattr(window, "_bounded_source_previews", None)
        assert getattr(window, "_bounded_source_preview_bytes", 0) == 0
        assert not getattr(window, "_bounded_source_scores", None)
        assert not getattr(window, "_source_pixmap_lru", None)
        alive = sum(1 for r in refs if r() is not None)
        assert alive == 0, f"Expected all 128 cleared frames released, {alive} still alive"
        assert not any(path.exists() for path in paths)


def test_output_icc_preference_and_annotation_order(
    control_window, monkeypatch, tmp_path  # noqa: F811
):
    codec = pytest.importorskip("imagecodecs")
    from PIL import Image
    from core import color_management as color
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord
    from tests.test_fusion_color import _p3
    from utils.image_utils import pixmap_to_cv2
    from utils.label_model import Label
    from utils.validators import LabelConfig

    window = control_window
    manager = window.output_manager
    p3_profile = _p3()
    srgb_profile = codec.cms_profile("srgb")
    monkeypatch.setattr("core.display_profiles.display_profile_for", lambda _win: srgb_profile)

    image = np.full((1200, 1400, 3), (50, 93, 150), dtype=np.uint8)
    record = OutputRecord.create(image, "p3_labeled")
    record.icc_profile = p3_profile
    window.fusion_results = [image]
    window.fusion_result = image
    manager._records = [record]
    window.output_list.addItem("p3_labeled")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.setCurrentRow(0)

    # Configure a colored label on output target.
    cfg = LabelConfig()
    cfg.target = "output"
    cfg.enabled = True
    cfg.format = "LBL"
    cfg.font_color = (208, 57, 96)
    cfg.font_size = 46
    cfg.x_location = 20
    cfg.y_location = 80
    window.label_manager._labels.add(Label(config=cfg))

    view = window.lbl_result_img

    # (a) ICC disabled: 1:1 tile must NOT alter pixels via p3_profile.
    window.enable_ui_icc_preview = False
    manager.display_specific_fusion_result(image)
    captured = []
    req = ("viewport", 1, (0, 0, 300, 300), (300, 300))
    manager._request_registration_region(view._source_key, req)
    worker = manager._registration_region_worker
    worker.ready.connect(lambda _k, _r, pixels, rect: captured.append((pixels.copy(), rect)))

    from PyQt6 import sip
    app = QApplication.instance()
    deadline = time.monotonic() + 5.0
    while not captured and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    if not sip.isdeleted(worker):
        worker.request_cancel()
        worker.wait(1000)
    app.processEvents()

    assert captured
    tile_off, _ = captured[-1]
    expected_off = window.label_manager.display_bgr_image(
        "output", image, 0, output_id=record.output_id, source_shape=image.shape
    )[0:300, 0:300]
    np.testing.assert_array_equal(tile_off, expected_off)

    # (b) ICC enabled: save PNG via _write_record and reload with embedded ICC -> convert_bgr_for_display.
    # Both 1:1 SourceRegionWorker tile and <= 1024 px fitted preview must match saved+ICC-converted PNG
    # with 0 differing pixels across both colored label and background pixels.
    saved_path = tmp_path / "saved_p3.png"
    manager._write_record(record, str(saved_path), window.label_manager.snapshot())
    with Image.open(saved_path) as saved:
        embedded_icc = saved.info.get("icc_profile", b"")
        saved_bgr = np.asarray(saved.convert("RGB"), dtype=np.uint8)[..., ::-1]
    expected_saved_display = color.convert_bgr_for_display(saved_bgr, embedded_icc, srgb_profile)

    window.enable_ui_icc_preview = True
    manager.display_specific_fusion_result(image)
    app.processEvents()
    captured.clear()
    req2 = ("viewport", 2, (0, 0, 300, 300), (300, 300))
    manager._request_registration_region(view._source_key, req2)
    worker2 = manager._registration_region_worker
    worker2.ready.connect(lambda _k, _r, pixels, rect: captured.append((pixels.copy(), rect)))

    deadline = time.monotonic() + 5.0
    while not captured and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    if not sip.isdeleted(worker2):
        worker2.request_cancel()
        worker2.wait(1000)
    app.processEvents()

    assert captured
    tile_on, _ = captured[-1]
    np.testing.assert_array_equal(tile_on, expected_saved_display[0:300, 0:300])

    # Also verify <= 1024 px fitted preview (below region bypass cap) matches saved PNG pixel-for-pixel.
    small_img = np.full((480, 640, 3), (50, 93, 150), dtype=np.uint8)
    small_rec = OutputRecord.create(small_img, "small_p3")
    small_rec.icc_profile = p3_profile
    window.fusion_results = [small_img]
    window.fusion_result = small_img
    manager._records = [small_rec]
    window.output_list.clear()
    window.output_list.addItem("small_p3")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, small_rec)
    window.output_list.setCurrentRow(0)

    small_path = tmp_path / "small_p3.png"
    manager._write_record(small_rec, str(small_path), window.label_manager.snapshot())
    with Image.open(small_path) as saved_small:
        small_icc = saved_small.info.get("icc_profile", b"")
        small_bgr = np.asarray(saved_small.convert("RGB"), dtype=np.uint8)[..., ::-1]
    expected_small_display = color.convert_bgr_for_display(small_bgr, small_icc, srgb_profile)

    manager.display_specific_fusion_result(small_img)
    fit_bgr = pixmap_to_cv2(view._base_pixmap)
    np.testing.assert_array_equal(fit_bgr, expected_small_display)

    # (c) Transparent BGRA + colored label + P3 ICC keeps checkerboard un-ICC-converted and matches 1:1 == fit.
    bgra = np.zeros((1200, 1400, 4), dtype=np.uint8)
    bgra[80:200, 80:220] = (50, 93, 150, 255)
    bgra_rec = OutputRecord.create(bgra, "bgra_p3")
    bgra_rec.icc_profile = p3_profile
    window.fusion_results = [bgra]
    window.fusion_result = bgra
    manager._records = [bgra_rec]
    window.output_list.clear()
    window.output_list.addItem("bgra_p3")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, bgra_rec)
    window.output_list.setCurrentRow(0)

    manager.display_specific_fusion_result(bgra)
    app.processEvents()
    fit_bgra = pixmap_to_cv2(view._base_pixmap)
    from utils.image_utils import composite_transparent_for_display
    expected_fit_checker = composite_transparent_for_display(np.zeros(fit_bgra.shape[:2] + (4,), dtype=np.uint8))
    np.testing.assert_array_equal(fit_bgra[-60:, -120:], expected_fit_checker[-60:, -120:])
    expected_checker = composite_transparent_for_display(bgra)

    captured.clear()
    req3 = ("viewport", 3, (0, 0, 300, 300), (300, 300))
    manager._request_registration_region(view._source_key, req3)
    worker3 = manager._registration_region_worker
    worker3.ready.connect(lambda _k, _r, pixels, rect: captured.append((pixels.copy(), rect)))
    deadline = time.monotonic() + 5.0
    while not captured and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    if not sip.isdeleted(worker3):
        worker3.request_cancel()
        worker3.wait(1000)
    app.processEvents()
    assert captured
    tile_bgra, _ = captured[-1]
    # Transparent alpha=0 corner in 1:1 tile matches source-space checkerboard (never ICC-converted).
    np.testing.assert_array_equal(tile_bgra[240:300, 240:300], expected_checker[240:300, 240:300])


def test_activity_nested_dialog_inner_combo_preserves_outer_shortcut(qapp, activity_window, monkeypatch):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtGui import QAction
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QComboBox, QDialog, QVBoxLayout
    import ui.activity as activity

    events = []
    monkeypatch.setattr(activity, "log_action", lambda ev, **kw: events.append((ev, kw)))

    win = activity_window
    a_open = QAction("&Open", win)
    a_open.setShortcut("Ctrl+O")
    win.a_open = a_open

    def open_modal_with_combo():
        dlg = QDialog(win)
        dlg.combo = QComboBox(dlg)
        dlg.combo.addItems(["one", "two"])
        layout = QVBoxLayout(dlg)
        layout.addWidget(dlg.combo)
        dlg.show()
        dlg.combo.setFocus()
        QTimer.singleShot(5, lambda: (
            QTest.keyClick(dlg.combo, Qt.Key.Key_Down),
            QTimer.singleShot(5, dlg.accept),
        ))
        dlg.exec()

    a_open.triggered.connect(open_modal_with_combo)
    win.addAction(a_open)
    activity.install_activity_logging(win)
    win.show()
    qapp.processEvents()

    QTest.keyClick(win, Qt.Key.Key_O, Qt.KeyboardModifier.ControlModifier)
    qapp.processEvents()

    controls = [kw["control"] for ev, kw in events if ev == "ui.action"]
    assert any("combo" in c for c in controls), controls
    assert "QMainWindow.a_open" in controls, controls


def test_output_16bit_native_tile_and_bounded_fit_icc_annotation_parity(
    control_window, monkeypatch, tmp_path  # noqa: F811
):
    codec = pytest.importorskip("imagecodecs")
    import cv2
    from PyQt6 import sip
    from core import color_management as color
    from core.image_loader import _read_icc_profile
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord
    from tests.test_fusion_color import _p3
    from utils.image_utils import cv2_to_pixmap, pixmap_to_cv2, to_display_uint8
    from utils.label_model import Label
    from utils.validators import LabelConfig

    window = control_window
    manager = window.output_manager
    p3_profile = _p3()
    srgb_profile = codec.cms_profile("srgb")
    monkeypatch.setattr("core.display_profiles.display_profile_for", lambda _win: srgb_profile)

    h, w = 1200, 1500
    image = np.empty((h, w, 3), dtype=np.uint16)
    image[..., 0] = 13001
    image[..., 1] = 40000
    image[..., 2] = np.linspace(0, 65535, w, dtype=np.uint16)[None, :]

    record = OutputRecord.create(image, "u16_p3_labeled")
    record.icc_profile = p3_profile
    window.fusion_results = [image]
    window.fusion_result = image
    manager._records = [record]
    window.output_list.addItem("u16_p3_labeled")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.setCurrentRow(0)

    cfg = LabelConfig()
    cfg.target = "output"
    cfg.enabled = True
    cfg.format = "Profile QA"
    cfg.font_family = "Arial"
    cfg.font_size = 46
    cfg.font_color = (96, 57, 208)
    cfg.x_location = 610
    cfg.y_location = 600
    window.label_manager._labels.add(Label(config=cfg))

    saved_path = tmp_path / "u16_p3_qa.png"
    manager._write_record(record, str(saved_path), window.label_manager.snapshot())
    saved_u16 = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
    assert saved_u16 is not None and saved_u16.dtype == np.uint16
    embedded_icc = _read_icc_profile(str(saved_path))
    assert embedded_icc

    view = window.lbl_result_img
    app = QApplication.instance()

    def _fetch_tile(req):
        captured = []
        manager._request_registration_region(view._source_key, req)
        worker = manager._registration_region_worker
        worker.ready.connect(lambda _k, _r, pixels, rect: captured.append((pixels.copy(), rect)))
        deadline = time.monotonic() + 5.0
        while not captured and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if not sip.isdeleted(worker):
            worker.request_cancel()
            worker.wait(1000)
        app.processEvents()
        assert captured
        return captured[-1][0]

    # (a) ICC ON: 1:1 native-depth decorated+ICC tile matches 16-bit saved PNG + embedded ICC with 0 diff.
    window.enable_ui_icc_preview = True
    manager.display_specific_fusion_result(image)
    app.processEvents()
    roi_x, roi_y, roi_w, roi_h = 500, 480, 560, 240
    tile_on = _fetch_tile(("viewport", 1, (roi_x, roi_y, roi_w, roi_h), (roi_w, roi_h)))
    expected_on = color.convert_bgr_for_display(saved_u16, embedded_icc, srgb_profile)
    np.testing.assert_array_equal(
        tile_on, expected_on[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
    )

    # Bounded <= 1024 px fit preview also preserves 16-bit depth before annotation + ICC conversion.
    fit_on = pixmap_to_cv2(view._base_pixmap)
    fit_u16 = manager._bounded_result_preview(image, image, preserve_depth=True)
    assert fit_u16.dtype == np.uint16
    expected_fit_pix = cv2_to_pixmap(
        window.label_manager.display_bgr_image(
            "output", fit_u16, 0, output_id=record.output_id, source_shape=image.shape
        ),
        icc_profile=p3_profile,
        apply_icc=True,
        display_profile=srgb_profile,
    )
    np.testing.assert_array_equal(fit_on, pixmap_to_cv2(expected_fit_pix))

    # (b) ICC OFF: 1:1 tile draws label in native uint16 BEFORE single 8-bit display quantization -> 0 diff.
    window.enable_ui_icc_preview = False
    manager.display_specific_fusion_result(image)
    app.processEvents()
    tile_off = _fetch_tile(("viewport", 2, (roi_x, roi_y, roi_w, roi_h), (roi_w, roi_h)))
    expected_off = to_display_uint8(saved_u16)
    np.testing.assert_array_equal(
        tile_off, expected_off[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w]
    )

    # Cache isolation: preserve_depth=False keeps uint8 fast cache distinct from preserve_depth=True.
    fit_u8 = manager._bounded_result_preview(image, image, preserve_depth=False)
    assert fit_u8.dtype == np.uint8


def test_lazy_manager_peek_preserves_laziness_and_unbound_hosts(control_window):  # noqa: F811
    from types import SimpleNamespace
    import main

    window = control_window
    window._update_manager_instance = None
    window._batch_manager_instance = None

    assert main._peek_lazy_attr(window, "update_manager", "_update_manager_instance") is None
    assert main._peek_lazy_attr(window, "batch_manager", "_batch_manager_instance") is None
    assert window.__dict__.get("_update_manager_instance") is None
    assert window.__dict__.get("_batch_manager_instance") is None

    sentinel_u = object()
    sentinel_b = object()
    host = SimpleNamespace(update_manager=sentinel_u, batch_manager=sentinel_b)
    assert main._peek_lazy_attr(host, "update_manager", "_update_manager_instance") is sentinel_u
    assert main._peek_lazy_attr(host, "batch_manager", "_batch_manager_instance") is sentinel_b


def test_output_grayscale_16bit_tile_and_fit_annotation_parity(
    control_window, monkeypatch, tmp_path  # noqa: F811
):
    codec = pytest.importorskip("imagecodecs")
    import cv2
    from PyQt6 import sip
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord
    from tests.test_fusion_color import _p3
    from utils import scalebar, watermark
    from utils.image_utils import cv2_to_pixmap, pixmap_to_cv2, to_display_uint8
    from utils.label_model import Label
    from utils.validators import LabelConfig

    window = control_window
    manager = window.output_manager
    p3_profile = _p3()
    srgb_profile = codec.cms_profile("srgb")
    monkeypatch.setattr("core.display_profiles.display_profile_for", lambda _win: srgb_profile)

    h, w = 1200, 1500
    gray_u16 = np.broadcast_to(
        np.linspace(0, 65535, w, dtype=np.uint16)[None, :], (h, w)
    ).copy()

    record = OutputRecord.create(gray_u16, "u16_gray_labeled")
    record.icc_profile = p3_profile
    window.fusion_results = [gray_u16]
    window.fusion_result = gray_u16
    manager._records = [record]
    window.output_list.addItem("u16_gray_labeled")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.setCurrentRow(0)

    cfg = LabelConfig()
    cfg.target = "output"
    cfg.enabled = True
    cfg.format = "Profile QA"
    cfg.font_family = "Arial"
    cfg.font_size = 46
    cfg.font_color = (96, 57, 208)
    cfg.x_location = 610
    cfg.y_location = 600
    window.label_manager._labels.add(Label(config=cfg))

    saved_path = tmp_path / "u16_gray_qa.png"
    manager._write_record(record, str(saved_path), window.label_manager.snapshot())
    saved_u16 = cv2.imread(str(saved_path), cv2.IMREAD_UNCHANGED)
    assert saved_u16 is not None and saved_u16.ndim == 2 and saved_u16.dtype == np.uint16
    expected_u8 = to_display_uint8(saved_u16)

    view = window.lbl_result_img
    app = QApplication.instance()

    def _fetch_tile(req):
        captured = []
        manager._request_registration_region(view._source_key, req)
        worker = manager._registration_region_worker
        worker.ready.connect(lambda _k, _r, pixels, rect: captured.append((pixels.copy(), rect)))
        deadline = time.monotonic() + 5.0
        while not captured and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        if not sip.isdeleted(worker):
            worker.request_cancel()
            worker.wait(1000)
        app.processEvents()
        assert captured
        return captured[-1][0]

    roi_x, roi_y, roi_w, roi_h = 500, 480, 560, 240
    for idx, enabled in enumerate((False, True), start=1):
        window.enable_ui_icc_preview = enabled
        manager.display_specific_fusion_result(gray_u16)
        app.processEvents()

        # Fit preview matches 2D grayscale annotation downscaled cleanly.
        fit_u16 = manager._bounded_result_preview(gray_u16, gray_u16, preserve_depth=True)
        assert fit_u16.ndim == 2 and fit_u16.dtype == np.uint16
        expected_fit = pixmap_to_cv2(
            cv2_to_pixmap(
                window.label_manager.display_bgr_image(
                    "output", fit_u16, 0, output_id=record.output_id, source_shape=gray_u16.shape
                )
            )
        )
        np.testing.assert_array_equal(pixmap_to_cv2(view._base_pixmap), expected_fit)

        # 1:1 SourceRegionWorker tile keeps 2D grayscale luminance and matches saved uint16 PNG with 0 diff.
        tile = _fetch_tile(("viewport", idx, (roi_x, roi_y, roi_w, roi_h), (roi_w, roi_h)))
        assert tile.ndim == 2 and tile.dtype == np.uint8
        np.testing.assert_array_equal(tile, expected_u8[roi_y:roi_y + roi_h, roi_x:roi_x + roi_w])

    # Also verify scalebar + watermark on 2D uint16 grayscale output match _write_record with 0 diff.
    wm_cfg = watermark.WatermarkConfig(text="GRAY", opacity=0.7, size_percent=4.0)
    sc_cfg = {"px_um": 0.5, "position": "bottom-right", "color": "auto", "font_size": 0.0}
    monkeypatch.setattr(scalebar, "export_cfg", lambda *_a, **_kw: dict(sc_cfg))
    monkeypatch.setattr(watermark, "export_cfg", lambda *_a, **_kw: wm_cfg)

    window.enable_ui_icc_preview = True
    saved_full_path = tmp_path / "u16_gray_full.png"
    manager._write_record(record, str(saved_full_path), window.label_manager.snapshot())
    saved_full_u8 = to_display_uint8(cv2.imread(str(saved_full_path), cv2.IMREAD_UNCHANGED))
    assert saved_full_u8.ndim == 2

    manager.display_specific_fusion_result(gray_u16)
    app.processEvents()
    corner_x, corner_y, corner_w, corner_h = 900, 900, 600, 300
    corner_tile = _fetch_tile(
        ("viewport", 3, (corner_x, corner_y, corner_w, corner_h), (corner_w, corner_h))
    )
    assert corner_tile.ndim == 2 and corner_tile.dtype == np.uint8
    np.testing.assert_array_equal(
        corner_tile,
        saved_full_u8[corner_y:corner_y + corner_h, corner_x:corner_x + corner_w],
    )
