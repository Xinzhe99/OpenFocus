"""Consolidated mosaic placement, projection, photometric, HDR, seam, stitcher, and editor tests."""
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from dataclasses import FrozenInstanceError, replace
from io import BytesIO
from itertools import combinations
import math
import os
from pathlib import Path
import struct
import threading
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageCms
import pytest
import tifffile

from core import frame_storage, mosaic, mosaic_seam as seam
from core.frame_storage import ScratchSpaceError, frame_region, store_frame
from core.mosaic import (
    BlendSpec, MosaicFrame, OutputSpec, RenderSpec, auto_align, canvas_bounds,
    grid_transforms, make_frame, plan_mosaic, preview_mosaic, render_mosaic,
)
from core.mosaic_blend import blend_tiles, expanded_tile
from core.mosaic_control import MosaicControlPoint
from core.mosaic_hdr import HDRSpec, ResponseModel, fit_response, merge_hdr_tile
from core.mosaic_photo import (
    ICCPolicy, PhotoObservation, PhotometricModel, PhotometricSpec,
    UnsupportedICCConversionError, apply_photometric_tile, convert_icc_tile,
    linear_to_srgb, resolve_icc_policy, solve_photometric, srgb_eotf_lut, srgb_to_linear,
)
from core.mosaic_projection import (
    CameraSpec, LensSpec, PairObservation, ProjectionSpec, camera_rays,
    distort_points, fit_cameras, intrinsic_matrix, project, rotation_matrix,
    seed_cameras, source_coordinates, undistort_points, unproject,
)
from core.mosaic_seam import LowSample, SeamSpec, build_labels, label_weight
from core.registration import RegistrationCancelled
from tests._support import wait_until
from utils.image_utils import imwrite_auto, srgb_icc_profile
from ui.qt_image_utils import cv2_to_pixmap


@contextmanager
def _mosaic_dialog(qapp):
    from PyQt6.QtWidgets import QWidget
    from dialogs import mosaic as mosaic_dlg

    parent = QWidget()
    dialog = mosaic_dlg.MosaicDialog(parent)
    try:
        yield dialog, parent, mosaic_dlg
    finally:
        if dialog.worker is not None:
            dialog._cancel()
            wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
        dialog.close()
        dialog.deleteLater()
        parent.close()
        parent.deleteLater()
        qapp.processEvents()


def _placement(x=0, y=0):
    value = np.eye(3)
    value[:2, 2] = (x, y)
    return value


def _texture(height, width):
    y, x = np.indices((height, width))
    return np.stack(((x * 131 + y * 79 + 1001) % 40000 + 5000,
                     (x * 71 + y * 173 + 7003) % 40000 + 5000,
                     (x * 47 + y * 113 + 3001) % 40000 + 5000), axis=2).astype(np.uint16)


def _workspace_drop(qapp, target, urls):
    from PyQt6.QtCore import QMimeData, QPoint, QPointF, Qt
    from PyQt6.QtGui import QDragEnterEvent, QDropEvent

    mime = QMimeData()
    mime.setUrls(urls)
    enter = QDragEnterEvent(QPoint(5, 5), Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    qapp.sendEvent(target, enter)
    drop = QDropEvent(QPointF(5, 5), Qt.DropAction.CopyAction, mime,
                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    qapp.sendEvent(target, drop)
    return enter, drop


# ==================== Core Mosaic & Workspace ====================

def test_mosaic_uses_captured_storage_directory(monkeypatch, tmp_path):
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    monkeypatch.setattr(frame_storage, '_storage_directory', None)
    frame_storage.configure_storage_directory(first)
    usage = namedtuple('usage', 'total used free')
    monkeypatch.setattr(frame_storage.shutil, 'disk_usage',
                        lambda _p: (frame_storage.configure_storage_directory(second),
                                    usage(20 * 1024**3, 0, 2 * 1024**3))[1])
    output, _ = render_mosaic([make_frame('one', np.zeros((4, 4, 3), np.uint8))], [np.eye(3)])
    assert Path(output.filename).parent == first


def test_overlapping_and_unmatched_microscope_tiles():
    rng = np.random.default_rng(17)
    scene = rng.integers(0, 65536, (256, 420, 3), dtype=np.uint16)
    frames = [make_frame('left', scene[:, :280]), make_frame('right', scene[:, 140:])]
    alignment = auto_align(frames)
    assert alignment.connected == (True, True)
    assert alignment.transforms[1][0, 2] == pytest.approx(140, abs=1)
    assert alignment.transforms[1][1, 2] == pytest.approx(0, abs=1)
    output, origin = render_mosaic(frames, [_placement(), _placement(140)], tile_size=64)
    assert output.dtype == np.uint16 and output.shape == scene.shape and origin == (0, 0)
    np.testing.assert_allclose(output, scene, rtol=0, atol=1)

    flat = [make_frame('a', np.full((32, 48, 3), 100, np.uint8)),
            make_frame('b', np.full((32, 48, 3), 200, np.uint8))]
    assert auto_align(flat).connected == (True, False)
    flat_out, _ = render_mosaic(flat, [_placement(), _placement(48)], tile_size=32)
    assert flat_out.shape == (32, 96, 3) and np.all(flat_out[:, :48] == 100) and np.all(flat_out[:, 48:] == 200)


def test_mixed_depth_alpha_fractional_edges_and_streamed_tiff(tmp_path):
    first = np.full((20, 24, 4), (10, 20, 30, 255), np.uint8)
    second = np.full((20, 24, 4), (1000, 2000, 3000, 65535), np.uint16)
    output, _ = render_mosaic([make_frame('first', first), make_frame('second', second)], [_placement(), _placement(24)])
    assert output.dtype == np.uint16 and output.shape == (20, 48, 4)
    np.testing.assert_array_equal(output[5, 5], np.array([2570, 5140, 7710, 65535]))
    np.testing.assert_array_equal(output[5, 30], second[5, 6])
    path = tmp_path / '拼接.tif'
    assert imwrite_auto(path, output, exif=b'', stream_tiff=True)
    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), output)

    f1 = make_frame('f1', np.full((80, 96, 3), 10000, np.uint16))
    f2 = make_frame('f2', np.full((80, 96, 3), 40000, np.uint16))
    tx = [_placement(-0.75, -0.75), _placement(47.25, -0.75)]
    small, origin = render_mosaic([f1, f2], tx, tile_size=32)
    large, other_origin = render_mosaic([f1, f2], tx, tile_size=128)
    assert origin == other_origin == (-1, -1) and small.dtype == np.uint16
    np.testing.assert_array_equal(small, large)
    assert small[-1, -1, 0] == 40000 and small[-1, 10, 0] == 10000
    overlap = small[40, 50:95, 0]
    assert np.all(np.diff(overlap.astype(np.int32)) >= 0) and np.any((overlap > 10000) & (overlap < 40000))


def test_render_and_streamed_export_cancellation_and_strip_memory(tmp_path, monkeypatch):
    from core import resource_policy
    from utils import image_utils

    steps = []
    with pytest.raises(RegistrationCancelled):
        render_mosaic([make_frame('frame', np.full((96, 96, 3), 125, np.uint8))], [np.eye(3)], tile_size=32,
                      should_cancel=lambda: len(steps) > 1, progress=lambda d, t: steps.append((d, t)))
    assert steps == [(0, 9), (1, 9)]

    image = np.arange(9 * 20 * 4, dtype=np.uint16).reshape(9, 20, 4)
    requested = []
    monkeypatch.setattr(image_utils, '_TIFF_STRIP_TARGET_BYTES', 256)
    monkeypatch.setattr(resource_policy, 'require_memory', requested.append)
    export_dir = tmp_path / 'export'
    export_dir.mkdir()
    path = export_dir / 'strips.tif'
    assert imwrite_auto(path, image, exif=b'', stream_tiff=True)
    assert requested and max(requested) < image.nbytes * 4
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].rowsperstrip == 1
    np.testing.assert_array_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED), image)

    existing = export_dir / 'existing.tif'
    existing.write_bytes(b'previous')
    calls = 0
    def cancel():
        nonlocal calls
        calls += 1
        return calls >= 2
    with pytest.raises(RegistrationCancelled):
        imwrite_auto(existing, np.zeros((200, 20, 3), dtype=np.uint16), exif=b'', stream_tiff=True, should_cancel=cancel)
    assert existing.read_bytes() == b'previous'
    assert set(export_dir.iterdir()) == {path, existing}


def test_workspace_placement_opacity_grid_selection_and_manual_transform(qapp):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtTest import QTest

    with _mosaic_dialog(qapp) as (dialog, _, _):
        frames = [make_frame(str(i), np.full((32, 40, 3), 50 + i * 40, np.uint8)) for i in range(4)]
        dialog._append_frames(frames[:2])
        dialog.list.setCurrentRow(1)
        dialog.x_spin.setValue(55)
        dialog.y_spin.setValue(-7)
        dialog.opacity.setValue(40)
        assert (dialog._current_transforms()[1][0, 2], dialog._current_transforms()[1][1, 2]) == (55, -7)
        assert dialog.items[1].opacity() == pytest.approx(0.4) and dialog.save.isEnabled() and dialog.auto.isEnabled()

        dialog._append_frames(frames[2:])
        dialog.list.setCurrentRow(1)
        dialog.x_spin.setValue(123)
        dialog.grid_rows.setValue(2)
        dialog.grid_order.setCurrentIndex(dialog.grid_order.findData('bycolumn'))
        dialog.grid_direction.setCurrentIndex(dialog.grid_direction.findData('zigzag'))
        dialog.grid_corner.setCurrentIndex(dialog.grid_corner.findData('bottomright'))
        dialog.grid_overlap.setValue(25)
        assert dialog._current_transforms()[1][0, 2] == 123
        dialog.grid_apply.click()
        assert [tuple(m[:2, 2]) for m in dialog._current_transforms()] == [(30, 24), (30, 0), (0, 0), (0, 24)]
        assert dialog.items[1].opacity() == pytest.approx(0.4)
        dialog.list.setCurrentRow(1)
        dialog.x_spin.setValue(91)
        dialog._append_frames([make_frame('extra', np.zeros((32, 40, 3), np.uint8))])
        assert not dialog.grid_apply.isEnabled() and dialog._current_transforms()[1][0, 2] == 91
        assert dialog.items[1].opacity() == pytest.approx(0.4)
        dialog.list.setCurrentRow(4)
        dialog._remove_selected()
        assert dialog.grid_apply.isEnabled() and dialog._current_transforms()[1][0, 2] == 91
        assert dialog.items[1].opacity() == pytest.approx(0.4)

        dialog.scene.clearSelection()
        assert dialog.list.currentRow() == -1 and not dialog.remove.isEnabled() and not dialog.x_spin.isEnabled()
        QTest.keyClick(dialog.canvas.viewport(), Qt.Key.Key_Delete)
        assert len(dialog.frames) == 4
        dialog.items[0].setSelected(True)
        assert dialog.list.currentRow() == 0
        QTest.keyClick(dialog.canvas.viewport(), Qt.Key.Key_Delete)
        assert [frame.name for frame in dialog.frames] == ['1', '2', '3']
        for row in reversed(range(dialog.list.count())):
            dialog.list.setCurrentRow(row)
            QTest.keyClick(dialog.list, Qt.Key.Key_Delete)
        assert not dialog.frames and not dialog.save.isEnabled()

    with _mosaic_dialog(qapp) as (dialog, _, _):
        dialog._append_frames([make_frame('one', np.full((80, 96, 3), 100, np.uint16))])
        dialog.list.setCurrentRow(0)
        dialog.items[0].setPos(QPointF(31, -14))
        dialog.scale_spin.setValue(103.5)
        dialog.rotation_spin.setValue(1.25)
        matrix = dialog._current_transforms()[0]
        np.testing.assert_allclose(matrix[:2, 2], (31, -14))
        assert np.hypot(*matrix[:2, 0]) == pytest.approx(1.035)
        assert np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])) == pytest.approx(1.25)
        output, _ = render_mosaic(dialog.frames, dialog._current_transforms())
        assert output.dtype == np.uint16 and output.shape[1] > 96 and np.max(output) == 100


def test_workspace_imports_all_tiff_pages(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from ui.file_dialogs import FileDialog

    source = tmp_path / '多页.tif'
    with tifffile.TiffWriter(source) as writer:
        writer.write(np.full((12, 16, 3), 20, np.uint8), photometric='rgb')
        writer.write(np.full((12, 16, 3), 180, np.uint8), photometric='rgb')
    monkeypatch.setattr(FileDialog, 'getOpenFileNames', lambda *_a, **_kw: ([str(source)], ''))
    errors = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a, **_kw: errors.append(a))
    with _mosaic_dialog(qapp) as (dialog, _, _):
        dialog._add_files()
        wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
        assert not errors and len(dialog.frames) == 2
        for frame, value in zip(dialog.frames, (20, 180)):
            np.testing.assert_array_equal(frame.image, np.full((12, 16, 3), value, np.uint8))


@pytest.mark.parametrize('order,direction,corner,cells', [
    ('byrow', 'unidirectional', 'topleft', [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]),
    ('byrow', 'zigzag', 'topright', [(0, 2), (0, 1), (0, 0), (1, 0), (1, 1), (1, 2)]),
    ('byrow', 'zigzag', 'bottomleft', [(1, 0), (1, 1), (1, 2), (0, 2), (0, 1), (0, 0)]),
    ('byrow', 'unidirectional', 'bottomright', [(1, 2), (1, 1), (1, 0), (0, 2), (0, 1), (0, 0)]),
    ('bycolumn', 'unidirectional', 'topleft', [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]),
    ('bycolumn', 'zigzag', 'topright', [(0, 2), (1, 2), (1, 1), (0, 1), (0, 0), (1, 0)]),
    ('bycolumn', 'unidirectional', 'bottomleft', [(1, 0), (0, 0), (1, 1), (0, 1), (1, 2), (0, 2)]),
    ('bycolumn', 'zigzag', 'bottomright', [(1, 2), (0, 2), (0, 1), (1, 1), (1, 0), (0, 0)]),
])
def test_capture_grid_renders_in_declared_order(order, direction, corner, cells):
    frames = [make_frame(str(i), np.full((8, 10, 3), i + 1, np.uint8)) for i in range(6)]
    transforms = grid_transforms(frames, 2, 3, order=order, direction=direction, start_corner=corner, overlap_pct=0)
    output, origin = render_mosaic(frames, transforms, feather=0)
    assert output.shape == (16, 30, 3) and origin == (0, 0)
    for index, (row, col) in enumerate(cells):
        assert np.all(output[row * 8:(row + 1) * 8, col * 10:(col + 1) * 10] == index + 1)


def test_capture_grid_uses_actual_mixed_dimensions():
    frames = [make_frame(str(i), np.zeros((h, w, 3), np.uint8))
              for i, (h, w) in enumerate([(20, 40), (30, 60), (50, 80), (40, 30)])]
    transforms = grid_transforms(frames, 2, 2, overlap_pct=25)
    assert [(m[0, 2], m[1, 2]) for m in transforms] == [(0, 0), (60, 0), (0, 22.5), (60, 22.5)]
    assert canvas_bounds(frames, transforms) == (0, 0, 120, 73)
    with pytest.raises(ValueError):
        grid_transforms(frames, 2, 3)


@pytest.mark.parametrize('target', ['list', 'canvas'])
def test_workspace_viewport_import_is_async_sorted_and_deduplicated(qapp, tmp_path, monkeypatch, target):
    from PyQt6.QtCore import QUrl
    from PyQt6.QtWidgets import QMessageBox

    folder = tmp_path / 'tiles'
    folder.mkdir()
    for name, value in [('img10.png', 100), ('img2.png', 20)]:
        assert imwrite_auto(str(folder / name), np.full((12, 16, 3), value, np.uint8))
    (folder / 'notes.txt').write_text('skip this')
    gui_thread, threads, errors = threading.get_ident(), [], []
    orig_make = mosaic.make_frame
    monkeypatch.setattr('dialogs.mosaic.make_frame', lambda *a, **kw: (threads.append(threading.get_ident()), orig_make(*a, **kw))[1])
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: errors.append(a))

    with _mosaic_dialog(qapp) as (dialog, _, _):
        urls = [QUrl.fromLocalFile(str(folder)), QUrl.fromLocalFile(str(folder / 'img2.png'))]
        enter, drop = _workspace_drop(qapp, getattr(dialog, target).viewport(), urls)
        assert enter.isAccepted() and drop.isAccepted()
        wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
        assert not errors and [f.name for f in dialog.frames] == ['img2.png', 'img10.png']
        assert threads and all(t != gui_thread for t in threads)
        _workspace_drop(qapp, getattr(dialog, target).viewport(), urls)
        wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
        assert len(dialog.frames) == 2
        enter, drop = _workspace_drop(qapp, getattr(dialog, target).viewport(), [QUrl('https://example.com/image.png')])
        assert not enter.isAccepted() and not drop.isAccepted() and dialog.worker is None


def test_busy_workspace_freezes_inputs_and_cancel_preserves_positions(qapp, tmp_path):
    from PyQt6.QtCore import QUrl

    release = threading.Event()
    with _mosaic_dialog(qapp) as (dialog, _, _):
        try:
            dialog._append_frames([make_frame('one', np.zeros((20, 40, 3), np.uint8)),
                                   make_frame('two', np.zeros((20, 40, 3), np.uint8))])
            dialog.list.setCurrentRow(1)
            dialog.x_spin.setValue(71)
            before = dialog._current_transforms()
            dialog._run(lambda c, p: (release.wait(5), [make_frame('late', np.zeros((20, 40, 3), np.uint8))])[1],
                        '', dialog._append_frames)
            worker = dialog.worker
            dialog._remove_selected()
            dialog._apply_grid()
            dialog._import_paths([str(tmp_path)])
            dialog.x_spin.setValue(100)
            enter, drop = _workspace_drop(qapp, dialog.canvas.viewport(), [QUrl.fromLocalFile(str(tmp_path))])
            assert not enter.isAccepted() and not drop.isAccepted() and dialog.worker is worker
            assert len(dialog.frames) == 2 and not dialog.grid_apply.isEnabled() and not dialog.save.isEnabled()
            dialog._cancel()
            release.set()
            wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
            assert len(dialog.frames) == 2 and dialog.x_spin.value() == 71
            for current, previous in zip(dialog._current_transforms(), before):
                np.testing.assert_array_equal(current, previous)
        finally:
            release.set()


def test_low_contrast_microscope_texture_and_global_alignment_and_cancel():
    rng = np.random.default_rng(771)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (700, 1200)).astype(np.float32), (0, 0), 1.2)
    scene = np.uint8(np.clip(110 + texture * 35, 0, 255))
    a, b = 1.035 * np.cos(0.025), 1.035 * np.sin(0.025)
    expected = np.array([[a, -b, 380], [b, a, -12], [0, 0, 1.]])
    second = cv2.warpAffine(scene, np.linalg.inv(expected)[:2], (760, 640))
    alignment = auto_align([make_frame('anchor', scene[:, :800]), make_frame('magnified', second)])
    assert alignment.connected == (True, True)
    corners = np.array([[0, 0, 1], [759, 0, 1], [0, 639, 1], [759, 639, 1]]).T
    np.testing.assert_allclose(alignment.transforms[1] @ corners, expected @ corners, atol=1.5)
    assert np.hypot(*alignment.transforms[1][:2, 0]) == pytest.approx(1.035, abs=0.002)

    frame = make_frame('one', np.zeros((80, 96, 3), np.uint8))
    original = [_placement(), _placement(50)]
    before = [m.copy() for m in original]
    points = tuple(MosaicControlPoint(0, 1, (x + 50, y), (x, y))
                   for x, y in ((10, 10), (30, 10), (10, 50), (30, 50)))
    with pytest.raises(RegistrationCancelled):
        auto_align([frame, frame], original, control_points=points, detect_features=False, should_cancel=lambda: True)
    for exp, act in zip(before, original):
        np.testing.assert_array_equal(act, exp)


def test_global_registration_loop_grid_and_camera_overlap_pairs(monkeypatch):
    rng = np.random.default_rng(521)
    frames = [make_frame(str(i), np.zeros((400, 500, 3), np.uint8)) for i in range(4)]
    expected = [_placement(120 * i, 30 * i) for i in range(3)]
    edges = {}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        src = rng.uniform((40, 40), (350, 300), (100, 2))
        tgt = mosaic._project(np.linalg.inv(expected[i]) @ expected[j], src) + rng.normal(0, 0.1, src.shape)
        tgt[:5] += (25, -30)
        edges[i, j] = mosaic._ControlPoints(src, tgt)
    with monkeypatch.context() as m:
        m.setattr(mosaic, '_features', lambda *_: None)
        m.setattr(mosaic, '_pair_match', lambda f1, f2, *_: edges.get((int(f1.name), int(f2.name))))
        placements = mosaic.initial_transforms(frames)
        placements[0][:2, 2], placements[3][:2, 2] = (23, -17), (-100, 72)
        res = auto_align(frames, placements)
        assert res.connected == (True, True, True, False)
        np.testing.assert_array_equal(res.transforms[0], placements[0])
        np.testing.assert_array_equal(res.transforms[3], placements[3])
        for node in (1, 2):
            np.testing.assert_allclose(res.transforms[node], placements[0] @ expected[node], atol=0.2)
        assert max(m_item[3] for m_item in res.matches) < 0.3 and {(i, j) for i, j, *_ in res.matches} == set(edges)

    grid_frames = [make_frame(str(i), np.zeros((128, 160, 3), np.uint8)) for i in range(8)]
    g_place = grid_transforms(grid_frames, 1, len(grid_frames))
    src_pts = np.array([(x, y) for x in (5, 15, 25) for y in (10, 30, 50, 70)])
    calls = []
    def grid_match(f1, f2, *_):
        i, j = int(f1.name), int(f2.name)
        calls.append((i, j))
        return mosaic._ControlPoints(src_pts, src_pts + (128, 0)) if j == i + 1 else None
    with monkeypatch.context() as m:
        m.setattr(mosaic, '_features', lambda *_: None)
        m.setattr(mosaic, '_pair_match', grid_match)
        res = auto_align(grid_frames, g_place)
        assert calls == [(i, i + 1) for i in range(7)] and all(res.connected)
        np.testing.assert_allclose(res.transforms, g_place, atol=1e-9)
        calls.clear()
        auto_align(grid_frames, g_place, use_placements=False)
        assert calls == list(combinations(range(8), 2))

    cam_frames = [make_frame(str(i), np.zeros((120, 160, 3), np.uint8)) for i in range(9)]
    cameras = [CameraSpec(160, 120, yaw=40 * i) for i in range(9)]
    calls.clear()
    monkeypatch.setattr(mosaic, '_features', lambda *_: None)
    monkeypatch.setattr(mosaic, '_pair_match', lambda f1, f2, *_: (calls.append((int(f1.name), int(f2.name))), mosaic._ControlPoints(src_pts, src_pts))[1])
    monkeypatch.setattr(mosaic, '_fit_camera_points', lambda cams, *_: (cams, SimpleNamespace(pairs=(), connected=(True,) * len(cams))))
    auto_align(cam_frames, cameras=cameras)
    assert set(calls) == {(i, i + 1) for i in range(8)} | {(0, 8)} and len(calls) == 9


def test_workspace_uses_only_explicit_planar_placements(qapp, monkeypatch):
    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        calls = []

        def run_alignment(operation, status, success, *, telemetry_feature):
            assert telemetry_feature == 'stitch'
            operation(None, None)

        with monkeypatch.context() as m:
            m.setattr(dialog, '_run', run_alignment)
            m.setattr(dlg_mod, 'auto_align', lambda *_, **kw: calls.append(kw))
            frames = [make_frame(str(i), np.zeros((32, 40, 3), np.uint8)) for i in range(4)]
            dialog._append_frames(frames[:3])
            dialog._auto_align()
            dialog.grid_rows.setValue(1)
            dialog.grid_cols.setValue(3)
            dialog._apply_grid()
            dialog._auto_align()
            dialog._append_frames(frames[3:])
            dialog._auto_align()
            assert [o['use_placements'] for o in calls] == [False, True, False]


def test_suffixless_mosaic_name_uses_the_selected_filter(qapp, tmp_path, monkeypatch):
    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        monkeypatch.setattr(dlg_mod, 'image_save_filter', lambda _f: 'TIFF image (*.tif *.tiff)')
        monkeypatch.setattr(dlg_mod, 'remember_image_save', lambda *_a: None)
        monkeypatch.setattr(dlg_mod.FileDialog, 'getSaveFileName', lambda *_a: (str(tmp_path / 'out'), 'PNG image (*.png)'))
        started, written = [], []
        dialog._append_frames([make_frame('a', np.zeros((20, 40, 3), np.uint8))])

        def capture_export(operation, status, success, *, telemetry_feature):
            assert telemetry_feature == 'stitch'
            started.append(operation)

        monkeypatch.setattr(dialog, '_run', capture_export)
        dialog._save()
        assert len(started) == 1
        monkeypatch.setattr(dlg_mod, 'imwrite_auto', lambda p, *a, **kw: written.append((p, kw)) or True)
        monkeypatch.setattr(dlg_mod, 'require_memory', lambda *_: None)
        started[0](lambda: False, lambda *_: None)
        assert written[0][0] == str(tmp_path / 'out.png') and written[0][1]['stream_tiff'] is False


def test_preview_collection_budget():
    from dialogs.mosaic import _preview_budget
    assert _preview_budget([(1024, 1024)] * 1000) == (3145728000, 4194304000, 64 * 1024 * 1024 + 16 * 2048, 4 * 1024 * 1024)
    assert _preview_budget([(10, 20)])[0] == 600


def test_append_pixmap_failure_preserves_existing_state(qapp, monkeypatch):
    from PyQt6.QtGui import QPixmap

    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        first = make_frame('first', np.zeros((8, 8, 3), np.uint8))
        dialog._append_frames([first])
        old_item, revision = dialog.items[0], dialog._revision
        with monkeypatch.context() as patches:
            patches.setattr(dlg_mod, 'cv2_to_pixmap', lambda _: QPixmap())
            with pytest.raises(MemoryError):
                dialog._append_frames([make_frame('next', np.zeros((8, 8, 3), np.uint8))])
            assert dialog.frames == [first] and dialog.items[0] is old_item and dialog._revision == revision
            dialog._rebuild()
        assert dialog.items[0].pixmap().isNull() is False


def test_large_manual_canvas_coordinates_preserve_native_pixels():
    image = np.arange(48 * 70 * 3, dtype=np.uint16).reshape(48, 70, 3)
    output, origin = render_mosaic([make_frame('far from origin', image)], [_placement(1000000000, -1000000000)], tile_size=32)
    assert origin == (1000000000, -1000000000)
    np.testing.assert_array_equal(output, image)


def test_committed_export_worker_survives_late_cancel(qapp, monkeypatch):
    from dialogs import mosaic as dlg_mod

    monkeypatch.setattr(dlg_mod, 'heavy_job', lambda *_: nullcontext())
    results, cancelled = [], []
    worker = dlg_mod._Worker(lambda c, p: None)
    worker.operation = lambda c, p: (worker.cancel(), dlg_mod._ExportResult('plan', 'saved.png'))[1]
    worker.result.connect(results.append)
    worker.cancelled.connect(lambda: cancelled.append(True))
    worker.run()
    assert results == [dlg_mod._ExportResult('plan', 'saved.png')] and not cancelled
    results.clear()
    worker.operation = lambda *_: 'preview'
    worker.run()
    assert not results and cancelled == [True]


def test_add_outputs_uses_each_record_exif_snapshot(qapp, monkeypatch):
    from PIL import TiffImagePlugin
    from PyQt6.QtWidgets import QDialog, QListWidget

    records = []
    for denom in (50, 100):
        exif = Image.Exif()
        exif[33434] = TiffImagePlugin.IFDRational(1, denom)
        records.append(SimpleNamespace(label=str(denom), image=np.zeros((8, 8, 3), np.uint8),
                                       context=SimpleNamespace(icc_profile=b''), icc_profile=b'',
                                       source_exif=exif.tobytes(), source_paths=(),
                                       export_path='missing.png', annotations_baked=True))
    with _mosaic_dialog(qapp) as (dialog, parent, dlg_mod):
        parent.output_list = SimpleNamespace(count=lambda: len(records))
        parent.output_manager = SimpleNamespace(record_for_row=lambda row: records[row])
        captured = []
        with monkeypatch.context() as m:
            m.setattr(QDialog, 'exec', lambda p: (p.findChild(QListWidget).selectAll(), QDialog.DialogCode.Accepted)[1])
            m.setattr(dlg_mod, '_source_exif', lambda *_: pytest.fail('read export file'))
            m.setattr(dialog, '_run', lambda op, *a: captured.append(op))
            dialog._add_outputs()
            frames, _ = captured[0](lambda: False, lambda *_: None)
            assert [f.exif for f in frames] == [r.source_exif for r in records]
            assert [f.exposure_time for f in frames] == pytest.approx([.02, .01])


@pytest.mark.parametrize('committed', [False, True])
def test_queued_result_respects_committed_export(qapp, monkeypatch, committed):
    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        monkeypatch.setattr(dlg_mod, 'heavy_job', lambda *_: nullcontext())
        delivered = []
        value = dlg_mod._ExportResult('plan', 'saved.png') if committed else 'preview'
        dialog._run(lambda *_: value, 'working', delivered.append)
        assert dialog.worker.wait(5000)
        dialog._cancel()
        qapp.processEvents()
        assert delivered == ([value] if committed else [])


def test_real_export_committed_before_cancel_reports_success(qapp, tmp_path, monkeypatch):
    from utils import feature_telemetry

    path = tmp_path / 'saved.png'
    results, cancelled, events = [], [], []
    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        monkeypatch.setattr(dlg_mod, 'heavy_job', lambda *_: nullcontext())
        monkeypatch.setattr(dlg_mod, 'remember_image_save', lambda *_: None)
        monkeypatch.setattr(dlg_mod.FileDialog, 'getSaveFileName', lambda *_: (str(path), 'PNG image (*.png)'))
        monkeypatch.setattr(feature_telemetry, 'is_feature_telemetry_enabled', lambda: True)
        monkeypatch.setattr(feature_telemetry, 'record_feature_event', lambda **event: events.append(event))
        dialog._append_frames([make_frame('source', np.full((8, 8, 3), 100, np.uint8))])
        monkeypatch.setattr(dlg_mod._Worker, 'start', lambda self: None)
        dialog._save()
        worker = dialog.worker
        assert worker is not None
        writer = dlg_mod.imwrite_auto

        def write_then_cancel(*args, **kwargs):
            success = writer(*args, **kwargs)
            worker.cancel()
            return success

        monkeypatch.setattr(dlg_mod, 'imwrite_auto', write_then_cancel)
        worker.result.connect(results.append)
        worker.cancelled.connect(lambda: cancelled.append(True))
        worker.run()
        worker.finished.emit()
        np.testing.assert_array_equal(cv2.imread(str(path)), np.full((8, 8, 3), 100, np.uint8))
        assert not cancelled and len(results) == 1
        assert str(path) in dialog.status.text()
        assert [(event['feature'], event['outcome'], event['source']) for event in events] == [
            ('stitch', 'success', 'gui'),
        ]


# ==================== Pipeline Workflows ====================

def test_manual_control_points_change_the_rendered_mosaic_and_preserve_anchor():
    scene = _texture(80, 144)
    frames = [make_frame('a', scene[:, :96]), make_frame('b', scene[:, 48:])]
    starting = [_placement(-13, 19), _placement(85, 31)]
    points = tuple(MosaicControlPoint(0, 1, pt, (pt[0] - 48, pt[1])) for pt in ((56, 10), (80, 10), (56, 60), (80, 60)))
    fit = auto_align(frames, starting, control_points=points, detect_features=False)
    assert fit.qa.connected == (True, True) and fit.qa.residual_p95 < .5
    np.testing.assert_array_equal(fit.transforms[0], starting[0])
    np.testing.assert_allclose(fit.transforms[1][:2, 2], (35, 19), atol=1e-7)
    plan = plan_mosaic(frames, fit.transforms, alignment=fit,
                       spec=RenderSpec(seam=SeamSpec(precision=4, band=8), blend=BlendSpec(levels=3)))
    output, origin = render_mosaic(frames, fit.transforms, plan=plan, tile_size=32)
    assert origin == (-13, 19) and plan.control_points == points and plan.qa.connected == (True, True)
    np.testing.assert_array_equal(output[:, :, :3], scene)
    disc = auto_align(frames, fit.transforms, control_points=(), detect_features=False)
    assert disc.qa.connected == (True, False) and disc.control_points == ()
    for b_mat, a_mat in zip(fit.transforms, disc.transforms):
        np.testing.assert_array_equal(b_mat, a_mat)


def test_crop_excludes_a_source_and_keeps_three_tile_sizes_identical():
    images = []
    for idx in range(3):
        colors = _texture(72, 96) + idx * 1000
        img = np.dstack((colors, np.full((72, 96), 65535, np.uint16)))
        mask = np.full((72, 96), 255, np.uint8)
        if idx == 1:
            mask[10:30, 60:80] = 0
        if idx == 2:
            img[10:30, 12:32, 3] = 20000
        images.append(make_frame(str(idx), img, mask=mask))
    transforms = [_placement(-13.375 + idx * 48, 7.625) for idx in range(3)]
    crop_plan = plan_mosaic(images, transforms, spec=RenderSpec(
        seam=SeamSpec(precision=4, band=8), blend=BlendSpec(levels=3), output=OutputSpec(crop=(.55, .1, 1, .95))))
    assert not np.any(crop_plan.labels == 1) and np.any(crop_plan.labels == 2) and np.any(crop_plan.labels == 3)
    assert crop_plan.origin != (0, 0)
    outputs = [render_mosaic(images, transforms, plan=crop_plan, tile_size=sz)[0] for sz in (32, 64, 128)]
    for out in outputs[1:]:
        np.testing.assert_array_equal(out, outputs[0])
    assert np.any((outputs[0][:, :, 3] > 0) & (outputs[0][:, :, 3] < 65535))


def test_photometric_solution_changes_exclusive_source_pixels():
    colors = np.full((64, 128, 3), (12001, 16003, 20011), np.uint16)
    bright = np.rint(colors.astype(np.float64) * 1.3).astype(np.uint16)
    base = RenderSpec(seam=SeamSpec(mode='feather', precision=4, band=8), blend=BlendSpec(mode='feather', levels=1))
    frames = [make_frame('r', colors), make_frame('b', bright)]
    transforms = [_placement(), _placement(64)]
    plain, _ = render_mosaic(frames, transforms, spec=base)
    corr, _ = render_mosaic(frames, transforms, spec=replace(base, photometric=PhotometricSpec(mode='exposure')))
    expected = colors[32, 64].astype(np.float64)
    before = np.linalg.norm(plain[32, 160, :3].astype(np.float64) - expected)
    after = np.linalg.norm(corr[32, 160, :3].astype(np.float64) - expected)
    assert before > 1000 and after < before * .1

    bw = [make_frame('k', np.zeros((32, 32, 3), np.uint16)), make_frame('w', np.full((32, 32, 3), 65535, np.uint16))]
    enc, _ = render_mosaic(bw, [_placement(), _placement()], spec=base)
    lin, _ = render_mosaic(bw, [_placement(), _placement()], spec=replace(base, photometric=PhotometricSpec(linear=True)))
    assert abs(int(enc[16, 16, 0]) - 32768) <= 1
    assert abs(int(lin[16, 16, 0]) - round((1.055 * .5 ** (1 / 2.4) - .055) * 65535)) <= 1

    hdr_frames = [make_frame(str(i), np.full((64, 128, 3), v, np.uint16)) for i, v in enumerate((12001, 24002, 40003, 50007))]
    hdr_tx = [_placement(), _placement(), _placement(64), _placement(64)]
    hdr_spec = replace(base, hdr=HDRSpec(mode='exposure_fusion', levels=3), bracket_groups=((0, 1), (2, 3)))
    narrow, _ = render_mosaic(hdr_frames, hdr_tx, spec=hdr_spec)
    wide, _ = render_mosaic(hdr_frames, hdr_tx, spec=replace(hdr_spec, seam=replace(hdr_spec.seam, band=64)))
    assert abs(int(narrow[32, 70, 0]) - int(wide[32, 70, 0])) > 1000


def test_camera_control_points_fit_fov_and_change_actual_plan_geometry():
    anchor = CameraSpec(160, 128, hfov=65)
    truth = CameraSpec(160, 128, yaw=15, pitch=1, roll=-1, hfov=65)
    seed = replace(truth, yaw=8, pitch=-2, roll=2, hfov=60)
    x, y = np.meshgrid(np.linspace(55, 130, 5), np.linspace(20, 105, 4))
    rays, _ = camera_rays(x.ravel(), y.ravel(), anchor)
    local = rays @ rotation_matrix(truth)
    bx, by = local[:, 0] / local[:, 2] * truth.focal + truth.center[0], local[:, 1] / local[:, 2] * truth.focal + truth.center[1]
    valid = (bx >= 0) & (bx < 160) & (by >= 0) & (by < 128)
    pts = tuple(MosaicControlPoint(0, 1, (float(ax), float(ay)), (float(px), float(py)))
                for ax, ay, px, py in zip(x.ravel()[valid], y.ravel()[valid], bx[valid], by[valid]))
    cam_frames = [make_frame('a', _texture(128, 160)), make_frame('b', _texture(128, 160))]
    cam_tx = [_placement(), _placement(120)]
    fit = auto_align(cam_frames, cam_tx, cameras=(anchor, seed), control_points=pts, detect_features=False, optimize_fov=True)
    assert fit.qa.connected == (True, True) and fit.qa.residual_p95 < .5
    assert abs(fit.cameras[1].hfov - truth.hfov) < .01 and abs(fit.cameras[1].yaw - truth.yaw) < .01
    cspec = RenderSpec(projection=ProjectionSpec('cylindrical', focal=128), cameras=(anchor, seed))
    before_p = plan_mosaic(cam_frames, cam_tx, spec=cspec)
    after_p = plan_mosaic(cam_frames, cam_tx, spec=cspec, alignment=fit)
    assert after_p.size[0] > before_p.size[0]
    rendered, _ = render_mosaic(cam_frames, cam_tx, plan=after_p, tile_size=64)
    preview = preview_mosaic(after_p, max_edge=256, selected_points=pts[:1])
    assert rendered.shape[1] == after_p.size[0] and preview.dtype == np.uint8 and after_p.qa.residual_p95 < .5


@pytest.mark.parametrize('dtype, opacity', [(np.bool_, True), (np.uint8, 128), (np.uint16, 32768)])
def test_native_mask_opacity_changes_alpha_without_dimming_unassociated_colors(dtype, opacity):
    colors = np.full((32, 32, 3), (10003, 20011, 30013), np.uint16)
    image, _ = render_mosaic([make_frame('masked', colors, mask=np.full((32, 32), opacity, dtype))],
                             [_placement()], spec=RenderSpec())
    np.testing.assert_array_equal(image[:, :, :3], colors)
    expected = 65535 if dtype == np.bool_ else round(opacity / np.iinfo(dtype).max * 65535)
    np.testing.assert_array_equal(image[:, :, 3], expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [None, 1, 3, 4])
@pytest.mark.parametrize('mask_dtype', [None, np.bool_, np.uint8, np.uint16])
def test_native_masked_mosaic_sample_matches_python_fallback_bit_exact(
    monkeypatch, dtype, channels, mask_dtype,
):
    from core import _native
    mod = _native.load_native()
    if mod is None or not hasattr(mod, 'of_mosaic_masked_sample'):
        pytest.skip('Native mosaic masked-sample kernel not built')
    rng = np.random.default_rng(419)
    sh, sw = 37, 41
    maximum = np.iinfo(dtype).max
    shape = (sh, sw) if channels is None else (sh, sw, channels)
    source = rng.integers(0, maximum + 1, shape, dtype=dtype)
    if mask_dtype is None:
        mask = None
    elif mask_dtype == np.bool_:
        mask = rng.random((sh, sw)) < 0.8
    else:
        mask = rng.integers(0, np.iinfo(mask_dtype).max + 1, (sh, sw), dtype=mask_dtype)
    mx = rng.uniform(-2.0, sw + 1.0, (sh, sw)).astype(np.float64)
    my = rng.uniform(-2.0, sh + 1.0, (sh, sw)).astype(np.float64)
    valid = rng.random((sh, sw)) < 0.75
    mx[0, 0], my[0, 0], valid[0, 0] = 0.0, 0.0, True
    mx[-1, -1], my[-1, -1], valid[-1, -1] = sw - 1, sh - 1, True

    native_colors, native_opacity = mosaic._masked_sample(source, mask, mx, my, valid, None)
    monkeypatch.setattr(mosaic, '_native_masked_sample_kernel', lambda: None)
    fallback_colors, fallback_opacity = mosaic._masked_sample(source, mask, mx, my, valid, None)
    assert native_colors.tobytes() == fallback_colors.tobytes()
    assert native_opacity.tobytes() == fallback_opacity.tobytes()
    with pytest.raises(RegistrationCancelled):
        mosaic._masked_sample(source, mask, mx, my, valid, lambda: True)


def test_render_mosaic_masked_sampling_matches_python_fallback(monkeypatch):
    from core import _native
    mod = _native.load_native()
    if mod is None or not hasattr(mod, 'of_mosaic_masked_sample'):
        pytest.skip('Native mosaic masked-sample kernel not built')
    rng = np.random.default_rng(421)
    images = [rng.integers(0, 65536, (96, 128, 3), dtype=np.uint16) for _ in range(2)]
    masks = [rng.integers(0, 65536, (96, 128), dtype=np.uint16) for _ in range(2)]
    masks[0][:, :8] = 0
    frames = [make_frame(str(i), image, mask=mask) for i, (image, mask) in enumerate(zip(images, masks))]
    transforms = [_placement(), _placement(64)]
    native, _ = render_mosaic(frames, transforms, tile_size=64)
    monkeypatch.setattr(mosaic, '_native_masked_sample_kernel', lambda: None)
    fallback, _ = render_mosaic(frames, transforms, tile_size=64)
    np.testing.assert_array_equal(native, fallback)


def test_native_separable_bilinear_sampler_matches_cv2_remap():
    from core import _native
    mod = _native.load_native()
    if mod is None or not hasattr(mod, 'of_mosaic_sample_separable_bilinear'):
        pytest.skip('Native separable bilinear sampler kernel not built')
    rng = np.random.default_rng(423)
    src = rng.random((19, 23), dtype=np.float32)
    mx = np.array([-0.5, -0.25, 0.0, 0.5, 4.25, 22.0, 22.5, 22.75, 23.0, 23.25], np.float32)
    my = np.array([-0.5, -0.25, 0.0, 0.5, 7.75, 18.0, 18.5, 19.0, 19.25], np.float32)
    expected = cv2.remap(
        src, np.broadcast_to(mx[None, :], (my.size, mx.size)).astype(np.float32),
        np.broadcast_to(my[:, None], (my.size, mx.size)).astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    actual = np.empty((my.size, mx.size), np.float32)
    assert mod.of_mosaic_sample_separable_bilinear(src, mx, my, actual) == 0
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_native_mosaic_seam_cost_matches_python_modes():
    from core import _native
    mod = _native.load_native()
    if mod is None or not hasattr(mod, 'of_mosaic_seam_cost'):
        pytest.skip('Native mosaic seam cost kernel not built')
    rng = np.random.default_rng(424)
    h, w = 17, 23
    a = rng.random((h, w, 3), dtype=np.float32)
    b = rng.random((h, w, 3), dtype=np.float32)
    common = np.ones((h, w), dtype=bool)
    common[2:5, 3:9] = False
    common[10, 14] = False
    common_u8 = common.astype(np.uint8)
    dist = cv2.distanceTransform(common_u8, cv2.DIST_L2, 5).astype(np.float32)
    expected_color = np.mean(np.abs(a - b), axis=2) + 0.5 / (dist + 1.0)
    expected_color[~common] = np.inf
    out = np.empty((h, w), dtype=np.float32)
    assert mod.of_mosaic_seam_cost(a, b, dist=dist, common=common_u8, out_cost=out) == 0
    np.testing.assert_allclose(out[common], expected_color[common], rtol=0, atol=1e-6)
    assert np.array_equal(np.isposinf(out), ~common)
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    gax, gay = cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1)
    gbx, gby = cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1)
    expected_grad = expected_color + (np.abs(gax - gbx) + np.abs(gay - gby)) * 0.125
    expected_grad[~common] = np.inf
    out_grad = np.empty((h, w), dtype=np.float32)
    assert mod.of_mosaic_seam_cost(
        a, b, dist=dist, common=common_u8, out_cost=out_grad,
        grad_a_x=gax, grad_a_y=gay, grad_b_x=gbx, grad_b_y=gby) == 0
    np.testing.assert_allclose(out_grad[common], expected_grad[common], rtol=0, atol=1e-6)
    assert np.array_equal(np.isposinf(out_grad), ~common)


def test_icc_exif_mixed_profiles_and_disk_region_lease(tmp_path):
    source = _texture(32, 48)
    profile = srgb_icc_profile()
    metadata = Image.Exif()
    metadata[270], metadata[274] = 'mosaic provenance', 6
    frame = make_frame('tagged', source, icc_profile=profile, exif=metadata.tobytes())
    plan = plan_mosaic([frame], [_placement()])
    output, _ = render_mosaic([frame], [_placement()], plan=plan)
    path = tmp_path / 'tagged.tif'
    assert imwrite_auto(str(path), output, icc_profile=plan.icc_profile, exif=plan.exif)
    with tifffile.TiffFile(path) as written:
        page = written.pages[0]
        assert page.tags[34675].value == profile and page.tags[270].value == 'mosaic provenance'
        assert page.tags.get(274) is None or page.tags[274].value == 1
        np.testing.assert_array_equal(page.asarray()[:, :, ::-1], source)

    other = ImageCms.ImageCmsProfile(ImageCms.createProfile('XYZ')).tobytes()
    pair = [make_frame('a', source, icc_profile=profile), make_frame('b', source, icc_profile=other)]
    tx = [_placement(), _placement(48)]
    with pytest.raises(ValueError, match='16-bit ICC'):
        plan_mosaic(pair, tx)
    for policy, expected in [('keep_first', profile), ('drop', b'')]:
        p = plan_mosaic(pair, tx, spec=RenderSpec(output=OutputSpec(icc_policy=policy)))
        out, _ = render_mosaic(pair, tx, plan=p)
        assert p.icc_profile == expected
        np.testing.assert_array_equal(out[:, :48, :3], source)
        np.testing.assert_array_equal(out[:, 48:, :3], source)

    stored = store_frame(source, prefer_ram=False)
    with frame_region(stored[::-1, ::2]) as borrowed:
        actual = borrowed.copy()
        assert not borrowed.flags.writeable
    np.testing.assert_array_equal(actual, source[::-1, ::2])
    with frame_region(stored, np.s_[5:9, 7:13], write=True) as dst:
        dst[:] = (123, 456, 789)
    exp = source.copy()
    exp[5:9, 7:13] = (123, 456, 789)
    np.testing.assert_array_equal(stored, exp)


@pytest.mark.parametrize('mode', ['exposure_fusion', 'debevec'])
def test_hdr_crop_uses_a_visible_bracket_for_fusion_and_calibration(mode):
    base = _texture(64, 64).astype(np.float64) / 65535
    frames = [make_frame(str(i), np.rint(np.sqrt(np.clip(base * sec, 0, 1)) * 65535).astype(np.uint16), exposure_time=sec)
              for i, sec in enumerate((.25, 1., .25, 1.))]
    tx = [_placement(), _placement(), _placement(64), _placement(64)]
    spec = RenderSpec(output=OutputSpec(crop=(.5, 0, 1, 1)), hdr=HDRSpec(mode=mode, levels=3), bracket_groups=((0, 1), (2, 3)))
    plan = plan_mosaic(frames, tx, spec=spec)
    image, origin = render_mosaic(frames, tx, plan=plan, tile_size=32)
    assert origin == (64, 0) and image.shape[:2] == (64, 64) and np.ptp(image[:, :, :3]) > 1000
    assert not np.any(plan.labels == 1) and np.all(plan.labels == 2)
    if mode == 'debevec':
        assert plan.response is not None


def test_exposure_fusion_clips_corrected_encoded_inputs_in_both_stages():
    frames = [make_frame(str(i), np.full((64, 64, 3), 65535, np.uint16)) for i in range(2)]
    spec = RenderSpec(hdr=HDRSpec(mode='exposure_fusion', levels=3), bracket_groups=((0, 1),),
                      photometric=PhotometricSpec(vignette_coefficients=((-0.2, 0, 0), (-0.2, 0, 0))))
    image, _ = render_mosaic(frames, [_placement(), _placement()], spec=spec)
    np.testing.assert_array_equal(image[:, :, :3], 65535)


def test_equirectangular_polar_wide_source_preview_alpha_and_admission(monkeypatch):
    source = np.full((101, 101, 3), (1000, 2000, 3000), np.uint16)
    source[45:56, 45:56] = (30000, 10000, 50000)
    frame = make_frame('north pole', source)
    spec = RenderSpec(projection=ProjectionSpec('equirectangular', focal=64), cameras=(CameraSpec(101, 101, pitch=90, hfov=60),))
    plan = plan_mosaic([frame], [_placement()], spec=spec)
    assert plan.origin[1] <= np.floor(-np.pi / 2 * 64) and plan.origin[0] <= np.floor(-np.pi * 64)
    image, _ = render_mosaic([frame], [_placement()], plan=plan, tile_size=64)
    row, col = int(np.ceil(-np.pi / 2 * 64)) - plan.origin[1], -plan.origin[0]
    np.testing.assert_array_equal(image[row, col, :3], (30000, 10000, 50000))
    assert image[row, col, 3] == 65535
    with pytest.raises(ValueError, match='pole'):
        plan_mosaic([frame], [_placement()], spec=replace(spec, projection=ProjectionSpec('cylindrical', focal=64)))

    wide = np.full((32, 40000, 3), (10003, 20011, 30013), np.uint16)
    wide_out, _ = render_mosaic([make_frame('wide source', wide, preview_size=256)], [_placement()],
                                spec=RenderSpec(output=OutputSpec(scale=.01)))
    assert wide_out.shape[:2] == (1, 400)
    np.testing.assert_array_equal(wide_out[:, :, :3], np.broadcast_to(wide[0, 0], (1, 400, 3)))

    soft = make_frame('partial', np.full((32, 32, 4), (10003, 20011, 30013, 40000), np.uint16))
    np.testing.assert_array_equal(preview_mosaic(plan_mosaic([soft], [_placement()]), max_edge=128)[:, :, 3],
                                  round(40000 / 65535 * 255))

    with monkeypatch.context() as m:
        frames = [make_frame(str(i), np.zeros((8, 8, 3), np.uint8)) for i in range(2)]
        requested = []
        m.setattr(mosaic, 'require_disk_space', lambda sz, d: (requested.append(sz), (_ for _ in ()).throw(ScratchSpaceError(d, sz, 0))))
        m.setattr(mosaic, 'create_frame', lambda *a, **k: pytest.fail('allocated before admission'))
        with pytest.raises(ScratchSpaceError):
            mosaic.plan_mosaic(frames, [np.eye(3), _placement(99992, 99992)], spec=RenderSpec(seam=SeamSpec(precision=1)))
        assert requested[0] >= 100000 * 100000 * 2 + 2 * 8 * 8 * 16

    with monkeypatch.context() as m:
        m.setattr(seam, '_LABEL_BLOCK_PIXELS', 7)
        labels = np.ones((3, 12), np.uint16)
        assert not mosaic._labels_have_holes(labels, None)
        labels[-1, -1] = 0
        assert mosaic._labels_have_holes(labels, None)
        labels[0, 0] = 0
        calls = []
        assert mosaic._labels_have_holes(labels, lambda: calls.append(1) or False) and len(calls) == 1
        checks = iter((False, True))
        labels[0, 0] = 1
        with pytest.raises(RegistrationCancelled):
            mosaic._labels_have_holes(labels, lambda: next(checks))

    monkeypatch.setattr(mosaic, '_labels_have_holes', lambda *_: pytest.fail('alpha-off must not scan labels'))
    assert not mosaic.plan_mosaic([make_frame('s', np.zeros((8, 8, 3), np.uint8))], [np.eye(3)],
                                  spec=RenderSpec(output=OutputSpec(alpha='off'))).has_alpha


# ==================== Photometric & ICC ====================

def _overlap(a, b, colors_a, colors_b, uv=None, weights=None):
    ca, cb = np.asarray(colors_a, dtype=np.float64), np.asarray(colors_b, dtype=np.float64)
    if ca.ndim == 1:
        ca = np.broadcast_to(ca, (32, 3))
    if cb.ndim == 1:
        cb = np.broadcast_to(cb, ca.shape)
    if uv is None:
        uv = np.zeros((len(ca), 2))
    return PhotoObservation(a, b, uv, uv, ca, cb, weights)


def _apply_const(model, index, color, alpha=None):
    val = list(color) + ([] if alpha is None else [alpha])
    return apply_photometric_tile(np.array([val], dtype=np.float64), index, 0, 0, model)[0]


def _linear_rgb_icc():
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    count = struct.unpack_from(">I", profile, 128)[0]
    offsets = set()
    for i in range(count):
        sig, off, sz = struct.unpack_from(">4sII", profile, 132 + 12 * i)
        if sig in (b"rTRC", b"gTRC", b"bTRC"):
            assert sz >= 14
            offsets.add((off, sz))
    assert offsets
    for off, sz in offsets:
        profile[off:off + sz] = b"\0" * sz
        profile[off:off + 14] = struct.pack(">4sIIH", b"curv", 0, 1, 256)
    profile[84:100] = b"\0" * 16
    return bytes(profile)


def test_srgb_transfer_and_integer_luts():
    values = np.array([0, 0.04045, 0.5, 1.0], dtype=np.float64)
    expected = np.array([0, 0.0031308049535603713, 0.21404114048223255, 1])
    np.testing.assert_allclose(srgb_to_linear(values, preserve_alpha=False), expected, atol=2e-12)
    np.testing.assert_allclose(linear_to_srgb(expected, preserve_alpha=False), values, atol=4e-8)
    bgra = np.array([[[0.5, 0.04045, 1.0, 0.123456789]]], dtype=np.float64)
    decoded = srgb_to_linear(bgra)
    np.testing.assert_allclose(decoded[..., :3], [[[expected[2], expected[1], 1.0]]], atol=2e-12)
    assert decoded[0, 0, 3] == bgra[0, 0, 3]
    np.testing.assert_allclose(linear_to_srgb(decoded), bgra, atol=4e-8)

    for dtype, tol in ((np.uint8, 1), (np.uint16, 2)):
        maximum = np.iinfo(dtype).max
        codes = np.arange(maximum + 1, dtype=dtype)
        lut = srgb_eotf_lut(dtype)
        recovered = np.rint(linear_to_srgb(lut[codes], preserve_alpha=False) * maximum).astype(np.int64)
        assert np.max(np.abs(recovered - codes.astype(np.int64))) <= tol
        midpoint = maximum // 2
        assert lut[midpoint] == pytest.approx(((midpoint / maximum + 0.055) / 1.055) ** 2.4, abs=2e-8)
        with pytest.raises(ValueError):
            lut.setflags(write=True)


def test_photometric_anchors_modes_gain_field_and_vignette():
    obs = _overlap(0, 1, [0.3] * 3, [0.2] * 3)
    model = solve_photometric([obs], 2, PhotometricSpec(mode="exposure"))
    np.testing.assert_array_equal(model.coefficients[0], np.zeros((3, 6)))
    ref = _apply_const(model, 0, [0.3] * 3, alpha=0.37)
    corr = _apply_const(model, 1, [0.2] * 3, alpha=0.81)
    np.testing.assert_allclose(corr[:3], [0.3] * 3, atol=1e-8)
    np.testing.assert_array_equal(ref, [0.3, 0.3, 0.3, 0.37])
    assert corr[3] == 0.81 and model.anchors == (0,)

    m2 = solve_photometric([obs, _overlap(2, 3, [0.4] * 3, [0.2] * 3)], 5,
                           PhotometricSpec(mode="color", reference_index=1))
    assert m2.anchors == (1, 2, 4)
    np.testing.assert_array_equal(m2.coefficients[[1, 2, 4]], np.zeros((3, 3, 6)))
    np.testing.assert_allclose(_apply_const(m2, 0, [0.3] * 3), [0.2] * 3, atol=1e-8)
    np.testing.assert_allclose(_apply_const(m2, 3, [0.2] * 3), [0.4] * 3, atol=1e-8)
    np.testing.assert_array_equal(_apply_const(m2, 4, [0.7] * 3), [0.7] * 3)

    reference, dark = np.array([0.3, 0.4, 0.2]), np.array([0.2, 0.2, 0.2])
    c_mod = solve_photometric([_overlap(0, 1, reference, dark)], 2, PhotometricSpec(mode="color"))
    e_mod = solve_photometric([_overlap(0, 1, reference, dark)], 2, PhotometricSpec(mode="exposure"))
    np.testing.assert_allclose(_apply_const(c_mod, 1, dark), reference, atol=1e-8)
    lum = np.dot(reference, [0.0722, 0.7152, 0.2126])
    np.testing.assert_allclose(_apply_const(e_mod, 1, dark), [lum] * 3, atol=1e-8)
    assert np.linalg.norm(_apply_const(e_mod, 1, dark) - reference) > 0.05

    u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9))
    uv = np.column_stack((u.ravel(), v.ravel()))
    exp_coef = np.array([[0.08, 0.07, -0.03, 0.04, 0.02, -0.02],
                         [-0.06, -0.04, 0.05, -0.03, 0.01, 0.04],
                         [0.04, 0.02, 0.06, 0.01, -0.03, -0.04]])
    x, y = uv[:, 0], uv[:, 1]
    gains = np.exp(exp_coef[:, 0] + x[:, None] * exp_coef[:, 1] + y[:, None] * exp_coef[:, 2]
                   + x[:, None]**2 * exp_coef[:, 3] + (x * y)[:, None] * exp_coef[:, 4] + y[:, None]**2 * exp_coef[:, 5])
    gf_obs = _overlap(0, 1, np.full((len(uv), 3), 0.35), np.full((len(uv), 3), 0.35) / gains, uv=uv)
    gf_mod = solve_photometric([gf_obs], 2, PhotometricSpec(mode="gain_field", regularization=0))
    np.testing.assert_allclose(gf_mod.coefficients[1], exp_coef, atol=2e-7)
    qx, qy = 0.37, -0.43
    qg = np.exp(exp_coef[:, 0] + qx * exp_coef[:, 1] + qy * exp_coef[:, 2]
                + qx**2 * exp_coef[:, 3] + qx * qy * exp_coef[:, 4] + qy**2 * exp_coef[:, 5])
    np.testing.assert_allclose(apply_photometric_tile(np.array([0.35 / qg]), 1, qx, qy, gf_mod), [[0.35] * 3], atol=2e-7)
    smooth = solve_photometric([gf_obs], 2, PhotometricSpec(mode="gain_field", regularization=1000))
    assert np.linalg.norm(smooth.coefficients[1, :, 1:]) < np.linalg.norm(exp_coef[:, 1:]) * 0.1


def test_photometric_clamping_linear_vignette_robustness_and_endpoints():
    c = np.zeros((2, 3, 6))
    c[1, :, 1], c[1, :, 2] = 4, -4
    m = PhotometricModel(PhotometricSpec(mode="gain_field"), c, (0,))
    uv = np.array([[1, 1], [1, 0], [0, 1]])
    np.testing.assert_allclose(apply_photometric_tile(np.full((3, 3), 0.2), 1, uv[:, 0], uv[:, 1], m),
                               [[0.2] * 3, [0.4] * 3, [0.1] * 3], atol=1e-12)
    ext = solve_photometric([_overlap(0, 1, [0.4] * 3, [0.02] * 3)], 2, PhotometricSpec(mode="exposure"))
    np.testing.assert_allclose(_apply_const(ext, 1, [0.02] * 3), [0.04] * 3, atol=1e-12)
    c2 = np.zeros((2, 3, 6))
    c2[1, :, 0] = np.log(1.5)
    m2 = PhotometricModel(PhotometricSpec(mode="color", vignette_coefficients=((0, 0, 0), (-0.4, 0, 0))), c2, (0,))
    np.testing.assert_allclose(apply_photometric_tile(np.full((1, 3), 0.2), 1, 1, 0, m2), [[0.4] * 3], atol=1e-12)

    obs = _overlap(0, 1, [0.5] * 3, [0.4] * 3)
    enc = solve_photometric([obs], 2, PhotometricSpec(mode="exposure", linear=False))
    lin = solve_photometric([obs], 2, PhotometricSpec(mode="exposure", linear=True))
    assert np.exp(enc.coefficients[1, 0, 0]) == pytest.approx(1.25)
    l_half, l_four = 0.21404114048223255, ((0.4 + 0.055) / 1.055) ** 2.4
    assert np.exp(lin.coefficients[1, 0, 0]) == pytest.approx(l_half / l_four)
    corr = _apply_const(lin, 1, [0.4] * 3, alpha=0.61)
    np.testing.assert_allclose(corr[:3], [l_half] * 3, atol=1e-8)
    np.testing.assert_allclose(linear_to_srgb(corr), [0.5, 0.5, 0.5, 0.61], atol=1e-8)
    np.testing.assert_allclose(_apply_const(solve_photometric([], 1, PhotometricSpec(linear=True)), 0, [0.5] * 3),
                               [l_half] * 3, atol=1e-12)

    vx, vy = np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.0, 1.0])
    cols = np.repeat(np.array([[0.4], [0.3], [0.2]]), 3, axis=1)
    np.testing.assert_allclose(apply_photometric_tile(cols, 0, vx, vy, solve_photometric(
        [], 1, PhotometricSpec(vignette_coefficients=((-0.25, 0, 0),)))), np.full((3, 3), 0.4), atol=1e-12)
    np.testing.assert_array_equal(apply_photometric_tile(cols, 0, vx, vy, solve_photometric([], 1, PhotometricSpec())), cols)
    for bad_v in (((-0.6, 0, 0),), ((-3, 1.5, 0),)):
        with pytest.raises(ValueError, match="positive"):
            PhotometricSpec(vignette_coefficients=bad_v)

    px = np.linspace(-1, 1, 31)
    dark = np.full((len(px), 3), 0.3) * (1 - 0.2 * px**2)[:, None] / 1.2
    vmod = solve_photometric([_overlap(0, 1, np.full((len(px), 3), 0.3), dark, uv=np.column_stack((px, np.zeros(len(px)))))],
                             2, PhotometricSpec(mode="color", vignette_coefficients=((0, 0, 0), (-0.2, 0, 0))))
    np.testing.assert_allclose(np.exp(vmod.coefficients[1, :, 0]), [1.2] * 3, atol=1e-8)
    np.testing.assert_allclose(apply_photometric_tile(dark, 1, px, 0, vmod), np.full((len(px), 3), 0.3), atol=1e-8)

    gx, gy = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
    ua = np.column_stack((gx.ravel(), gy.ravel()))
    ub = np.column_stack((0.8 * ua[:, 1] + 0.1, -0.7 * ua[:, 0] - 0.1))
    g1 = lambda uv: np.exp(0.1 + 0.09 * uv[:, 0] - 0.05 * uv[:, 1] + 0.03 * uv[:, 0]**2 + 0.02 * uv[:, 0] * uv[:, 1] - 0.01 * uv[:, 1]**2)
    g2 = lambda uv: np.exp(-0.06 - 0.04 * uv[:, 0] + 0.07 * uv[:, 1] - 0.02 * uv[:, 0]**2 + 0.01 * uv[:, 0] * uv[:, 1] + 0.04 * uv[:, 1]**2)
    base_c = np.full((len(ua), 3), 0.3)
    gm = solve_photometric([PhotoObservation(0, 1, ua, ua, base_c, base_c / g1(ua)[:, None]),
                            PhotoObservation(1, 2, ua, ub, base_c / g1(ua)[:, None], base_c / g2(ub)[:, None])],
                           3, PhotometricSpec(mode="gain_field", regularization=0))
    np.testing.assert_allclose(gm.coefficients[1], np.tile([0.1, 0.09, -0.05, 0.03, 0.02, -0.01], (3, 1)), atol=2e-6)
    np.testing.assert_allclose(gm.coefficients[2], np.tile([-0.06, -0.04, 0.07, -0.02, 0.01, 0.04], (3, 1)), atol=2e-6)
    q = np.array([[0.31, -0.47], [-0.52, 0.23]])
    np.testing.assert_allclose(apply_photometric_tile(np.full((2, 3), 0.3) / g2(q)[:, None], 2, q[:, 0], q[:, 1], gm),
                               np.full((2, 3), 0.3), atol=2e-6)


def test_photometric_huber_weights_and_sampling():
    ca, cb = np.full((100, 3), 0.3), np.full((100, 3), 0.2)
    ca[80:], cb[80:] = 0.2, 0.3
    plain = solve_photometric([_overlap(0, 1, ca, cb)], 2, PhotometricSpec(mode="exposure", robust_iterations=0))
    robust = solve_photometric([_overlap(0, 1, ca, cb)], 2, PhotometricSpec(mode="exposure", huber_delta=0.01, robust_iterations=4))
    r_err = abs(_apply_const(robust, 1, [0.2] * 3)[0] - 0.3)
    assert r_err < 0.002 and r_err < abs(_apply_const(plain, 1, [0.2] * 3)[0] - 0.3) * 0.1

    m = solve_photometric([_overlap(0, 1, [[0.3] * 3, [0.2] * 3, [0.001] * 3], [[0.2] * 3, [0.4] * 3, [0.0001] * 3],
                                    weights=np.array([1, 0, 1]))], 3, PhotometricSpec(mode="exposure", min_signal=0.002))
    np.testing.assert_allclose(_apply_const(m, 1, [0.2] * 3), [0.3] * 3, atol=1e-8)
    assert m.anchors == (0, 2)
    ignored = solve_photometric([_overlap(1, 2, [0.5] * 3, [0.1] * 3, weights=np.zeros(32))], 3, PhotometricSpec(mode="color"))
    assert ignored.anchors == (0, 1, 2)
    np.testing.assert_array_equal(_apply_const(ignored, 2, [0.1] * 3), [0.1] * 3)
    weighted = solve_photometric([_overlap(0, 1, [[0.3] * 3, [0.2] * 3], [[0.2] * 3, [0.3] * 3], weights=[9, 1])],
                               2, PhotometricSpec(mode="exposure", robust_iterations=0))
    assert _apply_const(weighted, 1, [0.2] * 3)[0] == pytest.approx(0.2 * np.exp(0.8 * np.log(1.5)))

    ca2 = np.full((13, 3), 0.3)
    cb2 = ca2 / 1.1
    cb2[[0, 6, 12]] = 0.2
    bm = solve_photometric([_overlap(0, 1, ca2, cb2), _overlap(0, 2, [0.3] * 3, [0.2] * 3)], 3,
                           PhotometricSpec(mode="exposure", max_samples_per_observation=3, max_total_samples=3))
    np.testing.assert_allclose(_apply_const(bm, 1, [0.2] * 3), [0.3] * 3, atol=1e-8)
    np.testing.assert_array_equal(_apply_const(bm, 2, [0.2] * 3), [0.2] * 3)
    assert bm.anchors == (0, 2)


def test_photometric_snapshots_own_inputs_and_handle_strided_tiles():

    backing, cb_arr, uv_back, w_arr = np.full((8, 6), 0.3), np.full((8, 3), 0.2), np.zeros((8, 4)), np.ones(8)
    obs = PhotoObservation(0, 1, uv_back[:, ::2], uv_back[:, ::2], backing[:, ::2], cb_arr, w_arr)
    backing[:], cb_arr[:], uv_back[:], w_arr[:] = 0.9, 0.8, 0.5, 0
    np.testing.assert_array_equal(obs.colors_a, np.full((8, 3), 0.3))
    np.testing.assert_array_equal(obs.colors_b, 0.2)
    np.testing.assert_array_equal(obs.uv_a, 0)
    np.testing.assert_array_equal(obs.uv_b, 0)
    np.testing.assert_array_equal(obs.weights, 1)
    for arr in (obs.colors_a, obs.colors_b, obs.uv_a, obs.uv_b, obs.weights):
        with pytest.raises(ValueError):
            arr.setflags(write=True)
    spec = PhotometricSpec(mode="color", vignette_coefficients=[[0, 0, 0], [0, 0, 0]])
    with pytest.raises(FrozenInstanceError):
        spec.mode = "off"
    assert spec.vignette_coefficients == ((0, 0, 0), (0, 0, 0))
    with pytest.raises(ValueError):
        solve_photometric([obs], 2, spec).coefficients.setflags(write=True)

    coefficients = np.zeros((2, 3, 6))
    coefficients[1, :, 0] = np.log(1.5)
    manual_model = PhotometricModel(spec, coefficients, (0,))
    coefficients[:] = 0
    tile = np.full((4, 8, 4), (0.2, 0.2, 0.2, 0.73))[::-1, ::2]
    tile.setflags(write=False)
    before = tile.copy()
    corrected = apply_photometric_tile(tile, 1, 0, 0, manual_model)
    np.testing.assert_allclose(corrected[..., :3], 0.3, atol=1e-12)
    np.testing.assert_array_equal(corrected[..., 3], before[..., 3])
    np.testing.assert_array_equal(tile, before)
    off = solve_photometric([], 1, PhotometricSpec())
    np.testing.assert_array_equal(apply_photometric_tile(tile, 0, 0, 0, off), before)


def test_photometric_input_errors_and_solver_limits():
    uv0 = np.zeros((2, 2))
    for fn in (
        lambda: PhotoObservation(0, 1, uv0, uv0, np.full((2, 3), 1.1), np.zeros((2, 3))),
        lambda: PhotoObservation(0, 1, uv0, uv0, np.ones((2, 3)), np.ones((2, 3)), [-1, 1]),
        lambda: PhotometricSpec(mode="unsupported"),
        lambda: solve_photometric([], 1, PhotometricSpec(reference_index=1)),
        lambda: solve_photometric([_overlap(0, 2, [0.3] * 3, [0.2] * 3)], 2, PhotometricSpec(mode="color")),
        lambda: apply_photometric_tile(np.ones((2, 3)), 0, 1.1, 0, solve_photometric([], 1, PhotometricSpec())),
    ):
        with pytest.raises(ValueError):
            fn()

    u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
    uv_g = np.column_stack((u.ravel(), v.ravel()))
    with pytest.raises(RuntimeError, match="converge"):
        solve_photometric([_overlap(0, 1, np.full((49, 3), 0.4),
                                    np.full((49, 3), 0.4) / np.exp(0.1 + 0.15 * uv_g[:, 0] + 0.07 * uv_g[:, 1]**2)[:, None], uv=uv_g)],
                          2, PhotometricSpec(mode="gain_field", solver_iterations=1, solver_tolerance=1e-12))

    with pytest.raises(InterruptedError):
        solve_photometric([], 1, PhotometricSpec(), should_cancel=lambda: True)
    polls = []
    obs = _overlap(0, 1, [0.3] * 3, [0.2] * 3)
    with pytest.raises(InterruptedError):
        solve_photometric([obs], 2, PhotometricSpec(mode='color'),
                          should_cancel=lambda: polls.append(None) or len(polls) >= 5)
    assert len(polls) == 5
    np.testing.assert_array_equal(obs.colors_b, 0.2)


def test_icc_policies_strided_tiff_and_cancel():
    tag = bytearray(b"arbitrary existing ICC bytes: no parse required for pass-through")
    policy = resolve_icc_policy([tag, tag])
    tag[:] = b"x" * len(tag)
    assert policy.output_profile == b"arbitrary existing ICC bytes: no parse required for pass-through" and policy.convert_frames == (False, False)
    assert resolve_icc_policy([b"", None]).output_profile == b""
    for mode, profiles, expected in (
        ('srgb', (b'', b''), srgb_icc_profile()),
        ('keep_first', (b'first', b'second'), b'first'),
        ('drop', (b'first', b'second'), b''),
    ):
        explicit = resolve_icc_policy(profiles, mode)
        assert explicit.output_profile == expected
        assert explicit.convert_frames == (False, False)
    assert ImageCms.ImageCmsProfile(BytesIO(srgb_icc_profile())).profile.xcolor_space.strip() == 'RGB'

    srgb = srgb_icc_profile()
    srgb_pol = resolve_icc_policy([srgb, srgb])
    tile = (np.arange(4 * 6 * 4, dtype=np.uint16).reshape(4, 6, 4) * 521)[::-1, ::2]
    tile.setflags(write=False)
    before = tile.copy()
    np.testing.assert_array_equal(convert_icc_tile(tile, 1, srgb_pol, layout="BGRA"), before)
    scalar = np.array([[0, 1, 257, 12345, 65535]], dtype=np.uint16)
    stream = BytesIO()
    Image.fromarray(scalar).save(stream, format="TIFF", icc_profile=srgb_pol.output_profile)
    stream.seek(0)
    with Image.open(stream) as saved:
        assert saved.info["icc_profile"] == srgb and bytes(saved.tag_v2[34675]) == srgb
        np.testing.assert_array_equal(np.asarray(saved), scalar)

    lin_prof = _linear_rgb_icc()
    mixed = resolve_icc_policy([lin_prof, srgb])
    vals = np.array([[[1, 257, 12345, 65535], [65534, 60001, 33333, 17]]], dtype=np.uint16)
    with pytest.raises(UnsupportedICCConversionError, match="uint8"):
        convert_icc_tile(vals, 0, mixed, layout="BGRA")
    for choice in ("keep_first", "drop"):
        np.testing.assert_array_equal(convert_icc_tile(vals, 0, resolve_icc_policy([lin_prof, srgb], choice), layout="BGRA"), vals)
    with pytest.raises(UnsupportedICCConversionError, match="transform"):
        convert_icc_tile(np.zeros((1, 1, 3), dtype=np.uint8), 0, resolve_icc_policy([b"bad", srgb]))

    tile = np.full((3, 3, 3), 64, dtype=np.uint8)
    with pytest.raises(InterruptedError):
        convert_icc_tile(tile, 0, mixed, should_cancel=lambda: True)
    polls = []
    with pytest.raises(InterruptedError):
        convert_icc_tile(tile, 0, mixed, should_cancel=lambda: polls.append(None) or len(polls) >= 3)
    assert len(polls) == 3
    np.testing.assert_array_equal(tile, 64)

    profiles, conversions = [bytearray(b"first"), bytearray(b"second")], [False, False]
    snap = ICCPolicy(profiles, bytearray(b"first"), conversions)
    profiles[0][:], conversions[0] = b"other", True
    assert snap.source_profiles == (b"first", b"second") and snap.output_profile == b"first" and snap.convert_frames == (False, False)
    with pytest.raises(FrozenInstanceError):
        snap.output_profile = b"other"
    with pytest.raises(UnsupportedICCConversionError, match="layout"):
        convert_icc_tile(np.zeros((1, 1, 4), dtype=np.uint8), 0, snap, layout="CMYK")


@pytest.mark.parametrize("layout", ["BGR", "BGRA", "RGB", "RGBA"])
def test_real_icc_conversion_linear_rgb_to_srgb_and_alpha(layout):
    srgb = srgb_icc_profile()
    policy = resolve_icc_policy([_linear_rgb_icc(), srgb])
    assert policy.output_profile == srgb and policy.convert_frames == (True, False)
    rgb = np.array([[[64, 128, 192], [32, 96, 160]], [[16, 80, 144], [48, 112, 176]]], dtype=np.uint8)
    pixels = rgb[..., ::-1] if layout.startswith("BGR") else rgb
    alpha = np.array([[0, 17], [128, 255]], dtype=np.uint8)
    if layout.endswith("A"):
        pixels = np.concatenate((pixels, alpha[..., None]), axis=-1)
    pixels = pixels[::-1]
    pixels.setflags(write=False)
    before = pixels.copy()
    result = convert_icc_tile(pixels, 0, policy, layout=layout)
    result_rgb = result[..., :3][..., ::-1] if layout.startswith("BGR") else result[..., :3]
    np.testing.assert_allclose(result_rgb[1, 0], [137, 188, 225], atol=2)
    expected = np.rint((1.055 * (rgb[::-1].astype(np.float64) / 255) ** (1 / 2.4) - 0.055) * 255)
    np.testing.assert_allclose(result_rgb, expected, atol=2)
    assert np.max(np.abs(result_rgb.astype(int) - rgb[::-1].astype(int))) > 50
    if layout.endswith("A"):
        np.testing.assert_array_equal(result[..., 3], alpha[::-1])
    np.testing.assert_array_equal(convert_icc_tile(pixels, 1, policy, layout=layout), before)


# ==================== Projection, Camera Seeding & Bundle Fit ====================

def _indep_rot(yaw, pitch, roll):
    y, p, r = np.deg2rad([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return ry @ rx @ rz


def _indep_K(cam):
    f = (cam.width / 2) / np.tan(np.deg2rad(cam.hfov / 2))
    return np.array([[f, 0, (cam.width - 1) / 2], [0, f, (cam.height - 1) / 2], [0, 0, 1]])


def _homography(ci, cj):
    return _indep_K(ci) @ _indep_rot(ci.yaw, ci.pitch, ci.roll).T @ _indep_rot(cj.yaw, cj.pitch, cj.roll) @ np.linalg.inv(_indep_K(cj))


def _fit_fixture(*, outliers=False, distorted=False):
    lens = LensSpec(0.02, -0.01, 0.005, 1, -2) if distorted else LensSpec()
    truth = (CameraSpec(640, 480, 5, 2, -1, 65, lens),
             CameraSpec(640, 480, 12, -4, 3, 70, lens),
             CameraSpec(640, 480, -10, 5, -2, 75, lens))
    seeds = (truth[0], replace(truth[1], yaw=16, pitch=-7, roll=5), replace(truth[2], yaw=-14, pitch=8, roll=-4))
    gx, gy = np.meshgrid(np.linspace(-0.27, 0.27, 7), np.linspace(-0.21, 0.21, 5))
    world = np.column_stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
    pts = []
    for cam in truth:
        hom = (world @ _indep_rot(cam.yaw, cam.pitch, cam.roll)) @ _indep_K(cam).T
        xy = hom[:, :2] / hom[:, 2:]
        if distorted:
            cx, cy = (cam.width - 1) / 2, (cam.height - 1) / 2
            d = xy - [cx, cy]
            rad = np.linalg.norm(d, axis=1) / (min(cam.width, cam.height) / 2)
            sc = lens.a * rad**3 + lens.b * rad**2 + lens.c * rad + 1 - lens.a - lens.b - lens.c
            xy = d * sc[:, None] + [cx + lens.shift_x, cy + lens.shift_y]
        pts.append(xy)
    obs = []
    for i, j in ((0, 1), (1, 2), (0, 2)):
        tgt = pts[j].copy()
        if outliers:
            tgt[::11] += [27, -19]
        obs.append(PairObservation(i, j, pts[i], tgt))
    return truth, seeds, obs


def _indep_cp_rms(cameras, observations):
    sq = []
    for obs in observations:
        wr = []
        for idx, pts in ((obs.i, obs.points_i), (obs.j, obs.points_j)):
            cam = cameras[idx]
            loc = np.column_stack([pts, np.ones(len(pts))]) @ np.linalg.inv(_indep_K(cam)).T
            loc /= np.linalg.norm(loc, axis=1)[:, None]
            wr.append(loc @ _indep_rot(cam.yaw, cam.pitch, cam.roll).T)
        sq.extend(np.sum(((wr[0] - wr[1]) * math.sqrt(cameras[obs.i].focal * cameras[obs.j].focal))**2, axis=1))
    return math.sqrt(float(np.mean(sq)))


@pytest.mark.parametrize("kind,expected", [
    ("rectilinear", (107.0, 89.0)),
    ("cylindrical", (7 + 100 * math.pi / 4, -11 + 100 / math.sqrt(2))),
    ("equirectangular", (7 + 100 * math.pi / 4, -11 + 100 * math.asin(1 / math.sqrt(3)))),
])
def test_projection_coordinates_roundtrip_and_tile_inverse(kind, expected):
    spec = ProjectionSpec(kind, 100.0, 7.0, -11.0)
    x, y, valid = project(np.array([1.0, 1.0, 1.0]), spec)
    assert bool(valid)
    np.testing.assert_allclose([x, y], expected, atol=1e-12)
    ray, valid = unproject(*expected, spec)
    assert bool(valid)
    np.testing.assert_allclose(ray, np.ones(3) / math.sqrt(3), atol=1e-12)

    rays = np.array([[0, 0, 1], [1, 0.5, 2], [-2, -0.4, 1], [0.1, 0.7, 0.2]])
    if kind != "rectilinear":
        rays = np.vstack([rays, [1, 0.4, -2], [-1, -0.8, -1], [0, 0, -1]])
    rays.setflags(write=False)
    spec2 = ProjectionSpec(kind, 241.0, 96.0, -31.0)
    px, py, mask = project(rays, spec2)
    back, inv_mask = unproject(px, py, spec2)
    assert mask.all() and inv_mask.all()
    np.testing.assert_allclose(back, rays / np.linalg.norm(rays, axis=1)[:, None], atol=2e-14)

    cam = CameraSpec(321, 181, yaw=17, pitch=-6, roll=4, hfov=84, lens=LensSpec(0.04, -0.02, 0.01, 1.5, -2.0))
    proj = ProjectionSpec(kind, 163, 200, 100)
    sx, sy = np.meshgrid([5.0, 90.0, 160.0, 310.0], [5.0, 80.0, 175.0])
    crays, cvalid = camera_rays(sx, sy, cam)
    tx, ty, cmask = project(crays, proj)
    assert cvalid.all() and cmask.all()
    tx.setflags(write=False)
    ty.setflags(write=False)
    mx, my, mmask = source_coordinates(tx, ty, cam, proj)
    assert mmask.all()
    np.testing.assert_allclose(mx, sx, atol=2e-8)
    np.testing.assert_allclose(my, sy, atol=2e-8)
    for index in np.ndindex(tx.shape):
        px, py, visible = source_coordinates(tx[index], ty[index], cam, proj)
        assert bool(visible) == bool(mmask[index])
        np.testing.assert_allclose([px, py], [mx[index], my[index]], atol=1e-12)
    gx, gy = np.meshgrid(np.arange(140, 260, 7), np.arange(30, 170, 9))
    whole = source_coordinates(gx, gy, cam, proj)
    pieces = [source_coordinates(gx[s:s + 4], gy[s:s + 4], cam, proj) for s in range(0, len(gx), 4)]
    for comp in range(3):
        np.testing.assert_allclose(np.concatenate([p[comp] for p in pieces]), whole[comp], equal_nan=True)


def test_camera_rays_lens_inversion_limits_and_immutability():
    cam = CameraSpec(200, 100, hfov=90)
    np.testing.assert_allclose(intrinsic_matrix(cam), [[100, 0, 99.5], [0, 100, 49.5], [0, 0, 1]])
    rays, mask = camera_rays([99.5, 199.5, -1], [49.5, 49.5, 49.5], cam)
    assert mask.tolist() == [True, False, False]
    np.testing.assert_allclose(rays[0], [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(camera_rays(99.5, 49.5, replace(cam, yaw=90))[0], [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(camera_rays(99.5, 49.5, replace(cam, pitch=90))[0], [0, -1, 0], atol=1e-15)
    np.testing.assert_allclose(rotation_matrix(replace(cam, yaw=27, pitch=-13, roll=19)), _indep_rot(27, -13, 19), atol=1e-15)

    mx, my, mask = source_coordinates([10, 20, -89.5], [20, 30, -29.5], cam, ProjectionSpec("rectilinear", 100, 10, 20))
    assert mask.all()
    np.testing.assert_allclose(mx, [99.5, 109.5, 0], atol=1e-12)
    np.testing.assert_allclose(my, [49.5, 59.5, 0], atol=1e-12)

    lcam = CameraSpec(201, 100, lens=LensSpec(0.04, -0.02, 0.01, 2, -3))
    sx, sy, valid = distort_points([100, 125, 150], [49.5, 49.5, 49.5], lcam)
    assert valid.all()
    np.testing.assert_allclose(sx, [102, 126.375, 152], atol=1e-12)
    np.testing.assert_allclose(sy, [46.5, 46.5, 46.5], atol=1e-12)
    ux, uy, uvalid = undistort_points(sx, sy, lcam)
    assert uvalid.all()
    np.testing.assert_allclose(ux, [100, 125, 150], atol=1e-9)
    mx2, my2, vis = source_coordinates(125, 49.5, lcam, ProjectionSpec("rectilinear", lcam.focal, 100, 49.5))
    assert bool(vis)
    np.testing.assert_allclose([mx2, my2], [126.375, 46.5], atol=1e-10)

    backing = np.arange(80, dtype=np.float64).reshape(10, 8) + 120
    original = backing.copy()
    backing.setflags(write=False)
    x, y = backing[::2, ::2], backing[1::2, 1::2]
    strided_camera = CameraSpec(401, 301, lens=LensSpec(0.02, 0.01, -0.005, -2, 3))
    dx, dy, v1 = distort_points(x, y, strided_camera)
    ux2, uy2, v2 = undistort_points(dx, dy, strided_camera)
    assert v1.all() and v2.all()
    np.testing.assert_allclose(ux2, x, atol=1e-9)
    np.testing.assert_allclose(uy2, y, atol=1e-9)
    np.testing.assert_array_equal(backing, original)

    for construct, message in (
        (lambda: LensSpec(a=np.nan), 'finite'),
        (lambda: LensSpec(a=1), 'derivative'),
        (lambda: CameraSpec(201, 101, lens=LensSpec(c=-1)), 'Noninvertible'),
        (lambda: ProjectionSpec('stereographic'), 'Unsupported'),
        (lambda: ProjectionSpec('rectilinear', 0), None),
    ):
        with pytest.raises(ValueError, match=message):
            construct()
    for hfov in (0, 180, -1, np.inf):
        with pytest.raises(ValueError):
            CameraSpec(100, 100, hfov=hfov)

    fcam = CameraSpec(101, 101, lens=LensSpec(a=-0.001))
    fx, fy, fv = distort_points([50, 50 + 7 * 50.5, np.inf], [50, 50, 50], fcam)
    assert fv.tolist() == [True, False, False] and np.isnan(fx[1:]).all() and np.isnan(fy[1:]).all()
    assert not bool(undistort_points(50 + 10 * 50.5, 50, fcam)[2])
    assert not project([[0, 0, -1], [0, 1, 0], [0, 0, 0]], ProjectionSpec())[2].any()
    for kind in ("cylindrical", "equirectangular"):
        assert not unproject([math.pi + 0.1, np.nan], [0, 0], ProjectionSpec(kind))[1].any()
        assert not bool(project([0, 1, 0], ProjectionSpec(kind))[2])
    assert not bool(unproject(0, math.pi / 2, ProjectionSpec("equirectangular"))[1])
    mx3, my3, v3 = source_coordinates(math.pi, 0, CameraSpec(101, 101), ProjectionSpec("equirectangular"))
    assert not bool(v3) and np.isnan(mx3) and np.isnan(my3)


@pytest.mark.parametrize("lens", [
    LensSpec(-0.012, -0.004, 0.008, 1.5, -2.0),
    LensSpec(0.03, -0.01, 0.02, -1.5, 2.0),
])
def test_native_radial_undistort_matches_python_fallback(monkeypatch, lens):
    from core import _native, mosaic_projection
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native mosaic kernels not built')
    assert hasattr(mod, 'of_mosaic_undistort_radial_f64')
    assert mosaic_projection._native_undistort_radial() is not None
    camera = CameraSpec(160, 120, lens=lens)
    cx, cy = camera.center
    gx, gy = np.meshgrid(np.linspace(-160, 320, 25), np.linspace(-140, 300, 21))
    x = np.concatenate((gx.ravel(), [np.nan, np.inf, -np.inf, 1000.0, cx + lens.shift_x]))
    y = np.concatenate((gy.ravel(), [0.0, 1.0, -1.0, 2.0, cy + lens.shift_y]))
    native_x, native_y, native_valid = undistort_points(x, y, camera)
    native_grid_x, native_grid_y, native_grid_valid = undistort_points(gx, gy, camera)
    assert native_grid_x.shape == native_grid_y.shape == native_grid_valid.shape == gx.shape
    assert native_grid_valid.dtype == np.bool_
    empty_x, empty_y, empty_valid = undistort_points([], [], camera)
    assert empty_x.shape == empty_y.shape == empty_valid.shape == (0,)
    monkeypatch.setattr(mosaic_projection, '_native_undistort_radial', lambda: None)
    fallback_x, fallback_y, fallback_valid = undistort_points(x, y, camera)
    assert native_valid.dtype == np.bool_
    np.testing.assert_array_equal(native_valid, fallback_valid)
    np.testing.assert_allclose(native_x, fallback_x, rtol=0, atol=1e-9, equal_nan=True)
    np.testing.assert_allclose(native_y, fallback_y, rtol=0, atol=1e-9, equal_nan=True)
    assert native_valid.any() and not native_valid.all()
    assert np.isnan(native_x[~native_valid]).all() and np.isnan(native_y[~native_valid]).all()
    assert native_x[-1] == pytest.approx(cx, abs=1e-9)
    assert native_y[-1] == pytest.approx(cy, abs=1e-9)


def test_native_radial_undistort_cancels_between_chunks():
    from core import _native
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native mosaic kernels not built')
    assert hasattr(mod, 'of_mosaic_undistort_radial_f64')
    camera = CameraSpec(160, 120, lens=LensSpec(-0.012, -0.004, 0.008, 1.5, -2.0))
    x = np.linspace(-120, 280, 70000)
    y = np.linspace(140, -100, 70000)
    polls = []
    with pytest.raises(InterruptedError):
        undistort_points(x, y, camera, cancel=lambda: polls.append(None) or len(polls) >= 3)
    assert len(polls) == 3


def test_camera_seeding_preserves_anchor_and_homographies():
    truth = [CameraSpec(640, 480, 23, -8, 11, 68), CameraSpec(800, 600, -17, 12, -6, 75), CameraSpec(600, 400, 35, 9, 4, 62)]
    seeds = [replace(c, yaw=0, pitch=0, roll=0) for c in truth]
    seeds[1] = truth[1]
    h01, h20 = _homography(truth[0], truth[1]) * -3.7, _homography(truth[2], truth[0]) * 0.23
    originals = h01.copy(), h20.copy()
    h01.setflags(write=False)
    h20.setflags(write=False)
    edges = [(2, 0, h20), (0, 1, h01)]
    res, rev = seed_cameras(seeds, edges, anchor=1), seed_cameras(seeds, reversed(edges), anchor=1)
    assert res[1] is seeds[1]
    for g, r, e in zip(res, rev, truth):
        np.testing.assert_allclose(rotation_matrix(g), _indep_rot(e.yaw, e.pitch, e.roll), atol=1e-12)
        assert g == r and g.hfov == e.hfov and g.lens == e.lens
    np.testing.assert_array_equal(h01, originals[0])
    np.testing.assert_array_equal(h20, originals[1])

    gimbal = [CameraSpec(100, 100), CameraSpec(100, 100, 25, 90, 13)]
    np.testing.assert_allclose(rotation_matrix(seed_cameras([gimbal[0], CameraSpec(100, 100)],
                                                            [(0, 1, _homography(*gimbal))])[1]),
                               _indep_rot(25, 90, 13), atol=1e-12)
    with pytest.raises(ValueError, match="connected"):
        seed_cameras([CameraSpec(100, 100)] * 3, [(0, 1, np.eye(3))])
    with pytest.raises(ValueError, match="singular"):
        seed_cameras([CameraSpec(100, 100)] * 2, [(0, 1, np.zeros((3, 3)))])


def test_camera_bundle_fit_recovers_fov_and_respects_rotation_bounds():
    f_truth, f_seeds, f_obs = _fit_fixture()
    snapshots = [(obs.points_i.copy(), obs.points_j.copy()) for obs in f_obs]
    fit = fit_cameras(f_seeds, f_obs)
    assert fit.cameras[0] is f_seeds[0] and fit.initial_rms > 10 and fit.final_rms < 1e-5
    assert _indep_cp_rms(fit.cameras, f_obs) < 1e-5 and fit.final_rms < fit.initial_rms / 1000
    for g, e in zip(fit.cameras, f_truth):
        np.testing.assert_allclose(rotation_matrix(g), rotation_matrix(e), atol=1e-7)
    for obs, (points_i, points_j) in zip(f_obs, snapshots):
        np.testing.assert_array_equal(obs.points_i, points_i)
        np.testing.assert_array_equal(obs.points_j, points_j)

    fov_fit = fit_cameras((f_seeds[0], replace(f_seeds[1], hfov=75), replace(f_seeds[2], hfov=69)), f_obs,
                          optimize_fov=True, fov_bounds=(40, 100), rotation_bounds=((-30, -30, -30), (30, 30, 30)))
    assert fov_fit.cameras[0] is f_truth[0] and fov_fit.final_rms < 1e-5
    for g, e in zip(fov_fit.cameras, f_truth):
        assert g.hfov == pytest.approx(e.hfov, abs=1e-5)
        np.testing.assert_allclose(rotation_matrix(g), rotation_matrix(e), atol=1e-7)

    d_truth, d_seeds, d_obs = _fit_fixture(distorted=True)
    d_fit = fit_cameras(d_seeds, d_obs)
    assert d_fit.final_rms < 1e-5
    for actual, expected in zip(d_fit.cameras, d_truth):
        assert actual.lens is expected.lens
        np.testing.assert_allclose(rotation_matrix(actual), rotation_matrix(expected), atol=1e-7)

    _, o_seeds, o_obs = _fit_fixture(outliers=True)
    o_fit = fit_cameras(o_seeds, o_obs, loss="cauchy", f_scale=1.0)
    assert _indep_cp_rms(o_fit.cameras, f_obs) < 0.2 and o_fit.final_rms < o_fit.initial_rms

    b_fit = fit_cameras(f_seeds, f_obs, rotation_bounds=((-1, -1, -1), (1, 1, 1)))
    assert b_fit.final_rms > 1
    for bef, aft in zip(f_seeds[1:], b_fit.cameras[1:]):
        for angle in ('yaw', 'pitch', 'roll'):
            assert abs(getattr(aft, angle) - getattr(bef, angle)) <= 1 + 1e-8


def test_camera_observation_snapshots_and_fit_errors():
    raw = np.arange(24, dtype=np.float64).reshape(6, 4)[:, ::2]
    pobs = PairObservation(0, 1, raw, raw)
    expected = raw.copy()
    raw[:] = -9
    np.testing.assert_array_equal(pobs.points_i, expected)
    np.testing.assert_array_equal(pobs.points_j, expected)
    with pytest.raises(ValueError):
        pobs.points_i.setflags(write=True)
    with pytest.raises(ValueError):
        pobs.points_j[0, 0] = -1
    for spec, attr in ((LensSpec(), "a"), (CameraSpec(100, 100), "yaw"), (ProjectionSpec(), "focal")):
        with pytest.raises(FrozenInstanceError):
            setattr(spec, attr, 12)

    _, f_seeds, f_obs = _fit_fixture()
    cam0 = CameraSpec(100, 100)
    with pytest.raises(ValueError):
        fit_cameras([cam0, cam0], [])
    with pytest.raises(ValueError, match="source frame"):
        fit_cameras([cam0, cam0], [(0, 1, [[-1, 2]] * 3, [[2, 2]] * 3)])
    with pytest.raises(ValueError, match="rank deficient"):
        fit_cameras([cam0, cam0], [(0, 1, np.array([[49.5, 49.5]] * 8), np.array([[49.5, 49.5]] * 8))])
    with pytest.raises(ValueError, match="strictly inside"):
        fit_cameras(f_seeds, f_obs, optimize_fov=True, fov_bounds=(80, 100))
    with pytest.raises(RuntimeError, match="failed"):
        fit_cameras(f_seeds, f_obs, max_nfev=1)


def test_camera_cancellation_before_and_during_solver():
    _, f_seeds, f_obs = _fit_fixture()
    cam0 = CameraSpec(100, 100)
    with pytest.raises(InterruptedError):
        source_coordinates([0, 1], [0, 1], cam0, ProjectionSpec(), cancel=lambda: True)
    with pytest.raises(InterruptedError):
        seed_cameras(f_seeds, [], cancel=lambda: True)
    with pytest.raises(InterruptedError):
        fit_cameras(f_seeds, f_obs, cancel=lambda: True)
    calls = 0
    def cancel_6():
        nonlocal calls
        calls += 1
        return calls >= 6
    with pytest.raises(InterruptedError):
        undistort_points([70, 100, 130], [40, 50, 60], CameraSpec(200, 100, lens=LensSpec(a=0.01)), cancel=cancel_6)
    assert calls == 6
    calls = 0
    def cancel_30():
        nonlocal calls
        calls += 1
        return calls >= 30
    with pytest.raises(InterruptedError):
        fit_cameras(f_seeds, f_obs, cancel=cancel_30)
    assert calls == 30


# ==================== Mosaic Control Point & Mask Editors ====================

def _ed_frames(count=3):
    return tuple(MosaicFrame(str(i), np.zeros((160, 320, 3), np.uint8), np.zeros((20, 40, 3), np.uint8))
                 for i in range(count))


def _click_native(view, point):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtTest import QTest

    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.mapFromScene(QPointF(*point)))
    return 1.1 / abs(view.transform().m11())


def test_mosaic_control_points_and_mask_editors(qapp, monkeypatch):
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QMessageBox, QStyle, QStyleOptionViewItem
    from dialogs.mosaic_control_points import MosaicControlPointsDialog
    from dialogs.mosaic_mask import MosaicMaskDialog

    frames = _ed_frames()
    dlg = MosaicControlPointsDialog(frames, (np.eye(3),) * 3, ())
    dlg.show()
    qapp.processEvents()
    dlg.preview_a.scale(1.4, 1.4)
    dlg.preview_b.scale(1.8, 1.8)
    tol_a, tol_b = _click_native(dlg.preview_a, (110.0, 70.0)), _click_native(dlg.preview_b, (125.0, 85.0))
    assert dlg.add_pair.isEnabled()
    QTest.mouseClick(dlg.add_pair, Qt.MouseButton.LeftButton)
    cp = dlg.points[0]
    assert len(dlg.points) == 1 and cp.point_a == pytest.approx((110.0, 70.0), abs=tol_a)
    assert cp.point_b == pytest.approx((125.0, 85.0), abs=tol_b) and (cp.frame_a, cp.frame_b, cp.source, cp.weight) == (0, 1, 'manual', 2.0)
    assert any(m[1] for m in dlg.preview_a._markers)
    dlg.close()

    points = tuple(MosaicControlPoint(0, 1, (20.0 + i, 30), (30.0 + i, 30)) for i in range(10)) + (
        MosaicControlPoint(0, 2, (100, 80), (150, 80)),)
    dlg2 = MosaicControlPointsDialog(frames, (np.eye(3),) * 3, points)
    dlg2.show()
    qapp.processEvents()
    emitted = []
    dlg2.pointsChanged.connect(emitted.append)
    opt = QStyleOptionViewItem()
    opt.initFrom(dlg2.table)
    opt.rect = dlg2.table.visualItemRect(dlg2.table.item(0, 0))
    opt.features = QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
    opt.checkState = Qt.CheckState.Checked
    cb_rect = dlg2.table.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, dlg2.table)
    QTest.mouseClick(dlg2.table.viewport(), Qt.MouseButton.LeftButton, pos=cb_rect.center())
    assert not dlg2.points[0].enabled and points[0].enabled
    dlg2.table.item(0, 3).setText('22.5, 33.25')
    assert dlg2.points[0].point_a == (22.5, 33.25) and points[0].point_a == (20.0, 30.0)
    dlg2.table.item(0, 2).setText('2')
    assert dlg2.points[0].frame_b == 2
    QTest.mouseClick(dlg2.delete_nonadjacent, Qt.MouseButton.LeftButton)
    assert len(dlg2.points) == 9 and all(abs(p.frame_a - p.frame_b) == 1 for p in dlg2.points)
    QTest.mouseClick(dlg2.delete_worst, Qt.MouseButton.LeftButton)
    dlg2.table.selectRow(0)
    QTest.mouseClick(dlg2.delete_selected, Qt.MouseButton.LeftButton)
    assert len(dlg2.points) == 7 and emitted[-1] == dlg2.points

    cancelled = []
    dlg2.cancelRequested.connect(lambda: cancelled.append(True))
    dlg2.set_busy(True)
    assert not dlg2.table.isEnabled() and not dlg2.optimize.isEnabled()
    dlg2.close()
    qapp.processEvents()
    assert cancelled == [True] and dlg2.isVisible()
    dlg2.set_busy(False)
    assert not dlg2.isVisible()

    # Bounds rejection
    small_frames = _ed_frames(2) + (MosaicFrame('small', np.zeros((60, 80, 3), np.uint8), np.zeros((15, 20, 3), np.uint8)),)
    pt = MosaicControlPoint(0, 1, (250, 100), (250, 100))
    dlg3 = MosaicControlPointsDialog(small_frames, (np.eye(3),) * 3, (pt,))
    warnings = []
    with monkeypatch.context() as m:
        m.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
        dlg3.table.item(0, 2).setText('2')
        assert dlg3.points == (pt,) and all(v in warnings[-1] for v in ('250', '100', '80', '60'))
        dlg3.table.item(0, 2).setText('99')
        assert dlg3.points == (pt,) and all(v in warnings[-1] for v in ('99', '0', '2'))
    dlg3.close()

    # Mask dialog cancel + apply
    prev = np.zeros((100, 150, 3), np.uint8)
    mdlg = MosaicMaskDialog(prev, (200000, 300000))
    mdlg.show()
    qapp.processEvents()
    mdlg.canvas.scale(1.3, 1.3)
    mdlg.radius.setValue(1200)
    tol = _click_native(mdlg.canvas, (135000.0, 95000.0))
    x, y, rad, inc = mdlg.strokes[0]
    assert (x, y) == pytest.approx((135000.0, 95000.0), abs=tol) and (rad, inc) == (1200, False)
    assert (mdlg._overlay.height(), mdlg._overlay.width()) == prev.shape[:2] and mdlg._overlay.sizeInBytes() == 100 * 150 * 4
    QTest.mouseClick(mdlg.buttons.button(QDialogButtonBox.StandardButton.Cancel), Qt.MouseButton.LeftButton)
    assert mdlg.result() == QDialog.DialogCode.Rejected

    base = np.zeros((80, 120), np.uint8)
    mdlg2 = MosaicMaskDialog(np.zeros((80, 120, 3), np.uint8), (800, 1200), base)
    mdlg2.show()
    qapp.processEvents()
    QTest.mouseClick(mdlg2.clear_button, Qt.MouseButton.LeftButton)
    assert mdlg2.clear_base and mdlg2.strokes == []
    QTest.mouseClick(mdlg2.include, Qt.MouseButton.LeftButton)
    mdlg2.radius.setValue(30)
    _click_native(mdlg2.canvas, (550.0, 350.0))
    assert mdlg2.strokes[0][2:] == (30.0, True)
    QTest.mouseClick(mdlg2.buttons.button(QDialogButtonBox.StandardButton.Apply), Qt.MouseButton.LeftButton)
    assert mdlg2.result() == QDialog.DialogCode.Accepted and mdlg2.clear_base

    # Multi-pair interactive CP editor inside MosaicDialog
    with _mosaic_dialog(qapp) as (dialog, _, _):
        dialog._append_frames([make_frame(str(i), np.zeros((80, 96, 3), np.uint8)) for i in range(2)])
        dialog.show()
        failures = []
        def add_pairs():
            editor = dialog._cp_dialog
            try:
                for p in ((15, 15), (65, 55)):
                    _click_native(editor.preview_a, p)
                    _click_native(editor.preview_b, p)
                    QTest.mouseClick(editor.add_pair, Qt.MouseButton.LeftButton)
                    assert editor.preview_a.isEnabled() and editor.preview_b.isEnabled()
                assert len(editor.points) == 2
            except Exception as err:
                failures.append(err)
            finally:
                editor.reject()
        QTimer.singleShot(0, add_pairs)
        QTest.mouseClick(dialog.cp_button, Qt.MouseButton.LeftButton)
        assert not failures and len(dialog.control_points) == 2


def test_mosaic_preview_fit_masks_camera_validation_and_pixel_centers(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QPointF, QTimer
    from PyQt6.QtWidgets import QMessageBox
    from dialogs.mosaic_control_points import MosaicControlPointsDialog
    from dialogs.mosaic_mask import MosaicMaskDialog
    from locales import trans

    with _mosaic_dialog(qapp) as (dialog, _, _):
        dialog._append_frames([make_frame('source', np.full((80, 96, 3), 100, np.uint8))])
        dialog.items[0].setPos(5000, 3000)
        dialog.show()
        qapp.processEvents()
        dialog.items[0].setVisible(False)
        dialog._preview_item = dialog.scene.addPixmap(cv2_to_pixmap(np.full((40, 60, 3), 220, np.uint8)))
        dialog._preview_item.setPos(-250, -100)
        dialog._fit()
        vc, center = dialog.canvas.mapFromScene(dialog._preview_item.sceneBoundingRect().center()), dialog.canvas.viewport().rect().center()
        assert abs(vc.x() - center.x()) <= 2 and abs(vc.y() - center.y()) <= 2
        dialog._show_placement()
        sc = dialog.canvas.mapFromScene(dialog.items[0].sceneBoundingRect().center())
        assert dialog.items[0].isVisible() and abs(sc.x() - center.x()) <= 2 and abs(sc.y() - center.y()) <= 2

    with _mosaic_dialog(qapp) as (dialog, _, _):
        frame = make_frame('source', np.full((48, 64, 3), 160, np.uint8))
        dialog._append_frames([frame])
        editor = MosaicMaskDialog(frame.preview, frame.image.shape[:2], parent=dialog)
        path = tmp_path / 'mask.png'
        assert imwrite_auto(str(path), np.full((48, 64), 255, np.uint8))
        orig_bytes = path.read_bytes()
        warnings = []
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
        monkeypatch.setattr('dialogs.mosaic.FileDialog.getSaveFileName', lambda *a, **kw: (str(path), ''))
        try:
            dialog._import_mask(str(path), frame, editor)
            wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
            np.testing.assert_array_equal(dialog._mask_imported, 255)
            dialog._save()
            wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
            assert path.read_bytes() == orig_bytes and len(warnings) == 1
        finally:
            editor.close()
            editor.deleteLater()

    old_lang = trans.current_lang
    trans.set_language('fr')
    with _mosaic_dialog(qapp) as (dialog, _, _):
        frame = make_frame('source', np.full((48, 64, 3), 160, np.uint8))
        dialog._append_frames([frame])
        editor = MosaicMaskDialog(frame.preview, frame.image.shape[:2], parent=dialog)
        bad_mask = tmp_path / 'wrong-size.png'
        assert imwrite_auto(str(bad_mask), np.full((32, 64), 255, np.uint8))
        warnings = []
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
        try:
            dialog._import_mask(str(bad_mask), frame, editor)
            wait_until(lambda: dialog.worker is None, qapp=qapp, timeout=10)
            assert dialog.worker is None and len(warnings) == 1 and dialog._mask_imported is None
            assert 'Le masque doit avoir les mêmes dimensions que l’image d’origine.' in warnings[0]
        finally:
            editor.close()
            trans.set_language(old_lang)

    with _mosaic_dialog(qapp) as (dialog, _, dlg_mod):
        warnings, opened = [], []
        monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
        dialog._append_frames([make_frame(str(i), np.zeros((48, 64, 3), np.uint8)) for i in range(2)])
        dialog.settings.projection.setCurrentIndex(1)
        dialog.settings._camera['a'].setValue(1)
        dialog._edit_control_points()
        assert len(warnings) == 1 and dialog._cp_dialog is None and dialog.settings._camera['a'].value() == 1
        dialog.settings._camera['a'].setValue(0)
        QTimer.singleShot(0, lambda: (opened.append(isinstance(dialog._cp_dialog, MosaicControlPointsDialog)), dialog._cp_dialog.reject()))
        dialog._edit_control_points()
        assert opened == [True] and len(warnings) == 1 and len(dialog.frames) == 2

        plan = SimpleNamespace(size=(1025, 513), origin=(-11, 7))
        monkeypatch.setattr(dlg_mod, 'plan_mosaic', lambda *a, **kw: plan)
        monkeypatch.setattr(dlg_mod, 'preview_mosaic', lambda *a, **kw: np.zeros((257, 513, 3), np.uint8))
        monkeypatch.setattr(dialog, '_run', lambda op, _s, comp: comp(op(lambda: False, lambda *_: None)))
        dialog._preview()
        pt = dialog._preview_item.mapToScene(QPointF(2.5, 3.5))
        assert pt.x() == pytest.approx(-11 + 2.5 * 2 - .5) and pt.y() == pytest.approx(7 + 3.5 * 2 - .5)


@pytest.mark.parametrize('matrix', [
    np.eye(3),
    np.array([[2., 0., 31.], [0., 2., -14.], [0., 0., 1.]]),
    np.array([[0., -2., 31.], [2., 0., -14.], [0., 0., 1.]]),
])
def test_layout_pixmap_uses_native_pixel_centers(qapp, matrix):
    from PyQt6.QtCore import QPointF

    with _mosaic_dialog(qapp) as (dialog, _, _):
        dialog._append_frames([MosaicFrame('source', np.zeros((80, 120, 3), np.uint8), np.zeros((8, 12, 3), np.uint8))])
        dialog.transforms = [matrix.copy()]
        dialog._rebuild()
        actual = dialog.items[0].mapToScene(QPointF(2.5, 3.5))
        expected = matrix @ np.array([2.5 * 10 - .5, 3.5 * 10 - .5, 1.])
        assert actual.x() == pytest.approx(expected[0]) and actual.y() == pytest.approx(expected[1])
        dialog.items[0].setPos(31, -14)
        np.testing.assert_allclose(dialog._current_transforms()[0][:2, 2], matrix[:2, 2] + [31, -14])


# ==================== HDR Calibration & Fusion ====================

def _hdr_response(gamma=2.0):
    z = np.arange(256, dtype=np.float64) / 255.0
    return ResponseModel(np.repeat((gamma * np.log(np.maximum(z, 1e-8)))[:, None], 3, axis=1))


def _hdr_srgb(linear):
    val = np.clip(linear, 0, 1)
    return np.where(val <= 0.0031308, 12.92 * val, 1.055 * val ** (1 / 2.4) - 0.055)


def _hdr_linear(enc):
    return np.where(enc <= 0.04045, enc / 12.92, ((enc + 0.055) / 1.055) ** 2.4)


def _hdr_gray(values):
    return np.repeat(np.asarray(values)[..., None], 3, axis=-1)


def _ref_mertens_level_one(images, masks, spec):
    num, den = np.zeros_like(images[0], dtype=np.float64), np.zeros(images[0].shape[:2], dtype=np.float64)
    for img, m in zip(images, masks):
        gray = img @ np.array([0.0722, 0.7152, 0.2126])
        pad = np.pad(gray, 1, mode="reflect")
        contrast = np.abs(pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:] - 4 * gray) / 4
        sat = np.sqrt(np.mean((img - img.mean(axis=2, keepdims=True)) ** 2, axis=2))
        exp = np.exp(-np.sum((img - spec.exposure_target) ** 2, axis=2) / (2 * spec.exposure_sigma ** 2))
        w = (contrast ** spec.contrast_weight * sat ** spec.saturation_weight * exp ** spec.exposure_weight + 1e-12) * m
        num += img * w[..., None]
        den += w
    return num / den[..., None]


def test_hdr_response_calibration_and_errors():
    times = (1 / 16, 1 / 4, 1.0, 4.0)
    samples = np.clip(np.sqrt(np.asarray(times)[:, None, None] * np.geomspace(0.01, 4.0, 192)[None, :, None] * np.array([0.8, 1.0, 1.2])), 0, 1)
    original = samples.copy()
    samples.setflags(write=False)
    model = fit_response(samples, times, smoothness=20)
    np.testing.assert_array_equal(samples, original)
    np.testing.assert_allclose(model.log_response[128], 0, atol=1e-12)
    for ch in range(3):
        ratio = np.interp(0.8, np.arange(256) / 255, model.log_response[:, ch]) - np.interp(0.16, np.arange(256) / 255, model.log_response[:, ch])
        assert ratio == pytest.approx(np.log(25.0), abs=0.12)
    with pytest.raises(ValueError):
        model.log_response.setflags(write=True)

    t3 = (0.125, 0.5, 2.0)
    s3 = _hdr_gray(np.clip(np.sqrt(np.asarray(t3)[:, None] * np.geomspace(0.03, 1.0, 600)), 0, 1))
    idx = np.linspace(0, 599, 256, dtype=np.int64)
    np.testing.assert_array_equal(fit_response(s3, t3).log_response, fit_response(s3[:, idx], t3).log_response)
    noisy = s3[:, idx].copy()
    noisy[1] = np.clip(noisy[1] + (0.008 * np.sin(np.arange(256) * 1.9))[:, None], 0, 1)
    weak, strong = fit_response(noisy, t3, smoothness=0.5), fit_response(noisy, t3, smoothness=80)
    assert np.linalg.norm(np.diff(strong.log_response[12:244], n=2, axis=0)) < np.linalg.norm(np.diff(weak.log_response[12:244], n=2, axis=0))

    valid = _hdr_gray(np.array([[0.1, 0.2], [0.2, 0.4]]))
    for s_bad, t_bad in ((valid, (1, 1)), (valid, (1,)), (valid, (0, 1)), (valid, (1, np.nan)),
                         (np.zeros((2, 8, 3)), (1, 2)), (np.ones((2, 8, 3)), (1, 2)), (np.full((2, 8, 3), 0.4), (1, 2)),
                         (np.zeros((2, 0, 3)), (1, 2)), (np.zeros((2, 4)), (1, 2)), (np.full((2, 4, 3), np.nan), (1, 2))):
        with pytest.raises(ValueError):
            fit_response(s_bad, t_bad)
    with pytest.raises(ValueError):
        fit_response(valid, (1, 2), smoothness=0)

    samples = _hdr_gray(np.clip(np.sqrt(np.asarray(t3)[:, None] * np.geomspace(0.02, 1, 80)), 0, 1))
    original = samples.copy()
    polls = []
    with pytest.raises(InterruptedError):
        fit_response(samples, t3, should_cancel=lambda: polls.append(None) or len(polls) >= 30)
    assert len(polls) == 30
    np.testing.assert_array_equal(samples, original)


def test_hdr_debevec_and_exposure_fusion():
    energy = np.geomspace(0.01, 32.0, 128)[None, :]
    times = (1 / 64, 1 / 8, 1.0)
    imgs = [_hdr_gray(np.clip(np.sqrt(energy * t), 0, 1)).astype(np.float32) for t in times]
    spec = HDRSpec(mode="debevec", exposure_times=times, tone_key=0.04, tone_white=10)
    out, opac = merge_hdr_tile(imgs, spec, response=_hdr_response())
    x = spec.tone_key * energy
    np.testing.assert_allclose(out[..., 0], _hdr_srgb(x * (1 + x / spec.tone_white**2) / (1 + x)), atol=2e-4, rtol=3e-4)
    assert np.all(np.diff(out[0, :, 0]) > 0)
    np.testing.assert_array_equal(opac, np.ones_like(energy, dtype=np.float32))
    np.testing.assert_array_equal(merge_hdr_tile([im[:, 31:57] for im in imgs], spec, response=_hdr_response())[0], out[:, 31:57])
    for chg in (replace(spec, tone_key=0.1), replace(spec, tone_white=2)):
        assert float(merge_hdr_tile(imgs, chg, response=_hdr_response())[0][0, -1, 0]) > float(out[0, -1, 0])

    low = (2 / 255) ** 2
    e2, t2 = np.geomspace(low, 32.0, 100)[None, :], (1 / 128, 1 / 32, 1.0)
    u8_imgs = [_hdr_gray(np.rint(np.clip(np.sqrt(e2 * t), 0, 1) * 255).astype(np.uint8)) for t in t2]
    assert np.all(u8_imgs[0][:, 0] == 0) and np.all(u8_imgs[-1][:, -1] == 255)
    o2, _ = merge_hdr_tile(u8_imgs, HDRSpec(mode="debevec", exposure_times=t2, tone_key=0.03, tone_white=10), response=_hdr_response())
    mapped = _hdr_linear(o2[..., 0].astype(np.float64))
    recov = (2 * mapped / (1 - mapped + np.sqrt((1 - mapped)**2 + 4 * mapped / 100))) / 0.03
    ratio = recov[0, -1] / recov[0, 0]
    assert ratio > 255**2 and ratio / (32 / low) == pytest.approx(1.0, abs=0.08) and recov[0, 50] > recov[0, 20] * 10

    z = (64 / 255, 128 / 255)
    f_out, f_op = merge_hdr_tile([np.full((3, 4, 3), v, np.float32) for v in z],
                                 HDRSpec(mode="debevec", exposure_times=(1.0, 2.0), tone_key=0.5, tone_white=4),
                                 alpha=[np.full((3, 4), v, np.float32) for v in (0.25, 0.75)], response=_hdr_response())
    w = np.array([min(v, 1 - v) * 2 for v in z]) * [0.25, 0.75]
    rad = np.exp(np.dot(w, np.log(np.array(z)**2 / (1.0, 2.0))) / w.sum())
    np.testing.assert_allclose(f_out, _hdr_srgb(0.5 * rad * (1 + 0.5 * rad / 16) / (1 + 0.5 * rad)), atol=1e-7)
    np.testing.assert_allclose(f_op, 0.8125, atol=1e-7)

    c_out, _ = merge_hdr_tile([np.ones((2, 2, 3), np.float32)] * 2,
                              HDRSpec(mode="debevec", exposure_times=(1, 4), tone_key=0.2, tone_white=4), response=_hdr_response())
    np.testing.assert_allclose(c_out, _hdr_srgb(0.1 * (1 + 0.1 / 16) / (1 + 0.1)), atol=1e-7)
    for b_spec, b_resp in ((HDRSpec(mode="debevec"), _hdr_response()), (HDRSpec(mode="debevec", exposure_times=(1,)), None),
                           (HDRSpec(mode="debevec", exposure_times=(1, 2)), _hdr_response())):
        with pytest.raises(ValueError):
            merge_hdr_tile([np.full((4, 4, 3), 0.5, np.float32)], b_spec, response=b_resp)

    # Exposure fusion
    yy, xx = np.mgrid[:9, :11]
    pat = ((xx + yy) % 2) * 2 - 1
    m_imgs = [np.stack([0.15 + 0.04 * pat, 0.28 + 0.06 * pat, 0.45 + 0.08 * pat], axis=2),
              np.stack([0.7 + 0.1 * pat, 0.55 + 0.03 * pat, 0.4 + 0.06 * pat], axis=2)]
    masks = [np.full((9, 11), 0.4), np.full((9, 11), 0.8)]
    base = HDRSpec(mode="exposure_fusion", levels=1)
    baseline = None
    for i, sp in enumerate((base, replace(base, contrast_weight=0), replace(base, saturation_weight=0),
                            replace(base, exposure_weight=0), replace(base, exposure_sigma=0.35), replace(base, exposure_target=0.7))):
        res, _ = merge_hdr_tile(m_imgs, sp, alpha=masks)
        np.testing.assert_allclose(res, _ref_mertens_level_one(m_imgs, masks, sp), atol=8e-6, rtol=2e-5)
        if i == 0:
            baseline = res
        else:
            assert float(np.max(np.abs(res - baseline))) > 1e-4

    yy2, xx2 = np.mgrid[:64, :128]
    stripes = (xx2 % 4 < 2).astype(np.float32) * 2 - 1
    en = np.where(xx2 < 64, 0.04 + 0.015 * stripes, 0.8 + 0.15 * stripes)[..., None] * np.array([0.8, 1.0, 0.9], np.float32)
    short, long = np.clip(en, 0, 1).astype(np.float32), np.clip(8 * en, 0, 1).astype(np.float32)
    fused, _ = merge_hdr_tile([short, long], HDRSpec(mode="exposure_fusion", levels=5))
    detail = lambda im, l, r: float(np.mean(im[8:-8, l:r, 1] * stripes[8:-8, l:r]))
    assert detail(fused, 8, 48) > 2 * detail(short, 8, 48) and detail(fused, 80, 120) > 0.05 and detail(long, 80, 120) == 0.0
    assert float(np.max(np.abs(merge_hdr_tile([short, long], HDRSpec(mode="exposure_fusion", levels=1))[0] - fused))) > 1e-4

    mid_out, _ = merge_hdr_tile([np.full((8, 8, 3), 0.45, np.float32), np.full((8, 8, 3), 0.95, np.float32)],
                                HDRSpec(mode="exposure_fusion", contrast_weight=0, saturation_weight=0, levels=3))
    assert 0.44 < float(mid_out.mean()) < 0.50


def test_hdr_precision_opacity_and_input_ownership():
    u16_img = _hdr_gray(np.repeat(np.arange(32768, 32784, dtype=np.uint16)[None, :], 7, axis=0))
    for mode in ("off", "exposure_fusion", "debevec"):
        sp = HDRSpec(mode=mode, exposure_times=(1,), levels=4, tone_key=1)
        resp = _hdr_response() if mode == "debevec" else None
        out, _ = merge_hdr_tile([u16_img], sp, response=resp)
        np.testing.assert_allclose(out, merge_hdr_tile([u16_img.astype(np.float32) / 65535], sp, response=resp)[0], atol=1e-7)
        assert np.all(np.diff(out[3, :, 1]) > 1e-6)

    y, x = np.mgrid[:17, :19]
    orig = np.stack([0.25 + x / 80, 0.3 + y / 80, np.full(x.shape, 0.4)], axis=2).astype(np.float32)
    masks = [np.full(x.shape, 0.25, np.float32), np.where(x < 9, 0.75, 0).astype(np.float32)]
    masks[0][-1, -1] = masks[1][-1, -1] = 0
    dark, bright = orig.copy(), orig.copy()
    dark[masks[1] == 0], bright[masks[1] == 0] = 0, 1
    for mode in ("off", "exposure_fusion", "debevec"):
        sp = HDRSpec(mode=mode, exposure_times=(1, 1), levels=4)
        resp = _hdr_response() if mode == "debevec" else None
        r1, op1 = merge_hdr_tile([orig, dark], sp, alpha=masks, response=resp)
        r2, op2 = merge_hdr_tile([orig, bright], sp, alpha=masks, response=resp)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(op1, op2)
        np.testing.assert_allclose(op1[:-1, :9], 0.8125)
        assert float(op1[-1, -1]) == 0 and np.all(r1[-1, -1] == 0)

    out_f, op_f = merge_hdr_tile([np.full((2, 3, 3), 0.2, np.float32), np.full((2, 3, 3), 0.8, np.float32)],
                                 HDRSpec(), alpha=[np.full((2, 3), 0.25), np.full((2, 3), 0.75)])
    np.testing.assert_allclose(out_f, 0.65, atol=1e-7)
    np.testing.assert_allclose(op_f, 0.8125, atol=1e-7)
    tiny, cov = merge_hdr_tile([np.full((2, 3, 3), 0.2, np.float32)], HDRSpec(), alpha=[np.full((2, 3), 1e-10)])
    np.testing.assert_allclose(tiny, 0.2, atol=1e-7)
    np.testing.assert_allclose(cov, 1e-10, rtol=1e-6, atol=0)

    times = [1.0]
    sp_frozen = HDRSpec(mode="exposure_fusion", exposure_times=times, levels=3)
    times[0] = 100
    assert sp_frozen.exposure_times == (1.0,)
    with pytest.raises(FrozenInstanceError):
        sp_frozen.tone_key = 1
    response_source = np.zeros((256, 3))
    response = ResponseModel(response_source)
    response_source[:] = 100
    np.testing.assert_array_equal(response.log_response, 0)
    with pytest.raises(ValueError):
        response.log_response[0, 0] = 1
    with pytest.raises(ValueError):
        response.log_response.setflags(write=True)

    image = np.arange(20 * 24 * 3, dtype=np.uint16).reshape(20, 24, 3)[::2, ::-2]
    mask = np.linspace(0, 1, 20 * 24, dtype=np.float32).reshape(20, 24)[::2, ::-2]
    image.setflags(write=False)
    mask.setflags(write=False)
    original_image, original_mask = image.copy(), mask.copy()
    merge_hdr_tile([image], sp_frozen, alpha=[mask])
    np.testing.assert_array_equal(image, original_image)
    np.testing.assert_array_equal(mask, original_mask)


@pytest.mark.parametrize('mode, poll_limit', [
    ('off', 1), ('debevec', 1), ('debevec', 8), ('exposure_fusion', 20),
])
def test_hdr_merge_cancels_before_and_during_processing(mode, poll_limit):
    image = np.full((65, 67, 3), 0.4, np.float32)
    original = image.copy()
    spec = HDRSpec(mode=mode, exposure_times=(1, 2), levels=5)
    response = _hdr_response() if mode == 'debevec' else None
    polls = []
    with pytest.raises(InterruptedError):
        merge_hdr_tile([image, image], spec, response=response,
                       should_cancel=lambda: polls.append(None) or len(polls) >= poll_limit)
    assert len(polls) == poll_limit
    np.testing.assert_array_equal(image, original)


def test_hdr_rejects_invalid_options_and_inputs():
    for kw in ({"mode": "unknown"}, {"levels": 0}, {"levels": 2.5}, {"contrast_weight": -1}, {"saturation_weight": np.nan},
               {"exposure_weight": -1}, {"exposure_sigma": 0}, {"exposure_target": 2}, {"tone_key": 0},
               {"tone_white": np.inf}, {"exposure_times": (0,)}):
        with pytest.raises(ValueError):
            HDRSpec(**kw)
    p4 = np.full((4, 5, 3), 0.5, np.float32)
    for ims, al in (([], None), ([p4, p4[:2]], None), ([p4.astype(np.int16)], None), ([p4 * 3], None),
                    ([p4 * np.nan], None), ([p4], []), ([p4], [np.ones((4, 4))]), ([p4], [np.full((4, 5), -0.1)])):
        with pytest.raises(ValueError):
            merge_hdr_tile(ims, HDRSpec(), alpha=al)
    with pytest.raises(ValueError):
        ResponseModel(np.zeros((255, 3)))


# ==================== Seam Finding & Laplacian Blend ====================

def _render_seam_tiles(tile_size, band=12, identical=False):
    height, width, origin = 81, 177, (-13, 7)
    labels = np.ones((21, 45), np.uint16)
    labels[:, 22:] = 2
    output = np.empty((height, width, 3), np.uint16)
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            w, h = min(tile_size, width - x), min(tile_size, height - y)
            (x0, y0, x1, y1), crop = expanded_tile(x, y, w, h, width, height, levels=4, band=band)
            shape = (y1 - y0, x1 - x0)
            samples = [
                (np.full((*shape, 3), val / 65535, np.float32), np.ones(shape, np.float32),
                 label_weight(labels, idx, origin=origin, scale=4, x=origin[0] + x0, y=origin[1] + y0,
                              width=shape[1], height=shape[0], band=band))
                for idx, val in enumerate((12001, 12001 if identical else 43003))
            ]
            colors, _ = blend_tiles(samples, shape=shape, levels=4)
            output[y:y + h, x:x + w] = np.rint(np.clip(colors[crop], 0, 1) * 65535)
    return output


def test_seams_and_laplacian_blending():
    height, width = 96, 120
    expected_path = np.rint(48 + 17 * np.sin(np.arange(height) * np.pi / 40)).astype(int)
    first, second = np.zeros((height, width, 3), np.float32), np.ones((height, width, 3), np.float32)
    for y, target in enumerate(expected_path):
        second[y, target - 24 - 2:target - 24 + 3] = 0
    alpha = np.ones((height, width), np.float32)
    labels = build_labels([LowSample(0, first, alpha, (0, 0)), LowSample(1, second, alpha, (24, 0))],
                          (height, 144), SeamSpec(precision=1, cost='color'))
    path = np.array([24 + np.flatnonzero(row[24:120] == 2)[0] for row in labels])
    assert np.ptp(path) > 25 and np.max(np.abs(path - expected_path)) <= 5
    assert np.all(labels[:, :24] == 1) and np.all(labels[:, 120:] == 2)

    cols = np.full((40, 80, 3), 0.4, np.float32)
    a40 = np.ones((40, 80), np.float32)
    hole = a40.copy()
    hole[10:20, 20:30] = 0
    l2 = build_labels([LowSample(0, cols, a40, (0, 0)), LowSample(1, cols, hole, (40, 0)),
                       LowSample(2, cols, a40, (100, 0))], (40, 180), SeamSpec(precision=1))
    assert not np.any(l2[10:20, 60:70] == 2) and np.all(l2[:, 120:] == 3) and np.all(l2[:, :40] == 1)

    exp_tile = _render_seam_tiles(177)
    for ts in (32, 37, 64, 128):
        np.testing.assert_array_equal(_render_seam_tiles(ts), exp_tile)
    assert exp_tile[40, 0, 0] == 12001 and exp_tile[40, -1, 0] == 43003
    assert np.any(_render_seam_tiles(32, 4) != _render_seam_tiles(32, 24))
    ident = _render_seam_tiles(32, 4, True)
    np.testing.assert_array_equal(ident, _render_seam_tiles(64, 24, True))
    np.testing.assert_array_equal(ident, np.full(ident.shape, 12001, np.uint16))

    c1 = np.full((29, 41, 3), (1001, 2003, 3007), np.float32) / 65535
    a1 = np.full((29, 41), 200 / 255, np.float32)
    act1, op1 = blend_tiles([(c1, a1, np.full(a1.shape, 0.15, np.float32))], shape=a1.shape)
    np.testing.assert_array_equal(np.rint(act1 * 65535), np.broadcast_to([1001, 2003, 3007], c1.shape))
    np.testing.assert_array_equal(op1, a1)

    sh = (64, 128)
    wa = np.zeros(sh, np.float32)
    wa[:, :64] = 1
    items = [(np.full((*sh, 3), 0.2, np.float32), np.ones(sh, np.float32), wa),
             (np.full((*sh, 3), 0.8, np.float32), np.ones(sh, np.float32), 1 - wa)]
    direct, _ = blend_tiles(iter(items), shape=sh, mode='feather')
    blended, _ = blend_tiles(iter(items), shape=sh, levels=5)
    assert direct[32, 64, 0] - direct[32, 63, 0] > 0.5 and np.max(np.abs(np.diff(blended[32, :, 0]))) < 0.1
    assert blended[32, 10, 0] < 0.25 and blended[32, -10, 0] > 0.75

    im0, al0 = blend_tiles([(np.ones((32, 32, 3), np.float32), np.zeros((32, 32), np.float32), np.ones((32, 32), np.float32))], shape=(32, 32))
    np.testing.assert_array_equal(im0, 0)
    np.testing.assert_array_equal(al0, 0)
    with pytest.raises(InterruptedError):
        build_labels([], (32, 32), should_cancel=lambda: True)
    with pytest.raises(InterruptedError):
        blend_tiles([], shape=(32, 32), should_cancel=lambda: True)

    oa = np.ones((64, 80), np.float32)
    oa[16:48, 20:60] = 0
    m_out, m_cov = blend_tiles([(np.full((64, 80, 3), 0.8, np.float32), oa, np.ones((64, 80), np.float32)),
                                (np.full((64, 80, 3), 0.2, np.float32), np.ones((64, 80), np.float32), np.zeros((64, 80), np.float32))],
                               shape=(64, 80), levels=4)
    np.testing.assert_array_equal(m_out[16:48, 20:60], np.float32(0.2))
    np.testing.assert_array_equal(m_cov, 1)


def test_label_clear_bounded_and_graphcut(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(seam, '_LABEL_BLOCK_PIXELS', 11)
        original = seam.frame_region
        writes = []
        @contextmanager
        def tracking(array, key=Ellipsis, *, write=False):
            with original(array, key, write=write) as reg:
                if write:
                    writes.append(reg.size)
                yield reg
        m.setattr(seam, 'frame_region', tracking)
        labels = np.full((5, 17), 9, np.uint16)
        seam._clear_labels(labels, None)
        assert np.all(labels == 0) and sum(writes) == labels.size and max(writes) <= 11
        labels.fill(9)
        writes.clear()
        checks = iter((False, True))
        with pytest.raises(InterruptedError):
            seam._clear_labels(labels, lambda: next(checks))
        assert len(writes) == 1 and np.count_nonzero(labels == 0) == writes[0]

    calls, orig_clear = [], seam._clear_labels
    class Finder:
        def find(self, colors, origins, masks):
            return masks
    monkeypatch.setattr(seam, '_clear_labels', lambda lbl, c: (calls.append(lbl.copy()), orig_clear(lbl, c))[1])
    monkeypatch.setattr(seam.cv2.detail, 'GraphCutSeamFinder', lambda *_: Finder(), raising=False)
    c3, a3 = np.zeros((3, 4, 3), np.float32), np.ones((3, 4), np.float32)
    result = build_labels([LowSample(0, c3, a3, (0, 0)), LowSample(1, c3, a3, (2, 0))], (3, 6), SeamSpec(mode='graphcut'))
    assert len(calls) == 2 and np.all(calls[1] != 0) and np.all(result[:, :2] == 1) and np.all(result[:, 2:] == 2)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('channels', [3, 4])
@pytest.mark.parametrize('inverse', [False, True])
@pytest.mark.parametrize('preserve_alpha', [True, False])
def test_native_srgb_transfer_matches_python_fallback(monkeypatch, dtype, channels, inverse, preserve_alpha):
    from core import _native, mosaic_photo
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native mosaic kernels not built')
    assert hasattr(mod, 'of_mosaic_srgb_transfer')
    assert mosaic_photo._native_mosaic_kernel('of_mosaic_srgb_transfer') is not None
    rng = np.random.default_rng(431)
    values = rng.random((17, 23, channels), dtype=np.float64).astype(dtype)
    values[0, 0, :3] = np.array([0.0, 0.04045, 1.0], dtype=dtype)
    if channels == 4:
        values[0, 0, 3] = dtype(0.123456789)
        values[1, 2, 3] = dtype(0.0)
    transform = linear_to_srgb if inverse else srgb_to_linear
    native = transform(values, preserve_alpha=preserve_alpha)
    monkeypatch.setattr(mosaic_photo, '_native_mosaic_kernel', lambda *_: None)
    fallback = transform(values, preserve_alpha=preserve_alpha)
    if dtype == np.float64:
        np.testing.assert_allclose(native, fallback, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(native, fallback, rtol=1e-6, atol=1e-7)
    if preserve_alpha and channels == 4:
        np.testing.assert_array_equal(native[..., 3], values[..., 3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('channels', [3, 4])
def test_native_apply_photometric_tile_matches_python_fallback(monkeypatch, dtype, linear, channels):
    from core import _native, mosaic_photo
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native mosaic kernels not built')
    assert hasattr(mod, 'of_mosaic_apply_photometric_tile')
    assert mosaic_photo._native_mosaic_kernel('of_mosaic_apply_photometric_tile') is not None
    rng = np.random.default_rng(433)
    height, width = 13, 19
    values = rng.uniform(0.02, 0.98, (height, width, channels)).astype(dtype)
    if channels == 4:
        values[..., 3] = rng.uniform(0.0, 1.0, (height, width)).astype(dtype)
    ux = np.linspace(-0.9, 0.9, width)[None, :]
    uy = np.linspace(-0.8, 0.8, height)[:, None]
    coefficients = np.zeros((2, 3, 6))
    coefficients[1] = rng.uniform(-0.15, 0.15, (3, 6))
    spec = PhotometricSpec(mode='gain_field', linear=linear,
                           vignette_coefficients=((-0.25, 0.0, 0.0), (-0.25, 0.0, 0.0)))
    model = PhotometricModel(spec, coefficients, (0,))
    native = apply_photometric_tile(values, 1, ux, uy, model)
    monkeypatch.setattr(mosaic_photo, '_native_mosaic_kernel', lambda *_: None)
    fallback = apply_photometric_tile(values, 1, ux, uy, model)
    if dtype == np.float64:
        np.testing.assert_allclose(native, fallback, rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(native, fallback, rtol=1e-6, atol=1e-7)
    if channels == 4:
        np.testing.assert_array_equal(native[..., 3], values[..., 3])
