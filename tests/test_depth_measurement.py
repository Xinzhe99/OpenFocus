"""Physical measurements through the depth map and on the native grid."""
import csv
import math
import os
import time
import tracemalloc
from threading import Event

import numpy as np
import pytest

from core.depth_measurement import DepthCalibration, measure_step, sample_profile
from tests.test_depth_dialog import _wait, depth_dialog  # noqa: F401


def test_profile_interpolates_calibrated_heights_and_preserves_invalid_gaps():
    calibration = DepthCalibration.from_capture_order((2, 3), (0, 2, 8), 0, 1, 1)
    index = np.array([[0.25, 0.75]], dtype=np.float32)
    profile = sample_profile(index, None, calibration, (0, 0), (0.5, 0), offset=(7, 8))
    np.testing.assert_allclose(profile.distance_um, [0, 1])
    np.testing.assert_allclose(profile.height_um, [1, 3])
    np.testing.assert_allclose(profile.x_px, [7, 7.5])
    np.testing.assert_array_equal(profile.y_px, [8, 8])
    assert profile.valid_count == 2

    mask = np.array([[True, False]])
    masked = sample_profile(index, mask, calibration, (0, 0), (0.5, 0))
    assert masked.valid_count == 1
    np.testing.assert_allclose(masked.height_um, [1, np.nan])


@pytest.mark.parametrize('spacing,step,direction', [((2, 0), 1, 1), ((2, math.nan), 1, 1),
    ((2, 3), 0, 1), ((2, 3), 1, 0)])
def test_measurement_requires_calibration(spacing, step, direction):
    with pytest.raises(ValueError):
        DepthCalibration.from_capture_order(spacing, (0, 1), 0, step, direction)


def test_step_keeps_small_relative_height_with_large_z_origin():
    calibration = DepthCalibration.from_capture_order((1, 1), (0, 1, 7), 1e12, 1e-9, -1)
    index = np.array([[0.0, 0.5, 1.0, np.nan]], dtype=np.float32)
    result = measure_step(index, None, calibration, (0, 0, 2, 1), (2, 0, 2, 1))
    assert result.a.stddev_um == pytest.approx(0.5e-9, abs=1e-15)
    assert result.b.stddev_um == 0
    assert result.b.valid_count == 1
    assert result.difference_um == pytest.approx(-6.5e-9, abs=1e-15)

    empty = measure_step(index, None, calibration, (0, 0, 2, 1), (3, 0, 1, 1))
    assert empty.b.valid_count == 0
    assert empty.b.mean_um is None
    assert empty.difference_um is None


def _rendered_dialog(depth_dialog, qapp, roi_mode):
    from core.algorithms import resolve_fusion_parameters
    from core.render_context import build_render_context

    roi = (7, 5, 32, 20)
    x, y, w, h = roi
    frames = [np.full((48, 64, 3), value, dtype=np.uint8) for value in (25, 50, 75)]
    output = frames[1][y:y+h, x:x+w] if roi_mode == 'crop' else frames[1]
    index = np.broadcast_to(np.arange(w, dtype=np.float32) / w, (h, w)).copy()
    mask = np.ones((h, w), dtype=bool)
    index[7, 7] = np.nan
    mask[10, 10] = False
    index[14:18, :5] = 0.125
    index[14:18, 24:29] = 0.75
    index[14, 0] = np.nan
    mask[15, 1] = mask[14, 24] = False
    method = 'openfocus_b'
    parameters = resolve_fusion_parameters(method, depth=True)
    context = build_render_context(frames, output, algorithm=method, source_indices=(2, 5, 11),
        roi_rect=roi, roi_mode=roi_mode, pixel_size_um=2 if roi_mode == 'crop' else None,
        rendered_depth={'method': method, 'index': index, 'valid_mask': mask, 'frame_count': 3,
                        'roi_rect': roi, 'valid_rect': (0, 0, w, h), 'reverse_order': True,
                        'parameters': parameters})
    dialog, _ = depth_dialog(method, frames, output, context)
    _wait(qapp, lambda: dialog._has_current_map() and not dialog.preview_lbl.image_rect().isEmpty())
    assert dialog._map_rendered
    assert dialog._map_indices == [11, 5, 2]
    return dialog, roi


def _drag(canvas, shape, start, end):
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtTest import QTest

    shown = canvas.image_rect()
    h, w = shape

    def position(pixel):
        x, y = pixel
        return QPoint(int(shown.x() + (x + 0.5) * shown.width() / w),
                      int(shown.y() + (y + 0.5) * shown.height() / h))

    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=position(start))
    QTest.mouseMove(canvas, position(end))
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=position(end))


def _read_csv(path, dialog, qapp, monkeypatch):
    from dialogs import depthmap

    monkeypatch.setattr(depthmap.FileDialog, 'getSaveFileName', lambda *args: (str(path), 'CSV (*.csv)'))
    assert dialog.btn_measure_csv.isEnabled()
    dialog.btn_measure_csv.click()
    _wait(qapp, lambda: dialog._measurement_worker is None)
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def _enter_coordinates(row, points):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDoubleSpinBox, QPushButton

    for field, value in zip(row.findChildren(QDoubleSpinBox), (*points[0], *points[1])):
        field.setFocus()
        QTest.keyClick(field, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        QTest.keyClicks(field, str(value))
    button = row.findChild(QPushButton)
    assert button.isEnabled()
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)


@pytest.mark.parametrize('roi_mode', ['crop', 'paste'])
def test_native_depth_profile_and_step_csv(depth_dialog, qapp, monkeypatch, tmp_path, roi_mode):
    from dialogs import depthmap
    from locales.depth_measurement_i18n import measurement_text

    monkeypatch.setattr(depthmap, 'remember_image_save', lambda path: None)
    dialog, (rx, ry, w, h) = _rendered_dialog(depth_dialog, qapp, roi_mode)
    assert not dialog.btn_measure_profile.isEnabled()
    dialog.physical_chk.setChecked(True)
    dialog.z_start.setValue(1000)
    dialog.z_step.setValue(2000)
    dialog.z_unit.setCurrentIndex(dialog.z_unit.findData(0.001))
    dialog.z_direction.setCurrentIndex(dialog.z_direction.findData(-1))
    assert not dialog.btn_measure_step.isEnabled()
    dialog.z_mapping.setChecked(True)
    dialog.measurement_y_spacing.setValue(3)
    if roi_mode == 'paste':
        assert not dialog.btn_measure_profile.isEnabled()
        assert dialog.measurement_status.text() == measurement_text('needs_xy')
        dialog.measurement_x_spacing.setValue(2)
    assert dialog.btn_measure_profile.isEnabled()

    dialog.btn_measure_profile.click()
    qapp.processEvents()
    _drag(dialog.preview_lbl, (h, w), (2, 2), (12, 12))
    _wait(qapp, lambda: dialog._measurement_result is not None)
    assert dialog.measurement_plot.isVisibleTo(dialog)
    assert not dialog.measurement_plot._path.isEmpty()
    profile = dialog._measurement_result
    assert (profile.valid_count, profile.sample_count) == (11, 16)
    assert '11/16' in dialog.measurement_status.text()
    assert 'µm' in dialog.measurement_status.text()
    samples = _read_csv(tmp_path / 'profile.csv', dialog, qapp, monkeypatch)
    assert len(samples) == 16
    assert float(samples[-1]['distance_um']) == pytest.approx(math.hypot(10 * 2, 10 * 3))
    assert float(samples[0]['distance_um']) == 0
    assert (float(samples[0]['x_px']), float(samples[0]['y_px'])) == (rx + 2, ry + 2)
    assert (float(samples[-1]['x_px']), float(samples[-1]['y_px'])) == (rx + 12, ry + 12)
    assert [i for i, row in enumerate(samples) if row['valid'] == '0'] == [7, 8, 11, 12, 13]
    for row in samples:
        if row['valid'] == '1':
            assert float(row['height_um']) == pytest.approx(-21 + (float(row['x_px']) - rx) * 0.75)
        else:
            assert row['height_um'] == ''
    profile_row = dialog.measurement_coordinates[0]
    assert profile_row._points() == ((2, 2), (12, 12))
    _enter_coordinates(profile_row, ((2, 2), (12, 12)))
    _wait(qapp, lambda: dialog._measurement_result is not None)
    assert _read_csv(tmp_path / 'numeric-profile.csv', dialog, qapp, monkeypatch) == samples

    dialog.btn_measure_step.click()
    qapp.processEvents()
    assert not dialog.measurement_plot.isVisibleTo(dialog)
    _drag(dialog.preview_lbl, (h, w), (28, 17), (24, 14))
    assert dialog.measurement_status.text() == measurement_text('select_b')
    reference_row, comparison_row = dialog.measurement_coordinates
    assert reference_row._points() == ((28, 17), (24, 14))
    if roi_mode == 'crop':
        _drag(dialog.preview_lbl, (h, w), (0, 14), (4, 17))
        assert comparison_row._points() == ((0, 14), (4, 17))
    else:
        _enter_coordinates(comparison_row, ((0, 14), (4, 17)))
    _wait(qapp, lambda: dialog._measurement_result is not None)
    assert '-12 µm' in dialog.measurement_status.text()
    assert '19/20' in dialog.measurement_status.text() and '18/20' in dialog.measurement_status.text()
    rows = _read_csv(tmp_path / 'step.csv', dialog, qapp, monkeypatch)
    a, b, step = rows
    assert [row['region'] for row in rows] == ['A', 'B', 'step']
    for row, left, valid, mean in ((a, 24, 19, -6), (b, 0, 18, -18)):
        assert (int(row['x_px']), int(row['y_px'])) == (rx + left, ry + 14)
        assert (int(row['width_px']), int(row['height_px'])) == (5, 4)
        assert (int(row['valid_count']), int(row['pixel_count'])) == (valid, 20)
        assert float(row['valid_fraction']) == pytest.approx(valid / 20)
        assert float(row['mean_um']) == float(row['min_um']) == float(row['max_um']) == mean
        assert float(row['stddev_um']) == 0
    assert float(step['step_b_minus_a_um']) == -12

    # Editing a completed region uses the same clamped pixel domain as drag.
    from PyQt6.QtWidgets import QDoubleSpinBox
    field = comparison_row.findChildren(QDoubleSpinBox)[2]
    field.setValue(w + 100)
    assert field.value() == w - 1
    _enter_coordinates(comparison_row, ((0, 14), (w - 1, 17)))
    _wait(qapp, lambda: dialog._measurement_result is not None)
    edited_b = _read_csv(tmp_path / 'edited-step.csv', dialog, qapp, monkeypatch)[1]
    assert int(edited_b['width_px']) == w

    dialog.z_direction.setCurrentIndex(dialog.z_direction.findData(1))
    assert dialog._measurement_result is None and not dialog.btn_measure_csv.isEnabled()
    assert not dialog.preview_lbl.has_selection()
    dialog.btn_measure_profile.click()
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData('current'))
    assert not dialog.preview_lbl.has_selection()
    assert not dialog.btn_measure_profile.isEnabled()


def test_native_clear_cancels_measurement_worker(depth_dialog, qapp, monkeypatch):
    from dialogs import depthmap

    dialog, (_, _, w, h) = _rendered_dialog(depth_dialog, qapp, 'crop')
    dialog.physical_chk.setChecked(True)
    dialog.z_step.setValue(2)
    dialog.z_mapping.setChecked(True)
    started, release, cancelled = Event(), Event(), Event()
    depth_dialog.releases.append(release)

    def measure(*args, should_cancel, **kwargs):
        started.set()
        assert release.wait(10)
        if should_cancel():
            cancelled.set()
        return measure_step(*args, should_cancel=should_cancel, **kwargs)

    monkeypatch.setattr(depthmap, 'measure_step', measure)
    dialog.btn_measure_step.click()
    qapp.processEvents()
    _drag(dialog.preview_lbl, (h, w), (0, 14), (4, 17))
    _drag(dialog.preview_lbl, (h, w), (24, 14), (28, 17))
    _wait(qapp, started.is_set)
    assert dialog.btn_measure_clear.isEnabled()
    dialog.btn_measure_clear.click()
    release.set()
    _wait(qapp, cancelled.is_set)
    _wait(qapp, lambda: not depthmap._ORPHAN_WORKERS)
    assert dialog._measurement_result is None and not dialog.btn_measure_csv.isEnabled()
    assert not dialog.preview_lbl.has_selection()


def test_cancelled_profile_csv_preserves_existing_destination(tmp_path):
    from dialogs.depth_measurement import write_measurement_csv

    index = np.array([[0.0, 1.0]], dtype=np.float32)
    calibration = DepthCalibration.from_capture_order((2, 3), (2, 5), 0, 1, 1)
    result = sample_profile(index, None, calibration, (0, 0), (1, 0))
    path = tmp_path / 'profile.csv'
    path.write_bytes(b'previous measurement')
    checkpoints = iter((False, False, True))
    with pytest.raises(InterruptedError):
        write_measurement_csv(path, result, (), should_cancel=lambda: next(checkpoints))
    assert path.read_bytes() == b'previous measurement'
    assert list(tmp_path.glob('*.tmp')) == []


@pytest.mark.skipif(os.environ.get('OPENFOCUS_RUN_DEPTH_MEASUREMENT_PERF') != '1',
                    reason='set OPENFOCUS_RUN_DEPTH_MEASUREMENT_PERF=1 for the 8192 × 6144 workload')
def test_high_resolution_measurement_time_and_memory():
    h, w = 6144, 8192
    index = np.empty((h, w), dtype=np.float32)
    index[:, :w//2] = 0.25
    index[:, w//2:] = 0.75
    index[:, 0] = np.nan
    calibration = DepthCalibration.from_capture_order((0.5, 0.75), (2, 5, 11), 1, 2, 1)
    a, b = (0, 0, w//2, h), (w//2, 0, w//2, h)
    tracemalloc.start()
    try:
        start = time.perf_counter()
        profile = sample_profile(index, None, calibration, (0, 0), (w - 1, h - 1))
        elapsed_profile = time.perf_counter() - start
        start = time.perf_counter()
        step = measure_step(index, None, calibration, a, b)
        elapsed_step = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert step.difference_um == pytest.approx(9)
    assert step.a.valid_count == h * (w // 2 - 1)
    assert step.b.valid_count == h * w // 2
    assert profile.valid_count < profile.sample_count
    assert peak < 16 * 1024 * 1024
    print(f'8192 × 6144 profile {elapsed_profile:.3f} s, step {elapsed_step:.3f} s, '
          f'peak {peak / 2**20:.1f} MiB')

    checkpoints = iter((False, False, True))
    with pytest.raises(InterruptedError):
        measure_step(index, None, calibration, a, b, should_cancel=lambda: next(checkpoints))
