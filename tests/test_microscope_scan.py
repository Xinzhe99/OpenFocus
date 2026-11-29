"""Calibrated microscope scan import, native workflow and TIFF pixel checks."""
import csv
import json
import time

import numpy as np
import pytest
import tifffile

from core import frame_storage, microscope_scan, mosaic
from core.microscope_scan import (CSV_COLUMNS, ScanCalibration, ScanInputError,
                                  fuse_scan, read_scan_csv, write_microscope_tiff)
from core.registration import RegistrationCancelled


def _write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    return path


def _texture(x, y, width, height):
    yy, xx = np.ogrid[y:y + height, x:x + width]
    return np.stack(((xx * 211 + yy * 73) % 50000 + 6000,
                     (xx * 17 + yy * 271) % 42000 + 9000,
                     (xx * 337 + yy * 29) % 51000 + 4000), axis=2).astype(np.uint16)


@pytest.fixture
def microscope_fixture(tmp_path):
    width, height = 224, 176
    captures = tmp_path / '显微照片'
    captures.mkdir()
    for name, x, y in (('a-first', 0, 0), ('a-middle', 0, 0), ('a-last', 0, 0),
                       ('b-first', 160, 0), ('b-last', 160, 0), ('c-middle', 0, 128)):
        tifffile.imwrite(captures / (name + '.tif'), _texture(x, y, width, height),
                         photometric='rgb', metadata=None)
    # The declared missing view extends beyond the captured views on the right.
    return _write_csv(tmp_path / 'stage.csv', [
        ('显微照片/a-last.tif', -20, 15, 10, .25, .4),
        ('显微照片/b-last.tif', 20, 15, 10, '', ''),
        ('显微照片/c-middle.tif', -20, 66.2, 2, '', ''),
        ('', 60, 66.2, '', '', ''),
        ('显微照片/a-middle.tif', -20, 15, 2, '', ''),
        ('显微照片/b-missing.tif', 20, 15, 2, '', ''),
        ('显微照片/a-first.tif', -20, 15, 1, '', ''),
        ('显微照片/b-first.tif', 20, 15, 1, '', ''),
    ])


@pytest.mark.parametrize('rows, key', [
    ([('a.tif', 'nan', 0, 1, .2, .3)], 'microscope_invalid_number'),
    ([('a.tif', 0, 0, 0, .2, 0)], 'microscope_bad_spacing'),
    ([('a.tif', 0, 0, 0, .2, .3), ('b.tif', 0, 0, 1, .3, .3)], 'microscope_changed_spacing'),
    ([('a.tif', 0, 0, 0, .2, .3), ('', 0, 0, 0, '', '')], 'microscope_duplicate_z'),
    ([('a.tif', 0, 0, 0, .2, .3), ('a.tif', 2, 2, 1, '', '')], 'microscope_duplicate_file'),
    ([('', 0, 0, '', .2, .3), ('a.tif', 0, 0, 1, '', '')], 'microscope_duplicate_z'),
])
def test_scan_rejects_ambiguous_coordinates(tmp_path, rows, key):
    path = _write_csv(tmp_path / 'invalid.csv', rows)
    with pytest.raises(ScanInputError) as exc:
        read_scan_csv(path)
    assert exc.value.key == key


def _wait_for(qapp, predicate, timeout=60):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.01)
    assert predicate()


def test_native_menu_scan_preview_fuse_edit_and_stream_export(qapp, tmp_path, monkeypatch,
                                                              microscope_fixture):
    from pathlib import Path
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox, QPushButton
    from core.multi_focus_fusion import MultiFocusFusion
    from dialogs import mosaic as mosaic_dialog
    from locales import trans
    from test_menu_translations import _menu_window
    from ui.menus import setup_menus

    parent = _menu_window(qapp)
    setup_menus(parent)
    parent.show()
    action = parent.ui_objs['mosaic_title']
    assert action.isEnabled()
    action.trigger()
    dialog = parent.findChild(mosaic_dialog.MosaicDialog)
    assert dialog is not None and dialog.isVisible()
    warnings, fused_order, timer_ticks = [], [], []
    target = tmp_path / 'calibrated.tif'
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_args: warnings.append(_args[-1]))
    monkeypatch.setattr(mosaic_dialog, 'remember_image_save', lambda *_args: None)
    monkeypatch.setattr(mosaic_dialog.FileDialog, 'getOpenFileName',
                        lambda *_args: (str(microscope_fixture), ''))
    monkeypatch.setattr(mosaic_dialog.FileDialog, 'getSaveFileName',
                        lambda *_args: (str(target), _args[-1]))
    monkeypatch.setattr(mosaic_dialog, 'render_mosaic',
                        lambda *_args, **_kwargs: pytest.fail('allocated a full output canvas'))
    real_fuse = MultiFocusFusion.fuse

    def observe_fuse(self, sources, *args, **kwargs):
        fused_order.append(tuple(Path(source.path).stem for source in sources))
        self.use_gpu = False
        return real_fuse(self, sources, *args, **kwargs)

    monkeypatch.setattr(MultiFocusFusion, 'fuse', observe_fuse)
    timer = QTimer(parent)
    timer.setInterval(0)
    timer.timeout.connect(lambda: timer_ticks.append(dialog.worker is not None))
    timer.start()
    try:
        button = dialog.findChild(QPushButton, 'mosaicAssistantImportMicroscopeScan')
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog._scan_preview is not None or bool(warnings))
        assert not warnings
        preview = dialog._scan_preview
        model = preview.table.model()
        assert model.rowCount() == 4
        assert [[model.index(row, col).data() for col in range(3)] for row in range(4)] == [
            ['-20', '15', '3 / 3'], ['20', '15', '2 / 3'],
            ['-20', '66.2', '1 / 3'], ['60', '66.2', '0 / 3']]
        assert model.index(1, 3).data() == trans.t('microscope_incomplete_view')
        assert model.index(3, 3).data() == trans.t('microscope_missing_view')
        tooltip = model.index(1, 3).data(Qt.ItemDataRole.ToolTipRole)
        assert trans.t('microscope_sorted_z').format(z='1, 10') in tooltip
        assert trans.t('microscope_missing_z').format(z='2') in tooltip
        assert not dialog.frames and not fused_order
        QTest.mouseClick(preview.start, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog.worker is None)
        assert not warnings
        assert any(timer_ticks)
        assert fused_order == [('a-first', 'a-middle', 'a-last'), ('b-first', 'b-last')]
        assert len(dialog.frames) == 3
        assert all(frame_storage.is_mapped_frame(frame.image) for frame in dialog.frames)
        assert not dialog.add_files.isEnabled() and not dialog.grid_apply.isEnabled()
        matrices = dialog._current_transforms()
        np.testing.assert_array_equal([matrix[:2, 2] for matrix in matrices],
                                      [[0, 0], [160, 0], [0, 128]])
        dialog.tabs.setCurrentIndex(1)
        dialog.list.setCurrentRow(1)
        dialog.x_spin.setValue(163)
        assert dialog._current_transforms()[1][0, 2] == 163
        dialog.x_spin.setValue(160)
        QTest.mouseClick(dialog.preview_button, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog.worker is None)
        assert not warnings and dialog._preview_item is not None
        QTest.mouseClick(dialog.save, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog.worker is None)
        assert not warnings and str(target) in dialog.status.text()
    finally:
        timer.stop()
        if dialog.worker is not None:
            dialog._cancel()
            _wait_for(qapp, lambda: dialog.worker is None)
        dialog.close()
        parent.close()
        qapp.processEvents()

    with tifffile.TiffFile(target) as tif:
        page = tif.pages[0]
        assert not tif.is_bigtiff and page.is_tiled
        assert page.shape == (304, 544, 4)
        assert page.dtype == np.uint16
        assert int(page.tags['ResolutionUnit'].value) == 3
        for axis, expected_spacing in (('X', .25), ('Y', .4)):
            numerator, denominator = page.tags[axis + 'Resolution'].value
            assert 1e4 * denominator / numerator == pytest.approx(expected_spacing)
        coordinates = json.loads(page.description)['openfocus']
        assert coordinates['origin_um'] == [-20, 15]
        assert coordinates['pixel_size_um'] == [.25, .4]
        assert int(page.extrasamples[0]) == 2  # Unassociated coverage, including the missing view.
        tile_width, tile_height = page.tilewidth, page.tilelength
        height, width = page.shape[:2]
        expected_origins = [(x, y) for y in range(0, height, tile_height)
                            for x in range(0, width, tile_width)]
        origins = []
        for segment, position, _shape in page.segments(maxworkers=1, buffersize=512 * 1024):
            _, _, y, x, _ = position
            origins.append((x, y))
            h, w = min(tile_height, height - y), min(tile_width, width - x)
            actual = segment[0, :h, :w]
            yy, xx = np.ogrid[y:y + h, x:x + w]
            available = ((yy < 176) & (xx < 384)) | ((yy >= 128) & (xx < 224))
            expected = _texture(x, y, w, h)
            expected[~available] = 0
            np.testing.assert_allclose(actual[:, :, :3], expected, rtol=0, atol=2)
            np.testing.assert_array_equal(actual[:, :, 3], np.where(available, 65535, 0))
        assert origins == expected_origins


def test_stage_alignment_refines_an_overlapping_pair_only(monkeypatch):
    images = [mosaic.make_frame(str(index), np.zeros((144, 184, 3), np.uint8)) for index in range(3)]
    transforms = [np.eye(3) for _ in images]
    transforms[1][0, 2] = 82
    transforms[2][0, 2] = 400
    source = np.array([(x, y) for y in (15, 45, 90, 112) for x in (9, 30, 45)], np.float64)
    pairs, detected = [], []

    def features(frame, _detector):
        detected.append(frame.name)
        points = (np.vstack((source + (78, 0), [20, 25])) if frame.name == '0'
                  else np.vstack((source, [170, 25])))
        return points, np.zeros((len(points), 128), np.float32), 1.0

    monkeypatch.setattr(mosaic, '_features', features)

    def match(first, second, a, b, _cameras):
        pairs.append((first.name, second.name, len(a[0]), len(b[0])))
        return mosaic._ControlPoints(b[0], a[0])

    monkeypatch.setattr(mosaic, '_pair_match', match)
    result = mosaic.auto_align(images, transforms, overlap_only=True)
    assert detected == ['0', '1']
    assert pairs == [('0', '1', 12, 12)]
    np.testing.assert_allclose(result.transforms[1][:2, 2], [78, 0], atol=1e-8)
    np.testing.assert_array_equal(result.transforms[2], transforms[2])


def test_cancelled_scan_discards_fused_tiles(tmp_path, monkeypatch):
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setattr(frame_storage, '_storage_directory', str(scratch))
    paths = [tmp_path / name for name in ('one.tif', 'two.tif')]
    for path in paths:
        tifffile.imwrite(path, _texture(0, 0, 40, 32), photometric='rgb', metadata=None)
    scan = read_scan_csv(_write_csv(tmp_path / 'stage.csv', [
        (paths[0].name, 0, 0, 0, .4, .4), (paths[1].name, 10, 0, 0, '', '')]))
    progress = []
    with pytest.raises(RegistrationCancelled):
        fuse_scan(scan, should_cancel=lambda: bool(progress),
                  progress=lambda done, total: progress.append((done, total)), use_gpu=False)
    assert progress == [(1, 2)]
    assert not list(scratch.iterdir())


def test_native_cancel_leaves_workspace_and_scan_scratch_empty(qapp, tmp_path, monkeypatch):
    import threading
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox, QWidget
    from dialogs import mosaic as mosaic_dialog
    from locales import trans

    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setattr(frame_storage, '_storage_directory', str(scratch))
    for name in ('one', 'two'):
        tifffile.imwrite(tmp_path / f'{name}.tif', _texture(0, 0, 80, 64),
                         photometric='rgb', metadata=None)
    scan_path = _write_csv(tmp_path / 'cancel.csv', [
        ('one.tif', 0, 0, 2, .4, .4), ('two.tif', 20, 0, 2, '', '')])
    monkeypatch.setattr(mosaic_dialog.FileDialog, 'getOpenFileName',
                        lambda *_args: (str(scan_path), ''))
    errors = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *_args: errors.append(_args[-1]))
    first_complete, release = threading.Event(), threading.Event()

    def controlled_fusion(scan, *, should_cancel, progress):
        def first_view(done, total):
            progress(done, total)
            if done == 1:
                first_complete.set()
                while not should_cancel() and not release.wait(.01):
                    pass

        return fuse_scan(scan, should_cancel=should_cancel, progress=first_view, use_gpu=False)

    monkeypatch.setattr(mosaic_dialog, 'fuse_scan', controlled_fusion)
    parent = QWidget()
    dialog = mosaic_dialog.MosaicDialog(parent)
    dialog.show()
    try:
        dialog.tabs.setCurrentIndex(1)
        QTest.mouseClick(dialog.add_scan, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog._scan_preview is not None or bool(errors))
        assert not errors
        QTest.mouseClick(dialog._scan_preview.start, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: first_complete.is_set() or bool(errors))
        assert not errors and list(scratch.glob('openfocus-frame-*.bin'))
        QTest.mouseClick(dialog.cancel, Qt.MouseButton.LeftButton)
        _wait_for(qapp, lambda: dialog.worker is None)
        assert not errors and not dialog.frames and not list(scratch.iterdir())
        assert dialog.status.text() == trans.t('compare_cancelled')
        assert dialog.add_scan.isEnabled() and dialog.add_files.isEnabled()
    finally:
        release.set()
        if dialog.worker is not None:
            dialog._cancel()
            _wait_for(qapp, lambda: dialog.worker is None)
        dialog.close()
        parent.close()
        qapp.processEvents()


def test_scaled_cropped_bigtiff_and_cancelled_atomic_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(microscope_scan, '_TIFF_CLASSIC_LIMIT', 1)
    frame = mosaic.make_frame('view', np.full((128, 400, 3), (110, 120, 130), np.uint8))
    calibration = ScanCalibration((31, -15), (.25, .4))
    spec = mosaic.RenderSpec(output=calibration.output_spec(
        mosaic.OutputSpec(scale=2, crop=(.25, .25, 1, 1))))
    plan = mosaic.plan_mosaic([frame], [np.eye(3)], spec=spec, streamed_output=True)
    path = tmp_path / 'large.tiff'
    path.write_bytes(b'original')
    progress = []
    with pytest.raises(RegistrationCancelled):
        write_microscope_tiff(path, plan, calibration,
                             should_cancel=lambda: any(done for done, _ in progress),
                             progress=lambda *pair: progress.append(pair))
    assert path.read_bytes() == b'original'
    assert [file.name for file in tmp_path.glob('.openfocus-mosaic-*.tif')] == []
    write_microscope_tiff(path, plan, calibration)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert tif.is_bigtiff and page.is_tiled
        assert page.shape == (192, 600, 4)
        metadata = json.loads(page.description)['openfocus']
        assert metadata['origin_um'] == pytest.approx([56, -2.2])
        assert metadata['pixel_size_um'] == [.125, .2]
        first, _, _ = next(page.segments(maxworkers=1))
        np.testing.assert_array_equal(first[0, 40, 40], [130, 120, 110, 255])


@pytest.mark.parametrize('side', (3, 6), ids=('three_by_three', 'six_by_six'))
def test_microscope_scan_benchmark(tmp_path, monkeypatch, side):
    """Opt-in matched scans with five distinct 16-bit planes at each XY."""
    import os
    import threading

    if os.environ.get('OPENFOCUS_MICROSCOPE_BENCHMARK') != '1':
        pytest.skip('Set OPENFOCUS_MICROSCOPE_BENCHMARK=1 to run the measured workload')

    import cv2
    from utils.memory import peak_rss_bytes, process_rss_bytes

    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    captures = tmp_path / 'captures'
    captures.mkdir()
    monkeypatch.setattr(frame_storage, '_storage_directory', str(scratch))
    monkeypatch.setattr(microscope_scan, '_TIFF_CLASSIC_LIMIT', 1)
    rows = []
    for row in range(side):
        for col in range(side):
            x, y = col * 576, row * 480
            x_um, y_um = -100 + x * .325, 40 + y * .4
            if (row, col) == (side - 1, side - 1):
                rows.append(('', x_um, y_um, '', .325, .4))
                continue
            source = _texture(x, y, 768, 640)
            soft = cv2.GaussianBlur(source, (9, 9), 2.1)
            for z in (3, 1, 4, 0, 2):
                name = f'captures/{row}_{col}_{z}.tif'
                if (row, col, z) == (1, 2, 3):
                    rows.append(('', x_um, y_um, z, .325, .4))
                    continue
                image = soft.copy()
                left, right = z * 768 // 5, (z + 1) * 768 // 5
                image[:, left:right] = source[:, left:right]
                tifffile.imwrite(tmp_path / name, image, photometric='rgb', metadata=None)
                rows.append((name, x_um, y_um, z, .325, .4))
    del source, soft, image
    path = _write_csv(tmp_path / 'benchmark.csv', rows)
    target = tmp_path / 'benchmark.tif'
    measurement = {'declared_views': side**2, 'available_views': side**2 - 1,
                   'view_shape': [640, 768, 3], 'available_planes': (side**2 - 1) * 5 - 1,
                   'input_bytes': sum(file.stat().st_size for file in captures.iterdir()),
                   'baseline_rss_bytes': process_rss_bytes(), 'stages_seconds': {},
                   'stage_sampled_peak_rss_bytes': {}, 'peak_scratch_file_bytes': 0}
    stop = threading.Event()
    current_stage = 'startup'

    def sample():
        stage = current_stage
        peaks = measurement['stage_sampled_peak_rss_bytes']
        peaks[stage] = max(peaks.get(stage, 0), process_rss_bytes())
        size = 0
        for file in scratch.iterdir():
            try:
                size += file.stat().st_size
            except FileNotFoundError:
                pass
        measurement['peak_scratch_file_bytes'] = max(measurement['peak_scratch_file_bytes'], size)

    def monitor():
        while not stop.wait(.05):
            sample()

    def timed(stage, function, *args, **kwargs):
        nonlocal current_stage
        current_stage = stage
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            measurement['stages_seconds'][stage] = time.perf_counter() - start
            sample()

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    cpu_start = time.process_time()
    try:
        scan = timed('manifest', read_scan_csv, path)
        fused = timed('fusion', fuse_scan, scan, use_gpu=False)
        aligned = timed('overlap_alignment', mosaic.auto_align, fused.frames, fused.transforms,
                        overlap_only=True)
        measurement['refined_pairs'] = len(aligned.matches)
        measurement['fused_tile_bytes'] = sum(frame.image.nbytes for frame in fused.frames)
        spec = mosaic.RenderSpec(output=fused.calibration.output_spec(mosaic.OutputSpec()))
        plan = timed('plan', mosaic.plan_mosaic, fused.frames, fused.transforms,
                     spec=spec, streamed_output=True)
        timed('preview', mosaic.preview_mosaic, plan)
        timed('tiff', write_microscope_tiff, target, plan, fused.calibration)
    finally:
        stop.set()
        thread.join()
    measurement['cpu_seconds'] = time.process_time() - cpu_start
    measurement['os_peak_rss_bytes'] = peak_rss_bytes()
    measurement['output_bytes'] = target.stat().st_size
    with tifffile.TiffFile(target) as tif:
        measurement['output_shape'] = tif.pages[0].shape
        measurement['forced_bigtiff_for_scaling'] = tif.is_bigtiff
        assert tif.is_bigtiff and tif.pages[0].shape == (640 + (side-1)*480,
                                                         768 + (side-1)*576, 4)
    print(json.dumps(measurement, indent=2))


def test_microscope_true_bigtiff_benchmark(tmp_path, monkeypatch):
    """Opt-in boundary workload verifies a real tile offset beyond 4 GiB."""
    import os
    from utils.memory import peak_rss_bytes, process_rss_bytes

    if os.environ.get('OPENFOCUS_MICROSCOPE_BIGTIFF_BENCHMARK') != '1':
        pytest.skip('Set OPENFOCUS_MICROSCOPE_BIGTIFF_BENCHMARK=1 for the >4 GiB workload')

    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    monkeypatch.setattr(frame_storage, '_storage_directory', str(scratch))
    edge = 23552
    calibration = ScanCalibration((0, 0), (.25, .4))
    image = np.full((128, 128, 3), (13313, 27181, 39023), np.uint16)
    frame = mosaic.make_frame('view', image)
    far = np.eye(3)
    far[:2, 2] = edge - image.shape[0]
    spec = mosaic.RenderSpec(output=calibration.output_spec(mosaic.OutputSpec()))
    target = tmp_path / 'boundary.tiff'
    rss_before = process_rss_bytes()
    started = time.perf_counter()
    plan = mosaic.plan_mosaic([frame, frame], [np.eye(3), far], spec=spec, streamed_output=True)
    planned = time.perf_counter()
    write_microscope_tiff(target, plan, calibration)
    written = time.perf_counter()
    with tifffile.TiffFile(target) as tif:
        page = tif.pages[0]
        assert tif.is_bigtiff and page.shape == (edge, edge, 4)
        offset = page.dataoffsets[-1]
        assert offset > 2**32
        tif.filehandle.seek(offset)
        last, _, _ = page.decode(tif.filehandle.read(page.databytecounts[-1]),
                                 len(page.dataoffsets) - 1)
        np.testing.assert_array_equal(last[0, -1, -1], [39023, 27181, 13313, 65535])
    print(json.dumps({'views': 2, 'view_shape': image.shape, 'output_shape': (edge, edge, 4),
                      'last_tile_offset': offset, 'output_bytes': target.stat().st_size,
                      'baseline_rss_bytes': rss_before, 'os_peak_rss_bytes': peak_rss_bytes(),
                      'retained_plan_scratch_bytes': sum(p.stat().st_size for p in scratch.iterdir()),
                      'stages_seconds': {'plan': planned-started, 'bigtiff': written-planned}},
                     indent=2))
