"""OME-TIFF batch input, processing, desktop action, and metadata publication contracts."""
import json
from pathlib import Path
import threading
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QDialog

from core import ome_tiff
from ui.workers import BatchWorker
from dialogs.batch import BatchProcessingDialog
from locales import trans
from tests._support import wait_until
from ui.file_dialogs import FileDialog

OME = '{http://www.openmicroscopy.org/Schemas/OME/2016-06}'


def _make_ome(path, axes, *, extra_series=False, compression=None):
    volumes = np.empty((3, 2, 3, 33, 41), dtype=np.uint16)
    for t, c, z in np.ndindex(volumes.shape[:3]):
        volumes[t, c, z] = 1000 + t * 3000 + c * 700 + z * 100
    permuted = volumes.transpose(tuple('TCZYX'.index(axis) for axis in axes))
    times = [10 + value * 0.25 for value in range(18)]
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(
            permuted, photometric='minisblack', compression=compression,
            tile=(16, 16) if compression else None,
            metadata={
                'axes': axes, 'Name': 'Tissue A', 'Channel': {'Name': ['GFP', 'Actin α']},
                'PhysicalSizeX': 0.24, 'PhysicalSizeY': 500, 'PhysicalSizeYUnit': 'nm',
                'PhysicalSizeZ': 1.5, 'TimeIncrement': 3.5, 'TimeIncrementUnit': 'min',
                'AcquisitionDate': '2026-02-01T03:04:05',
                'Plane': {'DeltaT': times, 'DeltaTUnit': ['s'] * len(times)},
            },
        )
        if extra_series:
            writer.write(
                volumes[0, 0], photometric='minisblack',
                metadata={'axes': 'ZYX', 'Name': 'Overview', 'Channel': {'Name': 'Brightfield'},
                          'PhysicalSizeX': 2, 'PhysicalSizeY': 2},
            )
    return volumes


def _run_worker(paths, output, **settings):
    worker = BatchWorker(
        [str(path) for path in paths], 'custom', str(output),
        {'format': 'tiff', 'fusion_method': 'guided_filter', 'alignment': 'none',
         'fusion_params': {'kernel_size': 3}, **settings},
        use_gpu=False, thread_count=1, import_mode='ome_tiff',
    )
    result, errors = {}, []
    worker.finished.connect(result.update)
    worker.error.connect(errors.append)
    worker.run()
    assert not errors, errors
    return result


def _read_ome_output(path):
    with tifffile.TiffFile(path) as tif:
        image = tif.pages[0].asarray()
        root = ElementTree.fromstring(tif.ome_metadata)
        metadata = json.loads(root.find(f'.//{OME}MapAnnotation/{OME}Value/{OME}M').text)
        return image, metadata, root.find(f'{OME}Image/{OME}Pixels')


def _await_preview(dialog):
    worker = dialog._ome_preview_worker
    assert worker is not None
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert dialog._ome_preview_worker is None


def _select_file(monkeypatch, qapp, source, inspect):
    monkeypatch.setattr(FileDialog, 'getOpenFileNames', lambda *_a, **_kw: ([str(source)], ''))
    errors, exec_dialog = [], BatchProcessingDialog.exec

    def execute(dialog):
        def inspect_when_ready():
            try:
                wait_until(dialog._ome_ready, timeout=8, qapp=qapp)
                inspect(dialog)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if not dialog.result() and dialog.isVisible():
                    dialog.reject()
        QTimer.singleShot(0, inspect_when_ready)
        return exec_dialog(dialog)

    monkeypatch.setattr(BatchProcessingDialog, 'exec', execute)
    return errors


@pytest.mark.parametrize('axes,compression', [('TCZYX', None), ('ZTCYX', 'deflate')])
def test_ome_groups_decode_only_their_z_planes(tmp_path, monkeypatch, axes, compression):
    path = tmp_path / 'study.ome.tif'
    expected = _make_ome(path, axes, extra_series=True, compression=compression)
    decoded, read = [], tifffile.TiffPage.asarray

    def read_page(page, **kwargs):
        decoded.append(page.index)
        assert kwargs['maxworkers'] == 1
        return read(page, **kwargs)

    reject = lambda *_a, **_kw: pytest.fail('OME grouping decoded the full series')  # noqa: E731
    monkeypatch.setattr(tifffile.TiffPage, 'asarray', read_page)
    monkeypatch.setattr(tifffile.TiffPageSeries, 'asarray', reject)
    monkeypatch.setattr(tifffile.TiffFile, 'asarray', reject)
    assert ome_tiff.is_ome_tiff(path)
    series, overview = ome_tiff.inspect_ome_tiff(path)
    assert series.group_count == 6 and series.channels == ('GFP', 'Actin α')
    assert overview.group_count == 1 and overview.name == 'Overview'
    assert tuple(overview.page_indices) == (18, 19, 20)
    assert not decoded

    group = list(series.groups())[3]
    expected_indices = (9, 10, 11) if axes == 'TCZYX' else (3, 9, 15)
    assert tuple(group.indices()) == expected_indices
    with tifffile.TiffFile(path) as tif:
        entries, _icc, x_scale, y_scale, transposed = ome_tiff.load_ome_group(tif, group, 1.0)
    assert (x_scale, y_scale, transposed) == (1.0, 1.0, False)
    for z, entry in enumerate(entries):
        np.testing.assert_array_equal(entry[1], expected[1, 1, z])
    assert decoded == (list(expected_indices) if compression else [])


def test_worker_fuses_all_groups_and_embeds_standard_metadata(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'study.ome.tiff'
    _make_ome(path, 'ZTCYX', extra_series=True)
    observed, fuse = [], BatchWorker._fuse_one_stack

    def record_and_fuse(worker, fusion, method, frames, params):
        observed.append(tuple(int(frame[0, 0]) for frame in frames))
        return fuse(worker, fusion, method, frames, params)

    monkeypatch.setattr(BatchWorker, '_fuse_one_stack', record_and_fuse)
    result = _run_worker([path], tmp_path / 'output', load_scale_factor=0.5, save_aligned=True)
    assert result['success'] == result['total'] == 7, result
    assert observed == (
        [tuple(1000 + t * 3000 + c * 700 + z * 100 for z in range(3)) for t in range(3) for c in range(2)]
        + [(1000, 1100, 1200)]
    )
    assert len(set(result['outputs'])) == len(result['aligned_stacks']) == 7
    assert not list((tmp_path / 'output').rglob('*.ome.json'))
    output = result['outputs'][3]
    image, metadata, pixels = _read_ome_output(output)
    assert Path(output).name == 'study_S01_Tissue A_T002_C02_Actin α.tiff'
    assert image.dtype == np.uint16 and image.shape == (16, 20) and 4700 <= image[0, 0] <= 4900
    assert (metadata['series_index'], metadata['time_index'], metadata['channel_index']) == (0, 1, 1)
    assert pixels.find(f'{OME}Channel').get('Name') == 'Actin α'
    assert float(pixels.get('PhysicalSizeX')) == pytest.approx(0.24 * 41 / 20)
    assert pixels.get('PhysicalSizeXUnit') == 'µm'
    assert float(pixels.get('PhysicalSizeY')) == pytest.approx(500 * 33 / 16)
    assert pixels.get('PhysicalSizeYUnit') == 'nm'
    assert pixels.find(f'{OME}Plane').get('DeltaT') == '10.75'
    assert metadata['source_plane_times'] == [{'z_index': z, 'value': 10.75 + z * 1.5, 'unit': 's'} for z in range(3)]
    assert metadata['source_physical_sizes']['Z'] == {'value': 1.5, 'unit': 'µm'}
    assert metadata['time_increment'] == {'value': 3.5, 'unit': 'min'}
    aligned, plane_meta, aligned_px = _read_ome_output(result['aligned_stacks'][3]['files'][2])
    assert aligned.shape == (16, 20) and aligned[0, 0] == 4900 and plane_meta['z_index'] == 2
    assert aligned_px.find(f'{OME}Plane').get('DeltaT') == '13.75'


def test_interleaved_rgb_samples_stay_in_their_acquisition_channel(qapp, tmp_path):
    path = tmp_path / 'rgb.ome.tif'
    volumes = np.empty((2, 3, 10, 12, 3), np.uint8)
    for c, t in np.ndindex(volumes.shape[:2]):
        volumes[c, t] = (10 + c, 30 + t, 60 + c * 10 + t)
    tifffile.imwrite(path, volumes, ome=True, photometric='rgb', metadata={
        'axes': 'CTYXS', 'Channel': {'Name': ['Left', 'Right']},
        'TimeIncrement': 0.75, 'TimeIncrementUnit': 'min',
    })
    result = _run_worker([path], tmp_path / 'output')
    assert result['success'] == result['total'] == 6, result
    for index, out_path in enumerate(result['outputs']):
        t, c = divmod(index, 2)
        rgb, metadata, xml = _read_ome_output(out_path)
        np.testing.assert_array_equal(rgb, volumes[c, t])
        assert metadata['channel_name'] == ('Left', 'Right')[c]
        assert xml.get('SizeC') == '3' and xml.find(f'{OME}Channel').get('SamplesPerPixel') == '3'
        assert metadata['delta_time'] == {'value': t * 0.75, 'unit': 'min'}


def _explicit_ome(path, *, overlap=False):
    root = ElementTree.Element('OME', xmlns=OME[1:-1])
    series = ElementTree.SubElement(root, 'Image', ID='Image:0', Name='Tissue "A" & stain')
    pixels = ElementTree.SubElement(
        series, 'Pixels', ID='Pixels:0', DimensionOrder='XYTCZ', Type='uint16',
        SizeX='12', SizeY='10', SizeZ='2', SizeC='1', SizeT='1',
    )
    ElementTree.SubElement(pixels, 'Channel', ID='Channel:0:0', Name='α "red" & blue')
    ElementTree.SubElement(pixels, 'TiffData', IFD='0', FirstZ='1')
    ElementTree.SubElement(pixels, 'TiffData', IFD='0' if overlap else '1', FirstZ='0')
    desc = ElementTree.tostring(root, encoding='ascii', xml_declaration=False)
    tifffile.imwrite(path, np.stack([np.full((10, 12), v, np.uint16) for v in (2000, 1000)]),
                     ome=False, metadata=None, photometric='minisblack', description=desc)


def test_explicit_ifd_mapping_and_invalid_sources_are_isolated(qapp, tmp_path):
    valid, invalid = tmp_path / 'valid.ome.tif', tmp_path / 'overlap.ome.tif'
    _explicit_ome(valid)
    _explicit_ome(invalid, overlap=True)
    series, = ome_tiff.inspect_ome_tiff(valid)
    assert tuple(series.page_indices) == (1, 0) and not series.regular_stack
    result = _run_worker([invalid, valid], tmp_path / 'output', fusion_method='none',
                         runtime_settings={'exposure_match': False})
    assert [t['status'] for t in result['tasks']] == ['failed', 'success']
    assert 'overlapping plane' in result['failed'][0]
    for z, (file, value) in enumerate(zip(result['aligned_stacks'][0]['files'], (1000, 2000), strict=True)):
        pixels, metadata, xml = _read_ome_output(file)
        assert pixels[0, 0] == value and xml.find(f'{OME}Channel').get('Name') == 'α "red" & blue'
        assert metadata['series_name'] == 'Tissue "A" & stain' and metadata['z_index'] == z


def test_png_sidecar_follows_unique_name_and_rolls_back_on_failure(qapp, tmp_path, monkeypatch):
    source, output = tmp_path / 'brightfield.ome.tiff', tmp_path / 'output'
    output.mkdir()
    tifffile.imwrite(source, np.full((16, 21), 4100, np.uint16), ome=True,
                     metadata={'axes': 'YX', 'Channel': {'Name': 'BF'}, 'PhysicalSizeX': 0.4})
    group = next(ome_tiff.inspect_ome_tiff(source)[0].groups())
    orphan = output / f'{group.name}.png.ome.json'
    orphan.write_text('existing', encoding='utf-8')
    result = _run_worker([source], output, format='png')
    image, = result['outputs']
    assert Path(image).name == f'{group.name}_2.png'
    sidecar = Path(image + ome_tiff.OME_SIDECAR_SUFFIX)
    assert json.loads(sidecar.read_text(encoding='utf-8'))['channel_name'] == 'BF'
    assert orphan.read_text(encoding='utf-8') == 'existing'
    assert set(result['tasks'][0]['artifacts']) == {image, str(sidecar)}
    files = set(output.iterdir())
    monkeypatch.setattr('utils.image_utils.imwrite_auto', lambda *_a, **_kw: False)
    failed = _run_worker([source], output, format='png')
    assert failed['counts']['failed'] == 1
    assert failed['outputs'] == [] and failed['tasks'][0]['artifacts'] == []
    assert set(output.iterdir()) == files


def test_focused_ome_import_previews_metadata_and_regular_fallback(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'study.ome.tif'
    _make_ome(path, 'TCZYX')
    started, release, threads = threading.Event(), threading.Event(), []
    inspect = ome_tiff.inspect_ome_tiff

    def inspect_in_background(*args, **kwargs):
        threads.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        return inspect(*args, **kwargs)

    main_thread = threading.get_ident()
    monkeypatch.setattr(ome_tiff, 'inspect_ome_tiff', inspect_in_background)
    dialog = BatchProcessingDialog()
    try:
        dialog.preload_ome_tiffs([path], focused=True)
        assert started.wait(5) and threads != [main_thread]
        assert dialog.windowTitle() == trans.t('batch_ome_title')
        assert dialog.import_mode_group.isHidden() and dialog.folder_group.isHidden()
        assert dialog.single_folder_group.isHidden()
        assert not dialog.ome_group.isHidden() and not dialog.btn_start.isEnabled()
        assert dialog.format_combo.currentText() == 'TIFF'
        assert not dialog.format_combo.model().item(dialog.format_combo.findText('DNG')).isEnabled()
        release.set()
        _await_preview(dialog)
        assert dialog.ome_summary.text() == trans.t('batch_ome_summary').format(files=1, series=1, groups=6)
        assert dialog.ome_list.topLevelItem(0).child(0).text(0) == 'Tissue A'
        assert dialog.ome_regular_btn.isHidden() and dialog.btn_start.isEnabled()
        assert dialog.get_import_mode() == 'ome_tiff' and dialog.get_split_settings() == (None, None)
        assert dialog.folder_paths == [str(path)]
        dialog.rb_same_folder.setChecked(True)
        dialog.btn_start.click()
        assert dialog.result() == dialog.DialogCode.Accepted
    finally:
        release.set()
        dialog.close()

    simple = tmp_path / 'simple.ome.tif'
    tifffile.imwrite(simple, np.zeros((2, 8, 12), np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    dialog2 = BatchProcessingDialog()
    try:
        dialog2.preload_ome_tiffs([simple], focused=True)
        _await_preview(dialog2)
        assert not dialog2.ome_regular_btn.isHidden()
        dialog2.ome_regular_btn.click()
        assert dialog2.result() == dialog2.DialogCode.Rejected and dialog2.ome_open_as_regular
    finally:
        dialog2.close()


def test_open_images_groups_120_ome_planes_and_single_z_regular_fallback(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    source, output = tmp_path / 'study.ome.tf8', tmp_path / 'output'
    output.mkdir()
    levels = 1000 + 1000 * np.arange(6, dtype=np.uint16).reshape(3, 2, 1) + 10 * np.arange(20, dtype=np.uint16)
    images = np.empty((3, 2, 20, 48, 64), dtype=np.uint16)
    images[...] = levels[..., None, None]
    tifffile.imwrite(source, images, ome=True, bigtiff=True, photometric='minisblack', metadata={
        'axes': 'TCZYX', 'Channel': {'Name': ['Brightfield', 'GFP']},
        'PhysicalSizeX': .23, 'PhysicalSizeY': .42, 'PhysicalSizeZ': 1.7,
        'TimeIncrement': 2.0, 'TimeIncrementUnit': 's',
    })
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    messages = []
    monkeypatch.setattr(window.batch_manager, '_show_message', lambda **details: messages.append(details))
    try:
        window.set_fusion_method('openfocus_a')
        window.set_alignment_method('none')

        def inspect(dialog):
            assert dialog.windowTitle() == trans.t('batch_ome_title')
            assert dialog.import_mode_group.isHidden() and dialog.format_combo.currentText().upper() == 'TIFF'
            assert not dialog._can_open_ome_as_regular()
            assert dialog.ome_list.topLevelItem(0).child(0).text(1) == trans.t(
                'batch_ome_series_detail').format(times=3, channels=2, depth=20)
            dialog.rb_custom_folder.setChecked(True)
            dialog.custom_folder_path.setText(str(output))
            dialog.btn_start.click()
            assert dialog.result() == QDialog.DialogCode.Accepted

        with monkeypatch.context() as picker:
            errors = _select_file(picker, qapp, source, inspect)
            window.ui_objs['action_open_frames'].trigger()
        assert not errors, errors
        wait_until(lambda: bool(messages), timeout=55, qapp=qapp)
        results = window.batch_manager.last_results
        assert results['success'] == results['total'] == 6 and window.output_list.count() == 6 and not window.raw_images
        for filename in results['outputs']:
            assert Path(filename).parent == output
            image, metadata, pixels = _read_ome_output(filename)
            t, c = metadata['time_index'], metadata['channel_index']
            assert image.shape == (48, 64) and image.dtype == np.uint16
            assert levels[t, c, 0] <= image[0, 0] <= levels[t, c, -1]
            assert pixels.find(f'{OME}Channel').get('Name') == ['Brightfield', 'GFP'][c]
            assert float(pixels.find(f'{OME}Plane').get('DeltaT')) == 2.0 * t
            assert float(pixels.get('PhysicalSizeX')) == pytest.approx(.23)
            assert float(pixels.get('PhysicalSizeY')) == pytest.approx(.42)
            assert metadata['source_physical_sizes']['Z']['value'] == pytest.approx(1.7)
    finally:
        _destroy_main_window(qapp, window)

    single = tmp_path / 'single.ome.tif'
    tifffile.imwrite(single, np.full((3, 48, 64), 1200, dtype=np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    window2 = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    monkeypatch.setattr(window2.source_manager, '_ask_load_scale', lambda **_opts: 1.0)
    try:
        def inspect_single(dialog):
            assert dialog._can_open_ome_as_regular()
            dialog._open_ome_as_regular()

        with monkeypatch.context() as picker:
            errors2 = _select_file(picker, qapp, single, inspect_single)
            window2.ui_objs['action_open_frames'].trigger()
        assert not errors2, errors2
        wait_until(lambda: len(window2.raw_images) == 3, timeout=15, qapp=qapp)
        assert window2.output_list.count() == 0 and [f.page for f in window2.raw_images] == [0, 1, 2]
    finally:
        _destroy_main_window(qapp, window2)
