"""OME-TIFF batch input, processing, and metadata publication contracts."""

import json
from pathlib import Path
import threading
from xml.etree import ElementTree

import numpy as np
import pytest
import tifffile
from PyQt6.QtCore import QEventLoop, QTimer

from core import ome_tiff
from core.workers import BatchWorker
from dialogs.batch import BatchProcessingDialog
from locales import trans


OME = '{http://www.openmicroscopy.org/Schemas/OME/2016-06}'


def _make_ome(path, axes, *, extra_series=False, compression=None):
    volumes = np.empty((3, 2, 3, 33, 41), dtype=np.uint16)
    for t, c, z in np.ndindex(volumes.shape[:3]):
        volumes[t, c, z] = 1000 + t * 3000 + c * 700 + z * 100
    permuted = volumes.transpose(tuple('TCZYX'.index(axis) for axis in axes))
    times = [10 + value * 0.25 for value in range(18)]
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(permuted, photometric='minisblack', compression=compression,
                     tile=(16, 16) if compression else None, metadata={
            'axes': axes, 'Name': 'Tissue A', 'Channel': {'Name': ['GFP', 'Actin α']},
            'PhysicalSizeX': 0.24, 'PhysicalSizeY': 500, 'PhysicalSizeYUnit': 'nm',
            'PhysicalSizeZ': 1.5, 'TimeIncrement': 3.5, 'TimeIncrementUnit': 'min',
            'AcquisitionDate': '2026-02-01T03:04:05',
            'Plane': {'DeltaT': times, 'DeltaTUnit': ['s'] * len(times)},
        })
        if extra_series:
            writer.write(volumes[0, 0], photometric='minisblack', metadata={
                'axes': 'ZYX', 'Name': 'Overview', 'Channel': {'Name': 'Brightfield'},
                'PhysicalSizeX': 2, 'PhysicalSizeY': 2,
            })
    return volumes


def _run_worker(paths, output, **settings):
    worker = BatchWorker(
        [str(path) for path in paths], 'custom', str(output),
        {'format': 'tiff', 'fusion_method': 'guided_filter', 'alignment': 'none',
         'fusion_params': {'kernel_size': 3}, **settings},
        use_gpu=False, thread_count=1, import_mode='ome_tiff')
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
        annotation = root.find(f'.//{OME}MapAnnotation/{OME}Value/{OME}M')
        metadata = json.loads(annotation.text)
        pixels = root.find(f'{OME}Image/{OME}Pixels')
        return image, metadata, pixels


@pytest.mark.parametrize('axes,compression', [('TCZYX', None), ('ZTCYX', 'deflate')])
def test_ome_groups_decode_only_their_z_planes(tmp_path, monkeypatch, axes, compression):
    path = tmp_path / 'study.ome.tif'
    expected = _make_ome(path, axes, extra_series=True, compression=compression)
    decoded = []
    read = tifffile.TiffPage.asarray

    def read_page(page, **kwargs):
        decoded.append(page.index)
        assert kwargs['maxworkers'] == 1
        return read(page, **kwargs)

    def reject_full_array(*args, **kwargs):
        pytest.fail('OME grouping decoded the full series')

    monkeypatch.setattr(tifffile.TiffPage, 'asarray', read_page)
    monkeypatch.setattr(tifffile.TiffPageSeries, 'asarray', reject_full_array)
    monkeypatch.setattr(tifffile.TiffFile, 'asarray', reject_full_array)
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
    observed = []
    fuse = BatchWorker._fuse_one_stack

    def record_and_fuse(worker, fusion, method, frames, params):
        observed.append(tuple(int(frame[0, 0]) for frame in frames))
        return fuse(worker, fusion, method, frames, params)

    monkeypatch.setattr(BatchWorker, '_fuse_one_stack', record_and_fuse)
    result = _run_worker([path], tmp_path / 'output', load_scale_factor=0.5, save_aligned=True)
    assert result['success'] == result['total'] == 7, result
    assert observed == [tuple(1000 + t * 3000 + c * 700 + z * 100 for z in range(3))
                        for t in range(3) for c in range(2)] + [(1000, 1100, 1200)]
    assert len(set(result['outputs'])) == len(result['aligned_stacks']) == 7
    assert not list((tmp_path / 'output').rglob('*.ome.json'))
    output = result['outputs'][3]
    image, metadata, pixels = _read_ome_output(output)
    assert Path(output).name == 'study_S01_Tissue A_T002_C02_Actin α.tiff'
    assert image.dtype == np.uint16 and image.shape == (16, 20)
    assert 4700 <= image[0, 0] <= 4900
    assert (metadata['series_index'], metadata['time_index'], metadata['channel_index']) == (0, 1, 1)
    assert pixels.find(f'{OME}Channel').get('Name') == 'Actin α'
    assert float(pixels.get('PhysicalSizeX')) == pytest.approx(0.24 * 41 / 20)
    assert pixels.get('PhysicalSizeXUnit') == 'µm'
    assert float(pixels.get('PhysicalSizeY')) == pytest.approx(500 * 33 / 16)
    assert pixels.get('PhysicalSizeYUnit') == 'nm'
    assert pixels.find(f'{OME}Plane').get('DeltaT') == '10.75'
    assert metadata['source_plane_times'] == [
        {'z_index': z, 'value': 10.75 + z * 1.5, 'unit': 's'} for z in range(3)]
    assert metadata['source_physical_sizes']['Z'] == {'value': 1.5, 'unit': 'µm'}
    assert metadata['time_increment'] == {'value': 3.5, 'unit': 'min'}
    aligned_path = result['aligned_stacks'][3]['files'][2]
    aligned, plane_metadata, aligned_pixels = _read_ome_output(aligned_path)
    assert aligned.shape == (16, 20) and aligned[0, 0] == 4900
    assert plane_metadata['z_index'] == 2
    assert aligned_pixels.find(f'{OME}Plane').get('DeltaT') == '13.75'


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
    for index, path in enumerate(result['outputs']):
        t, c = divmod(index, 2)
        rgb, metadata, xml = _read_ome_output(path)
        np.testing.assert_array_equal(rgb, volumes[c, t])
        assert metadata['channel_name'] == ('Left', 'Right')[c]
        assert xml.get('SizeC') == '3'
        assert xml.find(f'{OME}Channel').get('SamplesPerPixel') == '3'
        assert metadata['delta_time'] == {'value': t * 0.75, 'unit': 'min'}


def _explicit_ome(path, *, overlap=False):
    root = ElementTree.Element('OME', xmlns=OME[1:-1])
    series = ElementTree.SubElement(root, 'Image', ID='Image:0', Name='Tissue "A" & stain')
    pixels = ElementTree.SubElement(
        series, 'Pixels', ID='Pixels:0', DimensionOrder='XYTCZ', Type='uint16',
        SizeX='12', SizeY='10', SizeZ='2', SizeC='1', SizeT='1')
    ElementTree.SubElement(pixels, 'Channel', ID='Channel:0:0', Name='α "red" & blue')
    ElementTree.SubElement(pixels, 'TiffData', IFD='0', FirstZ='1')
    ElementTree.SubElement(pixels, 'TiffData', IFD='0' if overlap else '1', FirstZ='0')
    description = ElementTree.tostring(root, encoding='ascii', xml_declaration=False)
    tifffile.imwrite(path, np.stack([np.full((10, 12), value, np.uint16) for value in (2000, 1000)]),
                     ome=False, metadata=None, photometric='minisblack', description=description)


def test_explicit_ifd_mapping_and_invalid_sources_are_isolated(qapp, tmp_path):
    valid = tmp_path / 'valid.ome.tif'
    invalid = tmp_path / 'overlap.ome.tif'
    _explicit_ome(valid)
    _explicit_ome(invalid, overlap=True)
    series, = ome_tiff.inspect_ome_tiff(valid)
    assert tuple(series.page_indices) == (1, 0)
    assert not series.regular_stack
    result = _run_worker([invalid, valid], tmp_path / 'output', fusion_method='none')
    assert [task['status'] for task in result['tasks']] == ['failed', 'success']
    assert 'overlapping plane' in result['failed'][0]
    files = result['aligned_stacks'][0]['files']
    for z, (file, value) in enumerate(zip(files, (1000, 2000), strict=True)):
        pixels, metadata, xml = _read_ome_output(file)
        assert pixels[0, 0] == value
        assert xml.find(f'{OME}Channel').get('Name') == 'α "red" & blue'
        assert metadata['series_name'] == 'Tissue "A" & stain'
        assert metadata['z_index'] == z


def test_png_sidecar_follows_unique_name_and_rolls_back_on_failure(qapp, tmp_path, monkeypatch):
    source = tmp_path / 'brightfield.ome.tiff'
    output = tmp_path / 'output'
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
    monkeypatch.setattr('utils.image_utils.imwrite_auto', lambda *args, **kwargs: False)
    failed = _run_worker([source], output, format='png')
    assert failed['counts']['failed'] == 1
    assert failed['outputs'] == [] and failed['tasks'][0]['artifacts'] == []
    assert set(output.iterdir()) == files


def _await_preview(dialog):
    worker = dialog._ome_preview_worker
    assert worker is not None
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    assert dialog._ome_preview_worker is None


def test_focused_ome_import_previews_metadata_in_background(qapp, tmp_path, monkeypatch):
    path = tmp_path / 'study.ome.tif'
    _make_ome(path, 'TCZYX')
    started = threading.Event()
    release = threading.Event()
    threads = []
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
        assert started.wait(5)
        assert threads != [main_thread]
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
        assert dialog.ome_regular_btn.isHidden()
        assert dialog.btn_start.isEnabled()
        assert dialog.get_import_mode() == 'ome_tiff'
        assert dialog.get_split_settings() == (None, None)
        assert dialog.folder_paths == [str(path)]
        dialog.rb_same_folder.setChecked(True)
        dialog.btn_start.click()
        assert dialog.result() == dialog.DialogCode.Accepted
    finally:
        release.set()
        dialog.close()


def test_focused_simple_z_stack_can_continue_with_regular_import(qapp, tmp_path):
    path = tmp_path / 'simple.ome.tif'
    tifffile.imwrite(path, np.zeros((2, 8, 12), np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    dialog = BatchProcessingDialog()
    try:
        dialog.preload_ome_tiffs([path], focused=True)
        _await_preview(dialog)
        assert not dialog.ome_regular_btn.isHidden()
        dialog.ome_regular_btn.click()
        assert dialog.result() == dialog.DialogCode.Rejected
        assert dialog.ome_open_as_regular
    finally:
        dialog.close()
