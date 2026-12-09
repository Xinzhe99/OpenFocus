"""GUI integration for exporting the selected output as a layered TIFF."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QMainWindow

from controllers.export_manager import ExportManager, LayeredTiffWorker
from controllers.output_manager import OutputRecord
from core.render_context import RenderContext, SourceFrame
from tests._support import wait_until

_SAVE_FILTERS = 'PNG 8/16-bit (*.png);;TIFF 8/16-bit (*.tif *.tiff);;{}'

pytestmark = pytest.mark.usefixtures('isolated_clipboard')


@contextmanager
def _host_window(qapp):
    from tests.test_batch_export_contract import host

    window = host(qapp)
    try:
        yield window
    finally:
        window.close()


@contextmanager
def _record_window(record):
    window = QMainWindow()
    window.output_list = SimpleNamespace(currentItem=lambda: "selected")
    window.output_manager = SimpleNamespace(record_for_item=lambda item: record)
    window.image_source_paths = []
    window.image_loader = None
    try:
        yield window
    finally:
        window.close()


def _admit_layered_tiff(monkeypatch):
    from utils import layered_tiff

    monkeypatch.setattr(layered_tiff, 'probe_resources', lambda: SimpleNamespace(ram_known=True))
    monkeypatch.setattr(layered_tiff, 'ram_budget', lambda _: layered_tiff.MAX_WORKING_BYTES)


def _record(source):
    image = np.ones((3, 4, 3), np.uint8)
    context = RenderContext("id", "test", (), 4, 3, image.dtype,
                            (SourceFrame("1", str(source), image),))
    return OutputRecord.create(image, "selected", context=context)


@pytest.mark.parametrize("protected", ["standalone", "frame"])
def test_input_paths_cannot_be_overwritten(qapp, monkeypatch, tmp_path, protected):
    source = tmp_path / "source.tif"
    source.write_bytes(b"original")
    record = _record(source if protected == "frame" else tmp_path / "other.tif")
    with _record_window(record) as window:
        if protected == "standalone":
            window._standalone_retouch_paths = {str(source)}
        manager = ExportManager(window)
        errors = []
        monkeypatch.setattr("controllers.export_manager.show_error_box",
                            lambda *args: errors.append(args))
        manager.export_layered_tiff(record, record, str(source))
        assert errors and manager.layered_worker is None
        assert source.read_bytes() == b"original"


def test_hardlinked_input_is_protected(qapp, monkeypatch, tmp_path):
    source = tmp_path / "source.tif"
    alias = tmp_path / "alias.tif"
    source.write_bytes(b"original")
    try:
        alias.hardlink_to(source)
    except OSError:
        pytest.skip("hard links unavailable")
    record = _record(source)
    with _record_window(record) as window:
        manager = ExportManager(window)
        errors = []
        monkeypatch.setattr("controllers.export_manager.show_error_box",
                            lambda *args: errors.append(args))
        manager.export_layered_tiff(record, record, str(alias))
        assert errors and manager.layered_worker is None
        assert source.read_bytes() == b"original"


def test_success_tracks_captured_output_and_pixels(qapp, monkeypatch, tmp_path):
    with _host_window(qapp) as window:
        record = _record(tmp_path / 'source.tif')
        record.kind = 'retouch'
        window.output_manager._insert_output(record.image, record.label, record)
        other = _record(tmp_path / 'other.tif')
        other.kind = 'retouch'
        other_item = window.output_manager._insert_output(other.image, other.label, other)
        manager = window.export_manager
        path = str(tmp_path / 'result.tif')
        monkeypatch.setattr(LayeredTiffWorker, 'start', lambda worker: None)
        manager.export_layered_tiff(record, record, path)
        captured = record.image
        window.output_list.setCurrentItem(other_item)
        record.image = record.image.copy()
        manager._layered_tiff_completed(True, path)
        assert record.exported and record.exported_image is captured
        assert record.export_path == path and record.changed_since_export and record.protected
        assert not other.exported and other.protected
        manager._layered_tiff_finished()


@pytest.mark.parametrize('annotation', ['none', 'label', 'scale', 'baked'])
def test_export_tracks_omitted_annotations(qapp, monkeypatch, tmp_path, annotation):
    from controllers.label_manager import LabelManager
    from utils.label_model import Label

    with _host_window(qapp) as window:
        window.label_manager = LabelManager(window)
        record = _record(tmp_path / 'source.tif')
        record.kind = 'retouch'
        window.output_manager._insert_output(record.image, record.label, record)
        if annotation in ('label', 'baked'):
            window.label_manager.labels.add(Label.from_dict({
                'target': 'output', 'output_id': record.output_id,
                'format': 'A', 'enabled': True}))
        if annotation == 'scale':
            record.scale_bar_config = {'px_um': .5, 'position': 'bottom-right'}
            record.scale_bar_initialized = True
        if annotation == 'baked':
            record.annotations_baked = True
        path = str(tmp_path / 'result.tif')
        monkeypatch.setattr(LayeredTiffWorker, 'start', lambda worker: None)
        manager = window.export_manager
        manager.export_layered_tiff(record, record, path)
        manager._layered_tiff_completed(True, path)
        assert record.exported and record.exported_image is record.image
        assert record.exported_annotations == {'labels': [], 'scale': None,
                                               'watermark': None}
        assert record.protected == (annotation in ('label', 'scale'))
        if annotation == 'scale':
            record.scale_bar_config = None
            window.output_manager.refresh_annotation_export_state()
            assert not record.protected
        manager._layered_tiff_finished()


@pytest.mark.parametrize('message', ['', 'write failed'])
def test_cancel_or_failure_does_not_mark_output_exported(qapp, monkeypatch, tmp_path, message):
    with _host_window(qapp) as window:
        record = _record(tmp_path / 'source.tif')
        record.kind = 'retouch'
        window.output_manager._insert_output(record.image, record.label, record)
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *args: None)
        monkeypatch.setattr(LayeredTiffWorker, 'start', lambda worker: None)
        manager = window.export_manager
        qapp.clipboard().setText('sentinel')
        manager.export_layered_tiff(record, record, str(tmp_path / 'result.tif'))
        manager._layered_tiff_completed(False, message)
        assert qapp.clipboard().text() == 'sentinel'
        assert not record.exported and record.protected and not record.export_path
        manager._layered_tiff_finished()


def _wait_for_export(qapp, get_worker):
    wait_until(lambda: get_worker() is None, timeout=20.0, interval=0.02,
               qapp=qapp, message='export did not finish')


@pytest.mark.parametrize('baked', [False, True])
def test_save_as_explains_unavailable_dng_without_overwriting(qapp, monkeypatch, tmp_path, baked):
    from locales import trans
    from utils.linear_dng import LinearDNGMetadata

    with _host_window(qapp) as window:
        image = np.full((16, 16, 3), 5000, np.uint16)
        record = OutputRecord.create(image, 'result')
        if baked:
            record.linear_dng_metadata = LinearDNGMetadata(
                ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (1., 1., 1.))
            record.annotations_baked = True
        item = window.output_manager._insert_output(image, record.label, record)
        target = tmp_path / 'existing.dng'
        target.write_bytes(b'previous file')
        offered, warnings = [], []

        def select_dng(_parent, _title, _default, filters, *_):
            offered.extend(filters.split(';;'))
            return str(target), trans.t('linear_dng_filter')

        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName', select_dng)
        monkeypatch.setattr('controllers.output_manager.show_warning_box', lambda *args: warnings.append(args))
        window.output_manager.save_output_image_as(item)
        assert trans.t('linear_dng_filter') in offered
        assert warnings and target.read_bytes() == b'previous file'
        assert not record.exported and window.output_manager.linear_dng_worker is None


def test_save_as_linear_dng_writes_original_camera_pixels(qapp, monkeypatch, tmp_path):
    import tifffile
    from locales import trans
    from utils.linear_dng import LinearDNGMetadata

    with _host_window(qapp) as window:
        image = np.arange(32 * 32 * 3, dtype=np.uint16).reshape(32, 32, 3)
        record = OutputRecord.create(image, 'linear')
        record.linear_dng_metadata = LinearDNGMetadata(
            ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (1., 1., 1.), 'Maker', 'Camera')
        item = window.output_manager._insert_output(image, record.label, record)
        target = tmp_path / 'linear.dng'
        errors = []
        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName',
                            lambda *args: (str(target), trans.t('linear_dng_filter')))
        monkeypatch.setattr('controllers.output_manager.show_error_box', lambda *args: errors.append(args))
        window.output_manager.save_output_image_as(item)
        _wait_for_export(qapp, lambda: window.output_manager.linear_dng_worker)
        assert not errors and record.exported
        assert qapp.clipboard().text() == str(target)
        with tifffile.TiffFile(target) as tif:
            assert tif.pages[0].photometric.value == 34892
            np.testing.assert_array_equal(tif.asarray(), image[..., ::-1])


def test_save_as_layered_tiff_keeps_source_layers(qapp, monkeypatch, tmp_path):
    from locales import trans
    from psdtags import TiffImageSourceData
    from utils.settings_store import image_save_filter

    with _host_window(qapp) as window:
        record = _record(tmp_path / 'source.tif')
        record.kind = 'retouch'
        item = window.output_manager._insert_output(record.image, record.label, record)
        target = tmp_path / 'layered.tif'
        errors = []
        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName',
                            lambda *args: (str(target), trans.t('layered_tiff_filter')))
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *args: errors.append(args))
        window.output_manager.save_output_image_as(item)
        _wait_for_export(qapp, lambda: window.export_manager.layered_worker)
        assert not errors and record.exported
        assert qapp.clipboard().text() == str(target)
        layers = TiffImageSourceData.fromtiff(target).layers.layers
        assert len(layers) == 2
        assert not int(layers[0].flags) & 2 and int(layers[1].flags) & 2
        layered_filter = trans.t('layered_tiff_filter')
        assert image_save_filter(_SAVE_FILTERS.format(layered_filter)) == layered_filter


def test_save_as_layered_tiff_without_source_reports_error(qapp, monkeypatch, tmp_path):
    from locales import trans

    with _host_window(qapp) as window:
        image = np.full((16, 16, 3), 80, np.uint8)
        record = OutputRecord.create(image, 'result')
        item = window.output_manager._insert_output(image, record.label, record)
        target = tmp_path / 'layered.tif'
        warnings = []
        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName',
                            lambda *args: (str(target), trans.t('layered_tiff_filter')))
        monkeypatch.setattr('controllers.export_manager.show_warning_box', lambda *args: warnings.append(args))
        window.output_manager.save_output_image_as(item)
        assert warnings and not target.exists() and not record.exported


@pytest.mark.parametrize('source_owner', ['record', 'context'])
def test_historical_sources_are_protected_before_worker(qapp, monkeypatch, tmp_path, source_owner):
    from dataclasses import replace

    source = tmp_path / 'old.tif'
    source.write_bytes(b'original')
    record = _record('display-name.tif')
    if source_owner == 'record':
        record.source_paths = (str(source),)
    else:
        record.context = replace(record.context, source_paths=(str(source),))
    with _record_window(record) as window:
        window.image_source_paths = [str(tmp_path / 'new.tif')]
        manager = ExportManager(window)
        errors = []
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *args: errors.append(args))
        manager.export_layered_tiff(record, record, str(source))
        assert errors and manager.layered_worker is None
        assert source.read_bytes() == b'original'


@pytest.mark.parametrize('failure', ['count', 'size', 'offset', 'name', 'profile'])
def test_worker_rejects_descriptors_before_resolution(qapp, monkeypatch, tmp_path, failure):
    from core.source_frames import ProcessedFrame
    from controllers import export_manager

    _admit_layered_tiff(monkeypatch)
    pixels = np.zeros((4, 4, 3), np.uint8)
    shape = (10000, 10000, 3) if failure == 'size' else pixels.shape
    lazy = ProcessedFrame(pixels, lambda image: image, shape, pixels.dtype)
    frame = SourceFrame('id', 'source', lazy)
    if failure == 'offset':
        frame.offset_x = -1
    if failure == 'name':
        frame.name = 'x' * 256
    frames = (frame,) * (129 if failure == 'count' else 1)
    context = RenderContext('ctx', 'test', (), shape[1], shape[0], pixels.dtype, frames)
    path = tmp_path / 'existing.tif'
    path.write_bytes(b'original')
    def forbidden(*args, **kwargs):
        pytest.fail('preflight must precede pixel resolution')
    monkeypatch.setattr(export_manager, 'resolve_frame', forbidden)
    monkeypatch.setattr(export_manager, 'materialize_frames', forbidden)
    worker = export_manager.LayeredTiffWorker(path, lazy, context,
                                             b'invalid' if failure == 'profile' else b'')
    result = []
    worker.completed.connect(lambda success, message: result.append((success, message)))
    worker.run()
    assert result and result[0][0] is False and result[0][1]
    assert path.read_bytes() == b'original'


def test_worker_borrows_arrays_and_materializes_only_lazy_frames(qapp, monkeypatch, tmp_path):
    from core.source_frames import ProcessedFrame
    from controllers import export_manager
    from utils import layered_tiff

    _admit_layered_tiff(monkeypatch)
    pixels = np.ones((4, 4, 3), np.uint8)
    lazy = ProcessedFrame(pixels, lambda image: image, pixels.shape, pixels.dtype)
    context = RenderContext('ctx', 'test', (), 4, 4, pixels.dtype,
                            (SourceFrame('a', 'a', pixels), SourceFrame('b', 'b', lazy)))
    calls = []
    def materialize(frames, **kwargs):
        calls.append((frames, kwargs))
        return [pixels.copy()]
    monkeypatch.setattr(export_manager, 'materialize_frames', materialize)
    captured = []
    monkeypatch.setattr(layered_tiff, 'export_layered_tiff',
                        lambda path, image, context, **kwargs: captured.append(context))
    worker = export_manager.LayeredTiffWorker(tmp_path / 'out.tif', pixels, context, b'')
    completed = []
    worker.completed.connect(lambda success, path: completed.append((success, path)))
    worker.run()
    assert completed == [(True, str(tmp_path / 'out.tif'))]
    assert len(calls) == 1 and calls[0][0] == [lazy]
    assert calls[0][1]['should_cancel'] is not None
    assert captured[0].frames[0].image is pixels


def test_worker_rejects_resolved_descriptor_mismatch(qapp, monkeypatch, tmp_path):
    from core.source_frames import ProcessedFrame
    from controllers import export_manager

    _admit_layered_tiff(monkeypatch)
    pixels = np.ones((4, 4, 3), np.uint8)
    lazy = ProcessedFrame(pixels, lambda image: image, pixels.shape, pixels.dtype)
    context = RenderContext('ctx', 'test', (), 4, 4, pixels.dtype,
                            (SourceFrame('a', 'a', lazy),))
    monkeypatch.setattr(export_manager, 'materialize_frames',
                        lambda frames, **kwargs: [pixels[:3]])
    path = tmp_path / 'out.tif'
    path.write_bytes(b'original')
    worker = export_manager.LayeredTiffWorker(path, pixels, context, b'')
    result = []
    worker.completed.connect(lambda success, message: result.append((success, message)))
    worker.run()
    assert result and not result[0][0] and 'descriptor' in result[0][1]
    assert path.read_bytes() == b'original'


def test_worker_cancellation_during_result_resolution_stops_sources(qapp, monkeypatch, tmp_path):
    from controllers import export_manager

    _admit_layered_tiff(monkeypatch)
    pixels = np.ones((4, 4, 3), np.uint8)
    context = RenderContext('ctx', 'test', (), 4, 4, pixels.dtype,
                            (SourceFrame('a', 'a', pixels),))
    path = tmp_path / 'out.tif'
    path.write_bytes(b'original')
    worker = export_manager.LayeredTiffWorker(path, pixels, context, b'')
    def resolve(image, *, should_cancel):
        worker.cancel()
        assert should_cancel()
        return image
    def forbidden(*args, **kwargs):
        pytest.fail('cancelled export must not materialize sources')
    monkeypatch.setattr(export_manager, 'resolve_frame', resolve)
    monkeypatch.setattr(export_manager, 'materialize_frames', forbidden)
    result = []
    worker.completed.connect(lambda success, message: result.append((success, message)))
    worker.run()
    assert result == [(False, '')]
    assert path.read_bytes() == b'original'


def test_worker_explains_a_stack_too_large_for_layered_tiff(qapp, monkeypatch, tmp_path):
    from core.source_frames import ProcessedFrame
    from controllers import export_manager
    from locales import trans

    monkeypatch.setattr(trans, '_current_lang', 'en')
    _admit_layered_tiff(monkeypatch)
    pixels = np.zeros((4, 4, 3), np.uint8)
    shape = (6000, 4000, 3)
    lazy = ProcessedFrame(pixels, lambda image: image, shape, pixels.dtype)
    context = RenderContext('ctx', 'test', (), shape[1], shape[0], pixels.dtype,
                            (SourceFrame('id', 'source', lazy),))
    worker = export_manager.LayeredTiffWorker(tmp_path / 'big.tif', lazy, context, b'')
    result = []
    worker.completed.connect(lambda success, message: result.append((success, message)))
    worker.run()
    assert result and result[0][0] is False
    message = result[0][1]
    assert 'hidden layer' in message and 'TIFF 8/16-bit' in message and 'Layered PSD' in message
    assert '2.3 GB' in message and '512 MB' in message
    assert '{' not in message and not (tmp_path / 'big.tif').exists()


def test_failed_layered_tiff_save_leaves_plain_tiff_as_default(qapp, monkeypatch, tmp_path):
    from locales import trans
    from utils import layered_tiff
    from utils.settings_store import image_save_filter, remember_image_save

    with _host_window(qapp) as window:
        record = _record(tmp_path / 'source.tif')
        record.kind = 'retouch'
        item = window.output_manager._insert_output(record.image, record.label, record)
        remember_image_save(str(tmp_path / 'old.tif'), trans.t('layered_tiff_filter'))
        def refuse(*args, **kwargs):
            from utils.layered_tiff import LayeredExportTooLarge
            raise LayeredExportTooLarge(2 * 1024 ** 3, 512 * 1024 ** 2)
        monkeypatch.setattr(layered_tiff, 'export_layered_tiff', refuse)
        errors = []
        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName',
                            lambda *args: (str(tmp_path / 'layered.tif'), trans.t('layered_tiff_filter')))
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *args: errors.append(args))
        window.output_manager.save_output_image_as(item)
        _wait_for_export(qapp, lambda: window.export_manager.layered_worker)
        assert errors and not record.exported
        filters = _SAVE_FILTERS.format(trans.t('layered_tiff_filter'))
        assert image_save_filter(filters) == 'TIFF 8/16-bit (*.tif *.tiff)'


@pytest.mark.parametrize('route', ['save_as', 'context_menu'])
def test_layered_psd_keeps_frozen_annotations_and_editable_sources(qapp, monkeypatch, tmp_path, route):
    from PIL import Image
    from controllers.export_manager import LayeredPsdWorker
    from controllers.label_manager import LabelManager
    from core.psd_export import export_layered_psd
    from locales import trans
    from tests.test_pro_exports_icc_labels import _parse_psd_header_and_layers
    from utils import scalebar, watermark
    from utils.label_model import Label

    with _host_window(qapp) as window:
        window.label_manager = LabelManager(window)
        result = np.full((180, 250, 3), (20, 50, 100), np.uint8)
        source = np.full_like(result, (60, 10, 40))
        context = RenderContext('id', 'test', (), 250, 180, result.dtype,
                                (SourceFrame('1', 'source.tif', source),))
        record = OutputRecord.create(result, 'selected', context=context)
        item = window.output_manager._insert_output(record.image, record.label, record)
        window.label_manager.labels.add(Label.from_dict({
            'target': 'output', 'output_id': record.output_id,
            'format': 'Caption', 'enabled': True}))
        record.scale_bar_initialized = True
        record.scale_bar_config = {'px_um': .5, 'position': 'bottom-right', 'color': 'white'}
        watermark.set_record_config(record, watermark.WatermarkConfig(text='Frozen {value}', size_percent=6))
        labels = window.label_manager.snapshot()
        state = window.output_manager._annotation_state(record, labels)
        labelled = labels.prepare_bgr_image('output', result, 0, output_id=record.output_id)
        calibrated = scalebar.burn(labelled, state['scale'], strict=True)
        expected = watermark.burn(calibrated, state['watermark'],
                                  exif_meta=watermark.context_exif_meta(window, record=record), value=1)
        assert np.any(labelled != result) and np.any(calibrated != labelled) and np.any(expected != calibrated)
        baseline = tmp_path / 'baseline.psd'
        export_layered_psd(baseline, result, context)
        path = tmp_path / 'result.psd'
        errors = []
        monkeypatch.setattr('controllers.export_manager.FileDialog.getSaveFileName',
                            lambda *a: (str(path), trans.t('layered_psd_filter')))
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *a: errors.append(a))
        monkeypatch.setattr('utils.output_share.notify_saved_path', lambda *a, **kw: None)
        start_worker = LayeredPsdWorker.start
        monkeypatch.setattr(LayeredPsdWorker, 'start', lambda _: None)
        if route == 'save_as':
            window.output_manager.save_output_image_as(item)
        else:
            window.export_manager.export_layered_psd_dialog(item)
        watermark.set_record_config(record, None)
        start_worker(window.export_manager.psd_worker)
        _wait_for_export(qapp, lambda: window.export_manager.psd_worker)
        assert not errors
        assert record.exported_image is result and record.exported_annotations == state
        assert record.annotations_changed
        with Image.open(path) as saved:
            np.testing.assert_array_equal(np.asarray(saved.convert('RGB')), expected[..., ::-1])
        raw, prior = path.read_bytes(), baseline.read_bytes()
        saved_layout, baseline_layout = map(_parse_psd_header_and_layers, (raw, prior))
        assert [layer['name'] for layer in saved_layout['layers']] == ['source.tif', 'Merged Result']
        assert saved_layout['layers'][0] == baseline_layout['layers'][0]
        source_size = sum(size for _, size in saved_layout['layers'][0]['channels'])
        saved_start, prior_start = saved_layout['channel_offset'], baseline_layout['channel_offset']
        assert raw[saved_start:saved_start + source_size] == prior[prior_start:prior_start + source_size]


@pytest.mark.parametrize('strip_exif', [False, True])
def test_batch_result_psd_uses_saved_exif_and_honors_strip(qapp, monkeypatch, tmp_path, strip_exif):
    from PIL import Image
    from controllers.label_manager import LabelManager
    from tests.test_pro_exports_icc_labels import _psd_image_resources

    image = np.full((24, 32, 3), (30, 60, 90), np.uint8)
    exif = Image.Exif()
    exif[271] = 'OpenCam'
    exif[0x8769] = {36867: '2026:11:27 14:30:00'}
    batch_path = tmp_path / 'batch.png'
    Image.fromarray(image).save(batch_path, exif=exif.tobytes())
    path = tmp_path / 'output.psd'
    with _host_window(qapp) as window:
        window.label_manager = LabelManager(window)
        window.strip_exif_on_export = strip_exif
        monkeypatch.setattr(window.output_manager, 'display_specific_fusion_result', lambda _: None)
        assert window.output_manager.add_batch_outputs([str(batch_path)]) == 1
        record = window.output_manager.record_for_item(window.output_list.item(0))
        monkeypatch.setattr('utils.output_share.notify_saved_path', lambda *args, **kwargs: None)
        errors = []
        monkeypatch.setattr('controllers.export_manager.show_error_box', lambda *args: errors.append(args))
        window.export_manager.export_layered_psd(record, record, str(path))
        _wait_for_export(qapp, lambda: window.export_manager.psd_worker)
        assert not errors
    resources = _psd_image_resources(path.read_bytes())
    if strip_exif:
        assert 1058 not in resources and 1060 not in resources
    else:
        saved_exif = Image.Exif()
        saved_exif.load(b'Exif\0\0' + resources[1058])
        assert saved_exif.get_ifd(0x8769)[36867] == '2026:11:27 14:30:00'
        assert b'2026-11-27T14:30:00' in resources[1060]
    with Image.open(path) as saved:
        np.testing.assert_array_equal(np.asarray(saved.convert('RGB')), image)


def test_image_save_and_drag_refuse_unreadable_scale_bar(qapp, monkeypatch, tmp_path):
    from locales import trans

    with _host_window(qapp) as window:
        image = np.zeros((16, 16, 3), np.uint8)
        record = OutputRecord.create(image, 'tiny')
        record.scale_bar_initialized = True
        record.scale_bar_config = {'px_um': .5, 'position': 'bottom-right', 'color': 'white'}
        item = window.output_manager._insert_output(image, record.label, record)
        path = tmp_path / 'result.png'
        path.write_bytes(b'prior export')
        errors = []
        monkeypatch.setattr('controllers.output_manager.FileDialog.getSaveFileName', lambda *a: (str(path), ''))
        monkeypatch.setattr('controllers.output_manager.show_error_box', lambda *a: errors.append(a[-1]))
        monkeypatch.setattr('utils.show_error_box', lambda *a: errors.append(a[-1]))
        window.output_manager.save_output_image_as(item)
        assert window.output_list._prepare_drag_urls([item]) == []
        assert errors == [trans.t('scalebar_too_small')] * 2
        assert not record.exported and path.read_bytes() == b'prior export'
