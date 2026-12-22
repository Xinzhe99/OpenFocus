"""Switching the Retouch source frame: bounded display first, threaded full load."""
from ui import source_preview_workers as _ui_sp
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from core import source_frames as sources
from core.render_context import build_render_context
from tests.test_retouch import _dialog


def _wait(predicate, qtest, steps=500):
    for _ in range(steps):
        if predicate():
            return True
        qtest.qWait(10)
    return predicate()


def test_source_worker_warps_at_full_resolution_without_changing_opencv_threads(monkeypatch):
    import cv2
    from core import registration
    from dialogs import retouch as dialog_module
    from utils.image_utils import to_display_uint8
    from utils.linear_dng import LinearDNGMetadata, develop_linear

    pixels = np.random.default_rng(19).integers(0, 45000, (80, 96, 3), dtype=np.uint16)
    matrix = np.array([[1., 0.015, 2.4], [-0.02, 1., -0.6], [0.0001, 0., 1.]])
    size = pixels.shape[1::-1]
    expected = cv2.warpPerspective(pixels, matrix, size, flags=cv2.INTER_LANCZOS4)
    fingerprint = registration._perspective_source(pixels, pixels, None)
    warp = registration.PerspectiveWarp(fingerprint, tuple(matrix.flat), matrix.dtype.str, size)
    frame = sources.process_frame(pixels, warp)
    metadata = LinearDNGMetadata(tuple(map(tuple, np.eye(3))), (0.8, 1., 0.7))
    context = build_render_context([frame], expected, linear_dng_metadata=metadata)

    def forbidden(*args):
        pytest.fail('Retouch changed the process-wide OpenCV thread setting')

    monkeypatch.setattr(registration, '_active_backend_bounds_threads', lambda: True)
    monkeypatch.setattr(cv2, 'setNumThreads', forbidden)
    worker = dialog_module._SourceWorker(context.frames[0], 0, 1, metadata, None, 3)
    with registration.deferred_warp_threads(7):
        worker.run()
        assert registration._deferred_warp_threads.get() == 7
    assert worker.error is None
    np.testing.assert_array_equal(worker.pixels, expected)
    np.testing.assert_array_equal(worker.display, to_display_uint8(develop_linear(expected, metadata)))
    assert worker.masked_display is None


def test_source_worker_precomputes_masked_display_and_preserves_pure_source(qapp):
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog, _SourceWorker

    pixels = np.full((64, 80, 3), 180, np.uint8)
    pixels[:10, :] = 0  # border-connected black fill -> invalid mask region
    context = build_render_context([pixels], pixels, filenames=["f0.png"], aligned=True)
    worker = _SourceWorker(context.frames[0], 0, 1, None, None, 1)
    worker.run()
    assert worker.error is None
    assert worker.valid is not None
    assert worker.masked_display is not None
    assert tuple(worker.display[0, 0]) == (0, 0, 0)
    assert tuple(worker.masked_display[0, 0]) == (80, 80, 160)
    assert tuple(worker.masked_display[30, 40]) == (180, 180, 180)

    record = OutputRecord.create(pixels, "result.png", context=context)
    dlg = RetouchDialog(None, record=record, apply_callback=lambda *_: (True, ""))
    try:
        dlg._set_source_display(worker.display, worker.valid, masked_display=worker.masked_display)
        assert dlg._source_display is worker.masked_display
        assert dlg._pure_source_qimage.pixelColor(0, 0).getRgb()[:3] == (0, 0, 0)
        assert dlg._source_qimage.pixelColor(0, 0).getRgb()[:3] == (160, 80, 80)
    finally:
        dlg._allow_close = True
        dlg.close()


@pytest.mark.parametrize('method', ['ecc', 'openfocus', 'translation'])
def test_registered_source_keeps_border_connected_black_sampleable(qapp, monkeypatch, method):
    from functools import partial
    from core import registration, render_context
    from core.openfocus_alignment import AlignmentTransform, TranslationTransform, apply_alignment, apply_translation
    from dialogs.retouch import _SourceWorker
    from utils.retouch import RetouchDocument

    pixels = np.full((64, 96, 3), 150, np.uint8)
    pixels[:, :40] = 0
    base = np.full_like(pixels, 180)
    height, width = pixels.shape[:2]
    fingerprint = registration._perspective_source(pixels, pixels, None)
    if method == 'ecc':
        matrix = (1., 0., 16.25, 0., 1., 0., -0.002, 0., 1.)
        warp = registration.PerspectiveWarp(fingerprint, matrix, '<f8', (width, height), method=method)
    elif method == 'openfocus':
        f8 = (-16., 0., 0., 0., 0., 1., 1., 1.)
        transform = AlignmentTransform(0, f8, f8, fingerprint, 0)
        warp = partial(apply_alignment, transform=transform)
    else:
        transform = TranslationTransform(0, 16., 0., 16., 0., fingerprint)
        warp = partial(apply_translation, transform=transform)
    processed = sources.process_frame(pixels, warp)
    context = build_render_context([processed], base, aligned=True, roi_rect=(4, 4, 84, 56), roi_mode='paste')
    frame = context.frames[0]

    def forbid_flood_fill(*args, **kwargs):
        pytest.fail('Registered source validity inspected pixel values')

    monkeypatch.setattr(render_context, '_alignment_valid_mask', forbid_flood_fill)
    native = _SourceWorker(frame, 0, 1, None, None)
    native.run()
    assert native.error is None
    assert not native.valid[:, :12].any() and native.valid[:, 12:].all()
    assert tuple(native.masked_display[16, 10]) == (80, 80, 160)
    assert tuple(native.masked_display[16, 14]) == (0, 0, 0)

    def forbid_full_resolution(*args, **kwargs):
        pytest.fail('Changing the source proxy resolved native source pixels')

    with monkeypatch.context() as patch:
        patch.setattr(RetouchDocument, 'resolve_source_frame', forbid_full_resolution)
        proxy = _SourceWorker(frame, 0, 2, None, None, proxy_only=True, display_edge=42)
        proxy.run()
    assert proxy.error is None and proxy.pixels is None
    assert proxy.display_valid.shape == (28, 42)
    assert not proxy.display_valid[:, :6].any() and proxy.display_valid[:, 6:].all()
    assert tuple(proxy.masked_display[8, 4]) == (80, 80, 160)
    assert tuple(proxy.masked_display[8, 8]) == (0, 0, 0)

    doc = RetouchDocument(base, context)
    doc.diameter = 12
    assert not doc.begin_stroke(14, 20)
    assert doc.begin_stroke(18, 20)
    doc.end_stroke()
    assert tuple(doc.result()[20, 18]) == (0, 0, 0)
    assert tuple(doc.result()[20, 15]) == (180, 180, 180)


def test_registration_coverage_retains_intermediate_warp_bounds():
    from core import registration

    pixels = np.zeros((20, 32, 3), np.uint8)
    frame = pixels
    for shift in (4., -4.):
        resolved = sources.resolve_frame(frame)
        fingerprint = registration._perspective_source(frame, resolved, None)
        matrix = (1., 0., shift, 0., 1., 0., 0., 0., 1.)
        warp = registration.PerspectiveWarp(fingerprint, matrix, '<f8', (32, 20))
        frame = sources.process_frame(frame, warp)

    covered, = build_render_context([frame], pixels, aligned=True).frames
    valid = covered.valid_mask()
    assert valid[:, :28].all() and not valid[:, 28:].any()
    cropped = sources.crop_frame(frame, 0, 0, 28, 20)
    covered, = build_render_context([cropped], pixels[:, :28], aligned=True).frames
    assert covered.valid_mask() is None


def test_source_worker_publishes_bounded_display_before_full_pixels(monkeypatch):
    from dialogs import retouch as dialog_module

    pixels = np.full((40, 50, 3), 90, np.uint8)
    context = build_render_context([pixels], pixels, filenames=["f0.png"], algorithm="test")
    order = []
    bounded = np.full((8, 10, 3), 33, np.uint8)

    def resolve(frame, cancelled=None):
        order.append("full")
        return frame

    monkeypatch.setattr(dialog_module.RetouchDocument, "resolve_source_frame", staticmethod(resolve))
    worker = dialog_module._SourceWorker(context.frames[0], 0, 7, None, None, 1, navigation_edge=10)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: (order.append("preview"), bounded)[1])
    emitted = []
    worker.preview_ready.connect(lambda *args: emitted.append(args))
    worker.run()
    assert order == ["preview", "full"]
    assert len(emitted) == 1 and emitted[0][:2] == (7, 0)
    assert emitted[0][2] is bounded and worker.navigation is bounded

    # Without a preview, the finished display is kept at the bounded size.
    worker = dialog_module._SourceWorker(context.frames[0], 0, 8, None, None, 1, navigation_edge=10)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: None)
    worker.run()
    assert worker.display.shape == (40, 50, 3)
    assert max(worker.navigation.shape[:2]) == 10

    # A frame that already has a bounded display goes straight to full pixels.
    worker = dialog_module._SourceWorker(context.frames[0], 0, 9, None, None, 1)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: order.append("unexpected"))
    worker.run()
    assert "unexpected" not in order and worker.navigation is None


def test_bounded_preview_replays_exposure_on_a_real_reduced_raw(tmp_path, monkeypatch):
    from dialogs import retouch as dialog_module
    from tests.test_cfa_dng import Sensor, export_sensor
    from utils import linear_dng
    from utils.image_utils import apply_exposure_gain, to_display_uint8

    sensor = Sensor()
    width, height = sources.PREVIEW_EDGE * 2, 256
    sensor.sizes.width, sensor.sizes.height = width, height
    sensor.sizes.raw_width, sensor.sizes.raw_height = width + 8, height + 4
    y, x = np.indices((height + 4, width + 8))
    sensor.raw_image = (600 + x * 5 + y * 13).astype(np.uint16)
    path = export_sensor(tmp_path, monkeypatch, sensor)
    frame, = sources.scan_source(path, linear=True)
    assert not frame.preview_is_available
    captured = frame.preview
    metadata = frame.linear_metadata
    reduced, _ = linear_dng.load_linear_raw(path, scale_factor=0.5)
    assert reduced.shape == (height // 2, width // 2, 3)

    gain = 1.75
    exposed, = sources.exposure_frames([frame], [gain])
    cropped = sources.crop_frame(exposed, 128, 32, 960, 160)
    result = np.zeros(cropped.shape, np.uint16)
    context = build_render_context([cropped], result, linear_dng_metadata=metadata)
    order = []
    real_load = linear_dng.load_linear_raw

    def load(*args, **kwargs):
        order.append(kwargs['scale_factor'])
        return real_load(*args, **kwargs)

    monkeypatch.setattr(linear_dng, 'load_linear_raw', load)
    worker = dialog_module._SourceWorker(context.frames[0], 0, 1, metadata, None,
                                         navigation_edge=480)
    worker.preview_ready.connect(lambda *args: order.append(args[2]))
    worker.run()
    assert worker.error is None
    assert len(order) == 3 and order[0] == 0.5 and order[2] == 1.0
    assert frame.preview is captured

    # The crop lands exactly on half-resolution pixel centers. Test the
    # published display and the full pixels independently in their own domains.
    preview_linear = apply_exposure_gain(reduced, gain)[16:96, 64:544]
    expected = to_display_uint8(linear_dng.develop_linear(preview_linear, metadata))
    np.testing.assert_array_equal(order[1], expected)
    full, _ = real_load(path, scale_factor=1.0)
    full_linear = apply_exposure_gain(full, gain)[32:192, 128:1088]
    np.testing.assert_array_equal(worker.pixels, full_linear)
    np.testing.assert_array_equal(worker.display,
                                  to_display_uint8(linear_dng.develop_linear(full_linear, metadata)))


@pytest.mark.parametrize('unavailable_gain', [False, True])
def test_unreplayable_source_chain_is_rejected_before_preview_decode(tmp_path, monkeypatch, unavailable_gain):
    from dialogs import retouch as dialog_module

    pixels = np.full((40, 50, 3), 90, np.uint16)
    frame = sources.SourceFrame(str(tmp_path / 'source.dng'), 0, pixels.shape, pixels.dtype,
                                None, (0, 0))

    def forbidden(*args, **kwargs):
        pytest.fail('unreplayable chain tried to decode preview pixels')

    processor = sources._ExposureGain(None, 40., None) if unavailable_gain else forbidden
    processed = sources.process_frame(frame, processor)
    context = build_render_context([processed], pixels)
    monkeypatch.setattr(sources, 'ensure_preview', forbidden)
    monkeypatch.setattr(sources, '_decode_raw_preview', forbidden)
    worker = dialog_module._SourceWorker(context.frames[0], 0, 1, None, None, navigation_edge=40)
    assert worker._bounded_preview() is None


@pytest.mark.parametrize('selection', ['ready', 'cancelled', 'failed'])
def test_selected_retouch_preview_yields_and_releases_the_bulk_queue(qapp, tmp_path, monkeypatch, selection):
    import cv2
    from PyQt6.QtCore import Qt
    from core import source_previews
    from dialogs import retouch as dialog_module

    pixels = np.full((40, 50, 3), 90, np.uint8)
    path = tmp_path / 'selected.png'
    assert cv2.imwrite(str(path), pixels)
    frame, = sources.scan_source(path, header_only=True)
    context = build_render_context([frame], pixels)
    first_bulk_started, finish_first_bulk = Event(), Event()
    priority_waiting, selected_started, finish_selected = Event(), Event(), Event()
    second_bulk_started = Event()
    first, second = pixels.copy(), pixels.copy()

    def thumbnail(image, cancelled):
        if image is first:
            first_bulk_started.set()
            finish_first_bulk.wait(5)
        else:
            second_bulk_started.set()
        return image

    real_acquire = source_previews._acquire_preview_turn
    real_ensure = sources.ensure_preview

    def acquire(cancelled, priority, **kwargs):
        if priority:
            priority_waiting.set()
        return real_acquire(cancelled, priority, **kwargs)

    def ensure(source, should_cancel=None):
        selected_started.set()
        finish_selected.wait(5)
        if selection == 'failed':
            raise OSError('preview failed')
        return real_ensure(source, should_cancel=should_cancel)

    def resolve(frame, cancelled=None):
        return replace(frame, image=pixels)

    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 1)
    monkeypatch.setattr(source_previews, '_make_thumbnail', thumbnail)
    monkeypatch.setattr(source_previews, '_acquire_preview_turn', acquire)
    monkeypatch.setattr(sources, 'ensure_preview', ensure)
    monkeypatch.setattr(dialog_module.RetouchDocument, 'resolve_source_frame', staticmethod(resolve))
    bulk = _ui_sp.SourcePreviewWorker([first, second], 'bulk')
    selected = dialog_module._SourceWorker(context.frames[0], 0, 1, None, None, navigation_edge=20)
    preview_emitted = Event()
    selected.preview_ready.connect(lambda *_: preview_emitted.set(), type=Qt.ConnectionType.DirectConnection)

    bulk.start()
    try:
        assert first_bulk_started.wait(2)
        selected.start()
        assert priority_waiting.wait(2)
        if selection == 'cancelled':
            selected.requestInterruption()
            assert selected.wait(2000)
            assert not selected_started.is_set() and selected.navigation is None
            assert not second_bulk_started.is_set()
        else:
            finish_first_bulk.set()
            assert selected_started.wait(2)
            assert not second_bulk_started.is_set()
            finish_selected.set()
            assert selected.wait(2000)
            assert selected.error is None
            np.testing.assert_array_equal(selected.navigation, sources._small(pixels, 20))
            assert preview_emitted.is_set() == (selection == 'ready')
        finish_first_bulk.set()
        assert second_bulk_started.wait(2)
    finally:
        finish_first_bulk.set()
        finish_selected.set()
        bulk.request_cancel()
        selected.requestInterruption()
        bulk_stopped = bulk.wait(3000)
        selected_stopped = selected.wait(3000)
        assert bulk_stopped and selected_stopped


def test_dialog_shows_bounded_display_until_the_full_frame_arrives(qapp, monkeypatch):
    from controllers.output_manager import OutputRecord

    base = np.full((300, 300, 3), 60, np.uint8)
    frames = [np.full((280, 270, 3), 180, np.uint8), np.full((260, 250, 3), 220, np.uint8)]
    context = build_render_context([base, base], base, filenames=["f0.png", "f1.png"], algorithm="test")
    context = replace(context, frames=(
        replace(context.frames[0], image=frames[0], offset_x=10, offset_y=10),
        replace(context.frames[1], image=frames[1], offset_x=50, offset_y=40),
    ))
    record = OutputRecord.create(base, "result.png", context=context)
    dialog, _ = _dialog(qapp, record=record)
    try:
        dialog.doc.source_navigation_previews[1] = None
        monkeypatch.setattr(dialog, "_finish_source_request", lambda: None)
        dialog._select_frame(1)
        request = dialog._source_request
        bounded = np.full((26, 25, 3), 120, np.uint8)

        dialog._source_preview_ready(request - 1, 1, bounded)  # stale selection
        assert dialog._source_display_index == 0
        assert dialog._navigation_preview(1) is None
        dialog._source_preview_ready(request, 1, bounded)
        assert dialog._source_loading and not dialog._source_ready
        assert dialog._source_published is None
        image, width, height, ox, oy = dialog.canvas_image("source")
        assert (width, height, ox, oy) == (250, 260, 50, 40)
        assert image.width() == 25 and image.pixelColor(0, 0).red() == 120
        assert not dialog.begin_stroke(70, 75)

        # Returning to the frame shows the kept display immediately.
        dialog._select_frame(0, initial=True)
        dialog._select_frame(1)
        assert dialog._source_display_index == 1
        assert dialog.canvas_image("source")[0].width() == 25
    finally:
        dialog._allow_close = True
        dialog.reject()


def test_dialog_keeps_bounded_displays_within_the_navigation_budget(qapp, monkeypatch):
    from controllers.output_manager import OutputRecord
    from utils import retouch

    base = np.full((64, 64, 3), 60, np.uint8)
    context = build_render_context([base] * 3, base, filenames=["a.png", "b.png", "c.png"],
                                   algorithm="test")
    record = OutputRecord.create(base, "result.png", context=context)
    dialog, _ = _dialog(qapp, record=record)
    try:
        dialog.doc.source_navigation_previews[:] = [None, None, None]
        display = np.zeros((10, 10, 3), np.uint8)
        monkeypatch.setattr(retouch, "_NAVIGATION_PREVIEW_BYTES", display.nbytes * 2)
        for index in range(3):
            dialog._remember_display_preview(index, display)
        assert sorted(dialog._display_previews) == [0, 1]
        assert dialog._display_preview_bytes == display.nbytes * 2
    finally:
        dialog._allow_close = True
        dialog.reject()
