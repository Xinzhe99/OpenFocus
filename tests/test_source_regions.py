"""Native source sampling and bounded asynchronous display consumers."""
from ui import source_preview_workers as _ui_sp
import threading

import numpy as np
import pytest
from PyQt6.QtTest import QSignalSpy

from core.source_previews import DISPLAY_REGION_MAX_SIDE, render_source_region
from tests._support import wait_until
from ui.source_preview_workers import SourceRegionWorker
from utils.image_utils import to_display_uint8


@pytest.mark.parametrize('scrubbing', [False, True])
def test_source_region_requests_wait_for_retiring_decode_and_keep_latest(qapp, monkeypatch, scrubbing):
    from types import SimpleNamespace
    from PyQt6.QtCore import QObject, pyqtSignal
    from PyQt6.QtWidgets import QSlider
    import core.source_previews
    from main import OpenFocus
    from utils import scalebar, watermark

    created = []

    class Worker(QObject):
        ready = pyqtSignal(object, object, object, object)
        failed = pyqtSignal(object, str)
        finished = pyqtSignal()

        def __init__(self, frame, key, **kwargs):
            super().__init__()
            self.key, self.cancelled, self.requests = key, False, []
            created.append(self)

        def start(self):
            pass

        def submit(self, request):
            self.requests.append(request)

        def request_cancel(self):
            self.cancelled = True

    monkeypatch.setattr(_ui_sp, 'SourceRegionWorker', Worker)
    monkeypatch.setattr(scalebar, 'export_cfg', lambda *args, **kwargs: None)
    monkeypatch.setattr(watermark, 'export_cfg', lambda *args, **kwargs: None)
    frames = [np.zeros((10, 10, 3), np.uint8) for _ in range(3)]
    failures, status = [], []
    window = SimpleNamespace(raw_images=frames, linear_dng_metadata=None,
                             label_manager=SimpleNamespace(snapshot=lambda: None),
                             lbl_source_img=SimpleNamespace(set_source_region_failed=failures.append),
                             statusBar=lambda: SimpleNamespace(showMessage=status.append))
    window._request_source_region = lambda key, request: OpenFocus._request_source_region(window, key, request)
    window.stack_slider = QSlider()
    window._flush_source_region_requests = lambda: OpenFocus._flush_source_region_requests(window)
    window.stack_slider.sliderReleased.connect(window._flush_source_region_requests)
    request = ('view', 1, (0, 0, 10, 10), (10, 10))
    keys = [(0, id(frame), index, index) for index, frame in enumerate(frames)]
    window._source_display_key = keys[0]
    window._request_source_region(keys[0], request)
    window.stack_slider.setSliderDown(scrubbing)
    for key in keys[1:]:
        window._source_display_key = key
        window._request_source_region(key, request)
    assert len(created) == 1 and created[0].cancelled
    created[0].finished.emit()
    if scrubbing:
        assert len(created) == 1
        window.stack_slider.setSliderDown(False)
    assert len(created) == 2 and created[1].key == keys[2]
    assert created[1].requests == [request]
    created[0].failed.emit(keys[0], 'stale source')
    created[1].failed.emit(keys[2], 'original detail failed')
    assert failures == [keys[2]] and status == ['original detail failed']
    window._shutting_down = True
    created[1].finished.emit()


def test_native_region_replaces_thumbnail_on_actual_widget_surface(qapp):
    from widgets.magnifier_label import MagnifierLabel
    from ui.qt_image_utils import cv2_to_pixmap

    image = np.full((600, 800, 3), (20, 100, 220), np.uint8)
    thumbnail = np.zeros((60, 80, 3), np.uint8)
    label = MagnifierLabel()
    label.resize(400, 300)
    requests = []
    label.sourceRegionRequested.connect(lambda key, request: requests.append((key, request)))
    label.show()
    try:
        label.set_display_pixmap(cv2_to_pixmap(thumbnail), source_size=(800, 600), source_key='frame')
        assert label.grab().toImage().pixelColor(200, 150).red() == 0
        key, request = requests[-1]
        tile, rect = render_source_region(image, request[2], request[3])
        assert label.set_source_region(cv2_to_pixmap(tile), rect, source_key=key, request=request)
        color = label.grab().toImage().pixelColor(200, 150)
        assert (color.red(), color.green(), color.blue()) == (220, 100, 20)
    finally:
        label.close()


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [None, 3])
def test_native_region_owns_only_visible_pixels(dtype, channels):
    # A 100MP domain with one broadcast pixel uses no 100MP physical buffer.
    shape = (10000, 10000) + (() if channels is None else (channels,))
    pixel = np.array(91 if dtype == np.uint8 else 23456, dtype=dtype)
    image = np.broadcast_to(pixel, shape)
    tile, rect = render_source_region(image, (7123.25, 8467.75, 51.5, 37.5), (640, 480))
    assert rect == (7123, 8467, 52, 39)
    expected = to_display_uint8(np.full(tile.shape, pixel, dtype=dtype))
    np.testing.assert_array_equal(tile, expected)
    assert tile.flags.owndata
    assert tile.nbytes <= 52 * 39 * (channels or 1)


def test_visible_crop_preserves_native_edges_and_fractional_domain():
    image = np.arange(71 * 97, dtype=np.uint16).reshape(71, 97)
    tile, rect = render_source_region(image, (-12.2, 65.25, 40, 20), (200, 200))
    assert rect == (0, 65, 28, 6)
    np.testing.assert_array_equal(tile, to_display_uint8(image[65:71, :28]))
    empty, rect = render_source_region(image, (-50, -40, 10, 10), (100, 100))
    assert empty is None
    assert rect[2:] == (0, 0)


def test_region_display_allocation_is_capped_independently_of_requested_size():
    image = np.full((48, 64, 3), 170, np.uint8)
    tile, rect = render_source_region(image, (0, 0, 64, 48), (100000, 100000))
    # Enlarging a tile is the painter's job; never allocate zoomed source images.
    assert tile.shape == image.shape
    assert max(tile.shape[:2]) <= DISPLAY_REGION_MAX_SIDE
    assert rect == (0, 0, 64, 48)
    tall = np.full((5000, 16, 3), 170, np.uint8)
    capped, _ = render_source_region(tall, (0, 0, 16, 5000), (100000, 100000))
    assert capped.shape[0] == DISPLAY_REGION_MAX_SIDE
    assert max(capped.shape[:2]) <= DISPLAY_REGION_MAX_SIDE
    assert capped.nbytes <= DISPLAY_REGION_MAX_SIDE * 16 * 3


def test_selected_source_decode_coalesces_requests_and_never_runs_on_gui(qapp, monkeypatch):
    from core import source_frames
    entered, release = threading.Event(), threading.Event()
    owner = threading.get_ident()
    decoded_threads = []
    image = np.full((128, 192, 3), 83, np.uint16)

    def resolve(frame, *, should_cancel=None):
        assert callable(should_cancel) and not should_cancel()
        decoded_threads.append(threading.get_ident())
        entered.set()
        assert release.wait(2)
        return image

    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    worker = SourceRegionWorker(object(), 'generation')
    received = QSignalSpy(worker.ready)
    failed = QSignalSpy(worker.failed)
    worker.submit(('loupe', 0, (10, 10, 32, 24), (100, 100)))
    worker.start()
    try:
        assert entered.wait(2)
        for serial in range(1, 40):
            worker.submit(('loupe', serial, (serial, 10, 32, 24), (100, 100)))
        latest = ('loupe', 40, (40, 10, 32, 24), (100, 100))
        worker.submit(latest)
        release.set()
        if not received:
            received.wait(2000)
        assert received, list(failed)
        assert len(received) == 1
        assert received[0][0] == 'generation'
        assert received[0][1] == latest
        assert received[0][2].shape == (24, 32, 3)
        assert len(decoded_threads) == 1
        assert decoded_threads[0] != owner
    finally:
        release.set()
        worker.request_cancel()
        assert worker.wait(2000)


def test_cancelled_original_cannot_publish_a_late_tile(qapp, monkeypatch):
    from core import source_frames
    entered, release = threading.Event(), threading.Event()
    cancellation_checks = []

    def resolve(frame, *, should_cancel=None):
        cancellation_checks.append(should_cancel)
        entered.set()
        assert release.wait(2)
        return np.full((80, 100, 3), 128, np.uint8)

    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    worker = SourceRegionWorker(object(), 'old-generation')
    received = QSignalSpy(worker.ready)
    worker.submit(('view', 1, (10, 10, 20, 20), (20, 20)))
    worker.start()
    try:
        assert entered.wait(2)
        worker.request_cancel()
        assert callable(cancellation_checks[0]) and cancellation_checks[0]()
        release.set()
        assert worker.wait(2000)
        qapp.processEvents()
        assert len(received) == 0
    finally:
        release.set()
        worker.request_cancel()
        assert worker.wait(2000)


def test_native_camera_linear_region_matches_full_display_development():
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    metadata = LinearDNGMetadata(((0.8293, -0.1611, -0.1132),
                                   (-0.4759, 1.2711, 0.2275),
                                   (-0.0307, 0.1334, 0.8147)), (0.5, 1.0, 0.75))
    image = np.random.default_rng(73).integers(0, 50000, (96, 128, 3), dtype=np.uint16)
    full = to_display_uint8(develop_linear(image, metadata))
    tile, rect = render_source_region(image, (29, 17, 43, 51), (300, 300), metadata)
    assert rect == (29, 17, 43, 51)
    np.testing.assert_array_equal(tile, full[17:68, 29:72])


def test_native_transparent_crop_keeps_global_checkerboard_phase():
    from utils.image_utils import composite_transparent_for_display
    image = np.full((83, 101, 4), (22, 74, 138, 97), np.uint8)
    full = composite_transparent_for_display(image)
    tile, _ = render_source_region(image, (19, 29, 41, 37), (200, 200))
    np.testing.assert_array_equal(tile, full[29:66, 19:60])


def test_fractional_native_crop_does_not_resample_individual_pixels():
    image = np.random.default_rng(81).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    tile, rect = render_source_region(image, (19.25, 29.75, 41, 37), (41, 37))
    assert rect == (19, 29, 42, 38)
    np.testing.assert_array_equal(tile, image[29:67, 19:61])


def test_uncacheable_selected_original_is_resolved_once_across_requests(qapp, tmp_path, monkeypatch):
    import cv2
    from core import source_frames
    from PyQt6.QtCore import Qt
    image = np.full((96, 128, 3), 173, np.uint8)
    path = tmp_path / 'uncached.png'
    assert cv2.imwrite(str(path), image)
    frame = source_frames.scan_source(str(path), header_only=True)[0]
    monkeypatch.setattr(source_frames, 'SOURCE_CACHE', source_frames.FrameCache(max_bytes=0))
    original_resolve = source_frames.resolve_frame
    calls = []
    def resolve(item, *, should_cancel=None):
        calls.append(item)
        return original_resolve(item, should_cancel=should_cancel)
    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    ready = threading.Event()
    results = []
    worker = SourceRegionWorker(frame, 'uncached')
    def receive(*args):
        results.append(args)
        ready.set()
    worker.ready.connect(receive, Qt.ConnectionType.DirectConnection)
    worker.submit(('loupe', 1, (10, 10, 24, 24), (24, 24)))
    worker.start()
    try:
        assert ready.wait(2)
        ready.clear()
        worker.submit(('loupe', 2, (40, 40, 24, 24), (24, 24)))
        assert ready.wait(2)
        assert len(calls) == 1
        assert [result[1][1] for result in results] == [1, 2]
        for result in results:
            np.testing.assert_array_equal(result[2], np.full((24, 24, 3), 173, np.uint8))
    finally:
        worker.request_cancel()
        assert worker.wait(2000)


def test_region_memory_rejection_preserves_original_pixels(monkeypatch):
    from core import resource_policy
    image = np.full((96, 128, 3), 43000, np.uint16)
    before = image.copy()
    def reject(_required, **_kwargs):
        raise MemoryError('display budget')
    monkeypatch.setattr(resource_policy, 'require_memory', reject)
    with pytest.raises(MemoryError, match='display budget'):
        render_source_region(image, (0, 0, 128, 96), (128, 96))
    np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize('pressure', [False, True])
def test_cold_jpeg_region_during_render(qapp, tmp_path, monkeypatch, pressure):
    from dataclasses import replace
    import cv2
    from PyQt6.QtCore import Qt
    from core import resource_policy, source_frames

    path = tmp_path / 'uncached.jpg'
    image = np.random.default_rng(18).integers(0, 256, (512, 640, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    expected = cv2.imread(str(path))
    source = source_frames.scan_source(str(path), header_only=True)[0]
    assert source.cached_pixels() is None
    cold = SourceRegionWorker(source, 'cold')
    warm_frame = source_frames.RetainedFrame(source, None, expected.shape, expected.dtype, pixels=expected)
    warm = SourceRegionWorker(warm_frame, 'warm')
    cold_ready, warm_ready, held, release, rejected = (threading.Event() for _ in range(5))
    results = {}

    original_probe = resource_policy.probe_memory
    original_require = resource_policy.require_memory

    def probe():
        snapshot = original_probe()
        if pressure and held.is_set() and not release.is_set():
            # Physical RAM is sufficient. Only the parent process's remaining
            # commit allowance disallows a new JPEG decode.
            return replace(snapshot, process_commit_headroom=2 * 1024 * 1024)
        return snapshot

    def require(*args, **kwargs):
        try:
            return original_require(*args, **kwargs)
        except resource_policy.ResourceLimitError:
            rejected.set()
            raise

    monkeypatch.setattr(resource_policy, 'probe_memory', probe)
    monkeypatch.setattr(resource_policy, 'require_memory', require)

    def receive(key, request, pixels, _rect):
        results[key] = (request, pixels)
        (warm_ready if key == 'warm' else cold_ready).set()

    cold.ready.connect(receive, Qt.ConnectionType.DirectConnection)
    warm.ready.connect(receive, Qt.ConnectionType.DirectConnection)

    def render():
        with resource_policy.heavy_job():
            held.set()
            release.wait()

    owner = threading.Thread(target=render)
    owner.start()
    first = ('loupe', 1, (0, 0, 20, 20), (20, 20))
    latest = ('loupe', 2, (10, 10, 20, 20), (20, 20))
    try:
        assert held.wait(2)
        cold.submit(first)
        cold.start()
        if pressure:
            assert rejected.wait(2)
            cold.submit(latest)
            warm_request = ('loupe', 3, (30, 30, 20, 20), (20, 20))
            warm.submit(warm_request)
            warm.start()
            assert warm_ready.wait(2)
            assert not cold_ready.is_set()
            assert results['warm'][0] == warm_request
            np.testing.assert_array_equal(results['warm'][1], expected[30:50, 30:50])
            release.set()
            wanted = latest
        else:
            wanted = first
        assert cold_ready.wait(2)
        assert results['cold'][0] == wanted
        x, y, w, h = wanted[2]
        np.testing.assert_array_equal(results['cold'][1], expected[y:y + h, x:x + w])
    finally:
        release.set()
        cold.request_cancel()
        warm.request_cancel()
        assert cold.wait(2000) and warm.wait(2000)
        owner.join(2)


def test_native_rgb_tiff_region_skips_full_decode_and_snapshot(qapp, tmp_path, monkeypatch):
    import tifffile
    from PyQt6.QtCore import Qt
    from core import frame_storage, source_frames

    rgb = np.random.default_rng(28).integers(0, 65536, (96, 128, 3), dtype=np.uint16)
    path = tmp_path / 'plain.tif'
    tifffile.imwrite(path, rgb, photometric='rgb')
    frame = source_frames.scan_source(str(path), header_only=True)[0]

    def no_decode(*_args, **_kwargs):
        raise AssertionError('Native TIFF regions must skip the full decoder')

    monkeypatch.setattr(source_frames.SourceFrame, '_decode', no_decode)
    worker = SourceRegionWorker(frame, 'direct')
    ready = threading.Event()
    results, paths = [], []
    worker.ready.connect(lambda *args: (results.append(args), ready.set()), Qt.ConnectionType.DirectConnection)
    worker.submit(('loupe', 1, (10, 15, 20, 30), (20, 30)))
    with frame_storage.observe_temp_files(paths.append):
        worker.start()
        try:
            assert ready.wait(2)
            assert results[0][3] == (10, 15, 20, 30)
            np.testing.assert_array_equal(results[0][2], to_display_uint8(rgb[15:45, 10:30, ::-1]))
            assert not paths
        finally:
            worker.request_cancel()
            assert worker.wait(2000)


def test_previews_publish_each_completed_thumbnail_without_waiting_for_batch(qapp, monkeypatch):
    from core import source_previews
    slow_started, release = threading.Event(), threading.Event()
    frames = [object(), object(), object()]
    owner = threading.get_ident()
    threads = []

    def preview(frame, should_cancel=None):
        threads.append(threading.get_ident())
        if frame is frames[0]:
            slow_started.set()
            assert release.wait(5)
        return np.full((80, 120, 3), 32 if frame is frames[0] else 160, np.uint16)

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 2)
    worker = _ui_sp.SourcePreviewWorker(frames, 'stack')
    received = QSignalSpy(worker.ready)
    worker.start()
    try:
        assert slow_started.wait(2)
        # The third thumbnail must replace the free slot while the first is blocked.
        # QSignalSpy.wait would miss one that arrives between the check and the wait.
        assert wait_until(lambda: len(received) >= 2)
        assert [entry[:3] for entry in received] == [
            ['stack', 1, id(frames[1])], ['stack', 2, id(frames[2])],
        ]
        assert all(entry[3].shape == (27, 40, 3) for entry in received)
        assert all(thread != owner for thread in threads)
        release.set()
        assert worker.wait(2000)
        qapp.processEvents()
        assert sorted(item[1] for item in received) == [0, 1, 2]
    finally:
        release.set()
        worker.request_cancel()
        assert worker.wait(2000)


def test_preview_switch_cancels_old_work_and_serializes_same_frame(qapp, monkeypatch):
    from core import source_previews
    entered, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    frame = object()
    active, calls = [], []

    def preview(source, should_cancel=None):
        with lock:
            active.append(source)
            calls.append(source)
            assert len(active) == 1
            first = len(calls) == 1
        try:
            if first:
                entered.set()
                assert release.wait(5)
            return np.full((12, 16, 3), 42, np.uint8)
        finally:
            with lock:
                active.remove(source)

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 2)
    old = _ui_sp.SourcePreviewWorker([frame], 'old', [0])
    new = _ui_sp.SourcePreviewWorker([frame], 'new', [0])
    old_ready, new_ready = QSignalSpy(old.ready), QSignalSpy(new.ready)
    old.start()
    try:
        assert entered.wait(2)
        old.request_cancel()
        new.start()
        release.set()
        assert old.wait(2000) and new.wait(2000)
        qapp.processEvents()
        assert not old_ready
        assert len(new_ready) == 1
        assert new_ready[0][:3] == ['new', 0, id(frame)]
        assert calls == [frame, frame]
    finally:
        release.set()
        old.request_cancel()
        new.request_cancel()
        assert old.wait(2000) and new.wait(2000)


def test_preview_failure_does_not_block_other_thumbnails(qapp, monkeypatch):
    from core import source_previews
    frames = [object(), object(), object()]

    def preview(frame, should_cancel=None):
        if frame is frames[1]:
            raise OSError('preview failed')
        return np.full((10, 20, 3), 80, np.uint8)

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 2)
    worker = _ui_sp.SourcePreviewWorker(frames, 'stack')
    received, failed = QSignalSpy(worker.ready), QSignalSpy(worker.failed)
    worker.start()
    try:
        assert worker.wait(2000)
        qapp.processEvents()
        assert sorted(row[1] for row in received) == [0, 2]
        assert list(failed[0]) == ['stack', 'preview failed']
        assert len(failed) == 1
    finally:
        worker.request_cancel()
        assert worker.wait(2000)


def test_preview_parallelism_respects_memory_and_cpu_budget(monkeypatch):
    from core import resource_policy, source_previews
    snapshot = resource_policy.ResourceSnapshot(physical_cores=8, logical_cpus=8)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda: snapshot)
    for budget, expected in [(0, 1), (source_previews._PREVIEW_WORKING_BYTES, 1),
                             (2 * source_previews._PREVIEW_WORKING_BYTES, 2),
                             (20 * source_previews._PREVIEW_WORKING_BYTES, 4)]:
        monkeypatch.setattr(resource_policy, 'ram_budget', lambda unused, value=budget: value)
        assert source_previews._preview_parallelism() == expected
    monkeypatch.setattr(resource_policy, 'cpu_capacity', lambda unused, preference: 1)
    assert source_previews._preview_parallelism() == 1
    monkeypatch.setattr(resource_policy, 'cpu_capacity', lambda unused, preference: 8)
    assert source_previews._preview_parallelism() == 6
    jpeg_bytes = source_previews._JPEG_PREVIEW_WORKING_BYTES
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 2 * jpeg_bytes - 1)
    assert source_previews._preview_parallelism(jpeg_bytes) == 1
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 10 * jpeg_bytes)
    assert source_previews._preview_parallelism(jpeg_bytes) == 4


def test_bulk_working_bytes_shrinks_only_for_single_scan_jpeg_batches():
    from types import SimpleNamespace
    from core import source_previews

    def jpeg(single_scan):
        return SimpleNamespace(_jpeg_components=3, _jpeg_single_scan=single_scan)

    assert source_previews._SINGLE_SCAN_JPEG_WORKING_BYTES == 24 * 1024 * 1024
    assert source_previews._bulk_working_bytes([jpeg(True), jpeg(True)]) == source_previews._SINGLE_SCAN_JPEG_WORKING_BYTES
    assert source_previews._bulk_working_bytes([jpeg(True), jpeg(False)]) == source_previews._JPEG_PREVIEW_WORKING_BYTES
    assert source_previews._bulk_working_bytes([jpeg(False)]) == source_previews._JPEG_PREVIEW_WORKING_BYTES
    assert source_previews._bulk_working_bytes([object(), jpeg(True)]) == source_previews._PREVIEW_WORKING_BYTES
    assert source_previews._bulk_working_bytes([]) == source_previews._PREVIEW_WORKING_BYTES


def test_single_scan_jpeg_parallelism_scales_above_the_default_budget(monkeypatch):
    from core import resource_policy, source_previews
    snapshot = resource_policy.ResourceSnapshot(physical_cores=8, logical_cpus=8)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda: snapshot)
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 100 * 1024 * 1024)
    assert source_previews._preview_parallelism() == 1  # 100 MB admits one 72 MB decode
    single_scan = source_previews._preview_parallelism(source_previews._SINGLE_SCAN_JPEG_WORKING_BYTES)
    assert single_scan == 4  # the same 100 MB admits four 24 MB single-scan decodes


def test_bulk_preview_worker_admits_single_scan_jpegs_at_reduced_working_bytes(qapp, monkeypatch):
    from types import SimpleNamespace
    from core import source_previews

    frames = [SimpleNamespace(_jpeg_components=3, _jpeg_single_scan=True) for _ in range(3)]
    recorded = []
    monkeypatch.setattr(source_previews, '_preview_parallelism',
                        lambda working_bytes: recorded.append(working_bytes) or 2)
    monkeypatch.setattr(source_previews, '_make_thumbnail_with_preview',
                        lambda frame, cancelled: (np.zeros((40, 40, 3), np.uint8), None, None))
    worker = _ui_sp.SourcePreviewWorker(frames, 'bulk')
    worker.start()
    try:
        assert worker.wait(5000)
    finally:
        worker.request_cancel()
        assert worker.wait(2000)
    assert recorded and set(recorded) == {source_previews._SINGLE_SCAN_JPEG_WORKING_BYTES}


def test_selected_preview_takes_turn_before_next_batch(qapp, monkeypatch):
    from core import source_previews
    first_started, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    frames = [object() for _ in range(4)]
    order = []

    def preview(frame, should_cancel=None):
        with lock:
            order.append(frame)
        if frame is frames[0]:
            first_started.set()
            assert release.wait(5)
        return np.zeros((10, 10, 3), np.uint8)

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 1)
    bulk = _ui_sp.SourcePreviewWorker(frames, 'bulk', [0, 1, 2])
    selected = _ui_sp.SourcePreviewWorker(frames, 'selected', [3])
    bulk.start()
    try:
        assert first_started.wait(2)
        selected.start()
        # Observe the selected worker entering the admission queue before
        # releasing the currently executing preview.
        with source_previews._PREVIEW_CONDITION:
            assert source_previews._PREVIEW_CONDITION.wait_for(
                lambda: source_previews._PREVIEW_PRIORITY_WAITERS == 1, timeout=2)
        release.set()
        assert bulk.wait(2000) and selected.wait(2000)
        assert order == [frames[0], frames[3], frames[1], frames[2]]
    finally:
        release.set()
        bulk.request_cancel()
        selected.request_cancel()
        assert bulk.wait(2000) and selected.wait(2000)


def test_cancelled_stack_does_not_start_remaining_frames_or_exceed_limit(qapp, monkeypatch):
    from core import source_previews
    both_started, release = threading.Event(), threading.Event()
    lock = threading.Lock()
    frames = [object() for _ in range(8)]
    active = 0
    peak = 0
    calls = []

    def preview(frame, should_cancel=None):
        nonlocal active, peak
        with lock:
            calls.append(frame)
            active += 1
            peak = max(peak, active)
            if active == 2:
                both_started.set()
        try:
            assert release.wait(5)
            return np.zeros((10, 10, 3), np.uint8)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    monkeypatch.setattr(source_previews, '_preview_parallelism', lambda _working_bytes: 2)
    old = _ui_sp.SourcePreviewWorker(frames, 'deleted')
    new = _ui_sp.SourcePreviewWorker(frames, 'replacement', [5])
    old_ready, new_ready = QSignalSpy(old.ready), QSignalSpy(new.ready)
    old.start()
    try:
        assert both_started.wait(2)
        old.request_cancel()
        new.start()
        release.set()
        assert old.wait(2000) and new.wait(2000)
        qapp.processEvents()
        assert peak == 2
        assert set(calls) == {frames[0], frames[1], frames[5]}
        assert not old_ready
        assert len(new_ready) == 1 and new_ready[0][2] == id(frames[5])
    finally:
        release.set()
        old.request_cancel()
        new.request_cancel()
        assert old.wait(2000) and new.wait(2000)


def test_preview_waits_for_active_render_and_can_be_cancelled(qapp, monkeypatch):
    from core import resource_policy, source_previews
    render_started, release = threading.Event(), threading.Event()
    decoded = threading.Event()

    def render():
        with resource_policy.heavy_job():
            render_started.set()
            assert release.wait(5)

    def preview(frame, should_cancel=None):
        decoded.set()
        return np.zeros((10, 10, 3), np.uint8)

    monkeypatch.setattr(source_previews, 'ensure_preview', preview)
    owner = threading.Thread(target=render)
    owner.start()
    worker = _ui_sp.SourcePreviewWorker([object()], 'pending')
    received = QSignalSpy(worker.ready)
    try:
        assert render_started.wait(2)
        worker.start()
        worker.request_cancel()
        assert worker.wait(2000)
        qapp.processEvents()
        assert not decoded.is_set() and not received
    finally:
        release.set()
        owner.join(2)
        worker.request_cancel()
        assert worker.wait(2000)


def test_selected_preview_is_available_during_heavy_work(qapp, tmp_path):
    import cv2
    from core import resource_policy, source_previews, source_frames

    image = np.full((64, 96, 3), (20, 80, 140), np.uint8)
    path = tmp_path / 'selected.png'
    assert cv2.imwrite(str(path), image)
    frame = source_frames.scan_source(str(path), header_only=True)[0]
    started, release = threading.Event(), threading.Event()

    def active_job():
        with resource_policy.heavy_job():
            started.set()
            assert release.wait(5)

    owner = threading.Thread(target=active_job)
    owner.start()
    worker = _ui_sp.SourcePreviewWorker([frame], 'selected', [0], selected_display=True)
    received = QSignalSpy(worker.ready)
    try:
        assert started.wait(2)
        worker.start()
        if not received:
            assert received.wait(2000)
        assert not release.is_set()
        np.testing.assert_array_equal(received[0][3][0, 0], image[0, 0])
    finally:
        release.set()
        owner.join(2)
        worker.request_cancel()
        assert worker.wait(2000)


def test_selected_preview_bypasses_bulk_preview_waiting_for_render(qapp, tmp_path, monkeypatch):
    import cv2
    from contextlib import contextmanager
    from core import resource_policy, source_previews, source_frames

    image = np.full((64, 96, 3), (20, 80, 140), np.uint8)
    path = tmp_path / 'selected-during-bulk.png'
    assert cv2.imwrite(str(path), image)
    frame = source_frames.scan_source(str(path), header_only=True)[0]
    started, release, bulk_waiting = threading.Event(), threading.Event(), threading.Event()
    original_heavy_job = resource_policy.heavy_job

    @contextmanager
    def observed_heavy_job(*args, **kwargs):
        bulk_waiting.set()
        with original_heavy_job(*args, **kwargs):
            yield

    monkeypatch.setattr(resource_policy, 'heavy_job', observed_heavy_job)

    def active_job():
        with original_heavy_job():
            started.set()
            release.wait(5)

    owner = threading.Thread(target=active_job)
    bulk = _ui_sp.SourcePreviewWorker([frame, frame], 'bulk')
    selected = _ui_sp.SourcePreviewWorker([frame], 'selected', [0], selected_display=True)
    received = QSignalSpy(selected.ready)
    owner.start()
    try:
        assert started.wait(2)
        bulk.start()
        assert bulk_waiting.wait(2)
        selected.start()
        if not received:
            assert received.wait(1000)
        assert not release.is_set()
        np.testing.assert_array_equal(received[0][3][0, 0], image[0, 0])
    finally:
        release.set()
        owner.join(2)
        bulk.request_cancel()
        selected.request_cancel()
        assert bulk.wait(2000) and selected.wait(2000)


@pytest.mark.parametrize('dtype,channels', [(np.uint16, 3), (np.float32, 3), (np.uint8, 4)])
def test_preview_thumbnail_preserves_original_pixels(qapp, dtype, channels):
    import cv2
    from core import source_previews
    image = np.arange(12 * 20 * channels, dtype=dtype).reshape(12, 20, channels)
    before = image.copy()
    worker = _ui_sp.SourcePreviewWorker([image], 'pixels')
    received = QSignalSpy(worker.ready)
    worker.start()
    try:
        assert worker.wait(2000)
        qapp.processEvents()
        assert len(received) == 1
        expected = to_display_uint8(cv2.resize(before, (20, 12), interpolation=cv2.INTER_AREA))
        np.testing.assert_array_equal(received[0][3], expected)
        np.testing.assert_array_equal(image, before)
    finally:
        worker.request_cancel()
        assert worker.wait(2000)


def test_idle_region_workers_take_turns_and_deliver_latest(qapp):
    from PyQt6.QtCore import Qt
    images = [np.full((32, 40, 3), value, np.uint8) for value in (37, 91)]
    workers = [SourceRegionWorker(image, key) for image, key in zip(images, ('left', 'right'))]
    events = [threading.Event(), threading.Event()]
    results = [[], []]
    for index, worker in enumerate(workers):
        def receive(*args, index=index):
            results[index].append(args)
            events[index].set()
        worker.ready.connect(receive, Qt.ConnectionType.DirectConnection)
        worker.start()
    try:
        for serial, index, kind in ((1, 0, 'view'), (1, 1, 'view'),
                                    (2, 0, 'loupe'), (2, 1, 'loupe'),
                                    (3, 0, 'view'), (3, 1, 'view')):
            request = (kind, serial, (3, 4, 12, 10), (12, 10))
            events[index].clear()
            workers[index].submit(request)
            assert events[index].wait(2)
            key, actual, tile, rect = results[index][-1]
            assert key == ('left', 'right')[index] and actual == request
            expected, expected_rect = render_source_region(images[index], request[2], request[3])
            assert rect == expected_rect
            np.testing.assert_array_equal(tile, expected)
    finally:
        for worker in workers:
            worker.request_cancel()
        for worker in workers:
            assert worker.wait(2000)


@pytest.mark.parametrize('failure', ['resolve', 'preflight', 'store', 'sample'])
def test_region_failure_releases_turn_and_snapshot(qapp, monkeypatch, failure):
    from PyQt6.QtCore import Qt
    from core import frame_storage, source_frames, source_previews
    source = object()
    image = np.full((24, 28, 3), 42, np.uint8)
    original_resolve = source_frames.resolve_frame
    original_select = frame_storage.select_scratch
    original_store = frame_storage.store_frame
    original_render = source_previews.render_source_region
    paths = []
    def resolve(frame, **kwargs):
        if frame is source:
            if failure == 'resolve':
                raise RuntimeError('resolve failed')
            return image
        return original_resolve(frame, **kwargs)
    def select(*args, **kwargs):
        if failure == 'preflight':
            raise RuntimeError('preflight failed')
        return original_select(*args, **kwargs)
    def store(*args, **kwargs):
        if failure == 'store':
            raise RuntimeError('store failed')
        return original_store(*args, **kwargs)
    def render(*args, **kwargs):
        if failure == 'sample':
            raise RuntimeError('sample failed')
        return original_render(*args, **kwargs)
    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    monkeypatch.setattr(frame_storage, 'select_scratch', select)
    monkeypatch.setattr(frame_storage, 'store_frame', store)
    monkeypatch.setattr(source_previews, 'render_source_region', render)
    failed = threading.Event()
    failures = []
    worker = SourceRegionWorker(source, 'failure')
    worker.failed.connect(lambda *args: (failures.append(args), failed.set()), Qt.ConnectionType.DirectConnection)
    worker.submit(('view', 1, (0, 0, 10, 10), (10, 10)))
    with frame_storage.observe_temp_files(paths.append):
        worker.start()
        assert failed.wait(2)
        assert worker.wait(2000)
    assert len(failures) == 1 and failure in failures[0][1]
    assert all(not frame_storage.owns_temp_file(path) for path in paths)
    monkeypatch.setattr(source_previews, 'render_source_region', original_render)
    other = SourceRegionWorker(image, 'other')
    ready = threading.Event()
    other.ready.connect(lambda *_: ready.set(), Qt.ConnectionType.DirectConnection)
    other.submit(('view', 1, (0, 0, 10, 10), (10, 10)))
    other.start()
    try:
        assert ready.wait(2)
    finally:
        other.request_cancel()
        assert other.wait(2000)


def test_region_source_change_after_snapshot_is_rejected(qapp, tmp_path):
    import cv2
    from PyQt6.QtCore import Qt
    from core.source_frames import scan_source
    path = tmp_path / 'source.png'
    assert cv2.imwrite(str(path), np.full((24, 28, 3), 42, np.uint8))
    frame = scan_source(str(path), header_only=True)[0]
    worker = SourceRegionWorker(frame, 'source')
    ready, failed = threading.Event(), threading.Event()
    results, errors = [], []
    worker.ready.connect(lambda *args: (results.append(args), ready.set()), Qt.ConnectionType.DirectConnection)
    worker.failed.connect(lambda *args: (errors.append(args), failed.set()), Qt.ConnectionType.DirectConnection)
    worker.submit(('view', 1, (0, 0, 10, 10), (10, 10)))
    worker.start()
    try:
        assert ready.wait(2)
        replacement = tmp_path / 'replacement.png'
        assert cv2.imwrite(str(replacement), np.full((30, 32, 3), 71, np.uint8))
        replacement.replace(path)
        worker.submit(('view', 2, (0, 0, 10, 10), (10, 10)))
        assert failed.wait(2)
        assert len(results) == 1 and len(errors) == 1
    finally:
        worker.request_cancel()
        assert worker.wait(2000)


@pytest.mark.parametrize('phase', ['waiting', 'preparing', 'idle', 'sampling'])
def test_cancelled_region_never_blocks_another_worker(qapp, monkeypatch, phase):
    from PyQt6.QtCore import Qt
    from core import source_frames, source_previews
    image = np.full((24, 28, 3), 67, np.uint8)
    source = object()
    entered, release, ready, other_ready = (threading.Event() for _ in range(4))
    original_resolve = source_frames.resolve_frame
    original_render = source_previews.render_source_region
    def resolve(frame, **kwargs):
        if frame is source:
            if phase == 'preparing':
                entered.set()
                assert release.wait(2)
            return image
        return original_resolve(frame, **kwargs)
    def render(*args, **kwargs):
        if phase == 'sampling' and not entered.is_set():
            entered.set()
            assert release.wait(2)
        return original_render(*args, **kwargs)
    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    monkeypatch.setattr(source_previews, 'render_source_region', render)
    worker = SourceRegionWorker(source, 'old')
    other = SourceRegionWorker(image, 'new')
    received = []
    worker.ready.connect(lambda *args: (received.append(args), ready.set()), Qt.ConnectionType.DirectConnection)
    other.ready.connect(lambda *_: other_ready.set(), Qt.ConnectionType.DirectConnection)
    held = False
    try:
        if phase == 'waiting':
            assert source_previews._SOURCE_DISPLAY.acquire(timeout=2)
            held = True
        worker.submit(('view', 1, (0, 0, 10, 10), (10, 10)))
        worker.start()
        if phase in ('preparing', 'sampling'):
            assert entered.wait(2)
        elif phase == 'idle':
            assert ready.wait(2)
        worker.request_cancel()
        release.set()
        if held:
            source_previews._SOURCE_DISPLAY.release()
            held = False
        assert worker.wait(2000)
        assert len(received) == (1 if phase == 'idle' else 0)
        other.submit(('view', 1, (0, 0, 10, 10), (10, 10)))
        other.start()
        assert other_ready.wait(2)
    finally:
        release.set()
        if held:
            source_previews._SOURCE_DISPLAY.release()
        worker.request_cancel()
        other.request_cancel()
        assert worker.wait(2000)
        assert other.wait(2000)


def test_lazy_region_decodes_are_serial_and_snapshots_reused(qapp, monkeypatch):
    from PyQt6.QtCore import Qt
    from core import source_frames
    sources = [object(), object()]
    images = [np.full((20, 24), value, np.uint16) for value in (500, 900)]
    calls = []
    entered, release, second_entered = threading.Event(), threading.Event(), threading.Event()
    def resolve(frame, **kwargs):
        index = sources.index(frame)
        calls.append(index)
        if index == 0:
            entered.set()
            assert release.wait(2)
        else:
            second_entered.set()
        return images[index]
    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    workers = [SourceRegionWorker(source, index) for index, source in enumerate(sources)]
    events = [threading.Event(), threading.Event()]
    results = [[], []]
    for index, worker in enumerate(workers):
        def receive(*args, index=index):
            results[index].append(args)
            events[index].set()
        worker.ready.connect(receive, Qt.ConnectionType.DirectConnection)
        worker.submit(('view', 1, (2, 3, 10, 8), (10, 8)))
    try:
        workers[0].start()
        assert entered.wait(2)
        workers[1].start()
        assert not second_entered.wait(.1)
        release.set()
        assert events[0].wait(2) and events[1].wait(2)
        for index, worker in enumerate(workers):
            events[index].clear()
            request = ('loupe', 2, (4, 5, 10, 8), (10, 8))
            worker.submit(request)
            assert events[index].wait(2)
            expected, rect = render_source_region(images[index], request[2], request[3])
            assert results[index][-1][1] == request and results[index][-1][3] == rect
            np.testing.assert_array_equal(results[index][-1][2], expected)
        assert calls == [0, 1]
    finally:
        release.set()
        for worker in workers:
            worker.request_cancel()
        for worker in workers:
            assert worker.wait(2000)
