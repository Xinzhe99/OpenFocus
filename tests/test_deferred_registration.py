"""Consumer pixels and lifetimes for deferred CPU perspective registration."""
from ui import workers as _ui_workers
from pathlib import Path
from threading import Event
import sys
import types

import cv2
import numpy as np
import pytest

from core import registration, source_frames


def _pixels(dtype, channels):
    rng = np.random.default_rng(2043)
    gray = cv2.resize(rng.integers(20, 230, (12, 16), np.uint8),
                      (128, 96), interpolation=cv2.INTER_CUBIC)
    image = gray if channels == 1 else np.stack((gray, np.roll(gray, 3, 0),
                                                np.roll(gray, 5, 1)), axis=2)
    if dtype == np.uint16:
        image = image.astype(dtype) * 251 + 7
    else:
        image = image.astype(dtype)
    return [cv2.warpAffine(image, np.float32([[1, 0, i * 2], [0, 1, i]]),
                           (128, 96), borderMode=cv2.BORDER_REFLECT)
            for i in range(3)]


def _sources(tmp_path, frames):
    result = []
    for index, image in enumerate(frames):
        path = tmp_path / f'source-{index}.png'
        assert cv2.imwrite(str(path), image)
        result.append(source_frames.scan_source(str(path), header_only=True)[0])
    return result


def _original(frame):
    while isinstance(frame, source_frames.ProcessedFrame):
        frame = frame.source
    return frame


def _forbidden(message):
    def fail(*_args, **_kwargs):
        raise AssertionError(message)
    return fail


def _run_worker(worker):
    published = []
    worker.finished_signal.connect(lambda *args: published.append(args))
    worker._run_admitted()
    return published


def _stub_registration(monkeypatch, workers_mod, seen):
    class Registration:
        def __init__(self, **kwargs):
            pass

        def process(self, images, **kwargs):
            seen.extend(int(image[0, 0]) for image in images)
            return images

    monkeypatch.setattr(workers_mod, 'ImageRegistration', Registration)


def _mock_tbb_threads(monkeypatch):
    settings = []
    monkeypatch.setattr(cv2, 'currentParallelFramework', lambda: 'TBB', raising=False)
    monkeypatch.setattr(cv2, 'getNumThreads', lambda: 1)
    monkeypatch.setattr(cv2, 'setNumThreads', settings.append)
    return settings


class _DummySource:
    def validate_pixels(self, image, should_cancel):
        pass


def test_preview_and_roi_alignment_identity_tracks_effective_registration_order():
    from controllers.render_manager import RenderManager
    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    window = types.SimpleNamespace(raw_images=frames, source_revision=1,
        current_fusion_method=lambda: 'openfocus_b', current_alignment_method=lambda: 'openfocus',
        registration_parameters_for=lambda method: {}, stack_reverse_order=True)
    manager = RenderManager(window)
    reverse = manager._alignment_key([0, 1, 2])
    assert reverse[-1] == 'reverse-registration-v1'
    assert manager._alignment_key([0, 1, 2], 'guided_filter') != reverse
    window.stack_reverse_order = False
    assert manager._alignment_key([0, 1, 2]) != reverse


@pytest.mark.parametrize('algorithm,alignment,sort_mode,expected', [
    ('openfocus_a', 'openfocus', 'desc', [2, 1, 0]),
    ('openfocus_b', 'openfocus', 'desc', [2, 1, 0]),
    ('openfocus_c', 'openfocus', 'desc', [2, 1, 0]),
    ('openfocus_a', 'openfocus', 'asc', [0, 1, 2]),
    ('openfocus_a', 'ecc', 'desc', [0, 1, 2]),
])
def test_render_registration_direction_preserves_source_order(
        qapp, monkeypatch, algorithm, alignment, sort_mode, expected):
    from core import workers
    from core.multi_focus_fusion import MultiFocusFusion

    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    worker = _ui_workers.RenderWorker(frames, algorithm=algorithm, alignment=alignment,
                                  sort_mode=sort_mode, thread_count=1)
    seen = []

    def process(_registration, images, **kwargs):
        seen.extend(int(image[0, 0]) for image in images)
        return images

    def fuse(images, should_cancel=None, progress_callback=None):
        assert [int(image[0, 0]) for image in images] == [0, 1, 2]
        fusion = MultiFocusFusion(algorithm=algorithm, sort_mode=worker.sort_mode)
        sorted_images = fusion._maybe_sort_input(images)
        assert [int(image[0, 0]) for image in sorted_images] == (
            [2, 1, 0] if sort_mode == 'desc' else [0, 1, 2])
        return images[0], 'CPU', 0.0
    monkeypatch.setattr(registration.ImageRegistration, 'process', process)
    monkeypatch.setattr(worker, '_run_fusion', fuse)
    published = _run_worker(worker)
    assert seen == expected
    assert [int(image[0, 0]) for image in published[0][0]] == [0, 1, 2]

@pytest.mark.parametrize('sort_mode,cached_reverse,expected_start', [
    ('asc', False, 100), ('desc', True, 100),
    ('asc', True, 10), ('desc', False, 10),
])
def test_openfocus_alignment_reuse_requires_matching_direction(
        qapp, monkeypatch, sort_mode, cached_reverse, expected_start):
    from core import workers
    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    cached = [frame + 100 for frame in frames]
    worker = _ui_workers.RenderWorker(
        frames, cached, True, algorithm='openfocus_b', alignment='openfocus',
        sort_mode=sort_mode, thread_count=1)
    worker.last_alignment_options = (worker.alignment, worker.registration_parameters, cached_reverse)
    monkeypatch.setattr(worker, '_run_registration',
                        lambda images, **kwargs: ([image + 10 for image in images], 0.0))
    monkeypatch.setattr(worker, '_run_fusion',
                        lambda images, **kwargs: (images[0], 'CPU', 0.0))
    published = _run_worker(worker)
    assert [int(image[0, 0]) for image in published[0][0]] == [
        expected_start, expected_start + 1, expected_start + 2]


def test_reverse_roi_registration_keeps_source_indices(qapp, monkeypatch):
    from core import workers
    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    seen = []
    _stub_registration(monkeypatch, workers, seen)
    published = _run_worker(
        _ui_workers.ROIAlignmentWorker(frames, alignment='openfocus', reverse_registration=True)
    )
    assert seen == [2, 1, 0]
    assert [int(image[0, 0]) for image in published[0][0]] == [0, 1, 2]


def test_reverse_registration_failure_names_original_frame(qapp):
    from core import workers
    from core.registration_errors import RejectedAlignmentFrame
    frames = [np.full((1, 8), value, np.uint16) for value in (1000, 2000, 3000)]
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='openfocus',
                                  sort_mode='desc', thread_count=1, use_gpu=False,
                                  registration_parameters={'reference_frame': 2})
    published = []
    worker.finished_signal.connect(lambda *args: published.append(args))
    with pytest.raises(RejectedAlignmentFrame, match='frame 3') as raised:
        worker._run_admitted()
    assert raised.value.frame_index == 2
    assert not published


@pytest.mark.parametrize('collect_report', [False, True])
def test_reverse_registration_reports_ecc_recovery_in_source_order(qapp, monkeypatch, collect_report):
    from core import workers

    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='openfocus',
                                  sort_mode='desc', thread_count=1, collect_alignment_report=collect_report)

    def recover(engine, images, **kwargs):
        row = {'method': 'ecc', 'status': 'fallback', 'frame_index': 2, 'reference_index': 0}
        engine.ecc_recovery_report = [row]
        if (report := registration.alignment_report.get()) is not None:
            report.append(dict(row, reason='ECC failed to converge'))
        return images

    monkeypatch.setattr(registration.ImageRegistration, 'process', recover)
    monkeypatch.setattr(worker, '_run_fusion', lambda images, **kwargs: (images[0], 'CPU', 0.0))
    assert len(_run_worker(worker)) == 1
    expected = {'method': 'ecc', 'status': 'fallback', 'frame_index': 0, 'reference_index': 2}
    if collect_report:
        expected['reason'] = 'ECC failed to converge'
    assert worker.alignment_report == [expected]
    assert worker.alignment_report_provenance == 'fresh'


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both', 'openfocus'])
def test_desktop_registration_failure_policy_on_bad_frame(qapp, method):
    from core.registration_errors import RejectedAlignmentFrame
    from core.source_frames import resolve_frame
    from ui.workers import ROIAlignmentWorker

    if method == 'openfocus':
        reference, bad_frame = (np.full((1, 8), value, np.uint16) for value in (1000, 2000))
    else:
        reference = np.random.default_rng(81).integers(0, 256, (128, 128, 3), dtype=np.uint8)
        bad_frame = np.full_like(reference, 80)
    frames = [reference, bad_frame]

    strict = ROIAlignmentWorker(frames, alignment=method, thread_count=1, use_gpu=False)
    with pytest.raises(RejectedAlignmentFrame) as rejected:
        strict._run_admitted()
    assert rejected.value.frame_index == 1

    permissive = ROIAlignmentWorker(frames, alignment=method, thread_count=1, use_gpu=False,
                                     registration_parameters={'failure_policy': 'continue', 'auto_crop': False})
    results = []
    permissive.finished_signal.connect(lambda images, _elapsed: results.append(images))
    permissive._run_admitted()
    aligned, = results
    assert len(aligned) == len(frames)
    for output, original in zip(aligned, frames):
        np.testing.assert_array_equal(resolve_frame(output), original)


def test_reverse_registration_roi_paste_uses_original_base_index(qapp, monkeypatch):
    from PyQt6.QtCore import QRect
    from core import workers
    frames = [np.full((8, 8), i * 50, np.uint8) for i in range(3)]
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='openfocus',
        sort_mode='desc', thread_count=1, roi_rect=QRect(2, 2, 3, 3),
        roi_mode='paste', roi_base_index=0)
    monkeypatch.setattr(worker, '_run_registration', lambda images, **kwargs: (images, 0.0))
    monkeypatch.setattr(worker, '_run_fusion', lambda images, **kwargs: (
        np.full(images[0].shape, 200, np.uint8), 'CPU', 0.0))
    result = _run_worker(worker)[0][1]
    assert result[0, 0] == 0
    assert np.all(result[2:5, 2:5] == 200)


def test_cancelled_reverse_registration_does_not_publish_or_cache(qapp, monkeypatch):
    from core import workers
    frames = [np.full((8, 8), i, np.uint8) for i in range(3)]
    worker = _ui_workers.RenderWorker(frames, algorithm='openfocus_b', alignment='openfocus',
                                  sort_mode='desc', thread_count=1)
    def register(images, should_cancel=None):
        worker.cancel()
        return images, 0.0
    monkeypatch.setattr(worker, '_run_registration', register)
    monkeypatch.setattr(worker, '_save_cached_alignment', lambda images: pytest.fail('saved cancelled plan'))
    published = []
    worker.finished_signal.connect(lambda *args: published.append(args))
    with pytest.raises(registration.RegistrationCancelled):
        worker._run_admitted()
    assert not published


def test_reverse_cache_plan_binds_names_and_sources_in_registration_order(qapp, tmp_path, monkeypatch):
    from core import workers
    from utils import align_cache

    frames = [np.full((16, 16, 3), value, np.uint16) for value in (1000, 2000, 3000)]
    sources = _sources(tmp_path, frames)
    names = [Path(source.path).name for source in sources]
    request = dict(mode='load', save=True, folder=str(tmp_path), filenames=names, identity={})
    parameters = {'max_shift_x_ratio': 0.0, 'max_shift_y_ratio': 0.0, 'magnification': 0.0, 'auto_crop': False}

    def render(sort_mode):
        worker = _ui_workers.RenderWorker(sources, algorithm='openfocus_b', alignment='openfocus',
            sort_mode=sort_mode, registration_parameters=parameters, thread_count=1, use_gpu=False,
            need_fusion=False, disk_cache=request)
        published, = _run_worker(worker)
        assert [_original(frame) for frame in published[0]] == sources
        return worker, published[0]

    cold, registered = render('desc')
    assert cold.alignment_computed and not cold.alignment_reused
    identity = cold.disk_cache['identity']
    assert identity['registration_order'] == 'reverse-v1'
    plan = align_cache.load_alignment_plan(str(tmp_path), names[::-1], sources[::-1], identity=identity)
    assert plan is not None and plan == cold._alignment_plan

    asc, _ = render('asc')
    assert asc.alignment_computed and 'registration_order' not in asc.disk_cache['identity']

    monkeypatch.setattr(registration.ImageRegistration, 'process', _forbidden('missed descending plan cache'))
    warm, cached = render('desc')
    assert warm.alignment_reused and warm.registration_details.reuse == 'disk_plan'
    for original, fresh, restored in zip(frames, registered, cached):
        np.testing.assert_array_equal(source_frames.resolve_frame(fresh), original)
        np.testing.assert_array_equal(source_frames.resolve_frame(restored), original)


def test_batch_reverse_registration_keeps_export_names(qapp, tmp_path, monkeypatch):
    from core import workers
    frames = [np.full((8, 8), i * 50, np.uint8) for i in range(3)]
    output = tmp_path / 'batch'
    output.mkdir()
    worker = _ui_workers.BatchWorker([], 'custom', str(output), {
        'alignment': 'openfocus', 'fusion_method': 'openfocus_b', 'format': 'png',
        'save_aligned': True,
    }, use_gpu=False, thread_count=1, exposure_match=False, tile_enabled=False,
        runtime_settings={'sort_mode': 'desc'})
    seen = []
    _stub_registration(monkeypatch, workers, seen)
    def fuse(fusion, method, images, params):
        assert fusion.sort_mode == 'desc'
        assert [int(image[0, 0]) for image in images] == [0, 50, 100]
        return images[0]
    monkeypatch.setattr(worker, '_fuse_one_stack', fuse)
    entries = [(str(tmp_path / f'{i}.png'), frame, None) for i, frame in enumerate(frames)]
    worker._process_single_stack(entries, str(output), 'stack', 0)
    assert seen == [100, 50, 0]
    files = worker.aligned_stacks[0]['files']
    assert len(files) == 3
    for index, artifact in enumerate(files):
        image = cv2.imdecode(np.fromfile(artifact, np.uint8), cv2.IMREAD_UNCHANGED)
        assert np.all(image == index * 50)
        assert str(index) in artifact


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both', ('ecc', 'homography')])
@pytest.mark.parametrize('dtype,channels,source_kind', [
    (np.uint8, 1, 'array'), (np.uint16, 3, 'array'), (np.float32, 1, 'array'),
    (np.uint8, 1, 'file'), (np.uint16, 3, 'file'),
])
@pytest.mark.parametrize('crop', [False, True])
def test_real_deferred_pixels_equal_eager_in_source_order(
        tmp_path, monkeypatch, method, dtype, channels, source_kind, crop):
    frames = _pixels(dtype, channels)
    sources = frames if source_kind == 'array' else _sources(tmp_path, frames)
    if source_kind == 'file':
        # File import promotes grayscale to BGR. Both registration paths must
        # consume that same real decoder contract; 2D array cases stay 2D.
        frames = [source_frames.resolve_frame(source) for source in sources]
        assert all(frame.shape == (96, 128, 3) and frame.dtype == dtype for frame in frames)
    else:
        expected_shape = (96, 128) if channels == 1 else (96, 128, channels)
        assert all(frame.shape == expected_shape and frame.dtype == dtype for frame in frames)
    if not crop:
        monkeypatch.setattr(registration, '_compute_valid_region_from_transforms',
                            lambda matrices, shape: (0, 0, 0, 0))
    cv2.setRNGSeed(771)
    eager_crops = []
    token = registration.grouped_crop_offsets.set(eager_crops if crop else None)
    report = []
    report_token = registration.alignment_report.set(report)
    engine = registration.ImageRegistration(method, downscale_width=80)
    try:
        eager = engine.process(sources, thread_count=1)
    finally:
        registration.grouped_crop_offsets.reset(token)
        registration.alignment_report.reset(report_token)
    expected = [np.array(frame, copy=True) for frame in eager]
    # Independently reconstruct the original per-stage forward/crop convention
    # from public diagnostics, rather than comparing two uses of one producer.
    oracle = frames
    for stage in engine.alignment_plan.stages:
        records = sorted((record for record in report if record['method'] == stage.method),
                         key=lambda record: record['frame_index'])
        top, bottom, left, right = stage.bounds
        translation = np.float32([[1, 0, -left], [0, 1, -top], [0, 0, 1]])
        transformed = []
        for image, record, matrix_dtype in zip(oracle, records, stage.matrix_dtypes):
            matrix = np.array(record['transform'], dtype=matrix_dtype)
            if top < bottom and left < right:
                matrix = translation @ matrix
            transformed.append(cv2.warpPerspective(image, matrix, stage.dsize,
                flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT))
        oracle = transformed
    for image, pixels in zip(oracle, expected):
        np.testing.assert_array_equal(image, pixels)

    forbidden = _forbidden('Deferred registration staged a full source/output stack')
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    monkeypatch.setattr(registration, 'store_frame', forbidden)
    deferred_crops = []
    token = registration.grouped_crop_offsets.set(deferred_crops if crop else None)
    cv2.setRNGSeed(771)
    try:
        deferred = registration.ImageRegistration(method, downscale_width=80,
            defer_warps=True).process(sources, thread_count=1)
    finally:
        registration.grouped_crop_offsets.reset(token)
    assert deferred_crops == eager_crops
    assert len(deferred) == len(expected) == len(sources)
    assert all(_original(frame) is source for frame, source in zip(deferred, sources))
    for frame, pixels in zip(deferred, expected):
        assert isinstance(frame, source_frames.ProcessedFrame)
        assert frame.shape == pixels.shape and frame.dtype == pixels.dtype
        assert len(frame.shape) == (3 if source_kind == 'file' else 2 if channels == 1 else 3)
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), pixels)
        np.testing.assert_array_equal(source_frames.resolve_frame(frame), pixels)
        assert pixels.shape[:2] == ((96, 128) if not crop else deferred[0].shape[:2])


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both'])
def test_deferred_resolution_keeps_roi_processor_and_revalidates_source(tmp_path, method):
    sources = _sources(tmp_path, _pixels(np.uint16, 3))
    gain = [1]
    def process(image):
        return (image // gain[0]).astype(image.dtype)
    prepared = [source_frames.process_frame(source_frames.crop_frame(frame, 4, 3, 112, 84), process)
                for frame in sources]
    deferred = registration.ImageRegistration(method, defer_warps=True).process(prepared, thread_count=1)
    first = source_frames.resolve_frame(deferred[0]).copy()
    gain[0] = 2
    with pytest.raises(ValueError, match='source pixels changed'):
        source_frames.resolve_frame(deferred[0])
    gain[0] = 1
    np.testing.assert_array_equal(source_frames.resolve_frame(deferred[0]), first)
    assert _original(deferred[0]) is sources[0]
    with open(sources[0].path, 'ab') as stream:
        stream.write(b'changed')
    with pytest.raises(OSError, match='Source changed'):
        source_frames.resolve_frame(deferred[0])


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both'])
def test_deferred_consumer_cancellation_before_and_after_native_warp(tmp_path, monkeypatch, method):
    from dataclasses import replace

    sources = _sources(tmp_path, _pixels(np.uint8, 1))
    cancelled = Event()
    deferred = registration.ImageRegistration(method, defer_warps=True).process(
        sources, thread_count=1, should_cancel=cancelled.is_set)
    native = cv2.warpPerspective
    calls = []
    def cancel_after_warp(*args, **kwargs):
        calls.append(1)
        result = native(*args, **kwargs)
        cancelled.set()
        return result
    # Cancellation before a consumer starts avoids resolving the original.
    cancelled.set()
    with pytest.raises(registration.RegistrationCancelled):
        source_frames.resolve_frame(deferred[0])
    cancelled.clear()
    # Exercise a native resampling call even though the reference crop can
    # now resolve by copying its integer coordinates.
    reference = deferred[0]
    matrix = list(reference.processor.matrix)
    matrix[2] += 0.25
    fractional = replace(reference, processor=replace(reference.processor, matrix=tuple(matrix)))
    from core import _lanczos_warp
    monkeypatch.setattr(_lanczos_warp, 'warp', lambda *a, **k: None)
    monkeypatch.setattr(cv2, 'warpPerspective', cancel_after_warp)
    with pytest.raises(registration.RegistrationCancelled):
        source_frames.resolve_frame(fractional)
    assert calls == [1]


def test_deferred_composite_extension_keeps_its_explicit_runner_contract(monkeypatch):
    from core import algorithms
    monkeypatch.setattr(algorithms, '_REGISTRATION', dict(algorithms._REGISTRATION))
    module = types.ModuleType('deferred_registration_extension')
    def consume(registration_instance, images, *, thread_count, should_cancel):
        assert all(isinstance(frame, np.ndarray) for frame in images)
        return [np.minimum(frame.astype(np.uint16) + 3, 255).astype(np.uint8) for frame in images]
    module.consume = consume
    monkeypatch.setitem(sys.modules, module.__name__, module)
    algorithms.register_registration(algorithms.RegistrationAlgorithm(
        'strict_extension', 'strict_extension', 'Strict', f'{module.__name__}:consume'))
    frames = _pixels(np.uint8, 1)
    eager = registration.ImageRegistration(('ecc', 'strict_extension')).process(frames, thread_count=1)
    deferred = registration.ImageRegistration(('ecc', 'strict_extension'), defer_warps=True).process(
        frames, thread_count=1)
    for actual, expected in zip(deferred, eager):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('method', ['openfocus_a', 'openfocus_b', 'openfocus_c'])
@pytest.mark.parametrize('alignment', ['homography', 'ecc', 'both'])
def test_cli_native_fusion_consumes_deferred_registration(tmp_path, monkeypatch, method, alignment):
    from core import cli
    sources = _sources(tmp_path, _pixels(np.uint16, 3)[:2])
    args = cli.build_parser().parse_args(['-i', sources[0].path, sources[1].path,
        '-o', str(tmp_path / 'fused.png'), '-m', method, '--align', alignment,
        '--threads', '1', '--cpu', '--no-exposure-match', '--no-tile-enabled'])
    forbidden = _forbidden('Native registration/fusion staged all sources')
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    monkeypatch.setattr(registration, 'store_frame', forbidden)
    result = cli._fuse_stack_admitted(sources, args)
    assert result.dtype == np.uint16
    assert result.shape == args._depth_frames[0].shape
    assert [_original(frame) for frame in args._depth_frames] == sources
    assert all(isinstance(frame, source_frames.ProcessedFrame) for frame in args._depth_frames)


@pytest.mark.parametrize('alignment', ['homography', 'ecc', 'both'])
def test_gui_native_fusion_retains_deferred_sources(qapp, tmp_path, monkeypatch, alignment):
    from core import workers
    sources = _sources(tmp_path, _pixels(np.uint8, 1)[:2])
    forbidden = _forbidden('GUI registration/fusion staged all sources')
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    monkeypatch.setattr(workers, 'materialize_frames', forbidden)
    monkeypatch.setattr(registration, 'store_frame', forbidden)
    result = _run_worker(_ui_workers.RenderWorker(
        sources, algorithm='openfocus_a', alignment=alignment,
        tile_enabled=False, thread_count=1, exposure_match=False, use_gpu=False))
    assert len(result) == 1 and result[0][1].dtype == np.uint8
    assert [_original(frame) for frame in result[0][0]] == sources
    assert all(isinstance(frame, source_frames.ProcessedFrame) for frame in result[0][0])


@pytest.fixture
def perspective_cache(tmp_path):
    from utils import align_cache
    sources = _sources(tmp_path, _pixels(np.uint16, 3)[:2])
    engine = registration.ImageRegistration('both', downscale_width=80, defer_warps=True)
    frames = engine.process(sources, thread_count=1)
    names = [f'source-{index}.png' for index in range(len(sources))]
    identity = {'registration_backend': 'opencv-perspective-v1',
                'alignment_steps': ['homography', 'ecc'],
                'registration_parameters': dict(engine.parameters),
                'downscale_width': 80, 'source_revision': 4}
    align_cache.save_alignment_plan(str(tmp_path), names, engine.alignment_plan, sources, identity=identity)
    return sources, frames, names, identity, engine.alignment_plan


def test_perspective_cache_roundtrip_keeps_exact_resampling_and_crop(tmp_path, perspective_cache):
    from dataclasses import FrozenInstanceError
    from utils import align_cache
    sources, frames, names, identity, plan = perspective_cache
    loaded = align_cache.load_alignment_plan(str(tmp_path), names, sources, identity=identity)
    assert loaded == plan
    assert not list(Path(align_cache.cache_dir()).rglob('*.png'))
    with pytest.raises(FrozenInstanceError):
        loaded.downscale_width = 123
    restored = registration.apply_alignment_plan(sources, loaded, defer_warps=True)
    for expected, actual in zip(frames, restored):
        np.testing.assert_array_equal(source_frames.resolve_frame(actual), source_frames.resolve_frame(expected))
        np.testing.assert_array_equal(source_frames.resolve_frame(actual), source_frames.resolve_frame(expected))
    with pytest.raises(registration.RegistrationCancelled):
        align_cache.load_alignment_plan(str(tmp_path), names, sources, identity=identity,
                                        should_cancel=lambda: True)


@pytest.mark.parametrize('change', ['parameters', 'downscale', 'revision', 'order',
                                    'file', 'calibration', 'processor', 'schema', 'checksum', 'crop'])
def test_perspective_cache_rejects_changed_identity_and_corrupt_plan(tmp_path, perspective_cache, change):
    from dataclasses import replace
    import json
    from utils import align_cache
    sources, frames, names, identity, plan = perspective_cache
    if change == 'parameters':
        identity = dict(identity, registration_parameters={'failure_policy': 'fail'})
    elif change == 'downscale':
        identity = dict(identity, downscale_width=79)
    elif change == 'revision':
        identity = dict(identity, source_revision=5)
    elif change == 'order':
        sources, names = list(reversed(sources)), list(reversed(names))
    elif change == 'file':
        with open(sources[0].path, 'ab') as stream:
            stream.write(b'changed')
    elif change == 'calibration':
        sources = [replace(sources[0], orientation=3), sources[1]]
    elif change == 'processor':
        sources = [source_frames.process_frame(source, lambda pixels: pixels) for source in sources]
        align_cache.save_alignment_plan(str(tmp_path), names, plan, sources, identity=identity)
    else:
        path = next(Path(align_cache.cache_dir()).rglob('meta.json'))
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if change == 'schema':
            manifest['plan']['version'] = -1
        elif change == 'checksum':
            manifest['sha256'] = '0' * 64
        else:
            manifest['plan']['stages'][0]['dsize'][0] = -1
        path.write_text(json.dumps(manifest), encoding='utf-8')
    assert align_cache.load_alignment_plan(str(tmp_path), names, sources, identity=identity) is None


@pytest.mark.parametrize('alignment', ['homography', 'ecc', 'both'])
def test_gui_deferred_cache_cold_warm_fuses_identical_pixels(qapp, tmp_path, monkeypatch, alignment):
    from core import workers
    from utils import align_cache
    sources = _sources(tmp_path, _pixels(np.uint16, 3)[:2])
    request = dict(mode='load', save=True, folder=str(tmp_path),
                   filenames=['source-0.png', 'source-1.png'], identity={'source_revision': 4})
    forbidden = _forbidden('Deferred GUI cache decoded/encoded a full aligned stack')
    monkeypatch.setattr(workers, 'materialize_frames', forbidden)
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    monkeypatch.setattr(align_cache, 'load_aligned', forbidden)
    monkeypatch.setattr(align_cache, 'save_aligned', forbidden)
    monkeypatch.setattr(registration, 'store_frame', forbidden)
    def render():
        worker = _ui_workers.RenderWorker(sources, algorithm='openfocus_a', alignment=alignment,
            tile_enabled=False, thread_count=1, exposure_match=False, use_gpu=False, disk_cache=request)
        results = _run_worker(worker)
        assert len(results) == 1
        assert [_original(frame) for frame in results[0][0]] == sources
        return worker, results[0][1]
    cold, expected = render()
    assert cold.alignment_computed and not cold.alignment_reused
    monkeypatch.setattr(registration.ImageRegistration, 'process', forbidden)
    warm, actual = render()
    assert warm.alignment_reused and not warm.alignment_computed
    np.testing.assert_array_equal(actual, expected)
    assert not list(Path(align_cache.cache_dir()).rglob('*.png'))


@pytest.mark.parametrize('alignment', ['homography', 'ecc', 'both'])
def test_comparison_alignment_and_native_render_keep_source_descriptors(qapp, tmp_path, monkeypatch, alignment):
    from ui import compare_worker
    sources = _sources(tmp_path, _pixels(np.uint16, 3)[:2])
    eager = registration.ImageRegistration(alignment).process(sources, thread_count=1)
    shared = {'thread_count': 1, 'use_gpu': False, 'exposure_match': False, 'tile_enabled': False}
    expected, _ = compare_worker.PreviewWorker(eager, ['openfocus_a'], {}, shared, None,
                                              roi_only=False)._fuse('openfocus_a')
    forbidden = _forbidden('Comparison materialized deferred registration')
    monkeypatch.setattr(compare_worker, 'materialize_frames', forbidden)
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    frames = compare_worker.align_frames(sources, alignment, shared, lambda: False)
    assert [_original(frame) for frame in frames] == sources
    actual, _ = compare_worker.PreviewWorker(frames, ['openfocus_a'], {}, shared, None,
                                            roi_only=False)._fuse('openfocus_a')
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('alignment', ['homography', 'ecc', 'both'])
def test_batch_native_fusion_keeps_registration_sources(qapp, tmp_path, monkeypatch, alignment):
    from core import workers
    sources = _sources(tmp_path, _pixels(np.uint16, 3)[:2])
    output = tmp_path / 'output'
    output.mkdir()
    worker = _ui_workers.BatchWorker([], 'custom', str(output), {
        'alignment': alignment, 'fusion_method': 'openfocus_a', 'format': 'png',
    }, use_gpu=False, thread_count=1, exposure_match=False, tile_enabled=False)
    forbidden = _forbidden('Batch staged sources before registration/fusion')
    monkeypatch.setattr(workers, 'materialize_frames', forbidden)
    monkeypatch.setattr(source_frames, 'materialize_frames', forbidden)
    monkeypatch.setattr(registration, 'store_frame', forbidden)
    worker._process_single_stack([(source.path, source, None) for source in sources],
                                 str(output), 'deferred', 0)
    assert worker.written_paths
    result = cv2.imdecode(np.fromfile(worker.written_paths[0], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert result is not None and result.dtype == np.uint16
    assert result.shape[0] < sources[0].shape[0] and result.shape[1] < sources[0].shape[1]


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both'])
def test_deferred_directory_preserves_eager_first_page_contract(tmp_path, method):
    tifffile = pytest.importorskip('tifffile')
    frames = _pixels(np.uint16, 3)
    tifffile.imwrite(tmp_path / 'pages.tif', np.stack(frames[:2]), photometric='rgb')
    eager = registration.ImageRegistration(method).process(str(tmp_path), thread_count=1)
    deferred = registration.ImageRegistration(method, defer_warps=True).process(str(tmp_path), thread_count=1)
    assert len(eager) == len(deferred) == 1
    assert isinstance(eager[0], np.ndarray)
    np.testing.assert_array_equal(source_frames.resolve_frame(deferred[0]), eager[0])


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both', ('ecc', 'homography')])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.float32])
def test_singleton_channel_eager_deferred_and_cached_stage_chain(tmp_path, method, dtype):
    from core.algorithms import alignment_steps
    from utils import align_cache
    planes = _pixels(dtype, 1)[:2]
    sources = [plane[..., None] for plane in planes]
    expected = registration.ImageRegistration(method).process(planes, thread_count=1)
    eager = registration.ImageRegistration(method).process(sources, thread_count=1)
    engine = registration.ImageRegistration(method, defer_warps=True)
    deferred = engine.process(sources, thread_count=1)
    names = []
    for index, plane in enumerate(planes):
        name = f'singleton-{index}.png'
        assert cv2.imwrite(str(tmp_path / name), plane.astype(np.uint16) if dtype == np.float32 else plane)
        names.append(name)
    identity = {'registration_backend': 'opencv-perspective-v1',
                'alignment_steps': list(alignment_steps(method)),
                'registration_parameters': dict(engine.parameters), 'downscale_width': 1024}
    align_cache.save_alignment_plan(str(tmp_path), names, engine.alignment_plan, sources, identity=identity)
    restored = align_cache.load_alignment_plan(str(tmp_path), names, sources, identity=identity)
    assert restored == engine.alignment_plan
    cached = registration.apply_alignment_plan(sources, restored, defer_warps=True)
    cached_eager = registration.apply_alignment_plan(sources, restored)
    for index, pixels in enumerate(expected):
        for actual in (eager[index], deferred[index], cached[index], cached_eager[index]):
            assert actual.ndim == 2 and actual.shape == pixels.shape and actual.dtype == dtype
            np.testing.assert_array_equal(source_frames.resolve_frame(actual), pixels)
            np.testing.assert_array_equal(source_frames.resolve_frame(actual), pixels)
        assert _original(deferred[index]) is sources[index]
        assert _original(cached[index]) is sources[index]


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both'])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('count', [1, 2])
def test_opaque_alpha_directory_keeps_eager_bgr_pixels(tmp_path, method, dtype, count):
    for index, image in enumerate(_pixels(dtype, 3)[:count]):
        alpha = np.full(image.shape[:2], np.iinfo(dtype).max, dtype)
        assert cv2.imwrite(str(tmp_path / f'opaque-{index}.png'), np.dstack((image, alpha)))
    eager = registration.ImageRegistration(method).process(str(tmp_path), thread_count=1)
    deferred = registration.ImageRegistration(method, defer_warps=True).process(str(tmp_path), thread_count=1)
    assert len(eager) == len(deferred) == count
    for index, (actual, expected) in enumerate(zip(deferred, eager)):
        assert actual.shape == expected.shape and actual.shape[2] == 3
        assert actual.dtype == expected.dtype == dtype
        assert _original(actual).path == str(tmp_path / f'opaque-{index}.png')
        np.testing.assert_array_equal(source_frames.resolve_frame(actual), expected)
        np.testing.assert_array_equal(source_frames.resolve_frame(actual), expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('deferred', [False, True])
def test_alpha_directory_still_rejects_nonopaque_sources(tmp_path, dtype, deferred):
    from core.image_loader import UnsupportedTransparency
    image = _pixels(dtype, 3)[0]
    alpha = np.full(image.shape[:2], np.iinfo(dtype).max, dtype)
    alpha[4, 5] = 0
    assert cv2.imwrite(str(tmp_path / 'transparent.png'), np.dstack((image, alpha)))
    with pytest.raises(UnsupportedTransparency):
        registration.ImageRegistration('ecc', defer_warps=deferred).process(str(tmp_path), thread_count=1)


@pytest.mark.parametrize('method,stages', [('homography', 1), ('ecc', 1), ('both', 2)])
def test_render_scope_hashes_each_registration_input_once(tmp_path, monkeypatch, method, stages):
    from core import frame_resolution_cache, openfocus_alignment
    from core.frame_storage import scratch_directory
    pixels = _pixels(np.uint16, 3)
    raw_sources = _sources(tmp_path, pixels)
    # Wrap as transformed ProcessedFrames so this test exercises pixel-digest
    # deduplication inside render_scope (unmodified file-backed SourceFrames
    # intentionally use fast file digests without full-pixel SHA-256).
    sources = [source_frames.process_frame(s, lambda arr: arr.copy()) for s in raw_sources]
    expected = [np.array(frame, copy=True) for frame in
                registration.ImageRegistration(method, downscale_width=80).process(
                    sources, thread_count=1)]
    hashed = []
    real = openfocus_alignment._hash_pixels

    def counted(image, should_cancel):
        hashed.append(1)
        return real(image, should_cancel)

    monkeypatch.setattr(openfocus_alignment, '_hash_pixels', counted)

    def render():
        del hashed[:]
        source_frames.SOURCE_CACHE.clear()
        cv2.setRNGSeed(771)
        deferred = registration.ImageRegistration(method, downscale_width=80,
            defer_warps=True).process(sources, thread_count=1)
        for frame, wanted in zip(deferred, expected):
            np.testing.assert_array_equal(source_frames.resolve_frame(frame), wanted)
            np.testing.assert_array_equal(source_frames.resolve_frame(frame), wanted)
        return len(hashed)

    cv2.setRNGSeed(771)
    with scratch_directory():
        source_frames.select_frame_scratch(sources)
        with frame_resolution_cache.render_scope(sources) as scope:
            # Estimation hashes each stage's input; the warp of those cached
            # pixels and any repeated resolution reuse that digest.
            assert render() == stages * len(sources)
            assert scope.enabled and not scope.degraded
    # Without the render's cache every warp validates its freshly resolved input.
    assert render() > stages * len(sources)

    # Unmodified file-backed SourceFrames skip full-pixel SHA-256 entirely in stage 1.
    del hashed[:]
    source_frames.SOURCE_CACHE.clear()
    reg_fast = registration.ImageRegistration(method, downscale_width=80, defer_warps=True)
    reg_fast.process(raw_sources, thread_count=1)
    assert len(hashed) == (stages - 1) * len(raw_sources)
    assert all(fp.digest_kind == 'file' for fp in reg_fast.alignment_plan.stages[0].sources)


@pytest.mark.parametrize('dtype,channels', [(np.uint8, None), (np.uint8, 4),
                                          (np.uint16, 1), (np.uint16, 3)])
def test_ecc_integer_crop_preserves_native_pixels_and_ownership(monkeypatch, dtype, channels):
    shape = (23, 33) + (() if channels is None else (channels,))
    rng = np.random.default_rng(817)
    image = rng.integers(0, np.iinfo(dtype).max, shape, endpoint=True, dtype=dtype)[:, ::-1]
    matrix = np.array([[1, 0, -3], [0, 1, -2], [0, 0, 1]], dtype=np.float32)
    dsize = (30, 21)  # include the right and bottom borders
    expected = cv2.warpPerspective(image, matrix, dsize, flags=cv2.INTER_LANCZOS4)
    original = image.copy()
    identity = registration._perspective_source(image, image, None)
    warp = registration.PerspectiveWarp(identity, tuple(matrix.flat), matrix.dtype.str, dsize)

    def unexpected_warp(*args, **kwargs):
        pytest.fail('integer crop entered the resampler')

    monkeypatch.setattr(cv2, 'warpPerspective', unexpected_warp)
    actual = warp(image)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == image.dtype and actual.flags.c_contiguous
    actual[0, 0] = 0
    np.testing.assert_array_equal(image, original)
    image[0, 0] ^= 1
    with pytest.raises(ValueError, match='source pixels changed'):
        warp(image)


def test_ecc_integer_float_crop_uses_native_lanczos_bits():
    image = np.zeros((11, 14), np.float32)
    image[4, 6] = np.nan
    image[6, 8] = -0.0
    matrix = np.array([[1, 0, -2], [0, 1, -2], [0, 0, 1]], dtype=np.float64)
    dsize = (10, 7)
    identity = registration._perspective_source(image, image, None)
    warp = registration.PerspectiveWarp(identity, tuple(matrix.flat), matrix.dtype.str, dsize)
    expected = cv2.warpPerspective(image, matrix, dsize, flags=cv2.INTER_LANCZOS4)
    np.testing.assert_array_equal(warp(image).view(np.uint32), expected.view(np.uint32))


def test_ecc_reuses_repeated_ordered_pairs_without_changing_trajectory(tmp_path, monkeypatch):
    left, right = _pixels(np.uint16, 3)[:2]
    sources = _sources(tmp_path, [left, right, left, right, left])
    calls = []
    solve = cv2.findTransformECC

    def trace(previous, current, *args):
        calls.append((previous.copy(), current.copy(), args[1:]))
        return solve(previous, current, *args)

    monkeypatch.setattr(cv2, 'findTransformECC', trace)
    report = []
    token = registration.alignment_report.set(report)
    try:
        aligned = registration.ImageRegistration('ecc', defer_warps=True).process(sources, thread_count=1)
    finally:
        registration.alignment_report.reset(token)
    assert len(calls) == 2
    assert [_original(frame) for frame in aligned] == sources
    trajectory = np.eye(3, dtype=np.float32)
    for row, (previous, current, args) in zip(report[1:], calls * 2, strict=True):
        score, matrix = solve(previous, current, np.eye(3, dtype=np.float32), *args)
        trajectory = matrix @ trajectory
        assert row['quality'] == score
        np.testing.assert_array_equal(row['transform'], np.linalg.inv(trajectory))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_lent_warp_keeps_pixels_and_restores_thread_state(monkeypatch, dtype):
    image = _pixels(dtype, 3)[0]
    matrix = np.array([[1, .01, .25], [.005, 1, -.4], [.0001, -.0002, 1]], np.float32)
    warp = registration.PerspectiveWarp(_DummySource(), tuple(matrix.flat), matrix.dtype.str,
                                        (image.shape[1], image.shape[0]))
    expected = warp(image)
    # The cv2 path's thread handling is what this covers; 16-bit RGB would otherwise
    # take the native Lanczos4 kernel, which leaves cv2's thread count alone.
    from core import _lanczos_warp
    monkeypatch.setattr(_lanczos_warp, 'warp', lambda *args, **kwargs: None)
    settings = _mock_tbb_threads(monkeypatch)
    with registration.deferred_warp_threads(2):
        actual = warp(image)
    np.testing.assert_array_equal(actual, expected)
    assert settings == [2, 0]


def test_lent_warp_restores_thread_state_after_error(monkeypatch):
    settings = _mock_tbb_threads(monkeypatch)
    def fail(*args, **kwargs):
        raise RuntimeError('warp failed')
    monkeypatch.setattr(cv2, 'warpPerspective', fail)
    matrix = np.array([[1, 0, .25], [0, 1, 0], [0, 0, 1]])
    warp = registration.PerspectiveWarp(_DummySource(), tuple(matrix.flat), '<f8', (4, 4))
    with registration.deferred_warp_threads(2), pytest.raises(RuntimeError, match='warp failed'):
        warp(np.zeros((4, 4), np.uint8))
    assert settings == [2, 0]


# Analytic fill bounds only apply to integer translations; fractional shifts and
# black edges exercise the per-pixel validity mask path.
@pytest.mark.parametrize('shift,black_path', [(3., False), (3.375, False), (3.375, True)])
def test_render_alignment_mask_keeps_interpolation_and_black_edges(shift, black_path):
    from core.render_context import RenderAlignmentMask, _alignment_valid_mask

    image = np.full((24, 32, 3), 96, np.uint8)
    image[12, 8] = 0
    if black_path:
        for col in range(9):
            image[4 + col, col] = 0
    identity = registration._perspective_source(image, image, None)
    matrix = (1., 0., shift, 0., 1., 0., 0., 0., 1.)
    warp = registration.PerspectiveWarp(identity, matrix, '<f8', (32, 24))
    aligned = source_frames.process_frame(image, warp)
    cropped = source_frames.crop_frame(aligned, 1, 2, 28, 18)
    roi = (1, 1, 22, 14)
    expected = _alignment_valid_mask(source_frames.resolve_frame(cropped)[1:15, 1:23])
    actual, failed = RenderAlignmentMask([cropped], roi, None).complete()
    assert not failed
    np.testing.assert_array_equal(actual, expected)
    if shift == 3.:
        assert actual[9, 9]


def test_render_alignment_mask_keeps_clamped_last_translation_column():
    from functools import partial
    from core.openfocus_alignment import TranslationTransform, apply_translation
    from core.render_context import RenderAlignmentMask

    image = np.full((8, 9), 120, np.uint8)
    identity = registration._perspective_source(image, image, None)
    transform = TranslationTransform(0, -.75, 0., -.75, 0., identity)
    aligned = source_frames.process_frame(image, partial(apply_translation, transform=transform))
    assert RenderAlignmentMask([aligned], None, None).complete() == (None, False)


def test_native_grayscale_tiff_validates_file_without_a_second_decode(tmp_path, monkeypatch):
    from dataclasses import replace
    from core import image_loader

    path = tmp_path / 'gray.tif'
    image = _pixels(np.uint16, 1)[0]
    assert cv2.imwrite(str(path), image)
    source = source_frames.scan_source(str(path), header_only=True)[0]
    source = replace(source, shape=image.shape)
    identity = registration._perspective_source_file(source, None)
    matrix = (1., 0., 0., 0., 1., 0., 0., 0., 1.)
    warp = registration.PerspectiveWarp(identity, matrix, '<f8', image.shape[::-1])
    aligned = source_frames.process_frame(source, warp)
    real_decode = image_loader.decode_tiff_page
    decode_modes = []

    def decode(*args, **kwargs):
        decode_modes.append(kwargs.get('preserve_grayscale', False))
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(image_loader, 'decode_tiff_page', decode)
    with source_frames.without_source_cache_growth():
        np.testing.assert_array_equal(source_frames.resolve_frame(aligned), image)
    assert decode_modes == [True]
    np.testing.assert_array_equal(warp(image), image)
    modified = image.copy()
    modified[0, 0] ^= 1
    with pytest.raises(ValueError, match='source pixels changed'):
        warp(modified)


@pytest.mark.parametrize('cancel', [False, True])
def test_mapped_perspective_gpu_partial_result_cannot_escape(tmp_path, monkeypatch, cancel):
    from core import frame_storage

    image = _pixels(np.uint8, 3)[0]
    source = _sources(tmp_path, [image])[0]
    identity = registration._perspective_source_file(source, None)
    matrix = np.array([[1., .01, .25], [0., 1., 0.], [0., 0., 1.]])
    warp = registration.PerspectiveWarp(identity, tuple(matrix.flat), '<f8', image.shape[1::-1])
    expected = warp(image)
    cancelled = Event()
    calls = []

    class Backend:
        def warp(self, *args, destination, **kwargs):
            assert frame_storage.is_mapped_frame(destination)
            destination[:2] = 255
            if cancel:
                cancelled.set()
            return None

        def note_cpu_warp(self, method):
            calls.append(method)

    token = registration._deferred_ecc_gpu.set(Backend())
    try:
        with frame_storage.scratch_directory(explicit_directory=str(tmp_path)):
            if cancel:
                monkeypatch.setattr(cv2, 'warpPerspective', lambda *a, **kw: pytest.fail('CPU warp after cancellation'))
                with pytest.raises(registration.RegistrationCancelled):
                    warp._call_mapped_jpeg(source, image, should_cancel=cancelled.is_set)
                assert not calls
            else:
                mapped = warp._call_mapped_jpeg(source, image)
                assert frame_storage.is_mapped_frame(mapped)
                np.testing.assert_array_equal(mapped, expected)
                assert calls == [warp.method]
    finally:
        registration._deferred_ecc_gpu.reset(token)


@pytest.mark.parametrize('roi,features', [(None, (480, 640)), ((140, 0, 320, 576), (576, 320))])
def test_raw_homography_counts_the_memory_of_feature_extraction(tmp_path, monkeypatch, roi, features):
    from core import resource_policy
    from tests.test_raw_pipeline_perf import _write_bayer_dng_stack
    _paths, frames = _write_bayer_dng_stack(
        tmp_path, count=8, height=576, width=768, shifts=[(1.5 * i, -i, 0.0) for i in range(8)])
    monkeypatch.setattr(registration.os, 'cpu_count', lambda: 20)
    bounded_map, pools, sizes = registration._bounded_registration_map, [], set()

    def record_pool(function, values, workers, *args, **kwargs):
        pools.append(workers)
        return bounded_map(function, values, workers, *args, **kwargs)

    class Sift:
        def __init__(self, **_options):
            self.sift = registration._ORIGINAL_SIFT_CREATE(nfeatures=4000)

        def detectAndCompute(self, gray, mask):
            sizes.add(gray.shape)
            return self.sift.detectAndCompute(gray, mask)

    monkeypatch.setattr(registration, '_bounded_registration_map', record_pool)
    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    # SIFT doubles the photo and keeps 11 float32 images an octave: 235 bytes a pixel.
    pyramids = features[0] * features[1] * 235
    stages = []
    for room in (100, 5, 1, 0):
        ceiling = room * (pyramids + (16 << 20))
        monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda _snapshot, ceiling=ceiling: ceiling)
        registration._align_homography_impl(
            frames, downscale_width=640, thread_count=8, defer_warps=True, alignment_roi=roi,
            plan_callback=stages.append)
        assert pools[-1] == 1 or pools[-1] * pyramids <= ceiling
    assert sizes == {features}
    assert pools[0] == 8 and 5 <= pools[1] < 8 and pools[2:] == [1, 1]
    for stage in stages[1:]:
        np.testing.assert_array_equal(stage.matrices, stages[0].matrices)


@pytest.mark.parametrize('roi,solved,workers', [
    (None, (225, 300), 10), ((0, 0, 768, 576), (225, 300), 10),
    ((140, 0, 320, 576), (540, 300), 6), ((140, 0, 200, 300), (300, 200), 10)])
def test_ecc_budget_follows_the_aligned_region(tmp_path, monkeypatch, roi, solved, workers):
    from core import resource_policy
    from tests.test_raw_pipeline_perf import _write_bayer_dng_stack
    budget = 126 << 20
    snapshot = resource_policy.ResourceSnapshot(
        available_ram=8 << 30, total_ram=16 << 30, logical_cpus=20, physical_cores=20)
    monkeypatch.setattr(registration.os, 'cpu_count', lambda: 20)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_args: snapshot)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_args, **_options: budget)
    _paths, photos = _write_bayer_dng_stack(tmp_path, count=1, height=576, width=768)
    plan = registration._plan_deferred_ecc(photos * 12, 300, True, 'balanced', 10, None, alignment_roi=roi)
    pixels = solved[0] * solved[1]
    assert plan.solve_bytes == registration._ecc_solve_bytes(pixels)
    assert plan.workers == workers
    assert plan.task_bytes == budget - (workers + 1) * 6 * pixels
    # A photo is decoded in full, whatever the size of the region.
    assert plan.prepare_bytes >= photos[0].nbytes


def test_a_decoded_photo_is_gone_before_its_features_are_extracted(tmp_path, monkeypatch):
    import weakref
    from tests.test_raw_pipeline_perf import _write_bayer_dng_stack
    _paths, frames = _write_bayer_dng_stack(tmp_path, count=2, height=576, width=768)
    resolve, decoded, held = registration._resolve_with_identity, [], []

    def remember(*args, **kwargs):
        pixels, identity = resolve(*args, **kwargs)
        pixels = pixels.copy()
        decoded.append(weakref.ref(pixels))
        return pixels, identity

    class Sift:
        def __init__(self, **_options):
            self.sift = registration._ORIGINAL_SIFT_CREATE(nfeatures=4000)

        def detectAndCompute(self, gray, mask):
            held.append(any(pixels() is not None for pixels in decoded))
            return self.sift.detectAndCompute(gray, mask)

    monkeypatch.setattr(registration, '_resolve_with_identity', remember)
    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    registration._align_homography_impl(
        frames, downscale_width=640, thread_count=1, defer_warps=True, alignment_roi=(140, 0, 320, 576))
    assert held == [False, False]
