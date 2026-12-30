"""Behavioral coverage for asynchronous comparison registration and fusion."""

from threading import get_ident

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt

from ui.compare_worker import AlignmentWorker, PreviewWorker
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import ImageRegistration, RegistrationCancelled
from tests._support import make_synthetic_stack
from utils.image_utils import normalize_fuse_input, quantize_fuse_output


@pytest.fixture(autouse=True)
def _application(qapp):
    return qapp


@pytest.mark.parametrize('reverse', [False, True])
def test_compare_uses_each_methods_base_setting_in_processing_order(reverse):
    from types import SimpleNamespace
    from dialogs.compare import CompareDialog

    choices = {'openfocus_a': True, 'openfocus_b': True, 'openfocus_c': False,
               'guided_filter': True}
    window = SimpleNamespace(stack_reverse_order=reverse,
        brightness_option_for=lambda option, method: choices.get(method, False)
            if option == 'base_correct' else False)
    shared = CompareDialog._collect_shared_settings(SimpleNamespace(window_main=window))
    shared['thread_count'] = 1
    shared['tile_enabled'] = False
    methods = list(choices)
    worker = PreviewWorker([np.full((40, 40, 3), value, np.uint8)
                            for value in (40, 180)], methods, {}, shared, None, roi_only=False)
    expected = {'openfocus_a': 'first', 'openfocus_b': 'first',
                'openfocus_c': 'none', 'guided_filter': 'last'}
    for method in methods:
        constructor, _ = worker._settings(method)
        assert constructor['base_frame'] == expected[method]
        assert constructor['sort_mode'] == ('desc' if reverse else 'asc')
    results, errors, _ = _run(worker)
    assert errors == []
    images = {method: image for method, image, _ in results}
    first = 180 if reverse else 40
    for method, target in [('openfocus_a', first), ('openfocus_b', first),
                           ('guided_filter', 180)]:
        assert abs(float(images[method].mean()) - target) < 3


@pytest.mark.parametrize('surface', ['compare', 'depth map', 'preview render', 'streamed render', 'batch'])
def test_photos_without_files_keep_the_calibration_of_their_stack(monkeypatch, qapp, surface):
    """OpenFocus B judges camera-linear photos as they look, and only their stack still knows that they are linear."""
    from types import SimpleNamespace
    from core import depth_map
    from core.multi_focus_fusion import MultiFocusFusion
    from utils._linear_tones import linear_metadata
    from utils.linear_dng import LinearDNGMetadata
    metadata, seen = LinearDNGMetadata(color_matrix=((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), as_shot_neutral=(.5, 1., .7)), []
    frames = [np.full((400, 480, 3), 3000 * (index + 1), np.uint16) for index in range(2)]
    if surface == 'streamed render':
        from core import _stream_worker_bridge as bridge
        from core.registration import RegistrationCancelled
        from ui.workers import RenderWorker

        def stream(images, **_kwargs):
            seen.append(linear_metadata(images[0]))
            raise RegistrationCancelled()
        monkeypatch.setattr(bridge, 'check_streaming_eligibility', lambda **_kwargs: True)
        monkeypatch.setattr(bridge, 'stream_align_and_fuse', stream)
        render = RenderWorker(frames, algorithm='openfocus_b', use_gpu=True, thread_count=1, linear_metadata=metadata)
        worker = SimpleNamespace(run=lambda: pytest.raises(
            RegistrationCancelled, bridge.try_stream_render_align_fuse, render, manual_cleanup=False))
    elif surface == 'depth map':
        from dialogs._depthmap_workers import DepthWorker
        measure = depth_map.compute_focus_index
        monkeypatch.setattr(depth_map, 'compute_focus_index', lambda images, *args, **kwargs: (
            seen.append(linear_metadata(images[0])), measure(images, *args, **kwargs))[1])
        worker = DepthWorker(frames, 'openfocus_b', False)
        worker.linear_dng_metadata = metadata
    else:
        fuse = MultiFocusFusion.fuse
        monkeypatch.setattr(MultiFocusFusion, 'fuse', lambda self, input_source, *args, **kwargs: (
            seen.append(linear_metadata(input_source[0])), fuse(self, input_source, *args, **kwargs))[1])
        if surface == 'batch':
            from ui.workers._batch_workers import BatchWorker
            batch = SimpleNamespace(_linear_dng_metadata=metadata, thread_count=1, is_cancelled=False)
            worker = SimpleNamespace(run=lambda: BatchWorker._fuse_one_stack(
                batch, MultiFocusFusion('openfocus_b', use_gpu=False), 'openfocus_b', frames, {}))
        elif surface == 'compare':
            worker = PreviewWorker(frames, ['openfocus_b'], {}, {'use_gpu': False, 'thread_count': 1}, None,
                                   roi_only=False, linear_metadata=metadata)
        else:
            from ui.workers import RenderWorker
            worker = RenderWorker(frames, algorithm='openfocus_b', preview=True, use_gpu=False, thread_count=1, linear_metadata=metadata)
    worker.run()
    assert seen == [metadata]
    assert linear_metadata(frames[0]) is None, 'the calibration must not outlast the render'


def _stack(height=80, width=112, dtype=np.uint8):
    return make_synthetic_stack(dtype=dtype, shape=(height, width), count=2, seed=319)


def _run(worker):
    results, errors, progress, finished = [], [], [], []
    direct = Qt.ConnectionType.DirectConnection
    if isinstance(worker, PreviewWorker):
        worker.result_ready.connect(lambda *args: results.append(args), direct)
        worker.method_failed.connect(lambda *args: errors.append(args), direct)
        worker.progress.connect(lambda *args: progress.append(args), direct)
    else:
        worker.ready.connect(lambda frames: results.append(frames), direct)
        worker.failed.connect(errors.append, direct)
    worker.finished.connect(lambda: finished.append(True), direct)
    worker.start()
    try:
        assert worker.wait(90000), "comparison worker did not finish"
    finally:
        if worker.isRunning():
            worker.cancel()
            worker.wait()
    assert finished == [True]
    return results, errors, progress


def _expected(frames, method, **params):
    is_16bit = any(frame.dtype == np.uint16 for frame in frames)
    params.pop('block_size', None)
    model_path = params.pop('model_path', None)
    result = MultiFocusFusion(algorithm=method, tile_enabled=False,
        exposure_match=False, fusion_parameters=params).fuse(
            list(frames), thread_count=1, model_path=model_path)
    return quantize_fuse_output(result, is_16bit)


@pytest.mark.parametrize("method", ["guided_filter", "dct", "gfgfgf",
                                   "openfocus_a", "openfocus_b", "openfocus_c"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_full_render_matches_real_fusion_and_keeps_dtype(method, dtype):
    frames = _stack(dtype=dtype)
    params = ({} if method == "openfocus_c" else {"radius": 2} if method.startswith("openfocus_") else {"kernel_size": 5})
    worker = PreviewWorker(frames, [method], {method: params},
                           {"tile_enabled": False, "thread_count": 0},
                           (10, 11, 9, 9), roi_only=False)
    results, errors, progress = _run(worker)
    assert errors == []
    assert len(results) == 1
    name, result, bounds = results[0]
    assert name == method
    assert bounds == (0, 0, 112, 80)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, _expected(frames, method, **params))
    assert progress == [(0, 1, method), (1, 1, "")]
    if dtype == np.uint16:
        assert np.any(result % 257), "16-bit details were quantized to 8 bits"


@pytest.mark.parametrize('roi_only, aligned', [(False, True), (False, False), (True, True)])
def test_comparison_retains_merger_focus_only_for_full_results(monkeypatch, roi_only, aligned):
    frames = _stack()
    frames[0][:, :5] = 0
    frames[1][:4] = 0
    captures = []
    original = MultiFocusFusion.fuse

    def observe(fusion, *args, **kwargs):
        callback = kwargs.get('focus_callback')
        assert (callback is not None) == (not roi_only)
        if callback is not None:
            def capture(positions, scale):
                captures.append(np.clip(positions / np.float32(scale), 0, 1))
                callback(positions, scale)

            kwargs['focus_callback'] = capture
        return original(fusion, *args, **kwargs)

    monkeypatch.setattr(MultiFocusFusion, 'fuse', observe)
    method = 'openfocus_b'
    worker = PreviewWorker(frames, [method], {method: {'smoothing': 1}},
                           {'use_gpu': False, 'thread_count': 1, 'sort_mode': 'desc'},
                           (20, 20, 20, 20), roi_only=roi_only, aligned=aligned)
    results, errors, _ = _run(worker)
    assert errors == []
    assert len(results) == 1
    if roi_only:
        assert worker.rendered_depth == {}
        return

    depth = worker.rendered_depth[method]
    assert len(captures) == 1
    np.testing.assert_array_equal(depth['index'], captures[0])
    assert not depth['index'].flags.writeable
    assert depth['valid_rect'] == (0, 0, 112, 80)
    assert depth['reverse_order'] is True
    assert depth['parameters']['smoothing'] == 1
    if aligned:
        valid = np.zeros((80, 112), dtype=bool)
        valid[4:, 5:] = True
        np.testing.assert_array_equal(depth['valid_mask'], valid)
    else:
        assert depth.get('valid_mask') is None


@pytest.mark.parametrize("height,width,region", [
    (281, 703, (0, 0, 31, 31)),
    (281, 703, (672, 0, 31, 31)),
    (281, 703, (0, 250, 31, 31)),
    (281, 703, (672, 250, 31, 31)),
    (703, 281, (250, 672, 31, 31)),
    (23, 701, (676, 0, 23, 23)),
    (701, 23, (0, 676, 23, 23)),
    (285, 707, (301, 123, 39, 39)),
])
def test_dct_roi_preserves_entire_selection_and_global_block_grid(height, width, region):
    frames = _stack(height, width)
    worker = PreviewWorker(frames, ["dct"], {"dct": {"kernel_size": 5}},
                           {"tile_enabled": False, "thread_count": 1}, region)
    results, errors, _ = _run(worker)
    assert errors == []
    x, y, w, h = region
    assert results[0][2] == region
    assert results[0][1].shape == (h, w, 3)
    full = _expected(frames, "dct", kernel_size=5, block_size=8)
    np.testing.assert_array_equal(results[0][1], full[y:y + h, x:x + w])


@pytest.mark.parametrize("height,width,region", [
    (1, 311, (310, 0, 1, 1)), (311, 1, (0, 310, 1, 1)),
    (5, 311, (306, 0, 5, 5)), (311, 5, (0, 306, 5, 5)),
])
def test_dct_handles_frames_thinner_than_one_transform_block(height, width, region):
    frames = _stack(height, width, np.uint16)
    results, errors, _ = _run(PreviewWorker(
        frames, ["dct"], {"dct": {"kernel_size": 3}},
        {"tile_enabled": False}, region))
    assert errors == []
    assert results[0][2] == region
    assert results[0][1].shape[:2] == (region[3], region[2])
    assert results[0][1].dtype == np.uint16
    assert np.any(results[0][1])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_roi_uses_bounded_context_and_preserves_source_pixels(monkeypatch, dtype):
    frames = _stack(641, 803, dtype)
    snapshots = [frame.copy() for frame in frames]
    region = (301, 257, 41, 41)
    x, y, w, h = region
    halo = 96
    context = [frame[y - halo:y + h + halo, x - halo:x + w + halo]
               for frame in frames]
    expected = _expected(context, 'openfocus_a')[halo:halo + h, halo:halo + w]
    observations = []
    original = MultiFocusFusion.fuse

    def observe(self, input_source, *args, **kwargs):
        observations.append(input_source)
        return original(self, input_source, *args, **kwargs)

    monkeypatch.setattr(MultiFocusFusion, 'fuse', observe)
    results, errors, _ = _run(PreviewWorker(
        frames, ['openfocus_a'], {}, {'tile_enabled': False}, region))
    assert errors == []
    assert len(observations) == 1
    assert len(observations[0]) == len(frames)
    for crop in observations[0]:
        assert crop.shape[:2] == (h + 2 * halo, w + 2 * halo)
    assert results[0][2] == region
    result = results[0][1]
    assert result.shape == (h, w, 3)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result, expected)
    for frame, snapshot in zip(frames, snapshots):
        np.testing.assert_array_equal(frame, snapshot)
    if dtype == np.uint16:
        assert np.any(result % 257), 'ROI lost the original 16-bit detail'


def test_own_method_settings_and_configuration_snapshot():
    frames = _stack()
    methods = ["openfocus_a", "openfocus_b", "openfocus_c"]
    own = {
        "openfocus_a": {"radius": 1, "smoothing": 1.0},
        "openfocus_b": {"radius": 2, "smoothing": 1.0},
        'openfocus_c': {'smoothing': 1.0},
    }
    shared = {"kernel_size": 31, "blend_smoothing": 8.0,
              "depth_smoothing": 8.0, "tile_enabled": False}
    worker = PreviewWorker(frames, methods, own, shared, None, roi_only=False)
    own["openfocus_a"]["smoothing"] = 8.0
    shared["kernel_size"] = 41
    methods.clear()
    results, errors, _ = _run(worker)
    assert errors == []
    assert [row[0] for row in results] == ["openfocus_a", "openfocus_b", "openfocus_c"]
    for (method, result, _), settings in zip(results, [
        {"radius": 1, "smoothing": 1.0},
        {"radius": 2, "smoothing": 1.0},
        {"smoothing": 1.0},
    ]):
        np.testing.assert_array_equal(result, _expected(frames, method, **settings))


def test_shared_brightness_settings_are_separate_from_algorithm_parameters():
    frames = _stack()
    frames[0] //= 2
    own = {'openfocus_a': {'radius': 2}}
    results, errors, _ = _run(PreviewWorker(
        frames, ['openfocus_a'], own,
        {'exposure_match': False, 'base_frame': 'none', 'tile_enabled': False},
        None, roi_only=False))
    assert errors == []
    np.testing.assert_array_equal(results[0][1],
        _expected(frames, 'openfocus_a', radius=2))


def test_dtcwt_uses_own_decomposition_depth():
    pytest.importorskip("dtcwt")
    frames = _stack(65, 99, np.uint16)
    results, errors, _ = _run(PreviewWorker(
        frames, ["dtcwt"], {"dtcwt": {"N": 2}},
        {"N": 4, "tile_enabled": False}, None, roi_only=False))
    assert errors == []
    np.testing.assert_array_equal(results[0][1], _expected(frames, "dtcwt", N=2))


def test_error_is_reported_per_method_and_later_methods_continue():
    results, errors, progress = _run(PreviewWorker(
        _stack(), ["unknown", "openfocus_a"], {},
        {"tile_enabled": False}, None, roi_only=False))
    assert errors[0][0] == "unknown"
    assert 'unknown' in errors[0][1]
    assert [row[0] for row in results] == ["openfocus_a"]
    assert progress[-1] == (2, 2, "")


def test_invalid_region_reports_error_instead_of_partial_result():
    results, errors, _ = _run(PreviewWorker(
        _stack(), ["openfocus_a"], {}, {}, (100, 70, 20, 20)))
    assert results == []
    assert len(errors) == 1
    assert "outside" in errors[0][1]


@pytest.mark.parametrize("kind", ["alignment", "preview"])
def test_cancel_before_start_still_finishes_without_publishing(kind):
    frames = _stack()
    worker = (AlignmentWorker(frames, "openfocus", {}) if kind == "alignment"
              else PreviewWorker(frames, ["openfocus_a"], {}, {}, None, False))
    worker.cancel()
    results, errors, progress = _run(worker)
    assert results == errors == progress == []


def test_cancellation_during_real_tiled_fusion_stops_emission(monkeypatch):
    worker = PreviewWorker(
        _stack(192, 256), ["guided_filter", "openfocus_b"], {},
        {"tile_enabled": True, "tile_threshold": 64, "tile_block_size": 96,
         "tile_overlap": 16, "thread_count": 1}, None, roi_only=False)
    original = MultiFocusFusion.fuse
    completed_tiles = []

    def cancellable(self, *args, **kwargs):
        def on_progress(done, total):
            completed_tiles.append((done, total))
            worker.cancel()
        kwargs["progress_callback"] = on_progress
        return original(self, *args, **kwargs)

    monkeypatch.setattr(MultiFocusFusion, "fuse", cancellable)
    results, errors, progress = _run(worker)
    assert completed_tiles and completed_tiles[0][1] > 1
    assert results == errors == []
    assert progress == [(0, 2, "guided_filter")]


def test_cancellation_after_native_fusion_discards_result(monkeypatch):
    worker = PreviewWorker(_stack(), ["openfocus_a"], {},
                            {"tile_enabled": False}, None, roi_only=False)
    original = MultiFocusFusion.fuse
    completed = []

    def cancel_on_return(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        completed.append(result.shape)
        worker.cancel()
        return result

    monkeypatch.setattr(MultiFocusFusion, "fuse", cancel_on_return)
    results, errors, _ = _run(worker)
    assert completed == [(80, 112, 3)]
    assert results == errors == []


def test_unrequested_cancellation_exception_is_not_silently_swallowed(monkeypatch):
    def failed_fusion(self, *args, **kwargs):
        raise RegistrationCancelled()

    monkeypatch.setattr(MultiFocusFusion, "fuse", failed_fusion)
    results, errors, _ = _run(PreviewWorker(
        _stack(), ["openfocus_a"], {}, {}, None, roi_only=False))
    assert results == []
    assert errors == [("openfocus_a", "RegistrationCancelled")]


def test_alignment_runs_real_registration_on_background_thread(monkeypatch):
    from core.source_frames import resolve_frame
    frames = _stack(96, 128, np.uint16)
    frames[1] = np.roll(frames[0], (2, -3), axis=(0, 1))
    shared = {'reg_downscale_width': 96, 'registration_parameters': {'max_shift_ratio': .1},
              'thread_count': 0, 'exposure_match': False}
    worker = AlignmentWorker(frames, "openfocus", shared)
    shared["reg_downscale_width"] = 8
    original = ImageRegistration.process
    observations = []
    main_thread = get_ident()

    def observe(self, input_source, *args, **kwargs):
        observations.append((get_ident(), self.downscale_width,
                             self.parameters['max_shift_x_ratio'],
                             self.parameters['max_shift_y_ratio'],
                             self.brightness_reference,
                             kwargs["thread_count"], callable(kwargs["should_cancel"])))
        return original(self, input_source, *args, **kwargs)

    monkeypatch.setattr(ImageRegistration, "process", observe)
    results, errors, _ = _run(worker)
    assert errors == []
    assert len(results) == 1
    aligned = results[0]
    assert all(frame.dtype == np.uint16 for frame in aligned)
    assert observations[0][0] != main_thread
    assert observations[0][1:] == (96, 0.1, 0.1, "first", 0, True)
    before = np.mean(np.abs(frames[0].astype(float) - frames[1]))
    after = np.mean(np.abs(resolve_frame(aligned[0]).astype(float) - resolve_frame(aligned[1])))
    assert after < before * 0.5

@pytest.mark.parametrize('reverse', [False, True])
def test_alignment_anchors_the_selected_order_and_preserves_source_indices(reverse):
    from core.source_frames import resolve_frame
    rng = np.random.default_rng(442)
    base = cv2.GaussianBlur(rng.integers(0, 256, (160, 192, 3), dtype=np.uint8),
                            (0, 0), 1.2)
    frames = [np.roll(base, shift, axis=1) for shift in (0, 5, 10)]
    shared = {'registration_parameters': {'max_shift_ratio': .2, 'magnification': 0}}
    results, errors, _ = _run(AlignmentWorker(frames, 'openfocus', shared,
                                              reverse_registration=reverse))
    assert errors == []
    aligned = [resolve_frame(frame) for frame in results[0]]
    anchor_index = 2 if reverse else 0
    anchor = aligned[anchor_index]
    _, _, (x, y), _ = cv2.minMaxLoc(cv2.matchTemplate(frames[anchor_index], anchor, cv2.TM_SQDIFF))
    height, width = anchor.shape[:2]
    np.testing.assert_array_equal(anchor, frames[anchor_index][y:y + height, x:x + width])
    assert (x <= 1) if not reverse else (x >= 9)
    target = anchor[16:-16, 16:-16].astype(np.float32)
    for image in aligned:
        assert np.abs(target - image[16:-16, 16:-16]).mean() < 5


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_alignment_none_preserves_pixels_and_bit_depth(dtype):
    frames = _stack(dtype=dtype)
    snapshots = [frame.copy() for frame in frames]
    results, errors, _ = _run(AlignmentWorker(frames, 'none', {}))
    assert errors == []
    assert isinstance(results[0], list)
    assert len(results[0]) == len(frames)
    for aligned, source, snapshot in zip(results[0], frames, snapshots):
        assert aligned.dtype == dtype
        assert aligned.shape == snapshot.shape
        np.testing.assert_array_equal(aligned, snapshot)
        np.testing.assert_array_equal(source, snapshot)
    if dtype == np.uint16:
        assert all(np.any(frame % 257) for frame in results[0])


def test_alignment_failure_is_reported():
    results, errors, _ = _run(AlignmentWorker(_stack(), "unknown", {}))
    assert results == []
    assert len(errors) == 1 and "unknown" in errors[0]


def test_cancellation_is_polled_inside_real_registration(monkeypatch):
    worker = AlignmentWorker(_stack(), "openfocus", {"thread_count": 1})
    original = ImageRegistration.process
    polls = []

    def cancellable(self, *args, **kwargs):
        should_cancel = kwargs["should_cancel"]
        def cancel_during_registration():
            polls.append(True)
            worker.cancel()
            return should_cancel()
        kwargs["should_cancel"] = cancel_during_registration
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ImageRegistration, "process", cancellable)
    results, errors, _ = _run(worker)
    assert polls
    assert results == errors == []


def test_neural_method_uses_own_mode_and_preserves_uint16():
    pytest.importorskip("torch")
    from pathlib import Path
    from utils import resource_path

    model_path = resource_path("weights", "stackmff_v3_final.onnx")
    if not Path(model_path).is_file():
        pytest.skip("StackMFF-V3 weights are not installed")
    frames = _stack(32, 48, np.uint16)
    results, errors, _ = _run(PreviewWorker(
        frames, ["stackmffv3"], {"stackmffv3": {"mode": "hard"}},
        {'tile_enabled': False, 'thread_count': 1},
        None, roi_only=False))
    assert errors == []
    assert results[0][1].dtype == np.uint16
    np.testing.assert_array_equal(
        results[0][1], _expected(frames, "stackmffv3", mode="hard", model_path=model_path))
    # Hard selection retains an actual source sample at every channel/pixel.
    assert np.all((results[0][1] == frames[0]) | (results[0][1] == frames[1]))


def _global_average_fusion(fusion, input_source, img_resize=None, offset=0, source='first', **execution):
    frame = input_source[0 if source == 'first' else -1]
    value = np.clip(round(float(frame.mean())) + offset, 0, 255)
    return np.full_like(frame, value)


def test_missing_roi_capability_fuses_full_frame_before_crop(monkeypatch):
    from core import algorithms
    monkeypatch.setattr(algorithms, '_FUSION', dict(algorithms._FUSION))
    algorithms.register_fusion(algorithms.FusionAlgorithm(
        'global_average', 'radio_dct', 'Global Average', 'Average',
        __name__ + ':_global_average_fusion', (
            algorithms.ParameterSpec('offset', 'compare_levels', 0, 0, 30),
            algorithms.ParameterSpec('source', 'label_ai_mode', 'first', choices=('first', 'last')),
        ), default_exposure_match=False))
    gradient = np.broadcast_to(np.arange(240, dtype=np.uint8), (80, 240)).copy()
    frames = [gradient, gradient // 2]
    region = (0, 0, 20, 20)
    outputs = []
    for parameters in ({'offset': 0, 'source': 'first'},
                       {'offset': 7, 'source': 'first'},
                       {'offset': 7, 'source': 'last'}):
        results, errors, _ = _run(PreviewWorker(
            frames, ['global_average'], {'global_average': parameters},
            {'tile_enabled': False, 'exposure_match': False}, region))
        assert errors == []
        image = results[0][1]
        assert image.shape == (20, 20)
        full = _expected(frames, 'global_average', **parameters)
        np.testing.assert_array_equal(image, full[:20, :20])
        outputs.append(image)
    assert not np.array_equal(outputs[0], outputs[1])
    assert not np.array_equal(outputs[1], outputs[2])


def test_cold_background_depth_render_preserves_uint16():
    import os
    from pathlib import Path
    import subprocess
    import sys
    import textwrap

    code = textwrap.dedent('''
        import faulthandler
        import sys
        import numpy as np
        from PyQt6.QtCore import QCoreApplication, Qt
        from ui.compare_worker import PreviewWorker

        faulthandler.enable(file=sys.stderr)
        app = QCoreApplication([])
        sharp = ((np.indices((80, 112)).sum(axis=0) % 2) * 32768
                 + 32767).astype(np.uint16)
        flat = np.full(sharp.shape, 65535, np.uint16)
        results, errors = [], []
        worker = PreviewWorker(
            [flat, sharp], ['openfocus_b'],
            {'openfocus_b': {'radius': 2}},
            {'tile_enabled': False, 'thread_count': 2}, None,
            roi_only=False)
        direct = Qt.ConnectionType.DirectConnection
        worker.result_ready.connect(lambda *args: results.append(args), direct)
        worker.method_failed.connect(lambda *args: errors.append(args), direct)
        worker.start()
        assert worker.wait(45000), 'cold background depth render did not finish'
        assert not errors, errors
        assert len(results) == 1, results
        image = results[0][1]
        assert image.dtype == np.uint16, image.dtype
        np.testing.assert_array_equal(image, sharp)
    ''')
    result = subprocess.run(
        [sys.executable, '-c', code],
        cwd=Path(__file__).resolve().parents[1],
        env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
        capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('method', ['openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter'])
def test_compare_keeps_native_whole_under_shared_tile_settings(method):
    worker = PreviewWorker(_stack(), [method], {},
                           {'tile_enabled': True, 'tile_threshold': 8}, None, False)
    constructor, _ = worker._settings(method)
    assert constructor['tile_enabled'] is (method == 'guided_filter')


def test_compare_roi_crops_before_materializing_non_streaming(monkeypatch):
    from dataclasses import replace
    from ui import compare_worker

    frames = _stack(281, 703)
    materialized_shapes = []
    orig_materialize = compare_worker.materialize_frames
    orig_get_fusion = compare_worker.get_fusion

    def spy_materialize(seq, *args, **kwargs):
        materialized_shapes.append([f.shape for f in seq])
        return orig_materialize(seq, *args, **kwargs)

    monkeypatch.setattr(
        compare_worker,
        "get_fusion",
        lambda m: replace(orig_get_fusion(m), streaming_sources=False) if m == "dct" else orig_get_fusion(m),
    )
    monkeypatch.setattr(compare_worker, "materialize_frames", spy_materialize)
    worker = PreviewWorker(frames, ["dct"], {"dct": {"kernel_size": 5}},
                           {"tile_enabled": False, "thread_count": 1}, (301, 123, 39, 39), roi_only=True)
    results, errors, _ = _run(worker)
    assert errors == []
    assert len(results) == 1
    assert materialized_shapes and all(sh != frames[0].shape for sh in materialized_shapes[0])
