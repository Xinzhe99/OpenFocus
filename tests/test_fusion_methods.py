"""Golden-behaviour regression tests for all fusion algorithms.

Each test renders the synthetic two-focus stack and asserts the fused image
is sharp on BOTH halves (i.e. the algorithm actually fused, not just copied
one frame).
"""
from dataclasses import replace
import importlib.util
import pathlib
import threading

import cv2
import numpy as np
import pytest

from conftest import laplacian_sharpness, make_two_focus_stack
from core import algorithms, multi_focus_fusion as mff
from core.fusion_masks import MaskRegion
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from core.source_frames import resolve_frame
from utils.image_utils import apply_exposure_gain, exposure_gains, imwrite_auto, normalize_fuse_input

CASES = [
    ("guided_filter", dict(kernel_size=31)),
    ("dct", dict(block_size=8, kernel_size=7)),
    ("dtcwt", dict()),
    ("gfgfgf", dict(kernel_size=7)),
]

FRAMES_OVER_UINT8 = 300


def _half_sharpness(img):
    w = img.shape[1]
    return laplacian_sharpness(img[:, : w // 2]), laplacian_sharpness(img[:, w // 2 :])


def _tiled_fusion(algorithm="guided_filter", **kwargs):
    defaults = dict(use_gpu=False, tile_enabled=True, tile_block_size=64, tile_overlap=16, tile_threshold=10)
    defaults.update(kwargs)
    return MultiFocusFusion(algorithm=algorithm, **defaults)


def _random_stack(n, size=(48, 64)):
    h, w = size
    rng = np.random.default_rng(7)
    return [np.roll(rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8), i, axis=0) for i in range(n)]


def _direct_classical_backend(method):
    if method == 'dct':
        from fusion_methods.dct import dct_focus_stack_fusion
        return dct_focus_stack_fusion
    if method == 'dtcwt':
        pytest.importorskip('dtcwt')
        from fusion_methods.dtcwt import _dtcwt_impl
        return lambda frames, **kwargs: _dtcwt_impl(frames, None, 1, False, **kwargs)
    if method == 'guided_filter':
        from fusion_methods.gff import gff_impl
        return lambda frames, **kwargs: gff_impl(frames, None, **kwargs)
    if method == 'gfgfgf':
        from fusion_methods.gfg_fgf import gfgfgf_impl
        return gfgfgf_impl
    if method == 'openfocus_a':
        from fusion_methods.openfocus_a import openfocus_a_impl
        return openfocus_a_impl
    from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
    return {'openfocus_b': openfocus_b_impl, 'openfocus_c': openfocus_c_impl}[method]


def _exposure_prepped_stack(seed, shape, dtype, highs):
    rng = np.random.default_rng(seed)
    frames = [rng.integers(5, high, shape, dtype=np.uint8) for high in highs]
    if dtype == np.uint16:
        frames = [frame.astype(np.uint16) * 251 + 19 for frame in frames]
    normalized, _ = normalize_fuse_input(frames)
    matched = [apply_exposure_gain(frame, gain) for frame, gain in zip(normalized, exposure_gains(normalized))]
    return frames, matched


@pytest.mark.parametrize("algorithm,kwargs", CASES)
def test_fusion_produces_all_in_focus(two_focus_stack, algorithm, kwargs):
    fused = MultiFocusFusion(algorithm=algorithm, use_gpu=False).fuse(
        input_source=two_focus_stack, img_resize=None, **kwargs)
    assert fused is not None, f"{algorithm} returned None"
    assert fused.shape[:2] == two_focus_stack[0].shape[:2]

    f_left, f_right = _half_sharpness(fused)
    _, b_right = _half_sharpness(two_focus_stack[0])
    b_left, _ = _half_sharpness(two_focus_stack[1])
    assert f_left > b_left * 1.5, f"{algorithm}: left half not sharpened ({f_left:.1f} vs {b_left:.1f})"
    assert f_right > b_right * 1.5, f"{algorithm}: right half not sharpened ({f_right:.1f} vs {b_right:.1f})"


@pytest.mark.parametrize('algorithm', ['guided_filter', 'dct', 'dtcwt', 'gfgfgf'])
def test_unicode_directory_matches_16bit_frame_input(tmp_path, two_focus_stack, algorithm):
    frames = [frame.astype(np.uint16) * 251 for frame in two_focus_stack]
    for index, frame in enumerate(frames):
        assert imwrite_auto(str(tmp_path / f'帧{index}.tif'), frame)
    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=False, exposure_match=False)
    np.testing.assert_allclose(fusion.fuse(str(tmp_path), thread_count=1),
                               fusion.fuse(frames, thread_count=1), rtol=1e-6, atol=1e-4)


def test_fusion_deterministic(two_focus_stack):
    fusion = MultiFocusFusion(algorithm="guided_filter", use_gpu=False)
    a = fusion.fuse(input_source=two_focus_stack, img_resize=None, kernel_size=31, thread_count=2)
    b = fusion.fuse(input_source=two_focus_stack, img_resize=None, kernel_size=31, thread_count=2)
    assert np.array_equal(a, b), "same input produced different outputs"


def test_fusion_rejects_unknown_algorithm_and_reports_cpu_info():
    with pytest.raises(ValueError):
        MultiFocusFusion(algorithm="does_not_exist")
    assert MultiFocusFusion(algorithm="guided_filter", use_gpu=False).get_info()["device"] == "CPU"


def test_fusion_guided_filter_tiled_matches_reference_within_tolerance(two_focus_stack):
    full = MultiFocusFusion(algorithm="guided_filter", use_gpu=False).fuse(
        input_source=two_focus_stack, img_resize=None, kernel_size=31)
    tiled = _tiled_fusion().fuse(input_source=two_focus_stack, img_resize=None, kernel_size=31)
    assert tiled.shape == full.shape
    diff = np.abs(full.astype(np.int16) - tiled.astype(np.int16))
    assert np.percentile(diff, 99) <= 8, f"tiled fusion deviates too much (p99={np.percentile(diff, 99)})"


@pytest.mark.parametrize('algorithm', ['guided_filter', 'dct', 'gfgfgf'])
def test_tiled_flat_stack_preserves_integer_values(algorithm):
    frames = [np.full((120, 160, 3), 100, np.uint8) for _ in range(2)]
    result = MultiFocusFusion(algorithm=algorithm, tile_threshold=64, tile_block_size=64,
                              tile_overlap=16, exposure_match=False).fuse(frames, thread_count=1)
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result, frames[0])


@pytest.mark.parametrize('algorithm', ['guided_filter', 'dct', 'gfgfgf', 'openfocus_a'])
def test_tiled_flat_16bit_retains_fractional_precision(algorithm):
    frames = [np.full((120, 160, 3), 10001, np.uint16) for _ in range(2)]
    result = MultiFocusFusion(algorithm=algorithm, exposure_match=False, tile_threshold=64,
                              tile_block_size=64, tile_overlap=16).fuse(frames, thread_count=1)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, 10001 / 257, rtol=0, atol=1e-4)


@pytest.mark.parametrize('method,dtype,directory', [
    ('openfocus_a', np.uint8, False),
    ('openfocus_b', np.uint16, True),
    ('openfocus_c', np.uint16, False),
    ('guided_filter', np.uint8, True),
])
@pytest.mark.parametrize('reference_index,match_rgb', [(None, False), (1, True)])
def test_exposure_targets_reference_in_input_order(tmp_path, method, dtype, directory, reference_index, match_rgb):
    colors = np.array([(20, 30, 40), (70, 40, 55), (90, 75, 60), (100, 125, 150)])
    samples = (colors * (257 if dtype == np.uint16 else 1)).astype(dtype)
    frames = [np.broadcast_to(color, (32, 40, 3)).copy() for color in samples]
    input_source = frames
    if directory:
        for index, frame in enumerate(frames):
            ok, encoded = cv2.imencode('.png', frame)
            assert ok
            (tmp_path / f'frame{index}.png').write_bytes(encoded.tobytes())
        input_source = str(tmp_path)

    fusion = MultiFocusFusion(method, use_gpu=False, sort_mode='desc',
                              tile_enabled=method == 'guided_filter', tile_threshold=16,
                              tile_block_size=24, tile_overlap=8,
                              exposure_reference_index=reference_index,
                              exposure_match_rgb=match_rgb)
    result = fusion.fuse(input_source, thread_count=1)
    effective_reference = reference_index if reference_index is not None else (
        3 if fusion.descriptor.sort_frames else 0)
    details = dict(fusion.fusion_details.options)
    assert details['exposure_reference_index'] == effective_reference
    assert details['exposure_match_rgb'] is match_rgb
    if match_rgb:
        np.testing.assert_allclose(result.mean(axis=(0, 1)), colors[effective_reference], atol=1)
    else:
        np.testing.assert_allclose(result.mean(), colors[effective_reference].mean(), atol=1)


def test_dct_tiles_follow_the_global_block_grid():
    h, w = 300, 400
    sharp = np.random.default_rng(2).integers(0, 255, (h, w, 3), np.uint8).astype(np.float32)
    small = cv2.resize(sharp, ((w + 3) // 4, (h + 3) // 4), interpolation=cv2.INTER_AREA)
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    first, second = sharp.copy(), blurred.copy()
    first[h // 2:] = blurred[h // 2:]
    second[h // 2:] = sharp[h // 2:]
    frames = [image.astype(np.uint16) * 257 for image in (first, second)]
    whole = MultiFocusFusion('dct', tile_enabled=False, exposure_match=False).fuse(frames, thread_count=1)
    tiled = MultiFocusFusion('dct', tile_threshold=64, tile_block_size=256,
                             tile_overlap=128, exposure_match=False).fuse(frames, thread_count=1)
    np.testing.assert_allclose(tiled, whole, rtol=0, atol=1.0)


@pytest.mark.parametrize('block_size,tile_block', [(12, 35), (16, 35), (16, 12)])
def test_dct_honors_custom_block_size_in_whole_and_tiled_dispatch(block_size, tile_block):
    h, w = 72, 96
    yy, xx = np.indices((h, w))
    sharp = np.where((xx + yy) % 2, 220, 30).astype(np.uint8)
    take_first = (xx // block_size) % 2 == 0
    frames = [np.repeat(np.where(mask, sharp, 125)[..., None], 3, axis=2) for mask in (take_first, ~take_first)]
    options = dict(algorithm='dct', use_gpu=False, exposure_match=False)
    params = dict(block_size=block_size, kernel_size=1, thread_count=1)
    whole = MultiFocusFusion(**options, tile_enabled=False).fuse(frames, **params)
    tiled_fusion = MultiFocusFusion(**options, tile_threshold=16, tile_block_size=tile_block, tile_overlap=12)
    tiled = tiled_fusion.fuse(frames, **params)
    expected = np.repeat(sharp[..., None], 3, axis=2)
    np.testing.assert_array_equal(whole, expected)
    np.testing.assert_array_equal(tiled, expected)

    rect = (6, 7, w - 11, h - 15)
    x, y, rw, rh = rect
    region = MaskRegion(rect, (2,), np.ones((rh, rw), bool))
    masked = tiled_fusion.fuse([*frames, 255 - expected], mask_regions=(region,), **params)
    np.testing.assert_array_equal(masked[y:y + rh, x:x + rw], expected[y:y + rh, x:x + rw])


@pytest.mark.parametrize('shape,block,overlap', [((300, 400), 300, 150), ((65, 129), 64, 16)])
def test_dct_tiles_cover_non_grid_sized_edges(shape, block, overlap):
    frames = [np.full((*shape, 3), 100, np.uint8) for _ in range(2)]
    result = MultiFocusFusion('dct', tile_threshold=1, tile_block_size=block,
                              tile_overlap=overlap, exposure_match=False).fuse(frames, thread_count=1)
    np.testing.assert_array_equal(result, frames[0])


def test_tiled_fusion_cancels_promptly(two_focus_stack):
    seen = {"done": 0, "total": 0}
    cancel = {"requested": False}

    def progress(done, total):
        seen["done"], seen["total"] = done, total
        if done == 1:
            cancel["requested"] = True

    with pytest.raises(RegistrationCancelled):
        _tiled_fusion().fuse(input_source=two_focus_stack, img_resize=None, kernel_size=31,
                             should_cancel=lambda: cancel["requested"], progress_callback=progress)
    assert seen["total"] > 2 and seen["done"] < seen["total"]


def test_last_tile_cancellation_never_returns_a_result(two_focus_stack):
    cancelled = False

    def progress(done, total):
        nonlocal cancelled
        cancelled = done == total

    fusion = MultiFocusFusion("dct", tile_threshold=32, tile_block_size=32, tile_overlap=8)
    with pytest.raises(RegistrationCancelled):
        fusion.fuse(two_focus_stack, thread_count=1,
                    should_cancel=lambda: cancelled, progress_callback=progress)


@pytest.mark.parametrize("algorithm", ["guided_filter", "dct", "gfgfgf"])
def test_tiled_grayscale_matches_repeated_bgr(two_focus_stack, algorithm):
    gray = [frame[:, :, 0] for frame in two_focus_stack]
    bgr = [np.repeat(frame[:, :, None], 3, axis=2) for frame in gray]
    fusion = MultiFocusFusion(algorithm, tile_threshold=32, tile_block_size=64, tile_overlap=16)
    assert np.array_equal(fusion.fuse(gray, thread_count=1), fusion.fuse(bgr, thread_count=1))


def test_tiled_reduction_order_is_deterministic():
    stack = make_two_focus_stack((160, 200))
    results = [_tiled_fusion().fuse(input_source=list(stack), img_resize=None, kernel_size=31, thread_count=t)
               for t in (1, 3)]
    assert np.array_equal(results[0], results[1]), "tile accumulation still depends on the worker schedule"


def test_tiled_fusion_bounds_in_flight_tiles():
    stack = make_two_focus_stack((256, 256))
    original = mff.MultiFocusFusion._calculate_optimal_thread_count
    running = {"now": 0, "peak": 0}
    lock = threading.Lock()
    fusion = _tiled_fusion()
    real_process = fusion._fuse_guided_filter

    def wrapped(input_source, *args, **kwargs):
        with lock:
            running["now"] += 1
            running["peak"] = max(running["peak"], running["now"])
        try:
            return real_process(input_source, *args, **kwargs)
        finally:
            with lock:
                running["now"] -= 1

    mff.MultiFocusFusion._calculate_optimal_thread_count = lambda self, *a, **kw: 2
    fusion._fuse_guided_filter = wrapped
    try:
        fusion.fuse(input_source=list(stack), img_resize=None, kernel_size=31)
    finally:
        mff.MultiFocusFusion._calculate_optimal_thread_count = original
    assert running["peak"] <= 2


def test_tiled_progress_reports_every_tile_once():
    stack = make_two_focus_stack((192, 192))
    seen = []
    out = _tiled_fusion("openfocus_a").fuse(
        input_source=list(stack), img_resize=None, radius=3,
        progress_callback=lambda done, total: seen.append((done, total)),
    )
    assert out.shape[:2] == (192, 192) and seen
    totals = {total for _done, total in seen}
    assert len(totals) == 1
    assert [done for done, _t in seen] == list(range(1, totals.pop() + 1))


@pytest.mark.parametrize("shape", [(120, 40), (40, 160)])
def test_tiled_fusion_handles_axis_shorter_than_block(two_focus_stack, shape):
    h, w = shape
    stack = [img[:h, :w] for img in two_focus_stack]
    out = _tiled_fusion().fuse(input_source=stack, img_resize=None, kernel_size=31)
    assert out.shape == (h, w, 3) and out.dtype == np.uint8 and 0 < float(out.mean()) < 255


def test_dct_long_stack_does_not_crash():
    fused = MultiFocusFusion(algorithm="dct", use_gpu=False).fuse(
        input_source=_random_stack(FRAMES_OVER_UINT8), img_resize=None, block_size=8, kernel_size=7)
    assert fused.shape == (48, 64, 3) and fused.dtype == np.uint8


def test_dct_long_stack_keeps_winner_index_past_255():
    frames = _random_stack(FRAMES_OVER_UINT8, size=(64, 64))
    winner = frames[280]
    stack = [cv2.GaussianBlur(winner, (31, 31), 0)] * FRAMES_OVER_UINT8
    stack[280] = winner
    fused = MultiFocusFusion(algorithm="dct", use_gpu=False, exposure_match=False).fuse(
        input_source=stack, img_resize=None, block_size=8, kernel_size=7)
    assert np.array_equal(fused, winner), "DCT did not select the frame beyond index 255"


@pytest.mark.parametrize("algorithm,kwargs", [("guided_filter", dict(kernel_size=9)), ("gfgfgf", dict(kernel_size=7))])
def test_fusion_handles_gray_and_bgra_stacks(algorithm, kwargs):
    bgr = make_two_focus_stack((80, 100))
    gray = [np.ascontiguousarray(img[:, :, 0]) for img in bgr]
    bgra = [cv2.cvtColor(img, cv2.COLOR_BGR2BGRA) for img in bgr]
    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=False)
    ref = fusion.fuse(input_source=bgr, img_resize=None, **kwargs)
    for stack in (gray, bgra):
        fused = fusion.fuse(input_source=stack, img_resize=None, **kwargs)
        assert fused.shape == ref.shape and fused.dtype == np.uint8 and np.array_equal(fused, ref)


@pytest.mark.parametrize("algorithm,kwargs", [("guided_filter", dict(kernel_size=9)), ("gfgfgf", dict(kernel_size=7))])
def test_fusion_gray_stack_keeps_16bit_contract(algorithm, kwargs):
    bgr = make_two_focus_stack((80, 100))
    uint16_gray = [np.ascontiguousarray(img[:, :, 0]).astype(np.uint16) * 257 for img in bgr]
    normalized, is_16bit = normalize_fuse_input(uint16_gray)
    assert is_16bit
    fused = MultiFocusFusion(algorithm=algorithm, use_gpu=False).fuse(
        input_source=normalized, img_resize=None, **kwargs)
    assert fused.shape == (80, 100, 3) and fused.dtype == np.float32


@pytest.mark.parametrize("count,dtype,expected", [
    (30, np.uint8, True),
    (3, np.uint8, False),
    (0, np.uint8, False),
    (8, np.uint16, False),
    (10, np.uint16, True),
])
def test_stack_footprint_exceeds(count, dtype, expected):
    frames = [np.zeros((400, 600, 3), dtype) for _ in range(count)]
    assert mff._stack_footprint_exceeds(frames, 2048) is expected


@pytest.mark.parametrize("shape,block,overlap", [((1637, 1783), 1024, 256), ((81, 29), 64, 32), ((73, 91), 32, 8)])
def test_neural_grid_is_complete_and_independent_of_stack_depth(shape, block, overlap):
    h, w = shape
    shallow_block, _, shallow = mff._ai_effective_tiling(2, block, h, w, overlap, 2)
    deep_block, _, deep = mff._ai_effective_tiling(600, block, h, w, overlap, 2)
    assert shallow_block == deep_block == min(block, h, w) and shallow == deep
    cover = np.zeros(shape, dtype=bool)
    for x0, y0, x1, y1 in deep:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        cover[y0:y1, x0:x1] = True
    assert cover.all()


def test_dtcwt_keeps_odd_frame_size():
    pytest.importorskip("dtcwt")
    frames = [np.random.default_rng(i).integers(0, 255, (75, 99, 3), dtype=np.uint8) for i in range(3)]
    assert MultiFocusFusion("dtcwt").fuse(frames).shape == (75, 99, 3)


def test_dct_output_keeps_input_size():
    h, w = 122, 161
    stack = make_two_focus_stack((h, w))
    assert MultiFocusFusion(algorithm="dct", tile_enabled=False).fuse(stack).shape == (h, w, 3)
    assert _tiled_fusion("dct").fuse(stack).shape == (h, w, 3)


def test_dtcwt_is_not_tiled_only_because_of_size(monkeypatch, two_focus_stack):
    monkeypatch.setattr(MultiFocusFusion, "_fuse_tiled",
                        lambda *_a, **_kw: pytest.fail("dtcwt was tiled despite a small activity budget"))
    out = MultiFocusFusion(algorithm="dtcwt", tile_enabled=True, tile_threshold=10).fuse(input_source=two_focus_stack)
    assert out.shape[:2] == (120, 160)


@pytest.mark.parametrize('width', [29, 37])
@pytest.mark.parametrize('entry', ['direct', 'whole', 'tiled'])
def test_dtcwt_rejects_mixed_working_dimensions_before_transform(width, entry, monkeypatch):
    pytest.importorskip('dtcwt')
    from fusion_methods import dtcwt

    frames = [np.zeros((32, w, 3), np.uint8) for w in (33, width)]
    monkeypatch.setattr(dtcwt, '_use_native_cpu', lambda *_: pytest.fail('mismatched input reached transform'))
    if entry == 'tiled':
        monkeypatch.setattr(mff, 'memory_budget_bytes', lambda: 100 * 1024)
    with pytest.raises(ValueError, match='matching spatial shapes'):
        if entry == 'direct':
            dtcwt._dtcwt_impl(frames, None, 1, False, thread_count=1)
        else:
            MultiFocusFusion('dtcwt', use_gpu=False, tile_enabled=entry == 'tiled',
                             exposure_match=False).fuse(frames, thread_count=1, N=1)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('base_frame', ['none', 'first'])
def test_guided_tiled_exposure_matches_whole_frame_preprocessing(dtype, base_frame):
    frames, matched = _exposure_prepped_stack(712, (259, 28, 3), dtype, (90, 150, 220))
    originals = [frame.copy() for frame in frames]
    options = dict(algorithm='guided_filter', use_gpu=False, tile_enabled=True,
                   tile_block_size=16, tile_overlap=4, tile_threshold=1, base_frame=base_frame)
    expected = MultiFocusFusion(exposure_match=False, **options).fuse(matched, thread_count=1)
    actual = MultiFocusFusion(exposure_match=True, **options).fuse(frames, thread_count=1)
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    for frame, original in zip(frames, originals):
        np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_v3_tiled_exposure_matches_whole_stack_preprocessing(dtype, monkeypatch):
    from fusion_methods import stackmffv3

    monkeypatch.setattr(MultiFocusFusion, '_validate_ai_environment', lambda _self: None)
    def fake_stackmff(source, *_a, **_kw):
        result = sum(
            frame.astype(np.float32)
            for frame in normalize_fuse_input([resolve_frame(f) for f in source])[0]
        ) / len(source)
        callback = _kw.get('focus_callback')
        if callback is not None:
            callback(np.zeros(result.shape[:2], dtype=np.uint16), len(source) - 1)
        return result

    monkeypatch.setattr(stackmffv3, '_stackmffv3_impl', fake_stackmff)
    frames, matched = _exposure_prepped_stack(712, (32, 40, 3), dtype, (110, 180, 240))
    settings = dict(algorithm='stackmffv3', tile_enabled=True, tile_block_size=16,
                    tile_overlap=4, tile_threshold=1, base_frame='first')
    expected = MultiFocusFusion(exposure_match=False, **settings).fuse(matched)
    actual = MultiFocusFusion(exposure_match=True, **settings).fuse(frames)
    np.testing.assert_allclose(actual, expected, atol=1e-4)
    assert all(frame.dtype == dtype for frame in frames)


@pytest.mark.parametrize('backend', ['shared', 'v3'])
def test_neural_directory_resize_resolves_one_frame_at_a_time(tmp_path, backend):
    from core.resource_policy import ExecutionPlan
    from fusion_methods.neural_common import read_stack
    if backend == 'v3':
        from fusion_methods.stackmffv3 import _read_stack as read_stack

    directory = tmp_path / '输入栈'
    directory.mkdir()
    expected = []
    for index in range(8):
        image = np.full((128, 128, 3), index * 257 + 5, np.uint16)
        ok, encoded = cv2.imencode('.png', image)
        assert ok
        encoded.tofile(str(directory / f'frame{index}.png'))
        expected.append(cv2.resize(image, (192, 192)))
    actual = read_stack(str(directory), (192, 192), execution_plan=ExecutionPlan(ram_budget=2 * 1024 * 1024))
    assert len(actual) == len(expected)
    for frame, reference in zip(actual, expected):
        np.testing.assert_array_equal(frame, reference)


@pytest.mark.parametrize('reverse', [False, True])
def test_dct_strip_reconstruction_keeps_mixed_source_precision(reverse):
    from fusion_methods.dct import dct_focus_stack_fusion
    from utils.image_utils import quantize_fuse_output

    yy, xx = np.indices((257, 194))
    pixels = np.where((yy + xx) % 2, 223, 27).astype(np.uint16) * 257 + 5
    sharp = np.repeat(pixels[:, :, None], 3, axis=2)
    blank = np.zeros(sharp.shape, np.uint8)
    actual = dct_focus_stack_fusion([sharp, blank] if reverse else [blank, sharp], kernel_size=1, thread_count=1)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(quantize_fuse_output(actual, True), sharp)


@pytest.mark.parametrize('method', ['guided_filter', 'gfgfgf', 'dtcwt'])
@pytest.mark.parametrize('directory', [False, True])
def test_direct_mixed_bit_depth_is_independent_of_first_frame(method, directory, tmp_path):
    backend = _direct_classical_backend(method)
    rng = np.random.default_rng(41)
    frames = [np.full((24, 32, 3), 125, np.uint8), rng.integers(6000, 55000, (24, 32, 3), np.uint16)]
    for order, pair in enumerate((frames, frames[::-1])):
        source = pair
        if directory:
            folder = tmp_path / str(order)
            folder.mkdir()
            for index, frame in enumerate(pair):
                assert cv2.imwrite(str(folder / f'{index}.png'), frame)
            source = str(folder)
        actual = backend(source, thread_count=1)
        assert actual.dtype == np.float32 and np.any(actual != np.rint(actual))


@pytest.mark.parametrize('method', ['openfocus_a', 'openfocus_b', 'openfocus_c',
                                    'guided_filter', 'gfgfgf', 'dct', 'dtcwt'])
def test_direct_stable_fusion_validates_minimum_stack(method):
    from locales import trans

    backend = _direct_classical_backend(method)
    with pytest.raises(ValueError) as rejected:
        backend([np.zeros((16, 16, 3), np.uint8)], thread_count=1)
    assert str(rejected.value) == trans.get('msg_render_need_images_text')


@pytest.mark.parametrize('grayscale', [False, True])
def test_v2_mapped_source_sampling_crosses_row_strip_boundary(grayscale):
    from fusion_methods.stackmff_v2 import _sample

    rng = np.random.default_rng(78)
    shape = (257, 17) if grayscale else (257, 17, 3)
    frames = [rng.uniform(0, 255, shape).astype(np.float32) for _ in range(3)]
    index = rng.integers(0, len(frames), shape[:2], dtype=np.int64)
    expected = np.empty(shape, np.float32)
    for layer, frame in enumerate(frames):
        expected[index == layer] = frame[index == layer]
    actual = _sample(frames, index)
    assert isinstance(actual, np.memmap)
    np.testing.assert_array_equal(actual, expected)


def test_v2_uint8_sampling_rounds_in_float32_domain():
    from fusion_methods.stackmff_v2 import _sample

    frames = [np.zeros((1, 2), np.uint8),
              np.array([[np.nextafter(126.5, 127), np.nextafter(129.5, 129)]])]
    result = _sample(frames, np.ones((1, 2), np.int64), dtype=np.uint8, round_uint8=True)
    np.testing.assert_array_equal(result, np.array([[126, 130]], np.uint8))


def test_neural_source_normalization_preserves_mixed_stack_precision():
    from fusion_methods.neural_common import normalized_frames

    rng = np.random.default_rng(42)
    frames = [rng.integers(0, 256, (129, 17, 3), np.uint8),
              rng.integers(0, 65536, (129, 17, 3), np.uint16),
              rng.uniform(0, 255, (129, 17, 3)).astype(np.float32)]
    expected, _ = normalize_fuse_input(frames)
    actual = normalized_frames(frames)
    for mapped, reference in zip(actual, expected):
        np.testing.assert_array_equal(mapped, reference)
    assert actual[2] is frames[2]


@pytest.mark.parametrize('method', ['guided_filter', 'gfgfgf'])
@pytest.mark.parametrize('source_kind', ['uint8', 'mixed', 'gray16'])
@pytest.mark.parametrize('match_exposure', [False, True])
def test_upscaled_tiling_matches_resize_after_normalization_and_exposure(method, source_kind, match_exposure):
    from fusion_methods.dct import _ensure_color_image

    rng = np.random.default_rng(522)
    frames = [rng.integers(20, 200, (33, 47, 3), np.uint8) for _ in range(2)]
    if source_kind == 'mixed':
        frames[1] = frames[1].astype(np.uint16) * 256 + 5
    elif source_kind == 'gray16':
        frames = [frame[:, :, 0].astype(np.uint16) * 256 + 5 for frame in frames]
    prepared, _ = normalize_fuse_input(frames)
    if match_exposure:
        prepared = [apply_exposure_gain(frame, gain) for frame, gain in zip(prepared, exposure_gains(prepared))]
    size = (2052, 129)
    resized = [cv2.resize(_ensure_color_image(frame), size) for frame in prepared]
    options = dict(algorithm=method, use_gpu=False, tile_block_size=256,
                   tile_overlap=32, fusion_parameters={'kernel_size': 5}, base_frame='none')
    expected = MultiFocusFusion(**options, exposure_match=False).fuse(resized, thread_count=1)
    actual = MultiFocusFusion(**options, exposure_match=match_exposure).fuse(frames, img_resize=size, thread_count=1)
    assert actual.shape == (size[1], size[0], 3)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('method', ['stackmff', 'stackmffv2', 'stackmffv3'])
def test_resized_neural_tiles_apply_normalized_exposure_once(method):
    pytest.importorskip('onnxruntime')
    rng = np.random.default_rng(824)
    frames = [rng.integers(20, 200, (33, 47, 3), np.uint8) for _ in range(2)]
    frames[1] = frames[1].astype(np.uint16) * 256 + 5
    normalized, _ = normalize_fuse_input(frames)
    prepared = [apply_exposure_gain(frame, gain) for frame, gain in zip(normalized, exposure_gains(normalized))]
    size = (96, 97)
    resized = [cv2.resize(frame, size) for frame in prepared]
    options = dict(algorithm=method, tile_threshold=16, tile_block_size=64, tile_overlap=16)
    expected = MultiFocusFusion(**options, exposure_match=False).fuse(resized, thread_count=1)
    actual = MultiFocusFusion(**options, exposure_match=True).fuse(frames, img_resize=size, thread_count=1)
    assert actual.shape[:2] == (size[1], size[0])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('method', ['guided_filter', 'dct', 'gfgfgf'])
@pytest.mark.parametrize('source_kind', ['gray', 'bgra'])
@pytest.mark.parametrize('tiled', [False, True])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_base_correction_matches_backend_color_promotion(method, source_kind, tiled, dtype):
    rng = np.random.default_rng(916)
    gray = [rng.integers(10, 220, (24, 32), np.uint8) for _ in range(2)]
    if dtype == np.uint16:
        gray = [frame.astype(np.uint16) * 251 + 19 for frame in gray]
    bgr = [cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) for frame in gray]
    frames = gray if source_kind == 'gray' else [cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA) for frame in bgr]
    options = dict(algorithm=method, exposure_match=False, base_frame='first',
                   tile_enabled=tiled, tile_threshold=8, tile_block_size=16, tile_overlap=4)
    actual = MultiFocusFusion(**options).fuse(frames, thread_count=1)
    assert actual.shape == (24, 32, 3)
    np.testing.assert_array_equal(actual, MultiFocusFusion(**options).fuse(bgr, thread_count=1))


@pytest.mark.parametrize('method', ['guided_filter', 'openfocus_a'])
@pytest.mark.parametrize('tiled', [False, True])
@pytest.mark.parametrize('base_frame', ['first', 'last'])
def test_resized_base_correction_anchors_selected_reference(method, tiled, base_frame):
    rng = np.random.default_rng(726)
    frames = [rng.uniform(20, 80, (32, 40, 3)).astype(np.float32),
              rng.uniform(120, 200, (32, 40, 3)).astype(np.float32)]
    size = (24, 20)
    options = dict(algorithm=method, exposure_match=False, tile_enabled=tiled,
                   tile_threshold=8, tile_block_size=16, tile_overlap=4)
    uncorrected = MultiFocusFusion(**options).fuse(frames, img_resize=size, thread_count=1)
    reference = cv2.resize(frames[0 if base_frame == 'first' else -1], size,
                           interpolation=(cv2.INTER_AREA if method == 'openfocus_a' else cv2.INTER_LINEAR))
    sigma = MultiFocusFusion.BASE_CORRECTION_SIGMA
    expected = np.clip(uncorrected + (cv2.GaussianBlur(reference, (0, 0), sigma)
                                      - cv2.GaussianBlur(uncorrected, (0, 0), sigma)), 0, 255)
    actual = MultiFocusFusion(**options, base_frame=base_frame).fuse(frames, img_resize=size, thread_count=1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)


@pytest.mark.parametrize('stage_tiles', [False, True])
def test_area_resize_extension_keeps_reference_pixels(monkeypatch, stage_tiles):
    monkeypatch.setattr(algorithms, '_FUSION', dict(algorithms._FUSION))
    algorithms.register_fusion(replace(
        algorithms.get_fusion('openfocus_a'), id='area_extension',
        tile_decider=None, resize_interpolation='area'))
    rng = np.random.default_rng(3196)
    frames = [rng.uniform(low, high, (35, 43, 3)).astype(np.float32) for low, high in ((20, 80), (120, 200))]
    size = (21, 17)
    resized = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames]
    options = dict(exposure_match=False, tile_enabled=False, base_frame='first')
    expected = MultiFocusFusion('openfocus_a', **options).fuse(resized, thread_count=1)
    fusion = MultiFocusFusion('area_extension', **options)
    if stage_tiles:
        staged = fusion._resize_tile_sources(frames, size, None)
        for result, reference in zip(staged, resized):
            np.testing.assert_array_equal(result, reference)
        actual = fusion.fuse(staged, thread_count=1)
    else:
        actual = fusion.fuse(frames, img_resize=size, thread_count=1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)


def test_all_ten_methods_keep_independent_results_when_switching():
    """Exercise real runners/checkpoints and their caches on three focal planes."""
    pytest.importorskip('onnxruntime')
    pytest.importorskip('dtcwt')
    rng = np.random.default_rng(177)
    h, w = 192, 256
    texture = rng.integers(20, 230, (h, w, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(texture, (0, 0), 3)
    x = np.indices((h, w))[1]
    frames = [np.where(mask[:, :, None], texture, blurred)
              for mask in (x < w // 3, (x >= w // 3) & (x < 2 * w // 3), x >= 2 * w // 3)]
    methods = tuple(spec.id for spec in algorithms.fusion_algorithms())
    options = dict(use_gpu=False, tile_enabled=False, exposure_match=False,
                   base_frame='none', sort_mode='off')
    expected = {method: MultiFocusFusion(method, **options).fuse(frames, thread_count=1).copy()
                for method in methods}
    for index, method in enumerate(methods):
        for other in methods[index + 1:]:
            assert not np.array_equal(expected[method], expected[other]), (method, other)
    fusion = MultiFocusFusion(methods[0], **options)
    for method in reversed(methods):
        fusion.set_algorithm(method)
        np.testing.assert_array_equal(fusion.fuse(frames, thread_count=1), expected[method], err_msg=method)



def test_gff_band_roi_matches_global_roi_bit_exact(monkeypatch) -> None:
    """Per-band x ROI tightening stays bit-exact against single-band global ROI."""
    from fusion_methods import gff as gmod

    h, w = 128, 576
    rng = np.random.default_rng(451)
    f0 = np.full((h, w, 3), 40, np.uint8)
    f0[:, :192, :] = rng.integers(0, 255, (h, 192, 3), np.uint8)
    f1 = np.full((h, w, 3), 60, np.uint8)
    f1[:40, :, :] = rng.integers(0, 255, (40, w, 3), np.uint8)
    f2 = np.full((h, w, 3), 80, np.uint8)
    f2[:, 384:, :] = rng.integers(0, 255, (h, 192, 3), np.uint8)
    frames = [f0, f1, f2]
    monkeypatch.setattr(gmod, "_SALIENCY_BAND_H", 64)
    band_out = np.asarray(gmod.gff_impl(frames, None, kernel_size=31, thread_count=2, use_gpu=False))

    monkeypatch.setattr(gmod, "_SALIENCY_BAND_H", 10_000)
    monkeypatch.setattr(gmod, "_band_x_span", lambda _active, ax0, ax1, *_args: (ax0, ax1))
    ref_out = np.asarray(gmod.gff_impl(frames, None, kernel_size=31, thread_count=2, use_gpu=False))
    assert np.array_equal(band_out, ref_out)


def test_gff_saliency_downsample_gate(monkeypatch) -> None:
    """Half-resolution saliency engages only at >= 16 MP and preserves output quality."""
    from fusion_methods import gff as gmod

    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w]
    base = (80 + 60 * np.sin(xx / 17.0) * np.cos(yy / 23.0))
    base = np.clip(base, 0, 255).astype(np.uint8)
    frames = []
    for shift in (0, 11, 22):
        frame = np.zeros((h, w, 3), np.uint8)
        for c in range(3):
            frame[:, :, c] = np.roll(base, shift, axis=1)
        frames.append(frame)
    full = np.asarray(gmod.gff_impl(frames, None, kernel_size=31, thread_count=2, use_gpu=False))
    assert full.shape == (h, w, 3) and full.dtype == np.uint8

    monkeypatch.setattr(gmod, "_SALIENCY_DOWNSAMPLE_MIN_PIXELS", 1, raising=False)
    half = np.asarray(gmod.gff_impl(frames, None, kernel_size=31, thread_count=2, use_gpu=False))
    assert half.shape == (h, w, 3) and half.dtype == np.uint8
    assert float(np.abs(half.astype(np.int32) - full.astype(np.int32)).mean()) < 3.0
