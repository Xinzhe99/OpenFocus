"""Parity, resampling, pyramid SIMD, depth kernels, and wide-alignment contract tests."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import pytest
import tifffile

from core import openfocus_alignment as alignment
from core import resource_policy, source_frames
from core.registration import ImageRegistration, RegistrationCancelled, alignment_report, apply_alignment_plan
from fusion_methods import _openfocus_pyramid as pyr
from fusion_methods import _openfocus_resample as resample
from fusion_methods._depth_kernel import _pack_rows_T, _unpack_rows_T, axis_block
from fusion_methods._openfocus_axes import _axis_plan, half_gray_axes
from fusion_methods._openfocus_resample import _fma_f32, _repeated_columns, half_gray
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_depth import _filter
from utils import align_cache
from utils.image_utils import quantize_fuse_output

_FIXTURES = Path(__file__).parent / "fixtures"
_EVEN_REF = np.array([0.019027505, 0.318410337, 0.559359729, 0.103202470, 0], dtype=np.float32)
_ODD_REF = _EVEN_REF[::-1].copy()
_DOWN_REF = np.array([0.125, 0.375, 0.375, 0.125], dtype=np.float32)


@pytest.fixture
def resources(monkeypatch):
    from core import multi_focus_fusion
    snap = resource_policy.ResourceSnapshot(
        available_ram=4 * 1024**3, total_ram=8 * 1024**3, physical_cores=4, logical_cpus=8, cpu_limit=4, physical_cores_known=True,
    )
    monkeypatch.setattr(resource_policy, "probe_resources", lambda *a, **k: snap)
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: 512 * 1024**2)
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache(0))
    return snap


def _image(size: int = 96, dtype=np.uint16):
    return np.random.default_rng(4182).integers(0, 65536, (size, size), dtype=np.uint16).astype(dtype)


def _transform(image, f8):
    fp = alignment.SourceFingerprint(image.shape, image.dtype.str, hashlib.sha256(image.tobytes()).hexdigest())
    return alignment.AlignmentTransform(0, tuple(f8), tuple(f8), fp, 0)


@pytest.fixture
def cached_plan(tmp_path):
    filenames = ["one.tif", "two.tif"]
    image = _image(32)
    for name in filenames:
        assert cv2.imwrite(str(tmp_path / name), image)
    sources = source_frames.scratch_source_headers([str(tmp_path / n) for n in filenames])
    plan = alignment.estimate_alignment_plan(sources, max_shift_ratio=0)
    identity = {"effective_params": {"max_shift_ratio": 0, "rotation": 0, "magnification": 3, "failure_policy": "fail", "reference_frame": 1}, "source_revision": 1}
    align_cache.save_alignment_plan(str(tmp_path), filenames, plan, sources, identity=identity)
    return str(tmp_path), filenames, sources, plan, identity


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (5, 4), (4, 5), (5, 5), (65, 67)])
def test_a_identity_uses_the_source_depth_exit(dtype, shape):
    values = np.arange(np.prod(shape) * 3, dtype=np.uint32).reshape(shape + (3,))
    frame = (values * 13 % (256 if dtype == np.uint8 else 65536)).astype(dtype)
    np.testing.assert_array_equal(quantize_fuse_output(openfocus_a_impl([frame, frame.copy()], thread_count=1), dtype == np.uint16), frame)


def test_a_smoothing_float_mixed_and_mapped_accumulators(monkeypatch):
    from fusion_methods import openfocus_a
    from fusion_methods.openfocus_ab import _check_cancel

    pattern = np.where((np.indices((65, 67)) // 2).sum(axis=0) % 2, 200, 20).astype(np.uint8)
    for sm in (0, 1, 5, 20):
        np.testing.assert_array_equal(openfocus_a_impl([np.full(pattern.shape, 80, np.uint8), pattern], kernel_size=17, blend_smoothing=sm, thread_count=1), pattern)

    for ch in (1, 3):
        shape = (33, 35) if ch == 1 else (33, 35, ch)
        floats = [np.random.default_rng(978).uniform(0, 255, shape).astype(np.float32) for _ in range(3)]
        ints = [np.rint(f * np.float32(257)).astype(np.uint16) for f in floats]
        # The float32 stack keeps unquantized pixels; the uint16 stack rounds
        # them onto the 1/257 code grid, so the two exits agree only up to
        # that quantization plus the induced response differences.
        np.testing.assert_allclose(openfocus_a_impl(floats, thread_count=1),
                                   openfocus_a_impl(ints, thread_count=1), atol=0.25, rtol=0)

    pat33 = np.where((np.indices((33, 35)) // 2).sum(axis=0) % 2, 200, 20).astype(np.uint8)
    np.testing.assert_array_equal(quantize_fuse_output(openfocus_a_impl([np.full(pat33.shape, 10000, np.uint16), pat33], thread_count=1), True), pat33.astype(np.uint16) * 257)

    frames = [np.clip(30000 + np.random.default_rng(422).integers(-600, 601, (97, 103, 3)), 0, 65535).astype(np.uint16) for _ in range(4)]
    expected = openfocus_a.openfocus_a_impl(frames, thread_count=1)
    monkeypatch.setattr(openfocus_a, "_BACKGROUND_RAM_LIMIT_BYTES", 0)
    np.testing.assert_array_equal(openfocus_a.openfocus_a_impl(frames, thread_count=1), expected)

    for s in ((5, 4), (4, 5), (5, 5)):
        vals = np.arange(np.prod(s), dtype=np.int32).reshape(s) * 937
        pad = np.pad(vals, ((0, s[0] % 2), (0, s[1] % 2)), mode="edge")
        np.testing.assert_array_equal(openfocus_a._down2(vals, None, _check_cancel), (pad[0::2, 0::2] + pad[0::2, 1::2] + pad[1::2, 0::2] + pad[1::2, 1::2]) >> 2)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_a_reduces_flat_background_noise_and_preserves_focused_texture(dtype):
    rng, shape, scale = np.random.default_rng(421), (192, 192), (1 if dtype == np.uint8 else 256)
    base = 120 * scale
    frames = [np.clip(base + rng.integers(-3, 4, shape) * scale, 0, np.iinfo(dtype).max).astype(dtype) for _ in range(8)]
    pattern = np.where((np.indices((48, 48)) // 2).sum(axis=0) % 2, 210 * scale, 30 * scale).astype(dtype)
    for f in frames:
        f[72:120, 72:120] = base
    frames[3][72:120, 72:120] = pattern
    res = quantize_fuse_output(openfocus_a_impl(frames, thread_count=1), dtype == np.uint16)
    assert np.mean((res[:32, :32].astype(np.int64) - base) ** 2) < np.mean((frames[0][:32, :32].astype(np.int64) - base) ** 2) * 0.6
    np.testing.assert_array_equal(res[80:112, 80:112], pattern[8:40, 8:40])


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("focused_frames", [1, 2])
def test_a_keeps_low_contrast_detail_with_one_or_more_focused_frames(dtype, focused_frames):
    shape, scale = (129, 131), (1 if dtype == np.uint8 else 256)
    pattern = np.where((np.indices(shape) // 2).sum(axis=0) % 2, 124 * scale, 116 * scale).astype(dtype)
    frames = [np.full(shape, 120 * scale, dtype) for _ in range(8 - focused_frames)] + [pattern.copy() for _ in range(focused_frames)]
    np.testing.assert_array_equal(quantize_fuse_output(openfocus_a_impl(frames, thread_count=1), dtype == np.uint16), pattern)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(1, 1), (1, 128), (2, 3), (2, 128), (20, 128), (128, 20), (64, 67), (128, 131), (256, 259), (512, 515)])
def test_c_identity_preserves_every_source_bit(dtype, shape):
    from fusion_methods.openfocus_bc import openfocus_c_impl
    frame = np.random.default_rng(2729).integers(0, np.iinfo(dtype).max + 1, shape + (3,), dtype=dtype)
    fused = quantize_fuse_output(openfocus_c_impl([frame, frame.copy(), frame.copy()], thread_count=1), dtype == np.uint16)
    if dtype == np.uint8:
        assert int(np.abs(fused.astype(np.int32) - frame.astype(np.int32)).max()) <= 1
    else:
        assert int(np.abs(fused.astype(np.int32) - frame.astype(np.int32)).max()) <= 12


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("smoothing", [0, None])
@pytest.mark.parametrize("shape", [(1, 128), (2, 128), (20, 128), (128, 20)])
def test_c_small_images_select_focused_detail_and_single_pixel(shape, dtype, smoothing):
    from fusion_methods.openfocus_bc import openfocus_c_impl
    rows, cols = np.indices(shape)
    horiz, mid, scale = shape[1] >= shape[0], max(shape) // 2, (1 if dtype == np.uint8 else 257)
    axis = cols if horiz else rows
    detail = np.where(axis % 2, 220 * scale, 40 * scale).astype(dtype)
    first = np.repeat(np.where(axis < mid, detail, 128 * scale).astype(dtype)[:, :, None], 3, axis=2)
    second = np.repeat(np.where(axis >= mid, detail, 128 * scale).astype(dtype)[:, :, None], 3, axis=2)
    pixels = quantize_fuse_output(openfocus_c_impl([first, second], blend_smoothing=smoothing, thread_count=1), dtype == np.uint16).astype(np.float32) / scale
    left, right = (pixels[:, 8:mid - 8], pixels[:, mid + 8:-8]) if horiz else (pixels[8:mid - 8, :], pixels[mid + 8:-8, :])
    assert np.std(left) > 25 and np.std(right) > 25

    if shape == (1, 128) and dtype == np.uint8:
        px_frames = [np.array([[v]], dtype=np.uint16) for v in (12345, 49153, 65535)]
        maps = []
        res = openfocus_c_impl(px_frames, blend_smoothing=smoothing, thread_count=1, focus_callback=lambda idx, sc: maps.append((idx, sc)))
        expected_mean = np.array([[int(round(sum((12345, 49153, 65535)) / 3.0))]], dtype=np.uint16)
        np.testing.assert_array_equal(quantize_fuse_output(res, True), expected_mean)
        (indices, scale_out), = maps
        np.testing.assert_array_equal(indices, np.zeros((1, 1), np.uint16))
        assert scale_out == len(px_frames) - 1


def _pyramid_axis(source, count, axis, expand):
    source = np.moveaxis(source, axis, 0)
    result = np.empty((count, *source.shape[1:]), np.float32)
    for i, row in enumerate(result):
        row.fill(0)
        if expand:
            total = np.float32(0)
            for k, w in enumerate(_ODD_REF if i % 2 else _EVEN_REF):
                idx = i // 2 + k - 2
                if 0 <= idx < source.shape[0]:
                    row += source[idx] * w
                    total += w
            row /= total
        else:
            for k, w in enumerate(_DOWN_REF):
                row += source[min(source.shape[0] - 1, max(0, 2 * i + k - 1))] * w
    return np.moveaxis(result, 0, axis)


@pytest.mark.parametrize("shape", [(1, 131, 1), (133, 1, 2), (263, 135, 3)])
def test_c_banded_pyramid_matches_full_separable_passes(shape):
    h, w, ch = shape
    fine = np.random.default_rng(481).random(shape, dtype=np.float32)
    coarse = np.empty(((h + 1) // 2, (w + 1) // 2, ch), np.float32)
    pyr._down(fine, coarse, lambda: None)
    np.testing.assert_array_equal(coarse, _pyramid_axis(_pyramid_axis(fine, coarse.shape[1], 1, False), coarse.shape[0], 0, False))
    exp = _pyramid_axis(_pyramid_axis(coarse, w, 1, True), h, 0, True)
    exp_detail = fine - exp
    strength = sum(np.abs(exp_detail[:, :, c]) for c in range(ch)) * np.float32(3 / ch)
    exp_w = np.minimum(np.float32(65535), strength * np.float32(21845)).astype(np.uint16)
    if h > 2:
        exp_w[[0, -1], :] = 0
    if w > 2:
        exp_w[:, [0, -1]] = 0
    detail, weights = fine.copy(), np.empty(fine.shape[:2], np.uint16)
    pyr._synthesize(coarse, detail, weights, lambda: None)
    np.testing.assert_array_equal(detail, exp_detail)
    np.testing.assert_array_equal(weights, exp_w)
    pyr._synthesize(coarse, detail, None, lambda: None)
    np.testing.assert_array_equal(detail, exp_detail + exp)


def test_native_depth_feather_and_fixture_parity():
    from core.algorithm_adapters import depth_openfocus_b
    from core.algorithms import resolve_fusion_parameters
    from fusion_methods._openfocus_resample import expand_depth
    from fusion_methods.openfocus_bc import openfocus_b_impl
    from fusion_methods.openfocus_depth import depth_map

    with np.load(_FIXTURES / "openfocus_native_s1_zones_depth.npz", allow_pickle=False) as data:
        frames, expected_depth = list(data["frames"]), data["depth"]
    kw = dict(img_resize=None, kernel_size=45, smoothing=5.0, should_cancel=None, thread_count=1, return_codes=True)
    f0, f3 = depth_map(frames, feather=0, **kw).astype(np.int64), depth_map(frames, feather=3, **kw).astype(np.int64)
    step = 65535 // (len(frames) - 1)
    d0, d3 = np.abs(f0 - ((f0 + (step >> 1)) // step) * step), np.abs(f3 - ((f3 + (step >> 1)) // step) * step)
    assert np.any(d3 > d0) and np.all(d3 >= d0)

    const = np.full((24, 24), 127, dtype=np.uint8)
    c0 = depth_map([const, const], None, 17, 5.0, None, thread_count=1, return_codes=True, feather=0)
    c3 = depth_map([const, const], None, 17, 5.0, None, thread_count=1, return_codes=True, feather=3)
    np.testing.assert_array_equal(c0, c3)
    assert np.all(c0 == c0[0, 0])

    depth_b = depth_openfocus_b(frames, **resolve_fusion_parameters("openfocus_b", {"radius": 22, "smoothing": 5, "feather": 0}), thread_count=1)
    depth_half = depth_map(frames, None, 45, 5, None, thread_count=1, return_codes=True, half_resolution=True)
    np.testing.assert_array_equal(np.rint(depth_b * step).astype(np.uint16), depth_half)
    assert float(np.abs(depth_half.astype(np.int64) - expected_depth.astype(np.int64)).mean()) < 200.0
    assert float((np.abs(depth_half.astype(np.int64) - expected_depth.astype(np.int64)) < 500).mean()) > 0.95

    with np.load(_FIXTURES / "openfocus_native_s1_method_b.npz", allow_pickle=False) as data:
        diff = np.abs(openfocus_b_impl(frames, kernel_size=45, depth_smoothing=1.2, thread_count=1).astype(np.int16) - data["result"].astype(np.int16))
        assert float(diff.mean()) < 0.6 and int(diff.max()) <= 60

    with np.load(_FIXTURES / "openfocus_native_color_depth.npz", allow_pickle=False) as cdata:
        for dtype, key in [(np.uint8, "rgb8"), (np.uint16, "rgb16")]:
            rng = np.random.default_rng(9001)
            c_frames = [rng.integers(0, np.iinfo(dtype).max + 1, size=(512, 512, 3), dtype=dtype)
                        for _ in range(4)]
            got_1 = depth_map(c_frames, None, 17, 6, None, thread_count=1, return_codes=True, half_resolution=True)
            got_2 = depth_map(c_frames, None, 17, 6, None, thread_count=2, return_codes=True, half_resolution=True)
            np.testing.assert_array_equal(got_1, got_2)
            assert got_1.shape == cdata[key].shape and got_1.dtype == np.uint16

    with np.load(_FIXTURES / "openfocus_native_odd_depth_expand.npz", allow_pickle=False) as edata:
        exp_res = expand_depth(edata["source"], edata["result"].shape)
        assert exp_res.shape == edata["result"].shape and exp_res.dtype == np.uint16
        np.testing.assert_array_equal(exp_res, edata["result"])


@pytest.mark.parametrize("feather", [-1, 11, True, np.bool_(False), 3.0, 3.5, "3"])
def test_b_feather_rejects_invalid_values(feather):
    from fusion_methods.openfocus_bc import openfocus_b_impl
    from fusion_methods.openfocus_depth import depth_map
    with pytest.raises(ValueError, match="feather"):
        depth_map([], None, 17, 5.0, None, feather=feather)
    with pytest.raises(ValueError, match="feather"):
        openfocus_b_impl([], depth_override=np.zeros((1, 1)), feather=feather)


@pytest.mark.parametrize("call", [1, 3])
@pytest.mark.parametrize("edge,result_rows", [("top", slice(0, 6)), ("bottom", slice(2, 8))])
def test_half_gray_matches_expected_strips(call, edge, result_rows):
    with np.load(_FIXTURES / "openfocus_native_gray_half_strips.npz", allow_pickle=False) as fixture:
        source, expected = fixture[f"call{call}_src_{edge}"], fixture[f"call{call}_dst_{edge}"]
    result = half_gray(source)
    assert result.shape == (8, 256) and result.dtype == np.uint16
    np.testing.assert_array_equal(result[result_rows, :], expected)


def _per_pixel_resample_rows(source, output, v_idx, v_w, v_cnt, h_idx, h_w, h_cnt, start, stop, scratch):
    fma = resample._fma_f32_vec
    for y in range(start, stop):
        ly = y - start
        acc = np.zeros(source.shape[1], dtype=np.float32)
        for tap in range(int(v_cnt[y])):
            acc = fma(v_w[y, tap], source[v_idx[y, tap]], acc)
        scratch[ly] = acc
    width = output.shape[1]
    max_ht = int(h_cnt[:width].max()) if width else 0
    for y in range(start, stop):
        ly = y - start
        row = scratch[ly]
        acc = np.zeros(width, dtype=np.float32)
        for tap in range(max_ht):
            mask = tap < h_cnt[:width]
            if np.all(mask):
                acc = fma(h_w[:width, tap], row[h_idx[:width, tap]], acc)
            else:
                acc[mask] = fma(h_w[:width, tap][mask], row[h_idx[:width, tap][mask]], acc[mask])
        rounded = (acc + np.float32(0.5)).astype(np.float32)
        output[y] = np.where(
            rounded <= np.float32(0.0), 0,
            np.where(rounded >= np.float32(65535.0), 65535, rounded),
        ).astype(np.uint16)


def _per_pixel(*args):
    return _per_pixel_resample_rows(*args[:-1])


def _run_resample(kernel, source, axes, bands):
    v, h = axes
    output = np.full((v.indices.shape[0], h.indices.shape[0]), 7, dtype=np.uint16)
    scratches = []
    for start, stop in bands:
        scratch = np.full((stop - start + 1, source.shape[1]), np.nan, dtype=np.float32)
        kernel(source, output, v.indices, v.weights, v.counts, h.indices, h.weights, h.counts, start, stop, scratch, scratch[-1])
        scratches.append(scratch[:-1])
    return output, np.concatenate(scratches)


@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (2, 2), (3, 7), (7, 3), (9, 13), (64, 33), (131, 257)])
def test_resample_rows_match_per_pixel_kernel(shape):
    v, h = half_gray_axes(*shape)
    plans = {
        "half": (v, h),
        "expand x2": (_axis_plan(shape[0], 2 * shape[0], linear=True), _axis_plan(shape[1], 2 * shape[1], linear=True)),
        "expand odd": (_axis_plan(shape[0], 2 * shape[0] + 1, linear=True), _axis_plan(shape[1], 3 * shape[1] - 1, linear=True)),
        "same size": (_axis_plan(shape[0], shape[0], linear=True), _axis_plan(shape[1], shape[1], linear=True)),
        "linear half": (_axis_plan(shape[0], max(1, shape[0] // 2), linear=True), _axis_plan(shape[1], max(1, shape[1] // 2), linear=True)),
        "seven taps": (v, h._replace(indices=np.ascontiguousarray(h.indices[:, :7]), weights=np.ascontiguousarray(h.weights[:, :7]), counts=np.minimum(h.counts, 7))),
    }
    mid = h.indices.shape[0] // 2
    for name, fn in [
        ("next_w", lambda i, w, c: w.__setitem__((mid, 3), np.nextafter(w[mid, 3], np.float32(2)))),
        ("swap", lambda i, w, c: i[mid, [2, 3]].__setitem__(slice(None), i[mid, [3, 2]].copy())),
        ("drop", lambda i, w, c: c.__setitem__(mid, max(1, c[mid] - 1))),
        ("shift", lambda i, w, c: i.__setitem__(slice(mid, None), np.maximum(i[mid:] - 1, 0))),
    ]:
        idx, wt, cnt = h.indices.copy(), h.weights.copy(), h.counts.copy()
        fn(idx, wt, cnt)
        plans[name] = (v, h._replace(indices=idx, weights=wt, counts=cnt))

    rng = np.random.default_rng(shape[0] * 7919 + shape[1])
    noise = rng.integers(0, 65536, shape, dtype=np.uint16)
    noise.flat[::5], noise.flat[1::7] = 65535, 0
    wide = rng.integers(0, 65536, (2 * shape[0], 3 * shape[1]), dtype=np.uint16)
    sources = {"noise": noise, "zeros": np.zeros(shape, np.uint16), "max": np.full(shape, 65535, np.uint16), "F": np.asfortranarray(noise), "strided": wide[::2, 1::3]}

    for plan_name, axes in plans.items():
        height = axes[0].indices.shape[0]
        edges = [0, *sorted({1, height // 3, height // 2 + 1} & set(range(1, height))), height]
        for bands in ([(0, height)], list(zip(edges[:-1], edges[1:]))):
            for src_name, src in sources.items():
                exp_out, exp_sc = _run_resample(_per_pixel, src, axes, bands)
                out, sc = _run_resample(resample._resample_rows, src, axes, bands)
                np.testing.assert_array_equal(out, exp_out, err_msg=f"{plan_name} {src_name} {bands}")
                np.testing.assert_array_equal(sc.view(np.uint32), exp_sc.view(np.uint32), err_msg=f"{plan_name} {src_name} {bands}")


def test_resample_column_runs_and_b_fusion_parity(resources, monkeypatch):
    from fusion_methods.openfocus_bc import openfocus_b_impl

    for length, run in [(3912, (2, 1954)), (3913, (2, 1955)), (16, (2, 6))]:
        plan = _axis_plan(length, length // 2)
        assert _repeated_columns(plan.indices, plan.weights, plan.counts) == run
        full = np.flatnonzero(plan.counts == plan.indices.shape[1])
        assert run == (full[0], full[-1] + 1) and full.size == run[1] - run[0]
    for src, dst, lin in [(1956, 3912, True), (1956, 3913, True), (300, 300, True), (1, 1, True), (7, 3, False), (1, 1, False)]:
        p = _axis_plan(src, dst, linear=lin)
        first, last = _repeated_columns(p.indices, p.weights, p.counts)
        assert last - first <= 1

    for dtype in (np.uint8, np.uint16):
        frames = [np.random.default_rng(1118).integers(0, np.iinfo(dtype).max + 1, (547, 515, 3), dtype=dtype) for _ in range(3)]
        res = openfocus_b_impl(frames, img_resize=(273, 257), thread_count=4, use_gpu=False)
        calls = []
        per_pixel = lambda *a: (calls.append(threading.get_ident()), _per_pixel(*a))[1]
        per_pixel.signatures = getattr(_per_pixel_resample_rows, "signatures", ())
        with monkeypatch.context() as patch:
            patch.setattr(resample, "_resample_rows", per_pixel)
            np.testing.assert_array_equal(res, openfocus_b_impl(frames, img_resize=(273, 257), thread_count=4, use_gpu=False))
        assert len(calls) >= 6 and len(set(calls)) > 1


def _ref_down(fine: np.ndarray) -> np.ndarray:
    h, w, ch = fine.shape
    ch_h, ch_w = (h + 1) // 2, (w + 1) // 2
    horiz = np.empty((h, ch_w, ch), dtype=np.float32)
    for y in range(h):
        for x in range(ch_w):
            for c in range(ch):
                v = np.float32(0)
                for k in range(4):
                    v = np.float32(v + np.float32(fine[y, min(w - 1, max(0, 2 * x + k - 1)), c] * _DOWN_REF[k]))
                horiz[y, x, c] = v
    out = np.empty((ch_h, ch_w, ch), dtype=np.float32)
    for y in range(ch_h):
        for x in range(ch_w):
            for c in range(ch):
                v = np.float32(0)
                for k in range(4):
                    v = np.float32(v + np.float32(horiz[min(h - 1, max(0, 2 * y + k - 1)), x, c] * _DOWN_REF[k]))
                out[y, x, c] = v
    return out


def _ref_synth(coarse: np.ndarray, fine: np.ndarray, with_weight: bool):
    h, w, ch = fine.shape
    ch_h, ch_w, _ = coarse.shape
    horiz = np.empty((ch_h, w, ch), dtype=np.float32)
    for y in range(ch_h):
        for x in range(w):
            weights, left = (_ODD_REF if x % 2 else _EVEN_REF), x // 2 - 2
            first, last = max(0, -left), min(5, ch_w - left)
            total = np.float32(0)
            for k in range(first, last):
                total = np.float32(total + weights[k])
            for c in range(ch):
                val = np.float32(0)
                for k in range(first, last):
                    val = np.float32(val + np.float32(coarse[y, left + k, c] * weights[k]))
                horiz[y, x, c] = np.float32(val / total)
    target, weight = fine.copy(), (np.empty((h, w), dtype=np.uint16) if with_weight else None)
    for y in range(h):
        weights, top = (_ODD_REF if y % 2 else _EVEN_REF), y // 2 - 2
        first, last = max(0, -top), min(5, ch_h - top)
        total = np.float32(0)
        for k in range(first, last):
            total = np.float32(total + weights[k])
        for x in range(w):
            strength = np.float32(0)
            for c in range(ch):
                lo = np.float32(0)
                for k in range(first, last):
                    lo = np.float32(lo + np.float32(horiz[top + k, x, c] * weights[k]))
                lo = np.float32(lo / total)
                if not with_weight:
                    target[y, x, c] = np.float32(target[y, x, c] + lo)
                else:
                    v = np.float32(target[y, x, c] - lo)
                    target[y, x, c] = v
                    if c < 3:
                        strength = np.float32(strength + abs(v))
            if with_weight:
                if ch in (1, 2):
                    strength = np.float32(strength * np.float32(3 if ch == 1 else 1.5))
                weight[y, x] = 0 if ((h > 2 and y in (0, h - 1)) or (w > 2 and x in (0, w - 1))) else min(65535, int(np.float32(strength * np.float32(21845))))
    return target, weight


def _ref_axis_block(src, guide, first, output, acc, q, t, tm, tl, start, stop, left, right, backward):
    height, mask = src.shape[0], 0xFFFFFFFF
    for step in range(stop - start):
        y = stop - 1 - step if backward else start + step
        for x in range(left, right):
            col, val = x - left, int(src[y, x])
            if guide is None:
                inn = (val * 16 * t) & mask
                st = ((int(acc[col]) + 2048 + inn) & mask) >> 12
                if backward:
                    output[y, x] = (((st + 3) >> 4) + 1 + int(first[y, col])) >> 1 & 65535
                else:
                    first[y, col] = ((st + 4) >> 4) & 65535
                acc[col] = (st * q + inn) & mask
            else:
                strength = int(guide[y, x])
                amount = (((65536 - strength) * tl + strength * tm) & mask) >> 16
                prev = (int(first[height - 1, col]) if y == height - 1 else int(src[y + 1, x])) if backward else int(src[max(0, y - 1), x])
                st = (((4096 - 2 * amount) * int(acc[col]) + 2048 + (val + prev) * (amount << 4)) & mask) >> 12
                acc[col] = st
                if backward:
                    output[y, x] = (((st + 3) >> 4) + 1 + int(first[y, col])) >> 1 & 65535
                else:
                    first[y, col] = (st + 4) >> 4


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1), (2, 3), (3, 7), (7, 9), (17, 2), (17, 31), (63, 127), (128, 193)])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_pyramid_down_and_synthesize_bit_exact(shape, channels):
    h, w = shape
    fine = np.random.default_rng(h * 1009 + w * 37 + channels).random((h, w, channels), dtype=np.float32)
    coarse = np.empty(((h + 1) // 2, (w + 1) // 2, channels), dtype=np.float32)
    pyr._down(fine, coarse, lambda: None)
    np.testing.assert_array_equal(coarse.view(np.uint32), _ref_down(fine).view(np.uint32))
    det, w_act = fine.copy(), np.empty((h, w), dtype=np.uint16)
    pyr._synthesize(coarse, det, w_act, lambda: None)
    exp_det, exp_w = _ref_synth(coarse, fine, with_weight=True)
    np.testing.assert_array_equal(det.view(np.uint32), exp_det.view(np.uint32))
    np.testing.assert_array_equal(w_act, exp_w)
    recon = det.copy()
    pyr._synthesize(coarse, recon, None, lambda: None)
    np.testing.assert_array_equal(recon.view(np.uint32), _ref_synth(coarse, exp_det, with_weight=False)[0].view(np.uint32))


def test_pyramid_normalize_merge_output_pack_and_switching(tmp_path):
    from core.image_loader import ImageStackLoader
    from core.multi_focus_fusion import MultiFocusFusion

    rng = np.random.default_rng(2026)
    src_rev = rng.integers(0, 65536, (37, 53, 3), dtype=np.uint16)[:, :, ::-1]
    out_rev, factor = np.empty_like(src_rev, dtype=np.float32), np.float32(1.0 / 65535.0)
    pyr._normalize(src_rev, out_rev, factor, lambda: None)
    np.testing.assert_array_equal(out_rev.view(np.uint32), (src_rev.astype(np.float32) * factor).view(np.uint32))

    acc_a, best_a, win_a = np.zeros((37, 53, 3), np.float32), np.zeros((37, 53), np.uint16), np.zeros((37, 53), np.uint16)
    d0, d1 = rng.normal(0.0, 0.2, (37, 53, 3)).astype(np.float32), rng.normal(0.0, 0.2, (37, 53, 3)).astype(np.float32)
    w0, w1 = rng.integers(0, 65536, (37, 53), np.uint16), rng.integers(0, 65536, (37, 53), np.uint16)
    pyr._merge_rows(d0, w0, acc_a, best_a, True, 0, 37, win_a, 0)
    pyr._merge_rows(d1, w1, acc_a, best_a, False, 0, 37, win_a, 1)
    mask = w1 > w0
    np.testing.assert_array_equal(best_a, np.maximum(w0, w1))
    np.testing.assert_array_equal(win_a, mask.astype(np.uint16))
    np.testing.assert_array_equal(acc_a, np.where(mask[:, :, None], d1, d0))

    in_f, f1, f2 = rng.uniform(-0.1, 1.1, (37, 53, 3)).astype(np.float32), np.empty((37, 53, 3), np.float32), np.empty((37, 53, 3), np.float32)
    pyr._output_rows(in_f, f1, False, 0, 37)
    pyr._output_rows_flat(in_f.reshape(-1), f2.reshape(-1), False, 53 * 3, 0, 37)
    np.testing.assert_array_equal(f1.view(np.uint32), f2.view(np.uint32))

    orig = rng.integers(0, 65536, (100, 137), dtype=np.uint16)
    buf, out = np.empty((137, 33), dtype=np.uint16), np.zeros_like(orig)
    _pack_rows_T(orig, buf, 19, 52)
    np.testing.assert_array_equal(buf, orig[19:52, :].T)
    _unpack_rows_T(buf, out, 19, 52)
    np.testing.assert_array_equal(out[19:52, :], orig[19:52, :])

    paths = []
    for i in range(4):
        p = str(tmp_path / f"img_{i}.tif")
        tifffile.imwrite(p, np.random.default_rng(515 + i).integers(1000, 60000, (96, 128, 3), dtype=np.uint16), photometric="rgb")
        paths.append(p)
    ok, msg, frames, _ = ImageStackLoader().load_from_filepaths(paths)
    assert ok, msg
    run = lambda alg: hashlib.sha256(np.ascontiguousarray(MultiFocusFusion(algorithm=alg, use_gpu=False, tile_enabled=False, exposure_match=False).fuse(frames, thread_count=2)).view(np.uint8)).hexdigest()
    hc, hb, ha = run("openfocus_c"), run("openfocus_b"), run("openfocus_a")
    assert hb == run("openfocus_b") and hc == run("openfocus_c") and ha == run("openfocus_a")


def _ref_filter_axis(src, guide, main, low, count, axis):
    from fusion_methods.openfocus_depth import _weight
    s = np.asarray(src).T if axis else np.asarray(src)
    g = None if guide is None else (np.asarray(guide).T if axis else np.asarray(guide))
    h, w = s.shape
    cnt = max(1, min(int(count), h))
    out, first = np.empty((h, w), dtype=np.uint16), np.empty((h, w), dtype=np.uint16 if g is None else np.uint32)
    q, t = (_weight(main), (4096 - _weight(main)) >> 1) if g is None else (0, 0)
    tm, tl = (0, 0) if g is None else ((4096 - _weight(main)) >> 1, (4096 - _weight(low)) >> 1)
    init = (s[:cnt, :].sum(axis=0, dtype=np.uint64) << 4) // cnt
    acc = ((init * (t + q) if g is None else init) & 0xFFFFFFFF).astype(np.uint32)
    _ref_axis_block(s, g, first, out, acc, q, t, tm, tl, 0, h, 0, w, False)
    acc = first[-1, :].astype(np.uint32) << 4
    if g is None:
        acc *= t + q
    _ref_axis_block(s, g, first, out, acc, q, t, tm, tl, 0, h, 0, w, True)
    return out.T if axis else out


@pytest.mark.parametrize("guided", [False, True])
@pytest.mark.parametrize("backward", [False, True])
def test_axis_block_extremes_and_c_f_layout_parity(guided, backward):
    rng = np.random.default_rng(77 + 10 * int(guided) + int(backward))
    h, w = 41, 19
    src = rng.integers(0, 65536, (h, w), dtype=np.uint16)
    src[0, :], src[-1, :], src[5, :5] = 65535, 0, [0, 1, 32768, 65534, 65535]
    guide = rng.integers(0, 65536, (h, w), dtype=np.uint16) if guided else None
    fdtype = np.uint32 if guided else np.uint16
    fa = rng.integers(0, 65536, (h, w), dtype=fdtype)
    fr, oa, ob = fa.copy(), np.zeros_like(src), np.zeros_like(src)
    aa = rng.integers(0, 2**32, (w,), dtype=np.uint32)
    ar = aa.copy()
    axis_block(src, guide, fa, oa, aa, 3812, 142, 1890, 412, 0, h, 2, w - 3, backward)
    _ref_axis_block(src, guide, fr, ob, ar, 3812, 142, 1890, 412, 0, h, 2, w - 3, backward)
    np.testing.assert_array_equal(fa, fr)
    np.testing.assert_array_equal(oa, ob)
    np.testing.assert_array_equal(aa, ar)

    src_c = rng.integers(0, 65536, (53, 37), dtype=np.uint16)
    guide_c = rng.integers(0, 65536, (53, 37), dtype=np.uint16) if guided else None
    fc, ff = np.zeros((53, 37), dtype=fdtype), np.zeros((53, 37), dtype=fdtype)
    oc, of = np.zeros_like(src_c), np.zeros_like(src_c)
    ac = (src_c[0, :] << 4).astype(np.uint32)
    af = ac.copy()
    axis_block(src_c, guide_c, fc, oc, ac, 3812, 142, 1890, 412, 0, 53, 3, 33, backward)
    axis_block(np.asfortranarray(src_c), None if guide_c is None else np.asfortranarray(guide_c), ff, of, af, 3812, 142, 1890, 412, 0, 53, 3, 33, backward)
    np.testing.assert_array_equal(fc, ff)
    np.testing.assert_array_equal(oc, of)
    np.testing.assert_array_equal(ac, af)


@pytest.mark.parametrize("shape", [(97, 256), (73, 131)])
@pytest.mark.parametrize("guided", [False, True])
def test_depth_filter_bit_exact_on_power_of_two_odd_and_strided_views(shape, guided):
    from fusion_methods.openfocus_depth import _AXIS_BLOCK_ROWS
    h, w = shape
    rng = np.random.default_rng(910 + h * 17 + int(guided))
    src_b = rng.integers(0, 65536, (h, w * 2), dtype=np.uint16)
    g_b = rng.integers(0, 65536, (h, w * 2), dtype=np.uint16) if guided else None
    for src, guide in [(np.ascontiguousarray(src_b[:, :w]), None if g_b is None else np.ascontiguousarray(g_b[:, :w])),
                       (src_b[:, ::-2], None if g_b is None else g_b[:, ::-2])]:
        actual = _filter(src, 7.5, lambda: None, guide=guide, low=3.25 if guided else None, allocate=np.empty)
        ref = _ref_filter_axis(_ref_filter_axis(src, guide, 7.5, 3.25 if guided else 7.5, 7.5, 1), guide, 7.5, 3.25 if guided else 7.5, 7.5, 0)
        np.testing.assert_array_equal(actual, ref)
    assert _AXIS_BLOCK_ROWS == 2048


def _scalar_sample(image, u, v):
    h, w = image.shape
    u, v = np.float32(u), np.float32(v)
    invalid = u < 0 or u >= w or v < 0 or v >= h
    if u >= np.float32(w - 1):
        u = np.float32(w) - np.float32(1.0010000467300415)
    if v >= np.float32(h - 1):
        v = np.float32(h) - np.float32(1.0010000467300415)
    u, v = max(u, np.float32(0)), max(v, np.float32(0))
    x, y = int(u), int(v)
    fx, fy = int(np.float32(u - np.float32(x)) * np.float32(256)), int(np.float32(v - np.float32(y)) * np.float32(256))
    a, b = int(image[y, x]), int(image[y, min(x + 1, w - 1)])
    c, d = int(image[min(y + 1, h - 1), x]), int(image[min(y + 1, h - 1), min(x + 1, w - 1)])
    return 0 if invalid else (((a * (256 - fx) + b * fx) * (256 - fy) + (c * (256 - fx) + d * fx) * fy) >> 16)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels", [None, 1, 3, 4])
def test_wide_identity_is_borrowed_and_serializable(dtype, channels):
    from dataclasses import FrozenInstanceError
    image = _image(17, dtype)
    if channels:
        image = np.repeat(image[:, :, None], channels, axis=2)
        if channels == 4:
            image[:, :, 3] = np.iinfo(dtype).max
    plan = alignment.estimate_alignment_plan([image, image.copy()])
    restored = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored == plan and restored.processing_order == (0, 1)
    for t in restored.transforms:
        assert t.is_identity and alignment.apply_alignment(image, t) is image and alignment.alignment_valid_mask(t).all()
    with pytest.raises(FrozenInstanceError):
        restored.transforms[1].f8 = (0,) * 8


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("f8", [(0, 0, 6, 4, 0, 1, 1, 1), (0, 0, -6, -4, 0, 1, 1, 1), (0, 0, 1.25, -0.5, -6, 1, 1, 1), (0, 0, 2.75, 1.5, 0, 1 / 1.06, 1 / 1.06, 1)])
def test_similarity_warp_and_mask_match_independent_scalar_sampler(dtype, f8):
    plane = _image(19, dtype)
    image = np.stack([plane, np.flipud(plane), np.fliplr(plane)], axis=2)
    transform = _transform(image, f8)
    expected, valid = np.zeros_like(image), np.zeros(image.shape[:2], bool)
    tx, ty, cx, cy, rot, mx, my, _ = (np.float32(v) for v in f8)
    angle = np.float32(-rot) * np.float32(np.pi) / np.float32(180)
    sine, cosine = np.float32(np.sin(angle)), np.float32(np.cos(angle))
    for y in range(19):
        for x in range(19):
            dx, dy = np.float32(x) - cx, np.float32(y) - cy
            u = np.float32(np.float32(dx * (cosine / mx)) + np.float32(dy * (sine / my))) + tx
            v = np.float32(np.float32(dy * (cosine / my)) - np.float32(dx * (sine / mx))) + ty
            valid[y, x] = 0 <= u < 19 and 0 <= v < 19
            for ch in range(3):
                expected[y, x, ch] = _scalar_sample(image[:, :, ch], u, v)
    before = image.copy()
    np.testing.assert_array_equal(alignment.apply_alignment(image, transform), expected)
    np.testing.assert_array_equal(alignment.alignment_valid_mask(transform), valid)
    np.testing.assert_array_equal(image, before)
    left, top, right, bottom = transform.valid_bounds
    assert valid[top:bottom, left:right].all()


def test_wide_reduction_chains_zero_shift_and_version_rejection():
    payload = alignment.estimate_alignment_plan([_image(17), _image(17)]).to_dict()
    payload["version"] = 1
    with pytest.raises(ValueError, match="version"):
        alignment.AlignmentPlan.from_dict(payload)

    red = np.arange(35, dtype=np.uint16).reshape(5, 7) * 1817
    pad = np.pad(red.astype(np.uint32), ((0, 1), (0, 1)), mode="edge")
    np.testing.assert_array_equal(alignment.fast_downsize(red), (pad[::2, ::2] + pad[1::2, ::2] + pad[::2, 1::2] + pad[1::2, 1::2] + 2) >> 2)

    base = _image(160)
    plan = alignment.estimate_alignment_plan([np.roll(base, s, axis=1) for s in (0, 6, 12)], max_shift_ratio=0.2, magnification=0)
    np.testing.assert_allclose([t.f8[0] - t.f8[2] for t in plan.transforms], (0, 6, 12), atol=0.6, rtol=0)

    moved = np.roll(base, 6, axis=1)
    disabled = alignment.estimate_alignment_plan([base, moved], max_shift_ratio=0, rotation=0, magnification=0)
    assert disabled.transforms[1].is_identity and alignment.apply_alignment(moved, disabled.transforms[1]) is moved

    plan_ref = alignment.estimate_alignment_plan([np.roll(base, s, axis=1) for s in (-12, -6, 0, 6, 12)], reference_frame=3, max_shift_ratio=0.2, magnification=0)
    np.testing.assert_allclose([t.f8[0] - t.f8[2] for t in plan_ref.transforms], (-12, -6, 0, 6, 12), atol=0.6, rtol=0)
    assert plan_ref.reference_index == 2 and [t.source_index for t in plan_ref.transforms] == list(range(5))


@pytest.mark.parametrize("angle,scale,rotation,magnification", [(0.0, 1.025, 0.0, 5.0), (2.0, 1.0, 4.0, 0.0)])
def test_zero_shift_allows_centered_rotation_and_magnification(angle, scale, rotation, magnification):
    base = cv2.GaussianBlur(np.random.default_rng(442).integers(0, 256, (256, 256), dtype=np.uint8), (0, 0), 1.2)
    center = (127.5, 127.5)
    moved = cv2.warpAffine(base, cv2.getRotationMatrix2D(center, angle, scale), (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    transform = alignment.estimate_alignment_plan([base, moved], max_shift_ratio=0, rotation=rotation, magnification=magnification).transforms[1]
    np.testing.assert_allclose(transform.inverse_matrix @ [*center, 1], [*center, 1], atol=1e-4)
    aligned = alignment.apply_alignment(moved, transform)
    target = base[16:-16, 16:-16].astype(np.float32)
    assert np.abs(target - aligned[16:-16, 16:-16]).mean() < np.abs(target - moved[16:-16, 16:-16]).mean() * 0.3


@pytest.mark.parametrize("count,reference,ends", [(21, 0, (20,)), (41, 20, (0, 40))])
def test_alignment_tracks_cumulative_magnification_across_stack(count, reference, ends):
    base = cv2.GaussianBlur(cv2.resize(np.random.default_rng(101).integers(0, 256, (56, 64), dtype=np.uint8), (256, 224), interpolation=cv2.INTER_CUBIC), (0, 0), 0.6)
    frames = [cv2.warpAffine(base, cv2.getRotationMatrix2D((127.5, 111.5), 0, 1.0 + i * 0.004), (256, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for i in range(count)]
    aligned = ImageRegistration("openfocus", parameters={"max_shift_ratio": 0.03, "magnification": 5.0, "rotation": 0.0, "reference_frame": reference + 1, "failure_policy": "fail"}).process(frames, thread_count=1)
    for idx in ends:
        assert np.abs(aligned[reference].astype(np.int16) - aligned[idx].astype(np.int16)).mean() < np.abs(frames[reference].astype(np.int16) - frames[idx].astype(np.int16)).mean() * 0.65


@pytest.mark.parametrize("policy", ["continue", "fail"])
def test_real_estimation_failure_respects_policy_and_reports(policy, tmp_path):
    images = [np.full((1, 8), v, np.uint16) for v in (1000, 2000)]
    report, dest = [], tmp_path / "aligned"
    token = alignment_report.set(report)
    try:
        engine = ImageRegistration("openfocus", parameters={"failure_policy": policy})
        if policy == "fail":
            with pytest.raises(alignment.AlignmentEstimationError, match="frame 2"):
                engine.process(images, output_path=str(dest))
            assert report[-1]["status"] == "failed" and report[-1]["frame_index"] == 1 and not dest.exists()
        else:
            result = engine.process(images)
            assert report[-1]["status"] == "fallback" and "at least two pixels" in report[-1]["reason"]
            np.testing.assert_array_equal(result[1], images[1])
    finally:
        alignment_report.reset(token)


def test_deferred_crop_center_exclusion_and_c_fusion(monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    image = _image(32)
    sources = [image, image.copy()]
    monkeypatch.setattr(source_frames, "materialize_frames", lambda *a, **k: pytest.fail("Unexpected eager materialization"))
    engine = ImageRegistration("openfocus", defer_warps=True)
    result = engine.process(sources)
    assert engine.alignment_plan is not None
    for s, f in zip(sources, result):
        assert isinstance(f, source_frames.ProcessedFrame) and f.source is s and f.full_resolution() is s
        assert source_frames.frame_resolution_bytes(f) >= alignment.alignment_resolution_bytes(s)
    assert all(isinstance(f, np.ndarray) for f in ImageRegistration("openfocus").process(sources))

    edge_img = np.full((32, 32), 1000, np.uint16)
    id_plan = alignment.estimate_alignment_plan([edge_img, edge_img.copy()])
    shifted = replace(_transform(edge_img, (0, 0, 20, 0, 0, 1, 1, 1)), source_index=1)
    assert shifted.valid_bounds == (20, 0, 32, 32)
    cropped_res = apply_alignment_plan([edge_img, edge_img.copy()], replace(id_plan, transforms=(id_plan.transforms[0], shifted)))
    assert all(f.shape == (32, 12) and np.all(f) for f in cropped_res)

    c_img = np.full((64, 64, 3), 18000, np.uint16)
    c_img[24:40, 24:40] = 0
    c_src = [c_img, c_img.copy()]
    c_id = alignment.estimate_alignment_plan(c_src)
    c_shift = replace(_transform(c_img, (0, 0, 6, 4, 0, 1, 1, 1)), source_index=1)
    aligned = apply_alignment_plan(c_src, replace(c_id, transforms=(c_id.transforms[0], c_shift)), defer_warps=True)
    fusion = MultiFocusFusion(algorithm="openfocus_c", tile_enabled=False)
    exp_in = [c_img[4:, 6:], alignment.apply_alignment(c_img, c_shift)[4:, 6:]]
    res_c = fusion.fuse(aligned, thread_count=1)
    assert res_c.shape == (60, 58, 3) and all(np.any(f == 0) for f in exp_in)
    np.testing.assert_array_equal(res_c, fusion.fuse(exp_in, thread_count=1))


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("f8", [(0, 0, 6, 4, 0, 1, 1, 1), (0, 0, -2.25, 1.5, 5, 1.02, 1.02, 1)])
def test_common_crop_is_applied_for_fresh_and_cached_plans(deferred, grouped, f8):
    from core.registration import grouped_crop_offsets
    image = np.full((32, 32), 12000, np.uint16)
    image[13:19, 13:19] = 0
    sources = [image, image.copy()]
    identity = alignment.estimate_alignment_plan(sources)
    shifted = replace(_transform(image, f8), source_index=1)
    plan = replace(identity, transforms=(identity.transforms[0], shifted))
    cached = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    left, top, right, bottom = shifted.valid_bounds
    if f8[4] == 0:
        assert (left, top, right, bottom) == (6, 4, 32, 32)
    assert alignment.alignment_valid_mask(shifted)[top:bottom, left:right].all() and not alignment.alignment_valid_mask(shifted).all()
    expected = [image[top:bottom, left:right], alignment.apply_alignment(image, shifted)[top:bottom, left:right]]
    assert all(np.any(f == 0) for f in expected)
    for cand in (plan, cached):
        crops = []
        token = grouped_crop_offsets.set(crops if grouped else None)
        try:
            res = apply_alignment_plan(sources, cand, defer_warps=deferred)
        finally:
            grouped_crop_offsets.reset(token)
        assert crops == ([(left, top, right, bottom)] if grouped else [])
        for actual, px in zip(res, expected):
            np.testing.assert_array_equal(source_frames.resolve_frame(actual), px)


def test_wide_cancel_admission_and_plan_cache_guards(cached_plan, monkeypatch):
    folder, names, sources, plan, identity = cached_plan
    image, stopped = _image(), [False]
    orig_score, orig_sample = alignment._score_chunk, alignment._bilinear_points
    with monkeypatch.context() as patch:
        patch.setattr(alignment, "_score_chunk", lambda *a: (r := orig_score(*a), stopped.__setitem__(0, True), r)[2])
        with pytest.raises(RegistrationCancelled):
            alignment.align_pair_wide(image, np.roll(image, 4, axis=0), should_cancel=lambda: stopped[0])
        stopped[0] = False
        patch.setattr(alignment, "_bilinear_points", lambda *a: (r := orig_sample(*a), stopped.__setitem__(0, True), r)[2])
        with pytest.raises(RegistrationCancelled):
            alignment.apply_alignment(image, _transform(image, (0, 0, 2, 1, 0, 1, 1, 1)), should_cancel=lambda: stopped[0])

    small, admitted, orig_res = _image(32), [], alignment.resolve_frame
    assert alignment.estimate_alignment_bytes([small]) == alignment.estimate_alignment_bytes([small] * 100)
    with monkeypatch.context() as patch:
        patch.setattr(alignment.resource_policy, "plan_execution", lambda wl, **kw: admitted.append(wl.fixed_bytes))
        patch.setattr(
            alignment, "resolve_frame",
            lambda f, *, should_cancel=None: (orig_res(f, should_cancel=should_cancel) if admitted else (_ for _ in ()).throw(AssertionError())),
        )
        est = alignment.estimate_alignment_plan([small, small], max_shift_ratio=0)
        assert admitted == [est.estimation_bytes]

    with monkeypatch.context() as patch:
        patch.setattr(type(sources[0]), "full_resolution", lambda self: pytest.fail("Cache validation decoded a source"))
        loaded = align_cache.load_alignment_plan(folder, names, sources, identity=identity)
        assert loaded == plan and len(apply_alignment_plan(sources, loaded, defer_warps=True)) == len(sources)
        with pytest.raises(RegistrationCancelled):
            align_cache.load_alignment_plan(folder, names, sources, identity=identity, should_cancel=lambda: True)

        patch.setattr(align_cache, "_plan_backend", lambda _id: "openfocus-wide4d-v2")
        assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) is None
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) == plan

    processed = [source_frames.process_frame(s, lambda img: img) for s in sources]
    p_plan = alignment.estimate_alignment_plan(processed, max_shift_ratio=0)
    p_plan.validate_sources(processed)
    align_cache.save_alignment_plan(folder, names, p_plan, processed, identity=identity)
    assert align_cache.load_alignment_plan(folder, names, processed, identity=identity) is None

    px = sources[0].full_resolution().copy()
    px[1, 1] ^= 1
    with pytest.raises(ValueError, match="pixels changed"):
        alignment.apply_alignment(px, plan.transforms[0])
    with pytest.raises(ValueError, match="calibration or transforms changed"):
        plan.validate_sources([replace(sources[0], orientation=3), sources[1]])

    orig_dump, c_flag = align_cache.json.dump, [False]
    with monkeypatch.context() as patch:
        patch.setattr(align_cache.json, "dump", lambda *a, **kw: (orig_dump(*a, **kw), c_flag.__setitem__(0, True))[0])
        with pytest.raises(RegistrationCancelled):
            align_cache.save_alignment_plan(folder, names, plan, sources, identity=identity, should_cancel=lambda: c_flag[0])
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) == plan


@pytest.mark.parametrize("change", ["corruption", "checksum", "shape", "order", "parameters", "file", "calibration"])
def test_plan_cache_rejects_corrupt_or_changed_request(cached_plan, change):
    folder, names, sources, _plan, identity = cached_plan
    [manifest] = list((Path(align_cache.cache_dir()) / "plans").glob("*/meta.json"))
    if change == "corruption":
        manifest.write_text("{broken", encoding="utf-8")
    elif change == "checksum":
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["plan"]["transforms"][1]["f8"][2] = 12
        manifest.write_text(json.dumps(data), encoding="utf-8")
    elif change == "shape":
        sources = [replace(sources[0], shape=(31, 32)), sources[1]]
    elif change == "order":
        names, sources = names[::-1], sources[::-1]
    elif change == "parameters":
        identity = {**identity, "effective_params": {**identity["effective_params"], "rotation": 8}}
    elif change == "file":
        with open(Path(folder) / names[0], "ab") as h:
            h.write(b"changed")
    else:
        sources = [replace(sources[0], orientation=3), sources[1]]
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) is None


@pytest.mark.parametrize("dx,dy", [(0, 0), (6, 4), (-6, -4)])
def test_public_wide_plan_recovers_tiny_motion(dx, dy):
    yy, xx = np.mgrid[0:256, 0:320]
    fine = np.random.default_rng(41).integers(-3000, 3001, size=xx.shape)
    scene = 22000 + fine + 4000 * np.sin(xx / 6.31 + 1.7) * np.sin(yy / 7.13 + 0.4) + 6000 * np.sin(xx / 23.7 + 0.6) * np.cos(yy / 19.3 + 1.1) + 4000 * np.sin(xx / 53.0) * np.cos(yy / 41.0)
    base = np.clip(scene, 0, 65535).astype(np.uint16)
    moved = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]), (320, 256), borderMode=cv2.BORDER_REPLICATE)
    f8 = alignment.estimate_alignment_plan([base, moved], magnification=0).transforms[1].f8
    assert f8[0] - f8[2] == pytest.approx(dx, abs=0.6) and f8[1] - f8[3] == pytest.approx(dy, abs=0.6)
    if dx == dy == 0:
        assert alignment.apply_alignment(moved, alignment.estimate_alignment_plan([base, moved], magnification=0).transforms[1]) is moved


def test_mask_black_pixels_mixed_metadata_float_and_row_cancel(cached_plan, monkeypatch):
    from types import SimpleNamespace
    zeros = np.zeros((32, 32), np.uint16)
    t_zero = _transform(zeros, (0, 0, -6, 4, 0, 1, 1, 1))
    mask = alignment.alignment_valid_mask(t_zero)
    assert not alignment.apply_alignment(zeros, t_zero).any() and mask.any() and not mask.all() and mask[4, 0] and not mask[3, 0] and not mask[4, 26]

    gray8 = _image(24, np.uint8)
    color16 = np.repeat((gray8.astype(np.uint16) << 8)[:, :, None], 3, axis=2)
    m_plan = alignment.estimate_alignment_plan([gray8, color16], max_shift_ratio=0)
    assert m_plan.transforms[0].source.shape == gray8.shape and m_plan.transforms[1].source.shape == color16.shape
    assert alignment.apply_alignment(gray8, m_plan.transforms[0]) is gray8 and alignment.apply_alignment(color16, m_plan.transforms[1]) is color16

    for invalid in (-0.1, 255.1, np.nan, np.inf):
        bad = np.full((8, 8), 120.0, np.float32)
        bad[3, 4] = invalid
        with pytest.raises(ValueError, match=r"finite and in \[0, 255\]"):
            alignment.estimate_alignment_plan([bad])

    with monkeypatch.context() as patch:
        patch.setattr(alignment, "resolve_frame", lambda f: pytest.fail("Decoded unsupported native float descriptor"))
        with pytest.raises(ValueError, match="uint8 or uint16"):
            alignment.estimate_alignment_plan([SimpleNamespace(path="native-float.tif", shape=(8, 8), dtype=np.dtype("float32"))])

    folder, names, descriptors, _, identity = cached_plan
    arrays = [f.full_resolution().astype(np.float32) * (255.0 / 65535.0) for f in descriptors]
    f_plan = alignment.estimate_alignment_plan(arrays, max_shift_ratio=0)
    align_cache.save_alignment_plan(folder, names, f_plan, arrays, identity=identity)
    loaded = align_cache.load_alignment_plan(folder, names, arrays, identity=identity)
    assert loaded == f_plan
    for src, fr in zip(arrays, apply_alignment_plan(arrays, loaded, defer_warps=True)):
        assert isinstance(fr, source_frames.ProcessedFrame) and fr.full_resolution() is src

    for fn in [
        lambda c: alignment._warp_alignment(np.zeros((513, 32, 3), np.uint8), (0.0, 0.0, 1.5, -0.5, 0.0, 1.0, 1.0, 1.0), c),
        lambda c: alignment._alignment_gray16(np.zeros((513, 32, 3), np.float32), c),
        lambda c: alignment.fast_downsize(np.zeros((513, 32), np.uint16), c),
        lambda c: alignment.alignment_valid_mask(_transform(np.zeros((513, 32, 3), np.uint8), (0.0, 0.0, 1.5, -0.5, 1.0, 1.01, 1.01, 1.0)), should_cancel=c),
    ]:
        calls = 0

        def cancelled():
            nonlocal calls
            calls += 1
            return calls >= 3

        with pytest.raises(RegistrationCancelled):
            fn(cancelled)
        assert calls == 3


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_normalized_internal_float_identity_and_q88_nonidentity(dtype):
    native = np.stack([_image(24), np.flipud(_image(24)), np.fliplr(_image(24))], axis=2)
    image = native.astype(dtype) * (255.0 / 65535.0)
    restored = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(alignment.estimate_alignment_plan([image, image.copy()]).to_dict())))
    restored.validate_sources([image, image.copy()])
    assert alignment.apply_alignment(image, restored.transforms[0]) is image and alignment.apply_alignment(image, restored.transforms[1]) is image
    np.testing.assert_array_equal(alignment._alignment_gray16(image, None), alignment._gray16(native, None))
    for frame in ImageRegistration("openfocus").process([image, image.copy()]):
        assert frame.dtype == dtype
        np.testing.assert_array_equal(frame, image)

    fimg = (np.arange(63).reshape(7, 9) * 0.375 + 0.125).astype(dtype)
    result = alignment.apply_alignment(fimg, _transform(fimg, (0, 0, 0.5, 0.25, 0, 1, 1, 1)))
    expected = np.zeros_like(fimg)
    for y in range(7):
        for x in range(9):
            u, v = np.float32(x) - np.float32(0.5), np.float32(y) - np.float32(0.25)
            if not (0 <= u < 9 and 0 <= v < 7):
                continue
            u = np.float32(9) - np.float32(1.0010000467300415) if u >= 8 else u
            v = np.float32(7) - np.float32(1.0010000467300415) if v >= 6 else v
            ix, iy = int(u), int(v)
            fx, fy = int(np.float32(u - ix) * 256), int(np.float32(v - iy) * 256)
            top = float(fimg[iy, ix]) * (256 - fx) + float(fimg[iy, min(ix + 1, 8)]) * fx
            bot = float(fimg[min(iy + 1, 6), ix]) * (256 - fx) + float(fimg[min(iy + 1, 6), min(ix + 1, 8)]) * fx
            expected[y, x] = (top * (256 - fy) + bot * fy) / 65536.0
    assert result.dtype == dtype and np.any(result != np.floor(result))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 1, 3, 4])
@pytest.mark.parametrize("f8", [(5.3, -3.7, 18.0, 14.0, 3.7, 1.031, 1.031, 1.0), (-1.25, 2.5, 12.0, 9.0, -5.25, 0.94, 0.94, 1.0)])
def test_native_warp_alignment_matches_numpy_fallback(monkeypatch, dtype, channels, f8):
    if not alignment._native_kernels.available():
        pytest.skip("Numba native kernels unavailable")
    rng = np.random.default_rng(701)
    base = (rng.random((39, 43)) * 255.0).astype(dtype) if np.issubdtype(dtype, np.floating) else rng.integers(0, np.iinfo(dtype).max + 1, (39, 43), dtype=np.uint16).astype(dtype)
    if channels is not None:
        base = np.stack([np.roll(base, c + 1, axis=1) for c in range(channels)], axis=2)
    sliced = base[1:-1, 1:-1]
    actual, actual_mask = alignment._warp_alignment(sliced, f8, None), alignment.alignment_valid_mask(_transform(sliced, f8))
    monkeypatch.setattr(alignment._native_kernels, "available", lambda: False)
    expected, expected_mask = alignment._warp_alignment(sliced, f8, None), alignment.alignment_valid_mask(_transform(sliced, f8))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_mask, expected_mask)


def test_native_fast_downsize_and_wide_search_match_numpy_fallback(monkeypatch):
    if not alignment._native_kernels.available():
        pytest.skip("Numba native kernels unavailable")
    rng = np.random.default_rng(702)
    for shape in [(1, 1), (1, 7), (7, 1), (17, 19), (64, 64), (73, 101)]:
        img = rng.integers(0, 65536, (shape[0] + 1, shape[1] + 1), dtype=np.uint16)[:shape[0], :shape[1]]
        with monkeypatch.context() as patch:
            nat = alignment.fast_downsize(img)
            patch.setattr(alignment._native_kernels, "available", lambda: False)
            np.testing.assert_array_equal(nat, alignment.fast_downsize(img))

    yy, xx = np.mgrid[0:192, 0:256].astype(np.float32)
    ref = (np.sin(xx * 0.08) * np.cos(yy * 0.07) * 20000 + np.sin((xx + yy) * 0.17) * 9000 + 32768).clip(0, 65535).astype(np.uint16)
    test = alignment._warp_alignment(ref, (4.25, -2.5, 128.0, 96.0, 2.1, 1.02, 1.02, 1.0), None)
    xs, ys = np.arange(0, 256, 16, dtype=np.float32), np.arange(0, 192, 12, dtype=np.float32)
    cand = np.array([[0.0, 0.0, 4.0, -2.0, 2.0, 1.02, 1.02, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 2000.0, 2000.0, 0.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    nat_chunk, nat_mag, nat_rot = alignment._score_chunk(ref, test, xs, ys, cand), alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=0.0, mag_pct=5.0), alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=3.0, mag_pct=5.0)
    monkeypatch.setattr(alignment._native_kernels, "available", lambda: False)
    py_chunk, py_mag, py_rot = alignment._score_chunk(ref, test, xs, ys, cand), alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=0.0, mag_pct=5.0), alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=3.0, mag_pct=5.0)
    for a, e in zip(nat_chunk, py_chunk):
        np.testing.assert_array_equal(a, e)
    np.testing.assert_array_equal(nat_mag[0], py_mag[0])
    np.testing.assert_array_equal(nat_rot[0], py_rot[0])
    assert nat_mag[1] == py_mag[1] and nat_rot[1] == py_rot[1]


@pytest.mark.parametrize("smoothing", [1.0, 4.0])
def test_c_coarsest_preserves_focused_color_when_first_frame_is_defocused(smoothing):
    """Gaussian differential pyramid preserves focused high-frequency detail and exact coarsest online mean."""
    from fusion_methods import _openfocus_gpu
    from fusion_methods.openfocus_bc import openfocus_c_impl

    h, w = 128, 128
    defocused = np.full((h, w, 3), (210, 195, 40), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = ((np.sin(xx * 0.45) * np.cos(yy * 0.45)) * 18.0).astype(np.float32)
    focused = np.clip(np.stack([38.0 + pattern, 42.0 + pattern, 46.0 + pattern], axis=2), 0, 255).astype(np.uint8)
    stack = [defocused, focused, focused.copy()]

    cpu_out = openfocus_c_impl(stack, blend_smoothing=smoothing * 0.6, use_gpu=False, thread_count=1)
    expected_mean = np.mean([f.astype(np.float32) for f in stack], axis=0).mean(axis=(0, 1))
    assert float(np.abs(cpu_out.astype(np.float32).mean(axis=(0, 1)) - expected_mean).max()) < 2.0
    assert float(np.std(cpu_out.astype(np.float32))) > 6.0
    if _openfocus_gpu.gpu_available():
        gpu_out = openfocus_c_impl(stack, blend_smoothing=smoothing * 0.6, use_gpu=True, thread_count=1)
        assert float(np.abs(gpu_out.astype(np.float32) - cpu_out.astype(np.float32)).max()) <= 1.0


def test_c_preserves_neutral_dark_band_next_to_chromatic_bokeh():
    """Gaussian differential pyramid keeps dark shadows neutral beside bright cyan bokeh."""
    from fusion_methods import _openfocus_gpu
    from fusion_methods.openfocus_bc import openfocus_c_impl

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    vein = (xx >= 96) & (xx < 160)
    tex = ((np.sin(xx * 0.9) * np.cos(yy * 0.9)) * 8.0).astype(np.float32)
    bright = np.zeros((h, w, 3), np.float32)
    bright[:, :, 0] = 200.0 + tex
    bright[:, :, 1] = 155.0 + tex
    bright[:, :, 2] = 32.0 + tex * 0.2
    sharp = bright.copy()
    for c in range(3):
        sharp[vein, c] = 36.0 + tex[vein] * 0.5

    # Simulate a focus stack: bright cyan bokeh bleeds over the dark vein in out-of-focus frames
    frames = []
    for k in range(12):
        if k in (5, 6):
            frames.append(np.clip(sharp, 0, 255).astype(np.uint8))
        else:
            sigma = 4.0 + abs(k - 5.5) * 3.0
            frames.append(np.clip(cv2.GaussianBlur(sharp, (0, 0), sigma), 0, 255).astype(np.uint8))

    cpu_out = openfocus_c_impl(frames, blend_smoothing=4.0, use_gpu=False, thread_count=2)
    vein_bgr = cpu_out[32:-32, 108:148].astype(np.float32).mean(axis=(0, 1))
    # Must stay neutral charcoal (~[36, 36, 36]), without a warm reddish-brown shift (R >> B)
    assert float(vein_bgr[2] - vein_bgr[0]) < 4.0, f"Reddish shadow shift detected: {vein_bgr}"
    assert float(np.abs(vein_bgr - 36.0).max()) < 8.0, f"Dark band luminance drifted: {vein_bgr}"
    if _openfocus_gpu.gpu_available():
        gpu_out = openfocus_c_impl(frames, blend_smoothing=4.0, use_gpu=True, thread_count=2)
        assert float(np.abs(gpu_out.astype(np.float32) - cpu_out.astype(np.float32)).max()) <= 1.0


@pytest.mark.parametrize("smoothing", [1.0, 4.0])
def test_c_dark_edge_no_bright_halo_and_frame_order_invariant(smoothing):
    """Gaussian differential pyramid stays frame-order invariant and CPU/GPU bit-exact on dark foreground edges."""
    from fusion_methods import _openfocus_gpu
    from fusion_methods.openfocus_bc import openfocus_c_impl

    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.abs((xx - w * 0.5) * np.cos(0.18) + (yy - h * 0.5) * np.sin(0.18))
    ring = (dist >= 24) & (dist <= 72)
    bg = np.array([177.0, 180.0, 182.0], np.float32)
    bar = np.array([10.0, 12.0, 38.0], np.float32)

    frames = []
    for i in range(20):
        rad = max(4.0, 28.0 - i * 0.7)
        bm = cv2.GaussianBlur((dist < rad).astype(np.float32), (0, 0), 0.7)
        sigma = i * 1.4
        mask = cv2.GaussianBlur(bm, (0, 0), sigma) if sigma > 0.5 else bm
        img = bg * (1.0 - mask[..., None]) + bar * mask[..., None]
        frames.append(np.clip(np.round(img * 257.0), 0, 65535).astype(np.uint16))

    outputs = []
    for ordered in (frames, list(reversed(frames))):
        cpu_out = openfocus_c_impl(ordered, blend_smoothing=smoothing * 0.6, use_gpu=False, thread_count=2)
        assert float(cpu_out[ring].max()) <= 210.0, f"Excessive edge overshoot detected: {cpu_out[ring].max():.2f}"
        outputs.append(cpu_out)
        if _openfocus_gpu.gpu_available():
            gpu_out = openfocus_c_impl(ordered, blend_smoothing=smoothing * 0.6, use_gpu=True, thread_count=2)
            assert float(np.abs(gpu_out - cpu_out).max()) == 0.0
    assert float(np.abs(outputs[0] - outputs[1]).max()) <= 0.05
