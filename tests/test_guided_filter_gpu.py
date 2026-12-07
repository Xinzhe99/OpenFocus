"""Guided Filter (GFF) and GFG-FGF CPU/OpenCL parity, fallback, and edge-case tests."""
from __future__ import annotations

import builtins
from contextlib import nullcontext
from types import SimpleNamespace
import weakref

import cv2
import numpy as np
import pytest

from core.depth_map import compute_focus_index
from core.multi_focus_fusion import MultiFocusFusion
from core.registration import RegistrationCancelled
from core.source_frames import process_frame
from fusion_methods import gfg_fgf, gff
from fusion_methods.gfg_fgf import (
    GFG_THRESHOLD,
    GfgDecision,
    gfg_decision_index,
    gfg_gradient,
    gfgfgf_impl,
)
from fusion_methods.gff import gff_impl


def _stack(dtype, channels, shape=(65, 67), count=4, seed=4019):
    rng = np.random.default_rng(seed)
    full_shape = shape if channels == 1 else shape + (channels,)
    if dtype == np.float32:
        frames = [rng.uniform(0.0, 255.0, full_shape).astype(np.float32) for _ in range(count)]
        fill = 255.0
    else:
        fill = np.iinfo(dtype).max
        frames = [rng.integers(0, fill + 1, full_shape, dtype=dtype) for _ in range(count)]
    if channels == 4:
        for frame in frames:
            frame[:, :, 3] = fill
    return frames


def _color(frame):
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame[:, :, :3]


def _require_gpu(monkeypatch, *, discrete_only=False):
    from fusion_methods import _openfocus_gpu

    if not _openfocus_gpu.gpu_available():
        pytest.skip("No OpenCL GPU is available")
    if discrete_only and _openfocus_gpu._device(__import__("pyopencl")).host_unified_memory:
        pytest.skip("Discrete GPU required")
    if not discrete_only:
        monkeypatch.setattr(
            _openfocus_gpu,
            "_free_vram",
            lambda device: (int(device.global_mem_size), int(device.global_mem_size)),
        )
    return _openfocus_gpu


def _gpu_mod(algorithm):
    if algorithm == "guided_filter":
        from fusion_methods import _openfocus_gpu_gff as mod
        return mod, mod.GpuGff
    from fusion_methods import _openfocus_gpu_gfg as mod
    return mod, mod.GpuGfg


def _gff_reference(frames, kernel_size=31, img_resize=None):
    ksize_avg = kernel_size if kernel_size and kernel_size > 0 else 31
    if ksize_avg % 2 == 0:
        ksize_avg += 1
    images = []
    for f in frames:
        img = _color(np.ascontiguousarray(f))
        if img.dtype == np.uint16:
            img = img.astype(np.float32) * (255.0 / 65535.0)
        if img_resize is not None:
            img = cv2.resize(img, img_resize)
        images.append(img.astype(np.float32) / 255.0)
    bases = [cv2.blur(f, (ksize_avg, ksize_avg), borderType=cv2.BORDER_REFLECT) for f in images]
    details = [f - b for f, b in zip(images, bases)]
    saliencies = [
        cv2.GaussianBlur(
            np.abs(cv2.Laplacian(np.sum(image, axis=2), cv2.CV_32F, ksize=1, borderType=cv2.BORDER_REFLECT)),
            (0, 0),
            sigmaX=5,
            sigmaY=5,
            borderType=cv2.BORDER_REFLECT,
        )
        for image in images
    ]
    winner = np.argmax(np.stack(saliencies), axis=0)
    nums = [np.zeros_like(images[0]), np.zeros_like(images[0])]
    dens = [np.zeros(winner.shape, np.float32), np.zeros(winner.shape, np.float32)]
    for i, image in enumerate(images):
        guide = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = (winner == i).astype(np.float32)
        ip, ii = guide * mask, guide * guide
        for layer, (radius, eps) in enumerate(((45, 0.3), (7, 10e-6))):
            size = (2 * radius + 1, 2 * radius + 1)
            mean_i = cv2.boxFilter(guide, cv2.CV_32F, size)
            mean_p = cv2.boxFilter(mask, cv2.CV_32F, size)
            cov = cv2.boxFilter(ip, cv2.CV_32F, size) - mean_i * mean_p
            var = cv2.boxFilter(ii, cv2.CV_32F, size) - mean_i * mean_i
            a = cov / (var + eps)
            b = mean_p - a * mean_i
            weight = cv2.boxFilter(a, cv2.CV_32F, size) * guide + cv2.boxFilter(b, cv2.CV_32F, size)
            nums[layer] += (bases if layer == 0 else details)[i] * weight[:, :, None]
            dens[layer] += weight
    for den in dens:
        den[den < 1e-6] = 1e-6
    result = nums[0] / dens[0][:, :, None] + nums[1] / dens[1][:, :, None]
    out_dtype = np.uint8 if frames[0].dtype == np.uint8 else np.float32
    return np.clip(result * 255, 0, 255).astype(out_dtype)


def _gfg_reference(frames, kernel_size=7, img_resize=None, min_frame_focus=0.0):
    images = []
    resize = img_resize is not None and (frames[0].shape[1], frames[0].shape[0]) != img_resize
    for f in frames:
        img = _color(np.ascontiguousarray(f))
        if resize:
            img = cv2.resize(img, img_resize)
        if img.dtype == np.uint16:
            img = img.astype(np.float32) * (255.0 / 65535.0)
        images.append(img.astype(np.float32) / 255.0)
    channel = int(np.argmax(images[0].sum(axis=(0, 1))))
    guides = [img[:, :, channel] for img in images]

    kx = np.array([[-3, -10, -3], [0, 0, 0], [3, 10, 3]], dtype=np.float32)
    ky = kx.T.copy()
    scores = []
    for g in guides:
        gx = cv2.filter2D(g, cv2.CV_32F, kx, borderType=cv2.BORDER_REFLECT)
        gy = cv2.filter2D(g, cv2.CV_32F, ky, borderType=cv2.BORDER_REFLECT)
        scores.append(np.mean(gx[1:-1, 1:-1] ** 2 + gy[1:-1, 1:-1] ** 2))
    max_focus = max(scores) or 1.0

    tpl = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    shifts = []
    for r, c in ((1, 2), (1, 0), (2, 1), (0, 1)):
        k = np.zeros((3, 3), np.float32)
        k[r, c] = 1.0
        shifts.append(k)

    def focus_map(g):
        blur = cv2.blur(g, (kernel_size, kernel_size))
        ia = cv2.absdiff(g, blur)
        p = cv2.filter2D(g, cv2.CV_32F, tpl, borderType=cv2.BORDER_REFLECT)
        grad = np.zeros_like(p)
        for sk in shifts:
            grad += np.abs(cv2.filter2D(g, cv2.CV_32F, sk, borderType=cv2.BORDER_REFLECT) - p)
        grad *= 0.5
        grad[grad < 0.005] = 0.0
        edge = grad > 0
        ia[edge] = grad[edge]
        return gfg_fgf._run_guided_filter(g, ia, 5, 0.3)

    best_val = best_sob = idx = None
    for i, (g, score) in enumerate(zip(guides, scores)):
        if min_frame_focus > 0 and score < min_frame_focus * max_focus:
            continue
        afm = focus_map(g)
        sob = np.abs(cv2.Sobel(afm, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(afm, cv2.CV_32F, 0, 1, ksize=3))
        if best_val is None:
            best_val, best_sob = afm.copy(), sob.copy()
            idx = np.full(afm.shape, i, np.int32)
        else:
            diff = afm - best_val
            win = (diff > 1e-6) | ((np.abs(diff) <= 1e-6) & (sob > best_sob))
            best_val[win], best_sob[win], idx[win] = afm[win], sob[win], i
    if idx is None:
        idx = np.zeros(guides[0].shape, np.int32)

    total = np.zeros(idx.shape, np.float32)
    num = np.zeros_like(images[0])
    for i, (img, g) in enumerate(zip(images, guides)):
        mask = idx == i
        if not mask.any():
            continue
        w = gfg_fgf._run_guided_filter(g, mask.astype(np.float32), 5, 0.3)
        total += w
        num += img * w[:, :, None]

    nz = total > 1e-6
    out = np.zeros_like(images[0])
    for c in range(3):
        ch = num[:, :, c].copy()
        np.divide(ch, total, out=ch, where=nz)
        if not nz.all():
            for i in np.unique(idx[~nz]):
                m = (~nz) & (idx == i)
                ch[m] = images[i][:, :, c][m]
        np.clip(ch * 255.0, 0, 255, out=ch)
        out[:, :, c] = ch
    out_dtype = np.uint8 if frames[0].dtype == np.uint8 else np.float32
    return out.astype(out_dtype)


# --- GFF frame-skip invariants -------------------------------------------------

def _skip_stack(dtype):
    rng = np.random.default_rng(0)
    scale = 65535 if dtype == np.uint16 else 255
    sharp = (rng.random((96, 128, 3)) * scale).astype(dtype)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 4)
    winners = []
    for band in range(2):
        frame = blurred.copy()
        section = slice(band * 64, (band + 1) * 64)
        frame[:, section] = sharp[:, section]
        winners.append(frame)
    losers = [cv2.GaussianBlur(sharp, (0, 0), sigma) for sigma in (6, 8, 10)]
    return winners, losers


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_nonwinning_frames_leave_output_bit_identical(dtype):
    winners, losers = _skip_stack(dtype)
    expected = gff_impl(list(winners), None)
    actual = gff_impl([losers[0], winners[0], losers[1], winners[1], losers[2]], None)
    assert actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)


def test_each_winning_frame_still_contributes():
    winners, _ = _skip_stack(np.uint8)
    both = gff_impl(list(winners), None).astype(np.int32)
    for band, frame in enumerate(winners):
        half = slice(band * 64 + 16, (band + 1) * 64 - 16)
        assert np.abs(both[:, half] - frame[:, half].astype(np.int32)).mean() < 2.0


def test_nonwinning_nan_frame_still_affects_float_output():
    finite = np.zeros((12, 12, 3), dtype=np.float32)
    nonfinite = np.full_like(finite, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = gff_impl([finite, nonfinite], None)
    assert np.isnan(result).all()


# --- GFG-FGF paper equations, tie-breaks, and CPU memory lifecycle -------------

def test_gfg_gradient_matches_paper_equations():
    gray = np.random.default_rng(0).random((17, 23)).astype(np.float32)
    gray[5:9, 5:9] = 0.5
    got = gfg_gradient(gray)
    t = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float64) / 16.0
    pad = np.pad(gray.astype(np.float64), 1, mode="symmetric")
    h, w = gray.shape
    ref = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            win = pad[y : y + 3, x : x + 3]
            p = (win * t).sum()
            g = (abs(win[1, 2] - p) + abs(win[1, 0] - p)) / 2 + (abs(win[2, 1] - p) + abs(win[0, 1] - p)) / 2
            ref[y, x] = g if g >= GFG_THRESHOLD else 0.0
    assert np.allclose(got, ref, atol=1e-5)
    assert (got[6:8, 6:8] == 0).all()


def test_gfg_tie_break_near_tie_and_streaming_argmax():
    a = np.zeros((9, 9), np.float32)
    b = np.zeros((9, 9), np.float32)
    b[4, 5] = 1.0
    assert gfg_decision_index([a, b])[4, 4] == 1
    a2 = a.copy()
    a2[4, 4] = 0.1
    assert gfg_decision_index([a2, b])[4, 4] == 0

    first = np.full((9, 9), 0.25, np.float32)
    second = first.copy()
    second[4, 4] -= 5e-7
    second[4, 5] += 0.1
    decision = gfg_decision_index([first, second])
    assert decision[4, 4] == 1 and decision[1, 1] == 0
    second[4, 4] = first[4, 4] - 2e-6
    assert gfg_decision_index([first, second])[4, 4] == 0

    afms = np.random.default_rng(1).random((6, 20, 30)).astype(np.float32)
    dec = GfgDecision()
    for i, m in enumerate(afms):
        dec.update(i, m)
    assert (dec.idx == np.argmax(afms, axis=0)).all()


def test_gfg_small_sharp_object_is_not_discarded():
    h, w = 160, 200
    tex = cv2.GaussianBlur((np.random.default_rng(2).random((h, w, 3)) * 255).astype(np.float32), (0, 0), 0.7)
    blur = cv2.GaussianBlur(tex, (0, 0), 6)
    obj = np.zeros((h, w), bool)
    obj[20:44, 20:44] = True
    f0 = np.where(obj[..., None], tex, blur).astype(np.uint8)
    f1 = np.where(obj[..., None], blur, tex).astype(np.uint8)
    out = gfgfgf_impl([f0, f1], kernel_size=7)
    assert np.abs(out.astype(np.float32) - tex)[24:40, 24:40].mean() < 12.0


def test_gfg_last_activity_batch_is_released_before_weight_filtering(monkeypatch):
    refs = []
    phase = {"weights": False, "checked": False}
    orig_focus, orig_update, orig_filter = (
        gfg_fgf.gfg_focus_map,
        gfg_fgf.GfgDecision.update,
        gfg_fgf._run_guided_filter,
    )
    frames = [np.random.default_rng(18).integers(0, 256, (25, 29, 3), dtype=np.uint8) for _ in range(5)]

    def record_focus(*args, **kwargs):
        activity = orig_focus(*args, **kwargs)
        refs.append(weakref.ref(activity))
        return activity

    def update(self, i, activity):
        orig_update(self, i, activity)
        if i == len(frames) - 1:
            phase["weights"] = True

    def guided(*args, **kwargs):
        if phase["weights"]:
            assert len(refs) == len(frames) and all(ref() is None for ref in refs)
            phase["checked"] = True
        return orig_filter(*args, **kwargs)

    monkeypatch.setattr(gfg_fgf, "gfg_focus_map", record_focus)
    monkeypatch.setattr(gfg_fgf.GfgDecision, "update", update)
    monkeypatch.setattr(gfg_fgf, "_run_guided_filter", guided)
    result = gfg_fgf.gfgfgf_impl(frames, thread_count=2)
    assert phase["checked"] and result.shape == frames[0].shape


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_gfg_zero_weight_fallback_uses_first_frame(monkeypatch, dtype):
    rng = np.random.default_rng(62)
    frames = [rng.integers(0, np.iinfo(dtype).max + 1, (17, 19, 3), dtype=dtype) for _ in range(7)]
    monkeypatch.setattr(gfg_fgf, "gfg_focus_map", lambda gray, *_: np.zeros_like(gray))
    monkeypatch.setattr(gfg_fgf, "_run_guided_filter", lambda gray, mask, *_: np.zeros_like(mask))
    result = gfg_fgf.gfgfgf_impl(frames, thread_count=1)
    first = frames[0].astype(np.float32) * (255.0 / 65535.0) if dtype == np.uint16 else frames[0].astype(np.float32)
    expected = np.clip((first / 255.0) * 255.0, 0, 255).astype(result.dtype)
    np.testing.assert_array_equal(result, expected)


def test_gfg_serial_normalizes_rows_after_zero_weight_strip(monkeypatch):
    if gfg_fgf._load_kernels() is None:
        pytest.skip("requires Numba CPU kernels")

    frames = [np.full((129, 19, 3), value, np.uint8) for value in (200, 20)]
    monkeypatch.setattr(gfg_fgf, "gfg_focus_map", lambda gray, *_: np.zeros_like(gray))

    def guided_weights(_gray, mask, *_):
        weights = np.zeros_like(mask)
        weights[-1] = 0.5
        return weights

    monkeypatch.setattr(gfg_fgf, "_run_guided_filter", guided_weights)
    np.testing.assert_array_equal(gfgfgf_impl(frames, thread_count=1), frames[0])


def test_gfg_depth_map_matches_reference(monkeypatch):
    frames = _stack(np.uint8, 3, shape=(33, 39), count=4, seed=4029)
    idx_fast = compute_focus_index(frames, "gfgfgf", {"kernel_size": 7})
    monkeypatch.setattr(gfg_fgf, "_load_kernels", lambda: None)
    np.testing.assert_array_equal(idx_fast, compute_focus_index(frames, "gfgfgf", {"kernel_size": 7}))


# --- Shared CPU reference & Numba fallback parity ------------------------------

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("shape,resize,kernel_size", [((17, 19), None, 31), ((33, 39), None, 7), ((65, 67), (51, 49), 1)])
def test_guided_filter_cpu_matches_reference_bit_exact(dtype, channels, shape, resize, kernel_size):
    frames = _stack(dtype, channels, shape=shape)
    expected = _gff_reference(frames, kernel_size=kernel_size, img_resize=resize)
    np.testing.assert_array_equal(gff_impl(frames, resize, kernel_size=kernel_size, thread_count=1), expected)
    np.testing.assert_array_equal(gff_impl(frames, resize, kernel_size=kernel_size, thread_count=4), expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize(
    "shape,resize,kernel_size,min_focus",
    [((17, 19), None, 7, 0.0), ((32, 48), None, 15, 0.0), ((65, 67), (51, 49), 1, 0.0), ((23, 27), (19, 17), 7, 0.25)],
)
def test_gfg_cpu_matches_reference_bit_exact(dtype, channels, shape, resize, kernel_size, min_focus):
    frames = _stack(dtype, channels, shape=shape, seed=4029)
    expected = _gfg_reference(frames, kernel_size=kernel_size, img_resize=resize, min_frame_focus=min_focus)
    for threads in (1, 4):
        actual = gfgfgf_impl(frames, resize, kernel_size=kernel_size, thread_count=threads, min_frame_focus=min_focus)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("algorithm,module,ref_fn,ksize", [
    ("guided_filter", gff, _gff_reference, 15),
    ("gfgfgf", gfg_fgf, _gfg_reference, 7),
])
def test_cpu_numba_unavailable_fallback_bit_exact(monkeypatch, algorithm, module, ref_fn, ksize):
    frames = _stack(np.uint8, 3, shape=(33, 39))
    expected = ref_fn(frames, kernel_size=ksize)
    monkeypatch.setattr(module, "_load_kernels", lambda: None)
    impl = gff_impl if algorithm == "guided_filter" else gfgfgf_impl
    np.testing.assert_array_equal(impl(frames, None, kernel_size=ksize, thread_count=2), expected)


# --- OpenCL GPU parity, edge cases, and fallbacks ------------------------------

@pytest.mark.parametrize("algorithm,k_default,k_alt,min_match", [
    ("guided_filter", 31, 7, 0.999),
    ("gfgfgf", 7, 15, 0.995),
])
@pytest.mark.parametrize("dtype,channels,resize,use_alt", [
    (np.uint8, 1, None, False),
    (np.uint8, 3, None, False),
    (np.uint8, 4, None, True),
    (np.uint8, 3, (51, 49), "one"),
    (np.uint16, 1, None, False),
    (np.uint16, 3, None, True),
    (np.float32, 3, None, False),
])
def test_gpu_matches_cpu_and_reports_device(monkeypatch, algorithm, k_default, k_alt, min_match, dtype, channels, resize, use_alt):
    _require_gpu(monkeypatch)
    kernel_size = 1 if use_alt == "one" else (k_alt if use_alt else k_default)
    frames = _stack(dtype, channels, shape=(65, 67), seed=4019 if algorithm == "guided_filter" else 4029)
    lazy = [process_frame(frame, lambda image: image.copy()) for frame in frames]
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off", tile_enabled=False)
    cpu, gpu = MultiFocusFusion(use_gpu=False, **opts), MultiFocusFusion(use_gpu=True, **opts)
    expected = cpu.fuse(lazy, img_resize=resize, thread_count=1, kernel_size=kernel_size)
    actual = gpu.fuse(lazy, img_resize=resize, thread_count=1, kernel_size=kernel_size)
    assert cpu.get_info()["device"] == "CPU"
    assert gpu.get_info()["device"].startswith("OpenCL: ")
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
    if dtype == np.uint8:
        assert diff.max() <= 1 and np.mean(diff == 0) >= min_match
    else:
        assert diff.max() <= 0.05


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_gpu_tiny_flat_deep_and_tiled(monkeypatch, algorithm):
    _require_gpu(monkeypatch)
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off", tile_enabled=False)

    if algorithm == "gfgfgf":
        sub4 = _stack(np.uint8, 3, shape=(3, 3), count=3)
        gpu_sub4 = MultiFocusFusion(use_gpu=True, **opts)
        actual_sub4 = gpu_sub4.fuse(sub4, thread_count=1)
        assert gpu_sub4.get_info()["device"] == "CPU"
        np.testing.assert_array_equal(actual_sub4, MultiFocusFusion(use_gpu=False, **opts).fuse(sub4, thread_count=1))

    tiny = _stack(np.uint8, 3, shape=(17, 19), count=3)
    expected_tiny = MultiFocusFusion(use_gpu=False, **opts).fuse(tiny, thread_count=1)
    gpu_tiny = MultiFocusFusion(use_gpu=True, **opts)
    actual_tiny = gpu_tiny.fuse(tiny, thread_count=1)
    assert gpu_tiny.get_info()["device"].startswith("OpenCL: ")
    assert np.abs(actual_tiny.astype(int) - expected_tiny.astype(int)).max() <= 1

    flat = [np.full((33, 39, 3), v, np.uint8) for v in (32, 96, 160)]
    np.testing.assert_array_equal(MultiFocusFusion(use_gpu=True, **opts).fuse(flat, thread_count=1), flat[0])

    deep_flat = np.full((33, 35, 3), 64, np.uint8)
    tex = np.random.default_rng(259).integers(32, 225, deep_flat.shape[:2], dtype=np.uint8)
    sharp = np.repeat(tex[:, :, None], 3, axis=2)
    deep_frames = [deep_flat] * 19 + [sharp]
    assert np.abs(MultiFocusFusion(use_gpu=True, **opts).fuse(deep_frames, kernel_size=7, thread_count=1).astype(int) - sharp.astype(int)).max() <= 1
    if algorithm == "gfgfgf":
        devs = []
        mff_out = gfgfgf_impl(deep_frames, kernel_size=7, min_frame_focus=0.5, use_gpu=True, device_callback=devs.append)
        assert devs and devs[-1].startswith("OpenCL: ")
        assert np.abs(mff_out.astype(int) - sharp.astype(int)).max() <= 1

    tiled_frames = _stack(np.uint8, 3, shape=(80, 96), count=3)
    tiled_opts = dict(
        algorithm=algorithm,
        exposure_match=False,
        base_frame="none",
        sort_mode="off",
        tile_enabled=True,
        tile_threshold=32,
        tile_block_size=48,
        tile_overlap=16,
    )
    expected_tiled = MultiFocusFusion(use_gpu=False, **tiled_opts).fuse(tiled_frames, thread_count=1)
    gpu_tiled = MultiFocusFusion(use_gpu=True, **tiled_opts)
    actual_tiled = gpu_tiled.fuse(tiled_frames, thread_count=1)
    assert gpu_tiled.get_info()["device"].startswith("OpenCL: ")
    assert np.abs(actual_tiled.astype(int) - expected_tiled.astype(int)).max() <= 1


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_cpu_toggle_never_constructs_gpu_backend(monkeypatch, algorithm):
    mod, cls = _gpu_mod(algorithm)
    monkeypatch.setattr(mod, cls.__name__, lambda *a, **kw: (_ for _ in ()).throw(AssertionError("GPU constructed")))
    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=False, exposure_match=False)
    fusion.fuse(_stack(np.uint8, 3, shape=(33, 39)), thread_count=1)
    assert fusion.get_info()["device"] == "CPU"


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_missing_opencl_falls_back(monkeypatch, algorithm):
    frames = _stack(np.uint8, 3, shape=(33, 39))
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(frames, thread_count=1)
    orig_import = builtins.__import__

    def without_opencl(name, *args, **kwargs):
        if name == "pyopencl":
            raise ModuleNotFoundError("pyopencl unavailable")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_opencl)
    fusion = MultiFocusFusion(use_gpu=True, **opts)
    actual = fusion.fuse(frames, thread_count=1)
    assert fusion.get_info()["device"] == "CPU"
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_device_failure_falls_back_with_monotonic_progress(monkeypatch, algorithm):
    _, cls = _gpu_mod(algorithm)

    class DeviceError(Exception):
        pass

    def initialize(self):
        self.cl = SimpleNamespace(Error=DeviceError)

    def fail(self, frames, *args):
        args[-1](1, len(frames) * 2)
        raise DeviceError("device lost")

    frames = _stack(np.uint8, 3, shape=(33, 39))
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(frames, thread_count=1)
    monkeypatch.setattr(cls, "__init__", initialize)
    monkeypatch.setattr(cls, "_fuse_locked", fail)
    progress = []
    fusion = MultiFocusFusion(use_gpu=True, **opts)
    actual = fusion.fuse(frames, thread_count=1, progress_callback=lambda cur, _tot: progress.append(cur))
    assert progress == sorted(progress) and progress[-1] == len(frames) * 2
    assert fusion.get_info()["device"] == "CPU"
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_unknown_gpu_memory_falls_back(monkeypatch, algorithm):
    gpu_mod = _require_gpu(monkeypatch, discrete_only=True)
    monkeypatch.setattr(gpu_mod, "_free_vram", lambda _device: None)
    frames = _stack(np.uint8, 3, shape=(33, 39))
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(frames, thread_count=1)
    fusion = MultiFocusFusion(use_gpu=True, **opts)
    actual = fusion.fuse(frames, thread_count=1)
    assert fusion.get_info()["device"] == "CPU"
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("algorithm,maximum_mib,unified,reason", [
    ("guided_filter", 640, False, None),
    ("guided_filter", 500, False, "host memory budget"),
    ("guided_filter", 640, True, "device budget"),
    ("gfgfgf", 640, False, None),
    ("gfgfgf", 500, False, "host memory budget"),
    ("gfgfgf", 640, True, None),
    ("gfgfgf", 600, True, "device budget"),
])
def test_gpu_admits_one_scaled_ecc_source_under_job_cap(
    tmp_path, monkeypatch, algorithm, maximum_mib, unified, reason
):
    from core import resource_policy, source_frames
    from fusion_methods import _openfocus_gpu

    _, cls = _gpu_mod(algorithm)
    path = tmp_path / "stack.tif"
    path.touch()
    stamp = source_frames._fingerprint(path)
    frames = [
        process_frame(
            source_frames.SourceFrame(
                str(path), page, (1366, 2048, 3), np.dtype(np.uint8), None, stamp, scale=0.25, native_shape=(5464, 8192, 3),
            ),
            lambda _: pytest.fail("Admission must not resolve source pixels"),
        )
        for page in range(20)
    ]
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache())
    mib = 1024 ** 2
    monkeypatch.setattr(
        resource_policy,
        "probe_memory",
        lambda: resource_policy.ResourceSnapshot(available_ram=8 * 1024 * mib, total_ram=16 * 1024 * mib),
    )
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda _device: (8 * 1024 * mib,) * 2)

    class AllocationReached(Exception):
        pass

    gpu = cls.__new__(cls)
    gpu.cl = SimpleNamespace(Buffer=lambda *_: (_ for _ in ()).throw(AllocationReached()))
    gpu.ctx = None
    gpu.mf = SimpleNamespace(READ_ONLY=1, READ_WRITE=2)
    gpu.device = SimpleNamespace(
        global_mem_size=8 * 1024 * mib, max_mem_alloc_size=2 * 1024 * mib, host_unified_memory=unified,
    )
    args = (frames, None, 31, None, None) if algorithm == "guided_filter" else (frames, None, 7, 0.0, None, None)
    envelope = resource_policy.ProcessBudget(384 * mib, maximum_mib * mib, 192 * mib)
    with resource_policy.process_budget(envelope):
        if reason is None:
            with pytest.raises(AllocationReached):
                gpu._fuse_locked(*args)
        else:
            with pytest.raises(_openfocus_gpu.GpuError, match=reason):
                gpu._fuse_locked(*args)


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
@pytest.mark.parametrize("disk_reuse,exposure_match", [(False, False), (False, True), (True, True)])
def test_gpu_lazy_ecc_matches_cpu_without_source_cache_growth(
    tmp_path, monkeypatch, algorithm, disk_reuse, exposure_match
):
    from core import frame_resolution_cache, frame_storage, registration, resource_policy, source_frames

    _require_gpu(monkeypatch)
    cache = source_frames.FrameCache()
    monkeypatch.setattr(source_frames, "SOURCE_CACHE", cache)
    eager, lazy = [], []
    for index, pixels in enumerate(_stack(np.uint8, 3, shape=(65, 67), count=3)):
        path = tmp_path / f"ecc-{index}.png"
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        encoded.tofile(str(path))
        source = source_frames.scan_source(str(path), header_only=True)[0]
        identity = registration._perspective_source(source, pixels, None)
        matrix = np.float32([[1, 0, index * 0.6], [0, 1, -0.35 * index], [0, 0, 1]])
        warp = registration.PerspectiveWarp(identity, tuple(matrix.ravel()), matrix.dtype.str, (pixels.shape[1], pixels.shape[0]))
        eager.append(warp(pixels))
        lazy.append(process_frame(source, warp))

    opts = dict(algorithm=algorithm, exposure_match=exposure_match, base_frame="none", sort_mode="off", tile_enabled=False)
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(eager, thread_count=1)
    disk = frame_resolution_cache.ResolutionCache(3 * sum(f.nbytes for f in lazy)) if disk_reuse else None
    use_cache = frame_resolution_cache.active(disk) if disk is not None else nullcontext()
    gpu = MultiFocusFusion(use_gpu=True, **opts)
    ram_usage = []
    mib = 1024 ** 2
    try:
        with (
            frame_storage.scratch_directory(explicit_directory=str(tmp_path)),
            use_cache,
            resource_policy.process_budget(resource_policy.ProcessBudget(64 * mib, 96 * mib, 2 * mib)),
        ):
            actual = gpu.fuse(lazy, thread_count=1, progress_callback=lambda *_: ram_usage.append(cache.bytes))
            if disk is not None:
                assert all(disk.get(f) is not None for f in lazy)
        assert gpu.get_info()["device"].startswith("OpenCL: ")
        assert len(set(ram_usage)) == 1
        if disk_reuse or not exposure_match:
            assert ram_usage[0] == 0
        else:
            assert ram_usage[0] <= sum(f.source.nbytes for f in lazy)
        assert np.abs(actual.astype(int) - expected.astype(int)).max() <= 1
    finally:
        if disk is not None:
            disk.close()


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_gpu_cancellation_and_callback_errors(monkeypatch, algorithm):
    _require_gpu(monkeypatch)
    frames = _stack(np.uint8, 3, shape=(33, 39), count=3)
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off", tile_enabled=False)
    cancelled = False

    def progress_cancel(current, _total):
        nonlocal cancelled
        if current > 0:
            cancelled = True

    with pytest.raises(RegistrationCancelled):
        MultiFocusFusion(use_gpu=True, **opts).fuse(
            frames, thread_count=1, progress_callback=progress_cancel, should_cancel=lambda: cancelled,
        )

    class ProgressError(Exception):
        pass

    def progress_fail(current, _total):
        if current > 0:
            raise ProgressError("progress failed")

    with pytest.raises(ProgressError, match="progress failed"):
        MultiFocusFusion(use_gpu=True, **opts).fuse(frames, thread_count=1, progress_callback=progress_fail)

    with pytest.raises(RuntimeError, match="cancel failed"):
        MultiFocusFusion(use_gpu=True, **opts).fuse(
            frames, thread_count=1, should_cancel=lambda: (_ for _ in ()).throw(RuntimeError("cancel failed")),
        )


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_non_finite_float_falls_back_to_cpu(monkeypatch, algorithm):
    _require_gpu(monkeypatch)
    frames = _stack(np.float32, 3, shape=(33, 39), count=3)
    frames[1][5, 5, 0] = np.nan
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off", tile_enabled=False)
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(frames, thread_count=1)
    gpu = MultiFocusFusion(use_gpu=True, **opts)
    actual = gpu.fuse(frames, thread_count=1)
    assert gpu.get_info()["device"] == "CPU"
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("algorithm", ["guided_filter", "gfgfgf"])
def test_drains_queue_on_error_and_cancel(monkeypatch, algorithm):
    from fusion_methods import _openfocus_gpu

    mod, cls = _gpu_mod(algorithm)

    class DeviceError(Exception):
        pass

    drained = []

    def initialize(self):
        self.cl = SimpleNamespace(Error=DeviceError)
        self.device_name = "FakeCL"

    def make_fail(exc):
        def fail(self, *_args):
            self.q = SimpleNamespace(finish=lambda: drained.append(_openfocus_gpu._device_lock.locked()))
            raise exc
        return fail

    frames = _stack(np.uint8, 3, shape=(33, 39))
    opts = dict(algorithm=algorithm, exposure_match=False, base_frame="none", sort_mode="off")
    expected = MultiFocusFusion(use_gpu=False, **opts).fuse(frames, thread_count=1)
    monkeypatch.setattr(cls, "__init__", initialize)
    monkeypatch.setattr(cls, "_fuse_locked", make_fail(DeviceError("lost")))
    monkeypatch.setattr(mod, "_PROGRAM_CACHE", ("stale",))
    actual = MultiFocusFusion(use_gpu=True, **opts).fuse(frames, thread_count=1)
    assert drained == [True] and mod._PROGRAM_CACHE is None
    np.testing.assert_array_equal(actual, expected)

    drained.clear()
    monkeypatch.setattr(cls, "_fuse_locked", make_fail(RegistrationCancelled("stop")))
    with pytest.raises(RegistrationCancelled):
        MultiFocusFusion(use_gpu=True, **opts).fuse(frames, thread_count=1)
    assert drained == [True]


@pytest.mark.parametrize("algorithm,dtype,shape,kernel_size,exact_cpu", [
    ("guided_filter", np.uint8, (560, 540), 31, True),
    ("guided_filter", np.uint16, (560, 540), 31, True),
    ("gfgfgf", np.uint8, (544, 544), 7, False),
    ("gfgfgf", np.uint16, (544, 544), 7, True),
    ("gfgfgf", np.uint8, (517, 523), 21, False),
])
def test_row_parallel_cpu_and_multiband_gpu_parity(monkeypatch, algorithm, dtype, shape, kernel_size, exact_cpu):
    from fusion_methods import _openfocus_gpu

    scale = 65535 if dtype == np.uint16 else 255
    sharp = (np.random.default_rng(7101).random(shape + (3,)) * scale).astype(dtype)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 5)
    h = shape[0]
    frames = []
    for y0, y1 in ((0, h // 2), (h // 3, (2 * h) // 3), (h // 2, h)):
        f = blurred.copy()
        f[y0:y1] = sharp[y0:y1]
        frames.append(f)

    impl = gff_impl if algorithm == "guided_filter" else gfgfgf_impl
    cpu_t1 = impl(frames, None, kernel_size=kernel_size, thread_count=1)
    cpu_par = impl(frames, None, kernel_size=kernel_size, thread_count=4)
    if exact_cpu:
        np.testing.assert_array_equal(cpu_par, cpu_t1)
    else:
        assert np.abs(cpu_par.astype(int) - cpu_t1.astype(int)).max() <= 1
        assert np.mean(cpu_par == cpu_t1) >= 0.999

    if not _openfocus_gpu.gpu_available():
        return
    monkeypatch.setattr(_openfocus_gpu, "_free_vram", lambda d: (int(d.global_mem_size), int(d.global_mem_size)))
    devs = []
    gpu_out = impl(frames, None, kernel_size=kernel_size, use_gpu=True, device_callback=devs.append)
    assert devs and devs[-1].startswith("OpenCL: ")
    diff = np.abs(gpu_out.astype(np.float64) - cpu_t1.astype(np.float64))
    if dtype == np.uint8:
        assert diff.max() <= 1 and np.mean(diff == 0) >= 0.95
    else:
        assert diff.max() <= 0.05


def test_guided_filter_gpu_large_kernel_slide_fallback(monkeypatch):
    _require_gpu(monkeypatch)
    frames = _stack(np.uint8, 3, shape=(65, 67), count=3, seed=7102)
    cpu_out = gff_impl(frames, None, kernel_size=135, thread_count=2)
    devs = []
    gpu_out = gff_impl(frames, None, kernel_size=135, use_gpu=True, device_callback=devs.append)
    assert devs and devs[-1].startswith("OpenCL: ")
    diff = np.abs(gpu_out.astype(np.float64) - cpu_out.astype(np.float64))
    assert diff.max() <= 1 and np.mean(diff == 0) >= 0.999
