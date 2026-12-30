"""Tests for StackMFF V2-V4 2D focus-surface smoothing and instant focus-map cache."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from core.algorithms import get_fusion, resolve_fusion_parameters
from core.filename_template import format_fusion_params_tag


@pytest.mark.parametrize("method", ["stackmffv2", "stackmffv3", "stackmffv4"])
def test_stackmff_declares_smoothing_parameter_default_off(method):
    spec = get_fusion(method)
    param_map = {p.key: p for p in spec.parameters}
    assert "smoothing" in param_map
    sm = param_map["smoothing"]
    assert sm.default == 0.0
    assert sm.minimum == 0.0
    assert sm.maximum == 50.0
    assert resolve_fusion_parameters(method)["smoothing"] == 0.0
    assert resolve_fusion_parameters(method, {"smoothing": 25.5})["smoothing"] == 25.5
    assert spec.depth is not None
    assert "smoothing" in {p.key for p in spec.depth.parameters}


def test_stackmff_v1_does_not_declare_smoothing():
    assert get_fusion("stackmff").parameters == ()


def test_filename_template_omits_zero_ai_smoothing_and_includes_positive():
    assert format_fusion_params_tag("stackmffv2", {"smoothing": 0.0}) == ""
    assert format_fusion_params_tag("stackmffv2", {"smoothing": 2.5}) == "S2.5"
    assert format_fusion_params_tag("stackmffv3", {"mode": "soft", "inference_scale": "single", "smoothing": 0.0}) == "soft"
    assert format_fusion_params_tag("stackmffv3", {"mode": "hard", "inference_scale": "dual", "smoothing": 30.0}) == "S30_hard_dual"
    assert format_fusion_params_tag("stackmffv4", {"mode": "soft", "smoothing": 0.0}) == "soft"
    assert format_fusion_params_tag("stackmffv4", {"mode": "hard", "smoothing": 15.5}) == "S15.5_hard"


def test_v2_smooth_depth_noop_at_zero_and_reduces_block_grid():
    from fusion_methods.stackmff_v2 import _smooth_depth

    yy, xx = np.indices((64, 64))
    blocky = (((yy // 8) + (xx // 8)) % 2).astype(np.float32) * 0.4 + 0.3
    out0 = _smooth_depth(blocky, 0.0)
    np.testing.assert_array_equal(out0, blocky)

    smoothed = _smooth_depth(blocky, 6.0)
    assert smoothed.dtype == np.float32
    assert float(smoothed.min()) >= 0.0 and float(smoothed.max()) <= 1.0
    assert float(smoothed.std()) < float(blocky.std()) * 0.35


def test_v2_whole_and_tiled_depth_forward_smoothing(monkeypatch):
    from fusion_methods import neural_runtime, stackmff_v2, stackmff_v2_tiled

    yy, xx = np.indices((64, 64))
    blocky_mask = (((yy // 4) + (xx // 4)) % 2).astype(np.float32)
    frames = [
        np.full((64, 64, 3), 40, dtype=np.uint8),
        np.full((64, 64, 3), 120, dtype=np.uint8),
        np.full((64, 64, 3), 220, dtype=np.uint8),
    ]

    def fake_logits(planes, *_args, **_kwargs):
        _, n, h, w = planes.shape
        out = np.zeros((1, n, h, w), dtype=np.float32)
        out[0, 0, :64, :64] = (1.0 - blocky_mask) * 6.0
        out[0, 2, :64, :64] = blocky_mask * 6.0
        return out

    monkeypatch.setattr(neural_runtime, "logits", fake_logits)
    d0, idx0 = stackmff_v2._whole_depth(frames, "fake.onnx", "CPU", 1, None, smoothing=0.0)
    d2, idx2 = stackmff_v2._whole_depth(frames, "fake.onnx", "CPU", 1, None, smoothing=2.0)
    assert float(d2.std()) < float(d0.std()) * 0.5
    assert int((idx0 == 1).sum()) == 0
    assert int((idx2 == 1).sum()) > 0

    plan = SimpleNamespace(native_threads=1, ram_budget=1 << 30, vram_budget=0, device_fallback=False, device_kind="CPU")
    monkeypatch.setattr(stackmff_v2_tiled, "_plan", lambda *a, **kw: (64, "fake.onnx", "CPU", plan))
    src = stackmff_v2_tiled._Source(frames, None, None, None)
    td0, tidx0 = stackmff_v2_tiled._tiled_depth_under_lease(src, "fake.onnx", False, smoothing=0.0)
    td2, tidx2 = stackmff_v2_tiled._tiled_depth_under_lease(src, "fake.onnx", False, smoothing=2.0)
    np.testing.assert_allclose(td0, d0, atol=1e-5)
    np.testing.assert_array_equal(tidx0, idx0)
    np.testing.assert_allclose(td2, d2, atol=1e-5)
    np.testing.assert_array_equal(tidx2, idx2)


@pytest.mark.parametrize("mode", ["soft", "hard"])
def test_v3_v4_surface_smoothing_eliminates_blocky_jumps_without_ghosting(mode):
    from fusion_methods.stackmffv3 import _blend_tile

    yy, xx = np.indices((64, 64))
    blocky_mask = (((yy // 8) + (xx // 8)) % 2).astype(np.float32)
    # 5 frames: frames 0 and 4 are bright/dark extremes, frame 2 is the true middle plane.
    # Surface smoothing averages focus index 0 and 4 -> ~2 (selecting frame 2, green),
    # whereas independent probability blurring would average frames 0 & 4 (purple ghost).
    frames = [
        np.full((64, 64, 3), (240, 0, 0), dtype=np.uint8),
        np.full((64, 64, 3), (120, 120, 0), dtype=np.uint8),
        np.full((64, 64, 3), (0, 220, 0), dtype=np.uint8),
        np.full((64, 64, 3), (0, 120, 120), dtype=np.uint8),
        np.full((64, 64, 3), (0, 0, 240), dtype=np.uint8),
    ]
    probs = np.zeros((5, 64, 64), dtype=np.float32)
    probs[0] = 1.0 - blocky_mask
    probs[4] = blocky_mask

    f0_list, f8_list = [], []
    out0 = _blend_tile(probs, frames, mode, focus_callback=lambda f, _: f0_list.append(np.array(f)), smoothing=0.0)
    out8 = _blend_tile(probs, frames, mode, focus_callback=lambda f, _: f8_list.append(np.array(f)), smoothing=8.0)

    # Without smoothing: zero green channel (only frames 0 & 4 are active)
    assert float(out0[:, :, 1].mean()) < 1.0
    # With 2D focus-surface smoothing: intermediate focus index ~2 picks green frame 2!
    assert float(out8[:, :, 1].mean()) > 120.0
    assert float(np.std(f8_list[0])) < float(np.std(f0_list[0])) * 0.25


@pytest.mark.parametrize("algorithm,mode", [
    ("stackmffv2", None),
    ("stackmffv3", "soft"),
    ("stackmffv3", "hard"),
    ("stackmffv4", "soft"),
    ("stackmffv4", "hard"),
])
def test_instant_cached_resmoothing_skips_inference_and_matches_cold(algorithm, mode, monkeypatch):
    from core import multi_focus_fusion
    from fusion_methods import neural_runtime
    from fusion_methods._stackmff_focus_cache import clear_focus_cache

    clear_focus_cache()
    yy, xx = np.indices((64, 64))
    blocky = (((yy // 8) + (xx // 8)) % 2).astype(np.float32)
    frames = [
        np.full((64, 64, 3), 30, dtype=np.uint8),
        np.full((64, 64, 3), 120, dtype=np.uint8),
        np.full((64, 64, 3), 230, dtype=np.uint8),
    ]
    calls = []

    def fake_logits(planes, path, device, threads, should_cancel=None):
        calls.append(tuple(planes.shape))
        b, n, h, w = planes.shape
        out = np.zeros((b, n, h, w), dtype=np.float32)
        out[:, 0, :64, :64] = (1.0 - blocky) * 8.0
        out[:, 2, :64, :64] = blocky * 8.0
        neural_runtime.runtime_state().actual_device = "CPU"
        if "CPU" not in neural_runtime.runtime_state().job_devices:
            neural_runtime.runtime_state().job_devices.append("CPU")
        return out

    monkeypatch.setattr(multi_focus_fusion.MultiFocusFusion, "_validate_environment", lambda self: None)
    monkeypatch.setattr(neural_runtime, "logits", fake_logits)
    monkeypatch.setattr(neural_runtime, "can_use_v4_gpu_direct", lambda *a, **kw: False)

    base_params = {"smoothing": 0.0} if mode is None else {"mode": mode, "smoothing": 0.0}
    fusion = multi_focus_fusion.MultiFocusFusion(
        algorithm=algorithm, use_gpu=False, tile_enabled=False,
        exposure_match=False, fusion_parameters=base_params,
    )

    # 1. Cold pass at smoothing=0 populates the raw focus-map cache
    focus_maps = []
    out_s0 = fusion.fuse(frames, focus_callback=lambda p, _: focus_maps.append(np.array(p)))
    assert len(calls) == 1

    # 2. Tweaking smoothing to 6.0 and 18.0 reuses the cached raw focus map (0 new inferences!)
    out_s6 = fusion.fuse(frames, smoothing=6.0, focus_callback=lambda p, _: focus_maps.append(np.array(p)))
    out_s18_warm = fusion.fuse(frames, smoothing=18.0, focus_callback=lambda p, _: focus_maps.append(np.array(p)))
    assert len(calls) == 1, f"{algorithm}({mode}) should skip neural inference on cached re-smoothing"
    assert not np.array_equal(out_s0, out_s6)
    assert float(np.std(focus_maps[2])) < float(np.std(focus_maps[0])) * 0.2
    assert fusion.get_info()["device"] == "CPU"

    # 3. Cold pass directly at smoothing=18.0 produces bit-identical output to warm cached pass
    clear_focus_cache()
    out_s18_cold = fusion.fuse(frames, smoothing=18.0)
    assert len(calls) == 2
    np.testing.assert_array_equal(out_s18_warm, out_s18_cold)

    # 4. Mutating a frame invalidates the cache and triggers fresh inference
    modified = [frames[0].copy(), frames[1].copy(), frames[2].copy()]
    modified[1][10, 10] = (99, 99, 99)
    fusion.fuse(modified, smoothing=6.0)
    assert len(calls) == 3

    # 5. reset_runtime_state clears the focus cache
    neural_runtime.reset_runtime_state()
    fusion.fuse(modified, smoothing=6.0)
    assert len(calls) == 4


def test_depth_map_neural_applies_global_2d_smoothing(monkeypatch):
    from core import depth_map

    yy, xx = np.indices((32, 32))
    blocky = (((yy // 4) + (xx // 4)) % 2).astype(np.float32)
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(3)]
    seen_sigmas = []

    def fake_probs(crops, *, sigma=0.0, **_kw):
        seen_sigmas.append(float(sigma))
        probs = np.zeros((3, 32, 32), dtype=np.float32)
        probs[0] = 1.0 - blocky
        probs[2] = blocky
        return probs

    d0 = depth_map._measure_neural_tiled(frames, None, None, None, "soft", lambda m: m, 0.5, fake_probs, smoothing=0.0)
    d5 = depth_map._measure_neural_tiled(frames, None, None, None, "soft", lambda m: m, 0.5, fake_probs, smoothing=5.0)
    assert seen_sigmas == [0.5, 0.5]
    assert float(d5.std()) < float(d0.std()) * 0.3


def test_cli_smoothing_reaches_stackmff_fusion_and_depth(tmp_path, monkeypatch):
    from core import cli, depth_map, multi_focus_fusion

    seen = {}

    def fuse(fusion, *, input_source, **kwargs):
        seen["fusion"] = dict(fusion.fusion_parameters)
        return np.zeros((8, 8, 3), dtype=np.uint8)

    def focus_index(frames, method, *, parameters, **kwargs):
        seen["depth"] = dict(parameters)
        return np.zeros((8, 8), dtype=np.float32)

    monkeypatch.setattr(multi_focus_fusion.MultiFocusFusion, "_validate_environment", lambda self: None)
    monkeypatch.setattr(multi_focus_fusion.MultiFocusFusion, "fuse", fuse)
    monkeypatch.setattr(depth_map, "compute_focus_index", focus_index)

    for method, extra in [
        ("stackmffv2", []),
        ("stackmffv3", ["--ai-mode", "hard"]),
        ("stackmffv4", ["--ai-mode", "soft"]),
    ]:
        seen.clear()
        output = tmp_path / f"{method}.png"
        argv = ["-i", "in", "-o", str(output), "-m", method, "--align", "none",
                "--cpu", "--depth-map", "--param", "smoothing=25.5", *extra]
        args = cli.build_parser().parse_args(argv)
        frames = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (20, 120)]
        cli._fuse_stack_admitted_body(frames, args)
        cli._save_depth(args, str(output))
        assert seen["fusion"]["smoothing"] == 25.5
        assert seen["depth"]["smoothing"] == 25.5

    bad = cli.build_parser().parse_args([
        "-i", "in", "-o", "out.png", "-m", "stackmffv4", "--param", "smoothing=55.0",
    ])
    with pytest.raises(ValueError, match="smoothing"):
        cli._resolve_algorithm_arguments(bad)


def _reference_strip_buckets(lo, hi, count):
    lo_buckets, hi_buckets, active_strips = [], [], [[] for _ in range(count)]
    for start in range(0, lo.shape[0], 128):
        stop = min(lo.shape[0], start + 128)
        lf, hf = lo[start:stop].ravel(), hi[start:stop].ravel()
        cl = np.bincount(lf, minlength=count)
        ol = np.argsort(lf, kind="mergesort").astype(np.int32)
        offl = np.empty(count + 1, dtype=np.int64)
        offl[0] = 0
        np.cumsum(cl, out=offl[1:])
        diff_idx = np.flatnonzero(hf != lf).astype(np.int32)
        if diff_idx.size:
            hd = hf[diff_idx]
            ch = np.bincount(hd, minlength=count)
            oh = diff_idx[np.argsort(hd, kind="mergesort")]
            offh = np.empty(count + 1, dtype=np.int64)
            offh[0] = 0
            np.cumsum(ch, out=offh[1:])
        else:
            ch = np.zeros(count, dtype=np.int64)
            oh = diff_idx
            offh = np.zeros(count + 1, dtype=np.int64)
        sid = len(lo_buckets)
        lo_buckets.append((start, stop, ol, offl))
        hi_buckets.append((oh, offh))
        for layer in np.flatnonzero(cl + ch):
            active_strips[layer].append(sid)
    return lo_buckets, hi_buckets, active_strips


def test_strip_buckets_match_stable_sort_reference():
    from fusion_methods._stackmff_focus_cache import _build_strip_buckets

    rng = np.random.default_rng(20261227)
    for count in (1, 2, 3, 4, 7, 8, 9, 12):
        pos = rng.integers(0, count, (147, 29)).astype(np.float32)
        lo = np.floor(pos).astype(np.int32)
        hi = np.minimum(lo + 1, count - 1)
        got = _build_strip_buckets(lo, hi, 0, lo.shape[0], count, None)
        ref = _reference_strip_buckets(lo, hi, count)
        assert got[2] == ref[2]
        for (gs, ge, gol, goffl), (rs, re, rol, roffl) in zip(got[0], ref[0]):
            assert (gs, ge) == (rs, re)
            assert gol.dtype == rol.dtype == np.int32
            assert np.array_equal(gol, rol)
            assert np.array_equal(goffl, roffl)
        for (goh, goffh), (roh, roffh) in zip(got[1], ref[1]):
            assert goh.dtype == roh.dtype == np.int32
            assert np.array_equal(goh, roh)
            assert np.array_equal(goffh, roffh)


def _reference_blend_soft(frames, focus_map, *, out_dtype, exposure_gains=None, normalize_stack=False,
                          output_float32=False):
    from fusion_methods._stackmff_focus_cache import _convert_active_pixels

    count = len(frames)
    first_shape = frames[0].shape
    h, w = first_shape[:2]
    is_2d = len(first_shape) == 2
    channels = 1 if is_2d else first_shape[2]
    pos = np.clip(np.asarray(focus_map, dtype=np.float32), 0.0, float(count - 1))
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, count - 1)
    w_hi = (pos - lo).astype(np.float32)
    w_lo = np.float32(1.0) - w_hi
    lf, hf = lo.ravel(), hi.ravel()
    acc = np.zeros((h, w, channels), dtype=np.float32)
    acc_flat = acc.reshape(-1, channels)
    for layer, frame in enumerate(frames):
        gain = exposure_gains[layer] if exposure_gains is not None else 1.0
        pixels = np.asarray(frame)
        pf = pixels.reshape(-1) if pixels.ndim == 2 else pixels.reshape(-1, pixels.shape[2])

        def clip_pix(pix):
            if pix.ndim == 1:
                pix = pix[:, None]
            return pix

        idx = np.flatnonzero(lf == layer)
        if idx.size:
            pix = clip_pix(pf[idx])
            acc_flat[idx] += _convert_active_pixels(pix, gain, normalize_stack) * w_lo.ravel()[idx, None]
        idx = np.flatnonzero((hf == layer) & (hf != lf))
        if idx.size:
            pix = clip_pix(pf[idx])
            acc_flat[idx] += _convert_active_pixels(pix, gain, normalize_stack) * w_hi.ravel()[idx, None]
    if output_float32:
        np.clip(acc, 0.0, 255.0, out=acc)
        return acc, pos
    if out_dtype is np.uint8:
        np.clip(acc, 0.0, 255.0, out=acc)
        np.rint(acc, out=acc)
        out = np.zeros((h, w) if is_2d else (h, w, channels), dtype=np.uint8)
        out[...] = acc[:, :, 0] if is_2d else acc
        return out, pos
    np.clip(acc, 0.0, 255.0, out=acc)
    return (acc[:, :, 0] if is_2d else acc), pos


@pytest.mark.parametrize("shape,channels,frames_n,out_dtype,gains,normalize,float_out", [
    ((131, 19, 3), 3, 4, np.uint8, None, False, False),
    ((131, 19, 3), 3, 4, np.uint8, (1.0, 0.8, 1.15, 0.95), False, False),
    ((131, 19), 1, 3, np.uint8, None, False, False),
    ((131, 19, 3), 3, 3, np.float32, None, True, True),
])
def test_blend_soft_from_focus_map_matches_reference(shape, channels, frames_n, out_dtype, gains,
                                                     normalize, float_out):
    from fusion_methods._stackmff_focus_cache import _blend_soft_from_focus_map

    rng = np.random.default_rng(20261228)
    dtype = np.uint16 if normalize else np.uint8
    high = 65536 if dtype == np.uint16 else 256
    frames = [rng.integers(0, high, shape, dtype=dtype) for _ in range(frames_n)]
    focus_map = (rng.random(shape[:2], dtype=np.float32) * (frames_n - 1)).astype(np.float32)
    kwargs = dict(out_dtype=out_dtype, exposure_gains=gains, normalize_stack=normalize,
                  output_float32=float_out)
    got, got_pos = _blend_soft_from_focus_map(frames, focus_map, **kwargs)
    ref, ref_pos = _reference_blend_soft(frames, focus_map, **kwargs)
    assert np.array_equal(np.asarray(got), np.asarray(ref))
    assert np.array_equal(got_pos, ref_pos)


def test_accum_bucket_pixels_swap_rgb_and_accumulate_exact():
    from fusion_methods._stackmff_focus_cache import _accum_bucket_pixels

    rng = np.random.default_rng(20261229)
    pixels = rng.integers(0, 256, (64, 3), dtype=np.uint8)
    high = rng.integers(0, 256, (64, 3), dtype=np.uint8)
    weights = rng.random(64, dtype=np.float32)
    idx = np.array([1, 4, 9, 16, 25, 36, 49, 63], dtype=np.int32)
    acc = np.zeros((64, 3), dtype=np.float32)
    _accum_bucket_pixels(pixels, acc, idx, weights, 1.0, False, 3, True, accumulate=False)
    expected = np.zeros((64, 3), dtype=np.float32)
    expected[idx] += pixels[idx][:, ::-1].astype(np.float32) * weights[idx, None]
    assert np.array_equal(acc, expected)
    _accum_bucket_pixels(high, acc, idx, weights, 1.0, False, 3, True, accumulate=True)
    expected[idx] += high[idx][:, ::-1].astype(np.float32) * weights[idx, None]
    assert np.array_equal(acc, expected)


def test_project_backfills_smoothing_default_when_missing(tmp_path):
    from utils import project_file

    settings = {
        "method_parameters": {
            "stackmffv2": {},
            "stackmffv3": {"mode": "hard"},
            "stackmffv4": {"mode": "soft"},
        },
        "registration_parameters": {},
        "brightness_by_method": {},
    }
    project_file._normalize_algorithm_settings(settings, legacy=False)
    assert settings["method_parameters"]["stackmffv2"] == {"smoothing": 0.0}
    assert settings["method_parameters"]["stackmffv3"] == {"mode": "hard", "inference_scale": "single", "smoothing": 0.0}
    assert settings["method_parameters"]["stackmffv4"] == {"mode": "soft", "smoothing": 0.0}
    assert json.dumps(settings)


@pytest.mark.parametrize('module_name', ['stackmffv3', 'stackmffv4'])
@pytest.mark.parametrize('mode', ['soft', 'hard'])
def test_focus_only_blend_skips_rgb_loop_and_matches_smoothed(monkeypatch, module_name, mode):
    import importlib

    from fusion_methods._stackmff_focus_cache import reconstruct_from_focus_map, smooth_focus_map

    mod = importlib.import_module('fusion_methods.' + module_name)
    rng = np.random.default_rng(20261230)
    frames = [rng.integers(0, 256, (17, 19, 3), dtype=np.uint8) for _ in range(4)]
    probs = rng.random((4, 17, 19), dtype=np.float32)
    probs /= probs.sum(axis=0, keepdims=True)

    import core.frame_storage as frame_storage

    def _no_blend(*args, **kwargs):
        raise AssertionError('unsmoothed RGB blend loop must not run')

    monkeypatch.setattr(frame_storage, 'create_transient_frame', _no_blend)
    captured = []
    empty = mod._blend_tile(probs, frames, mode, None, lambda focus, scale: captured.append(focus),
                            threads=1, smoothing=0.0, _focus_only=True)
    assert empty.shape == (0, 0, 1) and empty.dtype == np.float32
    assert len(captured) == 1

    smoothing = 1.5
    smoothed = smooth_focus_map(captured[0], smoothing, normalized=False, n_frames=len(frames))
    expected, _ = reconstruct_from_focus_map(frames, smoothed, mode, normalized=False, output_float32=True)
    got = mod._blend_tile(probs, frames, mode, None, None, threads=1, smoothing=smoothing)
    assert np.array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize('module_name', ['stackmffv3', 'stackmffv4'])
def test_cold_smoothed_batch_forwards_focus_only(monkeypatch, module_name):
    import importlib

    mod = importlib.import_module('fusion_methods.' + module_name)
    seen = {}

    def _fake_blend_tile(p, f, md, sc, fc, *, threads=1, smoothing=0.0, _focus_only=False):
        seen['focus_only'] = _focus_only
        seen['smoothing'] = smoothing
        return np.zeros((1, 1, 1), dtype=np.float32)

    def _fake_batch_fuse(*args, **kwargs):
        return [args[15](None, None, 'soft', None, None, threads=1)]

    monkeypatch.setattr(mod, '_blend_tile', _fake_blend_tile)
    monkeypatch.setattr(mod.common, 'attention_batch_fuse', _fake_batch_fuse)
    batch_impl = mod._stackmffv3_batch_impl if module_name == 'stackmffv3' else mod._stackmffv4_batch_impl
    batch_impl([], 'model.onnx', False, 'soft', smoothing=0.0, _focus_only=True)
    assert seen == {'focus_only': True, 'smoothing': 0.0}
    batch_impl([], 'model.onnx', False, 'soft', smoothing=1.5, _focus_only=True)
    assert seen == {'focus_only': True, 'smoothing': 1.5}


def test_native_despike_pass1_matches_opencv():
    cv2 = pytest.importorskip('cv2')
    from core._surface_smooth import _despike_pass1_native

    yy, xx = np.indices((160, 192), dtype=np.float32)
    surface = (0.25 * yy + 0.1 * xx).astype(np.float32)
    surface[:, 96:] += np.float32(3.0)
    surface[32:48, 40:52] += np.float32(1.25)
    for iy in range(5):
        for ix in range(5):
            y = 12 + iy * 34
            x = 14 + ix * 36
            surface[y, x] += np.float32(7.0 if (iy + ix) % 2 == 0 else -6.0)

    z_range = float(surface.max() - surface.min())
    floor_scale = np.float32(max(1e-4, 0.03 * z_range))
    ceil_scale = np.float32(max(1e-4, 0.12 * z_range))

    got = _despike_pass1_native(surface, floor_scale, ceil_scale)
    if got is None:
        pytest.skip('native surface_smooth extension is unavailable')

    med5 = cv2.medianBlur(surface, 5)
    residual = np.abs(surface - med5)
    local_mad = cv2.medianBlur(residual, 5)
    thresh = np.clip(np.float32(2.5 * 1.4826) * local_mad, floor_scale, ceil_scale)
    spikes = residual > thresh
    expected = surface.copy()
    expected[spikes] = med5[spikes]

    assert np.count_nonzero(spikes) > 0
    assert np.isfinite(got).all()
    assert float(np.max(np.abs(got - expected))) < 1e-5
