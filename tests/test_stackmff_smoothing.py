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
