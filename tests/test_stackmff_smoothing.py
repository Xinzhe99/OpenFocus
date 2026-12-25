"""Tests for opt-in focus-map smoothing across StackMFF V2, V3, and V4."""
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
    assert sm.maximum == 10.0
    assert resolve_fusion_parameters(method)["smoothing"] == 0.0
    assert resolve_fusion_parameters(method, {"smoothing": 2.5})["smoothing"] == 2.5
    assert spec.depth is not None
    assert "smoothing" in {p.key for p in spec.depth.parameters}


def test_stackmff_v1_does_not_declare_smoothing():
    assert get_fusion("stackmff").parameters == ()


def test_filename_template_omits_zero_ai_smoothing_and_includes_positive():
    assert format_fusion_params_tag("stackmffv2", {"smoothing": 0.0}) == ""
    assert format_fusion_params_tag("stackmffv2", {"smoothing": 2.5}) == "S2.5"
    assert format_fusion_params_tag("stackmffv3", {"mode": "soft", "inference_scale": "single", "smoothing": 0.0}) == "soft"
    assert format_fusion_params_tag("stackmffv3", {"mode": "hard", "inference_scale": "dual", "smoothing": 3.0}) == "S3_hard_dual"
    assert format_fusion_params_tag("stackmffv4", {"mode": "soft", "smoothing": 0.0}) == "soft"
    assert format_fusion_params_tag("stackmffv4", {"mode": "hard", "smoothing": 1.5}) == "S1.5_hard"


def test_v2_smooth_depth_noop_at_zero_and_reduces_block_grid():
    from fusion_methods.stackmff_v2 import _smooth_depth

    yy, xx = np.indices((32, 32))
    # 4x4 block checkerboard mimicking patch-head grid artifacts in a flat region
    blocky = (((yy // 4) + (xx // 4)) % 2).astype(np.float32) * 0.4 + 0.3
    out0 = _smooth_depth(blocky, 0.0)
    np.testing.assert_array_equal(out0, blocky)

    smoothed = _smooth_depth(blocky, 2.0)
    assert smoothed.dtype == np.float32
    assert float(smoothed.min()) >= 0.0 and float(smoothed.max()) <= 1.0
    # Spatial variation (4x4 grid contrast) drops dramatically
    assert float(smoothed.std()) < float(blocky.std()) * 0.5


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
    # With smoothing=2.0, intermediate frame 1 appears instead of harsh 0/2 checkerboard jumps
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


@pytest.mark.parametrize("mod_name", ["fusion_methods.stackmffv3", "fusion_methods.stackmffv4"])
def test_v3_v4_effective_sigma_and_smoothing_forwarding(mod_name, monkeypatch):
    import importlib
    from fusion_methods import neural_runtime

    mod = importlib.import_module(mod_name)
    assert mod._effective_sigma("hard", 0.0) == 0.0
    assert mod._effective_sigma("soft", 0.0) == mod.SOFT_SIGMA
    assert mod._effective_sigma("hard", 2.0) == 2.0
    assert mod._effective_sigma("soft", 2.0) == mod.SOFT_SIGMA + 2.0

    seen_sigmas = []

    def fake_probs(planes, model, device, threads, sigma, cancel=None, **kw):
        seen_sigmas.append(float(sigma))
        b, n, h, w = planes.shape
        out = np.full((b, n, h, w), 1.0 / n, dtype=np.float32)
        return out

    monkeypatch.setattr(neural_runtime, "probabilities", fake_probs)
    dummy = np.zeros((1, 2, 64, 64), dtype=np.float32)
    if mod_name.endswith("v3"):
        mod._probabilities(dummy, "m", "CPU", "hard", None, 1, "single", smoothing=0.0)
        mod._probabilities(dummy, "m", "CPU", "hard", None, 1, "single", smoothing=2.5)
        mod._probabilities(dummy, "m", "CPU", "soft", None, 1, "single", smoothing=1.5)
    else:
        mod._probabilities(dummy, "m", "CPU", "hard", None, 1, smoothing=0.0)
        mod._probabilities(dummy, "m", "CPU", "hard", None, 1, smoothing=2.5)
        mod._probabilities(dummy, "m", "CPU", "soft", None, 1, smoothing=1.5)
    assert seen_sigmas == [0.0, 2.5, mod.SOFT_SIGMA + 1.5]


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
                "--cpu", "--depth-map", "--param", "smoothing=2.5", *extra]
        args = cli.build_parser().parse_args(argv)
        frames = [np.full((8, 8, 3), v, dtype=np.uint8) for v in (20, 120)]
        cli._fuse_stack_admitted_body(frames, args)
        cli._save_depth(args, str(output))
        assert seen["fusion"]["smoothing"] == 2.5
        assert seen["depth"]["smoothing"] == 2.5

    bad = cli.build_parser().parse_args([
        "-i", "in", "-o", "out.png", "-m", "stackmffv4", "--param", "smoothing=12.0",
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
