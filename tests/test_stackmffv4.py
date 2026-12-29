"""Integration, memory-planning, and UI visibility tests for StackMFF V4 Flash."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent
V4_ONNX = ROOT / "weights" / "stackmff_v4_flash.onnx"
V4_PTH = ROOT / "weights" / "stackmff_v4_flash.pth"
V4_ONNX_SHA256 = "1623a4fd98ac75118bcbda7fb23391de2848f4b90d5654c1c8f6e0e633bb49db"
V4_PTH_SHA256 = "f113d229985bf5c71be43a8eff7d512fcbd8c1dd3463e29e35d3d1abdc9d244a"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _synthetic_stack(n: int = 3, h: int = 96, w: int = 128, dtype=np.uint8):
    rng = np.random.default_rng(2026)
    base_colors = [
        np.array([30, 120, 210], dtype=np.float32),
        np.array([200, 60, 40], dtype=np.float32),
        np.array([40, 190, 90], dtype=np.float32),
    ]
    frames = []
    yy, xx = np.mgrid[0:h, 0:w]
    for idx in range(n):
        col = base_colors[idx % len(base_colors)]
        canvas = np.zeros((h, w, 3), dtype=np.float32) + col[None, None, :] * 0.25
        cx = int(w * (idx + 0.5) / n)
        mask = np.exp(-((xx - cx) ** 2 + (yy - h // 2) ** 2) / (2 * (min(h, w) * 0.22) ** 2))
        texture = 0.5 + 0.5 * np.sin(xx * 0.55) * np.cos(yy * 0.55)
        signal = col[None, None, :] * 0.45 + texture[:, :, None] * 110.0 * mask[:, :, None]
        noise = rng.normal(0.0, 2.0, size=(h, w, 3))
        arr = np.clip(canvas * (1.0 - mask[:, :, None]) + signal + noise, 0, 255)
        if dtype == np.uint16:
            frames.append((arr * 257.0).astype(np.uint16))
        else:
            frames.append(arr.astype(np.uint8))
    return frames


def test_v4_weights_integrity_and_single_file_onnx_signature():
    ort = pytest.importorskip("onnxruntime")

    assert V4_ONNX.is_file()
    assert V4_PTH.is_file()
    assert not Path(str(V4_ONNX) + ".data").exists()
    assert _sha256(V4_ONNX) == V4_ONNX_SHA256
    assert _sha256(V4_PTH) == V4_PTH_SHA256

    sess = ort.InferenceSession(str(V4_ONNX), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    outputs = sess.get_outputs()
    assert [i.name for i in inputs] == ["input"]
    assert [o.name for o in outputs] == ["logits"]
    assert len(inputs[0].shape) == 4
    assert len(outputs[0].shape) == 4


def test_v4_pytorch_module_matches_expected_shape():
    torch = pytest.importorskip("torch")
    from core.models.stackmff_v4.network import StreamFocusNet

    model = StreamFocusNet()
    x = torch.rand(1, 3, 64, 64)
    y = model(x)
    assert y.shape == (1, 3, 64, 64)


@pytest.mark.parametrize('layers', [2, 5])
def test_v4_released_checkpoint_can_reuse_the_input_buffer(layers):
    torch = pytest.importorskip('torch')
    from core.inference_worker import _load_torch_model
    from core.models.stackmff_v4.network import load_checkpoint

    x = torch.from_numpy(np.random.default_rng(217).random((1, layers, 64, 64), dtype=np.float32))
    predict = _load_torch_model(V4_ONNX_SHA256, 'cpu', bounded_workspace=True)
    with torch.inference_mode():
        reference = load_checkpoint(str(V4_PTH), torch.device('cpu')).forward_logits(x)
        logits = predict(x)
        shared = x.clone()
        actual = predict(shared, out=shared)
        assert actual is shared
        torch.testing.assert_close(logits, reference, rtol=1e-4, atol=2e-5)
        torch.testing.assert_close(actual, logits, rtol=0, atol=0)


def test_tensorrt_specialization_preserves_v4_prototype_softmax():
    pytest.importorskip('onnx')
    ort = pytest.importorskip("onnxruntime")
    from core.inference_tensorrt import _specialize

    x = np.random.default_rng(217).random((1, 5, 64, 64), dtype=np.float32)
    graph = V4_ONNX.read_bytes()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    original = ort.InferenceSession(graph, options, providers=['CPUExecutionProvider'])
    specialized = ort.InferenceSession(_specialize(graph, x.shape, True), options,
                                       providers=['CPUExecutionProvider'])
    np.testing.assert_allclose(specialized.run(None, {'input': x})[0],
                               original.run(None, {'input': x})[0], rtol=1e-4, atol=2e-5)


def test_v4_registry_flags_and_legacy_separation():
    from core.algorithms import fusion_algorithms, get_fusion

    v4 = get_fusion("stackmffv4")
    assert v4.family == "stackmff"
    assert v4.experimental is True
    assert v4.legacy is False
    assert v4.order_sensitive is False
    assert v4.weights == "weights/stackmff_v4_flash.onnx"

    ids = [spec.id for spec in fusion_algorithms()]
    assert ids.index("stackmffv4") < ids.index("stackmffv3")
    for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
        spec = get_fusion(legacy_id)
        assert spec.legacy is True


def test_v4_single_scale_inference_hard_provenance_and_permutation_equivariance(monkeypatch):
    from fusion_methods import neural_runtime, stackmffv4

    frames = _synthetic_stack(n=3, h=64, w=64, dtype=np.uint8)

    # Count ORT logits evaluations to prove single-scale scales=(1.0,) runs 1 pass per tile.
    call_count = {"n": 0}
    orig_logits = neural_runtime.logits

    def _counting_logits(*args, **kwargs):
        call_count["n"] += 1
        return orig_logits(*args, **kwargs)

    monkeypatch.setattr(neural_runtime, "logits", _counting_logits)

    soft = stackmffv4._stackmffv4_impl(
        frames, None, str(V4_ONNX), use_gpu=False, mode="soft", thread_count=1
    )
    assert call_count["n"] == 1
    assert soft.shape == frames[0].shape
    assert soft.dtype == np.uint8

    hard = stackmffv4._stackmffv4_impl(
        frames, None, str(V4_ONNX), use_gpu=False, mode="hard", thread_count=1
    )
    assert hard.shape == frames[0].shape
    assert hard.dtype == np.uint8
    matches_any = np.zeros(hard.shape[:2], dtype=bool)
    for frame in frames:
        matches_any |= np.all(hard == frame, axis=2)
    assert bool(np.all(matches_any))

    # Order-invariant: reversed stack must yield virtually identical fused output.
    soft_rev = stackmffv4._stackmffv4_impl(
        list(reversed(frames)), None, str(V4_ONNX), use_gpu=False, mode="soft", thread_count=1
    )
    max_diff = int(np.max(np.abs(soft.astype(np.int32) - soft_rev.astype(np.int32))))
    assert max_diff <= 1


def test_v4_uint16_and_depth_map(qapp):
    from core.depth_map import compute_focus_index
    from ui.workers import RenderWorker

    values = (np.arange(65 * 67, dtype=np.uint16).reshape(65, 67) * 11 + 1001)
    frame = np.repeat(values[..., None], 3, axis=2)
    frames_16 = [frame, frame.copy()]
    emitted = {}
    worker = RenderWorker(
        raw_images=frames_16,
        aligned_images=[],
        is_images_aligned=False,
        algorithm="stackmffv4",
        fusion_parameters={"mode": "hard"},
        use_gpu=False,
        thread_count=1,
        exposure_match=False,
        tile_enabled=False,
    )
    worker.finished_signal.connect(lambda *args: emitted.setdefault("result", args[1]))
    worker.run()
    fused_16 = emitted["result"]
    assert fused_16.dtype == np.uint16
    np.testing.assert_array_equal(fused_16, frame)
    assert np.any(fused_16 % 257), "true 16-bit low bits must be preserved"

    depth = compute_focus_index(
        _synthetic_stack(n=3, h=64, w=64, dtype=np.uint16),
        "stackmffv4",
        use_gpu=False,
        thread_count=1,
    )
    assert depth.dtype == np.float32
    assert depth.shape == (64, 64)
    assert 0.0 <= float(depth.min()) <= float(depth.max()) <= 1.0


def test_v4_deep_stack_native_cuda_estimate_supports_larger_tiles():
    from fusion_methods.neural_runtime import (
        estimate_inference_bytes,
        estimate_linear_device_bytes,
    )

    q_cuda = estimate_inference_bytes(120, 512, 512, 'TORCH_CUDA')
    lin_cuda = estimate_linear_device_bytes(120, 512, 512, 'TORCH_CUDA')
    assert lin_cuda * 5 < q_cuda
    assert estimate_linear_device_bytes(500, 512, 512, 'TORCH_CUDA') == lin_cuda


def test_legacy_features_toggle_controls_ui_visibility(qapp, monkeypatch, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from dialogs.batch import BatchProcessingDialog
    from dialogs.compare import CompareDialog
    from dialogs.depthmap import DepthMapDialog
    from dialogs.watch_folder import WatchFolderDialog
    from locales import trans
    from main import OpenFocus
    from utils import recovery, settings_store

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("ui/first_run_done", True)
    settings.setValue("updates/last_check_epoch", 9999999999)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(recovery, "_base_dir", lambda: str(tmp_path / "recovery"))

    w = OpenFocus()
    w._stackmff_available = True
    w.apply_experimental_features()
    w.apply_legacy_features()
    try:
        assert not w.legacy_features
        # Main window: V4 visible (experimental); V1-V3 hidden by default.
        v4_idx = w.combo_fusion.findData("stackmffv4")
        assert v4_idx >= 0
        assert not w.combo_fusion.model().item(v4_idx).isEnabled()
        assert trans.t("experimental_label") in w.combo_fusion.itemText(v4_idx)
        for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
            assert w.combo_fusion.findData(legacy_id) < 0

        for dlg_cls, attr in (
            (BatchProcessingDialog, "fusion_combo"),
            (WatchFolderDialog, "fusion_combo"),
            (DepthMapDialog, "method_combo"),
        ):
            dlg = dlg_cls(w)
            combo = getattr(dlg, attr)
            assert combo.findData("stackmffv4") >= 0
            for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
                assert combo.findData(legacy_id) < 0
            dlg.close()
            dlg.deleteLater()

        cmp_dlg = CompareDialog(w)
        assert "stackmffv4" in cmp_dlg._checks
        for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
            assert legacy_id not in cmp_dlg._checks
        cmp_dlg.reject()
        cmp_dlg.deleteLater()

        # Enabling Legacy Features in Advanced Settings reveals & unlocks V1-V3 without experimental_features.
        adv = AdvancedSettingsDialog(w)
        adv.chk_legacy_features.setChecked(True)
        adv._apply()
        assert w.legacy_features is True
        assert w.experimental_features is False
        for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
            idx = w.combo_fusion.findData(legacy_id)
            assert idx >= 0
            assert w.combo_fusion.model().item(idx).isEnabled()
            assert trans.t("legacy_label") in w.combo_fusion.itemText(idx)

        w.set_fusion_method("stackmffv3")
        assert w.current_fusion_method() == "stackmffv3"

        # Turning Legacy Features off hides V1-V3 again and falls back to OpenFocus B when experimental features are off.
        adv2 = AdvancedSettingsDialog(w)
        adv2.chk_legacy_features.setChecked(False)
        adv2._apply()
        assert w.legacy_features is False
        assert w.current_fusion_method() == "openfocus_b"
        for legacy_id in ("stackmffv3", "stackmffv2", "stackmff"):
            assert w.combo_fusion.findData(legacy_id) < 0
    finally:
        w._force_quit = True
        w.close()
        w.deleteLater()
        qapp.processEvents()


def test_legacy_features_toggle_is_product_and_series_generic():
    from locales import trans

    assert len(trans.PACK_ORDER) == 12
    for code in trans.PACK_ORDER:
        label = trans.translations[code].get("legacy_features", "")
        assert label
        assert "StackMFF" not in label, f"{code}: legacy_features should stay generic, got {label!r}"


def test_v4_cuda_target_block_and_needs_tiles_admission(monkeypatch):
    from core.algorithm_adapters import stackmffv4_needs_tiles
    from core.models.attention_workspace import v4_cuda_target_block
    from core import resource_policy as policy

    assert v4_cuda_target_block(1024, 1104, 1608, "TORCH_CUDA") == 1024
    assert v4_cuda_target_block(1024, 2160, 3840, "TORCH_CUDA") == 1408
    assert v4_cuda_target_block(1024, 1800, 3000, "TORCH_CUDA") == 1408
    assert v4_cuda_target_block(1024, 1200, 3000, "TORCH_CUDA") == 1200
    assert v4_cuda_target_block(512, 2160, 3840, "TORCH_CUDA") == 512
    assert v4_cuda_target_block(1024, 2160, 3840, "DIRECTML") == 1024

    snap_cuda = policy.ResourceSnapshot(
        available_ram=16 * 1024**3, total_ram=32 * 1024**3,
        free_vram=64 * 1024**3, total_vram=64 * 1024**3, device_kind="TORCH_CUDA",
    )
    snap_dml = policy.ResourceSnapshot(
        available_ram=16 * 1024**3, total_ram=32 * 1024**3,
        free_vram=64 * 1024**3, total_vram=64 * 1024**3, device_kind="DIRECTML",
    )
    monkeypatch.setattr(policy, "probe_resources", lambda dev="CPU": snap_cuda if dev == "TORCH_CUDA" else snap_dml)

    coral_frames = [
        SimpleNamespace(shape=(1104, 1608, 3), ndim=3, dtype=np.dtype(np.uint8), nbytes=1104 * 1608 * 3)
    ] * 29
    uhd_frames = [
        SimpleNamespace(shape=(2160, 3840, 3), ndim=3, dtype=np.dtype(np.uint8), nbytes=2160 * 3840 * 3)
    ] * 30
    assert stackmffv4_needs_tiles(coral_frames, 2048, device="TORCH_CUDA") is False
    assert stackmffv4_needs_tiles(coral_frames, 2048, device="DIRECTML") is True
    # UHD fits the O(1)-VRAM native streaming path, so CUDA keeps whole frames.
    assert stackmffv4_needs_tiles(uhd_frames, 2048, device="TORCH_CUDA") is False


def test_can_use_v4_gpu_direct_respects_monkeypatched_hooks(monkeypatch):
    from fusion_methods import neural_runtime as rt

    v4_path = str(V4_ONNX)
    v3_path = str(ROOT / "weights" / "stackmff_v3_final.onnx")
    assert rt.can_use_v4_gpu_direct(v4_path, "TORCH_CUDA") is True
    assert rt.can_use_v4_gpu_direct(v4_path, "DIRECTML") is False
    assert rt.can_use_v4_gpu_direct(v3_path, "TORCH_CUDA") is False
    assert rt.can_use_v4_gpu_direct(None, "TORCH_CUDA") is False

    for attr in ("logits", "_run_native", "softmax_inplace", "_run_softmax_inplace"):
        monkeypatch.setattr(rt, attr, lambda *a, **k: None)
        assert rt.can_use_v4_gpu_direct(v4_path, "TORCH_CUDA") is False
        monkeypatch.undo()
    assert rt.can_use_v4_gpu_direct(v4_path, "TORCH_CUDA") is True


def test_tile_sources_zero_copy_strided_views_match_contiguous():
    from fusion_methods import neural_common, stackmffv3

    rng = np.random.default_rng(7)
    full_u8 = [rng.integers(0, 256, (96, 128, 3), dtype=np.uint8) for _ in range(3)]
    coords = (16, 12, 81, 75)
    views = neural_common.tile_sources(full_u8, coords)
    assert all(isinstance(v, np.ndarray) and not v.flags.c_contiguous for v in views)
    contigs = [np.ascontiguousarray(v) for v in views]

    dst_v = np.empty((1, len(views), 64, 80), dtype=np.float32)
    dst_c = np.empty_like(dst_v)
    for i, (v, c) in enumerate(zip(views, contigs)):
        neural_common.write_luma_plane_fast(v, dst_v[0, i], False, ph=1, pw=15, pad_mode="reflect")
        neural_common.write_luma_plane_fast(c, dst_c[0, i], False, ph=1, pw=15, pad_mode="reflect")
    np.testing.assert_array_equal(dst_v, dst_c)

    probs = np.full((3, 63, 65), 1.0 / 3.0, dtype=np.float32)
    soft_v = stackmffv3._blend_tile(probs, views, "soft", threads=1)
    soft_c = stackmffv3._blend_tile(probs, contigs, "soft", threads=1)
    np.testing.assert_allclose(soft_v, soft_c, rtol=0, atol=1e-6)
    hard_v = stackmffv3._blend_tile(probs, views, "hard", threads=1)
    hard_c = stackmffv3._blend_tile(probs, contigs, "hard", threads=1)
    np.testing.assert_array_equal(hard_v, hard_c)


def test_fuse_v4_native_dispatch_and_fallback(monkeypatch):
    from fusion_methods import neural_runtime as rt
    from fusion_methods.inference_client import WorkerError

    frames = _synthetic_stack(n=3, h=32, w=48, dtype=np.uint8)
    calls = []

    class _FakeWorker:
        ops = ("run", "fuse_v4")

        def fuse_v4(self, device, model, planes, cache, **kw):
            buf = np.empty(kw["shape"], dtype=kw["dtype"])
            kw["fill_fn"](buf)
            calls.append((device, kw["mode"], kw["sigma"], kw["want_focus"], buf.copy()))
            fused = np.full((32, 48, 3), 77.0, dtype=np.float32)
            focus = np.full((32, 48), 5.0, dtype=np.float32) if kw["want_focus"] else None
            return fused, focus

    fake = _FakeWorker()
    monkeypatch.setattr(rt, "_acquire_native_worker", lambda *a, **k: fake)
    monkeypatch.setattr(rt, "_memory_refusal", lambda *a, **k: None)

    out = rt.fuse_v4_native(
        frames, str(V4_ONNX), "TORCH_CUDA", "soft", 0.5, None,
        want_focus=True, threads=1,
    )
    assert out is not None
    fused, focus = out
    assert fused.shape == (32, 48, 3) and focus.shape == (32, 48)
    assert calls[0][1:4] == ("soft", 0.5, True)
    np.testing.assert_array_equal(calls[0][4], np.stack(frames, axis=0))

    fake.ops = ("run",)
    assert rt.fuse_v4_native(frames, str(V4_ONNX), "TORCH_CUDA", "soft", 0.5, None) is None

    fake.ops = ("run", "fuse_v4")

    def _raise_err(*a, **k):
        raise WorkerError("mock failure")

    fake.fuse_v4 = _raise_err
    rt._FAILED_SHAPES.clear()
    assert rt.fuse_v4_native(frames, str(V4_ONNX), "TORCH_CUDA", "soft", 0.5, None) is None
    rt._FAILED_SHAPES.clear()


def test_v4_torch_streaming_and_direct_fuse_parity():
    torch = pytest.importorskip("torch")
    from core.models.stackmff_v4.network import (
        HalfScaleCrossPlane,
        StreamingCrossPlane,
        _choose_v4_cuda_strategy,
        _pad_4d_to_align,
        load_checkpoint,
        smooth_probs_gpu,
    )

    # Strategy bounds stay within WDDM cap on 8 GiB cards while keeping e2_f4 cache for 1408 tiles.
    gib = 1024**3
    assert _choose_v4_cuda_strategy(
        30, 1408, 1408, 1, int(7.5 * gib), total_bytes=8 * gib, extra_output_bytes=30 * 1408 * 1408 * 4,
    ) == (2, "e2_f4")
    assert _choose_v4_cuda_strategy(29, 1104, 1608, 1, int(7.5 * gib), total_bytes=8 * gib) == (2, "e2_f4")
    assert _choose_v4_cuda_strategy(30, 1024, 1024, 1, int(7.5 * gib), total_bytes=8 * gib) == (4, "all")

    def _np_gaussian_smooth(probs_nhw: np.ndarray, sigma: float = 0.5) -> np.ndarray:
        r = max(1, int(round(3.0 * sigma)))
        ax = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (ax / sigma) ** 2)
        k /= k.sum()
        p = np.pad(probs_nhw, ((0, 0), (r, r), (r, r)), mode="edge")
        tmp = sum(k[i] * p[:, i:i + probs_nhw.shape[1], :] for i in range(len(k)))
        out = sum(k[i] * tmp[:, :, i:i + probs_nhw.shape[2]] for i in range(len(k)))
        out /= np.maximum(out.sum(axis=0, keepdims=True), 1e-12)
        return out.astype(np.float32)

    torch.manual_seed(0)
    model = load_checkpoint(str(V4_PTH), torch.device("cpu")).eval()
    for mod, ch in ((model.half_cross_blk, model.half_cross_blk.dim),
                    (model.cross_layers[0], model.cross_layers[0].dim)):
        x = torch.randn(1, 4, ch, 16, 16)
        st = mod.init_state(1, 16, 16, torch.device("cpu"))
        mod.accumulate(st, x[:, :2])
        mod.accumulate(st, x[:, 2:])
        s = mod.finalize_summary(st)
        y = mod.apply_chunk(x[:, :2], s)
        assert y.shape == (1, 2, ch, 16, 16)
        assert torch.isfinite(y).all()
    frames_np = np.stack(_synthetic_stack(n=5, h=48, w=64, dtype=np.uint8), axis=0)
    gray = np.stack([
        (0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]) / 255.0
        for f in frames_np
    ], axis=0).astype(np.float32)
    x_cpu = torch.from_numpy(gray).unsqueeze(0)

    logits_none = model.stream_logits(x_cpu, chunk_size=2, cache_features="none")
    logits_e2 = model.stream_logits(x_cpu, chunk_size=2, cache_features="e2_f4")
    logits_all = model.stream_logits(x_cpu, chunk_size=2, cache_features="all")
    torch.testing.assert_close(logits_e2, logits_none, rtol=1e-4, atol=2e-5)
    torch.testing.assert_close(logits_all, logits_none, rtol=1e-4, atol=2e-5)

    x_pad64 = _pad_4d_to_align(x_cpu.squeeze(0).unsqueeze(1), 48, 64).squeeze(1).unsqueeze(0)
    logits_pad64 = model.stream_logits(x_pad64, chunk_size=2, cache_features="none")[:, :, :48, :64]
    probs_ref = logits_pad64.softmax(dim=1).numpy()[0]
    probs_ref_sm = _np_gaussian_smooth(probs_ref, sigma=0.5)
    probs_gpu_sm = smooth_probs_gpu(logits_pad64.softmax(dim=1), sigma=0.5).numpy()[0]
    np.testing.assert_allclose(probs_gpu_sm, probs_ref_sm, rtol=1e-4, atol=1e-4)

    frames_t = torch.from_numpy(frames_np)
    # Soft sigma=0.5 (Path 3a) + want_focus (uses reflect-64 padding parity)
    fused_a, focus_a = model.stream_fuse_v4(
        frames_t, mode="soft", sigma=0.5, bgr=True, want_focus=True,
        chunk_size=2, cache_features="all",
    )
    # Reflect-64 padding invariance without cross-crop Gaussian blur (sigma=0.0).
    pad_np = np.pad(frames_np, ((0, 0), (0, 16), (0, 0), (0, 0)), mode="reflect")
    fused_s0, focus_s0 = model.stream_fuse_v4(
        frames_t, mode="soft", sigma=0.0, bgr=True, want_focus=True,
        chunk_size=2, cache_features="all",
    )
    fused_p64, focus_p64 = model.stream_fuse_v4(
        torch.from_numpy(pad_np), mode="soft", sigma=0.0, bgr=True, want_focus=True,
        chunk_size=2, cache_features="all",
    )
    np.testing.assert_allclose(fused_s0.numpy(), fused_p64[:48, :64].numpy(), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(focus_s0.numpy(), focus_p64[:48, :64].numpy(), rtol=1e-4, atol=1e-4)

    ref_soft = np.einsum("nhw,nhwc->hwc", probs_ref_sm, frames_np.astype(np.float32))
    idx_arr = np.arange(len(frames_np), dtype=np.float32)[:, None, None]
    ref_focus = np.sum(probs_ref_sm * idx_arr, axis=0)
    np.testing.assert_allclose(fused_a.numpy(), ref_soft, rtol=1e-3, atol=0.15)
    np.testing.assert_allclose(focus_a.numpy(), ref_focus, rtol=1e-3, atol=0.05)

    # Grayscale [N, H, W, 1] + float32 path
    gray_f32 = (gray * 255.0)[..., None].astype(np.float32)
    fused_g, _ = model.stream_fuse_v4(torch.from_numpy(gray_f32), mode="soft", sigma=0.0, bgr=True, chunk_size=2)
    ref_g = np.einsum("nhw,nhwc->hwc", probs_ref, gray_f32)
    np.testing.assert_allclose(fused_g.numpy(), ref_g, rtol=1e-3, atol=0.05)

    # Hard mode + uint16 low-bit preservation (use 64x64 and 32x48 shapes)
    u16_stack = np.stack(_synthetic_stack(n=3, h=32, w=48, dtype=np.uint16), axis=0)
    fused_u16, focus_u16 = model.stream_fuse_v4(
        torch.from_numpy(u16_stack), mode="hard", sigma=0.0, bgr=True, want_focus=True, chunk_size=2,
    )
    assert fused_u16.shape == (32, 48, 3) and focus_u16.shape == (32, 48)
    assert float(fused_u16.max()) <= 255.0 + 1e-3

    # Soft sigma=0.0 online path
    fused_0, _ = model.stream_fuse_v4(frames_t, mode="soft", sigma=0.0, chunk_size=2)
    ref_0 = np.einsum("nhw,nhwc->hwc", probs_ref, frames_np.astype(np.float32))
    np.testing.assert_allclose(fused_0.numpy(), ref_0, rtol=1e-3, atol=0.05)

    if torch.cuda.is_available():
        m_fp16 = load_checkpoint(str(V4_PTH), torch.device("cuda"), dtype=torch.float16).eval()
        f_cuda, _ = m_fp16.stream_fuse_v4(frames_t, mode="soft", sigma=0.5, chunk_size=2)
        assert torch.isfinite(f_cuda).all()
        assert float((f_cuda - fused_a).abs().mean()) < 0.25
        assert float((f_cuda - fused_a).abs().max()) < 5.0
        # Verify 48x64 matches reflect-padded 64x64 under CUDA FP16 without cross-crop blur.
        f_cuda48_s0, foc_cuda48_s0 = m_fp16.stream_fuse_v4(
            frames_t, mode="soft", sigma=0.0, want_focus=True, chunk_size=2,
        )
        f_cuda64_s0, foc_cuda64_s0 = m_fp16.stream_fuse_v4(
            torch.from_numpy(pad_np), mode="soft", sigma=0.0, want_focus=True, chunk_size=2,
        )
        assert float((f_cuda48_s0 - f_cuda64_s0[:48, :64]).abs().max()) < 0.05
        assert float((foc_cuda48_s0 - foc_cuda64_s0[:48, :64]).abs().max()) < 0.01
        # Force Path 3b (O(1)-VRAM blurred streaming) by capping effective free VRAM below logits buffer size.
        orig_mem_info = torch.cuda.mem_get_info
        orig_mem_res = torch.cuda.memory_reserved
        torch.cuda.mem_get_info = lambda *_a: (1 << 20, 8 << 30)
        torch.cuda.memory_reserved = lambda *_a: 0
        try:
            f_3b, foc_3b = m_fp16.stream_fuse_v4(
                frames_t, mode="soft", sigma=0.5, want_focus=True, chunk_size=2,
            )
        finally:
            torch.cuda.mem_get_info = orig_mem_info
            torch.cuda.memory_reserved = orig_mem_res
        assert torch.isfinite(f_3b).all()
        assert float((f_3b - f_cuda).abs().max()) < 0.05
        assert float((foc_3b - focus_a).abs().max()) < 0.15


def test_v4_native_worker_error_and_resource_limit_keep_cuda_run_fallback(monkeypatch):
    from types import SimpleNamespace
    from core.resource_policy import ResourceLimitError
    from fusion_methods import neural_runtime
    from fusion_methods.inference_client import WorkerError
    from fusion_methods.neural_common import attention_inference_bytes

    assert attention_inference_bytes(
        30, 1104, 1608, 3, "TORCH_CUDA", linear_layers=True
    )[0] >= 1_218_560_000

    frames = _synthetic_stack(n=3, h=64, w=64, dtype=np.uint8)
    model_path = str(V4_PTH) if V4_PTH.is_file() else __file__
    neural_runtime.start_inference_job()

    class _FakeWorker:
        ops = ("run", "fuse_v4")
        backends = ("TORCH_CUDA",)
        process = SimpleNamespace(pid=99999)

        def fuse_v4(self, *_args, **_kwargs):
            raise WorkerError("simulated fuse_v4 failure")

    monkeypatch.setattr(neural_runtime, "can_use_v4_gpu_direct", lambda *_a: True)
    monkeypatch.setattr(neural_runtime, "_memory_refusal", lambda *_a, **_kw: None)
    monkeypatch.setattr(neural_runtime, "_acquire_native_worker", lambda *_a, **_kw: _FakeWorker())

    try:
        assert neural_runtime.fuse_v4_native(frames, model_path, "TORCH_CUDA", "soft", 0.5, None) is None
        key = (os.path.abspath(model_path), (3, 64, 64), "TORCH_CUDA")
        assert key in neural_runtime._FAILED_V4_FUSE_SHAPES
        assert key not in neural_runtime._FAILED_SHAPES

        def _raise_limit(*_args, **_kwargs):
            raise ResourceLimitError("mapped allocation denied")

        neural_runtime.start_inference_job()
        monkeypatch.setattr(neural_runtime, "_acquire_native_worker", _raise_limit)
        assert neural_runtime.fuse_v4_native(frames, model_path, "TORCH_CUDA", "soft", 0.5, None) is None
    finally:
        neural_runtime.start_inference_job()
