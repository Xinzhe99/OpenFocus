"""Tests for the zero-dependency native C++17 + OpenCL StackMFF V1-V4 inference engine."""
from pathlib import Path
import sys
import numpy as np
import pytest

from core import _openfocus_native as native
from fusion_methods import neural_runtime
from utils.weights import weights_path


def _ort_logits(onnx_path: str, planes_nhw: np.ndarray, *, pad64: bool = True) -> np.ndarray:
    ort = pytest.importorskip('onnxruntime')
    h, w = planes_nhw.shape[-2:]
    inp = planes_nhw
    if pad64:
        ph, pw = (-h) % 64, (-w) % 64
        if ph or pw:
            mode = 'reflect' if ph < h and pw < w else 'edge'
            inp = np.pad(inp, ((0, 0), (0, ph), (0, pw)), mode=mode)
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    out = sess.run(['logits'], {'input': inp[None].astype(np.float32)})[0][0]
    return out[:, :h, :w]


def _softmax(logits_nhw: np.ndarray) -> np.ndarray:
    m = logits_nhw.max(axis=0, keepdims=True)
    e = np.exp(logits_nhw - m)
    return e / e.sum(axis=0, keepdims=True)


def test_native_info_and_arch_detection(tmp_path):
    info = native.stackmff_native_info()
    assert isinstance(info, dict)
    assert 'gpu_available' in info and 'gpu_name' in info and 'gpu_vram_bytes' in info
    assert native.stackmff_detect_arch(weights_path('stackmff_final.onnx')) == 'v123'
    assert native.stackmff_detect_arch(weights_path('stackmff_v2_final.onnx')) == 'v123'
    assert native.stackmff_detect_arch(weights_path('stackmff_v3_final.onnx')) == 'v123'
    assert native.stackmff_detect_arch(weights_path('stackmff_v4_flash.onnx')) == 'v4'
    bogus = tmp_path / 'not_a_model.onnx'
    bogus.write_bytes(b'not-protobuf')
    assert native.stackmff_detect_arch(str(bogus)) == ''


@pytest.mark.parametrize('filename', [
    'stackmff_final.onnx',
    'stackmff_v2_final.onnx',
    'stackmff_v3_final.onnx',
])
@pytest.mark.parametrize('shape', [(4, 64, 64), (3, 73, 97)])
def test_v123_native_cpu_and_gpu_parity_against_ort(filename, shape):
    model = weights_path(filename)
    rng = np.random.default_rng(123)
    x = rng.random(shape, dtype=np.float32)
    ref = _ort_logits(model, x)

    cpu_out, cpu_backend = native.stackmff_native_logits(x, model, use_gpu=False, num_threads=2)
    assert cpu_backend == 'CPU'
    assert cpu_out.shape == ref.shape
    np.testing.assert_allclose(cpu_out, ref, atol=5e-4, rtol=1e-3)

    if native.stackmff_native_info().get('gpu_available'):
        gpu_out, gpu_backend = native.stackmff_native_logits(x, model, use_gpu=True, num_threads=1)
        assert gpu_backend == 'OPENCL'
        assert gpu_out.shape == ref.shape
        np.testing.assert_allclose(gpu_out, ref, atol=2e-3, rtol=2e-3)
        native.stackmff_release_gpu_cache()


@pytest.mark.parametrize('shape', [(4, 64, 64), (3, 73, 97)])
def test_v4_native_cpu_and_gpu_parity_against_ort(shape):
    model = weights_path('stackmff_v4_flash.onnx')
    rng = np.random.default_rng(456)
    x = rng.random(shape, dtype=np.float32)
    ref = _ort_logits(model, x, pad64=False)

    cpu_out, cpu_backend = native.stackmff_native_logits(x, model, use_gpu=False, num_threads=2)
    assert cpu_backend == 'CPU'
    assert cpu_out.shape == ref.shape
    np.testing.assert_allclose(cpu_out, ref, atol=5e-4, rtol=1e-3)

    if native.stackmff_native_info().get('gpu_available'):
        gpu_out, gpu_backend = native.stackmff_native_logits(x, model, use_gpu=True, num_threads=1)
        assert gpu_backend == 'OPENCL'
        assert gpu_out.shape == ref.shape
        p_gpu = _softmax(gpu_out)
        p_ref = _softmax(ref)
        assert float(np.mean(np.abs(p_gpu - p_ref))) < 1e-3
        assert float(np.max(np.abs(p_gpu - p_ref))) < 1.5e-2
        native.stackmff_release_gpu_cache()


def test_neural_runtime_runs_cpu_without_onnxruntime(monkeypatch):
    """Built-in C++17 engine executes StackMFF V3 & V4 on CPU with zero onnxruntime dependency."""
    neural_runtime.reset_runtime_state()
    monkeypatch.setitem(sys.modules, 'onnxruntime', None)
    rng = np.random.default_rng(7)
    planes = rng.random((1, 3, 64, 64), dtype=np.float32)

    for fn in ('stackmff_v3_final.onnx', 'stackmff_v4_flash.onnx'):
        with neural_runtime.inference_job():
            out = neural_runtime.logits(planes, weights_path(fn), 'CPU', threads=2)
            assert out.shape == (1, 3, 64, 64)
            assert np.isfinite(out).all()
            assert neural_runtime.actual_device() == 'CPU'


def test_resolve_device_uses_native_cpu_when_onnxruntime_is_unavailable(monkeypatch):
    neural_runtime.reset_runtime_state()
    try:
        monkeypatch.setitem(sys.modules, 'onnxruntime', None)
        monkeypatch.setattr(neural_runtime._STATE, 'pack', ((), (), ''))
        monkeypatch.setattr(neural_runtime._STATE, 'native_opencl', (False, '', 0))
        assert neural_runtime._native_stackmff_logits_fn() is not None

        probe = neural_runtime.resolve_ort_device
        monkeypatch.setattr(neural_runtime, 'resolve_ort_device',
                            lambda: pytest.fail('native CPU fallback must not probe ONNX Runtime'))
        assert neural_runtime.resolve_device(True) == 'CPU'
        assert neural_runtime.cached_device() == 'CPU'
        monkeypatch.setattr(neural_runtime, 'resolve_ort_device', probe)

        monkeypatch.setattr(neural_runtime._STATE, 'device', None)
        assert neural_runtime.resolve_ort_device() == 'CPU'
        monkeypatch.setattr(neural_runtime._STATE, 'device', None)
        assert list(neural_runtime.candidate_devices('OPENCL')) == ['OPENCL', 'CPU']
    finally:
        neural_runtime.reset_runtime_state()


@pytest.mark.parametrize('method', ['stackmff', 'stackmffv2', 'stackmffv3', 'stackmffv4'])
def test_end_to_end_fusion_uses_builtin_opencl_gpu_when_available(method):
    if not native.stackmff_native_info().get('gpu_available'):
        pytest.skip('No OpenCL GPU available on this host')
    from core.multi_focus_fusion import MultiFocusFusion

    neural_runtime.reset_runtime_state()
    rng = np.random.default_rng(99)
    frames = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(3)]
    fusion = MultiFocusFusion(method, use_gpu=True, exposure_match=False, tile_enabled=False)
    out = fusion.fuse(frames, thread_count=2)
    assert out.shape == (64, 64, 3) and out.dtype == np.uint8
    assert 'OpenCL Native' in (fusion._actual_device or '') or neural_runtime.cached_device() == 'OPENCL'


def test_v4_cpu_memory_estimate_is_bounded_by_native_streaming(monkeypatch):
    monkeypatch.delenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', raising=False)
    assert neural_runtime._native_stackmff_logits_fn() is not None
    estimate = neural_runtime.estimate_linear_inference_bytes
    pixels = 512 * 768
    streaming = estimate(273, 512, 768, 'CPU')
    assert streaming == 273 * pixels * 8 + pixels * 256 + (32 << 20)
    assert streaming < 1.5 * 1024 ** 3
    assert estimate(29, 1024, 1024, 'CPU') < 4 * 1024 ** 3

    monkeypatch.setenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', '1')
    assert neural_runtime._native_stackmff_logits_fn() is None
    assert estimate(273, 512, 768, 'CPU') == 273 * pixels * 640 + (4 << 20)


def test_v4_cpu_tile_admission_keeps_large_tiles_with_bounded_streaming(monkeypatch):
    from core import resource_policy as policy

    monkeypatch.delenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', raising=False)
    snapshot = policy.ResourceSnapshot(available_ram=5.5 * 1024 ** 3, total_ram=16 * 1024 ** 3,
                                       physical_cores=8, logical_cpus=16, device_kind='CPU')
    ceiling = policy.ram_ceiling(snapshot)
    assert ceiling == 4 * 1024 ** 3
    block, plan = policy.plan_neural_tiles(
        273, 1080, 1920, 3, 1024, 'CPU', neural_runtime.estimate_linear_inference_bytes,
        streamed_crops=True, snapshot=snapshot)
    assert block >= 512 and plan.device_kind == 'CPU' and plan.required_ram <= ceiling


def test_v4_cpu_273_frame_preview_and_dense_admission_on_4gb_ceiling(monkeypatch):
    from core import resource_policy as policy
    from fusion_methods import neural_common

    monkeypatch.delenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', raising=False)
    snapshot = policy.ResourceSnapshot(available_ram=5.5 * 1024 ** 3, total_ram=16 * 1024 ** 3,
                                       physical_cores=8, logical_cpus=16, device_kind='CPU')
    ceiling = policy.ram_ceiling(snapshot)
    assert ceiling == 4 * 1024 ** 3
    monkeypatch.setattr(policy, 'probe_resources', lambda *a, **k: snapshot)
    monkeypatch.setattr(policy, 'probe_memory', lambda *a, **k: snapshot)
    preview = np.zeros((768, 512), np.uint8)
    with neural_runtime.inference_job():
        _, device, preview_plan = neural_common.plan_attention_inference(
            'stackmffv4', [preview] * 273, weights_path('stackmff_v4_flash.onnx'), 'CPU', thread_count=4)
    assert device == 'CPU' and preview_plan.required_ram <= ceiling
    block, dense_plan = policy.plan_neural_tiles(
        273, 768, 512, 3, 512, 'CPU', neural_runtime.estimate_linear_inference_bytes,
        streamed_crops=True, snapshot=snapshot)
    assert block == 512 and dense_plan.required_ram <= ceiling


@pytest.mark.parametrize('onnx_name,expected_arch', [
    ('stackmff_v4_flash.onnx', 'v4'),
    ('stackmff_v3_final.onnx', 'v123'),
])
def test_native_stackmff_loads_checkpoints_from_unicode_paths(tmp_path, onnx_name, expected_arch):
    import shutil
    from core import _openfocus_native as native

    unicode_dir = tmp_path / '中文路径_微距'
    unicode_dir.mkdir()
    dst = unicode_dir / onnx_name
    shutil.copy2(weights_path(onnx_name), dst)

    assert native.stackmff_detect_arch(str(dst)) == expected_arch
    planes = np.linspace(0.0, 1.0, 2 * 64 * 64, dtype=np.float32).reshape(2, 64, 64)
    logits, backend = native.stackmff_native_logits(planes, str(dst), use_gpu=False, num_threads=2)
    assert backend == 'CPU'
    assert logits.shape == (2, 64, 64)
    assert np.isfinite(logits).all()
