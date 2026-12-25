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
