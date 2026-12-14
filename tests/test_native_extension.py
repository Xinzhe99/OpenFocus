"""Tests for C++17 native extension scaffold, graceful fallback, and StackMFF attention workspace."""
from __future__ import annotations

import hashlib
import importlib
import sys
from unittest.mock import patch

import numpy as np
import pytest

from core import _native
from core.inference_worker import ROOT, _load_torch_model
from core.models import attention_workspace as workspace


@pytest.fixture(scope='module')
def torch_cpu():
    torch = pytest.importorskip('torch')
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.set_num_threads(threads)


def test_native_extension_loads_releases_gil_and_falls_back():
    assert _native.native_available(), "Expected compiled core._openfocus_native in test environment"
    info = _native.native_info()
    assert info["available"] is True and info["abi_version"] >= 1
    assert isinstance(info["compiler"], str) and info["compiler"]

    mod = _native.load_native()
    arr = np.random.default_rng(123).uniform(-10.0, 10.0, size=(257, 193)).astype(np.float32)
    expected = float(arr.astype(np.float64).sum())
    for threads in (1, 4):
        np.testing.assert_allclose(mod.parallel_sum_smoke(arr, threads), expected, rtol=1e-6, atol=1e-4)

    old_loaded, old_module = _native._loaded, _native._module
    try:
        _native._loaded, _native._module = False, None
        with patch.dict(sys.modules, {"core._openfocus_native": None}):
            assert _native.load_native() is None
            assert _native.native_available() is False
            assert _native.native_info() == {"available": False}
    finally:
        _native._loaded, _native._module = old_loaded, old_module
        importlib.invalidate_caches()


def test_simd_info_reports_a_known_backend():
    mod = _native.load_native()
    assert mod.simd_info() in {"AVX512", "AVX2+FMA", "AVX2", "NEON", "Scalar"}
    mod.set_force_scalar(True)
    try:
        assert mod.simd_info() == "Scalar"
    finally:
        mod.set_force_scalar(False)


def test_incompatible_native_extension_uses_fallback(monkeypatch):
    mod = _native.load_native()
    if mod is None:
        pytest.skip('C++17 _openfocus_native module not compiled')
    monkeypatch.setattr(mod, 'abi_version', lambda: 1)
    monkeypatch.setattr(_native, '_loaded', False)
    monkeypatch.setattr(_native, '_module', None)
    assert _native.native_info() == {'available': False}
    assert _native.load_native() is None


@pytest.mark.parametrize('graph', ['stackmff_final', 'stackmff_v2_final', 'stackmff_v3_final'])
def test_released_logits_agree_with_dense_attention(torch_cpu, monkeypatch, graph):
    torch = torch_cpu
    from core.models.stackmff_v3 import network

    digest = hashlib.sha256((ROOT / 'weights' / f'{graph}.onnx').read_bytes()).hexdigest()
    dense = _load_torch_model(digest, 'cpu')
    bounded = _load_torch_model(digest, 'cpu', bounded_workspace=True)
    calls, original = set(), network._score_attention

    def record(q, k, v, mask=None):
        assert q.numel() // q.shape[-1] * k.shape[-2] <= workspace.SCORE_ELEMENTS
        assert q.dtype == k.dtype == v.dtype == torch.float32
        calls.add(q.ndim)
        return original(q, k, v, mask)

    x = torch.rand((1, 9, 64, 128), generator=torch.Generator().manual_seed(217))
    with torch.inference_mode():
        reference = dense(x)
        torch.testing.assert_close(bounded(x), reference, rtol=0, atol=0)
        monkeypatch.setattr(workspace, 'SCORE_ELEMENTS', 2 * 3 * 64**2)
        monkeypatch.setattr(workspace, 'FOCUS_QUERY_LIMIT', 4)
        monkeypatch.setattr(network, '_score_attention', record)
        torch.testing.assert_close(bounded(x), reference, rtol=0, atol=1e-3)
    assert calls == {3, 5}


@pytest.mark.parametrize('layers', [100, 500, 600])
def test_cross_layer_blocks_keep_every_key_and_query(torch_cpu, monkeypatch, layers):
    torch = torch_cpu
    from core.models.stackmff_v3 import network

    block = network.InterLayerAttention(48, 3, pool=2).eval()
    x = torch.rand((1, layers, 4, 6, 48), generator=torch.Generator().manual_seed(64))
    calls, original = [], network._score_attention

    def record(q, k, v, mask=None):
        groups, queries, _ = q.shape
        assert k.shape[-2] == v.shape[-2] == layers
        assert groups * queries * layers <= workspace.SCORE_ELEMENTS and queries < layers
        calls.append((groups, queries))
        return original(q, k, v, mask)

    with torch.inference_mode():
        reference = block(x)
        block.bounded_workspace = True
        monkeypatch.setattr(workspace, 'SCORE_ELEMENTS', 3 * layers * 64 * 2)
        monkeypatch.setattr(workspace, 'FOCUS_QUERY_LIMIT', 64)
        monkeypatch.setattr(network, '_score_attention', record)
        torch.testing.assert_close(block(x), reference, rtol=0, atol=1e-5)
    assert len(calls) > 1 and sum(groups * queries for groups, queries in calls) == 6 * 3 * layers
