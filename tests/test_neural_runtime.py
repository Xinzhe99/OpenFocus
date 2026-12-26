"""Consumer, session isolation, bounded streaming, and memory admission contracts for neural inference."""
import ast
from collections import OrderedDict
import ctypes
import gc
import json
import logging
import os
from pathlib import Path
from shutil import copyfile
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace
import weakref
import zlib

import cv2
import numpy as np
import pytest

from core import frame_storage, image_loader, resource_policy, source_frames
from core.registration import RegistrationCancelled
from fusion_methods import neural_common, neural_runtime, stackmff_v1, stackmff_v2 as v2, stackmff_v2_tiled as tiled, stackmffv3
from utils import memory
from utils.image_utils import imwrite_auto, normalize_fuse_input, quantize_fuse_output
from utils.weights import weights_path

GiB = 1024 ** 3


class _RunOptions:
    """Stand-in for the runtime's run options that records its entries."""

    def __init__(self):
        self.entries = {}

    def add_run_config_entry(self, key, value):
        self.entries[key] = value


class _StubOptions:
    def add_free_dimension_override_by_name(self, name, value):
        if name == 'height':
            self.dimensions = value


def _focus_stack():
    texture = np.random.default_rng(37).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(texture, (9, 9), 2)
    top = (np.indices((64, 80))[0] < 32)[..., None]
    return [np.where(top, texture, blurred), np.where(top, blurred, texture)]


def _mixed_frames():
    rng = np.random.default_rng(42)
    return [rng.integers(0, 256, (13, 17, 3), dtype=np.uint8),
            rng.integers(0, 65536, (13, 17, 3), dtype=np.uint16),
            rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)]


def _snapshot(kind='CPU', free_vram=0, total_vram=0, available_ram=8 * GiB, commit_headroom=None):
    return resource_policy.ResourceSnapshot(
        available_ram=available_ram, total_ram=16 * GiB,
        physical_cores=4, logical_cpus=4, device_kind=kind,
        free_vram=free_vram, total_vram=total_vram, commit_headroom=commit_headroom,
    )


def _v2_invoke(entry, *, execution_plan=None, should_cancel=None):
    if entry == 'infer':
        v2.infer([], 'model', True, execution_plan=execution_plan, should_cancel=should_cancel)
    elif entry == 'fusion':
        v2.stackmffv2_impl([], None, 'model', True, execution_plan=execution_plan,
                           should_cancel=should_cancel, tile_size=64)
    elif entry == 'depth':
        v2.depth_positions([], 'model', True, execution_plan=execution_plan, should_cancel=should_cancel)
    elif entry == 'tiled_depth':
        tiled.tiled_depth(None, 'model', True, execution_plan=execution_plan, should_cancel=should_cancel)
    else:
        tiled.tiled_fusion([], None, 'model', True, execution_plan=execution_plan, should_cancel=should_cancel)


# ==================== Session, Device & Runtime State ====================

@pytest.mark.parametrize('tiled', [False, True])
def test_public_consumers_keep_v1_v3_models_and_reconstruction_distinct(tiled):
    pytest.importorskip('onnxruntime')
    from core.multi_focus_fusion import MultiFocusFusion

    frames = _focus_stack()
    actual = {}
    for method in ('stackmff', 'stackmffv3', 'stackmff'):
        fusion = MultiFocusFusion(method, use_gpu=False, exposure_match=False,
                                  tile_enabled=tiled, tile_block_size=64, tile_overlap=16, tile_threshold=32)
        result = fusion.fuse(frames, thread_count=1)
        if method in actual:
            np.testing.assert_array_equal(result, actual[method])
        actual[method] = result
    assert actual['stackmff'].shape == frames[0].shape and actual['stackmff'].dtype == np.uint8
    assert np.max(np.abs(actual['stackmff'].astype(float) - actual['stackmffv3'])) > 1
    if not tiled:
        np.testing.assert_array_equal(actual['stackmff'], stackmff_v1.stackmff_impl(
            frames, None, weights_path('stackmff_final.onnx'), False, thread_count=1))
        np.testing.assert_array_equal(actual['stackmffv3'], stackmffv3._stackmffv3_impl(
            frames, None, weights_path('stackmff_v3_final.onnx'), False, thread_count=1))


@pytest.mark.parametrize('method', ['stackmff', 'stackmffv2', 'stackmffv3'])
@pytest.mark.parametrize('shape,block', [((65, 129), 64), ((190, 259), 128)])
def test_neural_tiles_cover_short_edge_without_black_seams(method, shape, block):
    pytest.importorskip('onnxruntime')
    from core.multi_focus_fusion import MultiFocusFusion

    frames = [np.full((*shape, 3), 100, np.uint8) for _ in range(2)]
    result = MultiFocusFusion(method, use_gpu=False, exposure_match=False,
                              tile_threshold=32, tile_block_size=block, tile_overlap=block // 4).fuse(frames, thread_count=1)
    assert result.shape == frames[0].shape and result.min() >= 95 and result.max() <= 105


def test_sessions_isolation_arena_shrinkage_and_eviction(monkeypatch, tmp_path):
    calls, built, created = [], {}, []

    class Session:
        def __init__(self, path, sess_options, providers):
            calls.append((path, providers))
            created.append(self)
            provider = providers[0]
            built[provider if isinstance(provider, str) else provider[0]] = sess_options
            self.run_options = []

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ['DmlExecutionProvider', 'CPUExecutionProvider']

        def run(self, outputs, inputs, run_options=None):
            self.run_options.append(run_options)
            return ['logits']

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=_StubOptions, InferenceSession=Session, RunOptions=_RunOptions,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    first, second = tmp_path / 'v1.onnx', tmp_path / 'v3.onnx'
    first.write_bytes(b'v1')
    second.write_bytes(b'v3')
    a = neural_runtime._session(str(first), (2, 64, 64), 'CPU', 1)
    assert a is not neural_runtime._session(str(second), (2, 64, 64), 'CPU', 1)
    assert neural_runtime._session(str(first), (2, 64, 64), 'CPU', 1) is a
    assert neural_runtime._session(str(first), (3, 64, 64), 'CPU', 1) is not a
    options = built['CPUExecutionProvider']
    assert options.enable_mem_reuse is False and not hasattr(options, 'enable_cpu_mem_arena')
    assert a.run(['logits'], {}) == ['logits'] and a.run(['logits'], {}) == ['logits']
    assert [e.entries for e in a.session.run_options] == [{'memory.enable_memory_arena_shrinkage': 'cpu:0'}] * 2

    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 0)
    gpu = neural_runtime._session(str(first), (2, 64, 64), 'DIRECTML', 1)
    assert built['DmlExecutionProvider'].enable_cpu_mem_arena is False and not hasattr(built['DmlExecutionProvider'], 'enable_mem_reuse')
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 2)
    assert neural_runtime._session(str(first), (2, 64, 64), 'DIRECTML', 1) is not gpu
    assert calls[-1][1][0] == ('DmlExecutionProvider', {'device_id': 2})

    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    created.clear()
    full = neural_runtime._session(str(first), (3, 256, 256), 'DIRECTML', 1)
    small = neural_runtime._session(str(first), (3, 192, 192), 'DIRECTML', 1)
    assert neural_runtime._session(str(first), (3, 256, 256), 'DIRECTML', 1) is full
    assert neural_runtime._session(str(first), (3, 192, 192), 'DIRECTML', 1) is small and len(created) == 2
    neural_runtime._session(str(first), (3, 128, 128), 'DIRECTML', 1)
    assert neural_runtime._session(str(first), (3, 256, 256), 'DIRECTML', 1) is not full


@pytest.mark.parametrize('name', ['stackmff_final.onnx', 'stackmff_v2_final.onnx', 'stackmff_v3_final.onnx'])
def test_cpu_session_logits_equal_a_session_planned_with_buffer_reuse(monkeypatch, name):
    ort = pytest.importorskip('onnxruntime')
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    planes = np.random.default_rng(5).random((1, 3, 64, 128), dtype=np.float32)
    path = weights_path(name)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.enable_cpu_mem_arena = 1, False
    for dim, val in zip(('layers', 'height', 'width'), planes.shape[1:]):
        options.add_free_dimension_override_by_name(dim, val)
    expected = ort.InferenceSession(path, sess_options=options, providers=['CPUExecutionProvider']).run(
        ['logits'], {'input': planes})[0]
    try:
        session = neural_runtime._session(path, planes.shape[1:], 'CPU', 1)
        for _ in range(2):
            actual = session.run(['logits'], {'input': planes})[0]
            assert actual.dtype == expected.dtype and actual.shape == expected.shape and actual.tobytes() == expected.tobytes()
    finally:
        neural_runtime._clear_sessions()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='uses Linux RSS counters')
def test_cpu_session_holds_its_working_set_only_while_it_runs(isolated_process_env):
    pytest.importorskip('onnxruntime')
    result = subprocess.run(
        [sys.executable, '-c', 'from tests.test_neural_runtime import _check_cpu_working_set; _check_cpu_working_set()'],
        cwd=Path(__file__).resolve().parents[1], env=isolated_process_env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_cpu_working_set():
    def read_kib(path, key):
        with open(path, encoding='ascii') as stream:
            return next(int(line.split()[1]) * 1024 for line in stream if line.startswith(key))

    shape = (8, 256, 256)
    inputs = {'input': np.random.default_rng(5).random((1, *shape), dtype=np.float32)}
    tokens = shape[0] * (shape[1] // 4) * (shape[2] // 4) * 48 * 4
    session = neural_runtime._session(weights_path('stackmff_v3_final.onnx'), shape, 'CPU', 1)
    session.run(['logits'], inputs)
    with open('/proc/self/clear_refs', 'w', encoding='ascii') as stream:
        stream.write('5\n')
    rss_path = '/proc/self/smaps_rollup'
    before = read_kib(rss_path, 'Rss:')
    session.run(['logits'], inputs)
    peak = read_kib('/proc/self/status', 'VmHWM:') - before
    kept = read_kib(rss_path, 'Rss:') - before
    assert 8 * tokens < peak < 24 * tokens and kept < 4 * tokens
    session.session.run(['logits'], inputs)
    assert read_kib(rss_path, 'Rss:') - before > 8 * tokens


def test_gpu_workspace_cache_readmission_and_traced_eviction(monkeypatch, tmp_path):
    from utils import performance_profile

    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)

    class Session:
        actual_device = 'DIRECTML'
        def run(self, _outputs, inputs):
            return [inputs['input']]

    session = Session()
    key = neural_runtime._session_key(str(path), planes.shape[1:], 'DIRECTML', 1)
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_SESSIONS', OrderedDict([(key, session)]))
        m.setattr(neural_runtime, '_session', lambda *_: session)
        m.setattr(resource_policy, 'probe_resources', lambda *_: pytest.fail('cached workspace was charged again'))
        neural_runtime.start_inference_job()
        try:
            np.testing.assert_array_equal(neural_runtime.logits(planes, str(path), 'DIRECTML', 1), planes)
            assert neural_runtime.actual_device() == 'DIRECTML'
        finally:
            neural_runtime.start_inference_job()

    sessions = OrderedDict()
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_SESSIONS', sessions)
        m.setattr(resource_policy, 'probe_resources',
                  lambda kind: _snapshot(kind, 0 if key in sessions else 2 * GiB, 2 * GiB))
        m.setattr(neural_runtime, '_session', lambda *_: sessions.setdefault(key, Session()))
        with neural_runtime.inference_job():
            neural_runtime.logits(planes, str(path), 'DIRECTML', 1)
            assert neural_runtime.actual_device() == 'DIRECTML' and resource_policy.vram_budget(
                resource_policy.probe_resources('DIRECTML')) == 0
        with neural_runtime.inference_job():
            block, plan = resource_policy.plan_neural_tiles(
                2, 256, 256, 3, 128, 'DIRECTML', neural_runtime.estimate_linear_inference_bytes)
            assert (block, plan.device_kind) == (128, 'DIRECTML')

    with monkeypatch.context() as m:
        old_key = neural_runtime._session_key(str(path), (2, 128, 128), 'DIRECTML', 1)
        m.setattr(neural_runtime, '_SESSIONS', OrderedDict([(old_key, Session())]))
        snaps = iter([resource_policy.ResourceSnapshot(free_vram=1, total_vram=1),
                      resource_policy.ResourceSnapshot(free_vram=8 * GiB, total_vram=8 * GiB)])
        m.setattr(resource_policy, 'probe_resources', lambda *_: next(snaps))
        reqs = []
        m.setattr(neural_runtime, '_session', lambda _p, _s, dev, _t: (reqs.append(dev), Session())[1])
        neural_runtime.start_inference_job()
        try:
            neural_runtime.logits(planes, str(path), 'DIRECTML', 1)
            assert reqs == ['DIRECTML'] and not neural_runtime.device_diagnostics()['fallback_cpu']
        finally:
            neural_runtime.start_inference_job()

    events = []
    class TracedSession:
        def __init__(self, _path, sess_options, providers):
            self.shape = sess_options.dimensions
            events.append(('construct', self.shape))
        def disable_fallback(self):
            pass
        def end_profiling(self):
            events.append(('end_trace', self.shape))
            return ''
        def __del__(self):
            events.append(('destroy', self.shape))

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=_StubOptions, InferenceSession=TracedSession, RunOptions=_RunOptions))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    monkeypatch.setattr(neural_runtime, 'operator_trace_directory', lambda: str(tmp_path))
    profile = performance_profile.PerformanceProfile()
    with performance_profile.active(profile):
        for height in (64, 128, 192):
            neural_runtime._session(str(path), (2, height, 64), 'CPU', 1)
    assert events.index(('end_trace', 64)) < events.index(('destroy', 64)) < events.index(('construct', 192))
    assert profile.report('completed')['sessions']['evictions'] == 1
    neural_runtime._clear_sessions()


@pytest.mark.parametrize('hardware', [
    [(2, 'Discrete adapter', 0x10de, 8 * GiB)],
    [(0, 'Intel UHD integrated adapter', 0x8086, 0)],
])
def test_unknown_vram_does_not_erase_verified_provider_capability(monkeypatch, tmp_path, hardware):
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps([{'args': {'provider': 'DmlExecutionProvider'}}]))

    class Session:
        def __init__(self, *a, **kw):
            pass
        def disable_fallback(self):
            pass
        def run(self, *a):
            return [np.zeros((1, 2, 64, 64), np.float32)]
        def end_profiling(self):
            return str(profile)

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
        SessionOptions=_StubOptions, InferenceSession=Session, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    for attr, val in (('_DEVICE', None), ('_DIRECTML_ADAPTER_INDEX', 0), ('_ADAPTER_NAME', ''),
                      ('_AVAILABLE_PROVIDERS', ()), ('_HARDWARE_ADAPTERS', ()), ('_PROBE_ERRORS', ()),
                      ('_ACTUAL_DEVICE', None), ('_ACTUAL_CHECKPOINT', None)):
        monkeypatch.setattr(neural_runtime, attr, val)
    monkeypatch.setenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', '1')
    monkeypatch.setattr(neural_runtime._STATE, 'native_opencl', None)
    monkeypatch.setattr(resource_policy, 'directml_adapters', lambda: hardware)
    monkeypatch.setattr(resource_policy, 'set_directml_adapter', lambda _idx: None)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a: resource_policy.ResourceSnapshot())
    assert neural_runtime.resolve_device(True) == 'DIRECTML'
    diag = neural_runtime.device_diagnostics()
    assert diag['hardware'] == tuple(hardware) and diag['selected'] == 'DIRECTML' and diag['actual'] is None
    assert 'DmlExecutionProvider' in diag['providers'] and neural_runtime._DIRECTML_ADAPTER_INDEX == hardware[0][0]
    assert diag['unadmitted'] == neural_runtime.unadmitted_accelerator() == 'DIRECTML'
    assert neural_runtime.admitted_kind('DIRECTML') == 'CPU'


def test_fusion_info_frozen_models_v1_luma_probabilities_and_cpu_mode(monkeypatch, tmp_path):
    from core import multi_focus_fusion

    with monkeypatch.context() as m:
        m.setattr(neural_runtime._STATE, 'native_opencl', None)
        m.setattr(neural_runtime, 'resolve_device', lambda _gpu: 'DIRECTML')
        m.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
        m.setattr(neural_runtime, '_ADAPTER_NAME', '')
        first = multi_focus_fusion.MultiFocusFusion('stackmff', use_gpu=True)
        first._actual_device = 'CPU'
        second = multi_focus_fusion.MultiFocusFusion('stackmffv3', use_gpu=True)
        m.setattr(neural_runtime, '_ACTUAL_DEVICE', 'DIRECTML')
        assert first.get_info()['device'] == 'CPU' and second.get_info()['device'] == 'DirectML'
        assert multi_focus_fusion.MultiFocusFusion('guided_filter', use_gpu=False).get_info()['device'] == 'CPU'
        assert neural_runtime.cached_device() == 'DIRECTML'

    seen = []
    with monkeypatch.context() as m:
        m.setattr(sys, 'frozen', True, raising=False)
        m.setattr(sys, '_MEIPASS', str(tmp_path), raising=False)
        m.setattr(stackmff_v1, 'stackmff_impl', lambda _f, _r, p, *a, **k: seen.append(p))
        m.setattr(stackmffv3, '_stackmffv3_impl', lambda _f, _r, p, *a, **k: seen.append(p))
        multi_focus_fusion.MultiFocusFusion('stackmff', use_gpu=False)._fuse_stackmff([])
        multi_focus_fusion.MultiFocusFusion('stackmffv3', use_gpu=False)._fuse_stackmffv3([])
        assert [Path(p).name for p in seen] == ['stackmff_final.onnx', 'stackmff_v3_final.onnx']
        assert all(Path(p).parent == tmp_path / 'weights' for p in seen)

    frames = [np.full((8, 8, 3), c, np.uint8) for c in ((70, 80, 140), (140, 70, 60))]
    with monkeypatch.context() as m:
        def probs(planes, _p, _d, _t, sigma, _c):
            assert sigma == 0.5 and planes.shape == (1, 2, 8, 8)
            return np.broadcast_to(np.array([0.25, 0.75], np.float32)[None, :, None, None], planes.shape)
        m.setattr(neural_runtime, 'probabilities', probs)
        res = stackmff_v1._fuse_tile(frames, 'v1.onnx', False, thread_count=1)
        src = np.array((140, 70, 60), np.float32)
        src_luma, fused_luma = 0.114 * src[0] + 0.587 * src[1] + 0.299 * src[2], 0.25 * 97 + 0.75 * 75
        np.testing.assert_allclose(res, np.broadcast_to(src + fused_luma - src_luma, res.shape), atol=1)
        assert np.max(np.abs(res.astype(float) - (0.25 * frames[0] + 0.75 * frames[1]))) > 10

    calls = []
    with monkeypatch.context() as m:
        def fake_logits(planes, *a):
            calls.append(planes.shape)
            vals = np.zeros_like(planes)
            vals[:, 0, planes.shape[2] // 2, planes.shape[3] // 2] = 4
            return vals
        m.setattr(neural_runtime, 'logits', fake_logits)
        planes = np.zeros((1, 2, 64, 80), np.float32)
        smooth = neural_runtime.probabilities(planes, 'v1.onnx', 'CPU', 1, 0.5)
        raw = neural_runtime.probabilities(planes, 'v1.onnx', 'CPU', 1, 0)
        assert calls == [(1, 2, 64, 80), (1, 2, 48, 60), (1, 2, 64, 80), (1, 2, 48, 60)]
        np.testing.assert_allclose(smooth.sum(axis=1), 1, atol=1e-6)
        assert smooth.max() < raw.max()

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: (_ for _ in ()).throw(AssertionError('CPU mode probed'))))
    monkeypatch.setattr(neural_runtime._STATE, 'native_opencl', None)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    assert neural_runtime.resolve_device(False) == 'CPU' and neural_runtime.cached_device() == 'DIRECTML'


def test_registered_provider_and_discrete_adapter_failure_do_not_hide_usable_igpu(monkeypatch, tmp_path):
    tried, selected = [], []

    class Session:
        def __init__(self, _path, sess_options, providers):
            self.provider, self.options = providers[0]
            self.profile = tmp_path / f'probe-{len(tried)}.json'
            tried.append((self.provider, self.options['device_id']))
        def disable_fallback(self):
            pass
        def run(self, outputs, inputs):
            if self.provider == 'DmlExecutionProvider' and self.options['device_id'] == 0:
                raise RuntimeError('discrete driver cannot execute graph')
            return [np.zeros_like(inputs['input'])]
        def end_profiling(self):
            prov = 'CPUExecutionProvider' if self.provider == 'CUDAExecutionProvider' else self.provider
            self.profile.write_text(json.dumps([{'args': {'provider': prov}}]))
            return str(self.profile)

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider'],
        SessionOptions=_StubOptions, InferenceSession=Session, ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    for attr, val in (('_DEVICE', None), ('_DIRECTML_ADAPTER_INDEX', 0), ('_ADAPTER_NAME', ''),
                      ('_AVAILABLE_PROVIDERS', ()), ('_HARDWARE_ADAPTERS', ()), ('_PROBE_ERRORS', ())):
        monkeypatch.setattr(neural_runtime, attr, val)
    monkeypatch.setenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', '1')
    monkeypatch.setattr(neural_runtime._STATE, 'native_opencl', None)
    monkeypatch.setattr(resource_policy, 'directml_adapters',
                        lambda: [(0, 'Discrete adapter', 0x10de, 8 * GiB), (1, 'Intel UHD integrated adapter', 0x8086, 0)])
    monkeypatch.setattr(resource_policy, 'set_directml_adapter', selected.append)
    assert neural_runtime.resolve_device(True) == 'DIRECTML'
    assert tried == [('CUDAExecutionProvider', 0), ('DmlExecutionProvider', 0), ('DmlExecutionProvider', 1)]
    assert selected == [1] and neural_runtime.display_name('DIRECTML') == 'DirectML (Intel UHD integrated adapter)'
    assert neural_runtime.device_diagnostics()['adapter'] == 'Intel UHD integrated adapter'
    assert len(neural_runtime.device_diagnostics()['probe_errors']) == 2 and not list(tmp_path.glob('probe-*.json'))


@pytest.mark.parametrize('placement,expected,requests', [
    ('DmlExecutionProvider', 'DIRECTML', ['DIRECTML', 'DIRECTML']),
    ('CPUExecutionProvider', 'CPU', ['DIRECTML', 'CPU']),
    ('failure', 'CPU', ['DIRECTML', 'CPU', 'CPU']),
    ('unverified', 'CPU', ['DIRECTML', 'CPU', 'CPU']),
])
def test_real_session_placement_profiled_once_and_failed_removes_profile(monkeypatch, tmp_path, placement, expected, requests):
    requested, ended, profile = [], [], tmp_path / 'inference.json'

    class Session:
        def __init__(self, accelerated=False):
            self.accelerated = accelerated
        def run(self, outputs, inputs):
            if self.accelerated and placement == 'failure':
                raise RuntimeError('driver failed during inference')
            return [inputs['input'] + np.float32(1)]
        def end_profiling(self):
            ended.append(True)
            profile.write_text(json.dumps([] if placement == 'unverified' else [{'args': {'provider': placement}}]))
            return str(profile)

    profiled = neural_runtime._ProfiledSession(Session(accelerated=True), 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_session',
                        lambda _p, _s, dev, _t: (requested.append(dev), profiled if dev == 'DIRECTML' else Session())[1])
    monkeypatch.setattr(neural_runtime._STATE, 'native_opencl', None)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: _snapshot(free_vram=8 * GiB, total_vram=8 * GiB))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        planes = np.zeros((1, 2, 64, 64), np.float32)
        first = neural_runtime.logits(planes, 'model.onnx', 'DIRECTML', 1)
        second = neural_runtime.logits(planes, 'model.onnx', 'DIRECTML', 1)
        np.testing.assert_array_equal(first, planes + 1)
        np.testing.assert_array_equal(second, first)
        assert requested == requests and neural_runtime.actual_device() == expected
        assert neural_runtime.cached_device() == 'DIRECTML'
        assert neural_runtime.device_diagnostics()['fallback_cpu'] == (expected == 'CPU')
        assert ended == [True] and not profile.exists()
    finally:
        neural_runtime.start_inference_job()

    if placement == 'failure':
        fail_prof = tmp_path / 'failed.json'
        class FailSess:
            def run(self, *_):
                raise RuntimeError('driver failed')
            def end_profiling(self):
                fail_prof.write_text('[]')
                return str(fail_prof)
        ps = neural_runtime._ProfiledSession(FailSess(), 'DIRECTML')
        with pytest.raises(RuntimeError, match='driver failed'):
            ps.run(['logits'], {'input': planes})
        assert ps.actual_device is None and not fail_prof.exists()


@pytest.mark.parametrize('kind', ['CUDA', 'ROCM'])
def test_driver_adapter_name_and_device_report_and_status(monkeypatch, kind):
    def cuda_device(device, index):
        assert index == 2
        device._obj.value = 19
        return 0
    def read_name(name, size, device):
        assert size == len(name) and device == (19 if kind == 'CUDA' else 2)
        name.value = b' GPU model '
        return 0
    drv = SimpleNamespace(cuInit=lambda _: 0, cuDeviceGet=cuda_device, cuDeviceGetName=read_name,
                          hipInit=lambda _: 0, hipDeviceGetName=read_name)
    monkeypatch.setattr(ctypes, 'CDLL', lambda _: drv)
    assert neural_runtime._driver_adapter_name(kind, 2) == 'GPU model'

    for attr, val in (('_DEVICE', 'CUDA'), ('_ADAPTER_NAME', 'GPU model'),
                      ('_JOB_ACCELERATOR', 'CUDA'), ('_ACTUAL_DEVICE', 'CPU')):
        monkeypatch.setattr(neural_runtime, attr, val)
    assert neural_runtime.actual_device_report() == 'CPU + CUDA (GPU model)'
    monkeypatch.setattr(neural_runtime, '_ACTUAL_CHECKPOINT', None)
    monkeypatch.setattr(neural_runtime, '_FALLBACK_CPU', True)
    neural_runtime.start_inference_job()
    assert neural_runtime.actual_device_report() == 'CPU'

    for known in (True, False):
        snap = _snapshot(free_vram=4 * GiB, total_vram=8 * GiB) if known else resource_policy.ResourceSnapshot()
        monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a: snap)
        for vkind in neural_runtime.VRAM_GATED_KINDS:
            assert neural_runtime._memory_unreadable(vkind) is (not known)
        assert neural_runtime._memory_unreadable('COREML') is False
        monkeypatch.setattr(neural_runtime, '_UNADMITTED', None if known else 'CUDA')
        assert neural_runtime.admitted_kind('CUDA') == ('CUDA' if known else 'CPU')
        assert neural_runtime.admitted_kind(None) is None and neural_runtime.admitted_kind('CPU') == 'CPU'


@pytest.mark.parametrize('probe', ['raises', 'unknown', 'known'])
def test_job_probe_keeps_reported_admission_in_step_with_job_placement(monkeypatch, probe):
    def probe_res(*_):
        if probe == 'raises':
            raise OSError('driver query failed')
        if probe == 'unknown':
            return resource_policy.ResourceSnapshot(available_ram=8 * GiB, total_ram=16 * GiB)
        return _snapshot(free_vram=8 * GiB, total_vram=8 * GiB)

    requested = []
    def session(_p, _s, device, _t):
        requested.append(device)
        return SimpleNamespace(actual_device=device, run=lambda _o, inp: [inp['input'] + np.float32(1)])

    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(resource_policy, 'probe_resources', probe_res)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('CUDAExecutionProvider',))
    monkeypatch.setattr(neural_runtime, '_UNADMITTED', 'CUDA' if probe == 'known' else None)
    neural_runtime.start_inference_job()
    try:
        planes = np.zeros((1, 2, 64, 64), np.float32)
        np.testing.assert_array_equal(neural_runtime.logits(planes, 'model.onnx', 'CUDA', 1), planes + 1)
        admitted = probe == 'known'
        assert requested == ['CUDA' if admitted else 'CPU']
        assert neural_runtime.unadmitted_accelerator() == (None if admitted else 'CUDA')
        assert neural_runtime.admitted_kind('CUDA') == ('CUDA' if admitted else 'CPU')
    finally:
        neural_runtime.start_inference_job()


@pytest.mark.parametrize('cached,profile_failure', [(False, False), (True, False), (False, True)])
def test_failed_profiled_session_released_before_cpu_admission(monkeypatch, tmp_path, cached, profile_failure):
    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    refs, records = [], []
    key = neural_runtime._session_key(str(path), planes.shape[1:], 'DIRECTML', 1)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    class RetainingHandler(logging.Handler):
        def emit(self, record):
            records.append(record)
    handler = RetainingHandler()
    neural_runtime._LOG.addHandler(handler)

    class Native:
        def run(self, _o, inp):
            if not profile_failure:
                raise RuntimeError('accelerator failed')
            return [inp['input'].copy()]
        def end_profiling(self):
            p = tmp_path / 'invalid-profile.json'
            p.write_text('invalid', encoding='utf-8')
            return str(p)

    def create_gpu():
        native = Native()
        wrapper = neural_runtime._ProfiledSession(native, 'DIRECTML')
        if cached:
            wrapper.actual_device = 'DIRECTML'
        refs.extend([weakref.ref(wrapper), weakref.ref(native)])
        neural_runtime._SESSIONS[key] = wrapper
        return wrapper

    def check_released():
        assert refs and all(ref() is None for ref in refs)
        assert not neural_runtime._SESSIONS and not neural_runtime._TRACED
        assert not (tmp_path / 'invalid-profile.json').exists()
        assert any('inference failed' in r.getMessage() and 'Traceback' in r.getMessage() and r.exc_info is None for r in records)

    def session(_p, _s, device, _t):
        if device == 'CPU':
            check_released()
            return SimpleNamespace(run=lambda _o, inp: [inp['input'].copy()])
        return neural_runtime._SESSIONS.get(key) or create_gpu()

    if cached:
        create_gpu()
    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda *_: _snapshot(free_vram=8 * GiB, total_vram=8 * GiB))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: check_released())
    neural_runtime.start_inference_job()
    try:
        np.testing.assert_array_equal(neural_runtime.logits(planes, str(path), 'DIRECTML', 1), planes)
        assert neural_runtime.actual_device() == 'CPU'
    finally:
        neural_runtime._LOG.removeHandler(handler)
        neural_runtime._clear_sessions()
        neural_runtime.start_inference_job()


@pytest.mark.parametrize('device,fail_gpu', [('COREML', False), ('CPU', False), ('COREML', True)])
def test_cancellation_during_session_acquisition_and_failed_gpu(monkeypatch, device, fail_gpu):
    cancelled, runs = [False], []

    class Session:
        actual_device = 'COREML'
        def run(self, _o, _i):
            runs.append('gpu')
            raise RuntimeError('failed')

    def session(_p, _s, selected, _t):
        if fail_gpu and selected == 'COREML':
            return Session()
        cancelled[0] = True
        return Session()

    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RegistrationCancelled):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', device, 1, lambda: cancelled[0])
        assert runs == (['gpu'] if fail_gpu else [])
    finally:
        neural_runtime.start_inference_job()

    cancelled[0] = False
    class FailOnRun:
        def run(self, *_):
            cancelled[0] = True
            raise RuntimeError('failed')
    monkeypatch.setattr(neural_runtime, '_session', lambda *_: FailOnRun())
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: pytest.fail('CPU admission'))
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RegistrationCancelled):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'COREML', 1, lambda: cancelled[0])
        assert not neural_runtime.device_diagnostics()['fallback_cpu']
    finally:
        neural_runtime.start_inference_job()


# ==================== Resize, Probabilities & Buffers ====================

def test_reduced_buffers_layer_cancellation_and_three_quarters_resize(monkeypatch):
    orig_resize, orig_softmax, orig_blur = neural_runtime._resize_antialias, neural_runtime.softmax_inplace, cv2.GaussianBlur
    refs = {}
    def resize(*a):
        small = orig_resize(*a)
        refs['small'] = weakref.ref(small)
        refs['backing'] = weakref.ref(small.base) if small.base is not None else refs['small']
        return small
    def softmax(values):
        if 'small' in refs:
            assert refs['small']() is None and refs['backing']() is None
        res = orig_softmax(values)
        if 'small' in refs:
            refs['q'] = weakref.ref(res)
        return res
    def blur(*a, **kw):
        assert refs['q']() is None
        return orig_blur(*a, **kw)
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_resize_antialias', resize)
        m.setattr(neural_runtime, 'logits', lambda planes, *_: planes.copy())
        m.setattr(neural_runtime, 'softmax_inplace', softmax)
        m.setattr(cv2, 'GaussianBlur', blur)
        neural_runtime.probabilities(np.zeros((1, 3, 64, 64), np.float32), 'model', 'CPU', 1, 0.5)

    for stage in ('resize', 'gaussian'):
        cancelled, counts = [False], {'resize': 0, 'gaussian': 0}
        def wrapped(name, fn):
            def call(*a, **kw):
                counts[name] += 1
                r = fn(*a, **kw)
                if name == stage:
                    cancelled[0] = True
                return r
            return call
        with monkeypatch.context() as m:
            m.setattr(neural_runtime, 'logits', lambda planes, *_: planes.copy())
            m.setattr(cv2, 'resize', wrapped('resize', cv2.resize))
            m.setattr(cv2, 'GaussianBlur', wrapped('gaussian', orig_blur))
            with pytest.raises(RegistrationCancelled):
                neural_runtime.probabilities(np.zeros((1, 5, 64, 64), np.float32), 'model', 'CPU', 1, 0.5, lambda: cancelled[0])
            assert counts == ({'resize': 1, 'gaussian': 0} if stage == 'resize' else {'resize': 5, 'gaussian': 1})

    for shape in ((4, 4), (64, 192), (260, 128)):
        planes = np.random.default_rng(408).normal(size=(2, 3, shape[0], 2 * shape[1])).astype(np.float32)[..., ::2]
        np.testing.assert_array_equal(neural_runtime._resize_three_quarters(planes),
                                      neural_runtime._resize_triangle(planes, 0.75))

    polls = []
    with pytest.raises(RegistrationCancelled):
        neural_runtime._resize_antialias(np.zeros((1, 3, 8, 8), np.float32), 0.75, lambda: polls.append(1) or len(polls) > 3)
    assert len(polls) == 4

    orig_sum, calls = np.sum, []
    monkeypatch.setattr(np, 'sum', lambda *a, **kw: (calls.append(1), orig_sum(*a, **kw))[1])
    with pytest.raises(RegistrationCancelled):
        neural_runtime._resize_antialias(np.zeros((1, 3, 8, 10), np.float32), 0.75, lambda: bool(calls))
    assert len(calls) == 1


@pytest.mark.parametrize('shape, dtype, scale, grouped', [
    ((64, 128), np.float32, 0.75, True), ((8, 10), np.float32, 0.75, False),
    ((6, 8), np.float32, 0.75, False), ((64, 128), np.float64, 0.75, False), ((64, 128), np.float32, 0.5, False),
])
def test_antialias_groups_rows_only_for_whole_float32_groups(monkeypatch, shape, dtype, scale, grouped):
    used = []
    for name in ('_resize_three_quarters', '_resize_triangle'):
        original = getattr(neural_runtime, name)
        monkeypatch.setattr(neural_runtime, name, lambda *a, n=name, o=original: used.append(n) or o(*a))
    result = neural_runtime._resize_antialias(np.ones((1, 2, *shape), dtype), scale)
    assert used == ['_resize_three_quarters' if grouped else '_resize_triangle']
    assert result.dtype == np.float32 and result.shape == (1, 2, int(shape[0] * scale), int(shape[1] * scale))
    np.testing.assert_allclose(result, 1, rtol=1e-6)


@pytest.mark.parametrize('count,shape,batch,threads', [
    (2, (64, 64), 1, 1), (3, (65, 71), 1, 1), (17, (66, 70), 1, 1), (16, (96, 96), 2, 4),
])
@pytest.mark.parametrize('sigma', [0, 0.5])
@pytest.mark.parametrize('dual_scale', [True, False])
def test_probability_arithmetic_matches_original_order(monkeypatch, count, shape, batch, threads, sigma, dual_scale):
    planes = np.random.default_rng(42).random((batch, count, shape[0], shape[1] * 2), dtype=np.float32)[..., ::2]
    def logits(values, *_):
        h, w = values.shape[-2:]
        backing = np.empty(values.shape[:2] + (h + (-h) % 64, w + (-w) % 64), np.float32)
        view = backing[..., :h, :w]
        view[...] = values
        return view
    def ref_softmax(values):
        s = values - values.max(axis=1, keepdims=True)
        np.exp(s, out=s)
        s /= s.sum(axis=1, keepdims=True)
        return s
    monkeypatch.setattr(neural_runtime, 'logits', logits)
    original = planes.copy()
    p = ref_softmax(original)
    if dual_scale:
        q = ref_softmax(neural_runtime._resize_antialias(planes, 0.75))
        for n in range(count):
            p[0, n] += cv2.resize(q[0, n], (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        p *= 0.5
    if sigma:
        rad = int(3 * sigma + 0.5)
        for n in range(count):
            p[0, n] = cv2.GaussianBlur(p[0, n], (rad * 2 + 1,) * 2, sigma, borderType=cv2.BORDER_REPLICATE)
        p /= p.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(neural_runtime.probabilities(planes, 'model', 'CPU', threads, sigma, dual_scale=dual_scale), p)
    np.testing.assert_array_equal(planes, original)


# ==================== V2 Lease, Retry & Failure Diagnostics ====================

@pytest.mark.parametrize('entry', ['infer', 'fusion', 'depth', 'tiled_depth', 'tiled_fusion'])
@pytest.mark.parametrize('external_plan', [False, True])
def test_v2_entry_job_reset_external_plan_and_lease_contention(monkeypatch, entry, external_plan):
    resets, calls = [], []
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, 'start_inference_job', lambda: resets.append(1))
        for mod, fn in ((v2, '_infer_under_lease'), (v2, '_depth_positions_under_lease'),
                        (tiled, '_tiled_depth_under_lease'), (tiled, '_tiled_fusion_under_lease')):
            m.setattr(mod, fn, lambda *a, **kw: calls.append(1))
        _v2_invoke(entry, execution_plan=object() if external_plan else None)
        assert calls == [1] and resets == ([] if external_plan else [1])

    held, release = threading.Event(), threading.Event()
    owner_thread = threading.Thread(target=lambda: (resource_policy.heavy_job().__enter__(), held.set(), release.wait()))
    # Use proper context manager in thread:
    def owner():
        with resource_policy.heavy_job():
            held.set()
            release.wait()
    owner_thread = threading.Thread(target=owner)
    owner_thread.start()
    assert held.wait(5)
    try:
        if external_plan:
            called = threading.Event()
            monkeypatch.setattr(neural_runtime, 'start_inference_job', lambda: pytest.fail('unexpected reset'))
            for mod, fn in ((v2, '_infer_under_lease'), (v2, '_depth_positions_under_lease'),
                            (tiled, '_tiled_depth_under_lease'), (tiled, '_tiled_fusion_under_lease')):
                monkeypatch.setattr(mod, fn, lambda *a, **kw: called.set())
            worker = threading.Thread(target=lambda: _v2_invoke(entry, execution_plan=object()))
            worker.start()
            assert called.wait(2)
            worker.join()
        else:
            checks = []
            monkeypatch.setattr(neural_runtime, 'start_inference_job', lambda: pytest.fail('reset before lease'))
            with pytest.raises(RegistrationCancelled):
                _v2_invoke(entry, should_cancel=lambda: (checks.append(1), len(checks) > 1)[1])
    finally:
        release.set()
        owner_thread.join()


def test_direct_v2_tiled_jobs_retry_and_cpu_retry_failure(monkeypatch):
    calls = []
    class Session:
        def __init__(self, device):
            self.actual_device = device
        def run(self, _o, inp):
            calls.append(self.actual_device)
            if calls == ['COREML']:
                raise RuntimeError('first job accelerator failure')
            return [inp['input'].copy()]

    with monkeypatch.context() as m:
        m.setattr(tiled, '_plan', lambda *a: (64, 'model', 'COREML', SimpleNamespace(native_threads=1)))
        m.setattr(neural_runtime, '_session', lambda _p, _s, dev, _t: Session(dev))
        m.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('CoreMLExecutionProvider',))
        m.setattr(resource_policy, 'require_memory', lambda *_: None)
        frames = [np.zeros((128, 128, 3), np.uint8), np.full((128, 128, 3), 100, np.uint8)]
        try:
            v2.stackmffv2_impl(frames, None, 'model', True, tile_size=64)
            first_count = len(calls)
            assert first_count > 2 and calls[0] == 'COREML' and set(calls[1:]) == {'CPU'}
            assert neural_runtime.actual_device() == 'CPU'
            v2.stackmffv2_impl(frames, None, 'model', True, tile_size=64)
            assert calls[first_count] == 'COREML' and neural_runtime.actual_device() == 'COREML'
        finally:
            neural_runtime._clear_sessions()
            neural_runtime.start_inference_job()

    class FailSession:
        def __init__(self, device):
            self.device = device
        def run(self, *_):
            raise RuntimeError(self.device + ' failed')

    monkeypatch.setattr(neural_runtime, '_session', lambda _p, _s, dev, _t: FailSession(dev))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RuntimeError, match='CPU failed'):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'COREML', 1)
        assert neural_runtime.actual_device() is None
    finally:
        neural_runtime._clear_sessions()
        neural_runtime.start_inference_job()


def test_failure_diagnostics_snapshots_and_error_preservation(monkeypatch):
    for failure_stage in ('acquire', 'run'):
        events, secret = [], 'private-path-and-exception-text'
        error = RuntimeError(secret)
        class Session:
            def run(self, *_):
                raise error
        with monkeypatch.context() as m:
            m.setattr(neural_runtime, '_session',
                      lambda *_, fs=failure_stage, e=error: (_ for _ in ()).throw(e) if fs == 'acquire' else Session())
            m.setattr(memory, 'failure_memory_snapshot', lambda: {
                'commit_total_bytes': 100, 'commit_limit_bytes': 200, 'private_commit_bytes': 30, 'working_set_bytes': 20})
            m.setattr(neural_runtime, 'log_action', lambda ev, **det: events.append((ev, det)))
            neural_runtime.start_inference_job()
            with pytest.raises(RuntimeError) as caught:
                neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), secret, 'CPU', 1)
            assert caught.value is error and secret not in repr(events)
            exp = {'shape': [2, 64, 64], 'commit_total_bytes': 100, 'commit_limit_bytes': 200,
                   'private_commit_bytes': 30, 'working_set_bytes': 20, 'requested_provider': 'CPUExecutionProvider'}
            if failure_stage == 'run':
                exp['provider'] = 'CPUExecutionProvider'
            assert events == [('neural_session_failure', exp)]

    for snapshot_fails in (False, True):
        events = []
        class FallSession:
            actual_device = 'COREML'
            def __init__(self, dev):
                self.device = dev
            def run(self, _o, inp):
                if self.device == 'COREML':
                    raise RuntimeError('private failure')
                return [inp['input']]
        def snap_fn(sf=snapshot_fails):
            if sf:
                raise OSError('private diagnostic failure')
            return {'private_commit_bytes': 42}
        with monkeypatch.context() as m:
            m.setattr(memory, 'failure_memory_snapshot', snap_fn)
            m.setattr(neural_runtime, '_session', lambda _p, _s, dev, _t: FallSession(dev))
            m.setattr(neural_runtime, 'log_action', lambda ev, **det: events.append((ev, det)))
            m.setattr(resource_policy, 'require_memory', lambda *_: None)
            neural_runtime.start_inference_job()
            try:
                planes = np.zeros((1, 2, 64, 64), np.float32)
                np.testing.assert_array_equal(neural_runtime.logits(planes, 'private-path', 'COREML', 1), planes)
                assert neural_runtime.actual_device() == 'CPU'
                f_det = [d for ev, d in events if ev == 'neural_session_failure']
                assert f_det == ([] if snapshot_fails else [{'shape': [2, 64, 64], 'private_commit_bytes': 42,
                                                            'requested_provider': 'CoreMLExecutionProvider',
                                                            'provider': 'CoreMLExecutionProvider'}])
                assert [d for ev, d in events if ev == 'neural_cpu_fallback'] == [
                    {'reasons': ('COREML (2, 64, 64): inference failed (RuntimeError)',)}]
            finally:
                neural_runtime.start_inference_job()

    snaps = []
    with monkeypatch.context() as m:
        m.setattr(memory, 'failure_memory_snapshot', lambda: snaps.append(True) or {})
        m.setattr(neural_runtime, '_session', lambda *_: SimpleNamespace(run=lambda _o, inp: [inp['input']]))
        neural_runtime.start_inference_job()
        planes = np.zeros((1, 2, 64, 64), np.float32)
        np.testing.assert_array_equal(neural_runtime.logits(planes, 'model', 'CPU', 1), planes)
        assert snaps == []

    for available in (True, False):
        def perf(ptr, _sz, av=available):
            if not av:
                return 0
            info = ptr._obj
            info.PageSize, info.CommitTotal, info.CommitLimit, info.PhysicalAvailable = 4096, 10, 20, 5
            return 1
        with monkeypatch.context() as m:
            m.setattr(memory.sys, 'platform', 'win32')
            m.setattr(ctypes, 'WinDLL', lambda *_a, **_kw: SimpleNamespace(GetPerformanceInfo=perf), raising=False)
            m.setattr(memory, '_process_counters', lambda extended=False, av=available:
                      SimpleNamespace(PrivateUsage=123, WorkingSetSize=45) if av else None)
            exp = {'commit_total_bytes': 40960, 'commit_limit_bytes': 81920, 'available_ram_bytes': 20480,
                   'private_commit_bytes': 123, 'working_set_bytes': 45} if available else {}
            assert memory.failure_memory_snapshot() == exp

    for failure in ('snapshot', 'logging'):
        orig = RuntimeError('original inference failure')
        def broken(*_a, **_kw):
            raise OSError('diagnostic failure')
        with monkeypatch.context() as m:
            m.setattr(neural_runtime, '_session', lambda *_: SimpleNamespace(
                run=lambda *_: (_ for _ in ()).throw(orig)))
            m.setattr(memory, 'failure_memory_snapshot', broken if failure == 'snapshot' else lambda: {})
            if failure == 'logging':
                m.setattr(neural_runtime, 'log_action', broken)
            neural_runtime.start_inference_job()
            with pytest.raises(RuntimeError) as caught:
                neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'CPU', 1)
            assert caught.value is orig


# ==================== Concurrency & Runtime Reset ====================

def test_runtime_state_reset_and_concurrency(monkeypatch, tmp_path):
    tree = ast.parse(Path(neural_runtime.__file__).read_text(encoding='utf-8'))
    assert [node for node in ast.walk(tree) if isinstance(node, ast.Global)] == []

    closed = []
    class _MockWorker:
        def __init__(self, tag):
            self.tag = tag
        def close(self):
            closed.append(self.tag)
    class _MockPool:
        def __init__(self):
            self.shutdown_args = None
        def shutdown(self, **kwargs):
            self.shutdown_args = kwargs
    class _MockTraced:
        ended = 0
        def end_profiling(self):
            self.ended += 1
            return 'mock-trace.json'

    state = neural_runtime.runtime_state()
    state.reset()
    pool, traced = _MockPool(), _MockTraced()
    state.device, state.worker = 'CUDA', _MockWorker('worker')
    state.idle_v4_cuda = (_MockWorker('idle'), ('TORCH_CUDA', (), ''))
    state.neural_pool, state.neural_pool_workers = pool, 4
    state.sessions['k'] = object()
    state.traced[('model.onnx', 0, 0, (2, 64, 64), 'CPU', '', 1)] = traced
    state.fallback_reasons.append('fallback')
    neural_runtime.reset_runtime_state()
    assert closed == ['worker', 'idle'] and pool.shutdown_args == {'wait': False} and traced.ended == 1
    assert state.device is None and state.worker is None and state.idle_v4_cuda is None
    assert state.neural_pool is None and state.neural_pool_workers == 0 and not state.sessions and not state.traced
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    assert neural_runtime._DEVICE == state.device == 'DIRECTML'
    monkeypatch.undo()
    assert neural_runtime._DEVICE is None and state.device is None

    # run_neural_tasks race
    neural_runtime.reset_runtime_state()
    try:
        assert neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2) == [2, 4, 6]
        orig_pool = neural_runtime.runtime_state().neural_pool
        orig_submit = orig_pool.submit
        entered, release, gate_lock, first = threading.Event(), threading.Event(), threading.Lock(), [True]
        def _gated_submit(*a, **kw):
            with gate_lock:
                should_pause, first[0] = first[0], False
            if should_pause:
                entered.set()
                assert release.wait(timeout=5)
            return orig_submit(*a, **kw)
        monkeypatch.setattr(orig_pool, 'submit', _gated_submit)
        outcome = {}
        def _worker():
            try:
                outcome['result'] = neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2)
            except BaseException as exc:
                outcome['exc'] = exc
        t = threading.Thread(target=_worker)
        t.start()
        assert entered.wait(timeout=5)
        neural_runtime.reset_runtime_state()
        release.set()
        t.join(timeout=5)
        assert not t.is_alive() and 'exc' not in outcome and outcome['result'] == [2, 4, 6]
        assert neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2) == [2, 4, 6]
        assert neural_runtime.runtime_state().neural_pool not in (None, orig_pool)
    finally:
        neural_runtime.reset_runtime_state()

    # resolve_device concurrent reset
    neural_runtime.reset_runtime_state()
    try:
        orig_refresh = neural_runtime.refresh_accelerator_pack
        refreshed, release, outcome = threading.Event(), threading.Event(), {}
        monkeypatch.setattr(neural_runtime, 'refresh_accelerator_pack',
                            lambda: (r := orig_refresh(), refreshed.set(), release.wait(5), r)[0])
        t = threading.Thread(target=lambda: outcome.__setitem__('device', neural_runtime.resolve_device(True)))
        t.start()
        assert refreshed.wait(timeout=5)
        neural_runtime.reset_runtime_state()
        release.set()
        t.join(timeout=5)
        assert not t.is_alive() and isinstance(outcome['device'], str)
    finally:
        neural_runtime.reset_runtime_state()

    # _clear_sessions concurrent reset
    neural_runtime.reset_runtime_state()
    try:
        errors = []
        for idx in range(20):
            k = ('model.onnx', 0, 0, (2, 64 + idx, 64), 'CUDA' if idx % 2 else 'CPU', 0, 1)
            state.sessions[k], state.traced[k] = object(), _MockTraced()
        def _clear_worker():
            try:
                for _ in range(20):
                    neural_runtime._clear_sessions(accelerators_only=False)
            except BaseException as exc:
                errors.append(exc)
        t1, t2 = threading.Thread(target=_clear_worker), threading.Thread(target=neural_runtime.reset_runtime_state)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not errors and not state.sessions and not state.traced
    finally:
        neural_runtime.reset_runtime_state()


def test_real_ort_trace_flush_and_concurrent_logits_reset(tmp_path, monkeypatch):
    pytest.importorskip('onnxruntime')
    model = weights_path('stackmff_v3_final.onnx')
    if not model:
        pytest.skip('stackmff_v3_final.onnx unavailable')

    with monkeypatch.context() as m:
        m.setenv(neural_runtime.OPERATOR_PROFILE_ENV, '1')
        m.setenv(neural_runtime.OPERATOR_PROFILE_DIR_ENV, str(tmp_path))
        neural_runtime.reset_runtime_state()
        try:
            held_session = neural_runtime._session(model, (2, 64, 64), 'CPU', 1)
            held_session.run(['logits'], {'input': np.zeros((1, 2, 64, 64), np.float32)})
            assert len(neural_runtime._TRACED) == 1
            neural_runtime.reset_runtime_state()
            assert not neural_runtime._TRACED
            traces = sorted(tmp_path.glob('openfocus-ort-*.json'))
            assert len(traces) == 1 and any(e.get('cat') == 'Node' for e in json.loads(traces[0].read_text(encoding='utf-8')))
            del held_session
        finally:
            neural_runtime.reset_runtime_state()

    monkeypatch.setenv('OPENFOCUS_DISABLE_NATIVE_STACKMFF', '1')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    neural_runtime.reset_runtime_state()
    try:
        with resource_policy.heavy_job(), neural_runtime.inference_job():
            baseline = neural_runtime.logits(planes, model, 'CPU', 1)
        assert len(neural_runtime._SESSIONS) == 1
        entered, release, outcome = threading.Event(), threading.Event(), {}
        def _trace_warm_hit(frame, event, arg):
            if (event == 'line' and frame.f_code is neural_runtime._session.__code__
                    and frame.f_locals.get('cached') is not None and not entered.is_set()):
                entered.set()
                assert release.wait(timeout=5)
                sys.settrace(None)
                return None
            return _trace_warm_hit
        def _run_interleaved():
            sys.settrace(_trace_warm_hit)
            try:
                with resource_policy.heavy_job(), neural_runtime.inference_job():
                    outcome['result'] = neural_runtime.logits(planes, model, 'CPU', 1)
            except BaseException as exc:
                outcome['exc'] = exc
            finally:
                sys.settrace(None)
        thread = threading.Thread(target=_run_interleaved)
        thread.start()
        assert entered.wait(timeout=5)
        neural_runtime.reset_runtime_state()
        assert not neural_runtime._SESSIONS
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive() and 'exc' not in outcome
        np.testing.assert_array_equal(outcome['result'], baseline)

        stop, reset_errors = threading.Event(), []
        def _resetter():
            try:
                while not stop.is_set():
                    neural_runtime.reset_runtime_state()
            except BaseException as exc:
                reset_errors.append(exc)
        rt = threading.Thread(target=_resetter)
        rt.start()
        try:
            for _ in range(4):
                with resource_policy.heavy_job(), neural_runtime.inference_job():
                    out = neural_runtime.logits(planes, model, 'CPU', 1)
                np.testing.assert_array_equal(out, baseline)
        finally:
            stop.set()
            rt.join(timeout=5)
        assert not reset_errors
    finally:
        neural_runtime.reset_runtime_state()


# ==================== Bounded Streaming & Reconstruction ====================

@pytest.mark.parametrize('mode', ['hard', 'soft'])
def test_streamed_v3_and_v1_color_reconstruction(mode):
    frames = _mixed_frames()
    probs = np.random.default_rng(7).random((len(frames), 13, 17), dtype=np.float32)
    probs /= probs.sum(axis=0, keepdims=True)
    normalized, _ = normalize_fuse_input(frames)
    stacked = np.stack(normalized).astype(np.float32)
    if mode == 'hard':
        expected = stacked[probs.argmax(axis=0), np.arange(13)[:, None], np.arange(17)[None, :]]
    else:
        expected = (probs[..., None] * stacked).sum(axis=0)
    np.testing.assert_allclose(stackmffv3._blend_tile(probs, frames, mode), expected, rtol=1e-6, atol=1e-5)

    if mode == 'hard':
        blue, green, red = np.moveaxis(np.stack(normalized), -1, 0)
        luma = 0.299 * red + 0.587 * green + 0.114 * blue
        target = np.random.default_rng(4).uniform(0, 255, (13, 17)).astype(np.float32)
        nearest = np.abs(luma - target).argmin(axis=0)
        rows, cols = np.arange(13)[:, None], np.arange(17)[None, :]
        cb = ((blue - luma) * 0.564 + 128.0)[nearest, rows, cols] - 128.0
        cr = ((red - luma) * 0.713 + 128.0)[nearest, rows, cols] - 128.0
        exp_v1 = np.clip(np.stack((target + 1.773 * cb, target - 0.714 * cr - 0.344 * cb, target + 1.403 * cr), axis=-1), 0, 255)
        np.testing.assert_array_equal(neural_common.tensor_to_bgr(target, frames), exp_v1)


@pytest.mark.parametrize('mixed_depth', [False, True])
@pytest.mark.parametrize('gains', [None, (1.0, 0.79, 1.21), (1.0, (1.2, 0.8, 1.4), 1.21)])
def test_lazy_tiles_match_eager_packed_exposure(mixed_depth, gains):
    from utils.image_utils import apply_exposure_gain

    frames = _mixed_frames()
    if not mixed_depth:
        frames[1] = frames[1].astype(np.uint8)
    eager, _ = normalize_fuse_input([frame[12:13].copy() for frame in frames])
    if gains is not None:
        eager = [apply_exposure_gain(frame, gain) for frame, gain in zip(eager, gains)]
    sources = neural_common.tile_sources(frames, (0, 12, 17, 13), exposure_gains=gains)
    for source, frame, expected in zip(sources, frames, eager):
        image = source_frames.resolve_frame(source)
        assert image.dtype == source.dtype == expected.dtype and image.flags.c_contiguous
        assert np.shares_memory(image, frame) == isinstance(source, np.ndarray)
        np.testing.assert_array_equal(image, expected)
    np.testing.assert_array_equal(neural_common.stage_planes(sources, 1), neural_common.stage_planes(eager, 1))


def test_tiled_v1_releases_packed_pixels_and_v2_single_tile_matches_whole(monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion

    with monkeypatch.context() as m:
        m.setattr(MultiFocusFusion, '_validate_environment', lambda self: None)
        m.setattr(neural_runtime, 'probabilities', lambda planes, *_: np.full_like(planes, 1 / planes.shape[1]))
        pack, packed = neural_common.copy_tile_colors, []
        def track(pixels, normalize_stack, gain):
            if packed:
                assert packed[-1]() is None
            crop = pack(pixels, normalize_stack, gain)
            packed.append(weakref.ref(crop))
            return crop
        m.setattr(neural_common, 'copy_tile_colors', track)
        frames = _mixed_frames()
        res = MultiFocusFusion('stackmff', use_gpu=False)._fuse_tiled(
            frames, 'stackmff', block_size=8, overlap=2, exposure_gains=(1.0, 0.79, 1.21), thread_count=1)
        assert res.shape == frames[0].shape and len(packed) > len(frames) and packed[-1]() is None

    pytest.importorskip('onnxruntime')
    frames = _mixed_frames()
    model = weights_path('stackmff_v2_final.onnx')
    _img, exp_depth, exp_idx = v2.infer(frames, model, False, thread_count=1)
    depth, index = tiled.tiled_depth(tiled._Source(frames, None, None, None), model, False, tile_size=32, thread_count=1)
    np.testing.assert_allclose(depth, exp_depth, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(index, exp_idx)


@pytest.mark.parametrize('shape,origin,dtypes,gains', [
    ((99, 97, 3), (0, 0), (np.uint8, np.uint8), None),
    ((99, 97, 4), (64, 64), (np.uint16, np.uint8), None),
    ((13, 17, 1), (0, 0), (np.uint8, np.uint16), (1.17, 0.83)),
    ((64, 64), (0, 0), (np.float32, np.float32), None),
])
def test_v2_tile_planes_match_packed_crop_staging(shape, origin, dtypes, gains):
    rng = np.random.default_rng(519)
    frames = [rng.uniform(0, 255, shape).astype(dt) if dt == np.float32 else rng.integers(0, np.iinfo(dt).max, shape, dtype=dt)
              for dt in dtypes]
    source = tiled._Source(frames, None, gains, None)
    region = (*origin, 64, 64)
    crops = [neural_common.working_frame(source.get(i, region), source.mixed_16).copy() for i in range(len(frames))]
    expected = neural_common.stage_planes(crops, neural_common.ATTENTION_PAD_ALIGN)
    actual = tiled._stage_tile_planes(source, region, None)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('cancel_after', [None, 2, 4])
def test_v2_tile_planes_release_crop_before_next_read(monkeypatch, cancel_after):
    class LazySource:
        items, mixed_16, previous, staged = range(4), False, None, 0
        def get(self, index, _region):
            assert index == self.staged and (self.previous is None or self.previous() is None)
            crop = np.full((64, 64, 3), index + 1, dtype=np.uint16 if index % 2 else np.uint8)
            self.previous = weakref.ref(crop)
            return crop

    source, convert = LazySource(), neural_common.write_luma_plane
    monkeypatch.setattr(neural_common, 'write_luma_plane',
                        lambda f, dst: (setattr(source, 'staged', source.staged + 1), convert(f, dst))[1])
    if cancel_after is not None:
        with pytest.raises(RegistrationCancelled):
            tiled._stage_tile_planes(source, (0, 0, 64, 64), lambda: source.staged == cancel_after)
        assert source.staged == cancel_after and source.previous() is None
        return
    actual = tiled._stage_tile_planes(source, (0, 0, 64, 64), None)
    assert source.previous() is None and source.staged == len(source.items)
    crops = [np.full((64, 64, 3), i + 1, dtype=np.uint16 if i % 2 else np.uint8) for i in source.items]
    np.testing.assert_array_equal(actual, neural_common.stage_planes(
        [neural_common.working_frame(c, c.dtype == np.uint16) for c in crops], 64))


@pytest.mark.parametrize('layout', ['c', 'fortran', 'cropped'])
@pytest.mark.parametrize('dtype', [np.float16, np.float32])
def test_v2_expected_positions_matches_promoted_reference(layout, dtype):
    logits = np.random.default_rng(18).normal(size=(1, 137, 17, 41)).astype(dtype)
    if layout == 'fortran':
        logits = np.asfortranarray(logits)
    elif layout == 'cropped':
        logits = logits[..., 1::2]
    expected = (neural_runtime.softmax(logits) * np.arange(1, 138, dtype=np.float32)[None, :, None, None]).sum(axis=1)[0]
    actual = v2._expected_positions(logits, None)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('channels,mixed', [(0, True), (1, False), (3, True), (3, False)])
def test_v2_whole_and_tiled_match_padded_reference(monkeypatch, channels, mixed):
    rng = np.random.default_rng(218)
    h, w = 49, 91
    shape = (h, w) + ((channels,) if channels else ())
    frames = [rng.integers(0, 65536 if dt == np.uint16 else 256, shape, dtype=dt)
              for dt in (np.uint8, np.uint16 if mixed else np.uint8, np.uint8)]
    normalized, _ = normalize_fuse_input(frames)
    logits = rng.normal(size=(1, 3, 64, 128)).astype(np.float32) * np.float32(0.3)
    logits[0, :, 0, 0], logits[0, :, 0, 1] = [4, -4, -4], [-4, -4, 4]
    logits[0, :, -1, 0], logits[0, :, -1, -1] = [30, -30, -30], [-30, -30, 30]
    positions = (neural_runtime.softmax(logits) * np.arange(1, 4, dtype=np.float32)[None, :, None, None]).sum(axis=1)[0]
    lo, hi = positions.min(), positions.max()
    exp_depth = ((positions - lo) / (hi - lo + 1e-8))[:h, :w]
    exp_idx = np.clip(np.rint(exp_depth * 2), 0, 2).astype(np.int64)
    expected = np.stack(normalized)[exp_idx, np.arange(h)[:, None], np.arange(w)[None, :]]
    if channels == 1:
        expected = expected[..., 0]

    tile_calls, previous = 0, None
    def run_model(planes, *_):
        nonlocal tile_calls, previous
        assert previous is None or previous() is None
        if planes.shape[-1] == 64:
            scores = logits[..., (tile_calls % 2) * 64:(tile_calls % 2) * 64 + 64].copy()
            tile_calls += 1
        else:
            assert planes.shape == logits.shape
            scores = logits.copy()
        previous = weakref.ref(scores)
        return scores

    plan = SimpleNamespace(native_threads=1)
    monkeypatch.setattr(neural_runtime, 'logits', run_model)
    monkeypatch.setattr(v2, '_prepare_inference', lambda *a, **k: ('model', 'CPU', plan))
    monkeypatch.setattr(tiled, '_plan', lambda *_: (64, 'model', 'CPU', plan))
    whole, depth, index = v2._infer_under_lease(frames, 'model', False)
    tile_depth, tile_index = tiled._tiled_depth_under_lease(tiled._Source(frames, None, None, None), 'model', False, tile_overlap=0)
    tile_image = tiled._tiled_fusion_under_lease(frames, None, 'model', False, tile_overlap=0)
    assert tile_calls == 4 and previous() is None
    for ad, ai, im in ((depth, index, whole), (tile_depth, tile_index, tile_image)):
        np.testing.assert_array_equal(ad, exp_depth)
        np.testing.assert_array_equal(ai, exp_idx)
        assert im.dtype == expected.dtype
        np.testing.assert_array_equal(im, expected)


@pytest.mark.parametrize('mixed,channels,gains', [
    (False, 4, (1.14, 0.71)), (True, 4, (1.14, 0.71)),
    (True, 3, ((1.14, 0.76, 1.20), (0.71, 1.02, 0.54))), (False, 4, ((1.14, 0.76, 1.20), (0.71, 1.02, 0.54))),
])
def test_v2_tiled_selected_pixels_keep_exposure_and_alpha(monkeypatch, mixed, channels, gains):
    from utils.image_utils import apply_exposure_gain

    rng = np.random.default_rng(316)
    h, w = 129, 11
    shape, dtype = (h, w, channels), np.uint16 if mixed else np.uint8
    frames = [rng.integers(0, 256, shape, np.uint8), rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype)]
    index = rng.integers(0, 2, (h, w), np.int64)
    normalized, _ = normalize_fuse_input(frames)
    expected = np.stack([apply_exposure_gain(f, g) for f, g in zip(normalized, gains)])[index, np.arange(h)[:, None], np.arange(w)[None, :]]
    monkeypatch.setattr(tiled, '_tiled_depth_under_lease', lambda *_: (None, index))
    actual = tiled._tiled_fusion_under_lease(frames, None, 'model', False, exposure_gains=gains)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('shape', [(257, 11), (257, 11, 3)], ids=['gray', 'bgr'])
@pytest.mark.parametrize('cancel', [False, True])
def test_v2_sparse_sampling_releases_sources_and_skips_unused_strips(monkeypatch, cancel, shape):
    frames = [np.full(shape, layer + 1, np.uint8) for layer in range(200)]
    index = np.zeros((shape[0], shape[1] + 1), dtype=np.int64)[:, :-1]
    index[0, :2], index[-1] = (-1, len(frames)), len(frames) - 1
    resolved, borrowed, orig_region, first = [], [], frame_storage.frame_region, (0,) * len(shape)

    def resolve(frame, **kwargs):
        assert not resolved or resolved[-1][1]() is None
        image = frame.copy()
        resolved.append((int(image[first]), weakref.ref(image)))
        return image
    def borrow(image, rows):
        borrowed.append((int(image[first]), rows.start))
        return orig_region(image, rows)
    monkeypatch.setattr(source_frames, 'resolve_frame', resolve)
    monkeypatch.setattr(frame_storage, 'frame_region', borrow)
    if cancel:
        with pytest.raises(RegistrationCancelled):
            v2._sample(frames, index, lambda: bool(resolved))
        assert [layer for layer, _ in resolved] == [1] and not borrowed
    else:
        actual = v2._sample(frames, index)
        assert [(layer, ref()) for layer, ref in resolved] == [(1, None), (200, None)]
        assert borrowed == [(1, 0), (1, 128), (200, 256)]
        expected = np.ones(shape, np.float32)
        expected[0, :2], expected[-1] = 0, 200
        np.testing.assert_array_equal(actual, expected)


def test_v2_tiled_admission_and_two_hundred_frames_plan():
    h, w, channels = 1545, 2041, 3
    padded_px, strip_px = 1600 * 2048, 128 * 2048
    depth_bytes = padded_px * 12 + strip_px * 12
    color_bytes = padded_px * 8 + h * w * channels * 4 + strip_px * (1 + 8 * channels)
    assert tiled.tiled_output_bytes(h, w, channels, 0) == depth_bytes
    assert tiled.tiled_output_bytes(h, w, channels, 1) == max(depth_bytes, color_bytes)

    snap = resource_policy.ResourceSnapshot(available_ram=12 * GiB, total_ram=16 * GiB, physical_cores=4, logical_cpus=8)
    block, plan = resource_policy.plan_neural_tiles(200, 5520, 8288, 3, 1024, 'CPU',
                                                    neural_runtime.estimate_inference_bytes, snapshot=snap)
    assert 64 <= block <= 1024 and plan.workers == plan.max_in_flight == 1 and plan.ram_budget <= snap.available_ram


@pytest.mark.parametrize('entry', ['fusion', 'stackmff', 'stackmffv2', 'stackmffv3'])
def test_directory_rejects_oversized_frame_before_decode(tmp_path, monkeypatch, entry):
    from PIL import Image
    from core.multi_focus_fusion import MultiFocusFusion

    monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', None)
    frame = np.zeros((8, 8, 3), np.uint8)
    for name in ('first.png', 'second.png'):
        assert cv2.imwrite(str(tmp_path / name), frame)
    path = tmp_path / 'second.png'
    encoded = bytearray(path.read_bytes())
    encoded[16:24] = struct.pack('>II', 500000, 500000)
    encoded[29:33] = struct.pack('>I', zlib.crc32(encoded[12:29]))
    path.write_bytes(encoded)
    oversized_paths = {str(path)}
    if entry == 'stackmffv2':
        first_path = tmp_path / 'first.png'
        first_path.write_bytes(encoded)
        oversized_paths.add(str(first_path))
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: resource_policy.ResourceSnapshot(available_ram=2 * GiB, total_ram=4 * GiB,
                                                                         physical_cores=2, logical_cpus=2))
    monkeypatch.setattr(source_frames, 'SOURCE_CACHE', source_frames.FrameCache(0))
    decoded, original = [], image_loader.decode_image
    monkeypatch.setattr(image_loader, 'decode_image', lambda p, **kw: (decoded.append(p), original(p, **kw))[1])

    with pytest.raises(resource_policy.ResourceLimitError):
        if entry == 'fusion':
            MultiFocusFusion(algorithm='guided_filter', use_gpu=False).fuse(str(tmp_path))
        elif entry == 'stackmff':
            for item in neural_common.read_stack(str(tmp_path), None):
                source_frames.resolve_frame(item)
        elif entry == 'stackmffv2':
            src = tiled._Source(str(tmp_path), None, None, None)
            src.get(0)
            src.get(1)
        else:
            for item in stackmffv3._read_stack(str(tmp_path), None):
                source_frames.resolve_frame(item)
    assert oversized_paths.isdisjoint(decoded)


@pytest.mark.parametrize('method', ['stackmff', 'stackmffv2', 'stackmffv3'])
@pytest.mark.parametrize('exposure_match', [False, True])
def test_direct_neural_mixed_depth_matches_normalized_consumer(method, exposure_match):
    pytest.importorskip('onnxruntime')
    from core.multi_focus_fusion import MultiFocusFusion

    frames = _mixed_frames()
    originals = [f.copy() for f in frames]
    normalized, is_16bit = normalize_fuse_input(frames)
    outputs = [quantize_fuse_output(MultiFocusFusion(method, use_gpu=False, tile_enabled=False,
                                                     exposure_match=exposure_match).fuse(inp, thread_count=1), is_16bit)
               for inp in (normalized, frames)]
    np.testing.assert_array_equal(outputs[0], outputs[1])
    for frame, orig in zip(frames, originals):
        np.testing.assert_array_equal(frame, orig)


@pytest.mark.parametrize('exposure_match', [False, True])
def test_tiled_preparation_survives_transport_and_rejects_changed_source(tmp_path, monkeypatch, exposure_match):
    from core.frame_transport import FrameDecoder, FrameEncoder
    from core.multi_focus_fusion import MultiFocusFusion

    frames = []
    for index, pixels in enumerate(_mixed_frames()):
        path = tmp_path / f'{index}.tif'
        assert imwrite_auto(str(path), pixels)
        frames.append(source_frames.scan_source(str(path))[0])

    calls, orig_decode = [], source_frames.SourceFrame._decode
    monkeypatch.setattr(source_frames.SourceFrame, '_decode',
                        lambda f, k, c, sc=None: (calls.append(f.path), orig_decode(f, k, c, sc))[1])
    monkeypatch.setattr(stackmffv3, '_probabilities', lambda batch, *_: np.full_like(batch, 1 / batch.shape[1]))
    monkeypatch.setattr(MultiFocusFusion, '_validate_environment', lambda self: None)
    fusion = lambda: MultiFocusFusion('stackmffv3', use_gpu=False, tile_enabled=True, tile_threshold=1,
                                      tile_block_size=8, tile_overlap=2, exposure_match=exposure_match, base_frame='first')

    first = fusion()
    first.retain_preparation = True
    with frame_storage.scratch_directory():
        normalized, _ = normalize_fuse_input(_mixed_frames())
        reference = fusion()._fuse_under_lease(normalized, None, None, None, thread_count=1)
        expected = first._fuse_under_lease(frames, None, None, None, thread_count=1)
    np.testing.assert_array_equal(reference, expected)
    assert first.prepared_cache is not None
    if exposure_match:
        assert [f.dtype for f in first.prepared_cache] == [f.dtype for f in frames]
    snapshot_paths = [frame_storage.describe_frame(f.source)['path'] for f in first.prepared_cache]
    encoder = FrameEncoder()
    transferred = FrameDecoder().decode(encoder.encode(first.prepared_cache))
    source_frames.SOURCE_CACHE.clear()
    decoded_count = len(calls)
    second = fusion()
    second.prepared_cache = transferred
    monkeypatch.setattr(MultiFocusFusion, '_exposure_gains_for_source', lambda *a, **kw: pytest.fail('recomputed cached gains'))
    with frame_storage.scratch_directory():
        actual = second._fuse_under_lease(frames, None, None, None, thread_count=1)
    np.testing.assert_array_equal(actual, expected)
    assert len(calls) == decoded_count

    with frame_storage.scratch_directory(), pytest.raises(RegistrationCancelled):
        second._fuse_under_lease(frames, None, lambda: True, None, thread_count=1)
    stat = os.stat(frames[0].path)
    os.utime(frames[0].path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    with frame_storage.scratch_directory(), pytest.raises(OSError, match='Source changed'):
        second._fuse_under_lease(frames, None, None, None, thread_count=1)
    del second, first, transferred, encoder
    gc.collect()
    assert all(not os.path.exists(p) for p in snapshot_paths)


@pytest.mark.parametrize('method', ['stackmff', 'stackmffv2', 'stackmffv3'])
@pytest.mark.parametrize('exposure_match', [False, True])
def test_deep_tiled_fusion_preserves_mixed_tiff_pixels(tmp_path, monkeypatch, method, exposure_match):
    pytest.importorskip('onnxruntime')
    import tifffile
    from core import multi_focus_fusion

    frames = []
    for index, pixels in enumerate(_mixed_frames()):
        path = tmp_path / f'{index}.tif'
        tifffile.imwrite(path, pixels[..., ::-1], photometric='rgb', compression='deflate' if index == 2 else None)
        frames.extend(source_frames.scan_source(str(path), header_only=True))

    def fuse():
        fusion = multi_focus_fusion.MultiFocusFusion(method, use_gpu=False, tile_threshold=1, tile_block_size=13,
                                                   tile_overlap=2, exposure_match=exposure_match)
        steps = []
        result = fusion.fuse(frames, thread_count=1, progress_callback=lambda d, t: steps.append((d, t)))
        assert steps[0][0] == 0 and steps[-1][0] == steps[-1][1] and all(t == steps[-1][1] for _, t in steps)
        return result

    expected = fuse()
    monkeypatch.setattr(multi_focus_fusion, '_PREPARED_CACHE_BYTES', sum(f.nbytes for f in frames))
    monkeypatch.setattr(source_frames, 'SOURCE_CACHE', source_frames.FrameCache(0))
    decode_tiff, decoded = image_loader.decode_tiff_page, []
    monkeypatch.setattr(image_loader, 'decode_tiff_page', lambda p, *a, **kw: (decoded.append(p), decode_tiff(p, *a, **kw))[1])
    np.testing.assert_array_equal(fuse(), expected)
    assert set(decoded) == {frames[2].path}


@pytest.mark.parametrize('byteorder', ['<', '>'])
def test_tiff_regions_preserve_byte_order_and_source_identity(tmp_path, byteorder):
    import tifffile

    images = np.random.default_rng(109).integers(0, 65536, (2, 71, 76, 3), dtype=np.uint16)
    path = tmp_path / 'pages.tiff'
    with tifffile.TiffWriter(path, byteorder=byteorder) as writer:
        for image in images:
            writer.write(image, photometric='rgb', rowsperstrip=7, contiguous=False)
    mapped = source_frames.map_native_rgb_tiffs(source_frames.scan_source(str(path), header_only=True))
    for image, frame in zip(images, mapped, strict=True):
        image_map = source_frames.resolve_frame(frame)
        if np.dtype('u2').newbyteorder(byteorder).isnative:
            assert isinstance(image_map, np.memmap) and os.path.samefile(image_map.filename, path)
        with frame_storage.frame_region(image_map, np.s_[4:66, 3:73]) as pixels:
            np.testing.assert_array_equal(pixels, image[4:66, 3:73, ::-1])
    stamp = path.stat()
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    with pytest.raises(OSError, match='Source changed'):
        source_frames.resolve_frame(mapped[1])


# ==================== Backend Admission & V4 Routing ====================

def _adm_frames():
    return [np.full((8, 8, 3), value, np.uint8) for value in (10, 90, 170)]


@pytest.mark.parametrize('adapter', [stackmff_v1, v2, stackmffv3])
@pytest.mark.parametrize('device', ['CPU', 'DIRECTML', 'COREML', 'TORCH_MPS'])
def test_all_adapters_admit_host_memory_before_session(monkeypatch, adapter, device):
    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda _: device)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'CPU')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ())
    if adapter is stackmffv3:
        monkeypatch.setattr(stackmffv3, '_resolve_device', lambda _: device)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: _snapshot())
    _, actual_device, plan = adapter._prepare_inference(_adm_frames(), 'model.onnx', device != 'CPU', thread_count=2)
    assert actual_device == device and plan.native_threads <= 2 and plan.ram_budget > 0

    for kw in ({'available_ram': 1024}, {'commit_headroom': 1024}):
        monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, kw=kw, **k: _snapshot(**kw))
        with pytest.raises(resource_policy.ResourceLimitError):
            adapter._prepare_inference(_adm_frames(), 'model.onnx', device != 'CPU')


@pytest.mark.parametrize('kind', ['DIRECTML', 'CUDA', 'ROCM', 'XPU'])
@pytest.mark.parametrize('free,total', [(0, 0), (GiB // 2, 8 * GiB)])
def test_insufficient_or_unknown_device_memory_falls_back_before_inference(monkeypatch, kind, free, total):
    if kind not in neural_runtime._PROVIDER:
        pytest.skip(f'{kind} ONNX provider is not supported by this runtime')
    devices = []
    monkeypatch.setattr(neural_runtime, '_session',
                        lambda _p, _s, dev, _t: (devices.append(dev), SimpleNamespace(run=lambda _o, inp: [np.zeros_like(inp['input'])]))[1])
    monkeypatch.setattr(neural_runtime, '_DEVICE', kind)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', (neural_runtime._PROVIDER[kind],))
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: _snapshot(kind, free, total))
    neural_runtime.start_inference_job()
    planes = np.zeros((1, 3, 64, 64), np.float32)
    assert neural_runtime.logits(planes, 'model.onnx', kind, 1).shape == planes.shape
    assert devices == ['CPU'] and neural_runtime.actual_device() == 'CPU' and neural_runtime.cached_device() == kind
    neural_runtime.start_inference_job()


def test_directml_admission_and_coreml_shared_memory(monkeypatch):
    devices = []
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_session', lambda _p, _s, dev, _t: (
            devices.append(dev), SimpleNamespace(actual_device='DIRECTML', run=lambda _o, inp: [np.zeros_like(inp['input'])]))[1])
        m.setattr(resource_policy, 'probe_resources', lambda *a, **k: _snapshot('DIRECTML', 8 * GiB, 8 * GiB))
        neural_runtime.start_inference_job()
        neural_runtime.logits(np.zeros((1, 3, 64, 64), np.float32), 'model.onnx', 'DIRECTML', 1)
        assert devices == ['DIRECTML'] and neural_runtime.actual_device() == 'DIRECTML'
        neural_runtime.start_inference_job()

    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda _: 'COREML')
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: _snapshot('COREML', available_ram=1024))
    with pytest.raises(resource_policy.ResourceLimitError):
        v2._prepare_inference(_adm_frames(), 'model.onnx', True)


@pytest.mark.parametrize('fallback', ['COREML', 'CPU'])
def test_mps_host_charge_in_planners_preflight_and_live_limits(monkeypatch, fallback):
    from core.render_preflight import estimate_render_memory
    from fusion_methods.neural_common import attention_inference_bytes

    device, model, frames, shape = 'TORCH_MPS', 'model.onnx', [np.zeros((64, 64, 3), np.uint8)] * 3, (3, 64, 64, 3)
    estimate_inf, startup = neural_runtime.estimate_inference_bytes, neural_runtime.native_startup_bytes(device)
    whole, vram = attention_inference_bytes(*shape, device)
    coreml, _ = attention_inference_bytes(*shape, 'COREML')
    delta = estimate_inf(3, 64, 64, device) - estimate_inf(3, 64, 64, 'COREML')
    assert whole == coreml + delta + startup and vram == 0
    tile_args = (*shape, 64)
    tile, _ = resource_policy.neural_tile_bytes(*tile_args, device, estimate_inf)
    assert tile == resource_policy.neural_tile_bytes(*tile_args, 'COREML', estimate_inf)[0] + delta + startup

    with monkeypatch.context() as m:
        m.setattr(neural_runtime, 'resolve_device', lambda _: device)
        m.setattr(neural_runtime, 'cached_device', lambda: device)
        m.setattr(neural_runtime, '_DEVICE', fallback)
        m.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('CoreMLExecutionProvider',) if fallback == 'COREML' else ())
        m.setattr(neural_runtime, '_vram_snapshot', lambda _: pytest.fail('MPS queried VRAM'))
        headroom = whole
        m.setattr(resource_policy, 'probe_resources', lambda kind='CPU': _snapshot(kind, commit_headroom=headroom))
        with neural_runtime.inference_job():
            _, selected, plan = stackmff_v1._prepare_inference(frames, model, True)
            assert selected == device and plan.vram_budget == 0
            assert (estimate_render_memory(frames, 'stackmff', {}).device,
                    estimate_render_memory(frames, 'stackmff', {}).vram_required) == (device, 0)
            headroom = tile
            block, plan = resource_policy.plan_neural_tiles(*tile_args, device, estimate_inf)
            assert (block, plan.device_kind, plan.required_ram, plan.required_vram) == (64, device, tile, 0)
            headroom -= 1
            assert resource_policy.plan_neural_tiles(*tile_args, device, estimate_inf)[1].device_kind == fallback
            headroom = whole - 1
            assert stackmff_v1._prepare_inference(frames, model, True)[1] == fallback
            pre = estimate_render_memory(frames, 'stackmff', {})
            assert pre.device == fallback and pre.vram_required == 0 and pre.accelerator == device and not pre.ram_short
        neural_runtime.start_inference_job()

    if fallback == 'CPU':
        s3 = (3, 64, 64)
        inf = estimate_inf(*s3, device) + int(np.prod(s3)) * 4
        hr = inf + startup
        monkeypatch.setattr(resource_policy, 'probe_memory', lambda: _snapshot(commit_headroom=hr))
        monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda _: pytest.fail('MPS queried VRAM'))
        with neural_runtime.inference_job():
            neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(ram_budget=hr, device_kind=device))
            assert neural_runtime._memory_refusal('model', s3, device, 1) is None
            hr = inf
            assert 'Host memory budget' in neural_runtime._memory_refusal('model', s3, device, 1)
            with monkeypatch.context() as m:
                m.setattr(neural_runtime, '_WORKER', object())
                assert neural_runtime._memory_refusal('model', s3, device, 1) is None
                neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(ram_budget=inf + startup - 1, device_kind=device))
                assert 'Host memory plan budget' in neural_runtime._memory_refusal('model', s3, device, 1)
        neural_runtime.start_inference_job()


@pytest.mark.parametrize('device', ['TORCH_CUDA', 'TORCH_MPS'])
def test_deep_tile_planner_admits_native_attention_with_bounded_workspace(monkeypatch, device):
    from core.models.attention_workspace import released_attention_workspace_bytes

    estimate = neural_runtime.estimate_inference_bytes
    args = (500, 4320, 7680, 3, 128)
    host, vram = resource_policy.neural_tile_bytes(*args, device, estimate)
    assert released_attention_workspace_bytes(500, 128, 128) == 64 * 1024**2
    assert vram < 4 * GiB and estimate(500, 128, 128, 'CUDA') > vram
    monkeypatch.setattr(resource_policy, 'vram_budget', lambda _: vram)
    block, plan = resource_policy.plan_neural_tiles(
        *args, device, estimate, snapshot=_snapshot(device, free_vram=4 * GiB, total_vram=4 * GiB, commit_headroom=host))
    assert (block, plan.device_kind, plan.required_ram, plan.required_vram) == (128, device, host, vram if device == 'TORCH_CUDA' else 0)


def test_v4_admission_routing_fallback_and_retry(monkeypatch, tmp_path):
    from core.algorithm_adapters import stackmffv4_needs_tiles
    from core.render_preflight import estimate_render_memory
    from fusion_methods.inference_client import WorkerError
    from locales import trans

    args = (500, 4320, 7680, 3, 128)
    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_JOB_PACK', (('TENSORRT', 'TORCH_CUDA'), (), 'NVIDIA'))
        m.setattr(neural_runtime, '_DEVICE', 'CPU')
        m.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ())
        vram = resource_policy.neural_tile_bytes(*args, 'TORCH_CUDA', neural_runtime.estimate_inference_bytes)[1]
        snap = _snapshot('TENSORRT', free_vram=8 * GiB, total_vram=8 * GiB, available_ram=16 * GiB)
        m.setattr(resource_policy, 'vram_budget', lambda _: vram)
        assert resource_policy.plan_neural_tiles(*args, 'TENSORRT', neural_runtime.estimate_inference_bytes, snapshot=snap)[1].device_kind == 'TORCH_CUDA'
        vram = resource_policy.neural_tile_bytes(*args, 'TENSORRT', neural_runtime.estimate_inference_bytes)[1]
        assert resource_policy.plan_neural_tiles(*args, 'TENSORRT', neural_runtime.estimate_inference_bytes, snapshot=snap)[1].device_kind == 'TENSORRT'

    block, plan = resource_policy.plan_neural_tiles(
        52, 3908, 5216, 3, 1024, 'CPU', neural_runtime.estimate_linear_inference_bytes,
        streamed_crops=True, snapshot=_snapshot(available_ram=14 * GiB, commit_headroom=12 * GiB), user_threads=2)
    assert plan.native_threads == 2
    if neural_runtime._native_stackmff_logits_fn() is not None:
        assert block == 1024 and plan.required_ram <= 12 * GiB
        assert plan.required_ram < 605 * 52 * block**2
    else:
        assert 512 <= block <= 576 and 605 * 52 * block**2 < plan.required_ram <= 12 * GiB

    with monkeypatch.context() as m:
        frames = [np.zeros((512, 512, 3), np.uint8)] * 8
        m.setattr(neural_runtime, 'cached_device', lambda: 'DIRECTML')
        m.setattr(resource_policy, 'probe_resources', lambda *_: _snapshot('DIRECTML', free_vram=2 * GiB, total_vram=8 * GiB))
        m.setattr(resource_policy, 'vram_budget', lambda _: 2 * GiB)
        assert stackmffv4_needs_tiles(frames, 2048, device='DIRECTML')
        est = estimate_render_memory(frames, 'stackmffv4', {}, tile_block=1024, tile_threshold=2048)
        assert est.device == 'DIRECTML' and est.tile == 448 and est.fusion_ram < est.vram_required <= 2 * GiB

    model = weights_path('stackmff_v4_flash.onnx')
    with monkeypatch.context() as m:
        snap = _snapshot('TORCH_CUDA', free_vram=2 * GiB, total_vram=8 * GiB)
        m.setattr(neural_runtime, '_PACK', (('TENSORRT', 'TORCH_CUDA'), (), 'NVIDIA'))
        m.setattr(resource_policy, 'probe_resources', lambda *_: snap)
        m.setattr(resource_policy, 'probe_memory', lambda: snap)
        m.setattr(resource_policy, 'vram_budget', lambda _: 1600 << 20)
        shape = (13, 1024, 1024)
        with neural_runtime.inference_job():
            est = estimate_render_memory([np.zeros(shape[1:] + (3,), np.uint8)] * shape[0], 'stackmffv4', {}, tile_block=1024, tile_threshold=512)
            assert (est.device, est.tile) == ('TORCH_CUDA', 1024)
            assert neural_runtime._memory_refusal(model, shape, 'TORCH_CUDA', 1) is None
            neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(ram_budget=8 * GiB, device_kind='TORCH_CUDA', vram_budget=est.vram_required - 1))
            assert 'GPU memory plan budget' in neural_runtime._memory_refusal(model, shape, 'TORCH_CUDA', 1)

    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
        m.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
        m.setattr(resource_policy, 'probe_memory', _snapshot)
        m.setattr(neural_runtime, '_vram_snapshot', lambda kind: _snapshot(kind, 4 * GiB, 8 * GiB))
        m.setattr(neural_runtime, '_run_native', lambda *_: (_ for _ in ()).throw(WorkerError('CUDA operation unavailable')))
        m.setattr(neural_runtime, '_run_ort', lambda p, _path, kind, *_: (p, kind))
        with neural_runtime.inference_job():
            neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(ram_budget=GiB, vram_budget=80 << 20, device_kind='TORCH_CUDA'))
            neural_runtime.logits(np.zeros((1, 13, 64, 64), np.float32), model, 'TORCH_CUDA', 1)
            assert neural_runtime.actual_device() == 'DIRECTML'
            assert 'CUDA operation unavailable' in neural_runtime.device_diagnostics()['fallback_reasons'][0]

    with monkeypatch.context() as m:
        m.setattr(neural_runtime, '_PACK', (('TENSORRT', 'TORCH_CUDA'), (), 'NVIDIA'))
        assert neural_runtime.resolve_job_device(True, linear_layers=True, model_path=copyfile(model, tmp_path / 'renamed.onnx')) == 'TORCH_CUDA'
        assert neural_runtime.resolve_job_device(True, linear_layers=True, model_path=copyfile(weights_path('stackmff_v3_final.onnx'), tmp_path / 'stackmff_v4_flash.onnx')) == 'TENSORRT'

    monkeypatch.setattr(trans, 'current_lang', 'en')
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: _snapshot(commit_headroom=20 << 20))
    monkeypatch.setattr(neural_runtime, '_run_ort', lambda *_: pytest.fail('admitted unsafe inference'))
    for p in (model, copyfile(model, tmp_path / 'imported.onnx')):
        with neural_runtime.inference_job():
            src = np.zeros((1, 3, 128, 128), np.float32)
            with pytest.raises(resource_policy.ResourceLimitError, match='Insufficient memory'):
                neural_runtime.logits(src, p, 'CPU', 2)
            neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(ram_budget=GiB, device_kind='CPU'), retry_block=64)
            with pytest.raises(neural_runtime.NeuralTileMemoryError) as retry:
                neural_runtime.logits(src, p, 'CPU', 2)
            assert retry.value.block_size == 64
