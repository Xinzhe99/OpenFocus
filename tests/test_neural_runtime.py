"""Consumer and session isolation contracts for the shipped ONNX models."""
from collections import OrderedDict
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fusion_methods import neural_runtime
from utils.weights import weights_path


class _RunOptions:
    """Stand-in for the runtime's run options that records its entries."""

    def __init__(self):
        self.entries = {}

    def add_run_config_entry(self, key, value):
        self.entries[key] = value


def _focus_stack():
    texture = np.random.default_rng(37).integers(0, 256, (64, 80, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(texture, (9, 9), 2)
    top = (np.indices((64, 80))[0] < 32)[..., None]
    return [np.where(top, texture, blurred), np.where(top, blurred, texture)]


@pytest.mark.parametrize('tiled', [False, True])
def test_public_consumers_keep_v1_v3_models_and_reconstruction_distinct(tiled):
    pytest.importorskip('onnxruntime')
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import stackmff_v1, stackmffv3

    frames = _focus_stack()
    actual = {}
    for method in ('stackmff', 'stackmffv3', 'stackmff'):
        fusion = MultiFocusFusion(method, use_gpu=False, exposure_match=False,
            tile_enabled=tiled, tile_block_size=64, tile_overlap=16, tile_threshold=32)
        result = fusion.fuse(frames, thread_count=1)
        if method in actual:
            np.testing.assert_array_equal(result, actual[method])
        actual[method] = result
    assert actual['stackmff'].shape == frames[0].shape
    assert actual['stackmff'].dtype == np.uint8
    # This focus-and-colour fixture exercises V1's closest-source chroma as
    # well as independent learned scores. Identical source frames need not
    # produce distinct outputs, so no universal inequality is claimed.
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
                              tile_threshold=32, tile_block_size=block,
                              tile_overlap=block // 4).fuse(frames, thread_count=1)
    assert result.shape == frames[0].shape
    assert result.min() >= 95 and result.max() <= 105


def test_sessions_isolate_checkpoint_shape_and_directml_adapter(monkeypatch, tmp_path):
    calls = []

    class Options:
        def add_free_dimension_override_by_name(self, *args):
            pass

    class Session:
        def __init__(self, path, sess_options, providers):
            calls.append((path, providers))

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ['DmlExecutionProvider', 'CPUExecutionProvider']

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=Options, InferenceSession=Session, RunOptions=_RunOptions,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    first = tmp_path / 'v1.onnx'
    second = tmp_path / 'v3.onnx'
    first.write_bytes(b'v1')
    second.write_bytes(b'v3')
    a = neural_runtime._session(str(first), (2, 64, 64), 'CPU', 1)
    b = neural_runtime._session(str(second), (2, 64, 64), 'CPU', 1)
    assert a is not b
    assert neural_runtime._session(str(first), (2, 64, 64), 'CPU', 1) is a
    assert neural_runtime._session(str(first), (3, 64, 64), 'CPU', 1) is not a
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 0)
    gpu = neural_runtime._session(str(first), (2, 64, 64), 'DIRECTML', 1)
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 2)
    assert neural_runtime._session(str(first), (2, 64, 64), 'DIRECTML', 1) is not gpu
    assert calls[-1][1][0] == ('DmlExecutionProvider', {'device_id': 2})


def test_cpu_sessions_plan_without_buffer_reuse_and_return_their_arena(monkeypatch, tmp_path):
    built = {}

    class Options:
        def add_free_dimension_override_by_name(self, *args):
            pass

    class Session:
        def __init__(self, path, sess_options, providers):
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
        SessionOptions=Options, InferenceSession=Session, RunOptions=_RunOptions,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 0)
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'model')

    cpu = neural_runtime._session(str(model), (2, 64, 64), 'CPU', 1)
    options = built['CPUExecutionProvider']
    assert options.enable_mem_reuse is False
    assert not hasattr(options, 'enable_cpu_mem_arena')     # the arena stays on
    assert cpu.run(['logits'], {}) == ['logits']
    assert cpu.run(['logits'], {}) == ['logits']
    # Every run asks for the arena back, not only the first.
    assert [entry.entries for entry in cpu.session.run_options] == [
        {'memory.enable_memory_arena_shrinkage': 'cpu:0'}] * 2

    neural_runtime._session(str(model), (2, 64, 64), 'DIRECTML', 1)
    options = built['DmlExecutionProvider']
    assert options.enable_cpu_mem_arena is False
    assert not hasattr(options, 'enable_mem_reuse')         # accelerators keep the default


@pytest.mark.parametrize('name', ['stackmff_final.onnx', 'stackmff_v2_final.onnx',
                                  'stackmff_v3_final.onnx'])
def test_cpu_session_logits_equal_a_session_planned_with_buffer_reuse(monkeypatch, name):
    ort = pytest.importorskip('onnxruntime')
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    planes = np.random.default_rng(5).random((1, 3, 64, 128), dtype=np.float32)
    path = weights_path(name)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    for dimension, value in zip(('layers', 'height', 'width'), planes.shape[1:]):
        options.add_free_dimension_override_by_name(dimension, value)
    expected = ort.InferenceSession(
        path, sess_options=options, providers=['CPUExecutionProvider']).run(
            ['logits'], {'input': planes})[0]
    try:
        session = neural_runtime._session(path, planes.shape[1:], 'CPU', 1)
        # The second run of a shape uses the tensor layout recorded during the first.
        for _ in range(2):
            actual = session.run(['logits'], {'input': planes})[0]
            assert actual.dtype == expected.dtype and actual.shape == expected.shape
            assert actual.tobytes() == expected.tobytes()
    finally:
        neural_runtime._clear_sessions()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='uses Linux RSS counters')
def test_cpu_session_holds_its_working_set_only_while_it_runs(isolated_process_env):
    pytest.importorskip('onnxruntime')
    # Large buffers freed by earlier tests can satisfy new arena allocations
    # without increasing RSS. Start with a fresh allocator for this check.
    result = subprocess.run(
        [sys.executable, '-c',
         'from tests.test_neural_runtime import _check_cpu_working_set; '
         '_check_cpu_working_set()'],
        cwd=Path(__file__).resolve().parents[1], env=isolated_process_env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_cpu_working_set():
    def read_kib(path, key):
        with open(path, encoding='ascii') as stream:
            return next(int(line.split()[1]) * 1024 for line in stream if line.startswith(key))

    shape = (8, 256, 256)
    inputs = {'input': np.random.default_rng(5).random((1, *shape), dtype=np.float32)}
    # One quarter-resolution V3 feature tensor in float32.
    tokens = shape[0] * (shape[1] // 4) * (shape[2] // 4) * 48 * 4
    session = neural_runtime._session(weights_path('stackmff_v3_final.onnx'), shape, 'CPU', 1)
    session.run(['logits'], inputs)
    # Measure the warm run using the kernel high-water mark rather than a
    # sampling thread that can miss a short-lived allocation.
    with open('/proc/self/clear_refs', 'w', encoding='ascii') as stream:
        stream.write('5\n')
    rss_path = '/proc/self/smaps_rollup'
    before = read_kib(rss_path, 'Rss:')
    session.run(['logits'], inputs)
    peak = read_kib('/proc/self/status', 'VmHWM:') - before
    kept = read_kib(rss_path, 'Rss:') - before
    # About 16 feature tensors without buffer reuse, 39 with it.
    assert 8 * tokens < peak < 24 * tokens, (peak, tokens)
    assert kept < 4 * tokens, (kept, tokens)
    # A run without arena shrinkage should retain its working set.
    session.session.run(['logits'], inputs)
    kept = read_kib(rss_path, 'Rss:') - before
    assert kept > 8 * tokens, (kept, tokens)


def test_accelerator_sessions_keep_two_shapes_and_evict_oldest(monkeypatch, tmp_path):
    created = []

    class Options:
        def add_free_dimension_override_by_name(self, *args):
            pass

    class Session:
        def __init__(self, path, sess_options, providers):
            created.append(self)

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ['DmlExecutionProvider', 'CPUExecutionProvider']

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=Options, InferenceSession=Session,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    full = neural_runtime._session(str(path), (3, 256, 256), 'DIRECTML', 1)
    small = neural_runtime._session(str(path), (3, 192, 192), 'DIRECTML', 1)
    assert neural_runtime._session(str(path), (3, 256, 256), 'DIRECTML', 1) is full
    assert neural_runtime._session(str(path), (3, 192, 192), 'DIRECTML', 1) is small
    assert len(created) == 2
    neural_runtime._session(str(path), (3, 128, 128), 'DIRECTML', 1)
    assert neural_runtime._session(str(path), (3, 256, 256), 'DIRECTML', 1) is not full


def test_cached_gpu_workspace_is_not_charged_again(monkeypatch, tmp_path):
    from core import resource_policy

    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    class Session:
        actual_device = 'DIRECTML'

        def run(self, outputs, inputs):
            return [inputs['input']]

    session = Session()
    key = neural_runtime._session_key(str(path), planes.shape[1:], 'DIRECTML', 1)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict([(key, session)]))
    monkeypatch.setattr(neural_runtime, '_session', lambda *args: session)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: pytest.fail('cached workspace was charged again'))
    neural_runtime.start_inference_job()
    try:
        np.testing.assert_array_equal(neural_runtime.logits(planes, str(path), 'DIRECTML', 1), planes)
        assert neural_runtime.actual_device() == 'DIRECTML'
    finally:
        neural_runtime.start_inference_job()


def test_next_tiled_job_recovers_memory_held_by_the_previous_gpu_session(monkeypatch, tmp_path):
    from core import resource_policy as policy

    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    device = 'DIRECTML'
    key = neural_runtime._session_key(str(path), planes.shape[1:], device, 1)
    sessions = OrderedDict()
    monkeypatch.setattr(neural_runtime, '_SESSIONS', sessions)

    def resources(kind):
        return policy.ResourceSnapshot(available_ram=4 * 1024**3, total_ram=8 * 1024**3,
            device_kind=kind, free_vram=0 if key in sessions else 2 * 1024**3,
            total_vram=2 * 1024**3)

    class Session:
        actual_device = device

        def run(self, _outputs, inputs):
            return [inputs['input']]

    def session(*_args):
        return sessions.setdefault(key, Session())

    monkeypatch.setattr(policy, 'probe_resources', resources)
    monkeypatch.setattr(neural_runtime, '_session', session)
    with neural_runtime.inference_job():
        neural_runtime.logits(planes, str(path), device, 1)
        assert neural_runtime.actual_device() == device
        assert policy.vram_budget(resources(device)) == 0

    with neural_runtime.inference_job():
        block, plan = policy.plan_neural_tiles(
            2, 256, 256, 3, 128, device, neural_runtime.estimate_linear_inference_bytes)
        assert (block, plan.device_kind) == (128, device)


def test_gpu_readmission_releases_old_session_before_fallback(monkeypatch, tmp_path):
    from core import resource_policy

    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    class Session:
        actual_device = 'DIRECTML'

        def run(self, outputs, inputs):
            return [inputs['input']]

    old_key = neural_runtime._session_key(str(path), (2, 128, 128), 'DIRECTML', 1)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict([(old_key, Session())]))
    snapshots = iter([
        resource_policy.ResourceSnapshot(free_vram=1, total_vram=1),
        resource_policy.ResourceSnapshot(free_vram=8 * 1024 ** 3, total_vram=8 * 1024 ** 3),
    ])
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: next(snapshots))
    requests = []
    def session(path, shape, device, threads):
        requests.append(device)
        return Session()

    monkeypatch.setattr(neural_runtime, '_session', session)
    neural_runtime.start_inference_job()
    try:
        neural_runtime.logits(planes, str(path), 'DIRECTML', 1)
        assert requests == ['DIRECTML']
        assert not neural_runtime.device_diagnostics()['fallback_cpu']
    finally:
        neural_runtime.start_inference_job()


def test_traced_session_released_before_replacement(monkeypatch, tmp_path):
    from utils import performance_profile

    events = []

    class Options:
        def add_free_dimension_override_by_name(self, name, value):
            if name == 'height':
                self.dimensions = value

    class Session:
        def __init__(self, path, sess_options, providers):
            self.shape = sess_options.dimensions
            events.append(('construct', self.shape))

        def disable_fallback(self):
            pass

        def end_profiling(self):
            events.append(('end_trace', self.shape))
            return ''

        def __del__(self):
            events.append(('destroy', self.shape))

    def make_session(path, sess_options, providers):
        sess_options.shape = sess_options.dimensions
        session = Session(path, sess_options, providers)
        session.shape = sess_options.shape
        return session

    def remember_dimension(self, name, value):
        if name == 'height':
            self.dimensions = value

    monkeypatch.setattr(Options, 'add_free_dimension_override_by_name', remember_dimension)
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        SessionOptions=Options, InferenceSession=make_session, RunOptions=_RunOptions))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    monkeypatch.setattr(neural_runtime, 'operator_trace_directory', lambda: str(tmp_path))
    model = tmp_path / 'model.onnx'
    model.write_bytes(b'model')
    profile = performance_profile.PerformanceProfile()
    with performance_profile.active(profile):
        for height in (64, 128, 192):
            neural_runtime._session(str(model), (2, height, 64), 'CPU', 1)
    assert events.index(('end_trace', 64)) < events.index(('destroy', 64))
    assert events.index(('destroy', 64)) < events.index(('construct', 192))
    assert profile.report('completed')['sessions']['evictions'] == 1
    neural_runtime._clear_sessions()


@pytest.mark.parametrize('hardware', [
    [(2, 'Discrete adapter', 0x10de, 8 * 1024 ** 3)],
    [(0, 'Intel UHD integrated adapter', 0x8086, 0)],
])
def test_unknown_vram_does_not_erase_verified_provider_capability(monkeypatch, tmp_path, hardware):
    from core import resource_policy
    profile = tmp_path / 'profile.json'
    profile.write_text(json.dumps([{'args': {'provider': 'DmlExecutionProvider'}}]))

    class Options:
        def add_free_dimension_override_by_name(self, *args):
            pass

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def disable_fallback(self):
            pass

        def run(self, *args):
            return [np.zeros((1, 2, 64, 64), np.float32)]

        def end_profiling(self):
            return str(profile)

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: ['DmlExecutionProvider', 'CPUExecutionProvider'],
        SessionOptions=Options, InferenceSession=Session,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_DEVICE', None)
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 0)
    monkeypatch.setattr(neural_runtime, '_ADAPTER_NAME', '')
    for name in ('_AVAILABLE_PROVIDERS', '_HARDWARE_ADAPTERS', '_PROBE_ERRORS'):
        monkeypatch.setattr(neural_runtime, name, ())
    monkeypatch.setattr(resource_policy, 'directml_adapters', lambda: hardware)
    monkeypatch.setattr(resource_policy, 'set_directml_adapter', lambda index: None)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *args: resource_policy.ResourceSnapshot())
    monkeypatch.setattr(neural_runtime, '_ACTUAL_DEVICE', None)
    monkeypatch.setattr(neural_runtime, '_ACTUAL_CHECKPOINT', None)
    assert neural_runtime.resolve_device(True) == 'DIRECTML'
    diagnostics = neural_runtime.device_diagnostics()
    assert diagnostics['hardware'] == tuple(hardware)
    assert diagnostics['selected'] == 'DIRECTML'
    assert diagnostics['actual'] is None
    assert 'DmlExecutionProvider' in diagnostics['providers']
    assert neural_runtime._DIRECTML_ADAPTER_INDEX == hardware[0][0]
    # Capability is kept, but jobs cannot be admitted to it, so nothing may
    # describe it as the device AI work will run on.
    assert diagnostics['unadmitted'] == 'DIRECTML'
    assert neural_runtime.unadmitted_accelerator() == 'DIRECTML'
    assert neural_runtime.admitted_kind('DIRECTML') == 'CPU'


def test_fusion_info_does_not_borrow_another_jobs_actual_device(monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda use_gpu: 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_ADAPTER_NAME', '')
    first = MultiFocusFusion('stackmff', use_gpu=True)
    first._actual_device = 'CPU'
    second = MultiFocusFusion('stackmffv3', use_gpu=True)
    monkeypatch.setattr(neural_runtime, '_ACTUAL_DEVICE', 'DIRECTML')
    assert first.get_info()['device'] == 'CPU'
    assert second.get_info()['device'] == 'DirectML'
    classical = MultiFocusFusion('guided_filter', use_gpu=False)
    assert classical.get_info()['device'] == 'CPU'
    assert neural_runtime.cached_device() == 'DIRECTML'


def test_frozen_defaults_resolve_each_bundled_model(monkeypatch, tmp_path):
    from core import multi_focus_fusion
    from fusion_methods import stackmff_v1, stackmffv3
    seen = []
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, '_MEIPASS', str(tmp_path), raising=False)
    monkeypatch.setattr(stackmff_v1, 'stackmff_impl', lambda frames, resize, path, *a, **k: seen.append(path))
    monkeypatch.setattr(stackmffv3, '_stackmffv3_impl',
                        lambda frames, resize, path, *a, **k: seen.append(path))
    multi_focus_fusion.MultiFocusFusion('stackmff', use_gpu=False)._fuse_stackmff([])
    multi_focus_fusion.MultiFocusFusion('stackmffv3', use_gpu=False)._fuse_stackmffv3([])
    from pathlib import Path
    assert [Path(path).name for path in seen] == ['stackmff_final.onnx', 'stackmff_v3_final.onnx']
    assert all(Path(path).parent == tmp_path / 'weights' for path in seen)


def test_v1_preserves_fused_luma_and_closest_source_chroma(monkeypatch):
    from fusion_methods import stackmff_v1
    frames = [np.full((8, 8, 3), color, np.uint8)
              for color in ((70, 80, 140), (140, 70, 60))]

    def probabilities(planes, path, device, threads, sigma, cancel):
        assert sigma == 0.5
        assert planes.shape == (1, 2, 8, 8)
        return np.broadcast_to(np.array([0.25, 0.75], np.float32)[None, :, None, None],
                               planes.shape)

    monkeypatch.setattr(neural_runtime, 'probabilities', probabilities)
    result = stackmff_v1._fuse_tile(frames, 'v1.onnx', False, thread_count=1)
    source = np.array((140, 70, 60), np.float32)
    source_luma = 0.114 * source[0] + 0.587 * source[1] + 0.299 * source[2]
    fused_luma = 0.25 * 97 + 0.75 * 75  # cv2's uint8 BT.601 luma.
    expected = np.broadcast_to(source + fused_luma - source_luma, result.shape)
    np.testing.assert_allclose(result, expected, atol=1)
    blended_color = 0.25 * frames[0] + 0.75 * frames[1]
    assert np.max(np.abs(result.astype(float) - blended_color)) > 10


def test_probabilities_use_both_released_scales_and_smooth_after_averaging(monkeypatch):
    calls = []

    def logits(planes, *args):
        calls.append(planes.shape)
        values = np.zeros_like(planes)
        values[:, 0, planes.shape[2] // 2, planes.shape[3] // 2] = 4
        return values

    monkeypatch.setattr(neural_runtime, 'logits', logits)
    planes = np.zeros((1, 2, 64, 80), np.float32)
    smooth = neural_runtime.probabilities(planes, 'v1.onnx', 'CPU', 1, 0.5)
    assert calls == [(1, 2, 64, 80), (1, 2, 48, 60)]
    raw = neural_runtime.probabilities(planes, 'v1.onnx', 'CPU', 1, 0)
    np.testing.assert_allclose(smooth.sum(axis=1), 1, atol=1e-6)
    assert smooth.max() < raw.max()


def test_explicit_cpu_mode_does_not_probe_or_erase_accelerator_capability(monkeypatch):
    def unexpected_probe():
        raise AssertionError('explicit CPU mode must not probe a provider')

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=unexpected_probe))
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    assert neural_runtime.resolve_device(False) == 'CPU'
    assert neural_runtime.cached_device() == 'DIRECTML'


def test_registered_provider_and_discrete_adapter_failure_do_not_hide_usable_igpu(monkeypatch, tmp_path):
    from core import resource_policy
    tried = []
    selected = []

    class Options:
        def add_free_dimension_override_by_name(self, *args):
            pass

    class Session:
        def __init__(self, path, sess_options, providers):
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
            # CUDA registered successfully but placed all nodes on CPU.
            provider = ('CPUExecutionProvider' if self.provider == 'CUDAExecutionProvider'
                        else self.provider)
            self.profile.write_text(json.dumps([{'args': {'provider': provider}}]))
            return str(self.profile)

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        get_available_providers=lambda: ['CUDAExecutionProvider', 'DmlExecutionProvider',
                                         'CPUExecutionProvider'],
        SessionOptions=Options, InferenceSession=Session,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0)))
    monkeypatch.setattr(neural_runtime, '_DEVICE', None)
    monkeypatch.setattr(neural_runtime, '_DIRECTML_ADAPTER_INDEX', 0)
    monkeypatch.setattr(neural_runtime, '_ADAPTER_NAME', '')
    for name in ('_AVAILABLE_PROVIDERS', '_HARDWARE_ADAPTERS', '_PROBE_ERRORS'):
        monkeypatch.setattr(neural_runtime, name, ())
    monkeypatch.setattr(resource_policy, 'directml_adapters', lambda: [
        (0, 'Discrete adapter', 0x10de, 8 * 1024 ** 3),
        (1, 'Intel UHD integrated adapter', 0x8086, 0)])
    monkeypatch.setattr(resource_policy, 'set_directml_adapter', selected.append)
    assert neural_runtime.resolve_device(True) == 'DIRECTML'
    assert tried == [('CUDAExecutionProvider', 0), ('DmlExecutionProvider', 0),
                     ('DmlExecutionProvider', 1)]
    assert selected == [1]
    assert neural_runtime.display_name('DIRECTML') == 'DirectML (Intel UHD integrated adapter)'
    assert neural_runtime.device_diagnostics()['adapter'] == 'Intel UHD integrated adapter'
    assert len(neural_runtime.device_diagnostics()['probe_errors']) == 2
    assert not list(tmp_path.glob('probe-*.json'))


@pytest.mark.parametrize('placement,expected,requests', [
    ('DmlExecutionProvider', 'DIRECTML', ['DIRECTML', 'DIRECTML']),
    ('CPUExecutionProvider', 'CPU', ['DIRECTML', 'CPU']),
    ('failure', 'CPU', ['DIRECTML', 'CPU', 'CPU']),
    ('unverified', 'CPU', ['DIRECTML', 'CPU', 'CPU']),
])
def test_real_session_placement_is_profiled_once_and_cpu_placement_sticks(
        monkeypatch, tmp_path, placement, expected, requests):
    from core import resource_policy
    requested = []
    profile = tmp_path / 'inference.json'
    ended = []

    class Session:
        def __init__(self, accelerated=False):
            self.accelerated = accelerated

        def run(self, outputs, inputs):
            if self.accelerated and placement == 'failure':
                raise RuntimeError('driver failed during inference')
            return [inputs['input'] + np.float32(1)]

        def end_profiling(self):
            ended.append(True)
            events = [] if placement == 'unverified' else [{'args': {'provider': placement}}]
            profile.write_text(json.dumps(events))
            return str(profile)

    profiled = neural_runtime._ProfiledSession(Session(accelerated=True), 'DIRECTML')
    def session(path, shape, device, threads):
        requested.append(device)
        return profiled if device == 'DIRECTML' else Session()

    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: resource_policy.ResourceSnapshot(
        available_ram=8 * 1024 ** 3, total_ram=16 * 1024 ** 3,
        free_vram=8 * 1024 ** 3, total_vram=8 * 1024 ** 3))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        planes = np.zeros((1, 2, 64, 64), np.float32)
        first = neural_runtime.logits(planes, 'model.onnx', 'DIRECTML', 1)
        second = neural_runtime.logits(planes, 'model.onnx', 'DIRECTML', 1)
        np.testing.assert_array_equal(first, planes + 1)
        np.testing.assert_array_equal(second, first)
        assert requested == requests
        assert neural_runtime.actual_device() == expected
        assert neural_runtime.cached_device() == 'DIRECTML'
        assert neural_runtime.device_diagnostics()['fallback_cpu'] == (expected == 'CPU')
        assert ended == [True]
        assert not profile.exists()
    finally:
        neural_runtime.start_inference_job()


def test_failed_inference_removes_its_profile(monkeypatch, tmp_path):
    profile = tmp_path / 'failed.json'

    class Session:
        def run(self, outputs, inputs):
            raise RuntimeError('driver failed during inference')

        def end_profiling(self):
            profile.write_text('[]')
            return str(profile)

    session = neural_runtime._ProfiledSession(Session(), 'DIRECTML')
    with pytest.raises(RuntimeError, match='driver failed'):
        session.run(['logits'], {'input': np.zeros((1, 2, 64, 64), np.float32)})
    assert session.actual_device is None
    assert not profile.exists()


@pytest.mark.parametrize('kind', ['CUDA', 'ROCM'])
def test_driver_adapter_name_uses_the_configured_provider_ordinal(monkeypatch, kind):
    import ctypes

    def cuda_device(device, index):
        assert index == 2
        device._obj.value = 19
        return 0

    def read_name(name, size, device):
        assert size == len(name)
        assert device == (19 if kind == 'CUDA' else 2)
        name.value = b' GPU model '
        return 0

    driver = SimpleNamespace(cuInit=lambda _: 0, cuDeviceGet=cuda_device,
                             cuDeviceGetName=read_name, hipInit=lambda _: 0,
                             hipDeviceGetName=read_name)
    monkeypatch.setattr(ctypes, 'CDLL', lambda _: driver)
    assert neural_runtime._driver_adapter_name(kind, 2) == 'GPU model'


def test_device_report_retains_successful_gpu_work_after_cpu_fallback(monkeypatch):
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'CUDA')
    monkeypatch.setattr(neural_runtime, '_ADAPTER_NAME', 'GPU model')
    monkeypatch.setattr(neural_runtime, '_JOB_ACCELERATOR', 'CUDA')
    monkeypatch.setattr(neural_runtime, '_ACTUAL_DEVICE', 'CPU')
    assert neural_runtime.actual_device_report() == 'CPU + CUDA (GPU model)'
    monkeypatch.setattr(neural_runtime, '_ACTUAL_CHECKPOINT', None)
    monkeypatch.setattr(neural_runtime, '_FALLBACK_CPU', True)
    neural_runtime.start_inference_job()
    assert neural_runtime.actual_device_report() == 'CPU'


@pytest.mark.parametrize('known', [True, False])
def test_status_shows_the_device_jobs_are_admitted_to(monkeypatch, known):
    from core import resource_policy
    snapshot = (resource_policy.ResourceSnapshot(free_vram=4 * 1024 ** 3, total_vram=8 * 1024 ** 3)
                if known else resource_policy.ResourceSnapshot())
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *args: snapshot)
    for kind in neural_runtime.VRAM_GATED_KINDS:
        assert neural_runtime._memory_unreadable(kind) is (not known)
    # Providers logits() does not gate on device memory are always admitted.
    assert neural_runtime._memory_unreadable('COREML') is False
    monkeypatch.setattr(neural_runtime, '_UNADMITTED', None if known else 'CUDA')
    assert neural_runtime.admitted_kind('CUDA') == ('CUDA' if known else 'CPU')
    assert neural_runtime.admitted_kind(None) is None
    assert neural_runtime.admitted_kind('CPU') == 'CPU'



@pytest.mark.parametrize('probe', ['raises', 'unknown', 'known'])
def test_job_probe_keeps_reported_admission_in_step_with_job_placement(monkeypatch, probe):
    """Whatever a job's own memory probe finds is what the status reports:
    a probe error or unreadable memory runs the job on CPU (never fails it)
    and marks the accelerator unadmitted; readable memory admits it again."""
    from core import resource_policy

    def probe_resources(*_):
        if probe == 'raises':
            raise OSError('driver query failed')
        if probe == 'unknown':
            return resource_policy.ResourceSnapshot(available_ram=8 * 1024 ** 3, total_ram=16 * 1024 ** 3)
        return resource_policy.ResourceSnapshot(
            available_ram=8 * 1024 ** 3, total_ram=16 * 1024 ** 3,
            free_vram=8 * 1024 ** 3, total_vram=8 * 1024 ** 3)

    requested = []

    class Session:
        actual_device = 'CPU'

        def run(self, outputs, inputs):
            return [inputs['input'] + np.float32(1)]

    def session(path, shape, device, threads):
        requested.append(device)
        result = Session()
        result.actual_device = device
        return result

    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(resource_policy, 'probe_resources', probe_resources)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('CUDAExecutionProvider',))
    # Provider selection saw the opposite of what this job's probe sees.
    monkeypatch.setattr(neural_runtime, '_UNADMITTED', 'CUDA' if probe == 'known' else None)
    neural_runtime.start_inference_job()
    try:
        planes = np.zeros((1, 2, 64, 64), np.float32)
        result = neural_runtime.logits(planes, 'model.onnx', 'CUDA', 1)
        np.testing.assert_array_equal(result, planes + 1)
        admitted = probe == 'known'
        assert requested == ['CUDA' if admitted else 'CPU']
        assert neural_runtime.unadmitted_accelerator() == (None if admitted else 'CUDA')
        assert neural_runtime.admitted_kind('CUDA') == ('CUDA' if admitted else 'CPU')
    finally:
        neural_runtime.start_inference_job()


@pytest.mark.parametrize('cached,profile_failure', [(False, False), (True, False), (False, True)])
def test_failed_profiled_session_released_before_cpu_admission(monkeypatch, tmp_path, cached, profile_failure):
    import logging
    import weakref
    from core import resource_policy

    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    planes = np.zeros((1, 2, 64, 64), np.float32)
    refs = []
    key = neural_runtime._session_key(str(path), planes.shape[1:], 'DIRECTML', 1)
    monkeypatch.setattr(neural_runtime, '_SESSIONS', OrderedDict())
    monkeypatch.setattr(neural_runtime, '_TRACED', {})
    records = []
    class RetainingHandler(logging.Handler):
        def emit(self, record):
            records.append(record)
    handler = RetainingHandler()
    neural_runtime._LOG.addHandler(handler)

    class Native:
        def run(self, outputs, inputs):
            if not profile_failure:
                raise RuntimeError('accelerator failed')
            return [inputs['input'].copy()]

        def end_profiling(self):
            profile = tmp_path / 'invalid-profile.json'
            profile.write_text('invalid', encoding='utf-8')
            return str(profile)

    class CPU:
        def run(self, outputs, inputs):
            return [inputs['input'].copy()]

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
        assert any('inference failed' in record.getMessage() and 'Traceback' in record.getMessage()
                   and record.exc_info is None for record in records)

    def session(_path, _shape, device, _threads):
        if device == 'CPU':
            check_released()
            return CPU()
        return neural_runtime._SESSIONS.get(key) or create_gpu()

    if cached:
        create_gpu()
    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda *_: resource_policy.ResourceSnapshot(
        free_vram=8 * 1024**3, total_vram=8 * 1024**3))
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
def test_cancellation_during_session_acquisition_prevents_run(monkeypatch, device, fail_gpu):
    from core.registration import RegistrationCancelled
    from core import resource_policy
    cancelled = [False]
    runs = []

    class Session:
        actual_device = 'COREML'
        def run(self, outputs, inputs):
            runs.append('gpu')
            raise RuntimeError('failed')

    def session(_path, _shape, selected, _threads):
        if fail_gpu and selected == 'COREML':
            return Session()
        cancelled[0] = True
        return Session()

    monkeypatch.setattr(neural_runtime, '_session', session)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RegistrationCancelled):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', device, 1,
                                  lambda: cancelled[0])
        assert runs == (['gpu'] if fail_gpu else [])
    finally:
        neural_runtime.start_inference_job()


def test_cancelled_failed_gpu_does_not_start_cpu(monkeypatch):
    from core.registration import RegistrationCancelled
    from core import resource_policy
    cancelled = [False]
    class Session:
        def run(self, *_):
            cancelled[0] = True
            raise RuntimeError('failed')
    monkeypatch.setattr(neural_runtime, '_session', lambda *_: Session())
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: pytest.fail('CPU admission'))
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RegistrationCancelled):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'COREML', 1,
                                  lambda: cancelled[0])
        assert not neural_runtime.device_diagnostics()['fallback_cpu']
    finally:
        neural_runtime.start_inference_job()


def test_reduced_buffers_released_at_consumption_boundaries(monkeypatch):
    import weakref
    original_resize = neural_runtime._resize_antialias
    original_softmax = neural_runtime.softmax_inplace
    refs = {}
    def resize(*args):
        small = original_resize(*args)
        refs['small'] = weakref.ref(small)
        refs['backing'] = weakref.ref(small.base) if small.base is not None else refs['small']
        return small
    def softmax(values):
        if 'small' in refs:
            assert refs['small']() is None and refs['backing']() is None
        result = original_softmax(values)
        if 'small' in refs:
            refs['q'] = weakref.ref(result)
        return result
    gaussian = cv2.GaussianBlur
    def blur(*args, **kwargs):
        assert refs['q']() is None
        return gaussian(*args, **kwargs)
    monkeypatch.setattr(neural_runtime, '_resize_antialias', resize)
    monkeypatch.setattr(neural_runtime, 'logits', lambda planes, *_: planes.copy())
    monkeypatch.setattr(neural_runtime, 'softmax_inplace', softmax)
    monkeypatch.setattr(cv2, 'GaussianBlur', blur)
    neural_runtime.probabilities(np.zeros((1, 3, 64, 64), np.float32), 'model', 'CPU', 1, 0.5)


@pytest.mark.parametrize('stage', ['resize', 'gaussian'])
def test_probability_layer_cancellation_stops_next_layer(monkeypatch, stage):
    from core.registration import RegistrationCancelled
    cancelled = [False]
    counts = {'resize': 0, 'gaussian': 0}
    resize, gaussian = cv2.resize, cv2.GaussianBlur
    def wrapped(name, func):
        def call(*args, **kwargs):
            counts[name] += 1
            result = func(*args, **kwargs)
            if name == stage:
                cancelled[0] = True
            return result
        return call
    monkeypatch.setattr(neural_runtime, 'logits', lambda planes, *_: planes.copy())
    monkeypatch.setattr(cv2, 'resize', wrapped('resize', resize))
    monkeypatch.setattr(cv2, 'GaussianBlur', wrapped('gaussian', gaussian))
    with pytest.raises(RegistrationCancelled):
        neural_runtime.probabilities(np.zeros((1, 5, 64, 64), np.float32), 'model', 'CPU', 1,
                                     0.5, lambda: cancelled[0])
    assert counts == ({'resize': 1, 'gaussian': 0} if stage == 'resize'
                      else {'resize': 5, 'gaussian': 1})


@pytest.mark.parametrize('shape', [(4, 4), (64, 192), (260, 128)])
def test_three_quarters_resize_matches_general_triangle_filter(shape):
    # Float32 products must be rounded before summing, including both edges.
    h, w = shape
    planes = np.random.default_rng(408).normal(size=(2, 3, h, 2 * w)).astype(np.float32)[..., ::2]
    np.testing.assert_array_equal(neural_runtime._resize_three_quarters(planes),
                                  neural_runtime._resize_triangle(planes, 0.75))


@pytest.mark.parametrize('shape, dtype, scale, grouped', [
    ((64, 128), np.float32, 0.75, True),
    ((8, 10), np.float32, 0.75, False),     # width is not whole groups of four
    ((6, 8), np.float32, 0.75, False),      # nor is this height
    ((64, 128), np.float64, 0.75, False),
    ((64, 128), np.float32, 0.5, False),
])
def test_antialias_groups_rows_only_for_whole_float32_groups(monkeypatch, shape, dtype, scale, grouped):
    used = []
    for name in ('_resize_three_quarters', '_resize_triangle'):
        original = getattr(neural_runtime, name)
        monkeypatch.setattr(neural_runtime, name,
                            lambda *args, name=name, original=original: used.append(name) or original(*args))
    result = neural_runtime._resize_antialias(np.ones((1, 2, *shape), dtype), scale)
    assert used == ['_resize_three_quarters' if grouped else '_resize_triangle']
    assert result.dtype == np.float32
    assert result.shape == (1, 2, int(shape[0] * scale), int(shape[1] * scale))
    np.testing.assert_allclose(result, 1, rtol=1e-6)


def test_three_quarters_resize_stops_between_planes():
    from core.registration import RegistrationCancelled
    polls = []
    with pytest.raises(RegistrationCancelled):
        neural_runtime._resize_antialias(np.zeros((1, 3, 8, 8), np.float32), 0.75,
                                         lambda: polls.append(1) or len(polls) > 3)
    # Once on entry, twice for the first plane, then before the second.
    assert len(polls) == 4


def test_antialias_cancellation_between_output_positions(monkeypatch):
    from core.registration import RegistrationCancelled
    original_sum = np.sum
    calls = []
    def summing(*args, **kwargs):
        calls.append(1)
        return original_sum(*args, **kwargs)
    monkeypatch.setattr(np, 'sum', summing)
    with pytest.raises(RegistrationCancelled):
        neural_runtime._resize_antialias(np.zeros((1, 3, 8, 10), np.float32), 0.75,
                                         lambda: bool(calls))
    assert len(calls) == 1


@pytest.mark.parametrize('entry', ['infer', 'fusion', 'depth', 'tiled_depth', 'tiled_fusion'])
@pytest.mark.parametrize('external_plan', [False, True])
def test_v2_entry_job_reset_and_external_plan(monkeypatch, entry, external_plan):
    from fusion_methods import stackmff_v2 as v2, stackmff_v2_tiled as tiled
    resets, calls = [], []
    monkeypatch.setattr(neural_runtime, 'start_inference_job', lambda: resets.append(1))
    monkeypatch.setattr(v2, '_infer_under_lease', lambda *args, **kwargs: calls.append(1))
    monkeypatch.setattr(v2, '_depth_positions_under_lease', lambda *args, **kwargs: calls.append(1))
    monkeypatch.setattr(tiled, '_tiled_depth_under_lease', lambda *args, **kwargs: calls.append(1))
    monkeypatch.setattr(tiled, '_tiled_fusion_under_lease', lambda *args, **kwargs: calls.append(1))
    plan = object() if external_plan else None
    if entry == 'infer':
        v2.infer([], 'model', True, execution_plan=plan)
    elif entry == 'fusion':
        v2.stackmffv2_impl([], None, 'model', True, execution_plan=plan, tile_size=64)
    elif entry == 'depth':
        v2.depth_positions([], 'model', True, execution_plan=plan)
    elif entry == 'tiled_depth':
        tiled.tiled_depth(None, 'model', True, execution_plan=plan)
    else:
        tiled.tiled_fusion([], None, 'model', True, execution_plan=plan)
    assert calls == [1]
    assert resets == ([] if external_plan else [1])


@pytest.mark.parametrize('entry', ['infer', 'fusion', 'depth', 'tiled_depth', 'tiled_fusion'])
def test_v2_waiting_for_lease_cancellation_does_not_reset(monkeypatch, entry):
    import threading
    from core import resource_policy
    from core.registration import RegistrationCancelled
    from fusion_methods import stackmff_v2 as v2, stackmff_v2_tiled as tiled
    held, release = threading.Event(), threading.Event()
    def owner():
        with resource_policy.heavy_job():
            held.set()
            release.wait()
    worker = threading.Thread(target=owner)
    worker.start()
    assert held.wait(5)
    checks = []
    def cancelled():
        checks.append(1)
        return len(checks) > 1
    monkeypatch.setattr(neural_runtime, 'start_inference_job', lambda: pytest.fail('reset before lease'))
    try:
        with pytest.raises(RegistrationCancelled):
            if entry == 'infer':
                v2.infer([], 'model', True, should_cancel=cancelled)
            elif entry == 'fusion':
                v2.stackmffv2_impl([], None, 'model', True, should_cancel=cancelled, tile_size=64)
            elif entry == 'depth':
                v2.depth_positions([], 'model', True, should_cancel=cancelled)
            elif entry == 'tiled_depth':
                tiled.tiled_depth(None, 'model', True, should_cancel=cancelled)
            else:
                tiled.tiled_fusion([], None, 'model', True, should_cancel=cancelled)
    finally:
        release.set()
        worker.join()


def test_direct_v2_tiled_jobs_retry_accelerator_after_sticky_fallback(monkeypatch):
    from core import resource_policy
    from fusion_methods import stackmff_v2 as v2, stackmff_v2_tiled as tiled
    calls = []
    class Session:
        def __init__(self, device):
            self.actual_device = device
        def run(self, _outputs, inputs):
            calls.append(self.actual_device)
            if calls == ['COREML']:
                raise RuntimeError('first job accelerator failure')
            return [inputs['input'].copy()]
    monkeypatch.setattr(tiled, '_plan', lambda *args: (64, 'model', 'COREML', SimpleNamespace(native_threads=1)))
    monkeypatch.setattr(neural_runtime, '_session', lambda _p, _s, device, _t: Session(device))
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('CoreMLExecutionProvider',))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    frames = [np.zeros((128, 128, 3), np.uint8), np.full((128, 128, 3), 100, np.uint8)]
    try:
        v2.stackmffv2_impl(frames, None, 'model', True, tile_size=64)
        first_count = len(calls)
        assert first_count > 2 and calls[0] == 'COREML'
        assert set(calls[1:]) == {'CPU'}
        assert neural_runtime.actual_device() == 'CPU'
        v2.stackmffv2_impl(frames, None, 'model', True, tile_size=64)
        assert calls[first_count] == 'COREML'
        assert neural_runtime.actual_device() == 'COREML'
    finally:
        neural_runtime._clear_sessions()
        neural_runtime.start_inference_job()


def test_cpu_retry_failure_propagates_without_success_reporting(monkeypatch):
    from core import resource_policy
    class Session:
        def __init__(self, device):
            self.device = device
        def run(self, *_):
            raise RuntimeError(self.device + ' failed')
    monkeypatch.setattr(neural_runtime, '_session', lambda _p, _s, device, _t: Session(device))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    try:
        with pytest.raises(RuntimeError, match='CPU failed'):
            neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'COREML', 1)
        assert neural_runtime.actual_device() is None
    finally:
        neural_runtime._clear_sessions()
        neural_runtime.start_inference_job()


@pytest.mark.parametrize('count,shape,batch,threads', [
    (2, (64, 64), 1, 1), (3, (65, 71), 1, 1), (17, (66, 70), 1, 1),
    (16, (96, 96), 2, 4),
])
@pytest.mark.parametrize('sigma', [0, 0.5])
@pytest.mark.parametrize('dual_scale', [True, False])
def test_probability_arithmetic_matches_original_order(monkeypatch, count, shape, batch, threads, sigma, dual_scale):
    rng = np.random.default_rng(42)
    planes = rng.random((batch, count, shape[0], shape[1] * 2), dtype=np.float32)[..., ::2]

    def logits(values, *_):
        h, w = values.shape[-2:]
        backing = np.empty(values.shape[:2] + (h + (-h) % 64, w + (-w) % 64), np.float32)
        view = backing[..., :h, :w]
        view[...] = values
        return view

    def reference_softmax(values):
        shifted = values - values.max(axis=1, keepdims=True)
        np.exp(shifted, out=shifted)
        shifted /= shifted.sum(axis=1, keepdims=True)
        return shifted

    monkeypatch.setattr(neural_runtime, 'logits', logits)
    original = planes.copy()
    p = reference_softmax(original)
    if dual_scale:
        small = neural_runtime._resize_antialias(planes, 0.75)
        q = reference_softmax(small)
        h, w = shape
        for n in range(count):
            p[0, n] += cv2.resize(q[0, n], (w, h), interpolation=cv2.INTER_LINEAR)
        p *= 0.5
    if sigma:
        radius = int(3 * sigma + 0.5)
        for n in range(count):
            p[0, n] = cv2.GaussianBlur(p[0, n], (radius * 2 + 1,) * 2, sigma,
                                        borderType=cv2.BORDER_REPLICATE)
        p /= p.sum(axis=1, keepdims=True)
    actual = neural_runtime.probabilities(planes, 'model', 'CPU', threads, sigma, dual_scale=dual_scale)
    np.testing.assert_array_equal(actual, p)
    np.testing.assert_array_equal(planes, original)


@pytest.mark.parametrize('entry', ['infer', 'fusion', 'depth', 'tiled_depth', 'tiled_fusion'])
def test_v2_external_plan_does_not_wait_for_another_threads_lease(monkeypatch, entry):
    import threading
    from core import resource_policy
    from fusion_methods import stackmff_v2 as v2, stackmff_v2_tiled as tiled
    held, release = threading.Event(), threading.Event()
    def owner():
        with resource_policy.heavy_job():
            held.set()
            release.wait()
    owner_thread = threading.Thread(target=owner)
    owner_thread.start()
    assert held.wait(5)
    called = threading.Event()
    monkeypatch.setattr(neural_runtime, 'start_inference_job', lambda: pytest.fail('unexpected reset'))
    for module, name in [(v2, '_infer_under_lease'), (v2, '_depth_positions_under_lease'),
                         (tiled, '_tiled_depth_under_lease'), (tiled, '_tiled_fusion_under_lease')]:
        monkeypatch.setattr(module, name, lambda *args, **kwargs: called.set())
    plan = object()
    def invoke():
        if entry == 'infer':
            v2.infer([], 'model', True, execution_plan=plan)
        elif entry == 'fusion':
            v2.stackmffv2_impl([], None, 'model', True, execution_plan=plan, tile_size=64)
        elif entry == 'depth':
            v2.depth_positions([], 'model', True, execution_plan=plan)
        elif entry == 'tiled_depth':
            tiled.tiled_depth(None, 'model', True, execution_plan=plan)
        else:
            tiled.tiled_fusion([], None, 'model', True, execution_plan=plan)
    worker = threading.Thread(target=invoke)
    worker.start()
    try:
        assert called.wait(2)
    finally:
        release.set()
        worker.join()
        owner_thread.join()


@pytest.mark.parametrize('failure_stage', ['acquire', 'run'])
def test_cpu_session_failure_logs_memory_without_private_text(monkeypatch, failure_stage):
    from utils import memory

    events = []
    secret = 'private-path-and-exception-text'
    error = RuntimeError(secret)

    class Session:
        def run(self, *_):
            raise error

    def acquire(*_):
        if failure_stage == 'acquire':
            raise error
        return Session()

    monkeypatch.setattr(neural_runtime, '_session', acquire)
    monkeypatch.setattr(memory, 'failure_memory_snapshot', lambda: {
        'commit_total_bytes': 100, 'commit_limit_bytes': 200,
        'private_commit_bytes': 30, 'working_set_bytes': 20})
    monkeypatch.setattr(neural_runtime, 'log_action', lambda event, **details: events.append((event, details)))
    neural_runtime.start_inference_job()
    with pytest.raises(RuntimeError) as caught:
        neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), secret, 'CPU', 1)
    assert caught.value is error
    expected = {'shape': [2, 64, 64], 'commit_total_bytes': 100,
                'commit_limit_bytes': 200, 'private_commit_bytes': 30,
                'working_set_bytes': 20, 'requested_provider': 'CPUExecutionProvider'}
    if failure_stage == 'run':
        expected['provider'] = 'CPUExecutionProvider'
    assert events == [('neural_session_failure', expected)]
    assert secret not in repr(events)


@pytest.mark.parametrize('snapshot_fails', [False, True])
def test_failure_diagnostics_do_not_change_accelerator_fallback(monkeypatch, snapshot_fails):
    from core import resource_policy
    from utils import memory

    events = []
    class Session:
        actual_device = 'COREML'

        def __init__(self, device):
            self.device = device

        def run(self, _outputs, inputs):
            if self.device == 'COREML':
                raise RuntimeError('private failure')
            return [inputs['input']]

    def snapshot():
        if snapshot_fails:
            raise OSError('private diagnostic failure')
        return {'private_commit_bytes': 42}

    monkeypatch.setattr(memory, 'failure_memory_snapshot', snapshot)
    monkeypatch.setattr(neural_runtime, '_session', lambda _p, _s, device, _t: Session(device))
    monkeypatch.setattr(neural_runtime, 'log_action', lambda event, **details: events.append((event, details)))
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    neural_runtime.start_inference_job()
    planes = np.zeros((1, 2, 64, 64), np.float32)
    try:
        np.testing.assert_array_equal(neural_runtime.logits(planes, 'private-path', 'COREML', 1), planes)
        assert neural_runtime.actual_device() == 'CPU'
        failure_details = [details for event, details in events if event == 'neural_session_failure']
        assert failure_details == ([] if snapshot_fails else [{
            'shape': [2, 64, 64], 'private_commit_bytes': 42,
            'requested_provider': 'CoreMLExecutionProvider',
            'provider': 'CoreMLExecutionProvider'}])
        assert [details for event, details in events if event == 'neural_cpu_fallback'] == [{
            'reasons': ('COREML (2, 64, 64): inference failed (RuntimeError)',)}]
    finally:
        neural_runtime.start_inference_job()


def test_successful_inference_does_not_collect_failure_snapshot(monkeypatch):
    from utils import memory

    class Session:
        def run(self, _outputs, inputs):
            return [inputs['input']]

    snapshots = []
    monkeypatch.setattr(memory, 'failure_memory_snapshot', lambda: snapshots.append(True) or {})
    monkeypatch.setattr(neural_runtime, '_session', lambda *_: Session())
    neural_runtime.start_inference_job()
    planes = np.zeros((1, 2, 64, 64), np.float32)
    np.testing.assert_array_equal(neural_runtime.logits(planes, 'model', 'CPU', 1), planes)
    assert snapshots == []


@pytest.mark.parametrize('available', [True, False])
def test_failure_snapshot_uses_windows_commit_and_private_counters(monkeypatch, available):
    import ctypes
    from utils import memory

    class Call:
        def __init__(self, fn):
            self.fn = fn

        def __call__(self, *args):
            return self.fn(*args)

    def performance(pointer, _size):
        if not available:
            return 0
        info = pointer._obj
        info.PageSize = 4096
        info.CommitTotal = 10
        info.CommitLimit = 20
        info.PhysicalAvailable = 5
        return 1

    psapi = SimpleNamespace(GetPerformanceInfo=Call(performance))
    monkeypatch.setattr(memory.sys, 'platform', 'win32')
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *_args, **_kwargs: psapi, raising=False)
    monkeypatch.setattr(memory, '_process_counters', lambda extended=False:
                        SimpleNamespace(PrivateUsage=123, WorkingSetSize=45) if available else None)
    expected = {'commit_total_bytes': 40960, 'commit_limit_bytes': 81920,
                'available_ram_bytes': 20480, 'private_commit_bytes': 123,
                'working_set_bytes': 45} if available else {}
    assert memory.failure_memory_snapshot() == expected


@pytest.mark.parametrize('failure', ['snapshot', 'logging'])
def test_cpu_inference_error_survives_failure_diagnostics(monkeypatch, failure):
    from utils import memory

    original = RuntimeError('original inference failure')

    class Session:
        def run(self, *_):
            raise original

    def broken(*_args, **_kwargs):
        raise OSError('diagnostic failure')

    monkeypatch.setattr(neural_runtime, '_session', lambda *_: Session())
    monkeypatch.setattr(memory, 'failure_memory_snapshot', broken if failure == 'snapshot' else lambda: {})
    if failure == 'logging':
        monkeypatch.setattr(neural_runtime, 'log_action', broken)
    neural_runtime.start_inference_job()
    with pytest.raises(RuntimeError) as caught:
        neural_runtime.logits(np.zeros((1, 2, 64, 64), np.float32), 'model', 'CPU', 1)
    assert caught.value is original


def test_runtime_state_has_no_module_globals_and_resets_atomically(monkeypatch):
    import ast
    import pathlib

    src_path = pathlib.Path(neural_runtime.__file__)
    tree = ast.parse(src_path.read_text(encoding='utf-8'))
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

    class _MockTracedSession:
        def __init__(self):
            self.ended = 0

        def end_profiling(self):
            self.ended += 1
            return 'mock-trace.json'

    state = neural_runtime.runtime_state()
    state.reset()
    pool = _MockPool()
    traced_session = _MockTracedSession()
    traced_key = ('model.onnx', 0, 0, (2, 64, 64), 'CPU', '', 1)
    state.device = 'CUDA'
    state.worker = _MockWorker('worker')
    state.idle_v4_cuda = (_MockWorker('idle'), ('TORCH_CUDA', (), ''))
    state.neural_pool = pool
    state.neural_pool_workers = 4
    state.sessions['k'] = object()
    state.traced[traced_key] = traced_session
    state.fallback_reasons.append('fallback')

    neural_runtime.reset_runtime_state()
    assert closed == ['worker', 'idle']
    assert pool.shutdown_args == {'wait': False}
    assert traced_session.ended == 1
    assert state.device is None
    assert state.worker is None
    assert state.idle_v4_cuda is None
    assert state.neural_pool is None
    assert state.neural_pool_workers == 0
    assert not state.sessions
    assert not state.traced
    assert state.fallback_reasons == []

    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    assert neural_runtime._DEVICE == 'DIRECTML'
    assert state.device == 'DIRECTML'
    monkeypatch.undo()
    assert neural_runtime._DEVICE is None
    assert state.device is None


def test_run_neural_tasks_recovers_when_reset_races_before_submit(monkeypatch):
    import threading

    neural_runtime.reset_runtime_state()
    try:
        assert neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2) == [2, 4, 6]
        orig_pool = neural_runtime.runtime_state().neural_pool
        assert orig_pool is not None
        orig_submit = orig_pool.submit

        entered = threading.Event()
        release = threading.Event()
        gate_lock = threading.Lock()
        first = [True]

        def _gated_submit(*args, **kwargs):
            with gate_lock:
                should_pause = first[0]
                first[0] = False
            if should_pause:
                entered.set()
                assert release.wait(timeout=5)
            return orig_submit(*args, **kwargs)

        monkeypatch.setattr(orig_pool, 'submit', _gated_submit)

        outcome = {}

        def _worker():
            try:
                outcome['result'] = neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2)
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome['exc'] = exc

        thread = threading.Thread(target=_worker)
        thread.start()
        assert entered.wait(timeout=5)
        neural_runtime.reset_runtime_state()
        release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert 'exc' not in outcome
        assert outcome['result'] == [2, 4, 6]
        assert neural_runtime.run_neural_tasks(2, (1, 2, 3), lambda x: x * 2) == [2, 4, 6]
        assert neural_runtime.runtime_state().neural_pool is not None
        assert neural_runtime.runtime_state().neural_pool is not orig_pool
    finally:
        neural_runtime.reset_runtime_state()


def test_resolve_device_survives_concurrent_reset_after_refresh(monkeypatch):
    import threading

    neural_runtime.reset_runtime_state()
    try:
        orig_refresh = neural_runtime.refresh_accelerator_pack
        refreshed = threading.Event()
        release = threading.Event()

        def _gated_refresh():
            engines = orig_refresh()
            refreshed.set()
            assert release.wait(timeout=5)
            return engines

        monkeypatch.setattr(neural_runtime, 'refresh_accelerator_pack', _gated_refresh)
        outcome = {}

        def _worker():
            try:
                outcome['device'] = neural_runtime.resolve_device(True)
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome['exc'] = exc

        thread = threading.Thread(target=_worker)
        thread.start()
        assert refreshed.wait(timeout=5)
        neural_runtime.reset_runtime_state()
        release.set()
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert 'exc' not in outcome
        assert isinstance(outcome['device'], str)
    finally:
        neural_runtime.reset_runtime_state()


def test_reset_runtime_state_flushes_real_cpu_ort_operator_trace_while_session_held(tmp_path, monkeypatch):
    pytest.importorskip('onnxruntime')
    model = weights_path('stackmff_v3_final.onnx')
    if not model:
        pytest.skip('stackmff_v3_final.onnx unavailable')

    monkeypatch.setenv(neural_runtime.OPERATOR_PROFILE_ENV, '1')
    monkeypatch.setenv(neural_runtime.OPERATOR_PROFILE_DIR_ENV, str(tmp_path))
    neural_runtime.reset_runtime_state()
    try:
        held_session = neural_runtime._session(model, (2, 64, 64), 'CPU', 1)
        held_session.run(['logits'], {'input': np.zeros((1, 2, 64, 64), np.float32)})
        assert len(neural_runtime._TRACED) == 1

        neural_runtime.reset_runtime_state()
        assert not neural_runtime._TRACED
        traces = sorted(tmp_path.glob('openfocus-ort-*.json'))
        assert len(traces) == 1
        events = json.loads(traces[0].read_text(encoding='utf-8'))
        assert any(event.get('cat') == 'Node' for event in events)
        assert held_session is not None
        del held_session
    finally:
        neural_runtime.reset_runtime_state()


def test_cpu_logits_survives_concurrent_reset_with_warm_session_cache():
    import threading
    from core.resource_policy import heavy_job

    pytest.importorskip('onnxruntime')
    model = weights_path('stackmff_v3_final.onnx')
    if not model:
        pytest.skip('stackmff_v3_final.onnx unavailable')

    planes = np.zeros((1, 2, 64, 64), np.float32)
    neural_runtime.reset_runtime_state()
    try:
        with heavy_job(), neural_runtime.inference_job():
            baseline = neural_runtime.logits(planes, model, 'CPU', 1)
        assert len(neural_runtime._SESSIONS) == 1

        entered = threading.Event()
        release = threading.Event()
        outcome = {}

        def _trace_warm_hit(frame, event, arg):
            if (
                event == 'line'
                and frame.f_code is neural_runtime._session.__code__
                and frame.f_locals.get('cached') is not None
                and not entered.is_set()
            ):
                entered.set()
                assert release.wait(timeout=5)
                sys.settrace(None)
                return None
            return _trace_warm_hit

        def _run_interleaved():
            sys.settrace(_trace_warm_hit)
            try:
                with heavy_job(), neural_runtime.inference_job():
                    outcome['result'] = neural_runtime.logits(planes, model, 'CPU', 1)
            except BaseException as exc:  # pragma: no cover - assertion checks absence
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
        assert not thread.is_alive()
        assert 'exc' not in outcome
        np.testing.assert_array_equal(outcome['result'], baseline)

        # Also exercise uninstrumented tight contention between warm logits and concurrent reset.
        stop = threading.Event()
        reset_errors = []

        def _resetter():
            try:
                while not stop.is_set():
                    neural_runtime.reset_runtime_state()
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                reset_errors.append(exc)

        reset_thread = threading.Thread(target=_resetter)
        reset_thread.start()
        try:
            for _ in range(4):
                with heavy_job(), neural_runtime.inference_job():
                    out = neural_runtime.logits(planes, model, 'CPU', 1)
                np.testing.assert_array_equal(out, baseline)
        finally:
            stop.set()
            reset_thread.join(timeout=5)
        assert not reset_errors
    finally:
        neural_runtime.reset_runtime_state()


def test_clear_sessions_survives_concurrent_reset():
    import threading

    class _TracedStub:
        def end_profiling(self):
            return 'stub.json'

    neural_runtime.reset_runtime_state()
    state = neural_runtime.runtime_state()
    try:
        errors = []
        for idx in range(20):
            key = ('model.onnx', 0, 0, (2, 64 + idx, 64), 'CUDA' if idx % 2 else 'CPU', 0, 1)
            state.sessions[key] = object()
            state.traced[key] = _TracedStub()

        def _clear_worker():
            try:
                for _ in range(20):
                    neural_runtime._clear_sessions(accelerators_only=False)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_clear_worker)
        t2 = threading.Thread(target=neural_runtime.reset_runtime_state)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not errors
        assert not state.sessions
        assert not state.traced
    finally:
        neural_runtime.reset_runtime_state()
