"""Exercise the real worker transport without requiring a GPU or pack install."""
import gc
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from core import resource_policy
from core.registration import RegistrationCancelled
from fusion_methods import inference_client, neural_runtime as runtime


@pytest.fixture
def worker_command(tmp_path):
    script = tmp_path / 'protocol.py'
    script.write_text('''import array, json, math, mmap, os, sys, time
print(json.dumps({'ready':True,'backends':['TORCH_CUDA','TORCH_MPS'],'device':'test device'}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    if r.get('op') == 'trim_cuda_cache':
        print(json.dumps({'ok': True}), flush=True)
        continue
    assert all(os.path.isabs(r[k]) for k in ('model', 'cache'))
    if 'exit.onnx' in r['model']:
        sys.exit(3)
    if 'delay.onnx' in r['model']:
        time.sleep(60)
    if os.name == 'nt':
        m = mmap.mmap(-1, math.prod(r['shape']) * 4, tagname=r['mapping'])
    else:
        with open(r['tensor'], 'r+b') as f:
            m = mmap.mmap(f.fileno(), 0)
    with m:
        data = array.array('f', m[:])
        m[:] = array.array('f', (v + 2 for v in data)).tobytes()
    print(json.dumps({'ok':True,'backend':r['backend']}), flush=True)
''', encoding='utf-8')
    return [sys.executable, '-I', '-u', str(script)]


@pytest.mark.parametrize('backend', ['TORCH_CUDA', 'TORCH_MPS'])
def test_worker_maps_independent_input_and_releases_output(worker_command, tmp_path, backend):
    worker = inference_client.Worker(worker_command, None)
    planes = np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4)
    try:
        assert backend in worker.backends
        result = worker.run(backend, str(tmp_path / 'original.onnx'), planes, tmp_path, None)
        path = Path(result.filename) if isinstance(result, np.memmap) else None
        retained = result[:, :, :1]
        np.testing.assert_array_equal(result, planes + 2)
        assert planes[0, 0, 0, 0] == 0
        del result
        np.testing.assert_array_equal(retained, planes[:, :, :1] + 2)
        del retained
        gc.collect()
        if path:
            assert not path.exists()
    finally:
        worker.close()
    assert worker.process.poll() == 0


@pytest.mark.parametrize('mode', ['exit', 'timeout', 'cancel'])
def test_worker_failure_reaps_child(worker_command, tmp_path, mode):
    worker = inference_client.Worker(worker_command, None)
    if mode == 'timeout':
        worker.run_timeout = 0.05
    checks = iter([False, False, True])
    cancel = (lambda: next(checks, True)) if mode == 'cancel' else None
    model = tmp_path / ('exit.onnx' if mode == 'exit' else 'delay.onnx')
    try:
        with pytest.raises(RegistrationCancelled if mode == 'cancel' else inference_client.WorkerLost):
            worker.run('TORCH_MPS', str(model), np.zeros((1, 2, 4, 4), np.float32), tmp_path, cancel)
        assert worker.process.poll() is not None
    finally:
        worker.close()


def test_slow_termination_keeps_completed_logits(worker_command, tmp_path, monkeypatch):
    worker = inference_client.Worker(worker_command, None)
    planes = np.zeros((1, 2, 4, 4), np.float32)
    waited = Event()
    wait = worker.process.wait

    def wait_after_timeout(timeout=None):
        if timeout is not None:
            raise subprocess.TimeoutExpired(worker.process.args, timeout)
        try:
            return wait()
        finally:
            waited.set()

    try:
        result = worker.run('TORCH_CUDA', str(tmp_path / 'model.onnx'), planes, tmp_path, None)
        monkeypatch.setattr(worker.process, 'wait', wait_after_timeout)
    finally:
        worker.close()
    assert waited.wait(5) and worker.process.poll() is not None
    np.testing.assert_array_equal(result, planes + 2)


def test_native_failure_only_memoizes_current_shape(monkeypatch, tmp_path):
    model = tmp_path / 'selected.onnx'
    model.write_bytes(b'graph')
    monkeypatch.setattr(runtime, '_PACK', (('TENSORRT', 'TORCH_CUDA'), ('installed',), 'test GPU'))
    monkeypatch.setattr(runtime, '_DEVICE', 'CUDA')
    monkeypatch.setattr(runtime, '_AVAILABLE_PROVIDERS', ('CUDAExecutionProvider', 'DmlExecutionProvider'))
    monkeypatch.setattr(runtime, '_memory_refusal', lambda *_: None)
    paths = []
    def native(planes, checkpoint, device, *_):
        paths.append((device, planes.shape[2], checkpoint))
        if planes.shape[2] == 64:
            raise inference_client.WorkerError('unsupported graph shape')
        return planes, device
    monkeypatch.setattr(runtime, '_run_native', native)
    def ort(planes, path, device, *_):
        paths.append((device, planes.shape[2], path))
        if device == 'CUDA':
            raise RuntimeError('provider unavailable')
        return planes, device
    monkeypatch.setattr(runtime, '_run_ort', ort)
    with runtime.inference_job():
        for height in (64, 64, 128):
            runtime.logits(np.zeros((1, 3, height, 64), np.float32), str(model), 'TENSORRT', 1)
        assert [x[0] for x in paths] == ['TENSORRT', 'TORCH_CUDA', 'CUDA', 'DIRECTML', 'DIRECTML', 'TENSORRT']
        assert all(x[2] == str(model) for x in paths)
        assert runtime.device_diagnostics()['actual_devices'] == ('DIRECTML', 'TENSORRT')
        assert any('unsupported graph shape' in s for s in runtime.device_diagnostics()['fallback_reasons'])
    with runtime.inference_job():
        runtime.logits(np.zeros((1, 3, 64, 64), np.float32), str(model), 'TENSORRT', 1)
    assert [x[0] for x in paths[-4:]] == ['TENSORRT', 'TORCH_CUDA', 'CUDA', 'DIRECTML']
    runtime.start_inference_job()


def test_cpu_preference_overrides_external_gpu_plan(monkeypatch):
    from fusion_methods import stackmff_v1, stackmff_v2, stackmffv3
    frames = [np.zeros((8, 8), np.uint8)] * 2
    monkeypatch.setattr(runtime, '_PACK', None)
    monkeypatch.setattr(runtime, 'refresh_accelerator_pack', lambda: pytest.fail('CPU requested a pack'))
    monkeypatch.setattr(runtime, 'resolve_ort_device', lambda: pytest.fail('CPU requested a GPU'))
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: resource_policy.ResourceSnapshot(
        available_ram=8 * 1024**3, total_ram=16 * 1024**3))
    plan = resource_policy.ExecutionPlan(device_kind='TENSORRT', ram_budget=1024**3)
    with runtime.inference_job():
        for adapter in (stackmff_v1, stackmff_v2, stackmffv3):
            assert adapter._prepare_inference(frames, 'chosen.onnx', False, execution_plan=plan)[1] == 'CPU'


def test_lost_worker_retries_ort_without_restarting_until_next_job(monkeypatch, tmp_path):
    from core import inference_pack
    model = tmp_path / 'selected.onnx'
    model.write_bytes(b'graph')
    starts = []
    class BrokenWorker:
        def __init__(self, *_):
            starts.append(1)
            raise inference_client.WorkerLost('worker startup timed out')

    monkeypatch.setattr(inference_client, 'Worker', BrokenWorker)
    monkeypatch.setattr(inference_pack, 'pack_root', lambda: tmp_path)
    monkeypatch.setattr(runtime, '_PACK', (('TENSORRT', 'TORCH_CUDA'), ('isolated',), 'test GPU'))
    monkeypatch.setattr(runtime, '_DEVICE', 'DIRECTML')
    monkeypatch.setattr(runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
    monkeypatch.setattr(runtime, '_memory_refusal', lambda *a, **k: None)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    monkeypatch.setattr(runtime, '_run_ort', lambda planes, _p, device, *_: (planes, device))
    for job in (1, 2):
        with runtime.inference_job():
            for height in (64, 128):
                inputs = np.zeros((1, 2, height, 64), np.float32)
                runtime.logits(inputs, model, 'TENSORRT', 1)
            assert runtime.actual_device() == 'DIRECTML'
            assert len(starts) == job
            assert any('startup timed out' in reason for reason in runtime.device_diagnostics()['fallback_reasons'])
    with runtime.inference_job(), pytest.raises(FileNotFoundError):
        runtime.logits(inputs, tmp_path / 'missing.onnx', 'TENSORRT', 1)
    assert len(starts) == 2
    runtime.start_inference_job()


def test_native_admission_charges_tensorrt_workspace_and_plan_limit(monkeypatch):
    gib = 1024 ** 3
    monkeypatch.setattr(runtime, '_vram_snapshot', lambda _: resource_policy.ResourceSnapshot(
        free_vram=8 * gib, total_vram=8 * gib))
    with runtime.inference_job():
        shape = (29, 512, 512)
        # Leave only 256 MiB of budget for the builder above the dense estimate.
        base = runtime.estimate_inference_bytes(*shape, 'CUDA') + 6 * 4 * np.prod(shape)
        plan = resource_policy.ExecutionPlan(ram_budget=8 * gib, device_kind='TENSORRT',
                                              vram_budget=base + 256 * 1024**2)
        runtime.apply_inference_budget(plan)
        assert runtime._memory_refusal('model', shape, 'TENSORRT', 1)
        assert runtime._memory_refusal('model', shape, 'TORCH_CUDA', 1) is None
    runtime.start_inference_job()


def test_cuda_reuses_admitted_worker_for_full_and_reduced_tiles(monkeypatch, tmp_path):
    from core import inference_pack

    model = str(tmp_path / 'verified.onnx')
    Path(model).touch()
    alternate = str(tmp_path / 'alternate.onnx')
    Path(alternate).touch()
    device = 'TORCH_CUDA'
    probes, worker_events = [], []
    available = 4 * 1024**3

    def snapshot(kind):
        probes.append(kind)
        return resource_policy.ResourceSnapshot(free_vram=available, total_vram=4 * 1024**3)

    class Worker:
        backends = (device,)

        def __init__(self, *_):
            worker_events.append('start')

        def run(self, _device, _path, planes, *_):
            worker_events.append(planes.shape[1:])
            return planes.copy()

        def close(self):
            worker_events.append('close')

    monkeypatch.setattr(runtime, '_PACK', ((device,), ('installed',), 'test GPU'))
    monkeypatch.setattr(runtime, '_vram_snapshot', snapshot)
    monkeypatch.setattr(inference_client, 'Worker', Worker)
    monkeypatch.setattr(inference_pack, 'pack_root', lambda: tmp_path)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)

    full = np.zeros((1, 4, 128, 128), np.float32)
    reduced = np.zeros((1, 4, 64, 64), np.float32)
    with runtime.inference_job():
        runtime.logits(full, model, device, 1)
        available = 1024  # Worker-held space is unavailable to a fresh process.
        runtime.logits(reduced, model, device, 1)
        runtime.logits(full, model, device, 1)
        assert probes == [device, device]  # Cold and post-startup admission.
        assert worker_events == ['start', full.shape[1:], reduced.shape[1:], full.shape[1:]]
        for path, shape in [(alternate, full.shape[1:]), (model, (4, 192, 128))]:
            assert runtime._memory_refusal(path, shape, device, 1, reclaim=False)
        runtime.apply_inference_budget(resource_policy.ExecutionPlan(vram_budget=1, device_kind=device))
        assert 'GPU memory plan budget' in runtime._memory_refusal(model, full.shape[1:], device, 1)
        runtime.apply_inference_budget(resource_policy.ExecutionPlan(device_kind=device))
    assert worker_events[-1] == 'close'
    assert 'GPU memory budget' in runtime._memory_refusal(model, full.shape[1:], device, 1)
    runtime.start_inference_job()


@pytest.fixture
def reusable_cuda(monkeypatch, tmp_path, worker_command):
    from core import inference_pack
    from utils.weights import weights_path

    pack = [('TORCH_CUDA',), tuple(worker_command), 'test GPU']
    snapshot = resource_policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
        device_kind='TORCH_CUDA', free_vram=5 << 30, total_vram=8 << 30)
    monkeypatch.setattr(runtime, '_PACK', tuple(pack))
    monkeypatch.setattr(runtime, 'refresh_accelerator_pack', lambda: setattr(runtime, '_PACK', tuple(pack)))
    monkeypatch.setattr(runtime, '_vram_snapshot', lambda _: snapshot)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: snapshot)
    monkeypatch.setattr(inference_pack, 'pack_root', lambda: tmp_path)
    try:
        yield weights_path('stackmff_v4_flash.onnx'), pack
    finally:
        runtime.release_idle_v4_cuda_worker()
        runtime.start_inference_job()


def test_v4_cuda_reuses_prewarmed_process_for_new_stacks(reusable_cuda):
    model, pack = reusable_cuda

    def render(layers, seed):
        planes = np.random.default_rng(seed).random((1, layers, 64, 64), dtype=np.float32)
        with runtime.reuse_v4_cuda_worker(lambda: False, 1024), runtime.inference_job():
            output = runtime.logits(planes, model, 'TORCH_CUDA', 1)
            np.testing.assert_array_equal(output, planes + 2)
        return runtime._IDLE_V4_CUDA[0].process

    runtime.prewarm_v4_cuda_worker(lambda: False)
    warm_process = runtime._IDLE_V4_CUDA[0].process
    assert render(3, 11).pid == warm_process.pid
    assert render(7, 23).pid == warm_process.pid
    pack[1] += ('--replacement',)
    assert render(5, 37).pid != warm_process.pid
    assert warm_process.poll() == 0


@pytest.mark.parametrize('pressure_at', ['before_render', 'after_inference'])
def test_v4_releases_warm_process_under_windows_commit_pressure(
        reusable_cuda, monkeypatch, pressure_at):
    model, _ = reusable_cuda
    runtime.prewarm_v4_cuda_worker(lambda: False)
    old_process = runtime._IDLE_V4_CUDA[0].process
    snapshot = resource_policy.probe_memory()
    low_commit = replace(snapshot, commit_headroom=1 << 30)
    current = snapshot if pressure_at == 'after_inference' else low_commit
    monkeypatch.setattr(runtime, '_vram_snapshot', lambda _: current)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: current)
    planes = np.zeros((1, 3, 64, 64), np.float32)

    with runtime.reuse_v4_cuda_worker(lambda: False, 1024), runtime.inference_job():
        np.testing.assert_array_equal(runtime.logits(planes, model, 'TORCH_CUDA', 1), planes + 2)
        reused = runtime._WORKER.process.pid == old_process.pid
        assert reused == (pressure_at == 'after_inference')
        current = low_commit
    assert old_process.poll() is not None
    assert not runtime.has_idle_v4_cuda_worker()


def test_v4_cancellation_reaps_borrowed_process(reusable_cuda):
    model, _ = reusable_cuda
    cancelled = Event()
    runtime.prewarm_v4_cuda_worker(cancelled.is_set)
    old_process = runtime._IDLE_V4_CUDA[0].process
    planes = np.zeros((1, 3, 64, 64), np.float32)
    with pytest.raises(RegistrationCancelled):
        with runtime.reuse_v4_cuda_worker(cancelled.is_set, 1024), runtime.inference_job():
            runtime.logits(planes, model, 'TORCH_CUDA', 1)
            cancelled.set()
    assert old_process.poll() is not None
    assert not runtime.has_idle_v4_cuda_worker()
    cancelled.clear()
    with runtime.reuse_v4_cuda_worker(cancelled.is_set, 1024), runtime.inference_job():
        np.testing.assert_array_equal(runtime.logits(planes, model, 'TORCH_CUDA', 1), planes + 2)
    assert runtime._IDLE_V4_CUDA[0].process.pid != old_process.pid


def test_v4_retries_after_releasing_borrowed_cuda_on_host_oom(reusable_cuda, monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion

    model, _ = reusable_cuda
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda _kind=None: runtime._vram_snapshot('TORCH_CUDA'))
    frames = list(np.random.default_rng(42).integers(0, 256, (3, 64, 96, 3), dtype=np.uint8))
    fuser = MultiFocusFusion(algorithm='stackmffv4', use_gpu=True, exposure_match=False,
                             tile_block_size=64, tile_threshold=64, tile_overlap=16)
    expected = fuser.fuse(frames, model_path=model, thread_count=1)
    runtime.prewarm_v4_cuda_worker(lambda: False)
    old_process = runtime._IDLE_V4_CUDA[0].process
    original_softmax = runtime._run_softmax_inplace
    inference_pids = []

    def softmax(*args):
        inference_pids.append(runtime._WORKER.process.pid)
        if len(inference_pids) == 1:
            raise MemoryError('Host allocation failed after CUDA inference')
        return original_softmax(*args)

    monkeypatch.setattr(runtime, '_run_softmax_inplace', softmax)
    with runtime.reuse_v4_cuda_worker(lambda: False, 64):
        result = fuser.fuse(frames, model_path=model, thread_count=1)
    np.testing.assert_array_equal(result, expected)
    replacement = runtime._IDLE_V4_CUDA[0].process
    assert old_process.poll() is not None
    assert inference_pids == [old_process.pid, replacement.pid, replacement.pid]
    assert replacement.pid != old_process.pid


def test_mps_job_reports_execution_and_tries_ort_before_cpu(worker_command, monkeypatch, tmp_path):
    from core import inference_pack

    model = tmp_path / 'model.onnx'
    model.touch()
    monkeypatch.setattr(runtime, '_PACK', (('TORCH_MPS',), tuple(worker_command), 'Apple GPU'))
    monkeypatch.setattr(runtime, '_DEVICE', 'COREML')
    monkeypatch.setattr(runtime, '_AVAILABLE_PROVIDERS', ('CoreMLExecutionProvider',))
    monkeypatch.setattr(runtime, '_vram_snapshot', lambda _: pytest.fail('MPS queried VRAM'))
    monkeypatch.setattr(inference_pack, 'pack_root', lambda: tmp_path)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: resource_policy.ResourceSnapshot(
        available_ram=8 * 1024**3, total_ram=16 * 1024**3))
    planes = np.zeros((1, 3, 64, 64), np.float32)
    with runtime.inference_job():
        result = runtime.logits(planes, model, runtime.resolve_device(True), 1)
        np.testing.assert_array_equal(result, planes + 2)
        assert runtime.actual_device() == 'TORCH_MPS'
        assert runtime.actual_device_report() == 'PyTorch MPS (Apple GPU)'

    calls = []

    def reject_model(*_):
        calls.append('TORCH_MPS')
        raise inference_client.WorkerError('unsupported MPS operator')

    def run_ort(planes, _path, device, *_):
        calls.append(device)
        if device == 'COREML':
            raise RuntimeError('graph is unsupported by CoreML')
        return planes, device

    monkeypatch.setattr(runtime, '_run_native', reject_model)
    monkeypatch.setattr(runtime, '_run_ort', run_ort)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda *_: None)
    with runtime.inference_job():
        runtime.logits(planes, model, 'TORCH_MPS', 1)
        assert calls == ['TORCH_MPS', 'COREML', 'CPU']
        assert runtime.actual_device() == 'CPU'
        assert any('unsupported MPS operator' in s for s in runtime.device_diagnostics()['fallback_reasons'])
    runtime.start_inference_job()


@pytest.mark.parametrize('graph', ['stackmff_final', 'stackmff_v2_final', 'stackmff_v3_final', 'stackmff_v4_flash'])
def test_native_worker_runs_deep_released_checkpoints(tmp_path, graph):
    from core.inference_worker import ROOT

    python = os.environ.get('OPENFOCUS_TEST_NATIVE_WORKER_PYTHON')
    if not python:
        pytest.skip('Set OPENFOCUS_TEST_NATIVE_WORKER_PYTHON to the GPU pack interpreter')
    command = [python, '-I', '-u', str(ROOT / 'core' / 'inference_worker.py')]
    if sys.platform != 'win32':
        # Unix pack activation verifies every shipped graph against its checkpoint.
        command.append('--probe')
    worker = inference_client.Worker(command, None)
    try:
        backend, = (kind for kind in worker.backends if kind in ('TORCH_CUDA', 'TORCH_MPS'))
        assert worker.device
        model = str(ROOT / 'weights' / f'{graph}.onnx')
        planes = np.random.default_rng(217).random((1, 500, 128, 128), dtype=np.float32)
        result = worker.run(backend, model, planes, tmp_path, None)
        assert result.shape == planes.shape and result.dtype == np.float32
        assert np.isfinite(result).all()
    finally:
        worker.close()


def test_v4_checkout_concurrent_reset_does_not_resurrect_worker(reusable_cuda, monkeypatch):
    import threading

    assert runtime.prewarm_v4_cuda_worker(lambda: False)
    warm_process = runtime._IDLE_V4_CUDA[0].process
    orig_poll = warm_process.poll
    polled = threading.Event()
    release = threading.Event()
    first = [True]

    def _gated_poll(*args, **kwargs):
        res = orig_poll(*args, **kwargs)
        if first[0]:
            first[0] = False
            polled.set()
            assert release.wait(timeout=5)
        return res

    monkeypatch.setattr(warm_process, 'poll', _gated_poll)
    outcome = {}

    def _checkout():
        try:
            runtime._checkout_v4_cuda_worker()
        except BaseException as exc:  # pragma: no cover - assertion checks absence
            outcome['exc'] = exc

    thread = threading.Thread(target=_checkout)
    thread.start()
    assert polled.wait(timeout=5)
    runtime.reset_runtime_state()
    assert runtime._IDLE_V4_CUDA is None
    assert runtime._WORKER is None
    assert orig_poll() is not None
    release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert 'exc' not in outcome
    assert runtime._WORKER is None
    assert runtime._JOB_PACK is None
    assert runtime._BORROWED_V4_CUDA is False
    assert runtime._IDLE_V4_CUDA is None


def test_v4_parking_concurrent_reset_returns_logits_cleanly(reusable_cuda, monkeypatch):
    import threading

    model, _ = reusable_cuda
    assert runtime.prewarm_v4_cuda_worker(lambda: False)
    warm_worker = runtime._IDLE_V4_CUDA[0]
    warm_process = warm_worker.process
    orig_trim = warm_worker.trim_cuda_cache
    trimmed = threading.Event()
    release = threading.Event()

    def _gated_trim(cancel_fn):
        orig_trim(cancel_fn)
        trimmed.set()
        assert release.wait(timeout=5)

    monkeypatch.setattr(warm_worker, 'trim_cuda_cache', _gated_trim)
    planes = np.zeros((1, 3, 64, 64), np.float32)
    outcome = {}

    def _render():
        try:
            with resource_policy.heavy_job(), runtime.reuse_v4_cuda_worker(lambda: False, 1024), runtime.inference_job():
                outcome['result'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
        except BaseException as exc:  # pragma: no cover - assertion checks absence
            outcome['exc'] = exc

    thread = threading.Thread(target=_render)
    thread.start()
    assert trimmed.wait(timeout=5)
    runtime.reset_runtime_state()
    assert runtime._WORKER is None
    assert runtime._WORKER_CUDA_TILE is None
    assert warm_process.poll() is not None
    release.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert 'exc' not in outcome
    np.testing.assert_array_equal(outcome['result'], planes + 2)
    assert runtime._IDLE_V4_CUDA is None
    assert runtime._WORKER is None


def test_v4_prewarm_concurrent_reset_does_not_crash_or_leak_worker(reusable_cuda, monkeypatch):
    import threading

    _, pack = reusable_cuda

    # Case A: reset lands right after admission check passes and publishes pack.
    orig_refresh = runtime._refresh_idle_v4_cuda
    refreshed = threading.Event()
    release_a = threading.Event()

    def _gated_refresh(*args, **kwargs):
        ok = orig_refresh(*args, **kwargs)
        refreshed.set()
        assert release_a.wait(timeout=5)
        return ok

    monkeypatch.setattr(runtime, '_refresh_idle_v4_cuda', _gated_refresh)
    outcome_a = {}

    def _prewarm_a():
        try:
            outcome_a['ok'] = runtime.prewarm_v4_cuda_worker(lambda: False)
        except BaseException as exc:  # pragma: no cover - assertion checks absence
            outcome_a['exc'] = exc

    thread_a = threading.Thread(target=_prewarm_a)
    thread_a.start()
    assert refreshed.wait(timeout=5)
    runtime.reset_runtime_state()
    release_a.set()
    thread_a.join(timeout=5)
    assert not thread_a.is_alive()
    assert 'exc' not in outcome_a
    assert outcome_a['ok'] is False
    assert runtime._IDLE_V4_CUDA is None

    # Restore pack and refresh hook for Case B: reset lands after Worker subprocess spawn.
    monkeypatch.setattr(runtime, '_refresh_idle_v4_cuda', orig_refresh)
    monkeypatch.setattr(runtime, '_PACK', tuple(pack))

    orig_worker_cls = inference_client.Worker
    spawned = threading.Event()
    release_b = threading.Event()
    created = []

    def _gated_worker(*args, **kwargs):
        w = orig_worker_cls(*args, **kwargs)
        created.append(w)
        spawned.set()
        assert release_b.wait(timeout=5)
        return w

    monkeypatch.setattr(inference_client, 'Worker', _gated_worker)
    outcome_b = {}

    def _prewarm_b():
        try:
            outcome_b['ok'] = runtime.prewarm_v4_cuda_worker(lambda: False)
        except BaseException as exc:  # pragma: no cover - assertion checks absence
            outcome_b['exc'] = exc

    thread_b = threading.Thread(target=_prewarm_b)
    thread_b.start()
    assert spawned.wait(timeout=5)
    runtime.reset_runtime_state()
    release_b.set()
    thread_b.join(timeout=5)
    assert not thread_b.is_alive()
    assert 'exc' not in outcome_b
    assert outcome_b['ok'] is False
    assert runtime._IDLE_V4_CUDA is None
    assert len(created) == 1
    assert created[0].process.poll() is not None


def test_v4_acquire_concurrent_reset_and_refresh_never_publishes_stale_pack_worker(
    reusable_cuda, tmp_path, monkeypatch
):
    import threading

    model, pack = reusable_cuda
    orig_script = Path(pack[1][-1]).read_text(encoding='utf-8')
    old_script = tmp_path / 'old_worker.py'
    new_script = tmp_path / 'new_worker.py'
    old_script.write_text(orig_script, encoding='utf-8')
    new_script.write_text(orig_script, encoding='utf-8')

    active_script = [old_script]

    def _refresh_active_pack():
        new_pack = (('TORCH_CUDA',), (sys.executable, '-I', '-u', str(active_script[0])), 'test GPU')
        runtime._PACK = new_pack
        return ('TORCH_CUDA',)

    monkeypatch.setattr(runtime, 'refresh_accelerator_pack', _refresh_active_pack)
    planes = np.zeros((1, 3, 64, 64), np.float32)

    runtime.reset_runtime_state()
    try:
        # Case A: pause inside _acquire_native_worker after admitting old pack, before spawning Worker.
        runtime.refresh_accelerator_pack()
        orig_worker_cls = inference_client.Worker
        launched_args = []

        def _recording_worker(command, should_cancel):
            launched_args.append(tuple(command))
            return orig_worker_cls(command, should_cancel)

        monkeypatch.setattr(inference_client, 'Worker', _recording_worker)

        entered = threading.Event()
        release_a = threading.Event()
        outcome_a = {}

        def _trace_acquire(frame, event, arg):
            if (
                event == 'line'
                and frame.f_code is runtime._acquire_native_worker.__code__
                and frame.f_locals.get('job_pack') is not None
                and not entered.is_set()
            ):
                entered.set()
                assert release_a.wait(timeout=5)
                sys.settrace(None)
                return None
            return _trace_acquire

        def _run_case_a():
            sys.settrace(_trace_acquire)
            try:
                with resource_policy.heavy_job(), runtime.inference_job():
                    outcome_a['result'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
                    outcome_a['worker_args'] = tuple(runtime._WORKER.process.args)
                    outcome_a['job_pack'] = runtime._JOB_PACK
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome_a['exc'] = exc
            finally:
                sys.settrace(None)

        thread_a = threading.Thread(target=_run_case_a)
        thread_a.start()
        assert entered.wait(timeout=5)
        runtime.reset_runtime_state()
        active_script[0] = new_script
        runtime.refresh_accelerator_pack()
        release_a.set()
        thread_a.join(timeout=10)
        assert not thread_a.is_alive()
        assert 'exc' not in outcome_a
        np.testing.assert_array_equal(outcome_a['result'], planes + 2)
        assert launched_args == [(sys.executable, '-I', '-u', str(new_script))]
        assert str(new_script) in outcome_a['worker_args']
        assert str(old_script) not in outcome_a['worker_args']
        assert outcome_a['job_pack'] == runtime._PACK

        # Case B: reset + refresh lands after Worker(old_script) spawns, before state publication.
        active_script[0] = old_script
        runtime.reset_runtime_state()
        runtime.refresh_accelerator_pack()
        spawned_workers = []
        spawned = threading.Event()
        release_b = threading.Event()

        def _gated_worker(command, should_cancel):
            w = orig_worker_cls(command, should_cancel)
            spawned_workers.append(w)
            spawned.set()
            assert release_b.wait(timeout=5)
            return w

        monkeypatch.setattr(inference_client, 'Worker', _gated_worker)
        outcome_b = {}

        def _run_case_b():
            try:
                with resource_policy.heavy_job(), runtime.inference_job():
                    outcome_b['result'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome_b['exc'] = exc

        thread_b = threading.Thread(target=_run_case_b)
        thread_b.start()
        assert spawned.wait(timeout=5)
        runtime.reset_runtime_state()
        active_script[0] = new_script
        runtime.refresh_accelerator_pack()
        release_b.set()
        thread_b.join(timeout=10)
        assert not thread_b.is_alive()
        assert 'exc' not in outcome_b
        assert len(spawned_workers) == 1
        assert str(old_script) in tuple(spawned_workers[0].process.args)
        assert spawned_workers[0].process.poll() is not None
        assert runtime._PACK[1][-1] == str(new_script)
        assert runtime._WORKER is None
        assert runtime._WORKER_FAILURE is None
    finally:
        runtime.reset_runtime_state()


def test_v4_reset_during_worker_startup_does_not_poison_failed_shapes_for_next_tile(
    reusable_cuda, tmp_path, monkeypatch
):
    import threading

    model, pack = reusable_cuda
    orig_script = Path(pack[1][-1]).read_text(encoding='utf-8')
    old_script = tmp_path / 'old_worker.py'
    new_script = tmp_path / 'new_worker.py'
    old_script.write_text(orig_script, encoding='utf-8')
    new_script.write_text(orig_script, encoding='utf-8')

    active_script = [old_script]

    def _refresh_active_pack():
        runtime._PACK = (('TORCH_CUDA',), (sys.executable, '-I', '-u', str(active_script[0])), 'test GPU')
        return ('TORCH_CUDA',)

    monkeypatch.setattr(runtime, 'refresh_accelerator_pack', _refresh_active_pack)
    orig_worker_cls = inference_client.Worker
    spawned_workers = []
    spawned = threading.Event()
    release = threading.Event()

    def _gated_first_worker(command, should_cancel):
        w = orig_worker_cls(command, should_cancel)
        spawned_workers.append(w)
        if len(spawned_workers) == 1:
            spawned.set()
            assert release.wait(timeout=5)
        return w

    monkeypatch.setattr(inference_client, 'Worker', _gated_first_worker)
    # The killed worker's tile falls back to ONNX Runtime. Keep that fallback on
    # the CPU: a host's DirectML adapter (a software one on CI runners) is
    # outside what this test checks, and V4 can fail there.
    import onnxruntime as ort
    monkeypatch.setattr(ort, 'get_available_providers', lambda: ['CPUExecutionProvider'])
    planes = np.zeros((1, 2, 64, 64), np.float32)
    outcome = {}

    runtime.reset_runtime_state()
    try:
        runtime.refresh_accelerator_pack()

        def _two_tiles_in_same_job():
            try:
                with resource_policy.heavy_job(), runtime.inference_job():
                    outcome['tile1'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
                    outcome['failed_after_tile1'] = dict(runtime._FAILED_SHAPES)
                    outcome['tile2'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
                    outcome['tile2_device'] = runtime.actual_device()
                    outcome['tile2_args'] = tuple(runtime._WORKER.process.args)
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome['exc'] = exc

        thread = threading.Thread(target=_two_tiles_in_same_job)
        thread.start()
        assert spawned.wait(timeout=5)
        runtime.reset_runtime_state()
        active_script[0] = new_script
        runtime.refresh_accelerator_pack()
        assert not runtime._FAILED_SHAPES
        release.set()
        thread.join(timeout=15)
        assert not thread.is_alive()
        assert 'exc' not in outcome
        assert spawned_workers[0].process.poll() is not None
        assert outcome['failed_after_tile1'] == {}
        assert not runtime._FAILED_SHAPES
        np.testing.assert_array_equal(outcome['tile2'], planes + 2)
        assert outcome['tile2_device'] == 'TORCH_CUDA'
        assert str(new_script) in outcome['tile2_args']
        assert str(old_script) not in outcome['tile2_args']
    finally:
        runtime.reset_runtime_state()


def test_v4_parallel_refresh_before_job_pack_fixation_launches_new_pack(
    reusable_cuda, tmp_path, monkeypatch
):
    import threading

    model, pack = reusable_cuda
    orig_script = Path(pack[1][-1]).read_text(encoding='utf-8')
    old_script = tmp_path / 'old_worker.py'
    new_script = tmp_path / 'new_worker.py'
    old_script.write_text(orig_script, encoding='utf-8')
    new_script.write_text(orig_script, encoding='utf-8')

    active_script = [old_script]

    def _refresh_active_pack():
        runtime._PACK = (('TORCH_CUDA',), (sys.executable, '-I', '-u', str(active_script[0])), 'test GPU')
        return ('TORCH_CUDA',)

    monkeypatch.setattr(runtime, 'refresh_accelerator_pack', _refresh_active_pack)
    orig_admit = runtime._admit_native_pack
    orig_worker_cls = inference_client.Worker
    admitted = threading.Event()
    release = threading.Event()
    launched_args = []

    def _gated_admit():
        res = orig_admit()
        if not admitted.is_set():
            admitted.set()
            assert release.wait(timeout=5)
        return res

    def _recording_worker(command, should_cancel):
        launched_args.append(tuple(command))
        return orig_worker_cls(command, should_cancel)

    monkeypatch.setattr(runtime, '_admit_native_pack', _gated_admit)
    monkeypatch.setattr(inference_client, 'Worker', _recording_worker)

    planes = np.zeros((1, 2, 64, 64), np.float32)
    outcome = {}

    runtime.reset_runtime_state()
    try:
        runtime.refresh_accelerator_pack()
        gen_before = runtime.runtime_state().generation

        def _render():
            try:
                with resource_policy.heavy_job(), runtime.inference_job():
                    outcome['result'] = runtime.logits(planes, model, 'TORCH_CUDA', 1)
                    outcome['worker_args'] = tuple(runtime._WORKER.process.args)
                    outcome['job_pack'] = runtime._JOB_PACK
            except BaseException as exc:  # pragma: no cover - assertion checks absence
                outcome['exc'] = exc

        thread = threading.Thread(target=_render)
        thread.start()
        assert admitted.wait(timeout=5)
        assert runtime._JOB_PACK is None
        active_script[0] = new_script
        runtime.refresh_accelerator_pack()
        assert runtime.runtime_state().generation == gen_before
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        assert 'exc' not in outcome
        np.testing.assert_array_equal(outcome['result'], planes + 2)
        assert launched_args == [(sys.executable, '-I', '-u', str(new_script))]
        assert str(new_script) in outcome['worker_args']
        assert str(old_script) not in outcome['worker_args']
        assert outcome['job_pack'] == runtime._PACK
    finally:
        runtime.reset_runtime_state()
