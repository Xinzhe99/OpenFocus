"""Memory admission and device fallback for neural inference."""
import numpy as np
import pytest

from core import resource_policy
from fusion_methods import neural_runtime
from fusion_methods import stackmff_v1 as v1, stackmff_v2 as v2, stackmffv3 as v3

GiB = 1024 ** 3


def _snapshot(kind='CPU', free_vram=0, total_vram=0, available_ram=8 * GiB,
              commit_headroom=None):
    return resource_policy.ResourceSnapshot(
        available_ram=available_ram, total_ram=16 * GiB,
        physical_cores=4, logical_cpus=4, device_kind=kind,
        free_vram=free_vram, total_vram=total_vram, commit_headroom=commit_headroom)


def _frames():
    return [np.full((8, 8, 3), value, np.uint8) for value in (10, 90, 170)]


@pytest.mark.parametrize('adapter', [v1, v2, v3])
@pytest.mark.parametrize('device', ['CPU', 'DIRECTML', 'COREML', 'TORCH_MPS'])
def test_all_adapters_admit_host_memory_before_session(monkeypatch, adapter, device):
    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda _: device)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'CPU')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ())
    if adapter is v3:
        monkeypatch.setattr(v3, '_resolve_device', lambda _: device)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: _snapshot())
    _, actual_device, plan = adapter._prepare_inference(
        _frames(), 'model.onnx', device != 'CPU', thread_count=2)
    assert actual_device == device
    assert plan.native_threads <= 2
    assert plan.ram_budget > 0

    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: _snapshot(available_ram=1024))
    with pytest.raises(resource_policy.ResourceLimitError):
        adapter._prepare_inference(_frames(), 'model.onnx', device != 'CPU')

    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: _snapshot(commit_headroom=1024))
    with pytest.raises(resource_policy.ResourceLimitError):
        adapter._prepare_inference(_frames(), 'model.onnx', device != 'CPU')


@pytest.mark.parametrize('kind', ['DIRECTML', 'CUDA', 'ROCM', 'XPU'])
@pytest.mark.parametrize('free,total', [(0, 0), (GiB // 2, 8 * GiB)])
def test_insufficient_or_unknown_device_memory_falls_back_before_inference(
        monkeypatch, kind, free, total):
    if kind not in neural_runtime._PROVIDER:
        pytest.skip(f'{kind} ONNX provider is not supported by this runtime')
    devices = []

    class Session:
        def run(self, _outputs, inputs):
            return [np.zeros_like(inputs['input'])]

    monkeypatch.setattr(neural_runtime, '_session',
                        lambda path, shape, device, threads: devices.append(device) or Session())
    monkeypatch.setattr(neural_runtime, '_DEVICE', kind)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', (neural_runtime._PROVIDER[kind],))
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: _snapshot(kind, free, total))
    neural_runtime.start_inference_job()
    planes = np.zeros((1, 3, 64, 64), np.float32)
    result = neural_runtime.logits(planes, 'model.onnx', kind, 1)
    assert result.shape == planes.shape
    assert devices == ['CPU']
    assert neural_runtime.actual_device() == 'CPU'
    assert neural_runtime.cached_device() == kind
    neural_runtime.start_inference_job()


def test_directml_with_sufficient_budget_uses_device(monkeypatch):
    devices = []

    class Session:
        actual_device = 'DIRECTML'
        def run(self, _outputs, inputs):
            return [np.zeros_like(inputs['input'])]

    monkeypatch.setattr(neural_runtime, '_session',
                        lambda path, shape, device, threads: devices.append(device) or Session())
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: _snapshot('DIRECTML', 8 * GiB, 8 * GiB))
    neural_runtime.start_inference_job()
    neural_runtime.logits(np.zeros((1, 3, 64, 64), np.float32), 'model.onnx', 'DIRECTML', 1)
    assert devices == ['DIRECTML']
    assert neural_runtime.actual_device() == 'DIRECTML'
    neural_runtime.start_inference_job()


def test_coreml_shared_memory_requires_host_admission(monkeypatch):
    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda _: 'COREML')
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda *a, **k: _snapshot('COREML', available_ram=1024))
    with pytest.raises(resource_policy.ResourceLimitError):
        v2._prepare_inference(_frames(), 'model.onnx', True)


@pytest.mark.parametrize('fallback', ['COREML', 'CPU'])
def test_mps_host_charge_in_planners_and_preflight(monkeypatch, fallback):
    from core.render_preflight import estimate_render_memory
    from fusion_methods.neural_common import attention_inference_bytes

    device = 'TORCH_MPS'
    model = 'model.onnx'
    frames = [np.zeros((64, 64, 3), np.uint8)] * 3
    shape = (3, 64, 64, 3)
    estimate_inference = neural_runtime.estimate_inference_bytes
    startup = neural_runtime.native_startup_bytes(device)
    whole, vram = attention_inference_bytes(*shape, device)
    coreml, _ = attention_inference_bytes(*shape, 'COREML')
    workspace_delta = estimate_inference(3, 64, 64, device) - estimate_inference(3, 64, 64, 'COREML')
    assert whole == coreml + workspace_delta + startup and vram == 0
    tile_args = (*shape, 64)
    tile, _ = resource_policy.neural_tile_bytes(*tile_args, device, estimate_inference)
    coreml_tile, _ = resource_policy.neural_tile_bytes(*tile_args, 'COREML', estimate_inference)
    assert tile == coreml_tile + workspace_delta + startup

    monkeypatch.setattr(neural_runtime, 'resolve_device', lambda _: device)
    monkeypatch.setattr(neural_runtime, 'cached_device', lambda: device)
    monkeypatch.setattr(neural_runtime, '_DEVICE', fallback)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS',
                        ('CoreMLExecutionProvider',) if fallback == 'COREML' else ())
    monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda _: pytest.fail('MPS queried VRAM'))
    headroom = whole
    monkeypatch.setattr(resource_policy, 'probe_resources',
                        lambda kind='CPU': _snapshot(kind, commit_headroom=headroom))
    with neural_runtime.inference_job():
        _, selected, plan = v1._prepare_inference(frames, model, True)
        assert selected == device and plan.vram_budget == 0
        preflight = estimate_render_memory(frames, 'stackmff', {})
        assert preflight.device == device and preflight.vram_required == 0

        headroom = tile
        block, plan = resource_policy.plan_neural_tiles(*tile_args, device, estimate_inference)
        assert block == 64 and plan.device_kind == device
        assert plan.required_ram == tile and plan.required_vram == 0
        headroom -= 1
        _, plan = resource_policy.plan_neural_tiles(*tile_args, device, estimate_inference)
        assert plan.device_kind == fallback

        headroom = whole - 1
        _, selected, _ = v1._prepare_inference(frames, model, True)
        assert selected == fallback
        preflight = estimate_render_memory(frames, 'stackmff', {})
        assert preflight.device == fallback and preflight.vram_required == 0
        assert preflight.accelerator == device and not preflight.ram_short
    neural_runtime.start_inference_job()


def test_mps_live_and_frozen_ram_limits_count_worker_once(monkeypatch):
    device = 'TORCH_MPS'
    shape = (3, 64, 64)
    inference = neural_runtime.estimate_inference_bytes(*shape, device) + int(np.prod(shape)) * 4
    startup = neural_runtime.native_startup_bytes(device)
    headroom = inference + startup
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: _snapshot(commit_headroom=headroom))
    monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda _: pytest.fail('MPS queried VRAM'))
    with neural_runtime.inference_job():
        plan = resource_policy.ExecutionPlan(ram_budget=headroom, device_kind=device)
        neural_runtime.apply_inference_budget(plan)
        assert neural_runtime._memory_refusal('model', shape, device, 1) is None
        headroom = inference
        assert 'Host memory budget' in neural_runtime._memory_refusal('model', shape, device, 1)
        with monkeypatch.context() as m:
            m.setattr(neural_runtime, '_WORKER', object())
            assert neural_runtime._memory_refusal('model', shape, device, 1) is None
            neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(
                ram_budget=inference + startup - 1, device_kind=device))
            assert 'Host memory plan budget' in neural_runtime._memory_refusal('model', shape, device, 1)
    neural_runtime.start_inference_job()


@pytest.mark.parametrize('device', ['TORCH_CUDA', 'TORCH_MPS'])
def test_deep_tile_planner_admits_native_attention_with_its_bounded_workspace(monkeypatch, device):
    from core.models.attention_workspace import released_attention_workspace_bytes

    estimate = neural_runtime.estimate_inference_bytes
    tile_args = (500, 4320, 7680, 3, 128)
    host, vram = resource_policy.neural_tile_bytes(*tile_args, device, estimate)
    assert released_attention_workspace_bytes(500, 128, 128) == 64 * 1024**2
    assert vram < 4 * GiB and estimate(500, 128, 128, 'CUDA') > vram
    monkeypatch.setattr(resource_policy, 'vram_budget', lambda _: vram)
    snapshot = _snapshot(device, free_vram=4 * GiB, total_vram=4 * GiB, commit_headroom=host)
    block, plan = resource_policy.plan_neural_tiles(*tile_args, device, estimate, snapshot=snapshot)
    assert block == 128 and plan.device_kind == device
    assert plan.required_ram == host
    assert plan.required_vram == (vram if device == 'TORCH_CUDA' else 0)


def test_deep_tile_plan_prefers_larger_native_cuda_fit(monkeypatch):
    args = (500, 4320, 7680, 3, 128)
    estimate = neural_runtime.estimate_inference_bytes
    monkeypatch.setattr(neural_runtime, '_JOB_PACK', (('TENSORRT', 'TORCH_CUDA'), (), 'NVIDIA'))
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'CPU')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ())
    vram = resource_policy.neural_tile_bytes(*args, 'TORCH_CUDA', estimate)[1]
    device = 'TENSORRT'
    snapshot = _snapshot(device, free_vram=8 * GiB, total_vram=8 * GiB,
                         available_ram=16 * GiB)
    monkeypatch.setattr(resource_policy, 'vram_budget', lambda _: vram)
    block, plan = resource_policy.plan_neural_tiles(*args, device, estimate, snapshot=snapshot)
    assert (block, plan.device_kind) == (128, 'TORCH_CUDA')

    vram = resource_policy.neural_tile_bytes(*args, 'TENSORRT', estimate)[1]
    block, plan = resource_policy.plan_neural_tiles(*args, device, estimate, snapshot=snapshot)
    assert (block, plan.device_kind) == (128, 'TENSORRT')


def test_v4_cpu_tile_fits_measured_deep_stack_envelope():
    snapshot = _snapshot(available_ram=14 * GiB, commit_headroom=12 * GiB)
    block, plan = resource_policy.plan_neural_tiles(
        52, 3908, 5216, 3, 1024, 'CPU', neural_runtime.estimate_linear_inference_bytes,
        streamed_crops=True, snapshot=snapshot, user_threads=2)

    assert 512 <= block <= 576
    # The observed 1536px case approached 605 bytes per layer and padded pixel.
    assert 605 * 52 * block**2 < plan.required_ram <= 12 * GiB
    assert plan.native_threads == 2


def test_v4_directml_shrinks_a_subthreshold_stack_before_cpu_fallback(monkeypatch):
    from core.algorithm_adapters import stackmffv4_needs_tiles
    from core.render_preflight import estimate_render_memory

    frame = np.zeros((512, 512, 3), np.uint8)
    frames = [frame] * 8
    snapshot = _snapshot('DIRECTML', free_vram=2 * GiB, total_vram=8 * GiB)
    monkeypatch.setattr(neural_runtime, 'cached_device', lambda: 'DIRECTML')
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: snapshot)
    monkeypatch.setattr(resource_policy, 'vram_budget', lambda _: 2 * GiB)

    assert stackmffv4_needs_tiles(frames, 2048, device='DIRECTML')
    estimate = estimate_render_memory(frames, 'stackmffv4', {}, tile_block=1024, tile_threshold=2048)
    assert estimate.device == 'DIRECTML'
    assert estimate.tile == 448
    assert estimate.vram_required > estimate.fusion_ram
    assert estimate.vram_required <= 2 * GiB


def test_v4_cuda_plans_a_full_tile_under_the_live_device_budget(monkeypatch):
    from core.render_preflight import estimate_render_memory
    from utils.weights import weights_path

    device = 'TORCH_CUDA'
    snapshot = _snapshot(device, free_vram=2 * GiB, total_vram=8 * GiB)
    monkeypatch.setattr(neural_runtime, '_PACK', (('TENSORRT', device), (), 'NVIDIA'))
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_: snapshot)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: snapshot)
    monkeypatch.setattr(resource_policy, 'vram_budget', lambda _: 1600 << 20)
    shape = (13, 1024, 1024)
    frames = [np.zeros(shape[1:] + (3,), np.uint8)] * shape[0]
    model = weights_path('stackmff_v4_flash.onnx')

    with neural_runtime.inference_job():
        estimate = estimate_render_memory(frames, 'stackmffv4', {}, tile_block=1024, tile_threshold=512)
        assert (estimate.device, estimate.tile) == (device, 1024)
        assert neural_runtime._memory_refusal(model, shape, device, 1) is None
        plan = resource_policy.ExecutionPlan(ram_budget=8 * GiB, device_kind=device,
                                             vram_budget=estimate.vram_required - 1)
        neural_runtime.apply_inference_budget(plan)
        assert 'GPU memory plan budget' in neural_runtime._memory_refusal(model, shape, device, 1)


def test_v4_fallback_uses_the_directml_memory_budget(monkeypatch):
    from fusion_methods.inference_client import WorkerError
    from utils.weights import weights_path

    model = weights_path('stackmff_v4_flash.onnx')
    planes = np.zeros((1, 13, 64, 64), np.float32)
    monkeypatch.setattr(neural_runtime, '_DEVICE', 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
    monkeypatch.setattr(resource_policy, 'probe_memory', _snapshot)
    monkeypatch.setattr(neural_runtime, '_vram_snapshot', lambda kind: _snapshot(kind, 4 * GiB, 8 * GiB))

    def reject_cuda(*_):
        raise WorkerError('CUDA operation unavailable')

    monkeypatch.setattr(neural_runtime, '_run_native', reject_cuda)
    monkeypatch.setattr(neural_runtime, '_run_ort', lambda planes, _path, kind, *_: (planes, kind))
    with neural_runtime.inference_job():
        neural_runtime.apply_inference_budget(resource_policy.ExecutionPlan(
            ram_budget=GiB, vram_budget=80 << 20, device_kind='TORCH_CUDA'))
        neural_runtime.logits(planes, model, 'TORCH_CUDA', 1)
        assert neural_runtime.actual_device() == 'DIRECTML'
        assert 'CUDA operation unavailable' in neural_runtime.device_diagnostics()['fallback_reasons'][0]


def test_v4_native_preference_depends_on_graph_contents(monkeypatch, tmp_path):
    from shutil import copyfile
    from utils.weights import weights_path

    monkeypatch.setattr(neural_runtime, '_PACK', (('TENSORRT', 'TORCH_CUDA'), (), 'NVIDIA'))
    renamed = copyfile(weights_path('stackmff_v4_flash.onnx'), tmp_path / 'renamed.onnx')
    assert neural_runtime.resolve_job_device(True, linear_layers=True, model_path=renamed) == 'TORCH_CUDA'
    replacement = copyfile(weights_path('stackmff_v3_final.onnx'), tmp_path / 'stackmff_v4_flash.onnx')
    assert neural_runtime.resolve_job_device(True, linear_layers=True, model_path=replacement) == 'TENSORRT'


@pytest.mark.parametrize('renamed', [False, True])
def test_v4_cpu_memory_drop_retries_before_onnx_session(monkeypatch, tmp_path, renamed):
    from shutil import copyfile
    from locales import trans
    from utils.weights import weights_path

    monkeypatch.setattr(trans, 'current_lang', 'en')

    path = weights_path('stackmff_v4_flash.onnx')
    if renamed:
        path = copyfile(path, tmp_path / 'imported.onnx')
    shape = (1, 3, 128, 128)
    source = np.zeros(shape, np.float32)
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda: _snapshot(commit_headroom=20 << 20))
    monkeypatch.setattr(neural_runtime, '_run_ort', lambda *_: pytest.fail('admitted unsafe inference'))
    with neural_runtime.inference_job():
        with pytest.raises(resource_policy.ResourceLimitError, match='Insufficient memory'):
            neural_runtime.logits(source, path, 'CPU', 2)
        plan = resource_policy.ExecutionPlan(ram_budget=GiB, device_kind='CPU')
        neural_runtime.apply_inference_budget(plan, retry_block=64)
        with pytest.raises(neural_runtime.NeuralTileMemoryError) as retry:
            neural_runtime.logits(source, path, 'CPU', 2)
        assert retry.value.block_size == 64
