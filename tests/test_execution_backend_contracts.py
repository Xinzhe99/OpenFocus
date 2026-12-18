"""Execution-backend, streaming-gate, pixel-layout and neural-state contracts.

Locks the single-source-of-truth streaming eligibility gate and every bridge
that consults it, the execution-backend facade (``backend_family_for``,
``inspect_backends``, ``plan_classical_device_route``) including the
``ExecutionRoute`` recorded by a real fusion, the explicit GPU pixel-layout
helpers (``PreparedUpload``/``PreparedDepthUpload``,
``GpuPostChain.ingest_and_capture_base`` reverse-channel coupling), the
neural-state leaf module identity, and the small-image GPU R/B-channel
invariant across direct-RGB TIFF and JPEG sources.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

from core import source_frames as sf
from core._cli.fusion import _stream_fusion_eligible
from core._stream_batch_bridge import try_stream_batch_align_fuse
from core._stream_worker_bridge import try_stream_render_align_fuse
from core.execution_backends import (BACKEND_CLASSICAL_CPU, BACKEND_CLASSICAL_OPENCL, BACKEND_NEURAL,
                                     BackendInventory, ExecutionRoute, backend_family_for, inspect_backends,
                                     plan_classical_device_route)
from core.multi_focus_fusion import MultiFocusFusion
from core.precision import BIT_EXACT, FAST, precision_scope
from core.stream_align_fuse import StreamingEligibility, can_stream_align_and_fuse, check_streaming_eligibility
from core.watch_folder import WatchFolderConfig, _watch_stream_eligible
from fusion_methods import _neural_state, neural_runtime  # runtime first: it binds the _neural_sessions symbols
from fusion_methods import _neural_sessions
from fusion_methods import _openfocus_gpu as ogpu
from fusion_methods._gpu_ingest_helper import PreparedDepthUpload, PreparedUpload
from fusion_methods._openfocus_gpu_post import DeviceEpiloguePlan, GpuPostChain

_STEPS = ('openfocus',)
_OPENFOCUS_ABC = ('openfocus_a', 'openfocus_b', 'openfocus_c')
_CLASSICAL_ALGOS = _OPENFOCUS_ABC + ('guided_filter', 'gfgfgf', 'dct', 'dtcwt')
_MATRIX_SIZE = 260  # just above MultiFocusFusion.BASE_CORRECTION_DOWNSAMPLE_MIN_PIXELS = 65536


class _FakeFrame:
    """Minimal frame descriptor: the eligibility gates read only ``shape``/``dtype``."""

    def __init__(self, shape=(1200, 1200, 3), dtype=np.uint8):
        self.shape = shape
        self.dtype = dtype


def _frames(count=2, **kwargs):
    return [_FakeFrame(**kwargs) for _ in range(count)]


def _stream_kwargs(**overrides):
    kwargs = dict(steps=_STEPS, algorithm='openfocus_a', use_gpu=True, frames=_frames())
    kwargs.update(overrides)
    return kwargs


# ---------------------------------------------------------------------------
# 1. Unified streaming eligibility contract (single source of truth)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('overrides, reason', [
    ({'preview': True}, 'preview'),
    ({'need_fusion': False}, 'no_fusion'),
    ({'roi_rect': (0, 0, 10, 10)}, 'roi'),
    ({'fusion_color': object()}, 'fusion_color'),
    ({'transparent': True}, 'transparent'),
    ({'manual_cleanup': True}, 'sensor_cleanup'),
    ({'auto_defect_repair': True}, 'sensor_cleanup'),
    ({'defect_mask_path': 'x.png'}, 'sensor_cleanup'),
    ({'flat_field_path': 'w.tif'}, 'sensor_cleanup'),
    ({'dust_map': 'd.tif'}, 'sensor_cleanup'),
    ({'exposure_match': True, 'exposure_reference_index': 2}, 'exposure_reference_non_zero'),
    ({'allow_uint16': False, 'frames': _frames(dtype=np.uint16)}, 'uint16_disallowed'),
    ({'steps': ('ecc',)}, 'unsupported_alignment'),
    ({'algorithm': 'stackmffv4'}, 'unsupported_algorithm'),
], ids=['preview', 'no_fusion', 'roi', 'fusion_color', 'transparent', 'manual_cleanup',
        'auto_defect_repair', 'defect_mask_path', 'flat_field_path', 'dust_map',
        'exposure_reference_non_zero', 'uint16_disallowed', 'unsupported_alignment', 'unsupported_algorithm'])
def test_streaming_eligibility_exact_reasons(overrides, reason):
    with precision_scope(FAST):
        result = check_streaming_eligibility(**_stream_kwargs(**overrides))
    assert isinstance(result, StreamingEligibility)
    assert result.eligible is False
    assert not result
    assert result.reason == reason


def test_streaming_eligibility_tiling_flag():
    with precision_scope(FAST):
        result = check_streaming_eligibility(**_stream_kwargs(tiling=True))
    assert not result
    assert result.reason == 'tiling'
    assert result.tiling is True


def test_streaming_eligibility_below_min_pixels():
    small = _frames(count=2, shape=(64, 64, 3))
    with precision_scope(FAST):
        result = check_streaming_eligibility(**_stream_kwargs(frames=small))
    assert not result
    assert result.reason == 'below_min_pixels'


def test_streaming_eligibility_precision_and_gpu_gates(monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    with precision_scope(BIT_EXACT):
        result = check_streaming_eligibility(**_stream_kwargs())
    assert not result
    assert result.reason == 'precision_not_fast'

    with precision_scope(FAST):
        cpu = check_streaming_eligibility(**_stream_kwargs(use_gpu=False))
        assert not cpu
        assert cpu.reason == 'gpu_disabled'

        eligible = check_streaming_eligibility(**_stream_kwargs(use_gpu=True))
    assert eligible is not None
    assert eligible.eligible is True
    assert bool(eligible) is True
    assert eligible.reason == 'ok'


# can_stream_align_and_fuse forwards exactly these keywords, so parity scenarios
# are expressed only through forwarded arguments.
_ELIGIBILITY_SCENARIOS = [
    ('eligible', {}),
    ('ecc_steps', {'steps': ('ecc',)}),
    ('neural_algorithm', {'algorithm': 'stackmffv4'}),
    ('gpu_disabled', {'use_gpu': False}),
    ('tiling', {'tiling': True}),
    ('mask_regions', {'mask_regions': ['mask']}),
    ('img_resize', {'img_resize': (64, 64)}),
    ('reference_frame_non_first', {'reg_params': {'reference_frame': 2}}),
    ('unsupported_interpolation', {'reg_params': {'interpolation': 'nearest'}}),
    ('sort_desc', {'sort_mode': 'desc'}),
    ('base_last', {'base_frame': 'last'}),
    ('save_aligned', {'save_aligned': True}),
    ('small_frames', {'frames': _frames(count=2, shape=(64, 64, 3))}),
    ('too_few_frames', {'frames': _frames(count=1)}),
    ('uint16_allowed', {'frames': _frames(dtype=np.uint16)}),
]


@pytest.mark.parametrize('scenario', _ELIGIBILITY_SCENARIOS, ids=[name for name, _ in _ELIGIBILITY_SCENARIOS])
def test_can_stream_matches_bool_streaming_eligibility(scenario, monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    direct = _stream_kwargs(**scenario[1])
    can_kwargs = {key: direct.get(key) for key in ('steps', 'algorithm', 'use_gpu', 'frames')}
    can_kwargs.update(tiling=direct.get('tiling'), mask_regions=direct.get('mask_regions'),
                      img_resize=direct.get('img_resize'), reg_params=direct.get('reg_params'),
                      sort_mode=direct.get('sort_mode', 'asc'), base_frame=direct.get('base_frame', 'none'),
                      save_aligned=direct.get('save_aligned', False), alignment_roi=direct.get('alignment_roi'),
                      exposure_match=direct.get('exposure_match', True))
    with precision_scope(FAST):
        assert can_stream_align_and_fuse(**can_kwargs) is bool(check_streaming_eligibility(**direct))


def _cli_args(**overrides):
    args = SimpleNamespace(video_source=None, output=None, method='openfocus_a', cpu=False,
                           _registration_parameters={}, base_frame='none', tile_enabled=False,
                           tile_threshold=None, auto_defect_repair=False, defect_mask_path=None,
                           dust_map=None, _fusion_color_plan=None, exposure_match=True)
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_cli_stream_guard_accepts_clean_stack(monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    with precision_scope(FAST):
        assert _stream_fusion_eligible(_cli_args(), _frames(), _STEPS, 'asc', 0) is True


@pytest.mark.parametrize('overrides, reference_index, transparent', [
    ({'auto_defect_repair': True}, 0, False),
    ({'defect_mask_path': 'm.png'}, 0, False),
    ({'dust_map': 'd.tif'}, 0, False),
    ({}, 0, True),
    ({'_fusion_color_plan': object()}, 0, False),
    ({}, 2, False),
], ids=['auto_defect_repair', 'defect_mask_path', 'dust_map', 'transparent', 'fusion_color', 'reference_index'])
def test_cli_stream_guard_rejects(overrides, reference_index, transparent):
    with precision_scope(FAST):
        result = _stream_fusion_eligible(_cli_args(**overrides), _frames(), _STEPS, 'asc',
                                         reference_index, transparent=transparent)
    assert result is False


def _watch_config(**overrides):
    kwargs = dict(fusion_method='openfocus_a', use_gpu=True, registration_parameters={}, sort_mode='asc',
                  base_frame='none', tile_enabled=False, tile_threshold=2048, auto_defect_repair=False,
                  defect_mask_path='', exposure_match=True, exposure_reference_index=None)
    kwargs.update(overrides)
    return WatchFolderConfig('watch', 'out', **kwargs)


def test_watch_stream_guard_accepts_clean_stack(monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    with precision_scope(FAST):
        assert _watch_stream_eligible(_watch_config(), _frames(), _STEPS) is True


@pytest.mark.parametrize('overrides', [
    {'auto_defect_repair': True},
    {'defect_mask_path': 'm.png'},
    {'exposure_reference_index': 2},
], ids=['auto_defect_repair', 'defect_mask_path', 'exposure_reference_index'])
def test_watch_stream_guard_rejects(overrides):
    with precision_scope(FAST):
        assert _watch_stream_eligible(_watch_config(**overrides), _frames(), _STEPS) is False


class _BatchWorker:
    def __init__(self, **overrides):
        self.exposure_match = True
        self.exposure_reference_index = None
        self.use_gpu = True
        self.thread_count = 1
        self.is_cancelled = False
        self.registration_parameters = {}
        for key, value in overrides.items():
            setattr(self, key, value)

    def _resolve_tile_kwargs(self, method):
        return {'tile_enabled': False, 'tile_threshold': None}

    def _build_fusion(self, method, parameters, **kwargs):
        return SimpleNamespace(algorithm=method, parameters=parameters)

    def _log_batch_fusion(self, fusion, frames, **kwargs):
        pass


def _batch_settings(**overrides):
    settings = {'save_aligned': False, 'defect_mask_path': None, 'flat_field_path': None,
                'auto_defect_repair': False, 'fusion_params': None}
    settings.update(overrides)
    return settings


_BATCH_RUNTIME = {'sort_mode': 'asc', 'base_frame': 'none'}


def test_batch_stream_bridge_streaming_path_when_eligible(monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    sentinel = object()
    monkeypatch.setattr('core._stream_batch_bridge.stream_align_and_fuse',
                        lambda frames, **kwargs: (sentinel, {'plan': 1}))
    with precision_scope(FAST):
        result = try_stream_batch_align_fuse(_BatchWorker(), _frames(), 'openfocus_a',
                                             _batch_settings(), _BATCH_RUNTIME, steps=_STEPS)
    assert result == (sentinel, False)


@pytest.mark.parametrize('method, steps, settings, worker, frames', [
    ('none', _STEPS, None, None, 'u8'),
    ('openfocus_a', (), None, None, 'u8'),
    ('openfocus_a', _STEPS, {'auto_defect_repair': True}, None, 'u8'),
    ('openfocus_a', _STEPS, {'defect_mask_path': 'm.png'}, None, 'u8'),
    ('openfocus_a', _STEPS, {'flat_field_path': 'f.tif'}, None, 'u8'),
    ('openfocus_a', _STEPS, None, {'exposure_reference_index': 2}, 'u8'),
    ('openfocus_a', _STEPS, None, None, 'u16'),
], ids=['method_none', 'no_steps', 'auto_defect_repair', 'defect_mask_path', 'flat_field_path',
        'exposure_reference_index', 'uint16_frames'])
def test_batch_stream_bridge_rejects(method, steps, settings, worker, frames):
    with precision_scope(FAST):
        result = try_stream_batch_align_fuse(
            _BatchWorker(**(worker or {})), _frames(dtype=np.uint16 if frames == 'u16' else np.uint8),
            method, _batch_settings(**(settings or {})), _BATCH_RUNTIME, steps=steps)
    assert result is None


def _render_worker(**overrides):
    cache_calls = []
    worker = SimpleNamespace(preview=False, need_fusion=True, algorithm='openfocus_a', raw_images=_frames(),
                             alignment=_STEPS, use_gpu=True, registration_parameters={}, sort_mode='asc',
                             base_frame='none', roi_rect=None, auto_defect_repair=False, defect_mask_path=None,
                             flat_field_path=None, fusion_masks=None, fusion_color=None, exposure_match=True,
                             exposure_match_rgb=False, exposure_reference_index=None, _reverse_registration=False,
                             alignment_roi=None, alignment_report=None)
    worker._tile_kwargs = lambda algorithm: {'tile_enabled': False, 'tile_threshold': None}
    worker._load_cached_alignment = lambda: cache_calls.append(1) or {'plan': True}
    worker.cache_calls = cache_calls
    for key, value in overrides.items():
        setattr(worker, key, value)
    return worker


@pytest.mark.parametrize('overrides', [
    {'preview': True},
    {'need_fusion': False},
    {'algorithm': 'none'},
    {'auto_defect_repair': True},
    {'defect_mask_path': 'm.png'},
    {'exposure_match_rgb': True},
    {'exposure_reference_index': 1},
], ids=['preview', 'need_fusion', 'algorithm_none', 'auto_defect_repair', 'defect_mask_path',
        'exposure_match_rgb', 'exposure_reference_index'])
def test_render_stream_bridge_rejects(overrides):
    worker = _render_worker(**overrides)
    with precision_scope(FAST):
        assert try_stream_render_align_fuse(worker, manual_cleanup=False) is None
    assert worker.cache_calls == []  # the eligibility gate rejected before the classic-path handoff


def test_render_stream_bridge_admits_clean_stack(monkeypatch):
    monkeypatch.setattr('core.multi_focus_fusion.ensure_openfocus_gpu_available', lambda: True)
    worker = _render_worker()
    with precision_scope(FAST):
        # Eligible: the bridge proceeds past the gate and stops at the cached-alignment hit.
        assert try_stream_render_align_fuse(worker, manual_cleanup=False) is None
    assert worker.cache_calls == [1]


# ---------------------------------------------------------------------------
# 2. Execution backend facade & ExecutionRoute contract
# ---------------------------------------------------------------------------

def test_backend_family_for_routes_neural_and_classical():
    assert backend_family_for('stackmffv4', use_gpu=True) == BACKEND_NEURAL
    assert backend_family_for('stackmffv4', use_gpu=False) == BACKEND_NEURAL
    for algorithm in ('openfocus_a', 'guided_filter', 'dct', 'dtcwt'):
        assert backend_family_for(algorithm, use_gpu=True) == BACKEND_CLASSICAL_OPENCL
        assert backend_family_for(algorithm, use_gpu=False) == BACKEND_CLASSICAL_CPU


def test_inspect_backends_does_not_probe_or_import_torch():
    torch_loaded_before = 'torch' in sys.modules
    inventory = inspect_backends(probe_opencl=False, probe_neural=False)
    assert isinstance(inventory, BackendInventory)
    assert inventory.opencl_available is None  # unprobed stays None, not False
    assert inventory.opencl_device == ''
    assert isinstance(inventory.native_cpp_available, bool)
    reported = inventory.to_dict()
    assert set(reported) == {'native_cpp', 'opencl_available', 'opencl_device',
                             'neural_device', 'neural_providers', 'torch_kind'}
    assert reported['opencl_available'] is None
    assert ('torch' in sys.modules) == torch_loaded_before


def _plan_route(**overrides):
    kwargs = dict(algorithm='openfocus_a', use_gpu=True, tiling=False, mask_regions=None, img_resize=None,
                  height=_MATRIX_SIZE, width=_MATRIX_SIZE, min_pixels=65536, count=3, base_frame='none',
                  base_sigma=32.0, base_scale=8, sharpen_strength=0, source_all_uint8=True, input_source=(),
                  exposure_gains=None, exposure_match=False, exposure_match_rgb=False, reuse_only=False,
                  streaming_ingest=None, ensure_gpu_available=lambda: True)
    kwargs.update(overrides)
    return plan_classical_device_route(**kwargs)


@pytest.mark.parametrize('overrides, reason', [
    ({'use_gpu': False}, 'gpu_disabled'),
    ({'tiling': True}, 'tiling'),
    ({'mask_regions': ['mask']}, 'mask_regions'),
    ({'img_resize': (64, 64)}, 'img_resize'),
    ({'height': 64, 'width': 64}, 'small_frame'),
], ids=['gpu_disabled', 'tiling', 'mask_regions', 'img_resize', 'small_frame'])
def test_plan_classical_device_route_fallback_reasons(overrides, reason):
    with precision_scope(FAST):
        device_ingest, epilogue, route = _plan_route(**overrides)
    assert isinstance(route, ExecutionRoute)
    assert route.device_fallback_reason == reason
    assert device_ingest is None and epilogue is None
    assert route.ingest_mode == 'host_baked'
    assert route.epilogue_mode == 'host'
    assert route.backend_family == backend_family_for('openfocus_a', use_gpu=overrides.get('use_gpu', True))


def test_plan_classical_device_route_gpu_unavailable():
    with precision_scope(FAST):
        device_ingest, epilogue, route = _plan_route(ensure_gpu_available=lambda: False)
    assert route.device_fallback_reason == 'gpu_unavailable'
    assert device_ingest is None and epilogue is None
    assert route.ingest_mode == 'host_baked'
    assert route.epilogue_mode == 'host'


def test_plan_classical_device_route_precision_not_fast():
    with precision_scope(BIT_EXACT):
        device_ingest, epilogue, route = _plan_route()
    assert route.device_fallback_reason == 'precision_not_fast'
    assert route.precision == BIT_EXACT
    assert device_ingest is None and epilogue is None
    assert route.ingest_mode == 'host_baked'
    assert route.epilogue_mode == 'host'


def test_plan_classical_device_route_streaming_passthrough():
    ingest_stub = SimpleNamespace(chain=object(), passthrough=True, interpolation='lanczos',
                                  handles_exposure=False, is_streaming=True)
    with precision_scope(FAST):
        device_ingest, epilogue, route = _plan_route(streaming_ingest=ingest_stub)
    assert device_ingest is ingest_stub
    assert route.device_fallback_reason == ''
    assert route.streaming_align is True
    assert route.ingest_mode == 'streaming_passthrough'
    assert route.epilogue_mode == 'device'
    assert route.precision == FAST
    assert isinstance(epilogue, DeviceEpiloguePlan)
    assert epilogue.chain is ingest_stub.chain
    assert epilogue.base_frame_index is None  # base_frame='none'


def test_openfocus_cpu_fusion_records_host_baked_route():
    rng = np.random.default_rng(5)
    frames = [rng.integers(0, 256, (64, 64, 3), dtype=np.uint8) for _ in range(3)]
    fusion = MultiFocusFusion(algorithm='openfocus_a', use_gpu=False, tile_enabled=False, exposure_match=False)
    result = fusion.fuse(frames)
    route = fusion.last_route
    assert isinstance(route, ExecutionRoute)
    assert route.algorithm == 'openfocus_a'
    assert route.backend_family == BACKEND_CLASSICAL_CPU
    assert route.device_fallback_reason == 'gpu_disabled'
    assert route.ingest_mode == 'host_baked'
    assert route.exposure_mode == 'none'
    assert route.epilogue_mode == 'host'
    assert route.tiling is False
    assert result.shape == (64, 64, 3)


# ---------------------------------------------------------------------------
# 3. Explicit GPU pixel layout & neural-state leaf contract
# ---------------------------------------------------------------------------

def test_prepared_upload_unpacks_like_a_plain_tuple():
    image = np.zeros((4, 5, 3), np.uint8)
    for bgr_rev, expected in ((0, False), (1, True)):
        prepared = PreparedUpload(image, 3, 'u8', bgr_rev)
        host_src, channels, kind, rev = prepared
        assert len(prepared) == 4
        assert tuple(prepared) == (image, 3, 'u8', bgr_rev)
        assert (host_src, channels, kind, rev) == (image, 3, 'u8', bgr_rev)
        assert prepared.is_reversed_rgb is expected


def test_prepared_depth_upload_unpacks_like_a_plain_tuple():
    image = np.zeros((4, 5, 3), np.uint8)
    prepared = PreparedDepthUpload('raw_rev', image, 3, True)
    tag, host_buf, channels, is_u8 = prepared
    assert len(prepared) == 4
    assert tuple(prepared) == ('raw_rev', image, 3, True)
    assert (tag, host_buf, channels, is_u8) == ('raw_rev', image, 3, True)
    assert prepared.is_reversed_rgb is True
    assert PreparedDepthUpload(True, image, 3, False).is_reversed_rgb is False


class _ChainRecorder:
    """Stub stand-in for ``GpuPostChain`` device calls made by ``ingest_and_capture_base``."""

    def __init__(self):
        self.uploads = 0
        self.ingest_calls = []
        self.downsample_calls = []

    def note_frame_upload(self):
        self.uploads += 1

    def ingest_to_device_buffer(self, queue, src_dev_buf, dst_dev_buf, **kwargs):
        self.ingest_calls.append({'queue': queue, 'src': src_dev_buf, 'dst': dst_dev_buf, **kwargs})
        return 'ingest-event'

    def downsample_base_on_device(self, queue, frame_dev_buf, base_small_dev_buf, height, width, channels, **kwargs):
        self.downsample_calls.append({'queue': queue, 'frame': frame_dev_buf, 'base': base_small_dev_buf,
                                      'height': height, 'width': width, 'channels': channels, **kwargs})
        return 'downsample-event'


@pytest.mark.parametrize('reverse_rgb', [True, False], ids=['reverse_rgb', 'forward_rgb'])
def test_ingest_and_capture_base_couples_one_reverse_flag(reverse_rgb):
    recorder = _ChainRecorder()
    queue, src, dst, base = object(), object(), object(), object()
    event = GpuPostChain.ingest_and_capture_base(
        recorder, queue, src, dst, src_shape=(16, 16, 3), dst_shape=(16, 16), src_dtype=np.uint8,
        matrix=np.eye(3, dtype=np.float32), gain=(1.0, 1.1, 0.9), interpolation='lanczos',
        reverse_rgb=reverse_rgb, wait_for=None, base_small_dev_buf=base, base_scale=8,
        base_value_scale=255.0,
    )
    assert event == 'ingest-event'
    assert recorder.uploads == 1
    assert len(recorder.ingest_calls) == 1
    ingest = recorder.ingest_calls[0]
    assert ingest['reverse_gain'] is reverse_rgb
    assert ingest['src'] is src and ingest['dst'] is dst
    assert len(recorder.downsample_calls) == 1
    downsample = recorder.downsample_calls[0]
    assert downsample['reverse'] is reverse_rgb  # same rev flag as the ingest, never a second opinion
    assert downsample['base'] is base
    assert (downsample['height'], downsample['width'], downsample['channels']) == (16, 16, 3)
    assert downsample['scale'] == 8
    assert downsample['value_scale'] == 255.0


def test_ingest_and_capture_base_skips_downsample_without_base_buffer():
    recorder = _ChainRecorder()
    event = GpuPostChain.ingest_and_capture_base(
        recorder, object(), object(), object(), src_shape=(16, 16, 3), dst_shape=(16, 16),
        src_dtype=np.uint8, matrix=np.eye(3, dtype=np.float32), reverse_rgb=True,
    )
    assert event == 'ingest-event'
    assert recorder.uploads == 1
    assert len(recorder.ingest_calls) == 1
    assert recorder.ingest_calls[0]['reverse_gain'] is True
    assert recorder.downsample_calls == []


def test_neural_state_module_is_a_shared_pure_leaf():
    assert _neural_state._STATE is neural_runtime._STATE
    assert _neural_state._STATE is _neural_sessions._STATE
    assert neural_runtime._STATE is _neural_sessions._STATE
    assert _neural_state._LOCK is neural_runtime._LOCK
    assert _neural_state._LOCK is _neural_sessions._LOCK
    assert neural_runtime.RuntimeState is _neural_state.RuntimeState
    assert isinstance(_neural_state._STATE, _neural_state.RuntimeState)
    tree = ast.parse(Path(_neural_state.__file__).read_text(encoding='utf-8'))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or '']
        else:
            continue
        for module in modules:
            assert module.rsplit('.', 1)[-1] not in ('neural_runtime', '_neural_sessions'), module


# ---------------------------------------------------------------------------
# 4. Small-image GPU cross-shortcut pixel invariant matrix
# ---------------------------------------------------------------------------

def _focus_stack_planes():
    """Three 260x260 red-dominant planes (R=210, G=70, B=30) with sharp texture."""
    rng = np.random.default_rng(31)
    size = _MATRIX_SIZE
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
    planes = []
    for frame_index in range(3):
        rgb = np.empty((size, size, 3), np.uint8)
        for channel, base_value in enumerate((210, 70, 30)):
            checker = ((xx + yy + 2 * frame_index + channel) % 4 < 2)
            texture = np.where(checker, 40, -40) + rng.integers(0, 24, (size, size)) - 12
            rgb[..., channel] = np.clip(base_value + texture, 0, 255).astype(np.uint8)
        planes.append(rgb)
    return planes


def _write_and_scan_frames(tmp_path, source_format):
    paths = []
    for index, rgb in enumerate(_focus_stack_planes()):
        if source_format == 'jpeg_u8':
            path = tmp_path / f'stack_{index}.jpg'
            assert cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            path = tmp_path / f'stack_{index}.tif'
            pixels = rgb if source_format == 'tiff_u8' else rgb.astype(np.uint16) * 257
            tifffile.imwrite(str(path), np.ascontiguousarray(pixels), photometric='rgb')
        paths.append(str(path))
    frames = [sf.scan_source(path, header_only=True)[0] for path in paths]
    assert all(frame.shape[:2] == (_MATRIX_SIZE, _MATRIX_SIZE) for frame in frames)
    if source_format != 'jpeg_u8':
        # Uncompressed direct-RGB TIFF: the header scan must arm the mmap fast path.
        assert all(frame._direct_tiff_hint is not None or frame._rgb_tiff_offset is not None for frame in frames)
    return frames


def _mean_channels_0_255(result):
    arr = np.asarray(result)
    assert arr.dtype in (np.uint8, np.uint16, np.float32)
    assert np.isfinite(arr.astype(np.float64)).all()
    if arr.dtype == np.uint16:
        return arr.astype(np.float64) / 257.0
    arr = arr.astype(np.float64)
    return arr * 255.0 if arr.max() <= 1.0 else arr


def _matrix_cases():
    for source_format in ('tiff_u8', 'tiff_u16', 'jpeg_u8'):
        for algorithm in _CLASSICAL_ALGOS:
            bases = ('none', 'first') if algorithm in _OPENFOCUS_ABC else ('none',)
            for base_frame in bases:
                for exposure_mode in ('none', 'scalar', 'rgb'):
                    yield pytest.param(algorithm, base_frame, exposure_mode, source_format,
                                       id=f'{source_format}-{algorithm}-base-{base_frame}-exp-{exposure_mode}')


@pytest.mark.skipif(not ogpu.gpu_available(), reason='OpenCL GPU unavailable')
@pytest.mark.parametrize('algorithm, base_frame, exposure_mode, source_format', list(_matrix_cases()))
def test_small_image_gpu_pixel_invariant_matrix(algorithm, base_frame, exposure_mode, source_format, tmp_path):
    frames = _write_and_scan_frames(tmp_path, source_format)
    fusion = MultiFocusFusion(algorithm=algorithm, use_gpu=True, tile_enabled=False, base_frame=base_frame,
                              exposure_match=exposure_mode != 'none', exposure_match_rgb=exposure_mode == 'rgb')
    with precision_scope(FAST):
        result = fusion.fuse(frames)
    route = fusion.last_route
    assert route is not None
    assert route.backend_family == BACKEND_CLASSICAL_OPENCL
    assert route.device_fallback_reason == ''
    assert np.asarray(result).shape == (_MATRIX_SIZE, _MATRIX_SIZE, 3)
    channels = _mean_channels_0_255(result)
    mean_r, mean_b = float(channels[..., 2].mean()), float(channels[..., 0].mean())
    assert mean_r - mean_b > 100.0, f'{algorithm}/{source_format}/{exposure_mode}: R={mean_r:.1f} B={mean_b:.1f}'