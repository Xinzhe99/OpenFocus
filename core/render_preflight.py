"""Point-in-time render estimates from the descriptors already on hand."""
from dataclasses import dataclass, replace

from constants import REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_THRESHOLD
from core import resource_policy as policy
from core.algorithms import alignment_steps, get_fusion, resolve_fusion_parameters, resolve_runner
from core.source_frames import PREVIEW_EDGE, SOURCE_CACHE, ProcessedFrame, SourceFrame, frame_resolution_bytes, frame_source_cache_bytes

@dataclass(frozen=True)
class RenderMemoryEstimate:
    algorithm: str
    frames: int
    height: int
    width: int
    snapshot: policy.ResourceSnapshot
    source_ram: int
    registration_ram: int = 0
    fusion_ram: int = 0
    whole_ram: int = 0
    tile: int = 0
    tiling_supported: bool = False
    device: str | None = None
    accelerator: str | None = None
    vram_required: int = 0

    @property
    def ram_short(self):
        return (self.snapshot.ram_known
                and max(self.source_ram, self.registration_ram, self.fusion_ram) > policy.ram_ceiling(self.snapshot))

    @property
    def gpu_fallback(self):
        return self.accelerator is not None and self.device == 'CPU'

def _preview_geometry(frame):
    from core.workers import PREVIEW_MIN_SIDE, PREVIEW_SCALE
    sample, (height, width) = frame, frame.shape[:2]
    resolves = isinstance(frame, ProcessedFrame) or (
        isinstance(frame, SourceFrame) and (frame.linear_metadata is not None or not frame.preview_is_available))
    if resolves:
        scale = min(1.0, PREVIEW_EDGE / max(height, width))
        height, width = max(1, round(height * scale)), max(1, round(width * scale))
    elif isinstance(frame, SourceFrame) and frame.preview is not None:
        sample = frame.preview
        height, width = sample.shape[:2]
    edge = max(height, width)
    scale = min(1.0, max(PREVIEW_MIN_SIDE, round(edge * PREVIEW_SCALE)) / edge)
    return max(1, round(height * scale)), max(1, round(width * scale)), resolves, sample

def _estimate_ecc_ram(frames, downscale_width):
    from core.registration import _ecc_resize_geometry, _ecc_solve_bytes, _plan_jpeg_ecc

    max_pixels = prepare_bytes = 0
    for frame in frames:
        h_r, w_r, _ = _ecc_resize_geometry(frame.shape, downscale_width)
        pixels = max(1, h_r) * max(1, w_r)
        max_pixels = max(max_pixels, pixels)
        if (jpeg := _plan_jpeg_ecc(frame, downscale_width, metadata_only=True)) is not None:
            prepare_bytes = max(prepare_bytes, jpeg.workspace_bytes, 2 * pixels + 64 * 1024)
            continue
        channels = frame.shape[2] if frame.ndim == 3 else 1
        req = (frame_resolution_bytes(frame, metadata_only=True) + pixels * channels * frame.dtype.itemsize
               + 32 * (sum(frame.shape[:2]) + h_r + w_r * channels))
        prepare_bytes = max(prepare_bytes, req)
    return 12 * max_pixels + max(prepare_bytes, _ecc_solve_bytes(max_pixels))

def _estimate_registration_ram(frames, height, width, alignment, preview, source_ram, snapshot, downscale_width):
    if preview:
        worker = max(h * w * (sample.shape[2] if sample.ndim == 3 else 1) * 16
                     for h, w, _, sample in map(_preview_geometry, frames))
        return sum(policy.registration_working_set(height, width, worker))
    steps = alignment_steps(alignment) if alignment is not None else ('homography',)
    if steps == ('openfocus',):
        from core.openfocus_alignment import _alignment_memory
        return _alignment_memory(height, width, source_ram, policy.frame_ram_budget(snapshot) if snapshot.ram_known else None)
    downscale_width = REG_DOWNSCALE_WIDTH if downscale_width is None else int(downscale_width)
    if steps == ('ecc',):
        return _estimate_ecc_ram(frames, downscale_width)
    scale = min(1.0, downscale_width / max(1, width))
    worker = source_ram + max(max(1, round(height * scale) * round(width * scale)) * 32, height * width * 2) + (16 << 20)
    homography_ram = sum(policy.registration_working_set(height, width, worker))
    return max(homography_ram, _estimate_ecc_ram(frames, downscale_width)) if 'ecc' in steps else homography_ram

def estimate_render_memory(frames, algorithm, parameters, *, preview=False, roi=None,
                           use_gpu=True, tile_enabled=None, tile_block=None,
                           tile_threshold=None, register=False, alignment=None, downscale_width=None):
    """Estimate source resolution, one registration worker and fusion allocations."""
    spec, first = (get_fusion(algorithm) if algorithm != 'none' else None), frames[0]
    height, width, sample = *first.shape[:2], first
    if preview:
        height, width, _, sample = _preview_geometry(first)
    channels, itemsize = (min(3, sample.shape[2]) if sample.ndim == 3 else 1), sample.dtype.itemsize
    if not (height and width):
        return None
    requested = None
    if spec is not None and spec.neural:
        from fusion_methods.neural_runtime import cached_device, prefer_v4_device
        requested = cached_device() if use_gpu else 'CPU'
        if algorithm == 'stackmffv4':
            requested = prefer_v4_device(requested)
    snapshot = replace(policy.probe_resources(requested or 'CPU'), process_commit_headroom=None)
    source_ram = max((frame_resolution_bytes(f, metadata_only=True) for f in frames if not preview or _preview_geometry(f)[2]), default=0)
    registration_ram = (_estimate_registration_ram(frames, height, width, alignment, preview, source_ram, snapshot, downscale_width)
                        if register else 0)
    if roi is not None and spec is not None and spec.roi is not None:
        x, y, w, h = roi
        height, width = max(1, min(h, height - max(0, y))), max(1, min(w, width - max(0, x)))
    if not (height and width):
        return None
    openfocus_native_family = algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
    source_bytes = 0 if preview else source_ram + (
        0 if openfocus_native_family else min(SOURCE_CACHE.max_bytes, sum(map(frame_source_cache_bytes, frames))))
    estimate = RenderMemoryEstimate(algorithm, len(frames), height, width, snapshot, source_ram, registration_ram)
    if spec is None:
        return estimate
    count, threshold = len(frames), (tile_threshold if tile_threshold is not None else TILE_THRESHOLD)
    block = min(height, width, tile_block if tile_block is not None else TILE_BLOCK_SIZE)
    supported = spec.external_tiling_supported and not openfocus_native_family
    from core.multi_focus_fusion import _DEFAULT_TILE_THRESHOLD
    threshold_tiles = spec.external_tiling_default or threshold != _DEFAULT_TILE_THRESHOLD
    tiled = tile_enabled is not False and supported and (threshold_tiles or spec.tile_on_memory_pressure)
    estimate = replace(estimate, tiling_supported=supported)
    if spec.neural:
        return _estimate_neural(estimate, itemsize, channels, threshold, block, source_bytes, requested, tiled)
    values = resolve_fusion_parameters(algorithm, parameters)
    if spec.resource_estimator:
        size = resolve_runner(spec.resource_estimator)
        fixed_full, worker_full = size(height, width, values, count)
        if openfocus_native_family:
            worker_full = min(worker_full, policy.frame_ram_budget(snapshot))
        source = source_bytes if spec.streaming_sources else 0
        full, ceiling = fixed_full + worker_full + source, policy.ram_ceiling(snapshot)
        use_tiles = tiled and (spec.tile_on_memory_pressure and full > ceiling
                               or algorithm != 'dtcwt' and threshold_tiles and max(height, width) > threshold)
        if use_tiles and spec.tile_on_memory_pressure:
            from core.algorithm_adapters import fit_spatial_tile
            block = fit_spatial_tile(size, values, count, block, max(0, ceiling - source))
        working = sum(size(block, block, values, count)) + source if use_tiles else full
    else:
        use_tiles = tiled and max(height, width) > threshold
        workload = policy.Workload(algorithm=algorithm, frames=count, height=height, width=width, channels=3, itemsize=itemsize)
        full = sum(policy.estimate_working_set(workload))
        working = sum(policy.estimate_working_set(replace(workload, block_size=block))) if use_tiles else full
    return replace(estimate, fusion_ram=working, whole_ram=full, tile=block if use_tiles else 0)

def _estimate_neural(estimate, itemsize, channels, threshold, block, source_bytes, requested, tiled):
    from core.models.attention_workspace import v4_cuda_target_block
    from fusion_methods.neural_common import attention_inference_bytes
    from fusion_methods.neural_runtime import (
        UNIFIED_MEMORY_KINDS, VRAM_GATED_KINDS, candidate_devices, estimate_inference_bytes,
        estimate_linear_device_bytes, estimate_linear_inference_bytes, is_accelerator,
    )
    count, height, width, snapshot = estimate.frames, estimate.height, estimate.width, estimate.snapshot
    device, linear_layers = (requested or 'CPU'), (estimate.algorithm == 'stackmffv4')
    accelerator = device if is_accelerator(device) else None
    estimator = estimate_linear_inference_bytes if linear_layers else estimate_inference_bytes
    device_estimator = estimate_linear_device_bytes if linear_layers else None

    def attn_bytes(kind):
        ram_b, vram_b = attention_inference_bytes(count, height, width, channels, kind, linear_layers=linear_layers)
        return ram_b + source_bytes, vram_b

    whole, whole_vram = attn_bytes(device)
    footprint_tiles = (not (linear_layers and str(device).upper() == 'TORCH_CUDA')) and (
        count * height * width * channels * itemsize > threshold**2 * 3)
    needs_tiles = (max(height, width) > threshold or footprint_tiles or whole > policy.ram_ceiling(snapshot)
                   or (estimate.algorithm != 'stackmffv2' and whole_vram > policy.vram_budget(snapshot)))
    if not (tiled and needs_tiles):
        working = whole
        if device == 'TORCH_MPS' and snapshot.ram_known and working > (ceiling := policy.ram_ceiling(snapshot)):
            for kind in candidate_devices(device, probe_ort=False):
                if kind == device or (kind not in UNIFIED_MEMORY_KINDS and kind != 'CPU'):
                    continue
                working, _ = attn_bytes(kind)
                if working <= ceiling or kind == 'CPU':
                    device = kind
                    break
        if device in VRAM_GATED_KINDS and (not snapshot.vram_known or whole_vram > policy.vram_budget(snapshot)):
            device = 'CPU'
            if linear_layers:
                working, _ = attn_bytes(device)
        return replace(estimate, fusion_ram=working, whole_ram=whole, accelerator=accelerator,
                       device=device if requested else None,
                       vram_required=whole_vram if accelerator in VRAM_GATED_KINDS else 0)
    if linear_layers:
        block = v4_cuda_target_block(block, height, width, device)
    tile_channels = 3 if estimate.algorithm != 'stackmffv2' else channels
    streamed_crops = estimate.algorithm in ('stackmff', 'stackmffv3', 'stackmffv4')
    minimum, required_vram = min(block, 64), 0
    try:
        block, plan = policy.plan_neural_tiles(
            count, height, width, tile_channels, block, device, estimator,
            snapshot=snapshot, streamed_crops=streamed_crops, estimate_device=device_estimator)
        device, working, required_vram = plan.device_kind, plan.required_ram, plan.required_vram
    except policy.ResourceLimitError:
        block, device = minimum, 'CPU'
        working, _ = policy.neural_tile_bytes(count, height, width, tile_channels, block, device, estimator,
                                              streamed_crops=streamed_crops, estimate_device=device_estimator)
    if estimate.algorithm == 'stackmffv2':
        from fusion_methods.stackmff_v2_tiled import tiled_output_bytes
        fixed = tiled_output_bytes(height, width, tile_channels, 1)
        while True:
            host, _ = attention_inference_bytes(count, block, block, tile_channels, device)
            if fixed + host <= policy.ram_ceiling(snapshot) or block == minimum:
                working = max(working, fixed + host)
                break
            block = max(minimum, block // 2)
            working, device_bytes = policy.neural_tile_bytes(count, height, width, tile_channels, block, device, estimator)
            required_vram = device_bytes if device in VRAM_GATED_KINDS else 0
    if accelerator in VRAM_GATED_KINDS and device == 'CPU':
        _, required_vram = policy.neural_tile_bytes(count, height, width, tile_channels, minimum, accelerator,
                                                    estimator, streamed_crops=streamed_crops, estimate_device=device_estimator)
    return replace(estimate, fusion_ram=working, whole_ram=whole, tile=block, accelerator=accelerator,
                   device=device if requested else None, vram_required=required_vram)
