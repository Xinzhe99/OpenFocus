import concurrent.futures
import contextvars
import importlib
import os
import threading
import time
from dataclasses import replace
import numpy as np
from typing import Any, List, Optional, Tuple, Union
from utils import memory
from utils.image_utils import apply_exposure_gain, normalize_fuse_input
from utils.logging_setup import get_logger, log_action, log_debug

logger = get_logger(__name__)
from utils.performance_profile import current as _profile
from utils.sorting import natural_sort_key
from constants import FRAME_RAM_BUDGET_BYTES, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from core.algorithms import (FUSION_DEFAULT, _NEURAL_TILE_RUNNERS, get_fusion,
                             resolve_fusion_parameters, resolve_runner)
from core.frame_storage import (capture_scratch, create_frame, is_mapped_frame,
                                run_with_scratch, store_frame)
from core.render_context import FusionDetails


# Tile 参数已改为 MultiFocusFusion 实例属性，见类构造函数中的默认值和访问器方法。

# Module-level defaults for backwards compatibility and convenience
_DEFAULT_TILE_ENABLED = True
_DEFAULT_TILE_BLOCK_SIZE = TILE_BLOCK_SIZE
_DEFAULT_TILE_OVERLAP = TILE_OVERLAP
_DEFAULT_TILE_THRESHOLD = TILE_THRESHOLD
_DEFAULT_AI_BATCH_SIZE = 2
_PREPARED_CACHE_BYTES = 2 * 1024 ** 3
_MAX_NEURAL_CHUNK_BYTES = 256 * 1024 ** 2


def set_tile_mode(enabled: bool):
    """Compatibility helper: set module-level default tile enabled flag.

    This was previously a module-level API in older versions. Prefer using
    MultiFocusFusion.set_tile_mode or passing tile parameters to fuse_images.
    """
    global _DEFAULT_TILE_ENABLED
    _DEFAULT_TILE_ENABLED = bool(enabled)


def set_tile_params(block_size: Optional[int] = None,
                    overlap: Optional[int] = None,
                    threshold: Optional[int] = None):
    """Compatibility helper: set module-level default tile parameters.

    Passing None leaves the parameter unchanged.
    """
    global _DEFAULT_TILE_BLOCK_SIZE, _DEFAULT_TILE_OVERLAP, _DEFAULT_TILE_THRESHOLD
    if block_size is not None:
        _DEFAULT_TILE_BLOCK_SIZE = max(1, int(block_size))
    if overlap is not None:
        _DEFAULT_TILE_OVERLAP = max(0, int(overlap))
    if threshold is not None:
        _DEFAULT_TILE_THRESHOLD = max(1, int(threshold))


def get_tile_params() -> dict:
    return {
        'tile_enabled': bool(_DEFAULT_TILE_ENABLED),
        'tile_block_size': int(_DEFAULT_TILE_BLOCK_SIZE),
        'tile_overlap': int(_DEFAULT_TILE_OVERLAP),
        'tile_threshold': int(_DEFAULT_TILE_THRESHOLD),
    }


_STACKMFF_AVAILABLE_CACHE = None


_NEURAL_DEVICE_KIND = None


def is_ai_fusion_available() -> bool:
    """Whether the compact inference runtime is installed."""
    global _STACKMFF_AVAILABLE_CACHE
    if _STACKMFF_AVAILABLE_CACHE is None:
        try:
            _STACKMFF_AVAILABLE_CACHE = importlib.util.find_spec('onnxruntime') is not None
        except (ImportError, ValueError):
            _STACKMFF_AVAILABLE_CACHE = False
    return _STACKMFF_AVAILABLE_CACHE


def ensure_neural_device_kind():
    """Return the available ONNX Runtime accelerator, or N/A for CPU."""
    global _NEURAL_DEVICE_KIND
    try:
        from fusion_methods.neural_runtime import resolve_device
        kind = resolve_device(True)
        _NEURAL_DEVICE_KIND = kind if kind != 'CPU' else 'N/A'
    except Exception:
        from utils.logging_setup import get_logger
        get_logger(__name__).exception('Neural provider detection failed')
        _NEURAL_DEVICE_KIND = 'N/A'
    return _NEURAL_DEVICE_KIND


def neural_device_kind():
    """Cached accelerator provider, or None while probing."""
    from fusion_methods.neural_runtime import cached_device
    kind = cached_device()
    return ('N/A' if kind == 'CPU' else kind) if kind is not None else _NEURAL_DEVICE_KIND

_OPENFOCUS_GPU_NAME = None


def openfocus_gpu_available():
    """Cached OpenCL GPU capability, or None before probing."""
    name = _OPENFOCUS_GPU_NAME
    return None if name is None else bool(name)


def openfocus_gpu_name():
    """Cached OpenCL name, using the same adapter selection as render jobs."""
    return _OPENFOCUS_GPU_NAME or None


def ensure_openfocus_gpu_available():
    """Probe the OpenFocus OpenCL backend outside the UI thread."""
    global _OPENFOCUS_GPU_NAME
    if _OPENFOCUS_GPU_NAME is None:
        from fusion_methods._openfocus_gpu import probe_device_name
        _OPENFOCUS_GPU_NAME = probe_device_name()
    return bool(_OPENFOCUS_GPU_NAME)


def short_render_device_name(report):
    """Omit backend names when the job report identifies the adapter model."""
    names = []
    for device in report.replace(' / ', ' + ').split(' + '):
        if device.startswith('OpenCL: '):
            device = device.removeprefix('OpenCL: ')
        else:
            backend, separator, model = device.partition(' (')
            if separator and model.endswith(')') and backend in (
                    'DirectML', 'CUDA', 'ROCm', 'OpenVINO GPU', 'CoreML'):
                device = model[:-1]
        if device not in names:
            names.append(device)
    return ' + '.join(names)


def estimate_peak_bytes(algorithm: str, frames, block_size: int = None,
                        workers: int = 1, height: int = None, width: int = None) -> int:
    """Estimate new stage allocations; resident source buffers are not charged twice."""
    from core.resource_policy import Workload, estimate_working_set

    if not frames:
        return 0
    first = frames[0]
    if getattr(first, "ndim", 0) < 2:
        return 0
    h, w = first.shape[:2]
    h = int(height) if height is not None else h
    w = int(width) if width is not None else w
    spec = get_fusion(algorithm)
    estimates = {}
    if spec.resource_estimator:
        fixed, per_worker = resolve_runner(spec.resource_estimator)(
            block_size or h, block_size or w,
            resolve_fusion_parameters(algorithm), len(frames))
        estimates = {'fixed_bytes': fixed, 'per_worker_bytes': per_worker}
    workload = Workload(
        algorithm=algorithm, frames=len(frames), height=h, width=w,
        channels=min(3, first.shape[2]) if first.ndim == 3 else 1,
        itemsize=np.dtype(first.dtype).itemsize, block_size=block_size, **estimates,
    )
    fixed, per_worker = estimate_working_set(workload)
    return fixed + max(1, int(workers)) * per_worker


def memory_budget_bytes() -> int:
    """Most additional RAM fusion may take, above the desktop reserve."""
    from core.resource_policy import probe_memory, ram_ceiling
    return ram_ceiling(probe_memory())


# Bound OpenCV's internal parallelism as soon as this module is imported:
# every fusion goes through it, and the default (thread per core + OpenCL)
# multiplied the peak working set by ~8x. See utils.memory.
memory.configure_opencv_memory()


def _stack_footprint_exceeds(frames, tile_threshold: int, height=None, width=None) -> bool:
    """True when total stack bytes exceed a single threshold-sized frame.

    A deep stack of sub-threshold frames carries more pixels than one big
    frame; the neural path allocates conv buffers proportional to
    frames x H x W, so the depth must count toward the tiling decision.
    """
    if not frames:
        return False
    first = frames[0]
    itemsize = np.dtype(first.dtype).itemsize
    if first.ndim >= 2:
        h = int(height) if height is not None else first.shape[0]
        w = int(width) if width is not None else first.shape[1]
        bytes_per_frame = itemsize * h * w * int(np.prod(first.shape[2:]))
    else:
        bytes_per_frame = itemsize * int(np.prod(first.shape)) if first.ndim else itemsize
    total_bytes = len(frames) * bytes_per_frame
    return total_bytes > (tile_threshold ** 2) * 3




def _tile_axis_starts(length, block, overlap, grid=1):
    """Align tile origins while covering the last pixel within the admitted block."""
    grid = max(1, int(grid))
    if block < grid or (overlap and block - grid < 2 and length > block):
        # A grid as wide as the tile cannot feather adjacent tiles safely.
        grid = 1
    step = max(1, block - overlap)
    if grid > 1:
        step = max(grid, (step // grid) * grid)
    last = ((length - block + grid - 1) // grid) * grid
    # Clamping to the last origin can repeat it; a repeated origin would fuse
    # that row or column of tiles twice and count it twice in the blend.
    starts = []
    for start in range(0, length, step):
        start = min(start, last)
        if not starts or start != starts[-1]:
            starts.append(start)
    return starts


def _effective_tile_overlap(overlap, block):
    """Overlap the tiler applies between tiles of ``block`` pixels.

    The overlap is at most half a tile. One pixel is applied as none: adjacent
    tiles would share a single row or column where both feather ramps are
    zero, leaving those pixels without weight, and a one-pixel band has
    nothing to blend.
    """
    overlap = max(0, min(int(overlap), int(block) // 2))
    return 0 if overlap == 1 else overlap


# Narrowest blend band a reduced neural tile is given. On a 52-frame 20 MP
# stack, 128 pixels reproduced the fully overlapped render at tiles of 512 and
# 256 (mean difference under 0.01 % of full scale); 64 pixels at a 256 tile
# did not (ten times that, with visibly different detail).
_PLANNED_TILE_OVERLAP_FLOOR = 128


def _has_lazy_raw_source(frame) -> bool:
    """Return True when ``frame`` resolves from an uncached RAW ``SourceFrame``."""
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, SourceFrame

    current = frame
    while isinstance(current, ProcessedFrame):
        if isinstance(current, (PreparedFrame, RetainedFrame)):
            return False
        current = current.source
    return (
        isinstance(current, SourceFrame)
        and not isinstance(current, (PreparedFrame, RetainedFrame))
        and bool(current.raw_sensor_shape or current.linear_metadata is not None)
    )


class _SlidingRawPrefetcher:
    """Bounded sliding-window RAW decode pool for sequential fusion consumers."""

    def __init__(self, targets, depth: int, should_cancel, *, omp_workers: int):
        from core.registration import carry_warp_accelerator

        self._targets = list(targets)
        self._depth = max(1, int(depth))
        self._should_cancel = should_cancel
        self._omp_workers = max(1, int(omp_workers))
        self._scratch = capture_scratch()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._futures: dict[int, concurrent.futures.Future] = {}
        self._submitted: set[int] = set()
        self._next_pos = 0
        self._max_in_flight = 0
        self._wrapped_resolve = carry_warp_accelerator(self._decode_one)

    def _cancelled(self) -> bool:
        return self._stop.is_set() or (
            self._should_cancel is not None and self._should_cancel()
        )

    def _decode_one(self, orig_frame):
        from core.raw_proxy import raw_decode_openmp_scope
        from core.source_frames import resolve_frame

        def _run():
            with raw_decode_openmp_scope(self._omp_workers):
                return resolve_frame(orig_frame, should_cancel=self._cancelled)

        return run_with_scratch(self._scratch, _run)

    def _fill_locked(self) -> None:
        if self._stop.is_set() or self._pool is None:
            return
        while self._next_pos < len(self._targets) and len(self._futures) < self._depth:
            idx, orig_frame = self._targets[self._next_pos]
            self._next_pos += 1
            if idx in self._submitted:
                continue
            self._submitted.add(idx)
            ctx = contextvars.copy_context()
            self._futures[idx] = self._pool.submit(
                ctx.run, self._wrapped_resolve, orig_frame
            )
            if len(self._futures) > self._max_in_flight:
                self._max_in_flight = len(self._futures)

    def start(self) -> None:
        with self._lock:
            if self._stop.is_set() or self._pool is not None:
                return
            self._pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self._depth,
                thread_name_prefix="raw-prefetch",
            )
            self._fill_locked()

    def take(self, idx: int, orig_frame):
        from core.raw_proxy import raw_decode_openmp_scope
        from core.registration import _check_cancel
        from core.source_frames import resolve_frame

        _check_cancel(self._should_cancel)
        with self._lock:
            fut = self._futures.pop(idx, None)
            if fut is None:
                self._submitted.add(idx)
                self._fill_locked()

        if fut is None:
            with raw_decode_openmp_scope(self._omp_workers):
                return resolve_frame(orig_frame, should_cancel=self._should_cancel)

        while not fut.done():
            if self._should_cancel is not None and self._should_cancel():
                self.close()
                _check_cancel(self._should_cancel)
            concurrent.futures.wait((fut,), timeout=0.05)

        result = fut.result()
        with self._lock:
            self._fill_locked()
        return result

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            pending = list(self._futures.values())
            self._futures.clear()
            pool = self._pool
            self._pool = None
        for fut in pending:
            fut.cancel()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def _prepare_raw_prefetch_sources(
    frames,
    should_cancel,
    *,
    image_shape: Tuple[int, int],
    use_gpu: bool,
    allow_pool: bool = True,
    requested_thread_count: Optional[int],
):
    """Wrap uncached RAW frames with bounded lookahead prefetch + OpenMP scaling."""
    from core.frame_resolution_cache import current as _current_cache
    from core.raw_proxy import estimate_raw_full_decode_bytes, raw_decode_openmp_scope
    from core.resource_policy import ResourceLimitError, require_memory
    from core.source_frames import (
        frame_has_mapped_pixels,
        frame_resolution_bytes,
        is_direct_rgb_tiff,
        process_frame,
        resolve_frame,
    )

    scope = _current_cache()
    targets: List[Tuple[int, Any]] = []
    target_indices: set[int] = set()
    per_slot = 0
    decode_workspace = 0
    for idx, frame in enumerate(frames):
        if (
            not frame_has_mapped_pixels(frame)
            and not is_direct_rgb_tiff(frame)
            and _has_lazy_raw_source(frame)
            and (scope is None or scope.get(frame, should_cancel=should_cancel) is None)
        ):
            targets.append((idx, frame))
            target_indices.add(idx)
            frame_bytes = frame_resolution_bytes(frame, metadata_only=True)
            per_slot = max(per_slot, frame_bytes)
            decode_workspace = max(decode_workspace, frame_bytes, estimate_raw_full_decode_bytes(frame))

    if not targets:
        return frames, None

    h, w = image_shape
    if not allow_pool:
        depth = 1
        omp_single = 2 if (h * w >= 30_000_000 and use_gpu) else 3 if use_gpu else 4
    else:
        max_depth = 2 if (h * w >= 30_000_000 and use_gpu) else 3
        if requested_thread_count is not None:
            max_depth = min(max_depth, max(1, int(requested_thread_count)))

        budget = memory_budget_bytes()
        slot_cost = max(per_slot + decode_workspace, 64 * 1024 * 1024)
        avail = max(0, budget - min(512 * 1024 * 1024, budget // 4))
        depth = min(max_depth, len(targets), max(1, avail // slot_cost))
        while depth > 1:
            try:
                require_memory(depth * max(slot_cost, 1), user_limit=budget)
                break
            except ResourceLimitError:
                depth -= 1
        omp_single = min(4, max(1, int(requested_thread_count or 4)))

    omp_workers = min(8, depth * 3) if not use_gpu else depth * 2
    prefetcher = (
        _SlidingRawPrefetcher(targets, depth, should_cancel, omp_workers=omp_workers)
        if depth >= 2
        else None
    )

    wrapped = []
    for idx, frame in enumerate(frames):
        if idx in target_indices:
            true_bytes = frame_resolution_bytes(frame, metadata_only=True)
            dummy = np.empty((0,), dtype=frame.dtype)

            def _make_resolver(i=idx, orig=frame):
                def _run(_unused):
                    if prefetcher is not None:
                        return prefetcher.take(i, orig)
                    with raw_decode_openmp_scope(omp_single):
                        return resolve_frame(orig, should_cancel=should_cancel)

                return _run

            wrapped.append(
                process_frame(
                    dummy,
                    _make_resolver(),
                    shape=frame.shape,
                    should_cancel=should_cancel,
                    scratch_bytes=true_bytes,
                    store_source=False,
                )
            )
        else:
            wrapped.append(frame)

    return wrapped, prefetcher


def _materialize_streaming_stack(frames, should_cancel):
    """Pre-resolve lazy RAW multi-pass stacks in parallel with bounded OpenMP."""
    import concurrent.futures
    from contextlib import nullcontext
    from core.frame_resolution_cache import ScopedCache, current as _current_cache
    from core.frame_storage import ScratchSpaceError, capture_scratch, run_with_scratch
    from core.raw_proxy import raw_decode_openmp_scope
    from core.registration import _check_cancel, carry_warp_accelerator
    from core.source_frames import (
        frame_has_mapped_pixels, frame_resolution_bytes,
        is_direct_rgb_tiff, resolve_frame, without_source_cache_growth,
    )

    scope = _current_cache()
    pending_indices = [
        idx for idx, frame in enumerate(frames)
        if not frame_has_mapped_pixels(frame)
        and not is_direct_rgb_tiff(frame)
        and _has_lazy_raw_source(frame)
        and (scope is None or scope.get(frame, should_cancel=should_cancel) is None)
    ]
    if not pending_indices:
        return frames

    decode_peak = max((frame_resolution_bytes(frames[i], metadata_only=True) for i in pending_indices), default=0)
    out_peak = max((int(getattr(frames[i], 'nbytes', 0)) for i in pending_indices), default=0)
    per_worker = max(1, decode_peak + out_peak)
    budget = max(per_worker, memory_budget_bytes())
    workers = max(1, min(4, len(pending_indices), budget // per_worker))

    scratch = capture_scratch()
    result = list(frames)
    reuse_ctx = scope.reuse_only() if isinstance(scope, ScopedCache) else nullcontext()

    def _resolve_one(idx: int):
        _check_cancel(should_cancel)
        with without_source_cache_growth(), raw_decode_openmp_scope(workers):
            arr = resolve_frame(frames[idx], should_cancel=should_cancel)
        _check_cancel(should_cancel)
        return store_frame(arr)

    work_fn = carry_warp_accelerator(_resolve_one)
    try:
        with reuse_ctx:
            if workers == 1:
                for idx in pending_indices:
                    result[idx] = work_fn(idx)
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        idx: pool.submit(run_with_scratch, scratch, work_fn, idx)
                        for idx in pending_indices
                    }
                    try:
                        for idx in pending_indices:
                            _check_cancel(should_cancel)
                            result[idx] = futures[idx].result()
                    finally:
                        for fut in futures.values():
                            fut.cancel()
        return result
    except ScratchSpaceError:
        log_debug('streaming_stack_materialize_skipped', reason='scratch space exhausted')
        return frames


def _planned_tile_overlap(overlap, admitted_block, planned_block):
    """Keep the overlap-to-tile ratio when the memory plan shrinks the tile.

    A tile halved to fit memory would otherwise keep the overlap chosen for
    the larger tile, up to half of the new one: every pixel is then computed
    four times and the tile count roughly doubles. The overlap is never scaled
    below the floor above, nor raised above the request.
    """
    overlap = max(0, int(overlap))
    admitted_block = int(admitted_block)
    planned_block = int(planned_block)
    if admitted_block <= 0 or planned_block >= admitted_block:
        return overlap
    scaled = (overlap * planned_block + admitted_block // 2) // admitted_block
    return max(scaled, min(overlap, _PLANNED_TILE_OVERLAP_FLOOR))


def _ai_effective_tiling(n_frames, block_size, h, w, overlap, batch_pref,
                         min_tile_edge=1):
    """Build a spatial grid for the admitted tile size.

    Batch one is the validated execution path on all devices. Larger GPU
    batches require their own numerical and device-memory qualification.
    A runner that cannot fuse an edge tile thinner than ``min_tile_edge``
    gets a full-size last tile ending at the image edge instead.
    """
    from fusion_methods.neural_common import ATTENTION_PAD_ALIGN
    block = max(1, min(int(block_size), int(h), int(w)))
    overlap = _effective_tile_overlap(overlap, block)

    def starts(length):
        values = sorted(set(_tile_axis_starts(length, block, overlap, ATTENTION_PAD_ALIGN)))
        if length - values[-1] < min_tile_edge:
            values = sorted(set(values[:-1] + [length - block]))
        return values

    ys = starts(int(h))
    xs = starts(int(w))
    coords = [(x, y, min(x + block, w), min(y + block, h)) for y in ys for x in xs]
    return block, 1, coords


class MultiFocusFusion:
    """
    多焦点图像融合统一接口类
    
    支持的算法:
    - 'guided_filter': 引导滤波融合
    - 'dct': 基于DCT方差的一致性融合
    - 'dtcwt': 双树复小波融合
    - 'stackmffv3': StackMFF-V3 神经网络融合（软/硬融合）
    """
    
    @property
    def descriptor(self):
        return get_fusion(self.algorithm)

    def __init__(self, algorithm: str = FUSION_DEFAULT, use_gpu: bool = True,
                 tile_enabled: bool = True, tile_block_size: int = TILE_BLOCK_SIZE,
                 tile_overlap: int = TILE_OVERLAP, tile_threshold: int = TILE_THRESHOLD,
                 ai_batch_size: int = 2,
                 base_frame: str = "none",
                 sort_mode: str = "asc",
                 exposure_match: bool = True,
                 resource_preference: str = "balanced", fusion_parameters=None, *,
                 exposure_reference_index: int | None = None,
                 exposure_match_rgb: bool = False):
        """
        初始化融合器
        
        Args:
            algorithm (str): 融合算法名称,可选 'guided_filter', 'dct', 'dtcwt', 'stackmffv3'
            use_gpu (bool): 是否优先使用GPU加速(OpenCL / CUDA / ROCm / XPU / MPS),默认为True并在不可用时回退CPU
            ai_batch_size (int): StackMFF V3 批量处理大小，默认为2
            exposure_match (bool): Match whole-frame exposure before fusion.
            exposure_reference_index: Zero-based input position before internal
                sorting. None targets the first frame in processing order.
            exposure_match_rgb (bool): Match B/G/R means independently for color
                frames when exposure matching is enabled. Defaults to False.
        """
        self._ensure_supported_algorithm(algorithm)
        self.algorithm = algorithm
        self.fusion_parameters = resolve_fusion_parameters(algorithm, fusion_parameters)
        self.fusion_details = None
        self.use_gpu = bool(use_gpu)
        self._actual_device = None
        self._fallback_reasons = ()
        self._device_lock = threading.Lock()
        # Tile (tiled fusion) related instance-level settings
        # Descriptor policy keeps whole-image methods out of automatic spatial
        # tiling; a nondefault threshold is an explicit spatial cap.
        self.tile_enabled = bool(tile_enabled)
        self.tile_block_size = int(tile_block_size)
        self.tile_overlap = int(tile_overlap)
        self.tile_threshold = int(tile_threshold)
        # StackMFF V3 批量处理大小
        self.ai_batch_size = max(1, int(ai_batch_size))
        # 基底校正（消除亮度漂移）：'none' | 'last' | 'first'。
        # 细节层来自融合决策，基底低频来自参考帧——
        # out += LP(I_base) − LP(out)，σ≈32，
        # 消除帧间曝光/亮度漂移（延时与手持栈刚需）。
        self.base_frame = base_frame if base_frame in ("none", "last", "first") else "none"
        # 帧序方向：'asc'（默认，保持文件序）| 'desc'（倒序栈翻转）| 'off'，
        # 仅对 openfocus 族生效（其余算法对帧序不敏感）。
        # 没有内容式自动检测——内容是反转变换协变的，方向只能显式给出。
        self.sort_mode = sort_mode if sort_mode in ("asc", "desc", "off") else "asc"
        # Measure each frame before tiling to keep all crops on the same scale.
        # 必须在分块之前按整栈计算，否则每个 tile 各自归一化会出现亮度接缝。
        self.exposure_match = bool(exposure_match)
        self.exposure_reference_index = exposure_reference_index
        self.exposure_match_rgb = bool(exposure_match_rgb)
        self.retain_aligned_pixels = False
        self.prepared_cache = None
        self.ecc_warp_device = None
        self.registration_warp_devices = {}
        self.deferred_alignment_seconds = 0.0
        self.retain_preparation = False
        # 资源偏好（'balanced' | 'responsive' | 'maximum'）：只影响并发、
        # 预取和预算，不改变任何输出几何或数值路径。
        from core.resource_policy import PREFERENCES
        self.resource_preference = (resource_preference
                                    if resource_preference in PREFERENCES
                                    else "balanced")
        self._validate_environment()
    
    def _ensure_supported_algorithm(self, algorithm: str) -> None:
        """验证算法是否受支持"""
        get_fusion(algorithm)

    def _validate_environment(self):
        """Validate only the selected descriptor's dependencies."""
        if self.descriptor.environment is not None:
            resolve_runner(self.descriptor.environment)(self)

    def _fuse_gfgfgf(self,
                     input_source: Union[str, List[np.ndarray]],
                     img_resize: Optional[Tuple[int, int]] = None,
                     kernel_size: int = 7,
                     **kwargs) -> np.ndarray:
        """
        GFG-FGF 融合接口

        Args:
            input_source: 图像源
            img_resize: 目标尺寸
            kernel_size: 用于初始均值/模糊滤波的核大小（奇数优先），默认7

        Returns:
            融合后的图像
        """
        try:
            from fusion_methods.gfg_fgf import gfgfgf_impl
        except Exception as exc:
            raise RuntimeError("GFG-FGF fusion requires the gfg_fgf module.") from exc


        thread_count = kwargs.get('thread_count', None)
        return gfgfgf_impl(input_source, img_resize, kernel_size=kernel_size,
                           thread_count=thread_count,
                           should_cancel=kwargs.get('should_cancel'),
                           progress_callback=kwargs.get('progress_callback'),
                           use_gpu=self.use_gpu,
                           device_callback=self._record_openfocus_device)

    def _fuse_openfocus_a(self,
                          input_source: Union[str, List[np.ndarray]],
                          img_resize: Optional[Tuple[int, int]] = None,
                          radius: int = 8,
                          **kwargs) -> np.ndarray:
        """OpenFocus A: high-frequency energy source selection."""
        from fusion_methods.openfocus_a import openfocus_a_impl
        return openfocus_a_impl(input_source, img_resize,
                                kernel_size=2 * radius + 1,
                                thread_count=kwargs.get('thread_count', None),
                                blend_smoothing=kwargs.get('smoothing', 4.),
                                should_cancel=kwargs.get('should_cancel'),
                                progress_callback=kwargs.get('progress_callback'),
                                use_gpu=self.use_gpu,
                                device_callback=self._record_openfocus_device,
                                live_preview=kwargs.get('live_preview'))

    def _record_openfocus_device(self, device):
        with self._device_lock:
            if self._actual_device is None or self._actual_device == device:
                self._actual_device = device
            elif device not in self._actual_device.split(' / '):
                self._actual_device += ' / ' + device

    def _fuse_openfocus_b(self,
                          input_source: Union[str, List[np.ndarray]],
                          img_resize: Optional[Tuple[int, int]] = None,
                          radius: int = 8,
                          **kwargs) -> np.ndarray:
        """OpenFocus B: depth-guided source blending."""
        from fusion_methods.openfocus_bc import openfocus_b_impl
        return openfocus_b_impl(input_source, img_resize,
                                kernel_size=2 * radius + 1,
                                thread_count=kwargs.get('thread_count', None),
                                depth_smoothing=kwargs.get('smoothing', 4.) * .24,
                                should_cancel=kwargs.get('should_cancel'),
                                depth_override=kwargs.get('depth_override'),
                                _depth_override_is_codes=kwargs.get('_depth_override_is_codes', False),
                                feather=kwargs.get('feather', 3),
                                progress_callback=kwargs.get('progress_callback'),
                                use_gpu=self.use_gpu,
                                device_callback=self._record_openfocus_device,
                                focus_callback=kwargs.get('focus_callback'),
                                live_preview=kwargs.get('live_preview'))

    def _fuse_openfocus_c(self,
                          input_source: Union[str, List[np.ndarray]],
                          img_resize: Optional[Tuple[int, int]] = None,
                          **kwargs) -> np.ndarray:
        """OpenFocus C: multilevel focus-weighted source fusion."""
        from fusion_methods.openfocus_bc import openfocus_c_impl
        return openfocus_c_impl(input_source, img_resize,
                                thread_count=kwargs.get('thread_count', None),
                                blend_smoothing=kwargs.get('smoothing', 4.) * .6,
                                should_cancel=kwargs.get('should_cancel'),
                                progress_callback=kwargs.get('progress_callback'),
                                use_gpu=self.use_gpu,
                                device_callback=self._record_openfocus_device,
                                focus_callback=kwargs.get('focus_callback'),
                                live_preview=kwargs.get('live_preview'))

    # ------------------------------------------------------------------
    # 基底校正（消除亮度漂移）
    # ------------------------------------------------------------------
    BASE_CORRECTION_SIGMA = 32.0

    def _base_frame_image(self, input_source,
                          which: Optional[str] = None,
                          exposure_gains=None, deferred_exposure=False, *,
                          should_cancel=None) -> Optional[np.ndarray]:
        """取基底参考帧（末帧/首帧），统一到 float32 0-255 域。"""
        which = which if which in ("last", "first") else self.base_frame
        frame = None
        gain = None
        if isinstance(input_source, (list, tuple)):
            if not input_source:
                return None
            if which == "last":
                frame = input_source[-1]
                gain = exposure_gains[-1] if exposure_gains else None
            else:
                frame = input_source[0]
                gain = exposure_gains[0] if exposure_gains else None
        elif isinstance(input_source, str) and os.path.isdir(input_source):
            exts = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')
            files = [f for f in sorted(os.listdir(input_source), key=natural_sort_key)
                     if f.lower().endswith(exts)]
            if not files:
                return None
            if which == "last":
                name = files[-1]
                gain = exposure_gains[-1] if exposure_gains else None
            else:
                name = files[0]
                gain = exposure_gains[0] if exposure_gains else None
            from core.image_loader import admit_image_decode, decode_image
            path = os.path.join(input_source, name)
            admit_image_decode(path, user_limit=memory_budget_bytes())
            frame = decode_image(path)
            if frame is None:
                return None
        if frame is None:
            return None
        from core.source_frames import resolve_frame
        frame = resolve_frame(frame, should_cancel=should_cancel)
        if (deferred_exposure and gain is not None and frame.dtype == np.uint8
                and not any(item.dtype == np.uint16 for item in input_source)):
            frame = apply_exposure_gain(frame, gain)
            gain = None
        if frame.dtype == np.uint16:
            out = frame.astype(np.float32) * (255.0 / 65535.0)
        else:
            out = frame.astype(np.float32)
        # Deferred list input and tiled directory input still need their gain.
        if gain is not None and (isinstance(input_source, str) or deferred_exposure):
            out = apply_exposure_gain(out, gain)
        return out

    # ------------------------------------------------------------------
    # 帧序规范化（Sort automatically，仅 openfocus 族生效）
    # ------------------------------------------------------------------
    # Frame-order sensitivity is declared by the selected descriptor.

    def exposure_reference_for(self, frame_count: int) -> int | None:
        """Return the effective reference position in the supplied input order."""
        if not self.exposure_match or not frame_count:
            return None
        index = self.exposure_reference_index
        if index is None:
            return frame_count - 1 if self.descriptor.sort_frames and self.sort_mode == 'desc' else 0
        if not 0 <= index < frame_count:
            raise ValueError('Exposure reference index is outside the input stack')
        return index

    def _maybe_sort_input(self, input_source, should_cancel=None):
        if (self.sort_mode == "off"
                or not self.descriptor.sort_frames):
            return input_source
        from fusion_methods.openfocus_ab import (
            sort_frames_for_openfocus, _collect_images)
        if isinstance(input_source, (list, tuple)):
            frames = [f for f in input_source if f is not None]
            frames, flipped = sort_frames_for_openfocus(frames, self.sort_mode)
        elif isinstance(input_source, str) and os.path.isdir(input_source):
            # 目录输入：物化帧列表后排序（实现本来也要整栈读取）
            frames, flipped = sort_frames_for_openfocus(
                _collect_images(input_source, should_cancel=should_cancel), self.sort_mode)
        else:
            return input_source
        if flipped:
            logger.info("stack frames reversed per sort mode 'desc' "
                        "(OpenFocus family: base reference / depth labels now "
                        "anchor to the other end).")
        return frames

    def _exposure_gains_for_source(self, input_source, should_cancel=None,
                                   *, normalize_uint16=False, reference_index=0,
                                   thread_count=None):
        """Gains for a stack, using parallel RAW proxies or cached/reuse-only strips."""
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import nullcontext
        from core import frame_resolution_cache as _frc, resource_policy as _policy
        from core.frame_storage import capture_scratch, frame_region, run_with_scratch
        from core.raw_proxy import (
            apply_proxy_geometry_ops,
            decode_raw_rgb_proxy,
            unwrap_raw_geometry_chain,
        )
        from core.registration import RegistrationCancelled
        from core.source_frames import (
            PreparedFrame,
            RetainedFrame,
            SourceFrame,
            frame_resolution_bytes,
            resolve_frame,
            without_source_cache_growth,
        )
        from utils.image_utils import _exposure_gain_for_means, _exposure_mean

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()

        check_cancel()
        if isinstance(input_source, str):
            return []
        frames = list(input_source)
        if not frames:
            return []

        scope = _frc.current()
        match_rgb = self.exposure_match_rgb
        large_stack = not _frc.within_retention_limit(frames)

        def _measure_frame(frame):
            check_cancel()
            if isinstance(frame, np.ndarray):
                return _exposure_mean(
                    frame, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb,
                )
            cached = None
            if scope is not None:
                cached = scope.get(frame, should_cancel=should_cancel)
            if cached is None and isinstance(frame, SourceFrame):
                cached = frame.cached_pixels()
            if cached is not None:
                with frame_region(cached) as pixels:
                    return _exposure_mean(
                        pixels, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb,
                    )
            if not isinstance(frame, (RetainedFrame, PreparedFrame)):
                chain = unwrap_raw_geometry_chain(frame)
                if chain is not None:
                    root_source, ops = chain
                    proxy = decode_raw_rgb_proxy(
                        root_source, 1024, dtype=root_source.dtype, should_cancel=should_cancel,
                    )
                    if proxy is not None:
                        warped = apply_proxy_geometry_ops(
                            proxy, root_source.shape, ops, should_cancel=should_cancel,
                        )
                        del proxy
                        if warped is not None:
                            return _exposure_mean(
                                warped, should_cancel,
                                normalize_uint16=normalize_uint16, match_rgb=match_rgb,
                            )
            reuse = (
                scope.reuse_only()
                if isinstance(scope, _frc.ScopedCache) and (large_stack or not isinstance(frame, SourceFrame))
                else nullcontext()
            )
            no_growth = without_source_cache_growth() if large_stack else nullcontext()
            with reuse, no_growth:
                with frame_region(resolve_frame(frame, should_cancel=should_cancel)) as pixels:
                    return _exposure_mean(
                        pixels, should_cancel, normalize_uint16=normalize_uint16, match_rgb=match_rgb,
                    )

        requested_threads = 0
        if thread_count is not None:
            try:
                requested_threads = int(thread_count)
            except (TypeError, ValueError):
                requested_threads = 0
        if len(frames) == 1 or requested_threads == 1:
            means = [_measure_frame(frame) for frame in frames]
        else:
            cpu_cap = min(4, len(frames), max(1, os.cpu_count() or 1))
            if requested_threads > 0:
                cpu_cap = min(cpu_cap, requested_threads)
            # Bound concurrent exposure workers (both RAW proxy/fallback and
            # non-RAW decodes) by active RAM ceiling / ProcessBudget.
            from core.raw_proxy import estimate_raw_full_decode_bytes, estimate_raw_proxy_decode_bytes

            def _exposure_worker_bytes(f):
                if isinstance(f, (np.ndarray, RetainedFrame, PreparedFrame)):
                    return 0
                if (scope is not None and scope.get(f, should_cancel=should_cancel) is not None) or (
                    isinstance(f, SourceFrame) and f.cached_pixels() is not None
                ):
                    return 0
                chain = unwrap_raw_geometry_chain(f)
                if chain is not None:
                    root_source, _ = chain
                    return max(
                        estimate_raw_proxy_decode_bytes(root_source, 1024, is_luma=False),
                        estimate_raw_full_decode_bytes(root_source),
                    )
                return frame_resolution_bytes(f)

            worker_bytes = max((_exposure_worker_bytes(f) for f in frames), default=0)
            workers = cpu_cap
            if worker_bytes > 0:
                snap = _policy.probe_memory()
                if snap.ram_known:
                    ceiling = _policy.ram_ceiling(snap)
                    workers = max(1, min(cpu_cap, int(ceiling // max(1, worker_bytes))))
            if workers <= 1:
                means = [_measure_frame(frame) for frame in frames]
            else:
                scratch = capture_scratch()
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='openfocus-exp') as pool:
                    futures = [pool.submit(run_with_scratch, scratch, _measure_frame, frame)
                               for frame in frames]
                    try:
                        means = []
                        for fut in futures:
                            check_cancel()
                            means.append(fut.result())
                    finally:
                        for fut in futures:
                            fut.cancel()
        target = means[reference_index]
        return [_exposure_gain_for_means(mean, target) for mean in means]


    def _apply_base_correction(self, fused, input_source, exposure_gains=None,
                               deferred_exposure=False, *, should_cancel=None, thread_count=None):
        """out += LP(I_base) − LP(out)：细节层不动，基底低频对齐参考帧。

        这是用户显式选择 base_frame='last'/'first' 时的可选后处理，
        默认 'none' 不做事。参考帧本身要套用与融合输入相同的曝光增益，
        否则开启 exposure_match 后这一步会把旧的曝光又拉回来。
        """
        if fused is None or self.base_frame == "none":
            return fused
        from core.registration import _check_cancel
        from core.resource_policy import require_memory
        require_memory(fused.size * 4 * 6, user_limit=memory_budget_bytes())
        which = self.base_frame
        base = self._base_frame_image(input_source, which, exposure_gains, deferred_exposure,
                                      should_cancel=should_cancel)
        if base is None:
            return fused
        import cv2
        if self.descriptor.promotes_color:
            from fusion_methods.dct import _ensure_color_image
            base = _ensure_color_image(base)
        elif base.ndim == 3 and fused.ndim == 3:
            base = base[:, :, :fused.shape[2]]
        if base.shape[:2] != fused.shape[:2]:
            interpolation = getattr(cv2, f'INTER_{self.descriptor.resize_interpolation.upper()}')
            base = cv2.resize(base, (fused.shape[1], fused.shape[0]),
                              interpolation=interpolation)
        # OpenCV drops singleton channel axes during GaussianBlur.
        if base.ndim == 3 and base.shape[2] == 1:
            base = base[:, :, 0]
        out = fused if fused.dtype == np.float32 else fused.astype(np.float32)
        sigma = float(self.BASE_CORRECTION_SIGMA)
        _check_cancel(should_cancel)
        from utils.memory import scoped_opencv_threads

        with scoped_opencv_threads(thread_count or None):
            low_out = cv2.GaussianBlur(out, (0, 0), sigma)
            _check_cancel(should_cancel)
            low_base = cv2.GaussianBlur(base, (0, 0), sigma)
        _check_cancel(should_cancel)
        if low_base.ndim == 2 and low_out.ndim == 3:
            low_base = low_base[:, :, None]
        elif low_base.ndim == 3 and low_out.ndim == 2:
            low_base = low_base[:, :, 0]
        np.subtract(low_base, low_out, out=low_out)
        corrected = low_out.reshape(out.shape)
        np.add(out, corrected, out=corrected)
        np.clip(corrected, 0, 255, out=corrected)
        return corrected.astype(fused.dtype, copy=False)

    def _validate_dct_environment(self) -> None:
        """验证DCT融合依赖"""
        try:
            import cv2  # noqa: F401
        except ImportError as exc:  # pragma: no cover - env dependency
            raise RuntimeError(
                "DCT fusion requires OpenCV. Install it with: pip install opencv-python-headless"
            ) from exc

        if self.use_gpu and not self.descriptor.opencl:
            logger.info("DCT fusion currently runs on CPU only; switching to CPU mode.")
            self.use_gpu = False

    def _validate_transform_environment(self) -> None:
        """验证变换域融合依赖"""
        dtcwt_available = False

        dtcwt_spec = importlib.util.find_spec("dtcwt")
        if dtcwt_spec:
            importlib.import_module("dtcwt")
            dtcwt_available = True

        if not dtcwt_available:
            raise RuntimeError(
                "DTCWT fusion requires dtcwt, scipy and six. On Python 3.13+ "
                "install six, then install dtcwt==0.14.0 with --no-deps; "
                "see the user manual for the upstream NumPy constraint."
            )

    def _validate_spatial_environment(self) -> None:
        """验证空间域融合依赖"""
        if self.use_gpu and not self.descriptor.opencl:
            logger.info("%s fusion runs on CPU only; switching to CPU mode.", self.descriptor.display_name)
            self.use_gpu = False

    def _validate_ai_environment(self) -> None:
        """Verify the runtime dependency before the job chooses its device."""
        name = self.descriptor.display_name
        if not is_ai_fusion_available():
            raise RuntimeError(
                f"{name} fusion requires ONNX Runtime. Install it with: pip install onnxruntime"
            )

    
    def fuse(self,
             input_source: Union[str, List[np.ndarray]],
             img_resize: Optional[Tuple[int, int]] = None,
             should_cancel=None,
             progress_callback=None,
             *, cpu_fallback_callback=None,
             **kwargs) -> np.ndarray:
        """Fuse under one cancellable lease, including preparation and publication."""
        # A focus callback receives the merger's 2D positions and their scale.
        from core.resource_policy import heavy_job
        from core.registration import (RegistrationCancelled, deferred_alignment_timer,
                                       deferred_ecc_warp_accelerator)
        from core.frame_storage import scratch_directory
        from utils.logging_setup import log_operation, image_result_details
        from contextlib import nullcontext

        self.fusion_details = None
        inference = nullcontext()
        if self.descriptor.neural:
            from fusion_methods import neural_runtime
            inference = neural_runtime.inference_job(on_cpu_fallback=cpu_fallback_callback)
        with heavy_job(should_cancel), inference, scratch_directory(), log_operation(
                'fusion', method=self.algorithm,
                checkpoint=kwargs.get('model_path') or self.descriptor.weights,
                use_gpu=self.use_gpu, tile_enabled=self.tile_enabled) as operation:
            self._actual_device = None
            self._fallback_reasons = ()
            self.ecc_warp_device = None
            self.registration_warp_devices = {}
            self.deferred_alignment_seconds = 0.0
            try:
                for attempt in range(2):
                    try:
                        with (deferred_alignment_timer() as align_timer,
                              deferred_ecc_warp_accelerator(self.use_gpu) as warp):
                            result = self._fuse_under_lease(
                                input_source, img_resize, should_cancel, progress_callback,
                                ecc_warp=warp, **kwargs)
                    except MemoryError:
                        if (attempt or self.algorithm != 'stackmffv4'
                                or not neural_runtime.reclaim_reused_v4_cuda_worker()):
                            raise
                    else:
                        break
                    # Replan after the failed attempt's arrays and CUDA process are gone.
                    log_debug('v4_retry_after_releasing_cuda_worker')
                    neural_runtime.start_inference_job()
            except RegistrationCancelled:
                operation.cancel()
                raise
            self.deferred_alignment_seconds = align_timer.elapsed
            if align_timer.warps:
                _profile().set('deferred_alignment', seconds=round(align_timer.elapsed, 6),
                               warps=align_timer.warps)
            if warp is not None and warp.gpu_warps:
                self.ecc_warp_device = ('CPU / ' if warp.cpu_warps else '') + warp.device_name
                self.registration_warp_devices = warp.devices_by_method
                _profile().set('ecc_warp', device=self.ecc_warp_device,
                               accelerated=warp.gpu_warps, cpu=warp.cpu_warps)
                log_action('deferred_ecc_warp', device=self.ecc_warp_device,
                           accelerated=warp.gpu_warps, cpu=warp.cpu_warps)
            cpu_fallback = False
            if self.descriptor.neural:
                self._actual_device = neural_runtime.actual_device_report()
                diagnostics = neural_runtime.device_diagnostics()
                self._fallback_reasons = diagnostics['fallback_reasons']
                cpu_fallback = diagnostics['fallback_cpu']
            if self.fusion_details is not None:
                self.fusion_details = replace(
                    self.fusion_details, device=self._actual_device or 'CPU',
                    cpu_fallback=cpu_fallback, fallback_reasons=self._fallback_reasons)
            log_action('fusion_result', method=self.algorithm,
                       checkpoint=kwargs.get('model_path') or self.descriptor.weights,
                       device=self._actual_device or 'CPU', **image_result_details(result))
            return result

    def _fuse_under_lease(self, input_source, img_resize, should_cancel,
                          progress_callback, *, ecc_warp=None, **kwargs):
        from core import resource_policy as policy
        from core.registration import RegistrationCancelled

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()

        check_cancel()
        from core.source_frames import SOURCE_CACHE
        SOURCE_CACHE.adapt_to_memory()
        self._tile_grid = None
        supplied = kwargs.pop('parameters', None)
        values = dict(self.fusion_parameters)
        if supplied is not None:
            resolve_fusion_parameters(self.algorithm, supplied)
            values.update(supplied)
        parameter_keys = {parameter.key for parameter in self.descriptor.parameters}
        for key in tuple(kwargs):
            if key in parameter_keys:
                values[key] = kwargs.pop(key)
        mask_regions = kwargs.pop('mask_regions', ())
        mask_focus = []
        focus_callback = kwargs.get('focus_callback')
        if mask_regions and focus_callback is not None:
            def capture_mask_focus(positions, scale):
                mask_focus[:] = [positions, scale]

            kwargs['focus_callback'] = capture_mask_focus
        runtime_keys = {'thread_count', 'model_path', 'execution_plan', 'block_size',
                        'focus_callback', 'live_preview'}
        unknown = set(kwargs) - runtime_keys
        if unknown:
            raise ValueError(f'Unknown fusion parameters: {sorted(unknown)}')
        live_preview = kwargs.pop('live_preview', None)
        parameters = resolve_fusion_parameters(self.algorithm, values)
        kwargs.update(parameters)
        is_dct = self.descriptor.runner == get_fusion('dct').runner
        if is_dct:
            if img_resize is not None:
                raise ValueError("DCT fusion does not support dynamic resizing. Resize images before processing.")
            if 'block_size' in kwargs:
                kwargs['block_size'] = max(2, int(kwargs['block_size']))
        native_codes = self.algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
        streaming_sources = self.descriptor.streaming_sources
        native_neural_tiles = False
        if streaming_sources and isinstance(input_source, str) and os.path.isdir(input_source):
            from core.source_frames import scan_source
            exts = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')
            paths = [os.path.join(input_source, name) for name in
                     sorted(os.listdir(input_source), key=natural_sort_key)
                     if name.lower().endswith(exts)]
            input_source = []
            for path in paths:
                check_cancel()
                input_source.extend(scan_source(path, header_only=True, should_cancel=check_cancel))
        # Inspect each frame under an admission check before directory materialisation.
        if isinstance(input_source, str) and os.path.isdir(input_source):
            exts = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp',
                    '.tif', '.tiff', '.bmp')
            names = [f for f in sorted(os.listdir(input_source), key=natural_sort_key)
                     if f.lower().endswith(exts)]
            if not names:
                raise ValueError(f"No image files found in directory: {input_source}")
            from core.image_loader import admit_image_decode, decode_image
            from core.frame_storage import estimate_fusion_space, select_scratch
            from core.source_frames import scratch_source_headers

            paths = [os.path.join(input_source, name) for name in names]
            # Some decoders support formats whose headers are unavailable to
            # the scanner. Remaining allocations are checked individually.
            headers = scratch_source_headers(paths, should_cancel)
            input_bytes = sum(frame.nbytes for frame in headers)
            if headers:
                staging = estimate_fusion_space(headers, self.exposure_match)
                select_scratch(input_bytes, paths,
                               preferred_size=input_bytes + staging)
            frame_specs = []
            first = None
            frames = []
            for name in names:
                check_cancel()
                path = os.path.join(input_source, name)
                admit_image_decode(path, user_limit=memory_budget_bytes())
                frame = decode_image(path)
                if frame is None:
                    raise RuntimeError(f"Unable to read image: {name}")
                frame_specs.append((frame.size, frame.dtype))
                frames.append(store_frame(frame))
                if first is None:
                    first = frames[-1]
            del frame
            input_source = frames
            count = len(frames)
        elif isinstance(input_source, (list, tuple)) and len(input_source):
            if streaming_sources:
                input_source = list(input_source)
                from core.frame_storage import estimate_fusion_space
                from core.source_frames import select_frame_scratch
                snapshot_bytes = 0
                if self.descriptor.neural and self.tile_enabled:
                    snapshot_bytes = sum(frame.nbytes for frame in input_source)
                    prepared_bytes = (4 * sum(frame.size for frame in input_source)
                                      if any(frame.dtype == np.uint16 for frame in input_source)
                                      else snapshot_bytes)
                    native_neural_tiles = img_resize is None and prepared_bytes > _PREPARED_CACHE_BYTES
                    if not native_neural_tiles:
                        snapshot_bytes += estimate_fusion_space(input_source, self.exposure_match)
                elif self.algorithm == 'openfocus_b':
                    # Prefer a volume that can hold prepared sources and global maps.
                    snapshot_bytes = (sum(frame.nbytes for frame in input_source)
                                      + input_source[0].shape[0] * input_source[0].shape[1] * 48)
                select_frame_scratch(input_source,
                    preferred_size=snapshot_bytes if self.descriptor.neural else
                                   estimate_fusion_space(input_source, self.exposure_match) + snapshot_bytes,
                    should_cancel=should_cancel)
            else:
                from core.frame_storage import estimate_fusion_space
                from core.source_frames import materialize_frames
                with _profile().stage('materialize'):
                    input_source = materialize_frames(
                        input_source, should_cancel,
                        preferred_staging_bytes=estimate_fusion_space(input_source, self.exposure_match),
                        thread_count=kwargs.get('thread_count', 0),
                        resource_preference=self.resource_preference)
            first = input_source[0]
            count = len(input_source)
            frame_specs = [(frame.size, frame.dtype) for frame in input_source]
            from core.image_loader import _has_transparency, UnsupportedTransparency
            def validate_alpha(pixels):
                if _has_transparency(pixels):
                    raise UnsupportedTransparency("Transparent frames require the CLI PNG workflow")
                return pixels[:, :, :3]

            for index, frame in enumerate(input_source):
                check_cancel()
                if frame.ndim == 3 and frame.shape[2] == 4:
                    if streaming_sources:
                        from core.source_frames import process_frame
                        input_source[index] = process_frame(frame, validate_alpha,
                                                           shape=frame.shape[:2] + (3,),
                                                           should_cancel=should_cancel, scratch_bytes=0)
                    else:
                        validate_alpha(frame)
        else:
            raise ValueError("Fusion requires a non-empty image stack or directory")

        if not self.use_gpu and self.algorithm in ('openfocus_b', 'openfocus_c'):
            from fusion_methods._depth_kernel import prepare_depth_kernel
            smoothing = kwargs['smoothing']
            prepare_depth_kernel(guided=smoothing is None or smoothing > 0,
                                 should_cancel=should_cancel)

        h, w = first.shape[:2]
        spec = self.descriptor
        exposure_reference = self.exposure_reference_for(count)
        processed_reference = exposure_reference
        if exposure_reference is not None and spec.sort_frames and self.sort_mode == 'desc':
            processed_reference = count - 1 - exposure_reference
        width, height = ((int(img_resize[0]), int(img_resize[1])) if img_resize
                         else (w, h))
        needs_tiles = False
        if spec.runner == get_fusion('dtcwt').runner and img_resize is None:
            from fusion_methods.dtcwt import _check_spatial_shapes
            _check_spatial_shapes(input_source)
        if self.tile_enabled and spec.external_tiling_supported:
            if spec.tile_decider:
                device = 'CPU'
                if spec.neural:
                    from fusion_methods.neural_runtime import resolve_job_device
                    device = resolve_job_device(self.use_gpu, linear_layers=self.algorithm == 'stackmffv4',
                                                model_path=kwargs.get('model_path'))
                tile_context = {}
                if spec.tile_on_memory_pressure:
                    from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
                    overhead = (max(frame_resolution_bytes(frame) for frame in input_source)
                                + source_cache_growth_bytes(input_source)) if streaming_sources else 0
                    tile_context = {'parameters': kwargs, 'memory_overhead': overhead}
                needs_tiles = resolve_runner(spec.tile_decider)(
                    input_source, self.tile_threshold, height=height, width=width,
                    device=device, **tile_context)
            elif spec.external_tiling_default or self.tile_threshold != _DEFAULT_TILE_THRESHOLD:
                needs_tiles = max(height, width) > self.tile_threshold
        identity_sources = input_source
        resize_for_tiles = (self.tile_enabled and needs_tiles and img_resize is not None
                            and self.algorithm not in ('openfocus_b', 'openfocus_c'))
        from core.frame_resolution_cache import NATIVE_PREPARED_FRAME_LIMIT_BYTES
        from core.source_frames import NativePreparedCache, TileExposureCache
        has_uint16 = any(frame.dtype == np.uint16 for frame in input_source)
        native_neural_tiles = native_neural_tiles and needs_tiles
        # Small V3/V4 stacks can use the same per-crop exposure path as large stacks.
        tile_raw_exposure = (self.algorithm in ('stackmffv3', 'stackmffv4') and self.exposure_match
                             and self.tile_enabled and needs_tiles and img_resize is None
                             and has_uint16)
        cached_preparation = self.prepared_cache
        cached_gains = None
        native_sources = None
        preparation_options = (self.exposure_match, self.sort_mode, img_resize,
                               processed_reference, self.exposure_match and self.exposure_match_rgb)
        if (self.algorithm == 'openfocus_b' and self.retain_preparation
                and sum(frame.nbytes for frame in input_source) + h * w
                <= NATIVE_PREPARED_FRAME_LIMIT_BYTES):
            native_sources = NativePreparedCache.source_identities(identity_sources, should_cancel)
        reuse_native = (isinstance(cached_preparation, NativePreparedCache)
                        and cached_preparation.options == preparation_options
                        and cached_preparation.matches(native_sources))
        native_cache = cached_preparation if reuse_native else None
        if isinstance(cached_preparation, NativePreparedCache):
            if not reuse_native:
                cached_preparation = self.prepared_cache = None
            else:
                cached_preparation = cached_preparation.frames
                log_action('fusion_b_preparation_reused', frames=len(cached_preparation))
        elif (isinstance(cached_preparation, TileExposureCache)
              and cached_preparation.options == preparation_options
              and (cached_preparation.gains is not None) == tile_raw_exposure):
            cached_gains = cached_preparation.gains
            cached_preparation = cached_preparation.frames
        else:
            cached_preparation = self.prepared_cache = None
        deferred_exposure = tile_raw_exposure or (
            (not streaming_sources or native_neural_tiles) and self.tile_enabled and needs_tiles
            and isinstance(input_source, list) and not resize_for_tiles
            and (img_resize is None or self.algorithm not in ('openfocus_b', 'openfocus_c')))
        # Retain prepared pixels on disk; color conversion/gain scratch is
        # bounded by rows and cancellation is checked between strips.
        native_u16_algo = (
            self.algorithm in ('dct', 'guided_filter', 'gfgfgf', 'dtcwt')
            and img_resize is None
            and all(frame.dtype in (np.uint8, np.uint16, np.float32)
                    for frame in input_source)
        )
        native_u16_backend = native_codes or (native_u16_algo and not self.exposure_match)
        normalize_sources = not deferred_exposure and not native_u16_backend and has_uint16
        # Exposure matching converts a streamed frame to float32 in the strips
        # it scales, and measures its gains on the same normalized strips, so
        # a matched stack never stores a normalized intermediate.
        normalize_with_gain = normalize_sources and streaming_sources and self.exposure_match
        preparation = 0
        for frame in input_source:
            strip_size = min(frame.shape[0], 128) * int(np.prod(frame.shape[1:]))
            # Statistics and normalization need one float32 strip. Applying a
            # gain also holds the integer result while the float32 strip is
            # live; normalized sources instead remain float32 mapped frames.
            scratch_itemsize = 4
            if (self.exposure_match and not deferred_exposure and not normalize_sources
                    and frame.dtype in (np.uint8, np.uint16)):
                scratch_itemsize += frame.dtype.itemsize
            preparation = max(preparation, strip_size * scratch_itemsize)
        policy.require_memory(preparation, user_limit=memory_budget_bytes())
        check_cancel()
        # Sorting fixes the reference end before exposure and tile dispatch.
        if not reuse_native:
            with _profile().stage('sort'):
                input_source = self._maybe_sort_input(input_source, should_cancel)
        reuse_preparation = reuse_native or (
            cached_preparation is not None and spec.neural and self.tile_enabled
            and needs_tiles and streaming_sources and (tile_raw_exposure or not native_neural_tiles))
        before_snapshot = input_source
        large_native_stack = native_codes and sum(frame.nbytes for frame in input_source) > _PREPARED_CACHE_BYTES
        if not reuse_preparation and (native_neural_tiles or large_native_stack
                                      or (streaming_sources and not native_codes)):
            from core.source_frames import map_native_rgb_tiffs
            with _profile().stage('prepare_tile_sources'):
                input_source = map_native_rgb_tiffs(input_source, should_cancel)
        if native_neural_tiles and not reuse_preparation:
            from contextlib import nullcontext
            from core.frame_resolution_cache import ScopedCache, current
            from core.source_frames import frame_has_mapped_pixels, is_direct_rgb_tiff, materialize_for_repeated_access
            scope = current()
            already_mapped = all(
                frame_has_mapped_pixels(frame) or is_direct_rgb_tiff(frame)
                or (isinstance(scope, ScopedCache) and scope.enabled and not scope.read_only
                    and scope.get(frame, should_cancel=should_cancel) is not None)
                for frame in input_source
            )
            if not already_mapped:
                before_snapshot = input_source
                cache_guard = scope.reuse_only() if isinstance(scope, ScopedCache) else nullcontext()
                with cache_guard, _profile().stage('snapshot_tile_sources'):
                    input_source = materialize_for_repeated_access(
                        input_source, should_cancel, thread_count=kwargs.get('thread_count', 0),
                        resource_preference=self.resource_preference,
                        progress_callback=getattr(progress_callback, 'preparation', None))
        if reuse_preparation:
            from core.source_frames import validate_frame_source
            for frame in identity_sources:
                check_cancel()
                validate_frame_source(frame)
            input_source = cached_preparation
        # Every backend receives one common intensity domain before exposure
        # matching and resizing. Spatial tiles may defer the same conversion to
        # crops, but whole-image neural calls must not mix 0-65535 and 0-255.
        normalized_owned = set()
        if reuse_preparation:
            pass
        elif normalize_sources and streaming_sources:
            if not normalize_with_gain:
                from core.source_frames import normalize_frames
                input_source = normalize_frames(input_source, should_cancel)
        elif normalize_sources:
            normalized_frames = []
            for frame in input_source:
                check_cancel()
                if frame.dtype == np.float32:
                    normalized_frames.append(frame)
                    continue
                normalized = create_frame(frame.shape, np.float32)
                for y in range(0, frame.shape[0], 128):
                    check_cancel()
                    strip = frame[y:y + 128].astype(np.float32)
                    if frame.dtype == np.uint16:
                        strip *= 255.0 / 65535.0
                    normalized[y:y + 128] = strip
                    del strip
                normalized_frames.append(normalized)
                normalized_owned.add(id(normalized))
            input_source = normalized_frames
            del normalized
        requested_thread_count = kwargs.get('thread_count')
        can_proxy_b_depth = False
        if (streaming_sources and self.algorithm == 'openfocus_b'
                and img_resize is None and min(h, w) >= 256
                and not self.retain_preparation and not self.retain_aligned_pixels):
            from core.frame_resolution_cache import current as _current_cache
            from core.raw_proxy import unwrap_raw_geometry_chain
            _scope_now = _current_cache()
            can_proxy_b_depth = all(
                not isinstance(frame, np.ndarray)
                and (_scope_now is None or _scope_now.get(frame, should_cancel=should_cancel) is None)
                and not (hasattr(frame, 'cached_pixels') and frame.cached_pixels() is not None)
                and unwrap_raw_geometry_chain(frame) is not None
                for frame in input_source
            )
        single_pass_native_reuse = (
            streaming_sources
            and not self.retain_aligned_pixels
            and (self.algorithm in ('openfocus_a', 'openfocus_c') or can_proxy_b_depth)
        )

        exposure_gains_ = None
        if reuse_preparation:
            exposure_gains_ = cached_gains
        elif self.exposure_match and native_codes:
            from contextlib import nullcontext
            from core.frame_resolution_cache import ScopedCache, current, within_retention_limit
            from core.raw_proxy import (
                apply_proxy_geometry_ops,
                decode_raw_rgb_proxy,
                unwrap_raw_geometry_chain,
            )
            from core.registration import deferred_warp_threads
            from core.source_frames import (
                PreparedFrame,
                RetainedFrame,
                _ExposureGain,
                _exposure_workspace_bytes,
                match_exposure_frames,
                process_frame,
            )
            from utils.image_utils import _exposure_mean

            scope = current()
            reuse_scope = (
                scope.reuse_only()
                if (single_pass_native_reuse and isinstance(scope, ScopedCache))
                else nullcontext()
            )
            with reuse_scope, _profile().stage('exposure_gains'), deferred_warp_threads(
                    policy.native_thread_ceiling(self.resource_preference, kwargs.get('thread_count'))):
                ref_frame = (
                    input_source[processed_reference]
                    if processed_reference is not None and isinstance(input_source, list)
                    else None
                )
                proxy_target = None
                if (ref_frame is not None and not isinstance(ref_frame, (np.ndarray, RetainedFrame, PreparedFrame))
                        and (scope is None or scope.get(ref_frame, should_cancel=should_cancel) is None)):
                    chain = unwrap_raw_geometry_chain(ref_frame)
                    if chain is not None:
                        root_source, ops = chain
                        proxy_rgb = decode_raw_rgb_proxy(
                            root_source, 1024, dtype=root_source.dtype, should_cancel=should_cancel,
                        )
                        if proxy_rgb is not None:
                            warped_rgb = apply_proxy_geometry_ops(
                                proxy_rgb, root_source.shape, ops, should_cancel=should_cancel,
                            )
                            del proxy_rgb
                            if warped_rgb is not None:
                                proxy_target = _exposure_mean(
                                    warped_rgb, should_cancel,
                                    normalize_uint16=True,
                                    match_rgb=self.exposure_match_rgb,
                                )
                if proxy_target is not None:
                    store_sources = within_retention_limit(input_source) and not single_pass_native_reuse
                    input_source = [
                        process_frame(
                            frame,
                            _ExposureGain(1.0 if frame is ref_frame else None, proxy_target, should_cancel),
                            store_source=store_sources,
                            should_cancel=should_cancel,
                            scratch_bytes=frame.nbytes + _exposure_workspace_bytes(frame),
                        )
                        for frame in input_source
                    ]
                else:
                    input_source = match_exposure_frames(
                        input_source, should_cancel, reference_index=processed_reference,
                        match_rgb=self.exposure_match_rgb)
        elif self.exposure_match:
            from core.registration import deferred_warp_threads
            with _profile().stage('exposure_gains'), deferred_warp_threads(
                    policy.native_thread_ceiling(self.resource_preference, kwargs.get('thread_count'))):
                exposure_gains_ = self._exposure_gains_for_source(
                    input_source, should_cancel, reference_index=processed_reference,
                    normalize_uint16=deferred_exposure or native_u16_backend or normalize_with_gain,
                    thread_count=kwargs.get('thread_count'))
            check_cancel()
            if streaming_sources and not deferred_exposure:
                from dataclasses import replace as _replace_dc
                from core.source_frames import ProcessedFrame, exposure_frames
                skip_gain_norm = native_u16_algo and all(g == 1.0 for g in exposure_gains_)
                input_source = exposure_frames(input_source, exposure_gains_, should_cancel,
                                               normalize=normalize_with_gain and not skip_gain_norm)
                if not self.retain_aligned_pixels:
                    # The exposure-matched frame itself is cached by ScopedCache
                    # for Pass 2; skip writing transient crop/warp sources.
                    input_source = [
                        _replace_dc(f, store_source=False) if type(f) is ProcessedFrame else f
                        for f in input_source
                    ]
            elif exposure_gains_ is not None and isinstance(input_source, list) and not deferred_exposure:
                matched = []
                for frame, gain in zip(input_source, exposure_gains_):
                    check_cancel()
                    if gain == 1.0:
                        matched.append(frame)
                        continue
                    # Only newly normalized maps belong exclusively to this
                    # render. Borrowed sources must remain unchanged for retouch.
                    adjusted = (frame if id(frame) in normalized_owned
                                else create_frame(frame.shape, frame.dtype))
                    for y in range(0, frame.shape[0], 128):
                        check_cancel()
                        adjusted[y:y + 128] = apply_exposure_gain(frame[y:y + 128], gain)
                    matched.append(adjusted)
                input_source = matched
        if (spec.neural and self.tile_enabled and needs_tiles and streaming_sources
                and not (reuse_preparation or native_neural_tiles)):
            from core.source_frames import materialize_for_repeated_access
            before_snapshot = input_source
            input_source = materialize_for_repeated_access(
                input_source, should_cancel, thread_count=kwargs.get('thread_count', 0),
                resource_preference=self.resource_preference,
                progress_callback=getattr(progress_callback, 'preparation', None))
        if (spec.neural and self.tile_enabled and needs_tiles and streaming_sources
                and not reuse_preparation and getattr(self, 'retain_preparation', False)
                and sum(frame.nbytes for frame in input_source) <= _PREPARED_CACHE_BYTES):
            if tile_raw_exposure:
                from core.source_frames import frame_has_mapped_pixels, is_direct_rgb_tiff
                if all(frame_has_mapped_pixels(frame) or is_direct_rgb_tiff(frame) for frame in input_source):
                    self.prepared_cache = TileExposureCache(
                        input_source, tuple(exposure_gains_), preparation_options)
            elif not native_neural_tiles and input_source is not before_snapshot:
                self.prepared_cache = TileExposureCache(input_source, None, preparation_options)
        if native_codes and streaming_sources and not reuse_native:
            from contextlib import nullcontext
            from core.frame_resolution_cache import ScopedCache, current
            from core.frame_storage import ScratchSpaceError
            from core.source_frames import (PreparedFrame, ProcessedFrame, SOURCE_CACHE, SourceFrame,
                                            frame_resolution_bytes, is_direct_rgb_tiff,
                                            materialize_for_repeated_access, source_cache_growth_bytes,
                                            without_source_cache_growth)
            indices = []
            for index, frame in enumerate(input_source):
                original = frame
                while isinstance(original, ProcessedFrame):
                    original = original.source
                if isinstance(original, SourceFrame):
                    indices.append(index)
            # B can read a source twice. A and C stage only when the serial
            # fusion working set cannot coexist with resolving one frame.
            method_b = self.algorithm == 'openfocus_b'
            required = stage = method_b and self.tile_enabled and needs_tiles and img_resize is None
            if indices and not required:
                fixed, worker = resolve_runner(spec.resource_estimator)(
                    max(h, height), max(w, width), kwargs, count)
                decode = max(frame_resolution_bytes(frame) for frame in input_source)
                budget = memory_budget_bytes()
                openfocus_native_family = self.algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
                if openfocus_native_family:
                    # OpenFocus A/B/C stream without retaining decoded sources and
                    # spill large transient planes above the shared frame RAM cap.
                    cache_growth = 0
                    if (img_resize is None
                            and all(frame.dtype in (np.uint8, np.uint16) for frame in input_source)):
                        worker = min(worker, policy.frame_ram_budget(policy.probe_memory()))
                else:
                    cache_growth = source_cache_growth_bytes(input_source)
                required = fixed + worker + decode + cache_growth > budget
                # Stage decodes that cannot fit the frame cache even on a
                # machine that has spare RAM at the start of this render, or
                # processed disk stacks in OpenFocus B when scratch space is
                # healthy and total footprint stays within the cache ceiling.
                from core import frame_storage
                from core.frame_resolution_cache import NATIVE_PREPARED_FRAME_LIMIT_BYTES
                expensive_decode = max(128 * 1024 ** 2, min(budget // 4, FRAME_RAM_BUDGET_BYTES))
                total_disk_bytes = (
                    sum(int(getattr(input_source[index], 'nbytes', 0)) for index in indices)
                    if method_b else 0
                )
                has_processed_disk = (
                    method_b
                    and 32 * 1024 * 1024 <= total_disk_bytes <= NATIVE_PREPARED_FRAME_LIMIT_BYTES
                    and any(isinstance(input_source[index], ProcessedFrame) for index in indices)
                    and frame_storage.assess_scratch(0, total_disk_bytes, 0).get('status') == 'ok'
                )
                snapshot_proxy_b = can_proxy_b_depth
                if not snapshot_proxy_b and method_b and img_resize is None and h >= 256 and w >= 256 and not self.retain_preparation:
                    from core.raw_proxy import unwrap_raw_geometry_chain
                    snapshot_proxy_b = all(
                        unwrap_raw_geometry_chain(frame) is not None for frame in input_source
                    )
                if snapshot_proxy_b:
                    # Depth map uses half-res RAW proxies, so active merge frames
                    # are decoded at full resolution only once.
                    stage = required
                else:
                    stage = required or has_processed_disk or (
                        method_b and decode > expensive_decode and any(
                            frame_resolution_bytes(input_source[index]) > expensive_decode
                            for index in indices
                        )
                    )
            if indices and stage:
                sources = [input_source[index] for index in indices]
                scope = current()
                cache_access = (scope.reuse_only() if isinstance(scope, ScopedCache)
                                and (large_native_stack or not self.retain_aligned_pixels)
                                else nullcontext())
                try:
                    # Borrow decoded sources already in the resolution scope
                    # without writing one-use intermediates.
                    # Large stacks serialize full-frame warps and exposure
                    # matching while keeping row-level parallelism.
                    with (cache_access, without_source_cache_growth(),
                          _profile().stage('snapshot_openfocus_b' if method_b else 'snapshot_native_sources')):
                        prepared = materialize_for_repeated_access(
                            sources, should_cancel, thread_count=kwargs.get('thread_count', 0),
                            resource_preference=self.resource_preference,
                            progress_callback=getattr(progress_callback, 'preparation', None),
                            required=required, staging_bytes=height * width * 48,
                            parallel_processed=not large_native_stack)
                except ScratchSpaceError:
                    if required:
                        raise
                    log_debug('fusion_b_snapshots_skipped', reason='scratch write failed')
                    prepared = sources
                if prepared is not sources:
                    if ecc_warp is not None:
                        # Release the staging workspace before admitting fusion's GPU planes.
                        ecc_warp.close()
                    input_source = list(input_source)
                    for index, frame in zip(indices, prepared):
                        input_source[index] = frame
                    SOURCE_CACHE.clear()
                if native_sources is not None and all(
                        isinstance(frame, PreparedFrame) or is_direct_rgb_tiff(frame)
                        for frame in input_source):
                    native_cache = NativePreparedCache(input_source, native_sources, preparation_options)
        if (streaming_sources and not native_codes and not spec.neural
                and not self.retain_aligned_pixels and not mask_regions
                and min(h, w) >= 256 and requested_thread_count != 1):
            with _profile().stage('prepare_streaming_stack'):
                input_source = _materialize_streaming_stack(input_source, should_cancel)
        tile_source, tile_resize = input_source, img_resize
        if resize_for_tiles:
            # Match the whole backend: normalize/sort/exposure above, then
            # resize each complete source once before constructing its grid.
            # Keep the original prepared stack as the base-correction source.
            with _profile().stage('resize_sources'):
                tile_source = self._resize_tile_sources(input_source, img_resize, should_cancel)
            tile_resize = None



        check_cancel()
        if self.algorithm == 'stackmffv2' and self.tile_enabled and needs_tiles:
            result = self._fuse_stackmffv2(
                tile_source, tile_resize, should_cancel=should_cancel,
                progress_callback=progress_callback, tile_size=self.tile_block_size,
                tile_overlap=self.tile_overlap,
                exposure_gains=exposure_gains_ if deferred_exposure else None,
                source_all_uint8=all(dtype == np.uint8 for _, dtype in frame_specs),
                **kwargs)
        elif (self.tile_enabled and needs_tiles and
                (tile_resize is None or self.algorithm not in ('openfocus_b', 'openfocus_c'))):
            kws = dict(kwargs)
            algorithm_block = kws.pop('block_size', 8 if is_dct else None)
            if spec.depth is None or not spec.depth.render_attached:
                kws.pop('focus_callback', None)
            with _profile().stage('tiled'):
                result = self._fuse_tiled(
                    tile_source, algorithm=self.algorithm, img_resize=tile_resize,
                    block_size=self.tile_block_size, overlap=self.tile_overlap,
                    should_cancel=should_cancel, progress_callback=progress_callback,
                    exposure_gains=exposure_gains_ if deferred_exposure else None,
                    deferred_exposure=deferred_exposure,
                    algorithm_block_size=algorithm_block if is_dct else None,
                    source_all_uint8=all(dtype == np.uint8 for _, dtype in frame_specs),
                    live_preview=live_preview if spec.supports_live_preview else None,
                    **kws)
        else:
            check_cancel()
            if not spec.neural:
                height = max(h, img_resize[1]) if img_resize else h
                width = max(w, img_resize[0]) if img_resize else w
                openfocus_native_family = self.algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
                estimates = {}
                fixed = per_worker = decode_peak = 0
                if spec.resource_estimator:
                    fixed, per_worker = resolve_runner(spec.resource_estimator)(height, width, kwargs, count)
                    if streaming_sources:
                        from core.source_frames import (frame_resolution_bytes,
                                                        source_cache_growth_bytes)
                        if (openfocus_native_family and img_resize is None
                                and all(frame.dtype in (np.uint8, np.uint16)
                                        for frame in input_source)):
                            # OpenFocus A/B/C spill large transient planes to disk above
                            # the shared frame RAM cap; device passes admit separately.
                            per_worker = min(per_worker, policy.frame_ram_budget(policy.probe_memory()))
                        decode_peak = max(frame_resolution_bytes(frame) for frame in input_source)
                        per_worker += decode_peak
                        if not openfocus_native_family:
                            fixed += source_cache_growth_bytes(input_source)
                    estimates = {'fixed_bytes': fixed, 'per_worker_bytes': per_worker}
                workload = policy.Workload(
                    algorithm=self.algorithm, frames=count,
                    height=height, width=width, channels=3, itemsize=np.dtype(first.dtype).itemsize,
                    outer_tasks=count if spec.parallel_frames else 1, **estimates,
                )
                try:
                    plan = policy.plan_execution(
                        workload,
                        preference=self.resource_preference,
                        user_threads=kwargs.get('thread_count'),
                        ram_budget_override=memory_budget_bytes(),
                    )
                except policy.ResourceLimitError:
                    # Resizing keeps both the source and resized planes in RAM.
                    if (img_resize is not None or not openfocus_native_family
                            or not policy.probe_memory().ram_known):
                        raise
                    import gc
                    from core.source_frames import SOURCE_CACHE

                    SOURCE_CACHE.clear()
                    gc.collect()
                    budget_now = memory_budget_bytes()
                    if budget_now <= 0:
                        raise
                    min_fixed = fixed
                    if streaming_sources:
                        min_worker = max(1, decode_peak or min(per_worker, min(height, 128) * width * 64))
                    else:
                        min_worker = max(1, min(per_worker, min(height, 128) * width * 64))
                    if min_fixed + min_worker > budget_now:
                        raise
                    plan = policy.plan_execution(
                        policy.Workload(
                            algorithm=self.algorithm, frames=count,
                            height=height, width=width, channels=3,
                            itemsize=np.dtype(first.dtype).itemsize,
                            outer_tasks=1, fixed_bytes=min_fixed, per_worker_bytes=min_worker,
                        ),
                        preference=self.resource_preference,
                        user_threads=1,
                        ram_budget_override=budget_now,
                    )
                    log_action(
                        'openfocus_low_ram_degrade', algorithm=self.algorithm,
                        required_bytes=min_fixed + min_worker, budget_bytes=budget_now,
                    )
                # OpenFocus admits the whole serial reconstruction here, then
                # admits its independent FirstPass producers separately. Its
                # global smoothing/pyramid maps are not live per producer.
                kwargs['thread_count'] = (plan.native_threads if openfocus_native_family else plan.workers)
                if spec.ordered_plan:
                    kwargs['execution_plan'] = plan
            kwargs['should_cancel'] = should_cancel
            kwargs['progress_callback'] = progress_callback
            if spec.supports_live_preview and live_preview is not None:
                kwargs['live_preview'] = live_preview
            from contextlib import nullcontext
            cache_access = nullcontext()
            if single_pass_native_reuse:
                # A successful pass consumes each source once. Borrow ECC's
                # existing decode snapshots without writing one-use pixels.
                # A GPU failure can still restart C from its source descriptors.
                from core.frame_resolution_cache import ScopedCache, current
                scope = current()
                if isinstance(scope, ScopedCache):
                    cache_access = scope.reuse_only()
            run_input = input_source
            prefetcher = None
            if (streaming_sources and self.algorithm in ('openfocus_a', 'openfocus_c')
                    and not mask_regions and requested_thread_count != 1):
                run_input, prefetcher = _prepare_raw_prefetch_sources(
                    input_source,
                    should_cancel,
                    image_shape=(h, w),
                    use_gpu=bool(self.use_gpu),
                    allow_pool=True,
                    requested_thread_count=requested_thread_count,
                )
            with cache_access, _profile().stage('full_frame'):
                if prefetcher is not None:
                    prefetcher.start()
                try:
                    result = resolve_runner(spec.runner)(self, run_input, img_resize, **kwargs)
                finally:
                    if prefetcher is not None:
                        prefetcher.close()

        check_cancel()
        from contextlib import nullcontext as _nullcontext
        base_cache_access = _nullcontext()
        if single_pass_native_reuse:
            from core.frame_resolution_cache import ScopedCache, current
            scope = current()
            if isinstance(scope, ScopedCache):
                base_cache_access = scope.reuse_only()
        with base_cache_access, _profile().stage('base_correction'):
            result = self._apply_base_correction(result, input_source, exposure_gains_,
                                                 deferred_exposure, should_cancel=should_cancel,
                                                 thread_count=kwargs.get('thread_count'))
        if mask_regions:
            from core.masked_fusion import compose_masked_fusion

            with _profile().stage('fusion_masks', resources=True):
                result = compose_masked_fusion(
                    self, result, input_source, mask_regions, parameters,
                    reverse=spec.sort_frames and self.sort_mode == 'desc',
                    gains=exposure_gains_ if deferred_exposure else None,
                    focus=mask_focus, focus_callback=focus_callback,
                    progress_callback=progress_callback, should_cancel=should_cancel,
                    ecc_warp=ecc_warp, thread_count=kwargs.get('thread_count'),
                    model_path=kwargs.get('model_path'),
                    algorithm_block_size=kwargs.get('block_size') if is_dct else None)
        check_cancel()
        if streaming_sources:
            from core.source_frames import validate_frame_source
            for frame in identity_sources:
                check_cancel()
                validate_frame_source(frame)
        if native_cache is not None:
            self.prepared_cache = (native_cache if native_cache.matches(
                NativePreparedCache.source_identities(identity_sources, should_cancel)) else None)
        result = result if is_mapped_frame(result) else store_frame(result)
        options = [('exposure_match', self.exposure_match), ('base_frame', self.base_frame)]
        if exposure_reference is not None:
            options.extend((('exposure_reference_index', exposure_reference),
                            ('exposure_match_rgb', self.exposure_match_rgb)))
        if spec.sort_frames:
            options.append(('reverse_order', self.sort_mode == 'desc'))
        tile_request = (self.tile_block_size, self.tile_overlap) if self._tile_grid else None
        self.fusion_details = FusionDetails(
            self.algorithm, (width, height), tuple(parameters.items()), tuple(options),
            self._tile_grid, tile_request=tile_request)
        return result
    
    def _fuse_guided_filter(self, 
                            input_source: Union[str, List[np.ndarray]], 
                            img_resize: Optional[Tuple[int, int]] = None,
                            kernel_size: int = 31,
                            **kwargs) -> np.ndarray:
        """
        引导滤波融合
        
        Args:
            input_source: 图像源
            img_resize: 目标尺寸
            kernel_size: 引导滤波中使用的均值滤波核大小 (需为奇数)
        
        Returns:
            融合后的图像
        """
        from fusion_methods.gff import gff_impl

        thread_count = kwargs.get('thread_count', None)
        return gff_impl(
            input_source,
            img_resize,
            kernel_size=kernel_size,
            thread_count=thread_count,
            should_cancel=kwargs.get('should_cancel'),
            progress_callback=kwargs.get('progress_callback'),
            use_gpu=self.use_gpu,
            device_callback=self._record_openfocus_device,
        )

    def _fuse_dct(self,
                  input_source: Union[str, List[np.ndarray]],
                  img_resize: Optional[Tuple[int, int]] = None,
                  block_size: int = 8,
                  kernel_size: int = 7,
                  **kwargs) -> np.ndarray:
        """
        DCT 方差融合

        Args:
            input_source: 图像源
            img_resize: 目标尺寸（当前未支持，若指定则抛出异常）
            block_size: DCT分块大小
            kernel_size: 一致性验证中值滤波核大小

        Returns:
            融合后的图像
        """
        from fusion_methods.dct import dct_focus_stack_fusion

        if img_resize is not None:
            raise ValueError("DCT fusion does not support dynamic resizing. Resize images before processing.")

        return dct_focus_stack_fusion(
            input_source,
            output_path=None,
            block_size=block_size,
            kernel_size=kernel_size,
            thread_count=kwargs.get('thread_count'),
            should_cancel=kwargs.get('should_cancel'),
            progress_callback=kwargs.get('progress_callback'),
            use_gpu=self.use_gpu,
            device_callback=self._record_openfocus_device,
        )
    
    def _fuse_dtcwt(self,
                    input_source: Union[str, List[np.ndarray]],
                    img_resize: Optional[Tuple[int, int]] = None,
                    N: int = 4,
                    **kwargs) -> np.ndarray:
        """
        DTCWT 变换域融合
        
        Args:
            input_source: 图像源
            img_resize: 目标尺寸
            N: DTCWT分解层数
        
        Returns:
            融合后的图像
        """
        from fusion_methods.dtcwt import _dtcwt_impl

        return _dtcwt_impl(
            input_source,
            img_resize,
            N,
            self.use_gpu,
            thread_count=kwargs.get('thread_count', None),
            should_cancel=kwargs.get('should_cancel', None),
            execution_plan=kwargs.get('execution_plan'),
            progress_callback=kwargs.get('progress_callback'),
            device_callback=self._record_openfocus_device,
        )
    
    def _fuse_stackmffv4(self,
                         input_source: Union[str, List[np.ndarray]],
                         img_resize: Optional[Tuple[int, int]] = None,
                         model_path: Optional[str] = 'weights/stackmff_v4_flash.onnx',
                         mode: str = 'soft',
                         should_cancel=None,
                         progress_callback=None,
                         **kwargs) -> np.ndarray:
        """StackMFF V4 (StreamFocusNet Flash) order-invariant fusion."""
        from fusion_methods.stackmffv4 import DEFAULT_WEIGHTS, _stackmffv4_impl
        from utils.weights import weights_path

        if not model_path or model_path == DEFAULT_WEIGHTS:
            model_path = weights_path(os.path.basename(DEFAULT_WEIGHTS))

        return _stackmffv4_impl(
            input_source,
            img_resize,
            model_path,
            self.use_gpu,
            mode=mode,
            should_cancel=should_cancel,
            progress_callback=progress_callback,
            thread_count=kwargs.get('thread_count'),
            resource_preference=self.resource_preference,
            execution_plan=kwargs.get('execution_plan'),
            focus_callback=kwargs.get('focus_callback'),
            tile_plan=kwargs.get('tile_plan'),
        )

    def _fuse_stackmffv3(self,
                         input_source: Union[str, List[np.ndarray]],
                         img_resize: Optional[Tuple[int, int]] = None,
                         model_path: Optional[str] = 'weights/stackmff_v3_final.onnx',
                         mode: str = 'soft',
                         should_cancel=None,
                         progress_callback=None,
                         *, inference_scale: str = 'single',
                         **kwargs) -> np.ndarray:
        """
        StackMFF-V3 融合
        
        Args:
            input_source: 图像源
            img_resize: 目标尺寸
            model_path: 模型权重文件路径
            mode: 'soft'（概率加权混合）| 'hard'（逐像素取最可能帧）
            inference_scale: 'single'（默认）| 'dual'（原尺寸和 0.75 倍）
        
        Returns:
            融合后的图像
        """
        from fusion_methods.stackmffv3 import _stackmffv3_impl
        from utils.weights import weights_path

        if not model_path or model_path == 'weights/stackmff_v3_final.onnx':
            model_path = weights_path('stackmff_v3_final.onnx')

        return _stackmffv3_impl(
            input_source,
            img_resize,
            model_path,
            self.use_gpu,
            mode=mode,
            inference_scale=inference_scale,
            should_cancel=should_cancel,
            progress_callback=progress_callback,
            thread_count=kwargs.get('thread_count'),
            resource_preference=self.resource_preference,
            execution_plan=kwargs.get('execution_plan'),
            focus_callback=kwargs.get('focus_callback'),
            tile_plan=kwargs.get('tile_plan'),
        )

    def _fuse_stackmff(self, input_source, img_resize=None,
                       model_path=None, should_cancel=None,
                       progress_callback=None, **kwargs):
        """StackMFF V1: independent attention weights and luma/chroma reconstruction."""
        from fusion_methods.stackmff_v1 import DEFAULT_WEIGHTS, stackmff_impl
        from utils.weights import weights_path

        if not model_path:
            model_path = weights_path(os.path.basename(DEFAULT_WEIGHTS))
        return stackmff_impl(
            input_source, img_resize, model_path, self.use_gpu,
            should_cancel=should_cancel,
            progress_callback=progress_callback,
            thread_count=kwargs.get('thread_count'),
            resource_preference=self.resource_preference,
            execution_plan=kwargs.get('execution_plan'),
            tile_plan=kwargs.get('tile_plan'),
        )

    def _fuse_stackmffv2(self, input_source, img_resize=None,
                         model_path=None, should_cancel=None,
                         progress_callback=None, **kwargs):
        """StackMFF V2: order-sensitive stack fusion (reference sampling)."""
        from fusion_methods.stackmff_v2 import DEFAULT_WEIGHTS, stackmffv2_impl
        from utils.weights import weights_path

        if not model_path:
            model_path = weights_path(os.path.basename(DEFAULT_WEIGHTS))
        return stackmffv2_impl(
            input_source, img_resize, model_path, self.use_gpu,
            should_cancel=should_cancel,
            progress_callback=progress_callback,
            thread_count=kwargs.get('thread_count'),
            resource_preference=self.resource_preference,
            execution_plan=kwargs.get('execution_plan'),
            tile_size=kwargs.get('tile_size'), tile_overlap=kwargs.get('tile_overlap', self.tile_overlap),
            exposure_gains=kwargs.get('exposure_gains'),
            source_all_uint8=kwargs.get('source_all_uint8'),
            focus_callback=kwargs.get('focus_callback'),
            tile_grid_callback=self._record_tile_grid,
        )

    
    def set_algorithm(self, algorithm: str):
        """
        切换融合算法
        
        Args:
            algorithm (str): 新的算法名称 ('guided_filter', 'dct', 'dtcwt', 'stackmffv3')
        """
        self._ensure_supported_algorithm(algorithm)
        self.algorithm = algorithm
        self._actual_device = None
        self._fallback_reasons = ()
        self.fusion_parameters = resolve_fusion_parameters(algorithm)
        self._validate_environment()

    # Tile control API (实例级)
    def set_tile_mode(self, enabled: bool):
        """启用或禁用分块融合（实例级）。"""
        self.tile_enabled = bool(enabled)

    def get_tile_mode(self) -> bool:
        """返回当前实例的分块融合开关。"""
        return bool(self.tile_enabled)

    def set_tile_params(self, block_size: Optional[int] = None, overlap: Optional[int] = None, threshold: Optional[int] = None):
        """设置分块参数。传入 None 表示不更改对应项。

        Args:
            block_size: 分块大小（像素）
            overlap: 重叠大小（像素）
            threshold: 边长阈值（像素）。OpenFocus A/B/C 的默认 2048
                使用 RAM 预算自动选择整图；其他值额外限制整图边长。
                DTCWT 始终按变换工作集预算选择，避免不必要的边界接缝。
        """
        if block_size is not None:
            self.tile_block_size = max(1, int(block_size))
        if overlap is not None:
            self.tile_overlap = max(0, int(overlap))
        if threshold is not None:
            self.tile_threshold = max(1, int(threshold))

    def get_tile_params(self) -> dict:
        """返回当前实例的分块参数字典。"""
        return {
            'block_size': int(self.tile_block_size),
            'overlap': int(self.tile_overlap),
            'threshold': int(self.tile_threshold),
        }

    def _calculate_optimal_thread_count(
        self,
        h: int, w: int, channels: int,
        num_images: int,
        block_size: int,
        user_thread_count: int = None,
        itemsize: int = 1,
    ) -> int:
        """
        根据系统内存和图像属性计算最优线程数（保守策略）。

        统一走 core.resource_policy：内存预算、物理核心上限和“只允许一层
        并行”的规则集中在那里，避免这里与 AI 预算各算一套。
        """
        from core import resource_policy as policy
        workload = policy.Workload(
            algorithm=self.algorithm,
            frames=max(1, int(num_images)),
            height=int(h), width=int(w),
            channels=max(1, int(channels)),
            block_size=max(1, int(block_size)),
            itemsize=max(1, int(itemsize)),
        )
        snapshot = policy.probe_resources()
        plan = policy.plan_execution(
            workload, snapshot,
            preference=self.resource_preference,
            user_threads=user_thread_count,
            ram_budget_override=memory_budget_bytes(),
        )
        for reason in plan.reasons:
            logger.info("resource plan: %s", reason)
        return max(1, int(plan.workers))

    def _compute_tile_weights(self, x0: int, y0: int, x1: int, y1: int,
                               fw: int, fh: int, w: int, h: int,
                               overlap: int) -> np.ndarray:
        """
        计算单个tile的羽化权重（可分离的2D权重）。

        Args:
            x0, y0, x1, y1: tile边界
            fw, fh: 融合结果tile的宽和高
            w, h: 原图宽和高
            overlap: 重叠区域大小

        Returns:
            2D权重数组 (fh, fw), dtype=np.float32
        """
        left_exists = x0 > 0
        right_exists = x1 < w
        top_exists = y0 > 0
        bottom_exists = y1 < h

        left_o = overlap if left_exists else 0
        right_o = overlap if right_exists else 0
        top_o = overlap if top_exists else 0
        bottom_o = overlap if bottom_exists else 0

        left_o = min(left_o, fw - 1) if fw > 1 else 0
        right_o = min(right_o, fw - 1) if fw > 1 else 0
        top_o = min(top_o, fh - 1) if fh > 1 else 0
        bottom_o = min(bottom_o, fh - 1) if fh > 1 else 0

        if fw == 1:
            wx = np.ones((1,), dtype=np.float32)
        else:
            ix = np.arange(fw, dtype=np.float32)
            wx = np.ones((fw,), dtype=np.float32)
            if left_o > 0:
                wx_left = np.clip(ix / float(left_o), 0.0, 1.0)
                wx = np.minimum(wx, wx_left)
            if right_o > 0:
                wx_right = np.clip((fw - 1 - ix) / float(right_o), 0.0, 1.0)
                wx = np.minimum(wx, wx_right)

        if fh == 1:
            wy = np.ones((1,), dtype=np.float32)
        else:
            iy = np.arange(fh, dtype=np.float32)
            wy = np.ones((fh,), dtype=np.float32)
            if top_o > 0:
                wy_top = np.clip(iy / float(top_o), 0.0, 1.0)
                wy = np.minimum(wy, wy_top)
            if bottom_o > 0:
                wy_bottom = np.clip((fh - 1 - iy) / float(bottom_o), 0.0, 1.0)
                wy = np.minimum(wy, wy_bottom)

        return np.outer(wy, wx).astype(np.float32)

    def _resize_tile_sources(self, frames, target_size, should_cancel):
        """Prepare each exact full-source resize once in admitted disk storage."""
        import cv2
        from core.source_frames import (SourceFrame, ProcessedFrame, resolve_frame,
                                        frame_resolution_bytes, source_cache_growth_bytes)
        from core.frame_storage import scratch_directory, select_scratch
        from core.resource_policy import require_memory
        from core.registration import RegistrationCancelled
        from fusion_methods.dct import _ensure_color_image

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()

        if self.descriptor.resize_interpolation == 'area':
            target_size = tuple(map(int, target_size))
        width, height = map(int, target_size)
        interpolation = getattr(cv2, f'INTER_{self.descriptor.resize_interpolation.upper()}')
        promote = self.descriptor.promotes_color
        staging_bytes = 0
        workspace = 0
        paths = []
        for frame in frames:
            check_cancel()
            channels = 3 if promote else (frame.shape[2] if frame.ndim == 3 else 1)
            output_bytes = width * height * channels * frame.dtype.itemsize
            staging_bytes += output_bytes
            workspace = max(workspace, frame_resolution_bytes(frame)
                            + frame.nbytes * 4 + output_bytes * 2)
            source = frame
            while isinstance(source, ProcessedFrame):
                source = source.source
            if isinstance(source, SourceFrame):
                paths.append(source.path)
        require_memory(workspace + source_cache_growth_bytes(frames),
                       user_limit=memory_budget_bytes())
        resized = []
        with scratch_directory():
            select_scratch(staging_bytes, paths)
            for frame in frames:
                check_cancel()
                image = resolve_frame(frame, should_cancel=should_cancel)
                if self.algorithm == 'guided_filter':
                    image = np.ascontiguousarray(image)
                if promote:
                    image = _ensure_color_image(image)
                check_cancel()
                image = cv2.resize(image, target_size, interpolation=interpolation)
                resized.append(store_frame(image, prefer_ram=False))
                check_cancel()
                del image
        return resized

    def _record_tile_grid(self, block, overlap, count):
        # A single tile covers the full input, even if a tiled runner was used.
        if count > 1:
            self._tile_grid = (block, overlap, count)

    def _fuse_tiled(self,
                    input_source: Union[List[np.ndarray], str],
                    algorithm: str,
                    img_resize: Optional[Tuple[int, int]] = None,
                    block_size: int = TILE_BLOCK_SIZE,
                    overlap: int = TILE_OVERLAP,
                    thread_count: int = None,
                    should_cancel=None,
                    progress_callback=None,
                    exposure_gains=None,
                    deferred_exposure=False,
                    source_all_uint8=None,
                    algorithm_block_size=None,
                    focus_callback=None,
                    live_preview=None,
                    **kwargs) -> np.ndarray:
        """
        分块（滑动窗口）融合：当单张图像尺寸过大时调用。

        - 将图像切成若干 `block_size` 大小的块，块间以 `overlap` 重叠。
        - 对每个块调用对应算法的融合函数，最后对重叠区域简单平均融合以消除边界伪影。
        - 支持多线程并行处理 tile，线程数根据系统内存自动计算（保守策略）。
        - StackMFF V1/V3 先按内存预算确定网格，再逐块推理。
        """

        imgs = None
        img_dir = None
        if isinstance(input_source, list):
            imgs = input_source
            if len(imgs) == 0:
                raise ValueError("_fuse_tiled requires a non-empty list of numpy arrays as input_source")
            h, w = imgs[0].shape[:2]
            channels = imgs[0].shape[2] if imgs[0].ndim == 3 else 1
            src_dtype = imgs[0].dtype
            # BGRA frames are fused as BGR (the back-ends drop alpha), so the
            # accumulator must be 3-channel: sizing it from the source made
            # every tile write raise a broadcast ValueError.
            channels = min(channels, 3)
        elif isinstance(input_source, str):
            img_dir = input_source
            from core.image_loader import admit_image_decode, decode_image

            exts = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.tif', '.tiff', '.bmp')
            files = [f for f in sorted(os.listdir(img_dir), key=natural_sort_key) if f.lower().endswith(exts)]
            if len(files) == 0:
                raise ValueError(f"No image files found in directory: {img_dir}")
            first_path = os.path.join(img_dir, files[0])
            admit_image_decode(first_path, user_limit=memory_budget_bytes())
            first_img = decode_image(first_path)
            if first_img is None:
                raise RuntimeError(f"Unable to read image: {os.path.join(img_dir, files[0])}")
            h, w = first_img.shape[:2]
            channels = first_img.shape[2] if first_img.ndim == 3 else 1
            channels = min(channels, 3)  # see the list branch: BGR accumulator
            src_dtype = first_img.dtype
            del first_img
        else:
            raise ValueError("_fuse_tiled input_source must be a list of arrays or a directory path string")

        if get_fusion(algorithm).promotes_color:
            channels = 3  # These backends promote grayscale input to BGR.

        # 输出位深跟随源栈：16-bit 的分块结果是 float32 (0-255)，在这里压成
        # uint8 就把调用方要还原的深度丢掉了。
        all_uint8 = (source_all_uint8 if source_all_uint8 is not None else
                     all(frame.dtype == np.uint8 for frame in imgs)
                     if imgs is not None else src_dtype == np.uint8)
        out_dtype = np.uint8 if all_uint8 else np.float32

        # A tile can never be larger than the image. Clamping only the start
        # position is not enough: on a 5000x1000 stack with block_size 1024 the
        # y start went negative and every crop came out empty.
        descriptor = get_fusion(algorithm)
        num_images = len(imgs) if imgs is not None else len(files)
        if algorithm_block_size is not None:
            kwargs['block_size'] = algorithm_block_size
        if descriptor.tile_on_memory_pressure:
            from core.algorithm_adapters import fit_spatial_tile
            from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
            source_overhead = (max(frame_resolution_bytes(frame) for frame in imgs)
                               + source_cache_growth_bytes(imgs)) if descriptor.streaming_sources and imgs else 0
            minimum = min(max(h, w), algorithm_block_size or 1)
            block_size = max(minimum, min(int(block_size), h, w))
            admitted = fit_spatial_tile(resolve_runner(descriptor.resource_estimator), kwargs,
                                        num_images, block_size, memory_budget_bytes() - source_overhead)
            block_size = max(minimum, admitted)
        else:
            block_size = max(1, min(int(block_size), h, w))
        overlap = _effective_tile_overlap(overlap, block_size)
        if descriptor.tile_runner and focus_callback is not None:
            kwargs['focus_callback'] = focus_callback
        if descriptor.tile_runner and live_preview is not None:
            kwargs['live_preview'] = live_preview
        if descriptor.tile_runner in _NEURAL_TILE_RUNNERS:
            return resolve_runner(descriptor.tile_runner)(
                self, imgs, img_dir, h, w, channels,
                block_size, overlap, **kwargs, thread_count=thread_count,
                should_cancel=should_cancel, progress_callback=progress_callback,
                out_dtype=out_dtype, exposure_gains=exposure_gains)

        grid = 1
        if descriptor.roi and not descriptor.tile_runner:
            parameters = {parameter.key: kwargs[parameter.key]
                          for parameter in descriptor.parameters if parameter.key in kwargs}
            parameters = resolve_fusion_parameters(algorithm, parameters)
            if algorithm_block_size is not None:
                parameters['block_size'] = algorithm_block_size
            _halo, grid = resolve_runner(descriptor.roi)(parameters, w, h)
            if algorithm_block_size is not None and block_size - grid < 2:
                overlap = 0
        ys = _tile_axis_starts(h, min(h, block_size), overlap, grid)
        xs = _tile_axis_starts(w, min(w, block_size), overlap, grid)
        tile_coords = [(x, y, min(x + block_size, w), min(y + block_size, h))
                       for y in ys for x in xs]

        if descriptor.tile_runner:
            return resolve_runner(descriptor.tile_runner)(
                self, imgs, img_dir, tile_coords, h, w, channels,
                block_size, overlap, **kwargs, thread_count=thread_count,
                should_cancel=should_cancel, progress_callback=progress_callback,
                out_dtype=out_dtype, exposure_gains=exposure_gains)

        native_codes = algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c')
        has_active_gain = (
            deferred_exposure and exposure_gains is not None
            and any(g != 1.0 for g in exposure_gains)
        )
        native_u16_backend = native_codes or (
            algorithm in ('dct', 'guided_filter', 'gfgfgf', 'dtcwt')
            and not has_active_gain
            and (imgs is None
                 or all(frame.dtype in (np.uint8, np.uint16, np.float32) for frame in imgs))
        )
        if native_codes:
            from fusion_methods._openfocus_execution import (
                native_execution_scope, serial_execution_scope, _worker_native_limit,
            )
        normalize_16bit = (not native_u16_backend and (any(frame.dtype == np.uint16 for frame in imgs)
                           if imgs is not None else src_dtype == np.uint16))

        def prepare_tile_frame(frame, gain=None):
            if should_cancel is not None and should_cancel():
                from core.registration import RegistrationCancelled
                raise RegistrationCancelled()
            prepared = frame
            if normalize_16bit:
                prepared = normalize_fuse_input([frame])[0][0]
                if prepared.dtype != np.float32:
                    prepared = prepared.astype(np.float32)
            if gain is not None:
                prepared = apply_exposure_gain(prepared, gain)
            return frame if prepared is frame else store_frame(prepared)

        global_depth = None
        if algorithm == 'openfocus_b':
            from core import resource_policy as policy
            from fusion_methods.openfocus_depth import depth_map
            from fusion_methods.openfocus_ab import _collect_images
            # Global recurrences use mapped planes and bounded row scratch.
            # Spatially tiling depth would alter the algorithm's context.
            # Admit one prepared source and bounded row scratch.
            row_scratch = min(h, 128) * w * 256 + 4 * 1024 * 1024
            policy.require_memory(h * w * channels * 8 + row_scratch,
                                  user_limit=memory_budget_bytes())
            directory_depth = imgs is None
            if directory_depth:
                imgs = _collect_images(img_dir, normalize=False, should_cancel=should_cancel)
                normalize_16bit = any(frame.dtype == np.uint16 for frame in imgs)
            depth_images = imgs
            match_depth = exposure_gains is not None and (deferred_exposure or directory_depth)
            if normalize_16bit or match_depth:
                # The depth decision is global. Prepare frames sequentially on
                # disk, then pass its one map into every spatial tile.
                depth_images = [prepare_tile_frame(frame,
                                    exposure_gains[index] if match_depth else None)
                                for index, frame in enumerate(imgs)]
            kernel = 2 * kwargs.get('radius', 8) + 1
            smoothing = kwargs.get('smoothing', 4.) * .24 * (5.0 / 1.2)
            depth_threads = policy.cpu_capacity(policy.probe_resources(), self.resource_preference)
            if thread_count is not None and thread_count > 0:
                depth_threads = min(depth_threads, thread_count)
            global_depth = depth_map(depth_images, None, kernel, smoothing, should_cancel,
                                     thread_count=depth_threads, half_resolution=True,
                                     preserve_detail=True, feather=kwargs.get('feather', 3),
                                     return_codes=True,
                                     use_gpu=self.use_gpu,
                                     device_callback=self._record_openfocus_device)
            del depth_images

        if get_fusion(algorithm).resource_estimator:
            # Each serial tile owns both the backend's fixed maps and worker
            # scratch. Charge their sum per concurrent tile; none of those
            # backend-local accumulators is shared between tile calls.
            from core import resource_policy as policy
            tile_h = min(h, block_size)
            tile_w = min(w, block_size)
            fixed, per_worker = resolve_runner(get_fusion(algorithm).resource_estimator)(
                tile_h, tile_w, kwargs, num_images)
            cache_growth = 0
            if get_fusion(algorithm).streaming_sources and imgs is not None:
                from core.source_frames import (frame_resolution_bytes,
                                                source_cache_growth_bytes)
                per_worker += max(frame_resolution_bytes(frame) for frame in imgs)
                cache_growth = source_cache_growth_bytes(imgs)
            # Full-image output accumulators are disk-backed and reduced in strips.
            plan = policy.plan_execution(
                policy.Workload(
                    algorithm=algorithm, frames=num_images, height=h, width=w,
                    channels=channels, block_size=block_size,
                    itemsize=np.dtype(src_dtype).itemsize,
                    fixed_bytes=cache_growth,
                    per_worker_bytes=fixed + per_worker,
                    outer_tasks=len(tile_coords)),
                preference=self.resource_preference,
                user_threads=thread_count,
                ram_budget_override=memory_budget_bytes())
            optimal_threads = max(1, min(int(plan.workers), len(tile_coords)))
        else:
            optimal_threads = self._calculate_optimal_thread_count(
                h, w, channels, num_images, block_size, thread_count,
                itemsize=np.dtype(src_dtype).itemsize,
            )
            optimal_threads = min(optimal_threads, len(tile_coords))
        if imgs is None:
            # Directory tiles decode full source frames. Serializing them keeps
            # simultaneous full-frame decodes out of the tile-only budget.
            optimal_threads = 1
        elif (self.use_gpu and descriptor.opencl
              and optimal_threads > 2 and ensure_openfocus_gpu_available()):
            # OpenCL device work serializes on _device_lock; keeping at most two
            # tile workers avoids holding many cropped stacks in RAM at once.
            optimal_threads = 2
        acc = create_frame((h, w, channels), np.float32)
        weight = create_frame((h, w, 1), np.float32)
        acc[...] = 0
        weight[...] = 0
        focus_sum = None
        if global_depth is None and focus_callback is not None:
            focus_sum = create_frame((h, w), np.float32)
            focus_sum[...] = 0
        focus_complete = focus_sum is not None

        logger.debug("Tiled fusion: %d parallel workers (memory-optimized)", optimal_threads)
        if block_size < max(h, w):
            self._record_tile_grid(block_size, overlap, len(tile_coords))
        log_debug('fusion_tiling', method=algorithm, frames=num_images, shape=(h, w, channels),
                  block_requested=self.tile_block_size, block=block_size,
                  overlap_requested=self.tile_overlap, overlap=overlap,
                  tiles=len(tile_coords), workers=optimal_threads)
        profile = _profile()
        if profile.enabled:
            profile.tiling(height=h, width=w, coords=tile_coords,
                           overlap_requested=self.tile_overlap, overlap_effective=overlap,
                           block_requested=self.tile_block_size, block_effective=block_size)
            profile.set('threads', tile_workers=optimal_threads)

        def call_algo(crops, coords, capture_focus, tile_preview=None):
            # Share cancellation with the backend's frame/channel boundaries.
            algo_kwargs = {k: v for k, v in kwargs.items()
                           if k not in ('should_cancel', 'progress_callback')}
            # Tiles are already parallel: giving every per-tile call its own
            # pool nested 24-worker pools inside a 16-worker one and
            # oversubscribed the machine.
            algo_kwargs['thread_count'] = 1
            algo_kwargs['should_cancel'] = should_cancel
            if capture_focus is not None:
                algo_kwargs['focus_callback'] = capture_focus
            if tile_preview is not None:
                algo_kwargs['live_preview'] = tile_preview
            if global_depth is not None:
                x0, y0, x1, y1 = coords
                algo_kwargs['depth_override'] = global_depth[y0:y1, x0:x1]
                algo_kwargs['_depth_override_is_codes'] = True
            if get_fusion(algorithm).ordered_plan:
                # This tile runs inside the parent's pool and under its
                # lease: hand the backend a serial child plan instead of
                # letting it open a second layer of workers.
                from core.resource_policy import ExecutionPlan
                algo_kwargs['execution_plan'] = ExecutionPlan(
                    workers=1, native_threads=1, max_in_flight=1,
                    ram_budget=0, vram_budget=0,
                    device_kind='CPU', reasons=('tiled child',))
            if native_codes:
                # The caller owns heavy_job. Each tile gets its own serial
                # scope, so backend decorators neither reacquire that lease
                # from this worker nor create another parallel layer.
                with serial_execution_scope(should_cancel):
                    return resolve_runner(get_fusion(algorithm).runner)(
                        self, crops, img_resize, **algo_kwargs)
            return resolve_runner(get_fusion(algorithm).runner)(self, crops, img_resize, **algo_kwargs)

        def _crop_frames(coords):
            from core.image_loader import admit_image_decode, decode_image
            x0, y0, x1, y1 = coords
            if imgs is not None:
                if get_fusion(algorithm).streaming_sources:
                    from core.source_frames import crop_frame
                    crops = [crop_frame(img, x0, y0, x1 - x0, y1 - y0,
                                        channels=3 if img.ndim == 3 and img.shape[2] == 4 else None,
                                        should_cancel=should_cancel) for img in imgs]
                else:
                    crops = [prepare_tile_frame(img[y0:y1, x0:x1],
                                 exposure_gains[index] if deferred_exposure and exposure_gains is not None else None)
                             for index, img in enumerate(imgs)]
            else:
                crops = []
                for idx, fname in enumerate(files):
                    _check_cancel()
                    fp = os.path.join(img_dir, fname)
                    admit_image_decode(fp, user_limit=memory_budget_bytes())
                    full = decode_image(fp)
                    if full is None:
                        raise RuntimeError(f"Unable to read image: {fp}")
                    crop = store_frame(full[y0:y1, x0:x1])
                    crops.append(prepare_tile_frame(crop,
                                 exposure_gains[idx] if exposure_gains is not None else None))
                    del full
            # The back-ends normalise BGRA to BGR themselves, so the accumulator
            # (sized from the source channel count) would reject their output.
            if crops and crops[0].ndim == 3 and crops[0].shape[2] == 4:
                import cv2
                converted = []
                for crop in crops:
                    _check_cancel()
                    # Retaining N ordinary cvtColor results would make a deep
                    # stack consume N colour tiles of heap per tile worker.
                    color = create_frame(crop.shape[:2] + (3,), crop.dtype)
                    cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR, dst=color)
                    converted.append(color)
                crops = converted
            return crops

        def process_single_tile(coords):
            import cv2
            _check_cancel()
            x0, y0, x1, y1 = coords
            started = time.perf_counter()
            # Pool threads: reported under ``concurrent``, summed across workers.
            with profile.stage('tile.crop'):
                crops = _crop_frames(coords)

            tile_focus = []
            tile_preview = None
            if live_preview is not None:
                from core.fusion_live_preview import TileLivePreview
                tile_preview = TileLivePreview()

            def capture_focus(positions, scale):
                tile_focus[:] = [positions, scale]

            with profile.stage('tile.fuse'):
                fused_tile = call_algo(
                    crops, coords, capture_focus if focus_sum is not None else None,
                    tile_preview=tile_preview,
                )
            tile_gray = tile_preview.latest_gray if tile_preview is not None else None
            log_debug('fusion_tile', coords=coords,
                      elapsed_ms=round((time.perf_counter() - started) * 1000, 3))
            _check_cancel()
            if fused_tile is None:
                raise RuntimeError("Fusion returned None for a tile")

            if fused_tile.ndim == 2:
                fused_tile = fused_tile[:, :, np.newaxis]
            fh, fw = fused_tile.shape[:2]

            # DCT returns a block-aligned (smaller) tile; writing only that
            # region left the uncovered strips at zero, which the weight
            # normalisation then "confirmed" as black seams in the output.
            expect_h = y1 - y0
            expect_w = x1 - x0
            if (fh, fw) != (expect_h, expect_w):
                interp = (cv2.INTER_NEAREST
                          if fused_tile.shape[2] == 1 else cv2.INTER_LINEAR)
                fused_tile = cv2.resize(fused_tile, (expect_w, expect_h),
                                        interpolation=interp)
                if fused_tile.ndim == 2:
                    fused_tile = fused_tile[:, :, np.newaxis]
                fh, fw = fused_tile.shape[:2]

            weight2d = self._compute_tile_weights(x0, y0, x1, y1, fw, fh, w, h, overlap)

            return (x0, y0, fh, fw, fused_tile, weight2d, tile_focus, tile_gray)

        # Bounded submission with deterministic reduction.
        #
        # The old loop submitted every tile at once and reduced in completion
        # order: memory held up to `total_tiles` finished tiles, and float32
        # addition made the output depend on thread scheduling. Here at most
        # `optimal_threads` tiles are in flight and results are consumed in
        # tile-coordinate order — the same order a single-worker run uses, so
        # the accumulation is reproducible while the pool still overlaps work.
        from collections import deque
        from core._native import load_native
        from core.registration import RegistrationCancelled, carry_warp_accelerator

        native_tile = load_native()
        if native_tile is not None and not (
                hasattr(native_tile, 'of_tile_accumulate')
                and hasattr(native_tile, 'of_tile_finalize')):
            native_tile = None

        def _nd(arr):
            return arr if type(arr) is np.ndarray else arr.view(np.ndarray)

        def _check_cancel():
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()

        tile_preview_canvas = None
        tile_preview_shape = None

        def _reduce(result):
            nonlocal focus_complete, tile_preview_canvas, tile_preview_shape
            x0, y0, fh, fw, fused_tile, weight2d, tile_focus, tile_gray = result
            if focus_sum is not None:
                if tile_focus and tile_focus[0].shape == weight2d.shape and tile_focus[1] > 0:
                    positions, scale = tile_focus
                    focus_sum[y0:y0 + fh, x0:x0 + fw] += positions * (
                        weight2d * ((num_images - 1) / scale))
                else:
                    focus_complete = False
            if live_preview is not None and tile_gray is not None:
                import cv2
                if tile_preview_canvas is None:
                    from core.fusion_live_preview import preview_shape
                    tile_preview_shape = preview_shape(h, w)
                    tile_preview_canvas = np.zeros(tile_preview_shape, dtype=np.uint8)
                ph, pw = tile_preview_shape
                py0 = (y0 * ph) // h
                py1 = max(py0 + 1, min(ph, ((y0 + fh) * ph) // h))
                px0 = (x0 * pw) // w
                px1 = max(px0 + 1, min(pw, ((x0 + fw) * pw) // w))
                th, tw = py1 - py0, px1 - px0
                patch = tile_gray
                if patch.shape != (th, tw):
                    patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_NEAREST)
                tile_preview_canvas[py0:py1, px0:px1] = patch
                live_preview.show_tiles(
                    tile_preview_canvas, completed_tiles + 1, total_tiles, sampled=True,
                )
            if (native_tile is not None and acc.dtype == np.float32
                    and weight.dtype == np.float32 and weight2d.dtype == np.float32
                    and fused_tile.dtype in (np.uint8, np.uint16, np.float32)):
                native_tile.of_tile_accumulate(
                    _nd(acc), _nd(weight), _nd(fused_tile), _nd(weight2d),
                    int(x0), int(y0), max(1, min(4, optimal_threads)))
            else:
                acc[y0:y0 + fh, x0:x0 + fw, :channels] += (
                    fused_tile.astype(np.float32) * weight2d[:, :, np.newaxis])
                weight[y0:y0 + fh, x0:x0 + fw, 0] += weight2d
            del fused_tile, weight2d

        completed_tiles = 0
        total_tiles = len(tile_coords)
        window = deque()
        scratch = capture_scratch()
        next_to_submit = 0
        process_tile = carry_warp_accelerator(process_single_tile)
        from contextlib import nullcontext
        with (native_execution_scope() if native_codes else nullcontext()), \
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=optimal_threads,
                    initializer=_worker_native_limit if native_codes else None) as executor:
            while next_to_submit < total_tiles or window:
                _check_cancel()
                while (next_to_submit < total_tiles
                       and len(window) < optimal_threads):
                    window.append(executor.submit(
                        run_with_scratch, scratch, process_tile, tile_coords[next_to_submit]))
                    next_to_submit += 1
                with profile.stage('wait_for_tile'):
                    result = window.popleft().result()
                _check_cancel()
                with profile.stage('accumulate'):
                    _reduce(result)
                del result
                completed_tiles += 1
                if progress_callback is not None:
                    try:
                        progress_callback(completed_tiles, total_tiles)
                    except Exception:
                        pass
                _check_cancel()

        _check_cancel()
        with profile.stage('normalize'):
            fused = create_frame(acc.shape, out_dtype)
            for start in range(0, h, 128):
                _check_cancel()
                stop = min(h, start + 128)
                if focus_complete:
                    target = focus_sum[start:stop]
                    denom = weight[start:stop, :, 0]
                    np.divide(target, denom, out=target, where=denom > 0)
                if (native_tile is not None and acc.dtype == np.float32
                        and weight.dtype == np.float32 and out_dtype in (np.uint8, np.float32)):
                    native_tile.of_tile_finalize(_nd(acc), _nd(weight), _nd(fused),
                                                 int(start), int(stop))
                else:
                    rows = slice(start, stop)
                    row_weight = weight[rows]
                    row_weight[row_weight == 0] = 1.0
                    np.divide(acc[rows], row_weight, out=acc[rows])
                    np.clip(acc[rows], 0, 255, out=acc[rows])
                    if out_dtype is np.uint8:
                        np.rint(acc[rows], out=acc[rows])
                    fused[rows] = acc[rows]
        _check_cancel()
        if focus_callback is not None:
            if global_depth is not None:
                scale = (65535 // (num_images - 1)) * (num_images - 1)
                focus_callback(global_depth, scale)
            elif focus_complete:
                focus_callback(focus_sum, num_images - 1)

        if channels == 1:
            return fused[:, :, 0]
        return fused

    def _fuse_tiled_neural(self, imgs, img_dir, h, w, channels,
                           block_size, overlap, min_tile_edge=1, /, **kwargs):
        from fusion_methods.neural_runtime import NeuralTileMemoryError, start_inference_job

        requested_block = block_size
        while True:
            try:
                return self._run_neural_tile_grid(
                    imgs, img_dir, h, w, channels, block_size, overlap, min_tile_edge,
                    requested_block=requested_block, **kwargs)
            except NeuralTileMemoryError as exc:
                block_size = exc.block_size
                log_debug('neural_tile_retry', block=block_size, reason=str(exc))
            # The next grid must own all the pixels and focus positions it publishes.
            start_inference_job()

    def _run_neural_tile_grid(self, imgs, img_dir, h, w, channels,
                           block_size, overlap, min_tile_edge=1, /, *, label,
                           requested_block, default_weights, mode_normalizer=None,
                           should_cancel=None, progress_callback=None,
                           out_dtype=np.uint8, exposure_gains=None,
                           thread_count=None, focus_callback=None, **kwargs):
        """Admit and fuse one complete-stack tile at a time."""
        from core.image_loader import admit_image_decode, decode_image
        from core.registration import RegistrationCancelled
        from utils.weights import weights_path

        def check_cancel():
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()

        files = None
        if img_dir is not None:
            exts = ('.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp',
                    '.tif', '.tiff', '.bmp')
            files = [f for f in sorted(os.listdir(img_dir), key=natural_sort_key)
                     if f.lower().endswith(exts)]
        count = len(imgs) if imgs is not None else len(files)
        from core.models.attention_workspace import v4_cuda_target_block
        from core.resource_policy import plan_neural_tiles, require_memory
        from fusion_methods.neural_runtime import (apply_inference_budget,
                                                   estimate_inference_bytes,
                                                   estimate_linear_inference_bytes,
                                                   estimate_linear_device_bytes,
                                                   resolve_job_device)
        from fusion_methods.neural_common import ATTENTION_PAD_ALIGN, copy_tile_colors
        profile = _profile()
        linear_layers = self.algorithm == 'stackmffv4'
        model_path = kwargs.get('model_path') or weights_path(os.path.basename(default_weights))
        requested_device = resolve_job_device(self.use_gpu, linear_layers=linear_layers,
                                              model_path=model_path)
        if linear_layers:
            block_size = v4_cuda_target_block(block_size, h, w, requested_device)
            requested_block = block_size
        if mode_normalizer is not None:
            kwargs['mode'] = mode_normalizer(
                kwargs.get('mode', self.fusion_parameters.get('mode', 'soft')))
        hard_pick = self.algorithm in ('stackmffv3', 'stackmffv4') and kwargs.get('mode') == 'hard'
        inference_estimator = estimate_linear_inference_bytes if linear_layers else estimate_inference_bytes
        device_estimator = estimate_linear_device_bytes if linear_layers else None

        # Touch accumulator pages before reading the final child headroom.
        # Alignment, prepared frames and existing caches also belong to that
        # live reading. The final image and normalization mask still come later.
        resident_output = h * w * (channels + 1 + (focus_callback is not None)) * 4
        remaining_output = h * w * channels * np.dtype(out_dtype).itemsize + min(h, 128) * w
        check_cancel()
        require_memory(resident_output + remaining_output)
        acc = create_frame((h, w, channels), np.float32)
        weight = create_frame((h, w, 1), np.float32)
        focus = create_frame((h, w), np.float32) if focus_callback is not None else None
        for start in range(0, h, 128):
            check_cancel()
            rows = slice(start, start + 128)
            acc[rows] = 0
            weight[rows] = -1 if hard_pick else 0
            if focus is not None:
                focus[rows] = 0

        from core.source_frames import frame_resolution_bytes, source_cache_growth_bytes
        source_resolution = max(map(frame_resolution_bytes, imgs), default=0) if imgs is not None else 0
        source_cache = source_cache_growth_bytes(imgs) if imgs is not None else 0
        # Resident frames and prepared snapshots are cheap to revisit. Eager
        # crops avoid a second full decode or warp when preparation did not fit.
        streamed_crops = imgs is not None and source_resolution == 0
        check_cancel()
        with profile.stage('plan_neural_tiles'):
            block_size, tile_plan = plan_neural_tiles(
                count, h, w, channels, block_size, requested_device,
                inference_estimator, directory=imgs is None,
                itemsize=(max(frame.dtype.itemsize for frame in imgs)
                          if imgs is not None else np.dtype(out_dtype).itemsize),
                source_resolution_bytes=source_resolution, source_cache_bytes=source_cache,
                output_bytes=remaining_output, resident_output_bytes=resident_output,
                streamed_crops=streamed_crops,
                estimate_device=device_estimator,
                preference=self.resource_preference, user_threads=thread_count)
        minimum = min(requested_block, max(ATTENTION_PAD_ALIGN, min_tile_edge))
        retry_block = (max(minimum, (block_size * 3 // 4 // ATTENTION_PAD_ALIGN) * ATTENTION_PAD_ALIGN)
                       if block_size > minimum else None)
        apply_inference_budget(tile_plan, retry_block=retry_block)
        planned_block = block_size
        overlap = _planned_tile_overlap(overlap, requested_block, planned_block)
        block_size, _, tile_coords = _ai_effective_tiling(
            count, block_size, h, w, overlap, self.ai_batch_size, min_tile_edge)
        overlap = _effective_tile_overlap(overlap, block_size)
        self._record_tile_grid(block_size, overlap, len(tile_coords))
        log_debug('fusion_tiling', method=self.algorithm, frames=count, shape=(h, w, channels),
                  block_requested=self.tile_block_size, block_after_image_clamp=requested_block,
                  block_after_memory_plan=planned_block, block=block_size,
                  overlap_requested=self.tile_overlap, overlap=overlap,
                  tiles=len(tile_coords), native_threads=tile_plan.native_threads,
                  device=tile_plan.device_kind)
        if profile.enabled:
            profile.add('threads', 'plan_neural_tiles', tile_plan.native_threads)
            profile.add('threads', 'plan_attention_inference', tile_plan.native_threads)
            profile.tiling(height=h, width=w, coords=tile_coords,
                           overlap_requested=self.tile_overlap, overlap_effective=overlap,
                           block_requested=self.tile_block_size,
                           block_after_image_clamp=requested_block,
                           block_after_memory_plan=planned_block, block_effective=block_size,
                           pad_alignment=ATTENTION_PAD_ALIGN)
        if imgs is not None:
            from core.source_frames import borrow_frame_region
            from fusion_methods.neural_common import copy_tile_colors, tile_sources
            normalize_stack = any(frame.dtype == np.uint16 for frame in imgs)

        def crop_frames(coords):
            check_cancel()
            x0, y0, x1, y1 = coords
            if imgs is not None:
                crops = []
                region = np.s_[y0:y1, x0:x1]
                for index, frame in enumerate(imgs):
                    check_cancel()
                    with borrow_frame_region(frame, region, should_cancel=should_cancel) as pixels:
                        if pixels.shape[:2] != (y1 - y0, x1 - x0):
                            raise ValueError('All frames must have the same dimensions')
                        gain = exposure_gains[index] if exposure_gains is not None else 1.0
                        crops.append(copy_tile_colors(pixels, normalize_stack, gain))
                    del pixels
                return crops
            crops = []
            for index, name in enumerate(files):
                check_cancel()
                path = os.path.join(img_dir, name)
                admit_image_decode(path, user_limit=tile_plan.ram_budget)
                full = decode_image(path)
                if full is None:
                    raise RuntimeError(f"Unable to read image: {name}")
                crop = full[y0:y1, x0:x1].copy()
                del full
                if exposure_gains is not None:
                    crop = apply_exposure_gain(crop, exposure_gains[index])
                crops.append(crop)
            return normalize_fuse_input(crops)[0]

        check_cancel()
        if focus is not None:
            tile_focus = None
            def capture(positions, _scale):
                nonlocal tile_focus
                tile_focus = positions
        total = len(tile_coords)
        logger.info("%s tiled fusion: %d tiles, one per call (%s)", label, total, tile_plan.device_kind)
        if progress_callback is not None:
            progress_callback(0, total)

        def _consume_tile(tile_idx, coords, crops=None):
            nonlocal tile_focus
            tile_started = time.perf_counter()
            x0, y0, x1, y1 = coords
            with profile.tile(tile_idx, coords, count):
                if crops is None and streamed_crops:
                    crops = tile_sources(imgs, coords, exposure_gains=exposure_gains,
                                         should_cancel=should_cancel)
                elif crops is None:
                    with profile.stage('resolve_region'):
                        crops = crop_frames(coords)
                runner_parameters = dict(kwargs)
                runner_parameters.update(model_path=model_path,
                    should_cancel=should_cancel, tile_plan=tile_plan)
                if focus is not None:
                    runner_parameters['focus_callback'] = capture
                with profile.stage('runner'):
                    fused_tile = resolve_runner(self.descriptor.runner)(
                        self, crops, None, **runner_parameters)
                check_cancel()
                if fused_tile is None:
                    raise RuntimeError("Fusion returned None for a tile")
                if fused_tile.ndim == 2:
                    fused_tile = fused_tile[:, :, np.newaxis]
                fh, fw = fused_tile.shape[:2]
                with profile.stage('accumulate'):
                    weight2d = self._compute_tile_weights(
                        x0, y0, x1, y1, fw, fh, w, h, overlap)
                    if focus is not None and (tile_focus is None or tile_focus.shape != (fh, fw)):
                        raise RuntimeError('Fusion returned no matching focus positions for a tile')
                    if hard_pick:
                        existing = weight[y0:y1, x0:x1, 0]
                        selected = weight2d > existing
                        np.copyto(acc[y0:y1, x0:x1], fused_tile,
                                  where=selected[:, :, None])
                        if focus is not None:
                            np.copyto(focus[y0:y1, x0:x1], tile_focus, where=selected, casting='unsafe')
                        np.maximum(existing, weight2d, out=existing)
                    else:
                        acc[y0:y1, x0:x1] += fused_tile.astype(np.float32) * weight2d[:, :, None]
                        weight[y0:y1, x0:x1, 0] += weight2d
                        if focus is not None:
                            np.multiply(tile_focus, weight2d, out=tile_focus)
                            focus[y0:y1, x0:x1] += tile_focus
                del fused_tile, weight2d
                if focus is not None:
                    tile_focus = None
            log_debug('fusion_tile', index=tile_idx, tiles=total, coords=coords,
                      elapsed_ms=round((time.perf_counter() - tile_started) * 1000, 3))
            check_cancel()
            if progress_callback is not None:
                progress_callback(tile_idx + 1, total)
            check_cancel()

        from core.source_frames import is_direct_rgb_tiff, read_rgb_tiff_rows
        from fusion_methods.neural_common import (
            StackMFFKernelUnavailable, load_stackmff_kernels, plan_rgb_staging,
        )
        kernels = None
        use_direct_chunked = (
            imgs is not None
            and total > 1
            and all(is_direct_rgb_tiff(frame) and frame.ndim == 3 and frame.shape[2] == 3
                    for frame in imgs)
            and all(0 <= y0 < y1 <= h and 0 <= x0 < x1 <= w for x0, y0, x1, y1 in tile_coords)
        )
        if use_direct_chunked:
            for frame in imgs:
                if frame.shape[:2] != (h, w):
                    raise ValueError('All frames must have the same dimensions')
            has_u16 = any(frame.dtype == np.uint16 for frame in imgs)
            has_u8 = any(frame.dtype == np.uint8 for frame in imgs)
            row_tiles = next((i for i, coords in enumerate(tile_coords)
                              if coords[1] != tile_coords[0][1]), total)
            io_workers = min(max(1, int(tile_plan.native_threads or 1)), 4, count)
            tile_pixels = block_size * block_size
            one_tile_bytes = count * tile_pixels * 3 * (4 if normalize_stack else 1)
            worker_bytes = block_size * w * 3 * (2 * has_u16 + has_u8)
            if not normalize_stack and exposure_gains is not None:
                worker_bytes += tile_pixels * 3 * 5
            kernels, max_k = plan_rgb_staging(tile_plan, row_tiles, one_tile_bytes,
                                              io_workers * worker_bytes, _MAX_NEURAL_CHUNK_BYTES)
        pos = 0
        if kernels is not None:
            max_tile_h = max(y1 - y0 for _, y0, _, y1 in tile_coords)
            worker_u16 = [np.empty((max_tile_h, w, 3), dtype=np.uint16) if has_u16 else None
                          for _ in range(io_workers)]
            worker_u8 = [np.empty((max_tile_h, w, 3), dtype=np.uint8) if has_u8 else None
                         for _ in range(io_workers)]
            # Group consecutive tiles sharing identical (y0, y1) bands so each row-band is read once.
            while pos < total and kernels is not None:
                check_cancel()
                band_y0, band_y1 = tile_coords[pos][1], tile_coords[pos][3]
                band_end = pos + 1
                while band_end < total and tile_coords[band_end][1] == band_y0 and tile_coords[band_end][3] == band_y1:
                    band_end += 1
                band_h = band_y1 - band_y0
                for chunk_start in range(pos, band_end, max_k):
                    check_cancel()
                    chunk_end = min(band_end, chunk_start + max_k)
                    if chunk_end == chunk_start + 1:
                        _consume_tile(chunk_start, tile_coords[chunk_start])
                        pos = chunk_end
                        continue
                    if load_stackmff_kernels() is None:
                        kernels = None
                        break
                    chunk_coords = tile_coords[chunk_start:chunk_end]
                    k_count = len(chunk_coords)
                    chunk_crops = [[None] * count for _ in range(k_count)]
                    with profile.stage('resolve_region'):
                        def _stage_color_worker(wid):
                            b_u16 = worker_u16[wid]
                            b_u8 = worker_u8[wid]
                            for idx in range(wid, count, io_workers):
                                check_cancel()
                                frame = imgs[idx]
                                gain = exposure_gains[idx] if exposure_gains is not None else 1.0
                                rgb_gain = isinstance(gain, tuple)
                                scalar_gain = 1.0 if rgb_gain else gain
                                if frame.dtype == np.uint16:
                                    band = read_rgb_tiff_rows(frame, band_y0, band_y1, b_u16, should_cancel=should_cancel)
                                    for k_i, (tx0, _, tx1, _) in enumerate(chunk_coords):
                                        tw = tx1 - tx0
                                        dst = np.empty((band_h, tw, 3), dtype=np.float32)
                                        kernels.pack_rgb_u16_to_bgr_f32(band, 0, tx0, band_h, tw, dst, scalar_gain)
                                        if rgb_gain:
                                            apply_exposure_gain(dst, gain, copy=False)
                                        chunk_crops[k_i][idx] = dst
                                else:
                                    band = read_rgb_tiff_rows(frame, band_y0, band_y1, b_u8, should_cancel=should_cancel)
                                    for k_i, (tx0, _, tx1, _) in enumerate(chunk_coords):
                                        tw = tx1 - tx0
                                        if normalize_stack:
                                            dst = np.empty((band_h, tw, 3), dtype=np.float32)
                                            kernels.pack_rgb_u8_to_bgr_f32(band, 0, tx0, band_h, tw, dst, scalar_gain)
                                            if rgb_gain:
                                                apply_exposure_gain(dst, gain, copy=False)
                                        else:
                                            dst = np.empty((band_h, tw, 3), dtype=np.uint8)
                                            kernels.pack_rgb_u8_to_bgr_u8(band, 0, tx0, band_h, tw, dst)
                                            if gain != 1.0:
                                                dst = apply_exposure_gain(dst, gain)
                                        chunk_crops[k_i][idx] = dst

                        try:
                            if io_workers > 1:
                                from fusion_methods.neural_runtime import run_neural_tasks
                                run_neural_tasks(io_workers, range(io_workers), _stage_color_worker)
                            else:
                                _stage_color_worker(0)
                        except StackMFFKernelUnavailable:
                            kernels = None
                    if kernels is None:
                        del chunk_crops
                        break
                    for k_i, coords in enumerate(chunk_coords):
                        check_cancel()
                        crops = chunk_crops[k_i]
                        chunk_crops[k_i] = None
                        _consume_tile(chunk_start + k_i, coords, crops)
                        del crops
                    pos = chunk_end
            del worker_u16, worker_u8
        if (pos < total and imgs is not None and total - pos > 1 and _MAX_NEURAL_CHUNK_BYTES > 1
                and self.algorithm != 'stackmff'
                and any(not isinstance(frame, np.ndarray) for frame in imgs)):
            # Reuse one horizontal band read per frame across consecutive tiles
            # sharing identical (y0, y1) coordinates, avoiding O(tiles * frames)
            # per-tile borrow/decode calls.
            band_budget = min(_MAX_NEURAL_CHUNK_BYTES, max(1, tile_plan.ram_budget // 2))
            while pos < total:
                check_cancel()
                band_y0, band_y1 = tile_coords[pos][1], tile_coords[pos][3]
                band_end = pos + 1
                while (band_end < total
                       and tile_coords[band_end][1] == band_y0
                       and tile_coords[band_end][3] == band_y1):
                    band_end += 1
                if band_end - pos <= 1:
                    _consume_tile(pos, tile_coords[pos])
                    pos += 1
                    continue
                band_h = band_y1 - band_y0
                item_bytes = 4 if normalize_stack else 1
                chunk_end = pos + 1
                chunk_x0 = tile_coords[pos][0]
                chunk_x1 = tile_coords[pos][2]
                while chunk_end < band_end:
                    tx0, _, tx1, _ = tile_coords[chunk_end]
                    next_x0 = min(chunk_x0, tx0)
                    next_x1 = max(chunk_x1, tx1)
                    est_bytes = count * band_h * (next_x1 - next_x0) * 3 * item_bytes
                    if est_bytes > band_budget:
                        break
                    chunk_x0, chunk_x1 = next_x0, next_x1
                    chunk_end += 1
                if chunk_end - pos <= 1:
                    _consume_tile(pos, tile_coords[pos])
                    pos += 1
                    continue
                chunk_coords = tile_coords[pos:chunk_end]
                k_count = len(chunk_coords)
                chunk_crops: List[Optional[List[Any]]] = [[None] * count for _ in range(k_count)]
                band_region = np.s_[band_y0:band_y1, chunk_x0:chunk_x1]
                expected_band_shape = (band_h, chunk_x1 - chunk_x0)
                with profile.stage('resolve_region'):
                    for idx, frame in enumerate(imgs):
                        check_cancel()
                        gain = exposure_gains[idx] if exposure_gains is not None else 1.0
                        with borrow_frame_region(frame, band_region, should_cancel=should_cancel) as band_pixels:
                            if band_pixels.shape[:2] != expected_band_shape:
                                raise ValueError('All frames must have the same dimensions')
                            for k_i, (tx0, _, tx1, _) in enumerate(chunk_coords):
                                tile_row = chunk_crops[k_i]
                                assert tile_row is not None
                                tile_row[idx] = copy_tile_colors(
                                    band_pixels[:, tx0 - chunk_x0 : tx1 - chunk_x0],
                                    normalize_stack, gain,
                                )
                        del band_pixels
                for k_i, coords in enumerate(chunk_coords):
                    check_cancel()
                    crops = chunk_crops[k_i]
                    chunk_crops[k_i] = None
                    _consume_tile(pos + k_i, coords, crops)
                    del crops
                pos = chunk_end
        for index in range(pos, total):
            check_cancel()
            _consume_tile(index, tile_coords[index])

        with profile.stage('normalize'):
            fused = create_frame(acc.shape, out_dtype)
            for start in range(0, h, 128):
                check_cancel()
                rows = slice(start, min(h, start + 128))
                if not hard_pick:
                    row_weight = weight[rows]
                    row_weight[row_weight == 0] = 1.0
                    np.divide(acc[rows], row_weight, out=acc[rows])
                    if focus is not None:
                        np.divide(focus[rows], row_weight[:, :, 0], out=focus[rows])
                np.clip(acc[rows], 0, 255, out=acc[rows])
                if out_dtype is np.uint8:
                    np.rint(acc[rows], out=acc[rows])
                fused[rows] = acc[rows]
        check_cancel()
        if focus is not None:
            focus_callback(focus, count - 1)
        return fused[:, :, 0] if channels == 1 else fused

    def _fuse_tiled_stackmffv4(self, imgs, img_dir, h, w,
                               channels, block_size, overlap, **kwargs):
        """StackMFF V4 tiles: single-scale probability blend/pick, one inference per tile."""
        from fusion_methods.stackmffv4 import DEFAULT_WEIGHTS, normalize_mode

        return self._fuse_tiled_neural(
            imgs, img_dir, h, w, channels, block_size, overlap,
            label="StackMFF V4",
            default_weights=self.descriptor.weights or DEFAULT_WEIGHTS,
            mode_normalizer=normalize_mode, **kwargs)

    def _fuse_tiled_ai_batched(self, imgs, img_dir, h, w,
                               channels, block_size, overlap, **kwargs):
        """StackMFF V3 tiles: probability blend/pick, one inference per tile."""
        from fusion_methods.stackmffv3 import normalize_mode

        return self._fuse_tiled_neural(
            imgs, img_dir, h, w, channels, block_size, overlap,
            label="StackMFF V3",
            default_weights=self.descriptor.weights or 'weights/stackmff_v3_final.onnx',
            mode_normalizer=normalize_mode, **kwargs)

    def _fuse_tiled_stackmff(self, imgs, img_dir, h, w,
                             channels, block_size, overlap, **kwargs):
        """StackMFF (V1) tiles: whole-stack attention per semantic tile."""
        # Unpadded tiles need at least two pixels per side at V1's second inference scale.
        return self._fuse_tiled_neural(
            imgs, img_dir, h, w, channels, block_size, overlap, 2,
            label="StackMFF",
            default_weights=self.descriptor.weights or 'weights/stackmff_final.onnx',
            **kwargs)

    def set_device(self, use_gpu: bool):
        """
        切换计算设备

        Args:
            use_gpu (bool): 是否使用GPU
        """
        self.use_gpu = bool(use_gpu)
        self._actual_device = None
        self._validate_environment()
    
    def get_info(self) -> dict:
        """
        获取当前融合器信息

        Returns:
            dict: 包含算法名称、设备类型等信息
        """
        if self.descriptor.neural:
            from fusion_methods import neural_runtime
            kind = neural_runtime.cached_device() if self.use_gpu else 'CPU'
            device_name = self._actual_device or neural_runtime.display_name(kind or 'N/A')
        elif self.descriptor.opencl:
            device_name = self._actual_device or 'CPU'
        else:
            device_name = 'CPU'
        info = {
            'algorithm': self.algorithm,
            'use_gpu': self.use_gpu,
            'device': device_name
        }
        if self.descriptor.neural:
            info['mode'] = self.fusion_parameters.get('mode', 'soft')
            info['fallback_reasons'] = self._fallback_reasons
        return info
    
    def __repr__(self) -> str:
        """字符串表示"""
        return (f"MultiFocusFusion(algorithm='{self.algorithm}', "
                f"use_gpu={self.use_gpu})")


# 便捷函数
def fuse_images(input_source: Union[str, List[np.ndarray]],
                algorithm: str = FUSION_DEFAULT,
                use_gpu: bool = True,
                img_resize: Optional[Tuple[int, int]] = None,
                tile_enabled: Optional[bool] = None,
                tile_block_size: Optional[int] = None,
                tile_overlap: Optional[int] = None,
                tile_threshold: Optional[int] = None,
                ai_batch_size: Optional[int] = None,
                mode: str | None = None,
                **kwargs) -> np.ndarray:
    """
    便捷函数:一次性完成图像融合
    
    Args:
        input_source: 图像源(目录路径或图像列表)
            algorithm: 融合算法 ('guided_filter', 'dct', 'dtcwt', 'stackmffv3')
        use_gpu: 是否优先使用GPU加速（不可用时自动回退CPU，默认True）
        img_resize: 目标尺寸
        ai_batch_size: StackMFF V3 批量处理大小（默认2）
        mode: StackMFF V3 输出模式，'soft'（概率加权，默认）或 'hard'（argmax）
        inference_scale: StackMFF V3 推理尺度，'single'（默认）或 'dual'（原尺寸和 0.75 倍）
        **kwargs: 算法特定参数
    
    Returns:
        融合后的图像
    
    示例:
        # 使用DCT算法
        result = fuse_images(image_list, algorithm='dct', block_size=8, kernel_size=7)
        
        # 使用DTCWT算法
        result = fuse_images('./images', algorithm='dtcwt', use_gpu=False, N=4)
        
        # 使用StackMFF-V3算法（mode='hard' 逐像素取最可能帧）
        result = fuse_images(image_list, algorithm='stackmffv3', use_gpu=False,
                           model_path='./weights/stackmff_v3_final.onnx',
                           mode='soft')
    """
    # Resolve tile parameters: explicit args take precedence, then module defaults
    te = _DEFAULT_TILE_ENABLED if tile_enabled is None else bool(tile_enabled)
    tbs = _DEFAULT_TILE_BLOCK_SIZE if tile_block_size is None else int(tile_block_size)
    to = _DEFAULT_TILE_OVERLAP if tile_overlap is None else int(tile_overlap)
    tt = _DEFAULT_TILE_THRESHOLD if tile_threshold is None else int(tile_threshold)
    sbs = _DEFAULT_AI_BATCH_SIZE if ai_batch_size is None else int(ai_batch_size)

    fusion = MultiFocusFusion(
        algorithm=algorithm,
        use_gpu=use_gpu,
        tile_enabled=te,
        tile_block_size=tbs,
        tile_overlap=to,
        tile_threshold=tt,
        ai_batch_size=sbs,
        fusion_parameters={'mode': mode} if mode is not None else None,
    )

    return fusion.fuse(input_source, img_resize=img_resize, **kwargs)