"""Benchmark the default render pipeline (MultiFocusFusion) for OpenFocus A/B/C.

Generates deterministic synthetic focus stacks (the same texture/depth/stack
model as ``tools/synthetic_benchmark.py``), renders them through the default
pipeline on the CPU and the OpenCL backend, and records wall time plus peak
resident memory for every run.  Results are written as one JSON report.
The benchmark runs the default production pipeline; set
``OPENFOCUS_PRECISION=bit-exact`` to measure the internal 0-LSB diagnostic
mode explicitly.

Usage::

    python tools/bench_default_pipeline.py --quick
    python tools/bench_default_pipeline.py --full --methods openfocus_c --repeat 1
    python tools/bench_default_pipeline.py --sizes 1024x768 2048x1536 --frames 8 \
        --methods openfocus_a openfocus_b openfocus_c --repeat 3
    python tools/bench_default_pipeline.py --waterfall --with-ecc --with-settings --quick

    python tools/bench_default_pipeline.py --memory-ring --sizes 1024x768 --dtype uint16
    python tools/bench_default_pipeline.py --memory-ring --ring-frames 12 --sizes 7680x4320 --with-disk

``--sizes`` is ``WIDTHxHEIGHT``.  When ``--sizes`` and ``--frames`` have the
same length they are paired, otherwise their cartesian product is used.
Large stacks are streamed to temporary TIFF files (and passed to the pipeline
as a directory) so the benchmark itself never holds an 8K x 100 stack in RAM;
the temporary directory is removed afterwards.
``--memory-ring`` measures pure compute instead of I/O: it keeps an in-memory
ring of frames (default 8, shrunk to the memory budget; ``--ring-frames``
overrides it and is refused when it would not fit) and feeds that ring through
the pipeline ``--cycles`` times (default 100) with no disk I/O.
``--with-disk`` additionally runs the regular disk-streamed benchmark for
``--sizes``/``--frames``.

``--waterfall`` profiles a render stage by stage instead of reporting a
single wall time.  It runs two scenarios per method/backend: a warm
memory-resident stack (one excluded warmup, median of three runs) and a cold
end-to-end run decoded from files under ``.tmp/`` (median of three runs).
``--with-ecc`` adds the ECC registration pre-pass, ``--with-settings`` adds
exposure matching, ``base_frame='first'``, output sharpening and automatic
defect repair.  A stage that the pipeline cannot measure is printed as
``n/a`` with the reason.  Unless ``--sizes``/``--frames`` are given, the
waterfall profiles only the first default size/frame pair.
"""
from __future__ import annotations

import argparse
import ctypes

import os
import gc
from pathlib import Path
import platform
import shutil
import statistics
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _path in (str(ROOT), str(TOOLS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from _common import write_json  # noqa: E402
from synthetic_benchmark import make_depth, make_stack, make_texture  # noqa: E402

METHODS = ("openfocus_a", "openfocus_b", "openfocus_c")
BACKENDS = ("cpu", "gpu")
# make_stack keeps a 25-level blur bank of float32 RGB images; above this the
# stack is streamed to disk instead.
_BLUR_BANK_LIMIT_BYTES = 1024 ** 3
_STACK_LEVELS = 25
_MAX_BLUR_SIGMA = 6.0

QUICK_SIZES = ("1024x768", "1600x1200")
QUICK_FRAMES = (8,)
QUICK_REPEAT = 2
FULL_SIZES = ("1920x1080", "3840x2160", "7680x4320")
FULL_FRAMES = (16, 50, 100)
FULL_REPEAT = 1
RING_DEFAULT_FRAMES = 8
RING_DEFAULT_CYCLES = 100
RING_WARMUP_CYCLES = 1
# The ring template is generated at a bounded edge and upscaled: an 8K
# float32 template would otherwise cost hundreds of MB of setup scratch.
_RING_TEMPLATE_MAX_EDGE = 1920
_RING_BAND = 0.10
# Kept free beside the ring so the machine never starts swapping.
_RING_SYSTEM_RESERVE_BYTES = 512 * 1024 ** 2

WATERFALL_STAGES = (
    "io_decode_ms", "host_alloc_and_hash_ms", "gpu_program_init_ms", "defect_detect_ms",
    "ecc_preprocess_ms", "ecc_solve_ms", "exposure_stats_ms", "warp_and_upload_ms",
    "fusion_compute_ms", "post_base_and_sharpen_ms", "readback_and_encode_ms",
)
WATERFALL_TIMED_RUNS = 3
WATERFALL_WARMUP_RUNS = 1
# Stages that never overlap each other, so their sum can be compared with the wall time.
# warp_and_upload_ms is excluded: deferred ECC warps run inside fusion_compute_ms.
_WATERFALL_ACCOUNTED = (
    "io_decode_ms", "host_alloc_and_hash_ms", "defect_detect_ms", "exposure_stats_ms",
    "fusion_compute_ms", "post_base_and_sharpen_ms", "readback_and_encode_ms",
)

# Sub-stages of the cold io_decode column, reported beside the waterfall.
WATERFALL_DECODE_DETAIL = ("file_open_meta_ms", "pixel_decompress_ms", "dtype_copy_ms")
# OpenCV TIFF compression codes; "default" keeps cv2's own default (LZW).
TIFF_COMPRESSION = {"default": None, "lzw": 5, "deflate": 8, "uncompressed": 1}
_MAX_DECODE_WORKERS = 8

try:  # optional: preferred RSS source
    import psutil
except Exception:  # pragma: no cover - psutil is optional
    psutil = None


# --------------------------------------------------------------------------
# Peak resident memory (psutil, else Windows GetProcessMemoryInfo, else rusage)
# --------------------------------------------------------------------------
class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_working_set() -> int | None:
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize)
    except Exception:
        pass
    return None


def _current_rss() -> int:
    if psutil is not None:
        return int(psutil.Process().memory_info().rss)
    if sys.platform == "win32":
        value = _windows_working_set()
        if value is not None:
            return value
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage * (1024 if sys.platform != "darwin" else 1))
    except Exception:
        return 0


def _format_bytes(value) -> str:
    value = float(value)
    return f"{value / 1024 ** 2:.1f} MB" if value < 1024 ** 3 else f"{value / 1024 ** 3:.2f} GB"


class PeakRss:
    """Sample RSS while a block runs and report its maximum."""

    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.start_bytes = self.peak_bytes = _current_rss()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self):
        while not self._stop.wait(self.interval):
            self.peak_bytes = max(self.peak_bytes, _current_rss())

    def __enter__(self):
        self.start_bytes = self.peak_bytes = _current_rss()
        self._thread = threading.Thread(target=self._sample, name="bench-rss", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.peak_bytes = max(self.peak_bytes, _current_rss())
        return False

    def report(self) -> dict:
        peak = self.peak_bytes
        return {
            "peak_rss_mb": round(peak / 1024 ** 2, 2),
            "rss_start_mb": round(self.start_bytes / 1024 ** 2, 2),
            "peak_rss_delta_mb": round(max(0, peak - self.start_bytes) / 1024 ** 2, 2),
        }


# --------------------------------------------------------------------------
# Deterministic synthetic stacks
# --------------------------------------------------------------------------
def _parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in text.lower().replace(" ", "").split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid size {text!r}; expected WIDTHxHEIGHT") from exc
    if width < 8 or height < 8:
        raise argparse.ArgumentTypeError(f"size {text!r} is too small")
    return width, height


def _cast_frame(frame: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if dtype == np.uint16:
        return (frame.astype(np.uint16) * 257)
    return frame.astype(np.uint8)


def _blur_level(image: np.ndarray, sigma: float) -> np.ndarray:
    import cv2
    return image if sigma < 1e-3 else cv2.GaussianBlur(image, (0, 0), float(sigma))


def _tiff_write_params(compression) -> list:
    code = TIFF_COMPRESSION.get(compression) if isinstance(compression, str) else compression
    import cv2
    return [] if code is None else [cv2.IMWRITE_TIFF_COMPRESSION, int(code)]


def _stream_stack(directory: Path, height: int, width: int, count: int, dtype: np.dtype,
                  compression="default") -> None:
    """Write a deterministic focus stack one frame at a time.

    A true focus stack needs the whole multi-level blur bank, which does not
    fit beside an 8K frame set.  Large stacks therefore use a bounded model:
    each frame keeps the depth band around its focus distance sharp and blends
    towards a defocused frame outside it.  Memory stays at a handful of frames.
    """
    import cv2
    gt, depth = make_texture(height, width).astype(np.float32), make_depth(height, width)
    band = 0.10
    for index, z in enumerate(np.linspace(0, 1, count)):
        sigma = _MAX_BLUR_SIGMA * (0.25 + 0.75 * abs(2.0 * z - 1.0))
        frame = _blur_level(gt, float(sigma))
        weight = np.exp(-((depth - z) ** 2) / (2.0 * band ** 2)).astype(np.float32)[..., None]
        frame *= 1.0 - weight
        frame += gt * weight
        np.clip(frame, 0, 255, out=frame)
        cv2.imwrite(str(directory / f"frame_{index:04d}.tif"), _cast_frame(frame, dtype), _tiff_write_params(compression))


def _prepare_stack(height: int, width: int, count: int, dtype: np.dtype, seed: int,
                   workdir: Path, compression="default"):
    """Return ``(input_source, cleanup_dir, stack_model)`` for one stack."""
    bank_bytes = _STACK_LEVELS * height * width * 3 * np.dtype(np.float32).itemsize
    if bank_bytes <= _BLUR_BANK_LIMIT_BYTES:
        gt, depth = make_texture(height, width), make_depth(height, width)
        frames = [_cast_frame(frame, dtype) for frame in make_stack(gt, depth, count, seed=seed)]
        return frames, None, "blur-bank"
    directory = Path(tempfile.mkdtemp(prefix="stack-", dir=str(workdir)))
    try:
        _stream_stack(directory, height, width, count, dtype, compression)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return str(directory), directory, "bounded-focus-band"


# --------------------------------------------------------------------------
# Memory ring: resident frames cycled through the pipeline (no disk I/O)
# --------------------------------------------------------------------------
def _ring_template(height: int, width: int):
    """Return ``(base, depth)`` for the resident ring frames.

    The texture/depth model matches ``_stream_stack`` but is generated at a
    bounded resolution and upscaled, so 8K setup needs a few hundred MB rather
    than a few GB of float32 scratch.
    """
    import cv2
    scale = min(1.0, _RING_TEMPLATE_MAX_EDGE / max(height, width))
    gh, gw = max(1, int(round(height * scale))), max(1, int(round(width * scale)))
    texture, depth = make_texture(gh, gw), make_depth(gh, gw)
    if (gh, gw) != (height, width):
        texture = cv2.resize(texture, (width, height), interpolation=cv2.INTER_CUBIC)
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
    base = np.clip(texture, 0, 255).astype(np.uint8)
    del texture
    return base, np.ascontiguousarray(depth, dtype=np.float32)


def _fill_ring_frame(slot: np.ndarray, base: np.ndarray, depth: np.ndarray, z: float) -> None:
    """Write one focus-band frame: sharp where ``depth == z``, blurred elsewhere."""
    blurred = _blur_level(base, _MAX_BLUR_SIGMA * (0.25 + 0.75 * abs(2.0 * z - 1.0)))
    weight = np.exp(-((depth - z) ** 2) / (2.0 * _RING_BAND ** 2)).astype(np.float32)
    inverse = 1.0 - weight
    channel = np.empty(depth.shape, np.float32)
    for index in range(3):
        np.multiply(blurred[..., index], inverse, out=channel)
        channel += base[..., index] * weight
        np.clip(channel, 0, 255, out=channel)
        if slot.dtype == np.uint16:
            channel *= 257
        slot[..., index] = channel


def _build_ring(height: int, width: int, count: int, dtype: np.dtype) -> list:
    """Allocate the resident ring and fill it with a deterministic focus stack."""
    base, depth = _ring_template(height, width)
    ring = []
    try:
        for z in np.linspace(0, 1, count):
            slot = np.empty((height, width, 3), dtype)
            _fill_ring_frame(slot, base, depth, float(z))
            ring.append(slot)
    except BaseException:
        ring.clear()
        raise
    finally:
        del base, depth
        gc.collect()
    return ring


def _ring_plan(height: int, width: int, dtype: np.dtype, requested_frames) -> dict:
    """Decide the ring size, refusing sizes that would push the machine into swap.

    The budget is physical free memory minus a fixed safety margin.  It has to
    cover the resident ring, the pipeline working set for one cycle and the
    setup scratch used while generating the ring.
    """
    from core import resource_policy
    from core.multi_focus_fusion import estimate_peak_bytes

    itemsize = np.dtype(dtype).itemsize
    pixels = int(height) * int(width)
    frame_bytes = pixels * 3 * itemsize
    snapshot = resource_policy.probe_memory()
    available = int(snapshot.available_ram)
    budget = max(0, available - _RING_SYSTEM_RESERVE_BYTES) if available else 0
    probe = np.broadcast_to(np.zeros((1, 1, 3), dtype), (height, width, 3))
    pipeline_peak = max(estimate_peak_bytes(method, [probe] * RING_DEFAULT_FRAMES,
                                           height=height, width=width) for method in METHODS)
    template_peak = pixels * 3 * 4 + pixels * 3
    generation_scratch = 2 * frame_bytes + 3 * pixels * 4
    setup_bytes = max(template_peak, generation_scratch)
    peak_extra = max(pipeline_peak, setup_bytes)
    plan = {
        "frame_bytes": frame_bytes, "requested_frames": requested_frames,
        "adaptive": requested_frames is None, "pipeline_peak_bytes": int(pipeline_peak),
        "setup_bytes": int(setup_bytes), "available_ram_bytes": available,
        "ram_budget_bytes": budget,
    }
    if not available:
        count = requested_frames or RING_DEFAULT_FRAMES
        print("warning: available memory could not be probed; the ring size is not verified",
              file=sys.stderr)
        plan.update(ring_frames=count, ring_bytes=count * frame_bytes, verified=False)
        return plan
    headroom = max(0, budget - peak_extra)
    if requested_frames is not None:
        if requested_frames * frame_bytes > headroom:
            raise SystemExit(
                f"memory ring does not fit: {requested_frames} frames x {_format_bytes(frame_bytes)} = "
                f"{_format_bytes(requested_frames * frame_bytes)} requested, but only {_format_bytes(headroom)} "
                f"is available after reserving {_format_bytes(peak_extra)} for the pipeline or ring setup "
                f"(available {_format_bytes(available)}, "
                f"budget {_format_bytes(budget)}, dtype {np.dtype(dtype).name}). Lower --ring-frames, "
                f"use a smaller --dtype or --sizes, or free memory.")
        count = requested_frames
    else:
        fits = headroom // frame_bytes
        if fits < 2:
            raise SystemExit(
                f"memory ring does not fit: even 2 frames x {_format_bytes(frame_bytes)} exceeds the "
                f"{_format_bytes(headroom)} left after reserving {_format_bytes(peak_extra)} for the pipeline "
                f"or ring setup (available {_format_bytes(available)}, "
                f"budget {_format_bytes(budget)}). Use a smaller --sizes or free memory.")
        count = min(RING_DEFAULT_FRAMES, int(fits))
    plan.update(ring_frames=count, ring_bytes=count * frame_bytes, verified=True)
    return plan


# --------------------------------------------------------------------------
# Pipeline runs
# --------------------------------------------------------------------------
def _gpu_info() -> dict:
    try:
        from fusion_methods import _openfocus_gpu
        name = _openfocus_gpu.probe_device_name()
        return {"available": bool(name), "device": name or None}
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "device": None, "error": str(exc)}


def _run_once(method: str, backend: str, input_source) -> dict:
    from core.multi_focus_fusion import MultiFocusFusion

    entry = {"method": method, "backend": backend}
    fusion = MultiFocusFusion(algorithm=method, use_gpu=(backend == "gpu"))
    sampler = PeakRss()
    started = time.perf_counter()
    try:
        with sampler:
            output = fusion.fuse(input_source)
        entry["seconds"] = round(time.perf_counter() - started, 3)
        entry.update(sampler.report())
        entry["output_shape"] = list(output.shape)
        entry["output_dtype"] = str(output.dtype)
        entry["device"] = fusion.get_info().get("device", "")
        entry["status"] = "fallback" if backend == "gpu" and entry["device"] == "CPU" else "ok"
    except Exception as exc:  # noqa: BLE001 - a failed run is recorded, not fatal
        entry["seconds"] = round(time.perf_counter() - started, 3)
        entry.update(sampler.report())
        entry["status"] = "error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def _warmup(method: str, backend: str) -> None:
    """Compile kernels once so the first timed run is not a JIT measurement."""
    from core.multi_focus_fusion import MultiFocusFusion

    rng = np.random.default_rng(7)
    frames = [rng.integers(0, 256, (96, 96, 3), dtype=np.uint8) for _ in range(2)]
    try:
        MultiFocusFusion(algorithm=method, use_gpu=(backend == "gpu")).fuse(frames)
    except Exception:
        pass


def _run_ring(method: str, backend: str, ring: list, cycles: int) -> dict:
    """Cycle the resident ring through one pipeline, timing every cycle."""
    from core.multi_focus_fusion import MultiFocusFusion

    entry = {"method": method, "backend": backend, "cycles": cycles,
             "warmup_cycles": RING_WARMUP_CYCLES}
    times: list[float] = []
    sampler, fusion = PeakRss(), None
    try:
        fusion = MultiFocusFusion(algorithm=method, use_gpu=(backend == "gpu"))
        with sampler:
            for _ in range(RING_WARMUP_CYCLES):
                output = fusion.fuse(ring)
                del output
            for _ in range(cycles):
                started = time.perf_counter()
                output = fusion.fuse(ring)
                times.append(time.perf_counter() - started)
                del output
        entry.update(sampler.report())
        entry["cycles_completed"] = len(times)
        entry["seconds_total"] = round(sum(times), 3)
        entry["seconds_per_cycle"] = round(statistics.fmean(times), 4)
        entry["ms_per_cycle"] = round(statistics.fmean(times) * 1000.0, 3)
        entry["seconds_min"] = round(min(times), 4)
        entry["seconds_median"] = round(statistics.median(times), 4)
        entry["seconds_max"] = round(max(times), 4)
        device = fusion.get_info().get("device", "")
        entry["device"] = device
        entry["status"] = "fallback" if backend == "gpu" and device == "CPU" else "ok"
    except Exception as exc:  # noqa: BLE001 - a failed run is recorded, not fatal
        entry.update(sampler.report())
        entry["cycles_completed"] = len(times)
        if times:
            entry["seconds_total"] = round(sum(times), 3)
            entry["seconds_per_cycle"] = round(statistics.fmean(times), 4)
            entry["ms_per_cycle"] = round(statistics.fmean(times) * 1000.0, 3)
        entry["status"] = "error"
        entry["error"] = f"{type(exc).__name__}: {exc}"
    return entry


def _run_memory_ring(args, dtype: np.dtype, gpu: dict) -> dict:
    """Measure pure compute by feeding a resident ring through the pipeline."""
    if "gpu" in args.backends and not gpu["available"]:
        print("OpenCL GPU is unavailable; skipping the gpu backend", file=sys.stderr)
    backends = [backend for backend in args.backends if backend != "gpu" or gpu["available"]]
    section = {"cycles": args.cycles, "warmup_cycles": RING_WARMUP_CYCLES,
               "dtype": args.dtype, "sizes": [], "summary": []}
    warmed: set[tuple[str, str]] = set()
    for width, height in args.sizes:
        plan = _ring_plan(height, width, dtype, args.ring_frames)
        print(f"\nmemory ring {width}x{height} x{plan['ring_frames']} frames ({args.dtype}, "
              f"{_format_bytes(plan['ring_bytes'])} resident; available "
              f"{_format_bytes(plan['available_ram_bytes'])}, budget {_format_bytes(plan['ram_budget_bytes'])}, "
              f"pipeline reserve {_format_bytes(plan['pipeline_peak_bytes'])}, setup "
              f"{_format_bytes(plan['setup_bytes'])})")
        ring = _build_ring(height, width, plan["ring_frames"], dtype)
        try:
            entries = []
            print(f"  {'method':<12} {'backend':<8} {'cycles':>7} {'total s':>9} {'ms/cycle':>10} "
                  f"{'min ms':>9} {'median ms':>10} status")
            for method in args.methods:
                for backend in backends:
                    if (method, backend) not in warmed:
                        _warmup(method, backend)
                        warmed.add((method, backend))
                    entry = _run_ring(method, backend, ring, args.cycles)
                    entry.update({"ring_frames": plan["ring_frames"], "shape": [height, width],
                                  "dtype": args.dtype, "ring_bytes": plan["ring_bytes"]})
                    entries.append(entry)
                    min_ms, median_ms = entry.get("seconds_min"), entry.get("seconds_median")
                    print(f"  {method:<12} {backend:<8} {entry['cycles_completed']:>7} "
                          f"{entry.get('seconds_total', 0.0):>9.3f} {entry.get('ms_per_cycle', 0.0):>10.3f} "
                          f"{1000.0 * min_ms if min_ms is not None else 0.0:>9.3f} "
                          f"{1000.0 * median_ms if median_ms is not None else 0.0:>10.3f} {entry['status']}"
                          + (f"  {entry['error']}" if entry["status"] == "error" else ""), flush=True)
                    gc.collect()
            section["sizes"].append({"shape": [height, width], **plan, "runs": entries})
            section["summary"].extend(
                {"method": entry["method"], "backend": entry["backend"], "shape": [height, width],
                 "ring_frames": plan["ring_frames"], "dtype": args.dtype,
                 "cycles": entry["cycles_completed"], "ms_per_cycle": entry.get("ms_per_cycle"),
                 "seconds_total": entry.get("seconds_total"), "status": entry["status"]}
                for entry in entries if entry["status"] in ("ok", "fallback"))
        finally:
            del ring
            gc.collect()
    return section


def _summarize(runs: list[dict]) -> list[dict]:
    groups: dict[tuple, list[float]] = {}
    for run in runs:
        if run.get("status") not in ("ok", "fallback"):
            continue
        key = (run["method"], run["backend"], run["frames"], tuple(run["shape"]), run["dtype"])
        groups.setdefault(key, []).append(run["seconds"])
    rows = []
    for (method, backend, frames, shape, dtype), seconds in groups.items():
        rows.append({
            "method": method, "backend": backend, "frames": frames,
            "shape": list(shape), "dtype": dtype, "runs": len(seconds),
            "seconds_min": round(min(seconds), 3),
            "seconds_median": round(statistics.median(seconds), 3),
        })
    return rows


def _print_summary(summary: list[dict]) -> None:
    print(f"{'method':<12} {'backend':<8} {'frames':>6} {'shape':>14} {'dtype':>7} {'min s':>9} {'median s':>9}")
    for row in summary:
        shape = f"{row['shape'][1]}x{row['shape'][0]}"
        print(f"{row['method']:<12} {row['backend']:<8} {row['frames']:>6} {shape:>14} "
              f"{row['dtype']:>7} {row['seconds_min']:>9.3f} {row['seconds_median']:>9.3f}")


# --------------------------------------------------------------------------
# Waterfall profile: one row per pipeline stage
# --------------------------------------------------------------------------
def _stage_total(report: dict, path: str):
    entry = report.get("stages", {}).get(path)
    return None if entry is None else float(entry["total_ms"])


def _write_stack_files(directory: Path, frames, compression="default") -> list[Path]:
    import cv2
    directory.mkdir(parents=True, exist_ok=True)
    params = _tiff_write_params(compression)
    paths = []
    for index, frame in enumerate(frames):
        path = directory / f"frame_{index:04d}.tif"
        if not cv2.imwrite(str(path), frame, params):
            raise RuntimeError(f"failed to write {path}")
        paths.append(path)
    return paths


def _decode_stack(paths, should_cancel=None) -> list:
    """Decode files through the production source path (used by the cold scenario).

    The scan is header-only: display previews are import-time UI work and the
    benchmark only consumes full-resolution pixels. Header parsing and ordered
    resolution both run in a bounded pool, so file decode overlaps across frames
    the same way the GPU frame loop overlaps decode with compute.
    """
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from core import source_frames
    if not paths:
        return []
    workers = min(_MAX_DECODE_WORKERS, max(1, (os.cpu_count() or 2) // 2), len(paths))

    def scan(path):
        return source_frames.scan_source(str(path), header_only=True, should_cancel=should_cancel)[0]

    # copy_context() must run on the submitting thread so the decode breakdown
    # (and cancellation scope) reaches the workers.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(copy_context().run, scan, path) for path in paths]
        sources = [future.result() for future in futures]
    from core import resource_policy
    frames_bytes = max((int(np.prod(source.shape)) * source.dtype.itemsize for source in sources), default=0)
    shape = sources[0].shape if sources else (0, 0)
    plan = resource_policy.plan_execution(resource_policy.Workload(
        algorithm="decode", frames=len(sources), height=shape[0], width=shape[1] if len(shape) > 1 else 0,
        channels=shape[2] if len(shape) > 2 else 1, itemsize=sources[0].dtype.itemsize if sources else 1,
        per_worker_bytes=frames_bytes * 3, outer_tasks=min(_MAX_DECODE_WORKERS, len(sources))))
    workers = max(1, min(workers, plan.workers, plan.max_in_flight))
    # Admission enforces the desktop-reserve ceiling per decode, not per batch;
    # keep the batch inside it so parallel decodes do not drain each other.
    ceiling = resource_policy.ram_ceiling(resource_policy.probe_memory())
    if frames_bytes:
        workers = max(1, min(workers, ceiling // (frames_bytes * 2)))
    with source_frames.source_tiff_workers(2):
        return list(source_frames.resolve_frames_in_order(sources, workers, should_cancel=should_cancel))


def _ecc_align(frames, use_gpu: bool):
    from core.algorithms import desktop_registration_parameters
    from core.workers import _align_ordered
    parameters = desktop_registration_parameters("ecc")
    parameters["failure_policy"] = "continue"  # a benchmark never aborts on one rejected frame
    aligned, _registration = _align_ordered(
        frames, method="ecc", parameters=parameters, downscale_width=None,
        exposure_match=True, use_gpu=use_gpu, defer_warps=True)
    return aligned


def _repair_defects(frames):
    from utils.sensor_cleanup import repair_persistent_defects
    return repair_persistent_defects(frames)


def _sharpen_output(result):
    from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, sharpen_output
    return sharpen_output(result, strength=DEFAULT_SHARPEN_STRENGTH)


def _encode_output(result) -> None:
    import cv2
    ok, _encoded = cv2.imencode(".tif", result)
    if not ok:
        raise RuntimeError("output encoding failed")


def _waterfall_measure(method: str, backend: str, *, preloaded, paths, cold: bool, args) -> dict:
    """Run the configured pipeline once under a fresh profile and return its report."""
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.performance_profile import PerformanceProfile, active

    # Copying preloaded frames is setup, not pipeline work: it keeps repeated runs
    # independent and stays outside the profiled region.
    source = None if cold else [frame.copy() if isinstance(frame, np.ndarray) else frame
                                for frame in preloaded]
    from core import source_frames
    profile, decode_detail = PerformanceProfile(), None
    with active(profile):
        if cold:
            with profile.stage("io_decode"), source_frames.decode_breakdown() as breakdown:
                frames = _decode_stack(paths)
            decode_detail = breakdown.report()
        else:
            frames = source
        if args.with_settings:
            with profile.stage("defect_detect"):
                frames = _repair_defects(frames)
        if args.with_ecc:
            frames = _ecc_align(frames, backend == "gpu")
        fusion = MultiFocusFusion(
            algorithm=method, use_gpu=(backend == "gpu"), exposure_match=True,
            base_frame="first" if args.with_settings else "none")
        result = fusion.fuse(frames)
        if args.with_settings:
            with profile.stage("sharpen"):
                result = _sharpen_output(result)
        with profile.stage("encode"):
            _encode_output(result)
    report = profile.report("ok")
    if decode_detail is not None:
        report["io_decode_breakdown"] = decode_detail
    return report


def _waterfall_fields(report: dict, *, scenario: str, args, program_init) -> tuple[dict, dict]:
    """Map a profile report onto the fixed stage columns; None means n/a."""
    fields: dict = {}
    notes: dict = {}

    def put(name, value, reason=None, note=None):
        fields[name] = None if value is None else round(float(value), 3)
        if fields[name] is None:
            notes[name] = reason or "not measured"
        elif note:
            notes[name] = note

    decode = _stage_total(report, "io_decode")
    if scenario == "cold":
        put("io_decode_ms", decode,
            reason="decode stage not recorded",
            note="production decode path (scan_source + resolve_frame); the OS may cache file contents after the first run")
    else:
        put("io_decode_ms", None, "frames are preloaded into memory before the timed region")

    sessions = report.get("sessions") or {}
    host_parts = [value for value in (
        _stage_total(report, "materialize"),
        float(sessions.get("hash_ms") or 0.0),
        float(sessions.get("construct_ms") or 0.0),
    ) if value]
    if host_parts:
        put("host_alloc_and_hash_ms", sum(host_parts), note="materialize stage + session hash/construct")
    else:
        put("host_alloc_and_hash_ms", None, "no host staging stage and no session hash/construct recorded")

    value, reason = program_init
    put("gpu_program_init_ms", value, reason=reason,
        note=None if value is None else "one-time OpenCL program build, measured in setup outside the timed runs")

    if not args.with_settings:
        put("defect_detect_ms", None, "auto defect repair disabled (pass --with-settings)")
    else:
        put("defect_detect_ms", _stage_total(report, "defect_detect"),
            reason="defect repair recorded no stage")

    step_ecc = _stage_total(report, "step.ecc")
    ecc_reason = (f"parallel ECC path records a single step.ecc stage ({step_ecc:.3f} ms); "
                  "prepare/solve are only split in the sequential path") if step_ecc is not None \
        else "ECC alignment recorded no stage"
    if not args.with_ecc:
        for name in ("ecc_preprocess_ms", "ecc_solve_ms"):
            put(name, None, "ECC alignment disabled (pass --with-ecc)")
    else:
        put("ecc_preprocess_ms", _stage_total(report, "registration.prepare"), reason=ecc_reason)
        put("ecc_solve_ms", _stage_total(report, "registration.estimate"), reason=ecc_reason)

    put("exposure_stats_ms", _stage_total(report, "exposure_gains"),
        reason="exposure matching recorded no stage")

    if not args.with_ecc:
        put("warp_and_upload_ms", None, "no ECC alignment (pass --with-ecc)")
    else:
        warp = report.get("deferred_alignment") or {}
        if warp.get("seconds") is None:
            put("warp_and_upload_ms", None, "ECC warp time not recorded (no deferred warps ran)")
        else:
            put("warp_and_upload_ms", float(warp["seconds"]) * 1000.0,
                note=f"ECC warp only ({int(warp.get('warps') or 0)} warps); GPU upload is not separately instrumented")

    put("fusion_compute_ms", _stage_total(report, "full_frame"), reason="fusion recorded no full_frame stage")

    base, sharpen = _stage_total(report, "base_correction"), _stage_total(report, "sharpen")
    post_parts = [value for value in (base, sharpen) if value is not None]
    if post_parts:
        put("post_base_and_sharpen_ms", sum(post_parts),
            note="base correction + output sharpen" if sharpen is not None
            else "base correction only; output sharpen disabled (pass --with-settings)")
    else:
        put("post_base_and_sharpen_ms", None, "base correction and sharpen recorded no stage")

    put("readback_and_encode_ms", _stage_total(report, "encode"),
        reason="output encode recorded no stage",
        note="output encode only; GPU readback happens inside fusion_compute (the fusion API returns a host array)")
    breakdown = report.get("io_decode_breakdown") or {}
    detail = {name: breakdown.get(name) for name in WATERFALL_DECODE_DETAIL} if scenario == "cold" else {}
    return fields, notes, detail


def _waterfall_median(reports: list[dict], *, scenario: str, args, program_init) -> dict:
    per_run = [_waterfall_fields(report, scenario=scenario, args=args, program_init=program_init)
               for report in reports]
    stages, notes, detail = {}, {}, {}
    for name in WATERFALL_STAGES:
        numbers = [fields[name] for fields, _, _ in per_run if fields.get(name) is not None]
        stages[name] = round(statistics.median(numbers), 3) if numbers else None
        note = next((run_notes[name] for _, run_notes, _ in reversed(per_run) if name in run_notes), None)
        if stages[name] is None:
            notes[name] = note or "not measured"
        elif note and len(numbers) < len(per_run):
            notes[name] = f"{note}; {len(numbers)}/{len(per_run)} runs measured"
        elif note:
            notes[name] = note
    for name in WATERFALL_DECODE_DETAIL:
        numbers = [run_detail[name] for _, _, run_detail in per_run if run_detail.get(name) is not None]
        detail[name] = round(statistics.median(numbers), 3) if numbers else None
    return {"stages": stages, "notes": notes, "decode_detail": detail or None, "runs": len(reports),
            "wall_ms": round(statistics.median(float(r.get("wall_ms", 0.0)) for r in reports), 3)}


def _measure_program_init(backend: str) -> tuple:
    """One-time OpenCL program build, measured once per process (setup, not a timed run)."""
    if backend != "gpu":
        return None, "CPU backend: no GPU programs"
    try:
        from fusion_methods import _openfocus_gpu
        from utils.performance_profile import PerformanceProfile, active
    except Exception as exc:  # noqa: BLE001 - recorded as the n/a reason
        return None, f"OpenCL backend unavailable: {exc}"
    profile = PerformanceProfile()
    try:
        with active(profile), profile.stage("gpu_program_init"):
            _openfocus_gpu.warm_programs()
    except Exception as exc:  # noqa: BLE001 - recorded as the n/a reason
        return None, f"OpenCL program build failed: {type(exc).__name__}: {exc}"
    entry = profile.report("setup")["stages"].get("gpu_program_init")
    return (round(entry["total_ms"], 3) if entry else 0.0), None


def _format_ms(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _accounted_total(stages: dict) -> float:
    return sum(stages[name] for name in _WATERFALL_ACCOUNTED if stages.get(name) is not None)


def _print_waterfall(header: str, warm: dict, cold: dict) -> None:
    print(f"\n{header}")
    print(f"  warm: median of {warm['runs']} runs ({WATERFALL_WARMUP_RUNS} warmup excluded); "
          f"cold: median of {cold['runs']} runs")
    print(f"  {'stage':<26} {'warm ms':>12} {'cold ms':>12}")
    for name in WATERFALL_STAGES:
        print(f"  {name:<26} {_format_ms(warm['stages'][name]):>12} {_format_ms(cold['stages'][name]):>12}")
    print(f"  {'wall_ms (median)':<26} {warm['wall_ms']:>12.3f} {cold['wall_ms']:>12.3f}")
    warm_total, cold_total = _accounted_total(warm["stages"]), _accounted_total(cold["stages"])
    print(f"  {'accounted_ms':<26} {warm_total:>12.3f} {cold_total:>12.3f}")
    print(f"  {'unaccounted_ms':<26} {max(0.0, warm['wall_ms'] - warm_total):>12.3f} "
          f"{max(0.0, cold['wall_ms'] - cold_total):>12.3f}")
    if warm.get("decode_detail") or cold.get("decode_detail"):
        print(f"  io_decode detail (cold): "
              + " ".join(f"{name}={_format_ms(value)}" for name, value in (cold.get("decode_detail") or {}).items()))
    notes = []
    for name in WATERFALL_STAGES:
        for label, summary in (("warm", warm), ("cold", cold)):
            if note := summary["notes"].get(name):
                notes.append(f"{name} [{label}]: {note}")
    if notes:
        print("  notes:")
        for note in notes:
            print(f"    - {note}")
    print("  accounted = sum of non-overlapping stage columns; unaccounted includes n/a stages and pipeline overhead")


def _run_waterfall(args, dtype: np.dtype, gpu: dict, workdir: Path) -> list[dict]:
    pairs = list(zip(args.sizes, args.frames)) if len(args.sizes) == len(args.frames) \
        else [(size, count) for size in args.sizes for count in args.frames]
    if not args.waterfall_all_pairs:
        pairs = pairs[:1]
    if "gpu" in args.backends and not gpu["available"]:
        print("OpenCL GPU is unavailable; skipping the gpu backend", file=sys.stderr)
    backends = [backend for backend in args.backends if backend != "gpu" or gpu["available"]]
    program_init = {backend: _measure_program_init(backend) for backend in backends}
    entries = []
    for size, count in pairs:
        width, height = size
        frames, cleanup, stack_model = _prepare_stack(height, width, count, dtype, args.seed, workdir,
                                                      args.tiff_compression)
        stack_dir = workdir / "waterfall" / f"{width}x{height}x{count}"
        try:
            if isinstance(frames, str):
                paths, preloaded = sorted(Path(frames).glob("*.tif")), None
            else:
                paths, preloaded = _write_stack_files(stack_dir, frames, args.tiff_compression), frames
            for method in args.methods:
                for backend in backends:
                    summaries = {}
                    for scenario in ("warm", "cold"):
                        if scenario == "warm" and preloaded is None:
                            print(f"{method:<12} {backend:<8} warm skipped: the streamed stack does not fit in memory\n",
                                  file=sys.stderr)
                            continue
                        cold = scenario == "cold"
                        warmups = WATERFALL_WARMUP_RUNS if not cold else 0
                        for _ in range(warmups):
                            _waterfall_measure(method, backend, preloaded=preloaded, paths=paths, cold=cold, args=args)
                            gc.collect()
                        runs = []
                        for index in range(WATERFALL_TIMED_RUNS):
                            runs.append(_waterfall_measure(method, backend, preloaded=preloaded, paths=paths,
                                                           cold=cold, args=args))
                            gc.collect()
                            print(f"{method:<12} {backend:<8} {scenario:<4} {width}x{height} x{count} "
                                  f"run {index + 1}/{WATERFALL_TIMED_RUNS}: {runs[-1]['wall_ms'] / 1000:.3f}s",
                                  flush=True)
                        summaries[scenario] = _waterfall_median(
                            runs, scenario=scenario, args=args, program_init=program_init[backend])
                        entries.append({
                            "method": method, "backend": backend, "scenario": scenario,
                            "shape": [height, width], "frames": count, "dtype": args.dtype,
                            "stack": stack_model, **summaries[scenario],
                        })
                    if len(summaries) == 2:
                        _print_waterfall(f"{method} / {backend} / {width}x{height} x{count}",
                                         summaries["warm"], summaries["cold"])
        finally:
            del frames
            if cleanup is not None:
                shutil.rmtree(cleanup, ignore_errors=True)
            shutil.rmtree(stack_dir, ignore_errors=True)
            gc.collect()
    return entries


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="small default workload (default)")
    mode.add_argument("--full", action="store_true", help="scale up to 8K x 100 frames")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--sizes", nargs="+", type=_parse_size, help="WIDTHxHEIGHT")
    parser.add_argument("--frames", nargs="+", type=int, help="frame counts")
    parser.add_argument("--repeat", type=int, help="timed repetitions per configuration")
    parser.add_argument("--dtype", choices=("uint8", "uint16"), default="uint8")
    parser.add_argument("--tiff-compression", choices=tuple(TIFF_COMPRESSION), default="default",
                        help="compression for the benchmark TIFF stack (default: OpenCV's own default, LZW)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / ".tmp" / "bench" / "default_pipeline.json")
    parser.add_argument("--waterfall", action="store_true",
                        help="profile one render stage by stage (warm memory + cold disk scenarios)")
    parser.add_argument("--with-ecc", action="store_true",
                        help="waterfall: run the ECC registration pre-pass")
    parser.add_argument("--with-settings", action="store_true",
                        help="waterfall: enable exposure match, base frame 'first', output sharpen and auto defect repair")
    parser.add_argument("--memory-ring", action="store_true",
                        help="measure pure compute: cycle a resident in-memory frame ring through the pipeline (no disk I/O)")
    parser.add_argument("--ring-frames", type=int, default=None,
                        help="memory-ring: resident frame count (default: adaptive, at most 8; an explicit value must fit in RAM)")
    parser.add_argument("--cycles", type=int, default=None,
                        help=f"memory-ring: pipeline cycles over the resident ring (default {RING_DEFAULT_CYCLES})")
    parser.add_argument("--with-disk", action="store_true",
                        help="memory-ring: also run the regular disk-streamed benchmark for --sizes/--frames")
    args = parser.parse_args(argv)
    sizes_given, frames_given = args.sizes is not None, args.frames is not None
    full = bool(args.full)
    args.sizes = args.sizes or [_parse_size(s) for s in (FULL_SIZES if full else QUICK_SIZES)]
    args.frames = args.frames or list(FULL_FRAMES if full else QUICK_FRAMES)
    args.repeat = args.repeat if args.repeat is not None else (FULL_REPEAT if full else QUICK_REPEAT)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if any(count < 1 for count in args.frames):
        parser.error("--frames values must be at least 1")
    if args.waterfall and args.memory_ring:
        parser.error("--waterfall and --memory-ring are separate modes")
    if args.ring_frames is not None and args.ring_frames < 2:
        parser.error("--ring-frames must be at least 2")
    explicit_cycles = args.cycles is not None
    args.cycles = RING_DEFAULT_CYCLES if args.cycles is None else args.cycles
    if args.cycles < 1:
        parser.error("--cycles must be at least 1")
    if not args.memory_ring and (args.ring_frames is not None or args.with_disk or explicit_cycles):
        parser.error("--ring-frames, --cycles and --with-disk require --memory-ring")
    args.waterfall_all_pairs = bool(sizes_given or frames_given)
    return args


def main(argv=None) -> int:
    args = _parse_args(argv)
    dtype = np.dtype(args.dtype)
    mode = "full" if args.full else "quick"
    pairs = list(zip(args.sizes, args.frames)) if len(args.sizes) == len(args.frames) \
        else [(size, count) for size in args.sizes for count in args.frames]

    workdir = ROOT / ".tmp" / "bench"
    workdir.mkdir(parents=True, exist_ok=True)
    gpu = _gpu_info()
    report = {
        "tool": "bench_default_pipeline",
        "mode": mode,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencl": gpu,
            "psutil": getattr(psutil, "__version__", None),
        },
        "config": {
            "methods": args.methods, "backends": args.backends,
            "sizes": [f"{w}x{h}" for w, h in args.sizes], "frames": args.frames,
            "repeat": args.repeat, "dtype": args.dtype, "seed": args.seed,
        },
        "runs": [],
    }

    if args.memory_ring:
        report["mode"] = "memory-ring"
        report["config"].update({"ring_frames": args.ring_frames, "cycles": args.cycles,
                                 "with_disk": args.with_disk})
        report["memory_ring"] = _run_memory_ring(args, dtype, gpu)
        if not args.with_disk:
            report["summary"] = []
            write_json(args.out, report)
            print(f"\nwrote {args.out}")
            return 0

    if args.waterfall:
        report["mode"] = "waterfall"
        report["waterfall"] = _run_waterfall(args, dtype, gpu, workdir)
        write_json(args.out, report)
        print(f"\nwrote {args.out}")
        return 0

    skipped_gpu = not gpu["available"]
    if skipped_gpu and "gpu" in args.backends:
        for method in args.methods:
            report["runs"].append({
                "method": method, "backend": "gpu", "status": "skipped",
                "reason": "OpenCL GPU is unavailable",
            })
    warmed: set[tuple[str, str]] = set()
    for size, count in pairs:
        width, height = size
        frames, cleanup, stack_model = _prepare_stack(height, width, count, dtype, args.seed, workdir,
                                                      args.tiff_compression)
        try:
            for method in args.methods:
                for backend in args.backends:
                    if backend == "gpu" and skipped_gpu:
                        continue
                    if (method, backend) not in warmed:
                        _warmup(method, backend)
                        warmed.add((method, backend))
                    for repeat in range(args.repeat):
                        entry = _run_once(method, backend, frames if isinstance(frames, str) else list(frames))
                        entry.update({"frames": count, "shape": [height, width],
                                      "dtype": args.dtype, "repeat": repeat, "stack": stack_model})
                        report["runs"].append(entry)
                        print(f"{method:<12} {backend:<8} {width}x{height} x{count} "
                              f"repeat {repeat + 1}/{args.repeat}: {entry['seconds']:.3f}s "
                              f"({entry['status']})", flush=True)
        finally:
            del frames
            if cleanup is not None:
                shutil.rmtree(cleanup, ignore_errors=True)
            gc.collect()

    report["summary"] = _summarize(report["runs"])
    write_json(args.out, report)
    print(f"\nwrote {args.out}")
    _print_summary(report["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
