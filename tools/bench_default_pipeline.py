"""Benchmark the default render pipeline (MultiFocusFusion) for OpenFocus A/B/C.

Generates deterministic synthetic focus stacks (the same texture/depth/stack
model as ``tools/synthetic_benchmark.py``), renders them through the default
pipeline on the CPU and the OpenCL backend, and records wall time plus peak
resident memory for every run.  Results are written as one JSON report.

Usage::

    python tools/bench_default_pipeline.py --quick
    python tools/bench_default_pipeline.py --full --methods openfocus_c --repeat 1
    python tools/bench_default_pipeline.py --sizes 1024x768 2048x1536 --frames 8 \\
        --methods openfocus_a openfocus_b openfocus_c --repeat 3

``--sizes`` is ``WIDTHxHEIGHT``.  When ``--sizes`` and ``--frames`` have the
same length they are paired, otherwise their cartesian product is used.
Large stacks are streamed to temporary TIFF files (and passed to the pipeline
as a directory) so the benchmark itself never holds an 8K x 100 stack in RAM;
the temporary directory is removed afterwards.
"""
from __future__ import annotations

import argparse
import ctypes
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


def _stream_stack(directory: Path, height: int, width: int, count: int, dtype: np.dtype) -> None:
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
        cv2.imwrite(str(directory / f"frame_{index:04d}.tif"), _cast_frame(frame, dtype))


def _prepare_stack(height: int, width: int, count: int, dtype: np.dtype, seed: int,
                   workdir: Path):
    """Return ``(input_source, cleanup_dir, stack_model)`` for one stack."""
    bank_bytes = _STACK_LEVELS * height * width * 3 * np.dtype(np.float32).itemsize
    if bank_bytes <= _BLUR_BANK_LIMIT_BYTES:
        gt, depth = make_texture(height, width), make_depth(height, width)
        frames = [_cast_frame(frame, dtype) for frame in make_stack(gt, depth, count, seed=seed)]
        return frames, None, "blur-bank"
    directory = Path(tempfile.mkdtemp(prefix="stack-", dir=str(workdir)))
    try:
        _stream_stack(directory, height, width, count, dtype)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return str(directory), directory, "bounded-focus-band"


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
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / ".tmp" / "bench" / "default_pipeline.json")
    args = parser.parse_args(argv)
    full = bool(args.full)
    args.sizes = args.sizes or [_parse_size(s) for s in (FULL_SIZES if full else QUICK_SIZES)]
    args.frames = args.frames or list(FULL_FRAMES if full else QUICK_FRAMES)
    args.repeat = args.repeat if args.repeat is not None else (FULL_REPEAT if full else QUICK_REPEAT)
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if any(count < 1 for count in args.frames):
        parser.error("--frames values must be at least 1")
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
        frames, cleanup, stack_model = _prepare_stack(height, width, count, dtype, args.seed, workdir)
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
