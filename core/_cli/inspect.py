"""`openfocus inspect` and `openfocus doctor` diagnostics subcommands."""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from typing import Any, Iterator, List

from constants import ALIGN_DEFAULT, TILE_THRESHOLD
from core.algorithms import FUSION_DEFAULT, STACK_CROP_ALIGNMENTS, fusion_algorithms, registration_algorithms
from core._cli.runtime import EXIT_ERROR, EXIT_OK, EXIT_USAGE, emit_json, emit_json_error, facade
from core._cli.spec import JsonAwareArgumentParser
from utils.logging_setup import get_logger

_log = get_logger(__name__)

INSPECT_SCHEMA_ID = "openfocus/inspect/1"
DOCTOR_SCHEMA_ID = "openfocus/doctor/1"


def build_inspect_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:
    parser = JsonAwareArgumentParser(
        "en", command_name="inspect", json_errors=json_errors,
        prog="openfocus inspect",
        description="Inspect a focus stack (frames, geometry, bit depth, RAM/scratch estimate) without fusing.",
    )
    parser.add_argument("inputs", nargs="+", metavar="INPUT", help="Stack folder, video file, or image files")
    parser.add_argument("-m", "--method", default=FUSION_DEFAULT,
                        choices=[s.id for s in fusion_algorithms()],
                        help=f"Target fusion method for resource estimation (default: {FUSION_DEFAULT})")
    parser.add_argument("-a", "--align", default=ALIGN_DEFAULT,
                        choices=[s.id for s in registration_algorithms()],
                        help=f"Target alignment method for resource estimation (default: {ALIGN_DEFAULT})")
    parser.add_argument("--frame-order", default="auto", choices=["auto", "name"],
                        help="Folder ordering mode (default: auto)")
    parser.add_argument("--prefer-raw", action="store_true",
                        help="Skip companion JPEGs when matching RAW files exist")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout")
    return parser


def build_doctor_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:
    parser = JsonAwareArgumentParser(
        "en", command_name="doctor", json_errors=json_errors,
        prog="openfocus doctor",
        description="Check OpenFocus environment: native C++17 kernels, GPU, codecs, AI weights and memory.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON to stdout")
    return parser


def _inspect_payload(args: argparse.Namespace) -> dict[str, Any]:
    from core._cli.inputs import _filter_companion_jpegs, _list_folder_images, _warn_focus_order
    from core.focus_order import order_by_focus
    from core.frame_storage import assess_scratch, readable_bytes
    from core.image_loader import ImageStackLoader, RAW_FORMATS
    from core.source_frames import scan_source
    from core.storage_preflight import render_storage_estimate
    from types import SimpleNamespace
    import numpy as np
    from core.video_import import is_video_file, probe_video_metadata

    loader = ImageStackLoader()
    raw_inputs = [os.path.abspath(p) for p in args.inputs]
    for path in raw_inputs:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input path does not exist: {path}")

    order_source = "explicit"
    if len(raw_inputs) == 1 and os.path.isdir(raw_inputs[0]):
        input_kind = "folder"
        paths = _list_folder_images(raw_inputs[0], loader, skip_companion_jpeg=args.prefer_raw)
        if args.frame_order == "auto" and paths:
            paths, how = order_by_focus(paths)
            order_source = how or "name"
        else:
            order_source = "name"
    elif len(raw_inputs) == 1 and is_video_file(raw_inputs[0]):
        input_kind = "video"
        paths = raw_inputs
    else:
        input_kind = "files"
        paths = _filter_companion_jpegs(raw_inputs) if args.prefer_raw else raw_inputs
        for p in paths:
            if os.path.isdir(p):
                raise ValueError("Pass one folder, one video, or explicit image files to `openfocus inspect`")
        _warn_focus_order(args, paths)

    if not paths:
        raise ValueError("No supported images found in input")

    if input_kind == "video":
        meta = probe_video_metadata(paths[0], min_count_probe=2)
        dt = np.dtype(meta["dtype"])
        shape = (meta["height"], meta["width"], meta["channels"]) if meta["channels"] > 1 else (meta["height"], meta["width"])
        nbytes = meta["height"] * meta["width"] * meta["channels"] * dt.itemsize
        frames = [
            SimpleNamespace(shape=shape, dtype=dt, nbytes=nbytes, path=paths[0], page=idx)
            for idx in range(meta["frame_count"])
        ]
    else:
        frames = [frame for p in paths for frame in scan_source(p, header_only=True)]
    if not frames:
        raise ValueError("No readable frames found in input")

    shapes = sorted({(int(f.shape[0]), int(f.shape[1])) for f in frames})
    dtypes = sorted({str(f.dtype) for f in frames})
    channels = sorted({int(f.shape[2]) if len(f.shape) >= 3 else 1 for f in frames})
    raw_count = sum(1 for p in paths if os.path.splitext(p)[1].lower() in RAW_FORMATS)
    has_alpha = any(c == 4 for c in channels)
    uniform_size = len(shapes) == 1
    first = frames[0]
    first_h, first_w = int(first.shape[0]), int(first.shape[1])
    bit_depth = 16 if "16" in str(first.dtype) else (32 if "32" in str(first.dtype) else 8)

    estimate = None
    try:
        minimum, expected, optional, sources = render_storage_estimate(
            frames, algorithm=args.method, alignment=args.align,
            tile_threshold=TILE_THRESHOLD, exposure_match=True, cleanup=False,
        )
        assessment = assess_scratch(minimum, expected, optional, sources)
        estimate = {
            "minimum_scratch_bytes": int(minimum),
            "expected_scratch_bytes": int(expected),
            "available_scratch_bytes": int(assessment.get("available_bytes", 0)),
            "scratch_status": assessment.get("status", "ok"),
            "scratch_directory": assessment.get("directory"),
            "minimum_human": readable_bytes(minimum),
            "expected_human": readable_bytes(expected),
            "available_human": readable_bytes(assessment.get("available_bytes", 0)),
        }
    except Exception:
        _log.debug("storage estimate probe failed", exc_info=True)
        estimate = None

    recommendations: dict[str, Any] = {
        "method": args.method,
        "align": "none" if has_alpha else (args.align if uniform_size else "align_crop"),
        "notes": [],
    }
    if not uniform_size:
        recommendations["notes"].append("Mixed frame dimensions detected; use --align align_crop (or center_crop) with rendered video export.")
    if has_alpha:
        recommendations["notes"].append("Alpha channel present; alignment must be none for transparent stacks.")
    if len(frames) >= 50 or max(first_h, first_w) >= 4000:
        recommendations["notes"].append(
            "Large stack: run `openfocus preview` first to tune radius/smoothing before full-resolution `openfocus fuse`."
        )

    return {
        "schema": INSPECT_SCHEMA_ID,
        "ok": True,
        "input_kind": input_kind,
        "inputs": raw_inputs,
        "file_count": len(paths),
        "frame_count": len(frames),
        "frame_order": order_source,
        "width": first_w,
        "height": first_h,
        "uniform_size": uniform_size,
        "unique_sizes": [{"height": h, "width": w} for h, w in shapes],
        "dtype": str(first.dtype),
        "dtypes": dtypes,
        "bit_depth": bit_depth,
        "channels": channels,
        "has_alpha": has_alpha,
        "raw_file_count": raw_count,
        "method": args.method,
        "align": args.align,
        "storage_estimate": estimate,
        "recommendation": recommendations,
    }


def _run_inspect_command(argv: List[str]) -> int:
    want_json = "--json" in argv
    parser = build_inspect_parser(json_errors=want_json)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        payload = _inspect_payload(args)
    except (FileNotFoundError, ValueError, OSError) as exc:
        code = EXIT_ERROR if isinstance(exc, FileNotFoundError) else EXIT_USAGE
        if args.json or want_json:
            emit_json_error(str(exc), exit_code=code, command="inspect")
        else:
            facade()._say(f"error: {exc}", file=sys.stderr)
        return code
    if args.json:
        emit_json(payload)
        return EXIT_OK
    say = facade()._say
    say(f"Stack:       {payload['input_kind']} ({payload['frame_count']} frames, {payload['file_count']} files)")
    say(f"Geometry:    {payload['width']}x{payload['height']} ({'uniform' if payload['uniform_size'] else 'mixed'}), "
        f"{payload['bit_depth']}-bit ({payload['dtype']}), channels={payload['channels']}")
    say(f"Order / RAW: {payload['frame_order']} | RAW files: {payload['raw_file_count']} | Alpha: {payload['has_alpha']}")
    if (est := payload["storage_estimate"]) is not None:
        say(f"Scratch est: {est['expected_human']} expected ({est['minimum_human']} min), "
            f"{est['available_human']} free [{est['scratch_status']}]")
    rec = payload["recommendation"]
    if rec["align"] in STACK_CROP_ALIGNMENTS:
        say(f"Suggested:   openfocus video \"{payload['inputs'][0]}\" -o aligned.mp4 --source rendered -a {rec['align']}")
    else:
        say(f"Suggested:   openfocus fuse \"{payload['inputs'][0]}\" -m {rec['method']} -a {rec['align']}")
    for note in rec["notes"]:
        say(f"Note:        {note}")
    return EXIT_OK


def doctor_payload() -> dict[str, Any]:
    """Collect hardware, native extension, GPU, codec, and AI weight diagnostics."""
    import platform
    from importlib.util import find_spec
    from constants import app_display_version

    native_info: dict[str, Any] = {"available": False, "symbols": 0, "simd": None}
    try:
        from core._native import load_native
        mod = load_native()
        if mod is not None:
            of_syms = [name for name in dir(mod) if name.startswith("of_")]
            simd_fn = getattr(mod, "simd_level", None) or getattr(mod, "of_simd_level", None)
            native_info = {
                "available": True,
                "symbols": len(of_syms),
                "simd": simd_fn() if callable(simd_fn) else None,
            }
    except Exception as exc:
        native_info["error"] = str(exc)

    gpu_devices: list[dict[str, Any]] = []
    opencl_ok = False
    try:
        from utils.platform_utils import has_compute_gpu
        opencl_ok = bool(has_compute_gpu())
    except Exception:
        _log.debug("has_compute_gpu probe failed", exc_info=True)
        opencl_ok = False
    try:
        import pyopencl as cl
        for plat in cl.get_platforms():
            for dev in plat.get_devices():
                if dev.type & cl.device_type.GPU:
                    gpu_devices.append({
                        "platform": plat.name.strip(),
                        "name": dev.name.strip(),
                        "vram_mb": int(dev.global_mem_size // (1024 * 1024)),
                    })
    except Exception:
        _log.debug("OpenCL device enumeration unavailable", exc_info=True)

    ram_info: dict[str, Any] = {}
    try:
        import psutil
        vm = psutil.virtual_memory()
        ram_info = {
            "total_mb": int(vm.total // (1024 * 1024)),
            "available_mb": int(vm.available // (1024 * 1024)),
            "percent_used": float(vm.percent),
        }
    except Exception:
        _log.debug("psutil RAM probe unavailable", exc_info=True)

    packages = {
        name: find_spec(pkg) is not None
        for name, pkg in (
            ("pyopencl", "pyopencl"), ("rawpy", "rawpy"), ("pillow_heif", "pillow_heif"),
            ("tifffile", "tifffile"), ("dtcwt", "dtcwt"),
            ("onnxruntime", "onnxruntime"), ("torch", "torch"), ("PyQt6", "PyQt6"),
        )
    }

    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    weights = {}
    for spec in fusion_algorithms():
        if spec.weights:
            full = os.path.join(root_dir, spec.weights)
            weights[spec.id] = {"file": spec.weights, "present": os.path.isfile(full)}

    return {
        "schema": DOCTOR_SCHEMA_ID,
        "ok": True,
        "version": app_display_version(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "ram": ram_info,
        "native_extension": native_info,
        "opencl": {"available": opencl_ok, "gpu_devices": gpu_devices},
        "packages": packages,
        "ai_weights": weights,
    }


@contextlib.contextmanager
def _redirect_c_stdout_to_stderr() -> Iterator[None]:
    """Temporarily route stray stdout noise (Python ``print`` and native ``printf``) to stderr.

    Native libraries (for example an onnxruntime DirectML execution provider) can
    write diagnostics straight to the process stdout file descriptor, which would
    corrupt ``doctor --json`` output. This flushes both Python streams, duplicates
    fd 1 and points it at fd 2, and swaps ``sys.stdout`` for ``sys.stderr`` for the
    duration of the block; fd 1 is restored in ``finally``. Streams without a real
    file descriptor (pytest ``capsys`` in-memory replacement, proxy streams) fall
    back gracefully to the process stdout handle. Safe on Windows, Linux, macOS.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    try:
        fd = sys.stdout.fileno()
    except (OSError, ValueError, AttributeError):
        fd = 1
    saved_fd: int | None = None
    try:
        saved_fd = os.dup(fd)
        os.dup2(2, fd)
    except (OSError, ValueError):
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass
        saved_fd = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, fd)
            except (OSError, ValueError):
                pass
            try:
                os.close(saved_fd)
            except OSError:
                pass


def _run_doctor_command(argv: List[str]) -> int:
    want_json = "--json" in argv
    parser = build_doctor_parser(json_errors=want_json)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    if args.json:
        # Keep the JSON envelope pure: native providers may still write
        # diagnostics straight to fd 1 while the environment is probed.
        with _redirect_c_stdout_to_stderr():
            payload = doctor_payload()
    else:
        payload = doctor_payload()
    if args.json:
        emit_json(payload)
        return EXIT_OK
    say = facade()._say
    say(f"OpenFocus {payload['version']} | Python {payload['python']} | {payload['platform']} ({payload['cpu_count']} CPUs)")
    if payload["ram"]:
        r = payload["ram"]
        say(f"[OK]   RAM: {r['available_mb']} MB free / {r['total_mb']} MB total ({r['percent_used']:.0f}% used)")
    nat = payload["native_extension"]
    tag = "[OK]  " if nat["available"] else "[WARN]"
    say(f"{tag} Native C++17 kernels: {'loaded' if nat['available'] else 'unavailable'} ({nat['symbols']} symbols)")
    cl = payload["opencl"]
    if cl["gpu_devices"]:
        names = ", ".join(f"{d['name']} ({d['vram_mb']} MB)" for d in cl["gpu_devices"])
        say(f"[OK]   OpenCL GPU: {names}")
    else:
        say(f"[INFO] OpenCL GPU: {'detected' if cl['available'] else 'none (CPU mode active)'}")
    pkgs = payload["packages"]
    enabled = [k for k, v in pkgs.items() if v]
    missing = [k for k, v in pkgs.items() if not v]
    say(f"[OK]   Packages: {', '.join(enabled) if enabled else 'none'}")
    if missing:
        say(f"[INFO] Optional not installed: {', '.join(missing)}")
    present_w = [k for k, info in payload["ai_weights"].items() if info["present"]]
    say(f"[INFO] AI weights present: {', '.join(present_w) if present_w else 'none'}")
    return EXIT_OK
