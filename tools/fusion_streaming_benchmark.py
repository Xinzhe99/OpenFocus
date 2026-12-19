"""Reproducible fusion stage probe; run large cases serially on an idle machine."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(arr) -> str:
    digest = hashlib.sha256()
    for row in range(0, arr.shape[0], 128):
        digest.update(arr[row:row + 128].tobytes())
    return digest.hexdigest()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-dir", type=Path)
    source.add_argument("--generate-dir", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--method", choices=("openfocus_a", "openfocus_b", "openfocus_c"), default="openfocus_b")
    parser.add_argument("--entry", choices=("pipeline", "adapter"), default="pipeline",
                        help="adapter matches direct _fuse_openfocus_b: no pipeline exposure/sort/base steps")
    parser.add_argument("--alignment", choices=("none", "openfocus", "ecc", "homography"), default="none")
    parser.add_argument("--load-mode", choices=("decode", "manifest", "loader"), default="loader")
    parser.add_argument("--radius", type=int, help="registered A/B radius; defaults to registry value")
    parser.add_argument("--smoothing", type=float, help="registered smoothing value")
    parser.add_argument("--exposure-match", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--base-frame", choices=("none", "first", "last"), default="none")
    parser.add_argument("--sort-mode", choices=("asc", "desc", "off"), default="asc")
    parser.add_argument("--tile-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resource-preference", choices=("balanced", "responsive", "maximum"), default=RESOURCE_PREFERENCE_DEFAULT)
    parser.add_argument("--channels", type=int, choices=(1, 3), default=1)
    parser.add_argument("--dtype", choices=("uint8", "uint16"), default="uint16")
    parser.add_argument("--fixture", choices=("focus-halves", "reported-4000"), default="focus-halves")
    parser.add_argument("--file-order", choices=("natural", "lexical"))
    for flag, default in (("--threads", 1), ("--tile-threshold", 2048), ("--tile-size", 1024),
                          ("--tile-overlap", 256), ("--width", 4000), ("--height", 4000), ("--count", 16),
                          ("--seed", None)):
        parser.add_argument(flag, type=int, default=default)
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 7 if args.fixture == "reported-4000" else 733
    if args.file_order is None:
        args.file_order = "lexical" if args.fixture == "reported-4000" else "natural"
    if args.fixture == "reported-4000" and (args.channels != 1 or args.dtype != "uint16"):
        parser.error("reported-4000 requires --channels 1 --dtype uint16")
    if args.output.suffix.lower() not in (".tif", ".tiff"):
        parser.error("--output must be a TIFF path")
    return parser, args


def _generate_stack(args, directory, cv2, np, write_tiff):
    directory.mkdir(parents=True, exist_ok=False)
    start, rng = time.perf_counter(), np.random.default_rng(args.seed)
    if args.fixture == "reported-4000":
        base = rng.random((args.height // 20 + 1, args.width // 20 + 1)).astype(np.float32)
        base = cv2.resize(base, (args.width, args.height), interpolation=cv2.INTER_CUBIC) * 200 + 30
        for index in range(args.count):
            image = cv2.GaussianBlur(base, (0, 0), 1.0 + index * 0.5)
            image = np.clip(image + rng.random((args.height, args.width)).astype(np.float32) * 8, 0, 255).astype(np.uint16)
            ok, encoded_frame = cv2.imencode(".tif", image)
            if not ok:
                raise RuntimeError("Reported-fixture TIFF encode failed")
            encoded_frame.tofile(str(directory / f"f{index}.tif"))
        del base, image, encoded_frame
        return time.perf_counter() - start, False
    shape = (args.height, args.width) + ((3,) if args.channels == 3 else ())
    texture = rng.integers(0, 256, shape, dtype=np.uint8)
    blurred, columns = cv2.GaussianBlur(texture, (0, 0), 3), np.arange(args.width)[None, :]
    for index in range(args.count):
        mask = columns < ((index + 1) * args.width) // (args.count + 1)
        image = np.where(mask[:, :, None] if args.channels == 3 else mask, texture, blurred)
        if args.dtype == "uint16":
            image = image.astype(np.uint16) * 256 + 5
        if not write_tiff(directory / f"frame{index:03d}.tif", image):
            raise RuntimeError("Synthetic TIFF write failed")
    del texture, blurred, image
    return time.perf_counter() - start, None


def main():
    parser, args = _parse_args()
    root = args.repo_root.resolve()
    sys.path.insert(0, str(root))
    with tempfile.TemporaryDirectory(prefix="openfocus-fusion-benchmark-") as scratch:
        os.environ["OPENFOCUS_DATA_DIR"] = scratch
        Path(scratch, "settings.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
        import cv2
        import numpy as np
        import tifffile
        from core.algorithms import get_fusion, resolve_fusion_parameters
        from core.frame_storage import configure_storage_directory, store_frame
        from core.image_loader import ImageStackLoader, admit_image_decode, decode_image
        from core.multi_focus_fusion import MultiFocusFusion, estimate_peak_bytes, memory_budget_bytes
        from fusion_methods import openfocus_ab
        from utils import memory
        from utils.image_utils import imwrite_auto, quantize_fuse_output
        from utils.sorting import natural_sort_key

        get_fusion(args.method)
        if args.radius is not None and args.method == "openfocus_c":
            parser.error("--radius is not supported by openfocus_c")
        overrides = {k: v for k, v in (("radius", args.radius), ("smoothing", args.smoothing)) if v is not None}
        try:
            parameters = resolve_fusion_parameters(args.method, overrides)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        configure_storage_directory(scratch)
        memory.configure_opencv_memory()

        def write_tiff(path, pixels):
            if pixels.ndim == 2 or pixels.shape[2] == 1:
                plane = pixels if pixels.ndim == 2 else pixels[:, :, 0]
                tifffile.imwrite(str(path), plane, photometric="minisblack", rowsperstrip=128, metadata=None)
                return True
            return imwrite_auto(str(path), pixels, stream_tiff=True)

        impl_paths = ("core/multi_focus_fusion.py", "core/algorithm_adapters.py", "fusion_methods/openfocus_ab.py",
                      "fusion_methods/openfocus_a.py", "fusion_methods/openfocus_bc.py",
                      "fusion_methods/openfocus_depth.py", "fusion_methods/_depth_kernel.py")
        report = {
            "options": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "stages_s": {}, "firstpasses": [], "effective_fusion_parameters": parameters,
            "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
            "python": sys.version, "opencv": cv2.__version__, "numpy": np.__version__,
            "opencv_native_threads": cv2.getNumThreads(),
            "implementation_sha256": {p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                                      for p in impl_paths if (root / p).is_file()},
        }
        if args.generate_dir:
            directory = args.generate_dir.resolve()
            gen_s, retains = _generate_stack(args, directory, cv2, np, write_tiff)
            report["generation_s"] = gen_s
            if retains is not None:
                report["generation_retains_original_stack"] = retains
        else:
            directory = args.source_dir.resolve()

        extensions = (".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".tif", ".tiff", ".bmp")
        order_key = (lambda p: p.name) if args.file_order == "lexical" else (lambda p: natural_sort_key(p.name))
        paths = sorted((p for p in directory.iterdir() if p.suffix.lower() in extensions), key=order_key)
        if len(paths) < 2:
            raise ValueError("A benchmark requires at least two source images")
        if args.output.resolve() in paths:
            raise ValueError("Output must not replace a source image")
        report["inputs"] = [{"path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                             "sha256": _file_sha256(p)} for p in paths]

        stop, peak = threading.Event(), [memory.process_rss_bytes()]

        def sample_rss():
            while not stop.wait(0.02):
                peak[0] = max(peak[0], memory.process_rss_bytes())

        monitor = threading.Thread(target=sample_rss, daemon=True)
        monitor.start()
        original_ordered = getattr(openfocus_ab, "_ordered_frame_results", None)
        if original_ordered is not None:
            def observed_ordered(count, produce, workers, should_cancel):
                lock, active = threading.Lock(), 0
                state = {"workers": workers, "frames": count, "max_active": 0, "producer_sum_s": 0.0}

                def observed_produce(index, cancelled):
                    nonlocal active
                    t0 = time.perf_counter()
                    with lock:
                        active += 1
                        state["max_active"] = max(state["max_active"], active)
                    try:
                        return produce(index, cancelled)
                    finally:
                        with lock:
                            active -= 1
                            state["producer_sum_s"] += time.perf_counter() - t0

                t0 = time.perf_counter()
                iterator = original_ordered(count, observed_produce, workers, should_cancel)
                try:
                    for index, value in iterator:
                        yield index, value
                        del value
                finally:
                    iterator.close()
                    state["wall_s"] = time.perf_counter() - t0
                    report["firstpasses"].append(state)

            openfocus_ab._ordered_frame_results = observed_ordered

        try:
            start = time.perf_counter()
            sources = loader = None
            if args.load_mode == "manifest":
                from core.source_frames import materialize_frames, scan_source
                sources = [frame for path in paths for frame in scan_source(str(path), header_only=True)]
                report["stages_s"]["headers"] = time.perf_counter() - start
                start = time.perf_counter()
                frames = materialize_frames(sources)
            elif args.load_mode == "loader":
                loader = ImageStackLoader()
                ok, message, frames, _names = loader.load_from_filepaths(
                    [str(p) for p in paths], thread_count=args.threads, resource_preference=args.resource_preference)
                if not ok:
                    raise RuntimeError(message)
            else:
                frames = []
                for path in paths:
                    admit_image_decode(str(path))
                    if (image := decode_image(str(path), preserve_grayscale=True)) is None:
                        raise RuntimeError(f"Unable to decode {path}")
                    frames.append(store_frame(image))
                    del image
            report["stages_s"]["load"] = time.perf_counter() - start
            report["source_shape"] = list(frames[0].shape)
            report["source_dtypes"] = sorted({str(f.dtype) for f in frames})
            is_16bit = any(np.dtype(f.dtype) == np.dtype(np.uint16) for f in frames)
            report["load_pixels_materialized"] = args.load_mode != "loader"
            report["represented_stack_bytes"] = sum(f.nbytes for f in frames)
            report["decoded_stack_bytes"] = report["represented_stack_bytes"] if args.load_mode != "loader" else None
            report["processing_stack_bytes"] = None if args.load_mode == "loader" else report["represented_stack_bytes"]

            start = time.perf_counter()
            if args.alignment != "none":
                from core.registration import ImageRegistration
                frames = ImageRegistration(method=args.alignment, defer_warps=args.load_mode == "loader").process(
                    frames, thread_count=args.threads, resource_preference=args.resource_preference)
            report["stages_s"]["alignment"] = time.perf_counter() - start

            fusion = MultiFocusFusion(
                args.method, use_gpu=False, exposure_match=args.exposure_match, base_frame=args.base_frame,
                sort_mode=args.sort_mode, fusion_parameters=parameters, tile_enabled=args.tile_enabled,
                tile_threshold=args.tile_threshold, tile_block_size=args.tile_size, tile_overlap=args.tile_overlap,
                resource_preference=args.resource_preference)
            first = frames[0]
            header = SimpleNamespace(shape=first.shape, ndim=len(first.shape), dtype=first.dtype,
                                     itemsize=np.dtype(first.dtype).itemsize)
            report["serial_workspace_estimate"] = estimate_peak_bytes(args.method, [header] * len(frames))
            report["ram_ceiling_before_fusion"] = memory_budget_bytes()
            start = time.perf_counter()
            prepared = frames
            report["fusion_input_types"] = sorted({type(f).__name__ for f in prepared})
            report["stages_s"]["source_binding"] = time.perf_counter() - start
            report["pipeline_exposure_sort_base_applied"] = args.entry == "pipeline"

            start = time.perf_counter()
            if args.entry == "pipeline":
                result = fusion.fuse(prepared, thread_count=args.threads)
            else:
                result = getattr(fusion, "_fuse_" + args.method)(prepared, thread_count=args.threads, **parameters)
            report["stages_s"]["fusion"] = time.perf_counter() - start
            report["fusion_outside_firstpass_s"] = report["stages_s"]["fusion"] - sum(
                entry["wall_s"] for entry in report["firstpasses"])
            report.update(working_sha256=_array_sha256(result), working_dtype=str(result.dtype),
                          working_shape=list(result.shape))

            start = time.perf_counter()
            output = quantize_fuse_output(result, is_16bit)
            report["stages_s"]["quantization"] = time.perf_counter() - start
            report.update(output_sha256=_array_sha256(output), output_shape=list(output.shape),
                          output_dtype=str(output.dtype))

            args.output.parent.mkdir(parents=True, exist_ok=True)
            start = time.perf_counter()
            if not write_tiff(args.output, output):
                raise RuntimeError("Output write failed")
            report["stages_s"]["write"] = time.perf_counter() - start

            start = time.perf_counter()
            with tifffile.TiffFile(str(args.output)) as written:
                report["readback_shape"] = list(written.series[0].shape)
                report["readback_dtype"] = str(written.series[0].dtype)
                report["readback_page_count"] = len(written.pages)
            report["output_file_bytes"] = args.output.stat().st_size
            report["stages_s"]["readback_metadata"] = time.perf_counter() - start
            if report["readback_shape"] != report["output_shape"] or report["readback_dtype"] != report["output_dtype"]:
                raise RuntimeError("Written TIFF metadata does not match fusion output")

            report["sampled_peak_rss"] = max(peak[0], memory.process_rss_bytes())
            report["process_high_water_rss"] = memory.peak_rss_bytes()
            report["timed_stage_total_s"] = sum(report["stages_s"].values())
            del output, result, prepared, frames, first, sources, loader
            from core.source_frames import PREVIEW_CACHE, SOURCE_CACHE
            SOURCE_CACHE.clear()
            PREVIEW_CACHE.clear()
            gc.collect()
        finally:
            stop.set()
            monitor.join()
            if original_ordered is not None:
                openfocus_ab._ordered_frame_results = original_ordered
            configure_storage_directory(None)
        encoded = json.dumps(report, ensure_ascii=False, indent=2)
        print(encoded)
        if args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
