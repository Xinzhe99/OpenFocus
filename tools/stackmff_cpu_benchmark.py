"""Reproducible CPU benchmarks for StackMFF V3; CPU only, deterministic synthetic input."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

try:
    from tools._common import git_head_info as _git
except ImportError:
    from _common import git_head_info as _git

HISTORICAL = dict(frames=82, height=1040, width=778, block=389, overlap=256)
SMOKE = dict(frames=4, height=200, width=150, block=128, overlap=64)
SECONDS_PER_FRAME_PIXEL_2_THREADS = 10.0 / (82 * 448 * 448)
HISTORICAL_PEAK_RSS_BYTES = int(9.7e9)
_CHECKPOINT = _CHECKPOINT_BASE = None
_WORKER_FAILED = False


def _start_checkpoint():
    global _CHECKPOINT
    if _CHECKPOINT is not None or _CHECKPOINT_BASE is None:
        return
    candidate, index = _CHECKPOINT_BASE, 0
    while True:
        try:
            with candidate.open("x", encoding="utf-8"):
                break
        except FileExistsError:
            index += 1
            candidate = _CHECKPOINT_BASE.with_name(f"{_CHECKPOINT_BASE.name}.{index}")
    _CHECKPOINT = candidate
    print(f"Checkpoint: {candidate}", file=sys.stderr, flush=True)


def _padded(value):
    return value + (-value) % 64


def synthetic_stack(frames, height, width, seed):
    import cv2
    import numpy as np

    texture = np.random.default_rng(seed).random((height, width, 3), dtype=np.float32) * 255
    levels = [texture, *(cv2.GaussianBlur(texture, (0, 0), s) for s in (1.0, 2.0, 3.0, 4.0))]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    depth = (0.6 * yy / max(1, height - 1) + 0.4 * xx / max(1, width - 1)) * (frames - 1)
    stack = []
    for index in range(frames):
        blur = np.clip(np.abs(index - depth) * 1.2, 0, len(levels) - 1.001)
        low = blur.astype(np.int32)
        frac = (blur - low)[..., None]
        image = sum((low == lvl)[..., None] * (levels[lvl] * (1 - frac) + levels[lvl + 1] * frac) for lvl in range(len(levels) - 1))
        stack.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return stack


def estimate_tile_seconds(frames, block, threads):
    full, reduced = _padded(block) ** 2, _padded(int(_padded(block) * 0.75)) ** 2
    return SECONDS_PER_FRAME_PIXEL_2_THREADS * frames * (full + reduced) * 2 / max(1, threads) * 1.3


def estimate_ram_bytes(frames, height, width, block):
    from fusion_methods.neural_runtime import estimate_inference_bytes
    return (frames * block * block * 24 + frames * (_padded(block) ** 2) * 36
            + estimate_inference_bytes(frames, block, block, "CPU") + frames * height * width * 3 + height * width * 19)


def _run_worker(root, scratch, config, timeout):
    global _WORKER_FAILED
    env = dict(os.environ, OPENFOCUS_DATA_DIR=str(scratch / "data"), OPENFOCUS_LOG_DIR=str(scratch / "logs"),
               TMPDIR=str(scratch / "tmp"), QT_QPA_PLATFORM="offscreen")
    for name in ("data", "logs", "tmp", "storage"):
        (scratch / name).mkdir(exist_ok=True)
    (scratch / "data" / "settings.ini").write_text("[usage]\nenabled=false\n", encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "_worker", json.dumps(config),
               "--repo-root", str(root), "--scratch", str(scratch)]
    _start_checkpoint()
    try:
        completed = subprocess.run(command, capture_output=True, text=True, cwd=str(root), env=env, timeout=timeout)
        lines = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        if completed.returncode != 0 or not lines:
            result = {"config": config, "returncode": completed.returncode,
                      "error": (completed.stderr or completed.stdout)[-2000:] or "Worker returned no JSON result"}
        else:
            try:
                result = json.loads(lines[-1])
            except json.JSONDecodeError as exc:
                result = {"config": config, "error": f"Invalid worker JSON: {exc}"}
    except subprocess.TimeoutExpired:
        result = {"config": config, "error": f"Worker timed out after {timeout} seconds"}
    if "error" in result:
        _WORKER_FAILED = True
    if _CHECKPOINT is not None:
        with open(_CHECKPOINT, "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"config": config, "result": result}, default=str) + "\n")
    return result


def _summary(values):
    vals = [v for v in values if v is not None]
    return {"median": round(statistics.median(vals), 4), "min": round(min(vals), 4),
            "max": round(max(vals), 4), "n": len(vals)} if vals else None


def _stage(report, suffix):
    return sum(item["total_ms"] for path, item in report["stages"].items() if path.endswith(suffix)) / 1000


def worker_sweep(config, _scratch):
    import numpy as np
    from fusion_methods.stackmffv3 import _stackmffv3_batch_impl
    from utils import performance_profile as pp
    from utils.memory import peak_rss_bytes

    frames, results = synthetic_stack(config["frames"], config["block"], config["block"], config["seed"]), []
    for _ in range(1 + config["repetitions"]):
        profile, started = pp.PerformanceProfile(), time.perf_counter()
        with pp.active(profile):
            output = _stackmffv3_batch_impl([frames], "weights/stackmff_v3_final.onnx", False,
                                            config["mode"], thread_count=config["threads"], resource_preference="maximum")[0]
        total, report = time.perf_counter() - started, profile.report("completed")
        results.append({
            "total_s": total, "session_construct_s": report["sessions"]["construct_ms"] / 1000,
            "logits_full_s": _stage(report, "logits.full"),
            "resize_and_reduced_s": _stage(report, "resize.0.75") + _stage(report, "logits.reduced"),
            "probability_processing_s": sum(_stage(report, s) for s in ("softmax.full", "softmax.reduced", "upsample_combine", "gaussian")),
            "colour_reconstruction_s": _stage(report, "blend_tile"),
            "intra_op_threads": report.get("threads", {}).get("session_intra_op"),
        })
    warm, mpx = results[1:], config["frames"] * config["block"] ** 2 / 1e6
    in_digest = hashlib.sha256()
    for frame in frames:
        in_digest.update(memoryview(frame.tobytes()))
    return {
        "config": config, "input_sha256": in_digest.hexdigest(),
        "output_sha256": hashlib.sha256(np.ascontiguousarray(output).tobytes()).hexdigest(),
        "cold": results[0], "warm": {k: _summary([r[k] for r in warm]) for k in results[0] if k != "intra_op_threads"},
        "intra_op_threads": results[0]["intra_op_threads"],
        "throughput_megapixel_frames_per_s": _summary([mpx / r["total_s"] for r in warm]),
        "peak_rss_bytes": peak_rss_bytes(),
    }


def worker_sessions(config, _scratch):
    from fusion_methods import neural_runtime
    from utils import performance_profile as pp

    model, profile, started = os.path.abspath("weights/stackmff_v3_final.onnx"), pp.PerformanceProfile(), time.perf_counter()
    with pp.active(profile):
        for shape in config["sequence"]:
            neural_runtime._session(model, tuple(shape), "CPU", config["threads"])
    elapsed, sessions = time.perf_counter() - started, profile.report("completed")["sessions"]
    lookups = sessions["created"] + sessions["hits"]
    return {
        "config": {k: v for k, v in config.items() if k != "sequence"},
        "lookups": lookups, "created": sessions["created"], "hits": sessions["hits"], "evictions": sessions["evictions"],
        "hit_ratio": round(sessions["hits"] / lookups, 4) if lookups else None,
        "construct_s": sessions["construct_ms"] / 1000, "hash_s": sessions["hash_ms"] / 1000,
        "construct_s_per_session": round(sessions["construct_ms"] / 1000 / sessions["created"], 4) if sessions["created"] else None,
        "replay_wall_s": round(elapsed, 4), "keys": sessions["keys"],
    }


def _run_render(frames, config, profile_performance):
    from core.workers import RenderWorker

    worker = RenderWorker(
        frames, algorithm="stackmffv3", use_gpu=False, thread_count=config["threads"], exposure_match=False,
        fusion_parameters={"mode": config["mode"]}, tile_enabled=True, tile_block_size=config["block"],
        tile_overlap=config["overlap"], tile_threshold=32, resource_preference="maximum",
        **({"profile_performance": True} if profile_performance else {}),
    )
    outcome, started = {}, time.perf_counter()
    worker.finished_signal.connect(lambda *value: outcome.setdefault("result", value))
    worker.error_signal.connect(lambda message: outcome.setdefault("error", message))
    worker.run()
    return worker, time.perf_counter() - started, outcome


def worker_render(config, scratch):
    import numpy as np
    from core.source_frames import resolve_frame, scan_source
    from utils.image_utils import imwrite_auto

    directory = scratch / "stack"
    if not directory.is_dir():
        directory.mkdir()
        for i, image in enumerate(synthetic_stack(config["frames"], config["height"], config["width"], config["seed"])):
            assert imwrite_auto(str(directory / f"frame{i:03d}.png"), image)
    frames = [scan_source(str(p))[0] for p in sorted(directory.glob("frame*.png"))]
    if config.get("warmup"):
        _run_render(frames, config, False)
    worker, elapsed, outcome = _run_render(frames, config, config["profile"])
    if "error" in outcome:
        return {"config": config, "error": outcome["error"]}
    fused = np.ascontiguousarray(resolve_frame(outcome["result"][1]))
    result = {"config": config, "wall_s": round(elapsed, 4), "output_sha256": hashlib.sha256(fused.tobytes()).hexdigest()}
    if config.get("save_output"):
        path = scratch / f"output-{config['label']}.npy"
        np.save(path, fused)
        result["output_path"] = str(path)
    if report := getattr(worker, "performance_report", None):
        result["report"] = report
    return result


WORKERS = {"sweep": worker_sweep, "sessions": worker_sessions, "render": worker_render}


def _tiling_plan(geometry, block=None, overlap=None):
    from core.multi_focus_fusion import _ai_effective_tiling
    return _ai_effective_tiling(geometry["frames"], block or geometry["block"], geometry["height"],
                                geometry["width"], geometry["overlap"] if overlap is None else overlap, 1)


def _plan(args, description, estimate_s, ram_bytes, *, whole_render=False):
    plan = {
        "mode": "full" if args.full else "smoke", "description": description,
        "estimated_seconds": round(estimate_s), "estimated_ram_bytes": int(ram_bytes),
        "ram_basis": "planner working-set formula for the largest tile plus the stack",
        "estimate_basis": "historical log timestamps (~10 s per 82x448x448 inference on 2 threads), ideal thread scaling assumed; not a measurement",
    }
    if whole_render and args.full:
        plan["historical_peak_rss_bytes"] = HISTORICAL_PEAK_RSS_BYTES
        plan["ram_note"] = "the historical render of this geometry peaked at 9.7 GB RSS (it also decoded RAW files); keep that much free"
    if args.full:
        plan["ram_measured_note"] = "measured peak RSS has been 1.6-1.7x this estimate (docs/PERFORMANCE.md); a 640 tile exceeded 16 GiB"
    print(json.dumps({"plan": plan}, indent=2), file=sys.stderr)
    if args.full and not args.confirm:
        print("Full mode prints its plan only; rerun with --confirm to start it.", file=sys.stderr)
        return False
    return True


def _geometry(args):
    geometry = dict(HISTORICAL if args.full else SMOKE)
    for key in ("frames", "height", "width", "block", "overlap"):
        if (val := getattr(args, key)) is not None:
            geometry[key] = val
    return geometry


def bench_sweep(args, root, scratch):
    from core.resource_policy import cpu_capacity, probe_resources
    geometry = _geometry(args)
    frames, block = geometry["frames"], args.block or (448 if args.full else geometry["block"])
    capacity = cpu_capacity(probe_resources(), "maximum")
    requested = args.threads or ([1, 2, 4, 6, 8] if args.full else [1, 2])
    threads, skipped = [c for c in requested if c <= capacity], [c for c in requested if c > capacity]
    modes, repetitions = ["soft", "hard"], args.repetitions or 3
    estimate = sum(estimate_tile_seconds(frames, block, t) * (repetitions + 1) for t in threads for _ in modes)
    if not _plan(args, f"{len(threads) * len(modes)} configurations of one {frames}x{block}x{block} tile, {repetitions} warm repetitions each",
                 estimate, estimate_ram_bytes(frames, block, block, block)):
        return None
    results = [_run_worker(root, scratch, {"kind": "sweep", "frames": frames, "block": block, "threads": c,
                                           "mode": m, "seed": args.seed, "repetitions": repetitions}, args.timeout)
               for m in modes for c in threads]
    return {"results": results, "maximum_capacity": capacity,
            "skipped_threads": {str(c): f"exceeds cpu_capacity(maximum)={capacity}" for c in skipped}}


def historical_sequence(frames, height, width, block, overlap):
    _, _, coords = _tiling_plan(dict(frames=frames, height=height, width=width, block=block, overlap=overlap))
    sequence = []
    for x0, y0, x1, y1 in coords:
        full = (_padded(y1 - y0), _padded(x1 - x0))
        sequence += [(frames, *full), (frames, *tuple(_padded(int(side * 0.75)) for side in full))]
    return sequence, len(coords)


def bench_sessions(args, root, scratch):
    geometry = _geometry(args)
    recorded, tiles = historical_sequence(geometry["frames"], geometry["height"], geometry["width"], geometry["block"], geometry["overlap"])
    synthetic = [(geometry["frames"], 64 * a, 64 * b) for a, b in ((2, 2), (2, 3), (3, 2))] * 4
    if not _plan(args, f"replay {len(recorded)} recorded and {len(synthetic)} synthetic lookups",
                 len(recorded) + len(synthetic), 512 * 1024 ** 2):
        return None
    threads = args.threads[0] if args.threads else 2
    return {
        "recorded": _run_worker(root, scratch, {"kind": "sessions", "threads": threads, "sequence": recorded, "tiles": tiles, "geometry": geometry}, args.timeout),
        "synthetic_eviction": _run_worker(root, scratch, {"kind": "sessions", "threads": threads, "sequence": synthetic}, args.timeout),
    }


def _compare(reference, candidate, ref_coords, coords, diff_dir, label):
    import numpy as np
    diff = np.abs(np.load(reference["output_path"]).astype(np.int32) - np.load(candidate["output_path"]).astype(np.int32))
    plane = diff.max(axis=2) if diff.ndim == 3 else diff
    height, width = diff.shape[:2]
    mask = np.zeros((height, width), bool)
    for x0, y0, x1, y1 in [*ref_coords, *coords]:
        for x in (x0, x1):
            if 0 < x < width:
                mask[:, max(0, x - 8):x + 8] = True
        for y in (y0, y1):
            if 0 < y < height:
                mask[max(0, y - 8):y + 8, :] = True
    if diff_dir is not None:
        from utils.image_utils import imwrite_auto
        imwrite_auto(str(Path(diff_dir) / f"diff-{label}.png"), np.clip(diff, 0, 255).astype(np.uint8))
    return {"mean_abs_diff": round(float(diff.mean()), 5), "max_abs_diff": int(diff.max()),
            "boundary_mean_abs_diff": round(float(plane[mask].mean()), 5) if mask.any() else None,
            "interior_mean_abs_diff": round(float(plane[~mask].mean()), 5) if (~mask).any() else None,
            "identical": bool(not diff.any())}


def bench_tiling(args, root, scratch):
    geometry, threads = _geometry(args), (args.threads[0] if args.threads else 2)
    base_block, defaults, overlaps = (448, (256, 448, 640), [224, 128, 64]) if args.full else (128, (64, 128), [64, 32, 16])
    sizes = sorted({base_block, *(defaults if args.tile_sizes is None else args.tile_sizes)})
    configs = [
        dict(label=f"historical-b{geometry['block']}-o{geometry['overlap']}", block=geometry["block"], overlap=geometry["overlap"]),
        *(dict(label=f"b{base_block}-o{ov}", block=base_block, overlap=ov) for ov in overlaps),
        *(dict(label=f"b{sz}-o{overlaps[0]}", block=sz, overlap=overlaps[0]) for sz in sizes if sz != base_block),
    ]
    estimate = sum(len(_tiling_plan(geometry, c["block"], c["overlap"])[2])
                   * estimate_tile_seconds(geometry["frames"], _tiling_plan(geometry, c["block"], c["overlap"])[0], threads) for c in configs)
    if not _plan(args, f"{len(configs)} tiled renders of {geometry['frames']} x {geometry['height']}x{geometry['width']}",
                 estimate, estimate_ram_bytes(geometry["frames"], geometry["height"], geometry["width"], max(c["block"] for c in configs)),
                 whole_render=True):
        return None
    results = {c["label"]: _run_worker(root, scratch, {**geometry, **c, "kind": "render", "profile": True, "save_output": True,
                                                       "threads": threads, "mode": args.mode, "seed": args.seed}, args.timeout) for c in configs}
    ref_label = f"b{base_block}-o{overlaps[0]}"
    reference = results[ref_label]
    ref_coords = reference["report"]["tiling"].get("coords") or [] if "error" not in reference else []
    if args.diff_images:
        Path(args.diff_images).mkdir(parents=True, exist_ok=True)
    table = []
    for label, result in results.items():
        if "error" in result:
            table.append({"label": label, "error": result["error"]})
            continue
        report, tiling = result["report"], result["report"]["tiling"]
        row = {
            "label": label, "tiles": tiling["count"], "coords": tiling.get("coords"),
            **{k: tiling[k] for k in ("block_requested", "block_after_memory_plan", "block_effective",
                                      "overlap_requested", "overlap_effective", "clipped_area_ratio",
                                      "padded_inference_area_ratio", "redundancy")},
            "inference_calls": sum(key["runs"] for key in report["sessions"]["keys"]),
            "sessions_created": report["sessions"]["created"], "fusion_s": round(_stage(report, "render/fusion"), 4),
            "wall_s": result["wall_s"], "output_sha256": result["output_sha256"],
        }
        if "error" not in reference:
            row["vs_reference"] = _compare(reference, result, ref_coords, tiling.get("coords") or [], args.diff_images, label)
        table.append(row)
    return {"geometry": geometry, "reference": ref_label, "rows": table}


def bench_cache(args, root, scratch):
    geometry, threads = _geometry(args), (args.threads[0] if args.threads else 2)
    block, _, coords = _tiling_plan(geometry)
    if not _plan(args, f"one tiled render, {len(coords)} tiles", len(coords) * estimate_tile_seconds(geometry["frames"], block, threads),
                 estimate_ram_bytes(geometry["frames"], geometry["height"], geometry["width"], block), whole_render=True):
        return None
    result = _run_worker(root, scratch, {**geometry, "kind": "render", "profile": True, "threads": threads,
                                         "mode": args.mode, "seed": args.seed, "label": "cache"}, args.timeout)
    if "error" in result:
        return result
    report = result["report"]
    crop = report["cache"]["by_kind"].get("crop", {})
    return {
        "geometry": geometry, "cache": report["cache"],
        "resolve_region_s": round(_stage(report, "resolve_region"), 4), "fusion_s": round(_stage(report, "render/fusion"), 4),
        "estimated_savings_if_crops_excluded": {
            "bytes_not_written": crop.get("bytes_written", 0), "put_seconds_avoided": round(crop.get("put_ms", 0) / 1000, 4),
            "entries_not_created": crop.get("puts", 0),
            "basis": "crop entries are written once and never hit; avoided put time is the measured cache put time for crop entries only",
        },
        "report": report,
    }


def bench_overhead(args, root, scratch):
    geometry, repetitions, threads = _geometry(args), max(5, args.repetitions or 5), (args.threads[0] if args.threads else 2)
    block, _, coords = _tiling_plan(geometry)
    arms = ["off", "on", *(["baseline"] if args.baseline_root else ())]
    timed = len(arms) * repetitions
    if not _plan(args, f"{timed} timed renders (profiling {', '.join(arms)}; rotating order), each after a warm-up render: {2 * timed} renders in all",
                 2 * timed * len(coords) * estimate_tile_seconds(geometry["frames"], block, threads),
                 estimate_ram_bytes(geometry["frames"], geometry["height"], geometry["width"], block), whole_render=True):
        return None
    times, failures, hashes = {a: [] for a in arms}, {a: [] for a in arms}, {}
    for index in range(repetitions):
        for arm in arms[index % len(arms):] + arms[:index % len(arms)]:
            arm_root = args.baseline_root.resolve() if arm == "baseline" else root
            result = _run_worker(arm_root, scratch, {**geometry, "kind": "render", "profile": arm == "on",
                                                     "warmup": True, "threads": threads, "mode": args.mode,
                                                     "seed": args.seed, "label": "overhead", "arm": arm}, args.timeout)
            if "error" in result:
                failures[arm].append({"repetition": index + 1, "result": result})
            else:
                times[arm].append(result["wall_s"])
                hashes.setdefault(arm, set()).add(result["output_sha256"])
    medians = {a: statistics.median(v) for a, v in times.items() if v}
    pct = lambda n, d: round(100 * (medians[n] - medians[d]) / medians[d], 2) if n in medians and medians.get(d) else None
    output = {"geometry": geometry, "threads": threads, "failures": failures, **{f"{a}_s": _summary(v) for a, v in times.items()},
              "on_vs_off_percent": pct("on", "off"),
              "outputs_identical": len(set().union(*hashes.values())) == 1 if all(a in hashes for a in arms) else None}
    if args.baseline_root:
        output.update(baseline_root=str(args.baseline_root), baseline_commit=_git(args.baseline_root)[0],
                      off_vs_baseline_percent=pct("off", "baseline"))
    return output


BENCHMARKS = {"sweep": bench_sweep, "sessions": bench_sessions, "tiling": bench_tiling, "cache": bench_cache, "overhead": bench_overhead}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark", choices=sorted(BENCHMARKS) + ["_worker"])
    parser.add_argument("config", nargs="?", help=argparse.SUPPRESS)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--smoke", action="store_true")
    size.add_argument("--full", action="store_true")
    for flag, kw in (
        ("--confirm", dict(action="store_true")), ("--threads", dict(type=int, nargs="+")),
        *[(f, dict(type=int)) for f in ("--frames", "--height", "--width", "--block", "--overlap", "--repetitions")],
        ("--baseline-root", dict(type=Path)), ("--tile-sizes", dict(type=int, nargs="*")),
        ("--mode", dict(choices=("soft", "hard"), default="soft")), ("--seed", dict(type=int, default=20261108)),
        ("--diff-images", dict()), ("--timeout", dict(type=float, default=7200)), ("--json-output", dict(type=Path)),
        ("--repo-root", dict(type=Path, default=Path(__file__).resolve().parents[1])),
        ("--scratch", dict(type=Path, help=argparse.SUPPRESS)),
    ):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    sys.path.insert(0, str(root))
    if args.benchmark == "_worker":
        os.chdir(root)
        from core.frame_storage import configure_storage_directory
        configure_storage_directory(str(args.scratch / "storage"))
        config = json.loads(args.config)
        print(json.dumps(WORKERS[config["kind"]](config, args.scratch), default=str))
        return 0
    commit, dirty = _git(root)
    global _CHECKPOINT, _CHECKPOINT_BASE, _WORKER_FAILED
    _CHECKPOINT, _WORKER_FAILED = None, False
    _CHECKPOINT_BASE = (args.json_output.with_name(args.json_output.name + ".partial.jsonl")
                        if args.json_output else Path.cwd() / f"{args.benchmark}.partial.jsonl")
    with tempfile.TemporaryDirectory(prefix="openfocus-stackmff-bench-") as directory:
        if (output := BENCHMARKS[args.benchmark](args, root, Path(directory))) is None:
            return 0
        import cv2
        import numpy as np
        import onnxruntime
        from utils.platform_utils import cpu_limits
        cores, logical, limit, known = cpu_limits()
        payload = {
            "benchmark": args.benchmark, "mode": "full" if args.full else "smoke", "commit": commit, "dirty": dirty,
            "seed": args.seed, "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "opencv": cv2.__version__, "onnxruntime": onnxruntime.__version__},
            "cpu": {"physical_cores": cores, "logical_cpus": logical, "cpu_limit": limit, "physical_cores_known": known},
            "arguments": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items() if k not in ("config", "scratch")},
            "output": output,
        }
    text = json.dumps(payload, indent=2, sort_keys=True, default=str)
    if args.json_output:
        args.json_output.write_text(text + "\n", encoding="utf-8")
        if _CHECKPOINT is not None and not _WORKER_FAILED:
            _CHECKPOINT.unlink(missing_ok=True)
    else:
        print(text)
    return 1 if _WORKER_FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
