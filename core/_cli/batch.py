"""Batch mode: fuse every input folder or video into --output-dir."""
import os
import sys
import time

from core.cli_i18n import Message
from core._cli.background import _apply_background_stage
from core._cli.common import EXIT_ERROR, EXIT_OK, EXIT_USAGE, _record_telemetry, facade
from core._cli.inputs import (_cli_raw_develop_settings, _exposure_reference_index,
                              _stack_frame_count, _validate_sensor_sources,
                              folder_args_mask_conflict)
from core._cli.loading import _load_and_fuse_still
from core._cli.outputs import (_background_out_paths, _depth_out_path, _first_duplicate,
                               _first_input_overlap, _folder_run_args)
from core._cli.save import _write_stack_outputs
from core._cli.video import _validate_video_input
from utils.logging_setup import get_logger
from utils.path_identity import path_key

_log = get_logger(__name__)


def _run_batch(args, _emit_json=None, _allow_summary=None) -> int:
    """Batch mode: fuse every input folder or video into --output-dir."""
    from contextlib import ExitStack
    from core.image_loader import ImageStackLoader
    from core.video_import import VideoDecodeSession, is_video_file, load_video

    loader = ImageStackLoader()

    def _is_batch_target(p: str) -> bool:
        return os.path.isdir(p) or (os.path.isfile(p) and is_video_file(p))

    folders = [os.path.abspath(p) for p in args.input if _is_batch_target(p)]
    machine = getattr(args, '_machine_state', None)
    if machine is not None:
        machine['total'] = len(folders)
    skipped = [p for p in args.input if not _is_batch_target(os.path.abspath(p))]
    for p in skipped:
        facade()._say(f"warning: skipping non-folder input in batch mode: {p}", file=sys.stderr)
    if not folders:
        facade().print_error(args, Message("batch_input"))
        return EXIT_USAGE
    if args.output:
        facade()._say(f"warning: --output is ignored in batch mode (using --output-dir)", file=sys.stderr)

    planned = []
    folder_plans = []
    for folder in folders:
        is_video = os.path.isfile(folder) and is_video_file(folder)
        name = (os.path.splitext(os.path.basename(folder))[0]
                if is_video else os.path.basename(folder.rstrip("/\\"))) or "stack"
        folder_args, override = _folder_run_args(args, folder, name)
        out_path = os.path.join(args.output_dir, f"{name}{args._batch_ext}")
        results = facade()._result_outputs(folder_args, out_path)
        folder_plans.append((folder, name, folder_args, override, out_path, results))
        planned.extend(results)
    for flag, path in (("--json", args.json), ("--alignment-report", args.alignment_report)):
        if path:
            planned.append((flag, path))
    duplicate = _first_duplicate(planned)
    if duplicate is not None:
        path, flag, earlier = duplicate
        if flag == earlier:
            facade().print_error(args, f"two folders would write to {path}; "
                        f"rename one of them or choose another --output-dir")
        else:
            facade().print_error(args, f"{path} would be written twice ({earlier} and {flag}); "
                        f"rename the folder or choose another --output-dir")
        return EXIT_USAGE
    try:
        folder_paths, candidates, (input_keys, input_files) = facade()._batch_inputs(args, folders, loader)
    except Exception as exc:
        facade().print_error(args, f"cannot list the batch inputs: {exc}")
        return EXIT_USAGE
    overlap = _first_input_overlap(planned, input_keys, input_files)
    if overlap is not None:
        flag, path = overlap
        facade().print_error(args, Message("output_overlap", flag=flag, path=path))
    output_key = path_key(args.output_dir)
    output_is_source = any(path_key(folder) == output_key for folder in folders)
    if output_is_source:
        facade().print_error(args, "--output-dir is also an input folder. Batch results there are discovered "
                    "as source frames. Choose a separate folder.")
    if overlap is not None or output_is_source:
        return EXIT_USAGE
    if _allow_summary is not None:
        _allow_summary(planned, candidates, input_keys, input_files)
    if not args.dry_run:
        os.makedirs(args.output_dir, exist_ok=True)

    ok_count, failures = 0, []
    skipped_existing = []
    if machine is not None:
        machine['failed'] = failures
        machine['skipped_existing'] = skipped_existing
    started = time.time()
    video_session = None
    with ExitStack() as video_stack:
        def get_video_session():
            nonlocal video_session
            if video_session is None:
                video_session = video_stack.enter_context(VideoDecodeSession())
            return video_session

        for i, (folder, name, folder_args, override, out_path, results) in enumerate(folder_plans):
            is_video = os.path.isfile(folder) and is_video_file(folder)
            if (folder_args_mask_conflict(folder_args, out_path) or
                    (folder_args.depth_map and folder_args_mask_conflict(
                        folder_args, _depth_out_path(folder_args, out_path)))
                    or (folder_args.auto_background and any(
                        folder_args_mask_conflict(folder_args, path)
                        for path in _background_out_paths(folder_args, out_path)))):
                facade().print_error(args, f"output would overwrite defect mask: {out_path}")
                failures.append(name)
                continue
            facade()._say(f"\n=== {name} ===")

            if args.resume:
                import stat
                complete = True
                for _flag, result_path in results:
                    try:
                        info = os.stat(result_path)
                    except FileNotFoundError:
                        complete = False
                        continue
                    except OSError as exc:
                        facade().print_error(args, f"cannot inspect {result_path}: {exc}", source=name)
                        failures.append(name)
                        complete = None
                        break
                    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
                        complete = False
                if complete is None:
                    continue
                if complete:
                    facade()._say(f"skip (all requested outputs exist): {out_path}")
                    skipped_existing.append(name)
                    ok_count += 1
                    if machine is not None:
                        machine['succeeded'] = ok_count
                    continue

            if override:
                facade()._say("config override: " + ", ".join(f"{k}={v}" for k, v in override.items()))

            def prepare_folder():
                if is_video:
                    _validate_video_input(folder_args, check_grouped=True)
                    return [], None
                paths = facade()._folder_stack_paths(folder, loader, folder_args, folder_paths[folder])
                _validate_sensor_sources(paths, folder_args)
                frames = _stack_frame_count(paths, args.native_raw)
                if frames < 2:
                    raise RuntimeError(f"need at least 2 frames, found {frames}")
                _exposure_reference_index(folder_args, frames)
                return paths, frames

            if args.dry_run:
                try:
                    paths, frames = prepare_folder()
                    if is_video:
                        import cv2
                        cap = cv2.VideoCapture(folder)
                        try:
                            if not cap.isOpened():
                                raise ValueError(f"Failed to open video file: {folder}")
                            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        finally:
                            cap.release()
                        if frames < 2:
                            raise ValueError(f"need at least 2 frames, found {frames}")
                        _exposure_reference_index(folder_args, frames)
                    elif folder_args.group_size:
                        facade()._inspect_grouped_cli(paths, folder_args)
                    facade()._say(f"[dry-run] frames={frames} method={folder_args.method} "
                         f"align={folder_args.align} output={out_path}")
                    ok_count += 1
                    if machine is not None:
                        machine['succeeded'] = ok_count
                except Exception as exc:
                    facade().print_error(args, exc, source=name)
                    failures.append(name)
                continue

            progress = getattr(args, "_progress", None)
            if progress is not None:
                progress(event="folder", name=name, index=i + 1, total=len(folders))
            from core.frame_storage import scratch_directory
            scratch_scope = scratch_directory(separate=True)
            scratch_scope.__enter__()
            from core.raw_develop import override_raw_develop_settings
            raw_scope = override_raw_develop_settings(_cli_raw_develop_settings(folder_args))
            raw_scope.__enter__()
            try:
                metadata = None
                paths, _ = prepare_folder()
                if is_video:
                    cancel_fn = getattr(folder_args, "_should_cancel", None) or (lambda: False)
                    ok, message, images = load_video(folder, 1.0, cancel_fn, session=get_video_session())
                    if not ok or not images:
                        raise RuntimeError(Message("video_read_failed", path=folder, detail=message))
                    folder_args._stack_paths = None
                    try:
                        fused = facade()._fuse_stack(images, folder_args)
                    finally:
                        images.clear()
                        images = None
                else:
                    fused, metadata, _, _ = _load_and_fuse_still(folder_args, paths, folder=folder)
                from core.image_loader import _read_exif_bytes
                source_exif = _read_exif_bytes(paths[0]) if paths else b""
                fused, stacked, background = _apply_background_stage(folder_args, fused)
                _write_stack_outputs(
                    folder_args, fused, stacked, background, paths, out_path,
                    native_metadata=metadata, exif=source_exif,
                    develop_settings=_cli_raw_develop_settings(folder_args),
                )
                background = stacked = None
                ok_count += 1
                if machine is not None:
                    machine['succeeded'] = ok_count
            except Exception as exc:
                _log.exception("batch folder failed: %s", folder)
                facade().print_error(args, exc, source=name)
                failures.append(name)
            finally:
                for holder in {id(args): args, id(folder_args): folder_args}.values():
                    holder._depth_frames = None
                    holder._rendered_depth = None
                    holder._fusion_color_plan = None
                    holder._output_icc_profile = b''
                raw_scope.__exit__(None, None, None)
                scratch_scope.__exit__(None, None, None)

    summary = {
        "mode": "batch", "dry_run": bool(args.dry_run),
        "method": args.method, "align": args.align,
        "total": len(folders), "succeeded": ok_count,
        "skipped_existing": skipped_existing, "failed": failures,
        "duration_s": round(time.time() - started, 1),
    }
    if machine is not None:
        machine['summary'] = summary
    facade()._say(f"\nBatch {'validation' if args.dry_run else 'processing'} finished: "
         f"{ok_count}/{len(folders)} stacks {'validated' if args.dry_run else 'succeeded'}")
    if skipped_existing:
        facade()._say(f"skipped (already done): {', '.join(skipped_existing)}")
    if failures:
        facade()._say("failed: " + ", ".join(failures), file=sys.stderr)
    if _emit_json is not None:
        _emit_json(summary)
    if not args.dry_run:
        batch_dur_ms = int(round((time.time() - started) * 1000))
        batch_outcome = "success" if ok_count > 0 or not failures else "failed"
        _record_telemetry(
            "batch", outcome=batch_outcome, fusion_method=args.method, align_method=args.align,
            duration_ms=batch_dur_ms, error_code="other" if batch_outcome == "failed" else None,
        )
    return EXIT_ERROR if failures else EXIT_OK
