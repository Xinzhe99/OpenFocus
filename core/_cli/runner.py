"""Run driver: usage validation, summary emission, subcommand runners and parsed pipeline."""
import datetime
import json
import os
import sys
import time
from typing import List, Optional

from constants import app_display_version, RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import get_fusion
from core.cli_i18n import Message, selected_language
from core._cli.args import (_cli_feature, _merge_override_args, _require_fusion_opt_in,
                            _resolve_algorithm_arguments, _validate_execution_args)
from core._cli.background import _apply_background_stage, _background_summary
from core._cli.inputs import (_cli_raw_develop_settings, _filter_companion_jpegs,
                              _load_and_fuse_still, folder_args_mask_conflict)
from core._cli.outputs import (_background_out_paths, _depth_out_path, _first_duplicate,
                               _first_input_overlap, _output_over_inputs,
                               _profile_destination, _run_outputs, _single_inputs,
                               _validate_alignment_report_path, _write_alignment_report,
                               _write_stack_outputs)
from core._cli.runtime import (EXIT_ERROR, EXIT_OK, EXIT_USAGE, VALID_FORMATS,
                               _machine_event, _record_telemetry, argv_wants_stdout_json,
                               emit_json, emit_json_error, facade, json_file_destination,
                               wants_stdout_json)
from core._cli.spec import (OVERRIDE_KEYS as _OVERRIDE_KEYS, base_namespace,
                            build_batch_parser, build_fuse_parser, build_video_parser)
from core._cli.tools import _suggest_duplicates
from core._cli.video import (_require_video_encoder, _save_stack_video,
                             _validate_video_args, _video_directory)
from utils import performance_profile
from utils.logging_setup import get_logger

_log = get_logger(__name__)


def _cli_performance_report(args, profile, outcome):
    """Finalize the CLI report once; --json and FILE share the same object."""
    report = getattr(args, '_performance_report', None)
    if report is None:
        report = profile.report(outcome)
        report['finished_at'] = performance_profile.finished_now()
        report['runtime'] = performance_profile.runtime_metadata()
        from core.resource_policy import cpu_facts
        report['runtime'].update(cpu_facts(getattr(args, 'resource_preference', RESOURCE_PREFERENCE_DEFAULT)))
        args._performance_report = report
    return report


def _usage_fail(args, message):
    facade().print_error(args, message)
    return EXIT_USAGE


def _validate_cli_run_args(args) -> Optional[int]:
    try:
        args._video_options = _validate_video_args(args)
    except ValueError as exc:
        return _usage_fail(args, exc)
    if args.native_batch_format and (not args.native_raw or not args.output_dir):
        return _usage_fail(args, Message("requires", flag="--native-batch-format", dependency="--native-raw and --output-dir"))
    if args.native_raw and (args.suggest_duplicates or args.group_size or
                            args.defect_mask_path or args.sensor_denoise or args.depth_map):
        return _usage_fail(args, "--native-raw cannot be combined with duplicate review, "
                                 "grouped fusion, sensor cleanup or depth maps")
    for active, flag in ((args.profile_performance is not None, "--profile-performance"),
                         (args.alignment_report, "--alignment-report")):
        if active and (args.suggest_duplicates or args.output_dir or args.group_size or args.dry_run):
            return _usage_fail(args, f"{flag} requires a single, non-grouped fusion run")
    if args.alignment_report:
        if args.align == "none":
            return _usage_fail(args, "--alignment-report requires an alignment method")
        try:
            _validate_alignment_report_path(args)
        except ValueError as exc:
            return _usage_fail(args, exc)
    if args.suggest_duplicates:
        if args.defect_mask_path or args.sensor_denoise or args.auto_defect_repair:
            return _usage_fail(args, "sensor cleanup is unavailable with --suggest-duplicates")
        if args.exposure_reference_frame is not None:
            return _usage_fail(args, "--exposure-reference-frame is unavailable with --suggest-duplicates")
        return _suggest_duplicates(args)

    try:
        _validate_execution_args(args)
    except ValueError as exc:
        return _usage_fail(args, exc)
    if args.group_size and any(not os.path.isdir(path) for path in args.input):
        return _usage_fail(args, "grouped fusion accepts folders only")
    if args.depth_map:
        try:
            from utils.colormap import get_lut
            get_lut(args.depth_colormap)
        except ValueError as exc:
            return _usage_fail(args, f"--depth-colormap: {exc}")
    if (args.output or args.video_out) and not args.output_dir:
        if (dup := _first_duplicate(_run_outputs(args, args.output))) is not None:
            path, flag, earlier = dup
            return _usage_fail(args, f"{path} would be written twice ({earlier} and {flag}); choose different paths")
    return None


def _load_batch_config(args) -> Optional[int]:
    args._folder_overrides = {}
    if args.config:
        if not args.output_dir:
            return _usage_fail(args, "--config requires batch mode (--output-dir)")
        try:
            def pairs(items):
                result = {}
                for key, value in items:
                    if key in result:
                        raise ValueError(f"duplicate field: {key}")
                    result[key] = value
                return result

            def invalid_number(value):
                raise ValueError(f"invalid number: {value}")

            with open(args.config, encoding="utf-8") as f:
                args._folder_overrides = json.load(f, object_pairs_hook=pairs, parse_constant=invalid_number)
            if not isinstance(args._folder_overrides, dict):
                raise ValueError("top level must be a JSON object")
        except (OSError, ValueError, TypeError) as exc:
            return _usage_fail(args, f"--config: {exc}")
    try:
        _require_fusion_opt_in(args)
        _resolve_algorithm_arguments(args)
        for folder, override in args._folder_overrides.items():
            if not isinstance(override, dict):
                raise ValueError(f"Overrides for {folder} must be an object")
            unknown = set(override) - _OVERRIDE_KEYS
            if unknown:
                raise ValueError(f"Unknown override keys for {folder}: {sorted(unknown)}")
            try:
                _merge_override_args(args, override)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"config {folder}: {exc}") from exc
    except (TypeError, ValueError) as exc:
        return _usage_fail(args, exc)
    return None


def _validate_native_cli(args, batch_mode: bool) -> Optional[int]:
    from core.image_loader import ImageStackLoader
    from utils.path_identity import same_path
    loader = ImageStackLoader()
    try:
        all_paths, protect_paths = [], []
        for entry in args.input:
            if os.path.isdir(entry):
                unfiltered = facade()._list_folder_images(entry, loader, skip_companion_jpeg=False)
                protect_paths.extend(unfiltered)
                paths = _filter_companion_jpegs(unfiltered)
            elif os.path.isfile(entry):
                paths = [entry]
                protect_paths.extend(paths)
            else:
                raise FileNotFoundError(Message("missing_input", path=entry))
            all_paths.extend(paths)
            if batch_mode:
                facade()._validate_native_paths(paths)
        facade()._validate_native_paths(all_paths)
        destinations = [json_file_destination(args), args.alignment_report, _profile_destination(args)]
        if batch_mode:
            destinations.extend(os.path.join(args.output_dir,
                (os.path.basename(os.path.abspath(folder)) or "stack") + args._batch_ext)
                for folder in args.input if os.path.isdir(folder))
        else:
            destinations.append(args.output)
        for destination in destinations:
            if destination and any(same_path(destination, path) for path in protect_paths):
                raise ValueError(f"Output would overwrite an input image: {destination}")
    except (OSError, ValueError) as exc:
        return _usage_fail(args, exc)
    return None


def _make_summary_emitter(args):
    allowed = False
    plan = None

    def _validate(planned, candidates, keys, identities):
        current_keys, current_identities = facade()._admitted_input_keys(candidates)
        for _flag, path in planned:
            if path:
                try:
                    os.stat(path)
                except FileNotFoundError:
                    pass
        if (dup := _first_duplicate(planned)):
            path, flag, earlier = dup
            raise ValueError(f"{path} would be written twice ({earlier} and {flag})")
        if (overlap := _first_input_overlap(planned, keys | current_keys, identities | current_identities)):
            flag, path = overlap
            raise ValueError(f"{flag} would overwrite an input image: {path}")

    def allow(planned, candidates, keys, identities):
        nonlocal allowed, plan
        if not args.json:
            return
        if not wants_stdout_json(args):
            _validate(planned, candidates, keys, identities)
            plan = (planned, candidates, keys, identities)
        allowed = True

    def emit(payload: dict) -> None:
        nonlocal allowed
        if not args.json or not allowed:
            return
        profile = getattr(args, '_performance_profile', None)
        if profile is not None and getattr(args, '_performance_started', False):
            try:
                payload = {**payload, "performance": _cli_performance_report(
                    args, profile, 'failed' if 'error' in payload else 'completed')}
            except Exception as exc:
                facade()._say(f"warning: --profile-performance: {exc}", file=sys.stderr)
        if wants_stdout_json(args):
            args._json_emitted = True
            emit_json({"ok": "error" not in payload, **payload}, pretty=not getattr(args, "json_progress", False))
            return
        try:
            content = json.dumps(payload, ensure_ascii=False, indent=2)

            def before_replace():
                nonlocal allowed
                try:
                    cancelled = getattr(args, '_should_cancel', None)
                    if cancelled is not None and cancelled():
                        raise RuntimeError("summary write cancelled")
                    _validate(*plan)
                except BaseException:
                    allowed = False
                    raise

            facade()._replace_text_file(args.json, content, ".openfocus_summary_", before_replace)
            args._json_emitted = True
        except Exception as exc:
            facade()._say(f"warning: --json: {exc}", file=sys.stderr)

    return allow, emit


def _run_cli_parsed(args) -> int:
    if (status := _validate_cli_run_args(args)) is not None:
        return status
    if (status := _load_batch_config(args)) is not None:
        return status

    _allow_summary, _emit_json = _make_summary_emitter(args)

    def _progress(**fields) -> None:
        if args.json_progress:
            _machine_event(args._machine_state, **fields)

    args._progress = _progress
    batch_mode = args.output_dir is not None
    if batch_mode and isinstance(args.depth_map, str) and args.depth_map:
        return _usage_fail(args, "--depth-map with an explicit path cannot be used with --output-dir (every stack would overwrite the same file); use --depth-map without a value to derive one per stack")
    if args.json_progress:
        _progress(event="start", version=app_display_version(),
                  mode="batch" if batch_mode else "single", method=args.method, align=args.align)
    if batch_mode:
        args._batch_ext = ("." + (args.native_batch_format or "dng")) if args.native_raw else ".png"
    else:
        if args.resume:
            return _usage_fail(args, "--resume requires batch mode (--output-dir)")
        if not args.output and not args.video_out:
            return _usage_fail(args, Message("missing_output"))
        if len([p for p in args.input if os.path.isdir(os.path.abspath(p))]) > 1:
            return _usage_fail(args, Message("multiple_input_folders"))
        if args.output:
            ext = os.path.splitext(args.output)[1].lower()
            formats = [".dng", ".tif", ".tiff", ".png"] if args.native_raw else VALID_FORMATS
            if not ext or ext not in formats:
                return _usage_fail(args, Message("still_extension", ext=ext or "(none)", formats=", ".join(formats)))

    if args.video_out:
        from utils.path_identity import same_path
        if any(same_path(args.video_out, path) for path in args.input):
            return _usage_fail(args, Message("video_overlap"))
        if not args.dry_run:
            try:
                args._video_options = _require_video_encoder(args._video_options)
            except ValueError as exc:
                return _usage_fail(args, exc)
            except RuntimeError as exc:
                facade().print_error(args, exc)
                _progress(event="error", code="processing_error", message=str(exc))
                return EXIT_ERROR

    if args.native_raw and (status := _validate_native_cli(args, batch_mode)) is not None:
        return status

    if args.defect_mask_path:
        destinations = [args.output, args.json]
        if args.output and args.depth_map:
            destinations.append(_depth_out_path(args, args.output))
        if args.output and args.auto_background:
            destinations += _background_out_paths(args, args.output)
        if any(folder_args_mask_conflict(args, path) for path in destinations if path):
            return _usage_fail(args, "an output would overwrite the defect mask")

    single_profile: dict = {}
    cli_feature = _cli_feature(args)
    method_arg = None if cli_feature == "align" else args.method
    try:
        if batch_mode:
            return facade()._run_batch(args, _emit_json, _allow_summary)

        if args.json:
            from core.image_loader import ImageStackLoader
            candidates, (input_keys, input_files) = _single_inputs(args, ImageStackLoader())
            try:
                _allow_summary(_run_outputs(args, args.output), candidates, input_keys, input_files)
            except ValueError as exc:
                return _usage_fail(args, exc)

        from core.frame_storage import storage_directory
        from core.raw_develop import RawDevelopSettings, override_raw_develop_settings
        from core.video_import import is_video_file
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs

        single_started_at = time.monotonic() if is_feature_telemetry_enabled() else None
        raw_cfg = _cli_raw_develop_settings(args)
        if args.video_out:
            raw_cfg = raw_cfg or RawDevelopSettings()
        is_video_input = single_started_at is not None and any(is_video_file(p) for p in (args.input or ()))
        with _video_directory(args, storage_directory()) as video_temp, override_raw_develop_settings(raw_cfg):
            _src, paths = facade()._resolve_stack(args, video_temp)
            if is_feature_telemetry_enabled():
                single_profile = profile_stack_inputs(paths=paths, is_video=is_video_input)
            overlap = _output_over_inputs(args, args.output, paths)
            if overlap is not None:
                return _usage_fail(args, Message("output_overlap", flag=overlap[0], path=overlap[1]))
            if args.alignment_report:
                _validate_alignment_report_path(args, paths)
            facade()._say(f"Loaded {len(paths)} image(s) from {_src}")

            if args.group_size and args.dry_run:
                facade()._inspect_grouped_cli(paths, args)
            if args.dry_run:
                facade()._say(f"[dry-run] method={args.method} align={args.align} frames={len(paths)} output={args.output}")
                for p in paths:
                    facade()._say(f"[dry-run]   {p}")
                summary = {"mode": "single", "dry_run": True, "method": args.method, "align": args.align,
                           "frames": len(paths), "input": args.input, "output": args.output}
                if getattr(args, "_subcommand", None) or wants_stdout_json(args):
                    summary["fusion_parameters"] = dict(getattr(args, "_fusion_parameters", {}))
                if args.video_out:
                    facade()._say(f"[dry-run] video={args.video_out} source={args.video_source or 'original'}")
                    summary["video_out"] = args.video_out
                _emit_json(summary)
                return EXIT_OK

            _progress(event="load", done=1, total=1, frames=len(paths))
            if args.video_out and not args.output:
                images = facade()._load_images(paths, lazy=True, should_cancel=getattr(args, "_should_cancel", None))
                if args.video_source == "rendered":
                    args._video_frame_paths = paths
                    facade()._fuse_stack(images, args)
                else:
                    _save_stack_video(args, images, paths)
                outputs = [args.video_out]
                args._machine_state['outputs'] = outputs
                _emit_json({"mode": "single", "frames": len(images), "input": args.input,
                            "output": None, "outputs": outputs, "video_out": args.video_out})
                return EXIT_OK
            args._performance_started = True
            if args.video_source == "rendered":
                args._video_frame_paths = paths

            def _capture_profile(frames, *, native):
                if is_feature_telemetry_enabled():
                    nonlocal single_profile
                    single_profile = profile_stack_inputs(
                        frames=frames, paths=paths,
                        **({} if native else {"is_video": is_video_input}),
                    )

            fused, native_metadata, frame_count, entries = _load_and_fuse_still(
                args, paths, on_frames=_capture_profile, profile_load=True, set_exif=True,
            )
            if fused is None:
                raise RuntimeError("Fusion returned no result")
            if args.alignment_report and not entries:
                raise RuntimeError("The selected alignment method did not provide diagnostics")
            fused, stacked, background = _apply_background_stage(args, fused)
            if args.video_out and args.video_source != "rendered":
                originals = facade()._load_images(paths, lazy=True, should_cancel=getattr(args, "_should_cancel", None))
                _save_stack_video(args, originals, paths)

        with performance_profile.current().stage('save'):
            outputs = _write_stack_outputs(
                args, fused, stacked, background, paths, args.output,
                native_metadata=native_metadata, develop_settings=raw_cfg,
                telemetry_profile=single_profile, progress_save=True,
            )
            stacked = None
        if args.alignment_report:
            if getattr(args, '_alignment_reversed', False):
                for entry in entries:
                    for key in ('frame_index', 'reference_index'):
                        if entry.get(key) is not None:
                            entry[key] = frame_count - 1 - entry[key]
            _write_alignment_report(args.alignment_report, {
                "method": args.align, "input": args.input, "frame_count": frame_count, "entries": entries,
            })
        summary = {"mode": "single", "method": args.method, "align": args.align,
                   "frames": len(paths), "input": args.input, "output": args.output, "outputs": outputs}
        if getattr(args, "_subcommand", None) or wants_stdout_json(args):
            summary["fusion_parameters"] = dict(getattr(args, "_fusion_parameters", {}))
        if args.video_out:
            outputs.append(args.video_out)
            summary["video_out"] = args.video_out
        if background is not None:
            summary["auto_background"] = {"preset": args.auto_background, "mode": args.background_mode,
                                          **_background_summary(background)}
        cli_dur_ms = (int(round((time.monotonic() - single_started_at) * 1000))
                      if single_started_at is not None and is_feature_telemetry_enabled() else None)
        _record_telemetry(
            cli_feature, fusion_method=method_arg, align_method=args.align,
            compute_backend=getattr(args, "_telemetry_device", None),
            gpu_fallback=bool(getattr(args, "_telemetry_gpu_fallback", False)),
            duration_ms=cli_dur_ms, **single_profile,
        )
        _emit_json(summary)
        args._machine_state['outputs'] = outputs
        return EXIT_OK
    except KeyboardInterrupt:
        if batch_mode:
            _record_telemetry("batch", outcome="cancelled", fusion_method=args.method, align_method=args.align)
        else:
            _record_telemetry(cli_feature, outcome="cancelled", fusion_method=method_arg,
                              align_method=args.align, **single_profile)
        raise
    except Exception as exc:
        if not batch_mode:
            _record_telemetry(cli_feature, outcome="failed", fusion_method=method_arg,
                              align_method=args.align, error_code=exc, **single_profile)
        facade().print_error(args, exc)
        _log.exception("CLI processing failed")
        _emit_json({"mode": "batch" if batch_mode else "single", "error": str(exc)})
        if args.json_progress:
            _progress(event="error", code="processing_error", message=str(exc))
        return EXIT_ERROR


def _default_fuse_output_path(ns) -> str:
    from core.filename_template import build_default_output_filename

    _resolve_algorithm_arguments(ns)
    spec = get_fusion(ns.method)
    ext = ".dng" if getattr(ns, "native_raw", False) else ".png"
    stem = build_default_output_filename(
        datetime.datetime.now(), spec.file_tag,
        method_id=spec.id, fusion_params=getattr(ns, "_fusion_parameters", {}),
    )
    candidate = os.path.abspath(stem + ext)
    if not os.path.exists(candidate):
        return candidate
    for idx in range(2, 1000):
        numbered = os.path.abspath(f"{stem}_{idx}{ext}")
        if not os.path.exists(numbered):
            return numbered
    return candidate


def _run_subcommand_pipeline(subcommand: str, parser, argv: List[str], *, auto_output: bool = False) -> int:
    try:
        parsed = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    inputs = list(getattr(parsed, "inputs", ()) or ()) + list(getattr(parsed, "flagged_input", ()) or ())
    if not inputs:
        msg = f"openfocus {subcommand}: at least one INPUT path is required"
        if wants_stdout_json(parsed):
            emit_json_error(msg, exit_code=EXIT_USAGE, command=subcommand)
        else:
            facade()._say(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE
    ns = base_namespace(selected_language(argv))
    ns._subcommand = subcommand
    ns.input = inputs
    for key, val in vars(parsed).items():
        if key not in ("inputs", "flagged_input") and hasattr(ns, key):
            setattr(ns, key, val)
    if auto_output and not ns.output:
        try:
            ns.output = _default_fuse_output_path(ns)
        except ValueError as exc:
            if wants_stdout_json(parsed):
                emit_json_error(str(exc), exit_code=EXIT_USAGE, command=subcommand)
            else:
                facade().print_error(ns, exc)
            return EXIT_USAGE
    return facade()._run_with_logging([subcommand, *argv], parsed_args=ns)


def _run_fuse_command(argv: List[str]) -> int:
    parser = build_fuse_parser(selected_language(argv), json_errors=argv_wants_stdout_json(argv))
    return _run_subcommand_pipeline("fuse", parser, argv, auto_output=True)


def _run_batch_command(argv: List[str]) -> int:
    parser = build_batch_parser(selected_language(argv), json_errors=argv_wants_stdout_json(argv))
    return _run_subcommand_pipeline("batch", parser, argv)


def _run_video_command(argv: List[str]) -> int:
    parser = build_video_parser(selected_language(argv), json_errors=argv_wants_stdout_json(argv))
    return _run_subcommand_pipeline("video", parser, argv)
