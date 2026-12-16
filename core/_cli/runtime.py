"""Unified CLI runtime: exit codes, stdio/JSON envelopes, telemetry and execution lifecycle."""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, List, Optional, Sequence

from constants import TILE_THRESHOLD
from core.algorithms import fusion_algorithms, registration_algorithms
from core.cli_i18n import selected_language
from utils import performance_profile
from utils.logging_setup import get_logger, log_operation

_log = get_logger(__name__)

VALID_METHODS = [spec.id for spec in fusion_algorithms()]
VALID_ALIGN = [spec.id for spec in registration_algorithms()]
VALID_FORMATS = [".png", ".jpg", ".webp", ".bmp", ".tif", ".tiff"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

ERROR_SCHEMA_ID = "openfocus/error/1"


def facade():
    """Late-resolved public ``core.cli`` facade so test monkeypatches reach internal callers."""
    import core.cli
    return core.cli


def json_file_destination(args: Any) -> Optional[str]:
    """Return the --json file path, or None when targeting stdout ('-') or unset."""
    target = getattr(args, "json", None)
    return target if isinstance(target, str) and target and target != "-" else None


def wants_stdout_json(args: Any) -> bool:
    """True when --json targets stdout (boolean True or sentinel '-')."""
    target = getattr(args, "json", None)
    return target is True or target == "-"


def argv_wants_stdout_json(argv: Sequence[str]) -> bool:
    """Detect stdout JSON mode before argparse runs so logs redirect to stderr."""
    tokens = list(argv)
    for idx, token in enumerate(tokens):
        if token == "--":
            break
        if token in ("--json=-", "--json=stdout"):
            return True
        if token == "--json":
            nxt = tokens[idx + 1] if idx + 1 < len(tokens) else None
            if nxt is None or nxt == "-" or nxt.startswith("-"):
                return True
    return False


def emit_json(payload: dict[str, Any], *, pretty: bool = True) -> None:
    """Write one JSON document cleanly to the active machine stdout stream."""
    stream = facade()._machine_stream or sys.stdout
    facade()._say(json.dumps(payload, ensure_ascii=False, indent=2 if pretty else None),
                  file=stream, flush=True)


def error_code_for_exit(exit_code: int, *, cancelled: bool = False) -> str:
    if cancelled:
        return "cancelled"
    if exit_code == EXIT_USAGE:
        return "usage_error"
    return "ok" if exit_code == EXIT_OK else "processing_error"


def emit_json_error(
    message: str,
    *,
    exit_code: int = EXIT_ERROR,
    code: Optional[str] = None,
    hint: Optional[str] = None,
    command: Optional[str] = None,
    pretty: bool = True,
) -> None:
    """Emit a consistent machine-readable error envelope to stdout."""
    err: dict[str, Any] = {
        "code": code or error_code_for_exit(exit_code),
        "message": str(message).strip(),
    }
    if hint:
        err["hint"] = str(hint).strip()
    payload: dict[str, Any] = {
        "schema": ERROR_SCHEMA_ID,
        "ok": False,
        "exit_code": int(exit_code),
        "error": err,
    }
    if command:
        payload["command"] = command
    emit_json(payload, pretty=pretty)


def _record_telemetry(feature, *, outcome="success", **kwargs):
    from utils.feature_telemetry import is_feature_telemetry_enabled, record_feature_event
    if outcome in ("success", "cancelled") and not is_feature_telemetry_enabled():
        return
    record_feature_event(feature=feature, outcome=outcome, source="cli", **kwargs)


def _flush_telemetry():
    from utils.feature_telemetry import get_feature_telemetry
    telemetry = get_feature_telemetry()
    if telemetry.is_enabled():
        telemetry.flush_sync(timeout=2.0)


def _normalize_kernel(kernel: Optional[int], default: int) -> int:
    size = int(kernel) if kernel else default
    if size % 2 == 0:
        size = max(1, size - 1)
    return max(1, size)


@contextmanager
def _export_telemetry(feature):
    from utils.feature_telemetry import is_feature_telemetry_enabled, record_feature_event
    if not is_feature_telemetry_enabled():
        yield
        return
    try:
        yield
    except KeyboardInterrupt:
        record_feature_event(feature=feature, outcome="cancelled", source="cli")
        raise
    except Exception as exc:
        record_feature_event(feature=feature, outcome="failed", source="cli", error_code=exc)
        raise
    else:
        record_feature_event(feature=feature, outcome="success", source="cli")


def _machine_event(state, **fields):
    if state["broken"]:
        return
    if fields.get("event") == "start":
        state["start_emitted"] = True
        state["started_at"] = time.time()
    elif fields.get("event") == "done":
        if not state["start_emitted"] or state["terminal_emitted"]:
            return
        state["terminal_emitted"] = True
    try:
        facade()._say(json.dumps(fields, ensure_ascii=False),
                      file=facade()._machine_stream or sys.stdout, flush=True)
    except BrokenPipeError:
        state["broken"] = True


def _storage_tile_threshold(args):
    if not getattr(args, "tile_enabled", True):
        return None
    threshold = getattr(args, "tile_threshold", None)
    return TILE_THRESHOLD if threshold is None else threshold


def _warn_low_storage(args, paths, *, folder=None, frames=None):
    """Print a stderr warning when temporary storage looks low; never blocks."""
    try:
        from core.frame_storage import assess_scratch, readable_bytes
        from core.storage_preflight import render_storage_estimate
        if frames is None:
            from core.source_frames import scan_source
            frames = [frame for path in paths for frame in scan_source(path, header_only=True)]
        minimum, expected, optional, sources = render_storage_estimate(
            frames, algorithm=args.method, alignment=args.align, tile_threshold=_storage_tile_threshold(args),
            exposure_match=bool(getattr(args, "exposure_match", True)),
            cleanup=bool(args.defect_mask_path or args.sensor_denoise or args.auto_defect_repair))
        assessment = assess_scratch(minimum, expected, optional, sources)
    except Exception:
        _log.info("storage preflight unavailable", exc_info=True)
        return None
    if assessment["status"] in ("advisory", "critical"):
        location = f" for {folder}" if folder is not None else ""
        directory = assessment["directory"]
        where = f" in {directory}" if directory is not None else " across available volumes"
        bound = "" if directory is not None else "at most "
        facade()._say(
            f"warning: low temporary storage{where}{location}: "
            f"{bound}{readable_bytes(assessment['available_bytes'])} available after the safety "
            f"reserve, an estimated {readable_bytes(assessment['required_bytes'])} needed "
            f"(an estimate; caches may be disabled or the render may fail). "
            f"Use --temp-dir DIR to choose another directory.",
            file=sys.stderr,
        )
    return assessment


def _run_with_logging(argv: List[str], *, parsed_args=None) -> int:
    from core._cli.spec import build_parser

    with log_operation("cli", args=argv) as operation:
        args = None
        state = None
        result = EXIT_ERROR
        try:
            args = parsed_args if parsed_args is not None else build_parser(selected_language(argv)).parse_args(argv)
            state = args._machine_state = {
                "start_emitted": False, "terminal_emitted": False, "broken": False,
                "mode": "batch" if args.output_dir is not None else "single",
                "started_at": time.time(), "total": 0, "succeeded": 0,
                "failed": [], "skipped_existing": [], "cancelled": False,
            }
            directory = None
            if args.temp_dir is not None:
                from core.frame_storage import validate_storage_directory
                try:
                    directory = validate_storage_directory(args.temp_dir)
                except OSError as exc:
                    facade().print_error(args, f"--temp-dir is not a writable directory: {exc}")
                    return EXIT_USAGE
            try:
                from core import scratch_registry
                scratch_registry.sweep_in_background([directory] if directory else [])
            except Exception as exc:
                _log.warning("could not start scratch sweep: %s", exc)
            from core import frame_storage, resource_policy
            from core.precision import ENV_VAR, FAST, precision_environment
            # CLI default mirrors the GUI: explicit flag, inherited env, else 'fast'.
            precision = getattr(args, "precision", None) or os.environ.get(ENV_VAR) or FAST
            with (precision_environment(precision),
                  resource_policy.heavy_job(),
                  frame_storage.scratch_directory(separate=True, explicit_directory=directory)):
                result = facade()._run_cli_admitted(args)
            if result == EXIT_ERROR:
                operation.fail()
            facade().log_action("cli.exit", exit_code=result)
            return result
        except KeyboardInterrupt:
            if state is not None:
                state["cancelled"] = True
            operation.cancel()
            facade()._say("interrupted", file=sys.stderr)
            return EXIT_ERROR
        finally:
            if state is not None and state["start_emitted"]:
                done = {
                    "event": "done", "ok": result == EXIT_OK and not state["cancelled"],
                    "mode": state["mode"], "exit_code": result,
                    "duration_s": round(time.time() - state["started_at"], 1),
                }
                if state["mode"] == "batch":
                    done.update({k: state[k] for k in ("total", "succeeded", "failed", "skipped_existing")})
                elif "outputs" in state:
                    done["outputs"] = state["outputs"]
                if state["cancelled"]:
                    done.update(cancelled=True, code="cancelled", exit_code=EXIT_ERROR)
                elif result == EXIT_USAGE:
                    done["code"] = "usage_error"
                elif result == EXIT_ERROR:
                    done["code"] = "processing_error"
                _machine_event(state, **done)
            if (args is not None and wants_stdout_json(args)
                    and not getattr(args, "_json_emitted", False)
                    and not getattr(args, "json_progress", False)
                    and (result != EXIT_OK or (state is not None and state["cancelled"]))):
                cancelled = bool(state and state["cancelled"])
                err_msg = getattr(args, "_last_error", None) or ("interrupted" if cancelled else "command failed")
                emit_json_error(
                    err_msg,
                    exit_code=EXIT_ERROR if cancelled else result,
                    code="cancelled" if cancelled else None,
                    command=getattr(args, "_subcommand", None),
                )


def _run_cli_admitted(args) -> int:
    from core._cli.runner import _run_cli_parsed

    if args.log_level is not None:
        from utils.logging_setup import session_log_path, set_log_level
        set_log_level(args.log_level)
        facade()._say(f"Log file: {session_log_path()}", file=sys.stderr)
    if args.profile_performance is None:
        return _run_cli_parsed(args)
    return _run_cli_profiled(args)


def _run_cli_profiled(args) -> int:
    """Run with an active profile; a profiling failure never changes the exit code."""
    from core._cli.runner import _cli_performance_report, _run_cli_parsed

    profile = performance_profile.PerformanceProfile()
    args._performance_profile = profile
    profile.unmeasured("source decoding runs lazily inside registration/fusion for streaming "
                       "methods; see concurrent.source_decode (summed across threads)")
    profile.unmeasured("peak live scratch bytes")
    outcome = "failed"
    try:
        with performance_profile.active(profile):
            result = _run_cli_parsed(args)
        outcome = "completed" if result == EXIT_OK else "failed"
    except KeyboardInterrupt:
        outcome = "cancelled"
        raise
    finally:
        if getattr(args, "_performance_started", False):
            try:
                report = _cli_performance_report(args, profile, outcome)
                if outcome == "cancelled":
                    report["outcome"] = outcome
                facade().log_action("render.performance", **performance_profile.compact(report))
                facade()._say(performance_profile.summary(report), file=sys.stderr)
                if isinstance(args.profile_performance, str):
                    facade()._replace_text_file(
                        args.profile_performance,
                        performance_profile.dumps(report) + "\n",
                        ".openfocus_profile_",
                    )
            except Exception as exc:
                facade()._say(f"warning: --profile-performance: {exc}", file=sys.stderr)
    return result
