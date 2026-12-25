"""Unified command-line interface for OpenFocus (headless pipeline + GUI control).

Subcommands:
    openfocus fuse <input...> [-o out.png]    Align & fuse one stack
    openfocus batch <dirs...> -d <out_dir>    Batch-fuse folders or videos
    openfocus preview <input...> [-o out.jpg] Fast proxy preview
    openfocus inspect <input...> [--json]     Stack metadata & RAM estimate
    openfocus video <input...> -o sweep.mp4   Focus-sweep stack video export
    openfocus doctor [--json]                 Native kernels, GPU & environment check
    openfocus describe [subcommand]           Agent-readable capability & option schemas
    openfocus ctl <command> | commands        Drive a running desktop GUI session
    openfocus gui [paths...]                  Launch the desktop app
    openfocus recipe / retouch / version      Recipes, retouch replay, version

Legacy flat invocations (`openfocus -i ./stack -o out.png`) remain supported.
Exit codes: 0 success, 1 processing error, 2 usage error.
"""
# Must precede any numpy/torch import (lazy in execution paths below): two
# OpenMP runtimes otherwise abort once registration and AI models coexist.
from __future__ import annotations
import importlib
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from constants import app_display_version

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

_machine_stream = None

# Declarative lazy subcommand table: head -> (module_path, attr_name, needs_pipeline_logging)
_COMMAND_DISPATCH = {
    "describe": ("core._cli.describe", "_run_describe_command", False),
    "--describe": ("core._cli.describe", "_run_describe_command", False),
    "doctor": ("core._cli.inspect", "_run_doctor_command", False),
    "inspect": ("core._cli.inspect", "_run_inspect_command", False),
    "preview": ("core._cli.preview", "_run_preview_command", False),
    "gui": ("core._cli.ctl", "_run_gui", False),
    "ctl": ("core._cli.ctl", "_run_ctl", False),
    "recipe": ("core._cli.tools", "_run_recipe_command", False),
    "retouch": ("core._cli.tools", "_run_retouch_command", False),
    "fuse": ("core._cli.runner", "_run_fuse_command", True),
    "batch": ("core._cli.runner", "_run_batch_command", True),
    "video": ("core._cli.runner", "_run_video_command", True),
}

# Lazy facade re-exports for internal helpers, recipes, and test monkeypatch hooks.
_LAZY_IMPORTS = {
    "VALID_METHODS": ("core._cli.runtime", "VALID_METHODS"),
    "VALID_ALIGN": ("core._cli.runtime", "VALID_ALIGN"),
    "VALID_FORMATS": ("core._cli.runtime", "VALID_FORMATS"),
    "_record_telemetry": ("core._cli.runtime", "_record_telemetry"),
    "_flush_telemetry": ("core._cli.runtime", "_flush_telemetry"),
    "_normalize_kernel": ("core._cli.runtime", "_normalize_kernel"),
    "_export_telemetry": ("core._cli.runtime", "_export_telemetry"),
    "_machine_event": ("core._cli.runtime", "_machine_event"),
    "_storage_tile_threshold": ("core._cli.runtime", "_storage_tile_threshold"),
    "_warn_low_storage": ("core._cli.runtime", "_warn_low_storage"),
    "_run_with_logging": ("core._cli.runtime", "_run_with_logging"),
    "_run_cli_admitted": ("core._cli.runtime", "_run_cli_admitted"),
    "_run_cli_profiled": ("core._cli.runtime", "_run_cli_profiled"),
    "build_parser": ("core._cli.spec", "build_parser"),
    "build_fuse_parser": ("core._cli.spec", "build_fuse_parser"),
    "build_batch_parser": ("core._cli.spec", "build_batch_parser"),
    "build_video_parser": ("core._cli.spec", "build_video_parser"),
    "_parse_sharpen_strength": ("core._cli.spec", "_parse_sharpen_strength"),
    "_parameter_assignments": ("core._cli.args", "_parameter_assignments"),
    "_validate_execution_args": ("core._cli.args", "_validate_execution_args"),
    "_resolve_algorithm_arguments": ("core._cli.args", "_resolve_algorithm_arguments"),
    "_require_fusion_opt_in": ("core._cli.args", "_require_fusion_opt_in"),
    "_merge_override_args": ("core._cli.args", "_merge_override_args"),
    "_cli_feature": ("core._cli.args", "_cli_feature"),
    "_apply_background_stage": ("core._cli.background", "_apply_background_stage"),
    "_auto_background": ("core._cli.background", "_auto_background"),
    "_background_summary": ("core._cli.background", "_background_summary"),
    "_resolve_scale_cfg": ("core._cli.background", "_resolve_scale_cfg"),
    "_resolve_watermark_cfg": ("core._cli.background", "_resolve_watermark_cfg"),
    "_run_batch": ("core._cli.batch", "_run_batch"),
    "_parse_ctl_args": ("core._cli.ctl", "_parse_ctl_args"),
    "_run_ctl": ("core._cli.ctl", "_run_ctl"),
    "_run_gui": ("core._cli.ctl", "_run_gui"),
    "_spawn_detached": ("core._cli.ctl", "_spawn_detached"),
    "describe_payload": ("core._cli.describe", "describe_payload"),
    "doctor_payload": ("core._cli.inspect", "doctor_payload"),
    "_transparent_region": ("core._cli.fusion", "_transparent_region"),
    "_fuse_stack": ("core._cli.fusion", "_fuse_stack"),
    "_fuse_stack_admitted": ("core._cli.fusion", "_fuse_stack_admitted"),
    "_fuse_stack_admitted_body": ("core._cli.fusion", "_fuse_stack_admitted_body"),
    "_fuse_grouped": ("core._cli.fusion", "_fuse_grouped"),
    "_inspect_grouped_cli": ("core._cli.fusion", "_inspect_grouped_cli"),
    "_list_folder_images": ("core._cli.inputs", "_list_folder_images"),
    "_folder_stack_paths": ("core._cli.inputs", "_folder_stack_paths"),
    "_resolve_stack": ("core._cli.inputs", "_resolve_stack"),
    "_load_images": ("core._cli.inputs", "_load_images"),
    "_load_images_admitted": ("core._cli.inputs", "_load_images_admitted"),
    "_load_native_stack": ("core._cli.inputs", "_load_native_stack"),
    "_load_and_fuse_still": ("core._cli.inputs", "_load_and_fuse_still"),
    "_validate_native_paths": ("core._cli.inputs", "_validate_native_paths"),
    "_depth_out_path": ("core._cli.outputs", "_depth_out_path"),
    "_replace_text_file": ("core._cli.outputs", "_replace_text_file"),
    "_write_alignment_report": ("core._cli.outputs", "_write_alignment_report"),
    "_save_depth": ("core._cli.outputs", "_save_depth"),
    "_result_outputs": ("core._cli.outputs", "_result_outputs"),
    "_admitted_input_keys": ("core._cli.outputs", "_admitted_input_keys"),
    "_batch_inputs": ("core._cli.outputs", "_batch_inputs"),
    "_write_stack_outputs": ("core._cli.outputs", "_write_stack_outputs"),
    "_save_native": ("core._cli.outputs", "_save_native"),
    "_save": ("core._cli.outputs", "_save"),
    "_run_cli_parsed": ("core._cli.runner", "_run_cli_parsed"),
    "_cli_performance_report": ("core._cli.runner", "_cli_performance_report"),
    "_suggest_duplicates": ("core._cli.tools", "_suggest_duplicates"),
    "log_action": ("utils.logging_setup", "log_action"),
    "frame_details": ("utils.logging_setup", "frame_details"),
}


def __getattr__(name: str):
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr = target
    value = getattr(importlib.import_module(mod_path), attr)
    globals()[name] = value
    return value


def print_error(args, error, *, source=None) -> None:
    from core.cli_i18n import format_error

    formatted = format_error(args, error, source=source)
    if args is not None:
        try:
            args._last_error = formatted.removeprefix("error: ").strip()
        except (AttributeError, TypeError):
            from utils.logging_setup import get_logger
            get_logger(__name__).debug("Could not attach _last_error to %r", type(args).__name__)
    print(formatted, file=sys.stderr)


class _StderrProxy:
    encoding = "utf-8"

    def write(self, text):
        return sys.stderr.write(text)

    def flush(self):
        return sys.stderr.flush()

    def isatty(self):
        return False


def _say(*args, **kwargs):
    """Human-readable progress; redirected to stderr when stdout carries JSON/NDJSON."""
    print(*args, **kwargs)


def _ensure_utf8_stdio() -> None:
    """Keep non-ASCII stack paths from aborting progress output on redirected Windows streams."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        encoding = (getattr(stream, "encoding", "") or "").replace("-", "").lower()
        if encoding == "utf8":
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


def run_cli(argv: list[str]) -> int:
    _ensure_utf8_stdio()
    if argv:
        head = argv[0]
        if head in ("version", "--version", "-V"):
            print(app_display_version())
            return EXIT_OK
        entry = _COMMAND_DISPATCH.get(head)
        if entry is not None and not entry[2]:
            handler = getattr(importlib.import_module(entry[0]), entry[1])
            return handler(argv[1:])

    from core._cli.runtime import _flush_telemetry, argv_wants_stdout_json
    from utils.logging_setup import get_logger, log_session_start, setup_logging

    global _machine_stream
    entry = _COMMAND_DISPATCH.get(argv[0]) if argv else None
    sub_argv = argv[1:] if (entry is not None and entry[2]) else argv
    redirected = (
        "--json-progress" in sub_argv
        or "--suggest-duplicates" in sub_argv
        or argv_wants_stdout_json(sub_argv)
    )
    if redirected:
        _machine_stream = sys.stdout
        sys.stdout = _StderrProxy()
    try:
        setup_logging()
        log_session_start()
        if entry is not None and entry[2]:
            handler = getattr(importlib.import_module(entry[0]), entry[1])
            return handler(sub_argv)
        return __getattr__("_run_with_logging")(argv)
    finally:
        try:
            _flush_telemetry()
        except Exception as exc:
            get_logger(__name__).debug("CLI telemetry flush skipped (%s)", type(exc).__name__)
        if redirected:
            sys.stdout = _machine_stream
            _machine_stream = None


def main() -> None:
    """Console-script entry point (pip-installed ``openfocus`` command)."""
    from utils.diagnostics import install_exception_hooks
    from utils.logging_setup import log_session_start, setup_logging

    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    sys.exit(run_cli(sys.argv[1:]))


if __name__ == "__main__":
    main()
