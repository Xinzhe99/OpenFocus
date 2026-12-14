"""Headless command-line interface for OpenFocus fusion.

Lets batch users and CI pipelines run registration + fusion without the GUI:

    openfocus --input ./stack_folder --output ./out.png --method openfocus_b
    openfocus --input ./stackA ./stackB --output-dir ./results   (batch)

Exit codes: 0 success, 1 processing error, 2 usage error.
"""
# Must precede any numpy/torch import (lazy in the execution paths below): two
# OpenMP runtimes (MKL through numpy, torch's libiomp5md.dll) otherwise abort the
# process with "OMP: Error #15 ... already initialized" once ECC and the AI model
# run together. Same guard as main.py -- the `openfocus` script enters here, not main.
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import List

from constants import app_display_version
from core.cli_i18n import (CliArgumentParser, LANGUAGE_OPTION, Message, format_error,
                           selected_language, text)
from utils.logging_setup import (frame_details, get_logger, log_action, log_operation,
                                 log_session_start, setup_logging)

from core._cli.args import (_parameter_assignments, _EXEC_INT_BOUNDS, _EXEC_BOOL_REQUIRED, _EXEC_BOOL_OPTIONAL, _EXEC_CHOICE_FIELDS, _EXEC_OPTIONAL_CHOICES, _validate_execution_args, _resolve_algorithm_arguments, _require_fusion_opt_in, _merge_override_args, _cli_feature)
from core._cli.background import (_apply_background_stage, _auto_background, _background_summary, _resolve_scale_cfg, _resolve_watermark_cfg)
from core._cli.batch import (_run_batch)
from core._cli.common import (_record_telemetry, _flush_telemetry, _normalize_kernel, _export_telemetry, _machine_event, _storage_tile_threshold, _warn_low_storage, VALID_METHODS, VALID_ALIGN, VALID_FORMATS, EXIT_OK, EXIT_ERROR, EXIT_USAGE, facade)
from core._cli.ctl import (_CTL_BOOL, _CTL_INT, _CTL_FLOAT, _CTL_JSON, _CTL_ARRAY, _coerce_json, _extract_ctl_flags, _parse_json_array, _parse_ctl_args, _wait_ctl_completion, _run_ctl)
from core._cli.describe import (describe_payload)
from core._cli.engine import (_run_with_logging, _run_cli_admitted, _run_cli_profiled)
from core._cli.fusion import (_transparent_region, _fuse_stack, _fuse_stack_admitted, _map_frames, _fuse_stack_admitted_body, _depth_order_paths, _inspect_grouped_cli, _fuse_grouped, _method_weights)
from core._cli.gui import (_spawn_detached, _run_gui)
from core._cli.inputs import (_stack_frame_count, _load_standard_stack, _COMPANION_JPEG_EXTS, _cli_raw_develop_settings, _filter_companion_jpegs, _list_folder_images, _folder_stack_paths, _filter_stack_paths, folder_args_mask_conflict, _sensor_mask, _validate_sensor_sources, _exposure_reference_index, _resolve_stack, _validate_native_paths)
from core._cli.loading import (_load_images, _load_images_admitted, _set_stack_colors, _load_native_stack, _load_and_fuse_still)
from core._cli.outputs import (_depth_out_path, _validate_alignment_report_path, _replace_text_file, _write_alignment_report, _save_depth, _extra_out_path, _background_outputs, _background_out_paths, _result_outputs, _profile_destination, _run_outputs, _first_duplicate, _input_key_sets, _admitted_input_keys, _single_inputs, _first_input_overlap, _output_over_inputs, _batch_inputs, _folder_run_args)
from core._cli.parser import (_parse_sharpen_strength, _help_spec, _PARSER_OPTIONS, _POST_VIDEO_OPTIONS, _add_options, build_parser)
from core._cli.review import (_suggest_duplicates)
from core._cli.runner import (_cli_performance_report, _OVERRIDE_KEYS, _usage_fail, _validate_cli_run_args, _load_batch_config, _validate_native_cli, _make_summary_emitter, _run_cli_parsed)
from core._cli.save import (_save_native, _write_stack_outputs, _save_background_extras, _save)
from core._cli.subcommands import (_run_retouch_command, _run_recipe_command)
from core._cli.video import (_validate_video_input, _video_directory, _validate_video_args, _require_video_encoder, _save_stack_video)

_log = get_logger(__name__)

_machine_stream = None


def print_error(args, error, *, source=None) -> None:
    print(format_error(args, error, source=source), file=sys.stderr)


class _StderrProxy:
    encoding = "utf-8"

    def write(self, text):
        return sys.stderr.write(text)

    def flush(self):
        sys.stderr.flush()

    def isatty(self):
        return False


def _say(*args, **kwargs):
    """Human-readable progress.

    With --json-progress stdout is already redirected to stderr, so the
    machine stream keeps stdout to itself; forcing stderr here broke plain
    stdout pipelines (dry-run reports).
    """
    print(*args, **kwargs)


def _ensure_utf8_stdio() -> None:
    """Keep non-ASCII stack paths from aborting progress output.

    Windows keeps the locale code page (cp1252 on some hosts) when stdout or
    stderr is redirected to a file or pipe. A Chinese folder name then raised
    UnicodeEncodeError inside ``print`` and killed a fusion that had already
    been requested. Consoles already use UTF-8; only redirected streams are
    reconfigured, and replacement keeps a broken pipe from hiding the result.
    """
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


def run_cli(argv: List[str]) -> int:
    _ensure_utf8_stdio()
    if argv:
        head = argv[0]
        if head in ("version", "--version", "-V"):
            print(app_display_version())
            return EXIT_OK
        if head in ("describe", "--describe"):
            print(json.dumps(describe_payload(), ensure_ascii=False))
            return EXIT_OK
        if head == "gui":
            return _run_gui(argv[1:])
        if head == "ctl":
            return _run_ctl(argv[1:])
        if head == "recipe":
            return _run_recipe_command(argv[1:])
        if head == "retouch":
            return _run_retouch_command(argv[1:])
    global _machine_stream
    redirected = "--json-progress" in argv or "--suggest-duplicates" in argv
    if redirected:
        _machine_stream = sys.stdout
        sys.stdout = _StderrProxy()
    setup_logging()
    log_session_start()
    try:
        return _run_with_logging(argv)
    finally:
        try:
            _flush_telemetry()
        except Exception as exc:
            _log.debug("CLI telemetry flush skipped (%s)", type(exc).__name__)
        if redirected:
            sys.stdout = _machine_stream
            _machine_stream = None


def main() -> None:
    """Console-script entry point (pip-installed ``openfocus`` command)."""
    from utils.diagnostics import install_exception_hooks
    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    sys.exit(run_cli(sys.argv[1:]))
