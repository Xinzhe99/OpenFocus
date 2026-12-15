"""`openfocus describe`: auto-generated machine-readable capabilities and CLI schemas."""
from __future__ import annotations

import argparse
import json
from typing import Any, List, Optional

from constants import ALIGN_DEFAULT, CLI_SUBCOMMANDS, app_display_version
from core.algorithms import FUSION_DEFAULT, fusion_algorithms, registration_algorithms
from core.cli_i18n import LANGUAGE_OPTION
from core._cli.runtime import ERROR_SCHEMA_ID, EXIT_OK, EXIT_USAGE, emit_json_error, facade
from core._cli.spec import (
    build_batch_parser, build_fuse_parser, build_parser, build_video_parser, parser_option_schema,
)
from utils.logging_setup import get_logger

_log = get_logger(__name__)


def _subcommand_schema(name: str) -> dict[str, Any]:
    from core._cli.ctl import build_ctl_parser, build_gui_parser
    from core._cli.inspect import build_doctor_parser, build_inspect_parser
    from core._cli.preview import build_preview_parser

    builders = {
        "fuse": (build_fuse_parser, FUSION_DEFAULT, ALIGN_DEFAULT,
                 ["openfocus fuse ./stack", "openfocus fuse ./stack -m openfocus_a -r 1 -s 1 --json"]),
        "batch": (build_batch_parser, FUSION_DEFAULT, ALIGN_DEFAULT,
                  ["openfocus batch ./stackA ./stackB -d ./results --resume --json"]),
        "preview": (build_preview_parser, FUSION_DEFAULT, ALIGN_DEFAULT,
                    ["openfocus preview ./stack -m openfocus_a -r 1 -s 1 --json"]),
        "inspect": (build_inspect_parser, FUSION_DEFAULT, ALIGN_DEFAULT,
                    ["openfocus inspect ./stack --json"]),
        "video": (build_video_parser, None, "none",
                  ["openfocus video ./stack -o sweep.mp4 --fps 24 --json"]),
        "doctor": (build_doctor_parser, None, None, ["openfocus doctor --json"]),
        "ctl": (build_ctl_parser, None, None, ["openfocus ctl commands --pretty", "openfocus ctl ping"]),
        "gui": (build_gui_parser, None, None, ["openfocus gui --control"]),
    }
    if name in builders:
        builder, def_method, def_align, examples = builders[name]
        parser = builder()
        out: dict[str, Any] = {
            "summary": (parser.description or "").strip(),
            "options": parser_option_schema(parser),
            "examples": examples,
        }
        if def_method is not None:
            out["default_method"] = def_method
        if def_align is not None:
            out["default_align"] = def_align
        return out
    static_docs = {
        "describe": ("Print machine-readable capabilities, methods, and CLI schemas.",
                     ["openfocus describe", "openfocus describe fuse --pretty"]),
        "recipe": ("Capture or execute a portable processing recipe JSON file.",
                   ["openfocus recipe create recipe.json -i ./stack -o out.png",
                    "openfocus recipe run recipe.json --dry-run"]),
        "retouch": ("Headlessly replay a retouch checkpoint archive.",
                    ["openfocus retouch replay ckpt.json --base fused.tif --sources a.tif b.tif -o out.tif"]),
        "version": ("Print the installed OpenFocus display version.", ["openfocus version"]),
    }
    summary, examples = static_docs[name]
    return {"summary": summary, "options": [], "examples": examples}


def _native_capability() -> tuple[bool, int]:
    try:
        from core._native import load_native
        mod = load_native()
        if mod is None:
            return False, 0
        return True, sum(1 for name in dir(mod) if name.startswith("of_"))
    except Exception:
        _log.debug("native capability probe failed", exc_info=True)
        return False, 0


def describe_payload(subcommand: Optional[str] = None) -> dict[str, Any]:
    """Machine-readable capabilities for agents, derived directly from registries and parsers."""
    from importlib.util import find_spec
    from core.control.protocol import COMMANDS, SCHEMA as CONTROL_SCHEMA

    all_subs = sorted(CLI_SUBCOMMANDS)
    if subcommand is not None:
        if subcommand not in CLI_SUBCOMMANDS:
            raise ValueError(f"Unknown subcommand '{subcommand}'; expected one of {', '.join(all_subs)}")
        return {
            "schema": "openfocus/describe/1",
            "version": app_display_version(),
            "subcommand": subcommand,
            **_subcommand_schema(subcommand),
        }

    methods = [{
        "id": s.id, "label": s.display_name, "category": s.category,
        "experimental": s.experimental, "legacy": s.legacy, "neural": s.neural,
        "order_sensitive": s.order_sensitive, "depth_map": s.depth is not None,
        "supports_live_preview": s.supports_live_preview, "weights": s.weights,
        "parameters": [{"key": p.key, "default": p.default, "minimum": p.minimum, "maximum": p.maximum,
                        "step": p.step, "decimals": p.decimals, "choices": list(p.choices)}
                       for p in s.parameters],
    } for s in fusion_algorithms()]
    capabilities: dict[str, Any] = {name: find_spec(pkg) is not None for name, pkg in (
        ("torch", "torch"), ("heic", "pillow_heif"), ("raw", "rawpy"), ("dtcwt", "dtcwt"),
        ("onnxruntime", "onnxruntime"), ("pyqt", "PyQt6"))}
    native_ok, native_syms = _native_capability()
    capabilities["native_cpp"] = native_ok
    capabilities["native_symbols"] = native_syms
    try:
        from utils.platform_utils import has_compute_gpu
        capabilities["gpu"] = bool(has_compute_gpu())
    except Exception:
        _log.debug("GPU capability probe failed", exc_info=True)
        capabilities["gpu"] = None

    subcommand_schemas = {name: _subcommand_schema(name) for name in all_subs}
    return {
        "schema": "openfocus/describe/1",
        "version": app_display_version(),
        "exit_codes": {"0": "ok", "1": "processing_error", "2": "usage_error"},
        "error_schema": ERROR_SCHEMA_ID,
        "capabilities": capabilities,
        "methods": methods,
        "registrations": [spec.id for spec in registration_algorithms()],
        "control": {"schema": CONTROL_SCHEMA, "commands": list(COMMANDS)},
        "cli": {
            "default_method": FUSION_DEFAULT,
            "default_subcommand_align": ALIGN_DEFAULT,
            "legacy_flat_align": "none",
            "experimental_opt_in": "--experimental",
            "legacy_opt_in": "--legacy",
            "batch": ["--output-dir", "--resume", "--config"],
            "machine": ["--json", "--json-progress", "--alignment-report", "--dry-run"],
            "review": ["--suggest-duplicates"],
            "grouped": ["--group-size", "--group-overlap"],
            "cleanup": ["--defect-mask-path", "--sensor-denoise"],
            "export": ["--scale-bar", "--scale-um", "--depth-map", "--depth-colormap",
                       "--sharpen-output", "--sharpen-strength", "--native-raw",
                       "--native-batch-format", "--watermark", "--watermark-opacity",
                       "--watermark-size", "--watermark-color", "--watermark-angle",
                       "--watermark-density", "--watermark-copyright", "--watermark-font",
                       "--video-out", "--video-source", "--video-fps", "--video-codec",
                       "--video-quality", "--video-resolution", "--video-playback"],
            "background": ["--auto-background", "--background-mode", "--keep-soft-parts",
                           "--save-stacked", "--missing-data-map"],
            "order": ["--sort", "--frame-order"],
            "parameters": ["--radius", "--smoothing", "--feather", "--kernel", "--ai-mode",
                           "--align-shift-limit", "--param", "--align-param"],
            "subcommands": all_subs,
            "subcommand_schemas": subcommand_schemas,
            "options": sorted(option for action in build_parser()._actions
                              if action.help != argparse.SUPPRESS
                              for option in action.option_strings
                              if option.startswith("--") and option != LANGUAGE_OPTION),
            "control": ["gui", "ctl <command>", "ctl commands", "describe [subcommand]", "doctor", "version"],
        },
    }


def _run_describe_command(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="openfocus describe",
        description="Print machine-readable OpenFocus capabilities, methods, and CLI schemas as JSON.",
    )
    parser.add_argument("subcommand", nargs="?", default=None,
                        help="Optional subcommand name to inspect in isolation")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
    try:
        payload = describe_payload(args.subcommand)
    except ValueError as exc:
        emit_json_error(str(exc), exit_code=EXIT_USAGE, command="describe", pretty=args.pretty)
        return EXIT_USAGE
    facade()._say(json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None))
    return EXIT_OK
