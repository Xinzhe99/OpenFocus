"""Single source of truth for OpenFocus CLI options, subcommands, and parsers."""
from __future__ import annotations

import argparse
from typing import Any, Iterable, Sequence

from constants import ALIGN_DEFAULT, LANGUAGE_PACK_ORDER, TILE_BLOCK_SIZE, TILE_OVERLAP, RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import FUSION_DEFAULT, STACK_CROP_ALIGNMENTS, fusion_algorithms, registration_algorithms
from core.cli_i18n import CliArgumentParser, LANGUAGE_OPTION, text
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH, validate_sharpen_strength


def _parse_sharpen_strength(value, language="en"):
    try:
        return validate_sharpen_strength(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            text("sharpen_strength", language, maximum=MAX_SHARPEN_STRENGTH)) from exc


def _help_spec(key: str):
    return ("_i18n", key)


class JsonAwareArgumentParser(CliArgumentParser):
    """ArgumentParser that emits openfocus/error/1 JSON on usage errors when json_errors=True."""

    def __init__(self, language: str = "en", *, command_name: str | None = None,
                 json_errors: bool = False, **kwargs):
        super().__init__(language, **kwargs)
        self._command_name = command_name
        self._json_errors = json_errors

    def error(self, message: str):
        if self._json_errors:
            from core._cli.runtime import EXIT_USAGE, emit_json_error
            emit_json_error(message, exit_code=EXIT_USAGE, command=self._command_name)
            self.exit(EXIT_USAGE)
        super().error(message)


# Declarative option groups (single source of truth for flat CLI, fuse, batch,
# video, batch --config OVERRIDE_KEYS, and `openfocus describe`)

_FUSION_OPTIONS = (
    (("--method", "-m"), {"default": FUSION_DEFAULT, "choices": "_methods",
                          "help": f"Fusion method (default: {FUSION_DEFAULT}); use `openfocus describe` for details"}),
    (("--align", "-a"), {"default": "_align_default", "choices": "_align",
                         "help": "Registration applied before fusion; openfocus = fast bounded similarity search"}),
    (("--radius", "-r"), {"type": int, "default": None, "metavar": "PX",
                          "help": "Focus radius for OpenFocus A/B (1–50; default: 8)"}),
    (("--smoothing", "-s"), {"type": float, "default": None, "metavar": "LEVEL",
                             "help": "Smoothing level for OpenFocus A (1–8), B (1–34), or C (1–14) (default: 4)"}),
    (("--feather",), {"type": int, "default": None, "metavar": "PX",
                      "help": "Transition feather for OpenFocus B (0–10; default: 3)"}),
    (("--kernel", "-k"), {"type": int, "default": None,
                          "help": "Odd kernel size for Guided Filter / GFG-FGF / DCT; use --radius/-r for OpenFocus A/B"}),
    (("--ai-mode",), {"default": None, "choices": ["soft", "hard"], "metavar": "{soft,hard}",
                      "help": "AI fusion output: 'soft' blends probabilities (default); 'hard' picks best frame per pixel"}),
    (("--param",), {"action": "append", "default": [], "metavar": "KEY=JSON_VALUE", "help": _help_spec("param_help")}),
    (("--align-param",), {"action": "append", "default": [], "metavar": "KEY=JSON_VALUE", "help": _help_spec("align_param_help")}),
    (("--align-shift-limit",), {"type": float, "default": None, "metavar": "RATIO",
                                "help": "openfocus alignment only: translation search limit as frame fraction (default 0.03)"}),
    (("--experimental",), {"action": "store_true",
                           "help": "Allow experimental fusion methods (also accepts legacy methods for compatibility)"}),
    (("--legacy",), {"action": "store_true",
                     "help": "Allow superseded legacy fusion methods when their dependencies are installed"}),
)

_PIPELINE_OPTIONS = (
    (("--exposure-match",), {"dest": "exposure_match", "action": argparse.BooleanOptionalAction, "default": True,
                             "help": "Match exposure to the first processed frame before fusion and tiling (default: on)"}),
    (("--exposure-reference-frame",), {"type": int, "metavar": "N",
                                       "help": "Use input frame N for exposure matching (1-based, before --sort)"}),
    (("--exposure-match-rgb",), {"action": "store_true",
                                 "help": "Use separate RGB gains when exposure matching is enabled"}),
    (("--base-frame",), {"default": "none", "choices": ["none", "last", "first"],
                         "help": "Optional post-fusion base correction (default: none)"}),
    (("--sort",), {"default": "asc", "choices": ["asc", "desc", "off"],
                   "help": "Frame order for OpenFocus A/B/C: asc (default), desc, or off"}),
    (("--frame-order",), {"default": "auto", "choices": ["auto", "name"],
                          "help": "Folder frame ordering: auto (EXIF focus steps when present) or name"}),
    (("--auto-defect-repair",), {"action": "store_true",
                                 "help": "Repair persistent isolated hot/dead pixels before registration"}),
    (("--dust-map",), {"default": None, "metavar": "WHITE", "help": argparse.SUPPRESS}),
    (("--defect-mask-path",), {"default": None, "metavar": "MASK",
                               "help": "Sensor-coordinate defect mask repaired before registration"}),
    (("--sensor-denoise",), {"action": "store_true",
                             "help": "Apply conservative sensor denoising to the fused output frame"}),
    (("--sharpen-output",), {"action": "store_true",
                             "help": "Apply unsharp masking to the fused output (off by default)"}),
    (("--sharpen-strength",), {"type": "_sharpen", "default": DEFAULT_SHARPEN_STRENGTH, "metavar": "PERCENT",
                               "help": f"Output sharpening strength (0–{MAX_SHARPEN_STRENGTH} percent, default: %(default)s)"}),
)

_EXPORT_OPTIONS = (
    (("--depth-map", "-D"), {"dest": "depth_map", "nargs": "?", "const": True, "default": None,
                             "help": "Also save a colorized focus-depth map (optional path; default <output>_depth.png)"}),
    (("--depth-colormap",), {"default": "turbo", "help": "Colormap for --depth-map (default: turbo)"}),
    (("--auto-background",), {"nargs": "?", "const": "auto", "default": None, "choices": ["auto", "soft", "sharp"], "metavar": "PRESET",
                              "help": "Replace stacked background with an aligned frame (auto|soft|sharp)"}),
    (("--background-mode",), {"default": "clean", "choices": ["clean", "faithful"],
                              "help": "Auto background edge mode: clean (default) or faithful"}),
    (("--keep-soft-parts",), {"action": "store_true",
                              "help": "Auto background: keep soft objects attached to the subject"}),
    (("--save-stacked",), {"nargs": "?", "const": True, "default": None, "metavar": "PATH",
                           "help": "With --auto-background, also save pre-replacement stacked output"}),
    (("--missing-data-map",), {"nargs": "?", "const": True, "default": None, "metavar": "PATH",
                               "help": "With --auto-background, also save missing-data diagnostic PNGs"}),
    (("--scale-bar",), {"action": "store_true",
                        "help": "Draw calibrated scale bar (from TIFF/DNG metadata or --scale-um)"}),
    (("--scale-um",), {"type": float, "default": None,
                       "help": "Pixel size in um/px, overriding metadata (implies --scale-bar)"}),
    (("--watermark",), {"default": None, "metavar": "TEXT",
                        "help": "Burn a visible tiled text watermark onto exported still images and video"}),
    (("--watermark-opacity",), {"type": float, "default": None, "help": "Watermark opacity (0.05–0.90)"}),
    (("--watermark-size",), {"type": float, "default": None, "help": "Watermark size as %% of short edge (1.0–12.0)"}),
    (("--watermark-color",), {"choices": ["white", "black"], "default": None, "help": "Watermark color (white|black)"}),
    (("--watermark-angle",), {"type": float, "default": None, "help": "Watermark angle (-60 to 60 deg)"}),
    (("--watermark-density",), {"choices": ["sparse", "standard", "dense"], "default": None, "help": "Watermark density"}),
    (("--watermark-copyright",), {"nargs": "?", "const": "prefix", "default": None, "choices": ["prefix", "suffix"],
                                  "help": "Prepend or append copyright symbol to watermark"}),
    (("--watermark-font",), {"default": None, "metavar": "FAMILY", "help": "Watermark font family"}),
)

_RAW_OPTIONS = (
    (("--native-raw",), {"action": "store_true",
                         "help": "Fuse compatible RAW files in camera-linear space; export DNG, 16-bit TIFF or PNG"}),
    (("--native-batch-format",), {"choices": ["dng", "tiff", "png"], "default": None,
                                  "help": "Native RAW batch output format (default: dng; requires --native-raw and --output-dir)"}),
    (("--prefer-raw",), {"action": "store_true",
                         "help": "Skip companion JPEGs in folders when a matching RAW stem exists"}),
    (("--raw-wb",), {"choices": ["camera", "auto", "daylight", "custom"], "default": None, "help": "RAW white balance override"}),
    (("--raw-exposure",), {"type": float, "default": None, "metavar": "EV", "help": "RAW exposure override (-2.0 to +2.0 EV)"}),
    (("--raw-demosaic",), {"choices": ["ahd", "dcb", "vng", "ppg", "linear"], "default": None, "help": "RAW demosaic override"}),
    (("--raw-highlights",), {"choices": ["clip", "unclip", "blend", "rebuild"], "default": None, "help": "RAW highlight mode override"}),
    (("--raw-color-space",), {"choices": ["srgb", "adobe", "prophoto", "wide"], "default": None, "help": "RAW output color space override"}),
)

_PERF_OPTIONS = (
    (("--threads", "-t"), {"type": int, "default": 0, "help": "Worker thread cap (0 = automatic)"}),
    (("--cpu",), {"action": "store_true", "help": "Disable GPU acceleration for registration and fusion"}),
    (("--resource-preference",), {"default": RESOURCE_PREFERENCE_DEFAULT, "choices": ["balanced", "responsive", "maximum"],
                                  "help": f"Resource scheduling preference (default: {RESOURCE_PREFERENCE_DEFAULT})"}),
    (("--batch-size",), {"type": int, "default": 2, "help": "AI tile batch size (default: 2)"}),
    (("--downscale",), {"type": int, "default": None, "help": "Registration feature-detection downscale width"}),
    (("--tile-size",), {"type": int, "default": None, "help": f"Tile block size (default: {TILE_BLOCK_SIZE})"}),
    (("--tile-enabled",), {"action": argparse.BooleanOptionalAction, "default": True,
                           "help": "Enable tiled fusion when needed (default: on)"}),
    (("--tile-overlap",), {"type": int, "default": None, "help": f"Tile overlap in pixels (default: {TILE_OVERLAP})"}),
    (("--tile-threshold",), {"type": int, "default": None, "help": "Minimum image edge for tiling (default: auto)"}),
    (("--group-size",), {"type": int, "default": 0, "metavar": "FRAMES",
                         "help": "Fuse a folder in overlapping groups of at most FRAMES (0 disables; min 2)"}),
    (("--group-overlap",), {"type": int, "default": 0, "metavar": "FRAMES",
                            "help": "Frames shared by consecutive groups (default: 0)"}),
    (("--temp-dir",), {"default": None, "metavar": "DIR", "help": "Explicit writable temporary scratch directory"}),
)

_MACHINE_OPTIONS = (
    (("--dry-run",), {"action": "store_true", "help": "Validate inputs and print the plan without fusing"}),
    (("--resume",), {"action": "store_true", "help": "Batch mode: skip folders whose requested results already exist"}),
    (("--json",), {"nargs": "?", "const": "-", "default": None, "metavar": "FILE",
                   "help": "Write machine-readable JSON summary (omit FILE or pass '-' for stdout)"}),
    (("--json-progress",), {"action": "store_true", "help": "Stream NDJSON progress events to stdout"}),
    (("--alignment-report",), {"default": None, "metavar": "FILE", "help": "Write registration diagnostics JSON"}),
    (("--profile-performance",), {"nargs": "?", "const": True, "default": None, "metavar": "FILE",
                                  "help": "Time pipeline stages; embed in --json and optionally save to FILE"}),
    (("--log-level",), {"default": None, "type": str.upper, "metavar": "LEVEL",
                        "choices": ("DEBUG", "INFO", "WARNING", "ERROR"),
                        "help": "Log detail level (debug, info, warning, error)"}),
    (("--config",), {"default": None, "metavar": "FILE",
                     "help": "Batch mode: JSON file with per-folder parameter overrides"}),
)

_PARSER_OPTIONS = (
    ((LANGUAGE_OPTION,), {"choices": LANGUAGE_PACK_ORDER, "metavar": "LANG", "default": "en",
                          "help": ("_i18n", "language_help", {"codes": ", ".join(LANGUAGE_PACK_ORDER)})}),
    (("--input", "-i"), {"nargs": "+", "required": True, "help": _help_spec("input_help")}),
    (("--suggest-duplicates",), {"action": "store_true",
                                 "help": "Report JSON suggestions for adjacent duplicate files in input order"}),
    (("--output", "-o"), {"default": None, "help": _help_spec("output_help")}),
    (("--output-dir", "-d"), {"default": None, "help": _help_spec("output_dir_help")}),
)

# Batch --config per-folder override allowlist (derived from the single source of truth).
OVERRIDE_KEYS = frozenset({
    "method", "align", "kernel", "radius", "smoothing", "feather", "ai_mode",
    "base_frame", "sort", "frame_order", "exposure_match", "exposure_match_rgb",
    "auto_defect_repair", "exposure_reference_frame", "sharpen_output", "sharpen_strength",
    "cpu", "threads", "batch_size", "downscale", "tile_size", "tile_overlap",
    "align_shift_limit", "resource_preference", "fusion_parameters", "registration_parameters",
    "auto_background", "background_mode", "keep_soft_parts",
    "watermark", "watermark_opacity", "watermark_size", "watermark_color",
    "watermark_angle", "watermark_density", "watermark_copyright", "watermark_font",
    "prefer_raw", "raw_wb", "raw_exposure", "raw_demosaic", "raw_highlights", "raw_color_space",
})


def _video_option_specs():
    from core._video_constants import PLAYBACK_MODES, QUALITY_PRESETS, RESOLUTION_ORDER, VIDEO_FORMAT_ORDER
    return (
        (("--video-out",), {"metavar": "PATH", "help": ("_i18n", "video_help", {"formats": ", ".join(VIDEO_FORMAT_ORDER)})}),
        (("--video-source",), {"choices": ("original", "rendered"), "help": _help_spec("video_source_help")}),
        (("--video-fps",), {"type": float, "metavar": "FPS", "help": _help_spec("video_fps_help")}),
        (("--video-codec",), {"metavar": "CODEC", "help": _help_spec("video_codec_help")}),
        (("--video-quality",), {"choices": QUALITY_PRESETS, "help": _help_spec("video_quality_help")}),
        (("--video-resolution",), {"choices": RESOLUTION_ORDER, "help": _help_spec("video_resolution_help")}),
        (("--video-max-edge",), {"type": int, "metavar": "PX", "help": "Custom maximum long edge in pixels (0 keeps original size)"}),
        (("--video-playback",), {"choices": PLAYBACK_MODES, "help": _help_spec("video_playback_help")}),
    )


def _add_options(target, specs: Iterable, label, language: str, *,
                 align_default: str = "none", exclude: Sequence[str] = ()) -> None:
    excluded = set(exclude)
    for flags, spec in specs:
        if any(flag in excluded for flag in flags):
            continue
        kwargs = dict(spec)
        help_spec = kwargs.get("help")
        if isinstance(help_spec, tuple):
            kwargs["help"] = label(help_spec[1], **(help_spec[2] if len(help_spec) > 2 else {}))
        if kwargs.get("type") == "_sharpen":
            kwargs["type"] = lambda value: _parse_sharpen_strength(value, language)
        if kwargs.get("choices") == "_methods":
            kwargs["choices"] = [s.id for s in fusion_algorithms()]
        elif kwargs.get("choices") == "_align":
            kwargs["choices"] = [s.id for s in registration_algorithms()]
        elif kwargs.get("choices") == "_video_align":
            kwargs["choices"] = [s.id for s in registration_algorithms()] + list(STACK_CROP_ALIGNMENTS)
        if kwargs.get("default") == "_align_default":
            kwargs["default"] = align_default
        target.add_argument(*flags, **kwargs)


_SUBCOMMAND_SUMMARY_TEXT = (
    "subcommands:\n"
    "  openfocus fuse <input...> [-o out.png]    Align & fuse one stack (default: --align openfocus)\n"
    "  openfocus batch <dirs...> -d <out_dir>    Batch-fuse folders or videos\n"
    "  openfocus preview <input...> [-o out.jpg] Fast proxy preview for rapid parameter tuning\n"
    "  openfocus inspect <input...> [--json]     Inspect stack metadata, RAM estimate and recommendations\n"
    "  openfocus video <input...> -o sweep.mp4   Export a focus-sweep stack video\n"
    "  openfocus doctor [--json]                 Check native C++17 kernels, GPU, codecs and memory\n"
    "  openfocus describe [subcommand]           Machine-readable capabilities and parameter schemas\n"
    "  openfocus ctl <command> | commands        Drive a running desktop GUI session\n"
    "  openfocus gui [paths...]                  Launch the desktop application\n"
    "  openfocus recipe create|run <file>        Save or replay a portable processing recipe\n"
    "  openfocus retouch replay <checkpoint>     Replay a retouch checkpoint headlessly\n"
    "  openfocus version                         Print the OpenFocus version\n"
)


def build_parser(language: str = "en", *, json_errors: bool = False) -> argparse.ArgumentParser:
    """Build the backward-compatible root parser with categorized groups and subcommand menu."""
    def label(key, **fields):
        return text(key, language, **fields)

    parser = JsonAwareArgumentParser(
        language,
        json_errors=json_errors,
        prog="OpenFocus",
        description=label("description"),
        epilog=(
            _SUBCOMMAND_SUMMARY_TEXT + "\n"
            + label("examples") + "\n"
            "  openfocus fuse ./stack -m openfocus_a -r 1 -s 1\n"
            "  openfocus preview ./stack -m openfocus_b -r 8 -s 4 --json\n"
            "  openfocus inspect ./stack --json\n"
            "  openfocus batch ./stackA ./stackB -d ./results --resume\n"
            "  openfocus --input ./stack --output ./result/fused.png\n"
            "  openfocus --input ./stack --output ./result/fused.png --method openfocus_c --align ecc --threads 8\n"
            "  openfocus --input ./stackA ./stackB --output-dir ./results --legacy -m stackmffv3\n"
            "  openfocus --input img1.jpg img2.jpg img3.jpg --output fused.png --method openfocus_a\n"
            "  openfocus --input ./stack --output fused.tif --align ecc --auto-background\n"
            "  openfocus --input ./stack --video-out sweep.mp4 --video-fps 24\n"
            "  openfocus --input ./stack --align ecc --video-out aligned.mp4 --video-source rendered\n"
            "  openfocus --input ./stack --output fused.png --video-out sweep.mp4 --watermark 'My stack'\n"
            "\n" + label("video_notes") + "\n\n"
            + label("transparent_notes") + "\n\n"
            + label("telemetry_notes") + "\n"
        ),
    )
    _add_options(parser, _PARSER_OPTIONS, label, language)
    for title, specs in (
        (label("video_group"), _video_option_specs()),
        ("fusion and alignment", _FUSION_OPTIONS),
        ("pipeline and sensor cleanup", _PIPELINE_OPTIONS),
        ("export, depth map and background", _EXPORT_OPTIONS),
        ("RAW develop", _RAW_OPTIONS),
        ("performance and resources", _PERF_OPTIONS),
        ("automation and diagnostics", _MACHINE_OPTIONS),
    ):
        grp = parser.add_argument_group(title)
        _add_options(grp, specs, label, language, align_default="none")
    return parser


def base_namespace(language: str = "en") -> argparse.Namespace:
    """Canonical default execution Namespace derived from the root option tables."""
    parser = build_parser(language)
    defaults = {a.dest: a.default for a in parser._actions if a.dest != argparse.SUPPRESS}
    defaults["input"] = []
    return argparse.Namespace(**defaults)


def build_fuse_parser(language: str = "en", *, json_errors: bool = False) -> argparse.ArgumentParser:
    def label(key, **fields):
        return text(key, language, **fields)

    parser = JsonAwareArgumentParser(
        language, command_name="fuse", json_errors=json_errors,
        prog="openfocus fuse",
        description="Align and fuse one focus stack (folder, image files, or video).",
        epilog=(
            "examples:\n"
            "  openfocus fuse ./stack\n"
            "  openfocus fuse ./stack -m openfocus_a -r 1 -s 1 -o fused.tif\n"
            "  openfocus fuse ./stack -m openfocus_b --json\n"
        ),
    )
    parser.add_argument("inputs", nargs="*", metavar="INPUT", help="Stack folder, video file, or image files")
    parser.add_argument("-i", "--input", dest="flagged_input", nargs="+", default=None,
                        help="Explicit input path(s) (alternative to positional INPUT)")
    parser.add_argument("-o", "--output", default=None,
                        help="Output path (optional: defaults to <date>_<time>_<method>[_<params>].png)")
    for title, specs, excl in (
        ("fusion and alignment", _FUSION_OPTIONS, ()),
        ("pipeline and sensor cleanup", _PIPELINE_OPTIONS, ()),
        ("export, depth map and background", _EXPORT_OPTIONS, ()),
        ("RAW develop", _RAW_OPTIONS, ("--native-batch-format",)),
        ("performance and resources", _PERF_OPTIONS, ()),
        ("automation and diagnostics", _MACHINE_OPTIONS, ("--resume", "--config")),
    ):
        grp = parser.add_argument_group(title)
        _add_options(grp, specs, label, language, align_default=ALIGN_DEFAULT, exclude=excl)
    return parser


def build_batch_parser(language: str = "en", *, json_errors: bool = False) -> argparse.ArgumentParser:
    def label(key, **fields):
        return text(key, language, **fields)

    parser = JsonAwareArgumentParser(
        language, command_name="batch", json_errors=json_errors,
        prog="openfocus batch",
        description="Batch-fuse multiple stack folders or videos into an output directory.",
        epilog=(
            "examples:\n"
            "  openfocus batch ./stackA ./stackB -d ./results\n"
            "  openfocus batch ./stackA ./stackB -d ./out -m openfocus_a -r 8 -s 4 --resume --json\n"
        ),
    )
    parser.add_argument("inputs", nargs="*", metavar="FOLDER_OR_VIDEO", help="Stack folders or videos to fuse")
    parser.add_argument("-i", "--input", dest="flagged_input", nargs="+", default=None)
    parser.add_argument("-d", "--output-dir", required=True, metavar="DIR",
                        help="Destination directory for fused outputs")
    for title, specs, excl in (
        ("fusion and alignment", _FUSION_OPTIONS, ()),
        ("pipeline and sensor cleanup", _PIPELINE_OPTIONS, ()),
        ("export, depth map and background", _EXPORT_OPTIONS, ()),
        ("RAW develop", _RAW_OPTIONS, ()),
        ("performance and resources", _PERF_OPTIONS, ("--group-size", "--group-overlap")),
        ("automation and diagnostics", _MACHINE_OPTIONS, ("--alignment-report", "--profile-performance")),
    ):
        grp = parser.add_argument_group(title)
        _add_options(grp, specs, label, language, align_default=ALIGN_DEFAULT, exclude=excl)
    return parser


def build_video_parser(language: str = "en", *, json_errors: bool = False) -> argparse.ArgumentParser:
    def label(key, **fields):
        return text(key, language, **fields)

    parser = JsonAwareArgumentParser(
        language, command_name="video", json_errors=json_errors,
        prog="openfocus video",
        description="Export a focus-sweep MP4/WebM/GIF stack video.",
        epilog=(
            "examples:\n"
            "  openfocus video ./stack -o sweep.mp4 --fps 24\n"
            "  openfocus video ./stack -o aligned.mp4 --align openfocus --source rendered --json\n"
        ),
    )
    parser.add_argument("inputs", nargs="*", metavar="INPUT", help="Stack folder or image files")
    parser.add_argument("-i", "--input", dest="flagged_input", nargs="+", default=None)
    parser.add_argument("-o", "--output", dest="video_out", required=True,
                        help="Output video path (.mp4, .webm, .gif)")
    video_grp = parser.add_argument_group("video options")
    for flags, spec in _video_option_specs():
        if "--video-out" in flags:
            continue
        short_flag = "--" + flags[0].removeprefix("--video-")
        dest = flags[0][2:].replace("-", "_")
        video_grp.add_argument(short_flag, *flags, dest=dest, **dict(spec))
    misc = parser.add_argument_group("alignment, watermark and automation")
    video_align = (
        (("--align", "-a"), {"default": "_align_default", "choices": "_video_align",
                             "help": "Registration or frame-matching mode before rendered video export (supports align_crop and center_crop for mixed sizes)"}),
    )
    _add_options(misc, (
        *video_align,
        *(o for o in _PIPELINE_OPTIONS if "--frame-order" in o[0]),
        *(o for o in _EXPORT_OPTIONS if o[0][0].startswith("--watermark")),
        *(o for o in _PERF_OPTIONS if any(f in ("--threads", "--cpu", "--temp-dir") for f in o[0])),
        *(o for o in _MACHINE_OPTIONS if any(f in ("--dry-run", "--json", "--json-progress", "--log-level") for f in o[0])),
    ), label, language, align_default="none")
    return parser


def parser_option_schema(parser: argparse.ArgumentParser) -> list[dict[str, Any]]:
    """Extract clean machine-readable option metadata directly from an ArgumentParser."""
    items: list[dict[str, Any]] = []
    for action in parser._actions:
        if action.help == argparse.SUPPRESS or not action.option_strings:
            continue
        if any(flag in ("-h", "--help", LANGUAGE_OPTION) for flag in action.option_strings):
            continue
        entry: dict[str, Any] = {
            "flags": list(action.option_strings),
            "dest": action.dest,
            "required": bool(action.required),
        }
        if action.default is not None and action.default is not argparse.SUPPRESS:
            entry["default"] = action.default
        if action.choices is not None:
            entry["choices"] = list(action.choices)
        if action.help:
            entry["help"] = str(action.help)
        items.append(entry)
    return items
