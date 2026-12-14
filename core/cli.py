"""Headless command-line interface for OpenFocus fusion.

Lets batch users and CI pipelines run registration + fusion without the GUI:

    openfocus --input ./stack_folder --output ./out.png --method openfocus_b
    openfocus --input ./stackA ./stackB --output-dir ./results   (batch)

Exit codes: 0 success, 1 processing error, 2 usage error.
"""
from contextlib import contextmanager, nullcontext
import argparse
import json
import math
import os
import subprocess
import sys
import time

# Must precede any numpy/torch import (lazy in the execution paths below): two
# OpenMP runtimes (MKL through numpy, torch's libiomp5md.dll) otherwise abort the
# process with "OMP: Error #15 ... already initialized" once ECC and the AI model
# run together. Same guard as main.py — the `openfocus` script enters here, not main.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from typing import List, Optional, Tuple

from utils import performance_profile
from utils.sorting import natural_sort_key
from utils.path_identity import file_identity, path_key
from utils.output_sharpen import (DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH,
                                  validate_sharpen_strength)

from core.algorithms import (FUSION_DEFAULT, fusion_algorithms, registration_algorithms, get_fusion,
                             get_registration, resolve_fusion_parameters,
                             resolve_registration_parameters, alignment_steps)
from core.cli_i18n import CliArgumentParser, LANGUAGE_OPTION, Message, format_error, selected_language, text
from constants import (CLI_SUBCOMMANDS, LANGUAGE_PACK_ORDER, TILE_BLOCK_SIZE, TILE_OVERLAP,
                       TILE_THRESHOLD, app_display_version)
from utils.logging_setup import (setup_logging, log_session_start, log_operation,
                                 log_action, get_logger, frame_details)

_log = get_logger(__name__)

VALID_METHODS = [spec.id for spec in fusion_algorithms()]
VALID_ALIGN = [spec.id for spec in registration_algorithms()]
VALID_FORMATS = [".png", ".jpg", ".webp", ".bmp", ".tif", ".tiff"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2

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


def _parse_sharpen_strength(value, language):
    try:
        return validate_sharpen_strength(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            text("sharpen_strength", language, maximum=MAX_SHARPEN_STRENGTH)) from exc


def _help_spec(key):
    return ("_i18n", key)


_PARSER_OPTIONS = (
    ((LANGUAGE_OPTION,), {"choices": LANGUAGE_PACK_ORDER, "metavar": "LANG", "default": "en",
                          "help": ("_i18n", "language_help", {"codes": ", ".join(LANGUAGE_PACK_ORDER)})}),
    (("--input", "-i"), {"nargs": "+", "required": True, "help": _help_spec("input_help")}),
    (("--suggest-duplicates",), {"action": "store_true",
                                 "help": "Report JSON suggestions for adjacent files in input order; reconsider suggestions if their reference is excluded"}),
    (("--output", "-o"), {"default": None, "help": _help_spec("output_help")}),
    (("--output-dir", "-d"), {"default": None, "help": _help_spec("output_dir_help")}),
)

_POST_VIDEO_OPTIONS = (
    (("--native-raw",), {"action": "store_true",
                         "help": "Fuse compatible RAW files in camera-linear space; export DNG, 16-bit TIFF or PNG"}),
    (("--native-batch-format",), {"choices": ["dng", "tiff", "png"], "default": None,
                                  "help": "Native RAW batch output format (default: dng; requires --native-raw and --output-dir)"}),
    (("--prefer-raw",), {"action": "store_true",
                         "help": "Skip companion JPEG files (.jpg/.jpeg/.jpe/.jfif) in input folders when a matching RAW stem exists (always active with --native-raw)"}),
    (("--raw-wb",), {"choices": ["camera", "auto", "daylight", "custom"], "default": None,
                     "help": "Camera RAW white balance mode override (camera, auto, daylight, custom)"}),
    (("--raw-exposure",), {"type": float, "default": None, "metavar": "EV",
                           "help": "Camera RAW exposure compensation override in stops (-2.0 to +2.0)"}),
    (("--raw-demosaic",), {"choices": ["ahd", "dcb", "vng", "ppg", "linear"], "default": None,
                           "help": "Camera RAW demosaic algorithm override (ahd, dcb, vng, ppg, linear)"}),
    (("--raw-highlights",), {"choices": ["clip", "unclip", "blend", "rebuild"], "default": None,
                             "help": "Camera RAW highlight handling override (clip, unclip, blend, rebuild)"}),
    (("--raw-color-space",), {"choices": ["srgb", "adobe", "prophoto", "wide"], "default": None,
                              "help": "Camera RAW output color space override (srgb, adobe, prophoto, wide)"}),
    (("--group-size",), {"type": int, "default": 0, "metavar": "FRAMES",
                         "help": "Fuse a folder in overlapping groups of at most FRAMES (0 disables; minimum 2). Approximate; each round uses group-local registration and exposure references, crops conservatively, and uses temporary disk space. Matching single-frame Pillow-readable inputs only; no RAW, alpha, multipage or depth maps."}),
    (("--group-overlap",), {"type": int, "default": 0, "metavar": "FRAMES",
                            "help": "Frames shared by consecutive groups (default 0; at most group size minus 2)."}),
    (("--method", "-m"), {"default": FUSION_DEFAULT, "choices": "_methods",
                          "help": f"Fusion method (default: {FUSION_DEFAULT}); use `openfocus describe` for available methods and their parameters"}),
    (("--experimental",), {"action": "store_true",
                           "help": "Allow experimental fusion methods (also accepts legacy methods for compatibility)"}),
    (("--legacy",), {"action": "store_true",
                     "help": "Allow superseded legacy fusion methods when their dependencies are installed"}),
    (("--align", "-a"), {"default": "none", "choices": "_align",
                         "help": "Registration applied before fusion (default: none); openfocus = fast bounded similarity search with auto-crop"}),
    (("--param",), {"action": "append", "default": [], "metavar": "KEY=JSON_VALUE", "help": _help_spec("param_help")}),
    (("--align-param",), {"action": "append", "default": [], "metavar": "KEY=JSON_VALUE", "help": _help_spec("align_param_help")}),
    (("--align-shift-limit",), {"type": float, "default": None, "metavar": "RATIO",
                                "help": "openfocus alignment only: translation search domain as a fraction of the frame size (default 0.03)"}),
    (("--base-frame",), {"default": "none", "choices": ["none", "last", "first"],
                         "help": "Optional post-fusion base correction: match the output's low frequencies to the last/first frame (default: none)."}),
    (("--exposure-match",), {"dest": "exposure_match", "action": argparse.BooleanOptionalAction, "default": True,
                             "help": "Match exposure to the first processed frame before fusion and tiling (default: on; --no-exposure-match disables it)."}),
    (("--exposure-reference-frame",), {"type": int, "metavar": "N",
                                       "help": "Use input frame N for exposure matching (1-based, before --sort). Requires exposure matching and an ungrouped stack."}),
    (("--exposure-match-rgb",), {"action": "store_true",
                                 "help": "Use separate RGB gains when exposure matching is enabled."}),
    (("--auto-defect-repair",), {"action": "store_true",
                                 "help": "Repair persistent isolated hot/dead pixels before registration (requires an ungrouped stack)."}),
    (("--sharpen-output",), {"action": "store_true",
                             "help": "Apply unsharp masking to the fused output (off by default)."}),
    (("--sharpen-strength",), {"type": "_sharpen", "default": DEFAULT_SHARPEN_STRENGTH, "metavar": "PERCENT",
                               "help": f"Output sharpening strength (0–{MAX_SHARPEN_STRENGTH} percent, default: %(default)s). Does not enable sharpening on its own."}),
    (("--sort",), {"default": "asc", "choices": ["asc", "desc", "off"],
                   "help": "Frame order for openfocus_a/b/c: 'asc' keeps file order (default), 'desc' reverses it, 'off' leaves it unchanged"}),
    (("--precision",), {"default": None, "choices": ["fast", "bit-exact"],
                        "help": "'bit-exact' is the default and keeps the legacy 0-LSB paths. 'fast' enables approximate shortcuts."}),
    (("--dust-map",), {"default": None, "metavar": "WHITE", "help": argparse.SUPPRESS}),
    (("--defect-mask-path",), {"default": None, "metavar": "MASK",
                               "help": "Sensor-coordinate defect mask; nonzero pixels are repaired before registration"}),
    (("--sensor-denoise",), {"action": "store_true",
                             "help": "Apply conservative sensor denoising to the fused output frame"}),
    (("--kernel", "-k"), {"type": int, "default": None,
                          "help": "Odd kernel size for methods with a kernel_size parameter; use --param radius=8 for OpenFocus A/B"}),
    (("--threads", "-t"), {"type": int, "default": 0,
                           "help": "Worker thread upper limit (0 = automatic; default: 0)"}),
    (("--resource-preference",), {"default": "balanced", "choices": ["balanced", "responsive", "maximum"],
                                  "help": "Resource scheduling preference (default: balanced)"}),
    (("--batch-size",), {"type": int, "default": 2, "help": "StackMFF-V3 tile batch size (default: 2)"}),
    (("--ai-mode",), {"default": None, "choices": ["soft", "hard"], "metavar": "{soft,hard}",
                      "help": "StackMFF-V3 output: 'soft' blends the frames by their predicted probabilities (default); 'hard' takes the most probable frame per pixel"}),
    (("--cpu",), {"action": "store_true", "help": "Disable GPU acceleration for ECC registration and fusion"}),
    (("--downscale",), {"type": int, "default": None, "help": "Registration feature-detection downscale width"}),
    (("--tile-size",), {"type": int, "default": None, "help": f"Requested tile block size for large images (default: {TILE_BLOCK_SIZE})"}),
    (("--tile-enabled",), {"action": argparse.BooleanOptionalAction, "default": True,
                           "help": "Enable tiled fusion when needed (default: on)"}),
    (("--tile-overlap",), {"type": int, "default": None, "help": f"Requested tile overlap in pixels (default: {TILE_OVERLAP})"}),
    (("--tile-threshold",), {"type": int, "default": None, "help": "Minimum image size for tiling (default: automatic)"}),
    (("--scale-bar",), {"action": "store_true",
                        "help": "Draw a scale bar on the output (calibration auto-detected from TIFF/DNG microscopy metadata, or --scale-um)"}),
    (("--scale-um",), {"type": float, "default": None,
                       "help": "Pixel size in um/px, overriding metadata (implies --scale-bar)"}),
    (("--watermark",), {"default": None, "metavar": "TEXT",
                        "help": "Burn a visible tiled text watermark onto exported still images and stack video (except native DNG)"}),
    (("--watermark-opacity",), {"type": float, "default": None,
                                "help": "Watermark opacity from 0.05 to 0.90 (default: 0.28; requires --watermark)"}),
    (("--watermark-size",), {"type": float, "default": None,
                             "help": "Watermark size as %% of short image side, 1.0 to 12.0 (default: 3.5; requires --watermark)"}),
    (("--watermark-color",), {"choices": ["white", "black"], "default": None,
                              "help": "Watermark text color (default: white; requires --watermark)"}),
    (("--watermark-angle",), {"type": float, "default": None,
                              "help": "Watermark angle in degrees, -60 to 60 (default: -25; requires --watermark)"}),
    (("--watermark-density",), {"choices": ["sparse", "standard", "dense"], "default": None,
                                "help": "Watermark tiling density (default: standard; requires --watermark)"}),
    (("--watermark-copyright",), {"nargs": "?", "const": "prefix", "default": None, "choices": ["prefix", "suffix"],
                                  "help": "Prepend or append copyright symbol to the watermark (default when flag present: prefix; requires --watermark)"}),
    (("--watermark-font",), {"default": None, "metavar": "FAMILY",
                             "help": "Watermark font family (requires --watermark)"}),
    (("--depth-map", "-D"), {"dest": "depth_map", "nargs": "?", "const": True, "default": None,
                             "help": "Also save a colorized focus-position (pseudo-depth) map for a supported method (optional value: output path; default <output>_depth.png; batch requires default path)"}),
    (("--depth-colormap",), {"default": "turbo", "help": "Colormap for --depth-map: turbo, viridis, jet, gray, ... (default turbo)"}),
    (("--frame-order",), {"default": "auto", "choices": ["auto", "name"],
                          "help": "Frames of an input folder: auto (default) orders them near to far by EXIF focus steps when every frame has them (OM SYSTEM focus bracketing starts at mid-depth), otherwise by name; name = always by filename. Files listed explicitly keep their order"}),
    (("--auto-background",), {"nargs": "?", "const": "auto", "default": None, "choices": ["auto", "soft", "sharp"], "metavar": "PRESET",
                              "help": "Replace the stacked background with an aligned frame's, as Retouch > Auto background does: auto (default) = the blurriest background unless the stack recorded much of the background in focus, soft = blurriest, sharp = the far-focus frame. Needs the aligned frames, so not with --group-size"}),
    (("--background-mode",), {"default": "clean", "choices": ["clean", "faithful"],
                              "help": "Auto background: clean (default) also removes the stack's outline-following edge flaws, within what the frames recorded; faithful keeps them"}),
    (("--keep-soft-parts",), {"action": "store_true",
                              "help": "Auto background: keep soft objects attached to the subject that some frame focused on (can keep nearby background objects in their stacked rendering too)"}),
    (("--save-stacked",), {"nargs": "?", "const": True, "default": None, "metavar": "PATH",
                            "help": "With --auto-background, also save the result before the background was replaced (default <output>_stacked<ext>; batch requires the default path)"}),
    (("--missing-data-map",), {"nargs": "?", "const": True, "default": None, "metavar": "PATH",
                                "help": "With --auto-background, also save where no frame recorded the scene: a tinted PNG plus one 8-bit mask PNG per class (default <output>_missing.png; batch requires the default path)"}),
    (("--dry-run",), {"action": "store_true", "help": "Validate inputs and print the plan without fusing"}),
    (("--resume",), {"action": "store_true", "help": "Batch mode: skip folders only when every requested result is a nonempty file; content and settings are not checked"}),
    (("--json",), {"default": None, "metavar": "FILE", "help": "Write a machine-readable result summary to FILE when done"}),
    (("--alignment-report",), {"default": None, "metavar": "FILE",
                                "help": "Write registration diagnostics as JSON (requires alignment; single stack only; no grouped fusion or dry run)"}),
    (("--json-progress",), {"action": "store_true", "help": "Print one JSON progress object per step to stdout (NDJSON)"}),
    (("--temp-dir",), {"default": None, "metavar": "DIR",
                        "help": "Directory for temporary data (must exist and be writable). Default: the system temporary directory or the local volume with the most space; the GUI's Temporary directory setting is not used by the CLI"}),
    (("--profile-performance",), {"nargs": "?", "const": True, "default": None, "metavar": "FILE",
                                  "help": "Time supported render stages; print a summary to stderr, embed the report in --json, and optionally write it as JSON to FILE (single, non-grouped run only)"}),
    (("--log-level",), {"default": None, "type": str.upper, "metavar": "LEVEL", "choices": ("DEBUG", "INFO", "WARNING", "ERROR"),
                         "help": "Detail of this run's log file: debug (default), info, warning or error. Overrides OPENFOCUS_LOG_LEVEL; the log path is printed to stderr"}),
    (("--config",), {"default": None, "metavar": "FILE",
                      "help": "Batch mode: JSON file with per-folder overrides, e.g. {\"stackA\": {\"method\": \"dct\", \"kernel\": 9}}"}),
)


def _add_options(target, specs, label, language):
    for flags, spec in specs:
        kwargs = dict(spec)
        help_spec = kwargs.get("help")
        if isinstance(help_spec, tuple):
            kwargs["help"] = label(help_spec[1], **(help_spec[2] if len(help_spec) > 2 else {}))
        if kwargs.get("type") == "_sharpen":
            kwargs["type"] = lambda value: _parse_sharpen_strength(value, language)
        if kwargs.get("choices") == "_methods":
            kwargs["choices"] = [spec.id for spec in fusion_algorithms()]
        elif kwargs.get("choices") == "_align":
            kwargs["choices"] = [spec.id for spec in registration_algorithms()]
        target.add_argument(*flags, **kwargs)


def build_parser(language="en") -> argparse.ArgumentParser:
    def label(key, **fields):
        return text(key, language, **fields)

    parser = CliArgumentParser(
        language,
        prog="OpenFocus",
        description=label("description"),
        epilog=(
            label("examples") + "\n"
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
    from core.stack_video_export import PLAYBACK_MODES, QUALITY_PRESETS, RESOLUTION_ORDER, VIDEO_FORMAT_ORDER

    video = parser.add_argument_group(label("video_group"))
    _add_options(video, (
        (("--video-out",), {"metavar": "PATH", "help": ("_i18n", "video_help", {"formats": ", ".join(VIDEO_FORMAT_ORDER)})}),
        (("--video-source",), {"choices": ("original", "rendered"), "help": _help_spec("video_source_help")}),
        (("--video-fps",), {"type": float, "metavar": "FPS", "help": _help_spec("video_fps_help")}),
        (("--video-codec",), {"metavar": "CODEC", "help": _help_spec("video_codec_help")}),
        (("--video-quality",), {"choices": QUALITY_PRESETS, "help": _help_spec("video_quality_help")}),
        (("--video-resolution",), {"choices": RESOLUTION_ORDER, "help": _help_spec("video_resolution_help")}),
        (("--video-max-edge",), {"type": int, "metavar": "PX", "help": "Custom maximum long edge in pixels (0 keeps original size)"}),
        (("--video-playback",), {"choices": PLAYBACK_MODES, "help": _help_spec("video_playback_help")}),
    ), label, language)
    _add_options(parser, _POST_VIDEO_OPTIONS, label, language)
    return parser


def _parameter_assignments(assignments):
    values = {}
    for assignment in assignments or ():
        key, separator, encoded = assignment.partition("=")
        if not separator or not key:
            raise ValueError(Message("assignment", assignment=assignment))
        try:
            values[key] = json.loads(encoded)
        except (TypeError, ValueError) as exc:
            raise ValueError(Message("parameter_json", key=key, detail=exc)) from exc
    return values


_EXEC_INT_BOUNDS = (
    ('threads', 0, False, '--threads'), ('batch_size', 1, False, '--batch-size'),
    ('downscale', 1, True, '--downscale'), ('tile_size', 64, True, '--tile-size'),
    ('kernel', None, True, None), ('tile_overlap', 0, True, None),
    ('tile_threshold', 1, True, '--tile-threshold'), ('group_size', 0, False, None),
    ('exposure_reference_frame', 1, True, None), ('group_overlap', 0, False, None),
)
_EXEC_BOOL_REQUIRED = ('exposure_match', 'sharpen_output', 'cpu', 'keep_soft_parts')
_EXEC_BOOL_OPTIONAL = ('exposure_match_rgb', 'auto_defect_repair', 'prefer_raw')
_EXEC_CHOICE_FIELDS = (
    'method', 'align', 'base_frame', 'sort', 'frame_order', 'ai_mode',
    'resource_preference', 'auto_background', 'background_mode',
    'raw_wb', 'raw_demosaic', 'raw_highlights', 'raw_color_space',
)
_EXEC_OPTIONAL_CHOICES = frozenset({'ai_mode', 'auto_background', 'raw_wb', 'raw_demosaic', 'raw_highlights', 'raw_color_space'})


def _validate_execution_args(args):
    """Validate execution options shared by CLI, batch overrides and recipes."""
    if args.dust_map:
        raise ValueError('--dust-map is in development and is currently unavailable')
    for name, minimum, optional, flag in _EXEC_INT_BOUNDS:
        value = getattr(args, name)
        if value is None and optional:
            continue
        if type(value) is not int:
            raise ValueError(f"invalid {name}: {value!r}")
        if minimum is not None and value < minimum:
            if name == 'threads':
                raise ValueError(Message("threads"))
            if flag:
                raise ValueError(Message("minimum", flag=flag, min=minimum))
            raise ValueError(f"invalid {name}: {value!r}")
    for name in _EXEC_BOOL_REQUIRED:
        if type(getattr(args, name)) is not bool:
            raise ValueError(f"{name} must be boolean")
    for name in _EXEC_BOOL_OPTIONAL:
        if type(getattr(args, name, False)) is not bool:
            raise ValueError(f"{name} must be boolean")
    validate_sharpen_strength(getattr(args, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
    actions = {action.dest: action for action in build_parser()._actions}
    for name in _EXEC_CHOICE_FIELDS:
        value = getattr(args, name, None)
        if value is None and name in _EXEC_OPTIONAL_CHOICES:
            continue
        if not isinstance(value, str) or value not in actions[name].choices:
            raise ValueError(f"invalid {name}: {value!r}")
    raw_exposure = getattr(args, 'raw_exposure', None)
    if raw_exposure is not None and (
        isinstance(raw_exposure, bool) or not isinstance(raw_exposure, (int, float))
        or not math.isfinite(raw_exposure) or not (-2.0 <= float(raw_exposure) <= 2.0)
    ):
        raise ValueError('raw_exposure must be a finite number between -2.0 and 2.0')
    for name in ('fusion_parameters', 'registration_parameters'):
        if not isinstance(getattr(args, name, {}), dict):
            raise ValueError(f"{name} must be an object")
    value = args.align_shift_limit
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
        raise ValueError('align_shift_limit must be a finite number')
    if args.group_size == 1:
        raise ValueError('--group-size must be 0 or at least 2')
    if args.group_size and args.group_overlap > args.group_size - 2:
        raise ValueError('--group-overlap must be between 0 and group size minus 2')
    if args.group_size and args.depth_map:
        raise ValueError('--depth-map is unavailable with grouped fusion: group positions are not original frame indices')
    if args.group_size and getattr(args, 'auto_defect_repair', False):
        raise ValueError('auto_defect_repair is unavailable with grouped fusion')
    if args.exposure_reference_frame is not None and (args.group_size or not args.exposure_match):
        raise ValueError('--exposure-reference-frame requires exposure matching and an ungrouped stack')
    if args.tile_overlap is not None and args.tile_size is not None and args.tile_overlap >= args.tile_size:
        raise ValueError('--tile-overlap must be nonnegative and smaller than --tile-size')
    if args.native_batch_format and (not args.native_raw or not args.output_dir):
        raise ValueError(Message("requires", flag="--native-batch-format", dependency="--native-raw and --output-dir"))
    if args.native_raw and (args.suggest_duplicates or args.group_size or
                            args.defect_mask_path or args.sensor_denoise or args.depth_map):
        raise ValueError('--native-raw cannot be combined with duplicate review, grouped fusion, sensor cleanup or depth maps')
    watermark_cfg = _resolve_watermark_cfg(args)
    if args.native_raw:
        native_dng = ((args.native_batch_format or 'dng') == 'dng' if args.output_dir is not None
                      else args.output and os.path.splitext(args.output)[1].lower() == '.dng')
        if native_dng and (args.scale_bar or args.scale_um is not None):
            raise ValueError('scale bars are not supported in native DNG output')
        if native_dng and watermark_cfg is not None:
            raise ValueError('watermarks are not supported in native DNG output')
    extras = [flag for flag, used in (
        ("--background-mode", args.background_mode != "clean"), ("--keep-soft-parts", args.keep_soft_parts),
        ("--save-stacked", args.save_stacked), ("--missing-data-map", args.missing_data_map)) if used]
    if extras and not args.auto_background:
        raise ValueError(Message("requires", flag=", ".join(extras), dependency="--auto-background"))
    if args.auto_background and args.group_size:
        raise ValueError('--auto-background is unavailable with grouped fusion: it needs the aligned frames of one stack')
    if args.auto_background and args.native_raw:
        raise ValueError('--auto-background is unavailable with --native-raw: it works on rendered colour, not camera-linear samples')
    if args.output_dir and any(isinstance(getattr(args, n), str) for n in ('depth_map', 'save_stacked', 'missing_data_map')):
        raise ValueError('--save-stacked / --missing-data-map / --depth-map with an explicit path cannot be used with --output-dir')
    if isinstance(args.missing_data_map, str) and not args.missing_data_map.lower().endswith('.png'):
        raise ValueError('--missing-data-map must be a .png path')
    if isinstance(args.save_stacked, str) and os.path.splitext(args.save_stacked)[1].lower() not in VALID_FORMATS:
        raise ValueError(f"--save-stacked: unsupported extension; expected one of {', '.join(VALID_FORMATS)}")
    return args


def _resolve_algorithm_arguments(args):
    """Translate old flags once; generic dictionaries/assignments win per field."""
    spec = get_fusion(args.method)
    get_registration(args.align)
    declared = {parameter.key for parameter in spec.parameters}
    values = {}
    if getattr(args, "kernel", None) is not None:
        if "kernel_size" not in declared:
            raise ValueError("--kernel is not available for this method; use --param radius=... for OpenFocus A/B")
        default = next(parameter.default for parameter in spec.parameters if parameter.key == "kernel_size")
        values["kernel_size"] = _normalize_kernel(args.kernel, default)
    if getattr(args, "ai_mode", None) is not None:
        if "mode" not in declared:
            raise ValueError("--ai-mode is not available for this method")
        values["mode"] = args.ai_mode
    provided = getattr(args, "fusion_parameters", {})
    registration = getattr(args, "registration_parameters", {})
    if not isinstance(provided, dict) or not isinstance(registration, dict):
        raise ValueError("fusion_parameters and registration_parameters must be objects")
    values.update(provided)
    values.update(_parameter_assignments(getattr(args, "param", ())))
    alignment = {}
    if getattr(args, "align_shift_limit", None) is not None:
        if args.align != "openfocus":
            raise ValueError(Message("requires", flag="--align-shift-limit", dependency="--align openfocus"))
        alignment["max_shift_ratio"] = args.align_shift_limit
    alignment.update(registration)
    alignment.update(_parameter_assignments(getattr(args, "align_param", ())))
    try:
        args._fusion_parameters = resolve_fusion_parameters(args.method, values)
        args._registration_parameters = resolve_registration_parameters(args.align, alignment)
    except ValueError as exc:
        raise ValueError(Message("algorithm_parameters", detail=exc)) from exc
    if getattr(args, "depth_map", None) and spec.depth is None:
        raise ValueError(f"--depth-map is not available for method '{args.method}'")
    return args


def _require_fusion_opt_in(args):
    spec = get_fusion(args.method)
    experimental = getattr(args, "experimental", False)
    if spec.legacy and not (getattr(args, "legacy", False) or experimental):
        raise ValueError(f"{spec.display_name} ({spec.id}) is a legacy method. Pass --legacy to use it.")
    if not spec.legacy and spec.experimental and not experimental:
        raise ValueError(f"{spec.display_name} ({spec.id}) is experimental. "
                         "Pass --experimental to use it or choose OpenFocus A, B, or C.")


def _merge_override_args(args, override):
    merged = argparse.Namespace(**{**vars(args), **override})
    _require_fusion_opt_in(merged)
    _validate_execution_args(merged)
    _resolve_algorithm_arguments(merged)
    return merged


def _record_telemetry(feature, *, outcome="success", **kwargs):
    from utils.feature_telemetry import is_feature_telemetry_enabled, record_feature_event
    if outcome == "success" and not is_feature_telemetry_enabled():
        return
    if outcome == "cancelled" and not is_feature_telemetry_enabled():
        return
    record_feature_event(feature=feature, outcome=outcome, source="cli", **kwargs)


def _flush_telemetry():
    from utils.feature_telemetry import get_feature_telemetry
    telemetry = get_feature_telemetry()
    if telemetry.is_enabled():
        telemetry.flush_sync(timeout=2.0)


def _cli_feature(args):
    return "align" if args.method == "none" else "fusion"


def _validate_video_input(args, *, check_grouped=False):
    if getattr(args, "native_raw", False):
        raise ValueError("Native RAW fusion does not accept video input")
    if getattr(args, "defect_mask_path", None):
        raise ValueError("Cannot use a sensor defect mask with video frames: "
                         "their sensor orientation is unknown. Use sensor-oriented "
                         "still images or disable the defect mask." if not check_grouped
                         else "Cannot use a sensor defect mask with video frames")
    if check_grouped and getattr(args, "group_size", 0):
        raise ValueError("Grouped fusion does not support video inputs")


def _stack_frame_count(paths, native_raw):
    from core.image_loader import count_frames
    return len(paths) if native_raw else sum(count_frames(p) for p in paths)


def _load_standard_stack(paths, args, *, folder=None):
    args._stack_paths = [] if args.auto_background else None
    return _load_images(
        paths,
        thread_count=getattr(args, "threads", 0) or 0,
        resource_preference=getattr(args, "resource_preference", "balanced"),
        registration_steps=int(args.align != 'none'),
        exposure_match=getattr(args, 'exposure_match', False),
        lazy=get_fusion(args.method).streaming_sources,
        loaded_paths=args._stack_paths,
        stack_args=args,
        stack_folder=folder,
    )


_COMPANION_JPEG_EXTS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif"})


def _cli_raw_develop_settings(args):
    """Build explicit ``RawDevelopSettings`` when any ``--raw-*`` flag is supplied."""
    raw_fields = (
        ("raw_wb", "wb_mode", "camera"),
        ("raw_exposure", "exposure_ev", 0.0),
        ("raw_demosaic", "demosaic", "ahd"),
        ("raw_highlights", "highlight_mode", "clip"),
        ("raw_color_space", "output_color", "srgb"),
    )
    vals = {dest: getattr(args, attr, None) for attr, dest, _ in raw_fields}
    if all(v is None for v in vals.values()):
        return None
    from core.raw_develop import RawDevelopSettings
    return RawDevelopSettings(
        wb_mode=vals["wb_mode"] or "camera",
        exposure_ev=0.0 if vals["exposure_ev"] is None else float(vals["exposure_ev"]),
        demosaic=vals["demosaic"] or "ahd",
        highlight_mode=vals["highlight_mode"] or "clip",
        output_color=vals["output_color"] or "srgb",
    ).normalized()


def _filter_companion_jpegs(paths: List[str]) -> List[str]:
    """Drop companion JPEGs whose stem matches a camera RAW file in the list."""
    if not paths:
        return paths
    jpeg_stems = {
        os.path.splitext(os.path.basename(p))[0].lower()
        for p in paths
        if os.path.splitext(p)[1].lower() in _COMPANION_JPEG_EXTS
    }
    if not jpeg_stems:
        return paths
    from core.image_loader import RAW_FORMATS, is_raw_source

    raw_stems: set[str] = set()
    for p in paths:
        stem, ext = os.path.splitext(os.path.basename(p))
        ext_low = ext.lower()
        stem_low = stem.lower()
        if ext_low in RAW_FORMATS:
            raw_stems.add(stem_low)
        elif ext_low in (".tif", ".tiff") and stem_low in jpeg_stems and is_raw_source(p):
            raw_stems.add(stem_low)
    if not raw_stems:
        return paths
    return [
        p for p in paths
        if not (
            os.path.splitext(p)[1].lower() in _COMPANION_JPEG_EXTS
            and os.path.splitext(os.path.basename(p))[0].lower() in raw_stems
        )
    ]


def _list_folder_images(folder: str, loader, *, skip_companion_jpeg: bool = False) -> List[str]:
    paths = sorted(
        (os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith(tuple(loader.SUPPORTED_FORMATS))),
        key=natural_sort_key,
    )
    if skip_companion_jpeg:
        paths = _filter_companion_jpegs(paths)
    return paths


def _folder_stack_paths(folder: str, loader, args, paths=None) -> List[str]:
    """A folder's frames: by name, or near to far by EXIF focus steps.

    Calibration files selected from the same folder (dust map, defect mask)
    are not stack frames.  Remove them before reading EXIF, otherwise their
    missing focus metadata silently disables the ordering for every frame.
    """
    skip_companion = bool(getattr(args, "prefer_raw", False) or getattr(args, "native_raw", False))
    if paths is None:
        paths = _list_folder_images(folder, loader, skip_companion_jpeg=skip_companion)
    elif skip_companion:
        paths = _filter_companion_jpegs(list(paths))
    for reference in (getattr(args, "dust_map", None),
                      getattr(args, "defect_mask_path", None)):
        paths = _filter_stack_paths(paths, reference)
    if getattr(args, "frame_order", "name") == "auto":
        from core.focus_order import order_by_focus
        paths, how = order_by_focus(paths)
        if how:
            _say(f"Frame order: near to far by {how}")
    return paths


def _filter_stack_paths(paths, reference):
    from utils.path_identity import same_path
    return [path for path in paths if not same_path(path, reference)]


def folder_args_mask_conflict(args, path):
    from utils.path_identity import same_path
    return bool(getattr(args, "defect_mask_path", None) and path
                and same_path(args.defect_mask_path, path))


def _sensor_mask(args):
    path = getattr(args, "defect_mask_path", None)
    if not path:
        return None
    from utils.sensor_cleanup import load_sensor_defect_mask
    return load_sensor_defect_mask(path, cancel_callback=getattr(args, "_should_cancel", None))


def _validate_sensor_sources(paths, args):
    if getattr(args, "defect_mask_path", None):
        from utils.sensor_cleanup import validate_sensor_source_orientation
        validate_sensor_source_orientation(paths, cancel_callback=getattr(args, "_should_cancel", None))


def _exposure_reference_index(args, frame_count):
    frame = getattr(args, 'exposure_reference_frame', None)
    if frame is None:
        return None
    if frame > frame_count:
        raise ValueError(f'Exposure reference frame {frame} is outside the {frame_count}-frame stack')
    return frame - 1


@contextmanager
def _video_directory(args, directory):
    import tempfile
    from core import scratch_registry

    recorded = []
    try:
        with tempfile.TemporaryDirectory(prefix='openfocus_video_', dir=directory) as path:
            args._video_scratch = recorded
            recorded.append(path)
            try:
                scratch_registry.register(path)
            except Exception as exc:
                _log.warning('could not register video scratch directory: %s', exc)
            yield path
    finally:
        args._video_scratch = None
        try:
            scratch_registry.forget([path for path in recorded if not os.path.exists(path)])
        except Exception as exc:
            _log.warning('could not forget video scratch: %s', exc)


def _resolve_stack(args, video_temp_root: str) -> Tuple[str, List[str]]:
    """Return (source_label, image file paths) from folders, videos, or files.

    Video frames are materialized as PNGs under video_temp_root (a
    TemporaryDirectory managed by the caller) so downstream code can treat
    every input as a plain file path.
    """
    from core.image_loader import ImageStackLoader

    loader = ImageStackLoader()
    paths: List[str] = []

    for entry in (os.path.abspath(p) for p in args.input):
        if os.path.isdir(entry):
            paths.extend(_folder_stack_paths(entry, loader, args))
        elif loader.is_video_file(entry):
            _validate_video_input(args, check_grouped=False)
            ok, message, frames, _names = loader.load_from_video(entry)
            if not ok:
                raise RuntimeError(Message("video_read_failed", path=entry, detail=message))
            from utils.image_utils import imwrite_auto
            for i, frame in enumerate(frames):
                frame_path = os.path.join(video_temp_root, f"video_{len(paths):05d}.png")
                recorded = getattr(args, '_video_scratch', None)
                if recorded is not None:
                    recorded.append(frame_path)
                    try:
                        from core import scratch_registry
                        scratch_registry.register(frame_path)
                    except Exception as exc:
                        _log.warning('could not register video scratch frame: %s', exc)
                if not imwrite_auto(frame_path, frame):
                    raise RuntimeError(f"Failed to write frame {i + 1} from video {entry}")
                paths.append(frame_path)
        elif os.path.isfile(entry):
            paths.append(entry)
        else:
            raise FileNotFoundError(Message("missing_input", path=entry))
    for ref in (args.dust_map, getattr(args, "defect_mask_path", None)):
        paths = _filter_stack_paths(paths, ref)
    _validate_sensor_sources(paths, args)

    total_frames = _stack_frame_count(paths, getattr(args, "native_raw", False))
    minimum_frames, message_key = 2, "fusion_frames"
    if getattr(args, "video_out", None) and not args.output:
        if args.video_source == "rendered":
            message_key = "registration_frames"
        else:
            minimum_frames, message_key = 1, "video_frames"
    if total_frames < minimum_frames:
        raise RuntimeError(Message(message_key))
    _exposure_reference_index(args, total_frames)
    return ", ".join(args.input), paths


def _load_images(paths: List[str], thread_count: int = 0,
                 resource_preference: str = "balanced",
                 should_cancel=None, registration_steps=0, exposure_match=False, lazy=False,
                 loaded_paths=None, *, stack_args=None, stack_folder=None):
    from core.frame_storage import scratch_directory
    with scratch_directory():
        return _load_images_admitted(paths, thread_count, resource_preference,
                                     should_cancel, registration_steps, exposure_match,
                                     lazy, loaded_paths, stack_args, stack_folder)


def _load_images_admitted(paths, thread_count, resource_preference,
                          should_cancel, registration_steps, exposure_match, lazy=False,
                          loaded_paths=None, stack_args=None, stack_folder=None):
    from core.image_loader import iter_decoded_sources, _DecodeCancelled, _read_icc_profile, is_raw_source
    from core.frame_storage import is_mapped_frame, store_frame
    from core.frame_storage import select_scratch, estimate_registration_space, estimate_fusion_space
    from core.source_frames import scan_source
    raw_cfg = _cli_raw_develop_settings(stack_args) if stack_args is not None else None
    raw_profile = None
    if raw_cfg is not None and raw_cfg.output_color != "srgb":
        from core.raw_develop import icc_profile_for_output_color
        raw_profile = icc_profile_for_output_color(raw_cfg.output_color)
    manifest = []
    profiles = []
    eager_profiles = {}
    for path in paths:
        if should_cancel is not None and should_cancel():
            raise RuntimeError('Loading cancelled')
        try:
            source_profiles = [] if stack_args is not None else None
            frames = scan_source(path, header_only=True, should_cancel=should_cancel,
                                 profiles_out=source_profiles)
        except InterruptedError as exc:
            raise RuntimeError('Loading cancelled') from exc
        except (OSError, ValueError, ImportError):
            if lazy:
                raise
            continue
        manifest.extend(frames)
        if source_profiles is not None:
            if raw_profile is not None and is_raw_source(path):
                source_profiles = [raw_profile] * len(frames)
            if lazy:
                profiles.extend(source_profiles)
            else:
                eager_profiles[path] = source_profiles
    if stack_args is not None:
        _warn_low_storage(stack_args, paths, folder=stack_folder, frames=manifest)
    if lazy:
        if stack_args is not None:
            _set_stack_colors(stack_args, manifest, profiles)
        if loaded_paths is not None:
            loaded_paths.extend(frame.path for frame in manifest)
        return manifest
    size = sum(frame.nbytes for frame in manifest)
    staging = estimate_registration_space(manifest, registration_steps) if registration_steps else 0
    staging += estimate_fusion_space(manifest, exposure_match)
    select_scratch(size, paths, preferred_size=size + staging)
    images = []
    try:
        decoded = iter_decoded_sources(
            paths, 1.0, thread_count=thread_count,
            resource_preference=resource_preference,
            should_cancel=should_cancel, allow_transparent_png=True,
            disk_backed=True)
        try:
            for item in decoded:
                if item.error is not None:
                    raise RuntimeError(Message("decode_failed", path=item.path, detail=item.error))
                images.extend(page if is_mapped_frame(page) else store_frame(page)
                              for page in item.pages)
                if loaded_paths is not None:
                    loaded_paths.extend([item.path] * len(item.pages))
                if stack_args is not None:
                    page_profiles = eager_profiles.get(item.path, ())
                    if len(page_profiles) != len(item.pages):
                        profile = (
                            raw_profile
                            if raw_profile is not None and is_raw_source(item.path)
                            else _read_icc_profile(item.path)
                        )
                        page_profiles = [profile] * len(item.pages)
                    profiles.extend(page_profiles)
                del item
        finally:
            decoded.close()
    except _DecodeCancelled:
        raise RuntimeError("Loading cancelled")
    if stack_args is not None:
        _set_stack_colors(stack_args, images, profiles,
                          allow_conversion=not any(frame.grayscale for frame in manifest))
    return images


def _set_stack_colors(args, frames, profiles, *, allow_conversion=True):
    from core.fusion_color import plan_fusion_colors
    from core.image_loader import common_profile_values

    plan = plan_fusion_colors(frames, profiles) if allow_conversion else None
    args._fusion_color_plan = plan
    args._output_icc_profile = plan.output_profile if plan is not None else common_profile_values(profiles)


def _validate_native_paths(paths, destinations=()):
    from core.image_loader import is_raw_source
    from utils.path_identity import same_path

    if len(paths) < 2:
        raise ValueError("Native RAW fusion requires at least two RAW files")
    for path in paths:
        if not is_raw_source(path):
            raise ValueError(f"Native RAW fusion requires RAW or DNG inputs: {path}")
    for destination in destinations:
        if destination and any(same_path(destination, path) for path in paths):
            raise ValueError(f"Output would overwrite an input image: {destination}")


def _load_native_stack(paths, args):
    from core.image_loader import ImageStackLoader

    loader = ImageStackLoader()
    if getattr(args, "_should_cancel", None) is not None:
        loader.should_cancel = args._should_cancel
    ok, message, images, _names = loader.load_linear_raw_stack(paths)
    if not ok:
        raise ValueError(message)
    metadata = loader.linear_dng_metadata
    if metadata is None:
        raise ValueError("Native RAW loader did not provide camera calibration")
    if getattr(metadata, "profile_tags", None):
        print("warning: this RAW stack contains a complex DNG color profile; "
              "the editable DNG retains it, but display rendering uses an "
              "approximate D65 matrix and white balance", file=sys.stderr)
    return images, metadata


def _save_native(path, fused, metadata, scale_cfg=None, exif=None, watermark_cfg=None,
                 should_cancel=None, *, develop_settings=None):
    from utils.linear_dng import develop_linear, write_linear_dng

    if os.path.splitext(path)[1].lower() == ".dng":
        with _export_telemetry("export_image"):
            if scale_cfg:
                raise ValueError("Scale bars are not supported in native DNG output")
            if watermark_cfg:
                raise ValueError("Watermarks are not supported in native DNG output")
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            write_linear_dng(path, fused, metadata, exif=exif)
    else:
        if getattr(metadata, "profile_tags", None):
            print("warning: developed TIFF/PNG color is approximate; profile "
                  "transforms and baseline exposure are not applied", file=sys.stderr)
        import inspect
        from core.raw_develop import load_raw_develop_settings
        from utils.image_utils import srgb_icc_profile
        cfg = develop_settings if develop_settings is not None else load_raw_develop_settings()
        icc_profile = srgb_icc_profile()
        params = inspect.signature(develop_linear).parameters
        dev_kwargs = {}
        if "develop_settings" in params:
            dev_kwargs["develop_settings"] = cfg
        if "workers" in params:
            dev_kwargs["workers"] = min(8, os.cpu_count() or 1)
        if "should_cancel" in params:
            dev_kwargs["should_cancel"] = should_cancel
        developed = develop_linear(fused, metadata, **dev_kwargs)
        _save(path, developed, scale_cfg,
              icc_profile=icc_profile, exif=exif, watermark_cfg=watermark_cfg,
              should_cancel=should_cancel)


def _suggest_duplicates(args):
    """Review ordered, single-frame files without changing the source stack."""
    from core.image_loader import ImageStackLoader, iter_decoded_sources
    from core.raw_develop import override_raw_develop_settings
    from core.stack_review import analyze_frames
    from utils.path_identity import same_path

    if args.output or args.output_dir or args.json_progress or args.dry_run:
        print_error(args, "--suggest-duplicates cannot be combined with --output, "
                    "--output-dir, --json-progress or --dry-run")
        return EXIT_USAGE
    if args.threads < 0:
        print_error(args, Message("threads"))
        return EXIT_USAGE

    try:
        loader = ImageStackLoader()
        skip_companion = bool(getattr(args, "prefer_raw", False) or getattr(args, "native_raw", False))
        paths = []
        for source in args.input:
            source = os.path.abspath(source)
            if os.path.isdir(source):
                paths.extend(_list_folder_images(source, loader, skip_companion_jpeg=skip_companion))
            elif os.path.isfile(source):
                if not source.lower().endswith(tuple(loader.SUPPORTED_FORMATS)):
                    raise ValueError(f"Expected an image file: {source}")
                paths.append(source)
            else:
                raise FileNotFoundError(Message("missing_input", path=source))
        if len(paths) < 2:
            raise ValueError(Message("review_frames"))
        if args.json and any(same_path(args.json, path) for path in paths):
            raise ValueError("--json must not overwrite an input image")

        def identity(path):
            stat = os.stat(path)
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        snapshots = [identity(path) for path in paths]

        def frames():
            decoded = iter_decoded_sources(
                paths, 1.0, thread_count=args.threads,
                resource_preference=args.resource_preference,
                allow_transparent_png=True)
            try:
                for item in decoded:
                    if item.error is not None:
                        raise RuntimeError(Message("decode_failed", path=item.path, detail=item.error))
                    if len(item.pages) != 1:
                        raise ValueError(f"Review requires single-frame image files: {item.path}")
                    yield item.pages[0]
            finally:
                decoded.close()

        with override_raw_develop_settings(_cli_raw_develop_settings(args)):
            source_frames = frames()
            try:
                suggestions = analyze_frames(source_frames)
            finally:
                source_frames.close()
        if any(identity(path) != snapshot for path, snapshot in zip(paths, snapshots)):
            raise RuntimeError("Input files changed during review; run it again")
        payload = {"mode": "suggest-duplicates", "files": paths,
                   "suggestions": suggestions}
        result = json.dumps(payload, ensure_ascii=False)
        if args.json:
            destination = os.path.abspath(args.json)

            def check_dest():
                if any(same_path(destination, path) for path in paths):
                    raise ValueError("--json must not overwrite an input image")

            _replace_text_file(destination, result + "\n", ".openfocus-review-", before_replace=check_dest)
        print(result, file=_machine_stream or sys.stdout)
        return EXIT_OK
    except Exception as exc:
        print_error(args, exc)
        return EXIT_ERROR


def _normalize_kernel(kernel: Optional[int], default: int) -> int:
    size = int(kernel) if kernel else default
    if size % 2 == 0:
        size = max(1, size - 1)
    return max(1, size)


def _transparent_region(images, args):
    """Return a common constant-alpha rectangle, excluding hidden pixels."""
    if not any(image.ndim == 3 and image.shape[2] == 4 for image in images):
        return images, None
    if (args.align != "none" or getattr(args, "dust_map", None)
            or getattr(args, "defect_mask_path", None) or getattr(args, "sensor_denoise", False)
            or getattr(args, "depth_map", None) or getattr(args, "scale_bar", False)
            or getattr(args, "scale_um", None) is not None):
        raise ValueError("Transparent PNG stacks require no alignment, dust map, sensor cleanup, depth map or scale bar")
    from core.source_frames import crop_transparent_frames
    return crop_transparent_frames(images, getattr(args, '_should_cancel', None))


def _fuse_stack(images, args):
    from core import frame_storage, resource_policy
    with resource_policy.heavy_job(getattr(args, "_should_cancel", None)), frame_storage.scratch_directory():
        return _fuse_stack_admitted(images, args)


def _fuse_stack_admitted(images, args):
    from core.frame_resolution_cache import mandatory_staging_bytes, render_scope
    from core.storage_preflight import stream_without_snapshots
    frames = images if isinstance(images, (list, tuple)) else ()
    spec = get_fusion(args.method)
    reuse_only = stream_without_snapshots(frames, spec, _storage_tile_threshold(args))
    mandatory = mandatory_staging_bytes(
        frames, alignment_steps=len(alignment_steps(getattr(args, 'align', 'none'))),
        exposure_match=bool(getattr(args, 'exposure_match', True)), deferred=spec.streaming_sources)
    from core.resource_policy import log_render_resources
    log_render_resources('start', getattr(args, "resource_preference", "balanced"))
    try:
        with render_scope(frames, mandatory_bytes=mandatory, reuse_only=reuse_only,
                          should_cancel=getattr(args, '_should_cancel', None)), \
                performance_profile.current().stage('render', resources=True):
            return _fuse_stack_admitted_body(images, args)
    finally:
        log_render_resources('end')


def _map_frames(images, fn, streaming, should_cancel):
    from core.frame_storage import store_frame
    from core.source_frames import process_frame
    return [process_frame(image, fn, should_cancel=should_cancel) if streaming else store_frame(fn(image))
            for image in images]


def _fuse_stack_admitted_body(images, args):
    """Run registration and return the fused image when a still was requested."""
    from core.registration import ImageRegistration
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.image_utils import prepare_fusion_input, quantize_fuse_output
    from core.source_frames import materialize_frames

    _resolve_algorithm_arguments(args)
    streaming_sources = get_fusion(args.method).streaming_sources
    reference_index = _exposure_reference_index(args, len(images))
    should_cancel = getattr(args, '_should_cancel', None)
    if getattr(args, 'auto_defect_repair', False):
        from utils.sensor_cleanup import repair_persistent_defects
        images = repair_persistent_defects(images, should_cancel)
    if not streaming_sources:
        images = materialize_frames(images, should_cancel)
    images, transparent = _transparent_region(images, args)
    from utils.sensor_cleanup import cleanup_sensor_image, denoise_fused_frame, require_sensor_cleanup_stack
    if getattr(args, "defect_mask_path", None):
        require_sensor_cleanup_stack(images, getattr(args, "defect_mask_path", None), disk_backed=True)
        mask = _sensor_mask(args)
        images = _map_frames(images, lambda img: cleanup_sensor_image(img, mask, cancel_callback=should_cancel), streaming_sources, should_cancel)
    dust_white = getattr(args, "dust_map", None)
    if dust_white:
        from utils.dust_map import compute_flat_field, apply_flat_field, load_flat_field_reference
        try:
            white, _ = load_flat_field_reference(dust_white)
        except ValueError as exc:
            raise RuntimeError(f"Failed to decode white-field image: {dust_white}") from exc
        gain = compute_flat_field(white)
        images = _map_frames(images, lambda pixels: apply_flat_field(pixels, gain), streaming_sources, should_cancel)
        _say(f"Flat-field (dust map) correction applied from {dust_white}")
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        if is_feature_telemetry_enabled():
            _record_telemetry("flat_field", **profile_stack_inputs(frames=images))
    preordered = (args.align == 'openfocus' and get_fusion(args.method).sort_frames
                  and getattr(args, 'sort', 'asc') == 'desc')
    if preordered:
        images = list(reversed(images))
        if reference_index is not None:
            reference_index = len(images) - 1 - reference_index
    args._alignment_reversed = preordered
    fusion_order = 'asc' if preordered else getattr(args, 'sort', 'asc')

    if args.align != "none":
        if not streaming_sources:
            images = materialize_frames(images, should_cancel)
        t0 = time.time()
        reg = ImageRegistration(
            method=args.align, downscale_width=args.downscale, parameters=args._registration_parameters,
            brightness_reference="last" if getattr(args, "exposure_match", True) else "first",
            accelerate_ecc=not args.cpu, defer_warps=streaming_sources,
        )
        with performance_profile.current().stage('registration', resources=True):
            images = reg.process(images, output_path=None, thread_count=args.threads,
                                 resource_preference=getattr(args, "resource_preference", "balanced"),
                                 should_cancel=should_cancel)
        _say(f"Registration ({args.align}) done in {time.time() - t0:.1f}s")
    video_frames = images if getattr(args, "video_source", None) == "rendered" else None
    if video_frames is not None and not args.output:
        _save_stack_video(args, video_frames, args._video_frame_paths)
        return None
    color_plan = getattr(args, '_fusion_color_plan', None)
    if color_plan is not None:
        indices = range(len(images) - 1, -1, -1) if preordered else range(len(images))
        images = [color_plan.frame(image, index) for image, index in zip(images, indices)]
        if not streaming_sources:
            images = materialize_frames(images, should_cancel)

    spec = get_fusion(args.method)
    fusion_kwargs = dict(
        algorithm=args.method, use_gpu=not args.cpu, fusion_parameters=args._fusion_parameters,
        resource_preference=getattr(args, "resource_preference", "balanced"),
        base_frame=getattr(args, "base_frame", "none"), sort_mode=fusion_order,
        exposure_match=getattr(args, "exposure_match", True), exposure_reference_index=reference_index,
        exposure_match_rgb=getattr(args, "exposure_match_rgb", False), ai_batch_size=args.batch_size,
    )
    for attr, dest in (("tile_size", "tile_block_size"), ("tile_overlap", "tile_overlap"),
                       ("tile_threshold", "tile_threshold")):
        if (val := getattr(args, attr, None)) is not None and (attr != "tile_size" or val):
            fusion_kwargs[dest] = val
    if not getattr(args, "tile_enabled", True):
        fusion_kwargs["tile_enabled"] = False
    fusion = MultiFocusFusion(**fusion_kwargs)
    from core.fusion_diagnostics import log_effective_fusion
    sharpen_strength = getattr(args, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH)
    log_effective_fusion(
        fusion, images, origin='cli', thread_count=args.threads, registration=alignment_steps(args.align),
        registration_parameters=args._registration_parameters, registration_downscale_width=args.downscale,
        registration_brightness_reference='last' if getattr(args, 'exposure_match', True) else 'first',
        reverse_registration=preordered, sharpen_output=bool(getattr(args, 'sharpen_output', False)),
        sharpen_strength=sharpen_strength, sensor_denoise=bool(getattr(args, 'sensor_denoise', False)),
        defect_mask=bool(getattr(args, 'defect_mask_path', None)),
        auto_defect_repair=bool(getattr(args, 'auto_defect_repair', False)),
        flat_field=bool(getattr(args, 'dust_map', None)), grouped=bool(getattr(args, '_grouped', False)),
    )
    profile = performance_profile.current()
    with profile.stage('prepare_input'):
        images, is_16bit = prepare_fusion_input(images, should_cancel)
    t0 = time.monotonic()
    fuse_kwargs = dict(input_source=images, img_resize=None, thread_count=args.threads, should_cancel=should_cancel)
    args._rendered_depth = None
    if getattr(args, "depth_map", None) and spec.depth is not None and spec.depth.render_attached:
        from core.render_context import store_rendered_focus

        def capture_focus(positions, scale):
            if (depth := store_rendered_focus(positions, scale, images[0].shape[:2], should_cancel=should_cancel)) is not None:
                args._rendered_depth = depth[0]

        fuse_kwargs["focus_callback"] = capture_focus
    if (model_weights := _method_weights(spec)):
        fuse_kwargs["model_path"] = model_weights
    if getattr(args, 'auto_background', None) and args.background_mode == 'clean' and not getattr(args, '_grouped', False):
        from core.frame_resolution_cache import capture_background_frames
        background_sources = capture_background_frames(images, should_cancel)
    else:
        background_sources = nullcontext(images)
    with profile.stage('fusion', resources=True), background_sources as depth_sources:
        fused = fusion.fuse(**fuse_kwargs)
    info = fusion.get_info()
    if profile.enabled and fused is not None:
        profile.set(
            'render', algorithm=args.method, mode=args._fusion_parameters.get('mode'), frames=len(images),
            source_dtype=str(images[0].dtype) if len(images) else None, output_shape=list(fused.shape),
            device=info['device'], resource_preference=getattr(args, "resource_preference", "balanced"),
            use_gpu_requested=not args.cpu, tile_block_size=fusion.tile_block_size,
            tile_overlap=fusion.tile_overlap, tile_enabled=fusion.tile_enabled,
        )
        profile.set('threads', requested=args.threads)
    fusion_details = getattr(fusion, "fusion_details", None)
    args._telemetry_device = getattr(fusion_details, "device", None) or (info.get("device") if isinstance(info, dict) else None)
    args._telemetry_gpu_fallback = bool(getattr(fusion_details, "cpu_fallback", False))
    if fused is None:
        raise RuntimeError("Fusion returned no result")
    fused = denoise_fused_frame(fused, is_16bit=is_16bit, should_cancel=should_cancel) if getattr(args, "sensor_denoise", False) else fused
    if getattr(args, "sharpen_output", False):
        from utils.output_sharpen import sharpen_output
        fused = sharpen_output(fused, should_cancel, strength=sharpen_strength, thread_count=args.threads)
    fused = quantize_fuse_output(fused, is_16bit)
    from core.transparency import restore_transparent_canvas
    fused = restore_transparent_canvas(fused, transparent)
    if not getattr(args, "_grouped", False) and (args._rendered_depth is None or getattr(args, "auto_background", None)):
        depth_frames, flipped = list(depth_sources), False
        if spec.sort_frames:
            from fusion_methods.openfocus_ab import sort_frames_for_openfocus
            depth_frames, flipped = sort_frames_for_openfocus(depth_frames, fusion_order)
        args._depth_frames = depth_frames
        args._depth_paths = _depth_order_paths(args, len(depth_frames), flipped)
    raw_fusion_elapsed = time.monotonic() - t0
    deferred_align = min(float(getattr(fusion, 'deferred_alignment_seconds', 0.0) or 0.0), raw_fusion_elapsed)
    if deferred_align > 0 and args.align != "none":
        _say(f"Registration warp ({args.align}) done in {deferred_align:.1f}s")
    _say(f"Fusion ({args.method}, device={info['device']}) done in {max(0.0, raw_fusion_elapsed - deferred_align):.1f}s")
    if video_frames is not None:
        _save_stack_video(args, video_frames, args._video_frame_paths)
    return fused


def _depth_order_paths(args, count, flipped):
    """The loaded source paths in the order of `args._depth_frames`, or None.

    `--align openfocus --sort desc` reverses the frames before registration
    (`args._alignment_reversed`); otherwise the fusion's frame sort may
    reverse them (`flipped`).  Exactly one reversal flips the paths."""
    paths = getattr(args, "_stack_paths", None)
    if not paths or len(paths) != count:
        return None
    paths = list(paths)
    if bool(getattr(args, "_alignment_reversed", False)) != bool(flipped):
        paths.reverse()
    return paths


def _inspect_grouped_cli(paths, args, prepare_colors=False):
    from core.grouped_fusion import inspect_grouped_inputs, prepare_grouped_colors
    _resolve_algorithm_arguments(args)
    if (args.align == 'openfocus'
            and args._registration_parameters.get('reference_frame', 1) != 1):
        raise ValueError('Grouped fusion cannot use a stack-wide alignment reference; use frame 1 or disable grouping')
    inspect = prepare_grouped_colors if prepare_colors else inspect_grouped_inputs
    return inspect(paths, should_cancel=getattr(args, "_should_cancel", None))


def _fuse_grouped(paths, args):
    """Fuse an ordered folder in bounded groups, then combine the results."""
    from core.grouped_fusion import grouped_fuse
    color_preparation = _inspect_grouped_cli(paths, args, True)

    group_args = argparse.Namespace(**vars(args))
    group_args._grouped = True
    group_args._fusion_color_plan = None
    group_args.sharpen_output = False
    group_args.dust_map = None
    group_args.defect_mask_path = None
    group_args.sensor_denoise = False
    gain = None
    if args.dust_map:
        from utils.dust_map import grouped_flat_field_gain
        gain = grouped_flat_field_gain(args.dust_map)
    preprocess = None
    mask = None
    if gain is not None or getattr(args, "defect_mask_path", None):
        def preprocess(image):
            nonlocal mask
            if getattr(args, "defect_mask_path", None):
                from utils.sensor_cleanup import cleanup_sensor_image, require_sensor_cleanup_stack
                mask_path = getattr(args, "defect_mask_path", None)
                require_sensor_cleanup_stack([image], mask if mask is not None else mask_path)
                if mask is None and mask_path:
                    mask = _sensor_mask(args)
                image = cleanup_sensor_image(image, mask, cancel_callback=getattr(args, "_should_cancel", None))
            if gain is not None:
                from utils.dust_map import apply_flat_field
                image = apply_flat_field(image, gain)
            return image
    if get_fusion(args.method).sort_frames and args.sort == "desc":
        paths = list(reversed(paths))
        group_args.sort = "asc"

    _say("Grouped fusion is approximate and uses temporary disk space; "
         "registration and exposure matching use each group's reference.")

    def progress(stage, completed, total):
        _say(f"Group stage {stage}: {completed}/{total}")
        emit = getattr(args, "_progress", None)
        if emit is not None:
            emit(event="group", stage=stage, done=completed, total=total)

    result = grouped_fuse(paths, args.group_size, args.group_overlap,
                          lambda images: _fuse_stack_admitted(images, group_args),
                          thread_count=args.threads,
                          resource_preference=args.resource_preference,
                          should_cancel=getattr(args, "_should_cancel", None),
                          progress=progress, preprocess=preprocess,
                          color_preparation=color_preparation)
    if getattr(args, "sensor_denoise", False) and result is not None:
        from utils.sensor_cleanup import denoise_fused_frame
        result = denoise_fused_frame(result, is_16bit=True, should_cancel=getattr(args, "_should_cancel", None))
    args._telemetry_device = (
        getattr(group_args, "_telemetry_device", None)
        or ("cpu" if getattr(args, "cpu", False) else None)
    )
    args._telemetry_gpu_fallback = bool(getattr(group_args, "_telemetry_gpu_fallback", False))
    args._output_icc_profile = color_preparation.output_profile
    sharpen_strength = getattr(args, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH)
    if args.sharpen_output and sharpen_strength:
        from utils.image_utils import normalize_fuse_input, quantize_fuse_output
        from utils.output_sharpen import sharpen_output
        frames, is_16bit = normalize_fuse_input([result])
        result = quantize_fuse_output(sharpen_output(
            frames[0], getattr(args, '_should_cancel', None), strength=sharpen_strength,
            thread_count=args.threads), is_16bit)
    return result


def _method_weights(spec) -> str | None:
    """Resolve the descriptor's checkpoint; back-ends own their default too."""
    if not spec.weights:
        return None
    from utils.weights import weights_path
    return weights_path(os.path.basename(spec.weights))


def _depth_out_path(args, fused_out: str) -> str:
    dm = args.depth_map
    if isinstance(dm, str) and dm:
        return dm
    stem, _ = os.path.splitext(fused_out)
    return stem + "_depth.png"


def _validate_alignment_report_path(args, paths=()):
    from utils.path_identity import same_path

    protected = [*args.input, *paths, args.output, args.json, args.dust_map,
                 args.defect_mask_path, args.config]
    if args.depth_map and args.output:
        protected.append(_depth_out_path(args, args.output))
    if any(same_path(args.alignment_report, path) for path in protected):
        raise ValueError("--alignment-report must differ from input and output paths")


def _replace_text_file(path, text, prefix, before_replace=None):
    """Create the folder, then replace ``path`` only once ``text`` is fully written."""
    import tempfile

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix=prefix, suffix=".tmp",
                                         delete=False) as stream:
            temporary = stream.name
            stream.write(text)
        if before_replace is not None:
            before_replace()
        from utils.file_modes import apply_destination_mode
        apply_destination_mode(temporary, path)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            os.unlink(temporary)


def _write_alignment_report(path, payload):
    _replace_text_file(path, json.dumps(payload, ensure_ascii=False, indent=2,
                                        allow_nan=False) + "\n", ".openfocus_alignment_")


def _save_depth(args, fused_out: str) -> None:
    from core.registration import RegistrationCancelled
    from utils.colormap import colorize
    from utils.image_utils import imwrite_auto

    path = _depth_out_path(args, fused_out)
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    should_cancel = getattr(args, "_should_cancel", None)
    if should_cancel is not None and should_cancel():
        raise RegistrationCancelled()
    idx = getattr(args, "_rendered_depth", None)
    if idx is None:
        from core.depth_map import compute_focus_index

        frames = getattr(args, "_depth_frames", None)
        if not frames:
            raise RuntimeError("--depth-map: no fused frames available")
        spec = get_fusion(args.method)
        if spec.depth is None:
            raise RuntimeError(f"--depth-map is not available for method '{args.method}'")
        depth_keys = {parameter.key for parameter in spec.depth.parameters}
        parameters = {key: value for key, value in args._fusion_parameters.items() if key in depth_keys}
        if "kernel_size" in depth_keys and getattr(args, "kernel", None) is not None:
            default = next(p.default for p in spec.depth.parameters if p.key == "kernel_size")
            parameters.setdefault("kernel_size", _normalize_kernel(args.kernel, default))
        idx = compute_focus_index(
            frames, args.method, parameters=parameters,
            model_path=_method_weights(spec), should_cancel=should_cancel,
            thread_count=getattr(args, "threads", 0),
            resource_preference=getattr(args, "resource_preference", "balanced"),
            use_gpu=not args.cpu)
    if not imwrite_auto(path, colorize(idx, args.depth_colormap), should_cancel=should_cancel):
        raise RuntimeError(f"Failed to write depth map: {path}")
    _say(f"Depth map ({args.depth_colormap}) saved: {path} "
          f"[{time.time() - t0:.1f}s]")


def _extra_out_path(value, fused_out: str, suffix: str, ext: Optional[str] = None) -> str:
    """An explicit PATH, or <fused stem><suffix><ext or the fused extension>."""
    if isinstance(value, str) and value:
        return value
    stem, fused_ext = os.path.splitext(fused_out)
    return stem + suffix + (fused_ext if ext is None else ext)


def _background_outputs(args, fused_out: str):
    """(flag, path) for every extra file --auto-background writes for `fused_out`."""
    outputs = []
    if getattr(args, "save_stacked", None):
        outputs.append(("--save-stacked",
                        _extra_out_path(args.save_stacked, fused_out, "_stacked")))
    if getattr(args, "missing_data_map", None):
        overlay = _extra_out_path(args.missing_data_map, fused_out, "_missing", ".png")
        import dataclasses
        from core.background_fill import MissingData
        stem = overlay[:-4]
        outputs.append(("--missing-data-map", overlay))
        outputs += [(f"--missing-data-map ({field.name} mask)", f"{stem}-{field.name}.png")
                    for field in dataclasses.fields(MissingData)]
    return outputs


def _background_out_paths(args, fused_out: str) -> List[str]:
    """Every extra file --auto-background will write for `fused_out`."""
    return [path for _flag, path in _background_outputs(args, fused_out)]


def _result_outputs(args, fused_out: str):
    """(flag, path) for every file one result run writes for `fused_out`."""
    outputs = [("--output", fused_out)] if fused_out else []
    if getattr(args, "video_out", None):
        outputs.append(("--video-out", args.video_out))
    if getattr(args, "depth_map", None):
        outputs.append(("--depth-map", _depth_out_path(args, fused_out)))
    if getattr(args, "auto_background", None):
        outputs += _background_outputs(args, fused_out)
    return outputs


def _profile_destination(args):
    """The --profile-performance FILE, or None when no file was requested."""
    path = getattr(args, "profile_performance", None)
    return path if isinstance(path, str) else None


def _run_outputs(args, fused_out: str):
    """`_result_outputs` plus the run-wide JSON summary, alignment report and profile."""
    outputs = _result_outputs(args, fused_out)
    for flag, path in (("--json", getattr(args, "json", None)),
                       ("--alignment-report", getattr(args, "alignment_report", None)),
                       ("--profile-performance", _profile_destination(args))):
        if path:
            outputs.append((flag, path))
    return outputs


def _first_duplicate(outputs):
    """The first (path, flag, earlier flag) whose destination conflicts.

    Two names for one file (a hard link, a symlinked directory, Windows
    case/8.3 aliases) count as one destination. A file also cannot serve as
    another output's parent directory.
    """
    seen_paths, seen_files, seen_parents = {}, {}, {}
    for flag, path in outputs:
        if not path:
            continue
        key = path_key(path)
        if key in seen_paths:
            return path, flag, seen_paths[key][0]
        if key in seen_parents:
            return path, flag, seen_parents[key]
        parent = os.path.dirname(key)
        while parent != key:
            if parent in seen_paths:
                return path, flag, seen_paths[parent][0]
            seen_parents.setdefault(parent, flag)
            key_parent = os.path.dirname(parent)
            if key_parent == parent:
                break
            parent = key_parent
        seen_paths[key] = (flag, path)
        identity = file_identity(path)
        if identity is None:
            continue
        if identity in seen_files:
            return path, flag, seen_files[identity][0]
        seen_files[identity] = (flag, path)
    return None


def _input_key_sets(candidates, *, strict=False):
    """(path keys, file identities) for inputs no output may overwrite."""
    keys, identities = set(), set()
    for candidate in candidates:
        if not candidate:
            continue
        if strict:
            info = os.stat(candidate)
            keys.add(path_key(candidate))
            if info.st_ino:
                identities.add((info.st_dev, info.st_ino))
        else:
            keys.add(path_key(candidate))
            identity = file_identity(candidate)
            if identity is not None:
                identities.add(identity)
    return keys, identities


def _admitted_input_keys(candidates):
    """Collect identities only when every selected source can be stat'ed."""
    return _input_key_sets(candidates, strict=True)


def _single_inputs(args, loader):
    import stat

    candidates = [getattr(args, "dust_map", None),
                  getattr(args, "defect_mask_path", None),
                  getattr(args, "config", None)]
    for entry in args.input:
        if stat.S_ISDIR(os.stat(entry).st_mode):
            candidates.extend(_list_folder_images(entry, loader, skip_companion_jpeg=False))
        else:
            candidates.append(entry)
    return candidates, _admitted_input_keys(candidates)


def _first_input_overlap(outputs, keys, identities):
    """The first (flag, path) planned output that would overwrite an input."""
    for flag, path in outputs:
        if path and (path_key(path) in keys or file_identity(path) in identities):
            return flag, path
    return None


def _output_over_inputs(args, fused_out: str, paths):
    """The first (flag, path) planned output that would overwrite an input."""
    from core.image_loader import ImageStackLoader
    loader = ImageStackLoader()
    extra = []
    for entry in (getattr(args, "input", None) or ()):
        if isinstance(entry, str):
            if os.path.isdir(entry):
                extra.extend(_list_folder_images(entry, loader, skip_companion_jpeg=False))
            elif os.path.isfile(entry):
                extra.append(entry)
    keys, identities = _input_key_sets([
        *paths, *extra, getattr(args, "dust_map", None),
        getattr(args, "defect_mask_path", None), getattr(args, "config", None),
    ])
    return _first_input_overlap(_run_outputs(args, fused_out), keys, identities)


def _batch_inputs(args, folders, loader):
    """Snapshot batch sources before any result can enter a later folder."""
    import stat

    candidates = [getattr(args, "config", None)]
    for entry in args.input:
        if not stat.S_ISDIR(os.stat(entry).st_mode):
            candidates.append(entry)
    folder_paths = {}
    for folder in folders:
        if os.path.isfile(folder):
            name = os.path.splitext(os.path.basename(folder))[0] or "stack"
            folder_args, _override = _folder_run_args(args, folder, name)
            folder_paths[folder] = [folder]
            candidates.append(folder)
        else:
            name = os.path.basename(folder.rstrip("/\\")) or "stack"
            folder_args, _override = _folder_run_args(args, folder, name)
            all_folder = _list_folder_images(folder, loader, skip_companion_jpeg=False)
            skip_companion = bool(getattr(folder_args, "prefer_raw", False) or getattr(folder_args, "native_raw", False))
            folder_paths[folder] = _filter_companion_jpegs(all_folder) if skip_companion else all_folder
            candidates.extend(all_folder)
        candidates.extend((getattr(folder_args, "dust_map", None),
                           getattr(folder_args, "defect_mask_path", None),
                           getattr(folder_args, "config", None)))
    return folder_paths, candidates, _admitted_input_keys(candidates)


def _folder_run_args(args, folder: str, name: str):
    """The namespace one batch folder runs with (per-folder --config merge)."""
    overrides = getattr(args, "_folder_overrides", None) or {}
    override = overrides.get(name) or overrides.get(folder)
    if not override:
        return args, None
    return _merge_override_args(args, override), override


def _apply_background_stage(args, fused):
    if not getattr(args, "auto_background", None):
        return fused, None, None
    background = _auto_background(args, fused)
    return background.image, fused, background


def _write_stack_outputs(args, fused, stacked, background, paths, out_path, *,
                         native_metadata=None, exif=None, develop_settings=None,
                         telemetry_profile=None, progress_save=False):
    scale_cfg = _resolve_scale_cfg(args, paths)
    watermark_cfg = _resolve_watermark_cfg(args)
    icc_profile = getattr(args, '_output_icc_profile', b'')
    cancel = getattr(args, "_should_cancel", None)
    if args.native_raw:
        _save_native(out_path, fused, native_metadata, scale_cfg, exif=exif,
                     watermark_cfg=watermark_cfg, should_cancel=cancel,
                     develop_settings=develop_settings)
    else:
        _save(out_path, fused, scale_cfg, icc_profile, exif=exif,
              watermark_cfg=watermark_cfg, should_cancel=cancel)
    _say(f"Saved: {out_path}")
    if progress_save:
        args._progress(event="save", output=out_path)
    outputs = [out_path]
    extra_profile = telemetry_profile or {}
    if background is not None:
        outputs += _save_background_extras(args, out_path, stacked, background,
                                           scale_cfg, icc_profile, exif=exif,
                                           watermark_cfg=watermark_cfg, should_cancel=cancel)
        _record_telemetry("retouch", **extra_profile)
    if args.depth_map:
        _save_depth(args, out_path)
        outputs.append(_depth_out_path(args, out_path))
        _record_telemetry("depth_map", fusion_method=args.method, align_method=args.align, **extra_profile)
    return outputs


def _auto_background(args, fused):
    """Replace the background of a fused result (Retouch > Auto background).

    Uses the registered frames the fusion consumed, cropped to the result
    like the GUI's render context.  Returns the `BackgroundFillResult`."""
    from core.background_fill import replace_background
    from core.source_frames import crop_frame

    frames = getattr(args, "_depth_frames", None)
    if not frames:
        raise RuntimeError("--auto-background: no aligned frames available")
    if fused.ndim == 3 and fused.shape[2] == 4:
        raise RuntimeError("--auto-background does not support transparent results")
    h, w = fused.shape[:2]
    if any(f.shape[0] < h or f.shape[1] < w for f in frames):
        raise RuntimeError("--auto-background: the aligned frames are smaller than the result")
    frames = [frame if frame.shape[:2] == (h, w) else crop_frame(frame, 0, 0, w, h)
              for frame in frames]
    cancelled = getattr(args, "_should_cancel", None)
    progress = None
    if getattr(args, "json_progress", False):
        def progress(fraction, message):
            args._progress(event="background", stage=message, fraction=round(fraction, 3))
    t0 = time.time()
    near_end = None
    paths = getattr(args, "_depth_paths", None)
    if paths and len(paths) == len(frames):
        from core.focus_order import focus_near_end
        near_end = focus_near_end(paths, cancelled=cancelled)
    result = replace_background(
        frames, fused, preset=args.auto_background,
        clean=args.background_mode == "clean",
        keep_soft_parts=bool(getattr(args, "keep_soft_parts", False)),
        near_end=near_end,
        aligned=args.align != "none", cancelled=cancelled, thread_count=getattr(args, "threads", 1),
        resource_preference=getattr(args, "resource_preference", "balanced"),
        use_gpu=not getattr(args, 'cpu', False), progress=progress)
    if result.changed:
        _say(f"Auto background ({args.auto_background} -> {result.preset_used}, "
             f"{args.background_mode}): frame {result.background_frame + 1} of "
             f"{len(args._depth_frames)}, subject {result.subject_fraction:.0%} of the image "
             f"[{time.time() - t0:.1f}s]")
    else:
        _say(f"Auto background: the subject covers {result.subject_fraction:.0%} of the image "
             f"(a ground-level scene), so the background was left as stacked "
             f"[{time.time() - t0:.1f}s]")
    return result


def _save_background_extras(args, fused_out, stacked, result, scale_cfg, icc_profile,
                            exif=None, watermark_cfg=None, should_cancel=None) -> List[str]:
    """Write --save-stacked / --missing-data-map files; returns their paths."""
    written = []
    if getattr(args, "save_stacked", None):
        path = _extra_out_path(args.save_stacked, fused_out, "_stacked")
        _save(path, stacked, scale_cfg, icc_profile, exif=exif,
              watermark_cfg=watermark_cfg, should_cancel=should_cancel)
        _say(f"Saved stacked result: {path}")
        written.append(path)
    if getattr(args, "missing_data_map", None):
        from core.background_fill import missing_data_overlay
        from utils.image_utils import imwrite_auto
        overlay = _extra_out_path(args.missing_data_map, fused_out, "_missing", ".png")
        os.makedirs(os.path.dirname(os.path.abspath(overlay)), exist_ok=True)
        stem = overlay[:-4]
        outputs = [(overlay, missing_data_overlay(result.image, result.missing))]
        outputs += [(f"{stem}-{name}.png", layer) for name, layer, _c in result.missing.layers()]
        for path, image in outputs:
            if not imwrite_auto(path, image, icc_profile=icc_profile if path == overlay else b''):
                raise RuntimeError(f"Failed to write missing-data map: {path}")
            written.append(path)
        _say(f"Missing-data map saved: {overlay} (+{len(outputs) - 1} masks)")
    return written


def _background_summary(result) -> dict:
    return {"preset_used": result.preset_used, "background_frame": result.background_frame,
            "changed": bool(result.changed),
            "subject_fraction": round(float(result.subject_fraction), 4)}


def _resolve_scale_cfg(args, paths):
    """Scale-bar config from --scale-bar/--scale-um + TIFF/DNG metadata.

    Returns None when the bar was not requested or no calibration is
    available (raising in the latter case only when the user asked for it).
    """
    if not args.scale_bar and args.scale_um is None:
        return None
    px_um = args.scale_um
    if px_um is None:
        from utils.scalebar import detect_px_size_um
        for p in paths:
            px_um = detect_px_size_um(p)
            if px_um:
                break
    if not px_um or px_um <= 0:
        raise RuntimeError(
            "--scale-bar: no pixel size available — pass --scale-um <um/px>")
    return {"px_um": px_um, "position": "bottom-right", "color": "auto"}


def _resolve_watermark_cfg(args):
    """Build and validate a WatermarkConfig from CLI flags or batch overrides."""
    text = getattr(args, "watermark", None)
    payload = {}
    for field, option in (
            ("opacity", "opacity"), ("size_percent", "size"), ("color", "color"),
            ("angle", "angle"), ("density", "density"), ("font_family", "font"),
            ("copyright_position", "copyright")):
        value = getattr(args, f"watermark_{option}", None)
        if value is not None:
            if field in ("opacity", "size_percent", "angle") and type(value) not in (int, float):
                raise ValueError(f"--watermark-{option} requires a number")
            payload[field] = value
    if text is None:
        if payload:
            raise ValueError("watermark styling options require --watermark TEXT")
        return None
    from utils import watermark
    payload["text"] = text
    if "copyright_position" in payload:
        payload["copyright_enabled"] = True
    return watermark.normalize_config(payload)


def _validate_video_args(args):
    if args.video_out is None:
        for name in ("source", "fps", "codec", "quality", "resolution", "max_edge", "playback"):
            if getattr(args, f"video_{name}") is not None:
                flag = "--video-" + name.replace("_", "-")
                raise ValueError(Message("requires", flag=flag,
                                         dependency="--video-out PATH"))
        return None

    from core.stack_video_export import (
        FPS_MAX, FPS_MIN, VIDEO_FORMAT_ORDER, VideoExportOptions, compatible_video_codecs,
    )

    conflicts = [flag for flag, used in (
        ("--output-dir", args.output_dir is not None), ("--suggest-duplicates", args.suggest_duplicates),
        ("--native-raw", args.native_raw),
    ) if used]
    if conflicts:
        raise ValueError(Message("video_conflicts", flags=", ".join(conflicts)))
    if args.video_source == "rendered":
        if args.group_size:
            raise ValueError(Message("video_rendered_group"))
        if args.align == "none":
            raise ValueError(Message("video_rendered_align"))
    if not args.output:
        still_only = [flag for flag, used in (
            ("--auto-background", args.auto_background), ("--depth-map", args.depth_map),
            ("--alignment-report", args.alignment_report), ("--group-size", args.group_size),
            ("--profile-performance", args.profile_performance is not None),
            ("--sharpen-output", args.sharpen_output),
            ("--exposure-reference-frame", args.exposure_reference_frame is not None),
        ) if used]
        if still_only:
            raise ValueError(Message("video_still", flags=", ".join(still_only)))
        if args.video_source != "rendered" and (args.align != "none" or args.align_param or
                args.align_shift_limit is not None or args.downscale is not None or
                args.defect_mask_path or args.sensor_denoise or args.auto_defect_repair):
            raise ValueError(Message("video_alignment"))

    container = os.path.splitext(args.video_out)[1].lower().removeprefix(".")
    if container not in VIDEO_FORMAT_ORDER:
        formats = ', '.join(f'.{name}' for name in VIDEO_FORMAT_ORDER)
        raise ValueError(Message("video_extension", formats=formats))
    if os.path.isdir(args.video_out):
        raise ValueError(Message("video_file"))
    if args.video_fps is not None and not FPS_MIN <= args.video_fps <= FPS_MAX:
        raise ValueError(Message("video_fps", minimum=FPS_MIN, maximum=FPS_MAX))
    codecs = compatible_video_codecs(container)
    codec = args.video_codec if args.video_codec is not None else "auto"
    if codec != "auto" and codec not in codecs:
        raise ValueError(Message("video_codec_incompatible", codec=codec,
                                 container=container, choices=", ".join(codecs)))
    if args.video_quality is not None and codec in ("h264_lossless", "prores"):
        raise ValueError(Message("video_quality", codec=codec))
    if args.video_max_edge is not None:
        if args.video_max_edge < 0:
            raise ValueError("--video-max-edge must be 0 or a positive integer")
        if args.video_resolution is not None:
            raise ValueError("--video-max-edge cannot be combined with --video-resolution")
    defaults = VideoExportOptions()
    return VideoExportOptions(
        container=container,
        fps=defaults.fps if args.video_fps is None else args.video_fps,
        codec=codec,
        quality=args.video_quality or defaults.quality,
        resolution=args.video_resolution or defaults.resolution,
        max_edge=args.video_max_edge,
        playback_mode=args.video_playback or defaults.playback_mode,
    )


def _require_video_encoder(options):
    from dataclasses import replace

    from core.stack_video_export import auto_video_codec, available_video_codecs, find_ffmpeg_exe

    ffmpeg = find_ffmpeg_exe()
    if not ffmpeg:
        raise RuntimeError(Message("missing_ffmpeg"))
    choices = available_video_codecs(options.container, ffmpeg_exe=ffmpeg)
    codec = auto_video_codec(options.container, choices) if options.codec == "auto" else options.codec
    if codec not in choices:
        available = ', '.join(choices[1:])
        hint = (Message("video_encoder_hint", choices=available) if available else
                Message("video_build_hint"))
        raise ValueError(Message("video_codec_unavailable", codec=options.codec,
                                 container=options.container, hint=hint))
    return replace(options, codec=codec)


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


def _save_stack_video(args, frames, paths):
    from core.stack_video_export import VideoExportCancelled, export_stack_video

    wm_cfg = _resolve_watermark_cfg(args)
    wm_context = None
    if wm_cfg is not None:
        from utils import watermark

        wm_text = getattr(wm_cfg, "text", None)
        if wm_text is None and isinstance(wm_cfg, dict):
            wm_text = wm_cfg.get("text", "")
        if wm_text and watermark.has_exif_macros(str(wm_text)):
            from core.exif_macros import extract_exif_metadata
            from core.image_loader import _read_exif_bytes

            method_label = ""
            if args.video_source == "rendered" and getattr(args, "align", "none") != "none":
                try:
                    method_label = get_registration(args.align).display_name
                except ValueError:
                    method_label = str(args.align)
            total_frames = len(frames)
            meta_cache: dict[int, dict[str, str]] = {}

            def wm_context(index: int):
                meta = meta_cache.get(index)
                if meta is None:
                    frame_path = paths[index] if paths and 0 <= index < len(paths) else ""
                    raw_exif = b""
                    if frame_path and os.path.isfile(frame_path):
                        try:
                            raw_exif = _read_exif_bytes(frame_path)
                        except Exception:
                            raw_exif = b""
                    meta = extract_exif_metadata(
                        raw_exif,
                        method=method_label,
                        frames=total_frames,
                        filename=os.path.basename(frame_path) if frame_path else "",
                    )
                    meta_cache[index] = meta
                return meta, index + 1

    with _export_telemetry("export_video"), performance_profile.current().stage('video_export', resources=True):
        try:
            result = export_stack_video(
                frames, args.video_out, args._video_options,
                target_type="registered" if args.video_source == "rendered" else "input",
                scale_cfg=_resolve_scale_cfg(args, paths), watermark_cfg=wm_cfg,
                watermark_context=wm_context,
                should_cancel=getattr(args, "_should_cancel", None),
            )
        except VideoExportCancelled as exc:
            raise KeyboardInterrupt from exc
    _say(f"Saved video: {args.video_out} ({result.frame_count} frames)")
    args._progress(event="save", output=args.video_out, kind="video")


def _save(path: str, fused, scale_cfg=None, icc_profile=b"", exif=None,
          watermark_cfg=None, should_cancel=None) -> None:
    """Write a result; `exif` None embeds the single-stack source EXIF."""
    from utils.image_utils import imwrite_auto
    from core.registration import RegistrationCancelled

    with _export_telemetry("export_image"):
        if should_cancel is not None and should_cancel():
            raise KeyboardInterrupt
        if fused.ndim == 3 and fused.shape[2] == 4:
            if os.path.splitext(path)[1].lower() != '.png':
                raise ValueError("Transparent output requires a PNG file")
            if scale_cfg:
                raise ValueError("Scale bars are not supported on transparent output")
        out_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        if scale_cfg:
            from utils import scalebar
            fused = scalebar.burn(fused, scale_cfg, strict=True)
        if watermark_cfg is not None:
            from utils import watermark
            try:
                fused = watermark.burn(fused, watermark_cfg, should_cancel=should_cancel)
            except watermark.WatermarkCancelled as exc:
                raise KeyboardInterrupt from exc
        try:
            if not imwrite_auto(path, fused, exif=exif, icc_profile=icc_profile,
                                should_cancel=should_cancel):
                raise RuntimeError(f"Failed to write output: {path}")
        except RegistrationCancelled as exc:
            raise KeyboardInterrupt from exc


def _load_and_fuse_still(args, paths, *, folder=None, on_frames=None,
                         profile_load=False, set_exif=False):
    native_metadata = None
    images = None
    if args.native_raw:
        images, native_metadata = _load_native_stack(paths, args)
        if on_frames is not None:
            on_frames(images, native=True)
    elif not args.group_size:
        load_ctx = performance_profile.current().stage('load', resources=True) if profile_load else nullcontext()
        with load_ctx:
            images = _load_standard_stack(paths, args, folder=folder)
        if on_frames is not None:
            on_frames(images, native=False)
    if set_exif and paths:
        from utils.image_utils import set_source_exif
        from core.image_loader import _read_exif_bytes
        set_source_exif(_read_exif_bytes(paths[0]))
    frame_count = len(images) if not args.group_size else len(paths)
    entries = None
    if args.alignment_report:
        from core.registration import alignment_report
        entries = []
        token = alignment_report.set(entries)
        try:
            fused = _fuse_stack(images, args)
        finally:
            alignment_report.reset(token)
    else:
        fused = _fuse_grouped(paths, args) if args.group_size else _fuse_stack(images, args)
    images = None
    return fused, native_metadata, frame_count, entries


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
        print(f"warning: skipping non-folder input in batch mode: {p}", file=sys.stderr)
    if not folders:
        print_error(args, Message("batch_input"))
        return EXIT_USAGE
    if args.output:
        print(f"warning: --output is ignored in batch mode (using --output-dir)", file=sys.stderr)

    planned = []
    folder_plans = []
    for folder in folders:
        is_video = os.path.isfile(folder) and is_video_file(folder)
        name = (os.path.splitext(os.path.basename(folder))[0]
                if is_video else os.path.basename(folder.rstrip("/\\"))) or "stack"
        folder_args, override = _folder_run_args(args, folder, name)
        out_path = os.path.join(args.output_dir, f"{name}{args._batch_ext}")
        results = _result_outputs(folder_args, out_path)
        folder_plans.append((folder, name, folder_args, override, out_path, results))
        planned.extend(results)
    for flag, path in (("--json", args.json), ("--alignment-report", args.alignment_report)):
        if path:
            planned.append((flag, path))
    duplicate = _first_duplicate(planned)
    if duplicate is not None:
        path, flag, earlier = duplicate
        if flag == earlier:
            print_error(args, f"two folders would write to {path}; "
                        f"rename one of them or choose another --output-dir")
        else:
            print_error(args, f"{path} would be written twice ({earlier} and {flag}); "
                        f"rename the folder or choose another --output-dir")
        return EXIT_USAGE
    try:
        folder_paths, candidates, (input_keys, input_files) = _batch_inputs(args, folders, loader)
    except Exception as exc:
        print_error(args, f"cannot list the batch inputs: {exc}")
        return EXIT_USAGE
    overlap = _first_input_overlap(planned, input_keys, input_files)
    if overlap is not None:
        flag, path = overlap
        print_error(args, Message("output_overlap", flag=flag, path=path))
    output_key = path_key(args.output_dir)
    output_is_source = any(path_key(folder) == output_key for folder in folders)
    if output_is_source:
        print_error(args, "--output-dir is also an input folder. Batch results there are discovered "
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
                print_error(args, f"output would overwrite defect mask: {out_path}")
                failures.append(name)
                continue
            _say(f"\n=== {name} ===")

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
                        print_error(args, f"cannot inspect {result_path}: {exc}", source=name)
                        failures.append(name)
                        complete = None
                        break
                    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
                        complete = False
                if complete is None:
                    continue
                if complete:
                    _say(f"skip (all requested outputs exist): {out_path}")
                    skipped_existing.append(name)
                    ok_count += 1
                    if machine is not None:
                        machine['succeeded'] = ok_count
                    continue

            if override:
                _say("config override: " + ", ".join(f"{k}={v}" for k, v in override.items()))

            def prepare_folder():
                if is_video:
                    _validate_video_input(folder_args, check_grouped=True)
                    return [], None
                paths = _folder_stack_paths(folder, loader, folder_args, folder_paths[folder])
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
                        _inspect_grouped_cli(paths, folder_args)
                    _say(f"[dry-run] frames={frames} method={folder_args.method} "
                         f"align={folder_args.align} output={out_path}")
                    ok_count += 1
                    if machine is not None:
                        machine['succeeded'] = ok_count
                except Exception as exc:
                    print_error(args, exc, source=name)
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
                        fused = _fuse_stack(images, folder_args)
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
                print_error(args, exc, source=name)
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
    _say(f"\nBatch {'validation' if args.dry_run else 'processing'} finished: "
         f"{ok_count}/{len(folders)} stacks {'validated' if args.dry_run else 'succeeded'}")
    if skipped_existing:
        _say(f"skipped (already done): {', '.join(skipped_existing)}")
    if failures:
        print("failed: " + ", ".join(failures), file=sys.stderr)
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


def _run_retouch_command(argv: List[str]) -> int:
    """Replay a checkpoint against its original base and processed frames."""
    from core.image_loader import _read_icc_profile
    from core.render_context import RenderContext, SourceFrame
    from core.source_coverage import SourceCoverage
    from utils.retouch import RetouchDocument
    from utils.retouch_checkpoint import read_checkpoint

    parser = argparse.ArgumentParser(prog="openfocus retouch")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="replay a retouch checkpoint")
    replay.add_argument("checkpoint", help="retouch checkpoint JSON or exact archive")
    replay.add_argument("--base", required=True, help="original fused base image")
    replay.add_argument("--sources", nargs="+", required=True, help="processed source images in checkpoint order")
    replay.add_argument("--output", "-o", required=True, help="output PNG or TIFF")
    args = parser.parse_args(argv)

    try:
        if os.path.splitext(args.output)[1].lower() not in (".png", ".tif", ".tiff"):
            raise ValueError("replay output must be PNG or TIFF to preserve bit depth")
        output_path = os.path.normcase(os.path.realpath(os.path.abspath(args.output)))
        for path in [args.checkpoint, args.base, *args.sources]:
            input_path = os.path.normcase(os.path.realpath(os.path.abspath(path)))
            if output_path == input_path or (os.path.exists(args.output)
                    and os.path.exists(path) and os.path.samefile(args.output, path)):
                raise ValueError("output must not overwrite the checkpoint or an input image")

        checkpoint = read_checkpoint(args.checkpoint)
        if not isinstance(checkpoint, dict) or type(checkpoint.get("version")) is not int or checkpoint["version"] not in (1, 2):
            raise ValueError("unsupported retouch checkpoint version")
        records = checkpoint.get("frames")
        if not isinstance(records, list) or len(records) != len(args.sources):
            raise ValueError("checkpoint frame count does not match --sources")

        def _recorded_ndim(fingerprint):
            shape = fingerprint.get("shape") if isinstance(fingerprint, dict) else None
            return len(shape) if isinstance(shape, list) else None

        recorded = [checkpoint.get("base"), *(r.get("image") if isinstance(r, dict) else None for r in records)]
        images = []
        for path, fingerprint in zip([args.base, *args.sources], recorded):
            if _recorded_ndim(fingerprint) == 2:
                from utils.standalone_retouch import _read_single_image
                images.append(_read_single_image(path))
                continue
            decoded = _load_images([path])
            if len(decoded) != 1:
                raise ValueError(f"expected one image in {path}")
            images.append(decoded[0])
        base, sources = images[0], images[1:]
        frames = []
        for record, image, path in zip(records, sources, args.sources):
            if not isinstance(record, dict):
                raise ValueError("invalid checkpoint frame")
            frame_id = record.get("id")
            ox, oy, aligned = record.get("offset_x"), record.get("offset_y"), record.get("aligned")
            if (not isinstance(frame_id, str) or not frame_id
                    or type(ox) is not int or type(oy) is not int or type(aligned) is not bool
                    or ox < 0 or oy < 0 or ox + image.shape[1] > base.shape[1] or oy + image.shape[0] > base.shape[0]):
                raise ValueError("invalid checkpoint frame geometry or identity")
            coverage = SourceCoverage.from_record(record.get('coverage'))
            if coverage is not None and not aligned:
                raise ValueError('invalid checkpoint source coverage')
            frames.append(SourceFrame(frame_id, os.path.basename(path), image, offset_x=ox, offset_y=oy,
                                      aligned=aligned, coverage=coverage))
        del checkpoint, records, record
        context = RenderContext("replay", "replay", (), base.shape[1], base.shape[0], base.dtype, tuple(frames))
        from core.resource_policy import require_memory
        require_memory(2 * base.nbytes)
        document = RetouchDocument(base, context)
        document.initialize_checkpoint()
        document.load_checkpoint(args.checkpoint)
        _save(args.output, document.result(), icc_profile=_read_icc_profile(args.base))
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        if is_feature_telemetry_enabled():
            _record_telemetry("retouch", **profile_stack_inputs(frames=[base]))
            _flush_telemetry()
    except (ValueError, OSError, RuntimeError, TypeError, MemoryError) as exc:
        _record_telemetry("retouch", outcome="failed", error_code=exc)
        _flush_telemetry()
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _run_recipe_command(argv: List[str]) -> int:
    """Capture or execute a portable processing recipe."""
    from core.recipes import capture_project_recipe, capture_recipe, run_recipe
    parser = argparse.ArgumentParser(prog="openfocus recipe")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="capture processing options")
    create.add_argument("file", help="recipe JSON file")
    create.add_argument("--project", help="capture settings from a project")
    run = commands.add_parser("run", help="run a recipe")
    run.add_argument("file", help="recipe JSON file")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--experimental", action="store_true", help="Allow the experimental fusion method saved in the recipe")
    run.add_argument("--legacy", action="store_true", help="Allow the legacy fusion method saved in the recipe")
    try:
        if argv and argv[0] == "create":
            args, processing = parser.parse_known_args(argv)
            (capture_project_recipe(args.file, args.project, processing)
             if args.project else capture_recipe(args.file, processing))
            return EXIT_OK
        args = parser.parse_args(argv)
        return run_recipe(args.file, dry_run=args.dry_run, experimental=args.experimental, legacy=args.legacy)
    except (ValueError, OSError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


def _machine_event(state, **fields):
    if state['broken']:
        return
    if fields.get('event') == 'start':
        state['start_emitted'] = True
        state['started_at'] = time.time()
    elif fields.get('event') == 'done':
        if not state['start_emitted'] or state['terminal_emitted']:
            return
        state['terminal_emitted'] = True
    try:
        print(json.dumps(fields, ensure_ascii=False), file=_machine_stream or sys.stdout, flush=True)
    except BrokenPipeError:
        state['broken'] = True


def _run_with_logging(argv: List[str]) -> int:
    with log_operation("cli", args=argv) as operation:
        state = None
        result = EXIT_ERROR
        try:
            args = build_parser(selected_language(argv)).parse_args(argv)
            state = args._machine_state = {
                'start_emitted': False, 'terminal_emitted': False, 'broken': False,
                'mode': 'batch' if args.output_dir is not None else 'single',
                'started_at': time.time(), 'total': 0, 'succeeded': 0,
                'failed': [], 'skipped_existing': [], 'cancelled': False,
            }
            directory = None
            if args.temp_dir is not None:
                from core.frame_storage import validate_storage_directory
                try:
                    directory = validate_storage_directory(args.temp_dir)
                except OSError as exc:
                    print_error(args, f"--temp-dir is not a writable directory: {exc}")
                    return EXIT_USAGE
            try:
                from core import scratch_registry
                scratch_registry.sweep_in_background([directory] if directory else [])
            except Exception as exc:
                _log.warning('could not start scratch sweep: %s', exc)
            from core import frame_storage, resource_policy
            from core.precision import precision_environment, precision_mode
            with precision_environment(getattr(args, 'precision', None) or precision_mode()), resource_policy.heavy_job(), frame_storage.scratch_directory(separate=True, explicit_directory=directory):
                result = _run_cli_admitted(args)
            if result == EXIT_ERROR:
                operation.fail()
            log_action("cli.exit", exit_code=result)
            return result
        except KeyboardInterrupt:
            if state is not None:
                state['cancelled'] = True
            operation.cancel()
            print("interrupted", file=sys.stderr)
            return EXIT_ERROR
        finally:
            if state is not None and state['start_emitted']:
                done = {'event': 'done', 'ok': result == EXIT_OK and not state['cancelled'],
                        'mode': state['mode'], 'exit_code': result,
                        'duration_s': round(time.time() - state['started_at'], 1)}
                if state['mode'] == 'batch':
                    done.update({key: state[key] for key in
                                 ('total', 'succeeded', 'failed', 'skipped_existing')})
                elif 'outputs' in state:
                    done['outputs'] = state['outputs']
                if state['cancelled']:
                    done.update(cancelled=True, code='cancelled', exit_code=EXIT_ERROR)
                elif result == EXIT_USAGE:
                    done['code'] = 'usage_error'
                elif result == EXIT_ERROR:
                    done['code'] = 'processing_error'
                _machine_event(state, **done)


def _storage_tile_threshold(args):
    if not getattr(args, 'tile_enabled', True):
        return None
    threshold = getattr(args, 'tile_threshold', None)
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
            exposure_match=bool(getattr(args, "exposure_match", False)),
            cleanup=bool(args.defect_mask_path or args.sensor_denoise or args.auto_defect_repair))
        assessment = assess_scratch(minimum, expected, optional, sources)
    except Exception:
        _log.info("storage preflight unavailable", exc_info=True)
        return None
    if assessment["status"] in ("advisory", "critical"):
        location = f" for {folder}" if folder is not None else ""
        directory = assessment['directory']
        where = f" in {directory}" if directory is not None else " across available volumes"
        bound = '' if directory is not None else 'at most '
        print(f"warning: low temporary storage{where}{location}: "
              f"{bound}{readable_bytes(assessment['available_bytes'])} available after the safety "
              f"reserve, an estimated {readable_bytes(assessment['required_bytes'])} needed "
              f"(an estimate; caches may be disabled or the render may fail). "
              f"Use --temp-dir DIR to choose another directory.", file=sys.stderr)
    return assessment


def _run_cli_admitted(args) -> int:
    if args.log_level is not None:
        from utils.logging_setup import session_log_path, set_log_level
        set_log_level(args.log_level)
        print(f"Log file: {session_log_path()}", file=sys.stderr)
    if args.profile_performance is None:
        return _run_cli_parsed(args)
    return _run_cli_profiled(args)


def _cli_performance_report(args, profile, outcome):
    """Finalize the CLI report once; --json and FILE share the same object."""
    report = getattr(args, '_performance_report', None)
    if report is None:
        report = profile.report(outcome)
        report['finished_at'] = performance_profile.finished_now()
        report['runtime'] = performance_profile.runtime_metadata()
        from core.resource_policy import cpu_facts
        report['runtime'].update(cpu_facts(getattr(args, 'resource_preference', 'balanced')))
        args._performance_report = report
    return report


def _run_cli_profiled(args) -> int:
    """Run with an active profile; a profiling failure never changes the exit code."""
    profile = performance_profile.PerformanceProfile()
    args._performance_profile = profile
    profile.unmeasured('source decoding runs lazily inside registration/fusion for streaming '
                       'methods; see concurrent.source_decode (summed across threads)')
    profile.unmeasured('peak live scratch bytes')
    outcome = 'failed'
    try:
        with performance_profile.active(profile):
            result = _run_cli_parsed(args)
        outcome = 'completed' if result == EXIT_OK else 'failed'
    except KeyboardInterrupt:
        outcome = 'cancelled'
        raise
    finally:
        if getattr(args, '_performance_started', False):
            try:
                report = _cli_performance_report(args, profile, outcome)
                if outcome == 'cancelled':
                    report['outcome'] = outcome
                log_action('render.performance', **performance_profile.compact(report))
                print(performance_profile.summary(report), file=sys.stderr)
                if isinstance(args.profile_performance, str):
                    _replace_text_file(args.profile_performance,
                                       performance_profile.dumps(report) + '\n', ".openfocus_profile_")
            except Exception as exc:
                print(f"warning: --profile-performance: {exc}", file=sys.stderr)
    return result


_OVERRIDE_KEYS = frozenset({
    "method", "align", "kernel", "ai_mode", "base_frame", "sort", "frame_order",
    "exposure_match", "exposure_match_rgb", "auto_defect_repair", "exposure_reference_frame",
    "sharpen_output", "sharpen_strength", "cpu", "threads", "batch_size", "downscale",
    "tile_size", "tile_overlap", "align_shift_limit", "resource_preference",
    "fusion_parameters", "registration_parameters", "auto_background", "background_mode",
    "keep_soft_parts", "watermark", "watermark_opacity", "watermark_size",
    "watermark_color", "watermark_angle", "watermark_density", "watermark_copyright",
    "watermark_font", "prefer_raw", "raw_wb", "raw_exposure", "raw_demosaic",
    "raw_highlights", "raw_color_space",
})


def _usage_fail(args, message):
    print_error(args, message)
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
                unfiltered = _list_folder_images(entry, loader, skip_companion_jpeg=False)
                protect_paths.extend(unfiltered)
                paths = _filter_companion_jpegs(unfiltered)
            elif os.path.isfile(entry):
                paths = [entry]
                protect_paths.extend(paths)
            else:
                raise FileNotFoundError(Message("missing_input", path=entry))
            all_paths.extend(paths)
            if batch_mode:
                _validate_native_paths(paths)
        _validate_native_paths(all_paths)
        destinations = [args.json, args.alignment_report, _profile_destination(args)]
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
        current_keys, current_identities = _admitted_input_keys(candidates)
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
                print(f"warning: --profile-performance: {exc}", file=sys.stderr)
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

            _replace_text_file(args.json, content, ".openfocus_summary_", before_replace)
        except Exception as exc:
            print(f"warning: --json: {exc}", file=sys.stderr)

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
                print_error(args, exc)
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
            return _run_batch(args, _emit_json, _allow_summary)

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
            _src, paths = _resolve_stack(args, video_temp)
            if is_feature_telemetry_enabled():
                single_profile = profile_stack_inputs(paths=paths, is_video=is_video_input)
            overlap = _output_over_inputs(args, args.output, paths)
            if overlap is not None:
                return _usage_fail(args, Message("output_overlap", flag=overlap[0], path=overlap[1]))
            if args.alignment_report:
                _validate_alignment_report_path(args, paths)
            _say(f"Loaded {len(paths)} image(s) from {_src}")

            if args.group_size and args.dry_run:
                _inspect_grouped_cli(paths, args)
            if args.dry_run:
                _say(f"[dry-run] method={args.method} align={args.align} frames={len(paths)} output={args.output}")
                for p in paths:
                    _say(f"[dry-run]   {p}")
                summary = {"mode": "single", "dry_run": True, "method": args.method, "align": args.align,
                           "frames": len(paths), "input": args.input, "output": args.output}
                if args.video_out:
                    _say(f"[dry-run] video={args.video_out} source={args.video_source or 'original'}")
                    summary["video_out"] = args.video_out
                _emit_json(summary)
                return EXIT_OK

            _progress(event="load", done=1, total=1, frames=len(paths))
            if args.video_out and not args.output:
                images = _load_images(paths, lazy=True, should_cancel=getattr(args, "_should_cancel", None))
                if args.video_source == "rendered":
                    args._video_frame_paths = paths
                    _fuse_stack(images, args)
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
                originals = _load_images(paths, lazy=True, should_cancel=getattr(args, "_should_cancel", None))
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
        print_error(args, exc)
        _log.exception("CLI processing failed")
        _emit_json({"mode": "batch" if batch_mode else "single", "error": str(exc)})
        if args.json_progress:
            _progress(event="error", code="processing_error", message=str(exc))
        return EXIT_ERROR


def describe_payload() -> dict:
    """Machine-readable capabilities for agents, with no optional imports."""
    from importlib.util import find_spec
    from core.control.protocol import COMMANDS, SCHEMA as CONTROL_SCHEMA

    methods = [{
        "id": s.id, "label": s.display_name, "category": s.category,
        "experimental": s.experimental, "legacy": s.legacy, "neural": s.neural,
        "order_sensitive": s.order_sensitive, "depth_map": s.depth is not None, "weights": s.weights,
        "parameters": [{"key": p.key, "default": p.default, "minimum": p.minimum, "maximum": p.maximum,
                        "step": p.step, "decimals": p.decimals, "choices": list(p.choices)}
                       for p in s.parameters],
    } for s in fusion_algorithms()]
    capabilities = {name: find_spec(pkg) is not None for name, pkg in (
        ("torch", "torch"), ("heic", "pillow_heif"), ("raw", "rawpy"), ("dtcwt", "dtcwt"), ("pyqt", "PyQt6"))}
    try:
        from utils.platform_utils import has_compute_gpu
        capabilities["gpu"] = bool(has_compute_gpu())
    except Exception:
        capabilities["gpu"] = None
    return {
        "schema": "openfocus/describe/1",
        "version": app_display_version(),
        "capabilities": capabilities,
        "methods": methods,
        "registrations": [spec.id for spec in registration_algorithms()],
        "control": {"schema": CONTROL_SCHEMA, "commands": list(COMMANDS)},
        "cli": {
            "default_method": FUSION_DEFAULT,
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
            "parameters": ["--kernel", "--ai-mode", "--align-shift-limit", "--param", "--align-param"],
            "subcommands": sorted(CLI_SUBCOMMANDS),
            "options": sorted(option for action in build_parser()._actions
                              if action.help != argparse.SUPPRESS
                              for option in action.option_strings
                              if option.startswith("--") and option != LANGUAGE_OPTION),
            "control": ["gui", "ctl <command>", "describe", "version"],
        },
    }


def _spawn_detached(command: list, cwd: str) -> subprocess.Popen:
    creation = (0x00000008 | 0x00000200) if sys.platform == "win32" else 0
    return subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creation, start_new_session=sys.platform != "win32")


def _run_gui(argv: List[str]) -> int:
    """Launch the desktop app; its control channel starts automatically."""
    control = "--control" in argv
    socket_name = None
    paths = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--control":
            control = True
        elif token in ("--socket", "--control-socket"):
            if index + 1 >= len(argv):
                print("error: --socket requires a name", file=sys.stderr)
                return EXIT_USAGE
            socket_name = argv[index + 1]
            index += 1
        elif token.startswith("-"):
            print(f"error: unknown gui option: {token}", file=sys.stderr)
            return EXIT_USAGE
        else:
            paths.append(os.path.abspath(os.path.expanduser(token)))
        index += 1
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if control or socket_name:
        from core.control.client import launch_gui
        from core.control.protocol import ControlError, discovery_path
        try:
            payload = launch_gui(socket_name, paths=paths)
        except ControlError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            if exc.hint:
                print(exc.hint, file=sys.stderr)
            return EXIT_ERROR
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        print(json.dumps({"ready": True, "socket": payload["socket"], "pid": payload["pid"],
                          "version": payload["version"], "discovery": str(discovery_path())}, ensure_ascii=False))
        return EXIT_OK
    if getattr(sys, "frozen", False):
        command, spawn_cwd = [sys.executable, *paths], os.path.dirname(os.path.abspath(sys.executable))
    else:
        entry = os.path.join(root, "main.py")
        if not os.path.isfile(entry):
            print("error: this install does not ship the desktop app (no main.py); "
                  "use the desktop build or a source checkout", file=sys.stderr)
            return EXIT_ERROR
        command, spawn_cwd = [sys.executable, entry, *paths], root
    process = _spawn_detached(command, spawn_cwd)
    print(json.dumps({"launched": True, "pid": process.pid}, ensure_ascii=False))
    return EXIT_OK


_CTL_BOOL = {"append", "linear_raw", "preview", "include", "cancel", "submit", "async", "force", "confirm"}
_CTL_INT = {"index", "depth", "steps", "x", "y", "to_x", "to_y", "delta", "roi_base_index"}
_CTL_FLOAT = {"scale"}
_CTL_JSON = {"value"}
_CTL_ARRAY = {"indices", "folders", "files", "modifiers"}


def _coerce_json(raw: str):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _extract_ctl_flags(argv: List[str]):
    flags = {"pretty": False, "launch": False, "wait": False, "timeout": 60.0}
    tokens = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("--pretty", "--launch", "--wait"):
            flags[token[2:]] = True
        elif token == "--json":
            pass
        elif token == "--timeout":
            if index + 1 >= len(argv):
                raise ValueError("--timeout requires seconds")
            flags["timeout"] = float(argv[index + 1])
            index += 1
        else:
            tokens.append(token)
        index += 1
    return flags, tokens


def _parse_json_array(raw: str, token: str):
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{token} requires a JSON array") from exc
    if not isinstance(value, list):
        raise ValueError(f"{token} requires a JSON array")
    return value


def _parse_ctl_args(tokens: List[str]) -> dict:
    args, files, parameters = {}, [], {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--args-json":
            if index + 1 >= len(tokens):
                raise ValueError("--args-json requires a JSON object")
            payload = json.loads(tokens[index + 1])
            if not isinstance(payload, dict):
                raise ValueError("--args-json must be a JSON object")
            args.update(payload)
        elif token == "--param":
            if index + 1 >= len(tokens) or "=" not in tokens[index + 1]:
                raise ValueError("--param expects KEY=VALUE")
            key, _, raw = tokens[index + 1].partition("=")
            parameters[key] = _coerce_json(raw)
        elif not token.startswith("--"):
            raise ValueError(f"Unexpected argument: {token}")
        else:
            name = token[2:].replace("-", "_")
            if name in _CTL_BOOL:
                args[name] = True
                index += 1
                continue
            if index + 1 >= len(tokens):
                raise ValueError(f"{token} requires a value")
            raw = tokens[index + 1]
            if name in _CTL_INT:
                args[name] = int(raw)
            elif name in _CTL_FLOAT:
                args[name] = float(raw)
            elif name in _CTL_JSON:
                args[name] = _coerce_json(raw)
            elif name in _CTL_ARRAY:
                args[name] = _parse_json_array(raw, token)
            elif name == "file":
                files.append(raw)
            else:
                args[name] = raw
        index += 2
    if files:
        args["files"] = files
    if parameters:
        args["parameters"] = parameters
    return args


def _wait_ctl_completion(command: str, response: dict, timeout: float) -> dict:
    from core.control.client import wait_for
    from core.control.protocol import ControlError

    result = response.get("result") or {}
    if command == "render.start":
        render_id = result.get("render_id")
        if not result.get("started") or render_id is None:
            raise ControlError("internal", "Render did not start with a render_id")

        def finished(value):
            if value.get("render_id") != render_id:
                return True
            return not value.get("busy") and value.get("state") in ("done", "error", "cancelled", "discarded", "idle")

        state = wait_for("render.state", finished, timeout=timeout)
        superseded = state.get("render_id") != render_id
        ok = not superseded and state.get("state") == "done"
        err_msg = ("Render was superseded by a newer render" if superseded
                   else state.get("error") or "The render did not finish (cancelled?)")
        payload_result = state
    elif command in ("stack.load", "project.open"):
        load_id = result.get("load_id")
        if load_id is None:
            raise ControlError("internal", "Load did not return a load_id")

        def loaded(value):
            load = value.get("load") or {}
            return load.get("id") == load_id and bool(load.get("finished"))

        frames = wait_for("stack.frames", loaded, timeout=timeout)
        error = (frames.get("load") or {}).get("error")
        ok = error is None and frames.get("count", 0) > 0
        err_msg = error or "The stack did not load"
        payload_result = frames
    else:
        return response
    reply = {"id": response.get("id", "0"), "ok": ok, "result": payload_result,
             "elapsed_ms": response.get("elapsed_ms", 0)}
    if not ok:
        reply["error"] = {"code": "internal", "message": err_msg}
    return reply


def _run_ctl(argv: List[str]) -> int:
    """Send one command to the running GUI and print its JSON response."""
    from core.control.client import launch_gui, request
    from core.control.protocol import ControlError, error_response

    try:
        flags, tokens = _extract_ctl_flags(argv)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not tokens:
        print("usage: openfocus ctl <command> [--key value ...] [--args-json OBJECT] "
              "[--pretty] [--launch] [--wait] [--timeout N]", file=sys.stderr)
        return EXIT_USAGE
    command, rest = tokens[0], tokens[1:]
    try:
        if command == "raw":
            if len(rest) != 1:
                raise ValueError("raw expects one JSON request")
            payload = json.loads(rest[0])
            if not isinstance(payload, dict) or not isinstance(payload.get("cmd"), str):
                raise ValueError("raw JSON needs a cmd string")
            command, args = payload["cmd"], payload.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("raw args must be an object")
        else:
            args = _parse_ctl_args(rest)
    except (TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    def send():
        return request(command, args, timeout=flags["timeout"])

    try:
        response = send()
    except ControlError as error:
        if flags["launch"] and error.code == "not_running":
            try:
                launch_gui(timeout=45)
                response = send()
            except ControlError as launch_error:
                response = error_response("0", launch_error)
        else:
            response = error_response("0", error)
    if flags["wait"] and response.get("ok"):
        try:
            response = _wait_ctl_completion(command, response, flags["timeout"])
        except ControlError as error:
            response = error_response("0", error)
    print(json.dumps(response, ensure_ascii=False, indent=2 if flags["pretty"] else None))
    return EXIT_OK if response.get("ok") else EXIT_ERROR


def main() -> None:
    """Console-script entry point (pip-installed ``openfocus`` command)."""
    from utils.diagnostics import install_exception_hooks
    setup_logging()
    log_session_start()
    install_exception_hooks(claim_inherited_faulthandler=True)
    sys.exit(run_cli(sys.argv[1:]))
