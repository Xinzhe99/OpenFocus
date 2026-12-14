"""Argument tables and parser construction for the headless CLI."""
import argparse

from core.algorithms import FUSION_DEFAULT, fusion_algorithms, registration_algorithms
from core.cli_i18n import CliArgumentParser, LANGUAGE_OPTION, text
from constants import LANGUAGE_PACK_ORDER, TILE_BLOCK_SIZE, TILE_OVERLAP
from utils.output_sharpen import (DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH,
                                  validate_sharpen_strength)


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
