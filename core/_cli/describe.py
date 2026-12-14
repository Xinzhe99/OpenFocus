"""`openfocus describe`: machine-readable capabilities payload."""
import argparse

from core.algorithms import FUSION_DEFAULT, fusion_algorithms, registration_algorithms
from core.cli_i18n import LANGUAGE_OPTION
from core._cli.parser import build_parser
from constants import CLI_SUBCOMMANDS, app_display_version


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
