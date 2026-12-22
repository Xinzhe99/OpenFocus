"""Execution-argument validation and algorithm-parameter resolution."""
import argparse
import json
import math
import os

from core.algorithms import (STACK_CROP_ALIGNMENTS, get_fusion, get_registration,
                             resolve_fusion_parameters, resolve_registration_parameters)
from core.cli_i18n import Message
from core._cli.background import _resolve_watermark_cfg
from core._cli.runtime import VALID_FORMATS, _normalize_kernel
from core._cli.spec import build_parser
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength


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
        if not isinstance(value, str):
            raise ValueError(f"invalid {name}: {value!r}")
        allowed = actions[name].choices
        if name == 'align' and value in STACK_CROP_ALIGNMENTS:
            if args.output or args.output_dir or not args.video_out or args.video_source != 'rendered':
                raise ValueError(f"--align {value} is only supported for rendered video export (--video-out with --video-source rendered)")
        elif value not in allowed:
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
    stack_crop = args.align in STACK_CROP_ALIGNMENTS
    if not stack_crop:
        get_registration(args.align)
    declared = {parameter.key for parameter in spec.parameters}
    values = {}
    if getattr(args, "kernel", None) is not None:
        if "kernel_size" not in declared:
            raise ValueError("--kernel is not available for this method; use --radius/-r for OpenFocus A/B")
        default = next(parameter.default for parameter in spec.parameters if parameter.key == "kernel_size")
        values["kernel_size"] = _normalize_kernel(args.kernel, default)
    for attr, param_key, flag in (
        ("radius", "radius", "--radius"),
        ("smoothing", "smoothing", "--smoothing"),
        ("feather", "feather", "--feather"),
    ):
        if (shortcut := getattr(args, attr, None)) is not None:
            if param_key not in declared:
                raise ValueError(f"{flag} is not available for method '{args.method}'")
            values[param_key] = shortcut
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
        if stack_crop:
            if alignment:
                raise ValueError(f"--align {args.align} does not accept registration parameters")
            args._registration_parameters = {}
        else:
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


def _cli_feature(args):
    return "align" if args.method == "none" else "fusion"
