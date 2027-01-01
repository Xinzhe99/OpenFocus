"""Output planning, collision protection, reports, and image/DNG writing."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import json
import os
import sys
import time
from typing import List, Optional

from core.algorithms import get_fusion
from core._cli.args import _merge_override_args
from core._cli.background import _resolve_scale_cfg, _resolve_watermark_cfg
from core._cli.fusion import _method_weights
from core._cli.inputs import _filter_companion_jpegs
from core._cli.runtime import (
    _export_telemetry, _normalize_kernel, _record_telemetry, facade, json_file_destination,
)
from utils.path_identity import file_identity, path_key


def _depth_out_path(args, fused_out: str) -> str:
    dm = args.depth_map
    if isinstance(dm, str) and dm:
        return dm
    stem, _ = os.path.splitext(fused_out)
    return stem + "_depth.png"


def _validate_alignment_report_path(args, paths=()):
    from utils.path_identity import same_path

    protected = [*args.input, *paths, args.output, json_file_destination(args), args.dust_map,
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
    facade()._replace_text_file(path, json.dumps(payload, ensure_ascii=False, indent=2,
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
            resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            use_gpu=not args.cpu)
    if not imwrite_auto(path, colorize(idx, args.depth_colormap), should_cancel=should_cancel):
        raise RuntimeError(f"Failed to write depth map: {path}")
    facade()._say(f"Depth map ({args.depth_colormap}) saved: {path} "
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
    outputs = facade()._result_outputs(args, fused_out)
    for flag, path in (("--json", json_file_destination(args)),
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
            candidates.extend(facade()._list_folder_images(entry, loader, skip_companion_jpeg=False))
        else:
            candidates.append(entry)
    return candidates, facade()._admitted_input_keys(candidates)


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
                extra.extend(facade()._list_folder_images(entry, loader, skip_companion_jpeg=False))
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
            all_folder = facade()._list_folder_images(folder, loader, skip_companion_jpeg=False)
            skip_companion = bool(getattr(folder_args, "prefer_raw", False) or getattr(folder_args, "native_raw", False))
            folder_paths[folder] = _filter_companion_jpegs(all_folder) if skip_companion else all_folder
            candidates.extend(all_folder)
        candidates.extend((getattr(folder_args, "dust_map", None),
                           getattr(folder_args, "defect_mask_path", None),
                           getattr(folder_args, "config", None)))
    return folder_paths, candidates, facade()._admitted_input_keys(candidates)


def _folder_run_args(args, folder: str, name: str):
    """The namespace one batch folder runs with (per-folder --config merge)."""
    overrides = getattr(args, "_folder_overrides", None) or {}
    override = overrides.get(name) or overrides.get(folder)
    if not override:
        return args, None
    return _merge_override_args(args, override), override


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
            facade()._say("warning: developed TIFF/PNG color is approximate; profile "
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


def _write_stack_outputs(args, fused, stacked, background, paths, out_path, *,
                         native_metadata=None, exif=None, develop_settings=None,
                         telemetry_profile=None, progress_save=False):
    scale_cfg = _resolve_scale_cfg(args, paths)
    watermark_cfg = _resolve_watermark_cfg(args)
    icc_profile = getattr(args, "_output_icc_profile", b"")
    cancel = getattr(args, "_should_cancel", None)
    if args.native_raw:
        _save_native(out_path, fused, native_metadata, scale_cfg, exif=exif,
                     watermark_cfg=watermark_cfg, should_cancel=cancel,
                     develop_settings=develop_settings)
    else:
        _save(out_path, fused, scale_cfg, icc_profile, exif=exif,
              watermark_cfg=watermark_cfg, should_cancel=cancel)
    facade()._say(f"Saved: {out_path}")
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
        facade()._save_depth(args, out_path)
        outputs.append(_depth_out_path(args, out_path))
        _record_telemetry("depth_map", fusion_method=args.method, align_method=args.align, **extra_profile)
    return outputs


def _save_background_extras(args, fused_out, stacked, result, scale_cfg, icc_profile,
                            exif=None, watermark_cfg=None, should_cancel=None) -> List[str]:
    """Write --save-stacked / --missing-data-map files; returns their paths."""
    written = []
    if getattr(args, "save_stacked", None):
        path = _extra_out_path(args.save_stacked, fused_out, "_stacked")
        _save(path, stacked, scale_cfg, icc_profile, exif=exif,
              watermark_cfg=watermark_cfg, should_cancel=should_cancel)
        facade()._say(f"Saved stacked result: {path}")
        written.append(path)
    if getattr(args, "missing_data_map", None):
        from core.background_fill import missing_data_overlay
        from utils.image_utils import imwrite_auto
        overlay = _extra_out_path(args.missing_data_map, fused_out, "_missing", ".png")
        os.makedirs(os.path.dirname(os.path.abspath(overlay)), exist_ok=True)
        stem = overlay[:-4]
        from core.raw_look import finish_raw_look, finished_profile
        shown, icc_profile = finish_raw_look(result.image, icc_profile), finished_profile(icc_profile)
        outputs = [(overlay, missing_data_overlay(shown, result.missing))]
        outputs += [(f"{stem}-{name}.png", layer) for name, layer, _c in result.missing.layers()]
        for path, image in outputs:
            if not imwrite_auto(path, image, icc_profile=icc_profile if path == overlay else b""):
                raise RuntimeError(f"Failed to write missing-data map: {path}")
            written.append(path)
        facade()._say(f"Missing-data map saved: {overlay} (+{len(outputs) - 1} masks)")
    return written


def _save(path: str, fused, scale_cfg=None, icc_profile=b"", exif=None,
          watermark_cfg=None, should_cancel=None) -> None:
    """Write a result; `exif` None embeds the single-stack source EXIF."""
    from utils.image_utils import imwrite_auto
    from core.registration import RegistrationCancelled

    with _export_telemetry("export_image"):
        if should_cancel is not None and should_cancel():
            raise KeyboardInterrupt
        if fused.ndim == 3 and fused.shape[2] == 4:
            if os.path.splitext(path)[1].lower() != ".png":
                raise ValueError("Transparent output requires a PNG file")
            if scale_cfg:
                raise ValueError("Scale bars are not supported on transparent output")
        out_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(out_dir, exist_ok=True)
        from core.raw_look import finish_raw_look, finished_profile
        fused, icc_profile = finish_raw_look(fused, icc_profile), finished_profile(icc_profile)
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
