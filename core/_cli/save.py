"""Result writing: still images, native DNG, background extras and stack outputs."""
import os
import sys
from typing import List

from core._cli.background import _resolve_scale_cfg, _resolve_watermark_cfg
from core._cli.common import _export_telemetry, _record_telemetry, facade
from core._cli.outputs import _depth_out_path, _extra_out_path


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
    icc_profile = getattr(args, '_output_icc_profile', b'')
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
        outputs = [(overlay, missing_data_overlay(result.image, result.missing))]
        outputs += [(f"{stem}-{name}.png", layer) for name, layer, _c in result.missing.layers()]
        for path, image in outputs:
            if not imwrite_auto(path, image, icc_profile=icc_profile if path == overlay else b''):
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
