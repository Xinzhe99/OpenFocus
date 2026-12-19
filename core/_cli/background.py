"""Auto-background replacement and scale/watermark configuration."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import time

from core._cli.runtime import facade


def _apply_background_stage(args, fused):
    if not getattr(args, "auto_background", None):
        return fused, None, None
    background = _auto_background(args, fused)
    return background.image, fused, background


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
        resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
        use_gpu=not getattr(args, 'cpu', False), progress=progress)
    if result.changed:
        facade()._say(f"Auto background ({args.auto_background} -> {result.preset_used}, "
             f"{args.background_mode}): frame {result.background_frame + 1} of "
             f"{len(args._depth_frames)}, subject {result.subject_fraction:.0%} of the image "
             f"[{time.time() - t0:.1f}s]")
    else:
        facade()._say(f"Auto background: the subject covers {result.subject_fraction:.0%} of the image "
             f"(a ground-level scene), so the background was left as stacked "
             f"[{time.time() - t0:.1f}s]")
    return result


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
