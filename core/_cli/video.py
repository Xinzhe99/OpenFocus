"""Video input materialization and video export."""
import os
from contextlib import contextmanager

from core.algorithms import get_registration
from core.cli_i18n import Message
from core._cli.background import _resolve_scale_cfg, _resolve_watermark_cfg
from core._cli.runtime import _export_telemetry, facade
from utils import performance_profile
from utils.logging_setup import get_logger

_log = get_logger(__name__)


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
                    spec = get_registration(args.align)
                    from locales import trans
                    translated = trans.t(spec.label_key)
                    method_label = translated if translated and translated != spec.label_key else (spec.file_tag or spec.id)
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

    from core.raw_look import finish_frame, pixel_look
    look = getattr(args, "_output_icc_profile", b"")
    frames = [finish_frame(frame, pixel_look(frame, look)) for frame in frames]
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
    facade()._say(f"Saved video: {args.video_out} ({result.frame_count} frames)")
    args._progress(event="save", output=args.video_out, kind="video")
