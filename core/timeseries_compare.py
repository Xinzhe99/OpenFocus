"""Time-series comparison of raw single focus layers against batch-fused results.

Public facade and bounded-memory streaming video exporter combining
``core._timeseries_scan`` (scanning, matching, decoding, alignment, metadata) and
``core._timeseries_render`` (native annotations, layout compositing, preview).
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
import os
import tempfile
from typing import Any, Callable, Optional, Sequence

import numpy as np

from core._timeseries_render import (  # noqa: F401
    AnnotationSettings, BadgeStyle, LabelStyle, PanelAnnotator, RenderedTimepoint,
    RenderSettings, SourceCache, TimepointInfo, compose, composite_size,
    divider_width, ease_in_out, even_size, expand_text, format_frame_ranges,
    parse_frame_ranges, render_timepoint, save_comparison_frame, slice_pairs,
    wipe_position,
)
from core._timeseries_scan import (  # noqa: F401
    ALIGN_MODES, BADGE_POSITIONS, CORNERS, DEFAULT_LABEL_TEXT, DUAL_STREAM_SUFFIXES,
    HOLD_FRAMES_MAX, KIND_FOLDER, KIND_VIDEO, LAYER_MODES, LAYOUTS,
    OUTLIER_MAX_ASPECT_DEVIATION, OUTLIER_MIN_SCALE, PREVIEW_EDGE,
    TIMESTAMP_SOURCES, WIPE_MOTIONS, WIPE_PERIOD_MAX, WIPE_PERIOD_MIN,
    FusedImage, MatchedPair, MatchReport, RawStack, TimeseriesCompareCancelled,
    VideoReaderPool, common_panel_size, decode_still, filter_size_outliers,
    fit_panel, match_stacks, probe_pair_dimensions, read_raw_layer, resolve_layer,
    resolve_timepoint_meta, scaled_size, scan_and_match, scan_fused_folder,
    scan_raw_folder, still_image_extensions, to_bgr8,
)
from utils.logging_setup import get_logger

logger = get_logger(__name__)

FRAME_EXPORT_FORMATS = ("png", "jpg", "tif")

# Streaming video export
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExportPlan:
    panel_size: tuple[int, int]
    out_panel_size: tuple[int, int]
    frame_size: tuple[int, int]
    timepoints: int
    frames: int
    fps: float

    @property
    def duration(self) -> float:
        return self.frames / self.fps if self.fps else 0.0


@dataclass(frozen=True)
class ExportResult:
    paths: tuple[str, ...]
    width: int
    height: int
    fps: float
    frames: int
    timepoints: int
    backend: str
    codec: str
    skipped: tuple[tuple[str, str], ...] = ()
    scale_bar_too_small: bool = False
    frames_dir: str = ""
    saved_frames: int = 0


def default_frames_dir(output_path: str) -> str:
    """Default sibling directory for per-frame stills matching the exported video stem."""
    path = os.path.abspath(os.fspath(output_path))
    stem, _ext = os.path.splitext(path)
    return stem or f"{path}_frames"


def _safe_frame_stem(name: str) -> str:
    cleaned = "".join("_" if ch in '<>:"/\\|?*' or ord(ch) < 32 else ch for ch in str(name or "")).strip(" .")
    return cleaned or "frame"


def output_paths(output_path: str, layout: str) -> tuple[str, ...]:
    """Destination file(s); dual streams write ``<base>_single_layer`` and ``<base>_fused``."""
    path = os.path.abspath(os.fspath(output_path))
    if layout != "dual_streams":
        return (path,)
    base, ext = os.path.splitext(path)
    for suffix in DUAL_STREAM_SUFFIXES:
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    return tuple(f"{base}{suffix}{ext}" for suffix in DUAL_STREAM_SUFFIXES)


def plan_export(pairs: Sequence[MatchedPair], settings: RenderSettings, video_options: Any, *,
                hold_frames: int = 1) -> ExportPlan:
    """Fixed panel/frame geometry and frame count for a run (header dimensions only)."""
    from core.stack_video_export import RESOLUTION_PRESETS
    s, opts = settings.normalized(), video_options.normalized()
    panel = common_panel_size(pairs, s.align_mode)
    if panel is None:
        raise ValueError("no readable image dimensions")
    layout = "raw_only" if s.layout == "dual_streams" else s.layout
    comp_w, comp_h = composite_size(layout, *panel)
    limit = opts.max_edge if opts.max_edge is not None else RESOLUTION_PRESETS.get(opts.resolution, 0)
    out_panel = panel
    if limit and max(comp_w, comp_h) > limit:
        factor = limit / float(max(comp_w, comp_h))
        out_panel = scaled_size(*panel, factor)
        while max(composite_size(layout, *out_panel)) > limit and min(out_panel) > 2:
            out_panel = (max(2, out_panel[0] - 1), max(2, out_panel[1] - 1))
    frame = even_size(*composite_size(layout, *out_panel))
    hold = min(HOLD_FRAMES_MAX, max(1, int(hold_frames)))
    return ExportPlan(tuple(panel), tuple(out_panel), frame, len(pairs), len(pairs) * hold, opts.fps)


def _remove_quietly(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError as exc:
            logger.debug("Partial video cleanup failed for %s: %s", path, exc)


def _open_writers(paths: Sequence[str], temps: Sequence[str], plan: ExportPlan, opts: Any, prefer_ffmpeg: bool,
                  should_cancel: Optional[Callable[[], bool]], check_cancel: Callable[[], None]) -> list:
    from core import stack_video_export as sve
    spec = opts.format_spec
    ffmpeg_exe = sve.find_ffmpeg_exe() if prefer_ffmpeg else None
    choices = sve.available_video_codecs(spec.id, ffmpeg_exe=ffmpeg_exe)
    codec = sve.auto_video_codec(spec.id, choices) if opts.codec == "auto" else opts.codec
    if codec is None and (opts.custom_crf is not None or opts.bitrate_kbps is not None):
        raise RuntimeError(sve._codec_unavailable_message(sve._default_video_codec(spec.id)))
    if codec is not None and codec not in choices:
        raise RuntimeError(sve._codec_unavailable_message(codec))
    width, height = plan.frame_size
    threads = max(2, min(8, (os.cpu_count() or 4) // max(1, len(temps))))
    writers = []
    try:
        for temp in temps:
            writers.append(
                sve._FfmpegVideoWriter(ffmpeg_exe, temp, width, height, plan.fps, spec, opts, codec, threads,
                                       should_cancel=should_cancel)
                if ffmpeg_exe is not None and codec is not None
                else sve._OpenCvVideoWriter(temp, width, height, plan.fps, spec, check_cancel=check_cancel)
            )
    except BaseException:
        for writer in writers:
            writer.abort()
        raise
    return writers


def _prefetch(count: int, produce: Callable[[int], Any], check_cancel: Callable[[], None], workers: int):
    """Yield ``produce(i)`` in order with at most ``workers`` timepoints in flight."""
    if workers <= 1:
        for index in range(count):
            check_cancel()
            yield index, produce(index)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-timeseries") as pool:
        pending = deque((i, pool.submit(produce, i)) for i in range(min(workers, count)))
        submitted = len(pending)
        try:
            while pending:
                check_cancel()
                index, future = pending.popleft()
                result = future.result()
                if submitted < count:
                    pending.append((submitted, pool.submit(produce, submitted)))
                    submitted += 1
                yield index, result
                del result, future
        finally:
            for _, future in pending:
                future.cancel()


def export_comparison_video(
    pairs: Sequence[MatchedPair], output_path: str, settings: RenderSettings, video_options: Any = None, *,
    hold_frames: int = 1, progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None, prefer_ffmpeg: bool = True, max_workers: Optional[int] = None,
    save_frames: bool = False, frames_dir: Optional[str] = None, frame_format: str = "png",
) -> ExportResult:
    """Stream one timepoint at a time into the native encoder; partial files are removed on failure."""
    from core.frame_storage import require_disk_space
    from core.stack_video_export import VideoExportCancelled, VideoExportOptions, VideoTiming, _estimate_output_disk_bytes
    from utils.file_modes import apply_destination_mode
    from utils.image_utils import imwrite_auto

    def check_cancel() -> None:
        if should_cancel is not None and should_cancel():
            raise VideoExportCancelled()

    if not pairs:
        raise ValueError("no matched timepoints to export")
    s = settings.normalized()
    opts = (video_options or VideoExportOptions()).normalized()
    plan = plan_export(pairs, s, opts, hold_frames=hold_frames)
    hold = plan.frames // max(1, plan.timepoints)
    paths = output_paths(output_path, s.layout)
    dest_dir = os.path.dirname(paths[0]) or os.getcwd()
    os.makedirs(dest_dir, exist_ok=True)
    target_frames_dir = ""
    frame_ext = str(frame_format or "png").lower().lstrip(".")
    if frame_ext not in FRAME_EXPORT_FORMATS:
        frame_ext = "png"
    if save_frames:
        target_frames_dir = os.path.abspath(os.fspath(frames_dir)) if frames_dir else default_frames_dir(output_path)
        os.makedirs(target_frames_dir, exist_ok=True)
    timing = VideoTiming(plan.fps, plan.frames, 0, 0)
    require_disk_space(len(paths) * _estimate_output_disk_bytes(timing, *plan.frame_size, opts), directory=dest_dir)
    check_cancel()

    temps: list[str] = []
    for _ in paths:
        handle, temp = tempfile.mkstemp(suffix=opts.format_spec.extension, prefix=".openfocus-video-", dir=dest_dir)
        os.close(handle)
        temps.append(temp)
    writers: list = []
    layout = s.layout
    dual = layout == "dual_streams"
    wipe = layout == "wipe"
    # Static per-run geometry (scale-bar layout, fonts, margins) is planned exactly once.
    annotator = PanelAnnotator(*plan.out_panel_size, s.annotations, px_scale=plan.panel_size[0] / float(plan.out_panel_size[0]))
    render_settings = replace(s, layout="side_by_side" if dual else layout)
    workers = min(6, max(2, (os.cpu_count() or 2) // 2)) if max_workers is None else max(1, int(max_workers))
    skipped: list[tuple[str, str]] = []
    frame_pad = max(4, len(str(max(1, plan.timepoints))))

    def produce(index: int):
        pair = pairs[index]
        try:
            return render_timepoint(pair, render_settings, number=index + 1, total=plan.timepoints,
                                    panel_size=plan.panel_size, out_size=plan.out_panel_size,
                                    annotator=annotator, should_cancel=should_cancel)
        except (VideoExportCancelled, TimeseriesCompareCancelled):
            raise
        except Exception as exc:
            logger.warning("Time-series timepoint %s skipped: %s", pair.name, exc)
            return exc

    written = 0
    tp_written = 0
    saved_frames = 0
    buffers: list[Optional[np.ndarray]] = [None, None]
    try:
        writers = _open_writers(paths, temps, plan, opts, prefer_ffmpeg, should_cancel, check_cancel)
        if progress_callback is not None:
            progress_callback(0, plan.frames)
        with closing(_prefetch(len(pairs), produce, check_cancel, workers)) as stream:
            for index, item in stream:
                if isinstance(item, Exception):
                    skipped.append((pairs[index].name, str(item)))
                    continue
                raw, fused = item.raw, item.fused
                del item
                tp_written += 1
                stem = _safe_frame_stem(pairs[index].name) if target_frames_dir else ""
                for rep in range(hold):
                    check_cancel()
                    if dual:
                        buffers[0] = compose("raw_only", raw, None, out=buffers[0])
                        buffers[1] = compose("fused_only", None, fused, out=buffers[1])
                        writers[0].write(buffers[0])
                        writers[1].write(buffers[1])
                        if target_frames_dir and rep == 0:
                            prefix = f"{tp_written:0{frame_pad}d}_{stem}"
                            for suffix, buf in zip(DUAL_STREAM_SUFFIXES, buffers):
                                out_img = os.path.join(target_frames_dir, f"{prefix}{suffix}.{frame_ext}")
                                if not imwrite_auto(out_img, buf):
                                    raise OSError(f"Failed to write comparison frame: {out_img}")
                                saved_frames += 1
                    else:
                        split = wipe_position(written, plan.fps, s.wipe_period, s.wipe_motion, s.wipe_split) if wipe else 0.5
                        buffers[0] = compose(layout, raw, fused, split=split, swap_sides=s.swap_sides, out=buffers[0])
                        writers[0].write(buffers[0])
                        if target_frames_dir and rep == 0:
                            out_img = os.path.join(target_frames_dir, f"{tp_written:0{frame_pad}d}_{stem}.{frame_ext}")
                            if not imwrite_auto(out_img, buffers[0]):
                                raise OSError(f"Failed to write comparison frame: {out_img}")
                            saved_frames += 1
                    written += 1
                    if progress_callback is not None:
                        progress_callback(written, plan.frames)
        if not written:
            raise ValueError(skipped[0][1] if skipped else "no frames were rendered")
        check_cancel()
        for writer in writers:
            writer.close()
        check_cancel()
        for temp in temps:
            if not os.path.isfile(temp) or os.path.getsize(temp) <= 0:
                raise OSError("Video encoder produced an empty output file")
        for temp, dest in zip(temps, paths):
            apply_destination_mode(temp, dest)
            os.replace(temp, dest)
        temps = []
        frame_w, frame_h = plan.frame_size
        return ExportResult(paths, frame_w, frame_h, plan.fps, written, len(pairs) - len(skipped),
                            writers[0].backend, writers[0].codec, tuple(skipped), annotator.scale_bar_too_small,
                            frames_dir=target_frames_dir, saved_frames=saved_frames)
    except TimeseriesCompareCancelled as exc:
        for writer in writers:
            writer.abort()
        raise VideoExportCancelled() from exc
    except BaseException:
        for writer in writers:
            writer.abort()
        raise
    finally:
        for temp in temps:
            _remove_quietly(temp)
