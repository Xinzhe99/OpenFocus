"""Streaming, bounded-memory video exporter for OpenFocus image stacks.

Supports H.264, HEVC, lossless H.264, ProRes 422, MJPEG, VP9 and VP8 via
FFmpeg's raw BGR pipe, with OpenCV fallback for the standard format choices.

Performance and resource bounds:
- Bounded producer-consumer pipeline (``ThreadPoolExecutor`` + sliding lookahead
  window) overlaps frame decode/develop/annotate/resize with encoding while
  keeping in-flight buffers downscaled to target ``uint8`` resolution.
- Zero ``SOURCE_CACHE`` growth via ``without_source_cache_growth()`` on every
  producer thread.
- RAW proxy fast path (``decode_raw_rgb_proxy`` with ``half_size=True``) when
  exporting unaltered RAW ``SourceFrame`` inputs at ``<= half`` sensor size.
- Prepared frames are reused across repeat passes when they fit within a
  conservative RAM cap. Holds always reuse the current frame.
- Pre-flight RAM (``require_memory``) and destination disk space
  (``require_disk_space``) admission, plus atomic temp-file replacement.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from math import isfinite
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import cv2
import numpy as np

from core.frame_storage import storage_directory
from utils.logging_setup import get_logger

logger = get_logger(__name__)

FPS_MIN: float = 0.5
FPS_MAX: float = 120.0
DEFAULT_FPS: float = 15.0
FPS_PRESETS: tuple[int, ...] = (5, 10, 15, 24, 30, 60)
VIDEO_DURATION_MIN = 0.01
VIDEO_DURATION_MAX = 86400.0
VIDEO_HOLD_MAX = 60.0
VIDEO_LOOPS_MAX = 99
VIDEO_STRIDE_MAX = 100000
VIDEO_BITRATE_MAX = 1000000

QUALITY_PRESETS: tuple[str, ...] = ("high", "balanced", "compact")
PLAYBACK_MODES: tuple[str, ...] = ("forward", "ping_pong", "reverse")
RESOLUTION_PRESETS: dict[str, int] = {
    "original": 0,
    "4k": 3840,
    "1080p": 1920,
    "720p": 1280,
}
RESOLUTION_ORDER: tuple[str, ...] = ("original", "4k", "1080p", "720p")

_REPLAY_CACHE_HARD_CAP_BYTES = 256 * 1024 * 1024
_STDERR_RING_LIMIT_BYTES = 8192
_JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))
_SUPPORTED_VIDEO_EXTS = frozenset((".mp4", ".mov", ".mkv", ".avi", ".webm"))


@dataclass(frozen=True)
class VideoFormatSpec:
    """Descriptor for one supported output video container."""

    id: str
    extension: str
    muxer: str
    label_key: str
    fallback_label_key: str
    file_filter: str
    cv2_fourccs: tuple[str, ...]
    quality_values: dict[str, int]
    is_mjpeg: bool = False


VIDEO_FORMAT_SPECS: dict[str, VideoFormatSpec] = {
    "mp4": VideoFormatSpec(
        id="mp4",
        extension=".mp4",
        muxer="mp4",
        label_key="video_fmt_mp4",
        fallback_label_key="video_fmt_mp4_opencv",
        file_filter="MP4 Video (*.mp4)",
        cv2_fourccs=("mp4v", "avc1", "H264"),
        quality_values={"high": 16, "balanced": 20, "compact": 26},
    ),
    "mov": VideoFormatSpec(
        id="mov",
        extension=".mov",
        muxer="mov",
        label_key="video_fmt_mov",
        fallback_label_key="video_fmt_mov_opencv",
        file_filter="MOV Video (*.mov)",
        cv2_fourccs=("mp4v", "avc1"),
        quality_values={"high": 16, "balanced": 20, "compact": 26},
    ),
    "mkv": VideoFormatSpec(
        id="mkv",
        extension=".mkv",
        muxer="matroska",
        label_key="video_fmt_mkv",
        fallback_label_key="video_fmt_mkv_opencv",
        file_filter="MKV Video (*.mkv)",
        cv2_fourccs=("mp4v", "MJPG", "XVID"),
        quality_values={"high": 16, "balanced": 20, "compact": 26},
    ),
    "avi": VideoFormatSpec(
        id="avi",
        extension=".avi",
        muxer="avi",
        label_key="video_fmt_avi",
        fallback_label_key="video_fmt_avi_opencv",
        file_filter="AVI Video (*.avi)",
        cv2_fourccs=("MJPG", "XVID"),
        quality_values={"high": 2, "balanced": 4, "compact": 7},
        is_mjpeg=True,
    ),
    "webm": VideoFormatSpec(
        id="webm",
        extension=".webm",
        muxer="webm",
        label_key="video_fmt_webm",
        fallback_label_key="video_fmt_webm_opencv",
        file_filter="WebM Video (*.webm)",
        cv2_fourccs=("VP90", "VP80"),
        quality_values={"high": 24, "balanced": 31, "compact": 38},
    ),
}
VIDEO_FORMAT_ORDER: tuple[str, ...] = ("mp4", "mov", "mkv", "avi", "webm")
_CONTAINER_CODECS = {
    "mp4": ("h264", "hevc", "h264_lossless"),
    "mov": ("h264", "hevc", "h264_lossless", "prores"),
    "mkv": ("h264", "hevc", "h264_lossless"),
    "avi": ("mjpeg",),
    "webm": ("vp9", "vp8"),
}
_CODEC_ENCODERS = {
    "h264": "libx264",
    "hevc": "libx265",
    "h264_lossless": "libx264rgb",
    "prores": "prores_ks",
    "mjpeg": "mjpeg",
    "vp9": "libvpx-vp9",
    "vp8": "libvpx",
}
_CODEC_CRF_LIMITS = {"h264": 51, "hevc": 51, "vp9": 63, "vp8": 63}


def compatible_video_codecs(container: str) -> tuple[str, ...]:
    """List the explicit encoders offered for a container, regardless of availability."""
    return _CONTAINER_CODECS[container]


def _codecs_for_encoders(container: str, encoders: frozenset[str]) -> tuple[str, ...]:
    return tuple(codec for codec in compatible_video_codecs(container) if _CODEC_ENCODERS[codec] in encoders)


def video_codec_crf_limit(container: str, codec: str) -> Optional[int]:
    codecs = _CONTAINER_CODECS[container]
    if codec == "auto":
        codec = codecs[0]
    return _CODEC_CRF_LIMITS.get(codec) if codec in codecs else None


def available_video_codecs(container: str, *, ffmpeg_exe: Optional[str]) -> tuple[str, ...]:
    """Return the default and supported explicit encoder choices for a container."""
    encoders = _ffmpeg_video_encoders(ffmpeg_exe) if ffmpeg_exe else frozenset()
    return ("auto", *_codecs_for_encoders(container, encoders))


def _bounded_number(value, low, high, default):
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, numeric)) if isfinite(numeric) else default


def auto_video_codec(container: str, choices: Sequence[str]) -> Optional[str]:
    """Select the compatible default encoder, or leave the container to OpenCV."""
    default = _CONTAINER_CODECS[container][0]
    if default in choices:
        return default
    return "vp8" if container == "webm" and "vp8" in choices else None


@dataclass(frozen=True)
class VideoEncoderCapabilities:
    has_ffmpeg: bool
    ffmpeg_encoders: frozenset[str]
    opencv_containers: frozenset[str]

    def ffmpeg_codecs(self, container: str) -> tuple[str, ...]:
        return _codecs_for_encoders(container, self.ffmpeg_encoders)


def probe_video_encoder_capabilities(*, prefer_ffmpeg: bool = True) -> VideoEncoderCapabilities:
    """Discover the effective executable and test Auto's local fallback off the UI thread."""
    executable = find_ffmpeg_exe() if prefer_ffmpeg else None
    encoders = _ffmpeg_video_encoders(executable) if executable else frozenset()
    fallback_containers = frozenset(
        container for container in VIDEO_FORMAT_ORDER
        if auto_video_codec(container, _codecs_for_encoders(container, encoders)) is None
        and _opencv_video_available(container)
    )
    return VideoEncoderCapabilities(executable is not None, encoders, fallback_containers)


class VideoExportCancelled(Exception):
    """Raised when a stack video export is cancelled."""


@dataclass(frozen=True)
class VideoExportOptions:
    """User-configurable options for stack video export."""

    fps: float = DEFAULT_FPS
    container: str = "mp4"
    quality: str = "balanced"
    resolution: str = "original"
    playback_mode: str = "forward"
    max_edge: Optional[int] = None
    skip_unchecked: bool = True
    stride: int = 1
    target_duration: Optional[float] = None
    first_hold: float = 0.0
    last_hold: float = 0.0
    loops: int = 1
    codec: str = "auto"
    custom_crf: Optional[int] = None
    bitrate_kbps: Optional[int] = None
    progress_bar: bool = False
    filename_timestamp: bool = False

    def normalized(self) -> "VideoExportOptions":
        fps_val = round(_bounded_number(self.fps, FPS_MIN, FPS_MAX, DEFAULT_FPS), 3)

        container = str(self.container or "mp4").strip().lower().lstrip(".")
        if container not in VIDEO_FORMAT_SPECS:
            container = "mp4"

        quality = str(self.quality or "balanced").strip().lower()
        if quality not in QUALITY_PRESETS:
            quality = "balanced"

        resolution = str(self.resolution or "original").strip().lower()
        if resolution not in RESOLUTION_PRESETS:
            resolution = "original"

        playback_mode = str(self.playback_mode or "forward").strip().lower()
        if playback_mode not in PLAYBACK_MODES:
            playback_mode = "forward"

        max_edge = self.max_edge
        if max_edge is not None:
            try:
                max_edge = max(0, int(max_edge))
            except (TypeError, ValueError):
                max_edge = None

        codec = str(self.codec or "auto").strip().lower()
        if codec not in _CODEC_ENCODERS:
            codec = "auto"
        crf_limit = _CODEC_CRF_LIMITS.get(codec) if codec != "auto" else video_codec_crf_limit(container, codec)
        bitrate = crf = None
        if crf_limit is not None:
            if self.bitrate_kbps is not None:
                bitrate = int(_bounded_number(self.bitrate_kbps, 1, VIDEO_BITRATE_MAX, 1))
            elif self.custom_crf is not None:
                crf = int(_bounded_number(self.custom_crf, 0, crf_limit, min(20, crf_limit)))
        return VideoExportOptions(
            fps=fps_val,
            container=container,
            quality=quality,
            resolution=resolution,
            playback_mode=playback_mode,
            max_edge=max_edge,
            skip_unchecked=bool(self.skip_unchecked),
            stride=int(_bounded_number(self.stride, 1, VIDEO_STRIDE_MAX, 1)),
            target_duration=_bounded_number(self.target_duration, VIDEO_DURATION_MIN, VIDEO_DURATION_MAX, None),
            first_hold=_bounded_number(self.first_hold, 0.0, VIDEO_HOLD_MAX, 0.0),
            last_hold=_bounded_number(self.last_hold, 0.0, VIDEO_HOLD_MAX, 0.0),
            loops=int(_bounded_number(self.loops, 1, VIDEO_LOOPS_MAX, 1)),
            codec=codec,
            custom_crf=crf,
            bitrate_kbps=bitrate,
            progress_bar=bool(self.progress_bar),
            filename_timestamp=bool(self.filename_timestamp),
        )

    @property
    def format_spec(self) -> VideoFormatSpec:
        return VIDEO_FORMAT_SPECS[self.normalized().container]


@dataclass(frozen=True)
class VideoExportResult:
    """Metadata returned after a successful stack video export."""

    output_path: str
    backend: str
    codec: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    used_ping_pong_cache: bool = False
    raw_proxy_frames: int = 0


def format_spec_for(container: str) -> VideoFormatSpec:
    """Return the ``VideoFormatSpec`` for a container id or file extension."""
    key = str(container or "mp4").strip().lower().lstrip(".")
    if key not in VIDEO_FORMAT_SPECS:
        raise ValueError(f"Unsupported video container: {container!r}")
    return VIDEO_FORMAT_SPECS[key]


def smart_default_resolution(src_width: int, src_height: int) -> str:
    """Default to 1080p when source exceeds 1920px on the long edge, else Original."""
    return "1080p" if max(int(src_width), int(src_height)) > 1920 else "original"


def compute_output_dimensions(
    src_width: int,
    src_height: int,
    resolution: str = "original",
    *,
    max_edge: Optional[int] = None,
) -> tuple[int, int, bool]:
    """Compute even-aligned output dimensions ``(out_w, out_h, even_adjusted)``.

    H.264/VP9 ``yuv420p`` requires even width and height (``>= 2``).
    - When keeping original size (or source already fits within ``limit``),
      odd dimensions are padded by +1px (reported via ``even_adjusted=True``).
    - When downscaling to ``limit`` (4K/1080p/720p), scaled dimensions are
      rounded to the nearest even integer ``>= 2`` and ``<= limit``.
    """
    sw = max(1, int(src_width))
    sh = max(1, int(src_height))
    limit = (
        max(0, int(max_edge))
        if max_edge is not None
        else RESOLUTION_PRESETS.get(str(resolution or "original").lower(), 0)
    )
    if limit <= 0 or max(sw, sh) <= limit:
        out_w = max(2, sw + (sw & 1))
        out_h = max(2, sh + (sh & 1))
        even_adjusted = (out_w != sw) or (out_h != sh)
        return out_w, out_h, even_adjusted

    even_limit = max(2, limit - (limit & 1))
    scale = even_limit / float(max(sw, sh))
    raw_w = max(2, int(round(sw * scale)))
    raw_h = max(2, int(round(sh * scale)))

    def _to_even(val: int, cap: int) -> int:
        if val % 2 == 0:
            return max(2, min(cap, val))
        up = val + 1
        if up <= cap:
            return max(2, up)
        return max(2, val - 1)

    out_w = _to_even(raw_w, even_limit)
    out_h = _to_even(raw_h, even_limit)
    even_adjusted = (out_w != raw_w) or (out_h != raw_h)
    return out_w, out_h, even_adjusted


def build_playback_indices(num_frames: int, playback_mode: str = "forward") -> list[int]:
    """Build deterministic source-frame index sequence for the playback mode.

    - ``forward``: ``0 .. N-1``
    - ``reverse``: ``N-1 .. 0``
    - ``ping_pong``: ``0 .. N-1`` followed by ``N-2 .. 1`` (seamless loop)
    """
    n = max(0, int(num_frames))
    if n == 0:
        return []
    mode = str(playback_mode or "forward").strip().lower()
    if mode == "reverse":
        return list(range(n - 1, -1, -1))
    if mode == "ping_pong":
        if n <= 2:
            return list(range(n))
        return list(range(n)) + list(range(n - 2, 0, -1))
    return list(range(n))


def effective_frame_count(num_frames: int, playback_mode: str = "forward") -> int:
    """Total output frame count after applying playback mode."""
    n = max(0, int(num_frames))
    if n == 0:
        return 0
    mode = str(playback_mode or "forward").strip().lower()
    if mode == "ping_pong" and n >= 3:
        return 2 * n - 2
    return n


def compute_duration_seconds(
    num_frames: int,
    fps: float,
    playback_mode: str = "forward",
) -> float:
    """Compute output video duration in seconds."""
    count = effective_frame_count(num_frames, playback_mode)
    rate = max(FPS_MIN, float(fps or DEFAULT_FPS))
    return count / rate


@dataclass(frozen=True)
class VideoTiming:
    fps: float
    frame_count: int
    first_hold_frames: int
    last_hold_frames: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps


def plan_video_timing(eligible_count: int, options: VideoExportOptions) -> VideoTiming:
    """Plan output timing from the eligible count before applying stride."""
    opts = options.normalized()
    sampled_count = (max(0, eligible_count) + opts.stride - 1) // opts.stride
    moving_frames = effective_frame_count(sampled_count, opts.playback_mode)
    if not moving_frames:
        return VideoTiming(opts.fps, 0, 0, 0)

    fps = opts.fps
    if opts.target_duration is not None:
        moving_seconds = opts.target_duration / opts.loops - opts.first_hold - opts.last_hold
        fps = min(FPS_MAX, max(FPS_MIN, moving_frames / moving_seconds)) if moving_seconds > 0 else FPS_MAX

    first_hold_frames = int(opts.first_hold * fps + 0.5)
    last_hold_frames = int(opts.last_hold * fps + 0.5)
    count = (moving_frames + first_hold_frames + last_hold_frames) * opts.loops
    if opts.target_duration is not None:
        # Compensate for whole-frame holds while retaining the supported FPS range.
        fps = round(min(FPS_MAX, max(FPS_MIN, count / opts.target_duration)), 3)
    return VideoTiming(fps, count, first_hold_frames, last_hold_frames)


def _default_video_codec(container: str) -> str:
    return _CONTAINER_CODECS[container][0]


def estimate_video_size_bytes(timing: VideoTiming, width: int, height: int,
                              options: VideoExportOptions) -> int:
    """Estimate video size for the dialog. Content-dependent encoders can vary widely."""
    if options.bitrate_kbps is not None:
        return round(timing.duration_seconds * options.bitrate_kbps * 125)
    codec = _default_video_codec(options.container) if options.codec == "auto" else options.codec
    bits_per_pixel = {
        "h264": 0.15, "hevc": 0.10, "vp9": 0.12, "vp8": 0.18,
        "mjpeg": 2.0, "prores": 2.4, "h264_lossless": 14.0,
    }[codec]
    if codec in _CODEC_CRF_LIMITS or codec == "mjpeg":
        if options.custom_crf is not None:
            preset = options.format_spec.quality_values["balanced"]
            bits_per_pixel *= 2 ** ((preset - options.custom_crf) / 6)
        else:
            bits_per_pixel *= {"high": 1.6, "balanced": 1.0, "compact": 0.62}[options.quality]
    return round(timing.frame_count * width * height * bits_per_pixel / 8)


def _playback_steps(sampled_count: int, opts: VideoExportOptions,
                    timing: VideoTiming) -> Iterator[tuple[int, int]]:
    forward = (range(sampled_count - 1, -1, -1) if opts.playback_mode == "reverse"
               else range(sampled_count))
    backward = range(sampled_count - 2, 0, -1) if opts.playback_mode == "ping_pong" else ()
    for _ in range(opts.loops):
        for index in forward:
            repeats = 1
            if index == forward[0]:
                repeats += timing.first_hold_frames
            if index == forward[-1]:
                repeats += timing.last_hold_frames
            yield index, repeats
        for index in backward:
            yield index, 1


def infer_source_dimensions(frames: Sequence[Any]) -> Optional[tuple[int, int]]:
    """Return ``(width, height)`` of frame 0 without decoding lazy frames."""
    if not frames:
        return None
    first = frames[0]
    shape = getattr(first, "shape", None)
    if shape is not None and len(shape) >= 2:
        h, w = int(shape[0]), int(shape[1])
        if h > 0 and w > 0:
            return w, h
    return None


def find_ffmpeg_exe() -> Optional[str]:
    """Locate a selected, managed, or system FFmpeg encoder."""
    from utils.video_ffmpeg import find_ffmpeg_exe as discover_ffmpeg

    return discover_ffmpeg()


def has_ffmpeg_backend() -> bool:
    """Return ``True`` when the primary FFmpeg encoder backend is available."""
    return find_ffmpeg_exe() is not None


def format_label_key(container: str, *, has_ffmpeg: Optional[bool] = None) -> str:
    """Return the localized format label key appropriate for the active encoder backend."""
    spec = format_spec_for(container)
    if has_ffmpeg is None:
        choices = available_video_codecs(spec.id, ffmpeg_exe=find_ffmpeg_exe())
        has_ffmpeg = auto_video_codec(spec.id, choices) is not None
    return spec.label_key if has_ffmpeg else spec.fallback_label_key


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def _ffmpeg_video_encoders(ffmpeg_exe: str) -> frozenset[str]:
    path = os.path.abspath(ffmpeg_exe)
    try:
        stat = os.stat(path)
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return _probe_ffmpeg_video_encoders(path, identity)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("FFmpeg encoder probe failed: %s", exc)
        return frozenset()


@lru_cache(maxsize=8)
def _probe_ffmpeg_video_encoders(ffmpeg_exe: str, _identity: tuple[int, ...]) -> frozenset[str]:
    from utils.video_ffmpeg import ffmpeg_subprocess_env

    proc = subprocess.run(
        [ffmpeg_exe, "-nostdin", "-hide_banner", "-encoders"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3,
        check=True,
        creationflags=_subprocess_creationflags(),
        env=ffmpeg_subprocess_env(),
    )
    return frozenset(
        fields[1] for line in proc.stdout.splitlines()
        if len(fields := line.split(maxsplit=2)) >= 2
        and len(fields[0]) == 6 and fields[0][0] == "V" and fields[1] != "="
    )


def _format_fps_arg(fps: float) -> str:
    text = f"{float(fps):.6f}".rstrip("0").rstrip(".")
    return text or "15"


def _build_ffmpeg_codec_args(
    codec: str,
    spec: VideoFormatSpec,
    options: VideoExportOptions,
    enc_threads: int,
) -> tuple[str, list[str]]:
    encoder = _CODEC_ENCODERS[codec]
    quality = spec.quality_values[options.quality]
    args = ["-c:v", encoder, "-threads", str(enc_threads)]
    if codec == "mjpeg":
        args.extend(("-q:v", str(quality), "-pix_fmt", "yuvj420p"))
    elif codec == "prores":
        args.extend(("-profile:v", "standard", "-pix_fmt", "yuv422p10le"))
    elif codec == "h264_lossless":
        args.extend(("-preset", "fast", "-crf", "0", "-pix_fmt", "bgr24"))
    else:
        args.extend(("-pix_fmt", "yuv420p"))
        if codec in ("h264", "hevc"):
            args.extend(("-preset", "fast"))
        if codec == "hevc":
            args.extend(("-x265-params", f"pools={enc_threads}:frame-threads=2:log-level=error"))
            if spec.id in ("mp4", "mov"):
                args.extend(("-tag:v", "hvc1"))
        if codec == "vp9":
            args.extend(("-deadline", "good", "-cpu-used", "4", "-row-mt", "1"))
        if codec == "vp8":
            quality = {"high": 10, "balanced": 20, "compact": 32}[options.quality]
        if options.bitrate_kbps is not None:
            args.extend(("-b:v", f"{options.bitrate_kbps}k"))
        else:
            crf = quality if options.custom_crf is None else options.custom_crf
            args.extend(("-crf", str(crf)))
            if codec == "vp9":
                args.extend(("-b:v", "0"))
            elif codec == "vp8":
                args.extend(("-b:v", "2M", "-qmin", "0", "-qmax", "63"))
    if spec.id in ("mp4", "mov"):
        args.extend(("-movflags", "+faststart"))
    return encoder, args


def _codec_unavailable_message(codec: str) -> str:
    from locales import trans

    return trans.t("video_export_codec_unavailable").format(codec=trans.t(f"video_codec_{codec}"))


def _format_unavailable_message(container: str) -> str:
    try:
        from locales import trans

        msg = trans.t("video_export_format_unavailable")
        if msg and msg != "video_export_format_unavailable":
            return msg.format(fmt=container.upper())
    except Exception as exc:
        logger.debug("Fallback format error message: %s", exc)
    return f"Video format {container.upper()} is unavailable with the current encoder backend."


class _FfmpegVideoWriter:
    """Streaming FFmpeg stdin-pipe writer with bounded stderr draining and cancel watchdog."""

    backend = "ffmpeg"

    def __init__(
        self,
        ffmpeg_exe: str,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        spec: VideoFormatSpec,
        options: VideoExportOptions,
        codec: str,
        enc_threads: int,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        from utils.video_ffmpeg import ffmpeg_subprocess_env

        self.codec, codec_args = _build_ffmpeg_codec_args(
            codec, spec, options, enc_threads,
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-filter_threads", str(enc_threads),
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}",
            "-r", _format_fps_arg(fps),
            "-i", "pipe:0",
            "-an",
            *codec_args,
            "-f", spec.muxer,
            output_path,
        ]
        self._should_cancel = should_cancel
        self._cancelled = threading.Event()
        self._done = threading.Event()
        self._proc_lock = threading.Lock()
        self._stderr_buf = bytearray()
        self._stderr_lock = threading.Lock()
        self._closed = False
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=_subprocess_creationflags(),
            env=ffmpeg_subprocess_env(),
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr,
            name="openfocus-ffmpeg-stderr",
            daemon=True,
        )
        self._stderr_thread.start()
        self._cancel_thread: Optional[threading.Thread] = None
        if self._should_cancel is not None:
            self._cancel_thread = threading.Thread(
                target=self._watch_cancel,
                name="openfocus-ffmpeg-cancel",
                daemon=True,
            )
            self._cancel_thread.start()

    def _is_cancelled(self) -> bool:
        if self._cancelled.is_set():
            return True
        if self._should_cancel is not None:
            try:
                if self._should_cancel():
                    self._cancelled.set()
                    return True
            except Exception as exc:
                logger.debug("FFmpeg cancel callback error: %s", exc)
        return False

    def _terminate_process(self) -> None:
        """Terminate (and kill if stubborn) the FFmpeg child process safely."""
        with self._proc_lock:
            if self._proc.poll() is not None:
                return
            try:
                self._proc.terminate()
            except OSError as exc:
                logger.debug("FFmpeg terminate ignored: %s", exc)
            try:
                self._proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                try:
                    self._proc.kill()
                except OSError as exc:
                    logger.debug("FFmpeg kill ignored: %s", exc)
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    logger.warning("FFmpeg subprocess did not exit after kill")

    def _watch_cancel(self) -> None:
        """Poll ``should_cancel`` while FFmpeg runs so blocked writes/waits break promptly."""
        while not self._done.wait(0.03):
            if self._is_cancelled():
                self._terminate_process()
                return

    def _drain_stderr(self) -> None:
        stream = self._proc.stderr
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                with self._stderr_lock:
                    self._stderr_buf.extend(chunk)
                    excess = len(self._stderr_buf) - _STDERR_RING_LIMIT_BYTES
                    if excess > 0:
                        del self._stderr_buf[:excess]
        except OSError as exc:
            logger.debug("FFmpeg stderr reader stopped: %s", exc)
        finally:
            try:
                stream.close()
            except OSError as exc:
                logger.debug("FFmpeg stderr close ignored: %s", exc)

    def _stderr_text(self) -> str:
        with self._stderr_lock:
            return self._stderr_buf.decode("utf-8", errors="replace").strip()

    def write(self, frame_bgr: np.ndarray, *, bottom_rows: Optional[np.ndarray] = None) -> None:
        if self._is_cancelled():
            self.abort()
            raise VideoExportCancelled()
        stdin = self._proc.stdin
        if stdin is None:
            raise RuntimeError("FFmpeg input pipe is closed")
        frame_view = memoryview(frame_bgr).cast("B")
        parts = (frame_view,) if bottom_rows is None else (
            frame_view[:-bottom_rows.nbytes], memoryview(bottom_rows).cast("B"),
        )
        try:
            for part in parts:
                written = 0
                while written < len(part):
                    if self._is_cancelled():
                        self.abort()
                        raise VideoExportCancelled()
                    n = stdin.write(part[written:])
                    if n is None or n <= 0:
                        raise OSError("Short write to FFmpeg stdin")
                    written += n
        except VideoExportCancelled:
            raise
        except (BrokenPipeError, OSError, ValueError) as exc:
            if self._is_cancelled():
                self.abort()
                raise VideoExportCancelled() from exc
            self.abort()
            detail = self._stderr_text()
            raise RuntimeError(
                f"FFmpeg encoding failed: {detail}" if detail else f"FFmpeg pipe write failed: {exc}"
            ) from exc
        if self._is_cancelled():
            self.abort()
            raise VideoExportCancelled()

    def close(self) -> None:
        if self._closed:
            return
        stdin = self._proc.stdin
        if stdin is not None:
            self._proc.stdin = None
            try:
                stdin.close()
            except (BrokenPipeError, OSError, ValueError) as exc:
                if self._is_cancelled():
                    self.abort()
                    raise VideoExportCancelled() from exc
                logger.debug("FFmpeg stdin close error: %s", exc)

        rc: Optional[int] = None
        try:
            while True:
                if self._is_cancelled():
                    self.abort()
                    raise VideoExportCancelled()
                try:
                    rc = self._proc.wait(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            self._done.set()
            if (
                self._cancel_thread is not None
                and self._cancel_thread is not threading.current_thread()
            ):
                self._cancel_thread.join(timeout=2.0)
            self._stderr_thread.join(timeout=5.0)
            self._closed = True

        if self._is_cancelled():
            raise VideoExportCancelled()
        if rc != 0:
            detail = self._stderr_text()
            raise RuntimeError(
                f"FFmpeg exited with code {rc}: {detail}" if detail else f"FFmpeg exited with code {rc}"
            )

    def abort(self) -> None:
        self._done.set()
        stdin = self._proc.stdin
        if stdin is not None:
            self._proc.stdin = None
            try:
                stdin.close()
            except (OSError, ValueError) as exc:
                logger.debug("FFmpeg abort stdin close ignored: %s", exc)
        self._terminate_process()
        if (
            self._cancel_thread is not None
            and self._cancel_thread is not threading.current_thread()
        ):
            self._cancel_thread.join(timeout=2.0)
        self._stderr_thread.join(timeout=2.0)
        self._closed = True


class _OpenCvVideoWriter:
    """Graceful fallback writer backed by ``cv2.VideoWriter``."""

    backend = "opencv"

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        spec: VideoFormatSpec,
    ) -> None:
        self._writer: Optional[cv2.VideoWriter] = None
        self._overlay_frame: Optional[np.ndarray] = None
        self._written_frames = 0
        self.codec = ""
        self._stage_path = output_path
        self._final_temp_path = output_path
        self._ascii_staged = False

        target = output_path
        writer = self._try_open(target, width, height, fps, spec)
        if writer is None and sys.platform == "win32" and not output_path.isascii():
            # OpenCV's Windows VideoWriter uses narrow-char fopen; stage via an
            # ASCII temp file and move into destination temp on close.
            fd, ascii_tmp = tempfile.mkstemp(
                suffix=spec.extension,
                prefix="openfocus-cv2-",
                dir=storage_directory(),
            )
            os.close(fd)
            writer = self._try_open(ascii_tmp, width, height, fps, spec)
            if writer is not None:
                self._stage_path = ascii_tmp
                self._ascii_staged = True
            else:
                try:
                    os.remove(ascii_tmp)
                except OSError as exc:
                    logger.debug("Cleanup of ASCII cv2 temp failed: %s", exc)

        if writer is None:
            raise RuntimeError(_format_unavailable_message(spec.id))
        self._writer = writer

    def _try_open(
        self,
        path: str,
        width: int,
        height: int,
        fps: float,
        spec: VideoFormatSpec,
    ) -> Optional[cv2.VideoWriter]:
        for code in spec.cv2_fourccs:
            fourcc = cv2.VideoWriter_fourcc(*code)
            writer = cv2.VideoWriter(path, fourcc, float(fps), (int(width), int(height)))
            if writer is not None and writer.isOpened():
                self.codec = code
                return writer
            if writer is not None:
                writer.release()
        return None

    def write(self, frame_bgr: np.ndarray, *, bottom_rows: Optional[np.ndarray] = None) -> None:
        if self._writer is None:
            raise RuntimeError("OpenCV VideoWriter is closed")
        if bottom_rows is not None:
            if self._overlay_frame is None:
                self._overlay_frame = np.empty_like(frame_bgr)
            self._overlay_frame[:-len(bottom_rows)] = frame_bgr[:-len(bottom_rows)]
            self._overlay_frame[-len(bottom_rows):] = bottom_rows
            frame_bgr = self._overlay_frame
        self._writer.write(frame_bgr)
        self._written_frames += 1

    def close(self) -> None:
        if self._writer is None:
            return
        self._writer.release()
        self._writer = None
        self._overlay_frame = None

        capture = cv2.VideoCapture(self._stage_path)
        try:
            if not capture.isOpened() or not capture.read()[0]:
                raise OSError("OpenCV produced an unreadable video file")
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if frame_count > 0 and frame_count != self._written_frames:
                raise OSError(f"OpenCV exported {frame_count:g} of {self._written_frames} frames")
        finally:
            capture.release()

        if self._ascii_staged and os.path.exists(self._stage_path):
            shutil.move(self._stage_path, self._final_temp_path)
            self._ascii_staged = False

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._ascii_staged and os.path.exists(self._stage_path):
            try:
                os.remove(self._stage_path)
            except OSError as exc:
                logger.debug("Cleanup of staged cv2 file failed: %s", exc)
            self._ascii_staged = False


def _opencv_video_available(container: str) -> bool:
    try:
        return _probe_opencv_video(container, storage_directory())
    except (cv2.error, OSError, RuntimeError) as exc:
        logger.debug("OpenCV video capability check failed for %s: %s", container, exc)
        return False


@lru_cache(maxsize=len(VIDEO_FORMAT_ORDER))
def _probe_opencv_video(container: str, directory: str) -> bool:
    """Cache successful readback checks so transient failures can be retried."""
    spec = VIDEO_FORMAT_SPECS[container]
    with tempfile.TemporaryDirectory(prefix="openfocus-video-probe-", dir=directory) as folder:
        path = os.path.join(folder, f"probe{spec.extension}")
        writer = _OpenCvVideoWriter(path, 32, 32, DEFAULT_FPS, spec)
        try:
            # Use the export writer and its readback check to verify a real native backend.
            writer.write(np.zeros((32, 32, 3), dtype=np.uint8))
            writer.close()
            return True
        finally:
            writer.abort()


def _frame_has_labels(label_manager: Any, target_type: str, source_index: int) -> bool:
    if label_manager is None:
        return False
    applicable = getattr(label_manager, "applicable_labels", None)
    if callable(applicable):
        try:
            return bool(applicable(target_type, source_index))
        except Exception as exc:
            logger.debug("applicable_labels check fell back to full path: %s", exc)
            return True
    return True


def _burn_filename_timestamp(image: np.ndarray, filename: str, index: int,
                             label_manager: Any, target_type: str) -> np.ndarray:
    from core.exif_macros import parse_filename_timestamp

    parsed = parse_filename_timestamp(filename)
    if not parsed:
        return image
    time_text = parsed.get("time_ms", "")
    date_text = parsed.get("date", "")
    tokens = ("time", "time_ms", "datetime") if time_text else ("date",)
    applicable = getattr(label_manager, "applicable_labels", None)
    if callable(applicable):
        for label in applicable(target_type, index):
            config = getattr(label, "config", None)
            if config is not None and getattr(config, "extract_time_from_filename", True):
                template = config.format or config.text
                if any(key in parsed and f"{{{key}}}" in template for key in tokens):
                    return image

    from utils.validators import LabelAdder

    height, width = image.shape[:2]
    text = f"{date_text} {time_text}".strip()
    font_size = max(1, min(56, height // 18, width * 3 // (2 * (len(text) + 3))))
    margin = font_size // 3
    adder = LabelAdder()
    adder.config.format = text
    adder.config.font_size = font_size
    adder.config.x_location = margin
    adder.config.y_location = min(height, font_size + margin)
    adder.config.transparent_bg = False
    drawn = adder.add_label_to_image(image, index)
    if adder.last_error:
        raise ValueError(adder.last_error)
    return drawn


def _try_fast_raw_proxy(
    frame: Any,
    out_w: int,
    out_h: int,
    *,
    has_annotations: bool,
    linear_dng_metadata: Any,
    should_cancel: Optional[Callable[[], bool]],
) -> Optional[np.ndarray]:
    """Decode unaltered RAW ``SourceFrame`` via ``half_size=True`` when downscaled <= 1/2."""
    if has_annotations or linear_dng_metadata is not None:
        return None
    from core.source_frames import SourceFrame

    if not isinstance(frame, SourceFrame):
        return None
    if getattr(frame, "linear_metadata", None) is not None:
        return None
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    src_h, src_w = int(shape[0]), int(shape[1])
    if out_w > src_w // 2 or out_h > src_h // 2:
        return None
    # Skip proxy if full pixels are already resident in SOURCE_CACHE.
    if frame.cached_pixels() is not None:
        return None
    from core.raw_proxy import decode_raw_rgb_proxy, unwrap_raw_proxy_source

    if unwrap_raw_proxy_source(frame) is None:
        return None
    frame.validate_source()
    proxy = decode_raw_rgb_proxy(
        frame,
        out_w,
        dtype=np.uint8,
        should_cancel=should_cancel,
    )
    if proxy is not None:
        frame.validate_source()
    return proxy


def _try_fast_reduced_jpeg(
    frame: Any,
    out_w: int,
    out_h: int,
    *,
    has_annotations: bool,
    linear_dng_metadata: Any,
) -> Optional[np.ndarray]:
    """Use libjpeg IDCT scaling for uncached large JPEG ``SourceFrame``s."""
    if has_annotations or linear_dng_metadata is not None:
        return None
    from core.source_frames import SourceFrame

    if not isinstance(frame, SourceFrame):
        return None
    if (
        frame.transforms
        or frame.linear_metadata is not None
        or getattr(frame, "_rgb_tiff_offset", None) is not None
        or frame.scale != 1.0
        or frame.dtype != np.uint8
        or len(frame.shape) < 2
    ):
        return None
    ext = os.path.splitext(frame.path)[1].lower()
    if ext not in _JPEG_EXTS:
        return None
    frame.validate_source()
    if frame.cached_pixels() is not None:
        return None

    src_h, src_w = int(frame.shape[0]), int(frame.shape[1])
    ratio = min(src_w / float(max(1, out_w)), src_h / float(max(1, out_h)))
    if ratio >= 10.0:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_8, 8
    elif ratio >= 5.0:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_4, 4
    elif ratio >= 2.5:
        flag, factor = cv2.IMREAD_REDUCED_COLOR_2, 2
    else:
        return None

    try:
        raw = np.fromfile(frame.path, dtype=np.uint8)
    except OSError:
        frame.validate_source()
        return None
    # Re-validate after reading bytes to catch mid-read source file replacement (TOCTOU).
    frame.validate_source()
    if raw.size == 0:
        return None
    try:
        decoded = cv2.imdecode(raw, flag)
    except Exception as exc:
        logger.debug("Reduced JPEG fast decode fell back to full path: %s", exc)
        return None
    if decoded is None or decoded.ndim < 2 or decoded.size == 0:
        return None
    exp_h = max(1, (src_h + factor - 1) // factor)
    exp_w = max(1, (src_w + factor - 1) // factor)
    dh, dw = decoded.shape[:2]
    if abs(dh - exp_h) > 4 or abs(dw - exp_w) > 4:
        return None
    return decoded


def _fit_to_canvas(
    image: np.ndarray,
    out_w: int,
    out_h: int,
    *,
    is_original_mode: bool,
) -> np.ndarray:
    """Fit ``image`` onto ``(out_h, out_w[, C])`` handling odd dims and heterogeneous inputs.

    Works on 2D grayscale or 3-channel BGR arrays in ``uint8``, ``uint16``, or
    ``float32`` so callers can downscale high-bit-depth or grayscale frames
    before quantization and channel promotion.
    """
    h, w = image.shape[:2]
    if h == out_h and w == out_w:
        return np.ascontiguousarray(image)

    # Original mode odd-dimension alignment: +1px replicate border on right/bottom.
    if is_original_mode and 0 <= (out_w - w) <= 1 and 0 <= (out_h - h) <= 1:
        padded = cv2.copyMakeBorder(
            image,
            0,
            out_h - h,
            0,
            out_w - w,
            cv2.BORDER_REPLICATE,
        )
        return np.ascontiguousarray(padded)

    # Check whether aspect ratio matches the locked canvas (within rounding tolerance).
    expected_w_at_h = int(round(w * (out_h / float(h))))
    expected_h_at_w = int(round(h * (out_w / float(w))))
    same_aspect = abs(expected_w_at_h - out_w) <= 2 or abs(expected_h_at_w - out_h) <= 2
    if same_aspect:
        interp = cv2.INTER_AREA if (out_w < w or out_h < h) else cv2.INTER_LINEAR
        resized = cv2.resize(image, (out_w, out_h), interpolation=interp)
        return np.ascontiguousarray(resized)

    # Heterogeneous Input Stack frame: aspect-fit letterbox onto black canvas.
    scale = min(out_w / float(w), out_h / float(h))
    new_w = max(1, min(out_w, int(round(w * scale))))
    new_h = max(1, min(out_h, int(round(h * scale))))
    interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    canvas_shape = (out_h, out_w) if image.ndim == 2 else (out_h, out_w, image.shape[2])
    canvas = np.zeros(canvas_shape, dtype=image.dtype)
    top = (out_h - new_h) // 2
    left = (out_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def _prepare_video_frame(
    frame: Any,
    source_index: int,
    *,
    out_w: int,
    out_h: int,
    is_original_mode: bool,
    output_path: str,
    target_type: str,
    label_manager: Any,
    label_lock: threading.Lock,
    scale_cfg: Any,
    watermark_cfg: Any,
    watermark_context: Optional[Callable[[int], tuple[dict[str, str], int]]],
    linear_dng_metadata: Any,
    should_cancel: Optional[Callable[[], bool]],
    use_raw_proxy: bool = True,
    tiff_workers: Optional[int] = None,
    timestamp_filename: str = "",
) -> tuple[np.ndarray, bool]:
    """Decode, develop, burn annotations, downscale, convert to uint8 BGR, and fit to canvas.

    Always runs under ``without_source_cache_growth()`` on the calling thread so
    one-pass streaming video export never bloats ``SOURCE_CACHE``.
    When downscaling high-bit-depth or grayscale images without pending native-res
    annotations, resizes BEFORE ``to_display_uint8`` and grayscale-to-BGR promotion
    to avoid allocating full-resolution intermediate uint8 buffers and preserve
    16-bit box-averaging precision.
    Returns ``(frame_bgr, used_raw_proxy)``.
    """
    from contextlib import nullcontext
    from core.registration import RegistrationCancelled
    from core.source_frames import resolve_frame, source_tiff_workers, without_source_cache_growth
    from utils.image_utils import to_display_uint8

    def _check_cancel() -> None:
        if should_cancel is not None and should_cancel():
            raise VideoExportCancelled()

    _check_cancel()
    tiff_ctx = source_tiff_workers(tiff_workers) if tiff_workers is not None else nullcontext()
    with without_source_cache_growth(), tiff_ctx:
        has_labels = _frame_has_labels(label_manager, target_type, source_index)
        has_annotations = has_labels or bool(scale_cfg) or bool(watermark_cfg)
        used_proxy = False
        image: Optional[np.ndarray] = None

        if use_raw_proxy:
            try:
                image = _try_fast_raw_proxy(
                    frame,
                    out_w,
                    out_h,
                    has_annotations=has_annotations,
                    linear_dng_metadata=linear_dng_metadata,
                    should_cancel=should_cancel,
                )
                if image is not None:
                    used_proxy = True
            except RegistrationCancelled as exc:
                raise VideoExportCancelled() from exc

        if image is None and not has_annotations:
            image = _try_fast_reduced_jpeg(
                frame,
                out_w,
                out_h,
                has_annotations=has_annotations,
                linear_dng_metadata=linear_dng_metadata,
            )

        if image is None:
            try:
                image = resolve_frame(frame, should_cancel=should_cancel)
            except RegistrationCancelled as exc:
                raise VideoExportCancelled() from exc

        _check_cancel()
        if image is None:
            raise ValueError(f"Frame {source_index} could not be resolved")

        arr = np.asarray(image)
        if arr.ndim < 2 or arr.size == 0:
            raise ValueError(f"Frame {source_index} has invalid shape {arr.shape}")

        # Transparent RGBA frames are unsupported in desktop video exports.
        if arr.ndim == 3 and arr.shape[2] == 4:
            from locales import trans

            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=output_path))

        if (
            linear_dng_metadata is not None
            and arr.dtype == np.uint16
            and arr.ndim == 3
            and arr.shape[2] == 3
        ):
            from utils.linear_dng import develop_linear

            arr = develop_linear(arr, linear_dng_metadata)

        if has_labels and label_manager is not None:
            with label_lock:
                arr = label_manager.prepare_bgr_image(target_type, arr, source_index)

        if scale_cfg:
            from utils import scalebar

            arr = scalebar.burn(arr, scale_cfg, strict=True)

        if watermark_cfg:
            from utils import watermark

            try:
                exif, value = watermark_context(source_index) if watermark_context else (None, None)
                arr = watermark.burn(arr, watermark_cfg, exif_meta=exif, value=value,
                                     should_cancel=should_cancel)
            except watermark.WatermarkCancelled as exc:
                raise VideoExportCancelled() from exc

        _check_cancel()
        if arr.ndim == 3 and arr.shape[2] == 4:
            from locales import trans

            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=output_path))
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]

        # Downscale BEFORE uint16/float32 -> uint8 conversion & gray -> BGR
        # promotion so we avoid allocating full-resolution uint8 temporaries
        # and quantize ~10x fewer pixels on 24MP -> 1080p exports.
        already_fitted = False
        src_h, src_w = arr.shape[:2]
        if (
            (out_w < src_w or out_h < src_h)
            and arr.dtype in (np.uint8, np.uint16, np.float32)
        ):
            arr = _fit_to_canvas(arr, out_w, out_h, is_original_mode=is_original_mode)
            already_fitted = True

        if arr.dtype != np.uint8:
            arr = to_display_uint8(arr)

        if arr.ndim == 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

        if not already_fitted:
            arr = _fit_to_canvas(arr, out_w, out_h, is_original_mode=is_original_mode)
        if timestamp_filename:
            arr = _burn_filename_timestamp(arr, timestamp_filename, source_index, label_manager, target_type)
        return np.ascontiguousarray(arr), used_proxy


def _estimate_frame_working_bytes(
    frames: Iterable[Any],
    out_w: int,
    out_h: int,
    *,
    has_annotations: bool,
    linear_dng_metadata: Any,
) -> int:
    """Estimate conservative per-worker peak RAM for decoding and resizing one frame."""
    from core.source_frames import ProcessedFrame, frame_resolution_bytes

    out_bytes = out_w * out_h * 3
    max_src_bytes = 0
    max_decode_peak = 0
    for frame in frames:
        if isinstance(frame, ProcessedFrame):
            max_decode_peak = max(max_decode_peak, frame_resolution_bytes(frame, metadata_only=True))
        shape = getattr(frame, "shape", None)
        dtype = getattr(frame, "dtype", None)
        if shape is not None and len(shape) >= 2 and dtype is not None:
            ch = int(shape[2]) if len(shape) >= 3 else 1
            nbytes = int(shape[0]) * int(shape[1]) * max(1, ch) * int(np.dtype(dtype).itemsize)
            if nbytes > max_src_bytes:
                max_src_bytes = nbytes
    if max_src_bytes <= 0:
        max_src_bytes = out_bytes
    # Account for source decode + develop/annotation copy + output uint8 frame.
    multiplier = 2 if (has_annotations or linear_dng_metadata is not None) else 1
    return max(out_bytes * 2, max_src_bytes * multiplier + out_bytes, max_decode_peak + out_bytes)


def _estimate_output_disk_bytes(
    timing: VideoTiming,
    out_w: int,
    out_h: int,
    options: VideoExportOptions,
) -> int:
    """Reserve space on the destination volume before opening the encoder."""
    count = timing.frame_count
    raw_bytes = count * out_w * out_h * 3
    estimate = estimate_video_size_bytes(timing, out_w, out_h, options)
    if options.codec == "h264_lossless":
        estimate = raw_bytes
    elif options.bitrate_kbps is None:
        estimate = max(estimate, raw_bytes // (6 if options.format_spec.is_mjpeg else 20))
    return max(512 * 1024, estimate + estimate // 4)


def _plan_pipeline(
    sampled_count: int,
    options: VideoExportOptions,
    out_frame_bytes: int,
    per_worker_bytes: int,
    admitted_budget: int,
    *,
    max_workers_override: Optional[int] = None,
    replay_cache_cap: Optional[int] = None,
) -> tuple[int, int, int, bool]:
    """Plan preparation concurrency, lookahead and optional decoded replay."""
    cpu_count = max(1, os.cpu_count() or 1)
    enc_threads = max(1, min(4, cpu_count // 2 if cpu_count >= 2 else 1))

    # Reserve encoder overhead and 2 frames for pipeline staging.
    fixed_reserve = out_frame_bytes * 2 + 8 * 1024 * 1024
    available = max(per_worker_bytes, admitted_budget - fixed_reserve)
    replay_count = sampled_count if options.loops > 1 else (
        max(0, sampled_count - 2) if options.playback_mode == "ping_pong" else 0
    )
    replay_bytes = replay_count * out_frame_bytes
    cap = (max(0, replay_cache_cap) if replay_cache_cap is not None
           else min(_REPLAY_CACHE_HARD_CAP_BYTES, admitted_budget // 4))
    cache_replay = 0 < replay_bytes <= min(cap, available - per_worker_bytes)
    if cache_replay:
        available -= replay_bytes
    workers_by_ram = available // per_worker_bytes
    workers_by_cpu = max(1, min(4, cpu_count - 1 if cpu_count > 2 else 1))

    # Bound concurrency on very large frames (>=64 MiB raw) so peak RSS stays tight
    # while keeping FFmpeg continuously fed.
    large_frame_cap = 3 if per_worker_bytes >= 64 * 1024 * 1024 else 4
    workers = max(1, min(workers_by_cpu, workers_by_ram, large_frame_cap, sampled_count))
    if max_workers_override is not None:
        workers = max(1, min(int(max_workers_override), sampled_count))

    # Bound lookahead window by both worker count and RAM share.
    window_ram_cap = max(1, available // (4 * out_frame_bytes))
    window = max(1, min(workers + 1, 6, window_ram_cap))
    return workers, window, enc_threads, cache_replay


def _prepare_in_order(schedule: Iterator[tuple[int, int]], produce, check_cancel,
                      workers: int, window: int):
    if workers == 1:
        for index, repeats in schedule:
            check_cancel()
            yield index, repeats, produce(index)
        return

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-video-prep") as executor:
        pending: deque[tuple[int, int, Future[tuple[np.ndarray, bool]]]] = deque()
        for index, repeats in islice(schedule, window):
            pending.append((index, repeats, executor.submit(produce, index)))
        try:
            while pending:
                check_cancel()
                index, repeats, future = pending.popleft()
                prepared = future.result()
                check_cancel()
                next_step = next(schedule, None)
                if next_step is not None:
                    next_index, next_repeats = next_step
                    pending.append((next_index, next_repeats, executor.submit(produce, next_index)))
                yield index, repeats, prepared
                del prepared, future
        finally:
            for _, _, future in pending:
                future.cancel()


def export_stack_video(
    frames: Sequence[Any],
    output_path: str,
    options: Optional[VideoExportOptions] = None,
    *,
    target_type: str = "registered",
    label_manager: Any = None,
    scale_cfg: Any = None,
    watermark_cfg: Any = None,
    watermark_context: Optional[Callable[[int], tuple[dict[str, str], int]]] = None,
    linear_dng_metadata: Any = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    prefer_ffmpeg: bool = True,
    use_raw_proxy: bool = True,
    max_workers: Optional[int] = None,
    ping_pong_cache_cap: Optional[int] = None,
    checked_indices: Optional[Sequence[int]] = None,
    frame_names: Optional[Sequence[str]] = None,
) -> VideoExportResult:
    """Export an image stack to a video file atomically with bounded memory.

    Args:
        frames: Sequence of ``np.ndarray``, ``SourceFrame``, ``ProcessedFrame``,
            or ``RetainedFrame`` objects.
        output_path: Destination video file path.
        options: ``VideoExportOptions`` controlling FPS, container, quality,
            resolution preset, and playback mode.
        target_type: ``"registered"`` or ``"input"`` (used by ``label_manager``).
        label_manager: Optional ``LabelManager`` snapshot.
        scale_cfg: Optional scale bar configuration dict.
        watermark_cfg: Optional watermark configuration dict.
        watermark_context: Optional per-frame callback giving watermark metadata and numbering.
        linear_dng_metadata: Optional linear DNG calibration metadata.
        progress_callback: Optional ``(done, total)`` callback.
        should_cancel: Optional zero-arg callable returning ``True`` when cancelled.
        prefer_ffmpeg: Use FFmpeg raw-pipe when available (False forces OpenCV fallback).
        use_raw_proxy: Enable ``decode_raw_rgb_proxy`` fast path when eligible.
        max_workers: Optional override for producer thread count (useful for tests/benchmarks).
        ping_pong_cache_cap: Optional override (bytes) for prepared frame reuse.
        checked_indices: Original target-stack indices eligible when skipping unchecked frames.
        frame_names: Original target-stack filenames used by the timestamp shortcut.
    """
    from core.frame_storage import require_disk_space
    from core.registration import RegistrationCancelled
    from core.resource_policy import require_memory
    from utils.file_modes import apply_destination_mode

    if not frames:
        raise ValueError("Cannot export a video without frames")

    def _check_cancel() -> None:
        if should_cancel is not None and should_cancel():
            raise VideoExportCancelled()

    _check_cancel()
    opts = (options or VideoExportOptions()).normalized()
    spec = opts.format_spec
    eligible = checked_indices if opts.skip_unchecked and checked_indices is not None else range(len(frames))
    timing = plan_video_timing(len(eligible), opts)
    if not timing.frame_count:
        from locales import trans

        raise ValueError(trans.t("video_export_no_frames"))
    indices = eligible[::opts.stride] if opts.stride != 1 else eligible
    total_output_frames = timing.frame_count

    dest_path = os.path.abspath(os.fspath(output_path))
    dest_dir = os.path.dirname(dest_path) or os.getcwd()
    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)

    # Inspect the first sampled frame without materializing it when shape is known.
    first_frame = frames[indices[0]]
    dims = infer_source_dimensions((first_frame,))
    if dims is None:
        # Fallback for frame objects without a shape attribute.
        from core.source_frames import resolve_frame, without_source_cache_growth

        with without_source_cache_growth():
            first_arr = np.asarray(resolve_frame(first_frame, should_cancel=should_cancel))
        if first_arr.ndim < 2 or first_arr.size == 0:
            raise ValueError("First frame has invalid dimensions")
        dims = (int(first_arr.shape[1]), int(first_arr.shape[0]))
        del first_arr

    src_w, src_h = dims
    out_w, out_h, _even_adj = compute_output_dimensions(
        src_w,
        src_h,
        opts.resolution,
        max_edge=opts.max_edge,
    )
    limit = (
        opts.max_edge
        if opts.max_edge is not None
        else RESOLUTION_PRESETS[opts.resolution]
    )
    is_original_mode = limit <= 0 or max(src_w, src_h) <= limit

    has_any_labels = label_manager is not None and any(
        _frame_has_labels(label_manager, target_type, idx) for idx in indices
    )
    has_annotations = has_any_labels or bool(scale_cfg) or bool(watermark_cfg)

    # Pre-flight memory admission BEFORE decoding any pixels.
    min_frame_work = _estimate_frame_working_bytes(
        (frames[idx] for idx in indices),
        out_w,
        out_h,
        has_annotations=has_annotations,
        linear_dng_metadata=linear_dng_metadata,
    )
    out_frame_bytes = out_w * out_h * 3
    if opts.filename_timestamp:
        min_frame_work += out_frame_bytes
    min_required_ram = min_frame_work + out_frame_bytes * 2 + 4 * 1024 * 1024
    admitted_budget = require_memory(min_required_ram)

    # Pre-flight destination disk space check BEFORE writing.
    est_disk_bytes = _estimate_output_disk_bytes(timing, out_w, out_h, opts)
    require_disk_space(est_disk_bytes, directory=dest_dir)

    workers, window, enc_threads, cache_replay = _plan_pipeline(
        len(indices), opts, out_frame_bytes, min_frame_work, admitted_budget,
        max_workers_override=max_workers, replay_cache_cap=ping_pong_cache_cap,
    )

    _check_cancel()

    # Use the compatible default when it is available for this container.
    ffmpeg_exe = find_ffmpeg_exe() if prefer_ffmpeg else None
    choices = available_video_codecs(spec.id, ffmpeg_exe=ffmpeg_exe)
    codec = auto_video_codec(spec.id, choices) if opts.codec == "auto" else opts.codec
    if codec is None:
        if opts.custom_crf is not None or opts.bitrate_kbps is not None:
            raise RuntimeError(_codec_unavailable_message(_default_video_codec(spec.id)))
    elif codec not in choices:
        raise RuntimeError(_codec_unavailable_message(codec))
    _check_cancel()
    handle, temporary = tempfile.mkstemp(
        suffix=spec.extension,
        prefix=".openfocus-video-",
        dir=dest_dir,
    )
    os.close(handle)

    writer: Optional[_FfmpegVideoWriter | _OpenCvVideoWriter] = None
    label_lock = threading.Lock()
    raw_proxy_frames = 0
    written_count = 0
    progress_rows = None

    def _emit_progress(done: int) -> None:
        if progress_callback is not None:
            progress_callback(done, total_output_frames)

    tiff_workers = max(1, min(2, (os.cpu_count() or 2) // max(1, workers))) if workers > 1 else None

    def _produce(index: int) -> tuple[np.ndarray, bool]:
        source_idx = indices[index]
        frame = frames[source_idx]
        filename = ""
        if opts.filename_timestamp:
            filename = (frame_names[source_idx] if frame_names is not None and source_idx < len(frame_names)
                        else getattr(frame, "path", ""))
        return _prepare_video_frame(
            frame,
            source_idx,
            out_w=out_w,
            out_h=out_h,
            is_original_mode=is_original_mode,
            output_path=dest_path,
            target_type=target_type,
            label_manager=label_manager,
            label_lock=label_lock,
            scale_cfg=scale_cfg,
            watermark_cfg=watermark_cfg,
            watermark_context=watermark_context,
            linear_dng_metadata=linear_dng_metadata,
            should_cancel=should_cancel,
            use_raw_proxy=use_raw_proxy,
            tiff_workers=tiff_workers,
            timestamp_filename=filename,
        )

    def _write(frame_bgr: np.ndarray, repeats: int) -> None:
        nonlocal written_count
        for _ in range(repeats):
            _check_cancel()
            if progress_rows is None:
                writer.write(frame_bgr)
            else:
                filled = round(out_w * (written_count + 1) / total_output_frames)
                progress_rows[:, :filled] = 235
                progress_rows[:, filled:] = 32
                writer.write(frame_bgr, bottom_rows=progress_rows)
            written_count += 1
            _emit_progress(written_count)

    try:
        if opts.progress_bar:
            progress_rows = np.empty((max(1, min(8, out_h // 180)), out_w, 3), dtype=np.uint8)
        if ffmpeg_exe is not None and codec is not None:
            writer = _FfmpegVideoWriter(
                ffmpeg_exe,
                temporary,
                out_w,
                out_h,
                timing.fps,
                spec,
                opts,
                codec,
                enc_threads,
                should_cancel=should_cancel,
            )
        else:
            writer = _OpenCvVideoWriter(
                temporary,
                out_w,
                out_h,
                timing.fps,
                spec,
            )

        _emit_progress(0)

        schedule = _playback_steps(len(indices), opts, timing)
        prep_steps = islice(schedule, len(indices)) if cache_replay else schedule
        replay: dict[int, np.ndarray] = {}
        with closing(_prepare_in_order(prep_steps, _produce, _check_cancel, workers, window)) as prepared:
            for index, repeats, (frame_bgr, used_proxy) in prepared:
                raw_proxy_frames += int(used_proxy)
                if cache_replay and (opts.loops > 1 or 0 < index < len(indices) - 1):
                    replay[index] = frame_bgr
                _write(frame_bgr, repeats)
                del frame_bgr
        for index, repeats in schedule:
            frame_bgr = replay.pop(index) if opts.loops == 1 else replay[index]
            _write(frame_bgr, repeats)
            del frame_bgr
        replay.clear()

        _check_cancel()
        writer.close()
        _check_cancel()

        if not os.path.isfile(temporary) or os.path.getsize(temporary) <= 0:
            raise OSError("Video encoder produced an empty output file")

        apply_destination_mode(temporary, dest_path)
        os.replace(temporary, dest_path)
        temporary = ""

        return VideoExportResult(
            output_path=dest_path,
            backend=writer.backend,
            codec=writer.codec,
            width=out_w,
            height=out_h,
            fps=timing.fps,
            frame_count=written_count,
            duration_sec=timing.duration_seconds,
            used_ping_pong_cache=cache_replay and opts.playback_mode == "ping_pong" and len(indices) >= 3,
            raw_proxy_frames=raw_proxy_frames,
        )
    except RegistrationCancelled as exc:
        if writer is not None:
            writer.abort()
        raise VideoExportCancelled() from exc
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    finally:
        if temporary and os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError as exc:
                logger.debug("Temporary video cleanup failed for %s: %s", temporary, exc)
