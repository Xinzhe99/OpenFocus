"""Streaming, bounded-memory video exporter for OpenFocus image stacks.

Supports MP4 (H.264), MOV (H.264), MKV (H.264), AVI (MJPEG), and WebM (VP9/VP8)
through a dual-backend architecture:
- Primary: FFmpeg raw-pipe (``bgr24`` contiguous frames via stdin, zero BGR->RGB copy,
  deadlock-free bounded stderr reader thread, ``CREATE_NO_WINDOW`` on Windows).
- Fallback: OpenCV ``cv2.VideoWriter`` when FFmpeg is unavailable.

Performance and resource bounds:
- Bounded producer-consumer pipeline (``ThreadPoolExecutor`` + sliding lookahead
  window) overlaps frame decode/develop/annotate/resize with encoding while
  keeping in-flight buffers downscaled to target ``uint8`` resolution.
- Zero ``SOURCE_CACHE`` growth via ``without_source_cache_growth()`` on every
  producer thread.
- RAW proxy fast path (``decode_raw_rgb_proxy`` with ``half_size=True``) when
  exporting unaltered RAW ``SourceFrame`` inputs at ``<= half`` sensor size.
- Smart bounded Ping-Pong frame reuse when prepared ``uint8`` frames fit within
  a conservative RAM cap, falling back to bounded streaming otherwise.
- Pre-flight RAM (``require_memory``) and destination disk space
  (``require_disk_space``) admission, plus atomic temp-file replacement.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger

logger = get_logger(__name__)

FPS_MIN: float = 0.5
FPS_MAX: float = 120.0
DEFAULT_FPS: float = 15.0
FPS_PRESETS: tuple[int, ...] = (5, 10, 15, 24, 30, 60)

QUALITY_PRESETS: tuple[str, ...] = ("high", "balanced", "compact")
PLAYBACK_MODES: tuple[str, ...] = ("forward", "ping_pong", "reverse")
RESOLUTION_PRESETS: dict[str, int] = {
    "original": 0,
    "4k": 3840,
    "1080p": 1920,
    "720p": 1280,
}
RESOLUTION_ORDER: tuple[str, ...] = ("original", "4k", "1080p", "720p")

_PING_PONG_CACHE_HARD_CAP_BYTES = 256 * 1024 * 1024
_STDERR_RING_LIMIT_BYTES = 8192
_JPEG_EXTS = frozenset((".jpg", ".jpeg", ".jpe", ".jfif"))
_SUPPORTED_VIDEO_EXTS = frozenset((".mp4", ".mov", ".mkv", ".avi", ".webm"))


@dataclass(frozen=True)
class VideoFormatSpec:
    """Descriptor for one supported output video container."""

    id: str
    extension: str
    muxer: str
    ffmpeg_codec: str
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
        ffmpeg_codec="libx264",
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
        ffmpeg_codec="libx264",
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
        ffmpeg_codec="libx264",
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
        ffmpeg_codec="mjpeg",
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
        ffmpeg_codec="libvpx-vp9",
        label_key="video_fmt_webm",
        fallback_label_key="video_fmt_webm_opencv",
        file_filter="WebM Video (*.webm)",
        cv2_fourccs=("VP90", "VP80"),
        quality_values={"high": 24, "balanced": 31, "compact": 38},
    ),
}
VIDEO_FORMAT_ORDER: tuple[str, ...] = ("mp4", "mov", "mkv", "avi", "webm")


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

    def normalized(self) -> "VideoExportOptions":
        try:
            fps_val = float(self.fps)
        except (TypeError, ValueError):
            fps_val = DEFAULT_FPS
        if not np.isfinite(fps_val):
            fps_val = DEFAULT_FPS
        fps_val = round(max(FPS_MIN, min(FPS_MAX, fps_val)), 3)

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

        return VideoExportOptions(
            fps=fps_val,
            container=container,
            quality=quality,
            resolution=resolution,
            playback_mode=playback_mode,
            max_edge=max_edge,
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
    """Locate an FFmpeg executable via ``imageio_ffmpeg`` or ``PATH``."""
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return str(exe)
    except Exception as exc:
        logger.debug("imageio_ffmpeg lookup unavailable: %s", exc)
    found = shutil.which("ffmpeg")
    return found if found and os.path.isfile(found) else None


def has_ffmpeg_backend() -> bool:
    """Return ``True`` when the primary FFmpeg encoder backend is available."""
    return find_ffmpeg_exe() is not None


def format_label_key(container: str, *, has_ffmpeg: Optional[bool] = None) -> str:
    """Return the localized format label key appropriate for the active encoder backend."""
    spec = format_spec_for(container)
    use_ffmpeg = has_ffmpeg_backend() if has_ffmpeg is None else bool(has_ffmpeg)
    return spec.label_key if use_ffmpeg else spec.fallback_label_key


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


@lru_cache(maxsize=16)
def _ffmpeg_has_encoder(ffmpeg_exe: str, encoder: str) -> bool:
    """Probe whether *ffmpeg_exe* supports *encoder* (cached per executable)."""
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_subprocess_creationflags(),
        )
    except Exception as exc:
        logger.debug("FFmpeg encoder probe failed for %s: %s", encoder, exc)
        return False
    if proc.returncode != 0:
        return False
    needle = f" {encoder} "
    for line in proc.stdout.splitlines():
        if needle in line or line.rstrip().endswith(f" {encoder}"):
            return True
    return False


def _format_fps_arg(fps: float) -> str:
    text = f"{float(fps):.6f}".rstrip("0").rstrip(".")
    return text or "15"


def _build_ffmpeg_codec_args(
    ffmpeg_exe: str,
    spec: VideoFormatSpec,
    quality: str,
    enc_threads: int,
) -> tuple[str, list[str]]:
    """Build FFmpeg encoder arguments and return ``(codec_name, args)``."""
    qval = spec.quality_values.get(quality, spec.quality_values["balanced"])
    threads = str(max(1, int(enc_threads)))

    if spec.id in ("mp4", "mov"):
        return "libx264", [
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(qval),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-threads", threads,
        ]
    if spec.id == "mkv":
        return "libx264", [
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", str(qval),
            "-pix_fmt", "yuv420p",
            "-threads", threads,
        ]
    if spec.id == "avi":
        return "mjpeg", [
            "-c:v", "mjpeg",
            "-q:v", str(qval),
            "-pix_fmt", "yuvj420p",
            "-threads", threads,
        ]
    if spec.id == "webm":
        if _ffmpeg_has_encoder(ffmpeg_exe, "libvpx-vp9"):
            return "libvpx-vp9", [
                "-c:v", "libvpx-vp9",
                "-crf", str(qval),
                "-b:v", "0",
                "-deadline", "good",
                "-cpu-used", "4",
                "-row-mt", "1",
                "-pix_fmt", "yuv420p",
                "-threads", threads,
            ]
        if _ffmpeg_has_encoder(ffmpeg_exe, "libvpx"):
            vp8_crf = {"high": 10, "balanced": 20, "compact": 32}.get(quality, 20)
            return "libvpx", [
                "-c:v", "libvpx",
                "-crf", str(vp8_crf),
                "-b:v", "2M",
                "-pix_fmt", "yuv420p",
                "-threads", threads,
            ]
        raise RuntimeError(_format_unavailable_message(spec.id))

    raise ValueError(f"Unsupported video format: {spec.id}")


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
        quality: str,
        enc_threads: int,
        *,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.codec, codec_args = _build_ffmpeg_codec_args(
            ffmpeg_exe, spec, quality, enc_threads,
        )
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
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

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._is_cancelled():
            self.abort()
            raise VideoExportCancelled()
        stdin = self._proc.stdin
        if stdin is None:
            raise RuntimeError("FFmpeg input pipe is closed")
        view = memoryview(frame_bgr).cast("B")
        try:
            written = 0
            total = len(view)
            while written < total:
                if self._is_cancelled():
                    self.abort()
                    raise VideoExportCancelled()
                n = stdin.write(view[written:])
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

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._writer is None:
            raise RuntimeError("OpenCV VideoWriter is closed")
        self._writer.write(frame_bgr)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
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
    linear_dng_metadata: Any,
    should_cancel: Optional[Callable[[], bool]],
    use_raw_proxy: bool = True,
    tiff_workers: Optional[int] = None,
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
                arr = watermark.burn(arr, watermark_cfg, should_cancel=should_cancel)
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
        return np.ascontiguousarray(arr), used_proxy


def _estimate_frame_working_bytes(
    frames: Sequence[Any],
    out_w: int,
    out_h: int,
    *,
    has_annotations: bool,
    linear_dng_metadata: Any,
) -> int:
    """Estimate conservative per-worker peak RAM for decoding and resizing one frame."""
    out_bytes = out_w * out_h * 3
    max_src_bytes = 0
    for frame in frames:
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
    return max(out_bytes * 2, max_src_bytes * multiplier + out_bytes)


def _estimate_output_disk_bytes(
    total_output_frames: int,
    out_w: int,
    out_h: int,
    spec: VideoFormatSpec,
) -> int:
    """Estimate conservative destination disk space needed for the video file."""
    raw_bytes = int(total_output_frames) * int(out_w) * int(out_h) * 3
    if spec.is_mjpeg:
        return max(512 * 1024, raw_bytes // 6)
    return max(512 * 1024, raw_bytes // 20)


def _plan_pipeline(
    frames: Sequence[Any],
    playback_indices: Sequence[int],
    options: VideoExportOptions,
    out_w: int,
    out_h: int,
    admitted_budget: int,
    *,
    has_annotations: bool,
    linear_dng_metadata: Any,
    max_workers_override: Optional[int] = None,
    ping_pong_cache_cap: Optional[int] = None,
) -> tuple[int, int, int, bool]:
    """Return ``(producer_workers, lookahead_window, enc_threads, use_ping_pong_cache)``."""
    out_frame_bytes = max(1, out_w * out_h * 3)
    per_worker_bytes = _estimate_frame_working_bytes(
        frames,
        out_w,
        out_h,
        has_annotations=has_annotations,
        linear_dng_metadata=linear_dng_metadata,
    )
    cpu_count = max(1, os.cpu_count() or 1)
    enc_threads = max(1, min(4, cpu_count // 2 if cpu_count >= 2 else 1))

    # Reserve encoder overhead and 2 frames for pipeline staging.
    fixed_reserve = out_frame_bytes * 2 + 8 * 1024 * 1024
    usable_for_workers = max(per_worker_bytes, admitted_budget - fixed_reserve)
    workers_by_ram = max(1, usable_for_workers // max(1, per_worker_bytes))
    workers_by_cpu = max(1, min(4, cpu_count - 1 if cpu_count > 2 else 1))

    unique_count = len(frames)
    # Bound concurrency on very large frames (>=64 MiB raw) so peak RSS stays tight
    # while keeping FFmpeg continuously fed.
    large_frame_cap = 3 if per_worker_bytes >= 64 * 1024 * 1024 else 4
    workers = max(1, min(workers_by_cpu, workers_by_ram, large_frame_cap, max(1, unique_count)))
    if max_workers_override is not None:
        workers = max(1, min(int(max_workers_override), max(1, unique_count)))

    # Bound lookahead window by both worker count and RAM share.
    window_ram_cap = max(1, (admitted_budget // 4) // out_frame_bytes)
    window = max(1, min(workers + 1, 6, len(playback_indices), window_ram_cap))

    # Smart bounded Ping-Pong reuse: retain prepared uint8 frames 1..N-2 when they fit.
    use_ping_pong_cache = False
    if options.playback_mode == "ping_pong" and len(frames) >= 3:
        reverse_count = len(frames) - 2
        cache_bytes_needed = reverse_count * out_frame_bytes
        cap = (
            max(0, int(ping_pong_cache_cap))
            if ping_pong_cache_cap is not None
            else min(_PING_PONG_CACHE_HARD_CAP_BYTES, max(0, admitted_budget // 4))
        )
        use_ping_pong_cache = cache_bytes_needed <= cap

    return workers, window, enc_threads, use_ping_pong_cache


def export_stack_video(
    frames: Sequence[Any],
    output_path: str,
    options: Optional[VideoExportOptions] = None,
    *,
    target_type: str = "registered",
    label_manager: Any = None,
    scale_cfg: Any = None,
    watermark_cfg: Any = None,
    linear_dng_metadata: Any = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
    prefer_ffmpeg: bool = True,
    use_raw_proxy: bool = True,
    max_workers: Optional[int] = None,
    ping_pong_cache_cap: Optional[int] = None,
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
        linear_dng_metadata: Optional linear DNG calibration metadata.
        progress_callback: Optional ``(done, total)`` callback.
        should_cancel: Optional zero-arg callable returning ``True`` when cancelled.
        prefer_ffmpeg: Use FFmpeg raw-pipe when available (False forces OpenCV fallback).
        use_raw_proxy: Enable ``decode_raw_rgb_proxy`` fast path when eligible.
        max_workers: Optional override for producer thread count (useful for tests/benchmarks).
        ping_pong_cache_cap: Optional override (bytes) for Ping-Pong frame reuse cap.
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

    dest_path = os.path.abspath(os.fspath(output_path))
    dest_dir = os.path.dirname(dest_path) or os.getcwd()
    if not os.path.isdir(dest_dir):
        os.makedirs(dest_dir, exist_ok=True)

    # Determine output dimensions from frame 0 metadata without decoding if available.
    dims = infer_source_dimensions(frames)
    if dims is None:
        # Fallback for frame objects without a shape attribute.
        from core.source_frames import resolve_frame, without_source_cache_growth

        with without_source_cache_growth():
            first_arr = np.asarray(resolve_frame(frames[0], should_cancel=should_cancel))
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
        else RESOLUTION_PRESETS.get(opts.resolution, 0)
    )
    is_original_mode = limit <= 0 or max(src_w, src_h) <= limit

    playback_indices = build_playback_indices(len(frames), opts.playback_mode)
    total_output_frames = len(playback_indices)
    if total_output_frames <= 0:
        raise ValueError("Cannot export a video without frames")

    has_any_labels = any(
        _frame_has_labels(label_manager, target_type, idx)
        for idx in range(len(frames))
    )
    has_annotations = has_any_labels or bool(scale_cfg) or bool(watermark_cfg)

    # Pre-flight memory admission BEFORE decoding any pixels.
    min_frame_work = _estimate_frame_working_bytes(
        frames,
        out_w,
        out_h,
        has_annotations=has_annotations,
        linear_dng_metadata=linear_dng_metadata,
    )
    out_frame_bytes = out_w * out_h * 3
    min_required_ram = min_frame_work + out_frame_bytes * 2 + 4 * 1024 * 1024
    admitted_budget = require_memory(min_required_ram)

    # Pre-flight destination disk space check BEFORE writing.
    est_disk_bytes = _estimate_output_disk_bytes(total_output_frames, out_w, out_h, spec)
    require_disk_space(est_disk_bytes, directory=dest_dir)

    workers, window, enc_threads, use_ping_pong_cache = _plan_pipeline(
        frames,
        playback_indices,
        opts,
        out_w,
        out_h,
        admitted_budget,
        has_annotations=has_annotations,
        linear_dng_metadata=linear_dng_metadata,
        max_workers_override=max_workers,
        ping_pong_cache_cap=ping_pong_cache_cap,
    )

    _check_cancel()

    # Select encoder backend and create atomic temp file in destination directory.
    ffmpeg_exe = find_ffmpeg_exe() if prefer_ffmpeg else None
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

    def _emit_progress(done: int) -> None:
        if progress_callback is not None:
            progress_callback(done, total_output_frames)

    tiff_workers = max(1, min(2, (os.cpu_count() or 2) // max(1, workers))) if workers > 1 else None

    def _produce(source_idx: int) -> tuple[np.ndarray, bool]:
        return _prepare_video_frame(
            frames[source_idx],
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
            linear_dng_metadata=linear_dng_metadata,
            should_cancel=should_cancel,
            use_raw_proxy=use_raw_proxy,
            tiff_workers=tiff_workers,
        )

    try:
        if ffmpeg_exe is not None:
            writer = _FfmpegVideoWriter(
                ffmpeg_exe,
                temporary,
                out_w,
                out_h,
                opts.fps,
                spec,
                opts.quality,
                enc_threads,
                should_cancel=should_cancel,
            )
        else:
            writer = _OpenCvVideoWriter(
                temporary,
                out_w,
                out_h,
                opts.fps,
                spec,
            )

        _emit_progress(0)

        # Schedule produced frames: if Ping-Pong RAM reuse is active, produce 0..N-1 once
        # and reuse prepared uint8 frames for the reverse pass N-2..1.
        produce_schedule = (
            list(range(len(frames))) if use_ping_pong_cache else list(playback_indices)
        )
        reverse_cache: dict[int, np.ndarray] = {}
        last_forward_idx = len(frames) - 1

        if workers <= 1 or len(produce_schedule) <= 1:
            for src_idx in produce_schedule:
                _check_cancel()
                frame_bgr, used_proxy = _produce(src_idx)
                if used_proxy:
                    raw_proxy_frames += 1
                _check_cancel()
                writer.write(frame_bgr)
                written_count += 1
                if use_ping_pong_cache and 1 <= src_idx < last_forward_idx:
                    reverse_cache[src_idx] = frame_bgr
                else:
                    del frame_bgr
                _emit_progress(written_count)
        else:
            executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="openfocus-video-prep",
            )
            pending: deque[tuple[int, Future[tuple[np.ndarray, bool]]]] = deque()
            schedule_iter = iter(produce_schedule)
            try:
                for _ in range(min(window, len(produce_schedule))):
                    nxt = next(schedule_iter, None)
                    if nxt is None:
                        break
                    pending.append((nxt, executor.submit(_produce, nxt)))

                while pending:
                    _check_cancel()
                    src_idx, fut = pending.popleft()
                    frame_bgr, used_proxy = fut.result()
                    if used_proxy:
                        raw_proxy_frames += 1
                    # Keep producer pool fed while encoder compresses current frame.
                    if should_cancel is None or not should_cancel():
                        nxt = next(schedule_iter, None)
                        if nxt is not None:
                            pending.append((nxt, executor.submit(_produce, nxt)))
                    _check_cancel()
                    writer.write(frame_bgr)
                    written_count += 1
                    if use_ping_pong_cache and 1 <= src_idx < last_forward_idx:
                        reverse_cache[src_idx] = frame_bgr
                    else:
                        del frame_bgr
                    _emit_progress(written_count)
            finally:
                for _, fut in pending:
                    fut.cancel()
                executor.shutdown(wait=True, cancel_futures=True)

        # Reverse pass from prepared uint8 frames (zero re-decode / re-burn / re-resize).
        if use_ping_pong_cache:
            for src_idx in range(len(frames) - 2, 0, -1):
                _check_cancel()
                frame_bgr = reverse_cache.pop(src_idx)
                writer.write(frame_bgr)
                del frame_bgr
                written_count += 1
                _emit_progress(written_count)
            reverse_cache.clear()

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
            fps=opts.fps,
            frame_count=written_count,
            duration_sec=written_count / max(FPS_MIN, float(opts.fps)),
            used_ping_pong_cache=use_ping_pong_cache,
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
