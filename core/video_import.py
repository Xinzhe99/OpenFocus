"""Keep native video reads outside the GUI process so cancellation can stop them."""
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np

from constants import VIDEO_EXTS
from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

SUPPORTED_VIDEO_FORMATS = VIDEO_EXTS
_WRITE_CHUNK_BYTES, _SPACE_CHECK_QUANTUM = 16 * 1024 * 1024, 64 * 1024 * 1024
_MAX_REPORTED_FRAMES = 10_000_000
_MAX_STREAM_FRAMES = 100_000
_SPAWN = multiprocessing.get_context('spawn')
_FAILURE_EXACT = {
    'Video file does not exist': 'video_not_found',
    'Failed to open video file': 'video_open_failed',
    'No frames could be extracted from the video': 'no_video_frames',
}


def is_video_file(filepath: str) -> bool:
    """Return True when ``filepath`` carries a supported video extension."""
    return os.path.splitext(os.fspath(filepath))[1].lower() in SUPPORTED_VIDEO_FORMATS


def video_extension_globs() -> tuple[str, ...]:
    """Return sorted wildcard globs for every supported video container."""
    return tuple(f"*{ext}" for ext in sorted(SUPPORTED_VIDEO_FORMATS))


def video_file_dialog_filter(video_label: str = "Video Files", all_label: str | None = None) -> str:
    """Build a Qt file-dialog filter string synced with ``SUPPORTED_VIDEO_FORMATS``."""
    video_filter = f"{video_label} ({' '.join(video_extension_globs())})"
    return f"{video_filter};;{all_label} (*)" if all_label else video_filter


def folder_video_files(folder_path: str, exclude_paths=()) -> list[tuple[str, str]]:
    """Return naturally sorted ``(name, path)`` pairs for supported video files in ``folder_path``."""
    from utils.path_identity import PathIdentitySet
    excluded = exclude_paths if isinstance(exclude_paths, PathIdentitySet) else PathIdentitySet(exclude_paths)
    with os.scandir(folder_path) as entries:
        videos = [
            (entry.name, entry.path)
            for entry in entries
            if not entry.name.startswith((".", "~"))
            and is_video_file(entry.name)
            and entry.is_file()
            and entry.path not in excluded
        ]
    videos.sort(key=lambda item: natural_sort_key(item[0]))
    return videos


def expand_batch_video_folders(paths, *, exclude_paths=(), listing_errors=None) -> list[str]:
    """Expand video-only batch directories into their contained video stack files.

    Directories containing direct image files (or subfolders with image files)
    remain untouched as normal image-stack folders. Empty directories also stay
    untouched so downstream diagnostics report missing frames normally.
    """
    from core.image_loader import ImageStackLoader
    from utils.path_identity import PathIdentitySet

    loader = ImageStackLoader()
    excluded = exclude_paths if isinstance(exclude_paths, PathIdentitySet) else PathIdentitySet(exclude_paths)
    expanded: list[str] = []
    for raw_path in paths:
        path = os.fspath(raw_path)
        if not os.path.isdir(path):
            expanded.append(path)
            continue
        try:
            if loader.folder_image_files(path, excluded):
                expanded.append(path)
                continue
            if direct_videos := folder_video_files(path, excluded):
                expanded.extend(os.path.normpath(vp) for _, vp in direct_videos)
                continue
            with os.scandir(path) as entries:
                subdirs = sorted(
                    ((e.name, e.path) for e in entries if not e.name.startswith((".", "~")) and e.is_dir()),
                    key=lambda item: natural_sort_key(item[0]),
                )
        except OSError as exc:
            if listing_errors is not None:
                listing_errors[path] = exc
            expanded.append(path)
            continue
        try:
            nested_videos: list[str] = []
            has_image_subdir = False
            for _, sub_path in subdirs:
                if loader.folder_image_files(sub_path, excluded):
                    has_image_subdir = True
                    break
                nested_videos.extend(os.path.normpath(vp) for _, vp in folder_video_files(sub_path, excluded))
            if not has_image_subdir and nested_videos:
                expanded.extend(nested_videos)
            else:
                expanded.append(path)
        except OSError:
            expanded.append(path)
    return expanded


def _safe_positive_int(raw, *, maximum: int = _MAX_REPORTED_FRAMES) -> int:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(value) or value <= 0 or value > maximum:
        return 0
    return int(value)


def _safe_frame_count(cap) -> int:
    return _safe_positive_int(cap.get(cv2.CAP_PROP_FRAME_COUNT), maximum=_MAX_REPORTED_FRAMES)


def _safe_fps(cap) -> float | None:
    try:
        value = float(cap.get(cv2.CAP_PROP_FPS))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _open_video_capture(video_path: str, *, prefer_ffmpeg: bool = False):
    ffmpeg_backend = getattr(cv2, 'CAP_FFMPEG', None)
    if prefer_ffmpeg and ffmpeg_backend is not None:
        try:
            cap = cv2.VideoCapture(video_path, ffmpeg_backend)
            if cap.isOpened():
                return cap, True
            cap.release()
        except TypeError:
            pass
    cap = cv2.VideoCapture(video_path)
    if cap.isOpened() or prefer_ffmpeg or ffmpeg_backend is None:
        return cap, False
    cap.release()
    try:
        fallback = cv2.VideoCapture(video_path, ffmpeg_backend)
        return fallback, True
    except TypeError:
        return cv2.VideoCapture(video_path), False


def _read_first_frame_with_fallback(video_path: str, cap, used_ffmpeg: bool):
    ret, frame = cap.read()
    if ret and frame is not None and frame.size > 0:
        return cap, True, frame
    if used_ffmpeg or getattr(cv2, 'CAP_FFMPEG', None) is None:
        return cap, False, None
    cap.release()
    cap, _ = _open_video_capture(video_path, prefer_ffmpeg=True)
    if not cap.isOpened():
        return cap, False, None
    ret, frame = cap.read()
    if ret and frame is not None and frame.size > 0:
        return cap, True, frame
    return cap, False, None


def video_failure_outcome(message: str | None) -> str:
    """Map a video import failure message to an allowlisted diagnostic outcome."""
    if (text := str(message or '')) in _FAILURE_EXACT:
        return _FAILURE_EXACT[text]
    if text.startswith('Unsupported video format:'):
        return 'unsupported_video_format'
    return 'video_decoder_exited' if text.startswith('Video decoder exited unexpectedly') else 'video_decode_failed'


def _ensure_disk_space(directory: Path, required_bytes: int) -> None:
    try:
        usage = shutil.disk_usage(directory)
        available = max(0, usage.free - max(1024 ** 3, min(usage.total // 20, 4 * 1024 ** 3)))
    except OSError as exc:
        from core.frame_storage import ScratchSpaceError
        raise ScratchSpaceError(directory, required_bytes, None, str(exc)) from exc
    if required_bytes > available:
        from core.frame_storage import ScratchSpaceError
        raise ScratchSpaceError(directory, required_bytes, available)


def _write_frame_bytes(fd: int, frame: np.ndarray) -> int:
    array = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
    if not (nbytes := array.nbytes):
        return 0
    view = memoryview(array).cast('B')
    while view:
        if (written := os.write(fd, view[:_WRITE_CHUNK_BYTES])) <= 0:
            raise OSError('Frame write made no progress')
        view = view[written:]
    return nbytes


def _downscale_video_frame(frame: np.ndarray, scale_factor: float) -> np.ndarray:
    if scale_factor != 1.0 and 0 < scale_factor < 1.0:
        return cv2.resize(frame, (max(1, int(frame.shape[1] * scale_factor)),
                                  max(1, int(frame.shape[0] * scale_factor))), interpolation=cv2.INTER_AREA)
    return frame


def _decode_video_file(video_path: str, scale: float, pixels_path: Path, on_progress=None,
                       frame_range=None, min_frames: int = 1):
    from core.batch_frame_range import BatchFrameRange, MODE_RANGE, MODE_TRIM
    video_path = os.fspath(video_path)
    if not os.path.isfile(video_path):
        return False, "Video file does not exist", []
    if not is_video_file(video_path):
        return False, f"Unsupported video format: {os.path.splitext(video_path)[1].lower()}", []
    range_cfg = BatchFrameRange.from_dict(frame_range)
    active_range = range_cfg.is_active
    skip_leading = (range_cfg.start - 1) if range_cfg.mode == MODE_RANGE else (range_cfg.trim_start if range_cfg.mode == MODE_TRIM else 0)
    stop_exclusive = range_cfg.end if (range_cfg.mode == MODE_RANGE and range_cfg.end > 0) else 0
    trim_trailing = range_cfg.trim_end if range_cfg.mode == MODE_TRIM else 0
    cap, used_ffmpeg = _open_video_capture(video_path)
    layouts, frame_index, verified_bytes, written_bytes, directory = [], 0, 0, 0, pixels_path.parent
    total_frames = 0
    try:
        if not cap.isOpened():
            return False, "Failed to open video file", []
        cap, ret, frame = _read_first_frame_with_fallback(video_path, cap, used_ffmpeg)
        if not cap.isOpened():
            return False, "Failed to open video file", []
        total_frames = _safe_frame_count(cap)
        if on_progress is not None:
            on_progress(0, total_frames)
        if ret and frame is not None and frame.size > 0 and skip_leading > 0:
            # Frame 0 was already read; advance remaining leading frames cheaply via grab().
            frame_index = 1
            while frame_index < skip_leading and frame_index < _MAX_STREAM_FRAMES:
                if not cap.grab():
                    ret, frame = False, None
                    break
                frame_index += 1
            if ret:
                ret, frame = cap.read()
        with pixels_path.open('wb', buffering=0) as stream:
            fd = stream.fileno()
            while ret and frame is not None and frame.size > 0 and frame_index < _MAX_STREAM_FRAMES:
                if stop_exclusive > 0 and frame_index >= stop_exclusive:
                    break
                scaled = _downscale_video_frame(frame, scale)
                needed = scaled.nbytes
                if written_bytes + needed > verified_bytes:
                    remaining_est = (
                        (stop_exclusive - frame_index) if stop_exclusive > 0
                        else (max(0, total_frames - frame_index) if 1 < total_frames <= _MAX_STREAM_FRAMES else 0)
                    )
                    reserve_ahead = max(
                        needed, _SPACE_CHECK_QUANTUM,
                        needed * remaining_est if len(layouts) == 0 and remaining_est > 1 else 0,
                    )
                    try:
                        _ensure_disk_space(directory, reserve_ahead)
                        verified_bytes = written_bytes + reserve_ahead
                    except OSError:
                        _ensure_disk_space(directory, needed)
                        verified_bytes = written_bytes + needed
                written_bytes += _write_frame_bytes(fd, scaled)
                layouts.append((scaled.shape, scaled.dtype.str))
                frame_index += 1
                if on_progress is not None:
                    on_progress(frame_index, max(total_frames, frame_index) if total_frames > 0 else 0)
                if stop_exclusive > 0 and frame_index >= stop_exclusive:
                    break
                ret, frame = cap.read()
    finally:
        cap.release()
    if not frame_index and not layouts:
        return False, "No frames could be extracted from the video", []
    if trim_trailing > 0:
        layouts = layouts[:-trim_trailing] if len(layouts) > trim_trailing else []
    if active_range and len(layouts) < max(1, int(min_frames)):
        actual_total = max(total_frames, frame_index)
        return False, f"Frame range left {len(layouts)} of {actual_total} frame(s); at least {max(1, int(min_frames))} required", []
    if not layouts:
        return False, "No frames could be extracted from the video", []
    message = f"Loaded {len(layouts)} frame(s) from video" + (
        f" (expected: {total_frames})" if not active_range and 0 < total_frames and frame_index < total_frames else "")
    if on_progress is not None:
        on_progress(frame_index, frame_index)
    return True, message, layouts


def _extract_thumbnail_frame(video_path: str, scale_factor: float = 1.0, max_edge: int = 60):
    if not os.path.isfile(video_path) or not is_video_file(video_path):
        return None
    cap, used_ffmpeg = _open_video_capture(video_path)
    try:
        if not cap.isOpened():
            return None
        cap, ret, frame = _read_first_frame_with_fallback(video_path, cap, used_ffmpeg)
        if not ret or frame is None or frame.size == 0:
            return None
    finally:
        cap.release()
    height, width = frame.shape[:2]
    full_edge = max(height, width)
    factor = scale_factor if 0 < scale_factor < 1.0 else 1.0
    if (ratio := min(1.0, min(max_edge, max(1, round(full_edge * factor))) / full_edge)) < 1.0:
        frame = cv2.resize(frame, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                           interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame)


def probe_video_metadata(video_path: str, *, min_count_probe: int = 2) -> dict:
    """Inspect video dimensions, dtype, fps, and reliable frame count.

    Containers such as Matroska (``.mkv``), WebM, MPEG, or MPEG-TS often report
    ``CAP_PROP_FRAME_COUNT <= 0`` or undercount frames in header metadata.
    When the reported count is below ``min_count_probe``, stream frames until
    EOF (bounded by ``_MAX_STREAM_FRAMES``) so validation and inspection get an
    accurate count.
    """
    video_path = os.fspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if not is_video_file(video_path):
        raise ValueError(f"Unsupported video format: {os.path.splitext(video_path)[1].lower()}")
    cap, used_ffmpeg = _open_video_capture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")
        cap, ret, frame = _read_first_frame_with_fallback(video_path, cap, used_ffmpeg)
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_path}")
        if not ret or frame is None or frame.size == 0:
            raise ValueError("No frames could be extracted from the video")
        height, width = int(frame.shape[0]), int(frame.shape[1])
        channels = int(frame.shape[2]) if frame.ndim >= 3 else 1
        dtype_str = str(frame.dtype)
        fps = _safe_fps(cap)
        reported = _safe_frame_count(cap)
        ext = os.path.splitext(video_path)[1].lower()
        estimated_stream = ext in {'.mpg', '.mpeg', '.vob', '.ts', '.m2ts', '.mts'} and reported <= 5000
        if reported >= min_count_probe and not estimated_stream:
            frame_count, exact = reported, False
        else:
            count = 1
            grab = getattr(cap, 'grab', None)
            while count < _MAX_STREAM_FRAMES:
                ok = grab() if callable(grab) else cap.read()[0]
                if not ok:
                    break
                count += 1
            frame_count, exact = count, True
        return {
            "width": width,
            "height": height,
            "channels": channels,
            "dtype": dtype_str,
            "frame_count": frame_count,
            "frame_count_exact": exact,
            "fps": fps,
        }
    finally:
        cap.release()

def _reap_process(process, grace: float = 0.0) -> None:
    if process is None:
        return
    try:
        if process.pid is not None:
            if grace > 0 and process.is_alive():
                process.join(timeout=grace)
            if process.is_alive():
                process.kill()
            process.join()
        process.close()
    except (OSError, ValueError):
        pass

def _run_child(target, args, should_cancel, *, on_poll=None):
    if should_cancel():
        return None
    process = _SPAWN.Process(target=target, args=args, name='OpenFocus video', daemon=True)
    try:
        process.start()
        while not should_cancel():
            process.join(.05)
            if on_poll is not None:
                on_poll()
            if process.exitcode is not None:
                return process.exitcode
        return None
    finally:
        _reap_process(process)

def _write_decode_result(video_path, scale, pixels_path, result_path, on_progress,
                         frame_range=None, min_frames: int = 1):
    try:
        ok, message, layouts = _decode_video_file(
            video_path, scale, Path(pixels_path), on_progress,
            frame_range=frame_range, min_frames=min_frames,
        )
    except Exception as exc:
        ok, message, layouts = False, str(exc), []
    with Path(result_path).open('w', encoding='utf-8') as stream:
        json.dump((ok, message, layouts if ok else []), stream)

def _decode_video_child(video_path, scale, pixels_path, result_path, progress=None,
                        frame_range=None, min_frames: int = 1):
    def report(done, total):
        progress[1] = min(max(0, int(total)), _MAX_REPORTED_FRAMES)
        progress[0] = min(max(0, int(done)), _MAX_REPORTED_FRAMES)
    _write_decode_result(video_path, scale, pixels_path, result_path,
                         report if progress is not None else None,
                         frame_range=frame_range, min_frames=min_frames)

def _video_session_child(connection):
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None or request[0] == 'shutdown':
                break
            if request[0] == 'decode':
                _, video_path, scale, pixels_path, result_path, want_progress, *extra = request
                frame_range = extra[0] if len(extra) >= 1 else None
                min_frames = int(extra[1]) if len(extra) >= 2 else 1
                last_emit = 0.0

                def on_progress(done, total):
                    nonlocal last_emit
                    if done == 0 or done == total or (now := time.monotonic()) - last_emit >= 0.05:
                        last_emit = time.monotonic() if done in (0, total) else now
                        connection.send(('progress', int(done), int(total)))

                _write_decode_result(video_path, scale, pixels_path, result_path,
                                     on_progress if want_progress else None,
                                     frame_range=frame_range, min_frames=min_frames)
                connection.send(('done',))
            elif request[0] == 'thumbnail':
                _, video_path, scale_factor, max_edge = request
                try:
                    thumb = _extract_thumbnail_frame(video_path, scale_factor, max_edge)
                except Exception:
                    thumb = None
                connection.send(('thumbnail', False, b'', (), '') if thumb is None else
                                ('thumbnail', True, thumb.tobytes(), thumb.shape, thumb.dtype.str))
    finally:
        connection.close()

class VideoDecodeSession:
    """Reusable out-of-process video decoder for batch jobs and thumbnail scans."""

    def __init__(self):
        self._process = self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _ensure_started(self):
        if self._process is not None and self._process.is_alive() and self._conn is not None:
            return
        self.close()
        parent_conn, child_conn = _SPAWN.Pipe()
        process = _SPAWN.Process(target=_video_session_child, args=(child_conn,),
                                 name='OpenFocus video session', daemon=True)
        try:
            process.start()
        except Exception:
            parent_conn.close()
            child_conn.close()
            raise
        child_conn.close()
        self._process, self._conn = process, parent_conn

    def _send(self, payload):
        self._ensure_started()
        try:
            self._conn.send(payload)
        except (OSError, BrokenPipeError):
            self._kill()
            self._ensure_started()
            self._conn.send(payload)

    def _kill(self, grace: float = 0.0):
        conn, self._conn, process, self._process = self._conn, None, self._process, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        _reap_process(process, grace=grace)

    def close(self):
        if self._conn is not None and self._process is not None and self._process.is_alive():
            try:
                self._conn.send(('shutdown',))
            except (OSError, EOFError, BrokenPipeError):
                pass
        self._kill(grace=0.5)

    def _await_response(self, should_cancel, on_message):
        while not should_cancel():
            conn, process = self._conn, self._process
            if conn is None or process is None:
                return False, None
            if conn.poll(0.05):
                try:
                    done, payload = on_message(conn.recv())
                except (EOFError, OSError):
                    code = process.exitcode
                    self._kill()
                    return False, code
                if done:
                    return True, payload
            elif not process.is_alive():
                while conn.poll(0):
                    try:
                        done, payload = on_message(conn.recv())
                    except (EOFError, OSError):
                        break
                    if done:
                        return True, payload
                code = process.exitcode
                self._kill()
                return False, code
        self._kill()
        return None, None

    def decode(self, video_path: str, scale: float, pixels_path: Path,
               result_path: Path, should_cancel, progress_callback=None, *,
               frame_range=None, min_frames: int = 1):
        """Run one decode inside the warm child. Return exit code or None on cancel."""
        if should_cancel():
            return None
        self._send(('decode', os.fspath(video_path), float(scale),
                    str(pixels_path), str(result_path), progress_callback is not None,
                    frame_range, int(min_frames)))

        def handle(msg):
            if msg[0] == 'progress' and progress_callback is not None:
                try:
                    progress_callback(int(msg[1]), int(msg[2]))
                except Exception:
                    logger.debug('Video decode progress callback failed', exc_info=True)
                return False, None
            return (True, 0) if msg[0] == 'done' else (False, None)

        ok, status = self._await_response(should_cancel, handle)
        if ok is None or should_cancel():
            return None
        return 0 if ok else (status if status not in (None, 0) else 1)

    def thumbnail(self, video_path: str, scale_factor: float = 1.0, should_cancel=None, max_edge: int = 60):
        """Extract a bounded frame-0 thumbnail from ``video_path``."""
        cancel_fn = should_cancel or (lambda: False)
        if cancel_fn():
            return None
        self._send(('thumbnail', os.fspath(video_path), float(scale_factor), int(max_edge)))

        def handle(msg):
            if msg[0] != 'thumbnail':
                return False, None
            _, ok, raw, shape, dtype_str = msg
            return (True, np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()) if ok else (True, None)

        ok, thumb = self._await_response(cancel_fn, handle)
        return thumb if ok else None

def extract_video_thumbnail(video_path: str, scale_factor: float = 1.0, should_cancel=None, *,
                            session: VideoDecodeSession = None, max_edge: int = 60):
    """Return a bounded BGR preview of frame 0 of ``video_path``, or None."""
    if session is not None:
        return session.thumbnail(video_path, scale_factor, should_cancel, max_edge=max_edge)
    with VideoDecodeSession() as own_session:
        return own_session.thumbnail(video_path, scale_factor, should_cancel, max_edge=max_edge)

def load_video(video_path, scale, should_cancel, progress_callback=None, *, session=None,
               frame_range=None, min_frames: int = 1):
    """Return ordered video frames in storage owned by the stack on success."""
    from core import frame_storage, scratch_registry
    directory = Path(tempfile.mkdtemp(prefix='openfocus-video-', dir=frame_storage.storage_directory()))
    pixels_path, result_path = directory / 'openfocus-video-frames.bin', directory / 'openfocus-video-result.json'
    images, adopted, progress, last_reported = [], False, None, (-1, -1)

    def poll_progress():
        nonlocal last_reported
        if progress is None:
            return
        done, total = int(progress[0]), int(progress[1])
        if (done > 0 or total > 0) and (done, total) != last_reported:
            last_reported = (done, total)
            try:
                progress_callback(done, total)
            except Exception:
                logger.debug('Video decode progress callback failed', exc_info=True)

    try:
        for path in (directory, pixels_path, result_path):
            scratch_registry.register(path)
        if session is not None:
            code = session.decode(video_path, scale, pixels_path, result_path,
                                  should_cancel, progress_callback=progress_callback,
                                  frame_range=frame_range, min_frames=min_frames)
        else:
            if progress_callback is not None:
                progress = _SPAWN.Array('i', 2, lock=False)
            code = _run_child(_decode_video_child,
                              (video_path, scale, pixels_path, result_path, progress, frame_range, int(min_frames)),
                              should_cancel, on_poll=poll_progress if progress is not None else None)
        if code is None or should_cancel():
            return False, 'CANCELLED', []
        if code != 0:
            return False, f'Video decoder exited unexpectedly (exit code {code})', []
        with result_path.open(encoding='utf-8') as stream:
            ok, message, layouts = json.load(stream)
        result_path.unlink()
        if not ok:
            return False, message, []
        offset = 0
        for shape, dtype in layouts:
            if should_cancel():
                return False, 'CANCELLED', []
            strides, frame_size = [0] * len(shape), np.dtype(dtype).itemsize
            for axis in range(len(shape) - 1, -1, -1):
                strides[axis] = frame_size
                frame_size *= shape[axis]
            images.append(frame_storage.open_frame({'path': pixels_path, 'shape': shape, 'dtype': dtype,
                                                    'offset': offset, 'strides': strides,
                                                    'cleanup_directory': directory}, owned=True))
            offset += frame_size
        if should_cancel():
            return False, 'CANCELLED', []
        adopted = True
        return True, message, images
    finally:
        if not adopted:
            images.clear()
            try:
                pixels_path.unlink(missing_ok=True)
                result_path.unlink(missing_ok=True)
                directory.rmdir()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning('Could not remove video import scratch', exc_info=True)

def _probe_video_child(video_path, dimensions):
    capture, used_ffmpeg = _open_video_capture(video_path)
    try:
        if capture.isOpened():
            width = _safe_positive_int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = _safe_positive_int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                capture, ret, frame = _read_first_frame_with_fallback(video_path, capture, used_ffmpeg)
                if ret and frame is not None and frame.size > 0:
                    height, width = int(frame.shape[0]), int(frame.shape[1])
            dimensions[0], dimensions[1] = width, height
    finally:
        capture.release()

def probe_video_dimensions(video_path, should_cancel):
    """Inspect video geometry for presets while the scale dialog is open."""
    dimensions = _SPAWN.Array('i', 2, lock=False)
    code = _run_child(_probe_video_child, (video_path, dimensions), should_cancel)
    return tuple(dimensions) if code == 0 and not should_cancel() and all(v > 0 for v in dimensions) else None
