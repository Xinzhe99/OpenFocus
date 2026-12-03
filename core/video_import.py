"""Keep native video reads outside the GUI process so cancellation can stop them."""
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import time

import cv2
import numpy as np


SUPPORTED_VIDEO_FORMATS = frozenset({'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'})
_WRITE_CHUNK_BYTES = 16 * 1024 * 1024
_SPACE_CHECK_QUANTUM = 64 * 1024 * 1024
_SPAWN = multiprocessing.get_context('spawn')


def is_video_file(filepath: str) -> bool:
    """Return True when ``filepath`` carries a supported video extension."""
    return os.path.splitext(os.fspath(filepath))[1].lower() in SUPPORTED_VIDEO_FORMATS


def video_failure_outcome(message: str | None) -> str:
    """Map a video import failure message to an allowlisted diagnostic outcome."""
    text = str(message or '')
    if text == 'Video file does not exist':
        return 'video_not_found'
    if text.startswith('Unsupported video format:'):
        return 'unsupported_video_format'
    if text == 'Failed to open video file':
        return 'video_open_failed'
    if text == 'No frames could be extracted from the video':
        return 'no_video_frames'
    if text.startswith('Video decoder exited unexpectedly'):
        return 'video_decoder_exited'
    return 'video_decode_failed'


def _available_disk_bytes(directory: Path) -> int:
    usage = shutil.disk_usage(directory)
    reserve = max(1024 ** 3, min(usage.total // 20, 4 * 1024 ** 3))
    return max(0, usage.free - reserve)


def _ensure_disk_space(directory: Path, required_bytes: int) -> None:
    try:
        available = _available_disk_bytes(directory)
    except OSError as exc:
        from core.frame_storage import ScratchSpaceError
        raise ScratchSpaceError(directory, required_bytes, None, str(exc)) from exc
    if required_bytes > available:
        from core.frame_storage import ScratchSpaceError
        raise ScratchSpaceError(directory, required_bytes, available)


def _write_frame_bytes(fd: int, frame: np.ndarray) -> int:
    array = frame if frame.flags.c_contiguous else np.ascontiguousarray(frame)
    nbytes = array.nbytes
    if not nbytes:
        return 0
    view = memoryview(array).cast('B')
    while view:
        written = os.write(fd, view[:_WRITE_CHUNK_BYTES])
        if written <= 0:
            raise OSError('Frame write made no progress')
        view = view[written:]
    return nbytes


def _downscale_video_frame(frame: np.ndarray, scale_factor: float) -> np.ndarray:
    if scale_factor != 1.0 and 0 < scale_factor < 1.0:
        width = max(1, int(frame.shape[1] * scale_factor))
        height = max(1, int(frame.shape[0] * scale_factor))
        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return frame


def _decode_video_file(video_path: str, scale: float, pixels_path: Path,
                       on_progress=None):
    """Decode ``video_path`` to raw C-order frames in ``pixels_path``."""
    video_path = os.fspath(video_path)
    if not os.path.isfile(video_path):
        return False, "Video file does not exist", []
    if not is_video_file(video_path):
        ext = os.path.splitext(video_path)[1].lower()
        return False, f"Unsupported video format: {ext}", []

    cap = cv2.VideoCapture(video_path)
    layouts = []
    frame_index = 0
    verified_bytes = 0
    written_bytes = 0
    directory = pixels_path.parent
    try:
        if not cap.isOpened():
            return False, "Failed to open video file", []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if on_progress is not None:
            on_progress(0, max(0, total_frames))

        with pixels_path.open('wb', buffering=0) as stream:
            fd = stream.fileno()
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                scaled = _downscale_video_frame(frame, scale)
                needed = scaled.nbytes
                if written_bytes + needed > verified_bytes:
                    # Estimate remaining capacity once per quantum instead of
                    # calling statvfs/GetDiskFreeSpaceEx on every frame.
                    reserve_ahead = max(needed, _SPACE_CHECK_QUANTUM)
                    if frame_index == 0 and total_frames > 1:
                        reserve_ahead = max(reserve_ahead, needed * total_frames)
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
                    on_progress(frame_index, max(0, total_frames))
    finally:
        cap.release()

    if not frame_index:
        return False, "No frames could be extracted from the video", []

    message = f"Loaded {frame_index} frame(s) from video"
    if total_frames > 0 and frame_index < total_frames:
        message += f" (expected: {total_frames})"
    if on_progress is not None:
        on_progress(frame_index, frame_index)
    return True, message, layouts


def _extract_thumbnail_frame(video_path: str, scale_factor: float = 1.0,
                             max_edge: int = 60):
    if not os.path.isfile(video_path) or not is_video_file(video_path):
        return None
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return None
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return None
    finally:
        cap.release()
    height, width = frame.shape[:2]
    full_edge = max(height, width)
    factor = scale_factor if 0 < scale_factor < 1.0 else 1.0
    edge = min(max_edge, max(1, round(full_edge * factor)))
    ratio = min(1.0, edge / full_edge)
    if ratio < 1.0:
        frame = cv2.resize(
            frame,
            (max(1, round(width * ratio)), max(1, round(height * ratio))),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(frame)


def _run_child(target, args, should_cancel, *, on_poll=None):
    """Return the exit code, or None once a cancelled child has been reaped."""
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
        # Only the child owns the native decoder. Cancellation does not depend
        # on read(), open(), or release() returning, and the parent owns cleanup.
        if process.pid is not None:
            if process.is_alive():
                process.kill()
            process.join()
        process.close()


def _decode_video_child(video_path, scale, pixels_path, result_path, progress=None):
    pixels_path = Path(pixels_path)
    result_path = Path(result_path)
    report_progress = None
    if progress is not None:
        def report_progress(done, total):
            progress[1] = max(0, total)
            progress[0] = done

    try:
        ok, message, layouts = _decode_video_file(video_path, scale, pixels_path, report_progress)
    except Exception as exc:
        ok, message, layouts = False, str(exc), []
    with result_path.open('w', encoding='utf-8') as stream:
        json.dump((ok, message, layouts if ok else []), stream)


def _video_session_child(connection):
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                break
            if request is None or request[0] == 'shutdown':
                break
            kind = request[0]
            if kind == 'decode':
                _, video_path, scale, pixels_path, result_path, want_progress = request
                last_emit = 0.0

                def on_progress(done, total):
                    nonlocal last_emit
                    now = time.monotonic()
                    if done == 0 or done == total or now - last_emit >= 0.05:
                        last_emit = now
                        connection.send(('progress', int(done), int(total)))

                try:
                    ok, message, layouts = _decode_video_file(
                        video_path, scale, Path(pixels_path),
                        on_progress if want_progress else None,
                    )
                except Exception as exc:
                    ok, message, layouts = False, str(exc), []
                with Path(result_path).open('w', encoding='utf-8') as stream:
                    json.dump((ok, message, layouts if ok else []), stream)
                connection.send(('done',))
            elif kind == 'thumbnail':
                _, video_path, scale_factor, max_edge = request
                try:
                    thumb = _extract_thumbnail_frame(video_path, scale_factor, max_edge)
                except Exception:
                    thumb = None
                if thumb is None:
                    connection.send(('thumbnail', False, b'', (), ''))
                else:
                    connection.send(('thumbnail', True, thumb.tobytes(), thumb.shape, thumb.dtype.str))
    finally:
        connection.close()


class VideoDecodeSession:
    """Reusable out-of-process video decoder for batch jobs and thumbnail scans.

    Spawns at most one lightweight child process (importing only OpenCV/NumPy)
    and kills it immediately if ``should_cancel()`` trips during a blocked read.
    """

    def __init__(self):
        self._process = None
        self._conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _ensure_started(self):
        if self._process is not None and self._process.is_alive() and self._conn is not None:
            return
        self.close()
        parent_conn, child_conn = _SPAWN.Pipe()
        process = _SPAWN.Process(
            target=_video_session_child,
            args=(child_conn,),
            name='OpenFocus video session',
            daemon=True,
        )
        try:
            process.start()
        except Exception:
            parent_conn.close()
            child_conn.close()
            raise
        child_conn.close()
        self._process = process
        self._conn = parent_conn

    def _kill(self):
        conn, self._conn = self._conn, None
        process, self._process = self._process, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if process is not None:
            try:
                if process.pid is not None:
                    if process.is_alive():
                        process.kill()
                    process.join()
                process.close()
            except (OSError, ValueError):
                pass

    def close(self):
        conn, self._conn = self._conn, None
        process, self._process = self._process, None
        if conn is not None:
            try:
                if process is not None and process.is_alive():
                    conn.send(('shutdown',))
            except (OSError, EOFError, BrokenPipeError):
                pass
            try:
                conn.close()
            except OSError:
                pass
        if process is not None:
            try:
                if process.pid is not None:
                    if process.is_alive():
                        process.join(timeout=0.5)
                    if process.is_alive():
                        process.kill()
                    process.join()
                process.close()
            except (OSError, ValueError):
                pass

    def _await_response(self, should_cancel, on_message):
        while not should_cancel():
            conn = self._conn
            process = self._process
            if conn is None or process is None:
                return False, None
            if conn.poll(0.05):
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    code = process.exitcode
                    self._kill()
                    return False, code
                done, payload = on_message(msg)
                if done:
                    return True, payload
            elif not process.is_alive():
                # Drain any message written right before process exit.
                while conn.poll(0):
                    try:
                        msg = conn.recv()
                    except (EOFError, OSError):
                        break
                    done, payload = on_message(msg)
                    if done:
                        return True, payload
                code = process.exitcode
                self._kill()
                return False, code
        self._kill()
        return None, None

    def decode(self, video_path: str, scale: float, pixels_path: Path,
               result_path: Path, should_cancel, progress_callback=None):
        """Run one decode inside the warm child. Return exit code or None on cancel."""
        if should_cancel():
            return None
        self._ensure_started()
        try:
            self._conn.send((
                'decode', os.fspath(video_path), float(scale),
                str(pixels_path), str(result_path), progress_callback is not None,
            ))
        except (OSError, BrokenPipeError):
            self._kill()
            self._ensure_started()
            self._conn.send((
                'decode', os.fspath(video_path), float(scale),
                str(pixels_path), str(result_path), progress_callback is not None,
            ))

        def handle(msg):
            if msg[0] == 'progress' and progress_callback is not None:
                try:
                    progress_callback(int(msg[1]), int(msg[2]))
                except Exception:
                    pass
                return False, None
            if msg[0] == 'done':
                return True, 0
            return False, None

        ok, status = self._await_response(should_cancel, handle)
        if ok is None or should_cancel():
            return None
        if ok:
            return 0
        return status if status not in (None, 0) else 1

    def thumbnail(self, video_path: str, scale_factor: float = 1.0,
                  should_cancel=None, max_edge: int = 60):
        """Extract a bounded frame-0 thumbnail from ``video_path``."""
        cancel_fn = should_cancel or (lambda: False)
        if cancel_fn():
            return None
        self._ensure_started()
        try:
            self._conn.send(('thumbnail', os.fspath(video_path), float(scale_factor), int(max_edge)))
        except (OSError, BrokenPipeError):
            self._kill()
            self._ensure_started()
            self._conn.send(('thumbnail', os.fspath(video_path), float(scale_factor), int(max_edge)))

        def handle(msg):
            if msg[0] == 'thumbnail':
                _, ok, raw, shape, dtype_str = msg
                if not ok:
                    return True, None
                arr = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape).copy()
                return True, arr
            return False, None

        ok, thumb = self._await_response(cancel_fn, handle)
        return thumb if ok else None


def extract_video_thumbnail(video_path: str, scale_factor: float = 1.0,
                            should_cancel=None, *, session: VideoDecodeSession = None,
                            max_edge: int = 60):
    """Return a bounded BGR preview of frame 0 of ``video_path``, or None."""
    if session is not None:
        return session.thumbnail(video_path, scale_factor, should_cancel, max_edge=max_edge)
    with VideoDecodeSession() as own_session:
        return own_session.thumbnail(video_path, scale_factor, should_cancel, max_edge=max_edge)


def load_video(video_path, scale, should_cancel, progress_callback=None, *, session=None):
    """Return ordered video frames in storage owned by the stack on success."""
    from core import frame_storage, scratch_registry
    from utils.logging_setup import get_logger

    logger = get_logger(__name__)
    directory = Path(tempfile.mkdtemp(prefix='openfocus-video-', dir=frame_storage.storage_directory()))
    pixels_path = directory / 'openfocus-video-frames.bin'
    result_path = directory / 'openfocus-video-result.json'
    images = []
    adopted = False
    progress = None
    last_reported = (-1, -1)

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
                pass

    try:
        for path in (directory, pixels_path, result_path):
            scratch_registry.register(path)
        # Wait for the child before reading the manifest or mapping pixels. A
        # blocked decoder cannot leave the supervising thread reading a pipe.
        if session is not None:
            code = session.decode(
                video_path, scale, pixels_path, result_path,
                should_cancel, progress_callback=progress_callback,
            )
        else:
            if progress_callback is not None:
                progress = _SPAWN.Array('i', 2, lock=False)
            code = _run_child(
                _decode_video_child,
                (video_path, scale, pixels_path, result_path, progress),
                should_cancel,
                on_poll=poll_progress if progress is not None else None,
            )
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
            # The scratch writer stores each frame in C order.
            strides = [0] * len(shape)
            frame_size = np.dtype(dtype).itemsize
            for axis in range(len(shape) - 1, -1, -1):
                strides[axis] = frame_size
                frame_size *= shape[axis]
            images.append(frame_storage.open_frame({
                'path': pixels_path, 'shape': shape, 'dtype': dtype, 'offset': offset,
                'strides': strides, 'cleanup_directory': directory,
            }, owned=True))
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
                pass  # The last mapped frame may have removed the directory.
            except OSError:
                logger.warning('Could not remove video import scratch', exc_info=True)


def _probe_video_child(video_path, dimensions):
    capture = cv2.VideoCapture(video_path)
    try:
        if capture.isOpened():
            dimensions[0] = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            dimensions[1] = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()


def probe_video_dimensions(video_path, should_cancel):
    """Inspect video geometry for presets while the scale dialog is open."""
    dimensions = _SPAWN.Array('i', 2, lock=False)
    code = _run_child(_probe_video_child, (video_path, dimensions), should_cancel)
    if code == 0 and not should_cancel() and all(value > 0 for value in dimensions):
        return tuple(dimensions)
    return None
