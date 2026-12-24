"""Comprehensive unit, integration, and GUI tests for Image Stack Video Export."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import cv2
import numpy as np
import pytest

from core import stack_video_export as sve
from core.stack_video_export import (
    VideoExportCancelled,
    VideoExportOptions,
    build_playback_indices,
    compute_duration_seconds,
    compute_output_dimensions,
    effective_frame_count,
    export_stack_video,
    smart_default_resolution,
)
from tests.test_control_channel import control_window  # noqa: F401


def _read_video_frames(path: Path) -> tuple[list[np.ndarray], float, int, int]:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened(), f"VideoCapture failed to open {path}"
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
        return frames, fps, width, height
    finally:
        cap.release()


def _solid_stack(
    count: int,
    h: int = 64,
    w: int = 96,
    dtype=np.uint8,
) -> list[np.ndarray]:
    """Build frames with distinct blue-channel steps for deterministic order checks."""
    frames = []
    for idx in range(count):
        b = int(30 + idx * (200 / max(1, count - 1))) if count > 1 else 120
        g = int(220 - idx * (160 / max(1, count - 1))) if count > 1 else 120
        r = 90
        if dtype == np.uint16:
            color = (b * 257, g * 257, r * 257)
            arr = np.full((h, w, 3), color, dtype=np.uint16)
        elif dtype == np.float32:
            color = (b / 255.0, g / 255.0, r / 255.0)
            arr = np.full((h, w, 3), color, dtype=np.float32)
        else:
            arr = np.full((h, w, 3), (b, g, r), dtype=np.uint8)
        frames.append(arr)
    return frames


# ---------------------------------------------------------------------------
# Pure geometry & sequence helpers
# ---------------------------------------------------------------------------

def test_dimension_and_playback_helpers():
    assert smart_default_resolution(4000, 3000) == "1080p"
    assert smart_default_resolution(1920, 1080) == "original"
    assert smart_default_resolution(1280, 720) == "original"

    assert compute_output_dimensions(1920, 1080, "original") == (1920, 1080, False)
    assert compute_output_dimensions(101, 73, "original") == (102, 74, True)
    assert compute_output_dimensions(4000, 3000, "1080p") == (1920, 1440, False)
    assert compute_output_dimensions(4000, 3000, "720p") == (1280, 960, False)
    assert compute_output_dimensions(6000, 4000, "4k") == (3840, 2560, False)
    # Portrait 4K -> 1080p keeps long edge <= 1920 and even
    ow, oh, _ = compute_output_dimensions(3000, 4000, "1080p")
    assert (ow, oh) == (1440, 1920)
    assert ow % 2 == 0 and oh % 2 == 0

    assert build_playback_indices(4, "forward") == [0, 1, 2, 3]
    assert build_playback_indices(4, "reverse") == [3, 2, 1, 0]
    assert build_playback_indices(4, "ping_pong") == [0, 1, 2, 3, 2, 1]
    assert build_playback_indices(2, "ping_pong") == [0, 1]
    assert build_playback_indices(1, "ping_pong") == [0]
    assert effective_frame_count(5, "ping_pong") == 8
    assert pytest.approx(compute_duration_seconds(5, 16.0, "ping_pong")) == 0.5


# ---------------------------------------------------------------------------
# All 5 container formats & custom FPS readback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("container", ["mp4", "mov", "mkv", "avi", "webm"])
@pytest.mark.parametrize("quality", ["balanced"])
def test_export_all_containers_ffmpeg_readback(tmp_path, container, quality):
    if sve.find_ffmpeg_exe() is None:
        pytest.skip("FFmpeg executable not available")
    frames = _solid_stack(5, h=64, w=96)
    out = tmp_path / f"stack.{container}"
    opts = VideoExportOptions(fps=15.0, container=container, quality=quality)
    res = export_stack_video(frames, str(out), opts)

    assert res.backend == "ffmpeg"
    assert res.width == 96 and res.height == 64
    assert res.frame_count == 5
    assert out.is_file() and out.stat().st_size > 0

    read_frames, fps, w, h = _read_video_frames(out)
    assert (w, h) == (96, 64)
    assert len(read_frames) == 5
    assert abs(fps - 15.0) < 0.5


@pytest.mark.parametrize("quality", ["high", "balanced", "compact"])
def test_export_quality_presets_mp4(tmp_path, quality):
    frames = _solid_stack(4, h=64, w=96)
    out = tmp_path / f"q_{quality}.mp4"
    res = export_stack_video(frames, str(out), VideoExportOptions(fps=15.0, container="mp4", quality=quality))
    assert res.frame_count == 4
    assert out.stat().st_size > 0


@pytest.mark.parametrize("target_fps", [2.5, 15.0, 24.0, 60.0])
def test_export_custom_fps_readback(tmp_path, target_fps):
    frames = _solid_stack(5, h=64, w=96)
    out = tmp_path / f"fps_{target_fps}.mp4"
    res = export_stack_video(frames, str(out), VideoExportOptions(fps=target_fps, container="mp4"))
    assert pytest.approx(res.fps) == target_fps
    read_frames, fps, w, h = _read_video_frames(out)
    assert len(read_frames) == 5
    assert (w, h) == (96, 64)
    assert abs(fps - target_fps) < 0.25


# ---------------------------------------------------------------------------
# Playback modes: Forward, Reverse, Ping-Pong (RAM-cached & streaming fallback)
# ---------------------------------------------------------------------------

def test_playback_modes_order_and_ping_pong_cache_vs_streaming(tmp_path):
    # Distinct blue channel values: 30, 96, 163, 230
    frames = _solid_stack(4, h=64, w=96)

    # 1. Forward
    fwd_path = tmp_path / "fwd.avi"
    export_stack_video(frames, str(fwd_path), VideoExportOptions(fps=10.0, container="avi", playback_mode="forward"))
    fwd_read, _, _, _ = _read_video_frames(fwd_path)
    fwd_blues = [float(f[:, :, 0].mean()) for f in fwd_read]
    assert len(fwd_blues) == 4
    assert fwd_blues[0] < fwd_blues[1] < fwd_blues[2] < fwd_blues[3]

    # 2. Reverse
    rev_path = tmp_path / "rev.avi"
    export_stack_video(frames, str(rev_path), VideoExportOptions(fps=10.0, container="avi", playback_mode="reverse"))
    rev_read, _, _, _ = _read_video_frames(rev_path)
    rev_blues = [float(f[:, :, 0].mean()) for f in rev_read]
    assert len(rev_blues) == 4
    assert rev_blues[0] > rev_blues[1] > rev_blues[2] > rev_blues[3]

    # 3. Ping-Pong with RAM cache (0, 1, 2, 3, 2, 1) -> 6 frames
    pp_cached_path = tmp_path / "pp_cached.avi"
    res_cached = export_stack_video(
        frames,
        str(pp_cached_path),
        VideoExportOptions(fps=10.0, container="avi", playback_mode="ping_pong"),
    )
    assert res_cached.used_ping_pong_cache is True
    assert res_cached.frame_count == 6
    pp_read, _, _, _ = _read_video_frames(pp_cached_path)
    pp_blues = [float(f[:, :, 0].mean()) for f in pp_read]
    assert len(pp_blues) == 6
    assert pp_blues[0] < pp_blues[1] < pp_blues[2] < pp_blues[3]
    assert abs(pp_blues[4] - pp_blues[2]) < 8.0
    assert abs(pp_blues[5] - pp_blues[1]) < 8.0

    # 4. Ping-Pong streaming fallback (ping_pong_cache_cap=0) -> identical order, cache disabled
    pp_stream_path = tmp_path / "pp_stream.avi"
    res_stream = export_stack_video(
        frames,
        str(pp_stream_path),
        VideoExportOptions(fps=10.0, container="avi", playback_mode="ping_pong"),
        ping_pong_cache_cap=0,
    )
    assert res_stream.used_ping_pong_cache is False
    assert res_stream.frame_count == 6
    pp_stream_read, _, _, _ = _read_video_frames(pp_stream_path)
    stream_blues = [float(f[:, :, 0].mean()) for f in pp_stream_read]
    assert len(stream_blues) == 6
    for a, b in zip(pp_blues, stream_blues):
        assert abs(a - b) < 2.0


def test_ping_pong_cache_decodes_each_source_once(tmp_path, monkeypatch):
    frames = _solid_stack(5, h=64, w=96)
    calls: list[int] = []
    orig_prepare = sve._prepare_video_frame

    def spy_prepare(frame, source_index, **kwargs):
        calls.append(source_index)
        return orig_prepare(frame, source_index, **kwargs)

    monkeypatch.setattr(sve, "_prepare_video_frame", spy_prepare)
    out = tmp_path / "pp_once.mp4"
    res = export_stack_video(
        frames,
        str(out),
        VideoExportOptions(fps=15.0, container="mp4", playback_mode="ping_pong"),
        max_workers=1,
    )
    assert res.used_ping_pong_cache is True
    assert res.frame_count == 8
    assert calls == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Resolution presets, odd dimensions, heterogeneous input stack
# ---------------------------------------------------------------------------

def test_resolution_presets_and_odd_dimension_padding(tmp_path):
    # Odd original dimensions: 101x73 -> padded cleanly to 102x74
    odd_frames = [np.full((73, 101, 3), (50, 120, 200), dtype=np.uint8) for _ in range(3)]
    odd_out = tmp_path / "odd.mp4"
    res_odd = export_stack_video(odd_frames, str(odd_out), VideoExportOptions(resolution="original"))
    assert (res_odd.width, res_odd.height) == (102, 74)
    read_odd, _, w, h = _read_video_frames(odd_out)
    assert (w, h) == (102, 74) and len(read_odd) == 3

    # Downscale 2400x1600 -> 720p (1280x854 even-aligned)
    big_frames = [np.full((1600, 2400, 3), (40, 100, 180), dtype=np.uint8) for _ in range(2)]
    down_out = tmp_path / "down_720p.mp4"
    res_down = export_stack_video(big_frames, str(down_out), VideoExportOptions(resolution="720p"))
    assert res_down.width == 1280 and res_down.height % 2 == 0 and res_down.height <= 1280
    read_down, _, dw, dh = _read_video_frames(down_out)
    assert (dw, dh) == (res_down.width, res_down.height) and len(read_down) == 2


def test_heterogeneous_input_stack_letterboxes_cleanly(tmp_path):
    # Frame 0 locks canvas at 160x120; frame 1 is wide 240x60; frame 2 is tall 60x240
    f0 = np.full((120, 160, 3), (200, 200, 200), dtype=np.uint8)
    f1 = np.full((60, 240, 3), (240, 240, 240), dtype=np.uint8)
    f2 = np.full((240, 60, 3), (240, 240, 240), dtype=np.uint8)
    out = tmp_path / "hetero.avi"
    res = export_stack_video([f0, f1, f2], str(out), VideoExportOptions(container="avi", resolution="original"))
    assert (res.width, res.height) == (160, 120)
    assert res.frame_count == 3

    read_frames, _, w, h = _read_video_frames(out)
    assert (w, h) == (160, 120) and len(read_frames) == 3
    # Wide frame 1: top & bottom letterbox bars are black, center strip is bright
    assert float(read_frames[1][2, 80].mean()) < 15.0
    assert float(read_frames[1][60, 80].mean()) > 200.0
    # Tall frame 2: left & right pillarbox bars are black, center column is bright
    assert float(read_frames[2][60, 2].mean()) < 15.0
    assert float(read_frames[2][60, 80].mean()) > 200.0


# ---------------------------------------------------------------------------
# Bit depths, grayscale, LinearRaw, RAW proxy, zero SOURCE_CACHE growth
# ---------------------------------------------------------------------------

def test_bit_depths_grayscale_and_linear_dng(tmp_path, monkeypatch):
    # uint16
    out16 = tmp_path / "u16.mp4"
    res16 = export_stack_video(_solid_stack(3, dtype=np.uint16), str(out16))
    assert res16.frame_count == 3 and out16.stat().st_size > 0

    # float32
    outf = tmp_path / "f32.mp4"
    resf = export_stack_video(_solid_stack(3, dtype=np.float32), str(outf))
    assert resf.frame_count == 3 and outf.stat().st_size > 0

    # 2D grayscale & 3D single-channel
    gray_frames = [np.full((64, 96), 80 + i * 40, dtype=np.uint8) for i in range(3)]
    outg = tmp_path / "gray.mp4"
    resg = export_stack_video(gray_frames, str(outg))
    assert resg.frame_count == 3 and outg.stat().st_size > 0

    ch1_frames = [np.full((64, 96, 1), 100, dtype=np.uint8) for _ in range(2)]
    outc1 = tmp_path / "ch1.mp4"
    resc1 = export_stack_video(ch1_frames, str(outc1))
    assert resc1.frame_count == 2

    # linear_dng_metadata calls develop_linear
    from utils import linear_dng

    developed_calls = []

    def fake_develop(arr, meta):
        developed_calls.append(meta)
        return np.full_like(arr, 32000, dtype=np.uint16)

    monkeypatch.setattr(linear_dng, "develop_linear", fake_develop)
    out_lin = tmp_path / "linear.mp4"
    res_lin = export_stack_video(
        _solid_stack(3, dtype=np.uint16),
        str(out_lin),
        linear_dng_metadata={"sentinel": True},
    )
    assert res_lin.frame_count == 3
    assert len(developed_calls) == 3


def test_raw_proxy_fast_path_and_zero_source_cache_growth(tmp_path, monkeypatch):
    from core import raw_proxy
    from core.source_frames import SOURCE_CACHE, SourceFrame, _fingerprint

    # Create a real PNG on disk wrapped as a SourceFrame to test zero SOURCE_CACHE growth
    img_paths = []
    for i in range(4):
        p = tmp_path / f"img_{i}.png"
        arr = np.full((120, 160, 3), (40 + i * 50, 120, 180), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        p.write_bytes(buf.tobytes())
        img_paths.append(p)

    SOURCE_CACHE.clear()
    src_frames = [
        SourceFrame(
            path=str(p),
            page=0,
            fingerprint=_fingerprint(str(p)),
            shape=(120, 160, 3),
            dtype=np.dtype(np.uint8),
            preview=None,
        )
        for p in img_paths
    ]
    out_png = tmp_path / "source_frames.mp4"
    res = export_stack_video(src_frames, str(out_png), VideoExportOptions(resolution="original"))
    assert res.frame_count == 4
    assert SOURCE_CACHE.bytes == 0, "Streaming video export must not bloat SOURCE_CACHE"

    # Test RAW proxy fast path activation when downscaled <= 1/2 sensor size
    raw_file = tmp_path / "sample.dng"
    raw_file.write_bytes(b"fake-raw")
    raw_frame = SourceFrame(
        path=str(raw_file),
        page=0,
        fingerprint=_fingerprint(str(raw_file)),
        shape=(3000, 4000, 3),
        dtype=np.dtype(np.uint16),
        preview=None,
    )
    proxy_calls: list[tuple[int, object]] = []

    monkeypatch.setattr(raw_proxy, "unwrap_raw_proxy_source", lambda f: f if f is raw_frame else None)

    def fake_proxy(frame, target_width, *, dtype=None, should_cancel=None):
        proxy_calls.append((target_width, dtype))
        return np.full((960, 1280, 3), (100, 150, 200), dtype=np.uint8)

    monkeypatch.setattr(raw_proxy, "decode_raw_rgb_proxy", fake_proxy)
    out_raw = tmp_path / "raw_proxy.mp4"
    res_raw = export_stack_video([raw_frame], str(out_raw), VideoExportOptions(resolution="720p"))
    assert res_raw.raw_proxy_frames == 1
    assert proxy_calls == [(1280, np.uint8)]


# ---------------------------------------------------------------------------
# Annotations (labels, scalebar, watermark) and RGBA rejection
# ---------------------------------------------------------------------------

def test_labels_scalebar_watermark_and_rgba_rejection(tmp_path):
    frames = _solid_stack(3, h=240, w=320)
    label_calls: list[tuple[str, int]] = []

    class DummyLabels:
        def applicable_labels(self, target, index):
            return [True]

        def prepare_bgr_image(self, target, image, index):
            label_calls.append((target, index))
            out = image.copy()
            out[0:12, 0:12] = (255, 255, 255)
            return out

    scale_cfg = {
        "px_um": 1.0,
        "position": "bottom-right",
        "color": "white",
        "font_size": 14,
        "font_bold": False,
        "text_align": "auto",
    }
    watermark_cfg = {
        "text": "OpenFocus",
        "size_percent": 8.0,
        "opacity": 0.4,
        "color": "white",
        "angle": -25.0,
        "density": "sparse",
    }
    out = tmp_path / "annotated.avi"
    res = export_stack_video(
        frames,
        str(out),
        VideoExportOptions(container="avi"),
        target_type="input",
        label_manager=DummyLabels(),
        scale_cfg=scale_cfg,
        watermark_cfg=watermark_cfg,
    )
    assert res.frame_count == 3
    assert sorted(label_calls) == [("input", 0), ("input", 1), ("input", 2)]
    read_frames, _, _, _ = _read_video_frames(out)
    # Top-left 12x12 corner painted white by DummyLabels survived into encoded output
    assert float(read_frames[0][2:10, 2:10].mean()) > 200.0

    # Transparent RGBA rejected without replacing existing destination
    rgba_frames = [np.full((64, 96, 4), (10, 20, 30, 128), dtype=np.uint8)]
    existing = tmp_path / "keep_me.mp4"
    existing.write_bytes(b"ORIGINAL_CONTENT")
    with pytest.raises(ValueError):
        export_stack_video(rgba_frames, str(existing))
    assert existing.read_bytes() == b"ORIGINAL_CONTENT"


# ---------------------------------------------------------------------------
# Dual-backend: OpenCV fallback & VP9 -> VP8 fallback
# ---------------------------------------------------------------------------

def test_opencv_fallback_and_unavailable_format_error(tmp_path, monkeypatch):
    frames = _solid_stack(4, h=64, w=96)
    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: None)

    out_avi = tmp_path / "fallback.avi"
    res_avi = export_stack_video(frames, str(out_avi), VideoExportOptions(fps=12.0, container="avi"))
    assert res_avi.backend == "opencv"
    assert res_avi.frame_count == 4
    read_frames, fps, w, h = _read_video_frames(out_avi)
    assert (w, h) == (96, 64) and len(read_frames) == 4 and abs(fps - 12.0) < 0.5

    # Simulate cv2.VideoWriter failing to open any fourcc -> clear localized RuntimeError
    class ClosedWriter:
        def isOpened(self):
            return False

        def release(self):
            return None

    monkeypatch.setattr(cv2, "VideoWriter", lambda *a, **k: ClosedWriter())
    with pytest.raises(RuntimeError):
        export_stack_video(frames, str(tmp_path / "nope.webm"), VideoExportOptions(container="webm"))


@pytest.mark.parametrize("existing", [False, True])
def test_opencv_rejects_unreadable_output_before_publishing(tmp_path, monkeypatch, existing):
    class UnreadableWriter:
        def __init__(self, path, *_args):
            self.path = Path(path)

        def isOpened(self):
            return True

        def write(self, _frame):
            pass

        def release(self):
            self.path.write_bytes(b"truncated video")

    monkeypatch.setattr(cv2, "VideoWriter", UnreadableWriter)
    dest = tmp_path / "stack.mp4"
    if existing:
        dest.write_bytes(b"previous video")

    with pytest.raises(OSError, match="unreadable video"):
        export_stack_video(_solid_stack(2), str(dest), prefer_ffmpeg=False)

    if existing:
        assert dest.read_bytes() == b"previous video"
    else:
        assert not dest.exists()
    assert not list(tmp_path.glob(".openfocus-video-*"))


def test_opencv_rejects_decodable_output_with_dropped_frames(tmp_path, monkeypatch):
    open_writer = cv2.VideoWriter

    class DroppingWriter:
        def __init__(self, *args):
            self.writer = open_writer(*args)
            self.first = True

        def isOpened(self):
            return self.writer.isOpened()

        def write(self, frame):
            if self.first:
                self.writer.write(frame)
                self.first = False

        def release(self):
            self.writer.release()

    monkeypatch.setattr(cv2, "VideoWriter", DroppingWriter)
    dest = tmp_path / "stack.avi"
    dest.write_bytes(b"previous video")

    with pytest.raises(OSError, match="exported 1 of 4 frames"):
        export_stack_video(_solid_stack(4), str(dest), VideoExportOptions(container="avi"), prefer_ffmpeg=False)

    assert dest.read_bytes() == b"previous video"
    assert not list(tmp_path.glob(".openfocus-video-*"))


@pytest.mark.parametrize("cancel_readback", [False, True])
def test_opencv_counts_decoded_frames_without_metadata(tmp_path, monkeypatch, cancel_readback):
    open_capture = cv2.VideoCapture
    readback_started = threading.Event()

    def capture_without_count(path):
        capture = open_capture(path)

        def read():
            result = capture.read()
            if cancel_readback:
                readback_started.set()
            return result

        return SimpleNamespace(
            isOpened=capture.isOpened,
            read=read,
            get=lambda prop: 0 if prop == cv2.CAP_PROP_FRAME_COUNT else capture.get(prop),
            grab=capture.grab,
            release=capture.release,
        )

    target = tmp_path / "count.avi"
    options = VideoExportOptions(container="avi")
    frames = _solid_stack(4)
    monkeypatch.setattr(cv2, "VideoCapture", capture_without_count)
    if cancel_readback:
        export_stack_video(frames[:2], target, options, prefer_ffmpeg=False)
        previous = target.read_bytes()
        readback_started.clear()
        with pytest.raises(VideoExportCancelled):
            export_stack_video(frames, target, options, prefer_ffmpeg=False, should_cancel=readback_started.is_set)
        assert readback_started.is_set()
        assert target.read_bytes() == previous
        expected = 2
    else:
        export_stack_video(frames, target, options, prefer_ffmpeg=False)
        expected = 4

    assert len(_read_video_frames(target)[0]) == expected
    assert set(tmp_path.iterdir()) == {target}


def test_webm_falls_back_to_libvpx_when_vp9_missing(tmp_path, monkeypatch):
    if sve.find_ffmpeg_exe() is None:
        pytest.skip("FFmpeg executable not available")
    frames = _solid_stack(3, h=64, w=96)
    original_probe = sve._ffmpeg_video_encoders
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: original_probe(exe) - {"libvpx-vp9"})
    out = tmp_path / "vp8_fallback.webm"
    res = export_stack_video(frames, str(out), VideoExportOptions(fps=10.0, container="webm"))
    assert res.backend == "ffmpeg"
    assert res.codec == "libvpx"
    assert out.is_file() and out.stat().st_size > 0


# ---------------------------------------------------------------------------
# Mid-export cancellation, atomic safety, tight ProcessBudget & low disk
# ---------------------------------------------------------------------------

def test_mid_export_cancellation_cleans_temp_and_preserves_existing(tmp_path):
    frames = _solid_stack(10, h=64, w=96)
    dest = tmp_path / "existing.mp4"
    dest.write_bytes(b"KEEP_EXISTING_VIDEO")

    cancel_flag = threading.Event()
    progress_seen: list[tuple[int, int]] = []

    def on_progress(done, total):
        progress_seen.append((done, total))
        if done >= 2:
            cancel_flag.set()

    with pytest.raises(VideoExportCancelled):
        export_stack_video(
            frames,
            str(dest),
            VideoExportOptions(container="mp4"),
            progress_callback=on_progress,
            should_cancel=cancel_flag.is_set,
            max_workers=1,
        )

    assert dest.read_bytes() == b"KEEP_EXISTING_VIDEO"
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".openfocus-video-")]
    assert leftovers == []


def test_tight_process_budget_and_low_disk_refusal_before_decode(tmp_path, monkeypatch):
    from core import frame_storage, resource_policy

    decoded = []

    class TrackingFrame:
        shape = (1080, 1920, 3)
        dtype = np.dtype(np.uint8)

        def __array__(self, dtype=None):
            decoded.append(True)
            return np.zeros(self.shape, dtype=self.dtype)

    # 1. Tight ProcessBudget refuses before decoding
    tight_budget = resource_policy.ProcessBudget(
        comfortable_ram=1024 * 1024,
        maximum_ram=1024 * 1024,
        frame_ram=1024 * 1024,
    )
    with resource_policy.process_budget(tight_budget):
        with pytest.raises(resource_policy.ResourceLimitError):
            export_stack_video([TrackingFrame()], str(tmp_path / "tight.mp4"))
    assert decoded == []

    # 2. Low destination disk space refuses before decoding
    def low_disk(size, directory=None):
        raise frame_storage.ScratchSpaceError(directory or str(tmp_path), size, 128)

    monkeypatch.setattr(frame_storage, "require_disk_space", low_disk)
    dest = tmp_path / "low_disk.mp4"
    dest.write_bytes(b"INTACT")
    with pytest.raises(frame_storage.ScratchSpaceError):
        export_stack_video([TrackingFrame()], str(dest))
    assert decoded == []
    assert dest.read_bytes() == b"INTACT"


# ---------------------------------------------------------------------------
# GUI tests: StackVideoExportDialog, VideoSaverWorker, ExportManager, Menus
# ---------------------------------------------------------------------------

def _wait_for_qt(predicate):
    from PyQt6.QtTest import QTest

    deadline = time.monotonic() + 5.0
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate()


def _wait_for_video_encoders(dialog):
    from locales import trans

    checking = trans.t("video_export_checking_encoders")
    _wait_for_qt(lambda: dialog.fallback_notice_label.text() != checking)


def test_stack_video_export_dialog_gui_presets_summary_persistence_and_themes(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog
    from ui import styles as ui_styles

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset(sve._CODEC_ENCODERS.values()))

    ini_path = str(tmp_path / "video_prefs.ini")
    settings = QSettings(ini_path, QSettings.Format.IniFormat)
    settings.clear()

    # Large 4K odd source -> smart default 1080p
    dlg = StackVideoExportDialog(
        target_type="registered",
        frame_count=24,
        source_size=(4001, 3001),
        settings=settings,
    )
    try:
        assert dlg.options().resolution == "1080p"
        assert dlg.options().container == "mp4"
        assert dlg.options().quality == "balanced"
        assert dlg.options().playback_mode == "forward"
        assert pytest.approx(dlg.options().fps) == 15.0
        assert dlg.fps_preset_buttons[15].isChecked() is True
        assert dlg.effective_frames() == 24
        assert "1920" in dlg.output_summary_label.text()

        # Click 24 FPS preset button
        dlg.fps_preset_buttons[24].click()
        assert pytest.approx(dlg.options().fps) == 24.0
        assert dlg.fps_preset_buttons[24].isChecked() is True
        assert dlg.fps_preset_buttons[15].isChecked() is False

        # Custom fractional FPS unchecks presets and updates live duration
        dlg.fps_spin.setValue(12.5)
        assert not any(btn.isChecked() for btn in dlg.fps_preset_buttons.values())

        # Switch to Original on odd dimensions -> even-aligned note appears
        idx_orig = dlg.resolution_combo.findData("original")
        dlg.resolution_combo.setCurrentIndex(idx_orig)
        assert dlg.output_dimensions() == (4002, 3002, True)
        assert "4002" in dlg.output_summary_label.text()

        # Switch to Ping-Pong -> effective frames = 2*24 - 2 = 46
        idx_pp = dlg.playback_combo.findData("ping_pong")
        dlg.playback_combo.setCurrentIndex(idx_pp)
        assert dlg.effective_frames() == 46
        assert "46" in dlg.output_summary_label.text()

        # Switch format to WebM and quality to High and accept -> persists to QSettings
        dlg.format_combo.setCurrentIndex(dlg.format_combo.findData("webm"))
        dlg.show()
        _wait_for_video_encoders(dlg)
        dlg.quality_combo.setCurrentIndex(dlg.quality_combo.findData("high"))
        dlg.accept()

        # Apply Light, Dark, Neutral Gray stylesheets without error
        for theme in ("light", "dark", "gray"):
            dlg.setStyleSheet(ui_styles.build_stylesheet(theme))
            qapp.processEvents()
    finally:
        dlg.close()
        dlg.deleteLater()

    # Reopen with same QSettings -> remembers all choices
    dlg2 = StackVideoExportDialog(
        target_type="input",
        frame_count=10,
        source_size=(1280, 720),
        settings=settings,
    )
    try:
        opts2 = dlg2.options()
        assert pytest.approx(opts2.fps) == 12.5
        assert opts2.container == "webm"
        assert opts2.quality == "high"
        assert opts2.resolution == "original"
        assert opts2.playback_mode == "ping_pong"
    finally:
        dlg2.close()
        dlg2.deleteLater()

    # Fresh QSettings with small stack -> smart default Original
    fresh_settings = QSettings(str(tmp_path / "fresh.ini"), QSettings.Format.IniFormat)
    fresh_settings.clear()
    dlg3 = StackVideoExportDialog(
        target_type="input",
        frame_count=8,
        source_size=(1280, 960),
        settings=fresh_settings,
    )
    try:
        assert dlg3.options().resolution == "original"
    finally:
        dlg3.close()
        dlg3.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize(("source_size", "limit", "expected"), [
    ((161, 129), 161, (160, 128)),
    ((72, 126), 101, (58, 100)),
    ((81, 65), 8192, (82, 66)),
    ((7, 7), 2, (2, 2)),
])
def test_custom_video_long_edge_matches_summary_and_export(qapp, tmp_path, source_size, limit, expected):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QDialog

    from dialogs.stack_video_export import StackVideoExportDialog

    settings = QSettings(str(tmp_path / "video.ini"), QSettings.Format.IniFormat)
    kwargs = {"target_type": "input", "frame_count": 3, "source_size": source_size, "settings": settings}
    dialog = StackVideoExportDialog(**kwargs)
    try:
        assert dialog.max_edge_spin.isHidden()
        dialog.resolution_combo.setCurrentIndex(dialog.resolution_combo.findData("custom"))
        assert not dialog.max_edge_spin.isHidden()
        dialog.max_edge_spin.setValue(limit)
        assert dialog.output_dimensions()[:2] == expected
        assert str(expected[0]) in dialog.output_summary_label.text()
        assert str(expected[1]) in dialog.output_summary_label.text()
        dialog.show()
        _wait_for_video_encoders(dialog)
        dialog.export_btn.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        opts = dialog.options()
        result = export_stack_video(_solid_stack(3, h=source_size[1], w=source_size[0]),
                                    str(tmp_path / "custom.mp4"), opts)
        frames, _, width, height = _read_video_frames(Path(result.output_path))
        assert (width, height) == expected
        assert len(frames) == 3
    finally:
        dialog.close()
        dialog.deleteLater()

    reopened = StackVideoExportDialog(**kwargs)
    try:
        assert not reopened.max_edge_spin.isHidden()
        assert reopened.max_edge_spin.value() == limit
        assert reopened.output_dimensions()[:2] == expected
        reopened.resolution_combo.setCurrentIndex(reopened.resolution_combo.findData("original"))
        assert reopened.max_edge_spin.isHidden()
        assert reopened.output_dimensions() == compute_output_dimensions(*source_size)
        reopened.reject()
        assert settings.value("export/video_resolution") == "custom"
    finally:
        reopened.close()
        reopened.deleteLater()
        qapp.processEvents()


def test_video_saver_worker_runs_and_emits_signals(qapp, tmp_path):
    from PyQt6.QtCore import QEventLoop
    from ui.workers import VideoSaverWorker

    frames = _solid_stack(4, h=64, w=96)
    out = tmp_path / "worker.mp4"
    progress_events: list[tuple[int, int]] = []
    finished_events: list[tuple[bool, str, object]] = []

    worker = VideoSaverWorker(
        frames,
        str(out),
        VideoExportOptions(fps=15.0, container="mp4"),
        label_manager=None,
        target_type="registered",
    )
    loop = QEventLoop()
    worker.progress_signal.connect(lambda d, t: progress_events.append((d, t)))
    worker.finished_signal.connect(lambda ok, msg, res: finished_events.append((ok, msg, res)))
    worker.finished.connect(loop.quit)
    worker.start()
    loop.exec()
    worker.wait()

    assert len(finished_events) == 1
    ok, msg, res = finished_events[0]
    assert ok is True
    assert Path(msg) == out
    assert res is not None and res.frame_count == 4
    assert progress_events and progress_events[-1] == (4, 4)


@pytest.mark.parametrize("template_enabled", [False, True])
def test_export_manager_save_as_video_and_menu_wiring(qapp, tmp_path, monkeypatch, template_enabled):
    from PyQt6.QtCore import QEventLoop
    from PyQt6.QtWidgets import QMainWindow
    from controllers import export_manager as em_mod
    from ui.menus import setup_menus

    class DummyWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.ui_objs = {}
            self.registration_results = []
            self.raw_images = []
            self.image_source_paths = []
            self.linear_dng_metadata = None
            self.output_name_prefix = ""
            self.output_filename_template = ""
            self.label_manager = SimpleNamespace(
                snapshot=lambda: None,
                show_add_label_dialog=lambda *a, **k: None,
                delete_registered_labels=lambda *a, **k: None,
                delete_input_labels=lambda *a, **k: None,
                delete_output_labels=lambda *a, **k: None,
                delete_all_labels=lambda *a, **k: None,
            )
            self.output_manager = SimpleNamespace(export_all_results=lambda *a, **k: None)
            self.source_manager = SimpleNamespace(
                clear_image_stack=lambda *a, **k: None,
                reset_current_stack=lambda *a, **k: None,
                prompt_and_load_frames=lambda *a, **k: None,
            )

        def current_fusion_method(self):
            return "openfocus_b"

        def current_alignment_method(self):
            return "ecc"

    win = DummyWindow()
    for name in (
        "open_folder_dialog", "open_video_dialog", "open_project_dialog",
        "save_project_dialog", "open_template_dialog", "save_template_dialog",
        "undo", "redo", "rotate_stack", "flip_stack", "resize_all_images",
        "show_retouch_dialog", "show_standalone_retouch", "show_batch_processing_dialog",
        "show_compare_dialog", "show_depth_map_dialog", "show_scale_bar_dialog",
        "show_watermark_dialog", "remove_watermark", "remove_scale_bar",
        "show_advanced_settings_dialog", "restore_default_settings", "set_use_gpu",
        "apply_theme", "set_language", "check_for_updates", "install_update_now",
        "show_quick_start", "show_feedback_dialog", "show_contact_info",
        "show_account_dialog",
    ):
        setattr(win, name, lambda *a, **k: None)

    manager = em_mod.ExportManager(win)
    win.export_manager = manager
    setup_menus(win)

    try:
        # Menu placement: right below Save as Multi-page TIFF in both submenus
        reg_actions = win.ui_objs["menu_registered_stack"].actions()
        assert reg_actions.index(win.ui_objs["action_save_video_reg"]) == (
            reg_actions.index(win.ui_objs["action_save_mtiff_reg"]) + 1
        )
        inp_actions = win.ui_objs["menu_input_stack"].actions()
        assert inp_actions.index(win.ui_objs["action_save_video_input"]) == (
            inp_actions.index(win.ui_objs["action_save_mtiff_input"]) + 1
        )

        # Empty-stack warnings for both registered and input
        from locales import trans
        warnings: list[tuple[str, str]] = []
        monkeypatch.setattr(em_mod, "show_warning_box", lambda _w, t, m: warnings.append((t, m)))
        win.ui_objs["action_save_video_reg"].trigger()
        win.ui_objs["action_save_video_input"].trigger()
        assert [t for t, _ in warnings] == [
            trans.t("msg_no_registered_images_title"),
            trans.t("msg_no_input_images_title"),
        ]

        # End-to-end save_as_video("registered") and save_as_video("input")
        win.registration_results = _solid_stack(4, h=64, w=96)
        win.raw_images = _solid_stack(5, h=64, w=96)
        win.image_filenames = [f"plane{i + 1}.png" for i in range(5)]
        win.image_source_paths = [str(tmp_path / "capture.mov")] * 5
        win.excluded_frames = {0}

        saved_boxes: list[tuple[str, str]] = []
        monkeypatch.setattr(
            em_mod,
            "_show_saved_box_with_open_folder",
            lambda _w, title, text, info, path, **kw: saved_boxes.append((text, path)),
        )
        monkeypatch.setattr(em_mod.scalebar, "export_cfg", lambda *a, **k: None)
        from utils import watermark as wm_mod
        monkeypatch.setattr(wm_mod, "export_cfg", lambda *a, **k: None)

        class FakeDialog:
            def __init__(self, *args, **kwargs):
                self.stride = 2 if kwargs["target_type"] == "input" else 1

            def exec(self):
                return True

            def options(self):
                return VideoExportOptions(fps=15.0, container="mp4", stride=self.stride)

        monkeypatch.setattr(em_mod, "StackVideoExportDialog", FakeDialog, raising=False)

        for target_type, fname in (("registered", "reg_out.mp4"), ("input", "inp_out.mp4")):
            out_path = tmp_path / fname
            if target_type == "input":
                win.output_name_prefix = "scope"
                if template_enabled:
                    win.output_filename_template = (
                        "[SOURCE_FILE_NAME]_[FIRST_FILE]_[LAST_FILE]_[FRAMES]_[WIDTH]x[HEIGHT].tif")

            def choose(_parent, _title, proposed, _filters):
                if target_type == "input":
                    name = Path(proposed).name
                    if template_enabled:
                        assert name == "scope_capture_plane2_plane4_2_96x64.mp4"
                    else:
                        assert name.startswith("Input_Stack_") and name.endswith(".mp4")
                return str(out_path), "MP4 Video (*.mp4)"

            monkeypatch.setattr(
                em_mod.FileDialog,
                "getSaveFileName",
                staticmethod(choose),
            )
            loop = QEventLoop()
            manager.save_as_video(target_type=target_type)
            assert manager.video_worker is not None
            manager.video_worker.finished.connect(loop.quit)
            loop.exec()
            qapp.processEvents()
            assert out_path.is_file() and out_path.stat().st_size > 0

        assert len(saved_boxes) == 2
        assert Path(saved_boxes[0][1]) == tmp_path / "reg_out.mp4"
        assert Path(saved_boxes[1][1]) == tmp_path / "inp_out.mp4"

        # Overwrite protection against source file
        src_guard = tmp_path / "source_frame.mp4"
        src_guard.write_bytes(b"SOURCE")
        win.image_source_paths = [str(src_guard)]
        errors: list[str] = []
        monkeypatch.setattr(em_mod, "show_error_box", lambda _w, _t, _m, info="": errors.append(info))
        monkeypatch.setattr(
            em_mod.FileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(src_guard), "MP4 Video (*.mp4)")),
        )
        manager.save_as_video(target_type="input")
        assert manager.video_worker is None
        assert len(errors) == 1
        assert src_guard.read_bytes() == b"SOURCE"
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# QA Boundary Regressions: Unconfirmed overwrite & FFmpeg write/close cancel
# ---------------------------------------------------------------------------

def test_save_picker_rejects_unsupported_suffix_without_overwriting_existing(qapp, tmp_path, monkeypatch):
    """Real Qt picker choosing clip.other under All Files (*) must never overwrite clip.mp4."""
    import time
    from PyQt6.QtCore import QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QMainWindow
    from controllers import export_manager as em
    from dialogs.stack_video_export import StackVideoExportDialog
    from ui import file_dialogs
    from utils import settings_store, watermark

    old_path = tmp_path / "clip.mp4"
    chosen_path = tmp_path / "clip.other"
    marker = b"PREVIOUS VIDEO CONTENT"
    old_path.write_bytes(marker)

    window = QMainWindow()
    window.raw_images = _solid_stack(3, h=48, w=64)
    window.image_source_paths = []
    window.linear_dng_metadata = None
    window.label_manager = SimpleNamespace(snapshot=lambda: None)
    manager = em.ExportManager(window)

    monkeypatch.setattr(file_dialogs, "_use_native_file_dialog", lambda: False)
    monkeypatch.setattr(settings_store, "image_save_default", lambda name: str(tmp_path / name))
    monkeypatch.setattr(em.scalebar, "export_cfg", lambda *a, **k: None)
    monkeypatch.setattr(watermark, "export_cfg", lambda *a, **k: None)
    error_boxes: list[tuple[str, str]] = []
    monkeypatch.setattr(
        em,
        "show_error_box",
        lambda _w, title, text, info="": error_boxes.append((text, info)),
    )
    saved: list[str] = []
    monkeypatch.setattr(
        em,
        "_show_saved_box_with_open_folder",
        lambda *args, **kw: saved.append(args[-1]),
    )

    selected: list[Path] = []
    driver_errors: list[BaseException] = []
    timer = QTimer(window, interval=5)
    deadline = time.monotonic() + 5.0

    def drive_modal():
        dialog = QApplication.activeModalWidget()
        try:
            if time.monotonic() > deadline:
                raise AssertionError("unexpected modal dialog remained open")
            if isinstance(dialog, StackVideoExportDialog):
                dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("mp4"))
                dialog.accept()
            elif isinstance(dialog, file_dialogs.FileDialog) and not selected:
                dialog.selectNameFilter("All Files (*)")
                dialog.selectFile(str(chosen_path))
                picked = Path(dialog.selectedFiles()[0])
                assert picked == chosen_path and not picked.exists()
                selected.append(picked)
                dialog.accept()
        except BaseException as exc:
            driver_errors.append(exc)
            if dialog is not None:
                dialog.reject()

    timer.timeout.connect(drive_modal)
    try:
        window.show()
        timer.start()
        manager.save_as_video("input")
        timer.stop()
        wait_deadline = time.monotonic() + 4.0
        while manager.video_worker is not None and time.monotonic() < wait_deadline:
            QTest.qWait(5)
        assert not driver_errors
        assert selected == [chosen_path]
        assert manager.video_worker is None
        assert not saved
        assert len(error_boxes) == 1
        assert ".other" in error_boxes[0][1]
        assert old_path.read_bytes() == marker
        assert not chosen_path.exists()
    finally:
        timer.stop()
        for worker in manager.active_workers():
            worker.cancel()
            worker.wait(3000)
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_bare_filename_existing_destination_requires_explicit_confirmation(qapp, tmp_path, monkeypatch):
    """Bare filename without extension must prompt before overwriting existing <stem>.mp4."""
    from PyQt6.QtWidgets import QMainWindow, QMessageBox
    from controllers import export_manager as em

    existing = tmp_path / "clip.mp4"
    existing.write_bytes(b"KEEP_EXISTING")

    window = QMainWindow()
    window.raw_images = _solid_stack(3, h=48, w=64)
    window.image_source_paths = []
    window.linear_dng_metadata = None
    window.label_manager = SimpleNamespace(snapshot=lambda: None)
    manager = em.ExportManager(window)

    monkeypatch.setattr(em.scalebar, "export_cfg", lambda *a, **k: None)
    from utils import watermark as wm_mod
    monkeypatch.setattr(wm_mod, "export_cfg", lambda *a, **k: None)

    class FakeDialog:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return True

        def options(self):
            return VideoExportOptions(fps=15.0, container="mp4")

    monkeypatch.setattr(em, "StackVideoExportDialog", FakeDialog, raising=False)
    monkeypatch.setattr(
        em.FileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(tmp_path / "clip"), "MP4 Video (*.mp4)")),
    )

    prompted: list[str] = []

    def decline_overwrite(self):
        prompted.append(self.text())
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "exec", decline_overwrite)
    try:
        manager.save_as_video("input")
        assert len(prompted) == 1
        assert manager.video_worker is None
        assert existing.read_bytes() == b"KEEP_EXISTING"
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_cancel_terminates_ffmpeg_during_close_finalization(tmp_path, monkeypatch):
    """Cancel during FFmpeg close() finalization terminates subprocess promptly (<1.5s)."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    import sys
    import time

    waiting = tmp_path / "encoder-finalizing"
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"PREVIOUS VIDEO CONTENT")
    cancel = threading.Event()
    processes = []
    real_popen = sve.subprocess.Popen
    sentinel = "test-ffmpeg-finalizer"
    script = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "sys.stdin.buffer.read()\n"
        "Path(sys.argv[1]).touch()\n"
        "time.sleep(6)\n"
    )

    def slow_finalize(cmd, *args, **kwargs):
        if not isinstance(cmd, list) or cmd[0] != sentinel:
            return real_popen(cmd, *args, **kwargs)
        proc = real_popen([sys.executable, "-B", "-c", script, str(waiting)], *args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: sentinel)
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset({"libx264"}))
    monkeypatch.setattr(sve.subprocess, "Popen", slow_finalize)
    frames = [np.full((16, 16, 3), 120, dtype=np.uint8)]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(export_stack_video, frames, str(output), should_cancel=cancel.is_set)
        try:
            deadline = time.monotonic() + 3.0
            while not waiting.exists():
                assert time.monotonic() < deadline, "encoder never reached finalization"
                time.sleep(0.01)
            assert len(processes) == 1
            cancel.set()
            try:
                with pytest.raises(VideoExportCancelled):
                    future.result(timeout=1.5)
            except FutureTimeout:
                pytest.fail("Cancel hung while waiting for FFmpeg finalization")
            assert processes[0].poll() is not None
            assert output.read_bytes() == b"PREVIOUS VIDEO CONTENT"
            assert not list(tmp_path.glob(".openfocus-video-*"))
        finally:
            cancel.set()
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()


def test_cancel_breaks_blocked_ffmpeg_stdin_write(tmp_path, monkeypatch):
    """Cancel while FFmpeg stops draining stdin breaks blocked write() promptly (<1.5s)."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    import sys
    import time

    started = tmp_path / "encoder-stalled"
    output = tmp_path / "existing_write.mp4"
    output.write_bytes(b"PREVIOUS VIDEO CONTENT")
    cancel = threading.Event()
    processes = []
    real_popen = sve.subprocess.Popen
    sentinel = "test-ffmpeg-stalled-stdin"
    # Never reads stdin so the OS pipe buffer fills up and blocks write().
    script = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "Path(sys.argv[1]).touch()\n"
        "time.sleep(8)\n"
    )

    def stalled_reader(cmd, *args, **kwargs):
        if not isinstance(cmd, list) or cmd[0] != sentinel:
            return real_popen(cmd, *args, **kwargs)
        proc = real_popen([sys.executable, "-B", "-c", script, str(started)], *args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: sentinel)
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset({"libx264"}))
    monkeypatch.setattr(sve.subprocess, "Popen", stalled_reader)
    # 512x512x3 = 768 KiB/frame — far larger than the OS pipe buffer (~4–64 KiB).
    frames = [np.full((512, 512, 3), 90, dtype=np.uint8) for _ in range(4)]

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            export_stack_video,
            frames,
            str(output),
            should_cancel=cancel.is_set,
            max_workers=1,
        )
        try:
            deadline = time.monotonic() + 3.0
            while not started.exists():
                assert time.monotonic() < deadline, "stalled encoder never started"
                time.sleep(0.01)
            # Let writer enter blocked stdin.write()
            time.sleep(0.15)
            assert len(processes) == 1
            assert not future.done(), "writer should be blocked on full stdin pipe"
            cancel.set()
            try:
                with pytest.raises(VideoExportCancelled):
                    future.result(timeout=1.5)
            except FutureTimeout:
                pytest.fail("Cancel hung during blocked FFmpeg stdin.write()")
            assert processes[0].poll() is not None
            assert output.read_bytes() == b"PREVIOUS VIDEO CONTENT"
            assert not list(tmp_path.glob(".openfocus-video-*"))
        finally:
            cancel.set()
            for proc in processes:
                if proc.poll() is None:
                    proc.kill()


def test_reduced_jpeg_rejects_source_replaced_during_read(tmp_path, monkeypatch):
    """Mid-read source replacement in reduced-JPEG fast path must raise OSError and keep output intact."""
    from core.source_frames import scan_source

    source = tmp_path / "source.jpg"
    newer = tmp_path / "replacement.jpg"
    old_pixels = np.full((512, 768, 3), (30, 40, 150), dtype=np.uint8)
    new_pixels = np.random.default_rng(2).integers(0, 255, old_pixels.shape, dtype=np.uint8)
    ok1, buf1 = cv2.imencode(".jpg", old_pixels)
    ok2, buf2 = cv2.imencode(".jpg", new_pixels)
    assert ok1 and ok2
    source.write_bytes(buf1.tobytes())
    newer.write_bytes(buf2.tobytes())
    assert source.stat().st_size != newer.stat().st_size

    frame = scan_source(str(source), header_only=True, page_index=0)[0]
    real_fromfile = np.fromfile
    replaced = []

    def change_source(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path) == source and not replaced:
            newer.replace(source)
            replaced.append(True)
        return real_fromfile(path, *args, **kwargs)

    monkeypatch.setattr(np, "fromfile", change_source)
    output = tmp_path / "existing.mp4"
    marker = b"PREVIOUS VIDEO CONTENT"
    output.write_bytes(marker)

    with pytest.raises(OSError, match="Source changed"):
        export_stack_video(
            [frame],
            str(output),
            VideoExportOptions(max_edge=256),
        )
    assert output.read_bytes() == marker
    assert not list(tmp_path.glob(".openfocus-video-*"))


def test_dialog_truthful_labels_and_quality_state_for_ffmpeg_vs_opencv(qapp, tmp_path, monkeypatch):
    """Dialog shows H.264 + enabled quality with FFmpeg, and OpenCV fallback labels + disabled quality without."""
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog

    settings = QSettings(str(tmp_path / "backend_prefs.ini"), QSettings.Format.IniFormat)
    settings.clear()

    # 1. With FFmpeg available
    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset({"libx264"}))
    monkeypatch.setattr(sve, "_opencv_video_available", lambda container: True)
    assert sve.has_ffmpeg_backend() is True
    dlg_ff = StackVideoExportDialog(
        target_type="registered",
        frame_count=10,
        source_size=(1280, 720),
        settings=settings,
    )
    try:
        dlg_ff.show()
        _wait_for_video_encoders(dlg_ff)
        ff_labels = [dlg_ff.format_combo.itemText(i) for i in range(dlg_ff.format_combo.count())]
        assert any("H.264" in lbl for lbl in ff_labels)
        assert dlg_ff.quality_combo.isEnabled() is True
        assert dlg_ff.fallback_notice_label.isHidden() is True
    finally:
        dlg_ff.close()
        dlg_ff.deleteLater()

    # 2. Without FFmpeg (OpenCV fallback)
    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: None)
    assert sve.has_ffmpeg_backend() is False
    dlg_cv = StackVideoExportDialog(
        target_type="registered",
        frame_count=10,
        source_size=(1280, 720),
        settings=settings,
    )
    try:
        dlg_cv.show()
        _wait_for_video_encoders(dlg_cv)
        cv_labels = [dlg_cv.format_combo.itemText(i) for i in range(dlg_cv.format_combo.count())]
        assert not any("H.264" in lbl for lbl in cv_labels)
        assert not any("VP9" in lbl for lbl in cv_labels)
        assert all("OpenCV" in lbl for lbl in cv_labels)
        assert dlg_cv.quality_combo.isEnabled() is False
        assert dlg_cv.fallback_notice_label.isHidden() is False
        assert "OpenCV" in dlg_cv.fallback_notice_label.text()
    finally:
        dlg_cv.close()
        dlg_cv.deleteLater()
    qapp.processEvents()


@pytest.mark.parametrize("cache_cap", [0, None])
def test_export_checked_stride_holds_and_loop_preserve_order(tmp_path, cache_cap):
    frames = _solid_stack(7)
    frames[0] = np.zeros((90, 120, 3), dtype=np.uint8)
    annotated = []

    def annotate(target, image, index):
        assert target == "input"
        assert image is frames[index]
        annotated.append(index)
        return image

    labels = SimpleNamespace(applicable_labels=lambda *_: True, prepare_bgr_image=annotate)
    dest = tmp_path / "sequence.avi"
    options = VideoExportOptions(
        container="avi", stride=2, playback_mode="ping_pong", target_duration=4.0,
        first_hold=0.5, last_hold=0.5, loops=2, progress_bar=True,
    )
    progress = []
    result = export_stack_video(
        frames, dest, options, target_type="input", label_manager=labels,
        checked_indices=range(1, 7), ping_pong_cache_cap=cache_cap, prefer_ffmpeg=False,
        progress_callback=lambda done, total: progress.append((done, total)),
    )
    expected = ([1, 1, 1, 3, 5, 5, 5, 3] * 2)
    pixels, fps, width, height = _read_video_frames(dest)
    assert (width, height, len(pixels)) == (96, 64, len(expected))
    assert fps == pytest.approx(4.0)
    assert result.duration_sec == pytest.approx(4.0)
    assert progress == [(i, 16) for i in range(17)]
    np.testing.assert_allclose([img[32, 48, 0] for img in pixels],
                               [frames[i][32, 48, 0] for i in expected], atol=8)
    assert pixels[0][-1, -6].mean() < 70
    assert pixels[-1][-1, -6].mean() > 190
    assert sorted(annotated) == ([1, 3, 5] if cache_cap is None else [1, 1, 3, 3, 3, 3, 5, 5])
    assert np.all(frames[1][-1] == frames[1][0])


def test_empty_checked_stack_leaves_destination_and_can_export_all(tmp_path):
    from locales import trans

    frames = _solid_stack(2)
    dest = tmp_path / "previous.avi"
    dest.write_bytes(b"previous")
    with pytest.raises(ValueError) as error:
        export_stack_video(frames, dest, VideoExportOptions(container="avi"), checked_indices=())
    assert str(error.value) == trans.t("video_export_no_frames")
    assert dest.read_bytes() == b"previous"
    result = export_stack_video(
        frames, dest, VideoExportOptions(container="avi", skip_unchecked=False),
        checked_indices=(), prefer_ffmpeg=False,
    )
    assert result.frame_count == len(_read_video_frames(dest)[0]) == 2


@pytest.mark.parametrize(("container", "codec", "encoder", "crf", "bitrate"), [
    ("mp4", "hevc", "libx265", 19, None),
    ("mkv", "h264_lossless", "libx264rgb", None, None),
    ("mov", "prores", "prores_ks", None, None),
    ("webm", "vp9", "libvpx-vp9", None, 240),
    ("webm", "vp8", "libvpx", 0, None),
])
def test_professional_video_encoders_round_trip(tmp_path, container, codec, encoder, crf, bitrate):
    if codec not in sve.available_video_codecs(container, ffmpeg_exe=sve.find_ffmpeg_exe()):
        pytest.skip(f"{encoder} unavailable")
    frames = _solid_stack(3)
    frames[1] = np.random.default_rng(783).integers(0, 256, frames[0].shape, dtype=np.uint8)
    dest = tmp_path / f"video.{container}"
    result = export_stack_video(frames, dest, VideoExportOptions(
        container=container, codec=codec, custom_crf=crf, bitrate_kbps=bitrate,
    ))
    decoded, _, width, height = _read_video_frames(dest)
    assert (result.backend, result.codec, width, height, len(decoded)) == ("ffmpeg", encoder, 96, 64, 3)
    if codec == "h264_lossless":
        np.testing.assert_array_equal(decoded, frames)
    if codec == "hevc":
        payload = dest.read_bytes()
        assert payload.index(b"hvc1") < payload.index(b"mdat")


def test_video_filename_timestamp_tracks_frame_and_skips_existing_label(tmp_path):
    frames = [np.full((180, 320, 3), 95, dtype=np.uint8) for _ in range(3)]
    filenames = ("no-timestamp.png", "20261203T133634.343.png", "20261203T133635.512.png")
    config = SimpleNamespace(format="{time}", extract_time_from_filename=True)
    labels = SimpleNamespace(
        applicable_labels=lambda _, i: [SimpleNamespace(config=config)] if i == 2 else [],
        prepare_bgr_image=lambda _, img, i: np.copy(img),
    )
    dest = tmp_path / "labelled.avi"
    export_stack_video(
        frames, dest, VideoExportOptions(container="avi", filename_timestamp=True, playback_mode="reverse"),
        label_manager=labels, frame_names=filenames, prefer_ffmpeg=False,
    )
    pixels, _, _, _ = _read_video_frames(dest)
    assert len(pixels) == 3
    assert pixels[1][:30, :180].max() > 185
    assert all(np.ptp(pixels[i][:30, :180]) < 10 for i in (0, 2))
    assert all(np.all(frame == 95) for frame in frames)


def test_video_dialog_updates_filtered_summary_and_restores_playback_options(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: None)
    monkeypatch.setattr(sve, "_opencv_video_available", lambda container: container == "mp4")
    settings = QSettings(str(tmp_path / "sequence.ini"), QSettings.Format.IniFormat)
    kwargs = dict(target_type="input", frame_count=8, source_size=(320, 240),
                  checked_frame_count=6, checked_source_size=(191, 123), settings=settings)
    dlg = StackVideoExportDialog(**kwargs)
    try:
        assert dlg.output_dimensions() == (192, 124, True)
        dlg.skip_unchecked_check.click()
        assert dlg.output_dimensions() == (320, 240, False)
        dlg.skip_unchecked_check.click()
        dlg.stride_spin.setValue(2)
        dlg.loops_spin.setValue(2)
        dlg.timing_mode_combo.setCurrentIndex(dlg.timing_mode_combo.findData("duration"))
        dlg.duration_spin.setValue(4)
        dlg.first_hold_spin.setValue(0.5)
        dlg.last_hold_spin.setValue(0.5)
        dlg.playback_combo.setCurrentIndex(dlg.playback_combo.findData("ping_pong"))
        dlg.progress_bar_check.setChecked(True)
        dlg.filename_timestamp_check.setChecked(True)
        assert dlg.effective_frames() == 16
        assert dlg.duration_seconds() == pytest.approx(4.0)
        options = dlg.options()
        dlg.show()
        _wait_for_video_encoders(dlg)
        dlg.accept()
    finally:
        dlg.close()
    reopened = StackVideoExportDialog(**kwargs)
    empty = StackVideoExportDialog(**dict(kwargs, checked_frame_count=0, checked_source_size=None))
    try:
        assert reopened.options() == options
        assert not empty.export_btn.isEnabled()
        empty.show()
        _wait_for_video_encoders(empty)
        empty.skip_unchecked_check.click()
        assert empty.export_btn.isEnabled() and empty.effective_frames() > 0
    finally:
        reopened.close()
        empty.close()


@pytest.mark.parametrize("entry", ["render", "queue", "tools"])
def test_crop_only_keeps_motion_and_exports_images_at_shared_size(control_window, tmp_path, entry):
    from core.source_frames import resolve_frame
    from tests.test_control_channel import wait_until
    from utils.image_utils import imread_unicode

    window = control_window
    first = np.arange(45 * 80 * 3, dtype=np.uint16).reshape(45, 80, 3)
    last = np.arange(60 * 71 * 3, dtype=np.uint16).reshape(60, 71, 3) + 20000
    window.raw_images = [first, np.zeros((10, 10, 3), dtype=np.uint16), last]
    window.base_images = list(window.raw_images)
    window.image_filenames = ["day1.png", "discard.png", "day3.png"]
    assert window.transform_manager.reload_image_stack()
    window.source_manager.set_rows_checked([1], False)
    if entry == "tools":
        window.ui_objs["action_center_crop_stack"].trigger()
    else:
        fusion = window.current_fusion_method()
        crop_index = window.combo_align.findData("center_crop")
        window.combo_align.setCurrentIndex(crop_index)
        assert not window.combo_fusion.isEnabled()
        if entry == "queue":
            window.render_queue.pause()
            job_id = window.enqueue_render_job()
            window.set_alignment_method("ecc")
            window.source_manager.set_rows_checked([1], True)
            window.render_queue.resume()
            item = next(job for job in window.render_queue.items() if job.job_id == job_id)
            assert wait_until(lambda: item.status == 'completed')
            assert item.result_output_id
        else:
            window.btn_render.click()
            window.set_alignment_method("ecc")
        assert window.combo_fusion.isEnabled()
        assert window.current_fusion_method() == fusion
        assert window.render_manager.last_state == "done"

    record = window.output_manager.record_for_row(0)
    assert record.aligned_names == ("day1.png", "day3.png")
    assert record.aligned_source_indices == (0, 2)
    expected = (first[:, 4:75], last[7:52, :])
    for frame, crop in zip(window.registration_results, expected, strict=True):
        np.testing.assert_array_equal(resolve_frame(frame), crop)
    assert window.raw_images[0] is first and window.raw_images[-1] is last

    directory = window.export_manager.save_aligned_frames_as(
        window.registration_results, window.registration_filenames,
        destination=str(tmp_path), extension="png", record=record, show_status=False,
    )
    for path, crop in zip(sorted(Path(directory).glob("*.png")), expected, strict=True):
        np.testing.assert_array_equal(imread_unicode(str(path), cv2.IMREAD_UNCHANGED), crop)
    dest = tmp_path / "cropped.avi"
    result = export_stack_video(window.registration_results, dest,
                                VideoExportOptions(container="avi"), prefer_ffmpeg=False)
    assert (result.frame_count, result.width, result.height) == (2, 72, 46)


def test_crop_only_reports_empty_selection_and_keeps_single_frame(control_window, monkeypatch):
    from locales import trans

    window = control_window
    frame = np.full((40, 60, 3), 75, dtype=np.uint8)
    window.raw_images = [frame]
    window.base_images = [frame]
    window.image_filenames = ["one.png"]
    assert window.transform_manager.reload_image_stack()
    window.set_alignment_method("center_crop")
    window.source_manager.set_rows_checked([0], False)
    warnings = []
    monkeypatch.setattr("controllers.render_manager.show_warning_box", lambda _, title, text: warnings.append(text))
    window.btn_render.click()
    assert warnings == [trans.t("center_crop_stack_empty")]
    assert window.output_list.count() == 0

    window.source_manager.set_rows_checked([0], True)
    window.btn_render.click()
    record = window.output_manager.record_for_row(0)
    assert record.aligned_frames[0] is frame
    assert record.aligned_names == ("one.png",)


def test_crop_only_project_restores_the_desktop_selection(control_window, tmp_path):
    from utils import project_file
    from utils.image_utils import imwrite_auto

    window = control_window
    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    source = tmp_path / "source.png"
    imwrite_auto(str(source), frame)
    window.raw_images = [frame]
    window.base_images = [frame]
    window.image_filenames = [source.name]
    window.image_source_paths = [str(source)]
    assert window.transform_manager.reload_image_stack()
    window.set_alignment_method("center_crop")
    project = tmp_path / "session.ofproj"
    saved, message = project_file.save_project(window, str(project))
    assert saved, message

    window.set_alignment_method("ecc")
    project_file.apply_template(window, project_file.load_template(project))
    assert window.combo_align.currentData() == "center_crop"
    assert not window.combo_fusion.isEnabled()
    window.btn_render.click()
    assert window.output_manager.record_for_row(0).aligned_names == (source.name,)


def test_partial_ffmpeg_uses_supported_choices_and_preserves_explicit_requests(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: "ffmpeg")
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset({"libx265"}))
    dlg = StackVideoExportDialog(frame_count=2, source_size=(96, 64),
                                 settings=QSettings(str(tmp_path / "partial.ini"), QSettings.Format.IniFormat))
    try:
        dlg.show()
        _wait_for_video_encoders(dlg)
        assert "OpenCV" in dlg.format_combo.currentText()
        assert not dlg.quality_combo.isEnabled()
        dlg.codec_combo.setCurrentIndex(dlg.codec_combo.findData("hevc"))
        assert dlg.options().codec == "hevc"
        assert dlg.format_combo.currentText() == "MP4"
        assert dlg.custom_quality_button.isEnabled() and dlg.fallback_notice_label.isHidden()
    finally:
        dlg.close()

    frames = _solid_stack(2)
    dest = tmp_path / "local.mp4"
    result = export_stack_video(frames, dest)
    assert result.backend == "opencv" and len(_read_video_frames(dest)[0]) == 2
    before = dest.read_bytes()
    with pytest.raises(RuntimeError):
        export_stack_video(frames, dest, VideoExportOptions(codec="h264"))
    assert dest.read_bytes() == before


@pytest.mark.parametrize(("executable", "encoders", "opencv", "enabled", "reason"), [
    (None, (), True, {"auto"}, "video_export_codec_ffmpeg_missing"),
    ("ffmpeg", ("libx265",), False, {"hevc"}, "video_export_codec_encoder_missing"),
    ("ffmpeg", ("libx264", "libx265", "libx264rgb"), True, {"auto", "h264", "hevc", "h264_lossless"}, None),
])
def test_dialog_codec_availability(qapp, tmp_path, monkeypatch, executable, encoders, opencv, enabled, reason):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QDialog
    from dialogs.stack_video_export import StackVideoExportDialog
    from locales import trans

    monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: executable)
    monkeypatch.setattr(sve, "_ffmpeg_video_encoders", lambda exe: frozenset(encoders))
    monkeypatch.setattr(sve, "_opencv_video_available", lambda container: opencv)
    settings = QSettings(str(tmp_path / "choices.ini"), QSettings.Format.IniFormat)
    dialog = StackVideoExportDialog(frame_count=2, settings=settings)
    combo = dialog.codec_combo
    try:
        assert not dialog.export_btn.isEnabled()
        dialog.accept()
        assert dialog.result() == QDialog.DialogCode.Rejected
        assert not settings.contains("export/video_codec")
        dialog.show()
        _wait_for_video_encoders(dialog)
        assert [combo.itemData(i) for i in range(combo.count())] == ["auto", "h264", "hevc", "h264_lossless"]
        for index in range(combo.count()):
            codec = combo.itemData(index)
            item = combo.model().item(index)
            assert item.isEnabled() == item.isSelectable() == (codec in enabled)
            if codec not in enabled:
                key = "video_export_auto_unavailable" if codec == "auto" else reason
                assert trans.t(key) in item.text()

        invalid = "auto" if "auto" not in enabled else "h264" if "h264" not in enabled else None
        if invalid is not None:
            combo.setCurrentIndex(combo.findData(invalid))
            assert not dialog.export_btn.isEnabled()
            dialog.accept()
            dialog.done(QDialog.DialogCode.Accepted)
            assert dialog.isVisible()
            assert not settings.contains("export/video_codec")

        valid = "auto" if "auto" in enabled else "hevc"
        combo.setCurrentIndex(combo.findData(valid))
        dialog.export_btn.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert settings.value("export/video_codec") == valid
    finally:
        dialog.close()


def test_dialog_refreshes_effective_ffmpeg_build_and_preserves_selection(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs import video_ffmpeg
    from dialogs.stack_video_export import StackVideoExportDialog
    from utils import video_ffmpeg as ffmpeg_config

    first = tmp_path / "first-ffmpeg.exe"
    second = tmp_path / "second-ffmpeg.exe"
    config = tmp_path / "executable.txt"
    first.write_text("libx264 libx265 libx264rgb", encoding="utf-8")
    second.write_text("libx265", encoding="utf-8")
    config.write_text(str(first), encoding="utf-8")
    monkeypatch.setattr(ffmpeg_config, "_storage", lambda: tmp_path)
    monkeypatch.setattr(ffmpeg_config, "_is_executable", Path.is_file)
    monkeypatch.setattr(sve, "_opencv_video_available", lambda container: False)
    gui_thread = threading.get_ident()
    probes = []

    def run(args, **kwargs):
        assert threading.get_ident() != gui_thread
        path = Path(args[0])
        probes.append(path)
        stdout = "\n".join(f" V..... {enc}" for enc in path.read_text(encoding="utf-8").split())
        return SimpleNamespace(returncode=0, stdout=stdout)

    def choose(_parent):
        config.write_text(str(second), encoding="utf-8")
        return True

    monkeypatch.setattr(sve.subprocess, "run", run)
    monkeypatch.setattr(video_ffmpeg, "choose_video_ffmpeg", choose)
    settings = QSettings(str(tmp_path / "refresh.ini"), QSettings.Format.IniFormat)
    dialog = StackVideoExportDialog(frame_count=2, settings=settings)
    combo = dialog.codec_combo
    try:
        dialog.show()
        _wait_for_video_encoders(dialog)
        combo.setCurrentIndex(combo.findData("hevc"))
        dialog.ffmpeg_settings_button.click()
        assert not dialog.export_btn.isEnabled()
        _wait_for_video_encoders(dialog)
        assert combo.currentData() == "hevc"
        assert not combo.model().item(combo.findData("auto")).isEnabled()
        dialog.fps_spin.setValue(24)
        assert probes == [first, second]

        second.write_text("libx264 libx264rgb", encoding="utf-8")
        dialog.ffmpeg_settings_button.click()
        _wait_for_video_encoders(dialog)
        assert combo.currentData() == "auto"
        assert not combo.model().item(combo.findData("hevc")).isEnabled()
        assert probes == [first, second, second]

        dialog.close()
        dialog.show()
        _wait_for_video_encoders(dialog)
        assert dialog.export_btn.isEnabled()
        assert probes == [first, second, second]
    finally:
        dialog.close()


def test_closed_video_dialog_discards_probe_after_reopening(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog

    entered = threading.Event()
    release = threading.Event()

    def probe(**kwargs):
        if not entered.is_set():
            entered.set()
            assert release.wait(5.0)
            return sve.VideoEncoderCapabilities(False, frozenset(), frozenset())
        return sve.VideoEncoderCapabilities(True, frozenset({"libx264"}), frozenset())

    monkeypatch.setattr(sve, "probe_video_encoder_capabilities", probe)
    settings = QSettings(str(tmp_path / "reopen.ini"), QSettings.Format.IniFormat)
    dialog = StackVideoExportDialog(frame_count=2, settings=settings)
    try:
        dialog.show()
        _wait_for_qt(entered.is_set)
        stale = dialog._backend_probe
        dialog.accept()
        assert dialog.isVisible()
        assert not settings.contains("export/video_codec")
        dialog.close()
        dialog.show()
        _wait_for_video_encoders(dialog)
        assert dialog.export_btn.isEnabled()
        release.set()
        stale.result(timeout=2)
        qapp.processEvents()
        assert dialog.options().codec == "auto"
        assert dialog.export_btn.isEnabled()
    finally:
        release.set()
        dialog.close()


def test_opencv_encoder_probe_checks_the_local_writer(tmp_path, monkeypatch):
    monkeypatch.setattr(sve, "storage_directory", lambda: str(tmp_path))
    opened = []

    def refuse(path, fourcc, fps, size):
        opened.append((Path(path), fourcc))
        return SimpleNamespace(isOpened=lambda: False, release=lambda: None)

    monkeypatch.setattr(sve.cv2, "VideoWriter", refuse)
    sve._probe_opencv_video.cache_clear()
    try:
        assert not sve._opencv_video_available("mp4")
        expected = [cv2.VideoWriter_fourcc(*code) for code in sve.VIDEO_FORMAT_SPECS["mp4"].cv2_fourccs]
        assert [fourcc for path, fourcc in opened] == expected
        assert all(path.suffix == ".mp4" and path.parent.parent == tmp_path
                   and not path.parent.exists() for path, _ in opened)
    finally:
        sve._probe_opencv_video.cache_clear()


def test_reopened_dialog_retries_failed_opencv_readback(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs.stack_video_export import StackVideoExportDialog

    monkeypatch.setattr(sve, "storage_directory", lambda: str(tmp_path))
    settings = QSettings(str(tmp_path / "retry.ini"), QSettings.Format.IniFormat)
    dialog = StackVideoExportDialog(frame_count=2, settings=settings, has_ffmpeg=False)
    sve._probe_opencv_video.cache_clear()
    try:
        with monkeypatch.context() as unavailable:
            unreadable = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
            unavailable.setattr(cv2, "VideoCapture", lambda *_args: unreadable)
            dialog.show()
            _wait_for_video_encoders(dialog)
            assert not dialog.export_btn.isEnabled()
            dialog.close()

        dialog.show()
        _wait_for_video_encoders(dialog)
        assert dialog.codec_combo.currentData() == "auto"
        assert dialog.export_btn.isEnabled()
    finally:
        dialog.close()
        sve._probe_opencv_video.cache_clear()


@pytest.mark.parametrize(("seconds", "fps"), [(0.01, 120.0), (20.0, 0.5)])
def test_target_duration_clamps_to_available_rate(tmp_path, seconds, fps):
    dest = tmp_path / "rate.avi"
    result = export_stack_video(
        _solid_stack(2), dest, VideoExportOptions(container="avi", target_duration=seconds),
        prefer_ffmpeg=False,
    )
    frames, actual_rate, _, _ = _read_video_frames(dest)
    assert len(frames) == 2
    assert result.fps == pytest.approx(fps)
    assert actual_rate == pytest.approx(fps)
    assert result.duration_sec == pytest.approx(2 / fps)


def test_video_dialog_handles_probe_exception_and_layout_fit(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QComboBox
    from dialogs import stack_video_export as dlg_mod

    assert not hasattr(dlg_mod, "_ENCODER_PROBE_POOL")

    def boom(**_kwargs):
        raise RuntimeError("probe failed")

    monkeypatch.setattr(sve, "probe_video_encoder_capabilities", boom)
    settings = QSettings(str(tmp_path / "boom.ini"), QSettings.Format.IniFormat)
    dialog = dlg_mod.StackVideoExportDialog(frame_count=5, source_size=(1920, 1080), settings=settings)
    try:
        assert dialog.minimumWidth() >= 540
        assert dialog.timing_mode_combo.sizeAdjustPolicy() == QComboBox.SizeAdjustPolicy.AdjustToContents
        dialog.show()
        _wait_for_video_encoders(dialog)
        assert dialog._capabilities == sve.VideoEncoderCapabilities(False, frozenset(), frozenset())
        assert not dialog.export_btn.isEnabled()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_menu_actions_preserve_stack_targets_and_burn_input_labels_into_video(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMainWindow
    from controllers import export_manager as em_mod
    from controllers.label_manager import LabelManager
    from ui.menus import setup_menus
    from utils.label_model import Label, normalize_target
    from utils.validators import LabelConfig

    assert normalize_target("source") == "input"

    class _MenuWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.ui_objs = {}
            self.raw_images = []
            self.registration_results = []
            self.image_filenames = []
            self.registration_filenames = []
            self.image_source_paths = []
            self.excluded_frames = set()
            self.current_folder_path = str(tmp_path)
            self.linear_dng_metadata = None
            self.strip_exif_on_export = False
            self.output_list = SimpleNamespace(currentItem=lambda: None, count=lambda: 0)
            self.output_manager = SimpleNamespace(
                record_for_item=lambda _item: None,
                export_all_results=lambda: None,
                center_crop_stack=lambda: None,
            )
            self.source_manager = SimpleNamespace(
                prompt_and_load_frames=lambda: None,
                clear_image_stack=lambda: None,
                reset_current_stack=lambda: None,
            )
            self.render_manager = SimpleNamespace(start_align_crop_stack=lambda: None)
            self.label_manager = LabelManager(self)
            self.scale_calls = []
            self.watermark_calls = []
            self.retouch_calls = []
            self.batch_calls = []
            self.icc_calls = []

        def remove_scale_bar(self, target="all"):
            self.scale_calls.append(target)

        def remove_watermark(self, target="all"):
            self.watermark_calls.append(target)

        def show_retouch_dialog(self, item=None):
            self.retouch_calls.append(item)

        def show_batch_processing_dialog(self, preload_folder_paths=None, scale_factor=1.0):
            self.batch_calls.append(preload_folder_paths)

        def set_ui_icc_preview(self, checked):
            self.icc_calls.append(checked)

        def current_fusion_method(self):
            return "dct"

        def current_alignment_method(self):
            return "ecc"

    win = _MenuWindow()
    for name in (
        "open_folder_dialog", "open_video_dialog", "open_project_dialog", "save_project_dialog",
        "open_template_dialog", "save_template_dialog", "undo", "redo", "rotate_stack",
        "flip_stack", "resize_all_images", "show_standalone_retouch", "show_compare_dialog",
        "show_depth_map_dialog", "show_scale_bar_dialog", "show_watermark_dialog",
        "show_advanced_settings_dialog", "set_use_gpu", "apply_theme", "set_ui_font_size",
        "restore_default_settings", "show_feedback_dialog", "show_contact_info",
        "check_for_updates", "install_update_now", "show_account_dialog",
    ):
        setattr(win, name, lambda *a, **k: None)

    manager = em_mod.ExportManager(win)
    win.export_manager = manager
    setup_menus(win)

    try:
        # 1. Remove scale bar / watermark / retouch / batch / checkable actions preserve exact args
        for key in ("action_scale_remove_source", "action_scale_remove_output", "action_scale_remove_all"):
            win.ui_objs[key].trigger()
        assert win.scale_calls == ["source", "output", "all"]

        for key in (
            "action_watermark_remove_source", "action_watermark_remove_registered",
            "action_watermark_remove_output", "action_watermark_remove_all",
        ):
            win.ui_objs[key].trigger()
        assert win.watermark_calls == ["source", "registered", "output", "all"]

        win.ui_objs["action_retouch"].trigger()
        win.ui_objs["action_batch_process"].trigger()
        assert win.retouch_calls == [None]
        assert win.batch_calls == [None]

        # Checkable actions still receive their boolean checked state
        icc_action = win.ui_objs["action_ui_icc_preview"]
        icc_action.trigger()
        assert len(win.icc_calls) == 1 and isinstance(win.icc_calls[0], bool)

        # 2. GIF and Multi-page TIFF menu triggers forward canonical "registered" / "input"
        gif_targets, mtiff_targets = [], []
        monkeypatch.setattr(manager, "save_as_gif", lambda target_type="registered": gif_targets.append(target_type))
        monkeypatch.setattr(
            manager, "save_stack_as_multipage_tiff",
            lambda target_type="registered": mtiff_targets.append(target_type),
        )
        win.ui_objs["action_save_gif_reg"].trigger()
        win.ui_objs["action_save_gif_input"].trigger()
        win.ui_objs["action_save_mtiff_reg"].trigger()
        win.ui_objs["action_save_mtiff_input"].trigger()
        assert gif_targets == ["registered", "input"]
        assert mtiff_targets == ["registered", "input"]

        # 3. End-to-end menu trigger for Input Stack -> Save as Video burns top-left "input" label
        #    and Registered Stack -> Save as Video exports registration_results with "registered" label
        win.raw_images = [np.full((128, 192, 3), 20, dtype=np.uint8) for _ in range(3)]
        win.registration_results = [np.full((128, 192, 3), (40, 20, 10), dtype=np.uint8) for _ in range(3)]
        win.image_filenames = [f"in_{i}.png" for i in range(3)]
        win.registration_filenames = [f"reg_{i}.png" for i in range(3)]

        inp_cfg = LabelConfig()
        inp_cfg.target = "input"
        inp_cfg.format = "IN-{value}"
        inp_cfg.font_size = 28
        inp_cfg.x_location = 10
        inp_cfg.y_location = 44
        inp_cfg.font_color = (255, 255, 255)
        inp_cfg.bg_color = (0, 0, 255)
        inp_cfg.transparent_bg = False
        win.label_manager.labels.add(Label(inp_cfg))

        reg_cfg = LabelConfig()
        reg_cfg.target = "registered"
        reg_cfg.format = "REG-{value}"
        reg_cfg.font_size = 28
        reg_cfg.x_location = 10
        reg_cfg.y_location = 110
        reg_cfg.font_color = (255, 255, 255)
        reg_cfg.bg_color = (0, 255, 0)
        reg_cfg.transparent_bg = False
        win.label_manager.labels.add(Label(reg_cfg))

        monkeypatch.setattr(sve, "find_ffmpeg_exe", lambda: None)

        class _AcceptVideoDialog:
            def __init__(self, _parent, **kwargs):
                self.kwargs = kwargs

            def exec(self):
                return True

            def options(self):
                return VideoExportOptions(container="avi", fps=10.0)

        monkeypatch.setattr(
            em_mod, "_resolve_lazy",
            lambda name, orig=em_mod._resolve_lazy: _AcceptVideoDialog if name == "StackVideoExportDialog" else orig(name),
        )
        monkeypatch.setattr(em_mod, "_show_saved_box_with_open_folder", lambda *a, **k: None)

        inp_video = tmp_path / "input_labeled.avi"
        reg_video = tmp_path / "reg_labeled.avi"
        for action_key, dest in (("action_save_video_input", inp_video), ("action_save_video_reg", reg_video)):
            monkeypatch.setattr(
                em_mod.FileDialog, "getSaveFileName",
                lambda *_a, p=str(dest), **_k: (p, "AVI (*.avi)"),
            )
            win.ui_objs[action_key].trigger()
            deadline = time.monotonic() + 15.0
            while manager.video_worker is not None and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)
            assert manager.video_worker is None
            assert dest.is_file()

        in_frames, _, _, _ = _read_video_frames(inp_video)
        reg_frames, _, _, _ = _read_video_frames(reg_video)
        assert len(in_frames) == 3 and len(reg_frames) == 3
        # Input video has bright red-backed top-left label (y<55) and NO bottom-left green label (y>75)
        assert int(in_frames[0][:55, :140, 2].max()) > 180
        assert int(in_frames[0][75:, :140, 1].max()) < 60
        # Registered video has bright green-backed bottom-left label (y>75) and NO top-left red label (y<55)
        assert int(reg_frames[0][75:, :140, 1].max()) > 180
        assert int(reg_frames[0][:55, :140, 2].max()) < 60
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()
