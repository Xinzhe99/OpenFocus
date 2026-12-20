"""Focused regression tests for GPU band merge, RAW session, and proxy hygiene."""
from __future__ import annotations

from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import rawpy

from core import frame_resolution_cache, openfocus_alignment as oa, raw_develop, raw_proxy, raw_sessions, source_frames
from fusion_methods import _openfocus_gpu, openfocus_bc as bc


def _make_fake_merge_gpu(shape=(12, 8, 3), *, ping_pong=True, uploader_cls=None):
    events = []

    class FakeEvent:
        def wait(self):
            events.append("wait")

    gpu = _openfocus_gpu.Merge.__new__(_openfocus_gpu.Merge)
    gpu.cl = SimpleNamespace(
        Error=RuntimeError,
        mem_flags=SimpleNamespace(READ_ONLY=1),
        Buffer=lambda ctx, flags, size=0, hostbuf=None: object(),
        enqueue_copy=lambda q, dst, src, is_blocking=True: FakeEvent(),
    )
    gpu.context = object()
    gpu.queue = SimpleNamespace(finish=lambda: events.append("finish"), flush=lambda: None)
    gpu._merge_acc = object()
    gpu._merge_depth = object()
    gpu._merge_src = gpu._merge_src_alt = None
    gpu._merge_src_bytes = gpu._merge_src_alt_bytes = 0
    gpu._merge_shape = shape
    gpu._merge_u16_depth = False
    gpu._merge_needs_drain = False
    gpu._merge_slot = 0
    gpu._merge_ping_pong = ping_pong
    gpu._merge_slot_events = [None, None]
    gpu._merge_slot_hosts = [None, None]
    gpu._merge_uploader = None
    gpu._merge_uploader_bytes = 0
    gpu.used = False
    gpu.device_ingest = gpu.device_epilogue = None
    gpu._device_work = gpu._device_codes = gpu._device_base = None
    gpu._device_out = None
    gpu.merge_u8_i64_kernel = lambda *args, **kwargs: FakeEvent()
    gpu.merge_u8_i64_band_kernel = lambda *args, **kwargs: FakeEvent()
    gpu.merge_u8_i64_bgr_rev_band_kernel = lambda *args, **kwargs: FakeEvent()
    return gpu, events


def test_resident_frame_band_rejects_mismatched_width_and_channels():
    gpu, _ = _make_fake_merge_gpu(shape=(12, 8, 3), ping_pong=False)

    wrong_width = np.zeros((4, 7, 3), dtype=np.uint8)
    with pytest.raises(_openfocus_gpu.GpuError) as exc_info:
        gpu.resident_frame_band(wrong_width, 1, 4, 256, (2, 6))
    assert isinstance(exc_info.value.__cause__, ValueError)

    wrong_channels = np.zeros((4, 8), dtype=np.uint8)
    with pytest.raises(_openfocus_gpu.GpuError) as exc_info2:
        gpu.resident_frame_band(wrong_channels, 1, 4, 256, (2, 6))
    assert isinstance(exc_info2.value.__cause__, ValueError)


def test_resident_frame_band_flushes_slots_before_closing_and_resizing_uploader(monkeypatch):
    lifecycle = []

    class FakeEvent:
        def wait(self):
            return None

    gpu, _ = _make_fake_merge_gpu(shape=(12, 8, 3), ping_pong=True)

    class RecordingUploader:
        def __init__(self, cl, ctx, compute_q, transfer_q, slots, max_bytes):
            lifecycle.append(("init", max_bytes, gpu._merge_uploader_bytes))
            self.separate_queue = False
            self.pinned = False

        def upload(self, slot, dev_buf, host_array, *, wait_for=None, cancel=None):
            lifecycle.append(("upload", host_array.nbytes))
            return FakeEvent()

        def close(self):
            lifecycle.append(("close", None))

        def finish(self):
            return None

    monkeypatch.setattr(_openfocus_gpu, "_PinnedUploader", RecordingUploader)
    monkeypatch.setattr(gpu, "_flush_merge_slots", lambda: lifecycle.append(("flush", None)))

    small_band = np.zeros((3, 8, 3), dtype=np.uint8)
    gpu.resident_frame_band(small_band, 1, 4, 256, (2, 5))
    assert gpu._merge_uploader_bytes == 3 * 8 * 3

    larger_band = np.zeros((7, 8, 3), dtype=np.uint8)
    gpu.resident_frame_band(larger_band, 2, 4, 256, (1, 8))
    assert gpu._merge_uploader_bytes == 7 * 8 * 3

    assert lifecycle == [
        ("init", 3 * 8 * 3, 0),
        ("upload", 3 * 8 * 3),
        ("flush", None),
        ("close", None),
        ("init", 7 * 8 * 3, 0),
        ("upload", 7 * 8 * 3),
    ]


def test_openfocus_b_gpu_resident_band_uses_resolve_region(monkeypatch):
    height, width = 100, 32
    shape = (height, width, 3)
    rng = np.random.default_rng(123)
    arr0 = rng.integers(0, 256, shape, dtype=np.uint8)
    arr1 = rng.integers(0, 256, shape, dtype=np.uint8)

    fp = oa._build_source_fingerprint(arr1, arr1, None)
    f8 = (0.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 1.0)
    tf = oa.AlignmentTransform(1, f8, f8, fp, 0)
    aligned1 = source_frames.process_frame(
        arr1, partial(oa.apply_alignment, transform=tf, interpolation="lanczos"),
    )

    recorded_bands = []

    class FakeMerge(_openfocus_gpu.Merge):
        def __init__(self, width_arg, channels_arg, **kwargs):
            self.device_ingest = None
            self.device_epilogue = None
            self.failed = False

        def begin_merge(self, depth, merge_shape, should_cancel):
            return True

        def _resident_frame_impl(self, frame, index, count, scale, *, band):
            recorded_bands.append((index, band, tuple(frame.shape)))

        def finish_merge(self, result):
            result[:] = 0

        def finish_merge_u8(self, output):
            output[:] = 0

        def end_merge(self):
            return None

    monkeypatch.setattr(_openfocus_gpu, "Merge", FakeMerge)

    region_calls = []
    full_calls = []
    orig_region = source_frames.resolve_region
    orig_frame = source_frames.resolve_frame

    def spy_region(source, x, y, w, h, should_cancel=None):
        if source is aligned1:
            region_calls.append((x, y, w, h))
        return orig_region(source, x, y, w, h, should_cancel=should_cancel)

    def spy_frame(source, should_cancel=None):
        if source is aligned1:
            full_calls.append(source)
        return orig_frame(source, should_cancel=should_cancel)

    monkeypatch.setattr(source_frames, "resolve_region", spy_region)
    monkeypatch.setattr(source_frames, "resolve_frame", spy_frame)

    depth = np.zeros((height, width), dtype=np.float32)
    depth[20:30, :] = 1.0
    out = bc.openfocus_b_impl([arr0, aligned1], depth_override=depth, use_gpu=True, thread_count=1)
    assert out.shape == shape
    assert region_calls == [(0, 20, width, 10)]
    assert full_calls == []
    assert recorded_bands == [(0, None, shape), (1, (20, 30), (10, width, 3))]


def test_unpacked_raw_sessions_discard_out_on_release_and_close(tmp_path, monkeypatch):
    p0 = tmp_path / "a.dng"
    p1 = tmp_path / "b.dng"
    p0.write_bytes(b"a")
    p1.write_bytes(b"b")
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 20))
    sessions = raw_sessions.UnpackedRawSessions()

    class DummyRaw:
        sizes = SimpleNamespace(raw_width=10, raw_height=10)

    for p in (p0, p1):
        stamp = raw_sessions._file_stamp(str(p))
        assert sessions.adopt(str(p), stamp, DummyRaw(), ExitStack())

    k0 = raw_sessions.os.path.abspath(str(p0))
    k1 = raw_sessions.os.path.abspath(str(p1))
    sessions._out.add(k1)
    assert sessions.release_last() is True
    assert k1 not in sessions._out

    sessions._out.add(k0)
    sessions.close()
    assert sessions._out == set()


def test_open_unpacked_raw_respects_should_cancel_on_keep_stamp_direct_open(tmp_path, monkeypatch):
    path = tmp_path / "sample.dng"
    path.write_bytes(b"raw")
    stamp = raw_sessions._file_stamp(str(path))
    events = []

    class FakeRawPy:
        sizes = SimpleNamespace(width=8, height=8)

        def open_file(self, p):
            events.append("open_file")

        def close(self):
            events.append("close")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    fake_rawpy_mod = SimpleNamespace(RawPy=FakeRawPy)
    monkeypatch.setattr(
        raw_develop,
        "open_raw_with_dng_fallback",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fallback must not run on cancel")),
    )

    with frame_resolution_cache.render_scope([]):
        with pytest.raises(InterruptedError):
            with raw_sessions.open_unpacked_raw(
                str(path), None, rawpy_module=fake_rawpy_mod, keep_stamp=stamp, should_cancel=lambda: True,
            ):
                pass
        assert events == []

        checks = 0

        def cancel_after_open():
            nonlocal checks
            checks += 1
            return checks >= 2

        with pytest.raises(InterruptedError):
            with raw_sessions.open_unpacked_raw(
                str(path), None, rawpy_module=fake_rawpy_mod, keep_stamp=stamp, should_cancel=cancel_after_open,
            ):
                pass
        assert events == ["open_file", "close"]
        assert raw_sessions.active_sessions(create=False).retained == 0


def test_decode_raw_rgb_proxy_retains_session_in_bayer_fast_branch(tmp_path, monkeypatch):
    path = tmp_path / "bayer.dng"
    path.write_bytes(b"synthetic-raw")

    cfa = np.full((16, 16), 2000, dtype=np.uint16)

    class FakeBayerRawPy:
        raw_pattern = np.array([[0, 1], [3, 2]], dtype=np.uint8)
        raw_type = rawpy.RawType.Flat
        num_colors = 3
        color_desc = b"RGBG"
        sizes = SimpleNamespace(
            width=16, height=16, raw_width=16, raw_height=16,
            top_margin=0, left_margin=0, pixel_aspect=1.0, flip=0,
        )
        black_level_per_channel = (64, 64, 64, 64)
        white_level = 16383
        camera_whitebalance = (1.8, 1.0, 1.4, 1.0)
        rgb_xyz_matrix = np.eye(4, 3, dtype=np.float64)
        raw_image_visible = cfa

        def open_file(self, p):
            return None

        def unpack(self):
            return None

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(rawpy, "RawPy", FakeBayerRawPy)
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 20))

    frame = source_frames.SourceFrame(
        path=str(path),
        page=0,
        shape=(16, 16, 3),
        dtype=np.dtype(np.uint16),
        preview=None,
        fingerprint=raw_sessions._file_stamp(str(path)),
        scale=1.0,
        orientation=1,
        transforms=(),
        raw_sensor_shape=(16, 16),
    )

    with frame_resolution_cache.render_scope([frame]):
        rgb = raw_proxy.decode_raw_rgb_proxy(frame, 8, dtype=np.uint8)
        assert rgb is not None and rgb.shape == (8, 8, 3)
        sessions = raw_sessions.active_sessions(create=False)
        assert sessions is not None
        assert sessions.retained == 1
        assert sessions.take(str(path)) is not None
