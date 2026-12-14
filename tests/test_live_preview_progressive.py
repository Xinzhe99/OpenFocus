"""RGB progressive preview: mailbox transport, sampling bounds, and fusion parity."""
import multiprocessing

import numpy as np

from core import fusion_live_preview
from core.fusion_live_preview import (PREVIEW_MODE_RGB, LiveFusionPreview, TileLivePreview,
                                      _rgb_sample)
from core.render_process import _LivePreviewMailbox


def _recording_preview():
    published = []
    preview = LiveFusionPreview(
        lambda gray, done, total, blending: published.append((gray, done, total, blending)))
    return published, preview


def test_mailbox_round_trips_rgb_then_gray_snapshots():
    context = multiprocessing.get_context('spawn')
    mailbox = _LivePreviewMailbox.create(context)
    rgb = (np.arange(18, dtype=np.uint8) % 251).reshape(2, 3, 3)
    mailbox.publish(rgb, 2, 4, PREVIEW_MODE_RGB)
    assert mailbox.take() == (rgb.tobytes(), 3, 2, 2, 4, PREVIEW_MODE_RGB)
    assert mailbox.take() is None
    gray = np.full((4, 5), 7, np.uint8)
    mailbox.publish(gray, 1, 4, True)
    assert mailbox.take() == (bytes([7]) * 20, 5, 4, 1, 4, True)


def test_mailbox_accepts_a_full_rgb_plane_and_drops_oversized_ones():
    context = multiprocessing.get_context('spawn')
    mailbox = _LivePreviewMailbox.create(context)
    mailbox.publish(np.zeros((512, 513, 3), np.uint8), 1, 1, PREVIEW_MODE_RGB)
    assert mailbox.take() is None
    exact = np.full((512, 512, 3), 3, np.uint8)
    mailbox.publish(exact, 1, 1, PREVIEW_MODE_RGB)
    got = mailbox.take()
    assert got is not None and got[0] == exact.tobytes()
    assert got[1:] == (512, 512, 1, 1, PREVIEW_MODE_RGB)


def test_show_rgb_samples_large_results_to_a_bounded_u8_plane():
    published, preview = _recording_preview()
    frame = np.full((2048, 4096, 3), 65535, np.uint16)
    assert preview.show_rgb(frame, 0, 10) is True
    gray, done, total, mode = published[-1]
    assert (mode, done, total) == (PREVIEW_MODE_RGB, 1, 10)
    assert gray.dtype == np.uint8 and gray.shape == (256, 512, 3)
    assert (gray == 255).all()


def test_show_rgb_honors_the_emit_interval(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(fusion_live_preview, 'monotonic', lambda: now[0])
    published, preview = _recording_preview()
    frame = np.full((8, 8, 3), 200, np.uint8)
    assert preview.show_rgb(frame, 0, 4) is True
    assert preview.show_rgb(frame, 1, 4) is False
    now[0] = 0.3
    assert preview.show_rgb(frame, 2, 4) is True
    assert len(published) == 2


def test_rgb_sample_normalizes_dtypes_and_channels():
    for image in (np.full((640, 480), 65535, np.uint16),
                  np.full((640, 480, 3), 0.5, np.float32),
                  np.full((640, 480, 4), 7, np.uint8),
                  np.full((300, 400, 1), 200, np.uint8)):
        small = _rgb_sample(image)
        assert small.dtype == np.uint8 and small.ndim == 3 and small.shape[2] == 3
        assert max(small.shape[:2]) <= 512
        assert small.flags.c_contiguous


def test_rgb_sample_scales_float_and_code_ranges():
    assert (_rgb_sample(np.full((4, 4, 3), 1.0, np.float32)) == 255).all()
    assert (_rgb_sample(np.full((4, 4, 3), 65535.0, np.float32)) == 255).all()
    assert (_rgb_sample(np.full((4, 4, 3), 0.5, np.float32))[0, 0] == [128, 128, 128]).all()
    assert (_rgb_sample(np.full((4, 4, 3), 65535, np.uint16)) == 255).all()


def test_tile_preview_keeps_its_gray_capture_contract():
    tile = TileLivePreview()
    assert tile.show_rgb(np.full((8, 8, 3), 9, np.uint8), 0, 4) is False
    assert tile.latest_gray is None


def _test_frames():
    return [np.random.default_rng(11 + index).integers(0, 256, (128, 160, 3), np.uint8)
            for index in range(3)]


def test_openfocus_a_preview_publishes_rgb_without_changing_output(monkeypatch):
    monkeypatch.setattr(fusion_live_preview, '_MIN_EMIT_INTERVAL', 0.0)
    from fusion_methods.openfocus_a import openfocus_a_impl
    frames = _test_frames()
    published, preview = _recording_preview()
    with_preview = openfocus_a_impl(frames, thread_count=1, use_gpu=False, live_preview=preview)
    plain = openfocus_a_impl(frames, thread_count=1, use_gpu=False)
    assert np.array_equal(with_preview, plain)
    assert any(item[3] == PREVIEW_MODE_RGB for item in published)


def test_openfocus_b_preview_publishes_rgb_without_changing_output(monkeypatch):
    monkeypatch.setattr(fusion_live_preview, '_MIN_EMIT_INTERVAL', 0.0)
    from fusion_methods.openfocus_bc import openfocus_b_impl
    frames = _test_frames()
    published, preview = _recording_preview()
    with_preview = openfocus_b_impl(frames, thread_count=1, use_gpu=False, live_preview=preview)
    plain = openfocus_b_impl(frames, thread_count=1, use_gpu=False)
    assert np.array_equal(with_preview, plain)
    assert any(item[3] == PREVIEW_MODE_RGB for item in published)