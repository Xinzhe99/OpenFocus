"""Switching the Retouch source frame: bounded display first, threaded full load."""
from dataclasses import replace

import numpy as np

from core import source_frames as sources
from core.render_context import build_render_context


def _wait(predicate, qtest, steps=500):
    for _ in range(steps):
        if predicate():
            return True
        qtest.qWait(10)
    return predicate()


def test_source_worker_lends_its_threads_to_the_full_resolution_warp(monkeypatch):
    from core import registration
    from dialogs import retouch as dialog_module

    pixels = np.full((40, 50, 3), 90, np.uint8)
    context = build_render_context([pixels], pixels, filenames=["f0.png"], algorithm="test")
    lent = []

    def resolve(frame, cancelled=None):
        lent.append(registration._deferred_warp_threads.get())
        return frame

    monkeypatch.setattr(dialog_module.RetouchDocument, "resolve_source_frame", staticmethod(resolve))
    worker = dialog_module._SourceWorker(context.frames[0], 0, 1, None, None, 3)
    worker.run()
    assert worker.error is None
    assert lent == [3]
    assert registration._deferred_warp_threads.get() is None


def test_source_worker_publishes_bounded_display_before_full_pixels(monkeypatch):
    from dialogs import retouch as dialog_module

    pixels = np.full((40, 50, 3), 90, np.uint8)
    context = build_render_context([pixels], pixels, filenames=["f0.png"], algorithm="test")
    order = []
    bounded = np.full((8, 10, 3), 33, np.uint8)

    def resolve(frame, cancelled=None):
        order.append("full")
        return frame

    monkeypatch.setattr(dialog_module.RetouchDocument, "resolve_source_frame", staticmethod(resolve))
    worker = dialog_module._SourceWorker(context.frames[0], 0, 7, None, None, 1, navigation_edge=10)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: (order.append("preview"), bounded)[1])
    emitted = []
    worker.preview_ready.connect(lambda *args: emitted.append(args))
    worker.run()
    assert order == ["preview", "full"]
    assert len(emitted) == 1 and emitted[0][:2] == (7, 0)
    assert emitted[0][2] is bounded and worker.navigation is bounded

    # Without a preview, the finished display is kept at the bounded size.
    worker = dialog_module._SourceWorker(context.frames[0], 0, 8, None, None, 1, navigation_edge=10)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: None)
    worker.run()
    assert worker.display.shape == (40, 50, 3)
    assert max(worker.navigation.shape[:2]) == 10

    # A frame that already has a bounded display goes straight to full pixels.
    worker = dialog_module._SourceWorker(context.frames[0], 0, 9, None, None, 1)
    monkeypatch.setattr(worker, "_bounded_preview", lambda: order.append("unexpected"))
    worker.run()
    assert "unexpected" not in order and worker.navigation is None


def test_bounded_preview_recovers_a_missing_raw_display_and_develops_linear(tmp_path, monkeypatch):
    from dialogs import retouch as dialog_module
    from utils.image_utils import to_display_uint8
    from utils.linear_dng import LinearDNGMetadata, develop_linear

    metadata = LinearDNGMetadata(((1., 0., 0.), (0., 1., 0.), (0., 0., 1.)), (0.8, 1., 0.7))
    pixels = np.full((32, 48, 3), (2300, 6100, 9000), np.uint16)
    frame = sources.SourceFrame(str(tmp_path / "linear.dng"), 0, pixels.shape, pixels.dtype,
                                None, (0, 0), linear_metadata=metadata)
    recovered = []

    def recover(source, should_cancel=None):
        recovered.append(source)
        object.__setattr__(source, "preview", pixels)
        object.__setattr__(source, "preview_is_available", True)
        object.__setattr__(source, "preview_is_display", False)
        return pixels

    monkeypatch.setattr(sources, "ensure_display_preview", recover)
    matched = sources.exposure_frames(sources.normalize_frames([frame]), [2.])
    context = build_render_context(matched, pixels, linear_dng_metadata=metadata)
    worker = dialog_module._SourceWorker(context.frames[0], 0, 1, metadata, None, 1,
                                         navigation_edge=48)
    display = worker._bounded_preview()
    assert recovered == [frame]
    np.testing.assert_array_equal(display, to_display_uint8(develop_linear(pixels * 2, metadata)))


def test_dialog_shows_bounded_display_until_the_full_frame_arrives(qapp, monkeypatch):
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog

    base = np.full((300, 300, 3), 60, np.uint8)
    frames = [np.full((280, 270, 3), 180, np.uint8), np.full((260, 250, 3), 220, np.uint8)]
    context = build_render_context([base, base], base, filenames=["f0.png", "f1.png"], algorithm="test")
    context = replace(context, frames=(
        replace(context.frames[0], image=frames[0], offset_x=10, offset_y=10),
        replace(context.frames[1], image=frames[1], offset_x=50, offset_y=40),
    ))
    record = OutputRecord.create(base, "result.png", context=context)
    dialog = RetouchDialog(None, record=record, apply_callback=lambda *_: (True, ""))
    dialog.show()
    try:
        assert _wait(lambda: dialog._source_ready, QTest)
        dialog.doc.source_navigation_previews[1] = None
        monkeypatch.setattr(dialog, "_finish_source_request", lambda: None)
        dialog._select_frame(1)
        request = dialog._source_request
        bounded = np.full((26, 25, 3), 120, np.uint8)

        dialog._source_preview_ready(request - 1, 1, bounded)  # stale selection
        assert dialog._source_display_index == 0
        dialog._source_preview_ready(request, 1, bounded)
        assert dialog._source_loading and not dialog._source_ready
        assert dialog._source_published is None
        image, width, height, ox, oy = dialog.canvas_image("source")
        assert (width, height, ox, oy) == (250, 260, 50, 40)
        assert image.width() == 25 and image.pixelColor(0, 0).red() == 120
        assert not dialog.begin_stroke(70, 75)

        # Returning to the frame shows the kept display immediately.
        dialog._select_frame(0, initial=True)
        dialog._select_frame(1)
        assert dialog._source_display_index == 1
        assert dialog.canvas_image("source")[0].width() == 25
    finally:
        dialog._allow_close = True
        dialog.reject()


def test_dialog_keeps_bounded_displays_within_the_navigation_budget(qapp, monkeypatch):
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    from utils import retouch

    base = np.full((64, 64, 3), 60, np.uint8)
    context = build_render_context([base] * 3, base, filenames=["a.png", "b.png", "c.png"],
                                   algorithm="test")
    record = OutputRecord.create(base, "result.png", context=context)
    dialog = RetouchDialog(None, record=record, apply_callback=lambda *_: (True, ""))
    dialog.show()
    try:
        assert _wait(lambda: dialog._source_ready, QTest)
        dialog.doc.source_navigation_previews[:] = [None, None, None]
        display = np.zeros((10, 10, 3), np.uint8)
        monkeypatch.setattr(retouch, "_NAVIGATION_PREVIEW_BYTES", display.nbytes * 2)
        for index in range(3):
            dialog._remember_display_preview(index, display)
        assert sorted(dialog._display_previews) == [0, 1]
        assert dialog._display_preview_bytes == display.nbytes * 2
    finally:
        dialog._allow_close = True
        dialog.reject()
