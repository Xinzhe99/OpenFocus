"""Comprehensive UI & integration tests for dialogs.live_preview.LivePreviewDialog."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMainWindow

from locales import trans


def _make_synthetic_stack(n: int = 6, h: int = 120, w: int = 160) -> list[np.ndarray]:
    """Create a vivid multi-focus synthetic BGR stack with distinct sharp bands."""
    frames: list[np.ndarray] = []
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.zeros((h, w, 3), dtype=np.uint8)
    # Rich color gradient + fine checkerboard texture across bands.
    base[..., 0] = np.clip((xx * 255) // max(1, w - 1), 0, 255).astype(np.uint8)
    base[..., 1] = np.clip((yy * 255) // max(1, h - 1), 0, 255).astype(np.uint8)
    base[..., 2] = 180
    checker = (((xx // 4) + (yy // 4)) % 2 == 0).astype(np.uint8) * 60
    sharp = np.clip(base.astype(np.int16) + checker[..., None] - 30, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(sharp, (15, 15), 4.0)

    band_w = max(1, w // n)
    for i in range(n):
        frame = blurred.copy()
        x0 = i * band_w
        x1 = w if i == n - 1 else (i + 1) * band_w
        frame[:, x0:x1] = sharp[:, x0:x1]
        frames.append(frame)
    return frames


class _MockLiveSession:
    """Fast deterministic session double for UI/worker/coalescing tests."""

    def __init__(self, frames: list[np.ndarray], *, render_delay_s: float = 0.0):
        self.frames = [f.copy() for f in frames]
        self.unaligned_frames = [np.roll(f, 4, axis=1) for f in frames]
        self.render_delay_s = float(render_delay_s)
        self.prepared = False
        self.closed = False
        self.render_calls: list[dict] = []
        self.source_requests: list[tuple[int, bool]] = []
        self._lock = threading.Lock()

    @property
    def proxy_size(self) -> tuple[int, int]:
        h, w = self.frames[0].shape[:2]
        return (w, h)

    def prepare(self, progress_callback=None, should_cancel=None):
        n = len(self.frames)
        for i in range(n):
            if should_cancel and should_cancel():
                return
            if progress_callback:
                progress_callback(i + 1, n, "prepare")
        self.prepared = True

    def get_source_frame(self, index: int, *, aligned: bool = True) -> np.ndarray:
        with self._lock:
            self.source_requests.append((int(index), bool(aligned)))
        pool = self.frames if aligned else self.unaligned_frames
        return pool[max(0, min(int(index), len(pool) - 1))]

    def render(self, request=None, *, method=None, radius=8, smoothing=4.0, feather=3,
               substack_range=None, draft=False, should_cancel=None):
        if request is not None:
            method = getattr(request, "method", method)
            radius = getattr(request, "radius", radius)
            smoothing = getattr(request, "smoothing", smoothing)
            feather = getattr(request, "feather", feather)
            substack_range = getattr(request, "substack_range", substack_range)
            draft = bool(getattr(request, "draft", draft))
        if self.render_delay_s > 0:
            time.sleep(self.render_delay_s)
        with self._lock:
            self.render_calls.append({
                "method": method,
                "radius": int(radius),
                "smoothing": float(smoothing),
                "feather": int(feather),
                "substack_range": substack_range,
                "draft": bool(draft),
            })
        n = len(self.frames)
        start, end = substack_range if substack_range is not None else (0, n - 1)
        out = self.frames[min(start, n - 1)].copy()
        if draft:
            h, w = out.shape[:2]
            out = cv2.resize(out, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        # Encode radius/method slightly into corner pixel for verification.
        out[0, 0, 0] = int(radius) % 256
        out[0, 0, 1] = int(round(smoothing)) % 256
        out[0, 0, 2] = int(feather) % 256
        hist = np.zeros(n, dtype=np.float32)
        active = max(1, end - start + 1)
        for idx in range(start, end + 1):
            hist[idx] = 1.0 / active
        return SimpleNamespace(
            image=out,
            depth_histogram=hist,
            elapsed_ms=6.5 if draft else 12.5,
            is_draft=bool(draft),
        )

    def close(self) -> None:
        self.closed = True


def _wait_until(qapp, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return bool(predicate())


def _make_mock_host(frames: list[np.ndarray], *, with_enqueue: bool = False):
    applied_methods: list[str] = []
    applied_params: list[tuple[str, dict]] = []
    render_started: list[bool] = []
    enqueued_jobs: list[dict] = []
    selection_changed: list[bool] = []
    undo_pushed: list[bool] = []

    host = SimpleNamespace(
        raw_images=list(frames),
        image_filenames=[f"img_{i:02d}.png" for i in range(len(frames))],
        excluded_frames=set(),
        ui_theme="light",
        source_revision=1,
        push_undo=lambda: undo_pushed.append(True),
        set_fusion_method=lambda m: applied_methods.append(m),
        set_fusion_parameters=lambda m, p: applied_params.append((m, dict(p))),
        _show_status_message=lambda *_a, **_k: None,
        source_manager=SimpleNamespace(
            processing_selection_changed=lambda: selection_changed.append(True),
            decorate_source_items=lambda: None,
        ),
        render_manager=SimpleNamespace(
            start_render=lambda: render_started.append(True),
        ),
        _applied_methods=applied_methods,
        _applied_params=applied_params,
        _render_started=render_started,
        _enqueued_jobs=enqueued_jobs,
        _selection_changed=selection_changed,
        _undo_pushed=undo_pushed,
    )
    if with_enqueue:
        # Match OpenFocus.enqueue_render_job's exact keyword-only signature.
        def _enqueue_render_job(
            *,
            method=None,
            align_method=None,
            method_params=None,
            align_params=None,
            frame_indices=None,
            options=None,
            label=None,
            interactive=True,
        ):
            enqueued_jobs.append({
                "method": method,
                "align_method": align_method,
                "method_params": dict(method_params or {}),
                "align_params": align_params,
                "frame_indices": list(frame_indices) if frame_indices is not None else None,
                "options": options,
                "label": label,
                "interactive": interactive,
            })

        host.enqueue_render_job = _enqueue_render_job
    return host


def test_right_panel_has_live_preview_button_next_to_render(qapp):
    from ui.right_panel import create_right_panel

    parts = create_right_panel()
    try:
        assert parts.btn_live_preview is not None
        assert parts.btn_live_preview.property("controlId") == "btn_live_preview"
        assert not parts.btn_live_preview.isEnabled()
        assert parts.btn_live_preview.full_text() == trans.t("btn_live_preview")
        # Both Render and Live Preview share the same parent layout row.
        assert parts.btn_live_preview.parentWidget() is parts.btn_render.parentWidget()
    finally:
        parts.widget.deleteLater()
        qapp.processEvents()


def test_render_settings_workflow_and_standalone_live_preview(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QCheckBox, QGroupBox

    from dialogs.live_preview import LivePreviewDialog
    from dialogs.render_settings import RenderSettingsDialog
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.raw_images = [np.zeros((48, 64, 3), np.uint8) for _ in range(2)]
        window.image_filenames = ["near.png", "far.png"]
        window.set_alignment_method("none")
        window._refresh_live_preview_availability()

        settings = RenderSettingsDialog(window)
        try:
            settings.show()
            workflow = next(group for group in settings.findChildren(QGroupBox)
                            if group.title() == trans.t("render_section_workflow"))
            assert set(workflow.findChildren(QCheckBox)) == {
                settings._options["reverse_order"], settings._options["auto_defect_repair"],
            }
        finally:
            settings.close()
            settings.deleteLater()

        assert getattr(window, "_live_preview_dialog", None) is None
        action = window.ui_objs["action_live_preview"]
        assert action.isEnabled()
        action.trigger()
        preview = window._live_preview_dialog
        try:
            assert isinstance(preview, LivePreviewDialog)
            assert preview.isVisible()
        finally:
            if preview is not None:
                preview.close()
    finally:
        _destroy_main_window(qapp, window)


def test_live_preview_i18n_complete_across_all_12_languages():
    from locales.live_preview_i18n import LIVE_PREVIEW_TRANSLATIONS

    assert set(trans.PACK_ORDER) == set(LIVE_PREVIEW_TRANSLATIONS)
    en_keys = set(LIVE_PREVIEW_TRANSLATIONS["en"])
    assert "btn_live_preview" in en_keys
    assert "action_live_preview" in en_keys
    assert "live_preview_section_histogram" in en_keys
    assert "live_preview_substack_range" in en_keys
    assert "live_preview_show_aligned" in en_keys
    for code in trans.PACK_ORDER:
        table = trans.translations[code]
        missing = en_keys - set(table)
        assert not missing, f"{code} missing keys: {sorted(missing)}"


def test_dialog_async_prepare_render_and_histogram(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None and not dlg.loading_overlay.isVisible())
        assert session.prepared
        assert dlg.canvas.has_image()
        assert "OpenFocus - B" in dlg.lbl_perf_badge.text()
        assert "160×120" in dlg.lbl_perf_badge.text()
        assert dlg._last_histogram is not None
        assert len(dlg._last_histogram) == 6
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_method_switching_hides_inapplicable_controls_and_preserves_values(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(5)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)

        # OpenFocus B: Radius (1..50), Smoothing (0..34), Feather (0..10) all visible.
        assert dlg.row_radius.isVisible()
        assert dlg.row_smoothing.isVisible()
        assert dlg.row_feather.isVisible()
        assert dlg.row_smoothing.slider.maximum() == 34

        dlg.row_radius.slider.setValue(15)
        dlg.row_smoothing.slider.setValue(11)
        dlg.row_feather.slider.setValue(6)

        # Switch to OpenFocus A: Radius visible, Smoothing & Feather hidden.
        dlg.method_radios["openfocus_a"].click()
        qapp.processEvents()
        assert dlg.current_method() == "openfocus_a"
        assert dlg.row_radius.isVisible()
        assert not dlg.row_smoothing.isVisible()
        assert not dlg.row_feather.isVisible()

        # Switch to OpenFocus C: Radius & Feather hidden, Smoothing visible (0..14).
        dlg.method_radios["openfocus_c"].click()
        qapp.processEvents()
        assert dlg.current_method() == "openfocus_c"
        assert not dlg.row_radius.isVisible()
        assert dlg.row_smoothing.isVisible()
        assert not dlg.row_feather.isVisible()
        assert dlg.row_smoothing.slider.maximum() == 14

        # Switch back to OpenFocus B: tuned values restored!
        dlg.method_radios["openfocus_b"].click()
        qapp.processEvents()
        assert dlg.row_radius.value() == 15
        assert dlg.row_smoothing.value() == 11
        assert dlg.row_feather.value() == 6
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_latest_wins_slider_coalescing(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(5)
    session = _MockLiveSession(frames, render_delay_s=0.03)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="dark",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        initial_calls = len(session.render_calls)

        # Rapidly burst 25 slider updates.
        for radius in range(10, 35):
            dlg.row_radius.slider.setValue(radius)
        qapp.processEvents()

        # Wait for the final request (radius=34) to land.
        assert _wait_until(
            qapp,
            lambda: session.render_calls and session.render_calls[-1]["radius"] == 34,
            timeout_s=5.0,
        )
        burst_calls = len(session.render_calls) - initial_calls
        assert burst_calls < 15, f"Expected latest-wins coalescing, got {burst_calls} renders for 25 drags"
        assert session.render_calls[-1]["radius"] == 34
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_stack_browser_scrub_show_aligned_and_space_peek(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)

        # Scrub stack slider -> switches to Source Slice view instantaneously.
        dlg.stack_slider.setValue(3)
        qapp.processEvents()
        assert dlg._view_mode == "source"
        assert not dlg.btn_view_fused.isChecked()
        assert "4 / 6" in dlg.lbl_frame_counter.text()
        assert session.source_requests[-1] == (3, True)

        # Toggle Show Aligned off -> requests unaligned frame immediately.
        dlg.chk_show_aligned.setChecked(False)
        qapp.processEvents()
        assert session.source_requests[-1] == (3, False)

        # 1-click switch back to Live Fused Preview.
        dlg.btn_view_fused.click()
        qapp.processEvents()
        assert dlg._view_mode == "fused"
        assert dlg.btn_view_fused.isChecked()
        assert dlg.canvas._overlay_badge == ""

        # Hold Space to peek source slice, release Space to restore fused preview.
        press = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(dlg, press)
        qapp.processEvents()
        assert dlg._peeking_source is True
        assert dlg.canvas._overlay_badge != ""

        release = QKeyEvent(QKeyEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(dlg, release)
        qapp.processEvents()
        assert dlg._peeking_source is False
        assert dlg._view_mode == "fused"
        assert dlg.canvas._overlay_badge == ""
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_substack_range_slider_histogram_sync_and_reset(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(8)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        assert not dlg.btn_reset_substack.isEnabled()
        assert dlg.current_substack_range() == (0, 7)

        # Trim substack via dual-handle slider.
        dlg.substack_slider.set_range(2, 5, emit=True)
        assert _wait_until(
            qapp,
            lambda: session.render_calls and session.render_calls[-1]["substack_range"] == (2, 5),
        )
        assert dlg.current_substack_range() == (2, 5)
        assert dlg.btn_reset_substack.isEnabled()
        assert "3" in dlg.lbl_substack_range.text() and "6" in dlg.lbl_substack_range.text()
        assert dlg.histogram_widget._start_idx == 2
        assert dlg.histogram_widget._end_idx == 5

        # Enforces min span of 2 frames (inclusive diff >= 1).
        dlg.substack_slider.set_range(4, 4, emit=True)
        assert dlg.substack_slider.end_value() - dlg.substack_slider.start_value() >= 1

        # Reset restores full stack range.
        dlg.btn_reset_substack.click()
        assert _wait_until(
            qapp,
            lambda: session.render_calls and session.render_calls[-1]["substack_range"] == (0, 7),
        )
        assert dlg.current_substack_range() == (0, 7)
        assert not dlg.btn_reset_substack.isEnabled()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_theme_switching_light_dark_gray_renders_cleanly(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        light_img = dlg.grab().toImage()

        dlg.apply_theme("dark")
        qapp.processEvents()
        dark_img = dlg.grab().toImage()

        dlg.apply_theme("gray")
        qapp.processEvents()
        gray_img = dlg.grab().toImage()

        assert light_img.pixel(10, 10) != dark_img.pixel(10, 10)
        assert dark_img.pixel(10, 10) != gray_img.pixel(10, 10)
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_apply_parameters_and_substack_sync_to_main_window(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6)
    host = _make_mock_host(frames, with_enqueue=False)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        host,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        assert not dlg.btn_enqueue.isVisible()

        dlg.row_radius.slider.setValue(14)
        dlg.row_smoothing.slider.setValue(9)
        dlg.row_feather.slider.setValue(5)
        dlg.substack_slider.set_range(1, 4, emit=True)
        qapp.processEvents()

        dlg.btn_apply.click()
        qapp.processEvents()

        assert host._applied_methods[-1] == "openfocus_b"
        m, params = host._applied_params[-1]
        assert m == "openfocus_b"
        assert params["radius"] == 14
        assert params["smoothing"] == 9.0
        assert params["feather"] == 5
        assert host.excluded_frames == {0, 5}
        assert host._selection_changed == [True]
        assert host._undo_pushed == [True]
        # Apply Parameters keeps dialog open.
        assert dlg.isVisible()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_apply_and_render_closes_and_releases_memory(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(5)
    host = _make_mock_host(frames, with_enqueue=False)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        host,
        images=frames,
        initial_method="openfocus_c",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        dlg.row_smoothing.slider.setValue(7)
        qapp.processEvents()

        dlg.btn_apply_render.click()
        qapp.processEvents()

        assert host._applied_methods[-1] == "openfocus_c"
        assert host._applied_params[-1][1]["smoothing"] == 7.0
        assert host._render_started == [True]
        assert _wait_until(qapp, lambda: session.closed)
        assert not dlg.isVisible()
    finally:
        dlg.deleteLater()
        qapp.processEvents()


def test_enqueue_hook_visible_when_host_supports_queue(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(5)
    host = _make_mock_host(frames, with_enqueue=True)
    session = _MockLiveSession(frames)
    emitted: list[dict] = []
    dlg = LivePreviewDialog(
        host,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    dlg.enqueue_requested.connect(emitted.append)
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        assert dlg.btn_enqueue.isVisible()

        dlg.substack_slider.set_range(1, 3, emit=True)
        dlg.btn_enqueue.click()
        qapp.processEvents()

        assert len(emitted) == 1
        assert emitted[0]["method"] == "openfocus_b"
        assert emitted[0]["substack_range"] == (1, 3)
        assert len(host._enqueued_jobs) == 1
        assert host._enqueued_jobs[0]["method"] == "openfocus_b"
        assert host._enqueued_jobs[0]["method_params"] == dlg.current_parameters()
        assert host._enqueued_jobs[0]["frame_indices"] == [1, 2, 3]
        # Enqueue keeps preview dialog open for queueing more variations!
        assert dlg.isVisible()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_preview_range_and_queue_keep_checked_source_order(qapp, tmp_path, monkeypatch):
    from core import live_preview
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    frames = _make_synthetic_stack(7)
    sessions = []

    def create_session(images, **_kwargs):
        session = _MockLiveSession(images)
        sessions.append((tuple(id(image) for image in images), session))
        return session

    def rendered(indices, preview_range):
        if not sessions or not sessions[-1][1].render_calls:
            return False
        identities, session = sessions[-1]
        return (identities == tuple(id(frames[i]) for i in indices)
                and session.render_calls[-1]["substack_range"] == preview_range
                and preview.canvas.has_image())

    monkeypatch.setattr(live_preview, "LivePreviewSession", create_session)
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    preview = None
    queued = []
    applied = []
    monkeypatch.setattr(window, "enqueue_render_job", lambda *, frame_indices, **_kwargs: queued.append(frame_indices))
    monkeypatch.setattr(window.render_manager, "start_render", lambda: applied.append(window.included_indices()))
    try:
        window.raw_images = frames
        window.image_filenames = [f"frame-{i}.png" for i in range(len(frames))]
        window.excluded_frames = {3}
        window.set_alignment_method("none")
        preview = window.open_live_preview()
        assert _wait_until(qapp, lambda: rendered([0, 1, 2, 4, 5, 6], (0, 5)))

        preview.substack_slider.set_range(1, 4, emit=True)
        assert _wait_until(qapp, lambda: rendered([0, 1, 2, 4, 5, 6], (1, 4)))
        preview.btn_enqueue.click()
        assert queued == [[1, 2, 4, 5]]

        window.source_manager.set_rows_checked({1, 4}, False)
        assert _wait_until(qapp, lambda: rendered([0, 2, 5, 6], (1, 2)))
        preview.btn_enqueue.click()
        assert queued[-1] == [2, 5]

        window.source_manager.set_rows_checked({2, 5}, False)
        assert preview.isVisible()
        assert not preview.canvas.has_image()
        assert not preview.btn_enqueue.isEnabled()
        assert not preview.btn_apply_render.isEnabled()
        assert _wait_until(qapp, lambda: preview._session_ready)
        empty_range_session = sessions[-1][1]
        assert not empty_range_session.render_calls
        assert not preview.canvas.has_image()
        window.source_manager.set_rows_checked({0, 6}, False)
        assert not window.btn_live_preview.isEnabled()
        assert _wait_until(qapp, lambda: empty_range_session.closed)
        assert not preview.canvas.has_image()
        preview.btn_enqueue.click()
        assert queued == [[1, 2, 4, 5], [2, 5]]

        window.source_manager.set_rows_checked({0, 2, 5, 6}, True)
        assert _wait_until(qapp, lambda: rendered([0, 2, 5, 6], (1, 2)))
        preview.btn_apply_render.click()
        assert applied == [[2, 5]]
    finally:
        if preview is not None:
            preview.close()
        _destroy_main_window(qapp, window)


def test_close_button_releases_session_memory(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(4)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_a",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        dlg.btn_close.click()
        qapp.processEvents()
        assert _wait_until(qapp, lambda: session.closed)
    finally:
        dlg.deleteLater()
        qapp.processEvents()


def test_unaligned_source_decode_runs_off_gui_thread(qapp, monkeypatch):
    from core import live_preview
    from dialogs.live_preview import LivePreviewDialog

    class AlignedOnlySession(_MockLiveSession):
        def get_source_frame(self, index):
            return self.frames[index]

    frames = _make_synthetic_stack(4)
    session = AlignedOnlySession(frames)
    decode_threads = []
    gui_thread = threading.get_ident()

    def load(frame, edge, **_kwargs):
        decode_threads.append(threading.get_ident())
        return frame, frame.shape[:2]

    monkeypatch.setattr(live_preview, '_load_single_proxy', load)
    dlg = LivePreviewDialog(None, images=frames, session_factory=lambda _size: session)
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        dlg.chk_show_aligned.setChecked(False)
        dlg.stack_slider.setValue(1)
        assert _wait_until(qapp, lambda: dlg._unaligned_cache[1] is frames[1])
        assert decode_threads and all(worker != gui_thread for worker in decode_threads)
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_real_engine_end_to_end_abc_and_substack(qapp):
    """End-to-end integration test against core.live_preview.LivePreviewSession."""
    live_preview_mod = pytest.importorskip("core.live_preview")
    assert hasattr(live_preview_mod, "LivePreviewSession")
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6, h=140, w=200)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        alignment_method="none",
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None and not dlg.loading_overlay.isVisible(), timeout_s=15.0)
        assert dlg._last_histogram is not None
        assert len(dlg._last_histogram) == 6
        assert float(np.sum(dlg._last_histogram)) > 0.0

        # Switch to OpenFocus A and C with real engine.
        for mid in ("openfocus_a", "openfocus_c", "openfocus_b"):
            seq_before = dlg._request_seq
            dlg.method_radios[mid].click()
            assert _wait_until(
                qapp,
                lambda sb=seq_before, m=mid: dlg._request_seq > sb and _method_tag(m) in dlg.lbl_perf_badge.text(),
                timeout_s=10.0,
            )

        # Trim substack and verify histogram zeroes outer slices.
        dlg.substack_slider.set_range(1, 4, emit=True)
        assert _wait_until(
            qapp,
            lambda: dlg._last_histogram is not None
            and float(dlg._last_histogram[0]) == 0.0
            and float(dlg._last_histogram[5]) == 0.0
            and float(np.sum(dlg._last_histogram[1:5])) > 0.0,
            timeout_s=10.0,
        )
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def _method_tag(method_id: str) -> str:
    return {
        "openfocus_a": "OpenFocus - A",
        "openfocus_b": "OpenFocus - B",
        "openfocus_c": "OpenFocus - C",
    }[method_id]


def test_draft_during_slider_drag_and_full_refine_on_release(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6, h=140, w=200)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None and not dlg._last_is_draft)

        # Simulate active slider drag -> renders fast draft first.
        dlg.row_radius.slider.sliderPressed.emit()
        dlg.row_radius.slider.setValue(22)
        assert _wait_until(
            qapp,
            lambda: any(c["radius"] == 22 and c["draft"] is True for c in session.render_calls),
        )
        # Release slider -> immediately refines to crisp full proxy.
        dlg.row_radius.slider.sliderReleased.emit()
        assert _wait_until(
            qapp,
            lambda: session.render_calls[-1]["radius"] == 22
            and session.render_calls[-1]["draft"] is False
            and not dlg._last_is_draft,
        )
        assert trans.t("live_preview_draft_tag") not in dlg.lbl_perf_badge.text()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_zoom_to_cursor_preserves_image_anchor_and_shortcuts_0_1(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(4, h=200, w=320)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg.canvas.has_image())
        qapp.processEvents()

        # Pick an off-center point inside the displayed image rect.
        rect = dlg.canvas._image_rect()
        cursor_pos = QPointF(rect.left() + rect.width() * 0.25, rect.top() + rect.height() * 0.30)
        img_pt_before = dlg.canvas.image_point_at(cursor_pos)
        zoom_before = dlg.canvas.zoom_factor()

        wheel_ev = QWheelEvent(
            cursor_pos,
            cursor_pos,
            QPoint(0, 0),
            QPoint(0, 240),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(dlg.canvas, wheel_ev)
        qapp.processEvents()

        assert dlg.canvas.zoom_factor() > zoom_before
        assert not dlg.canvas.is_fit_mode()
        img_pt_after = dlg.canvas.image_point_at(cursor_pos)
        assert abs(img_pt_after.x() - img_pt_before.x()) < 0.5
        assert abs(img_pt_after.y() - img_pt_before.y()) < 0.5

        # Shortcut '1' -> 100% actual size; shortcut '0' -> Fit to window.
        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_1, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg.canvas.zoom_factor() == pytest.approx(1.0, abs=1e-4)
        assert not dlg.canvas.is_fit_mode()

        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_0, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg.canvas.is_fit_mode()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_split_curtain_compare_toggle_drag_and_slice_sync(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(6, h=160, w=240)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="dark",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)
        assert not dlg.canvas.is_split_compare()

        # Enable Compare Split toggle.
        dlg.btn_split_compare.click()
        qapp.processEvents()
        assert dlg.canvas.is_split_compare() is True
        assert dlg.canvas._source_pixmap is not None
        assert dlg.canvas.split_position() == pytest.approx(0.5, abs=1e-3)

        # Drag the vertical curtain to ~75% of the image width.
        rect = dlg.canvas._image_rect()
        start_pt = QPointF(rect.left() + rect.width() * 0.5, rect.center().y())
        end_pt = QPointF(rect.left() + rect.width() * 0.75, rect.center().y())
        QApplication.sendEvent(
            dlg.canvas,
            QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                start_pt,
                start_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            dlg.canvas,
            QMouseEvent(
                QMouseEvent.Type.MouseMove,
                end_pt,
                end_pt,
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        QApplication.sendEvent(
            dlg.canvas,
            QMouseEvent(
                QMouseEvent.Type.MouseButtonRelease,
                end_pt,
                end_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        qapp.processEvents()
        assert dlg.canvas.split_position() == pytest.approx(0.75, abs=0.03)

        # Stepping source slice while split compare is active updates right side without leaving split mode.
        dlg.stack_slider.setValue(3)
        qapp.processEvents()
        assert dlg.canvas.is_split_compare() is True
        assert dlg._view_mode == "fused"
        assert "4 / 6" in dlg.canvas._split_right_label

        # Ensure painting succeeds cleanly in both Dark and Light themes.
        img_dark = dlg.grab().toImage()
        dlg.apply_theme("light")
        qapp.processEvents()
        img_light = dlg.grab().toImage()
        assert not img_dark.isNull() and not img_light.isNull()
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_keyboard_shortcuts_abc_arrows_and_esc(qapp):
    from dialogs.live_preview import LivePreviewDialog

    frames = _make_synthetic_stack(5)
    session = _MockLiveSession(frames)
    dlg = LivePreviewDialog(
        None,
        images=frames,
        initial_method="openfocus_b",
        session_factory=lambda _sz: session,
        theme="light",
    )
    try:
        dlg.show()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)

        # A / C / B switch methods instantaneously.
        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg.current_method() == "openfocus_a"

        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg.current_method() == "openfocus_c"

        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_B, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg.current_method() == "openfocus_b"

        # Right / Left arrow keys step source slices.
        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg._browse_index == 1

        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert dlg._browse_index == 0

        # Esc closes dialog cleanly and releases session memory.
        QApplication.sendEvent(
            dlg, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        )
        qapp.processEvents()
        assert not dlg.isVisible()
        assert _wait_until(qapp, lambda: session.closed)
    finally:
        dlg.deleteLater()
        qapp.processEvents()


def test_registered_live_preview_extension_opens_and_applies_on_main_window(qapp, tmp_path, monkeypatch):
    from dataclasses import replace
    from core import algorithms
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
    algorithms.register_fusion(
        replace(
            algorithms.get_fusion("openfocus_b"),
            id="qa_preview_extension",
            display_name="QA Preview Ext",
        )
    )

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.raw_images = _make_synthetic_stack(2, h=32, w=48)
        window.image_filenames = ["near.png", "far.png"]
        window.set_alignment_method("none")
        window.set_fusion_method("qa_preview_extension")
        window._refresh_live_preview_availability()

        action = window.ui_objs["action_live_preview"]
        assert action.isEnabled()
        action.trigger()
        dlg = window._live_preview_dialog
        assert dlg is not None
        assert dlg.current_method() == "qa_preview_extension"
        assert "qa_preview_extension" in dlg.method_radios
        assert dlg.method_radios["qa_preview_extension"].isChecked()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None, timeout_s=5.0)

        dlg.btn_apply.click()
        qapp.processEvents()
        assert window.current_fusion_method() == "qa_preview_extension"

        dlg.close()
        _wait_until(qapp, lambda: not dlg.isVisible())
    finally:
        _destroy_main_window(qapp, window)


def test_custom_live_preview_forwards_parameters_and_attached_histogram(qapp, tmp_path, monkeypatch):
    import sys
    import types
    from core import algorithms
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))

    def _level_runner(fusion, images, img_resize=None, level=24, focus_callback=None, **kw):
        h, w = images[0].shape[:2]
        if focus_callback is not None:
            focus_callback(np.full((h, w), float(len(images) - 1), dtype=np.float32), len(images) - 1)
        return np.full((h, w, 3), int(level), dtype=np.uint8)

    module = types.ModuleType("openfocus_test_dialog_custom_level")
    module.level_runner = _level_runner
    monkeypatch.setitem(sys.modules, module.__name__, module)

    algorithms.register_fusion(
        algorithms.FusionAlgorithm(
            id="qa_custom_level",
            label_key="qa_level",
            display_name="QA Custom Level",
            file_tag="QALevel",
            runner="openfocus_test_dialog_custom_level:level_runner",
            parameters=(algorithms.ParameterSpec("level", "qa_level", 24, 0, 255),),
            depth=algorithms.DepthSpec(
                "openfocus_test_dialog_custom_level:level_runner",
                (),
                render_attached=True,
            ),
            supports_live_preview=True,
            manual_tiling_supported=False,
            experimental=False,
        )
    )

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.raw_images = _make_synthetic_stack(2, h=32, w=48)
        window.image_filenames = ["near.png", "far.png"]
        window.set_alignment_method("none")
        window.set_fusion_method("qa_custom_level")
        window.set_fusion_parameters("qa_custom_level", {"level": 196})
        window._refresh_live_preview_availability()

        action = window.ui_objs["action_live_preview"]
        assert action.isEnabled()
        action.trigger()
        dlg = window._live_preview_dialog
        assert dlg is not None
        assert dlg.current_method() == "qa_custom_level"
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None, timeout_s=5.0)

        img = dlg._fused_pixmap.toImage()
        assert img.pixelColor(0, 0).red() == 196
        assert dlg._last_histogram is not None
        np.testing.assert_allclose(dlg._last_histogram, np.array([0.0, 1.0], dtype=np.float32))

        dlg.btn_apply.click()
        qapp.processEvents()
        assert window.current_fusion_method() == "qa_custom_level"
        assert window.fusion_parameters_for("qa_custom_level")["level"] == 196

        dlg.close()
        _wait_until(qapp, lambda: not dlg.isVisible())
    finally:
        _destroy_main_window(qapp, window)


def test_dialog_renders_choice_and_unbounded_specs_via_generic_panel(qapp, tmp_path, monkeypatch):
    import sys
    import types
    from core import algorithms
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))

    def _choice_smoothing_runner(fusion, images, img_resize=None, smoothing="coarse", **kw):
        h, w = images[0].shape[:2]
        val = 180 if smoothing == "fine" else 60
        return np.full((h, w, 3), val, dtype=np.uint8)

    def _unbounded_radius_runner(fusion, images, img_resize=None, radius=8, **kw):
        h, w = images[0].shape[:2]
        return np.full((h, w, 3), int(radius), dtype=np.uint8)

    module = types.ModuleType("openfocus_test_dialog_choice_unbounded")
    module.choice_runner = _choice_smoothing_runner
    module.unbounded_runner = _unbounded_radius_runner
    monkeypatch.setitem(sys.modules, module.__name__, module)

    algorithms.register_fusion(
        algorithms.FusionAlgorithm(
            id="qa_choice_smoothing",
            label_key="qa_smoothing",
            display_name="QA Choice Smoothing",
            file_tag="QAChoice",
            runner="openfocus_test_dialog_choice_unbounded:choice_runner",
            parameters=(
                algorithms.ParameterSpec(
                    "smoothing", "qa_smoothing", "coarse", choices=("coarse", "fine")
                ),
            ),
            supports_live_preview=True,
            manual_tiling_supported=False,
            experimental=False,
        )
    )
    algorithms.register_fusion(
        algorithms.FusionAlgorithm(
            id="qa_unbounded_radius",
            label_key="qa_radius",
            display_name="QA Unbounded Radius",
            file_tag="QAUnbounded",
            runner="openfocus_test_dialog_choice_unbounded:unbounded_runner",
            parameters=(algorithms.ParameterSpec("radius", "qa_radius", 8),),
            supports_live_preview=True,
            manual_tiling_supported=False,
            experimental=False,
        )
    )

    for method_id, params_dict, expected_px in (
        ("qa_choice_smoothing", {"smoothing": "fine"}, 180),
        ("qa_unbounded_radius", {"radius": 64}, 64),
    ):
        window = _new_main_window(qapp, tmp_path / method_id, monkeypatch, use_gpu=False)
        try:
            window.raw_images = _make_synthetic_stack(2, h=32, w=48)
            window.image_filenames = ["near.png", "far.png"]
            window.set_alignment_method("none")
            window.set_fusion_method(method_id)
            window.set_fusion_parameters(method_id, params_dict)
            window._refresh_live_preview_availability()

            window.ui_objs["action_live_preview"].trigger()
            dlg = window._live_preview_dialog
            assert dlg is not None
            assert dlg.current_method() == method_id
            assert not dlg.generic_params_panel.isHidden()
            assert dlg.row_radius.isHidden()
            assert dlg.row_smoothing.isHidden()
            assert dlg.row_feather.isHidden()
            assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None, timeout_s=5.0)
            assert dlg._fused_pixmap.toImage().pixelColor(0, 0).red() == expected_px

            dlg.btn_apply.click()
            qapp.processEvents()
            assert window.current_fusion_method() == method_id
            for key, val in params_dict.items():
                assert window.fusion_parameters_for(method_id)[key] == val

            dlg.close()
            _wait_until(qapp, lambda: not dlg.isVisible())
        finally:
            _destroy_main_window(qapp, window)


def test_live_preview_worker_cancels_inflight_render_on_newer_request(qapp):
    from dialogs.live_preview import _LivePreviewWorker

    started = threading.Event()
    saw_cancel = threading.Event()
    release = threading.Event()
    rendered = []

    class CancellableSession:
        proxy_size = (64, 48)

        def prepare(self, **_kw):
            pass

        def render(self, req, cancel_check=None):
            if req.radius == 5:
                started.set()
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if cancel_check and cancel_check():
                        saw_cancel.set()
                        return None
                    time.sleep(0.005)
                release.set()
            rendered.append((req.radius, bool(req.draft)))
            return SimpleNamespace(
                image=np.zeros((48, 64, 3), dtype=np.uint8),
                depth_histogram=np.ones(2, dtype=np.float32) / 2,
                elapsed_ms=1.0,
                is_draft=bool(req.draft),
            )

        def close(self):
            pass

    worker = _LivePreviewWorker(lambda _sz: CancellableSession())
    frames = []
    worker.frameReady.connect(lambda *args: frames.append(args[0]))
    worker.start()
    try:
        worker.request_prepare(1, "medium")
        assert _wait_until(qapp, lambda: worker._session is not None)
        worker.request_render(1, "openfocus_b", {"radius": 5, "smoothing": 4.0, "feather": 3}, draft=True)
        assert started.wait(3.0)
        worker.request_render(2, "openfocus_b", {"radius": 18, "smoothing": 4.0, "feather": 3}, draft=True)
        assert saw_cancel.wait(3.0), "In-flight render should see cancel_check() == True"
        assert _wait_until(qapp, lambda: 2 in frames)
        assert 1 not in frames
        assert (18, True) in rendered
    finally:
        worker.stop_and_close()


def test_live_preview_worker_paused_pool_chunk_stays_cancelled_across_new_render(qapp, monkeypatch):
    from core import live_preview as lp
    from dialogs.live_preview import _LivePreviewWorker

    frames_data = [np.full((48, 64, 3), 20 + i * 20, dtype=np.uint8) for i in range(8)]
    chunk1_paused = threading.Event()
    req2_sent = threading.Event()
    chunk0_cancelled = threading.Event()
    resume_chunk1 = threading.Event()
    chunk1_resumed_cancelled = threading.Event()
    observed_after_resume = []
    orig_bgr_mean = lp._bgr_mean_gray_u8
    orig_check_cancel = lp._check_cancel
    chunk_tl = threading.local()

    def hook_bgr_mean(bgr):
        val = int(bgr[0, 0, 0])
        if not req2_sent.is_set():
            if val < 100:
                chunk_tl.is_chunk0 = True
                req2_sent.wait(3.0)
            elif not chunk1_paused.is_set():
                chunk_tl.is_chunk1 = True
                chunk1_paused.set()
                resume_chunk1.wait(5.0)
                chunk_tl.resumed = True
        return orig_bgr_mean(bgr)

    def hook_check_cancel(cancel_check):
        if getattr(chunk_tl, "is_chunk0", False) and req2_sent.is_set():
            if cancel_check and cancel_check():
                chunk0_cancelled.set()
        if getattr(chunk_tl, "resumed", False):
            chunk_tl.resumed = False
            cancelled = bool(cancel_check and cancel_check())
            observed_after_resume.append(cancelled)
            chunk1_resumed_cancelled.set()
        return orig_check_cancel(cancel_check)

    monkeypatch.setattr(lp, "_bgr_mean_gray_u8", hook_bgr_mean)
    monkeypatch.setattr(lp, "_check_cancel", hook_check_cancel)

    worker = _LivePreviewWorker(
        lambda sz: lp.LivePreviewSession(frames_data, size=sz, align_method="none", max_workers=2)
    )
    ready_ids = []
    errors = []
    worker.frameReady.connect(lambda *args: ready_ids.append(args[0]))
    worker.failed.connect(lambda _generation, message: errors.append(message))
    worker.start()
    try:
        worker.request_prepare(1, "small")
        assert _wait_until(qapp, lambda: worker._session is not None)
        worker.request_render(1, "openfocus_a", {"radius": 10}, draft=False)
        assert chunk1_paused.wait(3.0), "Chunk 1 of render 1 did not enter pause gate"

        worker.request_render(2, "openfocus_a", {"radius": 10}, draft=False)
        req2_sent.set()
        assert chunk0_cancelled.wait(3.0), "Chunk 0 did not observe cancel after render 2 requested"

        resume_chunk1.set()
        assert chunk1_resumed_cancelled.wait(3.0), "Paused chunk 1 never reached cancellation check"
        assert observed_after_resume and all(observed_after_resume)
        assert _wait_until(qapp, lambda: 2 in ready_ids)
        assert 1 not in ready_ids
        assert errors == []
    finally:
        resume_chunk1.set()
        req2_sent.set()
        worker.stop_and_close()
    assert not [t for t in threading.enumerate() if t.name.startswith("live-preview-fuse") and t.is_alive()]


def test_live_preview_worker_5_cancellations_keep_bounded_pool_cache_and_zero_threads(qapp, monkeypatch):
    from core import live_preview as lp
    from dialogs.live_preview import _LivePreviewWorker

    rng = np.random.default_rng(11)
    frames_data = [rng.integers(0, 255, size=(384, 512, 3), dtype=np.uint8) for _ in range(24)]
    budget = 32 * 1024 * 1024

    entered_build = threading.Event()
    allow_finish = threading.Event()
    orig_bgr_mean = lp._bgr_mean_gray_u8
    max_pool_threads = 0

    def _count_fuse_threads():
        return sum(1 for t in threading.enumerate() if t.name.startswith("live-preview-fuse") and t.is_alive())

    def hook_bgr_mean(bgr):
        nonlocal max_pool_threads
        max_pool_threads = max(max_pool_threads, _count_fuse_threads())
        entered_build.set()
        if not allow_finish.is_set():
            time.sleep(0.06)
        return orig_bgr_mean(bgr)

    monkeypatch.setattr(lp, "_bgr_mean_gray_u8", hook_bgr_mean)

    worker = _LivePreviewWorker(
        lambda sz: lp.LivePreviewSession(
            frames_data, size=sz, align_method="none", max_workers=2, max_cache_bytes=budget
        )
    )
    ready_ids = []
    errors = []
    worker.frameReady.connect(lambda *args: ready_ids.append(args[0]))
    worker.failed.connect(lambda _generation, message: errors.append(message))
    worker.start()
    try:
        worker.request_prepare(1, "small")
        assert _wait_until(qapp, lambda: worker._session is not None)
        for req_id in range(1, 6):
            entered_build.clear()
            worker.request_render(req_id, "openfocus_a", {"radius": 8 + req_id}, draft=False)
            assert entered_build.wait(3.0), (
                f"req_id={req_id} ready={ready_ids} errors={errors} "
                f"has_burt={worker._session._a_burt_levels is not None}"
            )
            max_pool_threads = max(max_pool_threads, _count_fuse_threads())
        allow_finish.set()
        worker.request_render(6, "openfocus_a", {"radius": 15}, draft=False)
        assert _wait_until(qapp, lambda: 6 in ready_ids, timeout_s=10.0)
        assert worker._session.approx_memory_bytes <= budget
        assert max_pool_threads <= 2
        assert all(i not in ready_ids for i in range(1, 6))
        assert errors == []
    finally:
        allow_finish.set()
        worker.stop_and_close()
    assert _count_fuse_threads() == 0


def test_live_preview_enqueue_checks_return_passes_align_params_and_footer_order(qapp):
    from dialogs.live_preview import LivePreviewDialog
    from locales import trans

    frames = _make_synthetic_stack(4)
    host = _make_mock_host(frames, with_enqueue=True)
    returned_id = [None]
    orig_enqueue = host.enqueue_render_job

    def _wrapped_enqueue(**kwargs):
        orig_enqueue(**kwargs)
        return returned_id[0]

    host.enqueue_render_job = _wrapped_enqueue
    dlg = LivePreviewDialog(
        host,
        images=frames,
        filenames=[f"f{i}.png" for i in range(4)],
        alignment_method="ecc",
        registration_params={"ecc_max_iter": 120},
        session_factory=lambda _sz: _MockLiveSession(frames),
        theme="dark",
    )
    try:
        dlg.show()
        qapp.processEvents()
        assert _wait_until(qapp, lambda: dlg._fused_pixmap is not None)

        # Footer button order: [Close] left, [Apply] [Enqueue] [Apply & Render] right
        assert dlg.btn_close.x() < dlg.btn_apply.x() < dlg.btn_apply_render.x()

        # Blocked enqueue (returns None) must NOT claim "Added to render queue"
        dlg.lbl_status.setText("")
        dlg.btn_enqueue.click()
        qapp.processEvents()
        assert host._enqueued_jobs[-1]["align_params"] == {"ecc_max_iter": 120}
        assert dlg.lbl_status.text() == ""

        # Accepted enqueue (returns job id) shows enqueued status
        returned_id[0] = "job-42"
        dlg.btn_enqueue.click()
        qapp.processEvents()
        assert dlg.lbl_status.text() == trans.t("live_preview_enqueued_status")
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()
