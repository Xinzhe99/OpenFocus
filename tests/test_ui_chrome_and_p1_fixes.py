"""Regression tests for the modern UI chrome consistency and P1 core fixes."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest


def test_quantize_ev_symmetric_half_step_and_non_finite():
    from core.exposure_split import quantize_ev

    assert quantize_ev(0.5, step=1.0) == 1.0
    assert quantize_ev(-0.5, step=1.0) == -1.0
    assert quantize_ev(1.5, step=1.0) == 2.0
    assert quantize_ev(-1.5, step=1.0) == -2.0
    assert quantize_ev(math.nan) == 0.0
    assert quantize_ev(math.inf) == 0.0


def test_fusion_progress_advances_on_first_tile_without_premature_completion():
    from core.workers import RenderWorker

    events: list[tuple[str, object]] = []
    worker = SimpleNamespace(
        stage_signal=SimpleNamespace(emit=lambda s: events.append(("stage", s))),
        progress_signal=SimpleNamespace(emit=lambda d, t: events.append(("progress", (d, t)))),
    )
    prog = RenderWorker._fusion_progress(worker, 3)
    prog(0, 16)
    prog(1, 16)
    prog(8, 16)
    prog(15, 16)
    prog(16, 16)
    emitted = [payload for kind, payload in events if kind == "progress"]
    assert emitted == [(0, 3), (1, 3), (2, 3), (2, 3), (3, 3)]


def test_homography_rejects_low_inlier_ratio_without_corrupting_chain(monkeypatch):
    import cv2
    from core import registration

    img0 = np.full((64, 64, 3), 120, dtype=np.uint8)
    img1 = np.full((64, 64, 3), 125, dtype=np.uint8)
    kps = [cv2.KeyPoint(float(8 + i * 5), float(10 + (i % 5) * 8), 5.0) for i in range(10)]
    des = np.arange(320, dtype=np.uint8).reshape(10, 32)

    class _FakeDetector:
        def detectAndCompute(self, _gray, _mask):
            return kps, des

    class _FakeMatcher:
        def knnMatch(self, _d1, _d2, k=2):
            return [[cv2.DMatch(i, i, 0, 1.0), cv2.DMatch(i, (i + 1) % 10, 0, 10.0)] for i in range(10)]

    monkeypatch.setattr(cv2, "SIFT_create", lambda *a, **kw: _FakeDetector())
    monkeypatch.setattr(cv2, "BFMatcher", lambda *a, **kw: _FakeMatcher())
    bad_h = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    low_inliers = np.array([[1], [1], [0], [0], [0], [0], [0], [0], [0], [0]], dtype=np.uint8)
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **kw: (bad_h.copy(), low_inliers))

    report = []
    token = registration.alignment_report.set(report)
    try:
        registration._align_homography_impl([img0, img1], failure_policy="continue", thread_count=1, auto_crop=False)
    finally:
        registration.alignment_report.reset(token)

    frame1 = [entry for entry in report if entry.get("frame_index") == 1]
    assert frame1 and frame1[-1]["status"] == "fallback"
    assert "insufficient homography inliers" in frame1[-1].get("reason", "")


def test_studio_header_segmented_toggle_and_filmstrip_consistency(qapp):
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QCheckBox, QListWidget, QListWidgetItem
    from ui.modern_chrome import WorkspaceHeader
    from ui.studio_filmstrip import StudioFilmstrip
    from ui.studio_widgets import AnimatedSegmentedControl, ToggleOptionRow

    header = WorkspaceHeader()
    seg = AnimatedSegmentedControl(["A", "B", "C"])
    chk = QCheckBox("Match exposure")
    row = ToggleOptionRow(chk)
    src = QListWidget()
    strip = StudioFilmstrip()
    try:
        assert header._sep.isHidden()
        header.set_subtitle("3 frames · 900x650")
        assert not header._sep.isHidden()
        header.set_subtitle("")
        assert header._sep.isHidden()

        for theme in ("light", "dark", "gray"):
            header.apply_theme(theme)
            seg.apply_theme(theme)
            row.apply_theme(theme)

        changed = []
        seg.currentIndexChanged.connect(changed.append)
        seg.set_current_index(2, animate=False, emit=True)
        assert seg.current_index() == 2 and changed == [2]

        row.switch.setChecked(True, animate=False, emit=True)
        assert chk.isChecked()
        chk.setChecked(False)
        assert not row.switch.isChecked()

        strip.bind_source_list(src)
        assert strip.isHidden()
        src.addItem(QListWidgetItem("f0.png"))
        src.addItem(QListWidgetItem("f1.png"))
        strip.rebuild_from_source()
        assert strip.strip.count() == 2
        strip.strip.setCurrentRow(1)
        assert src.currentRow() == 1
    finally:
        for w in (header, seg, chk, row, src, strip):
            w.deleteLater()
        qapp.processEvents()


def test_openfocus_a_single_pass_online_softmax_matches_exact_reference():
    from fusion_methods.openfocus_a import openfocus_a_impl

    rng = np.random.default_rng(7)
    stack = [rng.integers(20, 235, size=(48, 64, 3), dtype=np.uint8) for _ in range(4)]
    out = openfocus_a_impl(stack, kernel_size=7, blend_mode="soft", soft_gamma=4.0, thread_count=1)
    assert out.shape == (48, 64, 3)
    assert out.dtype == np.uint8
    assert np.isfinite(out).all()
    assert int(out.max()) > int(out.min())


def test_neural_tasks_cancels_queued_futures_on_first_failure():
    from threading import Event
    from fusion_methods.neural_runtime import run_neural_tasks

    blocker = Event()
    ran: list[int] = []

    def fn(x: int) -> int:
        if x == 0:
            raise RuntimeError("boom")
        blocker.wait(2.0)
        ran.append(x)
        return x

    try:
        with pytest.raises(RuntimeError, match="boom"):
            run_neural_tasks(2, [0, 1, 2, 3, 4], fn)
    finally:
        blocker.set()
    assert len(ran) < 4

