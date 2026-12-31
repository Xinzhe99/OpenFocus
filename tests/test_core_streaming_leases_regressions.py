"""Regression tests for audited core, streaming, cross-process lease, and CLI bugs."""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import _stream_batch_bridge, _stream_worker_bridge, render_process, resource_policy as rp
from core._cli.args import build_parser
from core._cli.fusion import _stream_fusion_eligible
from core._cli.inspect import _run_inspect_command
from core._cli.spec import build_video_parser
from core._cli.video import _save_stack_video
from core.algorithms import ALIGN_CROP_ALIGNMENT, resolve_registration_parameters
from core.openfocus_alignment import AlignmentPlan, AlignmentTransform, SourceFingerprint
from core.render_context import build_render_context
from core.stream_align_fuse import _auto_crop_box, stream_align_and_fuse


def _lease_probe_child(connection, cancel_event, request, budget, directory, language):
    """Spawned child target that runs HeadlessRenderJob's heavy_job and records lease counts."""
    probe_path = Path(os.environ["OPENFOCUS_TEST_LEASE_PROBE"])
    snap = rp.ResourceSnapshot(
        available_ram=16 * 1024 ** 3,
        total_ram=32 * 1024 ** 3,
        physical_cores=8,
        logical_cpus=16,
        free_vram=8 * 1024 ** 3,
        total_vram=8 * 1024 ** 3,
        device_kind="CUDA",
        physical_cores_known=True,
    )
    orig_body = render_process._ChildRenderWorker._run_admitted_body

    def _recording_body(self):
        probe_path.write_text(
            json.dumps({
                "active_jobs": rp.active_process_heavy_jobs(),
                "divisor": rp._effective_peer_divisor(),
                "cpu_cap": rp.cpu_capacity(snap, rp.PREFERENCE_BALANCED),
                "detected_ram_budget": rp._detected_ram_budget(snap),
                "vram_budget": rp.vram_budget(snap),
            }),
            encoding="utf-8",
        )
        return orig_body(self)

    render_process._ChildRenderWorker._run_admitted_body = _recording_body
    render_process._render_child(connection, cancel_event, request, budget, directory, language)


# ---------------------------------------------------------------------------
# Bug 1: Cross-process heavy_job lease must not double-count parent + render child
# ---------------------------------------------------------------------------

def test_heavy_job_acquire_lease_false_serializes_without_lease_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "data"))
    with rp.heavy_job(acquire_lease=False):
        assert rp.active_process_heavy_jobs() == 0
        assert rp._effective_peer_divisor() == 1
        lease_dir = tmp_path / "data" / "active-jobs"
        assert not lease_dir.exists() or not list(lease_dir.glob("*.lease"))


def test_render_process_worker_single_instance_gets_full_budgets_not_halved(tmp_path, monkeypatch):
    pytest.importorskip("PyQt6")
    from ui.workers.render_process import RenderProcessWorker

    data_dir = tmp_path / "data"
    probe_file = tmp_path / "lease_probe.json"
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(data_dir))
    monkeypatch.setenv("OPENFOCUS_TEST_LEASE_PROBE", str(probe_file))
    monkeypatch.setenv("OPENFOCUS_DISABLE_PERSISTENT_RENDER_WORKER", "1")
    monkeypatch.setattr(render_process, "_render_child", _lease_probe_child)

    snap = rp.ResourceSnapshot(
        available_ram=16 * 1024 ** 3,
        total_ram=32 * 1024 ** 3,
        physical_cores=8,
        logical_cpus=16,
        free_vram=8 * 1024 ** 3,
        total_vram=8 * 1024 ** 3,
        device_kind="CUDA",
        physical_cores_known=True,
    )
    with rp.heavy_job():
        solo_cpu = rp.cpu_capacity(snap, rp.PREFERENCE_BALANCED)
        solo_ram = rp._detected_ram_budget(snap)
        solo_vram = rp.vram_budget(snap)

    frames = [np.full((32, 32, 3), i * 40 + 20, dtype=np.uint8) for i in range(2)]
    worker = RenderProcessWorker(
        raw_images=frames,
        alignment=(),
        algorithm="openfocus_b",
        use_gpu=False,
        exposure_match=False,
    )
    errors = []
    finished = []
    worker.error_signal.connect(errors.append)
    worker.finished_signal.connect(lambda *a: finished.append(a))
    worker.run()

    assert not errors, f"Unexpected render error: {errors}"
    assert finished
    solo_probe = json.loads(probe_file.read_text(encoding="utf-8"))
    assert solo_probe["active_jobs"] == 1
    assert solo_probe["divisor"] == 1
    assert solo_probe["cpu_cap"] == solo_cpu
    assert solo_probe["detected_ram_budget"] == solo_ram
    assert solo_probe["vram_budget"] == solo_vram

    # With a genuine second OpenFocus process holding a lease, child still scales down by 2.
    probe_file.unlink()
    ready_file = tmp_path / "peer_ready"
    stop_file = tmp_path / "peer_stop"
    peer_code = (
        "import os, time; from pathlib import Path; "
        f"os.environ['OPENFOCUS_DATA_DIR'] = {str(data_dir)!r}; "
        "from core.resource_policy import heavy_job\n"
        "with heavy_job():\n"
        f"    Path({str(ready_file)!r}).write_text('1', encoding='utf-8')\n"
        "    deadline = time.monotonic() + 15\n"
        f"    while time.monotonic() < deadline and not Path({str(stop_file)!r}).exists():\n"
        "        time.sleep(0.05)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()
    peer = subprocess.Popen([sys.executable, "-c", peer_code], env=env)
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_file.exists():
            time.sleep(0.05)
        assert ready_file.exists()

        worker2 = RenderProcessWorker(
            raw_images=frames,
            alignment=(),
            algorithm="openfocus_b",
            use_gpu=False,
            exposure_match=False,
        )
        errors2 = []
        finished2 = []
        worker2.error_signal.connect(errors2.append)
        worker2.finished_signal.connect(lambda *a: finished2.append(a))
        worker2.run()
        assert not errors2, f"Unexpected render error with peer: {errors2}"
        assert finished2
        peer_probe = json.loads(probe_file.read_text(encoding="utf-8"))
        assert peer_probe["active_jobs"] == 2
        assert peer_probe["divisor"] == 2
        assert peer_probe["cpu_cap"] == max(1, solo_cpu // 2)
        assert peer_probe["detected_ram_budget"] == solo_ram // 2
        assert peer_probe["vram_budget"] == solo_vram // 2
    finally:
        stop_file.write_text("1", encoding="utf-8")
        peer.wait(timeout=10)


# ---------------------------------------------------------------------------
# Bug 2: CLI rendered video export with EXIF-macro watermark must not crash
# ---------------------------------------------------------------------------

def test_cli_save_stack_video_exif_macro_watermark_resolves_registration_label(tmp_path, monkeypatch):
    parser = build_parser()
    args = parser.parse_args([
        "-i", str(tmp_path),
        "--video-out", str(tmp_path / "out.mp4"),
        "--video-source", "rendered",
        "--align", "openfocus",
        "--watermark", "{method} {frame}/{frames}",
    ])
    args._video_options = SimpleNamespace()
    args._should_cancel = None
    args._progress = lambda **_kw: None

    captured = {}

    def _fake_export(frames, out_path, options, **kwargs):
        wm_ctx = kwargs["watermark_context"]
        assert callable(wm_ctx)
        meta, frame_num = wm_ctx(0)
        captured["meta"] = meta
        captured["frame_num"] = frame_num
        return SimpleNamespace(frame_count=len(frames))

    monkeypatch.setattr("core.stack_video_export.export_stack_video", _fake_export)
    frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(2)]
    _save_stack_video(args, frames, ["a.png", "b.png"])

    assert captured["frame_num"] == 1
    assert captured["meta"]["method"]
    assert captured["meta"]["frames"] == "2"


# ---------------------------------------------------------------------------
# Bug 3: CLI _stream_fusion_eligible guards + cropped render-attached depth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra,expected", [
    ({"alignment_report": "report.json"}, False),
    ({"auto_background": "auto"}, False),
    ({"depth_map": "depth.png", "method": "gfgfgf"}, False),
    ({"depth_map": "depth.png", "method": "dct"}, False),
    ({"depth_map": "depth.png", "method": "dtcwt"}, False),
    ({"video_source": "rendered", "output": "out.png"}, False),
    ({"depth_map": "depth.png", "method": "openfocus_b"}, False),
    ({"depth_map": "depth.png", "method": "openfocus_b", "_fusion_parameters": {"edge_detail": False}}, True),
    ({"depth_map": "depth.png", "method": "openfocus_c"}, True),
])
def test_cli_stream_fusion_eligible_guards(extra, expected, monkeypatch):
    monkeypatch.setattr("core.multi_focus_fusion.ensure_openfocus_gpu_available", lambda: True)
    imgs = [np.zeros((1000, 1200, 3), dtype=np.uint8) for _ in range(3)]
    reg_params = resolve_registration_parameters("openfocus")
    args = SimpleNamespace(
        method=extra.get("method", "openfocus_b"),
        cpu=False,
        _registration_parameters=reg_params,
        base_frame="none",
        tile_enabled=True,
        tile_threshold=None,
        auto_defect_repair=False,
        defect_mask_path=None,
        dust_map=None,
        _fusion_color_plan=None,
        exposure_match=True,
        output=extra.get("output", "out.png"),
        video_source=extra.get("video_source", None),
        auto_background=extra.get("auto_background", None),
        depth_map=extra.get("depth_map", None),
        alignment_report=extra.get("alignment_report", None),
        _fusion_parameters=extra.get("_fusion_parameters", None),
    )
    assert _stream_fusion_eligible(args, imgs, ("openfocus",), "asc", None, transparent=False) is expected


# ---------------------------------------------------------------------------
# Bug 3c + Bug 4: stream_align_and_fuse crops focus_callback & bridge retains rendered_depth
# ---------------------------------------------------------------------------

def _make_fake_cropped_plan(frames: list[np.ndarray]) -> tuple[AlignmentPlan, tuple[int, int, int, int]]:
    h, w = frames[0].shape[:2]
    ident = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    shifted = (6.0, 4.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
    fp0 = SourceFingerprint(tuple(frames[0].shape), np.dtype(frames[0].dtype).str, "0" * 64, digest_kind="descriptor")
    fp1 = SourceFingerprint(tuple(frames[1].shape), np.dtype(frames[1].dtype).str, "0" * 64, digest_kind="descriptor")
    t0 = AlignmentTransform(0, ident, ident, fp0, 0, 0, "")
    t1 = AlignmentTransform(1, shifted, shifted, fp1, 0, 0, "")
    plan = AlignmentPlan(
        transforms=(t0, t1),
        reference_index=0,
        processing_order=(0, 1),
        max_shift_ratio=0.1,
        estimation_bytes=1024,
        auto_crop=True,
        interpolation="lanczos",
    )
    crop_box = _auto_crop_box(plan)
    assert crop_box != (0, h, 0, w)
    return plan, crop_box


def test_stream_align_and_fuse_crops_focus_callback_to_auto_crop_box(monkeypatch):
    h, w = 64, 80
    frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(2)]
    plan, crop_box = _make_fake_cropped_plan(frames)

    monkeypatch.setattr("fusion_methods._openfocus_gpu_post.GpuPostChain", lambda: object())

    def _fake_estimate(in_frames, **kwargs):
        cb = kwargs.get("on_frame_solved")
        for tr in plan.transforms:
            if cb is not None:
                cb(tr.source_index, tr)
        return plan

    monkeypatch.setattr("core.openfocus_alignment.estimate_alignment_plan", _fake_estimate)

    raw_positions = np.arange(h * w, dtype=np.float32).reshape(h, w)
    captured = {}

    class _FakeFusion:
        exposure_match = False
        exposure_match_rgb = False
        algorithm = "openfocus_b"

        def fuse(self, in_frames, _resize, **kwargs):
            cb = kwargs.get("focus_callback")
            assert cb is not None
            cb(raw_positions, 1.0)
            return np.zeros((h, w, 3), dtype=np.uint8)

    result, out_plan = stream_align_and_fuse(
        frames,
        fusion=_FakeFusion(),
        reg_params={"auto_crop": True, "interpolation": "lanczos", "reference_frame": 1},
        exposure_match=False,
        thread_count=1,
        fusion_kwargs={"focus_callback": lambda pos, sc: captured.update(pos=pos, scale=sc)},
    )

    top, bottom, left, right = crop_box
    assert out_plan is plan
    assert result.shape == (bottom - top, right - left, 3)
    assert captured["scale"] == 1.0
    assert captured["pos"].shape == (bottom - top, right - left)
    np.testing.assert_array_equal(captured["pos"], raw_positions[top:bottom, left:right])


@pytest.mark.parametrize("method", ["openfocus_b", "openfocus_c"])
def test_stream_worker_bridge_populates_rendered_depth_for_context(method, monkeypatch):
    h, w = 64, 80
    frames = [np.full((h, w, 3), 50 + 30 * i, dtype=np.uint8) for i in range(2)]
    plan, crop_box = _make_fake_cropped_plan(frames)
    top, bottom, left, right = crop_box

    monkeypatch.setattr(_stream_worker_bridge, "check_streaming_eligibility", lambda **_kw: True)

    def _fake_stream(in_frames, *, fusion, reg_params, fusion_kwargs=None, **_kw):
        cb = (fusion_kwargs or {}).get("focus_callback")
        assert cb is not None, f"focus_callback must be wired for {method}"
        cropped_pos = np.full((bottom - top, right - left), 1.0, dtype=np.float32)
        cb(cropped_pos, 2.0)
        return np.full((bottom - top, right - left, 3), 120, dtype=np.uint8), plan

    monkeypatch.setattr(_stream_worker_bridge, "stream_align_and_fuse", _fake_stream)
    monkeypatch.setattr(_stream_worker_bridge, "log_effective_fusion", lambda *_a, **_kw: None)

    class _FakeFusion:
        descriptor = SimpleNamespace(sort_frames=True)
        sort_mode = "asc"
        prepared_cache = None
        retain_preparation = False
        fusion_details = None

        def get_info(self):
            return {"device": "GPU"}

    from core._render_runner import HeadlessRenderJob

    worker = HeadlessRenderJob(
        raw_images=frames,
        alignment=("openfocus",),
        algorithm=method,
        use_gpu=True,
        exposure_match=False,
        registration_parameters=resolve_registration_parameters("openfocus"),
    )
    worker._load_cached_alignment = lambda: None
    worker._build_fusion = lambda *_a, **_kw: _FakeFusion()

    hit = _stream_worker_bridge.try_stream_render_align_fuse(worker, manual_cleanup=False)
    assert hit is not None
    processed_images, result, device, _elapsed = hit
    assert device == "GPU"
    assert worker.rendered_depth is not None
    assert worker.rendered_depth["method"] == method
    assert worker.rendered_depth["roi_rect"] is None
    assert worker.rendered_depth["index"].shape == (bottom - top, right - left)
    assert np.allclose(worker.rendered_depth["index"], 0.5)

    ctx = build_render_context(
        processed_images,
        result,
        algorithm=method,
        alignment_options=("openfocus",),
        aligned=True,
        rendered_depth=worker.rendered_depth,
    )
    assert ctx is not None
    assert ctx.rendered_depth is not None
    assert ctx.rendered_depth.index.shape == (bottom - top, right - left)


# ---------------------------------------------------------------------------
# Bug 5: Batch streaming bridge uses tile_enabled + tile_threshold, not tiling=
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["guided_filter", "gfgfgf", "dct", "dtcwt"])
def test_batch_stream_bridge_resolves_tiling_against_threshold(method, monkeypatch):
    monkeypatch.setattr("core.multi_focus_fusion.ensure_openfocus_gpu_available", lambda: True)
    seen = {}

    def _fake_stream(frames, *, fusion, reg_params, **_kw):
        seen["called"] = True
        return np.zeros_like(frames[0]), None

    monkeypatch.setattr(_stream_batch_bridge, "stream_align_and_fuse", _fake_stream)

    worker = SimpleNamespace(
        use_gpu=True,
        exposure_match=False,
        exposure_match_rgb=False,
        exposure_reference_index=None,
        registration_parameters=resolve_registration_parameters("openfocus"),
        thread_count=1,
        is_cancelled=False,
        _resolve_tile_kwargs=lambda _m: {"tile_enabled": True, "tile_threshold": 4096},
        _build_fusion=lambda *_a, **_kw: object(),
        _log_batch_fusion=lambda *_a, **_kw: None,
    )

    # 1200x1000 is >= 1MP and well below tile_threshold=4096 -> must take streaming path.
    small_frames = [np.zeros((1000, 1200, 3), dtype=np.uint8) for _ in range(2)]
    out = _stream_batch_bridge.try_stream_batch_align_fuse(
        worker, small_frames, method, settings={}, runtime={}, steps=("openfocus",),
    )
    assert out is not None and seen.get("called") is True

    # With tile_threshold=512 (smaller than 1200), streaming must be skipped.
    seen.clear()
    worker._resolve_tile_kwargs = lambda _m: {"tile_enabled": True, "tile_threshold": 512}
    out_tiled = _stream_batch_bridge.try_stream_batch_align_fuse(
        worker, small_frames, method, settings={}, runtime={}, steps=("openfocus",),
    )
    assert out_tiled is None and not seen


# ---------------------------------------------------------------------------
# Bug 6: RenderManager.start_align_crop_stack must respect busy guards and never cancel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("busy_state", [
    "active_worker",
    "compare_mode",
    "substack_mode",
    "pending_storage",
    "render_pending",
    "load_worker",
])
def test_start_align_crop_stack_refuses_while_busy_without_cancelling(busy_state, monkeypatch):
    from controllers.render_manager import RenderManager

    manager = RenderManager.__new__(RenderManager)
    manager._closing = False
    manager._render_pending = busy_state == "render_pending"
    manager._pending_storage = object() if busy_state == "pending_storage" else None
    manager._compare_mode = busy_state == "compare_mode"
    manager._substack_mode = busy_state == "substack_mode"
    manager._render_after_load = None
    manager.context_worker = None
    manager._render_active = busy_state == "active_worker"
    manager.worker = SimpleNamespace(isRunning=lambda: busy_state == "active_worker") if busy_state == "active_worker" else None
    manager._start_status = None
    manager.window = SimpleNamespace(
        _shutting_down=False,
        source_manager=SimpleNamespace(_load_worker=object() if busy_state == "load_worker" else None),
        _roi_align_restore=None,
        _roi_restore_waiting=None,
        effective_stack=lambda: ([], [], []),
    )

    cancel_calls = []
    launch_calls = []
    manager._begin_worker_cancel = lambda *a, **kw: cancel_calls.append((a, kw))
    monkeypatch.setattr(
        "controllers.render_manager._run_align_crop_render_impl",
        lambda *a, **kw: launch_calls.append((a, kw)),
    )

    status = manager.start_align_crop_stack()
    assert status == "busy"
    assert not cancel_calls, "start_align_crop_stack must not cancel an active render"
    assert not launch_calls, "start_align_crop_stack must not launch while pipeline is busy"


# ---------------------------------------------------------------------------
# Bug 7: openfocus inspect suggests valid `openfocus video` command for mixed sizes
# ---------------------------------------------------------------------------

def test_cli_inspect_mixed_size_suggests_valid_video_command(tmp_path, monkeypatch):
    stack_dir = tmp_path / "mixed_stack"
    stack_dir.mkdir()
    cv2.imwrite(str(stack_dir / "f1.png"), np.zeros((64, 80, 3), dtype=np.uint8))
    cv2.imwrite(str(stack_dir / "f2.png"), np.zeros((72, 90, 3), dtype=np.uint8))

    lines = []
    monkeypatch.setattr("core.cli._say", lambda msg, **_kw: lines.append(str(msg)))
    rc = _run_inspect_command([str(stack_dir)])
    assert rc == 0

    suggested = [line.split("Suggested:", 1)[1].strip() for line in lines if line.startswith("Suggested:")]
    assert len(suggested) == 1
    cmd = suggested[0]
    assert cmd.startswith("openfocus video ")
    assert f"-a {ALIGN_CROP_ALIGNMENT}" in cmd
    assert "openfocus fuse " not in cmd

    # Verify the suggested `openfocus video` arguments actually parse cleanly.
    tokens = shlex.split(cmd, posix=True)
    assert tokens[:2] == ["openfocus", "video"]
    parsed = build_video_parser().parse_args(tokens[2:])
    assert parsed.align == ALIGN_CROP_ALIGNMENT
    assert parsed.video_source == "rendered"
