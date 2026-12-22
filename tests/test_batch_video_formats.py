"""Comprehensive tests for MKV and wide video format support across OpenFocus."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from constants import VIDEO_EXTS
from core.image_loader import ImageStackLoader
from core.video_import import (
    SUPPORTED_VIDEO_FORMATS,
    _decode_video_file,
    _extract_thumbnail_frame,
    _probe_video_child,
    expand_batch_video_folders,
    extract_video_thumbnail,
    folder_video_files,
    is_video_file,
    load_video,
    probe_video_dimensions,
    probe_video_metadata,
    video_extension_globs,
    video_file_dialog_filter,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED_VIDEO_EXTS = frozenset({
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v",
    ".mts", ".m2ts", ".ts", ".flv", ".wmv", ".mpg", ".mpeg",
    ".3gp", ".ogv", ".mxf", ".vob", ".asf",
})


def _make_video(path: Path, *, fourcc: str = "MJPG", frames: int = 4, size=(96, 64), seed: int = 0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 10.0, size)
    assert writer.isOpened(), f"could not create {path} with {fourcc}"
    try:
        w, h = size
        for idx in range(frames):
            img = np.full((h, w, 3), (35 + seed * 30 + idx * 15) % 255, dtype=np.uint8)
            cv2.circle(img, (w // 2, h // 2), 8 + idx * 4, (220, 160, 60), -1)
            cv2.rectangle(img, (6, 6), (w - 6, h - 6), (40, 200, 120), 2)
            writer.write(img)
    finally:
        writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def test_video_extensions_ssot_consistency(tmp_path):
    from utils import feature_telemetry

    assert VIDEO_EXTS == EXPECTED_VIDEO_EXTS
    assert SUPPORTED_VIDEO_FORMATS == VIDEO_EXTS
    assert frozenset(ImageStackLoader.SUPPORTED_VIDEO_FORMATS) == VIDEO_EXTS
    assert feature_telemetry._VIDEO_EXTS == VIDEO_EXTS

    globs = video_extension_globs()
    assert len(globs) == len(VIDEO_EXTS)
    flt = video_file_dialog_filter("Video Files", "All Files")
    assert flt.startswith("Video Files (") and flt.endswith(");;All Files (*)")
    loader = ImageStackLoader()

    for ext in sorted(VIDEO_EXTS):
        assert f"*{ext}" in globs
        assert f"*{ext}" in flt
        lower_path = f"sample{ext}"
        upper_path = f"SAMPLE{ext.upper()}"
        assert is_video_file(lower_path)
        assert is_video_file(upper_path)
        assert loader.is_video_file(lower_path)
        assert loader.is_video_file(upper_path)

    for non_video in ("frame.png", "frame.JPG", "stack.tif", "notes.txt", "proj.ofproj", "noext"):
        assert not is_video_file(non_video)
        assert not loader.is_video_file(non_video)

    try:
        from ui.app import PlatformFileHandler
        from dialogs.batch import _is_batch_source
    except ImportError:
        return

    for ext in (".mkv", ".MKV", ".webm", ".m4v", ".mts", ".m2ts", ".ts", ".mxf", ".ogv", ".vob", ".asf"):
        sample = tmp_path / f"clip{ext}"
        sample.write_bytes(b"0")
        assert PlatformFileHandler.is_video(str(sample))
        assert _is_batch_source(str(sample))


@pytest.mark.parametrize("ext,fourcc", [
    (".mkv", "MJPG"),
    (".mkv", "XVID"),
    (".webm", "VP80"),
    (".m4v", "mp4v"),
    (".mov", "mp4v"),
    (".avi", "MJPG"),
    (".mp4", "mp4v"),
    (".ts", "mp4v"),
    (".flv", "FLV1"),
    (".wmv", "WMV2"),
    (".mpg", "MPEG"),
])
def test_real_video_containers_decode_thumbnail_and_probe(tmp_path, ext, fourcc):
    video = _make_video(tmp_path / f"sample_{fourcc}{ext}", fourcc=fourcc, frames=4, size=(96, 64), seed=2)

    meta = probe_video_metadata(str(video), min_count_probe=2)
    assert meta["width"] == 96 and meta["height"] == 64 and meta["channels"] == 3
    assert meta["frame_count"] == 4

    dims = probe_video_dimensions(str(video), lambda: False)
    assert dims == (96, 64)

    thumb = extract_video_thumbnail(str(video), 1.0, lambda: False, max_edge=60)
    assert thumb is not None and max(thumb.shape[:2]) == 60

    ok, msg, frames = load_video(str(video), 1.0, lambda: False)
    try:
        assert ok, msg
        assert len(frames) == 4
        assert frames[0].shape == (64, 96, 3)
    finally:
        frames.clear()


@pytest.mark.parametrize("bad_count", [0.0, -1.0, float("nan"), float("inf"), 1e12, -9223372036854775808.0])
def test_mkv_unknown_and_bogus_metadata_streams_until_eof(tmp_path, monkeypatch, bad_count):
    fake_mkv = tmp_path / "stream.mkv"
    fake_mkv.write_bytes(b"matroska")
    synthetic = [np.full((24, 32, 3), 40 + i * 30, dtype=np.uint8) for i in range(4)]

    class _FakeCap:
        def __init__(self, _path, *_args):
            self._idx = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return bad_count
            if prop == cv2.CAP_PROP_FPS:
                return float("nan")
            if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT):
                return 0.0
            return 0.0

        def read(self):
            if self._idx < len(synthetic):
                frame = synthetic[self._idx]
                self._idx += 1
                return True, frame.copy()
            return False, None

        def grab(self):
            if self._idx < len(synthetic):
                self._idx += 1
                return True
            return False

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)

    progress_events = []
    pixels = tmp_path / "pixels.bin"
    ok, msg, layouts = _decode_video_file(str(fake_mkv), 1.0, pixels, on_progress=lambda d, t: progress_events.append((d, t)))
    assert ok, msg
    assert len(layouts) == 4
    assert progress_events[0] == (0, 0)
    assert progress_events[-1] == (4, 4)

    meta = probe_video_metadata(str(fake_mkv), min_count_probe=2)
    assert meta["width"] == 32 and meta["height"] == 24
    assert meta["frame_count"] == 4 and meta["frame_count_exact"] is True
    assert meta["fps"] is None

    dims = [0, 0]
    _probe_video_child(str(fake_mkv), dims)
    assert dims == [32, 24]

    loader = ImageStackLoader()
    ok_l, msg_l, loaded, names = loader.load_from_video(str(fake_mkv))
    try:
        assert ok_l, msg_l
        assert len(loaded) == 4 and len(names) == 4
    finally:
        loaded.clear()


def test_mkv_ffmpeg_backend_fallback_when_default_backend_fails(tmp_path, monkeypatch):
    fake_mkv = tmp_path / "fallback.mkv"
    fake_mkv.write_bytes(b"matroska")
    synthetic = [np.full((24, 32, 3), 50 + i * 25, dtype=np.uint8) for i in range(3)]
    calls = []

    class _FallbackCap:
        def __init__(self, path, backend=None):
            calls.append(backend)
            self._is_ffmpeg = backend == getattr(cv2, "CAP_FFMPEG", object())
            self._idx = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 3.0 if self._is_ffmpeg else 0.0
            return 0.0

        def read(self):
            if not self._is_ffmpeg:
                return False, None
            if self._idx < len(synthetic):
                frame = synthetic[self._idx]
                self._idx += 1
                return True, frame.copy()
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", _FallbackCap)

    ok, msg, layouts = _decode_video_file(str(fake_mkv), 1.0, tmp_path / "fb.bin")
    assert ok, msg
    assert len(layouts) == 3
    assert None in calls and cv2.CAP_FFMPEG in calls

    thumb = _extract_thumbnail_frame(str(fake_mkv), 1.0, max_edge=60)
    assert thumb is not None and thumb.shape == (24, 32, 3)

    meta = probe_video_metadata(str(fake_mkv), min_count_probe=2)
    assert meta["frame_count"] == 3 and meta["width"] == 32 and meta["height"] == 24


def test_expand_batch_video_folders_handles_direct_nested_image_and_empty_dirs(tmp_path):
    # 1. Folder containing direct MKV & WebM videos -> expanded in natural order.
    vid_dir = tmp_path / "videos"
    vid_dir.mkdir()
    v10 = vid_dir / "clip10.mkv"
    v2 = vid_dir / "clip2.WEBM"
    v10.write_bytes(b"v")
    v2.write_bytes(b"v")
    (vid_dir / ".hidden.mkv").write_bytes(b"h")
    assert [os.path.basename(p) for _, p in folder_video_files(str(vid_dir))] == ["clip2.WEBM", "clip10.mkv"]
    assert expand_batch_video_folders([str(vid_dir)]) == [os.path.normpath(str(v2)), os.path.normpath(str(v10))]

    # 2. Parent folder with video-only subfolders -> expanded to contained video files.
    parent = tmp_path / "parent_vids"
    (parent / "sub2").mkdir(parents=True)
    (parent / "sub10").mkdir(parents=True)
    sv2 = parent / "sub2" / "focus.mkv"
    sv10 = parent / "sub10" / "focus.m4v"
    sv2.write_bytes(b"v")
    sv10.write_bytes(b"v")
    assert expand_batch_video_folders([str(parent)]) == [os.path.normpath(str(sv2)), os.path.normpath(str(sv10))]

    # 3. Image folder (even with a sidecar video) stays an image folder.
    img_dir = tmp_path / "img_stack"
    img_dir.mkdir()
    assert cv2.imwrite(str(img_dir / "001.png"), np.zeros((16, 16, 3), np.uint8))
    (img_dir / "extra.mkv").write_bytes(b"v")
    assert expand_batch_video_folders([str(img_dir)]) == [str(img_dir)]

    # 4. Empty directory remains unchanged for standard diagnostics.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert expand_batch_video_folders([str(empty_dir)]) == [str(empty_dir)]


def test_batch_dialog_add_videos_filter_and_folder_discovery(qapp, tmp_path, monkeypatch):
    from dialogs.batch import BatchProcessingDialog
    from tests.test_batch_drag_drop import _drop_on, _wait_import
    from ui.file_dialogs import FileDialog

    vid_dir = tmp_path / "mkv_batch"
    vid_dir.mkdir()
    mkv1 = _make_video(vid_dir / "specimen_a.mkv", fourcc="MJPG", frames=3, seed=1)
    mkv2 = _make_video(vid_dir / "specimen_b.mkv", fourcc="XVID", frames=3, seed=2)
    single_webm = _make_video(tmp_path / "direct.webm", fourcc="VP80", frames=3, seed=3)

    captured_filters = []
    monkeypatch.setattr(
        FileDialog, "getOpenFileNames",
        classmethod(lambda cls, parent, caption, directory, flt, *a, **k: (captured_filters.append(flt) or [str(single_webm)], flt)),
    )

    dialog = BatchProcessingDialog(None)
    try:
        dialog.add_videos()
        assert captured_filters
        for ext in ("*.mkv", "*.webm", "*.m4v", "*.mts", "*.m2ts", "*.ts", "*.mxf", "*.mp4", "*.mov", "*.avi"):
            assert ext in captured_filters[0]
        assert dialog.folder_paths == [os.path.normpath(str(single_webm))]

        # Dropping a folder of .mkv files expands into the individual .mkv video stacks.
        enter_ev, _drop_ev = _drop_on(dialog, [str(vid_dir)], qapp)
        assert enter_ev.isAccepted()
        assert dialog.folder_paths == [
            os.path.normpath(str(single_webm)),
            os.path.normpath(str(mkv1)),
            os.path.normpath(str(mkv2)),
        ]
        _wait_import(dialog, qapp, timeout_ms=15000)
        for row in range(3):
            assert not dialog.folder_list.item(row).icon().isNull()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_batch_worker_mkv_folder_templates_corrupt_cancel_and_scratch_cleanup(tmp_path, qapp, monkeypatch):
    from core import frame_storage
    from ui.workers import BatchWorker

    scratch_root = tmp_path / "scratch"
    scratch_root.mkdir()
    monkeypatch.setattr(frame_storage, "storage_directory", lambda: scratch_root)

    vid_dir = tmp_path / "mkv_dir"
    vid_dir.mkdir()
    _make_video(vid_dir / "beetle.mkv", fourcc="MJPG", frames=4, seed=1)
    _make_video(vid_dir / "ant.webm", fourcc="VP80", frames=4, seed=2)
    corrupt_mkv = tmp_path / "corrupt.mkv"
    corrupt_mkv.write_bytes(b"not-a-valid-matroska-stream")

    out_dir = tmp_path / "fused_out"
    out_dir.mkdir()
    worker = BatchWorker(
        [str(vid_dir), str(corrupt_mkv)],
        "custom",
        str(out_dir),
        {
            "reg_methods": ["ecc"],
            "fusion_method": "openfocus_b",
            "format": "png",
            "load_scale_factor": 1.0,
            "output_filename_template": "[FOLDER]_[METHOD]",
        },
        thread_count=1,
        use_gpu=False,
        exposure_match=False,
    )
    results, errors = [], []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()

    assert not errors, errors
    summary = results[0]
    assert summary["counts"]["success"] == 2
    assert summary["counts"]["failed"] == 1
    assert any("corrupt" in item for item in summary["failed"])
    written_names = sorted(p.name for p in out_dir.glob("*.png"))
    assert len(written_names) == 2
    assert any(name.startswith("ant_") for name in written_names), written_names
    assert any(name.startswith("beetle_") for name in written_names), written_names
    # Extracted video frame scratch directories must be cleaned up.
    assert list(scratch_root.glob("openfocus-video-*")) == []

    # Cancelled batch aborts cleanly with no leftover scratch.
    cancelled_worker = BatchWorker(
        [str(vid_dir)],
        "custom",
        str(out_dir),
        {"reg_methods": [], "fusion_method": "openfocus_b", "format": "png", "load_scale_factor": 1.0},
        thread_count=1,
        use_gpu=False,
        exposure_match=False,
    )
    cancelled_worker.cancel()
    cancel_results = []
    cancelled_worker.finished.connect(cancel_results.append)
    cancelled_worker.run()
    assert cancel_results[0]["cancelled"] is True
    assert list(scratch_root.glob("openfocus-video-*")) == []


def test_cli_batch_fuse_and_inspect_mkv_and_mpg(tmp_path):
    vid_dir = tmp_path / "cli_videos"
    vid_dir.mkdir()
    mkv = _make_video(vid_dir / "coral.mkv", fourcc="MJPG", frames=4, seed=1)
    mpg = _make_video(vid_dir / "leaf.mpg", fourcc="MPEG", frames=4, seed=2)
    out_dir = tmp_path / "cli_batch_out"

    # 1. CLI batch --dry-run on folder containing .mkv + .mpg (where .mpg header reports 1 frame!).
    dry = subprocess.run(
        [sys.executable, os.path.join(ROOT, "main.py"),
         "batch", str(vid_dir), "--output-dir", str(out_dir),
         "--method", "openfocus_b", "--cpu", "--threads", "1", "--dry-run"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert dry.returncode == 0, dry.stderr
    assert dry.stdout.count("frames=4") == 2, dry.stdout

    # 2. CLI batch execution on folder of videos.
    run = subprocess.run(
        [sys.executable, os.path.join(ROOT, "main.py"),
         "batch", str(vid_dir), "--output-dir", str(out_dir),
         "--method", "openfocus_b", "--align", "none", "--cpu", "--threads", "1"],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert run.returncode == 0, run.stderr
    assert (out_dir / "coral.png").is_file()
    assert (out_dir / "leaf.png").is_file()

    # 3. CLI fuse on single .mkv.
    fused_single = tmp_path / "single_mkv.png"
    fuse_proc = subprocess.run(
        [sys.executable, os.path.join(ROOT, "main.py"),
         "fuse", str(mkv), "-o", str(fused_single),
         "--method", "openfocus_b", "--align", "none", "--cpu", "--threads", "1"],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert fuse_proc.returncode == 0, fuse_proc.stderr
    assert fused_single.is_file()

    # 4. CLI inspect --json on .mkv and .mpg.
    for target in (mkv, mpg):
        insp = subprocess.run(
            [sys.executable, os.path.join(ROOT, "main.py"), "inspect", str(target), "--json"],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert insp.returncode == 0, insp.stderr
        payload = json.loads(insp.stdout)
        assert payload["ok"] is True
        assert payload["input_kind"] == "video"
        assert payload["width"] == 96 and payload["height"] == 64
        assert payload["frame_count"] == 4


def test_watch_folder_discovers_and_renders_mkv_videos(qapp, tmp_path):
    from core.watch_folder import WatchFolderConfig, _default_render_stack
    from ui.watch_folder_engine import FolderMonitorEngine

    watch_dir = tmp_path / "watch"
    watch_dir.mkdir()
    out_dir = tmp_path / "watch_out"
    out_dir.mkdir()

    root_mkv = _make_video(watch_dir / "beetle.mkv", fourcc="MJPG", frames=4, seed=1)
    sub_dir = watch_dir / "specimen_sub"
    sub_dir.mkdir()
    _make_video(sub_dir / "sweep.mkv", fourcc="XVID", frames=4, seed=2)

    now = [100.0]
    rendered = []

    def fake_render(candidate, config, should_cancel):
        rendered.append(candidate)
        return os.path.join(config.output_dir, f"{candidate.name}.png")

    engine = FolderMonitorEngine(render_fn=fake_render, clock=lambda: now[0])
    cfg = WatchFolderConfig(
        watch_dir=str(watch_dir),
        output_dir=str(out_dir),
        fusion_method="openfocus_b",
        alignment_method="none",
        output_format="png",
        settle_seconds=2.0,
        thread_count=1,
        use_gpu=False,
        exposure_match=False,
        filename_template="[FOLDER]_[METHOD]",
    )
    try:
        engine.start(cfg)
        assert engine.scan_once(now=100.0) == []
        now[0] = 103.0
        enqueued = engine.scan_once(now=103.0)
        names = sorted(c.name for c in enqueued)
        assert names == ["beetle", "specimen_sub"]
        by_name = {c.name: c for c in enqueued}
        assert by_name["beetle"].file_paths == (str(root_mkv),)

        # Exercise the real _default_render_stack on both video candidates.
        for cand in enqueued:
            product = _default_render_stack(cand, cfg, lambda: False)
            assert isinstance(product, str) and os.path.isfile(product)
            assert os.path.basename(product).startswith(f"{cand.name}_")
            img = cv2.imread(product, cv2.IMREAD_UNCHANGED)
            assert img is not None and img.shape == (64, 96, 3)

        # DNG export is rejected cleanly for video candidates.
        dng_cfg = WatchFolderConfig(
            watch_dir=str(watch_dir), output_dir=str(out_dir),
            fusion_method="openfocus_b", alignment_method="none", output_format="dng",
        )
        with pytest.raises(ValueError, match="Linear DNG"):
            _default_render_stack(by_name["beetle"], dng_cfg, lambda: False)
    finally:
        engine.shutdown()
