"""Tests for Interactive HTML5 Focus-Stack Export, Stereoscopic 3D / Turntable Video Export,
and the Upgraded Multi-Light / Multi-Mode 3D Depth Surface Viewer.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from core import html_animation_export as exporter
from core.html_animation_export import (
    HtmlAnimationExportCancelled,
    HtmlAnimationOptions,
    build_html_animation,
    export_html_animation,
)
from core.stereo_3d_export import (
    LightingSettings,
    RENDER_MODES,
    Stereo3DExportCancelled,
    TurntableOptions,
    export_turntable_video,
    render_anaglyph,
    render_heightfield,
    render_stereo_pair,
    synthesize_stereo_views,
    turntable_camera_angles,
)
from tests._support import wait_until


def _extract_html_data(html_doc: str) -> dict:
    match = re.search(r"var DATA = (\{.*?\});", html_doc)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</"))


def _assert_offline_and_valid_js(html_doc: str, tmp_path, filename: str) -> None:
    lower = html_doc.lower()
    assert "http://" not in lower and "https://" not in lower
    match = re.search(r"<script>\s*(.*?)\s*</script>", html_doc, re.S)
    assert match is not None
    node_exe = shutil.which("node")
    if node_exe is not None:
        js_path = tmp_path / filename
        js_path.write_text(match.group(1), encoding="utf-8")
        proc = subprocess.run([node_exe, "--check", str(js_path)], capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr


def _read_video_frames(path: str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    try:
        assert cap.isOpened()
        frames = []
        while (result := cap.read())[0]:
            frames.append(result[1])
        return frames
    finally:
        cap.release()


def _mouse_event(etype, pos, btn, btns, mod=None):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QMouseEvent
    return QMouseEvent(etype, pos, btn, btns, Qt.KeyboardModifier.NoModifier if mod is None else mod)


@pytest.fixture
def restore_theme():
    from ui.styles import CURRENT_THEME, set_current_theme
    prev = CURRENT_THEME
    yield
    set_current_theme(prev)


def _synthetic_stack(n: int = 5, h: int = 96, w: int = 128) -> list[np.ndarray]:
    frames = []
    yy, xx = np.indices((h, w))
    for i in range(n):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[..., 0] = (30 + i * 40) % 255
        img[..., 1] = ((xx * 2 + i * 25) % 255).astype(np.uint8)
        img[..., 2] = ((yy * 2 + i * 35) % 255).astype(np.uint8)
        cv2.circle(img, (20 + i * 20, h // 2), 14, (240, 220, 40), -1)
        frames.append(img)
    return frames


def _synthetic_surface(h: int = 96, w: int = 128):
    yy, xx = np.linspace(-1.0, 1.0, h, dtype=np.float32), np.linspace(-1.0, 1.0, w, dtype=np.float32)
    gx, gy = np.meshgrid(xx, yy)
    dome = np.exp(-(gx * gx + gy * gy) * 2.5).astype(np.float32)
    ridge = 0.25 * np.sin(gx * 4.0) * np.cos(gy * 3.0)
    height = np.clip(0.15 + 0.75 * dome + ridge, 0.0, 1.0).astype(np.float32)
    texture = np.zeros((h, w, 3), dtype=np.uint8)
    texture[..., 2] = np.clip(height * 230 + 20, 0, 255).astype(np.uint8)
    texture[..., 1] = np.clip((gx + 1.0) * 110 + 20, 0, 255).astype(np.uint8)
    texture[..., 0] = np.clip((1.0 - gy) * 100 + 30, 0, 255).astype(np.uint8)
    return height, texture


# ---------------------------------------------------------------------------
# 1. Interactive Single-File HTML5 Focus-Stack Animation Export
# ---------------------------------------------------------------------------

def test_html_animation_export_self_contained_structure_and_frames(tmp_path):
    frames = _synthetic_stack(n=6, h=120, w=200)
    labels = [f"Slice_{i:02d}.tif" for i in range(len(frames))]
    out_file = tmp_path / "focus_stack_viewer.html"
    opts = HtmlAnimationOptions(
        max_width=160,
        quality=85,
        image_format="webp",
        fps=12,
        ping_pong=True,
        include_fused_frame=False,
        title="Specimen Focus Stack",
        show_footer=True,
    )

    written = export_html_animation(str(out_file), frames, labels=labels, options=opts)
    assert written == str(out_file)
    assert out_file.exists() and out_file.stat().st_size > 1000

    html_text = out_file.read_text(encoding="utf-8")
    assert html_text.startswith("<!DOCTYPE html>")
    assert "<html" in html_text and "</html>" in html_text
    assert "<style>" in html_text and "<script>" in html_text
    assert "Specimen Focus Stack" in html_text
    assert "OpenFocus Interactive Focus Stack" in html_text

    # Zero external CDN or network URLs anywhere in the generated file
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()

    # Embedded base64 frames count matches stack length
    data_uris = re.findall(r"data:image/(?:webp|jpeg);base64,[A-Za-z0-9+/=]+", html_text)
    assert len(data_uris) == len(frames)

    # Verify decoded dimensions respect max_width=160
    b64_payload = data_uris[0].split(",", 1)[1]
    decoded = Image.open(io.BytesIO(base64.b64decode(b64_payload)))
    assert decoded.width == 160
    assert decoded.height == 96

    # Interactive JS controls present
    for token in (
        'id="scrubber"',
        'id="btnPlay"',
        'id="btnMode"',
        'id="fpsSelect"',
        'id="frameBadge"',
        "pointerdown",
        "touchstart",
        "ArrowLeft",
        "ArrowRight",
        "Space",
    ):
        assert token in html_text, f"missing interactive control token: {token}"


def test_html_animation_export_jpeg_and_fused_comparison(tmp_path):
    frames = _synthetic_stack(n=4, h=80, w=100)
    # Include a 16-bit fused frame to verify 16-bit display conversion
    fused_16 = (frames[0].astype(np.uint16) * 257)
    opts = HtmlAnimationOptions(
        max_width=800,
        quality=90,
        image_format="jpeg",
        include_fused_frame=True,
    )
    html_text = build_html_animation(frames, fused_image=fused_16, options=opts)
    data_uris = re.findall(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", html_text)
    # 4 stack frames + 1 fused result frame
    assert len(data_uris) == 5
    assert 'id="btnFused"' in html_text
    assert "http://" not in html_text.lower()
    assert "https://" not in html_text.lower()


def test_html_animation_export_cancellation():
    frames = _synthetic_stack(n=4, h=48, w=64)
    seen = []

    def cancel_after_one():
        return len(seen) >= 1

    with pytest.raises(HtmlAnimationExportCancelled):
        build_html_animation(
            frames,
            progress_callback=lambda i, n: seen.append((i, n)),
            should_cancel=cancel_after_one,
        )


def test_html_animation_selected_planes_match_payload_and_size(tmp_path):
    from core.html_animation_export import encode_frame_data_uri, estimate_html_animation_size

    frames = _synthetic_stack(n=6)
    labels = ["First", "Deuxième", "</script>", ""]
    opts = HtmlAnimationOptions(max_width=80, image_format="jpeg", quality=77, fps=19,
                                frame_range=(1, 5), title="Vue rapprochée", language="fr",
                                include_fused_frame=True)
    steps = []
    path = tmp_path / "range.html"
    export_html_animation(path, frames, labels=labels, fused_image=frames[0], options=opts,
                          progress_callback=lambda i, n: steps.append((i, n)))
    html = path.read_text("utf-8")
    payload = _extract_html_data(html)
    assert [frame["label"] for frame in payload["frames"]] == ["Deuxième", "</script>", "Plane 4", "Plane 5"]
    expected_uris = [encode_frame_data_uri(frame, max_width=80, quality=77, image_format="jpeg")[0]
                     for frame in frames[1:5]]
    assert [frame["src"] for frame in payload["frames"]] == expected_uris
    assert payload["fused"]["src"] not in expected_uris
    assert payload["fps"] == 19
    assert re.search(r'id="scrubber"[^>]+min="0" max="3"[^>]+aria-label="Curseur du plan de mise au point"', html)
    assert steps == [(i, 5) for i in range(1, 6)]
    assert estimate_html_animation_size(frames, labels=labels, fused_image=frames[0], options=opts) == path.stat().st_size


def test_html_animation_long_size_sample_is_bounded(tmp_path, monkeypatch):
    frames = _synthetic_stack(n=93, h=120, w=180)
    options = HtmlAnimationOptions(frame_range=(5, 89), quality=91)
    path = tmp_path / "long.html"
    export_html_animation(path, frames, options=options, max_workers=2)

    encode_frame = exporter._encode_frame
    sampled = []

    def track(frame, *args):
        sampled.append(frame)
        return encode_frame(frame, *args)

    monkeypatch.setattr(exporter, "_encode_frame", track)
    estimate = exporter.estimate_html_animation_size(frames, options=options)
    actual = path.stat().st_size
    assert abs(estimate - actual) <= actual * 0.30
    assert 1 < len(sampled) <= 13
    assert all(any(frame is selected for selected in frames[5:89]) for frame in sampled)


def test_html_animation_cancelled_range_preserves_destination(tmp_path):
    path = tmp_path / "existing.html"
    path.write_text("existing viewer", encoding="utf-8")
    steps = []
    with pytest.raises(HtmlAnimationExportCancelled):
        export_html_animation(path, _synthetic_stack(n=6), options=HtmlAnimationOptions(frame_range=(2, 5)),
                              progress_callback=lambda i, n: steps.append((i, n)),
                              should_cancel=lambda: bool(steps), max_workers=1)
    assert steps == [(1, 3)]
    assert path.read_text("utf-8") == "existing viewer"
    assert set(tmp_path.iterdir()) == {path}


def test_html_animation_dialog_range_and_accepted_settings(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from dialogs import html_animation

    settings_path = str(tmp_path / "viewer.ini")

    def open_settings():
        return QSettings(settings_path, QSettings.Format.IniFormat)

    monkeypatch.setattr(html_animation, "get_settings", open_settings)
    frames = _synthetic_stack(n=6)
    sources = {"registered": (frames[:4], (), None), "input": (frames, (), None)}
    dlg = html_animation.HtmlAnimationDialog(sources=sources)
    defaults = dlg.options()
    assert (defaults.max_width, defaults.quality, defaults.fps, defaults.frame_range) == (1280, 85, 10, (0, 4))
    dlg.first_frame.setValue(2)
    dlg.last_frame.setValue(3)
    assert dlg.options().frame_range == (1, 3)
    dlg.source_combo.setCurrentIndex(dlg.source_combo.findData("input"))
    assert dlg.options().frame_range == (0, 6)
    dlg.last_frame.setValue(2)
    dlg.first_frame.setValue(5)
    assert dlg.options().frame_range == (4, 5)
    dlg.width_combo.setCurrentIndex(dlg.width_combo.findData(0))
    dlg.quality_slider.setValue(92)
    dlg.fps_spin.setValue(24)
    dlg.accept()

    reopened = html_animation.HtmlAnimationDialog(sources=sources)
    saved = reopened.options()
    assert (saved.max_width, saved.quality, saved.fps, saved.frame_range) == (0, 92, 24, (0, 4))
    reopened.fps_spin.setValue(14)
    reopened.reject()
    assert open_settings().value("html_animation/fps", type=int) == 24


def test_html_animation_dialog_discards_obsolete_estimates(qapp, monkeypatch):
    from threading import Event

    from PyQt6.QtCore import QLocale
    from dialogs import html_animation
    from locales import trans

    started, release = Event(), Event()
    cancelled = []

    def estimate(_frames, *, options, should_cancel, **_):
        if options.frame_range == (0, 4):
            cancelled.append(should_cancel)
            started.set()
            assert release.wait(2)
        return 4200 if options.frame_range == (0, 4) else 8200

    monkeypatch.setattr(html_animation, "estimate_html_animation_size", estimate)
    dlg = html_animation.HtmlAnimationDialog(sources={"input": (_synthetic_stack(n=4), (), None)})
    dlg.show()
    try:
        for close in (False, True):
            started.clear()
            release.clear()
            dlg.last_frame.setValue(4)
            wait_until(started.is_set, qapp=qapp)
            obsolete = dlg._estimate
            if close:
                dlg.close()
            else:
                dlg.last_frame.setValue(2)
            current_text = dlg.size_estimate.text()
            assert cancelled[-1]()
            release.set()
            obsolete.result(timeout=2)
            if close:
                qapp.processEvents()
                assert dlg.size_estimate.text() == current_text
            else:
                size = QLocale(trans.current_lang).formattedDataSize(8200, 1)
                text = trans.t("html_anim_estimated_size").format(size=size)
                wait_until(lambda: dlg.size_estimate.text() == text, qapp=qapp)
    finally:
        release.set()
        dlg.close()


def test_html_animation_estimate_cache_avoids_reencoding_on_metadata_edits(qapp, monkeypatch):
    from dialogs import html_animation

    frames = _synthetic_stack(n=8, h=64, w=96)
    fused = frames[4]
    encode_calls = []
    orig_encode = exporter._encode_frame

    def count_encode(frame, *args, **kwargs):
        encode_calls.append(id(frame))
        return orig_encode(frame, *args, **kwargs)

    monkeypatch.setattr(exporter, "_encode_frame", count_encode)
    cache = {}
    opts_a = HtmlAnimationOptions(max_width=80, quality=85, image_format="webp",
                                  include_fused_frame=True, title="Alpha", fps=10.0,
                                  ping_pong=True, show_footer=True)
    opts_b = HtmlAnimationOptions(max_width=80, quality=85, image_format="webp",
                                  include_fused_frame=True, title="Beta Title", fps=24.0,
                                  ping_pong=False, show_footer=False)
    size_a = exporter.estimate_html_animation_size(frames, fused_image=fused, options=opts_a, cache=cache)
    initial_calls = len(encode_calls)
    assert initial_calls > 0

    # Metadata-only edits reuse cached encoded frame bytes with ZERO _encode_frame calls
    # and match an uncached fresh computation to the exact byte.
    size_b = exporter.estimate_html_animation_size(frames, fused_image=fused, options=opts_b, cache=cache)
    assert len(encode_calls) == initial_calls
    uncached_b = exporter.estimate_html_animation_size(frames, fused_image=fused, options=opts_b)
    assert size_b == uncached_b
    assert size_a != size_b

    dlg = html_animation.HtmlAnimationDialog(sources={"input": (frames, (), None)}, fused_image=fused)
    try:
        assert dlg.frame_count.objectName() == "mutedLabel"
        assert dlg.size_estimate.objectName() == "mutedLabel"
        assert not hasattr(html_animation, "_estimate_pool")
    finally:
        dlg.close()
        dlg.deleteLater()



# ---------------------------------------------------------------------------
# 2. Stereoscopic 3D Synthesis: Anaglyph & Side-by-Side Stereo Pair
# ---------------------------------------------------------------------------

def _bar_scene(h: int = 80, w: int = 160):
    """Bright white vertical bar on black background at near depth (d=1.0)."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    depth = np.full((h, w), 0.5, dtype=np.float32)  # zero-parallax background
    cx = w // 2
    img[:, cx - 4:cx + 5] = (255, 255, 255)
    depth[:, cx - 8:cx + 9] = 1.0  # foreground pops out
    return img, depth, cx


def _weighted_center_x(mask_2d: np.ndarray) -> float:
    weights = mask_2d.astype(np.float64)
    total = float(weights.sum())
    assert total > 0
    xs = np.arange(mask_2d.shape[1], dtype=np.float64)[None, :]
    return float((weights * xs).sum() / total)


@pytest.mark.parametrize("mode", ["red_cyan", "red_green"])
def test_anaglyph_shape_channels_and_parallax(mode):
    img, depth, cx = _bar_scene()
    anaglyph = render_anaglyph(img, depth, mode=mode, max_disparity_px=12.0, convergence=0.5)

    assert anaglyph.shape == img.shape
    assert anaglyph.dtype == np.uint8

    red_x = _weighted_center_x(anaglyph[:, :, 2])    # Left eye -> Red channel
    green_x = _weighted_center_x(anaglyph[:, :, 1])  # Right eye -> Green channel

    # Near feature (d=1.0 > 0.5) shifts right in left eye (R) and left in right eye (G)
    assert red_x > cx + 1.0
    assert green_x < cx - 1.0
    assert (red_x - green_x) > 3.5

    if mode == "red_green":
        assert int(anaglyph[:, :, 0].max()) == 0
    else:
        blue_x = _weighted_center_x(anaglyph[:, :, 0])
        assert abs(blue_x - green_x) < 0.5

    # Stronger separation increases parallax shift
    stronger = render_anaglyph(img, depth, mode=mode, max_disparity_px=24.0, convergence=0.5)
    stronger_shift = _weighted_center_x(stronger[:, :, 2]) - _weighted_center_x(stronger[:, :, 1])
    assert stronger_shift > (red_x - green_x) + 2.0


def test_stereo_pair_parallel_and_cross_eyed_geometry():
    img, depth, cx = _bar_scene(h=80, w=140)
    h, w = img.shape[:2]

    parallel = render_stereo_pair(img, depth, mode="parallel", max_disparity_px=12.0, convergence=0.5)
    cross = render_stereo_pair(img, depth, mode="cross_eyed", max_disparity_px=12.0, convergence=0.5)

    assert parallel.shape == (h, 2 * w, 3)
    assert cross.shape == (h, 2 * w, 3)
    assert parallel.dtype == np.uint8

    # Parallel = [Left | Right]; Cross-Eyed = [Right | Left]
    par_left, par_right = parallel[:, :w], parallel[:, w:]
    crs_left, crs_right = cross[:, :w], cross[:, w:]
    np.testing.assert_array_equal(crs_left, par_right)
    np.testing.assert_array_equal(crs_right, par_left)

    # Disparity direction: foreground bar shifts right in Left eye, left in Right eye
    left_cx = _weighted_center_x(par_left[:, :, 1])
    right_cx = _weighted_center_x(par_right[:, :, 1])
    assert left_cx > cx + 1.0
    assert right_cx < cx - 1.0

    # Optional center divider widens output cleanly
    with_div = render_stereo_pair(img, depth, mode="parallel", divider_width=6)
    assert with_div.shape == (h, 2 * w + 6, 3)


# ---------------------------------------------------------------------------
# 3. 3D Turntable Rotation Video (MP4 / AVI) & Animated GIF Export
# ---------------------------------------------------------------------------

def test_turntable_gif_export(tmp_path):
    height, texture = _synthetic_surface(64, 80)
    target = tmp_path / "turntable.gif"
    opts = TurntableOptions(
        output_format="gif",
        width=201,
        height=151,
        frame_count=12,
        fps=31,
        motion_mode="rock_25",
        render_mode="shaded_clay",
        pan=(0.08, -0.04),
    )
    progress = []
    written = export_turntable_video(
        str(target),
        height,
        texture,
        options=opts,
        progress_callback=lambda i, n: progress.append((i, n)),
        strict_container=True,
    )
    assert written == str(target)
    assert target.exists() and target.stat().st_size > 1000
    assert progress == [(index, 12) for index in range(1, 13)]

    with Image.open(target) as gif:
        assert getattr(gif, "is_animated", False)
        assert gif.n_frames == 12
        assert gif.size == (201, 151)
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.info["duration"] == 30  # GIF stores delays in 10 ms units.
        gif.seek(0)
        rgb = np.asarray(gif.convert("RGB"))
    centered = render_heightfield(height, texture, opts.width, opts.height,
                                  mesh_step=opts.mesh_step, render_mode=opts.render_mode)
    source_mask = np.any(centered != centered[0, 0], axis=2)
    exported_mask = np.any(rgb != rgb[0, 0], axis=2)
    assert np.argwhere(exported_mask).mean(axis=0) == pytest.approx(
        np.argwhere(source_mask).mean(axis=0) + [-6, 12], abs=0.5)


def test_turntable_gif_keeps_identical_frames(tmp_path):
    height, texture = _synthetic_surface(48, 64)
    target = tmp_path / "identical.gif"
    opts = TurntableOptions(output_format="gif", width=101, height=81, frame_count=12,
                            fps=50, pan=(10.0, 10.0))
    export_turntable_video(target, height, texture, options=opts, strict_container=True)

    with Image.open(target) as gif:
        assert gif.n_frames == 12
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.info["duration"] == 20
            assert gif.convert("RGB").getextrema() == tuple((c, c) for c in opts.background_rgb)


@pytest.mark.parametrize("output_format", ["mp4", "avi"])
def test_turntable_video_export(tmp_path, output_format):
    height, texture = _synthetic_surface(64, 80)
    target = tmp_path / f"turntable.{output_format}"
    opts = TurntableOptions(
        output_format=output_format,
        width=242,
        height=178,
        frame_count=12,
        fps=29,
        motion_mode="turntable_360",
        render_mode="textured_wireframe",
    )
    written = export_turntable_video(str(target), height, texture, options=opts, strict_container=True)
    assert written == str(target)
    with target.open("rb") as video:
        header = video.read(12)
    if output_format == "avi":
        assert header[:4] == b"RIFF" and header[8:] == b"AVI "
    else:
        assert header[4:8] == b"ftyp"
    cap = cv2.VideoCapture(written)
    try:
        assert cap.isOpened()
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(29)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        assert len(frames) == 12
        assert all(frame.shape == (178, 242, 3) for frame in frames)
        # Camera actually rotated between frame 0 and frame 3
        assert np.mean(np.abs(frames[0].astype(np.float32) - frames[3].astype(np.float32))) > 1.0
    finally:
        cap.release()


@pytest.mark.parametrize("output_format", ["gif", "mp4", "avi"])
def test_turntable_export_cancellation_and_angles(tmp_path, output_format):
    height, texture = _synthetic_surface(48, 64)
    opts = TurntableOptions(output_format=output_format, width=160, height=120,
                            frame_count=12, motion_mode="orbit_pitch")
    y0, p0 = turntable_camera_angles(0, opts)
    y3, p3 = turntable_camera_angles(3, opts)
    assert y3 != y0 and p3 != p0

    target = tmp_path / f"cancelled.{output_format}"
    target.write_bytes(b"existing export")
    progress = []
    with pytest.raises(Stereo3DExportCancelled):
        export_turntable_video(
            target, height, texture, options=opts, max_workers=4, strict_container=True,
            progress_callback=lambda index, _: progress.append(index),
            should_cancel=lambda: len(progress) == 3,
        )
    assert progress == [1, 2, 3]
    assert target.read_bytes() == b"existing export"
    assert set(tmp_path.iterdir()) == {target}


@pytest.mark.parametrize("output_format", ["gif", "mp4"])
@pytest.mark.parametrize(("pitch", "motion"), [
    (135.0, "rock_25"), (179.0, "turntable_360"), (-179.0, "orbit_pitch"),
])
def test_turntable_first_frame_matches_the_desktop_past_a_pole(qapp, tmp_path, output_format, pitch, motion):
    from widgets.depth_surface import DepthSurface

    height = np.full((48, 64), 0.5, np.float32)
    texture = np.empty((48, 64, 3), np.uint8)
    texture[:24] = (12, 24, 235)
    texture[24:] = (12, 235, 24)
    surface = DepthSurface()
    surface.resize(200, 150)
    surface.set_surface(height, texture)
    surface.set_camera_state(0.0, pitch, 1.0, (0.08, -0.04))
    _, desktop = surface._rasterise_with_buf("#12161b", "#4c8dff", mesh_step=40)
    yaw, view_pitch, zoom = surface.camera_state()

    options = TurntableOptions(output_format=output_format, width=200, height=150,
                               frame_count=4, motion_mode=motion, start_yaw=yaw,
                               base_pitch=view_pitch, zoom=zoom, pan=surface.pan_offset())
    written = export_turntable_video(str(tmp_path / f"turntable.{output_format}"),
                                     height, texture, options=options, max_workers=1)
    if output_format == "gif":
        with Image.open(written) as image:
            first = np.asarray(image.convert("RGB"))
    else:
        capture = cv2.VideoCapture(written)
        try:
            ok, frame = capture.read()
            assert ok
        finally:
            capture.release()
        first = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def red_minus_green_y(rgb):
        difference = rgb[:, :, 0].astype(np.int16) - rgb[:, :, 1]
        red_y = np.nonzero(difference > 25)[0]
        green_y = np.nonzero(difference < -25)[0]
        assert red_y.size and green_y.size
        return red_y.mean() - green_y.mean()

    assert red_minus_green_y(desktop) > 0
    assert red_minus_green_y(first) > 0


# ---------------------------------------------------------------------------
# 4. Upgraded DepthSurface Multi-Light + Render Modes in Light & Dark Themes
# ---------------------------------------------------------------------------

def test_depth_surface_render_modes_and_lighting_in_themes(qapp, restore_theme):
    from ui.styles import get_theme_style, set_current_theme
    from ui.qt_image_utils import pixmap_to_cv2
    from widgets.depth_surface import DepthSurface

    height, texture = _synthetic_surface(80, 100)
    surface = DepthSurface()
    surface.resize(420, 320)
    surface.set_surface(height, texture)
    surface.show()
    qapp.processEvents()
    try:
        for theme in ("light", "dark", "gray"):
            set_current_theme(theme)
            qapp.setStyleSheet(get_theme_style(theme))
            captures = {}
            for mode in RENDER_MODES:
                surface.set_render_mode(mode)
                qapp.processEvents()
                img = pixmap_to_cv2(surface.grab())
                assert img.shape[:2] == (320, 420)
                captures[mode] = img
            # Distinct visual outputs across modes
            assert np.mean(np.abs(captures["textured"].astype(float) - captures["shaded_clay"].astype(float))) > 3.0
            assert np.mean(np.abs(captures["shaded_clay"].astype(float) - captures["wireframe"].astype(float))) > 5.0
            assert np.mean(np.abs(captures["textured"].astype(float) - captures["depth_color"].astype(float))) > 2.0

        # Multi-light changes visibly alter shading in Shaded Clay mode
        surface.set_render_mode("shaded_clay")
        surface.set_lighting(LightingSettings(key_azimuth=45.0, key_elevation=25.0, key_intensity=1.2, fill_intensity=0.0, ambient=0.1))
        img_a = pixmap_to_cv2(surface.grab())
        surface.set_lighting(LightingSettings(key_azimuth=225.0, key_elevation=25.0, key_intensity=1.2, fill_intensity=0.0, ambient=0.1))
        img_b = pixmap_to_cv2(surface.grab())
        assert np.mean(np.abs(img_a.astype(float) - img_b.astype(float))) > 2.0
    finally:
        surface.close()
        surface.deleteLater()
        qapp.processEvents()


def test_html_animation_dialog_and_menu_wiring(qapp):
    from dialogs.html_animation import HtmlAnimationDialog
    from tests.test_menu_translations import _menu_window
    from ui.menus import setup_menus

    dlg = HtmlAnimationDialog(has_registered=True, has_input=True, has_fused=True, default_title="Demo Stack")
    try:
        dlg.width_combo.setCurrentIndex(2)  # 1920 px
        dlg.quality_slider.setValue(90)
        dlg.fps_spin.setValue(15)
        dlg.ping_pong_chk.setChecked(False)
        opts = dlg.options()
        assert opts.max_width == 1920
        assert opts.quality == 90
        assert opts.fps == 15.0
        assert opts.ping_pong is False
        assert opts.include_fused_frame is True
        assert opts.title == "Demo Stack"
    finally:
        dlg.close()
        dlg.deleteLater()

    win = _menu_window(qapp)
    called = []
    win.export_manager.export_html_animation = lambda: called.append(True)
    setup_menus(win)
    try:
        action = win.ui_objs["action_export_html_animation"]
        assert action in win.ui_objs["menu_file"].actions()
        action.trigger()
        assert called == [True]
    finally:
        win.close()
        win.deleteLater()
        qapp.processEvents()


def test_depth_dialog_upgraded_3d_controls_and_themes(qapp, tmp_path, monkeypatch, restore_theme):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QWidget
    import dialogs.depthmap as dm
    from core.algorithms import resolve_fusion_parameters, resolve_registration_parameters
    from ui.styles import get_theme_style, set_current_theme

    settings = QSettings(str(tmp_path / "depth-3d-prefs.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(dm, "get_settings", lambda: settings)

    height, texture = _synthetic_surface(64, 80)
    win = QWidget()
    win.raw_images = [texture, texture.copy()]
    win.image_filenames = ["a.tif", "b.tif"]
    win.current_fusion_method = lambda: "dct"
    win.current_alignment_method = lambda: "none"
    win.fusion_parameters_for = lambda m, depth=False: resolve_fusion_parameters(m, depth=depth)
    win.registration_parameters_for = resolve_registration_parameters
    win.use_gpu = False
    win.thread_count = 1
    win.fusion_result = texture.copy()

    dialog = dm.DepthMapDialog(win)
    try:
        dialog.show()
        dialog.tabs.setCurrentIndex(1)
        # Before computing a map, stereo/video export buttons stay disabled
        assert not dialog.btn_export_anaglyph.isEnabled()
        assert not dialog.btn_export_stereo_pair.isEnabled()
        assert not dialog.btn_export_turntable.isEnabled()

        # Populate a surface and exercise render modes + lighting sliders across Light & Dark
        dialog.surface.set_surface(height, texture, extent=(63, 79))
        for theme in ("light", "dark"):
            set_current_theme(theme)
            qapp.setStyleSheet(get_theme_style(theme))
            for idx in range(dialog.render_mode_combo.count()):
                dialog.render_mode_combo.setCurrentIndex(idx)
                qapp.processEvents()
            dialog.render_mode_combo.setCurrentIndex(0)
            dialog.light_azimuth_slider.setValue(180)
            dialog.light_elevation_slider.setValue(35)
            dialog.light_key_slider.setValue(110)
            dialog.light_fill_slider.setValue(40)
            dialog.light_ambient_slider.setValue(25)
            qapp.processEvents()
            assert dialog.surface.lighting().key_azimuth == pytest.approx(180.0)
            assert dialog.surface.lighting().key_elevation == pytest.approx(35.0)
            dialog.btn_light_reset.click()
            qapp.processEvents()
            assert dialog.surface.lighting().key_azimuth == pytest.approx(315.0)
    finally:
        dialog.reject()
        win.close()
        win.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 5. Round-2 Optimization Verification: Parallel HTML5 Ordering, Cached Normals,
#    Adaptive LOD Refine, Fast Vectorized Stereo & Parallel Turntable Parity
# ---------------------------------------------------------------------------

def test_html_animation_parallel_frame_ordering_and_canvas_ux(tmp_path):
    """Parallel ThreadPoolExecutor encoding must preserve exact frame order & viewer UX."""
    n_frames = 14
    h, w = 96, 128
    # Each frame has a distinct uniform RGB color so any reordering is immediately caught.
    frames = []
    labels = []
    expected_b = []
    for i in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        b_val = 20 + i * 16
        g_val = 230 - i * 14
        r_val = 40 + ((i * 37) % 190)
        img[:, :] = (b_val, g_val, r_val)  # BGR
        frames.append(img)
        labels.append(f"Focus_{i:02d}")
        expected_b.append(b_val)

    opts = HtmlAnimationOptions(
        max_width=128,
        quality=95,
        image_format="jpeg",
        fps=15,
        include_fused_frame=True,
    )
    progress_seen = []
    html_parallel = build_html_animation(
        frames,
        labels=labels,
        fused_image=frames[-1],
        options=opts,
        max_workers=6,
        progress_callback=lambda done, total: progress_seen.append((done, total)),
    )
    html_serial = build_html_animation(
        frames,
        labels=labels,
        fused_image=frames[-1],
        options=opts,
        max_workers=1,
    )
    # Monotonic progress reporting (1..total)
    assert progress_seen == [(i, n_frames + 1) for i in range(1, n_frames + 2)]
    assert html_parallel == html_serial

    payload = _extract_html_data(html_parallel)
    assert len(payload["frames"]) == n_frames
    assert [f["label"] for f in payload["frames"]] == labels
    assert payload["fused"] is not None

    for idx, item in enumerate(payload["frames"]):
        raw_bytes = base64.b64decode(item["src"].split(",", 1)[1])
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        arr = np.asarray(pil_img)
        # RGB blue channel corresponds to BGR[0]
        mean_b = float(arr[:, :, 2].mean())
        assert abs(mean_b - expected_b[idx]) < 4.0, f"frame {idx} out of order: got B={mean_b}, expected {expected_b[idx]}"

    # Polished offline 60fps canvas viewer UX tokens & strict zero-network check
    for token in (
        'id="viewerCanvas"',
        'addEventListener("wheel"',
        "hud-idle",
        "touchAxis",
        "requestAnimationFrame",
    ):
        assert token in html_parallel, f"missing polished HTML viewer token: {token}"
    assert "http://" not in html_parallel.lower()
    assert "https://" not in html_parallel.lower()


def test_cached_heightfield_normals_and_render_parity():
    """Cached PreparedHeightfield normals and renders must match fresh computation exactly."""
    from core.stereo_3d_export import compute_heightfield_normals, prepare_heightfield

    height, texture = _synthetic_surface(120, 160)
    prep = prepare_heightfield(height, mesh_step=60, invert=False, extent=(119, 159))

    # Direct reference normal computation
    z_smooth = cv2.GaussianBlur(prep.z, (0, 0), 1.0)
    dz_dx = np.gradient(z_smooth, axis=1).reshape(-1)
    dz_dy = np.gradient(z_smooth, axis=0).reshape(-1)
    strength = 2.4 * 0.25 + 0.35
    ref_nx = -dz_dx * strength
    ref_ny = dz_dy * strength
    ref_nz = np.ones_like(dz_dx)
    inv_norm = 1.0 / np.sqrt(ref_nx * ref_nx + ref_ny * ref_ny + ref_nz * ref_nz)
    ref_nx, ref_ny, ref_nz = ref_nx * inv_norm, ref_ny * inv_norm, ref_nz * inv_norm

    nx, ny, nz = prep.normals(0.25)
    np.testing.assert_allclose(nx, ref_nx, atol=1e-6)
    np.testing.assert_allclose(ny, ref_ny, atol=1e-6)
    np.testing.assert_allclose(nz, ref_nz, atol=1e-6)

    # Calling normals() again for the same relief returns the exact cached arrays
    nx2, ny2, nz2 = prep.normals(0.25)
    assert nx2 is nx and ny2 is ny and nz2 is nz

    # Standalone helper matches too
    snx, sny, snz = compute_heightfield_normals(prep.z, 0.25)
    np.testing.assert_allclose(snx, ref_nx, atol=1e-6)
    np.testing.assert_allclose(sny, ref_ny, atol=1e-6)
    np.testing.assert_allclose(snz, ref_nz, atol=1e-6)

    # Render parity across all 5 render modes & multiple camera angles
    light = LightingSettings(key_azimuth=120.0, key_elevation=40.0, key_intensity=1.0, fill_intensity=0.3, ambient=0.25)
    for mode in RENDER_MODES:
        cached_rgb = render_heightfield(
            height, texture, 320, 240,
            yaw=25.0, pitch=38.0, zoom=1.1, relief=0.25, mesh_step=60,
            extent=(119, 159), render_mode=mode, lighting=light, prepared=prep,
        )
        fresh_rgb = render_heightfield(
            height, texture, 320, 240,
            yaw=25.0, pitch=38.0, zoom=1.1, relief=0.25, mesh_step=60,
            extent=(119, 159), render_mode=mode, lighting=light, prepared=None,
        )
        np.testing.assert_array_equal(cached_rgb, fresh_rgb)


def test_depth_surface_adaptive_lod_and_release_refine(qapp):
    """Interactive drag/slider lowers LOD and reuses cached normals; release sharpens to full detail."""
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from widgets.depth_surface import DepthSurface

    height, texture = _synthetic_surface(240, 320)
    surf = DepthSurface()
    surf.resize(480, 360)
    surf.set_surface(height, texture, extent=(239, 319))
    surf.set_detail(80)
    surf.show()
    qapp.processEvents()
    try:
        # Settled full-detail render populates full-step prepared cache
        img_full = surf._render_cached("#12161b", "#4c8dff", "#4c8dff")
        assert img_full is not None and not img_full.isNull()
        assert (80, False) in surf._prepared_cache
        full_prep = surf._prepared_cache[(80, False)]

        # Mouse press + move enters interactive LOD with lower mesh_step
        left = Qt.MouseButton.LeftButton
        surf.mousePressEvent(_mouse_event(QMouseEvent.Type.MouseButtonPress, QPointF(100.0, 100.0), left, left))
        assert surf.is_interactive()
        lod_step = surf._interactive_mesh_step()
        assert lod_step < 80

        surf.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, QPointF(130.0, 110.0), Qt.MouseButton.NoButton, left))
        img_drag1 = surf._render_cached("#12161b", "#4c8dff", "#4c8dff")
        assert img_drag1 is not None
        assert (lod_step, False) in surf._prepared_cache
        lod_normals_before = surf._prepared_cache[(lod_step, False)]._normals

        # Second drag angle reuses the exact same cached normals without recomputation
        surf.mouseMoveEvent(_mouse_event(QMouseEvent.Type.MouseMove, QPointF(165.0, 125.0), Qt.MouseButton.NoButton, left))
        img_drag2 = surf._render_cached("#12161b", "#4c8dff", "#4c8dff")
        assert img_drag2 is not None
        assert surf._prepared_cache[(lod_step, False)]._normals is lod_normals_before

        # Mouse release exits interactive mode and immediately refines at full detail
        surf.mouseReleaseEvent(_mouse_event(QMouseEvent.Type.MouseButtonRelease, QPointF(165.0, 125.0), left, Qt.MouseButton.NoButton))
        assert not surf.is_interactive()
        assert surf._cache is None
        img_refined = surf._render_cached("#12161b", "#4c8dff", "#4c8dff")
        assert img_refined is not None
        assert surf._cache is not None
        # Original full-detail PreparedHeightfield was kept cached across the drag
        assert surf._prepared_cache[(80, False)] is full_prep

        # Slider interactive hook toggles LOD and refines cleanly on release
        surf.set_interactive(True)
        assert surf.is_interactive()
        surf.set_key_azimuth(180.0)
        surf._render_cached("#12161b", "#4c8dff", "#4c8dff")
        surf.set_interactive(False)
        assert not surf.is_interactive()
        assert surf._cache is None
    finally:
        surf.close()
        surf.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("direction", [1, -1])
def test_depth_surface_drag_renders_continuously_through_pole(qapp, direction):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from widgets.depth_surface import DepthSurface

    surface = DepthSurface()
    surface.resize(480, 360)
    surface.set_surface(*_synthetic_surface(240, 320))
    surface.set_camera_state(-35.0, direction * 88.8, 1.0)
    left = Qt.MouseButton.LeftButton
    start = QPointF(200, 180)
    try:
        qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseButtonPress, start, left, left))
        previous_mask = None
        for step in range(3):
            point = start + QPointF(0, direction * 2 * step)
            qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseMove, point, Qt.MouseButton.NoButton, left))
            assert surface.camera_state()[1] == pytest.approx(direction * (88.8 + 1.2 * step))
            _, rgb = surface._rasterise_with_buf("#12161b", "#4c8dff", mesh_step=30, fast_fill=True)
            mask = np.any(rgb != rgb[0, 0], axis=2)
            assert mask.sum() > 700
            if previous_mask is not None:
                assert np.count_nonzero(mask ^ previous_mask) < 0.5 * previous_mask.sum()
            previous_mask = mask
        qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseButtonRelease, point, left, Qt.MouseButton.NoButton))
    finally:
        surface.deleteLater()
        qapp.processEvents()


@pytest.mark.parametrize("gesture", ["middle", "shift"])
def test_depth_surface_pan_and_lighting_survive_reopening(qapp, tmp_path, monkeypatch, gesture):
    from PyQt6.QtCore import QPointF, QSettings, Qt
    from PyQt6.QtGui import QMouseEvent
    from dialogs import depthmap

    path = str(tmp_path / "depthmap.ini")
    settings = QSettings(path, QSettings.Format.IniFormat)
    monkeypatch.setattr(depthmap, "get_settings", lambda: settings)
    dialog = depthmap.DepthMapDialog()
    try:
        surface = dialog.surface
        surface.resize(480, 360)
        surface.set_camera_state(-24.0, 115.0, 1.3)
        dialog.detail_slider.setValue(75)
        dialog.light_azimuth_slider.setValue(240)
        dialog.light_elevation_slider.setValue(40)
        dialog.light_key_slider.setValue(90)
        dialog.light_fill_slider.setValue(35)
        dialog.light_ambient_slider.setValue(45)
        button, modifier = (Qt.MouseButton.MiddleButton, Qt.KeyboardModifier.NoModifier) if gesture == "middle" else (
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier)
        start, end = QPointF(200, 180), QPointF(236, 162)
        qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseButtonPress, start, button, button, modifier))
        qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseMove, end, Qt.MouseButton.NoButton, button, modifier))
        qapp.sendEvent(surface, _mouse_event(QMouseEvent.Type.MouseButtonRelease, end, button, Qt.MouseButton.NoButton, modifier))
        assert surface.camera_state() == (-24.0, 115.0, 1.3)
        assert surface.pan_offset() == pytest.approx((0.1, -0.05))
    finally:
        dialog.reject()
    settings.sync()
    settings = QSettings(path, QSettings.Format.IniFormat)
    reopened = depthmap.DepthMapDialog()
    try:
        assert reopened.surface.camera_state() == (-24.0, 115.0, 1.3)
        assert reopened.surface.pan_offset() == pytest.approx((0.1, -0.05))
        assert reopened.detail_slider.value() == 75
        lighting = reopened.surface.lighting()
        assert (lighting.key_azimuth, lighting.key_elevation, lighting.key_intensity,
                lighting.fill_intensity, lighting.ambient) == pytest.approx((240, 40, 0.9, 0.35, 0.45))
        reopened.btn_surface_reset.click()
        assert reopened.surface.camera_state() == (-35.0, 45.0, 1.0)
        assert reopened.surface.pan_offset() == (0.0, 0.0)
    finally:
        reopened.reject()
        qapp.processEvents()


def test_fast_vectorized_stereo_large_multistriped_parity():
    """Multi-striped parallel DIBR stereo synthesis (>=200k px) matches single-stripe occlusion."""
    from core.stereo_3d_export import _warp_eye_stripe

    h, w = 480, 560  # 268,800 px -> exercises multi-threaded striped path
    depth, img = _synthetic_surface(h, w)
    # Add sharp foreground bar to stress disocclusion & foreground-over-background occlusion
    cx = w // 2
    img[:, cx - 12:cx + 12] = (245, 250, 255)
    depth[:, cx - 16:cx + 16] = 1.0

    left_par, right_par = synthesize_stereo_views(img, depth, max_disparity_px=24.0, convergence=0.5)
    assert left_par.shape == (h, w, 3) and right_par.shape == (h, w, 3)

    # Compare against single-stripe reference on the exact same smoothed depth
    d_smooth = np.ascontiguousarray(cv2.GaussianBlur(depth, (0, 0), 0.8), dtype=np.float32)
    xs_f32 = np.arange(w, dtype=np.float32)[None, :]
    xs_u64 = np.arange(w, dtype=np.uint64)[None, :]
    xs_i32 = np.arange(w, dtype=np.int32)[None, :]
    ref_left = _warp_eye_stripe(img, d_smooth, +0.5, 24.0, 0.5, xs_f32, xs_u64, xs_i32)
    ref_right = _warp_eye_stripe(img, d_smooth, -0.5, 24.0, 0.5, xs_f32, xs_u64, xs_i32)
    np.testing.assert_array_equal(left_par, ref_left)
    np.testing.assert_array_equal(right_par, ref_right)

    # Disparity shifts foreground right in left view and left in right view
    left_bar = _weighted_center_x((left_par[:, :, 0] > 235).astype(np.uint8))
    right_bar = _weighted_center_x((right_par[:, :, 0] > 235).astype(np.uint8))
    assert left_bar > cx + 4.0
    assert right_bar < cx - 4.0


def test_parallel_turntable_matches_serial_order(tmp_path):
    """Multi-threaded turntable GIF export produces frame-identical output to serial export."""
    height, texture = _synthetic_surface(64, 80)
    opts = TurntableOptions(
        output_format="gif",
        width=180,
        height=135,
        frame_count=10,
        fps=12,
        motion_mode="orbit_pitch",
        render_mode="textured",
    )
    serial_path = tmp_path / "serial.gif"
    parallel_path = tmp_path / "parallel.gif"
    export_turntable_video(str(serial_path), height, texture, options=opts, max_workers=1)
    export_turntable_video(str(parallel_path), height, texture, options=opts, max_workers=4)

    with Image.open(serial_path) as g1, Image.open(parallel_path) as g2:
        assert g1.n_frames == g2.n_frames == 10
        for idx in range(10):
            g1.seek(idx)
            g2.seek(idx)
            np.testing.assert_array_equal(np.asarray(g1.convert("RGB")), np.asarray(g2.convert("RGB")))


def test_html_animation_includes_desktop_parity_loupe_and_valid_js(tmp_path):
    """Exported HTML5 viewer embeds a self-contained magnifier loupe with valid JS and zero external URLs."""
    frames = [
        np.full((90, 120, 3), (30 + i * 50, 100, 200), dtype=np.uint8)
        for i in range(3)
    ]
    fused = np.full((90, 120, 3), (120, 160, 210), dtype=np.uint8)
    html_doc = build_html_animation(
        frames,
        fused_image=fused,
        options=HtmlAnimationOptions(max_width=120, include_fused_frame=True),
    )

    for token in (
        'id="btnLoupe"',
        'id="btnLoupeShape"',
        "drawLoupe",
        "ensureNativeLoupe",
        "imageSmoothingEnabled = deviceScale < 1.0",
        "LOUPE_MAX_ZOOM",
        "LOUPE_MAX_SIZE",
    ):
        assert token in html_doc
    _assert_offline_and_valid_js(html_doc, tmp_path, "viewer.js")


def test_html_animation_defaults_to_app_language_and_embeds_12_lang_switcher(qapp, tmp_path, monkeypatch):
    from core.html_viewer_i18n import HTML_ANIM_VIEWER_I18N, SUPPORTED_VIEWER_LANGS
    from dialogs.html_animation import HtmlAnimationDialog
    from locales import trans

    monkeypatch.setattr(trans, "current_lang", "zh")
    dlg = HtmlAnimationDialog()
    try:
        opts = dlg.options()
        assert opts.language == "zh"
    finally:
        dlg.deleteLater()

    frames = _synthetic_stack(n=3, h=64, w=80)
    fused = frames[0].copy()
    html_doc = build_html_animation(
        frames,
        fused_image=fused,
        options=HtmlAnimationOptions(max_width=80, include_fused_frame=True, language="zh_CN"),
    )
    assert '<html lang="zh"' in html_doc
    assert 'id="selLang"' in html_doc
    payload = _extract_html_data(html_doc)
    assert payload["lang"] == "zh"
    assert set(payload["langNames"]) == set(SUPPORTED_VIEWER_LANGS)
    assert set(payload["i18n"]) == set(SUPPORTED_VIEWER_LANGS)
    assert payload["i18n"]["zh"]["loupeBtn"] == HTML_ANIM_VIEWER_I18N["zh"]["loupeBtn"]
    _assert_offline_and_valid_js(html_doc, tmp_path, "viewer_i18n.js")


@pytest.mark.parametrize('collision', ['source', 'existing', 'race', 'free', 'strict'])
def test_turntable_video_container_fallback_never_replaces_derived_target(tmp_path, monkeypatch, collision):
    from pathlib import Path
    from core import stereo_3d_export as stereo

    requested, derived = tmp_path / 'clip.mp4', tmp_path / 'clip.avi'
    if collision in ('source', 'existing', 'strict'):
        derived.write_bytes(b'existing clip')

    video_writer = cv2.VideoWriter

    def unavailable_mp4(path, *args):
        # A writer that never opened stands in for a missing MP4 encoder. Asking the
        # real avc1 encoder on the test's main thread makes OpenCV's FFmpeg plugin
        # (4.14 and later, Windows) crash when the test process exits.
        if Path(path).suffix == '.mp4':
            return video_writer()
        return video_writer(path, *args)

    monkeypatch.setattr(stereo.cv2, 'VideoWriter', unavailable_mp4)
    if collision == 'race':
        monkeypatch.setattr(stereo, 'apply_default_mode', lambda *_: derived.write_bytes(b'existing clip'))
    height, texture = _synthetic_surface(12, 16)
    opts = TurntableOptions(width=128, height=128, frame_count=4)

    def export():
        return export_turntable_video(requested, height, texture, options=opts, max_workers=1,
                                      protected_sources=(derived,) if collision == 'source' else (),
                                      strict_container=collision == 'strict')

    if collision == 'free':
        assert export() == str(derived)
        assert [f.shape for f in _read_video_frames(str(derived))] == [(128, 128, 3)] * 4
    elif collision == 'strict':
        with pytest.raises(RuntimeError, match='codec .* available for MP4'):
            export()
        assert derived.read_bytes() == b'existing clip'
    else:
        with pytest.raises(ValueError if collision == 'source' else FileExistsError):
            export()
        assert derived.read_bytes() == b'existing clip'
    assert set(tmp_path.iterdir()) == {derived}


def test_turntable_gif_suffix_change_preserves_existing_artifact(tmp_path, monkeypatch):
    from core import stereo_3d_export as stereo

    requested, derived = tmp_path / 'clip.mp4', tmp_path / 'clip.gif'
    derived.write_bytes(b'existing GIF')
    monkeypatch.setattr(stereo, 'prepare_heightfield', lambda *_a, **_k: pytest.fail('rendered before path check'))
    with pytest.raises(FileExistsError):
        export_turntable_video(requested, np.zeros((2, 2), np.float32),
                               options=TurntableOptions(output_format='gif'))
    assert derived.read_bytes() == b'existing GIF'
    assert set(tmp_path.iterdir()) == {derived}


@pytest.mark.parametrize(("filename", "width", "message"), [
    ("clip.avi", 128, r"must end in \.mp4"),
    ("clip.mp4", 129, "even width and height"),
])
def test_turntable_strict_rejects_incompatible_path_or_size(tmp_path, filename, width, message):
    target = tmp_path / filename
    target.write_bytes(b"existing export")
    height, texture = _synthetic_surface(48, 64)
    opts = TurntableOptions(width=width, height=128, frame_count=12)
    with pytest.raises(ValueError, match=message):
        export_turntable_video(target, height, texture, options=opts, strict_container=True)
    assert target.read_bytes() == b"existing export"
    assert set(tmp_path.iterdir()) == {target}


@pytest.mark.parametrize(("damage", "message"), [
    ("short", "exported 1 of 12 frames"),
    ("empty", "unreadable video"),
    ("dimensions", "exported 64×64 video instead of 66×68"),
    ("extra", "exported more than 12 frames"),
])
def test_turntable_rejects_incomplete_staged_video(tmp_path, monkeypatch, damage, message):
    open_writer = cv2.VideoWriter
    target = tmp_path / "existing.avi"
    size = (66, 68)
    original = open_writer(str(target), cv2.VideoWriter_fourcc(*"MJPG"), 24, size)
    try:
        assert original.isOpened()
        for index in range(7):
            original.write(np.full((68, 66, 3), 40 + index, np.uint8))
    finally:
        original.release()
    previous = target.read_bytes()

    class StagingWriter:
        def __init__(self, path, fourcc, fps, size):
            self.writer = open_writer(path, fourcc, fps, (64, 64) if damage == "dimensions" else size)
            self.attempts = 0

        def isOpened(self):
            return self.writer.isOpened()

        def write(self, frame):
            self.attempts += 1
            if damage == "empty" or (damage == "short" and self.attempts > 1):
                return
            if damage == "dimensions":
                frame = cv2.resize(frame, (64, 64))
            self.writer.write(frame)
            if damage == "extra" and self.attempts == 12:
                self.writer.write(frame)

        def release(self):
            self.writer.release()

    monkeypatch.setattr(cv2, "VideoWriter", StagingWriter)
    height, texture = _synthetic_surface(48, 64)
    options = TurntableOptions(output_format="avi", width=size[0], height=size[1], frame_count=12)
    with pytest.raises(OSError, match=message):
        export_turntable_video(target, height, texture, options=options, strict_container=True)
    assert target.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {target}


def test_html_original_size_admits_before_encoding_and_preserves_existing_file(tmp_path, monkeypatch):
    from core import resource_policy

    target = tmp_path / 'stack.html'
    target.write_bytes(b'existing viewer')
    frame = np.broadcast_to(np.uint16(0), (4320, 7680, 3))
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: resource_policy.ResourceSnapshot(
        available_ram=256 * 1024 ** 2, total_ram=1024 ** 3))
    monkeypatch.setattr(exporter, 'encode_frame_data_uri', lambda *_a, **_k: pytest.fail('encoded before admission'))
    with pytest.raises(resource_policy.ResourceLimitError):
        export_html_animation(target, [frame] * 12, options=HtmlAnimationOptions(max_width=0))
    assert target.read_bytes() == b'existing viewer'
    assert set(tmp_path.iterdir()) == {target}


def test_html_export_streams_to_staging_with_budgeted_workers(tmp_path, monkeypatch):
    from core import resource_policy

    frames = tuple(np.full((64, 96, 3), i, np.uint8) for i in range(10))
    options = HtmlAnimationOptions(max_width=0, include_fused_frame=True)
    target = tmp_path / 'stack.html'
    per_frame = exporter._frame_encoding_bytes(frames[0], options, False)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda needed, *_: per_frame * 2)
    workers = []
    pool = exporter.ThreadPoolExecutor

    def executor(max_workers):
        workers.append(max_workers)
        return pool(max_workers)

    monkeypatch.setattr(exporter, 'ThreadPoolExecutor', executor)
    uri = 'data:image/webp;base64,' + 'A' * 32768
    monkeypatch.setattr(exporter, 'encode_frame_data_uri', lambda frame, **_: (uri, 96, 64))
    written_bytes = []

    def progress(done, total):
        assert not target.exists()
        (staging,) = tmp_path.iterdir()
        assert total == len(frames) + 1
        written_bytes.append(staging.stat().st_size)
        assert written_bytes[-1] >= done * len(uri)

    labels = ['</script>'] + [str(i) for i in range(1, len(frames))]
    export_html_animation(target, frames, labels=labels, options=options, fused_image=frames[0],
                          max_workers=16, progress_callback=progress)
    assert workers == [2]
    assert len(written_bytes) == len(frames) + 1
    html_text = target.read_text('utf-8')
    payload = _extract_html_data(html_text)
    assert [entry['label'] for entry in payload['frames']] == labels
    assert payload['fused']['src'] == uri
    assert html_text.count('</script>') == 1


def test_heightfield_native_zbuf_scatter_and_hole_fill_bit_exact(monkeypatch):
    """Native C++17 Z-buffer scatter and hole-fill must match the pure-NumPy path bit-for-bit."""
    from core import _native, stereo_3d_export as s3d

    native = _native.load_native()
    if native is None:
        pytest.skip("native extension unavailable")
    height, texture = _synthetic_surface(160, 200)
    prep = s3d.PreparedHeightfield(height, mesh_step=120)
    for fast_fill in (False, True):
        for yaw, pitch in ((-35.0, 45.0), (20.0, 30.0), (60.0, 55.0)):
            cpp = s3d.render_heightfield(
                height, texture, 480, 360, yaw=yaw, pitch=pitch, prepared=prep, fast_fill=fast_fill,
            )
            with monkeypatch.context() as mp:
                mp.setattr(_native, "load_native", lambda: None)
                ref = s3d.render_heightfield(
                    height, texture, 480, 360, yaw=yaw, pitch=pitch, prepared=prep, fast_fill=fast_fill,
                )
            np.testing.assert_array_equal(cpp, ref)


def test_heightfield_native_shading_and_canvas_resolve_parity(monkeypatch):
    """Native C++17 shading and canvas resolve must match the pure-NumPy path across render modes."""
    from core import _native, stereo_3d_export as s3d

    native = _native.load_native()
    if native is None:
        pytest.skip("native extension unavailable")
    if (getattr(native, "of_heightfield_shade_colors", None) is None
            or getattr(native, "of_heightfield_resolve_canvas", None) is None):
        pytest.skip("native shading/resolve kernels unavailable")
    height, texture = _synthetic_surface(160, 200)
    lighting = LightingSettings()
    for mode in ("textured", "shaded_clay", "depth_color", "textured_wireframe"):
        prep_native = s3d.PreparedHeightfield(height, mesh_step=120)
        prep_ref = s3d.PreparedHeightfield(height, mesh_step=120)
        cpp = s3d.render_heightfield(
            height, texture, 480, 360, render_mode=mode, lighting=lighting,
            yaw=-35.0, pitch=45.0, prepared=prep_native,
        )
        with monkeypatch.context() as mp:
            mp.setattr(_native, "load_native", lambda: None)
            ref = s3d.render_heightfield(
                height, texture, 480, 360, render_mode=mode, lighting=lighting,
                yaw=-35.0, pitch=45.0, prepared=prep_ref,
            )
        assert cpp.shape == ref.shape
        max_diff = int(np.abs(cpp.astype(np.int16) - ref.astype(np.int16)).max()) if cpp.size else 0
        assert max_diff <= 1, f"{mode}: native vs fallback max_diff={max_diff}"


def _ref_pack_heightfield_bgra(z01: np.ndarray, valid: np.ndarray, invert_depth: bool) -> np.ndarray:
    z = np.clip(np.asarray(z01, dtype=np.float32), 0.0, 1.0)
    if invert_depth:
        z = 1.0 - z
    quant = np.where(valid, np.rint(z * 65534.0) + 1.0, 0.0).astype(np.uint16)
    bgra = np.empty(z.shape + (4,), dtype=np.uint8)
    bgra[:, :, 0] = np.where(valid, 255, 0)
    bgra[:, :, 1] = (quant & np.uint16(0xFF)).astype(np.uint8)
    bgra[:, :, 2] = (quant >> np.uint16(8)).astype(np.uint8)
    bgra[:, :, 3] = 255
    return bgra


def test_html3d_pack_heightfield_bgra_native_parity():
    """Native BGRA quantization must match the pure-NumPy packing for both orientations."""
    from core import _native

    native = _native.load_native()
    if native is None or getattr(native, "of_html3d_pack_heightfield_bgra", None) is None:
        pytest.skip("native html3d pack kernel unavailable")
    rng = np.random.default_rng(20261109)
    h, w = 48, 64
    z01 = rng.random((h, w), dtype=np.float32)
    valid = np.isfinite(z01)
    z01[::7, ::5] = np.nan
    valid[3:6, 4:9] = False
    z01[~valid] = 0.0
    valid_u8 = np.ascontiguousarray(valid, dtype=np.uint8)
    for invert in (False, True):
        out = np.empty((h, w, 4), dtype=np.uint8)
        rc = native.of_html3d_pack_heightfield_bgra(z01, valid_u8, out, invert)
        assert rc == 0
        np.testing.assert_array_equal(out, _ref_pack_heightfield_bgra(z01, valid, invert))


def test_html3d_despike_mad_native_parity():
    """Native MAD despike + p1..p99 clamp must match NumPy with NaN masks and spikes."""
    from core import _native

    native = _native.load_native()
    if native is None or getattr(native, "of_html3d_despike_mad_f32", None) is None:
        pytest.skip("native html3d despike kernel unavailable")
    rng = np.random.default_rng(20261110)
    h, w = 56, 72
    arr = (0.15 + 0.7 * rng.random((h, w))).astype(np.float32)
    arr[::9, ::7] = np.nan
    arr[12, 30] = 0.02
    arr[30, 14] = 0.98
    arr[40, 50] = 0.95
    valid = np.isfinite(arr)
    med_fill = float(np.median(arr[valid]))
    filled = np.where(valid, arr, np.float32(med_fill)).astype(np.float32)
    med5 = cv2.medianBlur(filled, 5)
    out = np.empty_like(filled)
    rc = native.of_html3d_despike_mad_f32(
        filled, med5, np.ascontiguousarray(valid, dtype=np.uint8), out,
    )
    assert rc == 0
    diff = np.abs(filled - med5)
    mad = float(np.median(diff[valid]))
    thresh = max(0.06, 3.5 * 1.4826 * mad)
    ref = np.where(diff > thresh, med5, filled).astype(np.float32)
    p1, p99 = np.percentile(ref[valid], (1.0, 99.0))
    if p99 > p1 + 1e-5:
        ref = np.clip(ref, float(p1), float(p99)).astype(np.float32)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-6)
    assert np.isfinite(out).all()


def test_html3d_despike_heightfield_native_vs_fallback(monkeypatch):
    """despike_heightfield must agree between native kernels and the NumPy fallback."""
    from core import _native, html_3d_export as h3d

    rng = np.random.default_rng(20261111)
    arr = (0.1 + 0.8 * rng.random((48, 64))).astype(np.float32)
    arr[::8, ::6] = np.nan
    arr[20, 30] = 0.99
    arr[10, 12] = 0.0
    cpp = h3d.despike_heightfield(arr, smoothing=0.0)
    with monkeypatch.context() as mp:
        mp.setattr(_native, "load_native", lambda: None)
        ref = h3d.despike_heightfield(arr, smoothing=0.0)
    np.testing.assert_allclose(cpp, ref, rtol=0, atol=1e-6, equal_nan=True)
