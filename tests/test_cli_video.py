"""Read back real CLI stack videos and compare the desktop export path."""
import json
import subprocess

import cv2
import numpy as np
import pytest

from core import cli, stack_video_export
from tests.test_cli import run_cli
from tests.test_stack_video_export import _read_video_frames

pytestmark = pytest.mark.usefixtures("isolated_process_env")


@pytest.fixture
def mini_stack(tmp_path):
    base = np.random.default_rng(63).integers(25, 220, (96, 128, 3), dtype=np.uint8)
    frames = [np.roll(base, 4 * i, axis=1) for i in range(3)]
    paths = [tmp_path / f"frame-{i}.png" for i in range(len(frames))]
    for path, frame in zip(paths, frames):
        assert cv2.imwrite(str(path), frame)
    return frames, [str(path) for path in paths]


def _encoder(container, codec):
    exe = stack_video_export.find_ffmpeg_exe()
    if codec not in stack_video_export.available_video_codecs(container, ffmpeg_exe=exe):
        pytest.skip(f"FFmpeg {codec} encoder unavailable")
    return exe


def test_cli_video_matches_desktop_options(qapp, tmp_path, mini_stack):
    from PyQt6.QtCore import QSettings
    from core.workers import VideoSaverWorker
    from dialogs.stack_video_export import StackVideoExportDialog
    from utils.watermark import normalize_config

    exe = _encoder("mp4", "h264")
    frames, paths = mini_stack
    cli_path = tmp_path / "cli.mp4"
    summary = tmp_path / "summary.json"
    result = run_cli("--input", *paths, "--video-out", str(cli_path), "--video-source", "original",
                     "--video-fps", "12.5", "--video-codec", "h264", "--video-quality", "compact",
                     "--video-playback", "reverse", "--watermark", "OpenFocus", "--watermark-size", "10",
                     "--json", str(summary), "--json-progress")
    assert result.returncode == cli.EXIT_OK, result.stderr
    assert json.loads(summary.read_text(encoding="utf-8"))["outputs"] == [str(cli_path)]
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert events[-1]["outputs"] == [str(cli_path)]
    assert events[-1]["ok"]

    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
    dialog = StackVideoExportDialog(target_type="input", frame_count=len(frames), source_size=(128, 96),
                                    settings=settings)
    dialog.show()
    qapp.processEvents()
    try:
        dialog.fps_spin.setValue(12.5)
        dialog.codec_combo.setCurrentIndex(dialog.codec_combo.findData("h264"))
        dialog.quality_combo.setCurrentIndex(dialog.quality_combo.findData("compact"))
        dialog.playback_combo.setCurrentIndex(dialog.playback_combo.findData("reverse"))
        options = dialog.options()
    finally:
        dialog.close()

    desktop_path = tmp_path / "desktop.mp4"
    worker = VideoSaverWorker(frames, str(desktop_path), options, target_type="input",
                              watermark_cfg=normalize_config({"text": "OpenFocus", "size_percent": 10}))
    worker.start()
    assert worker.wait(10_000)
    actual, fps, width, height = _read_video_frames(cli_path)
    expected, desktop_fps, _, _ = _read_video_frames(desktop_path)
    assert len(actual) == len(expected) == 3
    assert (fps, desktop_fps, width, height) == (12.5, 12.5, 128, 96)
    for frame, reference in zip(actual, expected):
        np.testing.assert_array_equal(frame, reference)
    inspected = subprocess.run([exe, "-hide_banner", "-i", str(cli_path), "-f", "null", "-"],
                               capture_output=True, text=True, timeout=5, check=True)
    assert "Video: h264" in inspected.stderr
    assert "Audio:" not in inspected.stderr


def test_cli_rendered_video_contains_registered_frames(tmp_path, mini_stack):
    _encoder("avi", "mjpeg")
    _, paths = mini_stack
    original = tmp_path / "original.avi"
    rendered = tmp_path / "rendered.avi"
    assert cli.run_cli(["--input", *paths, "--video-out", str(original)]) == cli.EXIT_OK
    assert cli.run_cli(["--input", *paths, "--video-out", str(rendered), "--video-source", "rendered",
                        "--align", "ecc", "--cpu", "--threads", "1"]) == cli.EXIT_OK
    originals, fps, _, _ = _read_video_frames(original)
    registered, rendered_fps, _, _ = _read_video_frames(rendered)
    assert len(originals) == len(registered) == 3
    assert fps == rendered_fps == 15.0

    def center_difference(frames):
        center = [frame[24:72, 32:96].astype(np.float32) for frame in frames]
        return np.mean(np.abs(center[0] - center[-1]))

    assert center_difference(registered) < center_difference(originals) * 0.25


def test_cli_video_can_accompany_still(tmp_path, mini_stack):
    _encoder("avi", "mjpeg")
    _, paths = mini_stack
    still = tmp_path / "fused.png"
    video = tmp_path / "stack.avi"
    result = run_cli("--input", *paths, "--output", str(still), "--video-out", str(video),
                     "--method", "openfocus_a", "--cpu", "--threads", "1", "--json-progress")
    assert result.returncode == cli.EXIT_OK, result.stderr
    done = json.loads(result.stdout.splitlines()[-1])
    assert done["outputs"] == [str(still), str(video)]
    assert cv2.imread(str(still)).shape == (96, 128, 3)
    assert len(_read_video_frames(video)[0]) == 3


def test_cli_video_cannot_replace_input_video(tmp_path, capsys):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"preserve the input")
    assert cli.run_cli(["--input", str(video), "--video-out", str(video)]) == cli.EXIT_USAGE
    assert "would overwrite an input" in capsys.readouterr().err
    assert video.read_bytes() == b"preserve the input"


def test_cli_video_missing_ffmpeg_fails_before_opening_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stack_video_export, "find_ffmpeg_exe", lambda: None)
    output = tmp_path / "video.mp4"
    assert cli.run_cli(["--input", str(tmp_path / "missing"), "--video-out", str(output)]) == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "Install FFmpeg" in err and "IMAGEIO_FFMPEG_EXE" in err
    assert not output.exists()


@pytest.mark.parametrize(("flags", "diagnostic"), [
    (["--video-fps", "24"], "requires --video-out"),
    (["--video-out", "movie.png"], "requires a video extension"),
    (["--video-out", "movie.mp4", "--video-fps", "nan"], "must be between"),
    (["--video-out", "movie.mp4", "--video-source", "rendered"], "requires an alignment method"),
    (["--video-out", "movie.mp4", "--output-dir", "batch"], "cannot be combined"),
    (["--video-out", "movie.mp4", "--depth-map"], "requires a still image --output"),
    (["--video-out", "movie.webm", "--video-codec", "h264"], "incompatible with .webm"),
    (["--video-out", "movie.mov", "--video-codec", "prores", "--video-quality", "high"],
     "--video-quality is unavailable with prores"),
    (["--video-max-edge", "720"], "requires --video-out"),
    (["--video-out", "movie.mp4", "--video-max-edge", "-10"], "must be 0 or a positive integer"),
    (["--video-out", "movie.mp4", "--video-max-edge", "720", "--video-resolution", "1080p"],
     "cannot be combined with --video-resolution"),
    (["--video-out", "movie.mp4", "--exposure-reference-frame", "1"],
     "requires a still image --output"),
])
def test_cli_video_usage_guards(flags, diagnostic, capsys):
    assert cli.run_cli(["--input", "missing", *flags]) == cli.EXIT_USAGE
    assert diagnostic in capsys.readouterr().err


def test_cli_video_max_edge_and_per_frame_watermark_context(tmp_path, mini_stack, monkeypatch):
    _encoder("avi", "mjpeg")
    _, paths = mini_stack
    out_video = tmp_path / "scaled.avi"
    seen_contexts = []
    orig_export = stack_video_export.export_stack_video

    def spy_export(*args, **kwargs):
        wm_ctx = kwargs.get("watermark_context")
        if wm_ctx is not None:
            for i in range(len(paths)):
                seen_contexts.append(wm_ctx(i))
        return orig_export(*args, **kwargs)

    monkeypatch.setattr(stack_video_export, "export_stack_video", spy_export)
    rc = cli.run_cli([
        "--input", *paths, "--video-out", str(out_video),
        "--video-max-edge", "100", "--watermark", "{filename} #{value}", "--watermark-size", "12",
    ])
    assert rc == cli.EXIT_OK
    frames, _fps, width, height = _read_video_frames(out_video)
    assert len(frames) == 3
    assert max(width, height) == 100
    assert len(seen_contexts) == 3
    assert [ctx[1] for ctx in seen_contexts] == [1, 2, 3]
    from core.exif_macros import expand_exif_macros
    assert [expand_exif_macros("{filename} #{value}", meta, value=val) for meta, val in seen_contexts] == [
        "frame-0.png #1", "frame-1.png #2", "frame-2.png #3",
    ]


def test_cli_video_help(capsys):
    with pytest.raises(SystemExit) as stopped:
        cli.run_cli(["--help"])
    assert stopped.value.code == 0
    help_text = capsys.readouterr().out
    assert "--video-out sweep.mp4 --video-fps 24" in help_text
    assert "Video export is silent and requires FFmpeg" in help_text
