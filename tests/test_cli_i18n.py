"""Exercise localized CLI output through its real entry point."""
import json
from pathlib import Path
from string import Formatter
import subprocess
import sys

import cv2
import numpy as np
import pytest

from constants import LANGUAGE_PACK_ORDER, app_display_version
from core._cli_messages import MESSAGES
from tests.process_isolation import sandbox_env


ROOT = Path(__file__).resolve().parents[1]
GUARDED_MAIN = """
import os
import runpy
import sys

settings_reads = []

def guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes)):
        if os.path.basename(os.fsdecode(args[0])).lower() == 'settings.ini':
            settings_reads.append(args[0])
            raise AssertionError('CLI opened desktop settings')

sys.addaudithook(guard)
entry = sys.argv.pop(1)
try:
    runpy.run_path(entry, run_name='__main__')
finally:
    assert not settings_reads, settings_reads
    assert not any(name.partition('.')[0] in ('PyQt6', 'PySide6', 'locales')
                   for name in sys.modules), 'CLI loaded desktop translations or Qt'
"""


@pytest.fixture
def command(tmp_path):
    env = sandbox_env(tmp_path, {
        "LC_ALL": "zh_CN.UTF-8", "LANG": "zh_CN.UTF-8", "LANGUAGE": "zh_CN",
    })
    desktop = Path(env["OPENFOCUS_DATA_DIR"]) / "settings.ini"
    desktop.parent.mkdir(parents=True)
    desktop.write_text("[General]\nlanguage=de\n", encoding="utf-8")

    def run(*args, overrides=None):
        return subprocess.run(
            [sys.executable, "-c", GUARDED_MAIN, str(ROOT / "main.py"), *map(str, args)],
            cwd=ROOT, env={**env, **(overrides or {})}, encoding="utf-8",
            capture_output=True, timeout=20,
        )

    return run


@pytest.mark.parametrize(("selector", "description", "examples"), [
    ((), "Multi-focus image fusion (headless mode).", "examples:"),
    (("--language=zh",), "多焦点图像融合（无界面模式）。", "示例："),
    (("--language", "fr"), "Fusion d’images à mises au point multiples", "exemples :"),
    (("--language", "ja"), "多焦点画像の合成（GUI なし）。", "使用例："),
])
def test_help_selection(command, selector, description, examples):
    result = command("--help", *selector)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    for expected in (description, examples, "--language LANG", "--video-source rendered"):
        assert expected in result.stdout


@pytest.mark.parametrize(("argv", "expected"), [
    (("--input", "x", "--threads", "-1"), "error: --threads must be >= 0 (0 = automatic)"),
    (("--language",), "argument --language: expected one argument"),
    (("--language=zz",), "argument --language: invalid choice: 'zz'"),
    (("--language=de",), "OpenFocus: Fehler: erforderliche Argumente fehlen: --input/-i"),
    (("--language=zh", "--input", "x", "--video-fps", "fast"), "无效的 float 值：'fast'"),
    (("--language=es", "--input", "x", "--param", "broken"), "Se esperaba KEY=JSON_VALUE"),
    (("--language=fr", "--input", "x", "--align-param", "iterations={"),
     "JSON invalide pour le paramètre iterations"),
])
def test_usage_errors(command, argv, expected):
    result = command(*argv)
    assert result.returncode == 2, result.stderr
    assert not result.stdout
    assert expected in result.stderr


def test_missing_source_keeps_ndjson_english(command, tmp_path):
    missing = tmp_path / "missing.png"
    result = command("--language", "fr", "--input", missing, "--output", tmp_path / "out.png",
                     "--method", "openfocus_a", "--json-progress")
    assert result.returncode == 1, result.stderr
    assert f"erreur : Entrée introuvable : {missing}" in result.stderr
    start, error, done = map(json.loads, result.stdout.splitlines())
    assert start == {"event": "start", "version": app_display_version(), "mode": "single",
                     "method": "openfocus_a", "align": "none"}
    assert error == {"event": "error", "code": "processing_error", "message": f"Input not found: {missing}"}
    assert isinstance(done.pop("duration_s"), (int, float))
    assert done == {"event": "done", "ok": False, "mode": "single", "exit_code": 1,
                    "code": "processing_error"}


def test_missing_ffmpeg_keeps_ndjson_english(command, tmp_path):
    result = command("--language=es", "--input", tmp_path / "input.png", "--video-out",
                     tmp_path / "result.mp4", "--json-progress", overrides={
                         "PATH": str(tmp_path), "IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing.exe"),
                     })
    assert result.returncode == 1, result.stderr
    assert "La exportación de la pila a vídeo requiere FFmpeg" in result.stderr
    assert "IMAGEIO_FFMPEG_EXE" in result.stderr
    start, error, done = map(json.loads, result.stdout.splitlines())
    assert start["event"] == "start"
    assert error == {"event": "error", "code": "processing_error", "message": (
        "Stack video export requires FFmpeg. Install FFmpeg and add it to PATH, "
        "or set IMAGEIO_FFMPEG_EXE to its executable.")}
    assert done["exit_code"] == 1


def test_localized_still_and_video_keep_machine_contract(command, tmp_path):
    from core.stack_video_export import available_video_codecs, find_ffmpeg_exe

    ffmpeg = find_ffmpeg_exe()
    if not ffmpeg or "mjpeg" not in available_video_codecs("avi", ffmpeg_exe=ffmpeg):
        pytest.skip("FFmpeg MJPEG encoder unavailable")
    paths = [tmp_path / f"frame-{i}.png" for i in range(2)]
    frame = np.random.default_rng(65).integers(16, 240, (64, 80, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        assert cv2.imwrite(str(path), np.roll(frame, 3 * i, axis=1))
    still, video, summary = (tmp_path / name for name in ("fused.png", "stack.avi", "summary.json"))
    result = command("--language=ko", "--input", *paths, "--output", still, "--video-out", video,
                     "--video-codec", "mjpeg", "--method", "openfocus_a", "--cpu", "--threads", 1,
                     "--json-progress", "--json", summary,
                     overrides={"IMAGEIO_FFMPEG_EXE": ffmpeg})
    assert result.returncode == 0, result.stderr
    outputs = [str(still), str(video)]
    assert json.loads(summary.read_text(encoding="utf-8")) == {
        "mode": "single", "method": "openfocus_a", "align": "none", "frames": 2,
        "input": list(map(str, paths)), "output": str(still), "outputs": outputs,
        "video_out": str(video),
    }
    events = list(map(json.loads, result.stdout.splitlines()))
    assert [event for event in events if event["event"] == "save"] == [
        {"event": "save", "output": str(video), "kind": "video"},
        {"event": "save", "output": str(still)},
    ]
    done = events[-1]
    assert isinstance(done.pop("duration_s"), (int, float))
    assert done == {"event": "done", "ok": True, "mode": "single", "exit_code": 0, "outputs": outputs}
    assert cv2.imread(str(still)).shape == frame.shape
    capture = cv2.VideoCapture(str(video))
    try:
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == len(paths)
        ok, image = capture.read()
        assert ok and image.shape == frame.shape
    finally:
        capture.release()


def test_catalog_covers_shipped_packs_with_matching_placeholders():
    assert set(LANGUAGE_PACK_ORDER) == set("en zh es de fr ru ko pt it nl pl ja".split())
    formatter = Formatter()
    for key, translations in MESSAGES.items():
        assert translations.keys() == set(LANGUAGE_PACK_ORDER), key
        english = sorted((field, spec, conversion) for _, field, spec, conversion in
                         formatter.parse(translations["en"]) if field is not None)
        for language, value in translations.items():
            assert value.strip(), (key, language)
            assert sorted((field, spec, conversion) for _, field, spec, conversion in
                          formatter.parse(value) if field is not None) == english, (key, language)
