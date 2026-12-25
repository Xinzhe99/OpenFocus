"""Consolidated CLI engineering, storage, profiling, i18n, video, and native-RAW tests."""
from dataclasses import replace
import json
import os
from pathlib import Path
from string import Formatter
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from conftest import make_two_focus_stack
from constants import LANGUAGE_PACK_ORDER, app_display_version
from core._cli_messages import MESSAGES
from core.cli import run_cli
from core.multi_focus_fusion import is_ai_fusion_available
from tests._support import make_textured_frame
from tests.process_isolation import sandbox_env
from tests.test_cli import run_cli as run_cli_subprocess
from tests.test_stack_video_export import _read_video_frames
from utils.image_utils import imwrite_auto

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3


def _extension_fuse(fusion, images, img_resize=None, *, gain=1.0, selection="first", **execution):
    frame = images[0] if selection == "first" else images[-1]
    return np.asarray(frame, dtype=np.float32) * gain


def _extension_depth(images, *, gain=1.0, selection="first", **execution):
    index = 0 if selection == "first" else len(images) - 1
    return np.full(images[0].shape[:2], index * gain, dtype=np.float32)


def _extension_align(registration, images, *, offset=0, **execution):
    return [image + offset for image in images]


def _unavailable(fusion):
    raise RuntimeError("unavailable test backend")


@pytest.fixture
def cli_extension(monkeypatch):
    from core import algorithms

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
    monkeypatch.setattr(algorithms, "_REGISTRATION", dict(algorithms._REGISTRATION))
    parameters = (
        algorithms.ParameterSpec("gain", "gain", 1.0, 0.0, 2.0, .1, 2),
        algorithms.ParameterSpec("selection", "selection", "first", choices=("first", "last")),
    )
    algorithms.register_fusion(algorithms.FusionAlgorithm(
        "cli_extension", "cli_extension", "CLI extension", "CE",
        "tests.test_cli_engineering:_extension_fuse", parameters=parameters,
        depth=algorithms.DepthSpec("tests.test_cli_engineering:_extension_depth", parameters)))
    algorithms.register_registration(algorithms.RegistrationAlgorithm(
        "cli_alignment", "cli_alignment", "CA", "tests.test_cli_engineering:_extension_align",
        parameters=(algorithms.ParameterSpec("offset", "offset", 0, 0, 10),)))


def _write_flat_stack(folder: Path, count: int = 3, *, values=None, shape=(24, 24, 3), dtype=np.uint8, ext=".png"):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        val = 40 * i if values is None else values[i]
        path = folder / f"f{i}{ext}"
        assert imwrite_auto(str(path), np.full(shape, val, dtype))
        paths.append(str(path))
    return paths


def _make_stacks(tmp_path: Path):
    fa, fb = tmp_path / "stackA", tmp_path / "stackB"
    _write_flat_stack(fa)
    _write_flat_stack(fb)
    return str(fa), str(fb), tmp_path / "out"


# ---------------------------------------------------------------------------
# Scale bar, source-protection & core CLI options
# ---------------------------------------------------------------------------

def test_cli_imagej_without_units_requires_explicit_scale_for_bar(tmp_path, capsys):
    import tifffile

    folder = tmp_path / "imagej"
    folder.mkdir()
    for index in range(2):
        tifffile.imwrite(folder / f"{index}.tif", np.full((240, 400), 120, np.uint8), imagej=True)
    plain, annotated, missing = tmp_path / "plain.png", tmp_path / "annotated.png", tmp_path / "missing.png"
    base = ["-i", str(folder), "--experimental", "--method", "guided_filter", "--align", "none", "--cpu"]

    assert run_cli([*base, "-o", str(plain)]) == 0
    assert run_cli([*base, "-o", str(missing), "--scale-bar"]) != 0
    assert "no pixel size available" in capsys.readouterr().err
    assert not missing.exists()
    assert run_cli([*base, "-o", str(annotated), "--scale-um", "0.5"]) == 0
    assert not np.array_equal(cv2.imread(str(plain)), cv2.imread(str(annotated)))


def test_cli_rejects_scale_bar_that_cannot_fit(tmp_path):
    from core.cli import _save
    from locales import trans

    output = tmp_path / "result.png"
    with pytest.raises(ValueError) as error:
        _save(str(output), np.zeros((16, 16, 3), np.uint16),
              scale_cfg={"px_um": .5, "position": "bottom-right", "color": "white"})
    assert str(error.value) == trans.t("scalebar_too_small")
    assert not output.exists()


def test_batch_will_not_write_results_into_its_discovered_sources(tmp_path, capsys):
    first, second, _ = _make_stacks(tmp_path)
    before = set(os.listdir(first))
    summary = tmp_path / "summary.json"
    assert run_cli(["-i", first, second, "-d", first, "--json", str(summary)]) == 2
    assert "discovered as source frames" in capsys.readouterr().err
    assert set(os.listdir(first)) == before
    assert not summary.exists()

    assert cv2.imwrite(os.path.join(first, "stackA.png"), np.zeros((24, 24, 3), np.uint8))
    assert run_cli(["-i", first, second, "-d", first, "--resume"]) == 2
    err = capsys.readouterr().err
    assert "overwrite an input image" in err and "discovered as source frames" in err

    nested = os.path.join(first, "results")
    assert run_cli(["-i", first, second, "-d", nested, "--dry-run"]) == 0
    assert not os.path.exists(nested)


@pytest.mark.parametrize("batch", [False, True])
def test_openfocus_b_cli_uses_depth_from_the_render(tmp_path, monkeypatch, batch):
    from core import depth_map

    folder = tmp_path / "stack"
    folder.mkdir()
    rng = np.random.default_rng(12)
    for index in range(4):
        frame = np.full((80, 96, 3), 110, np.uint8)
        frame[:, index * 24:(index + 1) * 24] = rng.integers(0, 256, (80, 24, 3), dtype=np.uint8)
        assert cv2.imwrite(str(folder / f"{index}.png"), frame)

    monkeypatch.setattr(depth_map, "compute_focus_index",
                        lambda *a, **k: pytest.fail("depth export decoded the source stack again"))
    output = tmp_path / "out" if batch else tmp_path / "stack.png"
    assert run_cli(["-i", str(folder), "-d" if batch else "-o", str(output), "--cpu", "--threads", "2",
                    "--sort", "desc", "--depth-map", "--depth-colormap", "gray"]) == 0
    parent = output if batch else output.parent
    depth = cv2.imread(str(parent / "stack_depth.png"), cv2.IMREAD_GRAYSCALE)
    assert depth is not None and depth.shape == (80, 96)
    assert depth[:, :20].mean() > depth[:, -20:].mean() + 100


def test_ctl_sends_array_flags_and_preserves_existing_argument_forms(monkeypatch, capsys):
    from core.control import client

    requests = []

    def send(command, args, *, timeout):
        requests.append((command, args))
        return {"ok": True, "result": {}}

    monkeypatch.setattr(client, "request", send)
    assert run_cli(["ctl", "stack.include", "--indices", "[0,2]", "--include"]) == 0
    assert run_cli(["ctl", "dialog.open", "--name", "batch", "--folders", '["C:/a"]']) == 0
    assert run_cli(["ctl", "stack.load", "--files", '["a.png","b.png"]']) == 0
    assert run_cli(["ctl", "stack.load", "--file", "a.png", "--file", "b.png"]) == 0
    assert run_cli(["ctl", "ui.click", "--modifiers", '["shift"]']) == 0
    assert run_cli(["ctl", "stack.include", "--args-json", '{"indices":[1]}']) == 0
    assert requests == [
        ("stack.include", {"indices": [0, 2], "include": True}),
        ("dialog.open", {"name": "batch", "folders": ["C:/a"]}),
        ("stack.load", {"files": ["a.png", "b.png"]}),
        ("stack.load", {"files": ["a.png", "b.png"]}),
        ("ui.click", {"modifiers": ["shift"]}),
        ("stack.include", {"indices": [1]}),
    ]
    assert run_cli(["ctl", "stack.include", "--indices", '"0,2"']) == 2
    assert "--indices requires a JSON array" in capsys.readouterr().err
    assert len(requests) == 6
    assert run_cli(["ctl"]) == 2
    assert "--args-json" in capsys.readouterr().err


def test_dry_run_writes_nothing_and_counts_validated_stacks(tmp_path):
    fa, fb, out = _make_stacks(tmp_path)
    summary = tmp_path / "summary.json"
    assert run_cli(["-i", fa, fb, "-d", str(out), "--dry-run", "--json", str(summary)]) == 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True and payload["succeeded"] == 2 and payload["failed"] == []
    assert not out.exists()


@pytest.mark.parametrize("batch", [False, True])
def test_grouped_dry_run_rejects_alpha_before_processing(tmp_path, capsys, batch):
    folder = tmp_path / "stack"
    folder.mkdir()
    frame = np.zeros((24, 24, 4), dtype=np.uint8)
    frame[2:-2, 2:-2, 3] = 255
    for index in range(2):
        assert cv2.imwrite(str(folder / f"{index}.png"), frame)
    destination = ["-d", str(tmp_path / "out")] if batch else ["-o", str(tmp_path / "out.png")]
    assert run_cli(["-i", str(folder), *destination, "--group-size", "2", "--dry-run"]) != 0
    assert "alpha-channel" in capsys.readouterr().err
    assert not (tmp_path / "out.png").exists() and not (tmp_path / "out").exists()


def test_grouped_cli_real_registration_keeps_singleton_coordinates(tmp_path):
    folder = tmp_path / "stack"
    folder.mkdir()
    frame = make_textured_frame((64, 68, 3), seed=131)
    for index in range(5):
        assert cv2.imwrite(str(folder / f"{index}.png"), frame)
    output = tmp_path / "out.png"
    assert run_cli(["-i", str(folder), "-o", str(output), "--group-size", "2",
                    "--group-overlap", "0", "--align", "openfocus", "--method", "openfocus_c", "--cpu"]) == 0
    np.testing.assert_array_equal(cv2.imread(str(output)), frame)


# ---------------------------------------------------------------------------
# Alignment report
# ---------------------------------------------------------------------------

def test_cli_alignment_report_records_registration_and_restores_context(tmp_path):
    import core.registration as registration

    folder = tmp_path / "report-stack"
    _write_flat_stack(folder, values=(80, 80, 80))
    report = tmp_path / "report.json"
    prior = []
    token = registration.alignment_report.set(prior)
    try:
        result = run_cli(["-i", str(folder), "-o", str(tmp_path / "fused.png"),
                          "--align", "openfocus", "--experimental", "--method", "guided_filter",
                          "--cpu", "--alignment-report", str(report)])
        assert result == 0
        assert registration.alignment_report.get() is prior and prior == []
    finally:
        registration.alignment_report.reset(token)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["method"] == "openfocus"
    assert payload["input"] == [str(folder)]
    assert payload["frame_count"] == 3
    assert {entry["frame_index"] for entry in payload["entries"]} == {0, 1, 2}
    assert all(entry["method"] == "openfocus" for entry in payload["entries"])
    assert any(entry["status"] == "reference" for entry in payload["entries"])


@pytest.mark.parametrize("batch,extra", [
    (False, ["--group-size", "2"]),
    (False, ["--dry-run"]),
    (False, ["--suggest-duplicates"]),
    (False, []),
    (True, []),
])
def test_alignment_report_rejects_unsupported_modes(tmp_path, batch, extra):
    folder, _, out = _make_stacks(tmp_path)
    report = tmp_path / "report.json"
    dest = ["-d", str(out)] if batch else ["-o", str(tmp_path / "out.png")]
    assert run_cli(["-i", folder, *dest, "--alignment-report", str(report), *extra]) == 2
    assert not report.exists() and not out.exists()


@pytest.mark.parametrize("target", ["frame", "output", "depth", "summary"])
def test_alignment_report_never_overwrites_other_paths(tmp_path, target):
    folder, _, _ = _make_stacks(tmp_path)
    frame = os.path.join(folder, "f0.png")
    output = str(tmp_path / "out.png")
    paths = {"frame": frame, "output": output,
             "depth": str(tmp_path / "out_depth.png"), "summary": str(tmp_path / "summary.json")}
    before = Path(frame).read_bytes()
    assert run_cli(["-i", folder, "-o", output, "--align", "openfocus", "--depth-map",
                    "--json", paths["summary"], "--alignment-report", paths[target]]) != 0
    assert Path(frame).read_bytes() == before and not os.path.exists(output)


@pytest.mark.parametrize("source_kind,hardlink", [
    ("mask", False), ("mask", True), ("input", True),
])
def test_alignment_report_does_not_overwrite_mask_or_hardlinked_input(tmp_path, source_kind, hardlink):
    folder, _, _ = _make_stacks(tmp_path)
    if source_kind == "mask":
        protected = tmp_path / "mask.png"
        assert cv2.imwrite(str(protected), np.zeros((24, 24), dtype=np.uint8))
        extra = ["--defect-mask-path", str(protected)]
    else:
        protected = Path(folder) / "f0.png"
        extra = []
    report = protected
    if hardlink:
        report = tmp_path / "linked.json"
        try:
            os.link(protected, report)
        except OSError:
            pytest.skip("hard links are unavailable")
    original = protected.read_bytes()
    assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--align", "openfocus",
                    *extra, "--alignment-report", str(report)]) == 2
    assert protected.read_bytes() == original
    assert not (tmp_path / "out.png").exists()


def test_alignment_report_failure_restores_context_and_preserves_report(tmp_path, monkeypatch):
    import core.cli as cli
    import core.registration as registration

    folder, _, _ = _make_stacks(tmp_path)
    report = tmp_path / "report.json"
    report.write_text("previous", encoding="utf-8")
    prior = []
    token = registration.alignment_report.set(prior)

    def fail_fusion(images, args):
        registration.alignment_report.get().append({"frame_index": 0, "status": "aligned"})
        raise RuntimeError("registration failed")

    monkeypatch.setattr(cli, "_fuse_stack", fail_fusion)
    try:
        assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--align", "openfocus",
                        "--alignment-report", str(report)]) == 1
        assert registration.alignment_report.get() is prior and prior == []
    finally:
        registration.alignment_report.reset(token)
    assert report.read_text(encoding="utf-8") == "previous"
    assert not (tmp_path / "out.png").exists()


def test_alignment_report_atomic_write_preserves_existing_file_on_failure(tmp_path, monkeypatch):
    from core.cli import _write_alignment_report

    report = tmp_path / "report.json"
    report.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError):
        _write_alignment_report(str(report), {"entries": []})
    assert report.read_text(encoding="utf-8") == "existing"
    assert list(tmp_path.iterdir()) == [report]


# ---------------------------------------------------------------------------
# Batch, resume, config, parameters, exposure & encoding
# ---------------------------------------------------------------------------

def test_batch_json_summary(tmp_path):
    fa, fb, out = _make_stacks(tmp_path)
    jout = tmp_path / "res.json"
    assert run_cli(["-i", fa, fb, "-d", str(out), "--experimental", "-m", "guided_filter",
                    "--json", str(jout)]) == 0
    payload = json.loads(jout.read_text(encoding="utf-8"))
    assert payload["mode"] == "batch" and payload["succeeded"] == 2 and payload["failed"] == []
    assert os.path.isfile(out / "stackA.png")


def test_strict_alignment_reports_rejected_frames_in_single_and_batch(tmp_path, capsys):
    fa, fb, out = _make_stacks(tmp_path)
    option = ["--align", "homography", "--align-param", 'failure_policy="fail"',
              "--experimental", "-m", "guided_filter", "--cpu"]
    single = tmp_path / "single.png"
    assert run_cli(["-i", fa, "-o", str(single), *option]) == 1
    capsys.readouterr()
    assert not single.exists()
    assert run_cli(["-i", fa, fb, "-d", str(out), *option]) == 1
    error = capsys.readouterr().err
    assert "stackA" in error and "stackB" in error and not list(out.glob("*.png"))


def test_cli_reference_frame_outside_stack_reports_failure(tmp_path, capsys):
    fa, fb, out = _make_stacks(tmp_path)
    option = ["--align", "openfocus", "--align-param", "reference_frame=4"]
    assert run_cli(["-i", fa, "-o", str(tmp_path / "single.png"), *option]) == 1
    assert "reference frame 4" in capsys.readouterr().err
    assert run_cli(["-i", fa, fb, "-d", str(out), *option]) == 1
    assert "reference frame 4" in capsys.readouterr().err


def test_batch_config_override_and_resume_skip(tmp_path):
    fa, fb, out = _make_stacks(tmp_path)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"stackB": {"method": "dct", "kernel": 9}}), encoding="utf-8")
    assert run_cli(["-i", fa, fb, "-d", str(out), "--experimental", "-m", "guided_filter",
                    "--config", str(cfg)]) == 0
    assert os.path.isfile(out / "stackB.png")
    first = (out / "stackA.png").stat().st_mtime_ns
    assert run_cli(["-i", fa, fb, "-d", str(out), "--experimental", "-m", "guided_filter", "--resume"]) == 0
    assert (out / "stackA.png").stat().st_mtime_ns == first


@pytest.mark.parametrize("case,expected_err", [
    ("resume_single", ""),
    ("config_single", ""),
    ("multi_single_out", "--output-dir"),
    ("dust_map", "--dust-map is in development"),
])
def test_cli_mode_and_usage_guards(tmp_path, capsys, case, expected_err):
    fa, fb, _ = _make_stacks(tmp_path)
    out_png = str(tmp_path / "x.png")
    if case == "resume_single":
        argv = ["-i", fa, "-o", out_png, "--resume"]
    elif case == "config_single":
        cfg = tmp_path / "cfg.json"
        cfg.write_text("{}", encoding="utf-8")
        argv = ["-i", fa, "-o", out_png, "--config", str(cfg)]
    elif case == "multi_single_out":
        argv = ["-i", fa, fb, "-o", out_png]
    else:
        argv = ["-i", fa, "-o", out_png, "--dust-map", "reference.png"]
    assert run_cli(argv) == 2
    if expected_err:
        assert expected_err in capsys.readouterr().err
    assert not (tmp_path / "x.png").exists()


def test_exposure_match_defaults_on_and_can_be_disabled():
    from core.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["-i", "x", "-o", "y.png"]).exposure_match is True
    assert parser.parse_args(["-i", "x", "-o", "y.png", "--no-exposure-match"]).exposure_match is False
    assert parser.parse_args(["-i", "x", "-o", "y.png", "--exposure-match"]).exposure_match is True


@pytest.mark.parametrize("alignment", ["none", "openfocus"])
def test_cli_exposure_reference_survives_reverse_registration(tmp_path, alignment):
    stack = tmp_path / "stack"
    stack.mkdir()
    texture = np.random.default_rng(14).integers(26, 58, size=(72, 96), dtype=np.uint8)
    image = np.repeat(texture[:, :, None], 3, axis=2)
    for i, gain in enumerate((1, 2, 3), 1):
        assert cv2.imwrite(str(stack / f"f{i}.png"), image * gain)
    result_path = tmp_path / "result.png"
    assert run_cli(["-i", str(stack), "-o", str(result_path), "--cpu", "--threads", "1",
                    "--align", alignment, "--method", "openfocus_a", "--sort", "desc",
                    "--exposure-reference-frame", "1"]) == 0
    result = cv2.imread(str(result_path))
    assert result is not None and abs(float(result.mean()) - float(image.mean())) < 2


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_cli_exposure_reference_outside_stack_writes_no_result(tmp_path, capsys, batch, dry_run):
    stack, _, _ = _make_stacks(tmp_path)
    destination = tmp_path / ("out" if batch else "result.png")
    argv = ["-i", stack, "-d" if batch else "-o", str(destination), "--exposure-reference-frame", "4"]
    if dry_run:
        argv.append("--dry-run")
    assert run_cli(argv) == 1
    assert "reference frame 4 is outside the 3-frame stack" in capsys.readouterr().err
    assert not (destination / "stackA.png" if batch else destination).exists()


@pytest.mark.parametrize("options", [("--group-size", "2"), ("--no-exposure-match",)])
def test_cli_rejects_incompatible_exposure_reference(tmp_path, capsys, options):
    stack, _, _ = _make_stacks(tmp_path)
    assert run_cli(["-i", stack, "-o", str(tmp_path / "result.png"),
                    "--exposure-reference-frame", "2", *options]) == 2
    assert "--exposure-reference-frame requires exposure matching and an ungrouped stack" in capsys.readouterr().err


def test_generic_parameters_override_legacy_flags():
    from core.cli import _resolve_algorithm_arguments, build_parser

    args = build_parser().parse_args(["-i", "x", "-o", "x.png", "--experimental", "-m", "dct",
                                      "--kernel", "11", "--param", "kernel_size=9"])
    _resolve_algorithm_arguments(args)
    assert args._fusion_parameters == {"kernel_size": 9}


@pytest.mark.parametrize("option,value", [
    ("--param", "unknown=1"), ("--param", "kernel_size=true"),
    ("--param", "kernel_size=NaN"), ("--param", "kernel_size=8"),
    ("--param", "kernel_size=oops"), ("--align-param", "unknown=1"),
])
def test_invalid_generic_parameter_is_usage_error(tmp_path, option, value):
    assert run_cli(["-i", "missing", "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                    option, value]) == 2


def test_new_method_numeric_enum_alignment_depth_unicode_and_u16(tmp_path, cli_extension):
    source = tmp_path / "图像"
    _write_flat_stack(source, count=2, values=(10000, 40000), dtype=np.uint16, ext=".tif")
    for idx, p in enumerate(sorted(source.glob("*.tif"))):
        p.rename(source / f"帧{idx}.tif")
    outputs = []
    for gain, selection in ((1.0, "first"), (.5, "last")):
        out = tmp_path / f"结果{selection}.tif"
        assert run_cli(["-i", str(source), "-o", str(out), "--experimental", "-m", "cli_extension",
                        "--align", "cli_alignment", "--align-param", "offset=1",
                        "--param", f"gain={gain}", "--param", f'selection="{selection}"',
                        "--no-exposure-match", "--depth-map", "--depth-colormap", "gray"]) == 0
        pixels = cv2.imdecode(np.fromfile(str(out), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert pixels.dtype == np.uint16
        outputs.append(pixels)
        depth = out.with_name(out.stem + "_depth.png")
        assert depth.is_file()
        depth_pixels = cv2.imdecode(np.fromfile(str(depth), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert abs(float(depth_pixels.mean()) - (0 if selection == "first" else 127.5)) <= 1
    assert outputs[0].mean() < outputs[1].mean()


def test_non_ascii_path_survives_a_legacy_stdout_encoding(tmp_path):
    source = tmp_path / "图像栈"
    _write_flat_stack(source, count=2, values=(90, 170))
    for idx, p in enumerate(sorted(source.glob("*.png"))):
        p.rename(source / f"帧{idx}.png")
    output = tmp_path / "结果.png"
    environment = dict(os.environ, PYTHONIOENCODING="cp1252",
                       OPENFOCUS_LOG_DIR=str(tmp_path / "logs"),
                       PYTHONPATH=str(ROOT), KMP_DUPLICATE_LIB_OK="TRUE")
    result = subprocess.run(
        [sys.executable, str(ROOT / "main.py"), "-i", str(source),
         "-o", str(output), "--experimental", "-m", "dct", "--threads", "1"],
        cwd=str(ROOT), env=environment, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=180)
    assert result.returncode == 0, result.stderr
    assert output.is_file()


def test_batch_config_generic_dictionaries_execute(tmp_path, cli_extension):
    fa, fb, out = _make_stacks(tmp_path)
    cfg = tmp_path / "generic.json"
    cfg.write_text(json.dumps({"stackB": {
        "method": "cli_extension", "align": "cli_alignment", "exposure_match": False,
        "fusion_parameters": {"gain": .5, "selection": "last"},
        "registration_parameters": {"offset": 2}}}), encoding="utf-8")
    assert run_cli(["-i", fa, fb, "-d", str(out), "--experimental", "-m", "guided_filter",
                    "--config", str(cfg)]) == 0
    assert np.all(cv2.imread(str(out / "stackB.png")) == 41)


def test_explicit_unavailable_method_does_not_change_id(tmp_path, monkeypatch, capsys):
    from core import algorithms

    monkeypatch.setattr(algorithms, "_FUSION", dict(algorithms._FUSION))
    spec = algorithms.get_fusion("guided_filter")
    algorithms._FUSION["guided_filter"] = replace(spec, environment="tests.test_cli_engineering:_unavailable")
    fa, _, _ = _make_stacks(tmp_path)
    assert run_cli(["-i", fa, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "guided_filter"]) == 1
    assert "unavailable test backend" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Duplicate suggestion (--suggest-duplicates)
# ---------------------------------------------------------------------------

def test_suggest_duplicates_reports_ordered_files_without_modifying_them(tmp_path, capsys):
    image = make_textured_frame((80, 80, 3), seed=42)
    other = make_textured_frame((80, 80, 3), seed=43)
    for name, pixels in (("f2.png", image), ("f10.png", other), ("f1.png", image)):
        assert cv2.imwrite(str(tmp_path / name), pixels)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result_file = tmp_path / "result.json"

    assert run_cli(["--suggest-duplicates", "-i", str(tmp_path), "--json", str(result_file)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert json.loads(result_file.read_text(encoding="utf-8")) == payload
    assert [os.path.basename(path) for path in payload["files"]] == ["f1.png", "f2.png", "f10.png"]
    assert payload["mode"] == "suggest-duplicates"
    assert [(item["index"], item["reference_index"]) for item in payload["suggestions"]] == [(1, 0)]
    assert all((tmp_path / name).read_bytes() == contents for name, contents in before.items())


def test_suggest_duplicates_keeps_explicit_file_order(tmp_path, capsys, monkeypatch):
    from core import stack_review

    paths = [tmp_path / "b.png", tmp_path / "a.png"]
    for index, path in enumerate(paths):
        assert cv2.imwrite(str(path), np.full((16, 16, 3), index * 50, np.uint8))

    def analyze(frames, cancel=None):
        assert [int(frame[0, 0, 0]) for frame in frames] == [0, 50]
        return [{"index": 1, "reference_index": 0, "difference": 0.01}]

    monkeypatch.setattr(stack_review, "analyze_frames", analyze)
    assert run_cli(["--suggest-duplicates", "-i", *map(str, paths)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["files"] == list(map(str, paths))
    assert payload["suggestions"][0]["difference"] == 0.01


def test_suggest_duplicates_rejects_json_hardlink_to_input(tmp_path, capsys):
    folder, _, _ = _make_stacks(tmp_path)
    alias = tmp_path / "alias.json"
    try:
        os.link(os.path.join(folder, "f0.png"), alias)
    except OSError:
        pytest.skip("hard links unavailable")
    before = alias.read_bytes()
    assert run_cli(["--suggest-duplicates", "-i", folder, "--json", str(alias)]) == 1
    captured = capsys.readouterr()
    assert "overwrite" in captured.err and not captured.out and alias.read_bytes() == before


@pytest.mark.parametrize("case,err_fragment", [
    ("unreadable", "decode"),
    ("output_flag", ""),
    ("interrupted", "review cancelled"),
    ("keyboard", "interrupted"),
])
def test_suggest_duplicates_error_and_interrupt_paths(tmp_path, capsys, monkeypatch, case, err_fragment):
    from core import stack_review

    folder, _, _ = _make_stacks(tmp_path)
    extra = []
    expected = 1
    if case == "unreadable":
        (tmp_path / "stackA" / "f1.png").write_bytes(b"not an image")
    elif case == "output_flag":
        output = tmp_path / "output.png"
        extra = ["-o", str(output)]
        expected = 2
    elif case == "interrupted":
        monkeypatch.setattr(stack_review, "analyze_frames",
                            lambda *a, **k: (_ for _ in ()).throw(InterruptedError("review cancelled")))
    else:
        monkeypatch.setattr(stack_review, "analyze_frames",
                            lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert run_cli(["--suggest-duplicates", "-i", folder, *extra]) == expected
    captured = capsys.readouterr()
    assert not captured.out
    if err_fragment:
        assert err_fragment in captured.err
    if case == "output_flag":
        assert not (tmp_path / "output.png").exists()


def test_suggest_duplicates_rejects_files_changed_during_analysis(tmp_path, capsys, monkeypatch):
    from core import stack_review

    folder, _, _ = _make_stacks(tmp_path)
    result_file = tmp_path / "result.json"

    def analyze(frames, cancel=None):
        list(frames)
        with open(os.path.join(folder, "f1.png"), "ab") as source:
            source.write(b"changed")
        return []

    monkeypatch.setattr(stack_review, "analyze_frames", analyze)
    assert run_cli(["--suggest-duplicates", "-i", folder, "--json", str(result_file)]) == 1
    captured = capsys.readouterr()
    assert "changed during review" in captured.err and not captured.out and not result_file.exists()


def test_suggest_duplicates_rejects_multipage_input(tmp_path, capsys):
    from PIL import Image

    pages = [Image.fromarray(np.full((16, 16, 3), value, np.uint8)) for value in (20, 40)]
    stack, single = tmp_path / "stack.tiff", tmp_path / "single.png"
    pages[0].save(stack, save_all=True, append_images=pages[1:])
    pages[0].save(single)
    assert run_cli(["--suggest-duplicates", "-i", str(stack), str(single)]) == 1
    captured = capsys.readouterr()
    assert "single-frame" in captured.err and not captured.out


# ---------------------------------------------------------------------------
# Performance profiling (--profile-performance)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("destination", ["file", "stderr", "off"])
def test_interrupted_render_finalizes_profile(tmp_path, capsys, monkeypatch, destination):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    profile_path = tmp_path / "profile.json"
    events = []
    monkeypatch.setattr(cli, "_load_images", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(cli, "log_action", lambda name, **fields: events.append((name, fields)))
    argv = ["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct"]
    if destination != "off":
        argv.append("--profile-performance")
        if destination == "file":
            argv.append(str(profile_path))
    assert run_cli(argv) == cli.EXIT_ERROR
    stderr = capsys.readouterr().err
    assert "interrupted" in stderr
    reports = [fields for name, fields in events if name == "render.performance"]
    if destination == "off":
        assert not reports and "Outcome:" not in stderr
    else:
        assert len(reports) == 1
        assert reports[0]["outcome"] == "cancelled" and reports[0]["stages"]["load"]["count"] == 1
        assert "Outcome: cancelled" in stderr
    if destination == "file":
        report = json.loads(profile_path.read_text(encoding="utf-8"))
        assert report["outcome"] == "cancelled" and report["stages"]["load"]["count"] == 1
    else:
        assert not profile_path.exists()


@pytest.mark.parametrize("stage,expected_code", [("dry_run", 2), ("resolve_interrupt", 1)])
def test_profile_does_not_finalize_before_render_starts(tmp_path, capsys, monkeypatch, stage, expected_code):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    events = []
    monkeypatch.setattr(cli, "log_action", lambda name, **fields: events.append(name))
    profile_path = tmp_path / "profile.json"
    if stage == "dry_run":
        argv = ["-i", str(tmp_path), "-o", str(tmp_path / "out.png"),
                "--dry-run", "--profile-performance", str(profile_path)]
    else:
        monkeypatch.setattr(cli, "_resolve_stack", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
        argv = ["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                "--profile-performance", str(profile_path)]
    assert run_cli(argv) == expected_code
    stderr = capsys.readouterr().err
    if stage == "resolve_interrupt":
        assert "interrupted" in stderr
    assert "Outcome:" not in stderr and "render.performance" not in events and not profile_path.exists()


def test_profile_finalizes_failed_render(tmp_path, capsys, monkeypatch):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    profile_path = tmp_path / "profile.json"
    monkeypatch.setattr(cli, "_load_images", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("load failed")))
    assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                    "--profile-performance", str(profile_path)]) == cli.EXIT_ERROR
    assert json.loads(profile_path.read_text(encoding="utf-8"))["outcome"] == "failed"
    assert "Outcome: failed" in capsys.readouterr().err


_AI_TILES = ("--experimental", "--method", "stackmffv3", "--cpu", "--threads", "1",
             "--tile-size", "64", "--tile-overlap", "16", "--tile-threshold", "32")


def _ai_profile_stack(tmp_path: Path) -> Path:
    first, second = make_two_focus_stack((150, 110))
    third = ((first.astype(np.uint16) + second) // 2).astype(np.uint8)
    stack = tmp_path / "stack"
    stack.mkdir()
    for index, image in enumerate((first, second, third)):
        assert imwrite_auto(str(stack / f"f{index}.png"), image)
    return stack


@pytest.mark.usefixtures("isolated_process_env")
@pytest.mark.skipif(not is_ai_fusion_available(), reason="ONNX Runtime not installed")
class TestCliProfileEndToEnd:
    def test_cli_embeds_report_in_json_and_writes_file(self, tmp_path):
        stack = _ai_profile_stack(tmp_path)
        plain, profiled = tmp_path / "plain.png", tmp_path / "profiled.png"
        assert run_cli_subprocess("--input", str(stack), "--output", str(plain), *_AI_TILES).returncode == 0
        result = run_cli_subprocess(
            "--input", str(stack), "--output", str(profiled), *_AI_TILES,
            "--json", str(tmp_path / "summary.json"),
            "--profile-performance", str(tmp_path / "profile.json"),
        )
        assert result.returncode == 0, result.stderr
        assert "Where the time went" in result.stderr
        assert "Stages in execution order (total / self):" in result.stderr
        summary = json.loads((tmp_path / "summary.json").read_text())
        assert {"mode", "method", "output", "outputs"} <= set(summary)
        written = json.loads((tmp_path / "profile.json").read_text())
        assert summary["performance"]["tiling"] == written["tiling"]
        assert written["outcome"] == "completed" and written["threads"]["requested"] == 1
        np.testing.assert_array_equal(cv2.imread(str(profiled)), cv2.imread(str(plain)))

    def test_cli_json_progress_keeps_stdout_machine_readable(self, tmp_path):
        stack = _ai_profile_stack(tmp_path)
        result = run_cli_subprocess("--input", str(stack), "--output", str(tmp_path / "out.png"), *_AI_TILES,
                                    "--json-progress", "--profile-performance")
        assert result.returncode == 0, result.stderr
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        assert lines and all(isinstance(json.loads(line), dict) for line in lines)
        assert "Stages in execution order (total / self):" in result.stderr

    def test_cli_rejects_profiling_batch_runs(self, tmp_path):
        stack = _ai_profile_stack(tmp_path)
        result = run_cli_subprocess("--input", str(stack), "--output-dir", str(tmp_path / "out"),
                                    "--profile-performance")
        assert result.returncode == 2
        assert "--profile-performance requires a single" in result.stderr


# ---------------------------------------------------------------------------
# Sensor cleanup, summaries, video-input staging, config & resume
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("enabled", [False, True])
def test_registration_receives_cleaned_native_depth_pixels(tmp_path, monkeypatch, enabled):
    from core import cli, registration

    mask = np.zeros((16, 16), np.uint8)
    mask[8, 8] = 255
    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), mask)
    image = np.full((16, 16, 3), 1000, np.uint16)
    image[8, 8] = 50000
    argv = ["-i", "unused", "-o", "unused.png", "--experimental", "-m", "dct", "--align", "ecc"]
    if enabled:
        argv += ["--defect-mask-path", str(mask_path)]
    args = cli.build_parser().parse_args(argv)
    registered = []

    class Registration:
        def __init__(self, **kwargs):
            pass

        def process(self, images, **kwargs):
            registered.append(np.array(images[0], copy=True))
            return images

    monkeypatch.setattr(registration, "ImageRegistration", Registration)
    fused = cli._fuse_stack([image, image.copy()], args)
    expected = image.copy()
    if enabled:
        expected[8, 8] = 1000
    assert registered[0].dtype == np.uint16
    np.testing.assert_array_equal(registered[0], expected)
    assert fused.dtype == np.uint16 and fused[8, 8, 0] == (1000 if enabled else 50000)
    assert image[8, 8, 0] == 50000


def test_grouped_sensor_cleanup_only_processes_original_frames(tmp_path, monkeypatch):
    from core import cli
    from utils import sensor_cleanup

    paths = _write_flat_stack(tmp_path / "stack", count=4, values=(30, 31, 32, 33), shape=(16, 16, 3))
    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), np.zeros((16, 16), np.uint8))
    args = cli.build_parser().parse_args(["-i", str(tmp_path / "stack"), "-o", str(tmp_path / "out.png"),
                                          "--experimental", "-m", "dct", "--group-size", "2",
                                          "--defect-mask-path", str(mask_path)])
    calls = []
    cleanup = sensor_cleanup.cleanup_sensor_image
    monkeypatch.setattr(sensor_cleanup, "cleanup_sensor_image",
                        lambda img, *a, **k: (calls.append(int(img[0, 0, 0])), cleanup(img, *a, **k))[1])
    monkeypatch.setattr(cli, "_fuse_stack_admitted", lambda images, args: images[0])
    cli._fuse_grouped(paths, args)
    assert calls == [30, 31, 32, 33]


@pytest.mark.parametrize("grouped", [False, True])
def test_sensor_cleanup_admission_precedes_mask_and_frame_processing(tmp_path, monkeypatch, grouped):
    from core import cli, grouped_fusion, resource_policy
    from utils import sensor_cleanup

    mask_path = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask_path), np.zeros((16, 16), np.uint8))
    args = cli.build_parser().parse_args(["-i", "unused", "-o", "unused.png",
                                          "--experimental", "-m", "dct", "--defect-mask-path", str(mask_path)])
    image = np.zeros((16, 16, 3), np.uint8)
    requests = []

    def reject(amount):
        requests.append(amount)
        raise resource_policy.ResourceLimitError("full")

    monkeypatch.setattr(resource_policy, "require_memory", reject)
    monkeypatch.setattr(sensor_cleanup, "load_sensor_defect_mask",
                        lambda *a, **k: pytest.fail("mask loaded before admission"))
    monkeypatch.setattr(sensor_cleanup, "cleanup_sensor_image",
                        lambda *a, **k: pytest.fail("frame cleaned before admission"))
    if grouped:
        monkeypatch.setattr(cli, "_inspect_grouped_cli", lambda *a: None)
        monkeypatch.setattr(grouped_fusion, "grouped_fuse", lambda *a, **k: k["preprocess"](image))
        action = lambda: cli._fuse_grouped(["unused"], args)
    else:
        action = lambda: cli._fuse_stack_admitted([image, image], args)
    with pytest.raises(resource_policy.ResourceLimitError):
        action()
    assert requests and requests[0] >= image.nbytes + mask_path.stat().st_size + 16 * 16 * 16


@pytest.mark.parametrize("batch", [False, True])
def test_sensor_mask_cannot_be_output(tmp_path, batch):
    folder = tmp_path / "stack"
    _write_flat_stack(folder, count=2, values=(0, 0), shape=(16, 16, 3))
    mask = tmp_path / ("stack.png" if batch else "mask.png")
    assert cv2.imwrite(str(mask), np.zeros((16, 16), np.uint8))
    original = mask.read_bytes()
    destination = ["-d", str(tmp_path)] if batch else ["-o", str(mask)]
    assert run_cli(["-i", str(folder), *destination, "--experimental", "-m", "dct",
                    "--defect-mask-path", str(mask)]) != 0
    assert mask.read_bytes() == original


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_cli_rejects_rotated_square_source_with_sensor_mask(tmp_path, capsys, batch, grouped, dry_run):
    from PIL import Image

    folder = tmp_path / "stack"
    folder.mkdir()
    for index in range(2):
        image = Image.fromarray(np.full((24, 24, 3), 40 + index, np.uint8))
        exif = image.getexif()
        exif[274] = 6 if index else 1
        image.save(folder / f"{index}.jpg", exif=exif)
    mask = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask), np.zeros((24, 24), np.uint8))
    destination = ["-d", str(tmp_path / "out")] if batch else ["-o", str(tmp_path / "out.png")]
    options = (["--group-size", "2"] if grouped else []) + (["--dry-run"] if dry_run else [])
    assert run_cli(["-i", str(folder), *destination, *options, "--defect-mask-path", str(mask)]) != 0
    assert "orientation" in capsys.readouterr().err.lower()
    assert not (tmp_path / "out.png").exists() and not (tmp_path / "out" / "stack.png").exists()


@pytest.mark.parametrize("option", [[], ["--sensor-denoise"]])
def test_cli_oriented_sources_remain_available_without_mask(tmp_path, option):
    from PIL import Image

    folder = tmp_path / "stack"
    folder.mkdir()
    for index in range(2):
        image = Image.fromarray(np.zeros((24, 24, 3), np.uint8))
        exif = image.getexif()
        exif[274] = 6
        image.save(folder / f"{index}.jpg", exif=exif)
    assert run_cli(["-i", str(folder), "-o", str(tmp_path / "out.png"), "--dry-run", *option]) == 0


def test_cli_rejects_video_before_materializing_masked_frames(tmp_path, capsys):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"")
    mask = tmp_path / "mask.png"
    assert cv2.imwrite(str(mask), np.zeros((16, 16), np.uint8))
    assert run_cli(["-i", str(video), "-o", str(tmp_path / "out.png"), "--defect-mask-path", str(mask)]) != 0
    assert "video" in capsys.readouterr().err.lower()


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("summary_is_parent", [False, True])
def test_cli_rejects_output_file_used_as_a_directory(tmp_path, batch, summary_is_parent):
    folder, _, _ = _make_stacks(tmp_path)
    output = tmp_path / ("out" if batch else "result.png")
    if batch:
        output = output / "stackA.png"
    summary = output / "summary.json"
    if summary_is_parent:
        summary = tmp_path / "summary.json"
        output = summary / ("stackA.png" if batch else "result.png")
    destination = ["-d", str(output.parent)] if batch else ["-o", str(output)]
    assert run_cli(["-i", folder, *destination, "--experimental", "-m", "dct", "--json", str(summary)]) == 2
    assert not output.exists() and not summary.exists()
    if batch or summary_is_parent:
        assert not output.parent.exists()


@pytest.mark.parametrize("options", [[], ["--dry-run"], ["--group-size", "2"]])
def test_summary_missing_input_never_writes_source(tmp_path, monkeypatch, options):
    from core import cli

    source = tmp_path / "source.png"
    source.write_bytes(b"original image")
    writes = []
    monkeypatch.setattr(cli, "_replace_text_file", lambda *a, **k: writes.append(a))
    rc = run_cli(["-i", str(source), str(tmp_path / "missing.png"),
                  "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                  "--json", str(source), *options])
    assert rc != 0 and source.read_bytes() == b"original image" and not writes


@pytest.mark.parametrize("kind", ["one_frame", "count_error", "video_error"])
def test_summary_admission_precedes_stack_decoding(tmp_path, monkeypatch, kind):
    from core import image_loader

    folder = tmp_path / "stack"
    folder.mkdir()
    frame = folder / "frame.png"
    frame.write_bytes(b"frame contents")
    source = folder
    if kind == "count_error":
        monkeypatch.setattr(image_loader, "count_frames", lambda p: (_ for _ in ()).throw(OSError("count failed")))
    elif kind == "video_error":
        source = tmp_path / "source.mp4"
        source.write_bytes(b"video contents")
        monkeypatch.setattr(image_loader.ImageStackLoader, "load_from_video",
                            lambda self, path: (False, "decode failed", [], []))
    summary = tmp_path / "summary.json"
    assert run_cli(["-i", str(source), "-o", str(tmp_path / "out.png"),
                    "--experimental", "-m", "dct", "--json", str(summary)]) == 1
    assert json.loads(summary.read_text(encoding="utf-8"))["mode"] == "single"
    assert frame.read_bytes() == b"frame contents"
    if kind == "video_error":
        assert source.read_bytes() == b"video contents"
        assert run_cli(["-i", str(source), "-o", str(tmp_path / "out.png"),
                        "--experimental", "-m", "dct", "--json", str(source)]) == 2
        assert source.read_bytes() == b"video contents"


@pytest.mark.parametrize("alias", ["same", "hardlink", "symlink", "symlink_parent"])
def test_summary_refuses_frame_aliases_before_writing(tmp_path, alias):
    folder = tmp_path / "stack"
    folder.mkdir()
    frame = folder / "frame.png"
    frame.write_bytes(b"original")
    summary = frame
    try:
        if alias == "hardlink":
            summary = tmp_path / "alias.json"
            os.link(frame, summary)
        elif alias == "symlink":
            summary = tmp_path / "alias.json"
            summary.symlink_to(frame)
        elif alias == "symlink_parent":
            link = tmp_path / "linked"
            link.symlink_to(folder, target_is_directory=True)
            summary = link / frame.name
    except OSError as exc:
        pytest.skip(f"links unavailable: {exc}")
    assert run_cli(["-i", str(folder), "-o", str(tmp_path / "out.png"),
                    "--experimental", "-m", "dct", "--json", str(summary)]) == 2
    assert frame.read_bytes() == b"original" and not (tmp_path / "out.png").exists()


@pytest.mark.parametrize("target", ["defect", "output", "depth", "profile", "sidecar"])
def test_summary_refuses_references_and_outputs(tmp_path, target):
    folder, _, _ = _make_stacks(tmp_path)
    output = tmp_path / "out.png"
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"reference")
    if target == "defect":
        summary, options = reference, ["--defect-mask-path", str(reference)]
    elif target == "output":
        summary, options = output, []
    elif target == "depth":
        summary, options = tmp_path / "depth.png", ["--depth-map", str(tmp_path / "depth.png")]
    elif target == "sidecar":
        summary = tmp_path / "stacked.png"
        options = ["--auto-background", "auto", "--save-stacked", str(summary)]
    else:
        summary, options = tmp_path / "profile.json", ["--profile-performance", str(tmp_path / "profile.json")]
    if target != "defect":
        summary.write_bytes(b"previous result")
    before = summary.read_bytes()
    assert run_cli(["-i", folder, "-o", str(output), "--experimental", "-m", "dct",
                    "--json", str(summary), *options]) == 2
    assert summary.read_bytes() == before and reference.read_bytes() == b"reference"


def test_batch_summary_refuses_config_and_unavailable_inputs(tmp_path, monkeypatch):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    assert run_cli(["-i", folder, "-d", str(out), "--config", str(config), "--json", str(config)]) == 2
    assert config.read_text(encoding="utf-8") == "{}"
    summary = tmp_path / "summary-dir" / "summary.json"
    monkeypatch.setattr(cli, "_batch_inputs", lambda *a: (_ for _ in ()).throw(PermissionError("cannot enumerate")))
    assert run_cli(["-i", folder, "-d", str(out), "--json", str(summary)]) == 2
    assert not out.exists() and not summary.parent.exists()


@pytest.mark.parametrize("after_admission", [False, True])
def test_batch_outer_failure_only_writes_after_admission(tmp_path, monkeypatch, after_admission):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    summary = tmp_path / "summary.json"
    if after_admission:
        original = cli.os.makedirs
        monkeypatch.setattr(cli.os, "makedirs", lambda path, *a, **k: (
            (_ for _ in ()).throw(OSError("output directory failed"))
            if os.fspath(path) == os.fspath(out) else original(path, *a, **k)))
    else:
        monkeypatch.setattr(cli, "_result_outputs", lambda *a: (_ for _ in ()).throw(OSError("planning failed")))
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--json", str(summary)]) == 1
    if after_admission:
        payload = json.loads(summary.read_text(encoding="utf-8"))
        assert payload["mode"] == "batch" and "output directory failed" in payload["error"]
    else:
        assert not summary.exists()
    assert not out.exists()


@pytest.mark.parametrize("failure", ["replace", "interrupt", "changed_source"])
def test_summary_atomic_failure_preserves_previous_file(tmp_path, monkeypatch, failure):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    source = Path(folder) / "f0.png"
    before = source.read_bytes()
    summary = tmp_path / "summary.json"
    summary.write_bytes(b"previous summary")
    if failure in ("replace", "interrupt"):
        exc = KeyboardInterrupt() if failure == "interrupt" else OSError("replace failed")
        monkeypatch.setattr(cli.os, "replace", lambda *a: (_ for _ in ()).throw(exc))
    else:
        original = cli._admitted_input_keys
        calls = 0

        def unavailable(candidates):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("source became inaccessible")
            return original(candidates)

        monkeypatch.setattr(cli, "_admitted_input_keys", unavailable)
    rc = run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                  "--dry-run", "--json", str(summary)])
    assert rc == (1 if failure == "interrupt" else 0)
    assert summary.read_bytes() == b"previous summary"
    assert not list(tmp_path.glob(".openfocus_summary_*.tmp"))
    assert source.read_bytes() == before


@pytest.mark.parametrize("cause", ["scan_interrupt", "stat_error"])
def test_summary_early_failure_does_not_create_directory(tmp_path, monkeypatch, cause):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    summary = tmp_path / "new" / "summary.json"
    if cause == "scan_interrupt":
        monkeypatch.setattr(cli, "_list_folder_images", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    else:
        frame = os.path.join(folder, "f0.png")
        original = cli.os.stat
        monkeypatch.setattr(cli.os, "stat", lambda path, *a, **k: (
            (_ for _ in ()).throw(PermissionError("source inaccessible"))
            if os.fspath(path) == frame else original(path, *a, **k)))
    assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                    "--json", str(summary)]) == 1
    assert not summary.parent.exists()


@pytest.mark.parametrize("valid", [False, True])
def test_native_summary_preflight_and_processing_failure(tmp_path, monkeypatch, valid):
    from core import cli

    source = tmp_path / "source.dng"
    source.write_bytes(b"native source")
    summary = tmp_path / "summary.json"
    monkeypatch.setattr(cli, "_validate_native_paths",
                        lambda paths: None if valid else (_ for _ in ()).throw(ValueError("invalid native sources")))
    monkeypatch.setattr(cli, "_resolve_stack",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("native processing failed")))
    result = run_cli(["-i", str(source), "-o", str(tmp_path / "out.dng"),
                      "--experimental", "-m", "dct", "--native-raw", "--json", str(summary)])
    assert result == (1 if valid else 2) and source.read_bytes() == b"native source"
    if valid:
        assert "native processing failed" in json.loads(summary.read_text(encoding="utf-8"))["error"]
    else:
        assert not summary.exists()


def test_batch_processing_failure_and_conflict_guards(tmp_path, monkeypatch):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    summary = tmp_path / "summary.json"
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct",
                    "--json", str(out / "stackA.png")]) == 2
    assert not out.exists()

    monkeypatch.setattr(cli, "_load_images", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("load failed")))
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--json", str(summary)]) == 1
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["mode"] == "batch" and payload["failed"] == ["stackA"]


@pytest.mark.parametrize("dry_run", [False, True])
def test_single_safe_summary_for_success(tmp_path, monkeypatch, dry_run):
    from core import cli

    folder, _, _ = _make_stacks(tmp_path)
    summary, output = tmp_path / "summary.json", tmp_path / "out.png"
    if not dry_run:
        monkeypatch.setattr(cli, "_load_images", lambda *a, **k: [np.zeros((24, 24, 3), np.uint8)] * 3)
        monkeypatch.setattr(cli, "_fuse_stack", lambda images, args: images[0])
    options = ["--dry-run"] if dry_run else []
    assert run_cli(["-i", folder, "-o", str(output), "--experimental", "-m", "dct",
                    "--json", str(summary), *options]) == 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["mode"] == "single" and payload["output"] == str(output)
    assert output.exists() != dry_run


@pytest.mark.parametrize("counts,still", [((2, 2), False), ((3, 2), False), ((2, 2), True)])
def test_video_frames_remain_unique_and_ordered(tmp_path, monkeypatch, counts, still):
    from core import cli, image_loader

    videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for video in videos:
        video.write_bytes(b"video")
    frames = {str(video): [np.full((8, 8, 3), 20 * (index + 1) + i, np.uint8) for i in range(count)]
              for index, (video, count) in enumerate(zip(videos, counts))}
    monkeypatch.setattr(image_loader.ImageStackLoader, "load_from_video",
                        lambda self, path: (True, "", frames[path], []))
    inputs = [str(path) for path in videos]
    expected = [frame for video in videos for frame in frames[str(video)]]
    if still:
        image = tmp_path / "still.png"
        pixels = np.full((8, 8, 3), 7, np.uint8)
        assert cv2.imwrite(str(image), pixels)
        inputs.insert(0, str(image))
        expected.insert(0, pixels)
    args = cli.build_parser().parse_args(["-i", *inputs, "-o", str(tmp_path / "out.png")])
    scratch = tmp_path / "frames"
    scratch.mkdir()
    _, paths = cli._resolve_stack(args, str(scratch))
    assert len(paths) == len(expected) == len(set(paths))
    for path, pixels in zip(paths, expected):
        np.testing.assert_array_equal(cv2.imread(path), pixels)


@pytest.mark.parametrize("failure", ["false", "oserror", "interrupt"])
def test_video_write_failure_cleans_temporary_frames(tmp_path, monkeypatch, failure):
    from core import cli, image_loader
    from utils import image_utils

    videos = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for video in videos:
        video.write_bytes(b"original video")
    monkeypatch.setattr(image_loader.ImageStackLoader, "load_from_video",
                        lambda self, path: (True, "", [np.zeros((8, 8, 3), np.uint8)] * 2, []))
    original = image_utils.imwrite_auto
    written = []

    def write_frame(path, frame, *args, **kwargs):
        written.append(path)
        if len(written) == 3:
            if failure == "oserror":
                raise OSError("frame write failed")
            if failure == "interrupt":
                raise KeyboardInterrupt()
            return False
        return original(path, frame, *args, **kwargs)

    monkeypatch.setattr(image_utils, "imwrite_auto", write_frame)
    monkeypatch.setattr(cli, "_fuse_stack", lambda *args: pytest.fail("unexpected fusion"))
    output, summary = tmp_path / "out.png", tmp_path / "summary.json"
    assert run_cli(["-i", *map(str, videos), "-o", str(output), "--experimental", "-m", "dct",
                    "--json", str(summary)]) == 1
    assert all(video.read_bytes() == b"original video" for video in videos)
    assert not output.exists() and written and not os.path.exists(os.path.dirname(written[0]))
    assert summary.exists() == (failure != "interrupt")


@pytest.mark.parametrize("override", [
    {"threads": -1}, {"threads": True}, {"batch_size": 0}, {"tile_size": 63},
    {"resource_preference": "unknown"}, {"cpu": "false"}, {"base_frame": "typo"},
    {"align_shift_limit": True}, {"fusion_parameters": []},
])
def test_config_rejects_invalid_overrides_before_processing(tmp_path, monkeypatch, override):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"unmatched": override}), encoding="utf-8")
    monkeypatch.setattr(cli, "_load_images", lambda *a, **k: pytest.fail("unexpected load"))
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--config", str(config)]) == 2
    assert not out.exists()


@pytest.mark.parametrize("config_text", [
    '{"stackA":{"threads":1,"threads":2}}',
    '{"stackA":{"threads":NaN}}',
    '{"stackA":{"threads":Infinity}}',
])
def test_config_rejects_duplicate_and_nonfinite_json(tmp_path, config_text):
    folder, _, out = _make_stacks(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(config_text, encoding="utf-8")
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--config", str(config)]) == 2
    assert not out.exists()


@pytest.mark.parametrize("config_payload,options", [
    ({"stackA": {"auto_background": "auto"}}, ["--group-size", "2"]),
    ({"stackA": {"auto_background": "auto"}}, ["--native-raw"]),
    ({"stackA": {"auto_background": None}}, ["--dry-run", "--auto-background", "--save-stacked"]),
])
def test_config_rejects_incompatible_background(tmp_path, config_payload, options):
    folder, _, out = _make_stacks(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(config_payload), encoding="utf-8")
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct",
                    "--config", str(config), *options]) == 2
    assert not out.exists()


def test_batch_override_resources_reach_loading_and_fusion(tmp_path, monkeypatch):
    from core import cli

    first, second, out = _make_stacks(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"stackA": {"threads": 1, "resource_preference": "responsive"},
                                  "stackB": {"threads": 3, "resource_preference": "maximum"}}), encoding="utf-8")
    loads, fusions = [], []
    monkeypatch.setattr(cli, "_load_images", lambda paths, **kw: (
        loads.append((kw["thread_count"], kw["resource_preference"])),
        [np.zeros((24, 24, 3), np.uint8)] * 3)[1])
    monkeypatch.setattr(cli, "_fuse_stack", lambda images, args: (
        fusions.append((args.threads, args.resource_preference)), images[0])[1])
    assert run_cli(["-i", first, second, "-d", str(out), "--experimental", "-m", "dct", "--config", str(config)]) == 0
    assert loads == fusions == [(1, "responsive"), (3, "maximum")]


@pytest.mark.parametrize("state", ["missing", "empty", "directory", "complete"])
def test_resume_checks_every_requested_depth_output(tmp_path, monkeypatch, state):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    out.mkdir()
    result = out / "stackA.png"
    result.write_bytes(b"result")
    depth = out / "stackA_depth.png"
    if state == "empty":
        depth.write_bytes(b"")
    elif state == "directory":
        depth.mkdir()
    elif state == "complete":
        depth.write_bytes(b"depth")
    mtime = result.stat().st_mtime_ns
    scans = []
    original = cli._folder_stack_paths
    monkeypatch.setattr(cli, "_folder_stack_paths", lambda *a: (scans.append(a[0]), original(*a))[1])
    summary = tmp_path / "summary.json"
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--depth-map",
                    "--resume", "--dry-run", "--json", str(summary)]) == 0
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert bool(scans) == (state != "complete")
    assert payload["skipped_existing"] == (["stackA"] if state == "complete" else [])
    assert result.stat().st_mtime_ns == mtime


def test_resume_checks_all_background_masks(tmp_path, monkeypatch):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    out.mkdir()
    args = cli.build_parser().parse_args(["-i", folder, "-d", str(out), "--experimental", "-m", "dct",
                                          "--auto-background", "--missing-data-map"])
    results = cli._result_outputs(args, str(out / "stackA.png"))
    assert len(results) > 2
    for _, path in results[:-1]:
        Path(path).write_bytes(b"existing")
    scans = []
    original = cli._folder_stack_paths
    monkeypatch.setattr(cli, "_folder_stack_paths", lambda *a: (scans.append(a[0]), original(*a))[1])
    assert run_cli(["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--auto-background",
                    "--missing-data-map", "--resume", "--dry-run"]) == 0
    assert scans


def test_resume_stat_error_fails_folder_and_continues(tmp_path, monkeypatch):
    from core import cli

    first, second, out = _make_stacks(tmp_path)
    out.mkdir()
    first_output, second_output = out / "stackA.png", out / "stackB.png"
    first_output.write_bytes(b"first")
    second_output.write_bytes(b"second")
    original = cli.os.stat
    monkeypatch.setattr(cli.os, "stat", lambda path, *a, **k: (
        (_ for _ in ()).throw(PermissionError("inaccessible"))
        if os.fspath(path) == str(first_output) else original(path, *a, **k)))
    assert run_cli(["-i", first, second, "-d", str(out), "--experimental", "-m", "dct", "--resume", "--dry-run"]) == 1
    assert second_output.read_bytes() == b"second"


@pytest.mark.parametrize("scenario", [
    "single_dry", "batch_dry", "batch_partial", "resume", "usage", "conflict", "interrupt",
])
def test_machine_progress_always_has_one_terminal_event(tmp_path, monkeypatch, capsys, scenario):
    from core import cli

    first, second, out = _make_stacks(tmp_path)
    args = ["-i", first, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct", "--json-progress"]
    expected = 0
    if scenario in ("batch_dry", "batch_partial", "resume", "conflict", "interrupt"):
        args = ["-i", first, second, "-d", str(out), "--experimental", "-m", "dct", "--json-progress", "--dry-run"]
    if scenario == "single_dry":
        args.append("--dry-run")
    elif scenario == "batch_partial":
        for name in os.listdir(second):
            os.unlink(os.path.join(second, name))
        expected = 1
    elif scenario == "resume":
        out.mkdir()
        (out / "stackA.png").write_bytes(b"a")
        (out / "stackB.png").write_bytes(b"b")
        args.append("--resume")
    elif scenario == "usage":
        args.append("--resume")
        expected = 2
    elif scenario == "conflict":
        args += ["--json", str(out / "stackA.png")]
        expected = 2
    elif scenario == "interrupt":
        original = cli._folder_stack_paths
        monkeypatch.setattr(cli, "_folder_stack_paths", lambda folder, *rest: (
            (_ for _ in ()).throw(KeyboardInterrupt()) if folder == os.path.abspath(second) else original(folder, *rest)))
        expected = 1
    assert run_cli(args) == expected
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sum(event["event"] == "start" for event in events) == 1
    assert sum(event["event"] == "done" for event in events) == 1
    done = events[-1]
    assert done["event"] == "done" and done["ok"] == (expected == 0) and done["exit_code"] == expected
    if scenario == "interrupt":
        assert done["cancelled"] and done["succeeded"] == 1 and done["failed"] == []
    if scenario == "resume":
        assert done["succeeded"] == 2 and done["skipped_existing"] == ["stackA", "stackB"]


def test_machine_progress_before_start_usage_has_no_events(tmp_path, capsys):
    folder, _, _ = _make_stacks(tmp_path)
    assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                    "--threads", "-1", "--json-progress"]) == 2
    assert capsys.readouterr().out == ""


def test_resume_retries_after_depth_write_failure(tmp_path, monkeypatch):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    monkeypatch.setattr(cli, "_load_images", lambda *a, **k: [np.zeros((24, 24, 3), np.uint8)] * 3)
    fusions = []
    monkeypatch.setattr(cli, "_fuse_stack", lambda images, args: (fusions.append(1), images[0])[1])
    attempts = []

    def save_depth(args, output):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("depth write failed")
        Path(cli._depth_out_path(args, output)).write_bytes(b"depth")

    monkeypatch.setattr(cli, "_save_depth", save_depth)
    summary = tmp_path / "summary.json"
    argv = ["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--depth-map", "--resume", "--json", str(summary)]
    assert run_cli(argv) == 1
    assert (out / "stackA.png").is_file() and not (out / "stackA_depth.png").exists()
    assert run_cli(argv) == 0
    assert (out / "stackA_depth.png").read_bytes() == b"depth" and len(fusions) == 2
    assert json.loads(summary.read_text(encoding="utf-8"))["skipped_existing"] == []


def test_broken_progress_pipe_does_not_repeat_processing(tmp_path, monkeypatch):
    folder, _, _ = _make_stacks(tmp_path)

    class BrokenStream:
        encoding = "utf-8"

        def __init__(self):
            self.attempts = 0

        def write(self, text):
            self.attempts += 1
            raise BrokenPipeError()

        def flush(self):
            pass

    stream = BrokenStream()
    monkeypatch.setattr(sys, "stdout", stream)
    assert run_cli(["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct",
                    "--dry-run", "--json-progress"]) == 0
    assert stream.attempts == 1


@pytest.mark.parametrize("scenario", ["single_cancel", "batch_scan_failure"])
def test_progress_terminal_on_cancellation_or_scan_failure(tmp_path, monkeypatch, capsys, scenario):
    from core import cli

    folder, _, out = _make_stacks(tmp_path)
    if scenario == "single_cancel":
        monkeypatch.setattr(cli, "_resolve_stack", lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        args = ["-i", folder, "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct", "--json-progress"]
        expected = 1
    else:
        monkeypatch.setattr(cli, "_batch_inputs", lambda *a: (_ for _ in ()).throw(PermissionError("scan failed")))
        args = ["-i", folder, "-d", str(out), "--experimental", "-m", "dct", "--json-progress"]
        expected = 2
    assert run_cli(args) == expected
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events].count("start") == 1
    assert [event["event"] for event in events].count("done") == 1
    assert events[-1]["event"] == "done" and events[-1]["exit_code"] == expected
    if scenario == "single_cancel":
        assert events[-1]["cancelled"] and events[-1]["code"] == "cancelled"
    else:
        assert events[-1]["total"] == 1 and events[-1]["succeeded"] == 0


def test_cli_registers_video_scratch_and_sweeps_before_work(tmp_path, monkeypatch):
    from core import image_loader, scratch_registry

    video = tmp_path / "source.mp4"
    video.write_bytes(b"video")
    registered, forgotten, sweeps = [], [], []
    monkeypatch.setattr(scratch_registry, "register", registered.append)
    monkeypatch.setattr(scratch_registry, "forget", forgotten.extend)
    monkeypatch.setattr(scratch_registry, "sweep_in_background", sweeps.append)
    monkeypatch.setattr(image_loader.ImageStackLoader, "load_from_video",
                        lambda self, path: (True, "", [np.zeros((8, 8, 3), np.uint8)] * 2, []))
    assert run_cli(["-i", str(video), "-o", str(tmp_path / "out.png"), "--experimental", "-m", "dct", "--dry-run"]) == 0
    video_directories = [path for path in registered if os.path.basename(path).startswith("openfocus_video_")]
    assert sweeps and len(video_directories) == 1
    frames = [path for path in registered if os.path.basename(path).startswith("video_")]
    assert len(frames) == 2 and all(path in forgotten for path in [*frames, *video_directories])
    assert all(not os.path.exists(path) for path in [*frames, *video_directories])


# ---------------------------------------------------------------------------
# Temporary storage preflight & --temp-dir
# ---------------------------------------------------------------------------

def _fake_space(free_by_directory, total=100 * GIB):
    def space(directory):
        key = os.path.abspath(directory)
        if key not in free_by_directory:
            raise OSError(f"not mocked: {key}")
        free = free_by_directory[key]
        if isinstance(free, Exception):
            raise free
        usage = shutil._ntuple_diskusage(total, total - free, free)
        reserve = max(GIB, min(total // 20, 4 * GIB))
        return usage, reserve, max(0, free - reserve)

    return space


def _assessment(status, directory="/scratch"):
    return {"status": status, "directory": directory, "explicit": True, "free_bytes": 9 * GIB,
            "reserve_bytes": 4 * GIB, "available_bytes": 5 * GIB, "minimum_bytes": GIB,
            "expected_bytes": 2 * GIB, "optional_bytes": 4 * GIB, "required_bytes": 6 * GIB}


def _assess_as(monkeypatch, statuses):
    from core import frame_storage

    calls = []

    def assess(*args, directory=None):
        calls.append(directory)
        status = statuses[directory] if isinstance(statuses, dict) else statuses
        return _assessment(status, directory or "/scratch")

    monkeypatch.setattr(frame_storage, "assess_scratch", assess)
    return calls


def _storage_cli(monkeypatch, tmp_path, *argv):
    monkeypatch.setenv("OPENFOCUS_LOG_DIR", str(tmp_path / "logs"))
    return run_cli(list(argv))


class TestCliStoragePreflight:
    @pytest.mark.parametrize("status", ["advisory", "critical"])
    def test_cli_warns_on_stderr_and_never_blocks(self, monkeypatch, tmp_path, capsys, status):
        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        _assess_as(monkeypatch, status)
        code = _storage_cli(monkeypatch, tmp_path, "--input", str(stack), "--output", str(tmp_path / "o.png"),
                            "--experimental", "--method", "dct", "--json", str(tmp_path / "s.json"))
        captured = capsys.readouterr()
        assert code == 0
        assert "warning: low temporary storage in /scratch" in captured.err and "--temp-dir" in captured.err
        assert json.loads((tmp_path / "s.json").read_text())["output"] == str(tmp_path / "o.png")

    def test_cli_keeps_the_existing_scratch_error_and_exit_code(self, monkeypatch, tmp_path, capsys):
        from core import frame_storage

        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        scratch = tmp_path / "tiny"
        scratch.mkdir()
        monkeypatch.setattr(frame_storage, "_space", _fake_space({str(scratch): 4 * GIB}))
        code = _storage_cli(monkeypatch, tmp_path, "--input", str(stack), "--output", str(tmp_path / "o.png"),
                            "--experimental", "--method", "dct", "--cpu", "--temp-dir", str(scratch))
        captured = capsys.readouterr()
        assert code == 1 and ("Temporary storage" in captured.err or str(scratch) in captured.err)
        frame_storage.configure_storage_directory(None)

    def test_cli_temp_dir_must_be_writable(self, monkeypatch, tmp_path, capsys):
        from core import frame_storage

        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        code = _storage_cli(monkeypatch, tmp_path, "--input", str(stack), "--output", str(tmp_path / "o.png"),
                            "--experimental", "--method", "dct", "--temp-dir", str(tmp_path / "missing"))
        assert code == 2 and "--temp-dir is not a writable directory" in capsys.readouterr().err
        assert frame_storage._storage_directory is None

    def test_cli_assesses_every_page_of_a_multipage_tiff(self, monkeypatch, tmp_path, capsys):
        import tifffile
        from core import frame_storage

        pages = np.stack([np.full((24, 32, 3), 40 + index * 60, np.uint8) for index in range(3)])
        source = tmp_path / "pages.tif"
        tifffile.imwrite(source, pages, photometric="rgb")
        estimates = []
        monkeypatch.setattr(frame_storage, "assess_scratch",
                            lambda minimum, expected, optional=0, source_paths=(), *, directory=None: (
                                estimates.append(optional), _assessment("ok"))[1])
        code = _storage_cli(monkeypatch, tmp_path, "--input", str(source), "--output", str(tmp_path / "o.png"),
                            "--experimental", "--method", "dct")
        assert code == 0, capsys.readouterr().err
        assert estimates == [pages.nbytes + 64 * 1024 ** 2]

    def test_cli_scratch_is_scoped_across_success_and_failure(self, monkeypatch, tmp_path):
        from core import cli, frame_storage

        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        first, second, saved, automatic = (tmp_path / name for name in ("first", "second", "saved", "automatic"))
        for directory in (first, second, saved, automatic):
            directory.mkdir()
        monkeypatch.setattr(frame_storage, "_storage_directory", str(saved))
        paths, states = [], []
        original = cli._fuse_stack

        def fuse(images, args):
            frame_storage.select_scratch(64)
            mapped = frame_storage.store_frame(np.zeros((8, 8), np.uint8), prefer_ram=False)
            paths.append(mapped.filename)
            states.append(frame_storage.capture_scratch())
            del mapped
            if len(paths) == 2:
                raise RuntimeError("deliberate failure")
            return original(images, args)

        monkeypatch.setattr(cli, "_fuse_stack", fuse)
        common = ["--input", str(stack), "--experimental", "--method", "dct"]
        assert _storage_cli(monkeypatch, tmp_path, *common, "--output", str(tmp_path / "a.png"), "--temp-dir", str(first)) == 0
        assert _storage_cli(monkeypatch, tmp_path, *common, "--output", str(tmp_path / "b.png"), "--temp-dir", str(second)) == 1
        assert [os.path.dirname(path) for path in paths] == [str(first), str(second)]
        assert frame_storage._storage_directory == str(saved) and frame_storage.capture_scratch() is None
        assert states[1].closed and not os.path.exists(paths[1])
        monkeypatch.setattr(frame_storage, "_scratch_candidates", lambda explicit, sources: iter([str(automatic)]))
        assert _storage_cli(monkeypatch, tmp_path, *common, "--output", str(tmp_path / "c.png")) == 0
        assert os.path.commonpath((str(automatic), paths[2])) == str(automatic)
        assert frame_storage._storage_directory == str(saved) and frame_storage.capture_scratch() is None

    def test_batch_preflight_uses_each_folders_sources_and_options(self, monkeypatch, tmp_path, capsys):
        from core import cli, storage_preflight

        folders = [tmp_path / "a", tmp_path / "b"]
        for folder in folders:
            _write_flat_stack(folder, count=2, values=(0, 50), shape=(24, 32, 3))
        config = tmp_path / "config.json"
        config.write_text(json.dumps({"a": {"exposure_match": False},
                                      "b": {"method": "dct", "exposure_match": True}}), encoding="utf-8")
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        scratch_paths, estimates = [], []
        fuse_original = cli._fuse_stack
        orig_est = storage_preflight.render_storage_estimate

        def fuse(images, args):
            mapped = frame_storage_mod.store_frame(np.zeros((8, 8), np.uint8), prefer_ram=False)
            scratch_paths.append(mapped.filename)
            return fuse_original(images, args)

        from core import frame_storage as frame_storage_mod
        monkeypatch.setattr(cli, "_fuse_stack", fuse)
        monkeypatch.setattr(storage_preflight, "render_storage_estimate",
                            lambda frames, **opts: (estimates.append((tuple(f.path for f in frames), opts)),
                                                    orig_est(frames, **opts))[1])
        _assess_as(monkeypatch, "advisory")
        code = _storage_cli(monkeypatch, tmp_path, "-i", *(str(f) for f in folders),
                            "-d", str(tmp_path / "out"), "--experimental", "-m", "dct",
                            "--config", str(config), "--temp-dir", str(scratch))
        assert code == 0 and len(scratch_paths) == 2
        assert all(os.path.dirname(path) == str(scratch) for path in scratch_paths)
        assert len(estimates) == 2
        for (paths, _), folder in zip(estimates, folders):
            assert len(paths) == 2 and all(os.path.dirname(path) == str(folder) for path in paths)
        assert estimates[0][1]["exposure_match"] is False and estimates[1][1]["exposure_match"] is True
        errors = capsys.readouterr().err
        assert all(f"for {folder}" in errors for folder in folders)

    def test_grouped_batch_skips_whole_stack_storage_estimate(self, monkeypatch, tmp_path, capsys):
        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        calls = _assess_as(monkeypatch, "advisory")
        code = _storage_cli(monkeypatch, tmp_path, "-i", str(stack), "-d", str(tmp_path / "out"),
                            "--experimental", "-m", "dct", "--cpu", "--group-size", "2")
        assert code == 0, capsys.readouterr().err
        assert calls == [] and (tmp_path / "out" / "stack.png").is_file()

    def test_cli_preflight_reports_unknown_when_runtime_volume_depends_on_goal(self, monkeypatch, tmp_path):
        from core import cli, frame_storage, storage_preflight

        stack = tmp_path / "stack"
        paths = _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        small, large = tmp_path / "small", tmp_path / "large"
        small.mkdir(), large.mkdir()
        monkeypatch.setattr(frame_storage, "_storage_directory", None)
        monkeypatch.setattr(frame_storage, "_space", _fake_space({
            str(small): 4 * GIB + 350 * 1024 ** 2, str(large): 20 * GIB,
        }))
        estimate = storage_preflight.render_storage_estimate
        monkeypatch.setattr(storage_preflight, "render_storage_estimate",
                            lambda frames, **opts: (estimate(frames, **opts)[0], 400 * 1024 ** 2, 0, estimate(frames, **opts)[3]))
        orders = []

        def candidates(explicit, sources):
            order = [str(small), str(large)] if sources[0] == paths[0] else [str(large), str(small)]
            orders.append(order)
            return iter(order)

        monkeypatch.setattr(frame_storage, "_scratch_candidates", candidates)
        args = cli.build_parser().parse_args(["-i", str(stack), "-o", str(tmp_path / "out.png"),
                                              "--experimental", "-m", "dct"])
        for ordered in (paths, list(reversed(paths))):
            result = cli._warn_low_storage(args, ordered)
            assert result["status"] == "unknown" and result["directory"] is None
        assert len(orders) == 2 and orders[0] == list(reversed(orders[1]))

    def test_cli_warns_without_claiming_a_directory_for_multiple_volumes(self, monkeypatch, tmp_path, capsys):
        from core import frame_storage

        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        assessment = _assessment("advisory", None)
        monkeypatch.setattr(frame_storage, "assess_scratch", lambda *a, **k: assessment)
        assert _storage_cli(monkeypatch, tmp_path, "-i", str(stack), "-o", str(tmp_path / "out.png"),
                            "--experimental", "-m", "dct") == 0
        warning = capsys.readouterr().err
        assert "low temporary storage across available volumes" in warning
        assert "at most " in warning and "in None" not in warning

    def test_cli_profiles_with_scoped_scratch(self, monkeypatch, tmp_path):
        from core import cli, frame_storage

        stack = tmp_path / "stack"
        _write_flat_stack(stack, count=2, values=(40, 140), shape=(24, 32, 3))
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        profile = tmp_path / "profile.json"
        original = cli._fuse_stack
        placements = []

        def fuse(images, args):
            frame_storage.select_scratch(64)
            mapped = frame_storage.store_frame(np.zeros((8, 8), np.uint8), prefer_ram=False)
            placements.append(mapped.filename)
            return original(images, args)

        monkeypatch.setattr(cli, "_fuse_stack", fuse)
        code = _storage_cli(monkeypatch, tmp_path, "-i", str(stack), "-o", str(tmp_path / "out.png"),
                            "--experimental", "-m", "dct", "--temp-dir", str(scratch),
                            "--profile-performance", str(profile))
        assert code == 0 and len(placements) == 1 and os.path.dirname(placements[0]) == str(scratch)
        assert json.loads(profile.read_text(encoding="utf-8"))["outcome"] == "completed"
        assert frame_storage.capture_scratch() is None


# ---------------------------------------------------------------------------
# CLI i18n
# ---------------------------------------------------------------------------

_GUARDED_MAIN = """
import os, runpy, sys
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
def i18n_command(tmp_path):
    env = sandbox_env(tmp_path, {"LC_ALL": "zh_CN.UTF-8", "LANG": "zh_CN.UTF-8", "LANGUAGE": "zh_CN"})
    desktop = Path(env["OPENFOCUS_DATA_DIR"]) / "settings.ini"
    desktop.parent.mkdir(parents=True)
    desktop.write_text("[General]\nlanguage=de\n", encoding="utf-8")

    def run(*args, overrides=None):
        return subprocess.run(
            [sys.executable, "-c", _GUARDED_MAIN, str(ROOT / "main.py"), *map(str, args)],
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
def test_i18n_help_selection(i18n_command, selector, description, examples):
    result = i18n_command("--help", *selector)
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
def test_i18n_usage_errors(i18n_command, argv, expected):
    result = i18n_command(*argv)
    assert result.returncode == 2, result.stderr
    assert not result.stdout and expected in result.stderr


def test_i18n_missing_source_keeps_ndjson_english(i18n_command, tmp_path):
    missing = tmp_path / "missing.png"
    result = i18n_command("--language", "fr", "--input", missing, "--output", tmp_path / "out.png",
                          "--method", "openfocus_a", "--json-progress")
    assert result.returncode == 1, result.stderr
    assert f"erreur : Entrée introuvable : {missing}" in result.stderr
    start, error, done = map(json.loads, result.stdout.splitlines())
    assert start == {"event": "start", "version": app_display_version(), "mode": "single",
                     "method": "openfocus_a", "align": "none"}
    assert error == {"event": "error", "code": "processing_error", "message": f"Input not found: {missing}"}
    assert isinstance(done.pop("duration_s"), (int, float))
    assert done == {"event": "done", "ok": False, "mode": "single", "exit_code": 1, "code": "processing_error"}


def test_i18n_missing_ffmpeg_keeps_ndjson_english(i18n_command, tmp_path):
    result = i18n_command("--language=es", "--input", tmp_path / "input.png", "--video-out",
                          tmp_path / "result.mp4", "--json-progress", overrides={
                              "PATH": str(tmp_path), "IMAGEIO_FFMPEG_EXE": str(tmp_path / "missing.exe"),
                          })
    assert result.returncode == 1, result.stderr
    assert "La exportación de la pila a vídeo requiere FFmpeg" in result.stderr and "IMAGEIO_FFMPEG_EXE" in result.stderr
    start, error, done = map(json.loads, result.stdout.splitlines())
    assert start["event"] == "start" and done["exit_code"] == 1
    assert error == {"event": "error", "code": "processing_error", "message": (
        "Stack video export requires FFmpeg. Install FFmpeg and add it to PATH, "
        "or set IMAGEIO_FFMPEG_EXE to its executable.")}


def test_i18n_localized_still_and_video_keep_machine_contract(i18n_command, tmp_path):
    from core.stack_video_export import available_video_codecs, find_ffmpeg_exe

    ffmpeg = find_ffmpeg_exe()
    if not ffmpeg or "mjpeg" not in available_video_codecs("avi", ffmpeg_exe=ffmpeg):
        pytest.skip("FFmpeg MJPEG encoder unavailable")
    paths = [tmp_path / f"frame-{i}.png" for i in range(2)]
    frame = make_textured_frame((64, 80, 3), seed=65)
    for i, path in enumerate(paths):
        assert cv2.imwrite(str(path), np.roll(frame, 3 * i, axis=1))
    still, video, summary = (tmp_path / name for name in ("fused.png", "stack.avi", "summary.json"))
    result = i18n_command("--language=ko", "--input", *paths, "--output", still, "--video-out", video,
                          "--video-codec", "mjpeg", "--method", "openfocus_a", "--cpu", "--threads", 1,
                          "--json-progress", "--json", summary, overrides={"IMAGEIO_FFMPEG_EXE": ffmpeg})
    assert result.returncode == 0, result.stderr
    outputs = [str(still), str(video)]
    assert json.loads(summary.read_text(encoding="utf-8")) == {
        "mode": "single", "method": "openfocus_a", "align": "none", "frames": 2,
        "input": list(map(str, paths)), "output": str(still), "outputs": outputs, "video_out": str(video),
    }
    events = list(map(json.loads, result.stdout.splitlines()))
    assert [e for e in events if e["event"] == "save"] == [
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


def test_i18n_catalog_covers_shipped_packs_with_matching_placeholders():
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


# ---------------------------------------------------------------------------
# Native camera-linear DNG CLI
# ---------------------------------------------------------------------------

def _write_tiff_named_dng(path: Path, pixels, metadata):
    from utils.linear_dng import write_linear_dng

    temporary = path.with_suffix(".dng")
    write_linear_dng(temporary, pixels, metadata)
    temporary.replace(path)


def _native_args(paths, output):
    return ["--native-raw", "--input", *(str(p) for p in paths),
            "--output", str(output), "--experimental", "--method", "guided_filter", "--cpu",
            "--threads", "1", "--no-exposure-match"]


@pytest.fixture
def native_stack(tmp_path):
    pytest.importorskip("rawpy")
    pytest.importorskip("PyQt6.QtCore")
    from utils.linear_dng import LinearDNGMetadata, write_linear_dng

    folder = tmp_path / "相机 stack"
    folder.mkdir()
    metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275), (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), "Example", "Camera")
    y, x = np.indices((128, 128))
    pixels = np.stack((2000 + x * 40, 5000 + y * 40, 10000 + (x + y) * 30), axis=2).astype(np.uint16)
    paths = [folder / "一.dng", folder / "二.tiff"]
    write_linear_dng(paths[0], pixels, metadata)
    _write_tiff_named_dng(paths[1], pixels, metadata)
    return folder, paths, pixels, metadata


class TestCliNativeRaw:
    def test_native_cli_dng_and_developed_tiff(self, native_stack, tmp_path):
        import tifffile
        from utils.image_utils import srgb_icc_profile
        from utils.linear_dng import develop_linear

        _, paths, _, metadata = native_stack
        dng, tiff = tmp_path / "融合.dng", tmp_path / "显影.tiff"
        assert run_cli(_native_args(paths, dng)) == 0 and run_cli(_native_args(paths, tiff)) == 0
        with tifffile.TiffFile(dng) as source:
            page = source.pages[0]
            assert page.photometric.value == 34892 and page.bitspersample == 16
            assert page.tags[271].value == metadata.camera_make and page.tags[272].value == metadata.camera_model
            linear = page.asarray()[:, :, ::-1]
        with tifffile.TiffFile(tiff) as result:
            assert result.pages[0].tags[34675].value == srgb_icc_profile()
            developed = result.pages[0].asarray()[:, :, ::-1]
        assert developed.dtype == np.uint16
        np.testing.assert_allclose(developed, develop_linear(linear, metadata), atol=4)

    @pytest.mark.parametrize("change", [{"camera_model": "Other"}, {"as_shot_neutral": (0.7, 1.0, 0.8)}])
    def test_native_cli_rejects_incompatible_camera_and_preserves_sources(self, native_stack, tmp_path, capsys, change):
        from locales import trans

        _, paths, pixels, metadata = native_stack
        _write_tiff_named_dng(paths[1], pixels, replace(metadata, **change))
        originals = [path.read_bytes() for path in paths]
        output = tmp_path / "result.dng"
        assert run_cli(_native_args(paths, output)) != 0 and not output.exists()
        assert [path.read_bytes() for path in paths] == originals
        assert trans.t("linear_raw_mismatch") in capsys.readouterr().err
        assert run_cli(_native_args(paths, paths[0])) != 0 and paths[0].read_bytes() == originals[0]

    def test_native_cli_rejects_ordinary_tiff_and_rgb_dng_export(self, native_stack, tmp_path):
        import tifffile

        _, paths, pixels, _ = native_stack
        ordinary = tmp_path / "普通.tiff"
        tifffile.imwrite(ordinary, pixels, photometric="rgb")
        output = tmp_path / "result.dng"
        assert run_cli(_native_args([paths[0], ordinary], output)) != 0
        assert run_cli(["--input", str(paths[0]), str(ordinary), "--output", str(output)]) != 0
        assert not output.exists()

    def test_native_batch_produces_dng_and_tiff(self, native_stack, tmp_path):
        import tifffile
        from utils.image_utils import srgb_icc_profile

        folder, _, _, _ = native_stack
        output = tmp_path / "results"
        common = ["--native-raw", "--input", str(folder), "--output-dir", str(output),
                  "--experimental", "--method", "guided_filter", "--cpu", "--threads", "1", "--no-exposure-match"]
        assert run_cli(common) == 0 and (output / f"{folder.name}.dng").exists()
        assert run_cli(common + ["--native-batch-format", "tiff"]) == 0
        original = tifffile.imread(output / f"{folder.name}.tiff")
        assert original.dtype == np.uint16
        config = tmp_path / "batch.json"
        config.write_text(json.dumps({folder.name: {
            "watermark": "OpenFocus", "watermark_size": 10, "watermark_opacity": 0.6,
        }}), encoding="utf-8")
        assert run_cli(common + ["--config", str(config), "--dry-run"]) == 2
        ignored = tmp_path / "ignored.dng"
        assert run_cli(common + ["--native-batch-format", "tiff", "--config", str(config),
                                 "--output", str(ignored)]) == 0
        assert not ignored.exists()
        with tifffile.TiffFile(output / f"{folder.name}.tiff") as marked:
            assert marked.pages[0].tags[34675].value == srgb_icc_profile()
            pixels = marked.pages[0].asarray()
        assert pixels.dtype == np.uint16 and not np.array_equal(pixels, original)

    def test_native_cli_rejects_unsafe_options_and_summary_overwrite(self, native_stack, tmp_path):
        _, paths, _, _ = native_stack
        original = paths[0].read_bytes()
        output = tmp_path / "result.dng"
        for extra in (["--group-size", "2"], ["--scale-bar"], ["--json", str(paths[0])]):
            assert run_cli(_native_args(paths, output) + extra) != 0
        assert paths[0].read_bytes() == original and not output.exists()

    def test_native_cli_warns_when_complex_profile_is_developed(self, tmp_path, monkeypatch, capsys):
        from types import SimpleNamespace
        from core.cli import _save_native
        from utils import linear_dng

        metadata = SimpleNamespace(profile_tags=((50936, "profile"),))
        pixels = np.full((8, 8, 3), 10000, dtype=np.uint16)
        monkeypatch.setattr(linear_dng, "develop_linear", lambda image, profile: image)
        _save_native(str(tmp_path / "developed.tiff"), pixels, metadata)
        assert "color is approximate" in capsys.readouterr().err

    def test_native_cli_save_native_dng_preserves_exif(self, tmp_path):
        import tifffile
        from PIL import Image
        from core.cli import _save_native
        from utils.linear_dng import LinearDNGMetadata

        metadata = LinearDNGMetadata(
            ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275), (-0.1013, 0.2415, 0.5509)),
            (1024 / 1853, 1.0, 1024 / 1667), "Example", "Camera")
        ex = Image.Exif()
        ex.endian = "<"
        ex[306] = "2026:10:15 18:21:27"
        ex[0x8769] = {0x9003: "2026:10:15 18:21:27", 0x8827: 400}
        output = tmp_path / "native.dng"
        _save_native(str(output), np.full((8, 8, 3), 10000, dtype=np.uint16), metadata, exif=ex.tobytes())
        with tifffile.TiffFile(output) as tif:
            assert tif.pages[0].tags[306].value == "2026:10:15 18:21:27"
            assert tif.pages[0].tags[34665].value["DateTimeOriginal"] == "2026:10:15 18:21:27"
            assert tif.pages[0].tags[34665].value["ISOSpeedRatings"] == 400

    @pytest.mark.parametrize("alignment", ["none", "ecc"])
    @pytest.mark.parametrize("tiled", [False, True])
    def test_native_cli_preserves_sensor_codes_and_depth_sources(
        self, native_stack, tmp_path, monkeypatch, alignment, tiled
    ):
        from core import cli, frame_storage, registration
        from core.source_frames import SourceFrame, resolve_frame

        _, paths, original, metadata = native_stack
        monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
        options = ["--align", alignment, "--tile-size", "32", "--tile-overlap", "4",
                   "--tile-threshold", "32", "--tile-enabled" if tiled else "--no-tile-enabled"]
        args = cli.build_parser().parse_args(_native_args(paths, tmp_path / "fused.dng") + options)
        frames, loaded_metadata = cli._load_native_stack([str(path) for path in paths], args)
        assert all(isinstance(frame, SourceFrame) for frame in frames)
        assert loaded_metadata.camera_model == metadata.camera_model

        registered = []

        def process(self, images, **kwargs):
            assert all(image.dtype == np.uint16 for image in images)
            for image in images:
                np.testing.assert_array_equal(image, original)
            registered.extend(images)
            return images

        monkeypatch.setattr(registration.ImageRegistration, "process", process)
        fused = cli._fuse_stack_admitted(frames, args)
        assert bool(registered) == (alignment != "none")
        assert fused.dtype == np.uint16 and fused.shape == original.shape
        np.testing.assert_allclose(fused, original, rtol=0, atol=4)
        for image in args._depth_frames:
            assert image.dtype == np.uint16
            np.testing.assert_array_equal(resolve_frame(image), original)


# ---------------------------------------------------------------------------
# Stack video export CLI
# ---------------------------------------------------------------------------

@pytest.fixture
def video_mini_stack(tmp_path):
    base = make_textured_frame((96, 128, 3), seed=63)
    frames = [np.roll(base, 4 * i, axis=1) for i in range(3)]
    paths = [tmp_path / f"frame-{i}.png" for i in range(len(frames))]
    for path, frame in zip(paths, frames):
        assert cv2.imwrite(str(path), frame)
    return frames, [str(path) for path in paths]


def _video_encoder(container, codec):
    from core import stack_video_export

    exe = stack_video_export.find_ffmpeg_exe()
    if codec not in stack_video_export.available_video_codecs(container, ffmpeg_exe=exe):
        pytest.skip(f"FFmpeg {codec} encoder unavailable")
    return exe


@pytest.mark.usefixtures("isolated_process_env")
class TestCliVideoExport:
    def test_cli_video_matches_desktop_options(self, qapp, tmp_path, video_mini_stack):
        from PyQt6.QtCore import QSettings
        from core import cli
        from ui.workers import VideoSaverWorker
        from dialogs.stack_video_export import StackVideoExportDialog
        from utils.watermark import normalize_config

        exe = _video_encoder("mp4", "h264")
        frames, paths = video_mini_stack
        cli_path, summary = tmp_path / "cli.mp4", tmp_path / "summary.json"
        result = run_cli_subprocess(
            "--input", *paths, "--video-out", str(cli_path), "--video-source", "original",
            "--video-fps", "12.5", "--video-codec", "h264", "--video-quality", "compact",
            "--video-playback", "reverse", "--watermark", "OpenFocus", "--watermark-size", "10",
            "--json", str(summary), "--json-progress",
        )
        assert result.returncode == cli.EXIT_OK, result.stderr
        assert json.loads(summary.read_text(encoding="utf-8"))["outputs"] == [str(cli_path)]
        events = [json.loads(line) for line in result.stdout.splitlines()]
        assert events[-1]["outputs"] == [str(cli_path)] and events[-1]["ok"]

        settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
        dialog = StackVideoExportDialog(target_type="input", frame_count=len(frames),
                                        source_size=(128, 96), settings=settings)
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
        assert len(actual) == len(expected) == 3 and (fps, desktop_fps, width, height) == (12.5, 12.5, 128, 96)
        for frame, reference in zip(actual, expected):
            np.testing.assert_array_equal(frame, reference)
        inspected = subprocess.run([exe, "-hide_banner", "-i", str(cli_path), "-f", "null", "-"],
                                   capture_output=True, text=True, timeout=5, check=True)
        assert "Video: h264" in inspected.stderr and "Audio:" not in inspected.stderr

    def test_cli_rendered_video_contains_registered_frames(self, tmp_path, video_mini_stack):
        from core import cli

        _video_encoder("avi", "mjpeg")
        _, paths = video_mini_stack
        original, rendered = tmp_path / "original.avi", tmp_path / "rendered.avi"
        assert cli.run_cli(["--input", *paths, "--video-out", str(original)]) == cli.EXIT_OK
        assert cli.run_cli(["--input", *paths, "--video-out", str(rendered), "--video-source", "rendered",
                            "--align", "ecc", "--cpu", "--threads", "1"]) == cli.EXIT_OK
        originals, fps, _, _ = _read_video_frames(original)
        registered, rendered_fps, _, _ = _read_video_frames(rendered)
        assert len(originals) == len(registered) == 3 and fps == rendered_fps == 15.0

        def center_difference(seq):
            center = [frame[24:72, 32:96].astype(np.float32) for frame in seq]
            return np.mean(np.abs(center[0] - center[-1]))

        assert center_difference(registered) < center_difference(originals) * 0.25

    def test_cli_video_can_accompany_still(self, tmp_path, video_mini_stack):
        from core import cli

        _video_encoder("avi", "mjpeg")
        _, paths = video_mini_stack
        still, video = tmp_path / "fused.png", tmp_path / "stack.avi"
        result = run_cli_subprocess("--input", *paths, "--output", str(still), "--video-out", str(video),
                                    "--method", "openfocus_a", "--cpu", "--threads", "1", "--json-progress")
        assert result.returncode == cli.EXIT_OK, result.stderr
        assert json.loads(result.stdout.splitlines()[-1])["outputs"] == [str(still), str(video)]
        assert cv2.imread(str(still)).shape == (96, 128, 3) and len(_read_video_frames(video)[0]) == 3

    def test_cli_video_cannot_replace_input_video(self, tmp_path, capsys):
        from core import cli

        video = tmp_path / "source.mp4"
        video.write_bytes(b"preserve the input")
        assert cli.run_cli(["--input", str(video), "--video-out", str(video)]) == cli.EXIT_USAGE
        assert "would overwrite an input" in capsys.readouterr().err
        assert video.read_bytes() == b"preserve the input"

    def test_cli_video_missing_ffmpeg_fails_before_opening_input(self, tmp_path, monkeypatch, capsys):
        from core import cli, stack_video_export

        monkeypatch.setattr(stack_video_export, "find_ffmpeg_exe", lambda: None)
        output = tmp_path / "video.mp4"
        assert cli.run_cli(["--input", str(tmp_path / "missing"), "--video-out", str(output)]) == cli.EXIT_ERROR
        err = capsys.readouterr().err
        assert "Install FFmpeg" in err and "IMAGEIO_FFMPEG_EXE" in err and not output.exists()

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
        (["--video-out", "movie.mp4", "--exposure-reference-frame", "1"], "requires a still image --output"),
    ])
    def test_cli_video_usage_guards(self, flags, diagnostic, capsys):
        from core import cli

        assert cli.run_cli(["--input", "missing", *flags]) == cli.EXIT_USAGE
        assert diagnostic in capsys.readouterr().err

    def test_cli_video_max_edge_and_per_frame_watermark_context(self, tmp_path, video_mini_stack, monkeypatch):
        from core import cli, stack_video_export
        from core.exif_macros import expand_exif_macros

        _video_encoder("avi", "mjpeg")
        _, paths = video_mini_stack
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
        assert cli.run_cli([
            "--input", *paths, "--video-out", str(out_video),
            "--video-max-edge", "100", "--watermark", "{filename} #{value}", "--watermark-size", "12",
        ]) == cli.EXIT_OK
        frames, _fps, width, height = _read_video_frames(out_video)
        assert len(frames) == 3 and max(width, height) == 100 and len(seen_contexts) == 3
        assert [ctx[1] for ctx in seen_contexts] == [1, 2, 3]
        assert [expand_exif_macros("{filename} #{value}", meta, value=val) for meta, val in seen_contexts] == [
            "frame-0.png #1", "frame-1.png #2", "frame-2.png #3",
        ]

    def test_cli_video_help(self, capsys):
        from core import cli

        with pytest.raises(SystemExit) as stopped:
            cli.run_cli(["--help"])
        assert stopped.value.code == 0
        help_text = capsys.readouterr().out
        assert "--video-out sweep.mp4 --video-fps 24" in help_text
        assert "Video export is silent and requires FFmpeg" in help_text


def test_cli_sensor_denoise_runs_once_on_the_fused_output(tmp_path, monkeypatch):
    from core import cli
    from utils import sensor_cleanup

    paths = _write_flat_stack(tmp_path / "stack", count=2, values=(30, 31), shape=(16, 16, 3))
    frames = [cv2.imread(path, cv2.IMREAD_UNCHANGED) for path in paths]
    args = cli.build_parser().parse_args(["-i", "unused", "-o", "unused.png",
                                          "--experimental", "-m", "dct"])
    baseline = cli._fuse_stack_admitted([frame.copy() for frame in frames], args)
    expected = sensor_cleanup.cleanup_sensor_image(baseline, sensor_denoise=True)
    args.sensor_denoise = True
    calls = []
    cleanup = sensor_cleanup.cleanup_sensor_image
    monkeypatch.setattr(sensor_cleanup, "cleanup_sensor_image",
                        lambda img, *a, **k: (calls.append(int(img[0, 0, 0])), cleanup(img, *a, **k))[1])
    result = cli._fuse_stack_admitted([frame.copy() for frame in frames], args)
    assert calls == [int(baseline[0, 0, 0])]
    np.testing.assert_array_equal(result, expected)


def test_cli_grouped_sensor_denoise_runs_once_on_the_combined_output(tmp_path, monkeypatch):
    from core import cli
    from utils import sensor_cleanup

    paths = _write_flat_stack(tmp_path / "stack", count=4, values=(30, 31, 32, 33), shape=(16, 16, 3))
    args = cli.build_parser().parse_args(["-i", str(tmp_path / "stack"), "-o", str(tmp_path / "out.png"),
                                          "--experimental", "-m", "dct", "--group-size", "2",
                                          "--sensor-denoise"])
    calls = []
    cleanup = sensor_cleanup.cleanup_sensor_image
    monkeypatch.setattr(sensor_cleanup, "cleanup_sensor_image",
                        lambda img, *a, **k: (calls.append(int(img[0, 0, 0])), cleanup(img, *a, **k))[1])
    cli._fuse_grouped(paths, args)
    assert len(calls) == 1


@pytest.mark.parametrize("failing_step", ["setup_logging", "log_session_start"])
def test_run_cli_restores_machine_stdout_when_logging_initialization_fails(monkeypatch, failing_step):
    import core.cli as cli
    from core._cli import runtime as cli_runtime
    from utils import logging_setup

    machine_stream = object()
    monkeypatch.setattr(sys, "stdout", machine_stream)
    monkeypatch.setattr(cli, "_machine_stream", None)
    monkeypatch.setattr(cli_runtime, "_flush_telemetry", lambda: None)
    monkeypatch.setattr(logging_setup, "setup_logging", lambda: None)
    monkeypatch.setattr(logging_setup, "log_session_start", lambda: None)

    def fail():
        raise RuntimeError(f"{failing_step} failed")

    monkeypatch.setattr(logging_setup, failing_step, fail)
    with pytest.raises(RuntimeError, match=f"{failing_step} failed"):
        cli.run_cli(["--json-progress"])
    assert sys.stdout is machine_stream
    assert cli._machine_stream is None
