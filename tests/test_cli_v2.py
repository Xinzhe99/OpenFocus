"""Tests for OpenFocus CLI v2 subcommands, shortcuts, stdout JSON, and compatibility."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import cli


def _make_stack(directory: Path, count: int = 3, shape: tuple[int, int] = (48, 64)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    h, w = shape
    for idx in range(count):
        img = np.full((h, w, 3), 30 + idx * 15, dtype=np.uint8)
        x0 = (w // count) * idx
        x1 = min(w, x0 + w // count)
        for row in range(0, h, 2):
            img[row, x0:x1] = 220
        assert cv2.imwrite(str(directory / f"frame_{idx:02d}.png"), img)
    return directory


def test_fuse_subcommand_defaults_to_openfocus_align_and_auto_filename(tmp_path, monkeypatch, capsys):
    stack = _make_stack(tmp_path / "stack")
    work = tmp_path / "out_cwd"
    work.mkdir()
    monkeypatch.chdir(work)

    rc = cli.run_cli(["fuse", str(stack), "-m", "openfocus_a", "-r", "1", "-s", "1", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["method"] == "openfocus_a"
    assert payload["align"] == "openfocus"
    assert payload["fusion_parameters"] == {"radius": 1, "smoothing": 1.0}
    out_file = Path(payload["output"])
    assert out_file.is_file()
    assert re.fullmatch(r"\d{8}_\d{6}_OpenFocusA_R1_S1\.png", out_file.name)


def test_fuse_shortcut_param_precedence_and_validation(tmp_path, capsys):
    stack = _make_stack(tmp_path / "stack")
    out = tmp_path / "out.png"

    # Explicit --param wins over -r/-s shortcuts
    rc = cli.run_cli(["fuse", str(stack), "-o", str(out), "-m", "openfocus_b",
                      "-r", "4", "-s", "2", "--param", "radius=6", "--dry-run", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["fusion_parameters"]["radius"] == 6
    assert payload["fusion_parameters"]["smoothing"] == 2.0

    # Incompatible shortcut on openfocus_c emits structured JSON error to stdout
    rc_bad = cli.run_cli(["fuse", str(stack), "-o", str(out), "-m", "openfocus_c", "-r", "4", "--json"])
    assert rc_bad == cli.EXIT_USAGE
    err = json.loads(capsys.readouterr().out)
    assert err["schema"] == "openfocus/error/1"
    assert err["ok"] is False
    assert err["exit_code"] == cli.EXIT_USAGE
    assert err["error"]["code"] == "usage_error"
    assert "--radius" in err["error"]["message"]


def test_fuse_missing_input_emits_structured_json_error(capsys):
    rc = cli.run_cli(["fuse", "--json"])
    assert rc == cli.EXIT_USAGE
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "usage_error"


def test_batch_subcommand_defaults_to_openfocus_align_and_stdout_json(tmp_path, capsys):
    s1 = _make_stack(tmp_path / "stackA")
    s2 = _make_stack(tmp_path / "stackB")
    out_dir = tmp_path / "results"
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"stackA": {"method": "openfocus_a", "radius": 1, "smoothing": 1}}), encoding="utf-8")

    rc = cli.run_cli(["batch", str(s1), str(s2), "-d", str(out_dir), "--config", str(cfg),
                      "--dry-run", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["align"] == "openfocus"
    assert payload["mode"] == "batch"


def test_inspect_subcommand_json_and_human(tmp_path, capsys):
    stack = _make_stack(tmp_path / "specimen", count=4, shape=(40, 60))

    rc = cli.run_cli(["inspect", str(stack), "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openfocus/inspect/1"
    assert payload["ok"] is True
    assert payload["input_kind"] == "folder"
    assert payload["frame_count"] == 4
    assert payload["width"] == 60 and payload["height"] == 40
    assert payload["bit_depth"] == 8
    assert payload["uniform_size"] is True

    rc_human = cli.run_cli(["inspect", str(stack)])
    assert rc_human == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "4 frames" in out and "60x40" in out

    rc_missing = cli.run_cli(["inspect", str(tmp_path / "nope"), "--json"])
    assert rc_missing == cli.EXIT_ERROR
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False and err["error"]["code"] == "processing_error"


def test_preview_subcommand_renders_proxy_and_json(tmp_path, capsys):
    stack = _make_stack(tmp_path / "stack", count=4, shape=(80, 120))
    out = tmp_path / "preview.jpg"

    rc = cli.run_cli(["preview", str(stack), "-o", str(out), "-m", "openfocus_a",
                      "-r", "1", "-s", "1", "--size", "small", "-a", "none", "--cpu", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openfocus/preview/1"
    assert payload["ok"] is True
    assert Path(payload["output"]).is_file()
    assert payload["method"] == "openfocus_a"
    assert payload["parameters"] == {"radius": 1, "smoothing": 1.0}
    assert payload["frame_count"] == 4
    assert len(payload["depth_histogram"]) == 4


def test_doctor_subcommand_json_and_human(capsys):
    rc = cli.run_cli(["doctor", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openfocus/doctor/1"
    assert payload["ok"] is True
    assert "native_extension" in payload and "opencl" in payload and "packages" in payload

    rc_human = cli.run_cli(["doctor"])
    assert rc_human == cli.EXIT_OK
    out = capsys.readouterr().out
    assert "Native C++17 kernels:" in out


def test_doctor_json_stdout_pure_despite_stray_output(monkeypatch, capsys):
    from core._cli import inspect as inspect_mod

    def noisy_payload():
        # Simulate stray Python-level print and native fd-level noise (e.g. an
        # onnxruntime DirectML EP diagnostic) during doctor environment probing.
        print("*************** EP Error ***************")
        try:
            os.write(1, b"*************** EP Error ***************\n")
        except OSError:
            pass
        return {"schema": "openfocus/doctor/1", "ok": True}

    monkeypatch.setattr(inspect_mod, "doctor_payload", noisy_payload)

    rc = cli.run_cli(["doctor", "--json"])
    assert rc == cli.EXIT_OK
    captured = capsys.readouterr()
    payload = json.loads(captured.out)  # stray noise must never corrupt the envelope
    assert payload["schema"] == "openfocus/doctor/1"
    assert payload["ok"] is True
    assert "EP Error" not in captured.out
    assert "EP Error" in captured.err  # noise is preserved on stderr, not dropped


def test_describe_subcommand_filtering_and_error(capsys):
    rc = cli.run_cli(["describe"])
    assert rc == cli.EXIT_OK
    full = json.loads(capsys.readouterr().out)
    assert full["schema"] == "openfocus/describe/1"
    assert full["cli"]["default_subcommand_align"] == "openfocus"
    assert full["cli"]["legacy_flat_align"] == "none"
    assert {"fuse", "batch", "preview", "inspect", "video", "doctor"} <= set(full["cli"]["subcommands"])
    assert "fuse" in full["cli"]["subcommand_schemas"]

    rc_sub = cli.run_cli(["describe", "fuse", "--pretty"])
    assert rc_sub == cli.EXIT_OK
    sub = json.loads(capsys.readouterr().out)
    assert sub["subcommand"] == "fuse" and sub["default_align"] == "openfocus"

    rc_bad = cli.run_cli(["describe", "nonexistent"])
    assert rc_bad == cli.EXIT_USAGE
    err = json.loads(capsys.readouterr().out)
    assert err["ok"] is False and err["error"]["code"] == "usage_error"


def test_ctl_help_and_commands_require_no_gui(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENFOCUS_CONTROL_FILE", str(tmp_path / "missing.json"))
    assert cli.run_cli(["ctl", "--help"]) == cli.EXIT_OK
    help_text = capsys.readouterr().out
    assert "openfocus ctl commands" in help_text

    assert cli.run_cli(["ctl", "commands", "--pretty"]) == cli.EXIT_OK
    cmds = json.loads(capsys.readouterr().out)
    assert cmds["ok"] is True
    assert "render.start" in cmds["commands"]
    assert "render" in cmds["namespaces"]


def test_video_subcommand_help_and_dry_run(tmp_path, capsys):
    stack = _make_stack(tmp_path / "stack", count=3)
    out = tmp_path / "sweep.mp4"
    rc = cli.run_cli(["video", str(stack), "-o", str(out), "--fps", "24", "--dry-run", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["video_out"] == str(out)


def test_legacy_flat_cli_remains_backward_compatible_with_none_align(tmp_path, capsys):
    stack = _make_stack(tmp_path / "stack")
    out = tmp_path / "fused.png"
    summary = tmp_path / "summary.json"
    rc = cli.run_cli(["-i", str(stack), "-o", str(out), "-r", "2", "-s", "2",
                      "--dry-run", "--json", str(summary)])
    assert rc == cli.EXIT_OK
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["align"] == "none"

    capsys.readouterr()
    rc_stdout = cli.run_cli(["-i", str(stack), "-o", str(out), "-r", "2", "-s", "2",
                             "--dry-run", "--json"])
    assert rc_stdout == cli.EXIT_OK
    stdout_data = json.loads(capsys.readouterr().out)
    assert stdout_data["align"] == "none"
    assert stdout_data["fusion_parameters"]["radius"] == 2
    assert stdout_data["fusion_parameters"]["smoothing"] == 2.0


def test_argparse_usage_error_under_json_emits_structured_error_envelope(tmp_path, capsys):
    stack = _make_stack(tmp_path / "stack")
    rc = cli.run_cli(["fuse", str(stack), "--not-a-real-flag", "--json"])
    assert rc == cli.EXIT_USAGE
    err = json.loads(capsys.readouterr().out)
    assert err["schema"] == "openfocus/error/1"
    assert err["ok"] is False
    assert err["exit_code"] == cli.EXIT_USAGE
    assert err["command"] == "fuse"
    assert err["error"]["code"] == "usage_error"


def test_describe_auto_generates_options_from_spec_and_cli_import_is_lazy(capsys):
    import subprocess
    import sys

    rc = cli.run_cli(["describe", "fuse"])
    assert rc == cli.EXIT_OK
    fuse_schema = json.loads(capsys.readouterr().out)
    all_flags = {flag for opt in fuse_schema["options"] for flag in opt["flags"]}
    assert {"--radius", "-r", "--smoothing", "-s", "--json", "--method", "--align"} <= all_flags

    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys, core.cli; "
         "assert 'numpy' not in sys.modules; "
         "assert 'core._cli.fusion' not in sys.modules; "
         "assert 'core._cli.runner' not in sys.modules; "
         "print('LAZY_OK')"],
        capture_output=True, text=True, check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert "LAZY_OK" in probe.stdout


def test_preview_says_that_it_does_not_show_detail_at_edges(tmp_path, capsys):
    from core._cli.preview import _run_preview_command
    paths = []
    for index in range(3):
        paths.append(str(tmp_path / f"{index}.png"))
        assert cv2.imwrite(paths[-1], np.random.default_rng(index).integers(0, 255, (64, 64, 3), np.uint8))
    output = tmp_path / "preview.jpg"
    for asked in ([], ["--param", "edge_detail=true"]):
        assert _run_preview_command([*paths, "--method", "openfocus_b", *asked, "--cpu",
                                     "--output", str(output), "--json"]) == 0
        said = capsys.readouterr()
        assert ("edge_detail" in said.err) is bool(asked)       # nothing to say about the default
        assert json.loads(said.out)["parameters"]["edge_detail"] is False
    for method, wrong in (("openfocus_a", "false"), ("openfocus_b", '"false"')):
        assert _run_preview_command([*paths, "--method", method, "--param", f"edge_detail={wrong}", "--cpu",
                                     "--output", str(output)]) == 2
