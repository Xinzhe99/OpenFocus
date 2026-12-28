"""Native GUI project interchange guard tests (skipped without a native build)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import tifffile

from constants import TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from core.algorithms import desktop_registration_parameters, registration_algorithms
import core.native_gui as native_gui
from utils.project_file import validate_project


def _guard_executable() -> Path:
    configured = os.environ.get("OPENFOCUS_NATIVE_GUI_PROJECT_GUARD_TEST", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    candidates: list[Path] = []
    native = os.environ.get("OPENFOCUS_NATIVE_GUI", "").strip()
    if native:
        exe = Path(native)
        candidates.append(exe.with_name("openfocus-gui-project-guard-test" + exe.suffix))
    try:
        exe = native_gui.find_native_gui_executable()
        candidates.append(exe.with_name("openfocus-gui-project-guard-test" + exe.suffix))
    except FileNotFoundError:
        pass
    root = Path(__file__).resolve().parents[1]
    for folder in (".tmp/build-gui-agent13", ".tmp/build-gui-gcc13", ".tmp/build-gui", "build/native", "build/native-gui"):
        candidates.append(root / folder / "openfocus-gui-project-guard-test.exe")
        candidates.append(root / folder / "openfocus-gui-project-guard-test")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    pytest.skip("native project guard test executable is not built")


def _run_env() -> dict[str, str]:
    env = os.environ.copy()
    plugin_path = env.get("QT_PLUGIN_PATH", "")
    if plugin_path:
        qt_bin = Path(plugin_path).parent / "bin"
        if qt_bin.is_dir():
            env["PATH"] = str(qt_bin) + os.pathsep + env.get("PATH", "")
    return env


def _run_guard(*args: str | Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(_guard_executable()), *(str(arg) for arg in args)],
        env=_run_env(), capture_output=True, text=True, timeout=20,
    )


def _default_registrations() -> dict:
    return {spec.id: desktop_registration_parameters(spec.id, {}) for spec in registration_algorithms()}


def _base_project(tmp_path: Path) -> dict:
    folder = tmp_path / "stack"
    folder.mkdir()
    sources = []
    for index in range(2):
        path = folder / f"f{index:02d}.tif"
        tifffile.imwrite(path, np.full((8, 8, 3), 100 + index * 20, dtype=np.uint16), photometric="rgb")
        sources.append(str(path))
    settings = {
        "fusion_method": "openfocus_b",
        "alignment_method": "none",
        "defect_mask_path": "",
        "base_frame_correct": False,
        "exposure_match": False,
        "current_index": -1,
        "excluded_frames": [],
        "stack_reverse_order": False,
        "sharpen_output": False,
        "sharpen_strength": 100,
        "sensor_denoise": False,
        "exposure_match_rgb": False,
        "exposure_reference_index": None,
        "auto_defect_repair": False,
        "thread_count": 0,
        "tile_enabled": True,
        "tile_block_size": TILE_BLOCK_SIZE,
        "tile_overlap": TILE_OVERLAP,
        "tile_threshold": TILE_THRESHOLD,
        "reg_downscale_width": 1024,
        "ai_batch_size": 2,
        "method_parameters": {"openfocus_b": {"radius": 8, "smoothing": 4.0, "feather": 3}},
        "registration_parameters": _default_registrations(),
        "brightness_by_method": {"base_correct": {}, "exposure_match": {}},
    }
    return {
        "openfocus_project": 4,
        "app_version": "2.2.3",
        "sources": sources,
        "source_folders": [str(folder), str(folder)],
        "scale_factor": 1.0,
        "source_px_um": None,
        "linear_raw": False,
        "settings": settings,
        "labels": {},
        "frame_order": [
            {"source": 0, "name": "f00.tif", "page": None, "scale": 1.0, "transforms": []},
            {"source": 1, "name": "f01.tif", "page": None, "scale": 1.0, "transforms": []},
        ],
        "source_transforms": [],
        "unrecoverable_source_changes": [],
        "owned_sidecars": [],
    }


def _set(path: tuple, value):
    def mutate(root: dict) -> None:
        target = root
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


def _set_registration_iterations(root: dict) -> None:
    root["settings"]["registration_parameters"]["ecc"]["iterations"] = 60


def _set_brightness(root: dict) -> None:
    root["settings"]["brightness_by_method"]["base_correct"]["openfocus_b"] = False


CASES = [
    ("fusion_mask", _set(("frame_order", 0, "fusion_mask"), [{"x": 0.5, "y": 0.5}]), "fusion_mask"),
    ("scale", _set(("frame_order", 0, "scale"), 0.5), "scale"),
    ("snapshot_scale", _set(("frame_order", 0, "snapshot_scale"), 0.5), "snapshot_scale"),
    ("page", _set(("frame_order", 0, "page"), -1), "page"),
    ("source_px_um", _set(("source_px_um",), 0.25), "source_px_um"),
    ("sharpen_strength", _set(("settings", "sharpen_strength"), 201), "sharpen_strength"),
    ("defect_mask_sha256", _set(("settings", "defect_mask_sha256"), "a" * 64), "defect_mask_sha256"),
    ("exposure_reference_index", _set(("settings", "exposure_reference_index"), 0), "exposure_reference_index"),
    ("tile_enabled", _set(("settings", "tile_enabled"), False), "tile_enabled"),
    ("tile_block_size", _set(("settings", "tile_block_size"), 512), "tile_block_size"),
    ("tile_overlap", _set(("settings", "tile_overlap"), 64), "tile_overlap"),
    ("tile_threshold", _set(("settings", "tile_threshold"), 1024), "tile_threshold"),
    ("reg_downscale_width", _set(("settings", "reg_downscale_width"), 512), "reg_downscale_width"),
    ("ai_batch_size", _set(("settings", "ai_batch_size"), 4), "ai_batch_size"),
    ("brightness_by_method", _set_brightness, "brightness_by_method"),
    ("registration_parameters", _set_registration_iterations, "registration_parameters"),
    ("current_index", _set(("settings", "current_index"), 0), "current_index"),
    ("recovery_document", _set(("recovery_document",), {"version": 1, "project_path": "x", "dirty": True}), "recovery"),
    ("retouch_session", _set(("retouch_session",), {"version": 1}), "resumable retouch"),
    ("unknown_root", _set(("unknown_root_field",), 1), "unknown_root_field"),
    ("project_version", _set(("openfocus_project",), 5), "version"),
    ("owned_sidecars", _set(("owned_sidecars",), ["source.tif"]), "sidecars"),
]


@pytest.mark.parametrize("field,mutate,error_token", CASES, ids=[case[0] for case in CASES])
def test_python_default_project_roundtrips_and_nondefault_field_is_rejected(
        tmp_path: Path, field: str, mutate, error_token: str):
    project = _base_project(tmp_path)
    base_path = tmp_path / "default.ofproj"
    base_path.write_text(json.dumps(project), encoding="utf-8")
    base_result = _run_guard("validate", base_path)
    assert base_result.returncode == 0, base_result.stdout + base_result.stderr

    mutated = copy.deepcopy(project)
    mutate(mutated)
    mutated_path = tmp_path / f"{field}.ofproj"
    mutated_path.write_text(json.dumps(mutated), encoding="utf-8")
    result = _run_guard("validate", mutated_path)
    assert result.returncode == 1, result.stdout + result.stderr
    assert error_token in result.stdout, result.stdout


def test_supported_render_settings_fields_roundtrip(tmp_path: Path):
    project = _base_project(tmp_path)
    project["settings"]["stack_reverse_order"] = True
    project["settings"]["base_frame_correct"] = True
    project["settings"]["sharpen_output"] = True
    project["settings"]["sharpen_strength"] = 123
    project["frame_order"] = [
        {"source": 0, "name": "f00.tif"},
        {"source": 1, "name": "f01.tif"},
    ]
    input_path = tmp_path / "supported.ofproj"
    input_path.write_text(json.dumps(project), encoding="utf-8")
    validated = _run_guard("validate", input_path)
    assert validated.returncode == 0, validated.stdout + validated.stderr
    saved_path = tmp_path / "supported-saved.ofproj"
    saved = _run_guard("save-defaults", input_path, saved_path)
    assert saved.returncode == 0, saved.stdout + saved.stderr
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    assert data["settings"]["stack_reverse_order"] is True
    assert data["settings"]["base_frame_correct"] is True
    assert data["settings"]["sharpen_output"] is True
    assert data["settings"]["sharpen_strength"] == 123
    assert _run_guard("validate", saved_path).returncode == 0
    ok, error, _ = validate_project(str(saved_path), require_sources=True)
    assert ok, error


def test_multipage_frame_order_page_is_preserved_by_native_guard(tmp_path: Path):
    project = _base_project(tmp_path)
    project["frame_order"][0]["page"] = 1
    project["frame_order"][1]["page"] = 0
    input_path = tmp_path / "multipage.ofproj"
    input_path.write_text(json.dumps(project), encoding="utf-8")
    assert _run_guard("validate", input_path).returncode == 0
    saved_path = tmp_path / "multipage-saved.ofproj"
    saved = _run_guard("save-defaults", input_path, saved_path)
    assert saved.returncode == 0, saved.stdout + saved.stderr
    data = json.loads(saved_path.read_text(encoding="utf-8"))
    assert [frame["page"] for frame in data["frame_order"]] == [1, 0]


def test_watermark_macros_support_single_and_tiled_and_reject_wrong_case(tmp_path: Path):
    project = _base_project(tmp_path)
    style = {
        "text": "{filename} F{frames} {camera}",
        "mode": "tiled",
        "angle": -20.0,
        "density": "dense",
        "position": "bottom_right",
        "opacity": 0.28,
        "size_percent": 3.5,
        "color": "white",
        "font_family": "",
        "copyright_enabled": False,
        "copyright_position": "prefix",
        "custom_x": 0.95,
        "custom_y": 0.95,
    }
    for mode in ("single", "tiled"):
        project["settings"]["watermark"] = {
            **style,
            "mode": mode,
            "enabled": True,
            "targets": ["output"],
            "output": {**style, "mode": mode},
        }
        path = tmp_path / f"watermark_macro_{mode}.ofproj"
        path.write_text(json.dumps(project), encoding="utf-8")
        result = _run_guard("validate", path)
        assert result.returncode == 0, result.stdout + result.stderr
    for index, bad_text in enumerate(("{FILENAME}", "{filename} {FILENAME}")):
        bad = copy.deepcopy(project)
        for key in (bad["settings"]["watermark"], bad["settings"]["watermark"]["output"]):
            key["text"] = bad_text
        bad_path = tmp_path / f"watermark_bad_macro_{index}.ofproj"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        result = _run_guard("validate", bad_path)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "text" in result.stdout


def test_labels_macros_support_output_input_and_reject_wrong_case(tmp_path: Path):
    project = _base_project(tmp_path)
    base_label = {
        "enabled": True, "starting_value": 1, "interval": 1,
        "x_location": 4, "y_location": 28, "font_size": 14,
        "font_family": "Arial", "text": "", "range": "All",
        "frame_ids": None, "output_id": "", "transparent_bg": True,
        "bg_color": [0, 0, 0], "font_color": [255, 255, 255],
        "extract_time_from_filename": True,
    }
    project["labels"] = {"version": 2, "labels_v2": [
        {**base_label, "label_id": "out", "target": "output", "target_stack": 1,
         "format": "{filename} {camera} {date} {value}"},
        {**base_label, "label_id": "in", "target": "input", "target_stack": 0,
         "format": "{date_compact} {time_short} {value}"},
    ]}
    path = tmp_path / "labels_macro.ofproj"
    path.write_text(json.dumps(project), encoding="utf-8")
    result = _run_guard("validate", path)
    assert result.returncode == 0, result.stdout + result.stderr
    for index, bad_format in enumerate((
            "{FILENAME}", "{filename} {FILENAME}", "{bogus}", "{filename", "}")):
        bad = copy.deepcopy(project)
        bad["labels"]["labels_v2"][0]["format"] = bad_format
        bad_path = tmp_path / f"labels_bad_macro_{index}.ofproj"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        result = _run_guard("validate", bad_path)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "macro" in result.stdout.lower() or "label" in result.stdout.lower()


def test_native_save_defaults_validate_with_python(tmp_path: Path):
    project = _base_project(tmp_path)
    settings = project["settings"]
    for key in (
        "source_px_um", "tile_enabled", "tile_block_size", "tile_overlap", "tile_threshold",
        "reg_downscale_width", "ai_batch_size", "sharpen_strength", "defect_mask_sha256",
        "exposure_reference_index", "current_index", "registration_parameters", "brightness_by_method",
    ):
        if key in settings:
            settings.pop(key)
    project.pop("source_px_um")
    project["owned_sidecars"] = None
    for frame in project["frame_order"]:
        for key in ("page", "scale", "transforms"):
            frame.pop(key, None)
    settings["registration_parameters"] = {}
    settings["brightness_by_method"] = {}
    settings["native_gui_tone"] = {"version": 1}
    settings["native_gui_brush"] = {"version": 1, "strokes": []}
    native_input = tmp_path / "native-input.ofproj"
    native_input.write_text(json.dumps(project), encoding="utf-8")
    saved_path = tmp_path / "native-saved.ofproj"

    result = _run_guard("save-defaults", native_input, saved_path)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = json.loads(saved_path.read_text(encoding="utf-8"))

    assert saved["source_px_um"] is None
    assert saved["owned_sidecars"] == []
    for frame in saved["frame_order"]:
        assert frame["page"] is None
        assert frame["scale"] == 1.0
        assert frame["transforms"] == []
        assert "fusion_mask" not in frame
        assert "snapshot_scale" not in frame
    saved_settings = saved["settings"]
    assert saved_settings["sharpen_strength"] == 100
    assert saved_settings["defect_mask_sha256"] == ""
    assert saved_settings["exposure_reference_index"] is None
    assert saved_settings["tile_enabled"] is True
    assert saved_settings["tile_block_size"] == TILE_BLOCK_SIZE
    assert saved_settings["tile_overlap"] == TILE_OVERLAP
    assert saved_settings["tile_threshold"] == TILE_THRESHOLD
    assert saved_settings["reg_downscale_width"] == 1024
    assert saved_settings["ai_batch_size"] == 2
    assert saved_settings["current_index"] == -1
    assert saved_settings["stack_reverse_order"] is False
    assert saved_settings["base_frame_correct"] is False
    assert saved_settings["sharpen_output"] is False
    assert saved_settings["brightness_by_method"] == {"base_correct": {}, "exposure_match": {}}
    assert saved_settings["registration_parameters"] == _default_registrations()
    assert saved_settings["native_gui_tone"] == {"version": 1}
    assert saved_settings["native_gui_brush"] == {"version": 1, "strokes": []}

    validate_result = _run_guard("validate", saved_path)
    assert validate_result.returncode == 0, validate_result.stdout + validate_result.stderr
    ok, error, state = validate_project(str(saved_path), require_sources=True)
    assert ok, error
    assert state["source_px_um"] is None
    assert state["settings"]["registration_parameters"] == _default_registrations()
    assert state["settings"]["tile_enabled"] is True
    assert state["settings"]["native_gui_tone"] == {"version": 1}
    assert state["settings"]["native_gui_brush"] == {"version": 1, "strokes": []}
