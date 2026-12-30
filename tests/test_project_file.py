"""Project files (.ofproj), templates, and editor dirty-state contracts."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PyQt6")
cv2 = pytest.importorskip("cv2")

import main  # noqa: E402
from utils import project_file  # noqa: E402


class _Slider:
    def __init__(self, value=31):
        self._value = value

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value


def _window(paths, folder, scale=1.0):
    from core.algorithms import desktop_registration_parameters, resolve_fusion_parameters

    w = type("FakeWindow", (), {})()
    w._fusion, w._alignment = "guided_filter", "none"
    w.current_fusion_method = lambda: w._fusion
    w.current_alignment_method = lambda: w._alignment
    w.set_fusion_method = lambda code: setattr(w, "_fusion", code)
    w.set_alignment_method = lambda code: setattr(w, "_alignment", code)
    w._fusion_parameters_by_method, w._registration_parameters_by_method, w._brightness_by_method = {}, {}, {}
    w.fusion_parameters_for = lambda m, depth=False: resolve_fusion_parameters(m, w._fusion_parameters_by_method.get(m), depth=depth)
    w.registration_parameters_for = lambda m: desktop_registration_parameters(m, w._registration_parameters_by_method.get(m))
    w.set_fusion_parameters = lambda m, v: w._fusion_parameters_by_method.__setitem__(m, resolve_fusion_parameters(m, v))
    w.set_registration_parameters = lambda m, v: w._registration_parameters_by_method.__setitem__(m, desktop_registration_parameters(m, v))
    w.slider_smooth = _Slider()
    w.raw_images = [np.zeros((8, 8, 3), np.uint8) for _ in paths]
    w.image_filenames = [os.path.basename(p) for p in paths]
    w.image_source_paths = list(paths)
    w.current_folder_path, w.current_scale_factor, w.current_display_index = folder, scale, 0
    w.label_manager = SimpleNamespace(export_state=lambda: {})
    return w


def _make_stack(folder, n=3):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"f{i}.png")
        assert cv2.imwrite(p, np.full((8, 8, 3), i, np.uint8))
        paths.append(p)
    return paths


class _Combo:
    def __init__(self, data):
        self.data, self.index = list(data), 0

    def findData(self, code):  # noqa: N802
        return self.data.index(code) if code in self.data else -1

    def setCurrentIndex(self, index):  # noqa: N802
        self.index = index

    def currentIndex(self):  # noqa: N802
        return self.index

    def currentData(self):  # noqa: N802
        return self.data[self.index]


class _Check:
    def __init__(self, on_toggle=None):
        self.checked, self.on_toggle = False, on_toggle

    def setChecked(self, checked):  # noqa: N802
        checked = bool(checked)
        if checked != self.checked:
            self.checked = checked
            if self.on_toggle is not None:
                self.on_toggle(checked)

    def isChecked(self):  # noqa: N802
        return self.checked


class _DirtyHost:
    def __init__(self, project_path=None):
        self.project_path, self._project_dirty, self._restore_depth = project_path, False, 0
        self.titles, self.persistence = [], []
        self.combo_fusion = _Combo(["stackmffv3", "dct", "openfocus_b"])
        self.combo_align = _Combo(["none", "ecc", "openfocus"])
        self._fusion_parameters_by_method, self._registration_parameters_by_method, self._brightness_by_method = {}, {}, {}
        self.fusion_parameter_panel = SimpleNamespace(values=lambda: {})
        self.registration_parameter_panel = SimpleNamespace(values=lambda: {})
        self.chk_base_correct, self.chk_reverse_order, self.chk_sharpen_output, self.btn_preview_roi = _Check(), _Check(), _Check(), _Check()
        self.chk_exposure_match_rgb = _Check(self.set_exposure_match_rgb)
        self.chk_auto_defect_repair = _Check(self.set_auto_defect_repair)
        self.defect_mask_path, self.sensor_denoise = "", False
        self.base_frame_correct = self.exposure_match = self.exposure_match_rgb = False
        self.auto_defect_repair = self.stack_reverse_order = self.sharpen_output = False
        self.sharpen_strength, self.raw_images, self.stack_images = 100, [], []
        self.lbl_source_img = SimpleNamespace(reset_view=lambda: None, setText=lambda _: None, setFont=lambda _: None)
        self.lbl_result_img = self.lbl_source_img
        self.source_manager = main.SourceManager(self)
        self.transform_manager = SimpleNamespace(reset_roi_selection=lambda: None)
        self.experimental_features = self.legacy_features = True

    setWindowTitle = lambda self, text: self.titles.append(text)  # noqa: E731, N802
    persist_settings = lambda self: self.persistence.append(True)  # noqa: E731
    current_fusion_method = lambda self: self.combo_fusion.currentData()  # noqa: E731
    current_alignment_method = lambda self: self.combo_align.currentData()  # noqa: E731
    registration_parameters_for = main.OpenFocus.registration_parameters_for
    _set_bool_option = main.OpenFocus._set_bool_option
    set_exposure_match_rgb = main.OpenFocus.set_exposure_match_rgb
    set_auto_defect_repair = main.OpenFocus.set_auto_defect_repair
    _invalidate_aligned_preview = lambda self, *, refresh: None  # noqa: E731
    refresh_algorithm_parameters = refresh_registration_parameters = lambda self: None  # noqa: E731

    def fusion_parameters_for(self, method, depth=False):
        from core.algorithms import resolve_fusion_parameters
        return resolve_fusion_parameters(method, self._fusion_parameters_by_method.get(method), depth=depth)


def _bind_dirty(host, *names):
    for name in names:
        setattr(host, name, main.OpenFocus.__dict__[name].__get__(host))
    return host


def _dirty_host():
    return _bind_dirty(
        _DirtyHost(), "_update_project_title", "_mark_project_dirty", "_clear_project_dirty",
        "_mark_project_setting_changed", "_restore_scope", "set_fusion_method", "set_alignment_method",
        "set_fusion_parameters", "set_registration_parameters", "set_brightness_option", "brightness_option_for",
        "_set_brightness_option", "_sync_brightness_checkboxes", "set_reverse_order", "set_sharpen_output",
        "set_sharpen_strength",
        "_capture_parameter_state", "_restore_parameter_state", "_restore_stack_state",
        "reset_parameter_memories", "reset_to_default",
    )


def test_project_read_limits_cancellation_and_errors(tmp_path, monkeypatch):
    from core.registration import RegistrationCancelled

    path = tmp_path / "session.ofproj"
    path.write_text(json.dumps({"openfocus_project": 4, "sources": ["frame.png"]}), encoding="utf-8")
    monkeypatch.setattr(project_file, "_PROJECT_JSON_LIMIT", path.stat().st_size - 1)
    ok, error, state = project_file.validate_project(path, require_sources=False)
    assert not ok and "byte limit" in error and state == {}

    path.write_bytes(b"abcdefgh")
    monkeypatch.setattr(project_file, "_PROJECT_READ_CHUNK", 4)
    cancelled = False
    chunks = project_file._project_file_chunks(path, max_bytes=8, memory_factor=1, should_cancel=lambda: cancelled)
    assert next(chunks) == b"abcd"
    cancelled = True
    with pytest.raises(RegistrationCancelled):
        next(chunks)

    bad = tmp_path / "bad.ofproj"
    bad.write_bytes(b'{"openfocus_project": 4, "sources": ["\xff"]}')
    ok, error, state = project_file.validate_project(str(bad))
    assert not ok and error.startswith("cannot read project") and state == {}


def test_project_save_move_legacy_and_missing_source(tmp_path, monkeypatch):
    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir)
    monkeypatch.chdir(tmp_path)
    proj = str(tmp_path / "session.ofproj")
    ok, err = project_file.save_project(_window([os.path.relpath(p) for p in paths], str(tmp_path / "elsewhere")), proj)
    assert ok, err
    state = json.load(open(proj, encoding="utf-8"))
    assert state["sources"] == paths and set(state["source_folders"]) == {stack_dir}

    moved = tmp_path / "moved"
    dst = str(moved / "src")
    _make_stack(dst)
    proj_on_share = str(moved / "session.ofproj")
    state["sources"] = [os.path.join(dst, os.path.basename(p)) for p in state["sources"]]
    state["source_folders"] = [dst] * len(state["sources"])
    open(proj_on_share, "w", encoding="utf-8").write(json.dumps(state))
    ok, err, resolved = project_file.validate_project(proj_on_share)
    assert ok, err
    assert [os.path.basename(p) for p in resolved["resolved_sources"]] == ["f0.png", "f1.png", "f2.png"]
    assert all(os.path.isfile(p) for p in resolved["resolved_sources"])

    shots = str(tmp_path / "shots")
    shot_paths = _make_stack(shots)
    old_proj = os.path.join(shots, "old.ofproj")
    open(old_proj, "w", encoding="utf-8").write(json.dumps({
        "openfocus_project": 1, "app_version": "1.25", "sources": ["f0.png", "f1.png"],
        "scale_factor": 1.0, "settings": {}, "labels": {}}))
    ok, err, old_state = project_file.validate_project(old_proj)
    assert ok, err
    assert [os.path.basename(p) for p in old_state["resolved_sources"]] == ["f0.png", "f1.png"]

    broken = os.path.join(shots, "broken.ofproj")
    open(broken, "w", encoding="utf-8").write(json.dumps({
        "openfocus_project": 1, "sources": [shot_paths[0], os.path.join(shots, "gone.png")], "settings": {}, "labels": {}}))
    ok, err, broken_state = project_file.validate_project(broken)
    assert not ok and "gone.png" in err and err.startswith("1 ") and broken_state == {}


def test_project_round_trip_settings_and_scale_bar(tmp_path):
    src = str(tmp_path / "src")
    paths = _make_stack(src)
    paths.reverse()
    w = _window(paths, src)
    w.base_frame_correct = True
    w.exposure_reference_index = 1
    w.excluded_frames = {1}
    w.exposure_match_rgb = w.auto_defect_repair = True
    w.sharpen_output, w.sharpen_strength = True, 165
    w.scale_bar_enabled, w.scale_um_per_px_manual = True, 0.5
    w.scale_bar_target, w.scale_bar_position, w.scale_bar_font_family = "source", "custom", "Arial"
    w.scale_bar_font_size, w.scale_bar_font_bold, w.scale_bar_text_align = 18.0, True, "center"
    w.scale_bar_custom_x, w.scale_bar_custom_y = 0.2, 0.7

    path = tmp_path / "session.ofproj"
    ok, error = project_file.save_project(w, path)
    assert ok, error
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    assert state["frame_order"][1]["name"] == w.image_filenames[1]
    assert state["settings"]["base_frame_correct"] is True and state["settings"]["excluded_frames"] == [1]

    restored = _window(paths, src)
    restored.excluded_frames = set()
    restored.source_manager = SimpleNamespace(decorate_source_items=lambda: None)
    project_file._apply_after_load(restored, state)
    assert restored.base_frame_correct is True and restored.exposure_reference_index == 1 and restored.excluded_frames == {1}
    assert restored.exposure_match_rgb is True and restored.auto_defect_repair is True
    assert restored.sharpen_output is True and restored.sharpen_strength == 165
    assert (restored.scale_bar_target, restored.scale_bar_position, restored.scale_bar_font_family) == ("source", "custom", "Arial")
    assert restored.scale_bar_font_size == pytest.approx(18.0) and restored.scale_bar_font_bold is True
    assert restored.scale_bar_text_align == "center"
    assert restored.scale_bar_custom_x == pytest.approx(0.2) and restored.scale_bar_custom_y == pytest.approx(0.7)

    template = project_file.template_from_state(state)
    assert template["exposure_match_rgb"] is True and template["auto_defect_repair"] is True and "exposure_reference_index" not in template

    for key in ("exposure_reference_index", "exposure_match_rgb", "auto_defect_repair", "sharpen_strength"):
        del state["settings"][key]
    project_file.atomic_json_write(path, state)
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    project_file._apply_after_load(restored, state)
    assert restored.exposure_reference_index is None and not restored.exposure_match_rgb and not restored.auto_defect_repair
    assert restored.sharpen_output is True and restored.sharpen_strength == 100

    del state["settings"]["sharpen_output"]
    project_file._apply_after_load(restored, state)
    assert restored.sharpen_output is False and restored.sharpen_strength == 100


@pytest.mark.parametrize('strength', [True, 100.0, '100', -1, 201, None])
def test_project_and_template_reject_invalid_sharpen_strength(tmp_path, strength):
    paths = _make_stack(str(tmp_path / 'src'), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path / 'src')))
    state['settings']['sharpen_strength'] = strength
    path = tmp_path / 'invalid.ofproj'
    path.write_text(json.dumps(state), encoding='utf-8')
    ok, error, _ = project_file.validate_project(path)
    assert not ok and 'sharpen_strength' in error
    with pytest.raises(ValueError, match='sharpen_strength'):
        project_file.validate_template_settings({'sharpen_strength': strength})


def test_template_round_trip_guards_and_partial_memory(tmp_path, monkeypatch):
    old_paths, new_paths = _make_stack(str(tmp_path / "old"), n=2), _make_stack(str(tmp_path / "new"), n=2)
    source = _window(old_paths, str(tmp_path / "old"))
    source._fusion = "dct"
    source._fusion_parameters_by_method["dct"] = {"kernel_size": 9}
    source.excluded_frames, source.sharpen_output, source.sharpen_strength = {0}, False, 175
    tpl = tmp_path / "processing.oftemplate"
    project_file.save_template(source, str(tpl))
    text = tpl.read_text(encoding="utf-8")
    assert str(tmp_path / "old") not in text and "excluded_frames" not in text

    target = _window(new_paths, str(tmp_path / "new"))
    target.excluded_frames, target.source_transforms = {1}, [{"operation": "flip", "code": 1}]
    project_file.apply_template(target, project_file.load_template(str(tpl)))
    assert target.current_fusion_method() == "dct" and target.fusion_parameters_for("dct")["kernel_size"] == 9
    assert target.sharpen_output is False and target.sharpen_strength == 175
    assert target.image_source_paths == new_paths and target.excluded_frames == {1}
    assert target.source_transforms == [{"operation": "flip", "code": 1}]

    target.set_registration_parameters("openfocus", {"rotation": 2.5})
    project_file.apply_template(target, {"alignment_method": "ecc", "registration_parameters": {"ecc": {}}})
    assert target.registration_parameters_for("openfocus")["rotation"] == 2.5

    bad = tmp_path / "bad.oftemplate"
    bad.write_text(json.dumps({"openfocus_template": 1, "settings": {"sources": ["other.png"]}}), encoding="utf-8")
    with pytest.raises(ValueError):
        project_file.load_template(str(bad))

    missing_proj = tmp_path / 'missing.ofproj'
    missing_proj.write_text(json.dumps({'openfocus_project': 3, 'sources': [str(tmp_path / 'missing.png')],
                                         'settings': {'fusion_method': 'dct'}}), encoding='utf-8')
    assert project_file.load_template(missing_proj)['fusion_method'] == 'dct' and not project_file.validate_project(missing_proj)[0]

    dest = tmp_path / 'saved.oftemplate'
    dest.write_text('original', encoding='utf-8')
    monkeypatch.setattr(project_file.os, 'replace', lambda *a: (_ for _ in ()).throw(OSError('replace failed')))
    with pytest.raises(OSError, match='replace failed'):
        project_file.save_template(source, dest)
    assert dest.read_text(encoding='utf-8') == 'original'


def test_template_restores_registration_defaults_and_automatic_threads(tmp_path):
    paths = _make_stack(str(tmp_path / 'stack'), n=2)
    target = _window(paths, str(tmp_path / 'stack'))
    target.thread_count, target.sharpen_strength = 8, 175
    target.set_registration_parameters('openfocus', {'reference_frame': 2, 'failure_policy': 'continue'})
    project_file.apply_template(target, {'alignment_method': 'openfocus', 'registration_parameters': {'openfocus': {}}, 'thread_count': 0})
    assert target.registration_parameters_for('openfocus')['reference_frame'] == 1
    assert target.registration_parameters_for('openfocus')['failure_policy'] == 'fail'
    assert target.thread_count == 0 and target.sharpen_strength == 100


@pytest.mark.parametrize("calibration", [True, 0, -1, "2", float("nan"), float("inf")])
def test_rejects_invalid_saved_calibration_and_snapshot_scale(tmp_path, calibration):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    state["source_px_um"] = calibration
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, _ = project_file.validate_project(str(path))
    assert not ok and error == "invalid source_px_um"

    if calibration == 0:
        state = project_file._collect_state(_window(paths, str(tmp_path)))
        state["frame_order"][0].update(snapshot=True, snapshot_scale=0)
        path.write_text(json.dumps(state), encoding="utf-8")
        ok, error, _ = project_file.validate_project(str(path))
        assert not ok and error == "invalid frame snapshot_scale"


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_project_registration_defaults_and_complete_round_trip(tmp_path, version):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    source = _window(paths, str(tmp_path))
    source._alignment = "openfocus"
    state = project_file._collect_state(source)
    state["openfocus_project"] = version
    if version < 4:
        smoothing_key = 'smoothing' if version < 3 else 'depth_smoothing'
        state['settings']['method_parameters'] = {'openfocus_b': {'kernel_size': 13, smoothing_key: 1.2}}
    state["settings"]["registration_parameters"] = {"openfocus": {}}
    path = tmp_path / "old.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path))
    assert ok, error
    if version < 4:
        migrated = loaded['settings']['method_parameters']['openfocus_b']
        assert migrated['radius'] == 6 and migrated['smoothing'] == pytest.approx(5.0)
    target = _window(paths, str(tmp_path))
    target.set_registration_parameters("openfocus", {"rotation": 1.0, "reference_frame": 2, "failure_policy": "continue"})
    project_file._apply_after_load(target, loaded)
    reg = target.registration_parameters_for("openfocus")
    assert (reg["rotation"], reg["reference_frame"], reg["failure_policy"]) == (0.0, 1, "fail")

    if version == 4:
        source.set_registration_parameters("openfocus", {"rotation": 2.5, "reference_frame": 3, "failure_policy": "continue"})
        p2 = str(tmp_path / "project.ofproj")
        assert project_file.save_project(source, p2)[0]
        ok, error, s2 = project_file.validate_project(p2)
        assert ok, error
        project_file._apply_after_load(target, s2)
        assert target.registration_parameters_for("openfocus") == source.registration_parameters_for("openfocus")


@pytest.mark.parametrize("field", ["scale_factor", "source_px_um", "scale", "snapshot_scale", "sigma", "transform_scale"])
@pytest.mark.parametrize("require_sources", [False, True])
def test_project_rejects_unrepresentable_numeric_values(tmp_path, field, require_sources):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    huge = 10 ** 400
    if field in ("scale_factor", "source_px_um"):
        state[field] = huge
    elif field in ("scale", "snapshot_scale"):
        state["frame_order"][0][field] = huge
    else:
        state["source_transforms"] = [{"operation": "flat_field", "path": paths[0], "sha256": "0" * 64,
                                      "sigma": huge if field == "sigma" else 1, "scale": huge if field == "transform_scale" else 1}]
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path), require_sources=require_sources)
    assert not ok and ("scale" in error or "sigma" in error or "source_px_um" in error) and loaded == {}


@pytest.mark.parametrize("document", [
    None, {}, {"version": True, "project_path": "", "dirty": False}, {"version": 2, "project_path": "", "dirty": False},
    {"version": 1, "project_path": None, "dirty": False}, {"version": 1, "project_path": "", "dirty": 1},
])
def test_project_rejects_invalid_recovery_document(tmp_path, document):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    state["recovery_document"] = document
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path))
    assert not ok and "recovery_document" in error and loaded == {}


@pytest.mark.parametrize('document', ['project', 'template'])
@pytest.mark.parametrize('scale', [None, 'dual'])
def test_stackmff_scale_in_saved_settings(tmp_path, document, scale):
    paths = _make_stack(str(tmp_path / 'sources'), n=1)
    source, method = _window(paths, str(tmp_path)), 'stackmffv3'
    source.set_fusion_method(method)
    source.set_fusion_parameters(method, {'mode': 'hard', 'inference_scale': 'dual'})
    path = tmp_path / ('scale.ofproj' if document == 'project' else 'scale.oftemplate')
    if document == 'project':
        assert project_file.save_project(source, str(path))[0]
    else:
        project_file.save_template(source, str(path))
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['settings']['method_parameters'][method] == {'mode': 'hard', 'inference_scale': 'dual', 'smoothing': 0.0}
    if scale is None:
        del saved['settings']['method_parameters'][method]['inference_scale']
        path.write_text(json.dumps(saved), encoding='utf-8')
    target = _window(paths, str(tmp_path))
    target.set_fusion_parameters(method, {'inference_scale': 'dual' if scale is None else 'single'})
    if document == 'project':
        ok, error, state = project_file.validate_project(str(path))
        assert ok, error
        project_file._apply_after_load(target, state)
    else:
        project_file.apply_template(target, project_file.load_template(str(path)))
    assert target.current_fusion_method() == method
    assert target.fusion_parameters_for(method) == {'mode': 'hard', 'inference_scale': scale or 'single', 'smoothing': 0.0}


@pytest.mark.parametrize("block", [0, 1, 63, -5])
def test_project_and_template_tile_size_bounds(tmp_path, block):
    from constants import TILE_BLOCK_MIN, TILE_BLOCK_SIZE

    paths = _make_stack(str(tmp_path / "stack"), n=1)
    project = tmp_path / "tiles.ofproj"
    project.write_text(json.dumps({"openfocus_project": 4, "sources": paths, "settings": {"tile_block_size": block, "tile_overlap": 256}}), encoding="utf-8")
    ok, error, state = project_file.validate_project(str(project))
    assert ok, error
    assert state["settings"]["tile_block_size"] == TILE_BLOCK_SIZE
    assert project_file.load_template(str(project))["tile_block_size"] == TILE_BLOCK_SIZE

    if block in (1, 63):
        with pytest.raises(ValueError, match="tile_block_size"):
            project_file.validate_template_settings({"tile_block_size": block, "tile_overlap": 0})
    if block == 0:
        project.write_text(json.dumps({"openfocus_project": 4, "sources": paths, "settings": {"tile_block_size": TILE_BLOCK_MIN, "tile_overlap": 32}}), encoding="utf-8")
        ok, error, min_state = project_file.validate_project(str(project))
        assert ok and min_state["settings"]["tile_block_size"] == TILE_BLOCK_MIN and min_state["settings"]["tile_overlap"] == 32
        assert project_file.validate_template_settings({"tile_block_size": TILE_BLOCK_MIN, "tile_overlap": 0})["tile_block_size"] == TILE_BLOCK_MIN


def test_relative_folder_and_video_project_round_trip(tmp_path, monkeypatch):
    from core.image_loader import ImageStackLoader

    p_dir = tmp_path / "rel_proj"
    _make_stack(str(p_dir / "frames"), n=1)
    decoy_cwd = tmp_path / "cwd"
    _make_stack(str(decoy_cwd / "frames"), n=1)
    monkeypatch.chdir(decoy_cwd)
    rel_proj = p_dir / "relative.ofproj"
    rel_proj.write_text(json.dumps({"openfocus_project": 4, "sources": ["f0.png"], "source_folders": ["frames"], "settings": {}}), encoding="utf-8")
    ok, error, state = project_file.validate_project(str(rel_proj))
    assert ok, error and state["resolved_sources"] == [str(p_dir / "frames" / "f0.png")]

    working_dir, project_dir = tmp_path / "working", tmp_path / "project"
    relative = os.path.join("media", "sample.avi")
    original, decoy = working_dir / relative, project_dir / relative
    for path, levels in ((original, (18, 57)), (decoy, (176, 231))):
        path.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
        try:
            assert writer.isOpened()
            for level in levels:
                writer.write(np.full((24, 32, 3), level, np.uint8))
        finally:
            writer.release()

    monkeypatch.chdir(working_dir)
    loader = ImageStackLoader()
    ok, error, images, names = loader.load_from_video(relative)
    assert ok, error
    win = _window(loader.image_paths, str(original.parent))
    win.raw_images, win.image_filenames = images, names
    monkeypatch.chdir(project_dir)
    vproj = project_dir / "video.ofproj"
    ok, error = project_file.save_project(win, vproj)
    assert ok, error
    saved = json.loads(vproj.read_text(encoding="utf-8"))
    assert saved["sources"] == [str(original)] and saved["source_folders"] == [str(original.parent)]
    ok, error, vstate = project_file.validate_project(vproj)
    assert ok, error

    restored = _window([], str(project_dir))
    restored.image_loader = ImageStackLoader()

    def load_video(*, video, scale, prepare_options, on_success, **kwargs):
        ok, err, frames, fnames = restored.image_loader.load_from_video(video, scale)
        assert ok, err
        opts = prepare_options(SimpleNamespace(base_images=frames, filenames=fnames))
        restored.raw_images, restored.image_filenames = opts.working_images, opts.filenames
        on_success()

    restored.source_manager = SimpleNamespace(_start_load_worker=load_video)
    project_file.apply_project(restored, vstate)
    assert restored.image_filenames == names
    np.testing.assert_allclose([img.mean() for img in restored.raw_images], [18, 57], atol=3)
    original.unlink()
    ok, error, vstate = project_file.validate_project(vproj)
    assert not ok and "source file(s) missing" in error and vstate == {}


@pytest.mark.parametrize("relative", ["sample.avi", os.path.join("media", "sample.avi")])
@pytest.mark.parametrize("version", [1, 4])
def test_generated_legacy_video_uses_its_working_directory_path(tmp_path, monkeypatch, relative, version):
    project_dir, working_dir = tmp_path / "project", tmp_path / "working"
    original, decoy = working_dir / relative, project_dir / relative
    for path in (original, decoy):
        path.parent.mkdir(parents=True)
        path.touch()
    monkeypatch.chdir(working_dir)
    saved = {"openfocus_project": version, "app_version": "1.67" if version == 1 else "2.1.0",
             "sources": [relative], "source_folders": [os.path.dirname(relative)], "settings": {}}
    if version == 4:
        saved["frame_order"] = [{"source": 0, "name": "sample_frame_0000.png"}]
    project = project_dir / "legacy.ofproj"
    project.write_text(json.dumps(saved), encoding="utf-8")
    ok, error, state = project_file.validate_project(project)
    assert ok, error and state["resolved_sources"] == [str(original)]
    original.unlink()
    ok, error, state = project_file.validate_project(project)
    assert not ok and "source file(s) missing" in error and state == {}
    ok, error, state = project_file.validate_project(project, source_root=decoy.parent)
    assert ok, error and state["resolved_sources"] == [str(decoy)]


@pytest.mark.parametrize("source, folder, app_version", [
    ("sample.avi", None, "1.25"), ("sample.avi", "media", "2.1.0"),
    (os.path.join("media", "sample.avi"), None, None), (os.path.join("media", "sample.avi"), "media", None),
])
def test_portable_video_resolves_from_the_project(tmp_path, monkeypatch, source, folder, app_version):
    project_dir, working_dir = tmp_path / "project", tmp_path / "working"
    relative = os.path.join(folder, os.path.basename(source)) if folder else source
    original, decoy = project_dir / relative, working_dir / relative
    for path in (original, decoy):
        path.parent.mkdir(parents=True)
        path.touch()
    if folder and relative != source:
        (project_dir / source).touch()
    monkeypatch.chdir(working_dir)
    saved = {"openfocus_project": 1 if app_version == "1.25" else 4, "sources": [source], "settings": {}}
    if folder is not None:
        saved["source_folders"] = [folder]
    if app_version is not None:
        saved["app_version"] = app_version
    project = project_dir / "portable.ofproj"
    project.write_text(json.dumps(saved), encoding="utf-8")
    ok, error, state = project_file.validate_project(project)
    assert ok, error and state["resolved_sources"] == [str(original)]
    original.unlink()
    ok, error, state = project_file.validate_project(project)
    assert not ok and "source file(s) missing" in error and state == {}


@pytest.mark.parametrize("recorded_paths", ["valid", "missing", "empty"])
def test_save_project_refuses_to_overwrite_a_source_frame(tmp_path, recorded_paths):
    paths = _make_stack(str(tmp_path / "stack"), n=2)
    before = open(paths[1], "rb").read()
    window = _window(paths, str(tmp_path / "stack"))
    if recorded_paths == "missing":
        window.image_source_paths = [str(tmp_path / "moved" / os.path.basename(p)) for p in paths]
    elif recorded_paths == "empty":
        window.image_source_paths = []
    ok, error = project_file.save_project(window, paths[1])
    assert not ok and "source" in error.lower() and open(paths[1], "rb").read() == before
    assert not project_file.save_project(window, os.path.join(str(tmp_path), "stack", ".", "f1.png"))[0]
    assert open(paths[1], "rb").read() == before
    assert project_file.save_project(window, str(tmp_path / "stack" / "session.ofproj"))[0]


def test_reparse_point_allows_cloud_files_and_rejects_redirections(tmp_path, monkeypatch):
    import stat as stat_mod

    reparse = getattr(stat_mod, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    assert not project_file._is_reparse_point(SimpleNamespace(st_file_attributes=0, st_reparse_tag=0))
    for cloud_tag in (0x9000001A, 0x9000101A, 0x9000F01A, 0x80000021):
        assert not project_file._is_reparse_point(SimpleNamespace(st_file_attributes=reparse, st_reparse_tag=cloud_tag))
    assert project_file._is_reparse_point(SimpleNamespace(st_file_attributes=reparse))
    for bad_tag in (0, getattr(stat_mod, "IO_REPARSE_TAG_SYMLINK", 0xA000000C), getattr(stat_mod, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
                    0xA000001D, 0xA0000027, 0x8000001B, 0x80001234):
        assert project_file._is_reparse_point(SimpleNamespace(st_file_attributes=reparse, st_reparse_tag=bad_tag))
    if os.name == "nt":
        (tmp_path / "mask.png").write_bytes(b"png")
        monkeypatch.chdir(tmp_path)
        project_file._require_local_reference("mask.png")


def test_project_title_and_dirty_settings_contract(qapp, tmp_path, monkeypatch):
    from ui import file_dialogs, frame_pixels
    from utils import image_utils

    host = _dirty_host()
    host._update_project_title()
    assert host.titles[-1] == "OpenFocus"
    host._mark_project_dirty()
    count = len(host.titles)
    assert host.titles[-1] == "OpenFocus"
    host._mark_project_dirty()
    assert len(host.titles) == count
    host.project_path = "C:/work/stack.ofproj"
    host._update_project_title()
    assert host.titles[-1] == "OpenFocus — stack.ofproj*"
    host._clear_project_dirty()
    assert host.titles[-1] == "OpenFocus — stack.ofproj"

    # Unchanged values / brightness / parameter undo do not dirty
    host._project_dirty = False
    host.set_fusion_method("stackmffv3")
    host.set_alignment_method("none")
    host.set_fusion_parameters("dct", {})
    host.set_reverse_order(False)
    host.set_sharpen_output(False)
    host.set_sharpen_strength(100)
    host.set_exposure_match_rgb(False)
    host.set_auto_defect_repair(False)
    assert not host._project_dirty
    host._set_brightness_option("exposure_match", False)
    host._project_dirty = False
    host._set_brightness_option("exposure_match", False)
    assert not host._project_dirty

    # Each setting edit marks dirty
    for fn in (
        lambda: host.set_fusion_method("dct"),
        lambda: host.set_fusion_parameters("dct", {"kernel_size": 9}),
        lambda: host.set_brightness_option("exposure_match", "dct", False),
        lambda: host.chk_exposure_match_rgb.setChecked(True),
        lambda: host.chk_auto_defect_repair.setChecked(True),
        lambda: host.set_reverse_order(True),
        lambda: host.set_sharpen_output(True),
        lambda: host.set_sharpen_strength(130),
        lambda: host.set_alignment_method("openfocus"),
        lambda: host.set_registration_parameters("openfocus", {"reference_frame": 2}),
    ):
        host._project_dirty = False
        fn()
        assert host._project_dirty

    # Parameter undo clean vs dirty
    saved_params = host._capture_parameter_state()
    host._project_dirty = False
    host._restore_stack_state({"parameters_only": True, "parameters": saved_params})
    assert not host._project_dirty and host.exposure_match_rgb and host.auto_defect_repair

    host2 = _dirty_host()
    clean_params = host2._capture_parameter_state()
    host2.chk_exposure_match_rgb.setChecked(True)
    host2.chk_auto_defect_repair.setChecked(True)
    host2._project_dirty = False
    host2._restore_stack_state({"parameters_only": True, "parameters": clean_params})
    assert not host2.exposure_match_rgb and not host2.auto_defect_repair and host2._project_dirty

    # Restore scope & apply_after_load stay clean; reset_to_default (even nested) marks dirty
    host3 = _dirty_host()
    with host3._restore_scope():
        host3.set_fusion_method("dct")
        host3.set_alignment_method("ecc")
        host3.set_reverse_order(True)
        host3.set_sharpen_output(True)
        host3.set_sharpen_strength(130)
        host3.set_brightness_option("exposure_match", "dct", True)
        host3.chk_exposure_match_rgb.setChecked(True)
        host3.chk_auto_defect_repair.setChecked(True)
        host3.set_fusion_parameters("dct", {"kernel_size": 9})
    assert not host3._project_dirty and host3.exposure_match_rgb and host3.auto_defect_repair
    host3.sharpen_strength = 175
    host3.reset_to_default()
    assert host3._project_dirty and host3.sharpen_strength == 100 and not host3.exposure_match_rgb and not host3.auto_defect_repair
    host3._project_dirty = False
    with host3._restore_scope():
        host3.reset_to_default()
    assert host3._project_dirty

    # Failed open/save preserve dirty; apply_after_load persists clean; sidecar omits EXIF
    monkeypatch.setattr(main, "show_warning_box", lambda *a, **k: None)
    monkeypatch.setattr(main, "save_window_settings", lambda win: win.persistence.append((win.current_fusion_method(), win.exposure_match_rgb, win.auto_defect_repair)))
    host4 = _bind_dirty(_dirty_host(), "persist_settings", "open_project_dialog", "_load_project_path", "save_project_dialog")
    project_file._apply_after_load(host4, {"settings": {"fusion_method": "dct", "exposure_match_rgb": True, "auto_defect_repair": True}})
    assert not host4._project_dirty and host4.chk_exposure_match_rgb.isChecked() and host4.chk_auto_defect_repair.isChecked()
    assert host4.persistence == [("dct", True, True)]

    from ui import project_dialogs
    monkeypatch.setattr(file_dialogs.FileDialog, "getOpenFileName", staticmethod(lambda *a, **k: ("broken.ofproj", "")))
    monkeypatch.setattr(project_dialogs, "validate_project_for_open", lambda *a: (False, "broken project", {}))
    monkeypatch.setattr(project_file, "save_project", lambda *a: (False, "disk full"))
    host4._confirm_discard_project_changes = lambda key: True
    host4._project_dirty = True
    host4.open_project_dialog()
    assert host4._project_dirty
    host4.project_path = "session.ofproj"
    host4.save_project_dialog()
    assert host4._project_dirty

    # Template dirty detection
    t_host = _dirty_host()
    t_host.set_fusion_method("dct")
    monkeypatch.setattr(project_file, "template_from_state", lambda s: dict(s["settings"]))
    monkeypatch.setattr(project_file, "_collect_state", lambda w: {"settings": {"fusion_method": w.current_fusion_method()}})
    t_host._project_dirty = False
    project_file.apply_template(t_host, {"fusion_method": "dct"})
    assert not t_host._project_dirty
    project_file.apply_template(t_host, {"fusion_method": "openfocus_b"})
    assert t_host._project_dirty

    # Sidecar omits global EXIF
    calls = []
    from utils import frame_pixels as headless_frame_pixels
    monkeypatch.setattr(headless_frame_pixels, "run_pixel_worker", lambda w, t, fn: fn())
    monkeypatch.setattr(image_utils, "imwrite_auto", lambda p, img, **kw: (calls.append(kw), True)[1])
    side_state = {"frame_order": [{"source": 0}], "sources": [str(tmp_path / "missing.png")], "scale_factor": 1.0}
    created, dirs = set(), set()
    project_file._persist_pathless_sources(SimpleNamespace(raw_images=[np.zeros((2, 2, 3), np.uint8)], image_source_paths=[]),
                                         side_state, str(tmp_path / "session.ofproj"), created, dirs)
    assert len(created) == 1 and len(dirs) == 1 and side_state["sources"][0] in created and calls and calls[0].get("exif") == b""


@pytest.mark.parametrize("action", ["open", "external", "close"])
@pytest.mark.parametrize("choice", ["cancel", "discard", "save_ok", "save_cancel", "save_failed", "escape", "default"])
def test_dirty_project_confirmation(qapp, tmp_path, monkeypatch, action, choice):
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QListWidgetItem, QMessageBox
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    from ui import project_dialogs
    from ui.file_dialogs import FileDialog

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        window.raw_images, window.image_filenames = [np.zeros((2, 2, 3), dtype=np.uint8)], ["original.png"]
        item = QListWidgetItem("original.png")
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked)
        window.file_list.addItem(item)
        window._clear_project_dirty()
        item.setCheckState(Qt.CheckState.Unchecked)
        assert window._project_dirty and window.windowTitle() == "OpenFocus" and 0 in window.excluded_frames

        opened, new_path = [], str(tmp_path / "new.ofproj")
        monkeypatch.setattr(FileDialog, "getOpenFileName", lambda *a, **k: (opened.append(True) or new_path, ""))
        monkeypatch.setattr(project_dialogs, "validate_project_for_open", lambda *a: (True, None, {}))
        monkeypatch.setattr(project_file, "apply_project", lambda host, s, on_loaded, *, on_finished=None: (setattr(host, "image_filenames", ["new.png"]), on_loaded()))
        monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: ("" if choice == "save_cancel" else str(tmp_path / "saved.ofproj"), ""))
        monkeypatch.setattr(project_file, "save_project", lambda *a: (choice == "save_ok", "failed"))
        monkeypatch.setattr(main, "show_warning_box", lambda *a, **k: None)

        def respond():
            box = qapp.activeModalWidget()
            assert isinstance(box, QMessageBox) and box.buttonRole(box.defaultButton()) == QMessageBox.ButtonRole.RejectRole
            if choice in ("escape", "default"):
                QTest.keyClick(box, Qt.Key.Key_Escape if choice == "escape" else Qt.Key.Key_Return)
            else:
                role = (QMessageBox.ButtonRole.RejectRole if choice == "cancel" else
                        QMessageBox.ButtonRole.DestructiveRole if choice == "discard" else QMessageBox.ButtonRole.AcceptRole)
                next(b for b in box.buttons() if box.buttonRole(b) == role).click()

        QTimer.singleShot(0, respond)
        if action == "open":
            window.open_project_dialog()
            continued = bool(opened)
        elif action == "external":
            window.open_project_path(new_path)
            continued = getattr(window, "project_path", None) == new_path
        else:
            continued = window.close()
        assert continued == (choice in ("discard", "save_ok"))
        if action in ("open", "external") and continued:
            assert window.image_filenames == ["new.png"] and window.project_path == new_path and not window._project_dirty
        else:
            assert 0 in window.excluded_frames and window.image_filenames == ["original.png"] and window._project_dirty == (choice != "save_ok")
    finally:
        _destroy_main_window(qapp, window)


def test_project_file_defaults_omitted_thread_count_to_auto(tmp_path):
    from constants import DEFAULT_THREAD_COUNT
    from utils import project_file

    state = {
        "openfocus_project": project_file.FORMAT_VERSION,
        "sources": ["frame_0.tif"],
        "settings": {},
    }
    project_file._validate_project_body(str(tmp_path / "demo.ofproj"), state, None, False, None)
    assert state["settings"]["thread_count"] == DEFAULT_THREAD_COUNT == 0
    assert dict((k, d) for k, d, _ in project_file._SIMPLE_SETTINGS)["thread_count"] == 0


@pytest.mark.parametrize('document', ['project', 'template'])
@pytest.mark.parametrize('scale', [None, 'dual'])
def test_stackmff_scale_in_saved_settings(tmp_path, document, scale):
    paths = _make_stack(str(tmp_path / 'sources'), n=1)
    source, method = _window(paths, str(tmp_path)), 'stackmffv3'
    source.set_fusion_method(method)
    source.set_fusion_parameters(method, {'mode': 'hard', 'inference_scale': 'dual'})
    path = tmp_path / ('scale.ofproj' if document == 'project' else 'scale.oftemplate')
    if document == 'project':
        assert project_file.save_project(source, str(path))[0]
    else:
        project_file.save_template(source, str(path))
    saved = json.loads(path.read_text(encoding='utf-8'))
    assert saved['settings']['method_parameters'][method] == {'mode': 'hard', 'inference_scale': 'dual', 'smoothing': 0.0}
    if scale is None:
        del saved['settings']['method_parameters'][method]['inference_scale']
        path.write_text(json.dumps(saved), encoding='utf-8')
    target = _window(paths, str(tmp_path))
    target.set_fusion_parameters(method, {'inference_scale': 'dual' if scale is None else 'single'})
    if document == 'project':
        ok, error, state = project_file.validate_project(str(path))
        assert ok, error
        project_file._apply_after_load(target, state)
    else:
        project_file.apply_template(target, project_file.load_template(str(path)))
    assert target.current_fusion_method() == method
    assert target.fusion_parameters_for(method) == {'mode': 'hard', 'inference_scale': scale or 'single', 'smoothing': 0.0}
