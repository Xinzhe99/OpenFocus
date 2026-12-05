"""Project files (.ofproj) must keep opening when the sources move.

Stacks are referenced by path, so a project is only as good as the resolver
that finds its frames again — including for the files v1.25 and earlier wrote,
which stored bare names with no folder at all.
"""
import json
import os

import numpy as np
import pytest

pytest.importorskip("PyQt6")
cv2 = pytest.importorskip("cv2")

from utils import project_file  # noqa: E402


class _Radio:
    def __init__(self, checked=False):
        self._checked = checked

    def isChecked(self):
        return self._checked


class _Slider:
    def __init__(self, value=31):
        self._value = value

    def value(self):
        return self._value

    def setValue(self, value):
        self._value = value


class _Labels:
    def export_state(self):
        return {}


def _window(paths, folder, scale=1.0):
    w = type("FakeWindow", (), {})()
    # 下拉单选契约：current_*_method / set_*_method（真实窗口同款）
    w._fusion = "guided_filter"
    w._alignment = "none"
    w.current_fusion_method = lambda: w._fusion
    w.current_alignment_method = lambda: w._alignment
    w.set_fusion_method = lambda code: setattr(w, "_fusion", code)
    w.set_alignment_method = lambda code: setattr(w, "_alignment", code)
    from core.algorithms import desktop_registration_parameters, resolve_fusion_parameters
    w._fusion_parameters_by_method = {}
    w._registration_parameters_by_method = {}
    w._brightness_by_method = {}
    w.fusion_parameters_for = lambda method, depth=False: resolve_fusion_parameters(
        method, w._fusion_parameters_by_method.get(method), depth=depth)
    w.registration_parameters_for = lambda method: desktop_registration_parameters(
        method, w._registration_parameters_by_method.get(method))
    w.set_fusion_parameters = lambda method, values: w._fusion_parameters_by_method.__setitem__(
        method, resolve_fusion_parameters(method, values))
    w.set_registration_parameters = lambda method, values: w._registration_parameters_by_method.__setitem__(
        method, desktop_registration_parameters(method, values))
    w.slider_smooth = _Slider()
    w.raw_images = [np.zeros((8, 8, 3), np.uint8) for _ in paths]
    w.image_filenames = [os.path.basename(p) for p in paths]
    w.image_source_paths = list(paths)
    w.current_folder_path = folder
    w.current_scale_factor = scale
    w.current_display_index = 0
    w.label_manager = _Labels()
    return w


def _make_stack(folder, n=3):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"f{i}.png")
        assert cv2.imwrite(p, np.full((8, 8, 3), i, np.uint8))
        paths.append(p)
    return paths


def test_project_read_rejects_ordinary_file_over_size_limit(tmp_path, monkeypatch):
    path = tmp_path / "session.ofproj"
    path.write_text(json.dumps({"openfocus_project": 4, "sources": ["frame.png"]}), encoding="utf-8")
    monkeypatch.setattr(project_file, "_PROJECT_JSON_LIMIT", path.stat().st_size - 1)
    ok, error, state = project_file.validate_project(path, require_sources=False)
    assert not ok and "byte limit" in error and state == {}


def test_project_file_read_polls_cancellation_between_chunks(tmp_path, monkeypatch):
    from core.registration import RegistrationCancelled

    path = tmp_path / "session.ofproj"
    path.write_bytes(b"abcdefgh")
    monkeypatch.setattr(project_file, "_PROJECT_READ_CHUNK", 4)
    cancelled = False
    chunks = project_file._project_file_chunks(path, max_bytes=8, memory_factor=1,
                                              should_cancel=lambda: cancelled)
    assert next(chunks) == b"abcd"
    cancelled = True
    with pytest.raises(RegistrationCancelled):
        next(chunks)


def test_save_records_the_folder_of_every_frame(tmp_path, monkeypatch):
    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir)
    # frames reached through a share/second folder: the current folder is not
    # where they live
    monkeypatch.chdir(tmp_path)
    w = _window([os.path.relpath(p) for p in paths], str(tmp_path / "elsewhere"))

    proj = str(tmp_path / "session.ofproj")
    ok, err = project_file.save_project(w, proj)
    assert ok, err

    state = json.load(open(proj, encoding="utf-8"))
    assert state["sources"] == paths
    assert set(state["source_folders"]) == {stack_dir}


def test_project_reopens_after_the_stack_is_moved(tmp_path):
    src = str(tmp_path / "src")
    paths = _make_stack(src)
    proj_path = str(tmp_path / "session.ofproj")
    ok, err = project_file.save_project(_window(paths, src), proj_path)
    assert ok, err

    # the whole tree is copied to another volume: the recorded absolute paths
    # are gone, the folder recorded next to each name and the project's own
    # directory are what still work
    moved = tmp_path / "moved"
    dst = str(moved / "src")
    _make_stack(dst)
    proj_on_share = str(moved / "session.ofproj")
    with open(proj_path, encoding="utf-8") as f:
        state = json.load(f)
    state["sources"] = [os.path.join(dst, os.path.basename(p)) for p in state["sources"]]
    state["source_folders"] = [dst] * len(state["sources"])
    with open(proj_on_share, "w", encoding="utf-8") as f:
        json.dump(state, f)

    ok, err, resolved = project_file.validate_project(proj_on_share)
    assert ok, err
    assert [os.path.basename(p) for p in resolved["resolved_sources"]] == [
        "f0.png", "f1.png", "f2.png"]
    assert all(os.path.isfile(p) for p in resolved["resolved_sources"])


def test_old_project_that_stored_bare_names_still_opens(tmp_path):
    """v1.25 wrote names without a folder; they resolve against the project's
    own directory, which is where the images were kept."""
    folder = str(tmp_path / "shots")
    _make_stack(folder)
    proj = os.path.join(folder, "old.ofproj")
    with open(proj, "w", encoding="utf-8") as f:
        json.dump({
            "openfocus_project": 1,
            "app_version": "1.25",
            "sources": ["f0.png", "f1.png"],
            "scale_factor": 1.0,
            "settings": {},
            "labels": {},
        }, f)

    ok, err, state = project_file.validate_project(proj)
    assert ok, err
    assert [os.path.basename(p) for p in state["resolved_sources"]] == ["f0.png", "f1.png"]


def test_missing_source_reports_which_file(tmp_path):
    folder = str(tmp_path / "shots")
    paths = _make_stack(folder, n=1)
    proj = os.path.join(folder, "broken.ofproj")
    with open(proj, "w", encoding="utf-8") as f:
        json.dump({
            "openfocus_project": 1,
            "sources": [paths[0], os.path.join(folder, "gone.png")],
            "settings": {}, "labels": {},
        }, f)

    ok, err, state = project_file.validate_project(proj)
    assert not ok
    assert "gone.png" in err
    assert err.startswith("1 ")
    assert state == {}


def test_project_keeps_base_frame_correction(tmp_path):
    src = str(tmp_path / "src")
    paths = _make_stack(src)
    w = _window(paths, src)
    w.base_frame_correct = True

    proj = str(tmp_path / "session.ofproj")
    ok, err = project_file.save_project(w, proj)
    assert ok, err
    state = json.load(open(proj, encoding="utf-8"))
    assert state["settings"]["base_frame_correct"] is True

    restored = _window(paths, src)
    project_file._apply_after_load(restored, state)
    assert restored.base_frame_correct is True


def test_project_round_trip_keeps_excluded_exposure_reference_and_render_options(tmp_path):
    src = str(tmp_path / "src")
    paths = _make_stack(src)
    paths.reverse()
    window = _window(paths, src)
    window.exposure_reference_index = 1
    window.excluded_frames = {1}
    window.exposure_match_rgb = True
    window.auto_defect_repair = True
    path = tmp_path / "session.ofproj"
    ok, error = project_file.save_project(window, path)
    assert ok, error
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    assert state["frame_order"][1]["name"] == window.image_filenames[1]

    restored = _window(paths, src)
    project_file._apply_after_load(restored, state)
    assert restored.exposure_reference_index == 1
    assert restored.excluded_frames == {1}
    assert restored.exposure_match_rgb is True
    assert restored.auto_defect_repair is True
    template = project_file.template_from_state(state)
    assert template["exposure_match_rgb"] is True
    assert template["auto_defect_repair"] is True
    assert "exposure_reference_index" not in template

    for key in ("exposure_reference_index", "exposure_match_rgb", "auto_defect_repair"):
        del state["settings"][key]
    project_file.atomic_json_write(path, state)
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    project_file._apply_after_load(restored, state)
    assert restored.exposure_reference_index is None
    assert restored.exposure_match_rgb is False
    assert restored.auto_defect_repair is False


def test_output_sharpening_round_trip(tmp_path):
    src = str(tmp_path / "src")
    paths = _make_stack(src)
    window = _window(paths, src)
    window.sharpen_output = True
    window.sharpen_strength = 165
    path = str(tmp_path / "session.ofproj")
    ok, error = project_file.save_project(window, path)
    assert ok, error
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    restored = _window(paths, src)
    project_file._apply_after_load(restored, state)
    assert restored.sharpen_output is True
    assert restored.sharpen_strength == 165
    state['settings'].pop('sharpen_strength')
    path = str(tmp_path / "legacy.ofproj")
    project_file.atomic_json_write(path, state)
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    project_file._apply_after_load(restored, state)
    assert restored.sharpen_output is True
    assert restored.sharpen_strength == 100

    state['settings'].pop('sharpen_output')
    state['settings'].pop('sharpen_strength')
    project_file._apply_after_load(restored, state)
    assert restored.sharpen_output is False
    assert restored.sharpen_strength == 100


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


def test_excluded_frames_round_trip(tmp_path):
    """A reopened project must process the same frames that were on screen."""
    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir, n=3)
    w = _window(paths, stack_dir)
    w.excluded_frames = {1}
    state = project_file._collect_state(w)
    assert state["settings"]["excluded_frames"] == [1]

    restored = _window(paths, stack_dir)
    restored.excluded_frames = set()
    restored.source_manager = type("SM", (), {
        "decorate_source_items": lambda self: None})()
    project_file._apply_after_load(restored, state)
    assert restored.excluded_frames == {1}


def test_scale_bar_style_round_trip(tmp_path):
    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir, n=2)
    w = _window(paths, stack_dir)
    w.scale_bar_enabled = True
    w.scale_um_per_px_manual = 0.5
    w.scale_bar_target = "source"
    w.scale_bar_position = "custom"
    w.scale_bar_font_family = "Arial"
    w.scale_bar_font_size = 18.0
    w.scale_bar_font_bold = True
    w.scale_bar_text_align = "center"
    w.scale_bar_custom_x = 0.2
    w.scale_bar_custom_y = 0.7
    state = project_file._collect_state(w)

    restored = _window(paths, stack_dir)
    restored.source_manager = type("SM", (), {
        "decorate_source_items": lambda self: None})()
    project_file._apply_after_load(restored, state)
    assert restored.scale_bar_target == "source"
    assert restored.scale_bar_position == "custom"
    assert restored.scale_bar_font_family == "Arial"
    assert restored.scale_bar_font_size == pytest.approx(18.0)
    assert restored.scale_bar_font_bold is True
    assert restored.scale_bar_text_align == "center"
    assert restored.scale_bar_custom_x == pytest.approx(0.2)
    assert restored.scale_bar_custom_y == pytest.approx(0.7)


def test_template_applies_to_current_stack_without_source_paths(tmp_path):
    old_paths = _make_stack(str(tmp_path / "old"), n=2)
    new_paths = _make_stack(str(tmp_path / "new"), n=2)
    source = _window(old_paths, str(tmp_path / "old"))
    source._fusion = "dct"
    source._fusion_parameters_by_method["dct"] = {"kernel_size": 9}
    source.excluded_frames = {0}
    source.sharpen_output = False
    source.sharpen_strength = 175
    template = tmp_path / "processing.oftemplate"
    project_file.save_template(source, str(template))
    text = template.read_text(encoding="utf-8")
    assert str(tmp_path / "old") not in text
    assert "excluded_frames" not in text

    target = _window(new_paths, str(tmp_path / "new"))
    target.excluded_frames = {1}
    target.source_transforms = [{"operation": "flip", "code": 1}]
    project_file.apply_template(target, project_file.load_template(str(template)))
    assert target.current_fusion_method() == "dct"
    assert target.fusion_parameters_for("dct")["kernel_size"] == 9
    assert target.sharpen_output is False
    assert target.sharpen_strength == 175
    assert target.image_source_paths == new_paths
    assert target.excluded_frames == {1}
    assert target.source_transforms == [{"operation": "flip", "code": 1}]


def test_template_rejects_source_references(tmp_path):
    path = tmp_path / "bad.oftemplate"
    path.write_text(json.dumps({"openfocus_template": 1, "settings": {
        "sources": ["other.png"]}}), encoding="utf-8")
    with pytest.raises(ValueError):
        project_file.load_template(str(path))


def test_template_restores_registration_defaults_and_automatic_threads(tmp_path):
    paths = _make_stack(str(tmp_path / 'stack'), n=2)
    target = _window(paths, str(tmp_path / 'stack'))
    target.thread_count = 8
    target.set_registration_parameters('openfocus', {'reference_frame': 2, 'failure_policy': 'continue'})
    target.sharpen_strength = 175
    project_file.apply_template(target, {'alignment_method': 'openfocus',
                                         'registration_parameters': {'openfocus': {}},
                                         'thread_count': 0})
    assert target.registration_parameters_for('openfocus')['reference_frame'] == 1
    assert target.registration_parameters_for('openfocus')['failure_policy'] == 'fail'
    assert target.thread_count == 0
    assert target.sharpen_strength == 100


def test_project_template_extraction_does_not_require_sources(tmp_path):
    project = tmp_path / 'missing.ofproj'
    project.write_text(json.dumps({'openfocus_project': 3, 'sources': [str(tmp_path / 'missing.png')],
                                   'settings': {'fusion_method': 'dct'}}), encoding='utf-8')
    assert project_file.load_template(project)['fusion_method'] == 'dct'
    assert not project_file.validate_project(project)[0]


def test_template_write_failure_preserves_destination(tmp_path, monkeypatch):
    paths = _make_stack(str(tmp_path / 'stack'), n=2)
    destination = tmp_path / 'saved.oftemplate'
    destination.write_text('original', encoding='utf-8')
    def fail(*args):
        raise OSError('replace failed')
    monkeypatch.setattr(project_file.os, 'replace', fail)
    with pytest.raises(OSError, match='replace failed'):
        project_file.save_template(_window(paths, str(tmp_path / 'stack')), destination)
    assert destination.read_text(encoding='utf-8') == 'original'


@pytest.mark.parametrize("calibration", [True, 0, -1, "2", float("nan"), float("inf")])
def test_rejects_invalid_saved_source_calibration(tmp_path, calibration):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    state["source_px_um"] = calibration
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, _ = project_file.validate_project(str(path))
    assert not ok
    assert error == "invalid source_px_um"


def test_rejects_invalid_snapshot_physical_scale(tmp_path):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    state["frame_order"][0].update(snapshot=True, snapshot_scale=0)
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, _ = project_file.validate_project(str(path))
    assert not ok
    assert error == "invalid frame snapshot_scale"


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_project_registration_defaults_do_not_inherit_target(tmp_path, version):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    source = _window(paths, str(tmp_path))
    source._alignment = "openfocus"
    state = project_file._collect_state(source)
    state["openfocus_project"] = version
    if version < 4:
        # Older projects stored kernel size and pre-scaled smoothing, rather
        # than the current radius/smoothing/feather parameter representation.
        smoothing_key = 'smoothing' if version < 3 else 'depth_smoothing'
        state['settings']['method_parameters'] = {
            'openfocus_b': {'kernel_size': 13, smoothing_key: 1.2}}
    state["settings"]["registration_parameters"] = {"openfocus": {}}
    path = tmp_path / "old.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path))
    assert ok, error
    if version < 4:
        migrated = loaded['settings']['method_parameters']['openfocus_b']
        assert migrated['radius'] == 6
        assert migrated['smoothing'] == pytest.approx(5.0)
    target = _window(paths, str(tmp_path))
    target.set_registration_parameters("openfocus", {
        "rotation": 1.0, "reference_frame": 2, "failure_policy": "continue"})
    project_file._apply_after_load(target, loaded)
    assert target.registration_parameters_for("openfocus")["rotation"] == 0.0
    assert target.registration_parameters_for("openfocus")["reference_frame"] == 1
    assert target.registration_parameters_for("openfocus")["failure_policy"] == "fail"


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
        state["source_transforms"] = [{"operation": "flat_field", "path": paths[0],
                                      "sha256": "0" * 64, "sigma": huge if field == "sigma" else 1,
                                      "scale": huge if field == "transform_scale" else 1}]
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path), require_sources=require_sources)
    assert not ok and ("scale" in error or "sigma" in error or "source_px_um" in error)
    assert loaded == {}


def test_partial_template_preserves_other_registration_memory(tmp_path):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    target = _window(paths, str(tmp_path))
    target.set_registration_parameters("openfocus", {"rotation": 2.5})
    project_file.apply_template(target, {"alignment_method": "ecc", "registration_parameters": {"ecc": {}}})
    assert target.registration_parameters_for("openfocus")["rotation"] == 2.5


@pytest.mark.parametrize("document", [
    None, {}, {"version": True, "project_path": "", "dirty": False},
    {"version": 2, "project_path": "", "dirty": False},
    {"version": 1, "project_path": None, "dirty": False},
    {"version": 1, "project_path": "", "dirty": 1},
])
def test_project_rejects_invalid_recovery_document(tmp_path, document):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    state = project_file._collect_state(_window(paths, str(tmp_path)))
    state["recovery_document"] = document
    path = tmp_path / "invalid.ofproj"
    path.write_text(json.dumps(state), encoding="utf-8")
    ok, error, loaded = project_file.validate_project(str(path))
    assert not ok and "recovery_document" in error and loaded == {}


def test_saved_registration_parameters_are_complete(tmp_path):
    paths = _make_stack(str(tmp_path / "sources"), n=1)
    source = _window(paths, str(tmp_path))
    source.set_registration_parameters("openfocus", {
        "rotation": 2.5, "reference_frame": 3, "failure_policy": "continue"})
    path = str(tmp_path / "project.ofproj")
    assert project_file.save_project(source, path)[0]
    ok, error, state = project_file.validate_project(path)
    assert ok, error
    target = _window(paths, str(tmp_path))
    target.set_registration_parameters("openfocus", {"rotation": 1.0, "reference_frame": 2})
    project_file._apply_after_load(target, state)
    assert target.registration_parameters_for("openfocus") == source.registration_parameters_for("openfocus")


@pytest.mark.parametrize('document', ['project', 'template'])
@pytest.mark.parametrize('scale', [None, 'dual'])
def test_stackmff_scale_in_saved_settings(tmp_path, document, scale):
    paths = _make_stack(str(tmp_path / 'sources'), n=1)
    source = _window(paths, str(tmp_path))
    method = 'stackmffv3'
    source.set_fusion_method(method)
    source.set_fusion_parameters(method, {'mode': 'hard', 'inference_scale': 'dual'})
    if document == 'project':
        path = tmp_path / 'scale.ofproj'
        assert project_file.save_project(source, str(path))[0]
    else:
        path = tmp_path / 'scale.oftemplate'
        project_file.save_template(source, str(path))
    saved = json.loads(path.read_text(encoding='utf-8'))
    parameters = saved['settings']['method_parameters'][method]
    assert parameters == {'mode': 'hard', 'inference_scale': 'dual'}
    if scale is None:
        del parameters['inference_scale']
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
    assert target.fusion_parameters_for(method) == {'mode': 'hard', 'inference_scale': scale or 'single'}


@pytest.mark.parametrize("block", [0, 1, 63, -5])
def test_project_tile_size_below_minimum_falls_back_to_default(tmp_path, block):
    # A 0- or 1-pixel tile from a hand-edited project would split a
    # 4000x3000 frame into millions of tiles, and apply_project saves the
    # value into the preferences for every later session.
    from constants import TILE_BLOCK_SIZE
    paths = _make_stack(str(tmp_path / "stack"), n=1)
    project = tmp_path / "tiles.ofproj"
    project.write_text(json.dumps({
        "openfocus_project": 4, "sources": paths,
        "settings": {"tile_block_size": block, "tile_overlap": 256}}), encoding="utf-8")
    ok, error, state = project_file.validate_project(str(project))
    assert ok, error
    assert state["settings"]["tile_block_size"] == TILE_BLOCK_SIZE
    assert project_file.load_template(str(project))["tile_block_size"] == TILE_BLOCK_SIZE


def test_project_keeps_the_smallest_allowed_tile_size(tmp_path):
    from constants import TILE_BLOCK_MIN
    paths = _make_stack(str(tmp_path / "stack"), n=1)
    project = tmp_path / "tiles.ofproj"
    project.write_text(json.dumps({
        "openfocus_project": 4, "sources": paths,
        "settings": {"tile_block_size": TILE_BLOCK_MIN, "tile_overlap": 32}}), encoding="utf-8")
    ok, error, state = project_file.validate_project(str(project))
    assert ok, error
    assert state["settings"]["tile_block_size"] == TILE_BLOCK_MIN
    assert state["settings"]["tile_overlap"] == 32


@pytest.mark.parametrize("block", [1, 63])
def test_template_rejects_tile_size_below_minimum(block):
    with pytest.raises(ValueError, match="tile_block_size"):
        project_file.validate_template_settings({"tile_block_size": block, "tile_overlap": 0})
    from constants import TILE_BLOCK_MIN
    assert project_file.validate_template_settings(
        {"tile_block_size": TILE_BLOCK_MIN, "tile_overlap": 0})["tile_block_size"] == TILE_BLOCK_MIN


def test_non_utf8_project_reports_a_read_error(tmp_path):
    project = tmp_path / "bad.ofproj"
    project.write_bytes(b'{"openfocus_project": 4, "sources": ["\xff"]}')
    ok, error, state = project_file.validate_project(str(project))
    assert not ok and error.startswith("cannot read project") and state == {}


def test_relative_source_folder_resolves_against_the_project(tmp_path, monkeypatch):
    # A hand-edited project records folders relative to itself; a same-named
    # frame under the current working directory must not be bound instead.
    project_dir = tmp_path / "project"
    _make_stack(str(project_dir / "frames"), n=1)
    decoy = tmp_path / "cwd"
    _make_stack(str(decoy / "frames"), n=1)
    monkeypatch.chdir(decoy)
    project = project_dir / "relative.ofproj"
    project.write_text(json.dumps({
        "openfocus_project": 4, "sources": ["f0.png"], "source_folders": ["frames"],
        "settings": {}}), encoding="utf-8")
    ok, error, state = project_file.validate_project(str(project))
    assert ok, error
    assert state["resolved_sources"] == [str(project_dir / "frames" / "f0.png")]


def test_project_round_trips_video_loaded_from_a_relative_path(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.image_loader import ImageStackLoader

    working_dir = tmp_path / "working"
    project_dir = tmp_path / "project"
    relative = os.path.join("media", "sample.avi")
    original = working_dir / relative
    decoy = project_dir / relative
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
    window = _window(loader.image_paths, str(original.parent))
    window.raw_images, window.image_filenames = images, names

    monkeypatch.chdir(project_dir)
    project = project_dir / "video.ofproj"
    ok, error = project_file.save_project(window, project)
    assert ok, error
    saved = json.loads(project.read_text(encoding="utf-8"))
    assert saved["sources"] == [str(original)]
    assert saved["source_folders"] == [str(original.parent)]
    ok, error, state = project_file.validate_project(project)
    assert ok, error

    restored = _window([], str(project_dir))
    restored.image_loader = ImageStackLoader()

    def load_video(*, video, scale, prepare_options, on_success, **kwargs):
        ok, error, frames, filenames = restored.image_loader.load_from_video(video, scale)
        assert ok, error
        options = prepare_options(SimpleNamespace(base_images=frames, filenames=filenames))
        restored.raw_images = options.working_images
        restored.image_filenames = options.filenames
        on_success()

    restored.source_manager = SimpleNamespace(_start_load_worker=load_video)
    project_file.apply_project(restored, state)
    assert restored.image_filenames == names
    np.testing.assert_allclose([image.mean() for image in restored.raw_images], [18, 57], atol=3)

    original.unlink()
    ok, error, state = project_file.validate_project(project)
    assert not ok and "source file(s) missing" in error and state == {}


@pytest.mark.parametrize("relative", ["sample.avi", os.path.join("media", "sample.avi")])
@pytest.mark.parametrize("version", [1, 4])
def test_generated_legacy_video_uses_its_working_directory_path(tmp_path, monkeypatch, relative, version):
    project_dir = tmp_path / "project"
    working_dir = tmp_path / "working"
    original = working_dir / relative
    decoy = project_dir / relative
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
    assert ok, error
    assert state["resolved_sources"] == [str(original)]

    original.unlink()
    ok, error, state = project_file.validate_project(project)
    assert not ok and "source file(s) missing" in error and state == {}

    ok, error, state = project_file.validate_project(project, source_root=decoy.parent)
    assert ok, error
    assert state["resolved_sources"] == [str(decoy)]


@pytest.mark.parametrize("source, folder, app_version", [
    ("sample.avi", None, "1.25"),
    ("sample.avi", "media", "2.1.0"),
    (os.path.join("media", "sample.avi"), None, None),
    (os.path.join("media", "sample.avi"), "media", None),
])
def test_portable_video_resolves_from_the_project(tmp_path, monkeypatch, source, folder, app_version):
    project_dir = tmp_path / "project"
    working_dir = tmp_path / "working"
    relative = os.path.join(folder, os.path.basename(source)) if folder else source
    original = project_dir / relative
    decoy = working_dir / relative
    for path in (original, decoy):
        path.parent.mkdir(parents=True)
        path.touch()
    if folder and relative != source:
        (project_dir / source).touch()
    monkeypatch.chdir(working_dir)
    version = 1 if app_version == "1.25" else 4
    saved = {"openfocus_project": version, "sources": [source], "settings": {}}
    if folder is not None:
        saved["source_folders"] = [folder]
    if app_version is not None:
        saved["app_version"] = app_version
    project = project_dir / "portable.ofproj"
    project.write_text(json.dumps(saved), encoding="utf-8")

    ok, error, state = project_file.validate_project(project)
    assert ok, error
    assert state["resolved_sources"] == [str(original)]

    original.unlink()
    ok, error, state = project_file.validate_project(project)
    assert not ok and "source file(s) missing" in error and state == {}


@pytest.mark.parametrize("recorded_paths", ["valid", "missing", "empty"])
def test_save_project_refuses_to_overwrite_a_source_frame(tmp_path, recorded_paths):
    paths = _make_stack(str(tmp_path / "stack"), n=2)
    before = open(paths[1], "rb").read()
    window = _window(paths, str(tmp_path / "stack"))
    if recorded_paths == "missing":
        window.image_source_paths = [str(tmp_path / "moved" / os.path.basename(path)) for path in paths]
    elif recorded_paths == "empty":
        window.image_source_paths = []
    ok, error = project_file.save_project(window, paths[1])
    assert not ok and "source" in error.lower()
    assert open(paths[1], "rb").read() == before
    # another spelling of the same file is refused too
    spelled = os.path.join(str(tmp_path), "stack", ".", "f1.png")
    assert not project_file.save_project(window, spelled)[0]
    assert open(paths[1], "rb").read() == before
    assert project_file.save_project(window, str(tmp_path / "stack" / "session.ofproj"))[0]


def test_reparse_point_allows_cloud_files_and_rejects_redirections(tmp_path, monkeypatch):
    import stat as stat_mod
    from types import SimpleNamespace

    reparse = getattr(stat_mod, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)

    assert not project_file._is_reparse_point(SimpleNamespace(st_file_attributes=0, st_reparse_tag=0))
    # Known non-surrogate cloud placeholder tags are allowed.
    for cloud_tag in (0x9000001A, 0x9000101A, 0x9000F01A, 0x80000021):
        assert not project_file._is_reparse_point(
            SimpleNamespace(st_file_attributes=reparse, st_reparse_tag=cloud_tag)
        )
    # Missing tags, symlinks, junctions, name-surrogate links, and unknown tags are rejected.
    assert project_file._is_reparse_point(SimpleNamespace(st_file_attributes=reparse))
    for rejected_tag in (
        0,
        getattr(stat_mod, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
        getattr(stat_mod, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
        0xA000001D,  # IO_REPARSE_TAG_LX_SYMLINK
        0xA0000027,  # IO_REPARSE_TAG_WCI_LINK
        0x8000001B,  # IO_REPARSE_TAG_APPEXECLINK
        0x80001234,  # unknown non-cloud tag
    ):
        assert project_file._is_reparse_point(
            SimpleNamespace(st_file_attributes=reparse, st_reparse_tag=rejected_tag)
        )

    if os.name == "nt":
        rel = tmp_path / "mask.png"
        rel.write_bytes(b"png")
        monkeypatch.chdir(tmp_path)
        project_file._require_local_reference("mask.png")
