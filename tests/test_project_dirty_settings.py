"""Project-saved settings must behave like document edits.

Regression (PF1): changing the fusion/registration method, their parameters,
brightness options, frame reversal or output sharpening updated preferences
without marking the project dirty, so closing the window could discard a
state the user believed was saved.
"""
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

import main


class _Combo:
    def __init__(self, data):
        self.data = list(data)
        self.index = 0

    def findData(self, code):  # noqa: N802 - Qt naming
        return self.data.index(code) if code in self.data else -1

    def setCurrentIndex(self, index):  # noqa: N802
        self.index = index

    def currentIndex(self):  # noqa: N802
        return self.index

    def currentData(self):  # noqa: N802
        return self.data[self.index]


class _Check:
    def __init__(self, on_toggle=None):
        self.checked = False
        self.on_toggle = on_toggle

    def setChecked(self, checked):  # noqa: N802
        checked = bool(checked)
        if checked != self.checked:
            self.checked = checked
            if self.on_toggle is not None:
                self.on_toggle(checked)

    def isChecked(self):  # noqa: N802
        return self.checked


class _Panel:
    def __init__(self):
        self._values = {}

    def values(self):
        return dict(self._values)


class _Label:
    def reset_view(self):  # noqa: N802
        pass

    def setText(self, _text):  # noqa: N802
        pass

    def setFont(self, _font):  # noqa: N802
        pass


class _Host:
    """Only the state the real dirty/settings methods touch."""

    def __init__(self):
        self.project_path = None
        self._project_dirty = False
        self._restore_depth = 0
        self.titles = []
        self.combo_fusion = _Combo(["stackmffv3", "dct", "openfocus_b"])
        self.combo_align = _Combo(["none", "ecc", "openfocus"])
        self._fusion_parameters_by_method = {}
        self._registration_parameters_by_method = {}
        self._brightness_by_method = {}
        self.fusion_parameter_panel = _Panel()
        self.registration_parameter_panel = _Panel()
        self.chk_quick_preview = _Check()
        self.chk_base_correct = _Check()
        self.chk_reverse_order = _Check()
        self.chk_sharpen_output = _Check()
        self.chk_exposure_match_rgb = _Check(self.set_exposure_match_rgb)
        self.chk_auto_defect_repair = _Check(self.set_auto_defect_repair)
        self.btn_preview_roi = _Check()
        self.defect_mask_path = ""
        self.sensor_denoise = False
        self.base_frame_correct = False
        self.exposure_match = False
        self.exposure_match_rgb = False
        self.auto_defect_repair = False
        self.stack_reverse_order = False
        self.sharpen_output = False
        self.sharpen_strength = 100
        self.raw_images = []
        self.stack_images = []
        self.lbl_source_img = _Label()
        self.lbl_result_img = _Label()
        self.persistence = []
        self.source_manager = main.SourceManager(self)
        self.transform_manager = SimpleNamespace(reset_roi_selection=lambda: None)

    def setWindowTitle(self, text):  # noqa: N802 - Qt naming
        self.titles.append(text)

    def persist_settings(self):
        self.persistence.append(True)

    def current_fusion_method(self):
        return self.combo_fusion.currentData()

    def current_alignment_method(self):
        return self.combo_align.currentData()

    def fusion_parameters_for(self, method, depth=False):
        from core.algorithms import resolve_fusion_parameters
        return resolve_fusion_parameters(
            method, self._fusion_parameters_by_method.get(method), depth=depth)

    registration_parameters_for = main.OpenFocus.registration_parameters_for
    set_exposure_match_rgb = main.OpenFocus.set_exposure_match_rgb
    set_auto_defect_repair = main.OpenFocus.set_auto_defect_repair

    def _invalidate_aligned_preview(self, *, refresh):
        pass

    def refresh_algorithm_parameters(self):
        pass

    def refresh_registration_parameters(self):
        pass


def _bind(host, *names):
    for name in names:
        setattr(host, name, main.OpenFocus.__dict__[name].__get__(host))
    return host


def _host():
    host = _Host()
    host.experimental_features = True
    host.legacy_features = True
    return _bind(
        host,
        "_update_project_title", "_mark_project_dirty", "_clear_project_dirty",
        "_mark_project_setting_changed", "_restore_scope",
        "set_fusion_method", "set_alignment_method", "set_fusion_parameters",
        "set_registration_parameters", "set_brightness_option",
        "brightness_option_for", "_set_brightness_option",
        "set_reverse_order", "set_sharpen_output", "set_sharpen_strength",
        "_capture_parameter_state", "_restore_parameter_state",
        "_restore_stack_state", "reset_parameter_memories", "reset_to_default",
    )


def test_each_project_setting_marks_the_project_dirty():
    host = _host()
    steps = [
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
    ]
    for index, step in enumerate(steps):
        host._project_dirty = False
        step()
        assert host._project_dirty, f"setting step {index} did not dirty the project"


def test_project_load_restore_scope_does_not_dirty():
    host = _host()
    with host._restore_scope():
        host.set_fusion_method("dct")
        host.set_alignment_method("ecc")
        host.set_reverse_order(True)
        host.set_sharpen_output(True)
        host.set_sharpen_strength(130)
        host.set_brightness_option("exposure_match", "dct", True)
        host.chk_exposure_match_rgb.setChecked(True)
        host.chk_auto_defect_repair.setChecked(True)
        host.set_fusion_parameters("dct", {"kernel_size": 9})
    assert not host._project_dirty, "restoring a saved project must stay clean"
    assert host.exposure_match_rgb and host.auto_defect_repair


def test_apply_after_load_uses_the_restore_scope(monkeypatch):
    import utils.project_file as project_file
    host = _bind(_host(), "persist_settings")

    def record_settings(window):
        window.persistence.append((window.current_fusion_method(),
                                   window.exposure_match_rgb, window.auto_defect_repair))

    monkeypatch.setattr(main, "save_window_settings", record_settings)
    project_file._apply_after_load(host, {"settings": {
        "fusion_method": "dct", "exposure_match_rgb": True, "auto_defect_repair": True,
    }})
    assert not host._project_dirty
    assert host.chk_exposure_match_rgb.isChecked() and host.chk_auto_defect_repair.isChecked()
    assert host.persistence == [("dct", True, True)]


def test_reset_to_default_marks_the_project_dirty(qapp):
    host = _host()
    host.sharpen_strength = 175
    host.chk_exposure_match_rgb.setChecked(True)
    host.chk_auto_defect_repair.setChecked(True)
    host._project_dirty = False
    host.reset_to_default()
    assert host._project_dirty, "Reset must leave the project marked unsaved"
    assert host.sharpen_strength == 100
    assert not host.exposure_match_rgb and not host.auto_defect_repair


def test_failed_project_open_preserves_dirty(qapp, monkeypatch):
    from utils import file_dialogs
    import utils.project_file as project_file

    monkeypatch.setattr(
        file_dialogs.FileDialog, "getOpenFileName",
        staticmethod(lambda *args, **kwargs: ("broken.ofproj", "")))
    monkeypatch.setattr(
        project_file, "validate_project_for_open",
        lambda window, path: (False, "broken project", {}))
    monkeypatch.setattr(main, "show_warning_box", lambda *args, **kwargs: None)

    host = _bind(_host(), "open_project_dialog", "_load_project_path")
    host._confirm_discard_project_changes = lambda key: True
    host._project_dirty = True
    host.open_project_dialog()
    assert host._project_dirty, "a failed project open must not clear unsaved edits"


def test_failed_project_save_preserves_dirty(qapp, monkeypatch):
    import utils.project_file as project_file

    monkeypatch.setattr(project_file, "save_project",
                        lambda window, path: (False, "disk full"))
    monkeypatch.setattr(main, "show_warning_box", lambda *args, **kwargs: None)

    host = _bind(_host(), "save_project_dialog")
    host.project_path = "session.ofproj"
    host._project_dirty = True
    host.save_project_dialog()
    assert host._project_dirty, "a failed save must not clear unsaved edits"


def test_project_sidecar_does_not_inherit_source_exif(tmp_path, monkeypatch):
    import numpy as np
    from utils import frame_pixels, image_utils
    import utils.project_file as project_file

    calls = []

    def fake_write(path, image, **kwargs):
        calls.append(kwargs)
        return True

    monkeypatch.setattr(frame_pixels, "run_pixel_worker",
                        lambda window, title, fn: fn())
    monkeypatch.setattr(image_utils, "imwrite_auto", fake_write)

    class _Window:
        raw_images = [np.zeros((2, 2, 3), np.uint8)]
        image_source_paths = []

    state = {
        "frame_order": [{"source": 0}],
        "sources": [str(tmp_path / "missing.png")],
        "scale_factor": 1.0,
    }
    created, directories = set(), set()
    project_file._persist_pathless_sources(
        _Window(), state, str(tmp_path / "session.ofproj"), created, directories)
    assert len(created) == 1 and len(directories) == 1
    assert state["sources"][0] in created
    assert calls, "the pathless source was not persisted"
    assert calls[0].get("exif") == b"", (
        "an internal project sidecar must not inherit the stack's global EXIF")


def test_nested_restore_default_marks_dirty(qapp):
    """restore_default_settings() wraps reset_to_default() in another scope."""
    host = _host()
    host._project_dirty = False
    with host._restore_scope():
        host.reset_to_default()
    assert host._project_dirty, (
        "Reset inside the menu's outer restore scope must still mark dirty")


def test_unchanged_settings_do_not_mark_dirty():
    host = _host()
    host._project_dirty = False
    host.set_fusion_method("stackmffv3")
    host.set_alignment_method("none")
    host.set_fusion_parameters("dct", {})
    host.set_reverse_order(False)
    host.set_sharpen_output(False)
    host.set_sharpen_strength(100)
    host.set_exposure_match_rgb(False)
    host.set_auto_defect_repair(False)
    assert not host._project_dirty, "writing the current values is not an edit"


def test_repeating_a_stored_brightness_choice_does_not_mark_dirty():
    host = _host()
    host._set_brightness_option("exposure_match", False)
    host._project_dirty = False
    host._set_brightness_option("exposure_match", False)
    assert not host._project_dirty, "repeating the stored choice is not an edit"


def test_unchanged_parameter_undo_does_not_mark_dirty():
    host = _host()
    host.chk_exposure_match_rgb.setChecked(True)
    host.chk_auto_defect_repair.setChecked(True)
    saved = host._capture_parameter_state()
    host._project_dirty = False
    host._restore_stack_state({"parameters_only": True, "parameters": saved})
    assert not host._project_dirty, "undoing to the same parameter state is not an edit"
    assert host.exposure_match_rgb and host.auto_defect_repair


def test_changed_parameter_undo_restores_cleanup_options_and_marks_dirty():
    host = _host()
    saved = host._capture_parameter_state()
    host.chk_exposure_match_rgb.setChecked(True)
    host.chk_auto_defect_repair.setChecked(True)
    host._project_dirty = False

    host._restore_stack_state({"parameters_only": True, "parameters": saved})

    assert not host.exposure_match_rgb and not host.auto_defect_repair
    assert host._project_dirty


def test_unchanged_template_application_does_not_mark_dirty(monkeypatch):
    import utils.project_file as project_file

    host = _host()
    template = {"fusion_method": "dct"}
    monkeypatch.setattr(project_file, "_collect_state",
                        lambda window: {"settings": dict(template)})
    monkeypatch.setattr(project_file, "template_from_state",
                        lambda state: dict(state["settings"]))
    monkeypatch.setattr(project_file, "_apply_after_load",
                        lambda window, state: None)
    host._project_dirty = False
    project_file.apply_template(host, dict(template))
    assert not host._project_dirty, "reapplying identical settings is not an edit"


def test_changed_template_application_marks_dirty(monkeypatch):
    import utils.project_file as project_file

    host = _host()
    states = iter([
        {"settings": {"fusion_method": "dct"}},
        {"settings": {"fusion_method": "dct"}},
        {"settings": {"fusion_method": "guided_filter"}},
    ])
    monkeypatch.setattr(project_file, "_collect_state",
                        lambda window: next(states))
    monkeypatch.setattr(project_file, "template_from_state",
                        lambda state: dict(state["settings"]))
    monkeypatch.setattr(project_file, "_apply_after_load",
                        lambda window, state: None)
    host._project_dirty = False
    project_file.apply_template(host, {"fusion_method": "guided_filter"})
    assert host._project_dirty, "a template that changes settings is an edit"
