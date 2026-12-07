"""Behavioral regressions for the manual depth dialog (DM-A01–DM-A16).

Thread races use real QThreads and Events; only the expensive backend boundary
is replaced. Measurement tests below deliberately execute the real algorithms.
"""
import json
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import cv2
import numpy as np
import pytest

from tests.test_depth_map import _synthetic_thirds


def _wait(qapp, predicate, timeout=60000):
    # The first measurement in a process compiles its kernel, which can take
    # tens of seconds while other test processes share the cores.
    from PyQt6.QtTest import QTest
    deadline = time.monotonic() + timeout / 1000
    while not predicate():
        assert time.monotonic() < deadline, "Qt condition did not settle"
        QTest.qWait(1)
    qapp.processEvents()


def _ramp(images, method, **kwargs):
    h, w = images[0].shape[:2]
    return np.broadcast_to(np.linspace(0, 1, w, dtype=np.float32), (h, w)).copy()


def _select(combo, data):
    index = combo.findData(data)
    assert index >= 0, data
    combo.setCurrentIndex(index)


def _idle_actions(dialog):
    assert not dialog.compute_btn.isHidden()
    assert dialog.compute_btn.isEnabled()
    assert dialog.cancel_btn.isHidden()


def _busy_actions(dialog, cancelling=False):
    assert not dialog.compute_btn.isHidden()
    assert not dialog.compute_btn.isEnabled()
    assert not dialog.cancel_btn.isHidden()
    assert dialog.cancel_btn.isEnabled() is not cancelling


def _click_and_finish(qapp, dialog):
    dialog.compute_btn.click()
    _wait(qapp, lambda: dialog._worker is None)
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert dialog._index01 is not None
    assert dialog._has_current_map()
    _idle_actions(dialog)


@pytest.fixture
def depth_dialog(qapp, monkeypatch, tmp_path):
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QWidget
    import dialogs.depthmap as dm
    settings = QSettings(str(tmp_path / "depth-preferences.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(dm, "get_settings", lambda: settings)
    dialogs, releases, windows, threads = [], [], [], []

    def create(method="dct", frames=None, output=None, context=None, **attributes):
        from PyQt6.QtWidgets import QListWidget, QListWidgetItem
        from controllers.output_manager import OutputManager, OutputRecord, OUTPUT_RECORD_ROLE
        window = QWidget()
        window.experimental_features = True
        window.legacy_features = True
        window.raw_images = frames if frames is not None else _synthetic_thirds(48, 64)
        window.image_filenames = [f"capture-{i}.tif" for i in range(len(window.raw_images))]
        window.current_fusion_method = lambda: method
        window.ui_theme = "dark"
        window.use_gpu = False
        window.thread_count = 1
        window.fusion_result = np.full_like(window.raw_images[0], 231)
        from core.algorithms import resolve_fusion_parameters, resolve_registration_parameters
        window.current_alignment_method = lambda: 'none'
        window.fusion_parameters_for = lambda selected, depth=False: resolve_fusion_parameters(selected, depth=depth)
        window.registration_parameters_for = resolve_registration_parameters
        for key, value in attributes.items():
            setattr(window, key, value)
        if output is not None:
            window.output_list = QListWidget(window)
            window.output_manager = OutputManager(window)
            record = OutputRecord.create(output, "历史输出-é", context=context)
            item = QListWidgetItem(record.label, window.output_list)
            item.setData(OUTPUT_RECORD_ROLE, record)
            item.setSelected(True)
        dialog = dm.DepthMapDialog(window)
        windows.append(window)
        dialogs.append(dialog)
        dialog.show()
        qapp.processEvents()
        return dialog, window

    create.releases = releases
    create.threads = threads
    create.settings = settings
    yield create
    # Always release native-step barriers before closing. Orphans must drain
    # even when the body failed an assertion, otherwise pytest itself aborts.
    for release in releases:
        release.set()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    for dialog in dialogs:
        if not sip.isdeleted(dialog) and not dialog._closing:
            dialog.reject()
    _wait(qapp, lambda: not dm._ORPHAN_WORKERS)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    for window in windows:
        if not sip.isdeleted(window):
            window.close()
            window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def _output_context(frames, output, method="dct", **kwargs):
    from core.render_context import build_render_context
    return build_render_context(frames, output, algorithm=method,
        filenames=[f"historical-{i}.tif" for i in range(len(frames))],
        source_indices=[2 + i * 3 for i in range(len(frames))], **kwargs)


def test_switch_depth_measure_reuses_compatible_workspace_output(depth_dialog, qapp, monkeypatch):
    from PyQt6.QtWidgets import QListWidgetItem
    from controllers.output_manager import OutputRecord, OUTPUT_RECORD_ROLE
    from core import depth_map
    from core.algorithms import resolve_fusion_parameters
    from dialogs.depthmap import DepthMapDialog

    frames = _synthetic_thirds(48, 64)
    image = frames[0].copy()
    existing, window = depth_dialog('openfocus_b', frames, image,
        _output_context(frames, image, 'openfocus_b', source_revision=3))
    existing.reject()

    params = resolve_fusion_parameters('openfocus_c', {'smoothing': 7})
    for revision in (2, 3):
        index = np.full(image.shape[:2], revision / 4, dtype=np.float32)
        context = _output_context(frames, image, 'openfocus_c', source_revision=revision,
            rendered_depth={'method': 'openfocus_c', 'frame_count': len(frames),
                            'roi_rect': None, 'index': index, 'valid_rect': (0, 0, 64, 48),
                            'reverse_order': False, 'parameters': params})
        record = OutputRecord.create(image, f'Saved C {revision}', context=context)
        item = QListWidgetItem(record.label, window.output_list)
        item.setData(OUTPUT_RECORD_ROLE, record)
    computed = []
    def compute(images, method, **kwargs):
        computed.append(method)
        return _ramp(images, method)
    monkeypatch.setattr(depth_map, 'compute_focus_index', compute)
    dialog = DepthMapDialog(window)
    try:
        dialog.show()
        _select(dialog.method_combo, 'openfocus_c')
        _wait(qapp, dialog._has_current_map)
        assert computed == []
        np.testing.assert_array_equal(dialog._index01, index)
        assert dialog.fusion_parameter_panel.editors['smoothing'].value() == 7
        assert 'Saved C 3' in dialog.lbl_source.text()
        dialog.fusion_parameter_panel.editors['smoothing'].setValue(9)
        assert not dialog._has_current_map() and not computed
        _click_and_finish(qapp, dialog)
        assert computed == ['openfocus_c']
        assert not dialog._map_rendered
    finally:
        dialog.reject()


@pytest.mark.parametrize("method", ["dct", "gfgfgf", "openfocus_b", "openfocus_c", "dtcwt", "stackmffv3"])
def test_depth_open_and_switch_require_explicit_compute(depth_dialog, qapp, monkeypatch, method):
    """DM-A01: no constructor, source, alignment, method or display auto-start."""
    import dialogs.depthmap as dm
    created = []
    worker_class = dm.DepthWorker

    class ObservedWorker(worker_class):
        def __init__(self, *args, **kwargs):
            created.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(dm, "DepthWorker", ObservedWorker)
    frames = _synthetic_thirds(48, 64)
    output = frames[0].copy()
    context = _output_context(frames, output, method)
    dialog, _ = depth_dialog(method, frames, output, context)
    for source in ("current", "output", "current"):
        _select(dialog.source_combo, source)
        for index in range(dialog.align_combo.count()):
            if dialog.align_combo.isEnabled():
                dialog.align_combo.setCurrentIndex(index)
        for selected in ("dct", "gfgfgf", "openfocus_b", "openfocus_c", "dtcwt", "stackmffv3"):
            _select(dialog.method_combo, selected)
            from core.algorithms import get_fusion
            assert set(dialog.fusion_parameter_panel.editors) == {
                spec.key for spec in get_fusion(selected).depth.parameters}
            item = dialog.method_combo.model().item(dialog.method_combo.currentIndex())
            if item.isEnabled():
                _idle_actions(dialog)
            else:
                assert not dialog.compute_btn.isEnabled()
                assert dialog.cancel_btn.isHidden()
    dialog.gamma_spin.setValue(1.7)
    dialog.smooth_spin.setValue(2)
    dialog.invert_chk.setChecked(True)
    qapp.processEvents()
    assert created == []
    assert dialog._worker is None


def test_depth_compute_click_publishes_only_one_current_result(depth_dialog, monkeypatch, qapp):
    """DM-A02: disabled double-click cannot replace the captured request."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from core import depth_map
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    calls = []

    def compute(images, method, **kwargs):
        calls.append((images, method))
        entered.set()
        assert release.wait(10)
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, "compute_focus_index", compute)
    dialog, _ = depth_dialog()
    dialog.fusion_parameter_panel.editors['kernel_size'].setValue(13)
    QTest.mouseClick(dialog.compute_btn, Qt.MouseButton.LeftButton)
    _wait(qapp, entered.is_set)
    worker = dialog._worker
    QTest.mouseDClick(dialog.compute_btn, Qt.MouseButton.LeftButton)
    dialog._compute()  # Also protect direct/late activation.
    assert dialog._worker is worker
    _busy_actions(dialog)
    assert len(calls) == 1
    release.set()
    _wait(qapp, lambda: dialog._worker is None)
    assert dialog._map_method == "dct"
    assert dialog._map_parameters["kernel_size"] == 13
    assert dialog._map_request == dialog._request
    np.testing.assert_array_equal(dialog._index01, _ramp(calls[0][0], "dct"))
    _idle_actions(dialog)


def _measurement_case(method):
    """Analytic kernel fixtures for the classical measures."""
    h = w = 128
    yy, xx = np.indices((h, w))
    checker = ((xx + yy) % 2 * 2 - 1)
    first = np.full((h, w), 128, np.uint8)
    if method == "dct":
        # Nine sharp 8px blocks survive k=1, but are a minority in k=7.
        second = first.copy()
        second[48:72, 48:72] = (128 + 70 * checker[48:72, 48:72]).astype(np.uint8)
        values, region, expected = (1, 7), np.s_[56:64, 56:64], (1, 0)
    elif method == "gfgfgf":
        # A one-code-value step stays below the GFG threshold. k=1 has no
        # residual; k=31 exposes the low-contrast boundary through IR.
        second = np.where(xx < 64, 128, 129).astype(np.uint8)
        values, region, expected = (1, 31), np.s_[40:88, 58:62], (0, 1)
    else:
        raise ValueError(method)
    return [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for image in (first, second)], values, region, expected


@pytest.mark.parametrize("method", ["dct", "gfgfgf"])
def test_depth_parameter_edits_change_measurement(depth_dialog, qapp, method):
    """DM-A03: actual backend decisions in a predefined image region."""
    frames, values, region, expected = _measurement_case(method)
    dialog, _ = depth_dialog(method, frames)
    control = dialog.fusion_parameter_panel.editors['kernel_size']
    for value, winning_frame in zip(values, expected):
        control.setValue(value)
        _click_and_finish(qapp, dialog)
        decisions = dialog._index01[region]
        assert np.mean(decisions == winning_frame) > 0.9, (method, value, decisions.mean())
        # Remote flat background is unaffected by the local feature.
        assert np.mean(dialog._index01[16:24, 16:24] == 0) > 0.95


def _openfocus_transition_frames():
    """Sharp checkerboard halves in opposite frames, so the depth map has
    exactly one transition band between them."""
    h = w = 128
    yy, xx = np.indices((h, w))
    checker = ((xx + yy) % 2 * 2 - 1)
    sharp = (128 + 50 * checker).astype(np.uint8)
    flat = np.full((h, w), 128, np.uint8)
    first = sharp.copy()
    first[:, 64:] = flat[:, 64:]
    second = sharp.copy()
    second[:, :64] = flat[:, :64]
    return [cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) for image in (first, second)]


@pytest.mark.parametrize("method,control", [
    ("openfocus_b", "smoothing"),
    ("openfocus_c", "smoothing"),
])
def test_openfocus_depth_smoothing_edit_changes_measurement(
        depth_dialog, qapp, method, control):
    """B and C expose their fusion smoothing to the depth dialog; editing it
    must reach the shared estimator and soften the decision boundary."""
    from core.depth_map import compute_focus_index

    frames = _openfocus_transition_frames()
    # Compile both the guided filter and the estimator's row kernels before
    # the first click starts the bounded wait for the Qt worker to publish.
    compute_focus_index(frames, method, {control: 0}, thread_count=1)
    dialog, _ = depth_dialog(method, frames)
    editor = dialog.fusion_parameter_panel.editors[control]
    editor.setValue(0)
    _click_and_finish(qapp, dialog)
    unsmoothed = dialog._index01.copy()
    editor.setValue(8)
    _click_and_finish(qapp, dialog)
    smoothed = dialog._index01
    assert np.any((smoothed > 1e-6) & (smoothed < 1 - 1e-6))
    assert not np.array_equal(unsmoothed, smoothed)


def test_depth_parameter_drafts_are_local_and_not_overridden(depth_dialog, monkeypatch, qapp):
    """DM-A04: context seeds once; B/C and each source have local drafts."""
    from core import depth_map
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    from copy import deepcopy
    from core.algorithms import resolve_fusion_parameters
    drafts = {'dct': {'kernel_size': 9},
              'openfocus_b': {'radius': 7, 'smoothing': 2.0 / .24},
              'openfocus_c': {'smoothing': 4.0 / .6}, 'dtcwt': {'N': 5}}
    before = deepcopy(drafts)
    def parameters_for(method, depth=False):
        return resolve_fusion_parameters(method, drafts.get(method), depth=depth)
    frames = _synthetic_thirds(48, 64)
    output = frames[0].copy()
    context = _output_context(frames, output, parameters={"kernel_size": 19})
    dialog, window = depth_dialog("dct", frames, output, context,
        fusion_parameters_for=parameters_for)
    editors = dialog.fusion_parameter_panel.editors
    assert editors['kernel_size'].value() == 19
    editors['kernel_size'].setValue(23)
    _select(dialog.method_combo, "openfocus_b")
    editors = dialog.fusion_parameter_panel.editors
    assert editors['radius'].value() == 7
    assert editors['smoothing'].text() == '8'
    editors['radius'].setValue(1)
    assert dialog._parameters_for('openfocus_b')['smoothing'] == drafts['openfocus_b']['smoothing']
    editors['smoothing'].setValue(6.0)
    _select(dialog.method_combo, "openfocus_c")
    editors = dialog.fusion_parameter_panel.editors
    # C exposes only its fusion smoothing to the depth map.
    assert set(editors) == {'smoothing'}
    assert editors['smoothing'].text() == '7'
    assert dialog._parameters_for('openfocus_c')['smoothing'] == drafts['openfocus_c']['smoothing']
    editors['smoothing'].setValue(5.0)
    _select(dialog.method_combo, "openfocus_b")
    editors = dialog.fusion_parameter_panel.editors
    assert editors['radius'].value() == 1
    assert editors['smoothing'].value() == pytest.approx(6.0)
    _select(dialog.method_combo, "dtcwt")
    assert 'mode' not in dialog.fusion_parameter_panel.editors
    _select(dialog.method_combo, "dct")
    editors = dialog.fusion_parameter_panel.editors
    assert editors['kernel_size'].value() == 23
    _select(dialog.source_combo, "current")
    editors = dialog.fusion_parameter_panel.editors
    assert editors['kernel_size'].value() == 9
    editors['kernel_size'].setValue(11)
    _select(dialog.source_combo, "output")
    editors = dialog.fusion_parameter_panel.editors
    assert editors['kernel_size'].value() == 23
    _click_and_finish(qapp, dialog)
    assert dialog._map_parameters["kernel_size"] == 23
    assert context.parameters == {"kernel_size": 19}
    _select(dialog.texture_combo, "color")
    _select(dialog.map_combo, "gray")
    dialog.gamma_spin.setValue(1.8)
    dialog.smooth_spin.setValue(2)
    dialog.invert_chk.setChecked(True)
    dialog.relief_spin.setValue(27)
    dialog.reject()
    assert drafts == before
    reopened, _ = depth_dialog('dct', fusion_parameters_for=parameters_for)
    assert reopened.fusion_parameter_panel.editors['kernel_size'].value() == 9
    assert reopened.texture_combo.currentData() == "auto"
    assert reopened.map_combo.currentData() == "gray"
    assert reopened.gamma_spin.value() == pytest.approx(1.8)
    assert reopened.smooth_spin.value() == 2
    assert reopened.invert_chk.isChecked()
    assert reopened.relief_spin.value() == 27


@pytest.mark.parametrize("commit", ["enter", "focus", "plus", "minus"])
def test_depth_kernel_editor_normalizes_once(depth_dialog, qapp, commit):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QStyle, QStyleOptionSpinBox
    from utils.validators import normalize_kernel_size
    dialog, _ = depth_dialog()
    editor = dialog.fusion_parameter_panel.editors['kernel_size'].lineEdit()
    dialog.fusion_parameter_panel.editors['kernel_size'].setValue(9)
    before = dialog._request
    if commit in ("enter", "focus"):
        editor.setFocus()
        editor.selectAll()
        QTest.keyClicks(editor, "12")
        if commit == "enter":
            QTest.keyClick(editor, Qt.Key.Key_Return)
        else:
            dialog.method_combo.setFocus()
        expected = normalize_kernel_size(12)
    else:
        spin = dialog.fusion_parameter_panel.editors['kernel_size']
        options = QStyleOptionSpinBox()
        spin.initStyleOption(options)
        control = (QStyle.SubControl.SC_SpinBoxUp if commit == "plus"
                   else QStyle.SubControl.SC_SpinBoxDown)
        button = spin.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox, options, control, spin)
        QTest.mouseClick(spin, Qt.MouseButton.LeftButton, pos=button.center())
        expected = 11 if commit == "plus" else 7
    qapp.processEvents()
    assert dialog.fusion_parameter_panel.editors['kernel_size'].value() == expected
    assert int(editor.text()) == expected
    assert dialog._parameters_for("dct")['kernel_size'] == expected
    assert dialog._request == before + 1
    revision = dialog._request
    dialog.fusion_parameter_panel.editors['kernel_size'].setValue(expected)
    qapp.processEvents()
    assert dialog._request == revision
    assert dialog._worker is None


def test_depth_change_cancels_without_restart(depth_dialog, monkeypatch, qapp):
    """DM-A05: edits cancel the one worker without creating a queued request."""
    from core import depth_map
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    calls = []

    def compute(images, method, **kwargs):
        calls.append(method)
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, "compute_focus_index", compute)
    # The measurement backend is mocked; exercise DTCWT selection even when
    # its optional package is unavailable on this Python installation.
    monkeypatch.setattr('ui.algorithm_combo._package_available', lambda _name: True)
    dialog, _ = depth_dialog()
    dialog.compute_btn.click()
    _wait(qapp, entered.is_set)
    first = dialog._worker
    _select(dialog.method_combo, "openfocus_b")
    dialog.fusion_parameter_panel.editors['radius'].setValue(1)
    _select(dialog.method_combo, "dtcwt")
    _select(dialog.method_combo, "stackmffv3")
    assert dialog._worker is first
    _busy_actions(dialog, cancelling=True)
    dialog.compute_btn.click()
    release.set()
    _wait(qapp, lambda: dialog._worker is None)
    assert calls == ["dct"]
    assert dialog._index01 is None
    _idle_actions(dialog)
    _click_and_finish(qapp, dialog)
    assert calls == ["dct", "stackmffv3"]
    assert dialog._map_method == "stackmffv3"
    # DTCWT follows the parent parameter value when the draft is first created.
    _select(dialog.method_combo, "dtcwt")
    assert calls == ["dct", "stackmffv3"]
    _click_and_finish(qapp, dialog)
    assert calls == ["dct", "stackmffv3", "dtcwt"]
    assert dialog._map_parameters['N'] == dialog.window_main.fusion_parameters_for('dtcwt', depth=True)['N']


def test_depth_late_signals_cannot_replace_active_result(depth_dialog, monkeypatch, qapp):
    """DM-A06: identity and revision guard every outcome and cleanup callback."""
    from core import depth_map
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    dialog, _ = depth_dialog()
    dialog.compute_btn.click()
    obsolete = dialog._worker
    _wait(qapp, lambda: dialog._worker is None)
    assert dialog._has_current_map()
    previous = dialog._index01.copy()
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)

    def blocked(images, method, **kwargs):
        entered.set()
        assert release.wait(10)
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, "compute_focus_index", blocked)
    dialog.compute_btn.click()
    _wait(qapp, entered.is_set)
    active = dialog._worker
    status = dialog.status_lbl.text()
    for revision in (active.request - 1, active.request):
        # Equal revision still cannot authorize an unrelated worker.
        obsolete.request = revision
        dialog._computed(np.ones_like(previous), obsolete)
        dialog._failed("late failure", obsolete)
        dialog._progress(99, 100, obsolete)
        dialog._worker_finished(obsolete)
        assert dialog._worker is active
        assert dialog.status_lbl.text() == status
        np.testing.assert_array_equal(dialog._index01, previous)
        assert dialog._worker_outcome is None
        _busy_actions(dialog)
    dialog.fusion_parameter_panel.editors['kernel_size'].setValue(3)
    assert active.request != dialog._request
    release.set()
    _wait(qapp, lambda: dialog._worker is None)
    np.testing.assert_array_equal(dialog._index01, previous)
    assert dialog._stale
    _idle_actions(dialog)


@pytest.mark.parametrize("outcome", ["cancel", "failure", "no-outcome", "start-failure"])
def test_depth_actions_recover_after_cancel_and_failure(depth_dialog, monkeypatch, qapp, outcome):
    """DM-A07: abnormal endings retain the last map and recover actions."""
    from core import depth_map
    from locales import trans
    import dialogs.depthmap as dm
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    previous = dialog._index01.copy()
    with monkeypatch.context() as fault:
        if outcome == "start-failure":
            fault.setattr(dm.DepthWorker, "start", lambda self: (_ for _ in ()).throw(RuntimeError("start blocked")))
        elif outcome == "no-outcome":
            fault.setattr(dm.DepthWorker, "run", lambda self: None)
        else:
            entered, release = Event(), Event()
            depth_dialog.releases.append(release)

            def compute(images, method, **kwargs):
                entered.set()
                assert release.wait(10)
                if outcome == "failure":
                    raise ValueError("measurement unavailable")
                return _ramp(images, method)

            fault.setattr(depth_map, "compute_focus_index", compute)
        dialog.compute_btn.click()
        if outcome in ("cancel", "failure"):
            _wait(qapp, entered.is_set)
            _busy_actions(dialog)
            if outcome == "cancel":
                dialog.cancel_btn.click()
                _busy_actions(dialog, cancelling=True)
            release.set()
        _wait(qapp, lambda: dialog._worker is None)
        np.testing.assert_array_equal(dialog._index01, previous)
        assert dialog._stale
        assert not dialog.lbl_map_state.isHidden()
        _idle_actions(dialog)
        expected = {"cancel": trans.t("depth_cancelled"), "failure": "measurement unavailable",
                    "no-outcome": trans.t("depth_no_outcome"), "start-failure": "start blocked"}[outcome]
        assert expected in dialog.status_lbl.text()
    assert not dialog._has_current_map()
    _click_and_finish(qapp, dialog)
    assert not dialog._stale


@pytest.mark.parametrize("change", ["kernel", "levels", "source", "alignment", "revision"])
def test_depth_stale_map_blocks_every_export(depth_dialog, monkeypatch, qapp, change):
    """DM-A08: handler guards agree with buttons, including revision mismatch."""
    from core import depth_map
    from utils.file_dialogs import FileDialog
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    if change == 'levels':
        monkeypatch.setattr('ui.algorithm_combo._package_available', lambda _name: True)
    frames = _synthetic_thirds(48, 64)
    image = frames[0].copy()
    dialog, _ = depth_dialog("dtcwt" if change == "levels" else "dct", frames, image,
                             _output_context(frames, image, "dtcwt" if change == "levels" else "dct"))
    if change == "alignment":
        _select(dialog.source_combo, "current")
    _click_and_finish(qapp, dialog)
    previous = dialog._index01.copy()
    if change == "kernel":
        dialog.fusion_parameter_panel.editors['kernel_size'].setValue(3)
    elif change == "levels":
        dialog._sync_method_controls()
        dialog._invalidate_computation()
    elif change == "source":
        _select(dialog.source_combo, "current")
    elif change == "alignment":
        dialog.align_combo.setCurrentIndex((dialog.align_combo.currentIndex() + 1) % dialog.align_combo.count())
    else:
        dialog._request += 1
        dialog._reconcile_controls()
    assert not dialog._has_current_map()
    for button in (dialog.btn_save_color, dialog.btn_save_raw, dialog.btn_save_3d, dialog.btn_save_physical):
        assert not button.isEnabled()
    asked = []
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: asked.append(1) or ("", ""))
    dialog._save(True)
    dialog._save(False)
    dialog._save_physical()
    dialog._export_3d()
    assert asked == []
    np.testing.assert_array_equal(dialog._index01, previous)
    if change != "revision":
        assert not dialog.lbl_map_state.isHidden()
        assert dialog.lbl_map_state.text()
        assert dialog._mesh_height is None and dialog._mesh_texture is None
    # No actual registration is needed to check the new explicit request.
    _select(dialog.align_combo, "none")
    _click_and_finish(qapp, dialog)
    assert dialog.btn_save_color.isEnabled()
    assert dialog.btn_save_3d.isEnabled()


def test_depth_automatic_texture_uses_matching_output(depth_dialog, monkeypatch, qapp):
    """DM-A09: selected historical output remains bound after main-window edits."""
    from core import depth_map
    from utils.image_utils import to_display_uint8
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    frames = _synthetic_thirds(48, 64)
    image = np.zeros((48, 64, 3), np.uint16)
    yy, xx = np.indices(image.shape[:2])
    image[..., 0] = yy * 1024
    image[..., 1] = xx * 1024
    image[..., 2] = np.array([0, 40000, 65535], np.uint16)[(xx + yy) % 3]
    context = _output_context(frames, image, roi_rect=(7, 5, 25, 19), roi_mode="paste")
    dialog, window = depth_dialog("dct", frames, image, context)
    assert dialog.texture_combo.currentData() == "auto"
    _click_and_finish(qapp, dialog)
    expected = to_display_uint8(image[5:24, 7:32])
    np.testing.assert_array_equal(dialog._mesh_texture, expected)
    assert "历史输出-é" in dialog.lbl_texture_source.text()
    window.fusion_result = np.full_like(image, 12345)
    window.raw_images = [np.zeros_like(frame) for frame in frames]
    window.output_list.clearSelection()
    dialog._refresh_preview()
    np.testing.assert_array_equal(dialog._mesh_texture, expected)


def test_depth_overlay_develops_texture_with_the_pixels_own_metadata(depth_dialog, qapp):
    from core.render_context import build_render_context
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    def metadata(model, neutral):
        return LinearDNGMetadata(
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            neutral, "Maker", model)

    record_meta = metadata("Historical", (0.5, 1.0, 0.7))
    stack_meta = metadata("Current", (0.8, 1.0, 0.6))
    frames = [np.full((24, 32, 3), 9000, np.uint16)]
    image = np.full((24, 32, 3), 7000, np.uint16)

    context = build_render_context(frames, image,
                                   linear_dng_metadata=record_meta)
    dialog, window = depth_dialog("dct", frames, image, context)
    window.linear_dng_metadata = stack_meta
    dialog._index01 = np.zeros((24, 32), np.float32)
    dialog._map_output_texture = image
    dialog._map_context = context
    dialog._map_linear_dng_metadata = record_meta
    dialog._map_request = dialog._request
    dialog._stale = False
    dialog._map_valid_mask = None
    dialog.overlay_chk.blockSignals(True)
    dialog.overlay_chk.setChecked(False)
    colored = dialog._stereo_source_texture()()
    dialog.overlay_chk.setChecked(True)
    dialog.opacity_spin.blockSignals(True)
    dialog.opacity_spin.setValue(0.5)
    out = dialog._stereo_source_texture()()
    base = to_display_uint8(develop_linear(image, record_meta)).astype(np.float32)
    expected = np.clip(base * 0.5 + colored.astype(np.float32) * 0.5,
                       0, 255).astype(np.uint8)
    np.testing.assert_array_equal(out, expected)

    # A historical map without its own metadata must stay undisplayed rather
    # than inheriting the currently loaded stack calibration.
    context_no_meta = build_render_context(frames, image)
    dialog2, window2 = depth_dialog("dct", frames, image, context_no_meta)
    window2.linear_dng_metadata = stack_meta
    dialog2._index01 = np.zeros((24, 32), np.float32)
    dialog2._map_output_texture = image
    dialog2._map_context = context_no_meta
    dialog2._map_linear_dng_metadata = None
    dialog2._map_request = dialog2._request
    dialog2._stale = False
    dialog2._map_valid_mask = None
    dialog2.overlay_chk.blockSignals(True)
    dialog2.overlay_chk.setChecked(False)
    colored2 = dialog2._stereo_source_texture()()
    dialog2.overlay_chk.setChecked(True)
    dialog2.opacity_spin.blockSignals(True)
    dialog2.opacity_spin.setValue(0.5)
    base2 = to_display_uint8(image).astype(np.float32)
    expected2 = np.clip(base2 * 0.5 + colored2.astype(np.float32) * 0.5,
                        0, 255).astype(np.uint8)
    np.testing.assert_array_equal(dialog2._stereo_source_texture()(), expected2)


@pytest.mark.parametrize("method,reverse", [("dct", False), ("openfocus_b", True), ("openfocus_c", True)])
def test_depth_automatic_texture_uses_completed_source_frame(depth_dialog, monkeypatch, qapp, method, reverse):
    """DM-A10: registration and reversal determine first-frame pixels/identity."""
    from core import compare_worker, depth_map
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    frames = [np.full((24, 32, 3), (10 + i, 60 + i, 120 + i), np.uint8) for i in range(3)]
    aligned = [frame + 20 for frame in frames]
    monkeypatch.setattr(compare_worker, "align_frames", lambda *a, **k: aligned)
    dialog, window = depth_dialog(method, frames, stack_reverse_order=reverse)
    _select(dialog.align_combo, "ecc")
    _click_and_finish(qapp, dialog)
    first = 2 if reverse else 0
    np.testing.assert_array_equal(dialog._mesh_texture, aligned[first])
    assert dialog._map_indices[0] == first
    assert dialog._map_names[0] == window.image_filenames[first]
    assert window.image_filenames[first] in dialog.lbl_texture_source.text()
    frame_choices = [dialog.texture_combo.itemData(i) for i in range(dialog.texture_combo.count())
                     if isinstance(dialog.texture_combo.itemData(i), tuple)]
    assert len(frame_choices) == 3
    assert all(choice[0] == "frame" and len(choice) == 3 for choice in frame_choices)
    assert {choice[2] for choice in frame_choices} == {0, 1, 2}
    # Explicit frame choice survives ordinary redraws.
    chosen = next(choice for choice in frame_choices if choice[2] == 1)
    _select(dialog.texture_combo, chosen)
    dialog._refresh_preview()
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert dialog.texture_combo.currentData() == chosen
    np.testing.assert_array_equal(dialog._mesh_texture, aligned[1])
    assert not np.array_equal(dialog._mesh_texture, frames[1])


def test_depth_texture_and_2d_colormap_are_independent(depth_dialog, monkeypatch, qapp):
    """DM-A11: 2D controls cannot recolor an automatic photograph."""
    from dialogs.depthmap import _depth_color_pixels
    from core import depth_map
    calls = []

    def compute(images, method, **kwargs):
        calls.append(method)
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, "compute_focus_index", compute)
    frames = _synthetic_thirds(48, 64)
    output = frames[0].copy()
    dialog, _ = depth_dialog("dct", frames, output, _output_context(frames, output))
    _click_and_finish(qapp, dialog)

    def colorized():
        return _depth_color_pixels(dialog._index01, dialog._map_valid_mask, dialog._color_options())

    texture = dialog._mesh_texture.copy()
    _select(dialog.map_combo, "gray")
    dialog.gamma_spin.setValue(1)
    colored = colorized()
    _select(dialog.map_combo, "jet")
    dialog.gamma_spin.setValue(2)
    assert np.mean(np.abs(colorized().astype(float) - colored)) > 10
    np.testing.assert_array_equal(dialog._mesh_texture, texture)
    dialog.invert_chk.setChecked(not dialog.invert_chk.isChecked())
    dialog.smooth_spin.setValue(2)
    np.testing.assert_array_equal(dialog._mesh_texture, texture)
    plain = colorized()
    dialog.overlay_chk.setChecked(True)
    dialog.opacity_spin.setValue(0.25)
    expected_overlay = (texture.astype(np.float32) * 0.75 + plain.astype(np.float32) * 0.25).astype(np.uint8)
    np.testing.assert_array_equal(colorized(), expected_overlay)
    np.testing.assert_array_equal(dialog._mesh_texture, texture)
    dialog.overlay_chk.setChecked(False)
    _select(dialog.texture_combo, "color")
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    pseudocolor = dialog._mesh_texture.copy()
    _select(dialog.map_combo, "gray")
    dialog.gamma_spin.setValue(0.5)
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert np.mean(np.abs(dialog._mesh_texture.astype(float) - pseudocolor)) > 10
    dialog.overlay_chk.setChecked(False)
    np.testing.assert_array_equal(dialog._mesh_texture, colorized())
    assert calls == ["dct"]


@pytest.mark.parametrize("gray", [False, True])
def test_depth_texture_handles_domain_and_bit_depth(depth_dialog, monkeypatch, qapp, gray):
    """DM-A12: nonzero ROI, 16-bit display conversion, grayscale expansion."""
    from core import depth_map
    from utils.image_utils import to_display_uint8
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    h, w = 30, 42
    x = np.array([0, 40000, 65535], np.uint16)[np.arange(w) % 3]
    image = np.broadcast_to(x, (h, w)).copy()
    if not gray:
        image = np.stack([image, np.roll(image, 1, axis=1), np.roll(image, 2, axis=1)], axis=2)
    frames = [np.full((h, w, 3), value, np.uint8) for value in (21, 91)]
    context = _output_context(frames, image, roi_rect=(5, 7, 24, 16), roi_mode="paste")
    dialog, _ = depth_dialog("dct", frames, image, context)
    _click_and_finish(qapp, dialog)
    expected = to_display_uint8(image[7:23, 5:29])
    if gray:
        expected = cv2.cvtColor(expected, cv2.COLOR_GRAY2BGR)
    np.testing.assert_array_equal(dialog._mesh_texture, expected)
    # Current frames have the same full dimensions as the historical image;
    # dimensions alone never authorize that output as their texture.
    _select(dialog.texture_combo, "output")
    _select(dialog.source_combo, "current")
    _click_and_finish(qapp, dialog)
    np.testing.assert_array_equal(dialog._mesh_texture, frames[0])
    assert dialog.texture_combo.currentData() == "auto"
    output_index = dialog.texture_combo.findData("output")
    assert output_index < 0 or not dialog.texture_combo.model().item(output_index).isEnabled()


@pytest.mark.parametrize('source_mode', ['current', 'output'])
def test_depth_texture_develops_native_raw(depth_dialog, monkeypatch, qapp, source_mode):
    from core import depth_map
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    frame = np.full((48, 64, 3), [7000, 11000, 14000], np.uint16)
    frames = [frame, frame.copy()]
    metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), 'Canon', 'Canon EOS R6')
    if source_mode == 'output':
        result = frame.copy()
        context = _output_context(frames, result, linear_dng_metadata=metadata)
        dialog, _ = depth_dialog('dct', frames, result, context)
    else:
        dialog, _ = depth_dialog('dct', frames, linear_dng_metadata=metadata)
    _click_and_finish(qapp, dialog)
    expected = to_display_uint8(develop_linear(frame, metadata))
    np.testing.assert_array_equal(dialog._mesh_texture, expected)


@pytest.mark.parametrize("texture_kind", ["auto", "frame", "output"])
def test_depth_obj_uses_the_resolved_preview_texture(depth_dialog, monkeypatch, qapp, tmp_path, texture_kind):
    """DM-A13: actual dialog QThread/exporter and Unicode OBJ→MTL→PNG readback."""
    from core import depth_map
    from utils.file_dialogs import FileDialog
    from utils.mesh_export import obj_paths
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    if texture_kind == "output":
        frames = _synthetic_thirds(48, 64)
        output = np.full((48, 64, 3), (40000, 0, 65535), np.uint16)
        context = _output_context(frames, output, roi_rect=(7, 5, 25, 19), roi_mode="paste")
        dialog, window = depth_dialog("dct", frames, output, context)
    else:
        dialog, window = depth_dialog()
    _click_and_finish(qapp, dialog)
    if texture_kind == "frame":
        choice = next(dialog.texture_combo.itemData(i) for i in range(dialog.texture_combo.count())
                      if isinstance(dialog.texture_combo.itemData(i), tuple)
                      and dialog.texture_combo.itemData(i)[2] == 1)
        _select(dialog.texture_combo, choice)
    dialog.mesh_size.setValue(12)
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert max(dialog._mesh_height.shape) == 12
    assert max(dialog._mesh_texture.shape[:2]) > 12
    expected = dialog._mesh_texture.copy()
    target = tmp_path / "模型-é_日本.obj"
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    dialog.btn_save_3d.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    files = [Path(path) for path in obj_paths(target)]
    assert all(path.is_file() for path in files)
    mtl_reference = next(line[7:] for line in target.read_text(encoding="utf-8").splitlines()
                         if line.startswith("mtllib "))
    material = target.parent / mtl_reference
    png_reference = next(line[7:] for line in material.read_text(encoding="utf-8").splitlines()
                         if line.startswith("map_Kd "))
    texture = cv2.imdecode(np.fromfile(material.parent / png_reference, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(texture, expected)
    metadata = json.loads(files[3].read_text(encoding="utf-8"))
    if texture_kind == "output":
        assert "历史输出-é" in metadata["texture"]
        assert metadata["texture_source"]["kind"] == "output"
        assert context.context_id in metadata["texture_source"].values()
    else:
        selected_index = 1 if texture_kind == "frame" else 0
        assert window.image_filenames[selected_index] in metadata["texture"]
        assert metadata["texture_source"]["kind"] == "frame"
        assert metadata["texture_source"]["capture_index"] == selected_index
        assert metadata["texture_source"]["name"] == window.image_filenames[selected_index]
    assert metadata["source_indices"] == dialog._map_indices
    assert metadata["request"] == dialog._map_request
    _idle_actions(dialog)
    _wait(qapp, lambda: dialog.btn_save_3d.isEnabled())


def test_depth_stl_save_picker_persists_confirmed_filter(depth_dialog, monkeypatch, qapp, tmp_path):
    import struct
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialogButtonBox, QLineEdit
    from core import depth_map
    from utils.file_dialogs import FileDialog, control_picker_context

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'mesh-output'
    target.mkdir()
    settings = depth_dialog.settings
    key = 'depthmap/mesh_export_format'
    obj, stl = 'Wavefront OBJ (*.obj)', 'STL (*.stl)'
    observed = []

    def operate_picker(save):
        picker = qapp.activeModalWidget()
        if not isinstance(picker, FileDialog):
            observed.append(None)
            if picker is not None:
                picker.reject()
            return
        observed.append((picker.nameFilters(), picker.selectedNameFilter()))
        picker.selectNameFilter(stl)
        if not save:
            picker.reject()
            return
        picker.setDirectory(str(target))
        picker.findChild(QLineEdit, 'fileNameEdit').setText('模型')
        picker.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()

    def open_picker(save):
        with control_picker_context():
            QTimer.singleShot(0, lambda: operate_picker(save))
            dialog.btn_save_3d.click()

    open_picker(False)
    assert settings.value(key) is None
    open_picker(True)
    _wait(qapp, lambda: dialog._export_worker is None)
    assert settings.value(key) == 'stl'
    path, = target.iterdir()
    assert path.name == '模型.stl'
    height, width = dialog._mesh_height.shape
    with path.open('rb') as stream:
        header, faces = struct.unpack('<80sI', stream.read(84))
    assert header.startswith(b'OpenFocus')
    assert faces == 2 * (height - 1) * (width - 1)
    assert path.stat().st_size == 84 + 50 * faces
    open_picker(False)
    assert observed == [([obj, stl], obj), ([obj, stl], obj), ([obj, stl], stl)]


@pytest.mark.parametrize('pair', [False, True])
def test_depth_stereo_preview_and_export_readback(depth_dialog, monkeypatch, qapp, tmp_path, pair):
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtGui import QImage
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QPushButton
    from core import depth_map
    from dialogs import stereo_3d_export as stereo
    from locales import trans
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    monkeypatch.setattr(stereo, 'get_settings', lambda: depth_dialog.settings)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    cls = stereo.StereoPairExportDialog if pair else stereo.AnaglyphExportDialog
    target = tmp_path / '立体-é.png'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *args: (str(target), ''))
    previews = []
    settings = []
    failures = []

    def edit_stereo():
        modal = qapp.activeModalWidget()
        try:
            assert isinstance(modal, cls)
            _wait(qapp, lambda: modal.preview.pixmap() is not None and not modal.preview.pixmap().isNull(), 3000)
            initial = modal.preview.pixmap().cacheKey()
            QTest.keyClick(modal.mode_combo, Qt.Key.Key_End)
            QTest.keyClick(modal.sep_slider, Qt.Key.Key_End)
            QTest.keyClick(modal.conv_spin, Qt.Key.Key_Up)
            _wait(qapp, lambda: modal.preview.pixmap().cacheKey() != initial, 3000)
            previews.append(modal.preview.pixmap().toImage().convertToFormat(QImage.Format.Format_BGR888))
            settings.append(modal.options())
            ok = next(b for b in modal.findChildren(QPushButton) if b.text() == trans.t('btn_ok'))
            QTest.mouseClick(ok, Qt.MouseButton.LeftButton)
        except Exception as error:
            failures.append(error)
            if modal is not None:
                modal.reject()

    QTimer.singleShot(0, edit_stereo)
    (dialog.btn_export_stereo_pair if pair else dialog.btn_export_anaglyph).click()
    if failures:
        raise failures[0]
    _wait(qapp, lambda: dialog._export_worker is None, 3000)
    pixels = cv2.imdecode(np.fromfile(target, dtype=np.uint8), cv2.IMREAD_COLOR)
    expected = cls.render(dialog._mesh_texture, dialog._index01, **settings[0])
    np.testing.assert_array_equal(pixels, expected)
    preview = previews[0]
    view = preview.constBits()
    view.setsize(preview.sizeInBytes())
    colors = np.frombuffer(view, np.uint8).reshape(preview.height(), preview.bytesPerLine())
    np.testing.assert_array_equal(colors[:, :preview.width() * 3].reshape(expected.shape), expected)


@pytest.mark.parametrize('container,width,height,fps,frames,motion', [
    ('mp4', 66, 64, 60, 12, 'orbit_pitch'),
    ('avi', 68, 64, 55, 360, 'rock_25'),
    ('gif', 65, 67, 50, 12, 'orbit_pitch'),
])
def test_depth_turntable_controls_and_export_readback(
        depth_dialog, monkeypatch, qapp, tmp_path, container, width, height, fps, frames, motion):
    from PIL import Image
    from PyQt6.QtCore import QTimer, Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDialogButtonBox, QLineEdit
    from core import depth_map
    from dialogs import depthmap as dm, stereo_3d_export as stereo
    from locales import trans
    from utils.file_dialogs import FileDialog, control_picker_context

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    monkeypatch.setattr(stereo, 'get_settings', lambda: depth_dialog.settings)
    monkeypatch.setattr(dm, 'image_save_dir', lambda: str(tmp_path))
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    dialog.tabs.setCurrentIndex(1)
    _wait(qapp, lambda: dialog._surface_height is not None and dialog.btn_export_turntable.isEnabled())
    failures = []
    opened = []
    key = 'export/turntable/format'

    def type_number(editor, text):
        editor.setFocus()
        editor.selectAll()
        QTest.keyClicks(editor, str(text))

    def edit_picker(action):
        picker = qapp.activeModalWidget()
        try:
            assert isinstance(picker, FileDialog)
            opened.append(('picker', action))
            filename = picker.findChild(QLineEdit, 'fileNameEdit')
            assert filename.text() == f'depth_turntable.{container}'
            format_name = trans.t(f'depth_3d_video_format_{container}')
            assert picker.nameFilters() == [f'{format_name} (*.{container})']
            if action == 'cancel_destination':
                QTest.keyClick(picker, Qt.Key.Key_Escape)
                return
            filename.setText('animation.png' if action == 'wrong_suffix' else 'animation')
            buttons = picker.findChild(QDialogButtonBox)
            buttons.button(QDialogButtonBox.StandardButton.Save).click()
        except Exception as error:
            failures.append(error)
            if picker is not None:
                picker.reject()

    def edit_options(action):
        modal = qapp.activeModalWidget()
        try:
            assert isinstance(modal, stereo.TurntableExportDialog)
            opened.append(('options', action))
            if action == 'reopen':
                assert modal.format_combo.currentData() == container
                assert modal.width_edit.text() == str(width)
                assert modal.height_edit.text() == str(height)
                assert modal.fps_spin.value() == fps
                assert modal.frames_spin.value() == frames
                assert modal.motion_combo.currentData() == motion
                type_number(modal.width_edit, '100')
                QTest.keyClick(modal, Qt.Key.Key_Escape)
                return

            assert modal.format_combo.currentData() == 'mp4'
            assert modal.res_combo.currentData() == (800, 600)
            assert modal.frames_spin.value() == 48
            assert modal.fps_spin.value() == 24
            assert not modal.width_edit.isVisible()
            _select(modal.res_combo, None)
            assert modal.width_edit.isVisible() and modal.height_edit.isVisible()
            type_number(modal.width_edit, '4097')
            assert not modal.ok_btn.isEnabled()
            assert '4096' in modal.error_label.text()
            QTest.keyClick(modal.width_edit, Qt.Key.Key_Return)
            assert modal.isVisible()
            modal.accept()
            assert modal.isVisible()

            type_number(modal.width_edit, '65')
            assert not modal.ok_btn.isEnabled()
            type_number(modal.height_edit, height)
            type_number(modal.fps_spin.lineEdit(), '60')
            _select(modal.format_combo, 'gif')
            assert modal.fps_spin.value() == 60
            assert '50' in modal.error_label.text()
            assert '10' in modal.timing_label.text()
            assert not modal.ok_btn.isEnabled()
            QTest.keyClick(modal.fps_spin, Qt.Key.Key_Return)
            assert modal.isVisible()
            type_number(modal.fps_spin.lineEdit(), '50')
            assert modal.ok_btn.isEnabled()
            _select(modal.format_combo, container)
            type_number(modal.width_edit, width)
            type_number(modal.fps_spin.lineEdit(), fps)
            modal.frames_spin.lineEdit().setFocus()
            modal.frames_spin.lineEdit().selectAll()
            QTest.keyClick(modal.frames_spin.lineEdit(), Qt.Key.Key_Backspace)
            assert not modal.ok_btn.isEnabled()
            QTest.keyClick(modal.frames_spin.lineEdit(), Qt.Key.Key_Return)
            assert modal.isVisible() and not modal.ok_btn.isEnabled()
            type_number(modal.frames_spin.lineEdit(), frames)
            _select(modal.motion_combo, motion)
            assert modal.ok_btn.isEnabled()
            if action == 'cancel_options':
                QTest.keyClick(modal, Qt.Key.Key_Escape)
            elif action == 'save':
                QTimer.singleShot(0, lambda: edit_picker(action))
                QTest.keyClick(modal.frames_spin, Qt.Key.Key_Return)
            else:
                QTimer.singleShot(0, lambda: edit_picker(action))
                QTest.mouseClick(modal.ok_btn, Qt.MouseButton.LeftButton)
        except Exception as error:
            failures.append(error)
            if modal is not None:
                modal.reject()

    def run(action):
        with control_picker_context():
            QTimer.singleShot(0, lambda: edit_options(action))
            dialog.btn_export_turntable.click()
        if failures:
            raise failures[0]
        assert ('options', action) in opened
        assert (('picker', action) in opened) == (action not in ('cancel_options', 'reopen'))

    for action in ('cancel_options', 'cancel_destination', 'wrong_suffix'):
        run(action)
        assert dialog._export_worker is None
        assert depth_dialog.settings.value(key) is None
    assert f'.{container}' in dialog.status_lbl.text()
    assert not list(tmp_path.glob('animation.*'))
    run('save')
    _wait(qapp, lambda: dialog._export_worker is None, 5000)
    path, = tmp_path.glob('animation.*')
    assert path.suffix == f'.{container}'
    if container == 'gif':
        with Image.open(path) as image:
            assert image.format == 'GIF'
            assert (image.size, image.n_frames, image.info['duration']) == ((width, height), frames, 20)
    else:
        with path.open('rb') as stream:
            header = stream.read(12)
        assert (header[4:8] == b'ftyp' if container == 'mp4' else header[8:12] == b'AVI ')
        video = cv2.VideoCapture(str(path))
        try:
            ok, pixels = video.read()
            assert ok and pixels.shape[:2] == (height, width)
            assert video.get(cv2.CAP_PROP_FRAME_COUNT) == frames
            assert video.get(cv2.CAP_PROP_FPS) == pytest.approx(fps)
        finally:
            video.release()
    assert depth_dialog.settings.value(key) == container
    run('reopen')
    run('reopen')
    depth_dialog.settings.sync()


def test_depth_export_cancel_restores_actions(depth_dialog, monkeypatch, qapp, tmp_path):
    """DM-A14: real exporter cancellation preserves an existing file group."""
    from core import depth_map
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from utils import mesh_export
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    target = tmp_path / "保留.obj"
    files = [Path(path) for path in mesh_export.obj_paths(target)]
    for path in files:
        path.write_bytes(b"previous complete group")
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    export = mesh_export.export_obj

    def blocked_export(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return export(*args, **kwargs)

    monkeypatch.setattr(mesh_export, "export_obj", blocked_export)
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    dialog.btn_save_3d.click()
    _wait(qapp, entered.is_set)
    worker = dialog._export_worker
    _busy_actions(dialog)
    assert not dialog.method_combo.isEnabled()
    assert not dialog.texture_combo.isEnabled()
    dialog._compute()
    assert dialog._worker is None and dialog._export_worker is worker
    # Unrelated export outcomes cannot replace this worker's pending outcome.
    from PyQt6.QtCore import QThread
    foreign = QThread()
    dialog._set_export_outcome((True, {"files": ["foreign.obj"]}), foreign)
    dialog._export_finished(foreign)
    assert dialog._export_worker is worker and dialog._export_outcome is None
    dialog.cancel_btn.click()
    _busy_actions(dialog, cancelling=True)
    release.set()
    _wait(qapp, lambda: dialog._export_worker is None)
    assert all(path.read_bytes() == b"previous complete group" for path in files)
    _idle_actions(dialog)
    assert dialog.method_combo.isEnabled() and dialog.texture_combo.isEnabled()
    assert dialog.btn_save_3d.isEnabled()
    assert dialog._has_current_map()


@pytest.mark.parametrize("operation", ["compute", "resource-wait", "export"])
@pytest.mark.parametrize("close", ["escape", "window"])
def test_depth_close_detaches_without_publishing(depth_dialog, monkeypatch, qapp, tmp_path, operation, close):
    """DM-A15: close keeps actual threads alive through native/lease boundaries."""
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QEvent, Qt
    from PyQt6.QtTest import QTest
    from utils.file_dialogs import FileDialog
    from core import depth_map, resource_policy
    import dialogs.depthmap as dm
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    dialog, _ = depth_dialog()
    holder = None
    owner_release = Event()
    depth_dialog.releases.append(owner_release)
    if operation == "export":
        from utils import mesh_export
        _click_and_finish(qapp, dialog)
        original = mesh_export.export_obj

        def blocked(*args, **kwargs):
            entered.set()
            assert release.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(mesh_export, "export_obj", blocked)
        monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "关闭.obj"), ""))
        dialog.btn_save_3d.click()
        _wait(qapp, entered.is_set)
        worker = dialog._export_worker
    elif operation == "resource-wait":
        # A separate owner holds the real resource lease. Closing a waiting
        # depth task must neither wait on nor release that owner's lease.
        admitted = resource_policy.heavy_job
        waiting = Event()

        @contextmanager
        def gated_admission(should_cancel=None):
            waiting.set()
            try:
                with admitted(should_cancel):
                    yield
            finally:
                # Hold the thread's final exit independently of the lease
                # owner's lifetime so detach assertions cannot race finish.
                assert release.wait(10)

        def occupy():
            with admitted():
                entered.set()
                owner_release.wait(10)

        holder = Thread(target=occupy)
        depth_dialog.threads.append(holder)
        holder.start()
        _wait(qapp, entered.is_set)
        monkeypatch.setattr(resource_policy, "heavy_job", gated_admission)
        dialog.compute_btn.click()
        worker = dialog._worker
        _wait(qapp, waiting.is_set)
    else:
        def compute(images, method, **kwargs):
            entered.set()
            assert release.wait(10)
            return _ramp(images, method)

        monkeypatch.setattr(depth_map, "compute_focus_index", compute)
        dialog.compute_btn.click()
        _wait(qapp, entered.is_set)
        worker = dialog._worker
    late = []
    monkeypatch.setattr(dialog, '_computed', lambda *args: late.append('computed'))
    monkeypatch.setattr(dialog, '_set_export_outcome', lambda *args: late.append('export'))
    if close == "escape":
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    else:
        dialog.close()
    try:
        assert dialog._closing
        assert dialog._worker is None and dialog._export_worker is None
        assert worker in dm._ORPHAN_WORKERS
        assert worker.parent() is None
        assert worker.isRunning()
        if holder is not None:
            assert holder.is_alive()
        assert not worker._dialog_bindings
        assert dialog._index01 is None and not dialog._map_frames
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(dialog)
        release.set()
        _wait(qapp, lambda: worker not in dm._ORPHAN_WORKERS)
        qapp.processEvents()
        assert not late
        assert dialog._index01 is None and not dialog._map_frames
        assert dialog._worker is None and dialog._export_worker is None
        if operation == 'export':
            assert not (tmp_path / '关闭.obj').exists()
    finally:
        release.set()
        owner_release.set()
        if holder is not None:
            holder.join(10)
            assert not holder.is_alive()


def test_depth_success_is_published_only_after_thread_finished(depth_dialog, monkeypatch, qapp):
    """DM-A02/A06: an emitted success is an outcome until the thread exits."""
    import dialogs.depthmap as dm
    release = Event()
    depth_dialog.releases.append(release)
    result = np.full((48, 64), 0.75, np.float32)

    class OutcomeBeforeFinish(dm.DepthWorker):
        def run(self):
            self.ok.emit(result)
            assert release.wait(10)

    monkeypatch.setattr(dm, "DepthWorker", OutcomeBeforeFinish)
    dialog, _ = depth_dialog()
    dialog.compute_btn.click()
    worker = dialog._worker
    _wait(qapp, lambda: dialog._worker_outcome is not None)
    assert worker.isRunning()
    assert dialog._index01 is None
    assert not dialog._has_current_map()
    _busy_actions(dialog)
    release.set()
    _wait(qapp, lambda: dialog._worker is None)
    np.testing.assert_array_equal(dialog._index01, result)
    assert dialog._has_current_map()
    _idle_actions(dialog)


def test_depth_preview_detail_preserves_model_data(depth_dialog, monkeypatch, qapp):
    from core import depth_map

    calls = []

    def compute(images, method, **kwargs):
        calls.append(method)
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, "compute_focus_index", compute)
    dialog, _ = depth_dialog(frames=_synthetic_thirds(120, 160))
    _click_and_finish(qapp, dialog)
    dialog.tabs.setCurrentIndex(1)
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    index = dialog._index01.copy()
    height = dialog._mesh_height.copy()
    texture = dialog._mesh_texture.copy()
    for detail in (20, 100, 54):
        dialog.detail_slider.setValue(detail)
        dialog.surface.grab()
        np.testing.assert_array_equal(dialog._index01, index)
        np.testing.assert_array_equal(dialog._mesh_height, height)
        np.testing.assert_array_equal(dialog._mesh_texture, texture)
        assert dialog._has_current_map() and dialog.btn_save_3d.isEnabled()
    assert calls == ["dct"]


def test_depth_ai_mode_and_inference_scale_are_independent(depth_dialog, monkeypatch, qapp):
    from types import SimpleNamespace
    from core import depth_map
    seen = []

    def measure(images, progress, should_cancel, **kwargs):
        seen.append((kwargs['mode'], kwargs['inference_scale']))
        return _ramp(images, "stackmffv3")

    monkeypatch.setattr(depth_map, "_measure_stackmffv3", measure)
    # This test replaces the measurement itself; do not cold-load an AI model
    # merely to admit that replacement within the GUI's short wait deadline.
    monkeypatch.setattr(depth_map, "_plan_neural_depth",
                        lambda images, path, use_gpu, threads, preference:
                        (SimpleNamespace(native_threads=1), path))
    from core.algorithms import resolve_fusion_parameters
    def parameters_for(method, depth=False):
        values = {'mode': 'hard'} if method == 'stackmffv3' else None
        return resolve_fusion_parameters(method, values, depth=depth)
    dialog, window = depth_dialog('stackmffv3', fusion_parameters_for=parameters_for)
    assert dialog.fusion_parameter_panel.editors['mode'].currentData() == "hard"
    scale = dialog.fusion_parameter_panel.editors['inference_scale']
    assert scale.currentData() == 'single'
    scale.setCurrentIndex(scale.findData('dual'))
    dialog.fusion_parameter_panel.editors['mode'].setCurrentIndex(dialog.fusion_parameter_panel.editors['mode'].findData("soft"))
    _click_and_finish(qapp, dialog)
    assert seen == [('soft', 'dual')]
    assert dialog._map_parameters == {'mode': 'soft', 'inference_scale': 'dual', 'reverse_order': False}
    assert window.fusion_parameters_for('stackmffv3', depth=True)['mode'] == 'hard'
    assert dialog.btn_save_3d.isEnabled()
    _select(dialog.method_combo, "dct")
    assert 'mode' not in dialog.fusion_parameter_panel.editors
    assert 'inference_scale' not in dialog.fusion_parameter_panel.editors
    _select(dialog.method_combo, "stackmffv3")
    assert dialog.fusion_parameter_panel.editors['mode'].currentData() == "soft"
    scale = dialog.fusion_parameter_panel.editors['inference_scale']
    assert scale.currentData() == 'dual'
    dialog.fusion_parameter_panel.editors['mode'].setCurrentIndex(dialog.fusion_parameter_panel.editors['mode'].findData("hard"))
    assert dialog._stale and dialog._map_parameters["mode"] == "soft"
    _click_and_finish(qapp, dialog)
    assert seen == [('soft', 'dual'), ('hard', 'dual')]
    assert dialog._map_parameters == {'mode': 'hard', 'inference_scale': 'dual', 'reverse_order': False}


def test_depth_dtcwt_levels_seed_from_main_and_preserve_local_draft(depth_dialog, monkeypatch, qapp):
    from core import depth_map
    seen = []

    def measure(images, progress, should_cancel, **kwargs):
        seen.append(kwargs["nlevels"])
        return _ramp(images, "dtcwt")

    monkeypatch.setattr(depth_map, "_measure_dtcwt", measure)
    monkeypatch.setattr('ui.algorithm_combo._package_available', lambda _name: True)
    from core.algorithms import resolve_fusion_parameters
    def parameters_for(method, depth=False):
        values = {'N': 3} if method == 'dtcwt' else None
        return resolve_fusion_parameters(method, values, depth=depth)
    dialog, window = depth_dialog('dtcwt', fusion_parameters_for=parameters_for)
    assert dialog.fusion_parameter_panel.editors['N'].value() == 3
    _click_and_finish(qapp, dialog)
    assert seen == [3]
    dialog.fusion_parameter_panel.editors['N'].setValue(5)
    _select(dialog.method_combo, 'dct')
    _select(dialog.method_combo, 'dtcwt')
    _click_and_finish(qapp, dialog)
    assert seen == [3, 5]
    assert dialog._map_parameters["N"] == 5


@pytest.mark.parametrize("kind", ["color", "raw", "physical"])
def test_depth_image_exports_protect_standalone_sources(depth_dialog, monkeypatch, qapp, tmp_path, kind):
    from core import depth_map
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    source = tmp_path / ("source.png" if kind == "color" else "source.tif")
    source.write_bytes(b"original standalone source")
    dialog, _ = depth_dialog(_standalone_retouch_paths={str(source)})
    _click_and_finish(qapp, dialog)
    if kind == 'physical':
        dialog.z_mapping.setChecked(True)
        dialog.z_step.setValue(1.0)
    target = [source]
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(target[0]), ""))

    def save():
        if kind == "physical":
            dialog._save_physical()
        else:
            dialog._save(colorized=kind == "color")

    save()
    assert source.read_bytes() == b"original standalone source"
    assert str(source) in dialog.status_lbl.text()
    target[0] = tmp_path / ("safe.png" if kind == "color" else "safe.tif")
    save()
    _wait(qapp, lambda: dialog._export_worker is None)
    assert target[0].is_file()
    assert source.read_bytes() == b"original standalone source"


@pytest.mark.parametrize("companion", range(4))
def test_depth_mesh_protects_every_standalone_companion(depth_dialog, monkeypatch, qapp, tmp_path, companion):
    from core import depth_map
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from utils.mesh_export import obj_paths

    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    target = tmp_path / "model.any"
    files = [Path(name) for name in obj_paths(target)]
    source = files[companion]
    source.write_bytes(b"original standalone source")
    dialog, _ = depth_dialog(_standalone_retouch_paths={str(source)})
    _click_and_finish(qapp, dialog)
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    prompts = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: prompts.append(1))

    dialog._export_3d()
    assert source.read_bytes() == b"original standalone source"
    assert all(not path.exists() for path in files if path != source)
    assert str(source) in dialog.status_lbl.text()
    assert not prompts
    assert dialog._export_worker is None


def test_depth_export_protects_hardlinked_standalone_source(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)
    source = tmp_path / "source.png"
    alias = tmp_path / "alias.png"
    source.write_bytes(b"original standalone source")
    try:
        alias.hardlink_to(source)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")
    dialog, _ = depth_dialog(_standalone_retouch_paths={str(source)})
    _click_and_finish(qapp, dialog)
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(alias), ""))
    dialog._save()
    assert source.read_bytes() == b"original standalone source"
    assert alias.read_bytes() == b"original standalone source"
    assert str(source) in dialog.status_lbl.text()


@pytest.mark.parametrize('raw', [False, True])
def test_depth_products_export_roi_order_and_16bit(depth_dialog, monkeypatch, qapp, tmp_path, raw):
    from core import depth_map
    from PIL import Image
    from utils.file_dialogs import FileDialog
    from utils.linear_dng import LinearDNGMetadata, develop_linear

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    frames = [np.full((20, 30, 3), (1000, 2000, 3000), np.uint16),
              np.full((20, 30, 3), (40000, 50000, 60000), np.uint16)]
    output = frames[0].copy()
    record_meta = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), 'Maker', 'Historical') if raw else None
    current_meta = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.8, 1.0, 0.6), 'Maker', 'Current')
    context = _output_context(frames, output, roi_rect=(4, 3, 16, 10), roi_mode='paste',
                              icc_profile=b'captured profile', linear_dng_metadata=record_meta)
    dialog, window = depth_dialog('dct', frames, output, context)
    _click_and_finish(qapp, dialog)
    window.linear_dng_metadata = current_meta
    dialog._current_linear_dng_metadata = current_meta
    target = tmp_path / 'indices-é.tif'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    dialog.btn_save_indices.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    with Image.open(target) as image:
        metadata = json.loads(image.tag_v2[270])
        indices = np.asarray(image)
    assert metadata['source_indices'] == [2, 5]
    assert metadata['source_names'] == ['historical-0.tif', 'historical-1.tif']
    expected_indices = np.zeros((20, 30), np.uint16)
    expected_indices[3:13, 4:20] = np.where(np.arange(16) < 8, 1, 2)
    np.testing.assert_array_equal(indices, expected_indices)
    target = tmp_path / 'render-é.tif'
    dialog.btn_save_render.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    with Image.open(target) as image:
        assert image.info['icc_profile'] == b'captured profile'
    rendered = cv2.imdecode(np.fromfile(target, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert rendered.dtype == np.uint16 and rendered.shape == output.shape
    linear = np.empty((10, 16, 3), np.uint16)
    linear[:, :8] = frames[0][3:13, 4:12]
    linear[:, 8:] = frames[1][3:13, 12:20]
    expected = np.zeros_like(output)
    expected[3:13, 4:20] = develop_linear(linear, record_meta) if raw else linear
    if raw:
        assert not np.array_equal(expected[3:13, 4:20], linear)
    np.testing.assert_array_equal(rendered, expected)


def test_depth_products_refuse_stale_map(depth_dialog, monkeypatch, qapp):
    from core import depth_map
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    dialog._invalidate_computation()
    assert not dialog.btn_save_indices.isEnabled()
    assert not dialog.btn_save_render.isEnabled()
    asked = []
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: asked.append(True) or ('', ''))
    dialog._export_product(False)
    dialog._export_product(True)
    assert not asked


def test_depth_product_cancellation_preserves_existing_file(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map, depth_products
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'existing.tif'
    target.write_bytes(b'original file')
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    estimate = depth_products.estimate_indices

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return estimate(*args, **kwargs)

    monkeypatch.setattr(depth_products, 'estimate_indices', blocked)
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    dialog.btn_save_indices.click()
    _wait(qapp, entered.is_set)
    dialog.cancel_btn.click()
    release.set()
    _wait(qapp, lambda: dialog._export_worker is None)
    assert target.read_bytes() == b'original file'
    assert dialog.btn_save_indices.isEnabled()


def test_depth_raw_render_cancellation_during_development(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map
    from utils.file_dialogs import FileDialog
    from utils import linear_dng

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    frames = [np.full((20, 30, 3), value, np.uint16) for value in (1000, 40000)]
    metadata = linear_dng.LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), 'Maker', 'Historical')
    context = _output_context(frames, frames[0], linear_dng_metadata=metadata)
    dialog, _ = depth_dialog('dct', frames, frames[0], context)
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'existing-render.tif'
    target.write_bytes(b'original file')
    entered, release = Event(), Event()
    depth_dialog.releases.append(release)
    develop = linear_dng.develop_linear

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return develop(*args, **kwargs)

    monkeypatch.setattr(linear_dng, 'develop_linear', blocked)
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    dialog.btn_save_render.click()
    _wait(qapp, entered.is_set)
    dialog.cancel_btn.click()
    release.set()
    _wait(qapp, lambda: dialog._export_worker is None)
    assert target.read_bytes() == b'original file'
    assert dialog.btn_save_render.isEnabled()


def test_depth_index_metadata_tracks_reversed_inputs(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map
    from PIL import Image
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    frames = _synthetic_thirds(48, 64)
    dialog, _ = depth_dialog('openfocus_b', frames, stack_reverse_order=True)
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'order.tif'
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    dialog.btn_save_indices.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    with Image.open(target) as image:
        metadata = json.loads(image.tag_v2[270])
        assert np.asarray(image)[0, 0] == 1
    assert metadata['source_indices'] == [2, 1, 0]
    assert metadata['source_names'] == ['capture-2.tif', 'capture-1.tif', 'capture-0.tif']


def test_depth_product_memory_refusal_preserves_file(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map, resource_policy
    from utils.file_dialogs import FileDialog

    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'existing.tif'
    target.write_bytes(b'original file')
    requests = []

    def reject(required, **kwargs):
        requests.append(required)
        raise resource_policy.ResourceLimitError('insufficient memory')

    monkeypatch.setattr(resource_policy, 'require_memory', reject)
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    dialog.btn_save_render.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    assert requests and requests[0] > dialog._map_frames[0].nbytes
    assert target.read_bytes() == b'original file'
    assert 'insufficient memory' in dialog.status_lbl.text()


def test_depth_dependent_controls_are_progressively_disclosed(depth_dialog, qapp):
    """DM-A16: dependent rows appear only while their mode is active."""
    frames = _synthetic_thirds(48, 64)
    output = frames[0].copy()
    dialog, _ = depth_dialog("dct", frames, output, _output_context(frames, output))
    dialog._side_controls.setCurrentIndex(1)

    # Calibration off: the whole panel (origin/step/unit/direction, capture
    # confirmation and physical export) is out of the layout. Relief lives on
    # the 3D tab, where the surface actually uses it.
    assert dialog.physical_panel.isHidden()
    assert not dialog.z_start.isVisibleTo(dialog)
    assert not dialog.z_mapping.isVisibleTo(dialog)
    assert dialog.btn_save_physical.isHidden()
    assert not dialog.relief_row.isHidden()

    dialog.z_start.setValue(2.5)
    dialog.z_step.setValue(2)
    dialog.z_mapping.setChecked(True)
    dialog.z_unit.setCurrentIndex(1)      # nm
    dialog.z_direction.setCurrentIndex(1)  # -Z
    dialog.physical_chk.setChecked(True)
    qapp.processEvents()
    assert not dialog.physical_panel.isHidden()
    assert dialog.z_start.isVisibleTo(dialog)
    assert dialog.z_mapping.isVisibleTo(dialog)
    dialog._side_controls.setCurrentIndex(2)
    assert dialog.btn_save_physical.isVisibleTo(dialog)
    dialog._side_controls.setCurrentIndex(1)
    # Calibrated Z already sets the surface height, so relief is not exposed.
    assert dialog.relief_row.isHidden()
    assert not dialog.relief_spin.isEnabled()

    dialog.physical_chk.setChecked(False)
    qapp.processEvents()
    assert dialog.physical_panel.isHidden()
    assert dialog.z_step.value() == 2
    assert dialog.z_mapping.isChecked()
    assert dialog.z_unit.currentIndex() == 1
    assert dialog.z_direction.currentIndex() == 1
    assert dialog.relief_spin.isEnabled()

    # Overlay available but off: no lone disabled opacity value.
    assert dialog.overlay_chk.isEnabled()
    assert dialog.opacity_spin.isHidden()
    dialog.opacity_spin.setValue(0.42)
    dialog.overlay_chk.setChecked(True)
    qapp.processEvents()
    assert not dialog.opacity_spin.isHidden()
    assert dialog.opacity_spin.isEnabled()

    dialog.overlay_chk.setChecked(False)
    qapp.processEvents()
    assert dialog.opacity_spin.isHidden()
    assert dialog.opacity_spin.value() == pytest.approx(0.42)
    dialog.overlay_chk.setChecked(True)
    qapp.processEvents()
    assert not dialog.opacity_spin.isHidden()
    assert dialog.opacity_spin.value() == pytest.approx(0.42)


def test_capture_order_confirmation_resets_when_source_changes(depth_dialog, qapp):
    """Identical names and indices do not prove two sources are the same stack."""
    from core.render_context import build_render_context
    from locales import trans

    frames = _synthetic_thirds(48, 64)
    names = [f"capture-{i}.tif" for i in range(len(frames))]
    output = np.full_like(frames[0], 231)
    same_order = build_render_context(
        frames, output, filenames=names,
        source_indices=list(range(len(frames))), algorithm="dct")
    dialog, _ = depth_dialog("dct", frames, output, same_order)
    assert dialog._source_mode == "output"
    dialog.physical_chk.setChecked(True)
    dialog.z_mapping.setChecked(True)
    dialog.z_step.setValue(3.5)
    _select(dialog.source_combo, "current")
    qapp.processEvents()
    assert not dialog.z_mapping.isChecked()
    assert dialog.status_lbl.text() == trans.t("depth_z_mapping_source_changed")
    _select(dialog.source_combo, 'output')
    assert dialog.z_mapping.isChecked() and dialog.z_step.value() == 3.5

    changed, _ = depth_dialog("dct", frames, output,
                              _output_context(frames, output))
    assert changed._source_mode == "output"
    changed.physical_chk.setChecked(True)
    changed.z_mapping.setChecked(True)
    _select(changed.source_combo, "current")
    qapp.processEvents()
    assert not changed.z_mapping.isChecked()
    assert changed.status_lbl.text() == trans.t("depth_z_mapping_source_changed")


def test_depth_calibration_follows_ordered_source_files(depth_dialog, qapp, monkeypatch, tmp_path):
    from PyQt6.QtCore import QSettings
    from dialogs import depthmap

    frames = _synthetic_thirds(48, 64)
    stacks = []
    for name in ('first', 'second'):
        directory = tmp_path / name
        directory.mkdir()
        paths = [str(directory / f'capture-{i}.tif') for i in range(len(frames))]
        for path, frame in zip(paths, frames):
            assert cv2.imwrite(path, frame)
        stacks.append(paths)

    settings = depth_dialog.settings
    settings.setValue('depthmap/gamma', 1.2)
    first, _ = depth_dialog(frames=frames, image_source_paths=stacks[0])
    assert first.gamma_spin.value() == pytest.approx(1.2)
    assert not first.physical_chk.isChecked() and not first.z_mapping.isChecked()
    assert first.z_step.value() == first.measurement_y_spacing.value() == 0
    first.physical_chk.setChecked(True)
    first.z_start.setValue(-45.125)
    first.z_step.setValue(2.75)
    _select(first.z_unit, 0.001)
    _select(first.z_direction, -1)
    first.z_mapping.setChecked(True)
    first.measurement_x_spacing.setValue(0.125)
    first.measurement_y_spacing.setValue(0.25)
    first.reject()
    settings.sync()

    reloaded = QSettings(settings.fileName(), QSettings.Format.IniFormat)
    monkeypatch.setattr(depthmap, 'get_settings', lambda: reloaded)
    reopened, _ = depth_dialog(frames=frames, image_source_paths=stacks[0])
    assert reopened.physical_chk.isChecked() and reopened.z_mapping.isChecked()
    assert (reopened.z_start.value(), reopened.z_step.value()) == (-45.125, 2.75)
    assert (reopened.z_unit.currentData(), reopened.z_direction.currentData()) == (0.001, -1)
    assert (reopened.measurement_x_spacing.value(), reopened.measurement_y_spacing.value()) == (0.125, 0.25)
    reopened.reject()

    from core.render_context import build_render_context
    names = [Path(path).name for path in stacks[0]]
    context = build_render_context(frames, frames[0], filenames=names, source_paths=stacks[0],
                                   algorithm='dct')
    selected, _ = depth_dialog(frames=frames, output=frames[0], context=context,
                               image_source_paths=stacks[0])
    assert selected.z_mapping.isChecked()
    _select(selected.source_combo, 'current')
    assert selected.z_mapping.isChecked() and selected.z_step.value() == 2.75
    selected.reject()

    for other in (stacks[1], list(reversed(stacks[0]))):
        changed, _ = depth_dialog(frames=frames, image_source_paths=other)
        assert not changed.z_mapping.isChecked() and changed.z_step.value() == 0
        changed.reject()

    with Path(stacks[0][0]).open('ab') as stream:
        stream.write(b'changed source')
    replaced, _ = depth_dialog(frames=frames, image_source_paths=stacks[0])
    assert not replaced.z_mapping.isChecked() and replaced.z_step.value() == 0


def test_depth_calibration_migrates_matching_legacy_stack(depth_dialog, tmp_path):
    import hashlib
    import os

    from core.source_frames import scan_source

    paths = []
    references = []
    stamps = {}
    for index, frame in enumerate(_synthetic_thirds(48, 64)):
        path = tmp_path / f'capture-{index}.tif'
        assert cv2.imwrite(str(path), frame)
        paths.append(str(path))
        stat = path.stat()
        identity = os.path.normcase(str(path))
        references.append((index, identity, path.name))
        stamps[identity] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    digest = hashlib.sha256(json.dumps((1.0, references, stamps), sort_keys=True).encode()).hexdigest()
    legacy_key = f'depthmap/calibration/{digest}'
    depth_dialog.settings.setValue(legacy_key, {'physical': True, 'z_step': 2.75, 'x_spacing': 0.125})
    frames = [scan_source(path, header_only=True)[0] for path in paths]

    first, _ = depth_dialog(frames=frames, image_source_paths=paths)
    assert first.physical_chk.isChecked()
    assert (first.z_step.value(), first.measurement_x_spacing.value()) == (2.75, 0.125)
    first.reject()
    assert not depth_dialog.settings.contains(legacy_key)
    reopened, _ = depth_dialog(frames=frames, image_source_paths=paths)
    assert reopened.physical_chk.isChecked() and reopened.z_step.value() == 2.75


def test_unavailable_depth_methods_are_disabled_with_a_reason(
        depth_dialog, monkeypatch):
    """Unavailable backends are disabled and the default stays runnable."""
    import core.multi_focus_fusion as mff
    import ui.algorithm_combo as algorithm_combo
    from PyQt6.QtCore import Qt
    from locales import trans

    monkeypatch.setattr(mff, "is_ai_fusion_available", lambda: False)
    monkeypatch.setattr(algorithm_combo, '_package_available', lambda _name: False)
    dialog, _ = depth_dialog(method="guided_filter")
    for method in ("stackmffv3", "stackmffv2"):
        index = dialog.method_combo.findData(method)
        assert index >= 0
        assert not dialog.method_combo.model().item(index).isEnabled()
        assert trans.t('msg_stackmff_unavailable_text') in dialog.method_combo.itemData(
            index, Qt.ItemDataRole.ToolTipRole)
    dtcwt = dialog.method_combo.findData('dtcwt')
    assert not dialog.method_combo.model().item(dtcwt).isEnabled()
    assert trans.t('env_dtcwt_unavailable') in dialog.method_combo.itemData(
        dtcwt, Qt.ItemDataRole.ToolTipRole)
    assert dialog.method_combo.currentData() == "openfocus_b"

    selected, _ = depth_dialog(method="dtcwt")
    assert selected.method_combo.currentData() == "dtcwt"
    assert not selected.compute_btn.isEnabled()
    assert trans.t('env_dtcwt_unavailable') in selected.status_lbl.text()
    _select(selected.method_combo, "dct")
    assert selected.compute_btn.isEnabled()


@pytest.mark.parametrize('companion', range(1, 4))
def test_depth_mesh_rejects_companion_directory_before_confirmation(depth_dialog, monkeypatch, qapp, tmp_path, companion):
    from core import depth_map
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from utils.mesh_export import obj_paths
    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    target = tmp_path / 'model.obj'
    conflict = Path(obj_paths(target)[companion])
    conflict.mkdir()
    (conflict / 'sentinel').write_bytes(b'keep')
    monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *a, **k: (str(target), ''))
    prompts = []
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: prompts.append(1))
    dialog._export_3d()
    assert not prompts and dialog._export_worker is None
    assert (conflict / 'sentinel').read_bytes() == b'keep'
    assert str(conflict) in dialog.status_lbl.text()


def test_depth_map_retains_captured_source_paths(depth_dialog, monkeypatch, qapp, tmp_path):
    from core import depth_map
    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    source = tmp_path / 'old.tif'
    source.write_bytes(b'keep')
    dialog, window = depth_dialog(image_source_paths=[str(source)])
    _click_and_finish(qapp, dialog)
    window.image_source_paths = [str(tmp_path / 'new.tif')]
    with pytest.raises(ValueError):
        dialog._safe_export_paths([source])
    assert source.read_bytes() == b'keep'


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('gray', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_depth_retains_resolved_registration_frames(depth_dialog, monkeypatch, qapp, dtype, gray, reverse):
    from core import compare_worker, depth_map
    from core.source_frames import process_frame
    shape = (24, 32) if gray else (24, 32, 3)
    frames = [np.full(shape, i + 20, dtype) for i in range(3)]
    calls = []
    def processor(number):
        def apply(image):
            calls.append(number)
            return image + 5
        return apply
    deferred = [process_frame(frame, processor(i)) for i, frame in enumerate(frames)]
    monkeypatch.setattr(compare_worker, 'align_frames', lambda *a, **k: deferred)
    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog('openfocus_b' if reverse else 'dct', frames, stack_reverse_order=reverse)
    _select(dialog.align_combo, 'ecc')
    _click_and_finish(qapp, dialog)
    expected = list(reversed(frames)) if reverse else frames
    for actual, original in zip(dialog._map_frames, expected):
        assert isinstance(actual, np.ndarray) and actual.dtype == dtype
        np.testing.assert_array_equal(actual, original + 5)
    before = list(calls)
    dialog._refresh_preview()
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert calls == before and len(calls) == len(frames)


def test_depth_visual_discards_obsolete_parameter_request(depth_dialog, monkeypatch, qapp):
    from core import depth_map
    monkeypatch.setattr(depth_map, 'compute_focus_index', _ramp)
    dialog, _ = depth_dialog()
    _click_and_finish(qapp, dialog)
    entered, release = Event(), Event()
    original = depth_map.smooth_index_map
    def blocked(index, amount):
        if amount == 1:
            entered.set()
            assert release.wait(5)
        return original(index, amount)
    monkeypatch.setattr(depth_map, 'smooth_index_map', blocked)
    dialog.smooth_spin.setValue(1)
    _wait(qapp, entered.is_set)
    old_revision = dialog._visual_revision
    dialog.smooth_spin.setValue(2)
    assert dialog._visual_revision > old_revision
    release.set()
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert dialog._visual_cache['smooth_key'][-1] == 2


def test_selected_render_exports_roi_depth_without_measuring(depth_dialog, monkeypatch, qapp, tmp_path):
    from PyQt6.QtCore import QRect
    from core import depth_map
    from core.source_frames import scan_source
    from core.workers import RenderWorker
    import dialogs.depthmap as dm

    frames = _synthetic_thirds(48, 64)
    roi = (6, 7, 40, 32)
    frames[0][7:11, 6:12] = 0  # registration fill connected to the ROI border
    folder = tmp_path / 'aligned'
    folder.mkdir()
    aligned = []
    for i, pixels in enumerate(frames):
        path = folder / f'{i}.png'
        cv2.imencode('.png', pixels)[1].tofile(path)
        aligned.extend(scan_source(path))
    worker = RenderWorker(aligned, is_images_aligned=True, algorithm='openfocus_b', sort_mode='desc',
                          roi_rect=QRect(*roi), roi_mode='paste', thread_count=1, use_gpu=False)
    results = []
    worker.finished_signal.connect(lambda *result: results.append(result))
    worker._run_admitted()
    processed, output, *_ = results[0]
    parameters = {'fusion_parameters': worker.fusion_parameters, 'sort_mode': 'desc'}
    context = _output_context(processed, output, 'openfocus_b', roi_rect=roi, roi_mode='paste',
                              aligned=True, alignment_options=['ecc'], parameters=parameters,
                              rendered_depth=worker.rendered_depth)
    offline = folder.rename(tmp_path / 'offline')
    measurements = []

    def measure(images, method, **kwargs):
        measurements.append((method, kwargs['parameters']))
        return _ramp(images, method)

    monkeypatch.setattr(depth_map, 'compute_focus_index', measure)
    dialog, _ = depth_dialog('openfocus_b', frames, output, context)
    _wait(qapp, dialog._has_current_map)
    assert measurements == []
    assert dialog._map_indices == [8, 5, 2]
    assert dialog._map_names == ['historical-2.tif', 'historical-1.tif', 'historical-0.tif']
    assert dialog.btn_save_indices.isEnabled()
    np.testing.assert_array_equal(dialog._index01, context.rendered_depth.index)
    _wait(qapp, lambda: dialog._visual_ready_revision == dialog._visual_revision)
    assert not dialog.preview_lbl.pixmap().isNull()
    dialog.compute_btn.click()
    assert dialog._worker is None and measurements == []
    _select(dialog.method_combo, 'dct')
    assert not dialog.btn_save_indices.isEnabled()
    _select(dialog.method_combo, 'openfocus_b')
    _wait(qapp, dialog._has_current_map)
    assert dialog._map_rendered and measurements == []

    path = tmp_path / 'selected-depth.tif'
    monkeypatch.setattr(dm.FileDialog, 'getSaveFileName', lambda *args: (str(path), 'TIFF'))
    dialog.btn_save_indices.click()
    _wait(qapp, lambda: dialog._export_worker is None)
    from core.depth_products import estimate_indices
    from PIL import Image
    x, y, w, h = roi
    expected = np.zeros(frames[0].shape[:2], np.uint16)
    expected[y:y + h, x:x + w] = estimate_indices(context.rendered_depth.index, len(frames))
    expected[y:y + 4, x:x + 6] = 0
    with Image.open(path) as saved:
        np.testing.assert_array_equal(np.asarray(saved), expected)
        metadata = json.loads(saved.tag_v2[270])
    assert metadata['focus_source'] == 'render'
    assert metadata['domain'] == {'offset': [x, y], 'shape': [h, w]}
    assert metadata['parameters'] == {**worker.fusion_parameters, 'reverse_order': True}
    assert metadata['source_indices'] == [8, 5, 2]
    assert metadata['roi_rect'] == list(roi)

    offline.rename(folder)
    editor = dialog.fusion_parameter_panel.editors['smoothing']
    editor.setValue(editor.value() + 1)
    assert dialog._worker is None and not dialog.btn_save_indices.isEnabled()
    _click_and_finish(qapp, dialog)
    assert measurements == [('openfocus_b', dialog._parameters_for('openfocus_b'))]
    assert not dialog._map_rendered

    _select(dialog.source_combo, 'current')
    assert dialog._worker is None and not dialog.btn_save_indices.isEnabled()
    _select(dialog.source_combo, 'output')
    editor = dialog.fusion_parameter_panel.editors['smoothing']
    editor.setValue(worker.fusion_parameters['smoothing'])
    _wait(qapp, dialog._has_current_map)
    assert dialog._map_rendered
    assert len(measurements) == 1


def test_visual_worker_bounds_memory_for_102mp_3d_preview(monkeypatch):
    import dialogs.depthmap as dm
    import core.resource_policy as rp

    H, W = 8736, 11648
    # Strided broadcast views simulate a 102MP depth index + texture without allocating gigabytes.
    col = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    huge_index = np.broadcast_to(col, (H, W))
    base_pixel = np.array([[[20, 120, 220]]], dtype=np.uint8)
    huge_texture = np.broadcast_to(base_pixel, (H, W, 3))

    recorded = []
    monkeypatch.setattr(rp, "require_memory", lambda bytes_needed, **_kw: recorded.append(int(bytes_needed)))

    snapshot = {
        'index': huge_index,
        'mask': None,
        'map_key': 'test-102mp',
        'map_only': False,
        'texture_color': False,
        'texture': huge_texture,
        'texture_metadata': None,
        'texture_identity': 'tex',
        'overlay_identity': None,
        'color': {
            'smooth': 2,
            'colormap': 'turbo',
            'stops': None,
            'invert': False,
            'gamma': 1.0,
            'overlay': None,
            'overlay_metadata': None,
            'overlay_identity': None,
            'opacity': 0.3,
        },
        'physical': False,
        'z_enabled': False,
        'indices': (0, 1),
        'z0': 0.0,
        'step': 1.0,
        'direction': 1,
        'pixel_size': None,
        'mesh_size': 600,
        'relief': 0.15,
        'preview_dpr': 1.0,
        'preview_size': (800, 600),
    }

    worker = dm.DepthVisualWorker(snapshot, {})
    results = []
    errors = []
    worker.ok.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()

    assert errors == []
    assert recorded and recorded[0] < 350 * 1024 * 1024
    assert len(results) == 1
    res = results[0]
    assert res['error'] == ''
    assert res['extent'] == (H - 1, W - 1)
    assert max(res['surface'].shape) == 600
    assert res['surface_texture'].shape[:2] == res['surface'].shape


def test_visual_worker_2d_map_downsamples_before_smoothing_and_caches(monkeypatch):
    import dialogs.depthmap as dm
    import core.depth_map as depth_map
    import core.resource_policy as rp

    H, W = 8736, 11648
    col = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    huge_index = np.broadcast_to(col, (H, W))
    recorded_mem = []
    smooth_shapes = []
    orig_smooth = depth_map.smooth_index_map
    monkeypatch.setattr(rp, "require_memory", lambda bytes_needed, **_kw: recorded_mem.append(int(bytes_needed)))
    monkeypatch.setattr(
        depth_map,
        "smooth_index_map",
        lambda idx, strength=0: (smooth_shapes.append((idx.shape, strength)), orig_smooth(idx, strength))[1],
    )

    snapshot = {
        'index': huge_index,
        'mask': None,
        'map_key': 'test-2d-102mp',
        'map_only': True,
        'texture_color': True,
        'texture': None,
        'texture_metadata': None,
        'texture_identity': 'color',
        'overlay_identity': None,
        'color': {
            'smooth': 2,
            'colormap': 'turbo',
            'stops': None,
            'invert': False,
            'gamma': 1.0,
            'overlay': None,
            'overlay_metadata': None,
            'opacity': 0.3,
        },
        'physical': False,
        'z_enabled': False,
        'indices': (0, 1),
        'z0': 0.0,
        'step': 1.0,
        'direction': 1,
        'pixel_size': None,
        'mesh_size': 600,
        'relief': 0.15,
        'preview_dpr': 1.0,
        'preview_size': (800, 600),
    }

    results = []
    w1 = dm.DepthVisualWorker(snapshot, {'keep_3d': 'marker'})
    w1.ok.connect(results.append)
    w1.run()
    assert len(results) == 1
    assert recorded_mem and recorded_mem[0] < 100 * 1024 * 1024
    expected_scale = min(800 / W, 600 / H, 1.0)
    assert len(smooth_shapes) == 1 and smooth_shapes[0] == ((600, 800), max(1, int(2 * expected_scale)))
    cache = results[0]['cache']
    assert cache.get('keep_3d') == 'marker'
    assert 'map_smooth' in cache

    # Changing colormap/invert reuses cached smoothed preview without re-smoothing.
    snap2 = dict(snapshot, color=dict(snapshot['color'], invert=True))
    results2 = []
    w2 = dm.DepthVisualWorker(snap2, cache)
    w2.ok.connect(results2.append)
    w2.run()
    assert len(results2) == 1
    assert len(smooth_shapes) == 1


def test_visual_worker_2d_map_preserves_thin_structure_with_scaled_smoothing():
    import dialogs.depthmap as dm

    idx = np.full((480, 640), 0.15, dtype=np.float32)
    idx[:, 100:108] = 0.85
    opts = {
        'smooth': 5,
        'colormap': 'turbo',
        'stops': None,
        'invert': False,
        'gamma': 1.0,
        'overlay': None,
        'overlay_metadata': None,
        'opacity': 0.3,
    }
    full_color = dm._depth_color_pixels(idx, None, dict(opts))

    snapshot = {
        'index': idx,
        'mask': None,
        'map_key': 'thin-bar',
        'map_only': True,
        'texture_color': True,
        'texture': None,
        'texture_metadata': None,
        'texture_identity': 'color',
        'overlay_identity': None,
        'color': dict(opts),
        'physical': False,
        'z_enabled': False,
        'indices': (0, 1),
        'z0': 0.0,
        'step': 1.0,
        'direction': 1,
        'pixel_size': None,
        'mesh_size': 600,
        'relief': 0.15,
        'preview_dpr': 1.0,
        'preview_size': (160, 120),
    }

    results = []
    worker = dm.DepthVisualWorker(snapshot, {})
    worker.ok.connect(results.append)
    worker.run()
    assert len(results) == 1
    preview = results[0]['preview']
    assert preview.shape[:2] == (120, 160)
    # Full-res smooth=5 keeps the 8px bar; downsampled 160x120 preview must preserve
    # the corresponding 2-column strip (cols 25:27) instead of wiping it to background.
    np.testing.assert_array_equal(preview[60, 25], full_color[240, 104])
    np.testing.assert_array_equal(preview[60, 26], full_color[240, 104])
    assert not np.array_equal(preview[60, 25], preview[60, 10])


def test_visual_worker_2d_map_preserves_half_scale_thin_bar():
    import dialogs.depthmap as dm

    idx = np.full((480, 640), 0.15, dtype=np.float32)
    idx[:, 100:104] = 0.85
    opts = {
        'smooth': 3,
        'colormap': 'turbo',
        'stops': None,
        'invert': False,
        'gamma': 1.0,
        'overlay': None,
        'overlay_metadata': None,
        'opacity': 0.3,
    }
    full_color = dm._depth_color_pixels(idx, None, dict(opts))

    snapshot = {
        'index': idx,
        'mask': None,
        'map_key': 'half-scale-thin-bar',
        'map_only': True,
        'texture_color': True,
        'texture': None,
        'texture_metadata': None,
        'texture_identity': 'color',
        'overlay_identity': None,
        'color': dict(opts),
        'physical': False,
        'z_enabled': False,
        'indices': (0, 1),
        'z0': 0.0,
        'step': 1.0,
        'direction': 1,
        'pixel_size': None,
        'mesh_size': 600,
        'relief': 0.15,
        'preview_dpr': 1.0,
        'preview_size': (320, 240),
    }

    results = []
    worker = dm.DepthVisualWorker(snapshot, {})
    worker.ok.connect(results.append)
    worker.run()
    assert len(results) == 1
    preview = results[0]['preview']
    assert preview.shape[:2] == (240, 320)
    # Full-res smooth=3 preserves the 4px bar; half-scale 320x240 preview floors
    # smooth_strength to 1 (3x3 median), preserving the 2-column strip (cols 50:52).
    np.testing.assert_array_equal(preview[120, 50], full_color[240, 102])
    np.testing.assert_array_equal(preview[120, 51], full_color[240, 102])
    assert not np.array_equal(preview[120, 50], preview[120, 20])


def test_visual_worker_2d_map_smooth1_downscaled_clears_isolated_spikes():
    import dialogs.depthmap as dm

    idx = np.full((480, 640), 0.15, dtype=np.float32)
    idx[12:468:15, 12:628:24] = 0.95
    opts = {
        'smooth': 1,
        'colormap': 'turbo',
        'stops': None,
        'invert': False,
        'gamma': 1.0,
        'overlay': None,
        'overlay_metadata': None,
        'opacity': 0.3,
    }
    full_color = dm._depth_color_pixels(idx, None, dict(opts))
    assert np.all(full_color == full_color[0, 0])

    snapshot = {
        'index': idx,
        'mask': None,
        'map_key': 'smooth1-spikes',
        'map_only': True,
        'texture_color': True,
        'texture': None,
        'texture_metadata': None,
        'texture_identity': 'color',
        'overlay_identity': None,
        'color': dict(opts),
        'physical': False,
        'z_enabled': False,
        'indices': (0, 1),
        'z0': 0.0,
        'step': 1.0,
        'direction': 1,
        'pixel_size': None,
        'mesh_size': 600,
        'relief': 0.15,
        'preview_dpr': 1.0,
        'preview_size': (639, 479),
    }

    results = []
    worker = dm.DepthVisualWorker(snapshot, {})
    worker.ok.connect(results.append)
    worker.run()
    assert len(results) == 1
    preview = results[0]['preview']
    assert preview.shape[:2] == (479, int(640 * 479 / 480))
    np.testing.assert_array_equal(preview, np.broadcast_to(full_color[0, 0], preview.shape))


def test_depth_dialog_fullscreen_maximize_stretch_and_lighting_disclosure(depth_dialog, qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from locales import trans

    dialog, _window = depth_dialog()
    flags = dialog.windowFlags()
    assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
    assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
    assert dialog.isSizeGripEnabled()
    assert dialog.btn_fullscreen.text() == trans.t("compare_fullscreen")

    dialog.resize(1120, 740)
    qapp.processEvents()
    init_left, init_right = dialog._splitter.sizes()
    assert init_left > init_right
    assert init_right <= 400

    dialog.tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert not dialog.btn_lighting_toggle.isChecked()
    assert not dialog.lighting_group.isVisible()
    collapsed_surface_h = dialog.surface.height()
    assert dialog.detail_value.width() >= (
        dialog.detail_value.fontMetrics().horizontalAdvance("1.00x")
    )

    dialog.btn_lighting_toggle.click()
    qapp.processEvents()
    assert dialog.btn_lighting_toggle.isChecked()
    assert dialog.lighting_group.isVisible()
    expanded_surface_h = dialog.surface.height()
    assert collapsed_surface_h > expanded_surface_h

    dialog.btn_lighting_toggle.click()
    qapp.processEvents()
    assert not dialog.lighting_group.isVisible()

    dialog.resize(1920, 1080)
    qapp.processEvents()
    wide_left, wide_right = dialog._splitter.sizes()
    assert wide_left > init_left + 400
    assert wide_right <= 420

    dialog.btn_fullscreen.click()
    qapp.processEvents()
    assert dialog.isFullScreen()
    assert dialog.btn_fullscreen.text() == trans.t("compare_exit_fullscreen")

    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert not dialog.isFullScreen()
    assert dialog.isVisible()
    assert dialog.btn_fullscreen.text() == trans.t("compare_fullscreen")

    QTest.keyClick(dialog, Qt.Key.Key_F11)
    qapp.processEvents()
    assert dialog.isFullScreen()
    QTest.keyClick(dialog, Qt.Key.Key_F11)
    qapp.processEvents()
    assert not dialog.isFullScreen()


def test_depth_calibration_lru_cap_and_source_fingerprint_avoids_stat(depth_dialog, monkeypatch, tmp_path):
    import os

    from core.source_frames import scan_source
    from dialogs import depthmap

    settings = depth_dialog.settings
    entries = [(f"hash-{i:03d}", {"z_step": float(i)}) for i in range(45)]
    depthmap.DepthMapDialog._write_calibration_lru(settings, entries)
    loaded = depthmap.DepthMapDialog._load_calibration_lru(settings)
    assert len(loaded) == depthmap.DepthMapDialog._MAX_SAVED_CALIBRATIONS == 32
    assert loaded[0][0] == "hash-013"
    assert loaded[-1][0] == "hash-044"

    frames = _synthetic_thirds(32, 48)
    paths = [tmp_path / f"f{i}.tif" for i in range(len(frames))]
    for path, frame in zip(paths, frames):
        cv2.imencode('.tif', frame)[1].tofile(path)
    source_paths = [str(path) for path in paths]
    sources = [scan_source(path, header_only=True)[0] for path in paths]
    stamped, _ = depth_dialog(frames=frames, base_images=sources, image_source_paths=source_paths)
    unstamped, _ = depth_dialog(frames=frames, image_source_paths=source_paths)
    expected = unstamped._calibration_source_key()
    assert isinstance(expected, str) and len(expected) == 64

    stat_calls = []
    watched_paths = {os.path.normcase(path) for path in source_paths}
    original_stat = os.stat

    def spy_stat(path, *args, **kwargs):
        if os.path.normcase(str(path)) in watched_paths:
            stat_calls.append(path)
        return original_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'stat', spy_stat)
        assert stamped._calibration_source_key() == expected
    assert stat_calls == []

    with paths[0].open('ab') as stream:
        stream.write(b'changed source')
    sources[0] = scan_source(paths[0], header_only=True)[0]
    refreshed = stamped._calibration_source_key()
    assert refreshed == unstamped._calibration_source_key()
    assert refreshed != expected
