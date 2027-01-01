"""Regression tests for corrupt depth prefs, linear-DNG missing export,
tone-worker errors, and cancelled batch setup/error handling."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


class _MemorySettings:
    def __init__(self, values):
        self.values = dict(values)
        self.group = ""

    def value(self, key, default=None, type=None):
        full = self.group + key
        if full in self.values:
            value = self.values[full]
            if isinstance(value, BaseException):
                raise value
            if type is bool:
                return bool(value)
            return value
        return default

    def setValue(self, key, value):
        self.values[self.group + key] = value

    def remove(self, key):
        self.values.pop(self.group + key, None)

    def contains(self, key):
        return self.group + key in self.values

    def beginGroup(self, group):
        self.group = f"{group.rstrip('/')}/"

    def endGroup(self):
        self.group = ""

    def childKeys(self):
        return [key[len(self.group):] for key in self.values if key.startswith(self.group)]

    def sync(self):
        pass


@pytest.mark.parametrize("gamma", ["nan", "inf", "not-a-number", None, 10 ** 400])
def test_depth_prefs_fall_back_from_corrupt_numeric_and_bool_values(qapp, monkeypatch, gamma):
    from dialogs import depthmap

    settings = _MemorySettings({
        "depthmap/gamma": gamma,
        "depthmap/smooth": "not-an-int",
        "depthmap/invert": TypeError("corrupt bool"),
        "depthmap/relief": "not-an-int",
        "depthmap/surface_view": {},
    })
    monkeypatch.setattr(depthmap, "get_settings", lambda: settings)
    monkeypatch.setattr(depthmap.DepthMapDialog, "_refresh_preview", lambda self: None)
    dialog = depthmap.DepthMapDialog()
    try:
        dialog.gamma_spin.setValue(2.0)
        dialog.smooth_spin.setValue(3)
        dialog.invert_chk.setChecked(True)
        dialog.relief_spin.setValue(30)
        dialog._load_prefs()
        assert dialog.gamma_spin.value() == pytest.approx(1.0)
        assert dialog.smooth_spin.value() == 0
        assert dialog.invert_chk.isChecked() is False
        assert dialog.relief_spin.value() == 15
    finally:
        dialog._refresh_preview = lambda: None
        dialog.reject()


def test_missing_export_worker_develops_linear_dng_before_overlay(qapp, tmp_path, monkeypatch):
    from core.background_fill import MissingData, missing_data_overlay
    from dialogs.retouch_export import _MissingDataExportWorker
    from utils import linear_dng

    linear = np.full((16, 20, 3), 1200, np.uint16)
    ramp = np.broadcast_to(np.arange(20, dtype=np.uint8), (16, 20)).copy()
    missing = MissingData(ramp, np.flipud(ramp).copy(), np.full_like(ramp, 255), np.zeros_like(ramp))
    targets = [tmp_path / "preview.png"] + [
        tmp_path / f"preview-{name}.png" for name, _layer, _colour in missing.layers()
    ]
    metadata = object()
    developed = np.full_like(linear, 42000)
    calls = []

    def fake_develop(image, meta, *, should_cancel=None):
        calls.append((image, meta, should_cancel))
        return developed

    monkeypatch.setattr(linear_dng, "develop_linear", fake_develop)
    worker = _MissingDataExportWorker(linear, missing, targets, linear_dng_metadata=metadata)
    try:
        worker.run()
        assert worker.error is None and worker.status == "saved"
        assert worker.linear_dng_metadata is None
        assert len(calls) == 1
        assert calls[0][0] is linear and calls[0][1] is metadata and callable(calls[0][2])
        actual = cv2.imdecode(np.fromfile(targets[0], dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual, missing_data_overlay(developed, missing))
    finally:
        worker.deleteLater()


def test_save_missing_passes_linear_metadata_from_document_context(qapp, tmp_path, monkeypatch):
    import dialogs.retouch  # noqa: F401 - establish dialog bindings before mixins
    import dialogs._retouch_session_io as session_io
    import dialogs.retouch_export as retouch_export
    import utils.settings_store as settings_store

    metadata = object()
    mask = np.zeros((8, 8), np.uint8)
    missing = SimpleNamespace(layers=lambda: [("hidden", mask, (0, 0, 255))])
    working = np.full((8, 8, 3), 1234, np.uint16)
    doc = SimpleNamespace(
        working=working,
        context=SimpleNamespace(linear_dng_metadata=metadata),
        background_fill=SimpleNamespace(missing=missing),
    )
    target = tmp_path / "map.png"
    monkeypatch.setattr(settings_store, "image_save_default", lambda _name: "missing-data.png")
    monkeypatch.setattr(settings_store, "remember_image_save", lambda _path: None)
    monkeypatch.setattr(session_io, "_retouch_attr", lambda name, default=None: (
        SimpleNamespace(getSaveFileName=lambda *_args: (str(target), ""))
        if name == "FileDialog" else default
    ))
    captured = {}

    class FakeWorker:
        error = None
        warning = None

    class FakeDialog:
        def __init__(self, image, missing_data, targets, parent=None, linear_dng_metadata=None, icc_profile=b""):
            captured.update(
                image=image, missing=missing_data, targets=targets, parent=parent,
                linear_dng_metadata=linear_dng_metadata,
            )
            self.worker = FakeWorker()

    monkeypatch.setattr(retouch_export, "MissingDataExportDialog", FakeDialog)
    notices = []
    owner = SimpleNamespace(
        doc=doc,
        _action_blocked=lambda: False,
        _checkpoint_sources=lambda: (),
        _exec_modal_child=lambda *_args, **_kwargs: True,
        _set_notice=notices.append,
    )
    session_io._RetouchSessionIOMixin._save_missing(owner)
    assert captured["image"] is working
    assert captured["missing"] is missing
    assert captured["linear_dng_metadata"] is metadata
    assert len(captured["targets"]) == 2
    assert notices


def test_tone_worker_reports_exception_type_for_empty_message(qapp):
    import dialogs.retouch  # noqa: F401 - establish dialog bindings before workers
    from dialogs._retouch_workers import _ToneWorker

    class FailingDoc:
        def adjust_tones(self, *_args, **_kwargs):
            raise MemoryError()

    worker = _ToneWorker(FailingDoc(), 0.0, 0.0)
    try:
        worker.run()
        assert worker.error == "MemoryError"
    finally:
        worker.deleteLater()


def test_batch_worker_preloop_cancellation_finishes_without_error(qapp, monkeypatch):
    from core.registration import RegistrationCancelled
    import ui.workers._batch_workers as batch_workers
    from ui.workers import BatchWorker

    built = []

    class FakeOperation:
        def cancel(self):
            built.append("cancel")

        def fail(self, *_args, **_kwargs):
            built.append("fail")

    class FakeLogOperation:
        def __call__(self, *_args, **_kwargs):
            return self

        def __enter__(self):
            return FakeOperation()

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(batch_workers, "log_operation", FakeLogOperation())
    worker = BatchWorker([], "custom", "", {"format": "png"}, import_mode="ome_tiff")

    def cancel_setup(*_args, **_kwargs):
        raise RegistrationCancelled()

    monkeypatch.setattr(worker, "_build_ome_tasks", cancel_setup)
    finished, errors = [], []
    worker.finished.connect(finished.append)
    worker.error.connect(errors.append)
    try:
        worker.run()
        assert errors == []
        assert len(finished) == 1
        result = finished[0]
        assert result["cancelled"] is True
        assert result["success"] == 0 and result["failed"] == []
        assert result["counts"]["failed"] == 0 and result["counts"]["partial"] == 0
        assert built == ["cancel"]
    finally:
        worker.deleteLater()


def test_batch_manager_cancelled_error_skips_modal_and_restores_controls(qapp, monkeypatch):
    from controllers.batch_manager import BatchManager

    class Control:
        enabled = False

        def setEnabled(self, enabled):
            self.enabled = enabled

    control = Control()
    refreshed = []
    window = SimpleNamespace(
        combo_fusion=control,
        render_manager=None,
        refresh_method_availability=lambda: refreshed.append(True),
    )
    manager = BatchManager(window)
    telemetry, closed, shown = [], [], []
    monkeypatch.setattr(manager, "_record_telemetry",
                        lambda outcome, error_code=None: telemetry.append((outcome, error_code)))
    monkeypatch.setattr(manager, "_close_progress_dialog", lambda: closed.append(True))
    monkeypatch.setattr(manager, "_show_message", lambda **kwargs: shown.append(kwargs) or False)
    manager._thread = None
    manager._handle_error("CANCELLED: user cancelled")
    assert telemetry == [("cancelled", None)]
    assert closed == [True]
    assert shown == []
    assert control.enabled is True
    assert refreshed == [True]


def test_batch_manager_real_failure_still_shows_critical_modal(qapp, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    from controllers.batch_manager import BatchManager

    window = SimpleNamespace(render_manager=None)
    manager = BatchManager(window)
    telemetry, shown = [], []
    monkeypatch.setattr(manager, "_record_telemetry",
                        lambda outcome, error_code=None: telemetry.append((outcome, error_code)))
    monkeypatch.setattr(manager, "_close_progress_dialog", lambda: None)
    monkeypatch.setattr(manager, "_show_message", lambda **kwargs: shown.append(kwargs) or False)
    manager._thread = None
    manager._handle_error("disk full")
    assert telemetry == [("failed", "disk full")]
    assert len(shown) == 1
    assert shown[0]["icon"] == QMessageBox.Icon.Critical
