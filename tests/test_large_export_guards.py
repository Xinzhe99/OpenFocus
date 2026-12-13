"""Lightweight guard tests for the large single-image export pipeline."""

import os
import tracemalloc
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


def test_to_normalized_float32_single_allocation():
    from utils.image_utils import to_normalized_float32

    image = (np.arange(800 * 600 * 3, dtype=np.uint32).reshape(600, 800, 3) % 65536).astype(np.uint16)
    expected = image.astype(np.float32) * np.float32(1.0 / 65535.0)
    tracemalloc.start()
    try:
        out = to_normalized_float32(image)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    np.testing.assert_allclose(out, expected, rtol=1e-6)
    assert peak < 1.5 * out.nbytes


def test_validate_export_dimensions_limits(monkeypatch):
    from utils import _export_guards

    monkeypatch.setattr(_export_guards, 'JPEG_MAX_DIMENSION', 100)
    monkeypatch.setattr(_export_guards, 'WEBP_MAX_DIMENSION', 100)
    with pytest.raises(ValueError, match='JPEG'):
        _export_guards.validate_export_dimensions('/tmp/pano.jpg', (150, 80))
    with pytest.raises(ValueError, match='WebP'):
        _export_guards.validate_export_dimensions('/tmp/pano.webp', (150, 80))
    _export_guards.validate_export_dimensions('/tmp/pano.tif', (150, 80))
    _export_guards.validate_export_dimensions('/tmp/pano.jpg', (100, 80))
    _export_guards.validate_export_dimensions('/tmp/pano.webp', None)


def test_admit_export_pipeline(monkeypatch):
    from core import resource_policy
    from core.resource_policy import ResourceLimitError
    from utils import _export_guards

    calls = []
    monkeypatch.setattr(resource_policy, 'require_memory', lambda required, **kw: calls.append(required))
    big = SimpleNamespace(nbytes=64 * 1024 ** 2)
    _export_guards.admit_export_pipeline(big, has_scalebar=True, has_labels=True, has_linear_meta=True)
    assert calls == [64 * 1024 ** 2 * 5]
    _export_guards.admit_export_pipeline(SimpleNamespace(nbytes=1024 ** 2), has_scalebar=True)
    assert len(calls) == 1

    def reject(required, **kw):
        raise ResourceLimitError('budget exhausted')

    monkeypatch.setattr(resource_policy, 'require_memory', reject)
    with pytest.raises(ResourceLimitError):
        _export_guards.admit_export_pipeline(big)


def test_imwrite_auto_cancels_midwrite_and_cleans_temp(tmp_path, monkeypatch):
    from core.registration import RegistrationCancelled
    from utils import image_utils

    monkeypatch.setattr(image_utils, '_TIFF_STRIP_TARGET_BYTES', 64)
    calls = {'n': 0}

    def should_cancel():
        calls['n'] += 1
        return calls['n'] > 3

    with pytest.raises(RegistrationCancelled):
        image_utils.imwrite_auto(str(tmp_path / 'cancelled.tif'), np.zeros((32, 24, 3), np.uint8),
                                 [cv2.IMWRITE_TIFF_COMPRESSION, 1], should_cancel=should_cancel)
    assert calls['n'] > 1
    assert os.listdir(tmp_path) == []


def test_save_result_cancellable_and_streamed_float32(qapp, tmp_path, monkeypatch):
    from controllers import export_manager
    from controllers.label_manager import LabelManager
    from locales import trans
    from utils.frame_pixels import PixelProgress

    image = np.full((8, 10, 3), 4000, np.uint16)
    window = SimpleNamespace(scale_bar_enabled=False, image_loader=SimpleNamespace(source_icc_profile=b""),
                            output_list=None, output_manager=None, preview_result=None,
                            fusion_result=image, registration_results=[], strip_exif_on_export=False,
                            current_fusion_method=lambda: "dct", current_alignment_method=lambda: "ecc")
    window.label_manager = LabelManager(window)
    manager = export_manager.ExportManager(window)
    tiff32 = trans.t("export_filter_tiff32")
    dest = tmp_path / "out.tif"
    captured = {}
    monkeypatch.setattr(export_manager.FileDialog, "getSaveFileName",
                        classmethod(lambda cls, *_a, **_kw: (str(dest), tiff32)))
    monkeypatch.setattr(export_manager, "run_pixel_worker",
                        lambda parent, title, operation, **kw: (captured.update(worker=kw), operation())[1])
    monkeypatch.setattr(export_manager, "imwrite_auto",
                        lambda path, img, params, **kw: (captured.update(write=dict(kw, image=img)), True)[1])
    monkeypatch.setattr(export_manager, "_record_telemetry", lambda *a, **k: None)
    monkeypatch.setattr("utils.output_share.notify_saved_path", lambda *a, **k: None)
    monkeypatch.setattr("utils.settings_store.remember_image_save", lambda *a, **k: None)
    manager.save_result()
    assert captured["worker"]["cancellable"] is True
    assert isinstance(captured["worker"]["progress"], PixelProgress)
    assert captured["write"]["float32_output"] is True
    assert captured["write"]["image"].dtype == np.uint16
    assert callable(captured["write"]["should_cancel"])


def test_write_record_cancellable_and_forwards_should_cancel(qapp, tmp_path, monkeypatch):
    from controllers import output_manager
    from controllers.label_manager import LabelManager
    from controllers.output_manager import OutputManager, OutputRecord
    from utils.frame_pixels import PixelProgress

    image = np.full((12, 15, 3), 120, np.uint8)
    window = SimpleNamespace(scale_bar_enabled=False, image_loader=SimpleNamespace(source_icc_profile=b"x"),
                             export_manager=SimpleNamespace(_safe_export_path=lambda path: path))
    captured = {}
    monkeypatch.setattr(output_manager, "run_pixel_worker",
                        lambda parent, title, operation, **kw: (captured.update(worker=kw), operation())[1])
    monkeypatch.setattr(output_manager, "imwrite_auto",
                        lambda path, img, params, **kw: (captured.update(write=kw), True)[1])
    record = OutputRecord.create(image, "out")
    OutputManager(window)._write_record(record, str(tmp_path / "out.tif"), LabelManager(window))
    assert captured["worker"]["cancellable"] is True
    assert isinstance(captured["worker"]["progress"], PixelProgress)
    assert callable(captured["write"]["should_cancel"])