"""Targeted regression tests for UI, dialog, locale, and controller root-cause fixes."""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")


def test_update_installer_rejects_path_outside_staging(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QMainWindow, QMessageBox

    import main
    from utils import updater

    outside = tmp_path / ("outside.exe" if sys.platform == "win32" else "outside.dmg")
    outside.write_bytes(b"payload")

    launched: list[str] = []
    warnings: list[str] = []
    staging_root = tmp_path / "staging"
    staging_root.mkdir()

    monkeypatch.setattr("tempfile.mkdtemp", lambda prefix="": str(staging_root))
    monkeypatch.setattr(
        updater,
        "download_verified_installer",
        lambda _url, dest, **_kw: Path(dest).write_bytes(b"ok"),
    )
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *_a, **_kw: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(main, "show_warning_box", lambda _p, _t, text: warnings.append(text))
    monkeypatch.setattr("os.startfile", lambda p: launched.append(str(p)), raising=False)
    monkeypatch.setattr("subprocess.Popen", lambda args: launched.append(str(args[-1])))

    window = QMainWindow()
    manager = main.update_manager_for(window)
    manager.tag = "v9.9"
    url = f"{updater.RELEASE_DOWNLOAD_URL}/v9.9/windows-setup"
    manager._installer = updater.InstallerOffer("v9.9", url, "sha256:" + "0" * 64, 2)

    try:
        main.OpenFocus._download_and_launch_update(window, url, "v9.9")
        worker = window._update_download_worker
        worker.cancel()
        assert worker.wait(5000)
        qapp.processEvents()
        launched.clear()
        warnings.clear()
        staging_root.mkdir(exist_ok=True)
        worker.done.emit(True, str(outside))
        qapp.processEvents()
        assert not launched
        assert warnings and "Invalid installer path" in warnings[0]
        assert not staging_root.exists()
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_image_panels_initialize_localized_hints(qapp):
    from locales import trans
    from ui.image_panels import create_result_panel, create_source_panel

    prev_lang = trans.current_lang
    try:
        trans.set_language("zh")
        src = create_source_panel()
        res = create_result_panel()
        assert src.image_label.text() == trans.t("drag_hint")
        assert res.image_label.text() == trans.t("result_hint")
        src.widget.deleteLater()
        res.widget.deleteLater()
    finally:
        trans.set_language(prev_lang)
        qapp.processEvents()


def test_failure_reports_handler_is_lock_free(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings

    from ui import report_retry

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(report_retry, "user_data_dir", lambda: tmp_path)
    trigger = SimpleNamespace(window=lambda: None, queued=SimpleNamespace(emit=lambda: None))
    handler = report_retry._FailureReports(trigger, settings)
    try:
        assert handler.lock is None
        seen: list[logging.LogRecord] = []
        handler.emit = lambda rec: seen.append(rec)  # type: ignore[method-assign]
        record = logging.LogRecord("openfocus", logging.ERROR, __file__, 1, "boom", (), None)
        assert handler.handle(record)
        assert seen == [record]
    finally:
        handler.close()


def test_raw_develop_refresh_replaces_frozen_source_frames(tmp_path, monkeypatch):
    from core.raw_develop import RawDevelopSettings
    from core.source_frames import ProcessedFrame, SourceFrame
    from dialogs.raw_develop import RawDevelopDialog

    dng_a = tmp_path / "a.dng"
    dng_b = tmp_path / "b.dng"
    dng_a.write_bytes(b"a")
    dng_b.write_bytes(b"b")

    sf_a = SourceFrame(
        path=str(dng_a),
        page=0,
        shape=(8, 8, 3),
        dtype=np.dtype(np.uint8),
        preview="stale-a",
        fingerprint=(1, 1),
    )
    sf_b = SourceFrame(
        path=str(dng_b),
        page=0,
        shape=(8, 8, 3),
        dtype=np.dtype(np.uint8),
        preview="stale-b",
        fingerprint=(2, 2),
    )
    wrapped_a = ProcessedFrame(source=sf_a, processor=lambda x: x, shape=(8, 8, 3), dtype=np.dtype(np.uint8))
    window = SimpleNamespace(
        raw_images=[wrapped_a, sf_b],
        base_images=[sf_a, sf_b],
        current_display_index=0,
        stack_images=[None, None],
        source_revision=0,
    )

    monkeypatch.setattr(
        "dialogs.raw_develop.render_raw_develop_preview",
        lambda _path, _cfg, max_side=1600: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    monkeypatch.setattr("core.source_frames._fingerprint", lambda path: (1, 1) if path == str(dng_a) else (2, 2))
    monkeypatch.setattr("core.source_frames.store_preview", lambda arr: ("fresh", arr.shape))

    RawDevelopDialog._refresh_parent_source_frames(
        SimpleNamespace(_qsettings=None), window, RawDevelopSettings()
    )

    # Original frozen SourceFrame objects remain unmodified.
    assert sf_a.preview == "stale-a"
    assert sf_b.preview == "stale-b"
    # Active frame was rebound inside ProcessedFrame and base_images with fresh preview.
    assert isinstance(window.raw_images[0], ProcessedFrame)
    assert window.raw_images[0].source is not sf_a
    assert window.raw_images[0].source is window.base_images[0]
    assert window.base_images[0].preview == ("fresh", (8, 8, 3))
    assert window.base_images[0]._raw_develop_dirty is False
    # Inactive frame was replaced and marked dirty.
    assert window.raw_images[1] is not sf_b
    assert window.raw_images[1] is window.base_images[1]
    assert window.raw_images[1].preview is None
    assert window.raw_images[1]._raw_develop_dirty is True


def test_locales_headless_stubs_and_narrowed_pack_errors(monkeypatch):
    import locales

    obj = locales._FallbackQObject()
    sig = locales._fallback_pyqt_signal()
    sig.connect(lambda: None)
    sig.emit()
    sig.disconnect()
    assert isinstance(obj, locales._FallbackQObject)

    mgr = locales.TranslationManager()

    def raise_runtime(name, package=None):
        if name == ".zz" and package == "locales":
            raise RuntimeError("unexpected programming bug")
        return importlib.import_module(name, package)

    monkeypatch.setattr(locales.importlib, "import_module", raise_runtime)
    with pytest.raises(RuntimeError, match="unexpected programming bug"):
        mgr._load_pack("zz")


def test_write_lazy_multipage_tiff_passes_explicit_compression(tmp_path, monkeypatch):
    from controllers import export_manager

    captured: dict[str, object] = {}

    def fake_imwrite_auto(path, **kwargs):
        captured["path"] = path
        captured["params"] = kwargs["params"]
        captured["pages"] = list(kwargs["pages"])
        return True

    monkeypatch.setattr(export_manager, "imwrite_auto", fake_imwrite_auto)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    assert export_manager._write_lazy_multipage_tiff(str(tmp_path / "a.tif"), [frame], None, None, None)
    assert captured["params"] == [cv2.IMWRITE_TIFF_COMPRESSION, export_manager._TIFF_COMPRESSION_NONE]

    assert export_manager._write_lazy_multipage_tiff(
        str(tmp_path / "b.tif"), [frame], None, None, None, compression=5
    )
    assert captured["params"] == [cv2.IMWRITE_TIFF_COMPRESSION, 5]
