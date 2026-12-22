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


@pytest.mark.parametrize('location', ['outside', 'other-installer'])
def test_update_installer_rejects_unverified_destination(qapp, monkeypatch, tmp_path, location):
    from PyQt6.QtWidgets import QMainWindow

    import main
    from locales import trans
    from utils import updater

    launched: list[str] = []
    warnings: list[str] = []
    staging_root = tmp_path / "staging"
    staging_root.mkdir()
    wrong_dir = tmp_path if location == 'outside' else staging_root
    wrong_path = wrong_dir / ('other.exe' if sys.platform == 'win32' else 'other.dmg')
    wrong_path.write_bytes(b'other installer')

    monkeypatch.setattr('tempfile.mkdtemp', lambda **_kwargs: str(staging_root))
    monkeypatch.setattr(
        updater,
        "download_verified_installer",
        lambda _url, dest, **_kw: Path(dest).write_bytes(b"ok"),
    )
    monkeypatch.setattr(main, "ask_confirmation", lambda *_a, **_kw: True)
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
        worker.done.emit(True, str(wrong_path))
        qapp.processEvents()
        assert not launched
        assert warnings == [trans.t('msg_update_stage_failed')]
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


def test_raw_develop_refresh_preserves_source_identity(tmp_path, monkeypatch):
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

    assert window.raw_images[0] is wrapped_a and wrapped_a.source is window.base_images[0] is sf_a
    assert sf_a.preview == ('fresh', (8, 8, 3)) and sf_a._raw_develop_dirty is False
    assert window.raw_images[1] is window.base_images[1] is sf_b
    assert sf_b.preview is None and sf_b._raw_develop_dirty is True


def test_locales_headless_stubs_and_narrowed_pack_errors(monkeypatch):
    import locales

    calls = []
    sig = locales._Signal()
    slot = lambda *a: calls.append(a)
    sig.connect(slot)
    sig.emit("zh")
    assert calls == [("zh",)]
    sig.disconnect(slot)
    sig.emit("en")
    assert calls == [("zh",)]

    def broken_slot(*_a):
        raise RuntimeError("wrapped C/C++ object has been deleted")

    sig.connect(broken_slot)
    sig.emit()
    assert broken_slot not in sig._slots

    mgr = locales.TranslationManager()
    assert isinstance(mgr.languageChanged, locales._Signal)
    original_import = importlib.import_module

    def raise_runtime(name, package=None):
        if name == ".zz" and package == "locales":
            raise RuntimeError("unexpected programming bug")
        return original_import(name, package)

    monkeypatch.setattr(locales.importlib, "import_module", raise_runtime)
    with pytest.raises(RuntimeError, match="unexpected programming bug"):
        mgr._load_pack("zz")


@pytest.mark.parametrize('compression', [None, 5])
def test_lazy_multipage_tiff_compression_preserves_pixels(tmp_path, compression):
    import tifffile

    from controllers.export_manager import _write_lazy_multipage_tiff

    first = np.arange(240, dtype=np.uint16).reshape(8, 10, 3) * 101
    frames = [first, first[::-1].copy()]
    path = tmp_path / 'stack.tif'
    options = {} if compression is None else {'compression': compression}
    assert _write_lazy_multipage_tiff(path, frames, None, None, None, **options)
    with tifffile.TiffFile(path) as result:
        assert [int(page.compression) for page in result.pages] == [compression or 1] * 2
    ok, decoded = cv2.imreadmulti(str(path), flags=cv2.IMREAD_UNCHANGED)
    assert ok
    np.testing.assert_array_equal(decoded, frames)
