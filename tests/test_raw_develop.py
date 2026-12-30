"""RAW develop parameters, external DNG fallback, export EXIF, and native AHD demosaic tests."""
from __future__ import annotations

import builtins
from contextlib import nullcontext
import io
import os
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image, TiffImagePlugin
import pytest

from core import image_loader, raw_develop as rd
from core.raw_develop import (
    DEMOSAIC_ALGORITHMS,
    OUTPUT_COLOR_SPACES,
    WB_MODES,
    RawDevelopSettings,
    balanced_linear_kwargs,
    build_dng_converter_command,
    build_linear_rawpy_postprocess_kwargs,
    build_rawpy_postprocess_kwargs,
    compute_custom_wb_multipliers,
    convert_raw_via_external_dng,
    detect_external_dng_converter,
    linear_demosaic_balance,
    load_raw_develop_settings,
    open_raw_with_dng_fallback,
    render_raw_develop_preview,
    reset_raw_develop_settings,
    save_raw_develop_settings,
    validate_dng_converter_path,
)
from utils import image_utils

SAMPLE_RAF_DIR = Path(r"D:\OpenFocus_20261109\OpenFocus测试素材\20261104-悦悦GAKU-RAF")


# ---------------------------------------------------------------------------
# 1. RAW Develop settings, kwargs, DNG fallback, UI & cache
# ---------------------------------------------------------------------------

def test_raw_develop_settings_normalization_and_qsettings(tmp_path):
    QtCore = pytest.importorskip("PyQt6.QtCore")

    d = RawDevelopSettings()
    assert (d.wb_mode, d.wb_temp_shift, d.wb_tint_shift, d.highlight_mode, d.demosaic,
            d.exposure_ev, d.auto_bright, d.output_color, d.external_dng_converter_path) == (
        "camera", 0.0, 0.0, "clip", "ahd", 0.0, False, "srgb", "")
    assert d.is_default()

    dirty = RawDevelopSettings(
        wb_mode="UNKNOWN", wb_temp_shift=9.5, wb_tint_shift=-4.2, highlight_mode="invalid",
        demosaic="bogus", exposure_ev=5.0, auto_bright="true", output_color="cmyk",
        external_dng_converter_path="  /opt/dng  ",  # type: ignore[arg-type]
    ).normalized()
    assert (dirty.wb_mode, dirty.wb_temp_shift, dirty.wb_tint_shift, dirty.highlight_mode,
            dirty.demosaic, dirty.exposure_ev, dirty.auto_bright, dirty.output_color,
            dirty.external_dng_converter_path) == ("camera", 1.0, -1.0, "clip", "ahd", 2.0, True, "srgb", "/opt/dng")
    assert not dirty.is_default() and RawDevelopSettings.from_dict(dirty.to_dict()) == dirty
    assert RawDevelopSettings.from_dict(None) == RawDevelopSettings()

    ini = str(tmp_path / "raw_develop.ini")
    store = QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    assert load_raw_develop_settings(store) == RawDevelopSettings()
    custom = RawDevelopSettings(
        wb_mode="custom", wb_temp_shift=0.35, wb_tint_shift=-0.2, highlight_mode="rebuild",
        demosaic="dcb", exposure_ev=0.75, auto_bright=True, output_color="prophoto",
        external_dng_converter_path=str(tmp_path / "dng.exe"),
    )
    assert save_raw_develop_settings(custom, store) == custom.normalized()
    reopened = QtCore.QSettings(ini, QtCore.QSettings.Format.IniFormat)
    assert load_raw_develop_settings(reopened) == custom.normalized()
    assert reset_raw_develop_settings(reopened) == RawDevelopSettings()
    assert load_raw_develop_settings(reopened) == RawDevelopSettings()


@pytest.mark.parametrize("wb_mode", WB_MODES)
def test_build_postprocess_kwargs_wb_and_custom_multipliers(wb_mode):
    kw = build_rawpy_postprocess_kwargs(RawDevelopSettings(wb_mode=wb_mode, wb_temp_shift=0.5, wb_tint_shift=-0.25), bps=16, half_size=False)
    assert kw["output_bps"] == 16 and kw["no_auto_bright"] is True
    if wb_mode == "camera":
        assert kw["use_camera_wb"] is True and kw["use_auto_wb"] is False and "user_wb" not in kw
    elif wb_mode == "auto":
        assert kw["use_camera_wb"] is False and kw["use_auto_wb"] is True and "user_wb" not in kw
    elif wb_mode == "daylight":
        assert kw["use_camera_wb"] is False and kw["use_auto_wb"] is False and "user_wb" not in kw
    else:
        r, g, b, g2 = kw["user_wb"]
        assert kw["use_camera_wb"] is False and kw["use_auto_wb"] is False and r > 1.0 and b < 1.0 and g > 1.0 and g == g2

    if wb_mode == "custom":
        warm = compute_custom_wb_multipliers(0.6, 0.0, camera_wb=[2.0, 1.0, 1.5, 1.0])
        cool = compute_custom_wb_multipliers(-0.6, 0.0, camera_wb=[2.0, 1.0, 1.5, 1.0])
        assert warm[0] > cool[0] and warm[2] < cool[2]
        assert compute_custom_wb_multipliers(0.0, 0.5)[1] < 1.0 < compute_custom_wb_multipliers(0.0, -0.5)[1]


@pytest.mark.parametrize("highlight_mode,expected_code", [("clip", 0), ("unclip", 1), ("blend", 2), ("rebuild", 5)])
def test_build_postprocess_kwargs_highlight_demosaic_and_linear(highlight_mode, expected_code):
    rawpy = pytest.importorskip("rawpy")
    cfg = RawDevelopSettings(highlight_mode=highlight_mode)
    val = build_rawpy_postprocess_kwargs(cfg, bps=16)["highlight_mode"]
    assert int(getattr(val, "value", val)) == expected_code
    assert build_rawpy_postprocess_kwargs(cfg, rawpy_module=SimpleNamespace())["highlight_mode"] == expected_code

    if highlight_mode == "clip":
        for demosaic in DEMOSAIC_ALGORITHMS:
            assert isinstance(build_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic=demosaic), bps=16)["demosaic_algorithm"], rawpy.DemosaicAlgorithm)

        class _Partial:
            AHD = SimpleNamespace(name="AHD", isSupported=True)
            DCB = SimpleNamespace(name="DCB", isSupported=False)

        fake = SimpleNamespace(DemosaicAlgorithm=_Partial)
        for dm in ("dcb", "ppg"):
            assert build_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic=dm), rawpy_module=fake)["demosaic_algorithm"] is _Partial.AHD

        for oc in OUTPUT_COLOR_SPACES:
            kw = build_rawpy_postprocess_kwargs(RawDevelopSettings(output_color=oc, exposure_ev=1.0, auto_bright=True), bps=8, half_size=True)
            assert kw["output_bps"] == 8 and kw["half_size"] is True and kw["no_auto_bright"] is False
            assert kw["exp_shift"] == pytest.approx(2.0, rel=1e-5) and isinstance(kw["output_color"], rawpy.ColorSpace)
        dflt = build_rawpy_postprocess_kwargs(None)
        assert dflt["use_camera_wb"] and dflt["no_auto_bright"] and dflt["output_bps"] == 16 and dflt["gamma"] == (2.4, 12.92) and "exp_shift" not in dflt

        lin = build_linear_rawpy_postprocess_kwargs(None, half_size=True)
        assert lin["output_color"] == rawpy.ColorSpace.raw and lin["user_wb"] == [1, 1, 1, 1] and lin["no_auto_scale"] and lin["gamma"] == (1, 1) and lin["half_size"] and "demosaic_algorithm" not in lin
        clin = build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic="dcb", highlight_mode="blend"), half_size=False)
        assert clin["demosaic_algorithm"] == rawpy.DemosaicAlgorithm.DCB and clin["highlight_mode"] == rawpy.HighlightMode.Blend


def _make_stub_exe(path: Path):
    path.write_bytes(b"stub")
    if os.name != "nt":
        os.chmod(path, 0o755)
    return path


def test_external_dng_converter_validation_invocation_and_fallback(tmp_path, monkeypatch):
    assert validate_dng_converter_path("") == (False, "empty")
    assert validate_dng_converter_path(str(tmp_path / "missing.exe")) == (False, "not_found")
    assert validate_dng_converter_path(str(tmp_path)) == (False, "not_file")
    exe = _make_stub_exe(tmp_path / ("Adobe DNG Converter.exe" if os.name == "nt" else "dng_converter"))
    assert validate_dng_converter_path(str(exe)) == (True, str(exe))
    assert build_dng_converter_command(str(exe), str(tmp_path / "shot.cr3"), str(tmp_path), "shot.dng") == [
        str(exe), "-u", "-p0", "-d", str(tmp_path), "-o", "shot.dng", str(tmp_path / "shot.cr3")]

    monkeypatch.setattr(rd, "_candidate_dng_converter_paths", lambda: [str(tmp_path / "nope"), str(exe)])
    assert detect_external_dng_converter() == os.path.abspath(str(exe))

    source = tmp_path / "brand_new_camera.cr3"
    source.write_bytes(b"raw-bytes")
    invoked = []

    def fake_run(cmd, **kw):
        assert kw.get("shell") is False
        invoked.append(cmd)
        (Path(cmd[cmd.index("-d") + 1]) / cmd[cmd.index("-o") + 1]).write_bytes(b"converted-dng")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(rd.subprocess, "run", fake_run)
    assert Path(convert_raw_via_external_dng(str(source), str(exe), output_dir=str(tmp_path / "out"))).is_file() and len(invoked) == 1

    opened_files = []

    class _StubRawPy:
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def open_file(self, p):
            opened_files.append(p)
            if p == str(source):
                raise RuntimeError("Unsupported camera model")

    cfg = RawDevelopSettings(external_dng_converter_path=str(exe))
    with open_raw_with_dng_fallback(str(source), cfg, rawpy_module=SimpleNamespace(RawPy=_StubRawPy)) as (_raw, opened):
        assert opened != str(source) and opened.endswith(".dng") and Path(opened).is_file()
        temp_dng = Path(opened)
    assert not temp_dng.exists() and opened_files[0] == str(source)

    # Body exception propagates without invoking converter
    valid = tmp_path / "valid.raf"
    valid.write_bytes(b"raw-bytes")
    exited = []
    monkeypatch.setattr(rd, "convert_raw_via_external_dng", lambda *a, **k: pytest.fail("converter called"))

    class _OkRawPy:
        def __enter__(self): return self
        def __exit__(self, *_a): exited.append(True)
        def open_file(self, _p): return None

    with pytest.raises(RuntimeError, match="budget exceeded"):
        with open_raw_with_dng_fallback(str(valid), cfg, rawpy_module=SimpleNamespace(RawPy=_OkRawPy)) as (_raw, opened):
            assert opened == str(valid)
            raise RuntimeError("budget exceeded")
    assert exited == [True]


@pytest.mark.parametrize("output_color", OUTPUT_COLOR_SPACES)
@pytest.mark.parametrize("auto_bright", [False, True])
def test_render_from_linear_entry_native_gamma_matches_fallback(
    monkeypatch, output_color, auto_bright,
):
    from core import _native
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "of_lp_raw_preview_gamma_bgr"):
        pytest.skip("Native raw preview gamma kernel not built")
    rng = np.random.default_rng(1207)
    linear = rng.random((37, 53, 3), dtype=np.float32)
    linear[0, 0] = 0.0
    linear[-1, -1] = 1.0
    weights = np.array([1.1, 1.0, 0.9], dtype=np.float64)
    entry = rd._LinearPreviewEntry(linear, np.eye(3), weights, weights.copy(), weights.copy())
    settings = RawDevelopSettings(output_color=output_color, auto_bright=auto_bright, exposure_ev=0.7)
    native = rd._render_from_linear_entry(entry, settings)
    monkeypatch.setattr(_native, "load_native", lambda: None)
    fallback = rd._render_from_linear_entry(entry, settings)
    assert native.dtype == fallback.dtype == np.uint8
    assert native.shape == fallback.shape
    assert native.tobytes() == fallback.tobytes()


def test_raw_develop_loader_linear_preview_and_actual_pixels(tmp_path, monkeypatch):
    from core import resource_policy
    from utils import linear_dng

    monkeypatch.setattr(resource_policy, "require_memory", lambda req, **_: max(1, int(req)))
    captured = {}

    class _FakeRaw:
        sizes = SimpleNamespace(width=32, height=24, raw_width=32, raw_height=24, pixel_aspect=1.0, flip=0)
        raw_type, raw_pattern, num_colors = "flat", np.zeros((2, 2), dtype=np.uint8), 3
        camera_whitebalance = [2.0, 1.0, 1.5, 1.0]
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def open_file(self, _p): pass
        def unpack(self): pass
        def postprocess(self, **kw):
            captured.update(kw)
            return np.full((24, 32, 3), 1000, dtype=np.uint16)

    with monkeypatch.context() as mp:
        mp.setattr(image_loader, "RAWPY_AVAILABLE", True)
        mp.setattr(image_loader, "rawpy", SimpleNamespace(RawPy=_FakeRaw, RawType=SimpleNamespace(Flat="flat", Stack="stack")), raising=False)
        raw_file = tmp_path / "sample.raf"
        raw_file.write_bytes(b"0" * 64)
        bgr = image_loader.decode_image(str(raw_file), raw_develop_settings=RawDevelopSettings(
            wb_mode="custom", wb_temp_shift=0.4, highlight_mode="blend", exposure_ev=0.5, auto_bright=True))
    assert bgr is not None and bgr.shape == (24, 32, 3) and bgr.dtype == np.uint16
    assert captured["use_camera_wb"] is False and captured["no_auto_bright"] is False and captured["highlight_mode"] == 2
    assert captured["exp_shift"] == pytest.approx(2.0 ** 0.5, rel=1e-5) and "user_wb" in captured

    # Actual pixels grayscale area
    px = np.arange(53 * 45, dtype=np.uint16).reshape(53, 45)
    for single_axis in (False, True):
        raw_obj = SimpleNamespace(sizes=SimpleNamespace(width=53, height=45, raw_width=53, raw_height=45, pixel_aspect=1, flip=6),
                                  unpack=lambda: None, postprocess=lambda **_: (px[:, :, None] if single_axis else px).copy())
        with monkeypatch.context() as mp:
            mp.setattr(image_loader, 'RAWPY_AVAILABLE', True)
            mp.setattr(image_loader, 'rawpy', SimpleNamespace(), raising=False)
            mp.setattr(rd, 'open_raw_with_dng_fallback', lambda p, *_a, **_kw: nullcontext((raw_obj, p)))
            mono = tmp_path / 'mono.orf'
            mono.write_bytes(b'raw')
            full = image_loader.decode_image(str(mono), raw_develop_settings=RawDevelopSettings())
            crop, origin, full_size = rd.render_raw_develop_region(mono, RawDevelopSettings(), size=(23, 17), position=(1, 0.5))
            assert origin == (22, 18) and full_size == (45, 53)
            np.testing.assert_array_equal(crop, full[18:35, 22:])

    # Linear develop & black level preview
    monkeypatch.setattr(linear_dng, "require_memory", lambda req, **_: max(1, int(req)))
    meta = linear_dng.LinearDNGMetadata(color_matrix=((0.8, -0.1, -0.1), (-0.4, 1.2, 0.2), (-0.1, 0.2, 0.6)), as_shot_neutral=(0.6, 1.0, 0.7))
    lin = np.full((16, 16, 3), 10000, dtype=np.uint16)
    base = linear_dng.develop_linear(lin, meta)
    np.testing.assert_array_equal(base, linear_dng.develop_linear(lin, meta, develop_settings=RawDevelopSettings()))
    assert float(linear_dng.develop_linear(lin, meta, develop_settings=RawDevelopSettings(exposure_ev=1.0)).mean()) > float(base.mean())

    rgb = np.full((16, 24, 3), 2000, dtype=np.uint16)
    for num_colors, exp_black in ((3, 90), (1, 100)):
        r_stub = SimpleNamespace(num_colors=num_colors, rgb_xyz_matrix=np.eye(3), black_level_per_channel=[100, 100, 100, 90],
                               white_level=4095, unpack=lambda: None, postprocess=lambda **_: rgb)
        monkeypatch.setattr(rd, "open_raw_with_dng_fallback", lambda p, _c, **_: nullcontext((r_stub, p)))
        entry = rd._try_extract_rawpy_linear_preview_entry("sensor.orf", RawDevelopSettings(), 64)
        assert entry is not None
        np.testing.assert_allclose(entry.linear_rgb, rgb / (4095 - exp_black), rtol=1e-6)


def test_real_raf_half_size_preview_decode():
    sample = next((e for e in sorted(SAMPLE_RAF_DIR.iterdir()) if e.is_file() and e.suffix.lower() == ".raf"), None) if SAMPLE_RAF_DIR.is_dir() else None
    if sample is None:
        pytest.skip(f"Local RAW sample folder not available: {SAMPLE_RAF_DIR}")
    pytest.importorskip("rawpy")
    p_base = render_raw_develop_preview(str(sample), RawDevelopSettings(), max_side=480)
    assert p_base.dtype == np.uint8 and p_base.ndim == 3 and p_base.shape[2] == 3 and max(p_base.shape[:2]) <= 480
    p_dark = render_raw_develop_preview(str(sample), RawDevelopSettings(exposure_ev=-1.0), max_side=360)
    p_bright = render_raw_develop_preview(str(sample), RawDevelopSettings(exposure_ev=1.0), max_side=360)
    assert float(p_bright.mean()) > float(p_dark.mean()) + 15.0
    p_warm = render_raw_develop_preview(str(sample), RawDevelopSettings(wb_mode="custom", wb_temp_shift=0.6), max_side=360)
    p_cool = render_raw_develop_preview(str(sample), RawDevelopSettings(wb_mode="custom", wb_temp_shift=-0.6), max_side=360)
    assert (float(p_warm[:, :, 2].mean()) / max(1.0, float(p_warm[:, :, 0].mean()))) > (float(p_cool[:, :, 2].mean()) / max(1.0, float(p_cool[:, :, 0].mean()))) * 1.3


@pytest.mark.parametrize("theme", ["light", "dark", "gray"])
def test_raw_develop_dialog_themes_controls_and_apply(qapp, tmp_path, monkeypatch, theme):
    QtCore = pytest.importorskip("PyQt6.QtCore")
    from dialogs.raw_develop import RawDevelopDialog

    fake_raw = tmp_path / "preview.raf"
    fake_raw.write_bytes(b"stub")
    monkeypatch.setattr("dialogs.raw_develop.render_raw_develop_preview", lambda *_a, **_k: np.full((180, 240, 3), (90, 140, 210), dtype=np.uint8))
    store = QtCore.QSettings(str(tmp_path / "dialog.ini"), QtCore.QSettings.Format.IniFormat)
    dlg = RawDevelopDialog(sample_paths=[str(fake_raw)], qsettings=store, theme=theme)
    try:
        dlg.show()
        for _ in range(40):
            qapp.processEvents()
            if dlg._current_pixmap is not None and not dlg._current_pixmap.isNull():
                break
            QtCore.QThread.msleep(15)
        assert dlg._current_pixmap is not None and not dlg._current_pixmap.isNull() and dlg._theme == theme
        assert str(fake_raw) in dlg.combo_sample.toolTip()
        assert not dlg.slider_wb_temp.isEnabled()
        dlg.combo_wb_mode.setCurrentIndex(dlg.combo_wb_mode.findData("custom"))
        assert dlg.slider_wb_temp.isEnabled() and dlg.slider_wb_tint.isEnabled()
        dlg.slider_wb_temp.setValue(45)
        dlg.slider_exposure.setValue(-50)
        dlg.combo_highlight.setCurrentIndex(dlg.combo_highlight.findData("blend"))
        dlg.combo_demosaic.setCurrentIndex(dlg.combo_demosaic.findData("dcb"))
        dlg.combo_output_color.setCurrentIndex(dlg.combo_output_color.findData("adobe"))
        dlg.chk_auto_bright.setChecked(True)
        dlg.btn_reset.click()
        assert dlg.current_settings() == RawDevelopSettings() and not dlg.slider_wb_temp.isEnabled()
        dlg.combo_highlight.setCurrentIndex(dlg.combo_highlight.findData("rebuild"))
        dlg.slider_exposure.setValue(75)
        dlg.btn_apply.click()
        assert dlg.applied_settings is not None and dlg.applied_settings.highlight_mode == "rebuild"
        assert dlg.applied_settings.exposure_ev == pytest.approx(0.75) and load_raw_develop_settings(store).highlight_mode == "rebuild"
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_raw_develop_menu_translations_and_1to1_region_cache(qapp, tmp_path, monkeypatch):
    from core import frame_storage
    from dialogs.raw_develop import RawDevelopDialog
    from locales import trans
    from tests.test_menu_translations import _menu_window
    from ui.menus import setup_menus

    window, called = _menu_window(qapp), []
    window.show_raw_develop_dialog = lambda: called.append(True)
    setup_menus(window)
    try:
        action = window.ui_objs["action_raw_develop"]
        assert action in window.ui_objs["menu_settings"].actions() and action.property("trans_key") == "raw_develop_title"
        action.trigger()
        assert called == [True]
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()

    for code in trans.PACK_ORDER:
        t = trans.translations[code]
        assert all(t.get(k) for k in ("raw_develop_title", "raw_develop_group_dng", "raw_develop_actual_pixels", "raw_develop_jpeg_bypass"))
        assert t["raw_develop_actual_bounds"].format(w=320, h=320, x=5, y=9, width=700, height=900)

    full_img = np.arange(80 * 100 * 3, dtype=np.uint16).reshape(80, 100, 3)
    decode_calls = []
    monkeypatch.setattr(image_loader, "_read_raw", lambda p, settings=None, should_cancel=None, select_pixels=None: (
        decode_calls.append(settings), select_pixels(full_img) if select_pixels is not None else full_img)[1])
    raw_file = tmp_path / "sample.dng"
    raw_file.write_bytes(b"fake-raw")
    rd.clear_raw_develop_region_cache()
    try:
        cfg = RawDevelopSettings()
        p1, org1, sz1 = rd.render_raw_develop_region(str(raw_file), cfg, size=(32, 32), position=(0.0, 0.0))
        p2, org2, sz2 = rd.render_raw_develop_region(str(raw_file), cfg, size=(32, 32), position=(1.0, 1.0))
        assert len(decode_calls) == 1 and (org1, sz1) == ((0, 0), (100, 80)) and (org2, sz2) == ((68, 48), (100, 80))
        np.testing.assert_array_equal(p1, full_img[0:32, 0:32])
        np.testing.assert_array_equal(p2, full_img[48:80, 68:100])
        cfg2 = RawDevelopSettings(exposure_ev=0.5)
        rd.render_raw_develop_region(str(raw_file), cfg2, size=(32, 32), position=(0.5, 0.5))
        assert len(decode_calls) == 2
        dlg = RawDevelopDialog()
        assert not hasattr(dlg, "lbl_jpeg_bypass") and dlg.property("helpTopic") == "raw_preview"
        assert dlg.btn_cancel_preview.text() == trans.t("btn_cancel") and dlg.btn_cancel_preview.text() != "cancel"
        dlg.close()
        dlg.deleteLater()
        assert not rd.has_cached_raw_develop_region(str(raw_file), cfg2)
        scratch = tmp_path / "scratch-dir"
        scratch.mkdir()
        monkeypatch.setattr(frame_storage, "storage_directory", lambda: str(scratch))
        assert rd._raw_temp_parent() == str(scratch)
    finally:
        rd.clear_raw_develop_region_cache()


# ---------------------------------------------------------------------------
# 2. RAW Export EXIF preservation across formats
# ---------------------------------------------------------------------------

def _full_camera_exif(*, endian="<", make="Canon", model="Canon EOS R5", lens="RF100mm F2.8 L MACRO IS USM",
                      iso: int | tuple[int, ...] = 320):
    ex = Image.Exif()
    ex.endian = endian
    ex[271], ex[272], ex[274], ex[256], ex[306] = make, model, 6, 8192, "2026:10:20 09:15:00"
    ex[0x8769] = {
        0x829A: TiffImagePlugin.IFDRational(1, 200), 0x829D: TiffImagePlugin.IFDRational(28, 10),
        0x8827: iso, 0x9003: "2026:10:20 09:15:00", 0x920A: TiffImagePlugin.IFDRational(100, 1),
        0xA434: lens, 0x927C: b"VENDOR_MAKERNOTE" + b"\x00" * 64,
    }
    ex[0x8825] = {1: "N", 2: (35.0, 40.0, 12.0), 3: "E", 4: (139.0, 45.0, 5.0)}
    return ex


def _assert_exported_exif(tmp_path, raw_exif_bytes: bytes, *, expected_make: str, expected_model: str, expected_lens: str):
    assert raw_exif_bytes
    for ext, img in ((".jpg", np.full((24, 32, 3), 120, dtype=np.uint8)), (".tif", np.full((24, 32, 3), 24000, dtype=np.uint16))):
        out = tmp_path / f"fused_{expected_model.replace(' ', '_')}{ext}"
        assert image_utils.imwrite_auto(str(out), img, image_utils.get_imwrite_params(ext), exif=raw_exif_bytes) and out.is_file()
        with Image.open(out) as written:
            got = written.getexif()
            assert (got.get(271), got.get(272), got.get(274)) == (expected_make, expected_model, 1)
            sub = got.get_ifd(0x8769)
            iso_val = sub.get(0x8827)
            assert sub.get(0xA434) == expected_lens and float(sub.get(0x829D)) == pytest.approx(2.8, abs=0.05)
            assert float(sub.get(0x920A)) == pytest.approx(100.0, abs=0.5) and int(iso_val[0] if isinstance(iso_val, tuple) else iso_val) == 320
            assert 0x927C not in sub and got.get_ifd(0x8825).get(3) == "E"


@pytest.mark.parametrize("ext,endian,magic,make,model,lens", [
    (".dng", "<", b"II*\x00", "Leica", "SL2-S", "APO-Macro-Elmarit-R 100mm"),
    (".cr2", "<", b"II*\x00", "Canon", "Canon EOS 5D Mark IV", "EF100mm f/2.8L Macro IS USM"),
    (".nef", ">", b"MM\x00*", "NIKON CORPORATION", "NIKON Z 8", "NIKKOR Z MC 105mm f/2.8 VR S"),
    (".arw", "<", b"II*\x00", "SONY", "ILCE-7RM5", "FE 90mm F2.8 Macro G OSS"),
    (".orf", "<", b"IIRO", "OM Digital Solutions", "OM-1", "OM 90mm F3.5"),
])
def test_tiff_raw_formats_preserve_exif_on_jpeg_and_tiff_export(tmp_path, ext, endian, magic, make, model, lens):
    raw_bytes = bytearray(_full_camera_exif(endian=endian, make=make, model=model, lens=lens, iso=(320, 0) if ext == ".nef" else 320).tobytes()[6:])
    raw_bytes[:4] = magic
    p = tmp_path / f"frame{ext}"
    p.write_bytes(bytes(raw_bytes) + b"\x00" * 128)
    _assert_exported_exif(tmp_path, image_loader._read_exif_bytes(str(p)), expected_make=make, expected_model=model, expected_lens=lens)


def test_cr3_raf_rw2_bigtiff_dng_and_bounded_exif_guards(tmp_path, monkeypatch):
    import tifffile
    from utils import raw_exif

    # CR3 without reading 4 MiB mdat
    box = lambda kind, payload: struct.pack(">I4s", len(payload) + 8, kind) + payload  # noqa: E731
    cmt1, cmt2, cmt4 = Image.Exif(), Image.Exif(), Image.Exif()
    cmt1.endian = cmt2.endian = cmt4.endian = "<"
    cmt1[271], cmt1[272], cmt1[274], cmt1[306] = "Canon", "Canon EOS R5", 6, "2026:10:20 09:15:00"
    cmt2[0x829A], cmt2[0x829D], cmt2[0x8827] = TiffImagePlugin.IFDRational(1, 200), TiffImagePlugin.IFDRational(28, 10), 320
    cmt2[0x9003], cmt2[0x920A], cmt2[0xA434] = "2026:10:20 09:15:00", TiffImagePlugin.IFDRational(100, 1), "RF100mm F2.8 L MACRO IS USM"
    cmt4[1], cmt4[2], cmt4[3], cmt4[4] = "N", (35.0, 40.0, 12.0), "E", (139.0, 45.0, 5.0)
    uuid_p = bytes.fromhex("85c0b687820f11e08111f4ce462b6a48") + box(b"CMT1", cmt1.tobytes()[6:]) + box(b"CMT2", cmt2.tobytes()[6:]) + box(b"CMT4", cmt4.tobytes()[6:])
    cr3_p = tmp_path / "macro.cr3"
    cr3_p.write_bytes(box(b"ftyp", b"crx \x00\x00\x00\x01crx isom") + box(b"moov", box(b"uuid", uuid_p)) + box(b"mdat", b"\x00" * 4 * 1024 * 1024))
    bytes_read, real_open = [], builtins.open
    orig_open = getattr(raw_exif, "open", builtins.open)

    class TrackedFile:
        def __init__(self, s): self._s = s
        def __enter__(self): return self
        def __exit__(self, *a): return self._s.__exit__(*a)
        def read(self, sz=-1):
            d = self._s.read(sz)
            bytes_read.append(len(d))
            return d
        def __getattr__(self, n): return getattr(self._s, n)

    raw_exif.open = lambda *a, **k: TrackedFile(real_open(*a, **k))
    try:
        cr3_ex = image_loader._read_exif_bytes(str(cr3_p))
    finally:
        if orig_open is builtins.open:
            delattr(raw_exif, "open")
        else:
            raw_exif.open = orig_open
    assert sum(bytes_read) < 256 * 1024
    _assert_exported_exif(tmp_path, cr3_ex, expected_make="Canon", expected_model="Canon EOS R5", expected_lens="RF100mm F2.8 L MACRO IS USM")

    # RAF embedded JPEG + header fallback
    raf_ex = _full_camera_exif(make="FUJIFILM", model="GFX100 II", lens="GF120mmF4 R LM OIS WR Macro")
    jpg_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (40, 80, 120)).save(jpg_buf, format="JPEG", exif=raf_ex.tobytes())
    hdr = bytearray(92)
    hdr[:16], hdr[28:60] = b"FUJIFILMCCD-RAW ", b"GFX100 II".ljust(32, b"\x00")
    hdr[84:88], hdr[88:92] = struct.pack(">I", 92), struct.pack(">I", len(jpg_buf.getvalue()))
    raf_p = tmp_path / "stack_01.raf"
    raf_p.write_bytes(bytes(hdr) + jpg_buf.getvalue() + b"\x00" * 4 * 1024 * 1024)
    _assert_exported_exif(tmp_path, image_loader._read_exif_bytes(str(raf_p)), expected_make="FUJIFILM", expected_model="GFX100 II", expected_lens="GF120mmF4 R LM OIS WR Macro")
    hdr[28:60], hdr[84:92] = b"X-T5".ljust(32, b"\x00"), b"\x00" * 8
    fb_p = tmp_path / "header_only.raf"
    fb_p.write_bytes(bytes(hdr) + b"\x00" * 64)
    fb = Image.Exif()
    fb.load(image_loader._read_exif_bytes(str(fb_p)))
    assert (fb[271], fb[272]) == ("FUJIFILM", "X-T5")

    # RW2 tag 0x002E
    rw2_ex = _full_camera_exif(make="Panasonic", model="DC-G9M2", lens="LEICA DG MACRO-ELMARIT 45/F2.8")
    j2 = io.BytesIO()
    Image.new("RGB", (16, 16), (50, 90, 130)).save(j2, format="JPEG", exif=rw2_ex.tobytes())
    jpeg = j2.getvalue() + b"\x00" * (2 * 1024 * 1024)
    mk, md = b"Panasonic\x00", b"DC-G9M2\x00"
    d0 = 8 + 2 + 3 * 12 + 4
    rw2_data = (b"IIU\x00" + struct.pack("<IH", 8, 3) + struct.pack("<HHII", 0x002E, 7, len(jpeg), d0 + len(mk) + len(md))
                + struct.pack("<HHII", 271, 2, len(mk), d0) + struct.pack("<HHII", 272, 2, len(md), d0 + len(mk)) + struct.pack("<I", 0) + mk + md + jpeg)
    rw2_p = tmp_path / "macro.rw2"
    rw2_p.write_bytes(rw2_data)
    scan_off, spans = rw2_data.index(b"\xff\xda", struct.unpack_from("<I", rw2_data, 18)[0]), []

    class TrackedBytes(io.BytesIO):
        def read(self, sz=-1):
            s = self.tell()
            r = super().read(sz)
            spans.append((s, self.tell()))
            return r

    with monkeypatch.context() as reader:
        reader.setattr(image_loader, "open", lambda *_: TrackedBytes(rw2_data), raising=False)
        rw2_bytes = image_loader._read_exif_bytes(str(rw2_p))
    assert sum(e - s for s, e in spans) < 4096 and all(e <= scan_off + 2 for _, e in spans)
    _assert_exported_exif(tmp_path, rw2_bytes, expected_make="Panasonic", expected_model="DC-G9M2", expected_lens="LEICA DG MACRO-ELMARIT 45/F2.8")

    # BigTIFF DNG + UniqueCameraModel
    big_p = tmp_path / "big.dng"
    tifffile.imwrite(big_p, np.zeros((16, 16, 3), dtype=np.uint16), bigtiff=True, metadata=None,
                     extratags=[(271, "s", 0, "Hasselblad", False), (50706, "B", 4, (1, 4, 0, 0), False), (50708, "s", 0, "X2D 100C", False)])
    big_ex = Image.Exif()
    big_ex.load(image_loader._read_exif_bytes(str(big_p)))
    assert (big_ex[271], big_ex[272]) == ("Hasselblad", "X2D 100C")

    # Resilient sanitization & _BoundedReader
    src = Image.Exif()
    src.endian, src[271], src[272] = "<", "SONY", "ILCE-7RM5"
    src[0x8769] = {0x829D: TiffImagePlugin.IFDRational(28, 10), 0x920A: TiffImagePlugin.IFDRational(90, 1),
                   0xA432: (TiffImagePlugin.IFDRational(90, 1), TiffImagePlugin.IFDRational(90, 1),
                            TiffImagePlugin.IFDRational(0, 0), TiffImagePlugin.IFDRational(0, 0)),
                   0xA434: "FE 90mm F2.8 Macro G OSS", 0xFFFE: object()}
    parsed = Image.Exif()
    parsed.load(raw_exif.sanitize_exif_resilient(src))
    assert (parsed[271], parsed[272], parsed.get_ifd(0x8769)[0xA434]) == ("SONY", "ILCE-7RM5", "FE 90mm F2.8 Macro G OSS")

    big_tag = Image.Exif()
    big_tag.endian, big_tag[270], big_tag[271], big_tag[272] = "<", "A" * 2048, "Canon", "Canon EOS R5"
    tb = big_tag.tobytes()[6:]
    reads = []

    class TBytes(io.BytesIO):
        def read(self, sz=-1):
            reads.append(sz)
            return super().read(sz)

    target = Image.Exif()
    target.endian = "<"
    with pytest.raises(raw_exif._ExifReadLimit) as caught:
        target.load_from_fp(raw_exif._BoundedReader(TBytes(tb), limit=256), struct.unpack("<I", tb[4:8])[0])
    assert caught.value.size > 256 and sum(s for s in reads if s > 0) <= 256 and 272 not in target


@pytest.mark.parametrize("preview_length", [0, 1, 3, 4, 5, 6, 11, 20])
def test_exif_jpeg_marker_reads_stop_at_declared_preview_boundary(preview_length):
    from utils.raw_exif import extract_jpeg_app1_exif
    app1 = _full_camera_exif().tobytes()
    jpeg = b"\xff\xd8\xff\xe1" + struct.pack(">H", len(app1) + 2) + app1

    class PreviewFile(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 32 + preview_length - self.tell()
            return super().read(size)

    assert extract_jpeg_app1_exif(PreviewFile(b"\x00" * 32 + jpeg), start_offset=32, max_length=preview_length) == b""


# ---------------------------------------------------------------------------
# 3. Native AHD demosaic parity & gates
# ---------------------------------------------------------------------------

def _native_ctx():
    rawpy = pytest.importorskip("rawpy")
    tifffile = pytest.importorskip("tifffile")
    from core import raw_native_demosaic as rnd
    from core._native import load_native
    nat = load_native()
    kern = getattr(nat, "bayer_ahd_linear_u16", None) if nat is not None else None
    return rawpy, tifffile, rnd, nat, kern


def _require_native_kernel():
    rawpy, tifffile, rnd, nat, kern = _native_ctx()
    if kern is None or not rnd.supported_platform(rawpy) or rnd.cube_root_table() is None or rnd._load_libraw_capi(rawpy) is None:
        pytest.skip("native AHD kernel, a tested LibRaw, its C API or the C runtime powf is unavailable")
    return rawpy, tifffile, rnd, nat, kern


LAYOUTS = {"RGGB": (0, 1, 1, 2), "GRBG": (1, 0, 2, 1), "GBRG": (1, 2, 0, 1), "BGGR": (2, 1, 1, 0)}


def _mosaic_scene(h, w, seed, *, black, white=16383):
    rng = np.random.default_rng(seed)
    m = rng.integers(0, white + 1, size=(h, w), dtype=np.int64)
    yy, xx = np.indices((h, w))
    m[:h // 3] = ((yy * 37 + xx * 53) % (white + 1))[:h // 3]
    m[h // 3:h // 3 + 6, :w // 2:2] = white
    m[h // 2:h // 2 + 5, w // 3:w // 3 + 9] = 0
    for _ in range(max(4, h * w // 400)):
        m[rng.integers(0, h), rng.integers(0, w)] = white
    return np.clip(m + max(black), 1, 65535).astype(np.uint16)


def _write_native_dng(tifffile, path, mosaic, *, layout="RGGB", black=(64, 64, 64, 64), orientation=1, white=16383):
    rat = lambda vals, d=10000: tuple(int(p) for v in vals for p in (round(v * d), d))  # noqa: E731
    mat = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tifffile.imwrite(path, mosaic, photometric=32803, compression=None, subfiletype=0, metadata=None, extratags=[
        (271, "s", 0, "Example", False), (272, "s", 0, "Example Camera", False), (274, "H", 1, orientation, False),
        (33421, "H", 2, (2, 2), False), (33422, "B", 4, LAYOUTS[layout], False),
        (50706, "B", 4, (1, 4, 0, 0), False), (50707, "B", 4, (1, 1, 0, 0), False), (50708, "s", 0, "Example Camera", False),
        (50713, "H", 2, (2, 2), False), (50714, "H", 4, tuple(black), False), (50717, "H", 1, white, False),
        (50721, "2i", 9, rat(mat), False), (50728, "2I", 3, rat((0.6, 1.0, 0.7)), False), (50778, "H", 1, 21, False),
    ])
    return path


def _assert_libraw_parity(rawpy, rnd, nat, kern, path, threads=(1, 3), balance=None):
    lk = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)
    if balance is not None:
        lk = balanced_linear_kwargs(lk, balance, rawpy_module=rawpy)
    with rawpy.imread(str(path)) as raw:
        color, black = rnd._bayer_layout(raw)
        cam, _ = rnd.libraw_probe(path, rawpy)
        flip, mosaic = int(raw.sizes.flip), raw.raw_image_visible
        h, w = mosaic.shape
        scaling = {} if balance is None else {"scale": rnd._mosaic_scale(raw, color, balance)}
        results = []
        for scalar in (False, True):
            nat.set_force_scalar(scalar)
            try:
                for cnt in threads:
                    out = np.empty((w, h, 3) if flip & 4 else (h, w, 3), np.uint16)
                    results.append((out, kern(mosaic, color, black, cam, rnd.cube_root_table(), flip, out, cnt, **scaling)))
            finally:
                nat.set_force_scalar(False)
        ref = raw.postprocess(**lk)
    for out, saw_zero in results:
        assert not saw_zero and out.shape == ref.shape and int(np.any(out != ref, axis=-1).sum()) == 0


def test_native_demosaic_kernel_engages_and_qualifies():
    rawpy, _, rnd, _, kern = _native_ctx()
    if rnd.supported_platform(rawpy) and sys.platform in ("linux", "win32"):
        assert kern is not None and rnd.cube_root_table() is not None and rnd._load_libraw_capi(rawpy) is not None
    lk = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)
    assert rnd._linear_ahd_kwargs(lk, rawpy)
    assert rnd._linear_ahd_kwargs(build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic="ahd"), rawpy_module=rawpy), rawpy)
    assert not rnd._linear_ahd_kwargs(build_linear_rawpy_postprocess_kwargs(None, half_size=True, rawpy_module=rawpy), rawpy)
    assert not rnd._linear_ahd_kwargs(dict(lk, median_filter_passes=1), rawpy)
    for change in (dict(demosaic="ppg"), dict(demosaic="dcb"), dict(highlight_mode="blend")):
        assert not rnd._linear_ahd_kwargs(build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(**change), rawpy_module=rawpy), rawpy)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("orientation", (1, 3, 6, 8))
def test_native_demosaic_layout_and_orientation_matches_libraw(tmp_path, layout, orientation):
    rawpy, tifffile, rnd, nat, kern = _require_native_kernel()
    p = _write_native_dng(tifffile, tmp_path / "frame.dng", _mosaic_scene(46, 62, 1 + orientation, black=(70, 64, 66, 80)),
                          layout=layout, black=(70, 64, 66, 80), orientation=orientation)
    _assert_libraw_parity(rawpy, rnd, nat, kern, p)
    if rnd.supports_balance(rawpy):
        _assert_libraw_parity(rawpy, rnd, nat, kern, p, balance=np.array((1.0, 0.6, 0.6 / 0.7)))


@pytest.mark.parametrize("neutral", [(0.6, 1.0, 0.7), (0.45, 1.0, 0.55), (0.9, 1.0, 0.31)])
def test_native_demosaic_scales_samples_like_libraw(tmp_path, neutral):
    rawpy, tifffile, rnd, _, _ = _native_ctx()
    if tuple(rawpy.libraw_version[:2]) not in rnd.BALANCED_LIBRAW_VERSIONS:
        pytest.skip("LibRaw does not scale in single precision")
    plain = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)
    balance = linear_demosaic_balance(neutral, plain, rawpy_module=rawpy)
    # An odd width lets every colour see every sensor code.
    mosaic = (np.arange(256 * 257) % 16319 + 65).reshape(256, 257).astype(np.uint16)
    path = _write_native_dng(tifffile, tmp_path / "ramp.dng", mosaic)
    with rawpy.imread(str(path)) as raw:
        color, black = rnd._bayer_layout(raw)
        scale = rnd._mosaic_scale(raw, color, balance)
        developed = raw.postprocess(**balanced_linear_kwargs(plain, balance, rawpy_module=rawpy))
    y, x = np.indices(mosaic.shape)
    sites = color[y % 2, x % 2]
    expected = np.minimum((mosaic - black[y % 2, x % 2]).astype(np.float32) * scale[y % 2, x % 2], 65535).astype(np.uint16)
    np.testing.assert_array_equal(np.take_along_axis(developed, sites[..., None].astype(np.intp), axis=2)[..., 0], expected)


@pytest.mark.parametrize("machine, version, expected", [
    ("x86_64", (0, 22, 2), True), ("AMD64", (0, 22, 0), True), ("x86_64", (0, 21, 4), False),
    ("arm64", (0, 22, 2), False), ("aarch64", (0, 22, 2), False),
])
def test_native_demosaic_balances_only_where_every_frame_matches(monkeypatch, machine, version, expected):
    from core import raw_native_demosaic as rnd
    monkeypatch.setattr(rnd.platform, "machine", lambda: machine)
    assert rnd.supports_balance(SimpleNamespace(libraw_version=version)) is expected


def test_native_library_without_scaling_is_asked_only_once(tmp_path, monkeypatch):
    rawpy, tifffile, rnd, _, _ = _require_native_kernel()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    monkeypatch.setattr(rnd, "supports_balance", lambda _rawpy: True)
    refused = []

    def older_kernel(raw, color, black, rgb_cam, cube_root, flip, out, num_threads):
        raise AssertionError("called without a scale")

    def kernel(*args, **kwargs):
        refused.append(1)
        return older_kernel(*args, **kwargs)

    monkeypatch.setattr(rnd, "_native_kernel", lambda: kernel)
    plain = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)
    balance = linear_demosaic_balance((0.6, 1.0, 0.7), plain, rawpy_module=rawpy)
    path = _write_native_dng(tifffile, tmp_path / "a.nef", _mosaic_scene(40, 56, 1, black=(64,) * 4))
    rnd.reset_verdicts()
    try:
        for _ in range(2):
            with rawpy.imread(str(path)) as raw:
                assert rnd.develop_linear_ahd(raw, path, plain, lambda: "libraw", camera=("Example", "Camera"), is_dng=False,
                                              rawpy_module=rawpy, admit_check=lambda n: n, balance=balance) == "libraw"
        assert len(refused) == 1
    finally:
        rnd.reset_verdicts()


def test_native_demosaic_verifies_balanced_develops_on_their_own(tmp_path, monkeypatch):
    rawpy, tifffile, rnd, _, _ = _require_native_kernel()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    plain = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)
    balance = linear_demosaic_balance((0.6, 1.0, 0.7), plain, rawpy_module=rawpy)
    path = _write_native_dng(tifffile, tmp_path / "a.nef", _mosaic_scene(40, 56, 1, black=(64,) * 4))

    def develop(balance, kwargs):
        calls = []
        with rawpy.imread(str(path)) as raw:
            out = rnd.develop_linear_ahd(raw, path, plain, lambda: (calls.append(1), raw.postprocess(**kwargs))[1],
                                         camera=("Example", "Camera"), is_dng=False, rawpy_module=rawpy,
                                         admit_check=lambda n: n, balance=balance)
        return out, len(calls)

    balanced = balanced_linear_kwargs(plain, balance, rawpy_module=rawpy)
    rnd.reset_verdicts()
    try:
        assert develop(None, plain)[1] == 1 and develop(None, plain)[1] == 0
        first, calls = develop(balance, balanced)
        assert calls == 1
        second, calls = develop(balance, balanced)
        np.testing.assert_array_equal(first, second)
        if rnd.supports_balance(rawpy):
            assert calls == 0 and list(rnd._verdicts.values()) == [True, True]
        else:
            assert calls == 1 and list(rnd._verdicts.values()) == [True]
    finally:
        rnd.reset_verdicts()


@pytest.mark.parametrize("shape", [(22, 22), (23, 29), (37, 22), (61, 47), (22, 1031), (1030, 23)])
def test_native_demosaic_sizes_full_range_zero_cbrt_and_padded(tmp_path, shape):
    rawpy, tifffile, rnd, nat, kern = _require_native_kernel()
    _assert_libraw_parity(rawpy, rnd, nat, kern, _write_native_dng(
        tifffile, tmp_path / "frame.dng", _mosaic_scene(*shape, seed=sum(shape), black=(64,) * 4), layout="GBRG"))

    if shape == (22, 22):
        _assert_libraw_parity(rawpy, rnd, nat, kern, _write_native_dng(
            tifffile, tmp_path / "full.dng", _mosaic_scene(90, 120, 7, black=(0, 3, 1, 2), white=65535),
            black=(0, 3, 1, 2), white=65535))
        zm = _mosaic_scene(40, 40, 3, black=(64,) * 4)
        zm[20, 21] = 0
        zp = _write_native_dng(tifffile, tmp_path / "z.dng", zm)
        with rawpy.imread(str(zp)) as raw:
            c, b = rnd._bayer_layout(raw)
            cam, _ = rnd.libraw_probe(zp, rawpy)
            assert kern(raw.raw_image_visible, c, b, cam, rnd.cube_root_table(), int(raw.sizes.flip), np.empty((40, 40, 3), np.uint16), 1)
            padded = np.zeros((40, 44, 3), np.uint16)[:, :40]
            with pytest.raises(TypeError):
                kern(raw.raw_image_visible, c, b, cam, rnd.cube_root_table(), int(raw.sizes.flip), padded, 1)

        table = rnd.cube_root_table()
        t = np.arange(65536, dtype=np.float32) / np.float32(65535.0)
        below = t <= np.float32(0.008856)
        assert table.dtype == np.float32 and table.shape == (65536,) and table[-1] == np.float32(1.0)
        np.testing.assert_array_equal(table[below], (t * np.float32(7.787) + np.float32(16.0) / np.float32(116.0))[below])
        np.testing.assert_allclose(table[~below], np.cbrt(t[~below].astype(np.float64)), rtol=2e-7)


def test_native_demosaic_verdict_gates_and_decode_threads(tmp_path, monkeypatch):
    from threadpoolctl import ThreadpoolController
    from core.raw_proxy import raw_decode_openmp_scope, rawpy_openmp_threads

    rawpy, tifffile, rnd, _, _ = _require_native_kernel()
    lk = build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)

    def dev(p, *, admit=lambda n: n, cam=("Example", "Camera")):
        with rawpy.imread(str(p)) as raw:
            calls = []
            out = rnd.develop_linear_ahd(raw, p, lk, lambda: (calls.append(1), raw.postprocess(**lk))[1],
                                         camera=cam, is_dng=False, rawpy_module=rawpy, admit_check=admit)
        return out, calls

    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    rnd.reset_verdicts()
    try:
        a = _write_native_dng(tifffile, tmp_path / "a.nef", _mosaic_scene(40, 56, 1, black=(64,) * 4))
        b = _write_native_dng(tifffile, tmp_path / "b.nef", _mosaic_scene(40, 56, 2, black=(64,) * 4))
        _, c1 = dev(a)
        o2, c2 = dev(b)
        assert c1 == [1] and c2 == [] and list(rnd._verdicts.values()) == [True]
        with rawpy.imread(str(b)) as raw:
            np.testing.assert_array_equal(o2, raw.postprocess(**lk))

        # Zero sample frame fallback
        zm = _mosaic_scene(40, 56, 2, black=(64,) * 4)
        zm[10, 10] = 0
        assert dev(_write_native_dng(tifffile, tmp_path / "bz.nef", zm))[1] == [1]
        real_k = rnd._native_kernel()
        ran = []
        with monkeypatch.context() as mp:
            mp.setattr(rnd, "_native_kernel", lambda: (lambda *args: (ran.append(1), real_k(*args))[1]))
            zm[30, 31] = 0
            assert dev(_write_native_dng(tifffile, tmp_path / "cz.nef", zm))[1] == [1] and ran == []
            assert dev(_write_native_dng(tifffile, tmp_path / "dz.nef", _mosaic_scene(40, 56, 3, black=(64,) * 4)))[1] == [] and ran == [1]

        # Mismatch & concurrent override
        rnd.reset_verdicts()
        key = ("Example", "Camera", ".nef", 40, 56)

        def corrupted(mosaic, color, black, cam, table, flip, out, threads):
            sz = real_k(mosaic, color, black, cam, table, flip, out, threads)
            out[5, 5, 0] ^= 1
            rnd._verdicts[key] = True
            return sz

        with monkeypatch.context() as mp:
            mp.setattr(rnd, "_native_kernel", lambda: corrupted)
            o1, c1 = dev(a)
            assert rnd._verdicts == {key: False} and c1 == [1]
            _, c2 = dev(b)
            assert c2 == [1]
            with rawpy.imread(str(a)) as raw:
                np.testing.assert_array_equal(o1, raw.postprocess(**lk))

        # Memory refusal & unidentified camera
        from core.resource_policy import ResourceLimitError
        rnd.reset_verdicts()
        asked = []
        assert dev(a, admit=lambda n: (asked.append(n), (_ for _ in ()).throw(ResourceLimitError("no room"))))[1] == [1]
        assert asked == [40 * 56 * 3 * 2] and rnd._verdicts == {}
        for cam in (("OpenFocus", "Linear RAW"), ("", "Camera"), ("Example", " ")):
            assert dev(a, cam=cam)[1] == [1] and rnd._verdicts == {}

        # Env opt-out only; DNG name/flag qualify now (first-frame verdict guards parity)
        for setting in ("env", "dng_name", "dng_flag"):
            with monkeypatch.context() as mp:
                if setting == "env":
                    mp.setenv("OPENFOCUS_NATIVE_AHD", "0")
                gp = _write_native_dng(tifffile, tmp_path / ("g.dng" if setting == "dng_name" else "g.nef"),
                                       _mosaic_scene(40, 56, 1, black=(64,) * 4))
                with rawpy.imread(str(gp)) as raw:
                    plan = rnd._plan_native(raw, gp, lk, is_dng=(setting == "dng_flag"), rawpy_module=rawpy)
                    assert plan is None if setting == "env" else plan
        with rawpy.imread(str(a)) as raw:
            assert rnd._plan_native(raw, a, lk, is_dng=False, rawpy_module=rawpy)
            raw.postprocess(**lk)
            assert rnd._plan_native(raw, a, lk, is_dng=False, rawpy_module=rawpy) is None
    finally:
        rnd.reset_verdicts()

    with rawpy_openmp_threads(3):
        assert rnd.decode_threads() == 3
    with raw_decode_openmp_scope(10 ** 6):
        assert rnd.decode_threads() == 1
    if rnd._libraw_openmp_threads() > 1 or (os.cpu_count() or 1) > 1:
        with ThreadpoolController().select(user_api="openmp").limit(limits=2):
            assert rnd.decode_threads() == (2 if rnd._omp_max_threads is not None else 1)
    assert rnd.decode_threads() >= 1


@pytest.mark.parametrize("bgr", [False, True])
def test_undo_linear_balance_native_parity(monkeypatch, bgr):
    from core import _native
    mod = _native.load_native()
    kern = getattr(mod, "of_raw_undo_linear_balance_u16", None) if mod is not None else None
    if kern is None:
        pytest.skip("Native undo linear balance kernel not built")
    rng = np.random.default_rng(2026)
    rgb = rng.integers(0, 65536, size=(37, 53, 3), dtype=np.uint16)
    rgb[0, :] = 0
    rgb[1, 1] = (0, 0, 0)
    rgb[2, 2] = (65535, 65535, 65535)
    rgb[3:9, 4:10] = rng.choice(
        np.array([0, 1, 32768, 65535], dtype=np.uint16), size=(6, 6, 3))
    balance = (0.6, 1.0, 0.7)
    work = rgb.copy()
    native = rd.undo_linear_balance(work, balance, bgr=bgr)
    assert work is native
    readonly = rgb.copy()
    readonly.flags.writeable = False
    native_out = rd.undo_linear_balance(readonly, balance, bgr=bgr)
    monkeypatch.setattr(_native, "load_native", lambda: None)
    fallback = rd.undo_linear_balance(rgb.copy(), balance, bgr=bgr)
    assert native.dtype == native_out.dtype == fallback.dtype == np.uint16
    assert native.shape == native_out.shape == fallback.shape == rgb.shape
    for got in (native, native_out):
        assert int(np.abs(got.astype(np.int32) - fallback.astype(np.int32)).max()) <= 1
    zero_mask = rgb == 0
    if bgr:
        zero_mask = zero_mask[..., ::-1]
    assert np.all(native[zero_mask] == 0) and np.all(native_out[zero_mask] == 0)
