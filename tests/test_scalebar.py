"""Scale-bar tests: metadata detection, nice-length rounding, drawing."""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
PIL = pytest.importorskip("PIL")


def _make_tiff(path, desc=None, xres=None, resunit=None, arr=None):
    from PIL import Image
    arr = arr if arr is not None else np.zeros((200, 300, 3), np.uint8)
    tiffinfo = {}
    if desc is not None:
        tiffinfo[270] = desc.encode() if isinstance(desc, str) else desc
    if xres is not None:
        tiffinfo[282] = xres
    if resunit is not None:
        tiffinfo[296] = resunit
    Image.fromarray(arr).save(path, format="TIFF", **({"tiffinfo": tiffinfo} if tiffinfo else {}))


class TestDetection:
    @pytest.mark.parametrize("unit", [None, "", "pixel", "unknown"])
    def test_imagej_requires_explicit_physical_unit(self, unit):
        from utils.scalebar import _calibration_from_tags
        desc = "ImageJ=1.11a\n" + ("unit=" + unit if unit is not None else "")
        assert _calibration_from_tags(desc, 2000, 1) is None
        assert _calibration_from_tags(desc, 2000, 3) == 5

    @pytest.mark.parametrize("unit,expected", [("micron", .0005), ("µm", .0005), ("nm", None)])
    def test_imagej_explicit_unit(self, unit, expected):
        from utils.scalebar import _calibration_from_tags
        assert _calibration_from_tags("ImageJ=1.11a\nunit=" + unit, 2000, 1) == expected

    @pytest.mark.parametrize("suffix", [".tif", ".dng"])
    def test_unscaled_imagej_file_is_uncalibrated(self, tmp_path, suffix):
        import tifffile
        from utils.scalebar import detect_px_size_um
        path = tmp_path / ("uncalibrated" + suffix)
        tifffile.imwrite(path, np.zeros((16, 16), np.uint16), imagej=True)
        assert detect_px_size_um(str(path)) is None


    def test_centimeter_unit(self, tmp_path):
        from utils.scalebar import detect_px_size_um
        p = str(tmp_path / "cm.tif")
        _make_tiff(p, xres=(2000, 1), resunit=3)
        assert detect_px_size_um(p) == pytest.approx(5.0)

    def test_uncalibrated(self, tmp_path):
        from utils.scalebar import detect_px_size_um
        p = str(tmp_path / "plain.tif")
        _make_tiff(p)
        assert detect_px_size_um(p) is None

    def test_non_tiff(self, tmp_path):
        from utils.scalebar import detect_px_size_um
        p = str(tmp_path / "x.png")
        cv2.imwrite(p, np.zeros((10, 10, 3), np.uint8))
        assert detect_px_size_um(p) is None

    def test_linear_dng_centimeter_resolution(self, tmp_path):
        """PIL rejects LinearRaw DNG payloads; tags must still be readable."""
        import tifffile
        from utils.scalebar import detect_px_size_um
        p = str(tmp_path / "calibrated.dng")
        tifffile.imwrite(p, np.zeros((16, 16, 3), np.uint16), photometric=34892,
                         planarconfig="contig", resolution=(20000, 20000),
                         resolutionunit=3)
        assert detect_px_size_um(p) == pytest.approx(0.5)

    def test_dng_imagej_description(self, tmp_path):
        import tifffile
        from utils.scalebar import detect_px_size_um
        p = str(tmp_path / "imagej.dng")
        tifffile.imwrite(p, np.zeros((16, 16, 3), np.uint16), photometric=34892,
                         planarconfig="contig", resolution=(2, 2),
                         resolutionunit=2,
                         description="ImageJ=1.53c\nunit=micron\n")
        assert detect_px_size_um(p) == pytest.approx(0.5)


class TestNiceLength:
    def test_rounding(self):
        from utils.scalebar import nice_bar_um
        assert nice_bar_um(12) == 10
        assert nice_bar_um(37) == 50
        assert nice_bar_um(8) == 10
        assert nice_bar_um(120) == 100
        assert nice_bar_um(0.0) == 1.0

    def test_format(self):
        from utils.scalebar import format_length
        assert format_length(50) == "50 µm"
        assert format_length(1500) == "1.5 mm"
        assert format_length(0.4) == "400 nm"


class TestDrawing:

    def test_passthrough_without_calibration(self):
        from utils.scalebar import draw_scale_bar, burn
        img = np.zeros((50, 50, 3), np.uint8)
        assert draw_scale_bar(img, 0) is img
        assert burn(img, None) is img
        assert burn(img, {"px_um": 0, "position": "x", "color": "y"}) is img

    def test_all_positions_and_colors(self):
        from utils.scalebar import draw_scale_bar
        img = np.full((800, 800, 3), 255, np.uint8)  # white → auto black
        for pos in ("bottom-right", "bottom-left", "top-right", "top-left"):
            for col in ("auto", "white", "black"):
                out = draw_scale_bar(img, 0.5, pos, col)
                assert out.shape == img.shape
                # something drawn in the matching quadrant
                q = {
                    "bottom-right": out[500:, 500:],
                    "bottom-left": out[500:, :300],
                    "top-right": out[:300, 500:],
                    "top-left": out[:300, :300],
                }[pos]
                assert q.min() < 128  # dark pixels on white canvas

    def test_label_contains_length(self):
        # font path: Windows has Arial, so µm renders; fallback 'um' also fine
        from utils.scalebar import draw_scale_bar, format_length, nice_bar_um
        img = np.zeros((1000, 1000, 3), np.uint8)
        out = draw_scale_bar(img, 0.1, "bottom-right", "white")
        assert out[-100:, -300:].max() > 200


@pytest.mark.parametrize("shape", [(16, 16), (8, 200), (5, 520), (220, 20)])
def test_tiny_or_extreme_frames_do_not_crash(shape):
    """The tight-frame fallback pushed bar_y1 past bar_y2, so PIL rejected
    the rectangle and every small export failed with ValueError."""
    from utils.scalebar import burn

    img = np.full(shape + (3,), 128, np.uint8)
    out = burn(img, {"px_um": 0.5, "position": "bottom-right", "color": "auto"})
    assert out.shape == img.shape and out.dtype == np.uint8


def test_strict_burn_refuses_too_small_canvas_and_keeps_preview_passthrough():
    from locales import trans
    from utils.scalebar import burn

    image = np.zeros((16, 16, 3), np.uint16)
    cfg = {'px_um': .5, 'position': 'bottom-right', 'color': 'white'}
    assert burn(image, cfg) is image
    with pytest.raises(ValueError) as error:
        burn(image, cfg, strict=True)
    assert str(error.value) == trans.t('scalebar_too_small')
    assert burn(image, None, strict=True) is image


def test_drawn_length_matches_the_printed_length():
    """A clamped bar must not keep the unclamped physical label.

    The old code forced at least 8 px and printed the length computed before
    clamping, so a 20x20 frame at 1 µm/px showed a "2 µm" bar that was 8 px
    long — a 4x scale error in the exported figure.
    """
    from utils.scalebar import draw_scale_bar_ex

    img = np.full((200, 400, 3), 90, np.uint8)
    _out, info = draw_scale_bar_ex(img, 1.0)
    assert info["too_small"] is False
    assert info["bar_px"] == int(round(info["bar_um"] / 1.0))

    tiny = np.full((20, 20, 3), 90, np.uint8)
    out, info = draw_scale_bar_ex(tiny, 1.0)
    assert info["too_small"] is True
    assert np.array_equal(out, tiny), "a bar that cannot state its scale was drawn"

@pytest.mark.parametrize("position", ["top-left", "top-right", "bottom-left", "bottom-right", "custom"])
def test_scaled_preview_retains_native_bar_length(position):
    from utils.scalebar import draw_scale_bar_ex
    native = np.full((800, 1200, 3), 90, np.uint8)
    preview = np.full((400, 600, 3), 90, np.uint8)
    cfg = dict(px_um=.65, position=position, color="white", custom_x=.4, custom_y=.7)
    _, native_info = draw_scale_bar_ex(native, **cfg)
    scaled, info = draw_scale_bar_ex(preview, **cfg, canvas_size=(1200, 800),
                                     render_scale=.5, region_mean=lambda _: 90)
    assert info["bar_um"] == native_info["bar_um"]
    assert info["bar_px"] == native_info["bar_px"]
    assert np.any(scaled != preview)


def test_sixteen_bit_frame_keeps_style_arguments():
    """The 16-bit branch used to recurse with position/colour only."""
    from utils.scalebar import draw_scale_bar_ex

    img = np.full((240, 400, 3), 40000, np.uint16)
    out, info = draw_scale_bar_ex(
        img, 1.0, "custom", "white", font_size=18, text_align="center",
        custom_x=0.2, custom_y=0.7)
    assert out.dtype == np.uint16
    assert info["too_small"] is False
    # The custom position must have been honoured: the lower-left band is
    # touched while the default bottom-right corner is not.
    assert (out[150:210, 40:200] != img[150:210, 40:200]).any()
    assert np.array_equal(out[-40:, -120:], img[-40:, -120:])


def test_sixteen_bit_scale_bar_preserves_color_and_rounding():
    from utils.scalebar import draw_scale_bar

    ramp = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    pixels = np.stack((ramp, ramp[::-1], ramp[:, ::-1]), axis=2)[:, ::-1]
    original = pixels.copy()
    preview = np.rint(pixels.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
    style = dict(position='top-left', color='auto', font_size=18)
    drawn = draw_scale_bar(preview, .5, **style)
    touched = np.any(preview != drawn, axis=2)
    expected = original.copy()
    expected[touched] = drawn[touched].astype(np.uint16) * 257
    assert touched.any()
    np.testing.assert_array_equal(draw_scale_bar(pixels, .5, **style), expected)
    np.testing.assert_array_equal(pixels, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("position", ["top-left", "bottom-right", "custom"])
def test_grayscale_bar_preserves_layout_and_pixels(dtype, position):
    from utils.scalebar import burn, draw_scale_bar, draw_scale_bar_ex
    image = np.tile(np.linspace(0, np.iinfo(dtype).max, 400, dtype=dtype), (240, 1))
    original = image.copy()
    kwargs = dict(position=position, color="white", custom_x=.2, custom_y=.7)
    drawn = draw_scale_bar(image, .5, **kwargs)
    extended, info = draw_scale_bar_ex(image, .5, **kwargs)
    burned = burn(image, dict(px_um=.5, **kwargs))
    assert drawn.shape == image.shape and drawn.dtype == dtype
    assert not info["too_small"] and np.any(drawn != image)
    np.testing.assert_array_equal(drawn, extended)
    np.testing.assert_array_equal(drawn, burned)
    np.testing.assert_array_equal(image, original)
    color = np.repeat(image[:, :, None], 3, axis=2)
    np.testing.assert_array_equal(drawn, draw_scale_bar(color, .5, **kwargs)[:, :, 0])


def test_existing_lazy_scale_preview_stays_editable_during_fusion(qapp, monkeypatch):
    import threading
    from types import SimpleNamespace
    from core.resource_policy import heavy_job
    from core.source_frames import SourceFrame
    from dialogs.scalebar import ScaleBarDialog

    def no_decode(*args, **kwargs):
        raise AssertionError("full source decoded during fit preview")

    monkeypatch.setattr(SourceFrame, "full_resolution", no_decode)
    preview = np.full((120, 200), 100, np.uint8)
    frame = SourceFrame("unused.tif", 0, (24000, 40000), np.dtype("uint8"), preview, ())
    host = _scale_dialog_host(frame)
    pending = SimpleNamespace(kind="fusion", image=None, label="Pending")
    host.scale_bar_target = "all"
    host.output_manager = SimpleNamespace(record_for_row=lambda _: pending,
                                          record_for_item=lambda _: pending)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: pending)
    held, release = threading.Event(), threading.Event()

    def render():
        with heavy_job():
            held.set()
            release.wait()

    owner = threading.Thread(target=render)
    owner.start()
    dialog = None
    try:
        assert held.wait(2)
        dialog = ScaleBarDialog(host)
        _preview_scale(qapp, dialog)
        assert dialog._target_record() is None
        assert dialog._ok_button.isEnabled()
        np.testing.assert_array_equal(dialog._preview_cache[1], preview)
        assert dialog.preview_lbl._base_pixmap is not None
        dialog.size_spin.setValue(16)
        _preview_scale(qapp, dialog)
        assert dialog._draw_config()['font_size'] == 16
        assert dialog._ok_button.isEnabled()
    finally:
        release.set()
        owner.join(2)
        if dialog is not None:
            _close_scale(qapp, dialog)
        host.deleteLater()


@pytest.mark.parametrize("dpr", [1.0, 2.0])
def test_native_actual_on_small_source_keeps_idle_fit_bounded(qapp, tmp_path, monkeypatch, dpr):
    import tifffile
    from core.source_frames import scan_source
    from dialogs.scalebar import ScaleBarDialog
    from utils import fonts
    from ui.qt_image_utils import pixmap_to_cv2

    load_font = fonts.load_font_for_text

    def load_legible_font(size, *args, **kwargs):
        # Some system font outlines raise a raster error at thumbnail size.
        if size < 6:
            raise OSError('raster overflow')
        return load_font(size, *args, **kwargs)

    monkeypatch.setattr(fonts, 'load_font_for_text', load_legible_font)

    # The 100% zoom factor is at or below Fit, including exact equality at DPR 1.
    image = np.full((240, 400, 3), 90, np.uint8)
    image[::2, ::2] = 210
    path = tmp_path / "scale.tif"
    with tifffile.TiffWriter(path) as writer:
        writer.write(image, photometric="rgb")
        writer.write(np.zeros((24, 40, 3), np.uint8), photometric="rgb", subfiletype=1)
    frame, = scan_source(path)
    host = _scale_dialog_host(frame)
    dialog = ScaleBarDialog(host)
    try:
        label = dialog.preview_lbl
        label.setFixedSize(400, 240)
        label.devicePixelRatioF = lambda: dpr
        _preview_scale(qapp, dialog)
        assert dialog._region_worker is None
        assert label._base_pixmap is not None, dialog._error.text()
        assert label._base_pixmap.width() == 40
        dialog._actual_size()
        assert label._zoom_factor == pytest.approx(1 / dpr)
        _wait_scale(qapp, lambda: "view" in label._source_regions)
        tile, _ = label._source_regions["view"]
        np.testing.assert_array_equal(pixmap_to_cv2(tile)[:20], image[:20])
    finally:
        _close_scale(qapp, dialog)
        host.deleteLater()


def test_processed_preview_worker_retained_until_cancel_finishes(qapp):
    import threading
    from core.source_frames import ProcessedFrame
    from dialogs.scalebar import ScaleBarDialog
    started, release = threading.Event(), threading.Event()
    threads = []
    image = np.zeros((240, 400), np.uint16)
    def process(pixels):
        threads.append(threading.get_ident())
        started.set()
        assert release.wait(10)
        return pixels.copy()
    frame = ProcessedFrame(image, process, image.shape, image.dtype)
    host = _scale_dialog_host(frame)
    dialog = ScaleBarDialog(host)
    try:
        _wait_scale(qapp, started.is_set)
        assert threads[0] != threading.get_ident()
        dialog.reject()
        assert dialog._pixel_worker is not None
        assert not dialog._ok_button.isEnabled()
    finally:
        release.set()
        _wait_scale(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)
        host.deleteLater()

def test_baked_output_is_read_only(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    from ui.qt_image_utils import pixmap_to_cv2
    image = np.full((240, 400, 3), 90, np.uint8)
    cfg = dict(px_um=1.0, mode="manual", manual=1.0, position="bottom-right",
               color="white", font_family="", font_size=0.0, font_bold=False,
               text_align="auto", custom_x=.95, custom_y=.95)
    record = SimpleNamespace(kind="fusion", label="baked", image=image, output_id="B",
                             context=None, scale_bar_config=cfg.copy(),
                             scale_bar_initialized=True, annotations_baked=True)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "output"
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record,
                                          record_for_item=lambda _: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: object())
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    assert not dialog._ok_button.isEnabled()
    assert not dialog.enable_chk.isEnabled()
    np.testing.assert_array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), image)
    dialog._save_and_accept()
    assert record.scale_bar_config == cfg
    dialog.enable_chk.setChecked(False)
    dialog._save_and_accept()
    assert record.scale_bar_config == cfg
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_manual_calibration_is_converted_to_working_pixels():
    """0.5 µm/px loaded at 50% is 1 µm per working pixel."""
    from types import SimpleNamespace
    from utils.scalebar import effective_px_um

    assert effective_px_um(SimpleNamespace(
        scale_um_per_px_manual=0.5, current_scale_factor=0.5,
        source_px_um=None)) == pytest.approx(1.0)
    # Metadata is already expressed for the loaded pixels.
    assert effective_px_um(SimpleNamespace(
        scale_um_per_px_manual=0.0, current_scale_factor=0.5,
        source_px_um=0.8)) == pytest.approx(0.8)

def test_state_preserves_uninitialized_output():
    from types import SimpleNamespace
    from utils.scalebar import capture_state, restore_state
    record = SimpleNamespace(output_id="one", scale_bar_config=None,
                             scale_bar_initialized=False)
    host = SimpleNamespace(output_manager=SimpleNamespace(record_for_row=lambda _: record),
                           output_list=SimpleNamespace(count=lambda: 1))
    saved = capture_state(host)
    record.scale_bar_config = {"px_um": 5}
    record.scale_bar_initialized = True
    restore_state(host, saved)
    assert record.scale_bar_config is None
    assert record.scale_bar_initialized is False


def _scale_dialog_host(image):
    from PyQt6.QtWidgets import QWidget
    host = QWidget()
    host.raw_images = [] if image is None else [image]
    host.fusion_results = []
    host.scale_bar_target = "source"
    host.scale_um_per_px_manual = 0.5
    host.current_scale_factor = 1.0
    host.source_px_um = None
    return host

def test_output_draft_keeps_stack_calibration(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    from utils.scalebar import effective_px_um
    image = np.zeros((240, 400, 3), np.uint8)
    cfg = dict(px_um=2.0, mode="manual", manual=2.0, position="bottom-right",
               color="white", font_family="", font_size=0.0, font_bold=False,
               text_align="auto", custom_x=.95, custom_y=.95)
    record = SimpleNamespace(kind="fusion", label="B", image=image, output_id="B",
                             context=SimpleNamespace(source_px_um=None, source_scale_factor=1.0),
                             scale_bar_config=cfg.copy(), scale_bar_initialized=True,
                             annotations_baked=False)
    host = _scale_dialog_host(image)
    host.current_scale_factor = .5
    host.scale_bar_target = "output"
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record,
                                          record_for_item=lambda _: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: object())
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    dialog.px_spin.setValue(3.0)
    dialog.target_combo.setCurrentIndex(dialog.target_combo.findData("source"))
    assert dialog.manual_value() == .5
    assert dialog.effective_px_um() == 1.0
    dialog.target_combo.setCurrentIndex(dialog.target_combo.findData("output"))
    assert dialog.manual_value() == 3.0
    _preview_scale(qapp, dialog)
    dialog._save_and_accept()
    _wait_scale(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)
    assert effective_px_um(host) == 1.0
    assert record.scale_bar_config["px_um"] == 3.0
    assert record.scale_bar_initialized
    host.deleteLater()

@pytest.mark.parametrize("mode, stack_metadata, output_metadata, expected_stack, expected_output", [
    ("manual", None, None, 1.0, 2.0),
    ("metadata", 0.8, 1.2, 0.8, 1.2),
])
def test_all_target_applies_calibration_in_each_scope(
        qapp, monkeypatch, mode, stack_metadata, output_metadata,
        expected_stack, expected_output):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    from utils import scalebar

    image = np.zeros((240, 400, 3), np.uint8)
    record = SimpleNamespace(
        kind="fusion", label="result", image=image, output_id="result",
        context=SimpleNamespace(source_px_um=output_metadata, source_scale_factor=0.25),
        scale_bar_config=None, scale_bar_initialized=True, annotations_baked=False)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "all"
    host.scale_um_per_px_manual = 0.0
    host.current_scale_factor = 0.5
    host.source_px_um = stack_metadata
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record,
                                          record_for_item=lambda _: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: object())
    stack_calibrations = []
    draw = scalebar.draw_scale_bar_ex

    def capture_stack(image, **kwargs):
        if image.shape[:2] == (1, 1):
            stack_calibrations.append(kwargs["px_um"])
        return draw(image, **kwargs)

    monkeypatch.setattr(scalebar, "draw_scale_bar_ex", capture_stack)
    dialog = ScaleBarDialog(host)
    assert dialog.enable_chk.isChecked()
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData(mode))
    if mode == "manual":
        dialog.px_spin.setValue(0.5)
    _preview_scale(qapp, dialog)
    assert dialog._ok_button.isEnabled()
    assert stack_calibrations[-1] == pytest.approx(expected_stack)
    assert dialog.effective_px_um() == pytest.approx(expected_output)
    dialog._save_and_accept()
    _wait_scale(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)
    assert scalebar.effective_px_um(host) == pytest.approx(expected_stack)
    assert record.scale_bar_config["px_um"] == pytest.approx(expected_output)
    assert record.scale_bar_config["mode"] == mode
    host.deleteLater()


def test_all_target_reports_missing_stack_metadata(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    from locales import trans

    image = np.zeros((240, 400, 3), np.uint8)
    record = SimpleNamespace(
        kind="fusion", label="result", image=image, output_id="result",
        context=SimpleNamespace(source_px_um=1.2, source_scale_factor=0.25),
        scale_bar_config=None, annotations_baked=False)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "all"
    host.scale_um_per_px_manual = 0.0
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record,
                                          record_for_item=lambda _: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: object())
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    assert not dialog._ok_button.isEnabled()
    assert dialog._error.text() == trans.t("scalebar_not_calibrated")
    _close_scale(qapp, dialog)
    host.deleteLater()

@pytest.mark.parametrize("failure", ["prepare", "persist", "undo"])
def test_scale_commit_failure_restores_state_and_history(qapp, monkeypatch, failure):
    from dialogs.scalebar import ScaleBarDialog
    from utils import recovery, scalebar
    image = np.zeros((240, 400, 3), np.uint8)
    host = _scale_dialog_host(image)
    host._undo_stack, host._redo_stack, host._project_dirty = ["old"], ["redo"], False
    snapshots = []
    monkeypatch.setattr(recovery, "write_snapshot", lambda _: snapshots.append(True))
    attempts = []
    def prepare(previous):
        assert scalebar.capture_state(host) == previous
        if failure == "prepare":
            raise OSError("prepare failed")
        return previous
    def persist():
        attempts.append(True)
        if failure == "persist" and len(attempts) == 1:
            raise OSError("settings failed")
    def undo(_previous, *, prepared):
        assert prepared == _previous
        host._project_dirty = True
        host._undo_stack.append("partial")
        host._redo_stack.clear()
        if failure == "undo":
            raise OSError("undo failed")
    host.persist_settings, host.push_scalebar_undo = persist, undo
    host.prepare_scalebar_undo = prepare
    previous = scalebar.capture_state(host)
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    dialog.px_spin.setValue(2.0)
    dialog._save_and_accept()
    assert scalebar.capture_state(host) == previous
    assert host._undo_stack == ["old"] and host._redo_stack == ["redo"]
    assert host._project_dirty is False and snapshots == []
    assert dialog._error.text()
    _close_scale(qapp, dialog)
    host.deleteLater()

def test_baked_transition_rejects_pending_output_commit(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    image = np.zeros((240, 400, 3), np.uint8)
    cfg = dict(px_um=1.0, mode="manual", manual=1.0, position="bottom-right",
               color="white", font_family="", font_size=0.0, font_bold=False,
               text_align="auto", custom_x=.95, custom_y=.95)
    record = SimpleNamespace(kind="fusion", label="result", image=image, output_id="B",
                             context=None, scale_bar_config=cfg.copy(),
                             scale_bar_initialized=True, annotations_baked=False)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "output"
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record,
                                          record_for_item=lambda _: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: object())
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    dialog.px_spin.setValue(2.0)
    record.annotations_baked = True
    dialog._save_and_accept()
    assert record.scale_bar_config == cfg
    assert host.scale_um_per_px_manual == .5
    assert dialog._error.text()
    _close_scale(qapp, dialog)
    host.deleteLater()


def _wait_scale(qapp, predicate):
    from PyQt6.QtTest import QTest
    for _ in range(2000):
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(5)
    pytest.fail("scale bar worker did not finish")


def _close_scale(qapp, dialog):
    dialog.reject()
    _wait_scale(qapp, lambda: dialog._pixel_worker is None and dialog._region_worker is None)


def _preview_scale(qapp, dialog):
    _wait_scale(qapp, lambda: dialog._preview_cache is not None
                and dialog._pixel_worker is None and not dialog._preview_timer.isActive())


def test_scale_preview_slider_coalesces_pixel_jobs_and_resets_range(qapp, monkeypatch):
    from types import SimpleNamespace

    from dialogs import scalebar as scale_dialog
    from locales import trans

    pixels = [np.full((120, 180, 3), value, np.uint8) for value in (24, 64, 128, 192)]
    host = _scale_dialog_host(pixels[0])
    host.raw_images = pixels * 512
    host.registration_results = pixels[:3]
    host.current_display_index, host.current_result_index = 1, 2
    record = SimpleNamespace(kind="fusion", label="Output", image=pixels[0], output_id="one",
                             annotations_baked=True, scale_bar_initialized=True, scale_bar_config=None)
    host.output_manager = SimpleNamespace(record_for_row=lambda _: record, record_for_item=lambda item: item)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: record)
    jobs = []
    worker = scale_dialog.BoundedPreviewWorker

    def count_job(image, *args, **kwargs):
        jobs.append(id(image))
        return worker(image, *args, **kwargs)

    monkeypatch.setattr(scale_dialog, "BoundedPreviewWorker", count_job)
    dialog = scale_dialog.ScaleBarDialog(host)
    try:
        dialog.enable_chk.setChecked(False)
        _preview_scale(qapp, dialog)
        slider, spin = dialog.frame_slider, dialog.frame_index
        total = len(host.raw_images)
        layout = slider.parentWidget().layout()
        assert layout.indexOf(slider) > layout.indexOf(dialog.preview_lbl) >= 0
        assert slider.accessibleName() == trans.t("label_preview_frame")
        assert (slider.value(), spin.value(), slider.maximum()) == (2, 2, total)

        slider.setSliderDown(True)
        slider.setSliderPosition(1)
        _preview_scale(qapp, dialog)
        assert not dialog.prev_button.isEnabled()
        assert dialog.preview_lbl._base_pixmap.toImage().pixelColor(0, 0).red() == 24
        for frame in range(2, total + 1):
            slider.setSliderPosition(frame)
        assert spin.value() == total and not dialog.next_button.isEnabled()
        assert jobs == [id(pixels[1]), id(pixels[0])]
        _preview_scale(qapp, dialog)
        assert jobs == [id(pixels[1]), id(pixels[0]), id(pixels[-1])]
        assert dialog.preview_lbl._base_pixmap.toImage().pixelColor(0, 0).red() == 192
        slider.setSliderDown(False)

        dialog.prev_button.click()
        assert spin.value() == slider.value() == total - 1
        spin.setValue(5)
        dialog.next_button.click()
        assert spin.value() == slider.value() == 6
        _preview_scale(qapp, dialog)
        assert jobs[-1] == id(pixels[1])

        slider.setValue(7)
        target = dialog.target_combo
        target.setCurrentIndex(target.findData("registered"))
        assert slider.value() == spin.value() == slider.maximum() == 3
        assert not dialog._preview_timer.isActive()
        _preview_scale(qapp, dialog)
        assert jobs[-1] == id(pixels[2])
        slider.setValue(2)
        target.setCurrentIndex(target.findData("output"))
        assert slider.isHidden() and spin.isHidden()
        assert slider.value() == spin.value() == slider.maximum() == 1
        assert not any(w.isEnabled() for w in (slider, spin, dialog.prev_button, dialog.next_button))
        assert not dialog._preview_timer.isActive()
        _preview_scale(qapp, dialog)
        assert jobs[-1] == id(record.image)

        host.raw_images = [pixels[1]]
        target.setCurrentIndex(target.findData("source"))
        assert not slider.isHidden() and not slider.isEnabled()
        host.registration_results = []
        target.setCurrentIndex(target.findData("registered"))
        assert slider.isHidden() and dialog._pixel_key is None
    finally:
        _close_scale(qapp, dialog)
        host.deleteLater()


@pytest.mark.parametrize("source_px_um, expected_mode", [
    (None, "manual"),
    (0.8, "metadata"),
])
def test_scale_dialog_defaults_to_available_calibration(qapp, source_px_um, expected_mode):
    from dialogs.scalebar import ScaleBarDialog

    host = _scale_dialog_host(np.zeros((240, 400, 3), np.uint8))
    host.scale_um_per_px_manual = 0.0
    host.source_px_um = source_px_um
    dialog = ScaleBarDialog(host)
    assert dialog.calibration_mode() == expected_mode
    assert dialog.effective_px_um() == source_px_um
    assert dialog.px_spin.isEnabled() == (expected_mode == "manual")
    if source_px_um is None:
        assert not dialog._ok_button.isEnabled()
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_scale_dialog_uses_selected_output_metadata_for_default(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog

    image = np.zeros((240, 400, 3), np.uint8)
    record = SimpleNamespace(kind="fusion", label="result", image=image,
                             output_id="result", context=None, scale_bar_config=None)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "output"
    host.source_px_um = 0.8
    host.scale_um_per_px_manual = 0.0
    host.output_manager = SimpleNamespace(
        record_for_row=lambda row: record, record_for_item=lambda item: record)
    host.output_list = SimpleNamespace(count=lambda: 1, currentItem=lambda: "item")
    dialog = ScaleBarDialog(host)
    assert dialog.calibration_mode() == "manual"
    assert dialog.effective_px_um() is None
    assert not dialog._ok_button.isEnabled()
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_preview_uses_native_geometry_and_uint16_display(qapp):
    from dialogs.scalebar import ScaleBarDialog
    from utils.image_utils import to_display_uint8
    from ui.qt_image_utils import pixmap_to_cv2
    from utils.scalebar import draw_scale_bar_ex

    image = np.full((797, 1200, 3), 20000, np.uint16)
    host = _scale_dialog_host(image)
    dialog = ScaleBarDialog(host)
    dialog.resize(960, 640)
    dialog.show()
    _preview_scale(qapp, dialog)
    native, _info = draw_scale_bar_ex(image, **dialog._draw_config())
    assert np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap),
                          to_display_uint8(native))
    scale, x, y = dialog.preview_lbl._get_layout_params()
    assert x >= -1 and y >= -1
    assert x + image.shape[1] * scale <= dialog.preview_lbl.width() + 1
    assert y + image.shape[0] * scale <= dialog.preview_lbl.height() + 1
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_preview_develops_native_raw_source_before_drawing(qapp):
    from dialogs.scalebar import ScaleBarDialog
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8
    from ui.qt_image_utils import pixmap_to_cv2
    from utils.scalebar import draw_scale_bar_ex

    metadata = LinearDNGMetadata(
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (0.5, 1.0, 0.7), "Maker", "Camera")
    image = np.full((797, 1200, 3), 7000, np.uint16)
    host = _scale_dialog_host(image)
    host.linear_dng_metadata = metadata
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    expected, _info = draw_scale_bar_ex(develop_linear(image, metadata),
                                        **dialog._draw_config())
    np.testing.assert_array_equal(
        pixmap_to_cv2(dialog.preview_lbl._base_pixmap),
        to_display_uint8(expected))
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_output_preview_uses_record_metadata_not_current_stack(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog
    from utils.linear_dng import LinearDNGMetadata, develop_linear
    from utils.image_utils import to_display_uint8
    from ui.qt_image_utils import pixmap_to_cv2
    from utils.scalebar import draw_scale_bar_ex

    def metadata(model, neutral):
        return LinearDNGMetadata(
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            neutral, "Maker", model)

    record_meta = metadata("Historical", (0.5, 1.0, 0.7))
    stack_meta = metadata("Current", (0.8, 1.0, 0.6))
    image = np.full((240, 400, 3), 7000, np.uint16)
    record = SimpleNamespace(kind="fusion", label="historical", image=image,
                             output_id="o1", context=None,
                             scale_bar_config=None,
                             linear_dng_metadata=record_meta,
                             annotations_baked=False)
    host = _scale_dialog_host(image)
    host.scale_bar_target = "output"
    host.linear_dng_metadata = stack_meta
    host.output_manager = SimpleNamespace(
        record_for_row=lambda _row: record,
        record_for_item=lambda _item: record)
    host.output_list = SimpleNamespace(count=lambda: 1,
                                       currentItem=lambda: "item")
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    expected, _info = draw_scale_bar_ex(develop_linear(image, record_meta),
                                        **dialog._draw_config())
    np.testing.assert_array_equal(
        pixmap_to_cv2(dialog.preview_lbl._base_pixmap),
        to_display_uint8(expected))

    # A historical record without its own metadata must not inherit the
    # currently loaded stack's calibration.
    record.linear_dng_metadata = None
    assert dialog._preview_metadata(record.image) is None
    _close_scale(qapp, dialog)
    host.deleteLater()


@pytest.mark.parametrize("image", [None, np.zeros((8, 8, 3), np.uint8)])
def test_invalid_scale_target_cannot_commit(qapp, image):
    from dialogs.scalebar import ScaleBarDialog
    host = _scale_dialog_host(image)
    dialog = ScaleBarDialog(host)
    assert not dialog._ok_button.isEnabled()
    dialog._save_and_accept()
    assert not getattr(host, "scale_bar_enabled", False)
    assert host.scale_um_per_px_manual == 0.5
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_scale_draft_cancel_leaves_calibration_and_position(qapp):
    from dialogs.scalebar import ScaleBarDialog
    host = _scale_dialog_host(np.zeros((240, 400, 3), np.uint8))
    host.scale_bar_custom_x = 0.0
    dialog = ScaleBarDialog(host)
    dialog.px_spin.setValue(2.0)
    dialog.custom_x.setValue(100)
    _close_scale(qapp, dialog)
    assert host.scale_um_per_px_manual == 0.5
    assert host.scale_bar_custom_x == 0.0
    host.deleteLater()


@pytest.mark.parametrize("target, remaining", [
    ("source", "registered,output"),
    ("registered", "source,output"),
    ("output", "all"),
    ("all", None),
])
def test_unchecking_scale_removes_only_chosen_scope_without_preview(
        qapp, monkeypatch, target, remaining):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QDialog
    from dialogs.scalebar import ScaleBarDialog
    from utils import recovery, scalebar

    host = _scale_dialog_host(None)
    host.scale_bar_enabled = True
    host.scale_bar_target = "all"
    image = np.full((240, 400, 3), 90, np.uint8)
    config = scalebar.export_cfg(host)
    records = [SimpleNamespace(
        kind="fusion", label=key, output_id=key, image=None, context=None,
        scale_bar_initialized=True, scale_bar_config=dict(config), annotations_baked=baked)
        for key, baked in (("selected", False), ("other", False), ("baked", True))]
    selected, other, frozen = records
    if target == "output":
        selected.scale_bar_initialized = False
    host.output_list = SimpleNamespace(count=lambda: len(records), currentItem=lambda: object())
    host.output_manager = SimpleNamespace(record_for_row=records.__getitem__,
                                          record_for_item=lambda _: selected)
    undo = []
    events = []
    host.push_scalebar_undo = undo.append
    host.persist_settings = lambda: events.append("persist")
    host.refresh_annotation_views = lambda: events.append("refresh")
    monkeypatch.setattr(recovery, "write_snapshot", lambda _: events.append("snapshot"))
    previous = scalebar.capture_state(host)

    dialog = ScaleBarDialog(host)
    dialog.target_combo.setCurrentIndex(dialog.target_combo.findData(target))
    assert dialog.enable_chk.isChecked()
    assert not dialog._ok_button.isEnabled()
    dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("manual"))
    dialog.px_spin.setValue(0.0)
    dialog.enable_chk.setChecked(False)
    assert dialog.effective_px_um() is None
    assert dialog._ok_button.isEnabled()
    dialog._ok_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted

    assert host.scale_bar_enabled == (remaining is not None)
    if remaining is not None:
        assert host.scale_bar_target == remaining
    assert host.scale_um_per_px_manual == .5
    removed_live = {"source", "registered", "output"} if target == "all" else {target} - {"output"}
    for scope in ("source", "registered", "output"):
        assert (scalebar.export_cfg(host, scope) is None) == (scope in removed_live)
    expected = None if target in ("all", "output") else config
    assert selected.scale_bar_initialized
    assert scalebar.export_cfg(host, record=selected) == expected
    rendered = scalebar.burn(image, scalebar.export_cfg(host, record=selected))
    assert np.array_equal(rendered, image) == (expected is None)
    assert scalebar.export_cfg(host, record=other) == config
    assert frozen.annotations_baked and frozen.scale_bar_config == config
    assert undo == [previous]
    assert events == ["persist", "snapshot", "refresh"]

    host.raw_images = [image]
    host.registration_results = [image]
    selected.image = image
    reopened = ScaleBarDialog(host)
    if remaining and "," in remaining:
        assert reopened.target_combo.currentData() == remaining
        _preview_scale(qapp, reopened)
        assert reopened._ok_button.isEnabled()
        reopened._ok_button.click()
        assert reopened.result() == QDialog.DialogCode.Accepted
        assert host.scale_bar_target == remaining
        assert scalebar.export_cfg(host, target) is None
        reopened = ScaleBarDialog(host)
    reopened.target_combo.setCurrentIndex(reopened.target_combo.findData(target))
    assert reopened.enable_chk.isChecked() == (target == "all")
    _close_scale(qapp, reopened)
    scalebar.restore_state(host, undo[0])
    assert scalebar.capture_state(host) == previous
    host.deleteLater()


def test_remove_scale_from_selected_registered_snapshot(qapp, monkeypatch):
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QDialog
    from dialogs.scalebar import ScaleBarDialog
    from utils import recovery, scalebar

    host = _scale_dialog_host(None)
    host.scale_bar_enabled = False
    host.scale_bar_target = "registered"
    records = [SimpleNamespace(
        kind="aligned", label=key, output_id=key, image=None,
        scale_bar_initialized=True, scale_bar_config={"px_um": .5}, annotations_baked=baked)
        for key, baked in (("selected", False), ("other", False), ("baked", True))]
    current = records[0]
    host.output_list = SimpleNamespace(count=lambda: len(records), currentItem=lambda: current)
    host.output_manager = SimpleNamespace(record_for_row=records.__getitem__,
                                          record_for_item=lambda item: item)
    monkeypatch.setattr(recovery, "write_snapshot", lambda _: None)

    dialog = ScaleBarDialog(host)
    assert dialog.target_combo.currentData() == "registered"
    assert dialog.enable_chk.isChecked()
    dialog.enable_chk.click()
    dialog._ok_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert scalebar.export_cfg(host, "registered", record=current) is None
    assert scalebar.export_cfg(host, "registered", record=records[1]) == {"px_um": .5}
    assert records[2].annotations_baked and records[2].scale_bar_config == {"px_um": .5}
    host.deleteLater()


@pytest.mark.parametrize("cancel_with_escape", [False, True])
def test_cancel_keeps_scale_bar_and_removed_preview_local(qapp, cancel_with_escape):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox
    from dialogs.scalebar import ScaleBarDialog
    from ui.qt_image_utils import pixmap_to_cv2
    from utils.scalebar import capture_state, export_cfg

    image = np.full((240, 400, 3), 90, np.uint8)
    host = _scale_dialog_host(image)
    host.scale_bar_enabled = True
    previous = capture_state(host)
    dialog = ScaleBarDialog(host)
    dialog.show()
    _preview_scale(qapp, dialog)
    assert dialog.enable_chk.isChecked()
    assert not np.array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), image)
    dialog.enable_chk.click()
    _preview_scale(qapp, dialog)
    np.testing.assert_array_equal(pixmap_to_cv2(dialog.preview_lbl._base_pixmap), image)
    assert export_cfg(host, "source") is not None
    if cancel_with_escape:
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
    else:
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Cancel).click()
    assert dialog.result() == QDialog.DialogCode.Rejected and not dialog.isVisible()
    assert capture_state(host) == previous
    host.deleteLater()


def test_historical_output_keeps_its_calibration():
    from types import SimpleNamespace
    from controllers.output_manager import OutputRecord
    from core.render_context import build_render_context
    from utils.scalebar import export_cfg

    image = np.zeros((240, 400, 3), np.uint8)
    context = build_render_context([image], image, pixel_size_um=0.65)
    record = OutputRecord.create(image, "A", context=context)
    host = SimpleNamespace(scale_bar_enabled=True, scale_bar_target="all",
                           source_px_um=3.0, scale_um_per_px_manual=0.0)
    assert export_cfg(host, record=record)["px_um"] == 0.65
    record.scale_bar_config = export_cfg(host, record=record)
    record.scale_bar_initialized = True
    host.source_px_um = 8.0
    host.scale_um_per_px_manual = 11.0
    assert export_cfg(host, record=record)["px_um"] == 0.65


def test_export_calibration_uses_record_context_and_never_guesses():
    from types import SimpleNamespace
    from controllers.output_manager import OutputRecord
    from core.render_context import build_render_context
    from utils.scalebar import calibration_px_um

    image = np.zeros((240, 400, 3), np.uint8)
    context = build_render_context([image], image, pixel_size_um=0.65)
    record = OutputRecord.create(image, "A", context=context)
    legacy = OutputRecord.create(image, "legacy")
    host = SimpleNamespace(source_px_um=3.0, scale_um_per_px_manual=0.0,
                           current_scale_factor=1.0)
    assert calibration_px_um(host, record) == 0.65
    assert calibration_px_um(host, legacy) is None  # no provenance, no guess
    assert calibration_px_um(host) == 3.0


def test_unavailable_registered_target_is_disabled_and_not_preselected(qapp):
    from dialogs.scalebar import ScaleBarDialog

    host = _scale_dialog_host(np.zeros((240, 400, 3), np.uint8))
    host.registration_results = []
    host.scale_bar_target = "registered"
    dialog = ScaleBarDialog(host)
    _preview_scale(qapp, dialog)
    index = dialog.target_combo.findData("registered")
    assert not dialog.target_combo.model().item(index).isEnabled()
    assert dialog.target_combo.currentData() == "source"
    assert dialog._ok_button.isEnabled()
    _close_scale(qapp, dialog)
    assert host.scale_bar_target == "registered"
    host.deleteLater()


def test_empty_output_selector_is_hidden(qapp):
    from dialogs.scalebar import ScaleBarDialog

    host = _scale_dialog_host(np.zeros((240, 400, 3), np.uint8))
    host.scale_bar_target = "all"
    dialog = ScaleBarDialog(host)
    output_index = dialog.target_combo.findData("output")
    assert not dialog.target_combo.model().item(output_index).isEnabled()
    assert dialog.output_combo.count() == 0
    assert not dialog._target_form.isRowVisible(dialog.output_combo)
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_restored_record_keeps_a_tiny_stored_calibration(qapp):
    from types import SimpleNamespace
    from dialogs.scalebar import ScaleBarDialog

    image = np.zeros((240, 400, 3), np.uint8)
    record = SimpleNamespace(
        kind="fusion", label="result", image=image, output_id="o1",
        context=None,
        scale_bar_config={
            "mode": "manual", "manual": 0.0008, "px_um": 0.0008,
            "position": "bottom-right", "color": "auto",
            "font_family": "", "font_size": 0.0, "font_bold": False,
            "text_align": "auto", "custom_x": 0.95, "custom_y": 0.95,
        })
    host = _scale_dialog_host(image)
    host.scale_bar_target = "all"
    # Two decimals are enough for the host value; the record's 0.0008 must
    # not be rounded away while restoring it.
    host.scale_um_per_px_manual = 5.0
    host.output_manager = SimpleNamespace(
        record_for_row=lambda row: record,
        record_for_item=lambda item: record)
    host.output_list = SimpleNamespace(count=lambda: 1,
                                       currentItem=lambda: "item")
    dialog = ScaleBarDialog(host)
    assert dialog.mode_combo.currentData() == "manual"
    assert dialog.px_spin.decimals() >= 4
    assert dialog.manual_value() == pytest.approx(0.0008)
    _close_scale(qapp, dialog)
    host.deleteLater()


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_calibration_never_draws_a_physical_claim(value):
    from utils.scalebar import draw_scale_bar
    image = np.zeros((100, 200, 3), np.uint8)
    assert draw_scale_bar(image, value) is image


def test_calibration_rows_do_not_vertically_overlap_in_manual_mode(qapp):
    from dialogs.scalebar import ScaleBarDialog

    host = _scale_dialog_host(np.zeros((240, 400, 3), np.uint8))
    dialog = ScaleBarDialog(host)
    dialog.resize(960, 660)
    dialog.show()
    _preview_scale(qapp, dialog)
    assert dialog.calibration_mode() == "manual"
    rows = (dialog.mode_combo, dialog.px_spin, dialog.detect_lbl, dialog.effective_lbl)
    assert all(row.isVisible() for row in rows)
    spans = [(row.mapTo(dialog, row.rect().topLeft()).y(), row.mapTo(dialog, row.rect().bottomRight()).y())
             for row in rows]
    for index, (top, bottom) in enumerate(spans):
        for other_top, other_bottom in spans[index + 1:]:
            assert min(bottom, other_bottom) <= max(top, other_top)
    _close_scale(qapp, dialog)
    host.deleteLater()


def test_preview_drag_repositions_scale_bar_to_custom_position(qapp):
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication
    from dialogs.scalebar import ScaleBarDialog
    from ui.qt_image_utils import pixmap_to_cv2

    image = np.full((240, 400, 3), 128, np.uint8)
    host = _scale_dialog_host(image)
    dialog = ScaleBarDialog(host)
    dialog.resize(960, 660)
    dialog.show()
    _preview_scale(qapp, dialog)
    label = dialog.preview_lbl
    assert label._overlay_draggable and label._overlay_boxes
    rect = label._source_box_to_widget_rect(label._overlay_boxes[0])
    assert rect is not None and rect.width() > 0 and rect.height() > 0

    def dark_bounds():
        pixels = pixmap_to_cv2(label._base_pixmap)
        xs, ys = np.nonzero(pixels.sum(axis=2, dtype=np.int64) < 200)
        return int(xs.min()), int(ys.min())

    before = dark_bounds()
    start = rect.center().toPoint()

    def send(etype, pos, buttons):
        QApplication.sendEvent(label, QMouseEvent(
            etype, QPointF(pos), QPointF(label.mapToGlobal(pos)),
            Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier))

    send(QMouseEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton)
    moved = start - QPoint(60, 40)
    send(QMouseEvent.Type.MouseMove, moved, Qt.MouseButton.LeftButton)
    send(QMouseEvent.Type.MouseButtonRelease, moved, Qt.MouseButton.NoButton)

    assert dialog.pos_combo.currentData() == "custom"
    assert dialog._place_form.isRowVisible(dialog.custom_row)
    assert label._overlay_drag is None
    assert dialog.custom_x.value() < 95 and dialog.custom_y.value() < 95
    assert dialog.custom_x.value() == dialog._custom_x_spin.value()
    after = dark_bounds()
    assert after[0] < before[0] and after[1] < before[1]
    _close_scale(qapp, dialog)
    host.deleteLater()


def _send_label_mouse(label, etype, pos, buttons):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication
    QApplication.sendEvent(label, QMouseEvent(
        etype, QPointF(pos), QPointF(label.mapToGlobal(pos)),
        Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier))


def _label_press_point_outside_overlay(label):
    """Widget-local point that misses every interactive annotation box."""
    from PyQt6.QtCore import QPointF
    rect = label.rect()
    assert rect.width() > 40 and rect.height() > 40, "preview label lacks geometry"
    for row in range(9):
        for col in range(9):
            point = QPointF(2 + (rect.width() - 5) * col / 8.0,
                            2 + (rect.height() - 5) * row / 8.0)
            if not label._hit_test_overlay(point):
                return point.toPoint()
    pytest.fail("no press point outside the annotation boxes")


def test_scale_preview_left_drag_pans_and_hold_opens_loupe(qapp):
    """Scale-bar preview mirrors the main window: drag pans, hold opens the loupe."""
    from PyQt6.QtCore import QPoint, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from dialogs.scalebar import ScaleBarDialog

    image = np.full((240, 400, 3), 128, np.uint8)
    host = _scale_dialog_host(image)
    dialog = ScaleBarDialog(host)
    dialog.resize(960, 660)
    dialog.show()
    _preview_scale(qapp, dialog)
    try:
        label = dialog.preview_lbl
        assert label._loupe_hold_timer is not None
        # Same hold delay the main window's MagnifierLabel uses (0.5 s by default).
        assert label._loupe_hold_timer.interval() == QApplication.startDragTime()
        assert label._overlay_draggable and label._overlay_boxes
        press = _label_press_point_outside_overlay(label)

        # Left press away from the bar arms the hold timer without opening the loupe.
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonPress, press, Qt.MouseButton.LeftButton)
        assert label._loupe_hold_timer.isActive()
        assert not label._magnifier_active and not label._is_panning

        # Moving past the drag distance cancels the hold and pans instead.
        moved = press + QPoint(QApplication.startDragDistance() + 4, 0)
        _send_label_mouse(label, QMouseEvent.Type.MouseMove, moved, Qt.MouseButton.LeftButton)
        assert not label._loupe_hold_timer.isActive()
        assert label._is_panning and not label._magnifier_active
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonRelease, moved, Qt.MouseButton.NoButton)
        assert not label._is_panning

        # Pressing again and holding past the timer opens the loupe; release closes it.
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonPress, press, Qt.MouseButton.LeftButton)
        assert label._loupe_hold_timer.isActive() and not label._magnifier_active
        import time

        deadline = time.monotonic() + (label._loupe_hold_timer.interval() / 1000.0) + 2.0
        while not label._magnifier_active and time.monotonic() < deadline:
            QTest.qWait(25)
        assert label._magnifier_active
        _send_label_mouse(label, QMouseEvent.Type.MouseButtonRelease, press, Qt.MouseButton.NoButton)
        assert not label._magnifier_active
    finally:
        _close_scale(qapp, dialog)
        host.deleteLater()


@pytest.mark.parametrize("target", ["all", "registered"])
@pytest.mark.parametrize("select_aligned", [True, False], ids=["aligned-selected", "fused-selected"])
def test_enable_scale_bar_after_alignment_updates_aligned_record_and_burns_video(
    qapp, tmp_path, monkeypatch, target, select_aligned,
):
    """Enabling/editing scale bar after alignment updates aligned OutputRecord and burns into video."""
    from types import SimpleNamespace
    from PyQt6.QtWidgets import QDialog
    from controllers.export_manager import _stack_export_annotations
    from core.stack_video_export import VideoExportOptions, export_stack_video
    from dialogs.scalebar import ScaleBarDialog
    from utils import recovery, scalebar, watermark

    frames = [np.full((240, 320, 3), 20, np.uint8) for _ in range(3)]
    host = _scale_dialog_host(frames[0])
    host.raw_images = frames
    host.registration_results = frames
    host.scale_bar_enabled = False
    host.scale_bar_target = "all"
    host.scale_um_per_px_manual = 0.0
    host.label_manager = SimpleNamespace(
        snapshot=lambda **_kw: SimpleNamespace(
            prepare_bgr_image=lambda _t, img, _i: img,
            applicable_labels=lambda _t, _i: [],
            snapshot=lambda **_k: SimpleNamespace(prepare_bgr_image=lambda _t, img, _i: img, applicable_labels=lambda _t, _i: []),
        ),
    )

    lineage = watermark.stack_lineage(host)
    aligned_rec = SimpleNamespace(
        kind="aligned", label="Aligned", output_id="aligned-1", image=None, context=None,
        aligned_frames=tuple(frames), aligned_frame_ids=("id0", "id1", "id2"),
        stack_lineage=lineage, scale_bar_initialized=True, scale_bar_config=None,
        annotations_baked=False, watermark_baked=False, watermark_initialized=True, watermark_config=None,
    )
    historical_aligned = SimpleNamespace(
        kind="aligned", label="Old Aligned", output_id="aligned-old", image=None, context=None,
        aligned_frames=(np.zeros((64, 64, 3), np.uint8),), aligned_frame_ids=("old0",),
        stack_lineage=lineage + 99, scale_bar_initialized=True, scale_bar_config=None,
        annotations_baked=False, watermark_baked=False, watermark_initialized=True, watermark_config=None,
    )
    fused_rec = SimpleNamespace(
        kind="fusion", label="Fused", output_id="fused-1", image=frames[0], context=None,
        stack_lineage=lineage, scale_bar_initialized=True, scale_bar_config=None,
        annotations_baked=False, watermark_baked=False, watermark_initialized=True, watermark_config=None,
    )
    records = [aligned_rec, fused_rec, historical_aligned]
    current = aligned_rec if select_aligned else fused_rec
    host.output_list = SimpleNamespace(count=lambda: len(records), currentItem=lambda: current)
    host.output_manager = SimpleNamespace(record_for_row=records.__getitem__, record_for_item=lambda item: item)
    monkeypatch.setattr(recovery, "write_snapshot", lambda _: None)

    dialog = ScaleBarDialog(host)
    try:
        dialog.target_combo.setCurrentIndex(dialog.target_combo.findData(target))
        dialog.enable_chk.setChecked(True)
        dialog.mode_combo.setCurrentIndex(dialog.mode_combo.findData("manual"))
        dialog.px_spin.setValue(1.0)
        dialog.color_combo.setCurrentIndex(dialog.color_combo.findData("white"))
        _preview_scale(qapp, dialog)
        dialog._ok_button.click()
        assert dialog.result() == QDialog.DialogCode.Accepted
    finally:
        dialog.deleteLater()
        qapp.processEvents()

    # Current aligned record MUST now carry the enabled scale bar config; historical unrelated record stays None.
    reg_cfg = scalebar.export_cfg(host, target="registered", record=aligned_rec)
    assert reg_cfg is not None and reg_cfg["px_um"] == pytest.approx(1.0)
    assert scalebar.export_cfg(host, target="registered", record=historical_aligned) is None

    # Export registered stack video using _stack_export_annotations and verify burned white bar pixels!
    labels, scale_cfg, wm_cfg, wm_ctx = _stack_export_annotations(host, "registered", aligned_rec)
    assert scale_cfg is not None and scale_cfg["px_um"] == pytest.approx(1.0)
    out_video = tmp_path / f"reg_{target}_{select_aligned}.avi"
    export_stack_video(
        frames, str(out_video), VideoExportOptions(container="avi", fps=10.0),
        target_type="registered", label_manager=labels, scale_cfg=scale_cfg,
        watermark_cfg=wm_cfg, watermark_context=wm_ctx, prefer_ffmpeg=False,
    )
    cap = cv2.VideoCapture(str(out_video))
    try:
        ok, frame = cap.read()
        assert ok and frame is not None
        # Dark uniform 20-level image with white bottom-right scale bar -> bright pixels present in bottom-right quadrant.
        bottom_right = frame[frame.shape[0] // 2:, frame.shape[1] // 2:]
        assert int(bottom_right.max()) > 180
    finally:
        cap.release()
    host.deleteLater()


def test_input_stack_folder_export_burns_source_only_scale_bar(qapp, tmp_path, monkeypatch):
    """Save Stack -> Input Stack -> Save as Folder respects scale_bar_target='source'."""
    from types import SimpleNamespace
    from controllers.export_manager import ExportManager
    from utils.image_utils import imread_unicode

    frames = [np.full((200, 300, 3), 20, np.uint8) for _ in range(2)]
    window = _scale_dialog_host(frames[0])
    window.raw_images = frames
    window.image_filenames = ["in_01.png", "in_02.png"]
    window.current_folder_path = str(tmp_path)
    window.scale_bar_enabled = True
    window.scale_bar_target = "source"
    window.scale_bar_color = "white"
    window.scale_um_per_px_manual = 1.0
    window.label_manager = SimpleNamespace(
        snapshot=lambda **_kw: SimpleNamespace(prepare_bgr_image=lambda _t, img, _i: img, labels=()),
    )
    window.output_manager = None
    window.output_list = None
    window.statusBar = lambda: SimpleNamespace(showMessage=lambda *_a: None)

    out_root = tmp_path / "exported"
    out_root.mkdir()
    mgr = ExportManager(window)
    monkeypatch.setattr("controllers.export_manager.run_pixel_worker", lambda _w, _t, fn, **_kw: fn())
    saved_dir = mgr._save_frames_as(
        frames, window.image_filenames, "input",
        destination=str(out_root), extension="png", show_status=False,
    )
    assert saved_dir is not None
    written = sorted(os.listdir(saved_dir))
    assert len(written) == 2
    img = imread_unicode(os.path.join(saved_dir, written[0]))
    assert int(img[img.shape[0] // 2:, img.shape[1] // 2:].max()) > 180
    window.deleteLater()


def test_html_animation_export_burns_scale_bar_on_stack_and_fused_frames(tmp_path):
    """Interactive HTML animation export burns scale bar onto both stack frames and optional fused frame."""
    import base64
    import json
    import re
    from core.html_animation_export import HtmlAnimationOptions, export_html_animation

    frames = [np.full((200, 300, 3), 20, np.uint8) for _ in range(2)]
    fused = np.full((200, 300, 3), 25, np.uint8)
    cfg = {"px_um": 1.0, "position": "bottom-right", "color": "white"}
    out_html = tmp_path / "stack.html"
    export_html_animation(
        str(out_html), frames, fused_image=fused,
        options=HtmlAnimationOptions(image_format="jpeg", quality=95, include_fused_frame=True, max_width=0),
        annotations={"target_type": "registered", "scale_cfg": cfg},
        fused_annotations={"target_type": "output", "scale_cfg": cfg},
    )
    text = out_html.read_text(encoding="utf-8")
    m = re.search(r"var DATA = (\{.*?\});", text)
    assert m is not None
    payload = json.loads(m.group(1))
    for uri in (payload["frames"][0]["src"], payload["fused"]["src"]):
        b64 = uri.split(",", 1)[1]
        arr = cv2.imdecode(np.frombuffer(base64.b64decode(b64), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None
        assert int(arr[arr.shape[0] // 2:, arr.shape[1] // 2:].max()) > 180


def test_stack_export_annotations_preserves_aligned_frame_ids():
    """_stack_export_annotations forwards aligned_frame_ids to label_manager.snapshot."""
    from types import SimpleNamespace
    from controllers.export_manager import _stack_export_annotations

    seen = {}

    class _FakeLabels:
        def snapshot(self, *, frame_ids_override=None):
            seen["override"] = frame_ids_override
            return self

    window = SimpleNamespace(
        scale_bar_enabled=False,
        label_manager=_FakeLabels(),
    )
    record = SimpleNamespace(
        kind="aligned", annotations_baked=False, aligned_frame_ids=("fA", "fB"),
        scale_bar_initialized=True, scale_bar_config=None,
        watermark_baked=False, watermark_initialized=True, watermark_config=None,
    )
    _stack_export_annotations(window, "registered", record)
    assert seen["override"] == {"registered": ("fA", "fB")}
