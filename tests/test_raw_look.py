"""Developed RAW photos get one standard look where they are shown or saved, exactly once."""
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

from core import raw_look
from core.color_management import convert_bgr_for_display
from core.fusion_color import plan_fusion_colors
from core.raw_look import (
    finish, finish_file, finish_frame, finish_layers, finish_raw_look, frame_look, is_raw_look, preview_profile,
    raw_look_profile, raw_source_profile, shown_profile, unwrap_look,
)
from core.source_frames import SourceFrame, resolve_frame
from utils.image_utils import imwrite_auto, imwrite_multi_tiff, srgb_icc_profile

LOOK = raw_look_profile()
SRGB = srgb_icc_profile()


def _picture(dtype=np.uint16, shape=(48, 64, 3), seed=1):
    pixels = np.random.default_rng(seed).random(shape)
    return (pixels * np.iinfo(dtype).max).astype(dtype) if np.dtype(dtype).kind == "u" else pixels.astype(dtype)


def _raw_frame(path="a.orf", *, embedded=False, preview=None):
    return SourceFrame(path, 0, (48, 64, 3), np.dtype(np.uint16), preview, (), preview_is_display=preview is not None,
                       _preview_is_embedded=embedded)


def test_look_adds_contrast_and_color_but_keeps_grays_black_and_white():
    ramp = np.repeat(np.arange(65536, dtype=np.uint16)[:, None], 3, axis=1).reshape(256, 256, 3)
    shown = finish_raw_look(ramp, LOOK).reshape(-1, 3).astype(int)
    assert np.ptp(shown, axis=1).max() <= 1
    assert (np.diff(shown[:, 1]) >= 0).all()
    assert shown[0].tolist() == [0, 0, 0] and shown[-1].tolist() == [65535] * 3
    assert shown[6000, 1] < 6000 and shown[33000, 1] > 33000
    color = np.full((1, 1, 3), (20000, 30000, 40000), np.uint16)
    assert np.ptp(finish_raw_look(color, LOOK)) > np.ptp(color)


def test_all_bit_depths_agree_and_alpha_is_kept():
    pixels = _picture(np.float32)
    exact = finish_raw_look(pixels, LOOK)
    deep = finish_raw_look(np.rint(pixels * 65535).astype(np.uint16), LOOK)
    assert exact.dtype == np.float32 and np.abs(deep / 65535 - exact).max() < 1e-3
    small = np.rint(pixels * 255).astype(np.uint8)
    wide = finish_raw_look(small.astype(np.uint16) * 257, LOOK)
    assert np.abs(finish_raw_look(small, LOOK).astype(int) - np.rint(wide / 257).astype(int)).max() <= 1
    alpha = np.dstack([small, small[..., 0]])
    assert np.array_equal(finish_raw_look(alpha, LOOK)[..., 3], small[..., 0])


def test_bands_do_not_change_the_result():
    pixels = _picture(shape=(700, 40, 3))
    whole = finish_raw_look(pixels, LOOK)
    parts = np.vstack([finish_raw_look(pixels[top:top + 90], LOOK) for top in range(0, 700, 90)])
    assert np.array_equal(whole, parts)


@pytest.mark.parametrize("profile", [b"", SRGB, None])
def test_other_profiles_leave_pixels_alone(profile):
    pixels = _picture()
    assert finish_raw_look(pixels, profile) is pixels
    assert finish(pixels, profile)[1] is profile


def test_look_is_applied_only_once():
    pixels, profile = finish(_picture(), LOOK)
    assert profile == SRGB
    assert finish(pixels, profile)[0] is pixels
    image, *_, profile = finish_file(pixels, None, None, None, profile)
    assert image is pixels and profile == SRGB


@pytest.mark.parametrize("extension", ["tif", "png", "jpg"])
def test_saved_file_is_plain_srgb_and_matches_the_screen(tmp_path, extension):
    pixels = cv2.resize(_picture(shape=(6, 8, 3)), (64, 48), interpolation=cv2.INTER_CUBIC)
    path = str(tmp_path / f"result.{extension}")
    assert imwrite_auto(path, pixels, icc_profile=LOOK)
    with Image.open(path) as saved:
        assert not is_raw_look(saved.info["icc_profile"])
    screen = convert_bgr_for_display(pixels, LOOK, b"").astype(int)
    stored = cv2.imread(path).astype(int)
    if extension == "jpg":
        assert np.abs(stored - screen).mean() < 4
    else:
        assert np.array_equal(cv2.imread(path, cv2.IMREAD_UNCHANGED), finish_raw_look(pixels, LOOK))
        assert np.abs(stored - screen).max() <= 1


def test_saved_pages_get_the_look(tmp_path):
    pages = [_picture(seed=1), _picture(seed=2)]
    path = str(tmp_path / "stack.tif")
    assert imwrite_multi_tiff(path, pages, icc_profile=LOOK)
    _, stored = cv2.imreadmulti(path, flags=cv2.IMREAD_UNCHANGED)
    for page, saved in zip(pages, stored, strict=True):
        assert np.array_equal(saved, finish_raw_look(page, LOOK))


def test_only_plain_srgb_development_gets_the_look():
    from core.raw_develop import RawDevelopSettings
    assert is_raw_look(raw_source_profile(RawDevelopSettings()))
    for settings in (RawDevelopSettings(auto_bright=True), RawDevelopSettings(output_color="prophoto")):
        assert not is_raw_look(raw_source_profile(settings))


def test_only_developed_raw_frames_need_the_look():
    from dataclasses import replace
    frame = _raw_frame()
    assert is_raw_look(frame_look(frame))
    assert frame_look(_raw_frame("a.jpg")) == b""
    assert frame_look(replace(frame, linear_metadata={"white_level": 1})) == b""
    wrapped = finish_frame(frame, LOOK)
    assert frame_look(wrapped) == b""
    assert unwrap_look(wrapped) == (frame, LOOK) and unwrap_look(frame) == (frame, b"")


def test_the_cameras_own_preview_is_left_alone():
    preview = _picture(np.uint8)
    embedded, developed = _raw_frame(embedded=True, preview=preview), _raw_frame(preview=preview)
    assert not is_raw_look(preview_profile(embedded, LOOK))
    assert is_raw_look(preview_profile(developed, LOOK))
    assert is_raw_look(preview_profile(embedded, LOOK, is_display=False))


def test_look_stays_when_color_management_is_off():
    assert shown_profile(LOOK, False) == LOOK
    assert shown_profile(SRGB, False) == b"" and shown_profile(SRGB, True) == SRGB


def test_exported_frames_and_layers_arrive_finished():
    pixels = _picture()
    assert np.array_equal(resolve_frame(finish_frame(pixels, LOOK)), finish_raw_look(pixels, LOOK))
    assert finish_frame(pixels, SRGB) is pixels
    image, context, profile = finish_layers(pixels, None, LOOK)
    assert context is None and profile == SRGB
    assert np.array_equal(resolve_frame(image), finish_raw_look(pixels, LOOK))


def test_raw_only_stack_is_fused_plain_and_a_mixed_stack_is_fused_finished():
    raw = [_picture(seed=seed) for seed in (1, 2)]
    assert plan_fusion_colors(raw, [LOOK, LOOK]) is None
    mixed = plan_fusion_colors(raw, [LOOK, SRGB])
    assert not is_raw_look(mixed.output_profile)
    first, second = map(resolve_frame, mixed.apply(raw))
    assert np.array_equal(first, finish_raw_look(raw[0], LOOK)) and np.array_equal(second, raw[1])


def test_small_previews_follow_the_pixels_they_show():
    pytest.importorskip("PyQt6")
    from ui.frame_pixels import window_look
    pixels = _picture()
    window = SimpleNamespace(image_icc_profiles=[LOOK, SRGB])
    assert window_look(window, pixels, index=0) == LOOK
    assert window_look(window, pixels, index=1) == b""
    record = SimpleNamespace(kind="fusion", annotations_baked=False, icc_profile=LOOK, context=None)
    assert window_look(window, pixels, record) == LOOK
    record.annotations_baked = True
    assert window_look(window, pixels, record) == b""


def test_cancelled_save_stops():
    from core.registration import RegistrationCancelled
    with pytest.raises(RegistrationCancelled):
        finish_raw_look(_picture(), LOOK, should_cancel=lambda: True)


def test_screen_with_its_own_profile_starts_from_the_finished_pixels():
    from core.raw_develop import icc_profile_for_output_color
    wide, pixels = icc_profile_for_output_color("adobe"), _picture()
    expected = convert_bgr_for_display(raw_look.finish_raw_look(pixels, LOOK), b"", wide)
    assert np.array_equal(convert_bgr_for_display(pixels, LOOK, wide), expected)
