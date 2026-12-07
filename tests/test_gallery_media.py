"""Unit tests for core.gallery_media and locales.gallery_i18n."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image, TiffImagePlugin
import pytest
import tifffile

from core import image_loader
from core.gallery_media import (
    DEFAULT_MAX_LONG_EDGE,
    DEFAULT_MAX_MAIN_BYTES,
    DEFAULT_MAX_THUMB_BYTES,
    DEFAULT_THUMB_LONG_EDGE,
    DEFAULT_WATERMARK_POSITION,
    PreparedGalleryUpload,
    convert_webp_to_jpeg,
    extract_exif_summary,
    prepare_gallery_upload,
    render_watermark,
)
from locales import TranslationManager, trans
from locales.gallery_i18n import (
    AI_TAG_KEYS,
    BADGE_KEYS,
    CONTENT_REJECTION_REASON_KEYS,
    ERROR_CODE_KEYS,
    GALLERY_LANGUAGES,
    GALLERY_TRANSLATIONS,
    INTEREST_KEYS,
    LEADERBOARD_PERIOD_KEYS,
    NOTIFICATION_TYPE_KEYS,
    REPORT_REASON_KEYS,
    format_notification,
    t_gallery,
    translate_badge,
    translate_error,
    translate_period,
    translate_rejection_reason,
    translate_report_reason,
    translate_tag,
)
from utils.image_utils import ImageWriteError

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::[^}]*)?\}")


def _placeholders(text: str) -> set[str]:
    return set(_PLACEHOLDER_RE.findall(str(text)))


def _sample_exif(
    *,
    make: str = "Sony",
    model: str = "ILCE-7RM5",
    lens: str = "FE 90mm F2.8 Macro G OSS",
    focal: tuple[int, int] = (90, 1),
    fnumber: tuple[int, int] = (28, 10),
    exposure: tuple[int, int] = (1, 250),
    iso: int | tuple[int, ...] = 400,
    dt: str = "2026:10:15 18:21:27",
    orientation: int = 1,
) -> Image.Exif:
    ex = Image.Exif()
    ex.endian = "<"
    ex[271], ex[272], ex[274], ex[306] = make, model, orientation, dt
    ex[0x8769] = {
        0x829A: TiffImagePlugin.IFDRational(*exposure),
        0x829D: TiffImagePlugin.IFDRational(*fnumber),
        0x8827: iso,
        0x9003: dt,
        0x920A: TiffImagePlugin.IFDRational(*focal),
        0xA434: lens,
    }
    return ex


def _make_sample_bgr(height: int, width: int, *, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.linspace(20, 235, height, dtype=np.float32)[:, None]
    x = np.linspace(30, 220, width, dtype=np.float32)[None, :]
    b = np.broadcast_to(y, (height, width))
    g = np.broadcast_to(x, (height, width))
    img = np.stack((b, g, (b + g) * 0.5), axis=2).astype(np.uint8)
    noise = rng.integers(0, 16, size=(height, width, 3), dtype=np.uint8)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# EXIF summary extraction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt,ext", [("JPEG", ".jpg"), ("TIFF", ".tif"), ("PNG", ".png"), ("WEBP", ".webp")])
def test_extract_exif_summary_across_standard_formats(tmp_path, fmt, ext):
    path = tmp_path / f"sample{ext}"
    Image.new("RGB", (32, 24), (40, 80, 120)).save(path, format=fmt, exif=_sample_exif().tobytes())
    summary = extract_exif_summary(path)
    assert summary["make"] == "Sony" and summary["model"] == "ILCE-7RM5"
    assert summary["camera"] == "Sony ILCE-7RM5"
    assert summary["lens"] == "FE 90mm F2.8 Macro G OSS"
    assert summary["focal_length"] == "90mm" and summary["aperture"] == "f/2.8"
    assert summary["shutter"] == "1/250s" and summary["iso"] == 400
    assert summary["date_time"] == "2026:10:15 18:21:27"


def test_tiff_summary_uses_bounded_first_full_resolution_page(tmp_path, monkeypatch):
    path = tmp_path / "pages.tiff"
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((8, 8), dtype=np.uint8), subfiletype=1,
                     extratags=[(271, "s", 0, "Reduced", False)])
        writer.write(np.zeros((32, 32), dtype=np.uint8),
                     extratags=[(271, "s", 0, "Full resolution", False)])

    for source in (path, path.read_bytes()):
        assert extract_exif_summary(source)["make"] == "Full resolution"
    monkeypatch.setattr(image_loader, "_EXIF_SNAPSHOT_LIMIT", 32)
    for source in (path, path.read_bytes()):
        assert extract_exif_summary(source) == {}


def test_extract_exif_summary_from_bytes_raw_and_missing(tmp_path):
    ex = _sample_exif(make="NIKON CORPORATION", model="NIKON Z 8", lens="NIKKOR Z MC 105mm f/2.8 VR S",
                      focal=(105, 1), fnumber=(80, 10), exposure=(2, 1), iso=(800, 0))
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 20, 30)).save(buf, format="JPEG", exif=ex.tobytes())
    summary = extract_exif_summary(buf.getvalue())
    assert summary["camera"] == "NIKON Z 8" and summary["aperture"] == "f/8"
    assert summary["shutter"] == "2s" and summary["iso"] == 800 and summary["focal_length"] == "105mm"

    # Olympus ORF
    orf_data = bytearray(_sample_exif(make="OM Digital Solutions", model="OM-1").tobytes()[6:])
    orf_data[2:4] = b"RO"
    orf_path = tmp_path / "macro.orf"
    orf_path.write_bytes(bytes(orf_data) + b"\x00" * 64)
    orf_summary = extract_exif_summary(orf_path)
    assert orf_summary["camera"] == "OM Digital Solutions OM-1"
    assert orf_summary["lens"] == "FE 90mm F2.8 Macro G OSS" and orf_summary["iso"] == 400

    # Fujifilm RAF with embedded JPEG EXIF
    jpg_buf = io.BytesIO()
    Image.new("RGB", (16, 16), (30, 60, 90)).save(
        jpg_buf, format="JPEG",
        exif=_sample_exif(make="FUJIFILM", model="X-T5", lens="XF80mmF2.8 R LM OIS WR Macro").tobytes(),
    )
    jpg_bytes = jpg_buf.getvalue()
    header = bytearray(92)
    header[:16] = b"FUJIFILMCCD-RAW "
    header[28:60] = b"X-T5".ljust(32, b"\x00")
    header[84:88] = struct.pack(">I", 92)
    header[88:92] = struct.pack(">I", len(jpg_bytes))
    raf_path = tmp_path / "macro.raf"
    raf_path.write_bytes(bytes(header) + jpg_bytes)
    raf_summary = extract_exif_summary(raf_path)
    assert raf_summary["camera"] == "FUJIFILM X-T5"
    assert raf_summary["lens"] == "XF80mmF2.8 R LM OIS WR Macro"

    plain = tmp_path / "plain.png"
    Image.new("RGB", (16, 16), (10, 10, 10)).save(plain)
    for bad in (plain, b"not-an-image-at-all", b"", tmp_path / "missing.jpg", None):
        assert extract_exif_summary(bad) == {}


# ---------------------------------------------------------------------------
# Watermark rendering
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bg_val", [0, 255])
def test_render_watermark_legible_on_dark_and_bright_corners(bg_val):
    canvas = np.full((360, 640, 3), bg_val, dtype=np.uint8)
    original = canvas.copy()
    assert render_watermark(canvas, "Alice Macro") is canvas

    marked = render_watermark(canvas, "Alice Macro", enabled=True)
    np.testing.assert_array_equal(canvas, original)
    assert marked.shape == canvas.shape and marked.dtype == canvas.dtype
    np.testing.assert_array_equal(marked[260:, :200], original[260:, :200])
    np.testing.assert_array_equal(marked[260:, 340:], original[260:, 340:])

    diff = np.abs(marked[:100, :300].astype(np.int16) - bg_val)
    assert int(diff.max()) >= 80 and int((diff > 30).sum()) >= 150

    marked_br = render_watermark(canvas, "Alice Macro", enabled=True, position="bottom_right")
    np.testing.assert_array_equal(marked_br[:100, :200], original[:100, :200])
    assert int(np.abs(marked_br[260:, 340:].astype(np.int16) - bg_val).max()) >= 80


def test_render_watermark_noop_and_dtypes():
    canvas = _make_sample_bgr(120, 160)
    for args, kwargs in [((canvas, "Alice"), {}), ((canvas, "Alice"), {"enabled": False}),
                         ((canvas, ""), {"enabled": True}), ((canvas, "   "), {"enabled": True}),
                         ((canvas, "©"), {"enabled": True})]:
        assert render_watermark(*args, **kwargs) is canvas

    gray = np.full((240, 320), 220, dtype=np.uint8)
    marked_gray = render_watermark(gray, "© 微距摄影", enabled=True)
    assert marked_gray.shape == gray.shape and marked_gray.dtype == np.uint8
    assert np.any(marked_gray[:80, :180] != 220)
    np.testing.assert_array_equal(marked_gray[160:, 140:], gray[160:, 140:])

    u16 = np.full((240, 320, 3), 50000, dtype=np.uint16)
    marked_u16 = render_watermark(u16, "OpenFocus Creator", enabled=True)
    assert marked_u16.shape == u16.shape and marked_u16.dtype == np.uint16
    assert np.any(marked_u16[:80, :200] != 50000)
    np.testing.assert_array_equal(marked_u16[160:, 120:], u16[160:, 120:])


# ---------------------------------------------------------------------------
# Upload preparation & WebP -> JPEG conversion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("src_h,src_w,exp_h,exp_w", [
    (2000, 4000, 1280, 2560),
    (4000, 2000, 2560, 1280),
    (600, 800, 600, 800),
])
def test_prepare_gallery_upload_resize_bounds_and_thumb(src_h, src_w, exp_h, exp_w):
    prepared = prepare_gallery_upload(
        _make_sample_bgr(src_h, src_w), attribution="Macro Artist", watermark_enabled=True,
        max_long_edge=DEFAULT_MAX_LONG_EDGE, thumb_long_edge=DEFAULT_THUMB_LONG_EDGE,
    )
    assert isinstance(prepared, PreparedGalleryUpload)
    assert (prepared.height, prepared.width) == (exp_h, exp_w)
    assert max(prepared.thumb_height, prepared.thumb_width) == DEFAULT_THUMB_LONG_EDGE
    assert prepared.full_bytes == len(prepared.main_webp) and prepared.thumb_bytes == len(prepared.thumb_webp)
    assert prepared.thumb_bytes <= DEFAULT_MAX_THUMB_BYTES
    assert prepared.sha256 == hashlib.sha256(prepared.main_webp).hexdigest()
    assert prepared.thumb_sha256 == hashlib.sha256(prepared.thumb_webp).hexdigest()
    with Image.open(io.BytesIO(prepared.main_webp)) as main_im:
        assert main_im.format == "WEBP" and main_im.size == (exp_w, exp_h)
    with Image.open(io.BytesIO(prepared.thumb_webp)) as thumb_im:
        assert thumb_im.format == "WEBP" and thumb_im.size == (prepared.thumb_width, prepared.thumb_height)


def test_prepare_gallery_upload_watermark_toggle_file_exif_and_budgets(tmp_path):
    src = tmp_path / "shot.jpg"
    Image.fromarray(np.full((400, 600, 3), 240, dtype=np.uint8)).save(
        src, format="JPEG", exif=_sample_exif().tobytes(), quality=95)
    default_wm = prepare_gallery_upload(src, attribution="Studio X")
    without_wm = prepare_gallery_upload(src, attribution="Studio X", watermark_enabled=False)
    with_wm = prepare_gallery_upload(src, attribution="Studio X", watermark_enabled=True)

    assert default_wm.watermark_enabled is False and default_wm.sha256 == without_wm.sha256
    assert with_wm.watermark_enabled is True and with_wm.watermark_position == DEFAULT_WATERMARK_POSITION == "top_left"
    assert with_wm.exif["camera"] == "Sony ILCE-7RM5" and with_wm.exif["lens"] == "FE 90mm F2.8 Macro G OSS"
    assert with_wm.sha256 != without_wm.sha256

    dec_with = np.asarray(Image.open(io.BytesIO(with_wm.main_webp)).convert("RGB"))
    dec_without = np.asarray(Image.open(io.BytesIO(without_wm.main_webp)).convert("RGB"))
    assert int(np.abs(dec_with[:100, :250].astype(np.int16) - dec_without[:100, :250].astype(np.int16)).max()) >= 50
    assert int(np.abs(dec_with[300:, 350:].astype(np.int16) - dec_without[300:, 350:].astype(np.int16)).max()) <= 5
    assert int(np.abs(dec_with[300:, :250].astype(np.int16) - dec_without[300:, :250].astype(np.int16)).max()) <= 4

    # Budget caps & EXIF stripping
    assert DEFAULT_THUMB_LONG_EDGE <= 480 and DEFAULT_MAX_MAIN_BYTES <= 2 * 1024 * 1024
    rng = np.random.default_rng(123)
    budget = 180 * 1024
    prepared = prepare_gallery_upload(rng.integers(0, 256, size=(1200, 1600, 3), dtype=np.uint8),
                                      max_main_bytes=budget)
    assert prepared.full_bytes <= budget and prepared.thumb_bytes <= DEFAULT_MAX_THUMB_BYTES
    assert max(prepared.thumb_width, prepared.thumb_height) <= 480 and prepared.watermark_enabled is False

    filtered = prepare_gallery_upload(
        np.zeros((32, 32, 3), dtype=np.uint8), watermark_enabled=False,
        exif={"camera": "Sony", "iso": 400, "gps": {"lat": 35, "lon": 139},
              "serial_number": "private", "lens": {"gps": [35, 139]}},
    )
    assert filtered.exif == {"camera": "Sony", "iso": 400}
    for webp in (filtered.main_webp, filtered.thumb_webp):
        with Image.open(io.BytesIO(webp)) as image:
            assert not image.getexif()

    noisy = np.random.default_rng(42).integers(0, 256, size=(1024, 1024, 3), dtype=np.uint8)
    assert prepare_gallery_upload(noisy, watermark_enabled=False, thumb_quality=95).thumb_bytes <= DEFAULT_MAX_THUMB_BYTES
    tight = prepare_gallery_upload(noisy, watermark_enabled=False, thumb_quality=95, max_thumb_bytes=16 * 1024)
    assert tight.thumb_bytes <= 16 * 1024 and tight.thumb_quality < 95

    with pytest.raises(ValueError, match="thumbnail cannot fit within 1 bytes"):
        prepare_gallery_upload(np.zeros((32, 32, 3), dtype=np.uint8), watermark_enabled=False, max_thumb_bytes=1)


def test_convert_webp_to_jpeg_exif_rgba_and_error_safety(tmp_path):
    ex = _sample_exif(make="Canon", model="Canon EOS R5", orientation=6)
    ex[0x8825] = {1: "N", 2: (35.0, 40.0, 12.0), 3: "E", 4: (139.0, 45.0, 5.0)}
    pixels = np.zeros((64, 96, 3), dtype=np.uint8)
    pixels[:, :48, 0] = 255
    pixels[:, 48:, 2] = 255
    webp_path = tmp_path / "downloaded.webp"
    Image.fromarray(pixels).save(webp_path, format="WEBP", lossless=True, exif=ex.tobytes())

    jpg_from_path = convert_webp_to_jpeg(webp_path, tmp_path / "out_from_path.jpg", quality=94)
    assert isinstance(jpg_from_path, Path) and jpg_from_path.is_file()
    with Image.open(jpg_from_path) as im:
        assert im.format == "JPEG" and im.size == (64, 96)
        assert im.getpixel((32, 24))[0] > 240 and im.getpixel((32, 72))[2] > 240
        got = im.getexif()
        assert got[271] == "Canon" and got[272] == "Canon EOS R5" and got[274] == 1
        assert got.get_ifd(0x8769)[0xA434] == "FE 90mm F2.8 Macro G OSS"
        assert got.get_ifd(0x8825)[1] == "N" and got.get_ifd(0x8825)[3] == "E"

    jpg_from_bytes = convert_webp_to_jpeg(
        webp_path.read_bytes(), tmp_path / "nested" / "out_from_bytes.jpg",
        exif_bytes=_sample_exif(make="Nikon", model="Z 8").tobytes(),
    )
    with Image.open(jpg_from_bytes) as im:
        assert im.format == "JPEG" and im.size == (64, 96) and im.getexif()[271] == "Nikon"
    assert not list(tmp_path.rglob("*.tmp"))

    rgba_buf = io.BytesIO()
    Image.new("RGBA", (32, 32), (200, 100, 50, 128)).save(rgba_buf, format="WEBP")
    with Image.open(convert_webp_to_jpeg(rgba_buf.getvalue(), tmp_path / "rgba.jpg")) as im:
        assert im.format == "JPEG" and im.mode == "RGB"

    existing = tmp_path / "keep.jpg"
    existing.write_bytes(b"original-bytes")
    with pytest.raises(Exception):
        convert_webp_to_jpeg(b"corrupt-webp-bytes", existing)
    assert existing.read_bytes() == b"original-bytes" and not list(tmp_path.glob("*.tmp"))


def test_convert_webp_to_jpeg_uses_export_exif_policy(tmp_path):
    source, dest = tmp_path / "metadata.webp", tmp_path / "output.jpg"
    ex = Image.Exif()
    ex[0x8769] = {0x927C: b"private MakerNote"}
    Image.new("RGB", (24, 24)).save(source, format="WEBP", exif=ex.tobytes())
    convert_webp_to_jpeg(source, dest)
    with Image.open(dest) as image:
        assert not image.getexif()
    previous = dest.read_bytes()

    ex[270] = "x" * 70_000
    with pytest.raises(ImageWriteError) as error:
        convert_webp_to_jpeg(source, dest, exif_bytes=ex.tobytes())
    assert error.value.code == "exif_too_large"
    assert dest.read_bytes() == previous and set(tmp_path.iterdir()) == {source, dest}


# ---------------------------------------------------------------------------
# Gallery i18n 12-language parity, placeholders, lazy loading & formatting
# ---------------------------------------------------------------------------

def test_gallery_i18n_12_language_parity_placeholders_and_community_naming():
    from locales import _GALLERY_EXTRA_KEYS, _GALLERY_EXTRA_TEXT

    assert set(GALLERY_LANGUAGES) == set(TranslationManager.PACK_ORDER)
    assert set(GALLERY_TRANSLATIONS.keys()) == set(GALLERY_LANGUAGES) and len(GALLERY_TRANSLATIONS) == 12
    english = GALLERY_TRANSLATIONS["en"]
    assert english
    keyed = [k for k, v in english.items() if _placeholders(v)]
    assert keyed

    forbidden = re.compile(r"gallery|galerie|galer[ií]a|galleria|galerij|галере|画廊|ギャラリー|갤러리", re.I)
    for lang in GALLERY_LANGUAGES:
        table = GALLERY_TRANSLATIONS[lang]
        assert not (set(english) - set(table)) and not (set(table) - set(english))
        assert not [k for k, v in table.items() if not isinstance(v, str) or not v.strip()]
        if lang != "en":
            for key in keyed:
                assert _placeholders(table[key]) == _placeholders(english[key])
            assert sum(1 for k, v in table.items() if v == english[k]) / len(english) < 0.15
        for key, value in table.items():
            assert not forbidden.search(value), f"Legacy term in {lang}.{key}: {value!r}"
            if lang != "pl":
                assert "Społeczność" not in value, f"Polish leak in {lang}.{key}: {value!r}"
        for key, value in dict(zip(_GALLERY_EXTRA_KEYS, _GALLERY_EXTRA_TEXT[lang])).items():
            assert not forbidden.search(value), f"Legacy term in extra {lang}.{key}: {value!r}"

    assert GALLERY_TRANSLATIONS["zh"]["menu_gallery"] == "社区"
    assert GALLERY_TRANSLATIONS["en"]["menu_gallery"] == "Community"
    assert GALLERY_TRANSLATIONS["fr"]["menu_gallery"] == "Communauté"
    assert GALLERY_TRANSLATIONS["pt"]["menu_gallery"] == "Comunidade"
    assert GALLERY_TRANSLATIONS["pt"]["menu_gallery_hub"] == "Comunidade OpenFocus"
    assert GALLERY_TRANSLATIONS["zh"]["menu_gallery_hub"] == "OpenFocus 社区"
    assert GALLERY_TRANSLATIONS["en"]["menu_gallery_hub"] == "OpenFocus Community"


def test_canonical_api_keys_and_interop_keys_across_all_12_locales():
    assert len(AI_TAG_KEYS) == 13 and len(INTEREST_KEYS) == 12
    assert set(INTEREST_KEYS) == set(AI_TAG_KEYS) - {"other"}
    assert len(REPORT_REASON_KEYS) == 7 and len(BADGE_KEYS) == 9
    assert len(CONTENT_REJECTION_REASON_KEYS) == 5 and len(ERROR_CODE_KEYS) == 35
    assert len(LEADERBOARD_PERIOD_KEYS) == 6

    key_groups = (
        (AI_TAG_KEYS, translate_tag, "gallery_tag_"),
        (REPORT_REASON_KEYS, translate_report_reason, "gallery_report_reason_"),
        (BADGE_KEYS, translate_badge, "gallery_badge_"),
        (CONTENT_REJECTION_REASON_KEYS, translate_rejection_reason, "gallery_reject_reason_"),
        (ERROR_CODE_KEYS, translate_error, "gallery_err_"),
        (LEADERBOARD_PERIOD_KEYS, translate_period, "gallery_period_"),
    )
    required_keys = (
        "gallery_badge_ad", "gallery_badge_following", "gallery_close",
        "gallery_comments_author_badge", "gallery_comments_delete", "gallery_comments_empty",
        "gallery_danmaku_all_comments", "gallery_danmaku_cancel", "gallery_danmaku_cooldown",
        "gallery_danmaku_downvote", "gallery_danmaku_placeholder", "gallery_danmaku_report",
        "gallery_danmaku_reported", "gallery_danmaku_send", "gallery_danmaku_upvote",
        "gallery_empty_state", "gallery_report_title", "gallery_screensaver_press_esc",
    )
    for lang in GALLERY_LANGUAGES:
        for keys, fn, prefix in key_groups:
            for k in keys:
                val = fn(k, lang=lang)
                assert val and val != f"{prefix}{k}"
        for key in required_keys:
            assert key in GALLERY_TRANSLATIONS[lang] and GALLERY_TRANSLATIONS[lang][key].strip()
        assert "{" not in t_gallery("gallery_danmaku_placeholder", lang=lang)
        assert "7" in t_gallery("gallery_danmaku_all_comments", lang=lang, count=7)
        assert "10" in t_gallery("gallery_danmaku_cooldown", lang=lang, seconds=10)


@pytest.mark.parametrize("lang", GALLERY_LANGUAGES)
def test_format_notification_renders_every_type_without_leaked_placeholders(lang):
    for notif_type in NOTIFICATION_TYPE_KEYS:
        rendered = format_notification({
            "type": notif_type, "actor_name": "Ada", "actor_count": 4,
            "work_title": "Jumping Spider", "period": "7d", "rank": 1,
            "points": 200, "reason": "nsfw_explicit", "detail": "Maintenance window",
        }, lang=lang)
        assert rendered and rendered.strip() and "{" not in rendered and "}" not in rendered
    single = format_notification(
        {"type": "work_liked", "actor_name": "Ada", "actor_count": 1, "work_title": "Fern"}, lang=lang)
    assert "Ada" in single and "Fern" in single and "{" not in single


def test_t_gallery_delegation_and_lazy_pack_loading():
    from locales.gallery_i18n import _LAZY_PACK_BUILDERS, _LazyGalleryTranslations

    prev_lang = trans.current_lang
    try:
        trans.set_language("zh")
        assert t_gallery("gallery_tab_square") == GALLERY_TRANSLATIONS["zh"]["gallery_tab_square"]
        assert t_gallery("gallery_tab_square", lang="ja") == GALLERY_TRANSLATIONS["ja"]["gallery_tab_square"]
        assert "500" in t_gallery("gallery_honor_card_reward_points", lang="en", points=500)
        trans.translations["zh"]["_test_gallery_override_key"] = "自定义覆盖 {n}"
        try:
            assert t_gallery("_test_gallery_override_key", n=7) == "自定义覆盖 7"
        finally:
            trans.translations["zh"].pop("_test_gallery_override_key", None)
    finally:
        trans.set_language(prev_lang)

    built = []
    lazy = _LazyGalleryTranslations(
        {"en": {"k": "val-en"}},
        {lang: (lambda c=lang: built.append(c) or {"k": f"val-{c}"}) for lang in GALLERY_LANGUAGES if lang != "en"},
    )
    assert len(lazy) == len(_LAZY_PACK_BUILDERS) + 1 and "zh" in lazy
    assert list(lazy.keys()) == list(GALLERY_LANGUAGES) and built == []
    assert lazy.get("zh") == {"k": "val-zh"} and built == ["zh"]
    assert lazy["zh"] == {"k": "val-zh"} and built == ["zh"]


def test_period_aliases_points_awarded_and_moderation_reasons_in_en_and_zh():
    for lang in GALLERY_LANGUAGES:
        for alias, canonical in (("weekly", "7d"), ("monthly", "1m"), ("yearly", "1y")):
            assert translate_period(alias, lang=lang) == translate_period(canonical, lang=lang)
        assert translate_rejection_reason("moderation_takedown", lang=lang) != translate_error("internal_error", lang=lang)
        for report_key in REPORT_REASON_KEYS:
            assert translate_rejection_reason(report_key, lang=lang) != translate_error("internal_error", lang=lang)

    lb_en = format_notification(
        {"type": "leaderboard_ranked", "payload": {"period": "weekly", "rank": 2, "work_title": "Jumping Spider"}},
        lang="en")
    assert "7 Days" in lb_en and "weekly" not in lb_en and "#2" in lb_en
    lb_zh = format_notification(
        {"type": "leaderboard_ranked", "payload": {"period": "weekly", "rank": 2, "work_title": "跳蛛"}},
        lang="zh")
    assert "7 天榜" in lb_zh and "weekly" not in lb_zh and "第 2 名" in lb_zh

    hc_en = format_notification(
        {"type": "honor_card_awarded", "payload": {"period": "weekly", "rank": 1, "points_awarded": 300}}, lang="en")
    assert "7 Days" in hc_en and "+300" in hc_en and "weekly" not in hc_en
    hc_zh = format_notification(
        {"type": "honor_card_awarded", "payload": {"period": "weekly", "rank": 1, "points_awarded": 300}}, lang="zh")
    assert "7 天榜" in hc_zh and "+300" in hc_zh and "weekly" not in hc_zh
    hc_zero = format_notification(
        {"type": "honor_card_awarded", "points": 0, "payload": {"period": "monthly", "rank": 3, "points_awarded": 200}},
        lang="en")
    assert "1 Month" in hc_zero and "+0" in hc_zero

    removed_en = format_notification(
        {"type": "work_removed", "work_title": "Test Stack", "payload": {"reason": "moderation_takedown"}}, lang="en")
    assert "Removed by moderator" in removed_en and "unexpected server error" not in removed_en.lower()
    removed_zh = format_notification(
        {"type": "work_removed", "work_title": "测试作品", "payload": {"reason": "moderation_takedown"}}, lang="zh")
    assert "已被管理员下架" in removed_zh and "服务器" not in removed_zh

    for reason_key in REPORT_REASON_KEYS:
        cmt_en = format_notification({"type": "comment_removed", "payload": {"reason": reason_key}}, lang="en")
        assert "unexpected server error" not in cmt_en.lower()
        assert translate_rejection_reason(reason_key, lang="en") in cmt_en
        cmt_zh = format_notification({"type": "comment_removed", "payload": {"reason": reason_key}}, lang="zh")
        assert translate_rejection_reason(reason_key, lang="zh") in cmt_zh
        if reason_key not in CONTENT_REJECTION_REASON_KEYS:
            assert translate_report_reason(reason_key, lang="en") in cmt_en
            assert translate_report_reason(reason_key, lang="zh") in cmt_zh
