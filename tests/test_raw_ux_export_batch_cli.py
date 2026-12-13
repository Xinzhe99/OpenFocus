"""Focused regression tests for PR 3: RAW Develop cache, Dialog proxies, Export, Batch, and CLI."""
from __future__ import annotations

from functools import partial
import os
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from core.raw_develop import (
    RawDevelopSettings,
    clear_raw_develop_preview_cache,
    has_cached_raw_develop_preview,
    icc_profile_for_output_color,
    load_raw_develop_settings,
    override_raw_develop_settings,
    render_raw_develop_preview,
)
from utils.linear_dng import LinearDNGMetadata, develop_linear, write_linear_dng


def _camera_meta(make: str = "OpenFocusCam", model: str = "TestSensor") -> LinearDNGMetadata:
    return LinearDNGMetadata(
        (
            (0.8293, -0.1611, -0.1132),
            (-0.4759, 1.2711, 0.2275),
            (-0.1013, 0.2415, 0.5509),
        ),
        (1024 / 1853, 1.0, 1024 / 1667),
        make,
        model,
    )


def _linear_pattern(h: int = 128, w: int = 160, offset: int = 0) -> np.ndarray:
    y, x = np.indices((h, w), dtype=np.int32)
    b = 1800 + ((x * 37 + y * 19 + offset) % 24000)
    g = 3600 + ((x * 23 + y * 41 + offset) % 30000)
    r = 5200 + ((x * 29 + y * 31 + offset) % 36000)
    return np.stack((b, g, r), axis=2).astype(np.uint16)


def test_raw_develop_linear_preview_cache_avoids_reopen(tmp_path, monkeypatch):
    clear_raw_develop_preview_cache()
    dng = tmp_path / "sample.dng"
    write_linear_dng(dng, _linear_pattern(256, 320), _camera_meta())

    base = RawDevelopSettings()
    first = render_raw_develop_preview(str(dng), base, max_side=160)
    assert first.shape == (128, 160, 3)
    assert first.dtype == np.uint8
    assert has_cached_raw_develop_preview(str(dng), base, max_side=160)

    def fail_open(*_a, **_kw):
        raise AssertionError("Cached preview render must not re-open the RAW/DNG file")

    monkeypatch.setattr("tifffile.TiffFile", fail_open)
    tweaked = RawDevelopSettings(wb_mode="custom", wb_temp_shift=0.35, exposure_ev=0.75, output_color="adobe")
    second = render_raw_develop_preview(str(dng), tweaked, max_side=160)
    assert second.shape == first.shape
    assert not np.array_equal(second, first)

    clear_raw_develop_preview_cache()
    assert not has_cached_raw_develop_preview(str(dng), RawDevelopSettings(demosaic="dcb"), max_side=160)


def test_raw_develop_apply_refreshes_parent_source_frames(qapp, tmp_path):
    from dataclasses import replace

    from core.source_frames import scan_source
    from dialogs.raw_develop import RawDevelopDialog

    dng = tmp_path / "frame.dng"
    write_linear_dng(dng, _linear_pattern(64, 64), _camera_meta())
    old_preview = np.zeros((32, 32, 3), dtype=np.uint8)
    frame = replace(
        scan_source(str(dng), header_only=True, linear=True)[0],
        preview=old_preview,
        preview_is_display=True,
        preview_is_available=True,
    )

    reloaded = []

    class DummyTransformManager:
        def reload_image_stack(self, *args, **kwargs):
            reloaded.append((args, kwargs))

    window = SimpleNamespace(
        raw_images=[frame],
        base_images=[frame],
        image_paths=[str(dng)],
        _bounded_source_previews={"k": 1},
        _bounded_source_scores={"k": 1},
        _bounded_source_preview_bytes=123,
        _source_pixmap_lru=[object()],
        _source_display_key="old",
        stack_images=[object()],
        source_revision=3,
        current_display_index=0,
        transform_manager=DummyTransformManager(),
    )

    RawDevelopDialog._refresh_parent_source_frames(None, window, RawDevelopSettings(exposure_ev=1.5))
    assert frame.preview is not None
    assert frame.preview is not old_preview
    assert frame.preview_is_display is True
    assert frame.preview_is_available is True
    assert window.source_revision == 4
    assert window._bounded_source_previews == {}
    assert len(reloaded) == 1


def test_live_preview_unwraps_exposure_and_develops_compact_proxy(tmp_path):
    from core.live_preview import extract_cached_transforms
    from core.openfocus_alignment import SourceFingerprint, TranslationTransform, apply_alignment
    from core.source_frames import _ExposureGain, process_frame, scan_source

    dng1 = tmp_path / "f1.dng"
    dng2 = tmp_path / "f2.dng"
    write_linear_dng(dng1, _linear_pattern(120, 160, 0), _camera_meta())
    write_linear_dng(dng2, _linear_pattern(120, 160, 400), _camera_meta())

    f1 = scan_source(str(dng1), header_only=True, linear=True)[0]
    f2 = scan_source(str(dng2), header_only=True, linear=True)[0]
    wrapped1 = process_frame(f1, _ExposureGain(1.0, None, None))
    wrapped2 = process_frame(f2, _ExposureGain(1.25, None, None))
    fp = SourceFingerprint(shape=(120, 160, 3), dtype="<u2", sha256=b"0" * 32)
    aligned2 = process_frame(
        wrapped2,
        partial(
            apply_alignment,
            transform=TranslationTransform(source_index=1, dx=4.0, dy=-2.0, pair_dx=4.0, pair_dy=-2.0, source=fp),
        ),
    )

    transforms = extract_cached_transforms([wrapped1, aligned2])
    assert transforms is not None
    assert len(transforms.matrices) == 2
    assert len(transforms.exposure_gains) == 2
    assert getattr(transforms.exposure_gains[1][0], "gain", None) == pytest.approx(1.25)
    assert transforms.matrices[1][0, 2] == pytest.approx(4.0)
    assert transforms.matrices[1][1, 2] == pytest.approx(-2.0)


def test_compare_display_and_depth_visual_resize_before_develop_linear(qapp, tmp_path, monkeypatch):
    from core.compare_worker import DisplayWorker, PreviewWorker, _ROI_CROP_CACHE
    from core.source_frames import scan_source
    from dialogs.depthmap import DepthVisualWorker

    meta = _camera_meta()
    raw_arr = _linear_pattern(256, 320)

    seen_shapes = []
    real_develop = develop_linear

    def spy_develop(linear_bgr, m, **kwargs):
        seen_shapes.append(tuple(linear_bgr.shape[:2]))
        return real_develop(linear_bgr, m, **kwargs)

    monkeypatch.setattr("utils.linear_dng.develop_linear", spy_develop)

    worker = DisplayWorker(raw_arr, (0, 0, 320, 256), None, True, 128, meta, 0)
    captured = []
    worker.ready.connect(lambda img, _reg, _full: captured.append(img))
    worker.run()
    assert captured and max(captured[0].shape[:2]) <= 128
    assert seen_shapes and max(seen_shapes[0]) <= 128

    seen_shapes.clear()
    tex_arr = _linear_pattern(640, 800)
    snapshot = {
        "mode": "3d",
        "map_only": False,
        "index": np.zeros((640, 800), dtype=np.float32),
        "mask": None,
        "preview_size": (320, 240),
        "map_key": "test",
        "color": {
            "smooth": 0,
            "colormap": "turbo",
            "stops": None,
            "invert": False,
            "gamma": 1.0,
            "overlay": None,
            "overlay_metadata": None,
            "opacity": 0.5,
        },
        "overlay_identity": 0,
        "physical": False,
        "z_enabled": False,
        "indices": None,
        "z0": 0.0,
        "step": 0.0,
        "direction": 1,
        "pixel_size": None,
        "mesh_size": 96,
        "texture_color": False,
        "texture": tex_arr,
        "texture_metadata": meta,
        "texture_identity": id(tex_arr),
        "show_wireframe": False,
        "mesh_decimate": 1,
        "edge_fade": False,
        "axis_ratio": 1.0,
        "surface_preset": "matte",
        "relief": 1.0,
    }
    depth_worker = DepthVisualWorker(snapshot, {})
    depth_out = []
    depth_worker.ok.connect(depth_out.append)
    depth_worker.run()
    assert depth_out
    assert seen_shapes and max(seen_shapes[0]) <= 512

    # Compare ROI crop cache avoids re-demosaicing / re-cropping across methods.
    _ROI_CROP_CACHE.clear()
    dng1 = tmp_path / "f1.dng"
    dng2 = tmp_path / "f2.dng"
    write_linear_dng(dng1, _linear_pattern(256, 320, 0), meta)
    write_linear_dng(dng2, _linear_pattern(256, 320, 500), meta)
    s1 = scan_source(str(dng1), header_only=True, linear=True)[0]
    s2 = scan_source(str(dng2), header_only=True, linear=True)[0]
    stack = [s1, s2]

    preview = PreviewWorker(
        images=stack,
        methods=("openfocus_a", "dct"),
        per_method={"openfocus_a": {"radius": 3}, "dct": {}},
        shared={"thread_count": 1, "use_gpu": False, "alignment": "none"},
        region=(16, 16, 80, 80),
        roi_only=True,
    )
    materialize_calls = []
    import core.compare_worker as cw
    orig_materialize = cw.materialize_frames

    def spy_materialize(frames, should_cancel):
        materialize_calls.append(len(frames))
        return orig_materialize(frames, should_cancel)

    monkeypatch.setattr(cw, "materialize_frames", spy_materialize)
    out1 = preview._fuse("openfocus_a")
    out2 = preview._fuse("dct")
    assert out1 is not None and out2 is not None
    # Union ROI crop was materialized and cached on the first method; dct reused it.
    assert len(materialize_calls) == 1


def test_linear_dng_annotated_dirty_strip_zero_diff_parity():
    from controllers.output_manager import OutputRecord, _linear_dng_annotated_image
    from utils import scalebar, watermark

    linear = _linear_pattern(180, 240)
    meta = _camera_meta()
    record = OutputRecord.create(linear, "test.dng", kind="fusion")
    record.linear_dng_metadata = meta
    scale_cfg = {
        "px_um": 2.0,
        "position": "bottom-right",
        "color": "white",
    }
    watermark_cfg = {
        "text": "OpenFocus",
        "opacity": 0.3,
        "size": 4.0,
        "color": "white",
        "angle": -25.0,
        "density": "standard",
    }
    state = {"labels": None, "scale": scale_cfg, "watermark": watermark_cfg}

    class NoLabels:
        def _draw_for(self, image, *_a, **_kw):
            return image, ""

        def prepare_bgr_image(self, _target, image, *_a, **_kw):
            return image

    fast = _linear_dng_annotated_image(record, NoLabels(), state)

    # Compute full-frame reference using the exact same single-pixel roundtrip mapping.
    from utils.linear_dng import _RGB_TO_XYZ
    display = develop_linear(linear, meta)
    painted = scalebar.burn(display, scale_cfg, strict=True)
    painted = watermark.burn(painted, watermark_cfg)
    changed = np.any(painted != display, axis=2)
    expected = linear.copy()
    matrix = np.asarray(meta.color_matrix, dtype=np.float64) @ _RGB_TO_XYZ
    matrix /= matrix.sum(axis=1)[:, None]
    wb = 1.0 / np.asarray(meta.as_shot_neutral, dtype=np.float64)
    wb /= wb.min()
    rgb = painted[changed, ::-1].astype(np.float64) / 65535.0
    rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    camera = (rgb @ matrix.T) / wb
    expected[changed] = np.rint(np.clip(camera[:, ::-1], 0, 1) * 65535).astype(np.uint16)

    np.testing.assert_array_equal(fast, expected)


def test_streaming_float32_tiff_and_output_manager_batch_dng(qapp, tmp_path):
    from controllers.output_manager import OutputManager
    from tests.test_batch_export_contract import host
    from utils.image_utils import imwrite_float32_tiff

    src = _linear_pattern(96, 128)
    out_streamed = tmp_path / "streamed32.tif"
    assert imwrite_float32_tiff(str(out_streamed), src)
    with tifffile.TiffFile(out_streamed) as tif:
        arr = tif.asarray()
    assert arr.dtype == np.float32
    expected = np.clip(src.astype(np.float32) / np.float32(65535.0), 0.0, 1.0)[..., ::-1]
    np.testing.assert_allclose(arr, expected, atol=1e-6)

    dng = tmp_path / "batch_fused.dng"
    write_linear_dng(dng, _linear_pattern(64, 64), _camera_meta())
    window = host(qapp)
    window.slider_smooth = window.combo_fusion = window.combo_align = window.btn_reset = None
    manager = OutputManager(window)
    manager.display_specific_fusion_result = lambda _img: None
    added = manager.add_batch_outputs([str(dng)])
    assert added == 1
    record = manager.record_for_row(0)
    assert record is not None
    assert record.linear_dng_metadata is not None


def test_batch_converter_raw_develop_half_size_icc_and_cfa_estimate(tmp_path, monkeypatch):
    from PIL import Image

    from core import batch_converter as converter

    class FakeHeader:
        sizes = SimpleNamespace(raw_width=6000, raw_height=4000)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def open_file(self, _p):
            pass

    monkeypatch.setattr(converter.image_loader.rawpy, "RawPy", FakeHeader)
    cfa_tags = [(33421, "H", 2, (2, 2), False), (33422, "B", 4, (0, 1, 1, 2), False)]
    for ext_raw in (".arw", ".nef"):
        cfa_raw = tmp_path / f"shot{ext_raw}"
        tifffile.imwrite(cfa_raw, np.zeros((4, 4), dtype=np.uint16), photometric=32803, extratags=cfa_tags)
        ram_dng, disk_dng = converter.estimate_job(str(cfa_raw), ext=".dng")
        assert ram_dng < 250 * 1024**2
        assert disk_dng < 60 * 1024**2
    for ext_opaque in (".cr2", ".raf"):
        opaque_raw = tmp_path / f"opaque{ext_opaque}"
        opaque_raw.write_bytes(b"RAWDATA")
        ram_lin, disk_lin = converter.estimate_job(str(opaque_raw), ext=".dng")
        assert ram_lin >= 6000 * 4000 * 20
        assert disk_lin >= 6000 * 4000 * 6 + 16 * 1024**2

    seen_postprocess = []

    class FakeRaw:
        sizes = SimpleNamespace(width=6000, height=4000, flip=0, pixel_aspect=1.0)
        raw_type = converter.image_loader.rawpy.RawType.Flat
        num_colors = 3
        raw_pattern = np.array([[0, 1], [1, 2]])
        camera_whitebalance = [2.0, 1.0, 1.5, 1.0]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def postprocess(self, **kwargs):
            seen_postprocess.append(kwargs)
            return np.full((2000, 3000, 3), 24000, dtype=np.uint16)

    src_arw = tmp_path / "photo.arw"
    src_arw.write_bytes(b"RAW")
    from contextlib import contextmanager

    @contextmanager
    def fake_open_raw(p, _c, **_kw):
        with FakeRaw() as raw:
            yield raw, p

    monkeypatch.setattr("core.raw_develop.open_raw_with_dng_fallback", fake_open_raw)

    cfg = RawDevelopSettings(wb_mode="daylight", exposure_ev=0.5, output_color="adobe")
    out_dir = tmp_path / "conv_out"
    out_dir.mkdir()
    out_jpg = converter.convert_one(
        str(src_arw),
        str(out_dir),
        ".jpg",
        max_edge=1200,
        raw_settings=cfg,
        _admitted=True,
    )
    assert seen_postprocess and seen_postprocess[0]["half_size"] is True
    assert seen_postprocess[0]["exp_shift"] == pytest.approx(2.0 ** 0.5, rel=1e-4)
    with Image.open(out_jpg) as img:
        assert img.size == (1200, 800)
        assert img.info.get("icc_profile") == icc_profile_for_output_color("adobe")


def test_batch_worker_split_dng_avoids_redundant_scan(tmp_path, monkeypatch):
    from core.workers import BatchWorker

    src_dir = tmp_path / "split_raw"
    src_dir.mkdir()
    p1 = src_dir / "IMG_1.dng"
    p2 = src_dir / "IMG_2.dng"
    write_linear_dng(p1, _linear_pattern(48, 48, 0), _camera_meta())
    write_linear_dng(p2, _linear_pattern(48, 48, 200), _camera_meta())

    def fail_common_icc(_paths):
        raise AssertionError("split DNG batch must not call common_icc_profile")

    monkeypatch.setattr("core.image_loader.common_icc_profile", fail_common_icc)

    worker = BatchWorker(
        folder_paths=[],
        output_type="custom",
        output_path=str(tmp_path / "out_dng"),
        processing_settings={
            "format": "dng",
            "fusion_method": "openfocus_a",
            "alignment": "none",
            "save_aligned": False,
        },
        import_mode="single_folder",
        split_method="count",
        split_param=2,
        single_folder_images_with_times=[
            (str(p1), None, 1.0, "IMG_1.dng"),
            (str(p2), None, 2.0, "IMG_2.dng"),
        ],
    )
    results = []
    worker.finished.connect(results.append)
    worker.run()
    assert len(results) == 1
    assert results[0]["counts"]["success"] == 1
    assert results[0]["outputs"][0].lower().endswith(".dng")


def test_cli_raw_flags_and_companion_jpeg_filtering(tmp_path):
    from PIL import Image

    from core.cli import _list_folder_images, run_cli
    from core.image_loader import ImageStackLoader

    folder = tmp_path / "mixed"
    folder.mkdir()
    dng1 = folder / "IMG_0001.dng"
    dng2 = folder / "IMG_0002.dng"
    jpg1 = folder / "IMG_0001.JPG"
    jpg2 = folder / "IMG_0002.jpeg"
    unpaired = folder / "IMG_0003.jpg"

    write_linear_dng(dng1, _linear_pattern(64, 64, 0), _camera_meta())
    write_linear_dng(dng2, _linear_pattern(64, 64, 300), _camera_meta())
    Image.new("RGB", (64, 64), (10, 20, 30)).save(jpg1)
    Image.new("RGB", (64, 64), (10, 20, 30)).save(jpg2)
    Image.new("RGB", (64, 64), (40, 50, 60)).save(unpaired)

    loader = ImageStackLoader()
    all_files = _list_folder_images(str(folder), loader, skip_companion_jpeg=False)
    assert len(all_files) == 5
    filtered = _list_folder_images(str(folder), loader, skip_companion_jpeg=True)
    assert [os.path.basename(p) for p in filtered] == ["IMG_0001.dng", "IMG_0002.dng", "IMG_0003.jpg"]

    assert run_cli(["--input", str(dng1), str(dng2), "--output", str(tmp_path / "bad.png"), "--raw-exposure", "5.0"]) == 2

    native_folder = tmp_path / "native_mixed"
    native_folder.mkdir()
    write_linear_dng(native_folder / "A.dng", _linear_pattern(64, 64, 0), _camera_meta())
    write_linear_dng(native_folder / "B.dng", _linear_pattern(64, 64, 250), _camera_meta())
    Image.new("RGB", (64, 64)).save(native_folder / "A.JPG")
    Image.new("RGB", (64, 64)).save(native_folder / "B.jpeg")

    # Overwriting a companion JPEG suppressed by --prefer-raw must still be blocked.
    assert run_cli(["--input", str(folder), "--output", str(jpg1), "--prefer-raw"]) == 2

    from utils.image_utils import srgb_icc_profile

    out_tif = tmp_path / "native_adobe.tif"
    rc = run_cli([
        "--native-raw",
        "--input", str(native_folder),
        "--output", str(out_tif),
        "--experimental", "--method", "guided_filter",
        "--cpu", "--threads", "1", "--no-exposure-match",
        "--raw-exposure", "0.5",
        "--raw-color-space", "adobe",
    ])
    assert rc == 0
    with tifffile.TiffFile(out_tif) as tif:
        assert tif.pages[0].tags[34675].value == srgb_icc_profile()
    assert load_raw_develop_settings().exposure_ev == 0.0

    assert run_cli([
        "--input", str(folder),
        "--output", str(tmp_path / "out.png"),
        "--prefer-raw",
        "--raw-wb", "daylight",
        "--dry-run",
    ]) == 0

    with override_raw_develop_settings(RawDevelopSettings(wb_mode="daylight", exposure_ev=-0.5)):
        active = load_raw_develop_settings()
        assert active.wb_mode == "daylight"
        assert active.exposure_ev == -0.5
    assert load_raw_develop_settings().is_default()


def test_retouch_stroke_resolves_lazy_source_at_most_once(tmp_path, monkeypatch):
    from PIL import Image

    from core.render_context import build_render_context
    from core.source_frames import SourceFrame, scan_source
    from utils.retouch import RetouchDocument

    src_path = tmp_path / "frame_00.tif"
    src_arr = np.full((256, 256, 3), 190, dtype=np.uint8)
    Image.fromarray(src_arr).save(src_path)
    frame = scan_source(str(src_path), header_only=True)[0]
    base = np.full((256, 256, 3), 40, dtype=np.uint8)
    ctx = build_render_context([frame], base, filenames=["frame_00.tif"], algorithm="test")
    doc = RetouchDocument(base, ctx)

    calls = [0]
    orig_full = SourceFrame.full_resolution

    def spy_full(self, *args, **kwargs):
        calls[0] += 1
        return orig_full(self, *args, **kwargs)

    monkeypatch.setattr(SourceFrame, "full_resolution", spy_full)

    doc.set_frame(0)
    doc.set_brush(diameter=40, hardness=0.8, opacity=1.0)
    assert doc.begin_stroke(40, 40)
    doc.stroke_to(160, 140)
    doc.end_stroke()

    assert calls[0] <= 1
    assert np.any(doc.working[140, 160] > 40)


def test_linear_dng_annotated_falls_back_when_scale_lacks_px_um(monkeypatch):
    from controllers import output_manager as om

    linear = _linear_pattern(32, 32)
    meta = _camera_meta()
    record = om.OutputRecord.create(linear, "fallback.dng", kind="fusion")
    record.linear_dng_metadata = meta

    class NoLabels:
        def prepare_bgr_image(self, _target, img, *_a, **_kw):
            return img.copy()

    burned = []

    def fake_burn(img, cfg, *, strict=False):
        burned.append(img.shape)
        out = img.copy()
        out[2, 2] = (65535, 65535, 65535)
        return out

    monkeypatch.setattr(om.scalebar, "burn", fake_burn)
    res = om._linear_dng_annotated_image(
        record, NoLabels(), {"labels": False, "scale": {"color": "auto"}}
    )
    assert burned == [(32, 32, 3)]
    assert not np.array_equal(res[2, 2], linear[2, 2])


def test_raw_develop_linear_dng_tags_active_area_and_highlight_clip(tmp_path):
    from core.raw_develop import _render_from_linear_entry, _try_extract_linear_dng_preview_entry

    clear_raw_develop_preview_cache()
    h, w = 96, 128
    raw_img = np.full((h, w, 3), 2400, dtype=np.uint16)
    # Place distinct non-zero values inside ActiveArea [8:88, 12:120], BlackLevel=1000.
    raw_img[8:88, 12:120] = np.array([1500, 3500, 5500], dtype=np.uint16)
    dng_path = tmp_path / "tagged_linear.dng"
    tags = [
        (50706, 1, 4, (1, 4, 0, 0)),
        (50714, 5, 3, (1000, 1, 1000, 1, 1000, 1)),   # Rational BlackLevel
        (50717, 4, 1, 4095),                          # Scalar WhiteLevel
        (50721, 10, 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)),
        (50728, 5, 3, (1, 2, 1, 1, 2, 3)),
        (50829, 4, 4, (8, 12, 88, 120)),              # ActiveArea
        (50719, 5, 2, (4, 1, 4, 1)),                  # DefaultCropOrigin
        (50720, 5, 2, (100, 1, 72, 1)),               # DefaultCropSize (width=100, height=72)
    ]
    with tifffile.TiffWriter(dng_path) as tw:
        tw.write(
            raw_img,
            photometric=34892,
            subfiletype=0,
            extratags=tags,
        )

    entry = _try_extract_linear_dng_preview_entry(str(dng_path), max_edge=64)
    assert entry is not None
    # Active crop height=72, width=100 -> scaled to max_edge=64 -> (46, 64, 3).
    assert entry.linear_rgb.shape == (46, 64, 3)
    # Channel 0 after subtracting BlackLevel 1000 from 1500 over (4095-1000)=3095.
    assert float(entry.linear_rgb[0, 0, 0]) == pytest.approx(500.0 / 3095.0, abs=1e-3)

    # Highlight clipping must clamp camera channels at [0, 1] before color matrix.
    clip_img = _render_from_linear_entry(
        entry, RawDevelopSettings(exposure_ev=2.5, highlight_mode="clip")
    )
    unclip_img = _render_from_linear_entry(
        entry, RawDevelopSettings(exposure_ev=2.5, highlight_mode="unclip")
    )
    assert clip_img.shape == unclip_img.shape
    assert np.all(clip_img <= 255)

    # Non-unity DefaultScale must safely fall back to full rawpy decode (None).
    scaled_path = tmp_path / "non_unit_scale.dng"
    tags_scaled = tags + [(50718, 5, 2, (2, 1, 1, 1))]
    with tifffile.TiffWriter(scaled_path) as tw:
        tw.write(
            raw_img,
            photometric=34892,
            subfiletype=0,
            extratags=tags_scaled,
        )
    assert _try_extract_linear_dng_preview_entry(str(scaled_path), max_edge=64) is None


def test_compare_roi_cache_validates_lazy_source_on_stale_file(qapp, tmp_path):
    from core.compare_worker import PreviewWorker, _ROI_CROP_CACHE
    from core.source_frames import scan_source

    _ROI_CROP_CACHE.clear()
    meta = _camera_meta()
    dng1 = tmp_path / "c1.dng"
    dng2 = tmp_path / "c2.dng"
    write_linear_dng(dng1, _linear_pattern(256, 320, 0), meta)
    write_linear_dng(dng2, _linear_pattern(256, 320, 300), meta)
    stack = [
        scan_source(str(dng1), header_only=True, linear=True)[0],
        scan_source(str(dng2), header_only=True, linear=True)[0],
    ]
    worker = PreviewWorker(
        images=stack,
        methods=("openfocus_a", "dct"),
        per_method={"openfocus_a": {"radius": 3}, "dct": {}},
        shared={"thread_count": 1, "use_gpu": False, "alignment": "none"},
        region=(16, 16, 80, 80),
        roi_only=True,
    )
    assert worker._fuse("openfocus_a") is not None
    assert len(_ROI_CROP_CACHE) == 2

    dng1.unlink()
    with pytest.raises(OSError):
        worker._fuse("dct")
    assert id(stack[0]) not in _ROI_CROP_CACHE
    assert len(_ROI_CROP_CACHE) == 1


def test_retouch_display_proxy_keeps_full_valid_mask_and_clears_on_release(qapp):
    from core.render_context import SourceFrame as CtxSourceFrame
    from dialogs.retouch import _SourceWorker, _release_dialog_buffers

    src0 = np.full((128, 128, 3), 120, dtype=np.uint8)
    src0[:10, :] = 0
    ctx_frame = CtxSourceFrame("f0", "", src0, aligned=True)

    proxy_worker = _SourceWorker(ctx_frame, 0, 1, None, None, display_edge=32, proxy_only=True)
    proxy_worker.run()
    assert proxy_worker.valid is None
    assert proxy_worker.display_valid is not None
    assert max(proxy_worker.display_valid.shape[:2]) == 32

    full_worker = _SourceWorker(ctx_frame, 0, 2, None, None, display_edge=32, proxy_only=False)
    full_worker.run()
    assert full_worker.pixels.shape == (128, 128, 3)
    assert full_worker.valid is not None and full_worker.valid.shape == (128, 128)
    assert full_worker.display_valid is not None and max(full_worker.display_valid.shape[:2]) == 32

    stub = SimpleNamespace(
        _closing=False,
        _source_worker=None,
        doc=None,
        record=None,
        _display_proxy_cache={0: (src0, None)},
        _display_proxy_cache_bytes=src0.nbytes,
    )
    _release_dialog_buffers(lambda: stub)
    assert stub._display_proxy_cache == {}
    assert stub._display_proxy_cache_bytes == 0


def test_depth_worker_proxy_ignores_embedded_thumb_and_builds_alignment_mask(qapp, tmp_path):
    from core.source_frames import scan_source
    from dialogs.depthmap import DepthWorker
    from utils.linear_dng import _write_linear_dng_atomic

    meta = _camera_meta()
    pixels = np.broadcast_to(np.array([[[2500, 4900, 8100]]], np.uint16), (96, 1600, 3))
    thumb_flat = np.full((48, 800, 3), 96, np.uint8)
    y, x = np.indices(thumb_flat.shape[:2])
    thumb_checker = np.where(((x // 3 + y // 3) % 2) == 0, 15, 230)[..., None]
    thumb_checker = np.broadcast_to(thumb_checker, thumb_flat.shape).astype(np.uint8)

    p1 = tmp_path / "a.dng"
    p2 = tmp_path / "b.dng"
    _write_linear_dng_atomic(p1, pixels, meta, display_preview=thumb_flat)
    _write_linear_dng_atomic(p2, pixels, meta, display_preview=thumb_checker)

    frames = [scan_source(str(p), linear=True, header_only=True)[0] for p in (p1, p2)]
    worker = DepthWorker(frames, "dct", use_gpu=False)
    worker.registration_settings = {"thread_count": 1}
    outputs = []
    worker.ok.connect(outputs.append)
    worker.run()
    assert len(outputs) == 1
    assert int(np.count_nonzero(outputs[0] > 0.5)) == 0

    t1 = tmp_path / "t1.dng"
    t2 = tmp_path / "t2.dng"
    _write_linear_dng_atomic(t1, _linear_pattern(96, 1600, 0), meta)
    _write_linear_dng_atomic(t2, np.roll(_linear_pattern(96, 1600, 150), 12, axis=1), meta)
    tex_frames = [scan_source(str(p), linear=True, header_only=True)[0] for p in (t1, t2)]
    worker_ecc = DepthWorker(tex_frames, "dct", use_gpu=False)
    worker_ecc.alignment = "ecc"
    worker_ecc.registration_settings = {
        "thread_count": 1,
        "registration_parameters": {"auto_crop": False},
    }
    ecc_out = []
    worker_ecc.ok.connect(ecc_out.append)
    worker_ecc.run()
    assert len(ecc_out) == 1
    assert worker_ecc.valid_mask is not None
    assert worker_ecc.valid_mask.shape == (96, 1600)


def test_linear_dng_annotated_multiband_labels_and_scalebar_kwarg(monkeypatch):
    from controllers import output_manager as om
    from controllers.label_manager import LabelManager
    from utils import linear_dng as ldng
    from utils.label_model import Label
    from utils.linear_dng import _RGB_TO_XYZ

    linear = np.full((512, 640, 3), 16000, dtype=np.uint16)
    mat = np.linalg.inv(_RGB_TO_XYZ)
    meta = LinearDNGMetadata(tuple(map(tuple, mat)), (1.0, 1.0, 1.0), "QA", "QA Camera")
    record = om.OutputRecord.create(linear, "multiband.dng", kind="fusion")
    record.linear_dng_metadata = meta

    labels = LabelManager(SimpleNamespace())
    for text, y in (("Top label", 90), ("Bottom label", 410)):
        label = Label.from_dict({
            "target": "output",
            "output_id": record.output_id,
            "format": text,
            "text": text,
            "x_location": 40,
            "y_location": y,
            "font_size": 22,
            "transparent_bg": True,
        })
        labels.labels.add(label)
    state = {
        "labels": [label.to_dict() for label in labels.labels],
        "scale": {"px_um": 2.0, "position": "bottom-right", "color": "white"},
        "watermark": None,
    }

    develop_calls = []
    orig_dev = ldng.develop_linear

    def spy_dev(arr, m, **kwargs):
        develop_calls.append(arr.shape[:2])
        return orig_dev(arr, m, **kwargs)

    monkeypatch.setattr("utils.linear_dng.develop_linear", spy_dev)
    res = om._linear_dng_annotated_image(record, labels, state)
    assert develop_calls and all(h < 512 for h, _w in develop_calls)
    changed = np.any(res != linear, axis=2)
    assert changed[:150].any() and changed[350:].any()


def test_live_preview_preserves_cleanup_and_handles_four_channel_exposure(tmp_path):
    from PIL import Image

    from core.live_preview import (
        LivePreviewRequest,
        LivePreviewSession,
        _apply_proxy_exposure,
        _inspect_processed_frame,
        extract_cached_transforms,
    )
    from core.registration import PerspectiveWarp
    from core.source_frames import _ExposureGain, process_frame, scan_source

    p1 = tmp_path / "c1.png"
    p2 = tmp_path / "c2.png"

    arr = np.full((64, 64, 3), 200, dtype=np.uint8)
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)
    f1 = scan_source(str(p1), header_only=True)[0]
    f2 = scan_source(str(p2), header_only=True)[0]

    calls = [0]

    def custom_cleanup(img):
        calls[0] += 1
        out = img.copy()
        out[:, :] = (10, 220, 30)
        return out

    c1 = process_frame(f1, custom_cleanup)
    c2 = process_frame(f2, custom_cleanup)
    warp2 = PerspectiveWarp(
        matrix=tuple(np.eye(3, dtype=np.float64).ravel()),
        matrix_dtype="float64",
        dsize=(64, 64),
        source=c2,
    )
    w2 = process_frame(c2, warp2)

    base2, stages2, _exp2, ok2 = _inspect_processed_frame(w2)
    assert ok2 is True
    assert base2 is c2
    assert len(stages2) == 1 and stages2[0][0] == "perspective"
    assert extract_cached_transforms([c1, w2]) is not None

    session = LivePreviewSession([c1, c2], size=64, align_method="none")
    rendered = session.render(LivePreviewRequest(method="openfocus_a"))
    assert rendered.image_bgr.size > 0
    assert calls[0] >= 2

    # 4-channel tuple gain must preserve alpha across uint8 and uint16.
    for dtype, val in ((np.uint8, 100), (np.uint16, 10000)):
        rgba = np.full((16, 16, 4), val, dtype=dtype)
        rgba[:, :, 3] = 77 if dtype == np.uint8 else 12345
        proc = _ExposureGain((1.5, 1.0, 0.5), None, None)
        scaled = _apply_proxy_exposure(rgba, proc, is_linear=False)
        assert np.all(scaled[:, :, 3] == rgba[:, :, 3])
        assert int(scaled[0, 0, 0]) > int(rgba[0, 0, 0])
        assert int(scaled[0, 0, 2]) < int(rgba[0, 0, 2])


def test_batch_converter_non_cfa_dng_estimate_and_streamed_float_tiff_dtypes(tmp_path, monkeypatch):
    from core import batch_converter as converter
    from utils.image_utils import imwrite_float32_tiff

    class HeaderOnlyRaw:
        sizes = SimpleNamespace(raw_width=1944, raw_height=1296)
        num_colors = 3
        color_desc = b"RGBG"

        @property
        def raw_type(self):
            raise AssertionError("estimate_job must never access raw_type (unpacks sensor)")

        @property
        def raw_pattern(self):
            raise AssertionError("estimate_job must never access raw_pattern (unpacks sensor)")

        def unpack(self):
            raise AssertionError("estimate_job must never unpack sensor")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def open_file(self, _p):
            pass

    monkeypatch.setattr(converter.image_loader.rawpy, "RawPy", HeaderOnlyRaw)
    fake_sraw = tmp_path / "non_cfa_sraw.cr2"
    fake_sraw.write_bytes(b"RAWDATA")
    ram_sraw, disk_sraw = converter.estimate_job(str(fake_sraw), ext=".dng")
    assert ram_sraw >= 1944 * 1296 * 20
    assert disk_sraw >= 1944 * 1296 * 6 + 16 * 1024**2

    HeaderOnlyRaw.sizes = SimpleNamespace(raw_width=6000, raw_height=4000)
    ram_24m, disk_24m = converter.estimate_job(str(fake_sraw), ext=".dng")
    assert ram_24m >= 6000 * 4000 * 20
    assert disk_24m >= 144_000_000

    for dtype in (np.float16, np.float64):
        src = np.linspace(0.0, 1.0, 64 * 48 * 3, dtype=dtype).reshape(64, 48, 3)
        out = tmp_path / f"stream_{dtype.__name__}.tif"
        assert imwrite_float32_tiff(str(out), src)
        with tifffile.TiffFile(out) as tif:
            loaded = tif.asarray()
        assert loaded.dtype == np.float32
        np.testing.assert_allclose(loaded, src.astype(np.float32)[..., ::-1], atol=1e-3)


def test_raw_develop_apply_refreshes_only_active_and_updates_camera_linear(qapp, tmp_path, monkeypatch):
    from core.source_frames import ensure_display_preview, scan_source
    from dialogs.raw_develop import RawDevelopDialog
    from utils.linear_dng import _write_linear_dng_atomic

    meta = _camera_meta()
    p0 = tmp_path / "f0.dng"
    p1 = tmp_path / "f1.dng"
    _write_linear_dng_atomic(
        p0,
        _linear_pattern(96, 128, 0),
        meta,
        display_preview=np.full((48, 64, 3), 50, dtype=np.uint8),
    )
    _write_linear_dng_atomic(
        p1,
        _linear_pattern(96, 128, 300),
        meta,
        display_preview=np.full((48, 64, 3), 50, dtype=np.uint8),
    )

    f0 = scan_source(str(p0), header_only=True, linear=True)[0]
    f1 = scan_source(str(p1), header_only=True, linear=True)[0]
    seen_paths = []
    import dialogs.raw_develop as drd
    from utils import linear_dng as ldng

    orig_load_linear = ldng.load_linear_raw

    def spy_load_linear(path, *args, **kwargs):
        seen_paths.append(os.fspath(path))
        return orig_load_linear(path, *args, **kwargs)

    monkeypatch.setattr(ldng, "load_linear_raw", spy_load_linear)

    window = SimpleNamespace(
        raw_images=[f0, f1],
        base_images=[f0, f1],
        current_display_index=0,
        source_revision=0,
        stack_images=[None, None],
        _bounded_source_previews={},
        _bounded_source_scores={},
        _bounded_source_preview_bytes=0,
        _source_pixmap_lru=[],
        _source_display_key=None,
    )

    ev1 = RawDevelopSettings(exposure_ev=1.0)
    RawDevelopDialog._refresh_parent_source_frames(None, window, ev1)
    # Only the active frame (f0) was refreshed synchronously; non-active f1 was invalidated.
    assert seen_paths == [str(p0)]
    assert f1.preview is None and f1.preview_is_available is False
    assert f0.preview is not None and f0.preview_is_display is True
    with override_raw_develop_settings(ev1):
        actual = ensure_display_preview(f0).copy()
    pixels0, meta0 = orig_load_linear(str(p0))
    expected = develop_linear(pixels0, meta0, develop_settings=ev1)
    np.testing.assert_array_equal(actual, expected)
    assert callable(getattr(drd.RawDevelopDialog, "_refresh_parent_source_frames"))


def test_compare_roi_cache_invalidates_on_raw_develop_apply_and_skips_oversized_streaming(
    qapp, tmp_path, monkeypatch
):
    import core.compare_worker as cw
    from core.compare_worker import PreviewWorker, _ROI_CROP_CACHE, _roi_cache_get, _roi_cache_put
    from core.source_frames import scan_source
    from utils.linear_dng import _write_linear_dng_atomic

    _ROI_CROP_CACHE.clear()
    meta = _camera_meta()
    p1 = tmp_path / "cmp0.dng"
    p2 = tmp_path / "cmp1.dng"
    _write_linear_dng_atomic(p1, _linear_pattern(256, 320, 0), meta)
    _write_linear_dng_atomic(p2, _linear_pattern(256, 320, 400), meta)
    stack = [scan_source(str(p), header_only=True)[0] for p in (p1, p2)]

    def run_roi():
        worker = PreviewWorker(
            images=stack,
            methods=("dct",),
            per_method={"dct": {"kernel_size": 5}},
            shared={"thread_count": 1, "use_gpu": False, "alignment": "none"},
            region=(120, 100, 64, 48),
            roi_only=True,
        )
        out = worker._fuse("dct")
        assert out is not None
        return out

    with override_raw_develop_settings(RawDevelopSettings(exposure_ev=0.0)):
        out_0 = run_roi()
        assert len(_ROI_CROP_CACHE) == 2

    with override_raw_develop_settings(RawDevelopSettings(exposure_ev=1.0)):
        out_1 = run_roi()
    assert not np.array_equal(out_0, out_1)

    # Weakref eviction must only remove the matching reference under lock.
    class TempObj:
        pass

    _ROI_CROP_CACHE.clear()
    temp = TempObj()
    _roi_cache_put(temp, (0, 0, 8, 8), np.zeros((8, 8, 3), dtype=np.uint8))
    cw._evict_dead_roi_entry(object(), id(temp))
    assert id(temp) in _ROI_CROP_CACHE
    assert _roi_cache_get(temp, (0, 0, 8, 8)) is not None

    # Streaming method whose partial ROI exceeds _ROI_CROP_CACHE_MAX_BYTES skips materialization.
    _ROI_CROP_CACHE.clear()
    monkeypatch.setattr(cw, "_ROI_CROP_CACHE_MAX_BYTES", 1024)
    materialize_calls = [0]
    orig_mat = cw.materialize_frames

    def spy_mat(frames, cancel):
        materialize_calls[0] += 1
        return orig_mat(frames, cancel)

    monkeypatch.setattr(cw, "materialize_frames", spy_mat)
    with override_raw_develop_settings(RawDevelopSettings(exposure_ev=0.0)):
        out_stream = run_roi()
    assert out_stream is not None
    assert materialize_calls[0] == 0
    assert len(_ROI_CROP_CACHE) == 0


def test_depth_worker_enters_half_size_developed_raw_sensor_branch(qapp, tmp_path, monkeypatch):
    from contextlib import contextmanager
    import dialogs.depthmap as dm
    from core.source_frames import scan_source
    from dialogs.depthmap import DepthWorker
    from utils.linear_dng import _rationals

    height, width = 256, 3072
    matrix = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tags = [
        (271, "s", 0, "QA", False),
        (272, "s", 0, "QA Camera", False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "QA Camera", False),
        (50710, "B", 3, (0, 1, 2), False),
        (50711, "H", 1, 1, False),
        (50713, "H", 2, (1, 1), False),
        (50714, "H", 1, 512, False),
        (50717, "I", 1, 16383, False),
        (50721, "2i", 9, _rationals(matrix, signed=True), False),
        (50728, "2I", 3, _rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
    ]
    y = np.arange(height, dtype=np.uint16)[:, None]
    x = np.arange(width, dtype=np.uint16)[None, :]
    files = []
    for idx in range(2):
        p = tmp_path / f"bayer_{idx}.dng"
        sensor = 512 + (y * (17 + idx) + x * (11 + idx)) % 8000
        tifffile.imwrite(p, sensor, photometric=32803, extratags=tags)
        files.append(p)

    frames = [scan_source(str(p), header_only=True)[0] for p in files]
    import core.raw_develop as crd

    half_size_calls = []
    orig_open = crd.open_raw_with_dng_fallback

    @contextmanager
    def spy_open(path, cfg, **_kw):
        with orig_open(path, cfg, **_kw) as (raw, opened):
            orig_pp = raw.postprocess

            class ProxyRaw:
                def __getattr__(self, name):
                    return getattr(raw, name)

                def postprocess(self, **kwargs):
                    half_size_calls.append(kwargs.get("half_size"))
                    return orig_pp(**kwargs)

            yield ProxyRaw(), opened

    monkeypatch.setattr(crd, "open_raw_with_dng_fallback", spy_open)
    monkeypatch.setattr(
        dm.DepthWorker,
        "_build_proxy_frames",
        dm.DepthWorker._build_proxy_frames,
    )
    worker = DepthWorker(frames, "dct", use_gpu=False)
    worker.registration_settings = {"thread_count": 1}
    outputs = []
    worker.ok.connect(outputs.append)
    worker.run()
    assert len(outputs) == 1
    assert outputs[0].shape == (height, width)
    assert half_size_calls == [True, True]


@pytest.mark.parametrize("linear_mode", [False, True])
def test_raw_develop_apply_navigation_avoids_stale_embedded_preview(qapp, tmp_path, linear_mode):
    from core.source_frames import ensure_display_preview, scan_source
    from core.source_previews import SourcePreviewWorker
    from dialogs.raw_develop import RawDevelopDialog
    from utils.linear_dng import _write_linear_dng_atomic, load_linear_raw

    meta = _camera_meta()
    p0 = tmp_path / "nav0.dng"
    p1 = tmp_path / "nav1.dng"
    embedded_thumb = np.full((48, 64, 3), (45, 70, 100), dtype=np.uint8)
    _write_linear_dng_atomic(p0, _linear_pattern(96, 128, 0), meta, display_preview=embedded_thumb)
    _write_linear_dng_atomic(p1, _linear_pattern(96, 128, 0), meta, display_preview=embedded_thumb)

    frames = [scan_source(str(p), linear=linear_mode)[0] for p in (p0, p1)]
    embedded = ensure_display_preview(frames[1]).copy()
    assert frames[1].preview_is_available and frames[1].preview_is_display

    window = SimpleNamespace(
        raw_images=frames,
        base_images=frames,
        current_display_index=0,
        source_revision=0,
        stack_images=[None, None],
        _bounded_source_previews={},
        _bounded_source_scores={},
        _bounded_source_preview_bytes=0,
        _source_pixmap_lru=[],
        _source_display_key=None,
    )
    ev1 = RawDevelopSettings(exposure_ev=1.0)
    RawDevelopDialog._refresh_parent_source_frames(None, window, ev1)
    assert frames[1].preview is None
    assert frames[1].preview_is_available is False
    assert getattr(frames[1], "_raw_develop_dirty", False) is True

    with override_raw_develop_settings(ev1):
        active = ensure_display_preview(frames[0]).copy()
        worker = SourcePreviewWorker(frames, 1, [1], selected_display=True)
        ready, failed = [], []
        worker.ready.connect(lambda _req, idx, _id, _thumb: ready.append(idx))
        worker.failed.connect(lambda _req, err: failed.append(err))
        worker.run()
        assert ready == [1] and not failed
        selected = ensure_display_preview(frames[1]).copy()

    assert not np.array_equal(selected, embedded)
    np.testing.assert_array_equal(active, selected)
    if linear_mode:
        pixels, lin_meta = load_linear_raw(str(p1))
        expected = develop_linear(pixels, lin_meta, develop_settings=ev1)
        np.testing.assert_array_equal(selected, expected)


def test_batch_converter_dng_ram_admission_before_sensor_unpack(tmp_path, monkeypatch):
    from collections import namedtuple
    import rawpy
    from core import batch_converter as converter
    from core import resource_policy
    from utils.linear_dng import _rationals

    height, width = 128, 160
    matrix = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tags = [
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50713, "H", 2, (1, 1), False),
        (50714, "H", 1, 512, False),
        (50717, "I", 1, 16383, False),
        (50721, "2i", 9, _rationals(matrix, signed=True), False),
        (50728, "2I", 3, _rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
    ]
    sensor = np.full((height, width), 1024, dtype=np.uint16)
    src = tmp_path / "bayer_src.nef"
    tifffile.imwrite(src, sensor, photometric=32803, extratags=tags)

    native_raw = rawpy.RawPy
    events = []

    class TracedRaw(native_raw):
        def unpack(self):
            events.append("LibRaw.unpack")
            return super().unpack()

        @property
        def raw_type(self):
            events.append("raw_type")
            return super().raw_type

        @property
        def raw_pattern(self):
            events.append("raw_pattern")
            return super().raw_pattern

    def low_mem():
        events.append("memory_check")
        return 1

    def low_disk(_path):
        events.append("disk_check")
        return namedtuple("Usage", "total used free")(10**9, 10**9 - 1, 1)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(rawpy, "RawPy", TracedRaw)

    # 1. One-byte available RAM rejects before unpack.
    with monkeypatch.context() as mp:
        mp.setattr(converter, "available_memory_bytes", low_mem)
        with pytest.raises(converter.InsufficientMemoryError):
            converter.convert_one(str(src), str(out_dir), ".dng")
    assert events == ["memory_check"]

    # 2. Scheduler ProcessBudget (8 MiB max) rejects before unpack.
    events.clear()
    envelope = resource_policy.ProcessBudget(comfortable_ram=4 << 20, maximum_ram=8 << 20)
    with resource_policy.process_budget(envelope):
        res_mem = converter.convert_batch(
            [str(src)], str(out_dir), ".dng", lambda: False, lambda _i: None, lambda _p: None
        )
    assert res_mem["items"][0]["status"] == "failed"
    assert events == []

    # 3. One-byte destination disk rejects before unpack via convert_batch.
    events.clear()
    with monkeypatch.context() as mp:
        mp.setattr(converter, "disk_usage", low_disk)
        res_disk = converter.convert_batch(
            [str(src)], str(out_dir), ".dng", lambda: False, lambda _i: None, lambda _p: None
        )
    assert res_disk["items"][0]["status"] == "failed"
    assert events == ["disk_check"]


def test_compare_roi_cache_same_thread_gc_reentrancy():
    import gc
    import weakref
    from core import compare_worker as cw
    from core.source_frames import process_frame

    pixels = np.zeros((8, 8, 3), dtype=np.uint8)
    box = (0, 0, 8, 8)
    dead_ref = None

    class CollectOnSize(np.ndarray):
        @property
        def nbytes(self):
            if dead_ref is not None:
                assert cw._ROI_CROP_CACHE_LOCK.locked()
                gc.collect()
            return super().nbytes

    def make_cycle():
        owners = []

        def proc(img):
            assert owners
            return img

        f = process_frame(pixels, proc)
        owners.append(f)
        cw._roi_cache_put(f, box, pixels.view(CollectOnSize))
        return weakref.ref(f)

    was_enabled = gc.isenabled()
    gc.disable()
    cw.clear_roi_crop_cache()
    try:
        dead_ref = make_cycle()
        assert dead_ref() is not None and len(cw._ROI_CROP_CACHE) == 1
        live = process_frame(pixels, lambda img: img)
        cw._roi_cache_put(live, box, pixels)
        assert dead_ref() is None
        assert len(cw._ROI_CROP_CACHE) == 1
        np.testing.assert_array_equal(cw._roi_cache_get(live, box), pixels)
    finally:
        cw.clear_roi_crop_cache()
        if was_enabled:
            gc.enable()


def test_depth_worker_half_size_raw_checks_ram_admission_before_unpack(qapp, tmp_path, monkeypatch):
    import rawpy
    from core import resource_policy
    from core.source_frames import scan_source
    from dialogs.depthmap import DepthWorker
    from utils.linear_dng import _rationals

    height, width = 256, 3072
    matrix = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tags = [
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50713, "H", 2, (1, 1), False),
        (50714, "H", 1, 512, False),
        (50717, "I", 1, 16383, False),
        (50721, "2i", 9, _rationals(matrix, signed=True), False),
        (50728, "2I", 3, _rationals((0.55, 1.0, 0.62)), False),
        (50778, "H", 1, 21, False),
    ]
    sensor = np.full((height, width), 1024, dtype=np.uint16)
    files = []
    for idx in range(2):
        p = tmp_path / f"adm_{idx}.dng"
        tifffile.imwrite(p, sensor, photometric=32803, extratags=tags)
        files.append(p)
    frames = [scan_source(str(p), header_only=True)[0] for p in files]

    native_raw = rawpy.RawPy
    events = []

    class TracedRaw(native_raw):
        def unpack(self):
            events.append("LibRaw.unpack")
            return super().unpack()

    def deny_mem(_required, *_a, **_kw):
        events.append("memory_check")
        raise resource_policy.ResourceLimitError("denied in test")

    monkeypatch.setattr(rawpy, "RawPy", TracedRaw)
    monkeypatch.setattr(resource_policy, "require_memory", deny_mem)
    worker = DepthWorker(frames, "dct", use_gpu=False)
    worker.registration_settings = {"thread_count": 1}
    errors = []
    worker.failed.connect(errors.append)
    worker.run()
    assert events == ["memory_check"]
    assert errors == ["denied in test"]


def test_batch_converter_probe_raw_dng_header_handles_int_photometric(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import rawpy
    from core import batch_converter as converter

    src = tmp_path / "sample.nef"
    src.write_bytes(b"fake-raw")
    compressed = src.stat().st_size
    width, height = 3000, 2000
    pixels = width * height
    state = {"photometric": 34892, "samples": 3}

    class FakeTiff:
        is_dng = False

        def __init__(self, _path):
            ifd = SimpleNamespace(
                photometric=state["photometric"],
                samplesperpixel=state["samples"],
                tags={},
                pages=[],
            )
            self.pages = [ifd]

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class FakeRaw:
        sizes = SimpleNamespace(raw_width=width, raw_height=height)
        color_desc = b"RGBG"
        num_colors = 4

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def open_file(self, _path):
            return None

    monkeypatch.setattr(converter.tifffile, "TiffFile", FakeTiff)
    monkeypatch.setattr(rawpy, "RawPy", FakeRaw)

    assert converter._probe_raw_dng_header(src) == (False, False)
    ram_linear, disk_linear = converter.estimate_job(str(src), ext=".dng")
    assert (ram_linear, disk_linear) == (pixels * 20 + compressed * 2, pixels * 6 + 16 * 1024**2)

    state["photometric"] = 32803
    state["samples"] = 1
    assert converter._probe_raw_dng_header(src) == (False, True)
    ram_cfa, disk_cfa = converter.estimate_job(str(src), ext=".dng")
    strip = width * min(height, 128) * 2
    assert (ram_cfa, disk_cfa) == (
        pixels * 4 + compressed + strip + 96 * 1024**2,
        pixels * 2 + 4 * 1024**2,
    )


def test_watch_folder_config_raw_develop_roundtrip():
    import json
    from dataclasses import asdict
    from core.watch_folder import WatchFolderConfig
    config = WatchFolderConfig(watch_dir="w", output_dir="o",
                               raw_develop={"wb_mode": "tungsten", "exposure_ev": 0.5})
    restored = WatchFolderConfig(**json.loads(json.dumps(asdict(config))))
    assert dict(restored.raw_develop) == {"wb_mode": "tungsten", "exposure_ev": 0.5}
    assert dict(WatchFolderConfig(watch_dir="w", output_dir="o").raw_develop) == {}


def test_converter_worker_passes_raw_settings(monkeypatch, tmp_path):
    from dialogs.batch_converter import ConverterWorker
    captured = {}
    sentinel = RawDevelopSettings(wb_mode="tungsten")
    monkeypatch.setattr("dialogs.batch_converter.load_raw_develop_settings", lambda: sentinel)
    monkeypatch.setattr("dialogs.batch_converter.convert_batch",
                        lambda *a, **kw: (captured.update(kw), {"items": [], "counts": {},
                                                                "scheduler_error": None})[1])
    ConverterWorker([str(tmp_path / "a.nef")], str(tmp_path), "tiff",
                    output_mode="tiff", max_edge=0, scale=1.0).run()
    assert captured["raw_settings"] is sentinel
