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
    from core.source_frames import SourceFrame
    from dialogs.raw_develop import RawDevelopDialog

    dng = tmp_path / "frame.dng"
    write_linear_dng(dng, _linear_pattern(64, 64), _camera_meta())
    frame = SourceFrame(
        path=str(dng),
        page=0,
        shape=(64, 64, 3),
        dtype=np.dtype(np.uint16),
        preview=np.zeros((32, 32, 3), dtype=np.uint8),
        fingerprint=(1, 1),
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

    RawDevelopDialog._refresh_parent_source_frames(None, window)
    assert frame.preview is None
    assert frame.preview_is_display is False
    assert frame.preview_is_available is False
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
    for ext_raw in (".arw", ".cr2", ".nef", ".raf"):
        fake_raw = tmp_path / f"shot{ext_raw}"
        fake_raw.write_bytes(b"RAWDATA")
        ram_dng, disk_dng = converter.estimate_job(str(fake_raw), ext=".dng")
        assert ram_dng < 250 * 1024**2
        assert disk_dng < 60 * 1024**2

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
        assert tif.pages[0].tags[34675].value == icc_profile_for_output_color("adobe")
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
