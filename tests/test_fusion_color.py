"""Display transformations must not rewrite original or rendered RGB16 pixels."""
import numpy as np
import pytest
from imagecodecs import CMS, cms_profile, cms_transform

from core.fusion_color import (FusionColorTransform, fusion_working_profile, plan_fusion_colors)
from core.mosaic_photo import srgb_to_linear
from utils.image_utils import imwrite_auto, srgb_icc_profile


def _p3():
    samples = np.linspace(0, 1, 4096, dtype=np.float32)
    curve = srgb_to_linear(samples, preserve_alpha=False)
    return cms_profile('rgb', whitepoint=(.3127, .3290),
                       primaries=(.68, .32, .265, .69, .15, .06),
                       transferfunction=curve)


def test_mixed_native_codes_are_color_normalized_without_touching_alpha():
    srgb, p3 = srgb_icc_profile(), _p3()
    base = np.linspace(10000, 36000, 220, dtype=np.uint16).reshape(11, 20)
    source = np.stack((base, base // 2 + 15000, base // 3 + 20000, base), axis=2)
    p3_source = cms_transform(source, srgb, p3, colorspace='bgra', outcolorspace='bgra',
                              flags=CMS.FLAGS.COPY_ALPHA)
    from core.source_frames import resolve_frame

    assert plan_fusion_colors([source, source], [srgb, srgb]) is None
    assert plan_fusion_colors([source, source], [b'', b'']) is None
    color = plan_fusion_colors([source, p3_source], [b'', p3])
    outputs = [resolve_frame(frame) for frame in color.apply([source, p3_source])]
    assert color.output_profile == fusion_working_profile()
    assert all(item.dtype == np.uint16 for item in outputs)
    for output in outputs:
        np.testing.assert_array_equal(output[:, :, 3], base)
        assert np.unique(output[:, :, 0]).size == base.size
    assert np.max(np.abs(outputs[0].astype(np.int32) - outputs[1])) < 16
    np.testing.assert_array_equal(source[..., 0], base)


def test_mixed_profile_direct_tiff_region_avoids_full_decode(tmp_path, monkeypatch):
    import tifffile
    from core.source_frames import SourceFrame, map_native_rgb_tiffs, resolve_region, scan_source

    src = np.random.default_rng(8).integers(100, 60000, (64, 160, 3), dtype=np.uint16)
    path = tmp_path / 'p3.tif'
    profile = _p3()
    tifffile.imwrite(path, src[..., ::-1], photometric='rgb', rowsperstrip=len(src),
                     extratags=[(34675, 'B', len(profile), profile, False)])
    desc, = scan_source(path, header_only=True)
    color = plan_fusion_colors([desc, desc], [profile, b''])
    wanted = FusionColorTransform(profile, color.output_profile)(src[7:19, 13:67])
    monkeypatch.setattr(SourceFrame, 'full_resolution',
                        lambda *_args, **_kwargs: pytest.fail('resolved an entire RGB16 TIFF'))
    frame, = map_native_rgb_tiffs([color.frame(desc, 0)])
    actual = resolve_region(frame, 13, 7, 54, 12)
    np.testing.assert_array_equal(actual, wanted)


def test_desktop_mixed_rgb16_render_publishes_working_icc(qapp, monkeypatch, tmp_path):
    from PIL import Image
    from controllers.output_manager import OutputRecord
    from core.source_frames import resolve_frame
    from tests._support import wait_until
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    srgb, p3 = srgb_icc_profile(), _p3()
    base = np.random.default_rng(334).integers(16000, 39000, (80, 112, 3), dtype=np.uint16)
    second = cms_transform(base, srgb, p3, colorspace='bgr', outcolorspace='bgr')
    source_paths = [tmp_path / f'{i}.tif' for i in range(2)]
    for path, source, profile in zip(source_paths, (base, second), (srgb, p3)):
        assert imwrite_auto(str(path), source, icc_profile=profile)
    win = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        win.source_manager._start_load_worker(filepaths=[str(p) for p in source_paths], scale=1.0,
                                              non_interactive=True)
        wait_until(lambda: win.source_manager._load_worker is None and len(win.raw_images) == 2,
                   timeout=18, qapp=qapp)
        win.set_alignment_method('none')
        win.set_fusion_method('openfocus_b')
        win.set_exposure_match(False)
        manager = win.render_manager
        assert manager.start_render(interactive=False, confirmed=True) in ('started', 'preflight')
        assert wait_until(lambda: manager.last_state in ('done', 'error'), timeout=35, qapp=qapp)
        assert manager.last_state == 'done', manager.last_error
        record = win.output_manager.record_for_item(win.output_list.item(0))
        assert record.image.dtype == np.uint16
        assert record.icc_profile == fusion_working_profile()
        expected = FusionColorTransform(srgb, record.icc_profile)(base)
        np.testing.assert_array_equal(resolve_frame(record.context.frames[0].image), expected)
        np.testing.assert_array_equal(resolve_frame(win.raw_images[0]), base)
        output = tmp_path / 'fused.tif'
        win.output_manager._write_record(record, str(output), win.label_manager)
        with Image.open(output) as saved:
            assert saved.info['icc_profile'] == record.icc_profile

        original = OutputRecord.create(base, 'sRGB input')
        original.icc_profile = srgb
        assert manager.start_stack_outputs([record, original], interactive=False,
                                           confirmed=True) in ('started', 'preflight')
        assert wait_until(lambda: win.output_list.count() == 2 or manager.last_state == 'error', timeout=35, qapp=qapp)
        assert manager.last_state == 'done', manager.last_error
        restacked = win.output_manager.record_for_row(0)
        assert restacked.icc_profile == record.icc_profile
        np.testing.assert_array_equal(resolve_frame(restacked.context.frames[1].image), expected)
    finally:
        _destroy_main_window(qapp, win)
