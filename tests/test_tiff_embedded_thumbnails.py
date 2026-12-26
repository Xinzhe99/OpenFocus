"""TIFF camera IFD1 thumbnails must be ignored as source frames."""

from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from core import image_loader
from core import source_frames as sources
from core._source_frame_tiff import is_tiff_auxiliary_page, iter_tiff_source_pages


def _image(height, width, seed=0):
    y, x = np.indices((height, width))
    pixels = np.stack(((x + seed * 13) % 251,
                       (y + seed * 17) % 239,
                       (x * 3 + y * 5 + seed * 7) % 241), axis=-1)
    return pixels.astype(np.uint8)


def _write_tiff(path, pages):
    with tifffile.TiffWriter(path) as writer:
        for pixels, kwargs in pages:
            writer.write(pixels, photometric='rgb', **kwargs)


def _source_indices(path):
    with tifffile.TiffFile(path) as tif:
        return [index for index, _ in image_loader.tiff_source_pages(tif)]


@pytest.mark.parametrize('full_shape,thumb_shape', [
    ((426, 640), (107, 160)),
    ((480, 720), (120, 160)),
])
def test_single_camera_tiff_with_untagged_ifd1_thumbnail_is_one_frame(tmp_path, full_shape, thumb_shape):
    path = tmp_path / 'camera.tif'
    _write_tiff(path, [(_image(*full_shape), {}),
                       (_image(*thumb_shape, seed=1), {'subfiletype': 0})])
    with tifffile.TiffFile(path) as tif:
        assert not tif.pages[1].is_reduced and not tif.pages[1].is_mask
    assert _source_indices(path) == [0]
    frames = sources.scan_source(str(path))
    assert len(frames) == 1 and frames[0].page == 0
    assert frames[0].shape == (full_shape[0], full_shape[1], 3)
    ok, message, images, names = image_loader.ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    assert len(images) == 1 and names == ['camera.tif']


def test_two_camera_tiffs_align_and_fuse_without_dimension_mismatch(tmp_path):
    from core.multi_focus_fusion import MultiFocusFusion
    first, second = tmp_path / 'first.tif', tmp_path / 'second.tif'
    _write_tiff(first, [(_image(426, 640, seed=1), {}),
                        (_image(107, 160, seed=2), {'subfiletype': 0})])
    _write_tiff(second, [(_image(426, 640, seed=3), {}),
                         (_image(107, 160, seed=4), {'subfiletype': 0})])
    frames = sources.scan_source(str(first)) + sources.scan_source(str(second))
    assert len(frames) == 2 and all(frame.shape == (426, 640, 3) for frame in frames)
    result = MultiFocusFusion(algorithm='guided_filter', use_gpu=False, tile_enabled=False,
                              exposure_match=False).fuse(frames, thread_count=1)
    assert result.shape == (426, 640, 3) and result.dtype == np.uint8


def test_legacy_tiff_tag_255_reduced_image_is_auxiliary(tmp_path):
    primary = SimpleNamespace(imagewidth=100, imagelength=100, tags={}, is_reduced=False, is_mask=False, compression=1)
    legacy = SimpleNamespace(imagewidth=80, imagelength=80, tags={255: SimpleNamespace(value=2)},
                             is_reduced=False, is_mask=False, compression=1)
    assert is_tiff_auxiliary_page(legacy, primary, page_index=1)
    assert is_tiff_auxiliary_page(SimpleNamespace(imagewidth=90, imagelength=90, tags={}, is_reduced=False,
                                                  is_mask=False, compression=6), primary, page_index=1)

    path = tmp_path / 'legacy.tif'
    _write_tiff(path, [(_image(100, 100), {}),
                       (_image(80, 80, seed=1), {'subfiletype': 0,
                                                 'extratags': [(255, 'H', 1, 2, False)]})])
    assert _source_indices(path) == [0]
    assert len(sources.scan_source(str(path))) == 1


def test_mask_ifd_is_auxiliary(tmp_path):
    path = tmp_path / 'mask.tif'
    with tifffile.TiffWriter(path) as writer:
        writer.write(_image(100, 100), photometric='rgb')
        writer.write(np.zeros((80, 80), dtype=bool), photometric='minisblack', subfiletype=4)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[1].is_mask
    assert _source_indices(path) == [0]
    assert len(sources.scan_source(str(path))) == 1


def test_pyramid_overview_is_auxiliary(tmp_path):
    path = tmp_path / 'pyramid.tif'
    _write_tiff(path, [(_image(480, 640), {}),
                       (_image(240, 320, seed=1), {'subfiletype': 0})])
    with tifffile.TiffFile(path) as tif:
        assert not tif.pages[1].is_reduced
    assert _source_indices(path) == [0]
    frames = sources.scan_source(str(path))
    assert len(frames) == 1 and frames[0].shape == (480, 640, 3)


def test_legitimate_two_page_focal_stack_keeps_both_pages(tmp_path):
    path = tmp_path / 'stack.tif'
    _write_tiff(path, [(_image(150, 200), {}),
                       (_image(150, 200, seed=1), {})])
    assert _source_indices(path) == [0, 1]
    frames = sources.scan_source(str(path))
    assert [frame.page for frame in frames] == [0, 1]
    ok, message, images, names = image_loader.ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    assert len(images) == 2 and names == ['stack_page_001.tif', 'stack_page_002.tif']


def test_interleaved_thumbnails_load_exactly_two_source_frames(tmp_path):
    path = tmp_path / 'interleaved.tif'
    _write_tiff(path, [(_image(480, 640), {}),
                       (_image(120, 160, seed=1), {}),
                       (_image(480, 640, seed=2), {}),
                       (_image(120, 160, seed=3), {})])
    assert _source_indices(path) == [0, 2]
    frames = sources.scan_source(str(path))
    assert [frame.page for frame in frames] == [0, 2]
    assert all(frame.shape == (480, 640, 3) for frame in frames)
    ok, message, images, names = image_loader.ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    assert len(images) == 2 and names == ['interleaved_page_001.tif', 'interleaved_page_002.tif']


def test_modestly_mismatched_pages_are_not_misclassified_as_thumbnails(tmp_path):
    path = tmp_path / 'mismatch.tif'
    _write_tiff(path, [(_image(100, 100), {}),
                       (_image(80, 80, seed=1), {})])
    with tifffile.TiffFile(path) as tif:
        assert not is_tiff_auxiliary_page(tif.pages[1], tif.pages[0], page_index=1)
        assert [index for index, _ in iter_tiff_source_pages(tif.pages)] == [0, 1]
    assert _source_indices(path) == [0, 1]
    assert len(sources.scan_source(str(path))) == 2


def test_tiny_untagged_ifd1_thumbnail_does_not_degrade_display_preview(tmp_path):
    path = tmp_path / 'camera_hi_res.tif'
    _write_tiff(path, [(_image(800, 1200).astype(np.uint16) * 257, {}),
                       (_image(107, 160, seed=1), {})])
    frame, = sources.scan_source(str(path), header_only=True)
    preview = sources.ensure_display_preview(frame)
    assert max(preview.shape[:2]) >= 512


def test_unaligned_odd_offset_uncompressed_uint16_tiff_produces_real_preview(tmp_path, monkeypatch):
    """Uncompressed 16-bit single-strip TIFFs that are not memmappable (e.g. odd byte offset
    or non-native byte order) must decode strided rows instead of returning an X placeholder."""
    import struct

    img = _image(640, 960).astype(np.uint16) * 257

    def _write_odd_offset(path, byteorder):
        with tifffile.TiffWriter(path, byteorder=byteorder) as writer:
            writer.write(img, photometric='rgb', compression=None, rowsperstrip=640, metadata=None)
        with tifffile.TiffFile(path) as tif:
            strip_off = int(tif.pages[0].dataoffsets[0])
            tag_val_off = tif.pages[0].tags[273].valueoffset
        raw = bytearray(path.read_bytes())
        raw[strip_off:strip_off] = b'\x00'  # shift pixel strip by +1 byte -> odd offset
        raw[tag_val_off:tag_val_off + 4] = struct.pack(f'{byteorder}I', strip_off + 1)
        path.write_bytes(raw)

    be_path = tmp_path / 'big_endian_odd.tif'
    odd_path = tmp_path / 'little_endian_odd.tif'
    _write_odd_offset(be_path, '>')
    _write_odd_offset(odd_path, '<')

    monkeypatch.setattr(sources, 'PREVIEW_DECODE_BUDGET', 64 * 1024)
    for case_path in (be_path, odd_path):
        with tifffile.TiffFile(case_path) as tif:
            assert not tif.pages[0].is_memmappable
        frame, = sources.scan_source(str(case_path), header_only=True)
        preview = sources.ensure_display_preview(frame)
        assert frame.preview_is_available
        assert not isinstance(frame.preview, sources._UnavailablePreview)
        assert max(preview.shape[:2]) >= 400
        assert float(preview.mean()) > 50.0 and float(preview.std()) > 5.0
