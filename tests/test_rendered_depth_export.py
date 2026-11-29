"""Disk-level tests for the focus positions retained by completed renders."""
import json

import cv2
import numpy as np
import pytest
from PIL import Image

from core import frame_storage
from core.depth_map import DepthMapCancelled
from core.depth_products import export_rendered_depth
from core.render_context import build_render_context
from utils import image_utils


_NAMES = ('near.png', '中.png', 'far.png')
_SOURCE_INDICES = (3, 8, 14)
_PARAMETERS = {'radius': 5, 'smoothing': 1.25}


def _context(index, *, roi_mode=None, reverse_order=False, valid_rect=None, valid_mask=None):
    height, width = index.shape
    roi = (2, 126, width, height) if roi_mode else None
    source_shape = (height + 129, width + 4) if roi else index.shape
    source = np.zeros((*source_shape, 3), dtype=np.uint8)
    result = source if roi_mode == 'paste' else np.zeros((*index.shape, 3), dtype=np.uint8)
    index.flags.writeable = False
    context = build_render_context(
        [source] * len(_NAMES), result, filenames=_NAMES, source_indices=_SOURCE_INDICES,
        algorithm='openfocus_b', roi_rect=roi, roi_mode=roi_mode,
        rendered_depth={
            'method': 'openfocus_b',
            'frame_count': len(_NAMES),
            'roi_rect': roi,
            'index': index,
            'valid_rect': valid_rect if valid_rect is not None else (0, 0, width, height),
            'valid_mask': valid_mask,
            'reverse_order': reverse_order,
            'parameters': _PARAMETERS,
        },
    )
    assert context.rendered_depth.index is index
    return context


@pytest.mark.parametrize(('roi_mode', 'reverse_order'), [('crop', False), ('paste', True)])
def test_rendered_depth_products_preserve_output_grid_and_processing_order(
        tmp_path, monkeypatch, roi_mode, reverse_order):
    index = np.array([
        [0.75, 0.125, 0.4, 0.99, 0.5],
        [0.875, -0.0, 0.123456789, np.inf, 1.0],
        [0.33, 0.0, 0.7, np.nan, 0.9876543],
    ], dtype=np.float32)
    original_bits = index.view(np.uint32).copy()
    mask = np.ones(index.shape, dtype=bool)
    mask[2, 2] = False
    rect = (1, 1, 4, 2)
    context = _context(index, roi_mode=roi_mode, reverse_order=reverse_order,
                       valid_rect=rect, valid_mask=mask)
    exif = Image.Exif()
    exif[271] = 'Source Camera'
    monkeypatch.setattr(image_utils, 'SOURCE_EXIF', exif.tobytes())
    origin = (2, 126) if roi_mode == 'paste' else (0, 0)
    if roi_mode == 'paste':
        monkeypatch.setattr(frame_storage, 'create_transient_frame',
                            lambda shape, dtype: frame_storage.create_frame(shape, dtype, directory=tmp_path))
    x, y = origin
    expected = np.full((context.height, context.width), np.nan, dtype=np.float32)
    expected[y + 1, x + 1:x + 5] = [-0.0, 0.123456789, np.nan, 1.0]
    expected[y + 2, x + 1:x + 5] = [0.0, np.nan, np.nan, 0.9876543]
    valid = np.isfinite(expected)

    numeric = tmp_path / '位置.tiff'
    assert export_rendered_depth(numeric, context, colorized=False)
    with Image.open(numeric) as loaded:
        assert loaded.format == 'TIFF'
        assert loaded.mode == 'F' and loaded.n_frames == 1
        actual = np.asarray(loaded)
        assert actual.shape == expected.shape and actual.dtype == np.float32
        np.testing.assert_array_equal(np.isnan(actual), ~valid)
        np.testing.assert_array_equal(actual[valid].view(np.uint32), expected[valid].view(np.uint32))
        metadata = json.loads(loaded.tag_v2[270])
    assert metadata['description'] == 'Normalized focus positions 0..1 (first to last in processing order).'
    assert metadata['method'] == 'openfocus_b'
    assert metadata['parameters'] == _PARAMETERS
    step = -1 if reverse_order else 1
    assert metadata['source_indices'] == list(_SOURCE_INDICES[::step])
    assert metadata['frame_names'] == list(_NAMES[::step])
    assert metadata['roi_mode'] == roi_mode
    assert metadata['roi_rect'] == [2, 126, 5, 3]
    mapping = metadata['mapping']
    assert mapping['frame_position'] == 'value * (frame_count - 1), zero-based in processing order'
    assert mapping['frame_count'] == 3 and mapping['reverse_order'] is reverse_order
    assert mapping['invalid'] == 'NaN'
    assert mapping['output_size_wh'] == [context.width, context.height]
    assert mapping['focus_map_size_wh'] == [5, 3]
    assert mapping['focus_map_offset_xy'] == list(origin)
    assert mapping['valid_rect_xywh'] == list(rect)

    visual = tmp_path / '位置.png'
    assert export_rendered_depth(visual, context, colorized=True)
    gray = (np.where(valid, expected, 0) * 255).astype(np.uint8)
    colors = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)[..., ::-1]
    colors[~valid] = 0
    with Image.open(visual) as loaded:
        assert loaded.format == 'PNG' and loaded.mode == 'RGB'
        np.testing.assert_array_equal(np.asarray(loaded), colors)
        assert not loaded.getexif()
    np.testing.assert_array_equal(index.view(np.uint32), original_bits)
    assert not index.flags.writeable


@pytest.mark.parametrize('second_value', [0.123456789, -np.inf], ids=['finite', 'nonfinite'])
def test_numeric_export_reuses_an_all_finite_map_and_nan_fills_nonfinite_values(
        tmp_path, monkeypatch, second_value):
    index = np.array([[0.0, second_value]], dtype=np.float32)
    context = _context(index)
    if np.isfinite(second_value):
        def reject_copy(*_args):
            pytest.fail('Finite, full-grid numeric export allocated an output buffer')

        monkeypatch.setattr(frame_storage, 'create_transient_frame', reject_copy)
    path = tmp_path / 'depth.tif'
    assert export_rendered_depth(path, context, colorized=False)
    with Image.open(path) as loaded:
        np.testing.assert_array_equal(np.asarray(loaded), np.where(np.isfinite(index), index, np.nan))


@pytest.mark.parametrize(('suffix', 'colorized'), [('.tif', False), ('.png', True)])
def test_cancelling_a_depth_write_preserves_the_existing_destination(tmp_path, suffix, colorized):
    context = _context(np.array([[0.25, 0.75]], dtype=np.float32))
    output = tmp_path / 'outputs'
    output.mkdir()
    path = output / ('depth' + suffix)
    path.write_bytes(b'existing output')

    def cancel_after_write_starts():
        return any(item != path for item in output.iterdir())

    with pytest.raises(DepthMapCancelled):
        export_rendered_depth(path, context, colorized=colorized, should_cancel=cancel_after_write_starts)
    assert path.read_bytes() == b'existing output'
    assert set(output.iterdir()) == {path}
