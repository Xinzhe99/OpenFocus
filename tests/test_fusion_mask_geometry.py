"""Source-space masks follow deferred alignment without resolving pixels."""

from functools import partial

import numpy as np
import pytest

import core.fusion_masks as fusion_masks
from core.fusion_masks import has_alignment_geometry, mask_regions, validate_mask_strokes
from core.openfocus_alignment import (
    AlignmentTransform, TranslationTransform, _build_source_fingerprint,
    apply_alignment, apply_translation,
)
from core.registration import PerspectiveWarp, RegistrationCancelled, _perspective_source
from core.source_frames import ProcessedFrame, RetainedFrame, crop_frame, process_frame


def _stroke(shape, points, radii, *, erase=False):
    height, width = shape[:2]
    return (erase, radii[0] / width, radii[1] / height,
            tuple(((x + .5) / width, (y + .5) / height) for x, y in points))


def _coverage(regions):
    coverage = {}
    for region in regions:
        x, y, width, height = region.rect
        assert region.pixels.dtype == np.bool_
        assert region.pixels.shape == (height, width)
        rows, columns = region.pixels.nonzero()
        assert (rows.min(), rows.max(), columns.min(), columns.max()) == (0, height - 1, 0, width - 1)
        for row, column in zip(rows, columns):
            point = (x + column, y + row)
            assert point not in coverage
            coverage[point] = region.excluded
    return coverage


def _perspective(frame, matrix, size):
    pixels = np.zeros(frame.shape, dtype=frame.dtype)
    fingerprint = _perspective_source(pixels, pixels, None)
    return process_frame(frame, PerspectiveWarp(fingerprint, tuple(matrix.flat), matrix.dtype.str, size),
                         shape=(size[1], size[0]) + frame.shape[2:])


def test_perspective_chain_retention_and_roi_use_source_geometry(monkeypatch):
    source = np.zeros((24, 36, 3), np.uint8)
    first_matrix = np.array([[1., 0., 4.], [0., 1., 3.], [0., 0., 1.]])
    second_matrix = np.array([[1., .2, -2.], [.1, .9, 1.], [.003, -.002, 1.]])
    aligned = _perspective(_perspective(source, first_matrix, (38, 26)), second_matrix, (40, 28))
    retained = RetainedFrame(aligned, None, aligned.shape, aligned.dtype,
                             pixels=np.zeros(aligned.shape, dtype=aligned.dtype))
    cleaned = process_frame(retained, lambda image: image + 1)
    cropped = crop_frame(cleaned, 7, 3, 17, 14)
    assert has_alignment_geometry(cropped)
    assert not has_alignment_geometry(crop_frame(source, 7, 3, 17, 14))
    monkeypatch.setattr(ProcessedFrame, 'full_resolution', lambda *a, **k: pytest.fail('resolved source'))
    monkeypatch.setattr(RetainedFrame, 'full_resolution', lambda *a, **k: pytest.fail('read retained pixels'))

    brush = _stroke(source.shape, [(10, 6)], (4.2, 2.1))
    actual = _coverage(mask_regions([cropped], {0: (brush,)}))
    rows, columns = np.indices(cropped.shape[:2])
    sample_coordinates = np.stack((columns + 7, rows + 3, np.ones_like(rows)))
    x, y, w = np.linalg.solve(second_matrix @ first_matrix, sample_coordinates.reshape(3, -1))
    expected = (((x / w - 10.) / 4.2) ** 2 + ((y / w - 6.) / 2.1) ** 2 <= 1).reshape(rows.shape)
    assert expected.any()
    assert actual == {(column, row): (0,) for row, column in zip(*expected.nonzero())}


def test_openfocus_inverse_and_translation_are_applied_before_roi():
    source = np.zeros((24, 36, 3), np.uint16)
    fingerprint = _build_source_fingerprint(source, source, None, include_context=False)
    fields = (2., 5., 0., 0., 0., 2., .5, 1.)
    transform = AlignmentTransform(0, fields, fields, fingerprint, 0)
    aligned = process_frame(source, partial(apply_alignment, transform=transform))
    translation = TranslationTransform(0, 3.25, -2.5, 3.25, -2.5, fingerprint)
    shifted = process_frame(aligned, partial(apply_translation, transform=translation))
    cropped = crop_frame(shifted, 5, 1, 18, 10)
    brush = _stroke(source.shape, [(7.25, 18.)], (2.6, 4.2))
    actual = _coverage(mask_regions([cropped], {0: (brush,)}))
    rows, columns = np.indices(cropped.shape[:2])
    x = .5 * (columns + 5 - 3.25) + 2.
    y = 2. * (rows + 1 + 2.5) + 5.
    expected = ((x - 7.25) / 2.6) ** 2 + ((y - 18.) / 4.2) ** 2 <= 1
    assert expected.any()
    assert actual == {(column, row): (0,) for row, column in zip(*expected.nonzero())}


def test_projected_mask_cannot_reenter_after_an_intermediate_crop():
    source = np.zeros((24, 40, 3), np.uint8)
    cropped = crop_frame(source, 10, 4, 12, 11)
    translation_pixels = source[4:15, 10:22]
    fingerprint = _build_source_fingerprint(translation_pixels, translation_pixels, None,
                                            include_context=False)
    translation = TranslationTransform(0, 5., 0., 5., 0., fingerprint)
    shifted = process_frame(cropped, partial(apply_translation, transform=translation))
    brush = _stroke(source.shape, [(7, 6)], (1.2, 1.2))
    assert mask_regions([shifted], {0: (brush,)}) == ()


def test_mask_normalization_scales_with_a_preview_input():
    small = np.zeros((10, 20, 3), np.uint8)
    large = np.zeros((20, 40, 3), np.uint8)
    brush = _stroke(small.shape, [(10, 5)], (.7, .7))
    assert _coverage(mask_regions([small], {0: (brush,)})) == {(10, 5): (0,)}
    assert _coverage(mask_regions([large], {0: (brush,)})) == {
        (20, 10): (0,), (21, 10): (0,), (20, 11): (0,), (21, 11): (0,),
    }


def test_erase_paint_order_and_overlapping_exclusion_combinations():
    source = np.zeros((32, 48, 3), np.uint8)
    paint = _stroke(source.shape, [(10, 8), (21, 8)], (.6, .6))
    erase = _stroke(source.shape, [(16, 8)], (1.1, 1.1), erase=True)
    repaint = _stroke(source.shape, [(16, 8)], (.4, .4))
    overlap = _stroke(source.shape, [(12, 8), (25, 8)], (.6, .6))
    actual = _coverage(mask_regions([source, source], {1: (overlap,), 0: (paint, erase, repaint)}))
    expected = {(x, 8): (0,) for x in (10, 11)}
    expected.update({(x, 8): (0, 1) for x in (12, 13, 14, 16, 18, 19, 20, 21)})
    expected.update({(x, 8): (1,) for x in (15, 17, 22, 23, 24, 25)})
    assert actual == expected


def test_mask_combinations_preserve_all_frame_indices_above_64():
    source = np.zeros((14, 42, 3), np.uint8)
    common = _stroke(source.shape, [(12, 7)], (.6, .6))
    second = _stroke(source.shape, [(34, 4)], (.6, .6))
    frames = [source] * 72
    strokes = {index: (common, second) if index % 2 == 0 else (common,)
               for index in range(len(frames))}
    assert _coverage(mask_regions(frames, strokes)) == {
        (12, 7): tuple(range(72)), (34, 4): tuple(range(0, 72, 2)),
    }


def test_sparse_distant_brushes_emit_separate_local_regions():
    source = np.broadcast_to(np.uint8(0), (100_000, 150_000))
    first = _stroke(source.shape, [(256, 256)], (3.2, 3.2))
    second = _stroke(source.shape, [(120_000, 90_000)], (3.2, 3.2))
    regions = mask_regions([source], {0: (first, second)})
    assert sorted(region.rect for region in regions) == [(253, 253, 7, 7), (119997, 89997, 7, 7)]
    assert len(_coverage(regions)) == 74


def test_long_diagonal_stroke_covers_each_sample_once_across_partitions():
    source = np.broadcast_to(np.uint8(0), (1100, 1100))
    brush = _stroke(source.shape, [(75, 75), (1024, 1024)], (.35, .35))
    actual = _coverage(mask_regions([source], {0: (brush,)}))
    assert actual == {(coordinate, coordinate): (0,) for coordinate in range(75, 1025)}


def test_wholly_painted_region_can_split_into_different_exclusions():
    source = np.zeros((5, 6), np.uint8)
    cover = _stroke(source.shape, [(2, 2)], (10., 10.))
    dab = _stroke(source.shape, [(3, 2)], (.6, .6))
    actual = _coverage(mask_regions([source, source], {0: (cover,), 1: (dab,)}))
    expected = {(column, row): (0,) for row in range(5) for column in range(6)}
    expected[3, 2] = (0, 1)
    assert actual == expected


def test_empty_erased_and_off_roi_masks_return_no_regions():
    source = np.zeros((42, 58, 3), np.uint8)
    paint = _stroke(source.shape, [(2, 2)], (.8, .8))
    erase = _stroke(source.shape, [(2, 2)], (1., 1.), erase=True)
    assert mask_regions([source], {}) == ()
    assert mask_regions([source], {0: (erase,)}) == ()
    assert mask_regions([source], {0: (paint, erase)}) == ()
    assert mask_regions([crop_frame(source, 20, 15, 18, 18)], {0: (paint,)}) == ()


def test_mask_projection_polls_cancellation_during_work():
    source = np.zeros((24, 36, 3), np.uint8)
    brush = _stroke(source.shape, [(x, 2) for x in range(20)], (.8, .8))
    calls = iter([False] * 8 + [True])
    with pytest.raises(RegistrationCancelled):
        mask_regions([source], {0: (brush,)}, lambda: next(calls))


def test_mask_strokes_deserialize_to_immutable_sequences():
    value = [[False, .1, 2, [[0, 1], [.3, .45]]], [True, .2, .1, [[.1, .2]]]]
    assert validate_mask_strokes(value) == (
        (False, .1, 2., ((0., 1.), (.3, .45))), (True, .2, .1, ((.1, .2),)),
    )
    assert validate_mask_strokes([]) == ()


@pytest.mark.parametrize('value', [
    None, {}, [()], [(0, .1, .1, ((.2, .3),))], [(False, 0, .1, ((.2, .3),))],
    [(False, .1, -.1, ((.2, .3),))], [(False, True, .1, ((.2, .3),))],
    [(False, .1, float('inf'), ((.2, .3),))], [(False, float('nan'), .1, ((.2, .3),))],
    [(False, .1, .1, ())], [(False, .1, .1, ((.2,),))],
    [(False, .1, .1, ((-.2, .3),))], [(False, .1, .1, ((.2, 1.1),))],
    [(False, .1, .1, ((.2, float('nan')),))], [(False, .1, .1, ((.2, '0.3'),))],
])
def test_invalid_mask_strokes_are_rejected(value):
    with pytest.raises(ValueError):
        validate_mask_strokes(value)


def _native_mask_kernel_or_skip():
    from core import _native
    kernel = fusion_masks._native_mask_rasterize()
    if kernel is None:
        if _native.native_available():
            pytest.fail('native compositing extension is built but of_mask_rasterize_tile_u8 is missing')
        pytest.skip('native compositing extension is not built')
    return kernel


def _pixel_projection(shape):
    height, width = shape[:2]
    source = np.array(((1. / width, 0., .5 / width),
                       (0., 1. / height, .5 / height),
                       (0., 0., 1.)))
    return fusion_masks._Projection(source, np.linalg.inv(source), ())


def _frame_segments(shape, strokes, projection):
    height, width = shape[:2]
    return list(fusion_masks._segments(0, strokes, projection, width, height, None))


def _assert_frame_mask_parity(monkeypatch, segments, projection, box):
    _native_mask_kernel_or_skip()
    native = fusion_masks._frame_mask(list(segments), projection, box, None)
    with monkeypatch.context() as patch:
        patch.setattr(fusion_masks, '_native_mask_rasterize', lambda: None)
        fallback = fusion_masks._frame_mask(list(segments), projection, box, None)
    assert np.array_equal(native, fallback)
    return fallback


def test_native_frame_mask_matches_fallback_for_affine_and_point_strokes(monkeypatch):
    source = np.zeros((32, 48), np.uint8)
    projection = _pixel_projection(source.shape)
    strokes = (
        _stroke(source.shape, [(16, 10), (31, 21)], (5.3, 3.7)),
        _stroke(source.shape, [(22, 15)], (2.2, 3.1)),
        _stroke(source.shape, [(12, 12)], (1.5, 1.5), erase=True),
    )
    segments = _frame_segments(source.shape, strokes, projection)
    assert any(segment.point == segment.end for segment in segments)
    painted = _assert_frame_mask_parity(monkeypatch, segments, projection, (4, 2, 44, 30))
    assert painted.any()


def test_native_frame_mask_matches_fallback_for_projective_homography(monkeypatch):
    source = np.zeros((32, 40), np.uint8)
    matrix = np.array([[1.05, .12, -1.5], [-.04, .98, 1.2], [.004, -.003, 1.]])
    projection = fusion_masks._projection(_perspective(source, matrix, (40, 32)))
    strokes = (
        _stroke(source.shape, [(12, 12), (28, 20)], (4.4, 3.2)),
        _stroke(source.shape, [(19, 16)], (1.7, 2.4), erase=True),
    )
    segments = _frame_segments(source.shape, strokes, projection)
    painted = _assert_frame_mask_parity(monkeypatch, segments, projection, (2, 1, 36, 29))
    assert painted.any()


def test_native_frame_mask_matches_fallback_for_clip_bounds(monkeypatch):
    source = np.zeros((24, 32), np.uint8)
    base = _pixel_projection(source.shape)
    clip = np.array([[1., .1, -3.], [0., 1., 2.], [.002, 0., 1.]])
    projection = fusion_masks._Projection(base.source, base.forward, ((clip, 20, 18),))
    strokes = (
        _stroke(source.shape, [(16, 12), (20, 12)], (10.5, 10.5)),
        _stroke(source.shape, [(16, 12)], (4., 4.), erase=True),
    )
    segments = _frame_segments(source.shape, strokes, projection)
    painted = _assert_frame_mask_parity(monkeypatch, segments, projection, (0, 0, 32, 24))
    assert painted.any()


def test_native_frame_mask_matches_fallback_for_overlapping_erase_segments(monkeypatch):
    source = np.zeros((36, 52), np.uint8)
    projection = _pixel_projection(source.shape)
    paint = _stroke(source.shape, [(8, 12), (40, 20)], (4.5, 3.5))
    erase = _stroke(source.shape, [(20, 14), (32, 18)], (3.5, 4.5), erase=True)
    repaint = _stroke(source.shape, [(26, 16)], (2.5, 2.5))
    segments = _frame_segments(source.shape, (paint, erase, repaint), projection)
    painted = _assert_frame_mask_parity(monkeypatch, segments, projection, (2, 2, 50, 34))
    assert painted.any()
    assert not painted.all()
