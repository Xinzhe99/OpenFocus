"""OpenFocus B merges the smooth parts of the photos at several scales."""
import cv2
import numpy as np
import pytest

from fusion_methods import _openfocus_blend as blending
from fusion_methods import _openfocus_scales as scales

CELL, STEP = 4, 6553
SHAPE = 480, 640            # pixels


def _merge(photos, codes, boxes=None, order=None):
    grid = codes.shape[0] // CELL, codes.shape[1] // CELL
    merge = scales.ScaleMerge(grid, CELL, codes, STEP)
    whole = tuple(slice(0, side) for side in grid)
    for index in order or range(len(photos)):
        near = np.abs(codes.astype(int) - index * STEP) < STEP
        shown = near.reshape(grid[0] // 2, 2 * CELL, grid[1] // 2, 2 * CELL).any(axis=(1, 3))
        if areas := merge.areas(shown):
            box = whole if boxes == 'whole' else merge.around(areas)
            merge.add(index, blending.cell_means(photos[index], 256, CELL, box), areas, box)
    return merge.result() / 256


def _seam():
    codes = np.zeros(SHAPE, np.uint16)
    codes[:, 320:] = STEP
    return codes


def _photos(count=2, channels=(3,)):
    rng = np.random.default_rng(5)
    base = cv2.GaussianBlur(rng.uniform(0, 255, SHAPE).astype(np.float32), (0, 0), 6) * 3 - 255
    return [np.clip(np.multiply.outer(base + 20 * index, np.ones(channels)), 0, 255).astype(np.uint8) for index in range(count)]


@pytest.mark.parametrize('channels', [(), (3,)])
def test_one_photo_alone_comes_back_unchanged(channels):
    photo = _photos(1, channels)[0]
    result = _merge([photo], np.zeros(SHAPE, np.uint16))
    np.testing.assert_allclose(result, blending.cell_means(photo, 256, CELL, (slice(0, 120), slice(0, 160))) / 256, atol=.02)


def test_a_brightness_difference_fades_in_over_a_distance():
    flat = [np.full((*SHAPE, 3), 100 + 20 * index, np.uint8) for index in range(2)]
    line = _merge(flat, _seam())[60, :, 0]
    assert line[0] == pytest.approx(100, abs=.1) and line[-1] == pytest.approx(120, abs=.1)
    assert np.abs(np.diff(line)).max() < 5 and (np.diff(line) > -.1).all()


def test_dark_surroundings_do_not_get_darker_than_in_any_photo():
    """A bright subject next to a dark background, much wider blurred in the second photo."""
    subject = np.full(SHAPE, 6, np.float32)
    subject[:, 200:300] = 240
    photos = [np.repeat(cv2.GaussianBlur(subject, (0, 0), sigma)[..., None], 3, 2).astype(np.uint8) for sigma in (1, 25)]
    codes = np.zeros(SHAPE, np.uint16)
    codes[:, 330:], codes[:, :170] = STEP, STEP
    cells = [blending.cell_means(photo, 256, CELL, (slice(0, 120), slice(0, 160))) / 256 for photo in photos]
    result = _merge(photos, codes)
    assert (result >= np.minimum(*cells) - .01).all() and (result <= np.maximum(*cells) + .01).all()


def test_the_rim_of_an_object_in_front_stays_crisp():
    """The change of photo beside a strong edge, where both photos nearly agree, needs no long distance."""
    subject = np.full(SHAPE, 40, np.float32)
    subject[:, :300] = 200
    photos = [np.repeat(np.rint(cv2.GaussianBlur(subject, (0, 0), sigma))[..., None], 3, 2).astype(np.uint8) for sigma in (1, 60)]
    codes = np.zeros(SHAPE, np.uint16)
    codes[:, 304:] = STEP
    sharp = blending.cell_means(photos[0], 256, CELL, (slice(0, 120), slice(0, 160))) / 256
    rim = np.s_[60, 65:75, 0]
    assert np.abs(_merge(photos, codes)[rim] - sharp[rim]).max() < 1.5        # 2.2 with the long distance


def test_a_strip_of_another_photo_beside_a_strong_edge_draws_no_line():
    """The strong edge is close enough to hide a change of photo, but not a line in the even area beside it."""
    photos = []
    for more in (0, 10, 0):
        photos.append(np.full((*SHAPE, 3), 60 + more, np.uint8))
        photos[-1][:, :280] = 200
    codes = np.zeros(SHAPE, np.uint16)
    codes[:, 288:], codes[:, 300:] = STEP, 2 * STEP
    beside = _merge(photos, codes)[60, 70:, 0]
    assert np.abs(np.diff(beside)).max() < 2        # 6 without the check for lines


def test_reading_only_the_cells_around_a_photo_changes_nothing():
    photos, codes = _photos(4), _seam()
    codes[200:260, 100:180], codes[40:70, 500:560] = 2 * STEP, 3 * STEP - 900
    expected = _merge(photos, codes, 'whole')
    np.testing.assert_allclose(_merge(photos, codes), expected, atol=.01)
    np.testing.assert_array_equal(_merge(photos, codes, order=[2, 0, 3, 1]), _merge(photos, codes))


def test_a_gray_photo_gives_the_same_with_and_without_a_color_axis():
    photos, codes = _photos(4, ()), _seam()
    codes[200:260, 100:180], codes[40:70, 500:560] = 2 * STEP, 3 * STEP - 900
    np.testing.assert_array_equal(_merge(photos, codes), _merge([photo[..., None] for photo in photos], codes)[..., 0])
