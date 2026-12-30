"""The blur of a focused object must not choose the photo of the smooth background beside it."""
import cv2
import numpy as np

from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_spill as spill

COUNT, FOCUS, GROWTH, SHAPE = 40, 26, .1, (120, 160)        # photos; cells of blur per photo; cells
OBJECT = np.s_[40:80, 60:100]
BESIDE = np.s_[50:70, 102:107]        # within the blur of the first photo
AWAY = np.s_[10:110, 140:155]


def _stack(strength=8., extra=()):
    """Grids of a textured object before a plain background, and the picks that noise and spill lead to."""
    grids = background.BackgroundPick.for_stack(COUNT, (SHAPE[0] * 4, SHAPE[1] * 4))
    grids.begin()
    assert grids.grid_shape == SHAPE
    rng = np.random.default_rng(4)
    sharp = np.full(SHAPE, 60, np.float32)
    sharp[OBJECT] = 120 + rng.normal(0, 40, (40, 40))
    contrast = np.ones(SHAPE, np.float32)
    contrast[OBJECT] = 9
    grids._fine[:], grids._medium[:] = 100, 20
    for index in range(COUNT):
        width = GROWTH * abs(index - FOCUS)
        grids._gray[index] = np.rint((cv2.GaussianBlur(sharp, (0, 0), width) if width else sharp) * 257)
        grids._medium[(index, *OBJECT)] = strength * 257
    current = np.full(SHAPE, 22, np.float32)
    current[OBJECT] = FOCUS
    target = current.copy()
    target[BESIDE] = 1        # the spill is widest in the first photo
    region = (contrast < 2).astype(np.float32)
    return grids, current, target, region, contrast, np.full(SHAPE, -1, np.float32)


def _clean(stack):
    return spill.clean_picks(*stack, 0, COUNT)


def test_a_spill_gets_the_photo_of_the_background_around_it():
    stack = _stack()
    result = _clean(stack)
    assert np.abs(result[BESIDE] - 22).max() < 8 and np.abs(result[55:65, 102:107] - 22).mean() < 2
    np.testing.assert_allclose(result[AWAY], 22, atol=.1)
    np.testing.assert_array_equal(result[45:75, 65:95], FOCUS)


def test_the_order_of_the_photos_does_not_matter():
    grids, current, target, region, contrast, surface = _stack()
    expected = _clean((grids, current, target, region, contrast, surface))
    for name in ('_fine', '_medium', '_gray'):
        getattr(grids, name)[:] = getattr(grids, name)[::-1].copy()
    turned = _clean((grids, COUNT - 1 - current, COUNT - 1 - target, region, contrast, surface))
    np.testing.assert_allclose(COUNT - 1 - turned, expected, atol=.6)


def test_clear_contrast_beside_an_object_keeps_its_photo():
    stack = _stack()
    stack[0]._medium[(1, *BESIDE)] = 3 * 257
    np.testing.assert_array_equal(_clean(stack)[55:65, 103:106], 1)


def test_faint_specks_are_not_objects():
    contrast, strength = np.ones(SHAPE, np.float32), np.full(SHAPE, .1, np.float32)
    contrast[10:20, 10:20] = contrast[OBJECT] = contrast[100:102, 10:12] = 9
    strength[OBJECT] = strength[100:102, 10:12] = 5
    focused = spill.focused_objects(contrast, strength)
    assert focused[OBJECT].all() and focused.sum() == 1600
    stack = _stack(strength=.1)
    np.testing.assert_array_equal(_clean(stack), stack[2])


def test_nothing_changes_when_the_blur_cannot_be_measured():
    stack = _stack()
    stack[0]._gray[:] = stack[0]._gray[FOCUS]
    assert _clean(stack) is stack[2]


def test_the_blur_is_expected_as_far_as_it_grows():
    grids, current, *_ = _stack()
    focused = np.zeros(SHAPE, bool)
    focused[OBJECT] = True
    growth = spill.blur_growth(grids._gray, current, focused)
    assert abs(growth - GROWTH) < .03
    near, far = spill.clean_range(current, focused, GROWTH, COUNT, lambda: None, 1)
    for away in (1, 3, 5):      # cells beside the object; a blur spills over 2.4 times its width
        reached = max(away - 1, 0) / (2.4 * GROWTH)
        assert abs(near[60, 99 + away] - max(FOCUS - reached, 0)) < .6
        assert abs(far[60, 99 + away] - min(FOCUS + reached, COUNT - 1)) < .6
    assert near[60, 10] == 0 and far[60, 10] == COUNT - 1
