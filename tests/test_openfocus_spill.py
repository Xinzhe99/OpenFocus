"""The blur of a focused object must not choose the photo of the smooth background beside it."""
import cv2
import numpy as np

from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_spill as spill

COUNT, FOCUS, GROWTH, SHAPE = 40, 26, .1, (120, 160)        # photos; cells of blur per photo; cells
OBJECT = np.s_[40:80, 60:100]
BESIDE = np.s_[50:70, 102:107]        # within the blur of the first photo
AWAY = np.s_[10:110, 140:155]


def _stack(strength=8., growth=GROWTH):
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
        width = growth * abs(index - FOCUS)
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


RIM = np.s_[50:70, 101:104]


def _edge(stack=None):
    """The same scene with photo 1, which shows the object's blur, kept in the margin beside the object."""
    grids, current, _, region, contrast, _ = stack or _stack()
    grids._fine[:] = 30
    grids._fine[(FOCUS, *OBJECT)] = 900
    current[RIM] = 1
    return grids, current, np.zeros(SHAPE, np.float32), current.copy(), contrast, np.full(SHAPE, FOCUS, np.float32)


def _picked(edge):
    weight, target = spill.clean_edges(*edge, 0, COUNT)
    return edge[1] + weight * (target - edge[1])


def test_the_margin_beside_an_object_loses_its_spill():
    edge = _edge()
    result = _picked(edge)
    grids, rows, columns = edge[0], *np.mgrid[52:68, 101:104]
    seen = lambda picks: grids._gray[np.rint(picks[52:68, 101:104]).astype(int), rows, columns] / 257.  # noqa: E731
    assert seen(edge[1]).mean() > 63 and seen(result).max() < 61.5       # the background is 60
    np.testing.assert_array_equal(result[45:75, 65:95], FOCUS)
    np.testing.assert_array_equal(result[AWAY], 22)


def test_visible_detail_beside_an_object_keeps_its_photo():
    edge = _edge()
    edge[0]._fine[(1, *RIM)] = 12 * 257      # far more than the spill has of its own
    np.testing.assert_array_equal(_picked(edge)[53:67, 101:104], 1)


def test_changes_that_go_both_ways_are_no_spill():
    edge = _edge()
    rows = np.arange(SHAPE[0]) // 2 % 2 == 0
    for index in range(8):      # these photos show dark and bright needles behind the object
        edge[0]._gray[index][rows, 100:112], edge[0]._gray[index][~rows, 100:112] = 20 * 257, 100 * 257
    np.testing.assert_array_equal(_picked(edge)[53:67, 101:104], 1)


def test_light_that_jumps_is_no_spill():
    edge = _edge()
    edge[0]._gray[:4] = np.rint(edge[0]._gray[:4] * 1.4)
    np.testing.assert_array_equal(_picked(edge), edge[1])


def test_the_photo_between_two_objects_shows_least_of_both_blurs():
    focus = np.zeros((40, 60), np.float32)
    focused = np.zeros(focus.shape, bool)
    focused[:, :20] = focused[:, 26:] = True
    focus[:, :20], focus[:, 26:] = 10, 30
    near, far = spill.clean_range(focus, focused, .5, COUNT, lambda: None, 1, exact=True)
    assert (near > far)[20, 21:25].all()
    np.testing.assert_allclose(((near + far) / 2)[20, 22:24], 20, atol=1)


def test_a_gap_between_two_objects_takes_the_photo_between_them():
    grids, current, weight, target, contrast, sharpest = _edge()
    other, gap, focus = np.s_[40:80, 102:142], np.s_[50:70, 100:102], 16
    rng = np.random.default_rng(5)
    shape = np.zeros(SHAPE, np.float32)
    shape[other] = 60 + rng.normal(0, 40, (40, 40))
    for index in range(COUNT):
        width = GROWTH * abs(index - focus)
        spread = cv2.GaussianBlur(shape, (0, 0), width) if width else shape
        grids._gray[index] = np.rint(np.clip(grids._gray[index] + spread * 257., 0, 65535))
        grids._medium[(index, *other)] = 8 * 257
    grids._fine[(FOCUS, *RIM)], grids._fine[(focus, *other)] = 30, 900
    current[RIM] = 22
    contrast[other], sharpest[other], current[other] = 9, focus, focus
    current[gap] = 1
    weight, target = spill.clean_edges(grids, current, weight, current.copy(), contrast, sharpest, 0, COUNT)
    result = (current + weight * (target - current))[55:65, 100:102]
    assert abs(result.mean() - (FOCUS + focus) / 2) < 1.5, result


def test_every_depth_of_a_slanted_object_counts_by_itself():
    count = 200
    focus = np.broadcast_to(np.linspace(20, 180, 161, dtype=np.float32), (40, 161)).copy()
    focused = np.zeros(focus.shape, bool)
    focused[:20] = True
    near, far = spill.clean_range(focus, focused, .1, count, lambda: None, 1, exact=True)
    np.testing.assert_allclose(near[20, 20:140], focus[20, 20:140], atol=2)
    np.testing.assert_allclose(far[20, 20:140], focus[20, 20:140], atol=2)


def test_only_the_margin_beside_objects_changes():
    edge = _edge(_stack(growth=.3))
    far_out = np.s_[50:70, 108:111]
    edge[1][far_out] = 1
    grids, rows, columns = edge[0], *np.mgrid[50:70, 108:111]
    assert (grids._gray[1, rows, columns] / 257. - 60).min() > 2, 'the spill must reach this far'
    weight, target = spill.clean_edges(*edge, 0, COUNT)
    np.testing.assert_array_equal((edge[1] + weight * (target - edge[1]))[52:68, 109:111], 1)


def test_a_shape_of_the_last_photo_keeps_it_away_from_focused_objects():
    """Photo 39 shows a blurry shape best; the end of the stack alone does not make that a spill."""
    grids, current, target, region, contrast, surface = _stack()
    shape = np.s_[100:116, 20:120]        # far below the object
    grids._medium[(COUNT - 1, *shape)] = .6 * 257
    surface[shape] = target[shape] = COUNT - 1
    surface[100:116, 60:62] = target[100:116, 60:62] = 30     # noise lets a few cells choose another photo
    result = _clean((grids, current, target, region, contrast, surface))
    np.testing.assert_allclose(result[104:112, 66:115], COUNT - 1, atol=.5)
    beside = np.s_[50:70, 107:111]        # within reach of the object's outline an end can be its spill
    surface[beside] = target[beside] = 0
    result = _clean((grids, current, target, region, contrast, surface))
    assert np.abs(result[55:65, 107:109] - 22).max() < 4


def test_no_band_is_left_inside_a_spill_that_stays():
    now, clean = np.full((20, 30), 60, np.float32), np.full((20, 30), 60, np.float32)
    away = np.maximum(np.arange(30, dtype=np.float32) - 9, 0) * np.ones((20, 1), np.float32)
    now[:, 10:16] = 80
    toward = np.ones(now.shape, np.float32)
    whole, part = np.zeros(now.shape, np.float32), np.zeros(now.shape, np.float32)
    whole[:, 10:16] = 1
    part[:, 10:12] = 1        # the spill stays farther out
    np.testing.assert_array_equal(spill._without_bands(whole, now, clean, toward, away), whole)
    assert spill._without_bands(part, now, clean, toward, away).max() == 0
