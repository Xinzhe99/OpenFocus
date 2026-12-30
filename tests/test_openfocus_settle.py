"""OpenFocus B keeps a large blurry area on one photo where switches between photos would show."""
import cv2
import numpy as np
import pytest

from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_settle as settling
from fusion_methods.openfocus_depth import depth_map

COUNT = 12
LEVEL = 257.
AREA = np.s_[20:200, 30:300]
SPOT = np.s_[90:104, 150:166]


def _scene(*, moves=6., noise=.6):
    """Grids of a blurry area whose picks are scattered over all photos.

    Every photo shows it ``moves`` levels brighter than the next one, as when the camera slips.
    """
    grids = background.BackgroundPick.for_stack(COUNT, (972, 1296))
    grids.begin()
    rng = np.random.default_rng(3)
    grids._fine[:], grids._medium[:] = noise * LEVEL, .2 * LEVEL
    grids._gray[:] = np.uint16(LEVEL) * np.rint(120 - moves * np.arange(COUNT))[:, None, None].astype(np.uint16)
    grids._medium[COUNT - 1] = .3 * LEVEL                   # the farthest photo is slightly clearer
    weight = np.zeros(grids.grid_shape, np.float32)
    weight[AREA] = 1
    grids._fine[:, weight == 0] = 3 * LEVEL                 # around it lies the focused subject
    picks = cv2.GaussianBlur(rng.normal(size=grids.grid_shape), (0, 0), 3)
    picks = np.clip((picks / picks.std() + 2) * (COUNT - 1) / 4, 0, COUNT - 1).astype(np.float32)
    return grids, weight, picks


def _settle(grids, weight, picks, **kwargs):
    best = np.square(np.asarray(grids._medium, np.float32)).max(axis=0)
    share, target = settling.settle(grids, picks, weight, picks.copy(), best, 0, COUNT, **kwargs)
    return share, target, picks + share * (target - picks)


def _spread(shown, place=np.s_[40:180, 60:270]):
    return float(np.ptp(shown[place]))


def test_area_with_visible_switches_settles_on_the_photo_it_can_share():
    grids, weight, picks = _scene()
    assert _spread(picks) > 5, 'the scene must show the scattered picks being fixed'
    _, _, shown = _settle(grids, weight, picks)
    np.testing.assert_allclose(shown[40:180, 60:270], COUNT - 1, atol=.1)
    np.testing.assert_array_equal(shown[weight == 0], picks[weight == 0])


def test_photos_that_agree_are_left_alone():
    grids, weight, picks = _scene(moves=.1)
    target = picks.copy()
    best = np.square(np.asarray(grids._medium, np.float32)).max(axis=0)
    share, kept = settling.settle(grids, picks, weight, target, best, 0, COUNT)
    assert share is weight and kept is target


def test_small_blurry_areas_are_left_alone():
    grids, weight, picks = _scene()
    weight[:] = 0
    weight[40:60, 40:70] = 1
    _, _, shown = _settle(grids, weight, picks)
    np.testing.assert_array_equal(shown, picks)


def test_a_part_that_is_clearly_better_in_another_photo_keeps_it():
    grids, weight, picks = _scene()
    clear = np.s_[60:140, 60:140]
    picks[clear] = 3
    grids._medium[3][clear] = 4 * LEVEL
    _, _, shown = _settle(grids, weight, picks)
    np.testing.assert_allclose(shown[75:125, 75:125], 3, atol=.6)
    np.testing.assert_allclose(shown[60:180, 200:280], COUNT - 1, atol=.1)


@pytest.mark.parametrize(('fine', 'joins'), [(.9, True), (2.5, False)])
def test_noise_of_a_brighter_photo_is_not_taken_for_detail(fine, joins):
    """A spot was kept out for its fine contrast in photo 0, the brightest and so the noisiest."""
    grids, weight, picks = _scene()
    grids._fine[0] = .8 * LEVEL
    grids._fine[0][SPOT] = fine * LEVEL
    weight[SPOT], picks[SPOT] = 0, 0
    _, _, shown = _settle(grids, weight, picks)
    middle = shown[94:100, 155:161]
    np.testing.assert_allclose(middle, COUNT - 1 if joins else 0, atol=.2)


def test_an_area_that_would_not_improve_stays_whole(monkeypatch):
    grids, weight, picks = _scene()
    monkeypatch.setattr(settling, '_WORTH', 0.)
    _, _, shown = _settle(grids, weight, picks)
    np.testing.assert_array_equal(shown, picks)


def test_cancel_stops_it():
    grids, weight, picks = _scene()

    class Stop(Exception):
        pass

    def cancel():
        raise Stop

    with pytest.raises(Stop):
        _settle(grids, weight, picks, cancel=cancel)


@pytest.fixture(scope='module')
def slipping():
    """A sharp subject in front of a backdrop that every photo shows from another side."""
    rng = np.random.default_rng(11)
    height, width, count = 480, 640, 8
    wall = cv2.GaussianBlur(rng.normal(size=(height + 200, width)).astype(np.float32), (0, 0), 26)
    wall *= 26 / wall.std()
    texture = rng.uniform(-45, 45, (height, width)).astype(np.float32)
    frames = []
    for index in range(count):
        image = 110 + wall[24 * index:24 * index + height]
        subject = 70 + cv2.GaussianBlur(texture, (0, 0), .3 + 1.5 * abs(index - 3))
        image[330:, :] = subject[330:, :]
        image = image + rng.normal(0, 1.2, image.shape)
        frames.append(np.repeat(np.clip(np.rint(image), 0, 255).astype(np.uint8)[..., None], 3, axis=2))
    return frames


def _codes(frames, **kwargs):
    options = dict(thread_count=2, return_codes=True, half_resolution=True, preserve_detail=True, feather=3,
                   use_gpu=False, _background=True)
    return np.asarray(depth_map(frames, None, 17, 6, None, **{**options, **kwargs}))


def test_render_of_a_slipping_stack_shows_one_backdrop(slipping, monkeypatch):
    after = _codes(slipping)
    np.testing.assert_array_equal(_codes(slipping, thread_count=1), after)
    monkeypatch.setattr(settling, 'settle', lambda grids, current, weight, target, *rest: (weight, target))
    before = _codes(slipping)
    step = 65535 // (len(slipping) - 1)
    backdrop = np.s_[20:260, 20:620]
    away = lambda codes: float(np.mean(np.abs(codes[backdrop] / step - np.median(codes[backdrop] / step)) > .5))  # noqa: E731
    assert away(before) > .25, 'the scene must show the scattered picks being fixed'
    assert away(after) < .4 * away(before)
    np.testing.assert_array_equal(after[380:], before[380:])


def test_gpu_matches_cpu(slipping):
    from fusion_methods._openfocus_gpu import GpuError, Merge
    try:
        gpu = Merge(slipping[0].shape[1], 1)
    except GpuError:
        pytest.skip('no OpenCL GPU')
    seen = []
    codes = _codes(slipping, use_gpu=True, _gpu=gpu, device_callback=seen.append)
    if seen == ['CPU']:
        pytest.skip('GPU depth did not fit')
    np.testing.assert_array_equal(codes, _codes(slipping))


def test_a_region_shows_the_photos_that_the_whole_picture_shows(slipping):
    """One photo is chosen for a whole blurry area, so a region needs all of it."""
    from core.algorithms import resolve_fusion_parameters
    from ui.compare_worker import PreviewWorker
    values = {'openfocus_b': resolve_fusion_parameters('openfocus_b', {})}
    shared, region = {'exposure_match': False, 'use_gpu': False, 'thread_count': 2}, (220, 222, 40, 40)
    whole, part = (PreviewWorker(slipping, ['openfocus_b'], values, shared, region, roi_only=only)._fuse('openfocus_b')[0]
                   for only in (False, True))
    np.testing.assert_array_equal(part, np.asarray(whole)[222:262, 220:260])


def test_switches_native_matches_fallback(monkeypatch):
    if settling._native is None or not hasattr(settling._native, 'of_b_settle_switches_f32'):
        pytest.skip('native stack kernels unavailable')
    grids, _, picks = _scene(moves=.1)
    native = settling._switches(grids, picks, 0, COUNT)
    monkeypatch.setattr(settling, '_native', None)
    fallback = settling._switches(grids, picks, 0, COUNT)
    np.testing.assert_allclose(native, fallback, atol=1e-5)


def test_shared_photo_native_matches_fallback(monkeypatch):
    if settling._native is None or not hasattr(settling._native, 'of_b_settle_shared_photo_f16'):
        pytest.skip('native stack kernels unavailable')
    grids, _, _ = _scene()
    box = np.s_[60:180, 90:240]
    area = settling._Area(grids, box, np.ones((120, 150), bool), 0, COUNT)
    rng = np.random.default_rng(5)
    shape = (120, 150)
    present = rng.uniform(0, COUNT - 1, shape).astype(np.float32)
    best = np.square(np.asarray(grids._medium, np.float32)).max(axis=0)[box].astype(np.float32)
    active = rng.random(shape) < .6
    cancel = lambda: None  # noqa: E731
    native = settling._shared_photo(area, present, active, best, cancel)
    monkeypatch.setattr(settling, '_native', None)
    fallback = settling._shared_photo(area, present, active, best, cancel)
    np.testing.assert_allclose(native, fallback, atol=1e-5)
