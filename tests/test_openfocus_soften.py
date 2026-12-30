"""Smoother background of OpenFocus B: softer blurry areas without new outlines, and off unless asked for."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.algorithms import get_fusion, resolve_fusion_parameters
from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_soften as softening
from fusion_methods import _openfocus_spill as spill
from test_openfocus_background import BACKDROP, COUNT, HEIGHT, STEP, WIDTH, _codes, stack  # noqa: F401

INNER = np.s_[170:310, 80:220]      # inside the sharp subject

SHAPE, PHOTOS = (120, 160), 41
SUBJECT = np.s_[45:75, 65:95]


@pytest.fixture(scope='module')
def faint(stack):   # noqa: F811
    """The same scene before a backdrop without clear shapes."""
    blobs = np.random.default_rng(7).normal(size=(HEIGHT, WIDTH)).astype(np.float32)
    return [np.clip(np.rint(frame - 140 * cv2.GaussianBlur(blobs, (0, 0), 7 + 2.5 * (COUNT - 1 - index))[..., None]), 0, 255)
            .astype(np.uint8) for index, frame in enumerate(stack)]


def _scene(mark=None):
    """Grids of a backdrop that is clearest in the last photo, with a mark that only the photos in ``mark`` show."""
    grids = background.BackgroundPick.for_stack(PHOTOS, (SHAPE[0] * 4, SHAPE[1] * 4))
    grids.begin()
    assert grids.grid_shape == SHAPE
    blobs = np.random.default_rng(3).normal(size=SHAPE).astype(np.float32)
    for index in range(PHOTOS):
        size = 4 + .3 * (PHOTOS - 1 - index)
        gray = 90 + cv2.GaussianBlur(blobs, (0, 0), size) * 60
        if mark is not None and index in mark:
            gray[50:70, 20:40] += 12
        grids._gray[index] = np.rint(gray * 257)
        grids._medium[index] = np.square(.02 * 257)
    target = np.full(SHAPE, PHOTOS - 1, np.float32)
    grids.far_last = True
    return grids, target


def _soften(grids, target, region=None, surface=None):
    region = np.ones(SHAPE, np.float32) if region is None else region
    surface = np.full(SHAPE, -1, np.float32) if surface is None else surface
    return softening.soften(grids, target.copy(), region, target, np.ones(SHAPE, np.float32), surface, 0, PHOTOS)


def _shown(grids, picks):
    rows, columns = np.ogrid[:SHAPE[0], :SHAPE[1]]
    low = np.clip(picks.astype(int), 0, PHOTOS - 2)
    a, b = (grids._gray[k, rows, columns].astype(np.float32) for k in (low, low + 1))
    return (a + (picks - low) * (b - a)) / 257


def test_a_plain_backdrop_moves_half_the_way_to_its_most_blurred_photo():
    grids, target = _scene()
    result = _soften(grids, target)
    np.testing.assert_allclose(result, target / 2, atol=.5)
    assert _shown(grids, result).std() < .8 * _shown(grids, target).std()


def test_the_order_of_the_photos_does_not_matter():
    grids, target = _scene()
    expected = _soften(grids, target)
    for name in ('_medium', '_gray'):
        getattr(grids, name)[:] = getattr(grids, name)[::-1].copy()
    grids.far_last = False
    np.testing.assert_allclose(PHOTOS - 1 - _soften(grids, PHOTOS - 1 - target), expected, atol=.01)


def test_something_that_only_other_photos_show_is_not_brought_in():
    grids, target = _scene(mark=range(0, 30))
    result = _soften(grids, target)
    before, after = _shown(grids, target), _shown(grids, result)
    beside, inside = np.s_[50:70, 4:14], np.s_[52:68, 22:38]
    contrast = lambda image: abs(float(image[inside].mean() - image[beside].mean()))  # noqa: E731
    assert contrast(after) < contrast(before) + 1.5, 'the mark is 12 levels brighter where it shows'
    assert result[inside].min() > 30
    np.testing.assert_allclose(result[90:, 110:], PHOTOS // 2, atol=1)     # far from it the backdrop is softer


def test_a_shape_that_stands_out_keeps_its_photo():
    grids, target = _scene()
    surface = np.full(SHAPE, -1, np.float32)
    surface[SUBJECT] = PHOTOS - 1
    result = _soften(grids, target, surface=surface)
    np.testing.assert_allclose(result[50:70, 70:90], PHOTOS - 1, atol=.1)
    np.testing.assert_allclose(result[:20, :30], PHOTOS // 2, atol=1)


@pytest.mark.parametrize('place, moves', [(1., -1), (.75, -1), (.5, 0), (.25, 1), (0., 1)])
def test_without_a_known_direction_the_backdrop_itself_tells_the_far_end(place, moves):
    grids, _ = _scene()
    grids.far_last, target = None, np.full(SHAPE, place * (PHOTOS - 1), np.float32)
    result = _soften(grids, target)
    if not moves:
        assert result is target
    else:
        assert np.sign(np.round((result - target).mean())) == moves


def test_the_depth_map_is_softer_only_on_request(faint, stack, monkeypatch):    # noqa: F811
    direction = [False]
    monkeypatch.setattr('core.focus_order.frames_near_last', lambda *_args, **_options: direction[0])
    plain = _codes(faint, _background=True)
    np.testing.assert_array_equal(_codes(faint, _background=True, smooth_background=False), plain)
    softer = _codes(faint, _background=True, smooth_background=True)
    assert softer[BACKDROP].mean() < plain[BACKDROP].mean() - STEP
    np.testing.assert_array_equal(softer[INNER], plain[INNER])
    np.testing.assert_array_equal(_codes(faint, _background=True, smooth_background=True, thread_count=1), softer)
    clear = _codes(stack, _background=True)     # this backdrop has shapes of its own
    np.testing.assert_allclose(_codes(stack, _background=True, smooth_background=True)[BACKDROP], clear[BACKDROP], atol=.05 * STEP)
    direction[0] = True     # the files decide which way is softer
    assert _codes(faint, _background=True, smooth_background=True)[BACKDROP].mean() > plain[BACKDROP].mean()


def test_gpu_matches_cpu(faint):
    from fusion_methods._openfocus_gpu import GpuError, Merge
    try:
        gpu = Merge(WIDTH, 1)
    except GpuError:
        pytest.skip('no OpenCL GPU')
    options = dict(_background=True, smooth_background=True)
    np.testing.assert_array_equal(_codes(faint, use_gpu=True, _gpu=gpu, **options), _codes(faint, **options))


@pytest.mark.parametrize('tiled', [False, True])
def test_the_exported_depth_and_tiles_follow_the_setting(faint, tiled):
    from core.algorithm_adapters import depth_openfocus_b
    from core.multi_focus_fusion import MultiFocusFusion

    def place(on):
        """The mean place of the backdrop in the stack, from 0 to 1."""
        values = {'smooth_background': on}
        if tiled:
            depth = MultiFocusFusion('openfocus_b', use_gpu=False)._compute_tiled_b_depth(
                faint, None, HEIGHT, WIDTH, 3, False, None, False, None, 2, None, values)[1] / 65535
        else:
            depth = depth_openfocus_b(faint, **resolve_fusion_parameters('openfocus_b', values, depth=True),
                                      thread_count=2, use_gpu=False)
            depth = np.asarray(depth) / (COUNT - 1)
        return float(depth[BACKDROP].mean())
    assert 0 < place(True) < place(False) - .1 < 1


@pytest.mark.parametrize('tiles', [False, True])
def test_a_render_shows_the_backdrop_softer(faint, tiles):
    from core.multi_focus_fusion import MultiFocusFusion
    options = dict(use_gpu=False, tile_enabled=tiles, tile_block_size=256, tile_overlap=32, tile_threshold=256)
    plain, off, softer = (
        np.asarray(MultiFocusFusion('openfocus_b', fusion_parameters=extra, **options).fuse(faint))
        for extra in ({}, {'smooth_background': False}, {'smooth_background': True}))
    np.testing.assert_array_equal(plain, off)
    contrast = lambda image: cv2.GaussianBlur(image[BACKDROP].astype(np.float32), (0, 0), 3).std()  # noqa: E731
    assert contrast(softer) < .9 * contrast(plain)
    np.testing.assert_array_equal(softer[INNER], plain[INNER])


def test_the_live_preview_shows_it_and_asks_the_files_for_the_direction(faint, monkeypatch):
    from core.live_preview import LivePreviewRequest, LivePreviewSession
    asked, answer = [], [False]
    monkeypatch.setattr('core.focus_order.files_near_last', lambda paths, **_: asked.append(list(paths)) or answer[0])

    def shown(session, **values):
        image = session.render(LivePreviewRequest(method='openfocus_b', parameters=values)).image_bgr
        scale = image.shape[0] / HEIGHT
        rows, columns = (slice(int(part.start * scale), int(part.stop * scale)) for part in BACKDROP)
        return image, cv2.GaussianBlur(image[rows, columns].astype(np.float32), (0, 0), 3).std()

    with LivePreviewSession(faint, size='medium', align_method='none') as session:
        plain, before = shown(session)
        np.testing.assert_array_equal(shown(session, smooth_background=False)[0], plain)
        assert not asked, 'reading the files can take seconds'
        assert shown(session, smooth_background=True)[1] < .9 * before
        shown(session, smooth_background=True, radius=6)
        assert len(asked) == 1
        np.testing.assert_array_equal(shown(session)[0], plain)     # it can be turned off again
    answer[0] = True
    with LivePreviewSession(faint, size='medium', align_method='none') as session:
        assert shown(session, smooth_background=True)[1] > .95 * before     # the other way is not softer


@pytest.mark.parametrize('kind', [str, Path])
def test_a_live_preview_of_file_names_asks_the_same_files(faint, tmp_path, monkeypatch, kind):
    from core.live_preview import LivePreviewRequest, LivePreviewSession
    paths, asked = [tmp_path / f'{index:02}.png' for index in range(len(faint))], []
    for path, frame in zip(paths, faint):
        assert cv2.imwrite(str(path), frame)
    monkeypatch.setattr('core.focus_order.files_near_last', lambda files, **_: asked.append(list(files)))
    with LivePreviewSession([kind(path) for path in paths], size='small', align_method='none') as session:
        session.render(LivePreviewRequest(method='openfocus_b', parameters={'smooth_background': True}))
    assert asked == [[str(path) for path in paths]]


def test_the_setting_belongs_to_the_depth_and_older_settings_leave_it_off():
    assert resolve_fusion_parameters('openfocus_b')['smooth_background'] is False
    assert 'smooth_background' in {spec.key for spec in get_fusion('openfocus_b').depth.parameters}
    assert resolve_fusion_parameters('openfocus_b', {'radius': 5}, depth=True)['smooth_background'] is False
    for method in ('openfocus_a', 'openfocus_c'):
        assert 'smooth_background' not in resolve_fusion_parameters(method)


def test_cancelling_stops_the_step():
    from core.registration import RegistrationCancelled
    grids, target = _scene()

    def cancel():
        raise RegistrationCancelled()
    with pytest.raises(RegistrationCancelled):
        softening.soften(grids, target.copy(), np.ones(SHAPE, np.float32), target, np.ones(SHAPE, np.float32),
                         np.full(SHAPE, -1, np.float32), 0, PHOTOS, cancel)


FOCUS, GROWTH = 26, .1      # photo; cells of blur per photo
OBJECT = np.s_[40:80, 60:100]


@pytest.fixture(scope='module')
def spilling():
    """Brightness grids of a textured object that is sharp in photo ``FOCUS`` and blurs evenly from there."""
    sharp = np.full(SHAPE, 60, np.float32)
    sharp[OBJECT] = 120 + np.random.default_rng(4).normal(0, 40, (40, 40))
    widths = [GROWTH * abs(index - FOCUS) for index in range(PHOTOS)]
    return np.stack([np.rint((cv2.GaussianBlur(sharp, (0, 0), width) if width else sharp) * 257).astype(np.uint16) for width in widths])


def test_the_blur_is_expected_as_far_as_it_grows(spilling):
    current = np.full(SHAPE, 22, np.float32)
    current[OBJECT] = FOCUS
    focused = np.zeros(SHAPE, bool)
    focused[OBJECT] = True
    growth = spill.blur_growth(spilling, current, focused)
    assert abs(growth - GROWTH) < .03
    near, far = spill.clean_range(current, focused, GROWTH, PHOTOS, lambda: None, 1)
    for away in (1, 3, 5):      # cells beside the object; a blur spills over 2.4 times its width
        reached = max(away - 1, 0) / (2.4 * GROWTH)
        assert abs(near[60, 99 + away] - max(FOCUS - reached, 0)) < .6
        assert abs(far[60, 99 + away] - min(FOCUS + reached, PHOTOS - 1)) < .6
    assert near[60, 10] == 0 and far[60, 10] == PHOTOS - 1


def test_the_blur_of_a_focused_object_is_not_taken_for_a_softer_backdrop(spilling):
    grids, target = _scene()
    grids._gray[:] = spilling
    grids._medium[(slice(None), *OBJECT)] = 8 * 257
    target[OBJECT], contrast = FOCUS, np.ones(SHAPE, np.float32)
    contrast[OBJECT] = 9
    region = (contrast < 2).astype(np.float32)
    result = softening.soften(grids, target.copy(), region, target, contrast, np.full(SHAPE, -1, np.float32), 0, PHOTOS)
    beside, away = (_shown(grids, result)[place] for place in (np.s_[50:70, 101:106], np.s_[10:110, 140:155]))
    assert beside.max() < _shown(grids, target)[50:70, 101:106].max() + 1
    assert away.max() < 61 and result[10:110, 140:155].mean() < target.max() - 5


def test_faint_specks_are_not_objects():
    contrast, strength = np.ones(SHAPE, np.float32), np.full(SHAPE, .1, np.float32)
    contrast[10:20, 10:20] = contrast[OBJECT] = contrast[100:102, 10:12] = 9
    strength[OBJECT] = strength[100:102, 10:12] = 5
    focused = spill.focused_objects(contrast, strength)
    assert focused[OBJECT].all() and focused.sum() == 1600
