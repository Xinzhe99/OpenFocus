"""OpenFocus B can take the detail beside near objects from a merge with OpenFocus C."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.algorithms import depth_parameters, get_fusion, resolve_fusion_parameters, stored_fusion_parameters
from core.registration import RegistrationCancelled
from fusion_methods import _openfocus_edges as edges
from fusion_methods import openfocus_bc

HEIGHT, WIDTH, COUNT = 700, 900, 6
STEP = 65535 // (COUNT - 1)
BAND = np.s_[80:-80, 470:500]       # beside the stem, where the depth shows the near photo


def _fine(picture):
    picture = np.asarray(picture, np.float32)
    return cv2.GaussianBlur(picture, (0, 0), .8) - cv2.GaussianBlur(picture, (0, 0), 4)


def _match(picture, wanted, where=BAND):
    return np.corrcoef(_fine(picture)[where].ravel(), _fine(wanted)[where].ravel())[0, 1]


@pytest.fixture(scope='module')
def pictures():
    """A detailed background, the same with a blurry band, and that detail with a halo and grain besides."""
    rng = np.random.default_rng(3)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 1.6)
    sharp = np.repeat((90 + 20 * texture / texture.std())[..., None], 3, 2)
    sharp[:, 600:] = 30
    blurry = sharp.copy()
    blurry[:, 420:520] = cv2.GaussianBlur(sharp, (0, 0), 9)[:, 420:520]
    other = sharp + rng.normal(0, 1.2, sharp.shape).astype(np.float32)
    other[:, 700:760] += 40 * np.hanning(60)[None, :, None]
    return sharp, *(np.clip(np.rint(picture), 0, 255).astype(np.uint8) for picture in (blurry, other))


@pytest.fixture(scope='module')
def stack():
    """A smooth stem in front of a detailed background, and a depth that shows the near photo beside the stem."""
    rng = np.random.default_rng(5)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 1.6)
    background = np.repeat((90 + 24 * texture / texture.std())[..., None], 3, 2)
    stem = np.zeros((HEIGHT, WIDTH), np.float32)
    stem[:, 380:460] = 1
    frames = []
    for index in range(COUNT):
        cover = cv2.GaussianBlur(stem, (0, 0), .5 + 1.2 * index)[..., None]
        behind = cv2.GaussianBlur(background, (0, 0), .3 + 1.2 * (COUNT - 1 - index))
        image = cover * np.float32([60, 200, 100]) + (1 - cover) * behind + rng.normal(0, .4, (HEIGHT, WIDTH, 3))
        frames.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    codes = np.full((HEIGHT, WIDTH), (COUNT - 1) * STEP, np.uint16)
    codes[:, 330:510] = 0
    return frames, codes, background


def _merged(stack, **options):
    frames, codes, _ = stack
    return np.array(openfocus_bc.openfocus_b_impl(list(frames), depth_override=codes, _depth_override_is_codes=True,
                                                  use_gpu=False, **options))


def test_detail_comes_back_without_halo_and_grain(pictures):
    sharp, blurry, other = pictures
    result = edges.add_edge_detail(blurry.copy(), other)
    assert _match(blurry, sharp) < .5 and _match(result, sharp) > .9
    np.testing.assert_array_equal(result[:, 620:], blurry[:, 620:])         # smooth places: neither halo nor grain
    assert (result != blurry)[:, :380].mean() < .01                         # as much detail in both pictures
    assert abs(result.mean() - blurry.mean()) < .1


def test_a_halo_weakens_the_detail_in_it(pictures):
    _, blurry, other = pictures
    dark = blurry // 8
    veiled = np.clip(dark.astype(np.float32) + (other.astype(np.float32) - blurry), 0, 255)
    plain, bright = (edges.add_edge_detail(dark.astype(np.float32), veiled + more).astype(np.float32) for more in (0, 80))
    assert np.abs(bright - dark)[BAND].mean() < .4 * np.abs(plain - dark)[BAND].mean()


def test_the_division_into_tiles_does_not_show(pictures, monkeypatch):
    _, blurry, other = pictures
    results = []
    for side, workers in ((640, 1), (640, 8), (300, 8), (2000, 1)):
        monkeypatch.setattr(edges, '_TILE', side)
        results.append(edges.add_edge_detail(blurry.astype(np.float32), other.astype(np.float32), workers=workers))
    for result in results[1:]:
        assert np.abs(result - results[0]).max() < .01
    np.testing.assert_array_equal(results[1], results[0])


@pytest.mark.parametrize('kind', ['gray', 'one color', 'float', 'alpha'])
def test_other_pictures(pictures, kind):
    sharp, blurry, other = pictures
    change = {'gray': lambda p: p[..., 1], 'one color': lambda p: p[..., 1:2], 'float': lambda p: p.astype(np.float32),
              'alpha': lambda p: np.dstack([p, np.full(p.shape[:2], 200, np.uint8)])}[kind]
    before = change(blurry).copy()
    result = edges.add_edge_detail(before.copy(), change(other))
    assert result.dtype == before.dtype and result.shape == before.shape
    gained = result if result.ndim == 2 else result[..., 0]
    assert _match(gained, sharp[..., 0]) > .85
    if kind == 'alpha':
        assert (result[..., 3] == 200).all()


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('level', [0, 255])
def test_a_background_without_any_grain_stays_as_it_is(pictures, level):
    """Clipped black or white has no detail and no noise at all, so there is nothing to divide by."""
    sharp, blurry, other = pictures
    inside = np.zeros((HEIGHT, WIDTH), bool)
    inside[250:450, 300:560] = True
    wanted, before, detailed = (np.where(inside[..., None], picture, np.uint8(level)) for picture in (sharp, blurry, other))
    result = edges.add_edge_detail(before.copy(), detailed)
    band = np.s_[270:430, 470:500]
    assert _match(before, wanted, band) < .5 and _match(result, wanted, band) > .9
    away = cv2.dilate(inside.view(np.uint8), np.ones((81, 81), np.uint8)) == 0
    np.testing.assert_array_equal(result[away], level)


def test_small_pictures_are_left_alone(pictures):
    _, blurry, other = pictures
    small = blurry[:60, 420:520].copy()
    np.testing.assert_array_equal(edges.add_edge_detail(small.copy(), other[:60, 420:520]), small)


def test_camera_linear_pictures_are_judged_as_they_look(pictures):
    from utils._linear_tones import LinearTones
    from utils.linear_dng import LinearDNGMetadata
    tones = LinearTones(LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)),
                                          as_shot_neutral=(0.5, 1., 0.7)))
    _, blurry, other = (np.float32(.5) * picture for picture in pictures)
    seen = edges.add_edge_detail(blurry.copy(), other)
    stored = tones.stored(blurry)
    linear = edges.add_edge_detail(stored.copy(), tones.stored(other), tones)
    look = tones.shown(np.rint(linear * 257).astype(np.uint16))
    assert np.abs(look - seen)[BAND].mean() < .15 * np.abs(seen - blurry)[BAND].mean()
    np.testing.assert_array_equal(linear[:, 620:], stored[:, 620:])


def test_a_render_keeps_the_detail_beside_the_stem(stack):
    plain, result = _merged(stack), _merged(stack, edge_detail=True)
    assert _match(result, stack[2]) > _match(plain, stack[2]) + .3
    assert np.abs(result.astype(int) - plain)[:, 560:].mean() < .2


def test_on_by_default_and_not_part_of_the_depth(stack, monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    calls = []
    monkeypatch.setattr(edges, 'add_edge_detail', lambda output, *_args, **_options: calls.append(1) or output)
    for parameters in ({}, {'edge_detail': False}):
        fusion = MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=False, fusion_parameters=parameters)
        fusion.fuse(list(stack[0]))
        assert calls == [1]
    values = resolve_fusion_parameters('openfocus_b')
    assert values['edge_detail'] is True and stored_fusion_parameters('openfocus_b', {})['edge_detail'] is False
    assert 'edge_detail' not in depth_parameters('openfocus_b', values)
    assert 'edge_detail' in {spec.key for spec in get_fusion('openfocus_b').parameters}


def test_progress_and_canceling(stack, pictures):
    steps = []
    _merged(stack, edge_detail=True, progress_callback=lambda done, total: steps.append((done, total)))
    done = [step for step, _ in steps]
    assert done == sorted(done) and steps[-1][0] == steps[-1][1] == 2 * COUNT + 1
    assert set(range(COUNT + 1, 2 * COUNT)) <= set(done)        # the second merge reports too

    def cancel():
        raise RegistrationCancelled()
    with pytest.raises(RegistrationCancelled):
        edges.add_edge_detail(pictures[1].copy(), pictures[2], cancel=cancel)


def test_a_render_in_tiles_has_the_step_too(stack, monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import openfocus_depth

    frames, codes, background = stack
    real, results = openfocus_depth.depth_map, []
    monkeypatch.setattr(openfocus_depth, 'depth_map', lambda *args, **kwargs: real(*args, **kwargs) is None or codes.copy())
    for wanted in (True, False):
        fusion = MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=True, tile_block_size=512, tile_threshold=600,
                                  exposure_match=False, fusion_parameters={'edge_detail': wanted})
        fusion.align_images = lambda *args, **kwargs: None
        results.append(np.array(fusion.fuse(list(frames))))
    result, plain = results
    assert _match(result, background) > _match(plain, background) + .3
    whole = openfocus_bc.finish_tiled(plain.copy(), frames, lambda _index, frame: frame, None, False)
    np.testing.assert_array_equal(np.rint(result), np.rint(whole))


def _tiled(**parameters):
    from core.multi_focus_fusion import MultiFocusFusion
    return MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=True, tile_block_size=512, tile_threshold=600,
                            exposure_match=False, fusion_parameters=parameters)


def test_progress_in_tiles_leaves_room_for_the_step(stack, monkeypatch):
    steps, before, merge = [], [], openfocus_bc.openfocus_c_impl

    def watched(*args, **options):
        before.append(steps[-1])
        return merge(*args, **options)
    monkeypatch.setattr(openfocus_bc, 'openfocus_c_impl', watched)
    _tiled().fuse(list(stack[0]), progress_callback=lambda done, total: steps.append((done, total)))
    done, totals = zip(*steps)
    (tiles, total), = before
    assert set(totals) == {total} and tiles < total and list(done) == sorted(done)
    assert done[-1] == total and done.count(total) == 1 and max(done[:-1]) > tiles      # the second merge reports too
    steps.clear()
    _tiled(edge_detail=False).fuse(list(stack[0]), progress_callback=lambda done, total: steps.append((done, total)))
    assert steps == [(done, tiles) for done in range(1, tiles + 1)]


@pytest.mark.parametrize('where', ['search', 'merge', 'detail'])
def test_the_step_after_the_tiles_can_be_canceled(stack, monkeypatch, where):
    from utils import _repaired_photos
    module, name = {'search': (_repaired_photos, 'repaired_photos'), 'merge': (openfocus_bc, 'openfocus_c_impl'),
                    'detail': (edges, 'add_edge_detail')}[where]
    begun, real, steps = [], getattr(module, name), []
    monkeypatch.setattr(module, name, lambda *args, **options: begun.append(1) or real(*args, **options))
    with pytest.raises(RegistrationCancelled):
        _tiled().fuse(list(stack[0]), should_cancel=lambda: bool(begun),
                      progress_callback=lambda done, total: steps.append((done, total)))
    assert begun and steps[-1][0] < steps[-1][1]


def test_gray_photos_with_a_color_axis_get_the_step_in_tiles():
    """Merged in tiles, their picture has no color axis, but the second merge has one."""
    from core.multi_focus_fusion import MultiFocusFusion
    photos = [np.full((256, 320, 1), 100 + index, np.uint8) for index in range(5)]
    photos[0][:110, 1:160:2] += 40
    photos[4][:110, 161::2] += 40

    def merge(**tiles):
        fusion = MultiFocusFusion('openfocus_b', use_gpu=False, exposure_match=False, **tiles)
        return np.asarray(fusion.fuse(photos, edge_detail=True)).astype(int).squeeze()

    tiled = merge(tile_enabled=True, tile_block_size=192, tile_overlap=16, tile_threshold=200)
    whole = merge(tile_enabled=False)
    assert tiled.shape == whole.shape == (256, 320) and np.abs(tiled - whole).max() <= 1


def test_streaming_is_refused():
    from core.stream_align_fuse import check_streaming_eligibility
    frames = [SimpleNamespace(shape=(1200, 1200, 3), dtype=np.dtype(np.uint8))] * 2
    asked = dict(steps=('openfocus',), algorithm='openfocus_b', use_gpu=True, frames=frames)
    assert check_streaming_eligibility(**asked, fusion_parameters=None).reason == 'edge_detail'
    assert check_streaming_eligibility(**asked, fusion_parameters={'edge_detail': False}).reason != 'edge_detail'


def test_memory_is_counted():
    estimate = get_fusion('openfocus_b').resource_estimator
    from core.algorithms import resolve_runner
    values = resolve_fusion_parameters('openfocus_b')
    without, with_step = (sum(resolve_runner(estimate)(4000, 5000, {**values, 'edge_detail': on}, 40)) for on in (False, True))
    assert with_step > without


def test_rows_of_tiles_worked_on_together_change_nothing(pictures, monkeypatch):
    _, blurry, other = pictures
    monkeypatch.setattr(edges, '_TILE', 128)
    results = []
    for ahead, workers in ((1, 1), (3, 4), (9, 12)):
        monkeypatch.setattr(edges, '_ROWS_AHEAD', ahead)
        results.append(edges.add_edge_detail(blurry.copy(), other, workers=workers))
    assert (results[0] != blurry).any()
    for result in results[1:]:
        np.testing.assert_array_equal(result, results[0])


def test_canceling_drops_the_tiles_already_begun(pictures, monkeypatch):
    _, blurry, other = pictures
    monkeypatch.setattr(edges, '_TILE', 128)
    begun, worked, closing = [], [], Event()

    class Pool(ThreadPoolExecutor):
        """The first tile is canceled; the others wait until the step has dropped what it can."""
        map = staticmethod(map)

        def submit(self, work, place):
            def tile():
                if place == (0, 0):
                    raise RegistrationCancelled
                assert closing.wait(60)
                worked.append(place)
                return work(place)
            begun.append(place)
            return super().submit(tile)

        def shutdown(self, *args, **options):
            closing.set()
            super().shutdown(*args, **options)

    monkeypatch.setattr(edges, 'ThreadPoolExecutor', Pool)
    with pytest.raises(RegistrationCancelled):
        edges.add_edge_detail(blurry.copy(), other, workers=2)
    assert len(begun) == 24 and len(worked) <= 2         # those that the two threads had already taken


@pytest.mark.parametrize('room, most', [(2.5, 2), (.5, 1)])
def test_short_memory_means_fewer_tiles_at_once(pictures, monkeypatch, room, most):
    import threading
    import time
    from core import multi_focus_fusion
    _, blurry, other = pictures
    blurry, other = (np.tile(picture, (3, 1, 1)) for picture in (blurry, other))
    monkeypatch.setattr(edges.os, 'cpu_count', lambda: 8)
    monkeypatch.setattr(multi_focus_fusion, 'memory_budget_bytes', lambda: 1 << 40)
    expected = edges.add_edge_detail(blurry.copy(), other)
    size = blurry.shape[:2]
    added, lock, running, seen = edges._added, threading.Lock(), [0], []

    def counted(*args):
        with lock:
            running[0] += 1
            seen.append(running[0])
        try:
            time.sleep(.01)
            return added(*args)
        finally:
            with lock:
                running[0] -= 1

    monkeypatch.setattr(edges, '_added', counted)
    monkeypatch.setattr(multi_focus_fusion, 'memory_budget_bytes', lambda: int(room * edges._tile_bytes(*size)) + edges._held_bytes(*size))
    np.testing.assert_array_equal(edges.add_edge_detail(blurry.copy(), other), expected)
    assert max(seen) == most
