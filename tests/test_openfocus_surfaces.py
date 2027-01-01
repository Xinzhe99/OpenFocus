"""OpenFocus B keeps near surfaces in front where a far photo has shown through."""
import os
import tracemalloc

import cv2
import numpy as np
import pytest

from core import focus_order
from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_surfaces as surfaces

COUNT, HEIGHT, WIDTH = 16, 360, 480       # size of the half-size planes
STEP = 65535 // (COUNT - 1)
NEAR, FAR = 2, 12
BAR = np.s_[:, 180:300]
HOLE = np.s_[320:440, 410:520]            # in output pixels, inside the near surface
INSIDE = np.s_[324:436, 414:516]        # without the planted edge, which real depth never has
WHOLE = 2592                              # the planes stand for a region of a 20-megapixel photo


@pytest.fixture(scope='module')
def planes():
    """A near striped bar in photo 2 over a brighter-edged far scene in photo 12, as 16-bit gray planes."""
    rng = np.random.default_rng(3)
    blur = lambda image, away: image if not away else cv2.GaussianBlur(image, (0, 0), 1.5 * away)  # noqa: E731
    far, near, cover = (np.full((HEIGHT, WIDTH), value, np.float32) for value in (60, 0, 0))
    far[:, np.arange(WIDTH) % 60 < 30] = 160
    cover[BAR] = 1
    near[BAR] = 90 + 50 * (np.arange(HEIGHT) % 24 < 12)[:, None]
    result = []
    for index in range(COUNT):
        image = blur(far, abs(index - FAR)) * (1 - blur(cover, abs(index - NEAR))) + blur(near, abs(index - NEAR))
        result.append(np.uint16(np.clip(image + rng.normal(0, .7, image.shape), 0, 255) * 257))
    return result


def _codes(hole=HOLE):
    codes = np.full((2 * HEIGHT, 2 * WIDTH), FAR * STEP, np.uint16)
    codes[:, 360:600] = NEAR * STEP
    codes[hole] = FAR * STEP
    return codes


def _measured(planes, near_last=False, extent=WHOLE):
    pick = background.BackgroundPick.for_stack(len(planes), planes[0].shape)
    pick.surfaces = surfaces.FrontSurfaces.for_stack(len(planes), planes[0].shape, near_last, extent)
    pick.begin()
    for index, plane in enumerate(planes):
        pick.measure(index, plane)
    return pick.surfaces


def test_a_far_photo_showing_through_a_near_surface_is_repaired(planes):
    codes = _codes()
    fixed = _measured(planes).repair(codes.copy(), STEP) / STEP
    assert np.abs(fixed[INSIDE] - NEAR).max() < .5
    outside = np.ones(codes.shape, bool)
    outside[300:460, 390:540] = False
    np.testing.assert_array_equal(fixed[outside], codes[outside] / STEP)


def test_the_far_scene_beside_it_is_left_alone(planes):
    codes = _codes(np.s_[:0, :0])
    np.testing.assert_array_equal(_measured(planes).repair(codes.copy(), STEP), codes)


def test_the_order_of_the_photos_does_not_matter(planes):
    expected = _measured(planes).repair(_codes(), STEP)
    last = (COUNT - 1) * STEP
    reversed_codes = _measured(planes[::-1], near_last=True).repair(last - _codes(), STEP)
    np.testing.assert_allclose((last - reversed_codes.astype(int)) / STEP, expected / STEP, atol=.02)


def test_real_far_detail_is_kept(planes):
    """A thin sharp line that only the far photo shows is worth more than the blurry near photo."""
    planes = [plane.copy() for plane in planes]
    rows, columns = (slice(side.start // 2, side.stop // 2) for side in HOLE)
    noise = np.random.default_rng(5).integers(0, 2, (rows.stop - rows.start, columns.stop - columns.start)) * 24000
    planes[FAR][rows, columns] = np.uint16(20000 + noise)
    np.testing.assert_array_equal(_measured(planes).repair(_codes(), STEP), _codes())


def test_codes_at_plane_size_are_repaired_too(planes):
    """The depth pass for short memory works at half size and is enlarged later."""
    codes = _codes()[::2, ::2].copy()
    fixed = _measured(planes).repair(codes, STEP) / STEP
    assert np.abs(fixed[160:220, 205:260] - NEAR).max() < .5


def test_read_only_codes_are_copied(planes):
    codes = _codes()
    codes.flags.writeable = False
    fixed = _measured(planes).repair(codes, STEP)
    assert fixed is not codes and np.abs(fixed[INSIDE] / STEP - NEAR).max() < .5


def test_nothing_happens_without_a_focus_direction_or_a_judgeable_stack():
    make = surfaces.FrontSurfaces.for_stack
    assert make(COUNT, (HEIGHT, WIDTH), None) is None
    assert make(2, (HEIGHT, WIDTH), False) is None
    assert make(COUNT, (90, WIDTH), False) is None
    assert make(COUNT, (HEIGHT, WIDTH), True).near_last


def test_small_photos_need_clearer_evidence():
    make = surfaces.FrontSurfaces.for_stack
    full = make(COUNT, (1944, 2592), False)
    region = make(COUNT, (HEIGHT, WIDTH), False, 2592)
    small = make(COUNT, (HEIGHT, WIDTH), False)
    assert full._need == region._need == surfaces._FRONT_OVER_FAR < small._need
    assert full._unit == 1 and region._unit == 2 and small._unit < 1


@pytest.mark.parametrize('score, kept, stays', [(2.2, .7, False), (2.8, .7, True), (1.3, .9, True), (9., .4, False)])
def test_an_area_that_loses_fine_detail_needs_stronger_evidence(monkeypatch, score, kept, stays):
    """Weak evidence must not blur a sharp blade; clear evidence removes far detail that looks pasted in."""
    front = surfaces.FrontSurfaces.for_stack(COUNT, (HEIGHT, WIDTH), False, WHOLE)
    front.report = []
    details = iter((1., kept))
    monkeypatch.setattr(front, '_shown_detail', lambda _picks: np.full(front.grid_shape, next(details), np.float32))
    moved = np.zeros(front.grid_shape, bool)
    moved[40:60, 50:80] = True
    shift = np.where(moved, np.float32(-5), 0)
    samples = [np.full(front.grid_shape, FAR, np.float32)]
    result = front._confirm(shift, moved, moved.astype(np.int32), np.float32([0, score]), samples)
    np.testing.assert_array_equal(result, shift if stays else 0)


def test_repair_can_be_cancelled(planes):
    class Stop(Exception):
        pass

    def cancel():
        raise Stop

    with pytest.raises(Stop):
        _measured(planes).repair(_codes(), STEP, cancel)


def test_whole_extent_sees_past_a_crop(tmp_path):
    from core.source_frames import crop_frame, scan_source
    path = tmp_path / 'photo.png'
    cv2.imwrite(str(path), np.zeros((300, 400, 3), np.uint8))
    frame = scan_source(str(path))[0]
    assert surfaces.whole_extent([frame]) == 400
    assert surfaces.whole_extent([crop_frame(frame, 10, 20, 100, 90)]) == 400
    assert surfaces.whole_extent([np.zeros((120, 90, 3), np.uint8)]) == 120


def test_focus_direction_comes_from_the_files_and_is_remembered(tmp_path, monkeypatch):
    from core.source_frames import crop_frame, scan_source
    paths = []
    for index in range(3):
        paths.append(str(tmp_path / f'{index}.png'))
        cv2.imwrite(paths[-1], np.full((32, 32, 3), index, np.uint8))
    asked = []
    monkeypatch.setattr(focus_order, '_near_ends', {})
    monkeypatch.setattr(focus_order, 'focus_near_end', lambda given, cancelled=None: asked.append(given) or 2)
    frames = [scan_source(path)[0] for path in paths]
    assert focus_order.frames_near_last(frames) is True
    assert focus_order.frames_near_last([crop_frame(frame, 0, 0, 16, 16) for frame in frames]) is True
    assert asked == [paths]
    os.utime(paths[1], ns=(1, 1))
    assert focus_order.frames_near_last(frames) is True and len(asked) == 2
    monkeypatch.setattr(focus_order, 'focus_near_end', lambda given, cancelled=None: 0 if given == paths[::-1] else None)
    assert focus_order.frames_near_last(frames[::-1]) is False
    assert focus_order.frames_near_last(frames[:2]) is None
    assert focus_order.frames_near_last([np.zeros((32, 32, 3), np.uint8)] * 3) is None


def test_openfocus_b_uses_it_for_render_depth_map_and_tiles_only_when_the_direction_is_known(planes, monkeypatch):
    from core.algorithm_adapters import depth_openfocus_b, depth_openfocus_c
    from core.algorithms import resolve_fusion_parameters
    from core.multi_focus_fusion import MultiFocusFusion
    frames = [np.repeat(cv2.resize((plane >> 8).astype(np.uint8), (2 * WIDTH, 2 * HEIGHT))[..., None], 3, 2) for plane in planes]
    repaired, original = [], surfaces.FrontSurfaces.repair
    monkeypatch.setattr(surfaces.FrontSurfaces, 'repair',
                        lambda self, *args, **kwargs: repaired.append(self.near_last) or original(self, *args, **kwargs))
    fuse = lambda method, **options: MultiFocusFusion(method, use_gpu=False, **options).fuse(frames)  # noqa: E731
    fuse('openfocus_b', tile_enabled=False)
    assert repaired == []
    monkeypatch.setattr(focus_order, 'frames_near_last', lambda given, cancelled=None: len(given) == COUNT)
    fuse('openfocus_b', tile_enabled=False)
    fuse('openfocus_b', tile_enabled=True, tile_block_size=512, tile_threshold=600)
    depth_openfocus_b(frames, **resolve_fusion_parameters('openfocus_b', {}), thread_count=2, use_gpu=False)
    assert repaired == [True, True, True]
    fuse('openfocus_c', tile_enabled=False)
    depth_openfocus_c(frames, **resolve_fusion_parameters('openfocus_c', {}), thread_count=2, use_gpu=False)
    assert repaired == [True, True, True]


def test_ranking_in_small_groups_changes_nothing(monkeypatch):
    stack = np.random.default_rng(3).normal(size=(40, 5000)).astype(np.float32)
    front = surfaces.FrontSurfaces.for_stack(len(stack), (HEIGHT, WIDTH), False)
    whole = front._ranked(stack, 5)
    np.testing.assert_array_equal(whole, np.sort(stack, axis=0)[5])
    monkeypatch.setattr(surfaces, '_at_once', lambda count: 700)
    np.testing.assert_array_equal(front._ranked(stack, 5), whole)
    monkeypatch.undo()
    assert surfaces._at_once(50) == 65536 and surfaces._at_once(1000) * 1000 * 4 <= 2 ** 24


def _filled(count, strength, threads=1):
    front = surfaces.FrontSurfaces.for_stack(count, (HEIGHT, WIDTH), False, WHOLE)
    front.threads = threads
    front.begin()
    for index in range(count):
        front._strength[index] = strength[index]
    return front


def test_a_long_stack_in_scratch_storage_is_not_read_into_memory_at_once(monkeypatch):
    from core.frame_storage import create_frame
    monkeypatch.setattr(surfaces, 'create_transient_frame', create_frame)
    monkeypatch.setattr(surfaces, '_at_once', lambda count: max(1, 2 ** 17 // count))
    rng, used = np.random.default_rng(4), []
    for count in (64, 128, 256):
        front = _filled(count, rng.integers(0, 3000, (count, HEIGHT, WIDTH), np.uint16))
        tracemalloc.start()
        front._front()
        used.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert max(used) < 1.1 * min(used)
    assert max(used) < 256 * (HEIGHT // 2) * (WIDTH // 2) * 4 / 8       # an eighth of the longest stack's averages


def test_the_first_photo_wins_a_tie_however_the_cells_are_grouped(monkeypatch):
    """The same contrast in several photos, in groups of cells that end anywhere."""
    rng = np.random.default_rng(6)
    strength = np.repeat(np.repeat(rng.integers(0, 4, (COUNT, HEIGHT // 40, WIDTH // 40), np.uint16) * 1500, 40, axis=1), 40, axis=2)
    strength[10:] = strength[2:COUNT - 8]
    expected = _filled(COUNT, strength)._front()
    for size, threads in ((7000, 1), (997, 3), (10 ** 6, 1)):
        monkeypatch.setattr(surfaces, '_at_once', lambda count: size)  # noqa: B023
        for found, known in zip(_filled(COUNT, strength, threads)._front(), expected):
            np.testing.assert_array_equal(found, known)
    flat = np.full((COUNT, HEIGHT, WIDTH), 400, np.uint16)
    flat[[5, 11]] = 6000
    assert np.abs(_filled(COUNT, flat)._front()[0] - 5).max() < .01


@pytest.mark.parametrize('count', [COUNT, 3 * COUNT])
def test_the_memory_estimate_covers_the_repair(planes, count):
    front = _measured([planes[index * COUNT // count] for index in range(count)])
    step = 65535 // (count - 1)
    codes = (_codes() // STEP * (count // COUNT) * step).astype(np.uint16)
    front.threads = 1
    # The averages of all photos take less than the grids that are stored already, and share their RAM cap.
    averages = count * (front.grid_shape[0] // 2) * (front.grid_shape[1] // 2) * 4
    tracemalloc.start()
    front.repair(codes, step)
    used = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert front.report and averages < front.nbytes and used <= front.working_bytes + averages
