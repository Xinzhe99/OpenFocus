"""OpenFocus B merges the smooth parts of the photos at several scales."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fusion_methods import _openfocus_blend as blending
from fusion_methods import _openfocus_scales as scales

CELL, STEP = 4, 6553
SHAPE = 480, 640            # pixels


def _merge(photos, codes, boxes=None, order=None, use_gpu=False):
    grid = codes.shape[0] // CELL, codes.shape[1] // CELL
    merge = scales.ScaleMerge(grid, CELL, codes, STEP)
    merge.reset(use_gpu)
    whole = tuple(slice(0, side) for side in grid)
    for index in order or range(len(photos)):
        near = np.abs(codes.astype(int) - index * STEP) < STEP
        shown = near.reshape(grid[0] // 2, 2 * CELL, grid[1] // 2, 2 * CELL).any(axis=(1, 3))
        if areas := merge.areas(shown):
            box = whole if boxes == 'whole' else merge.around(areas)
            merge.add(index, blending.cell_means(photos[index], 256, CELL, box), areas, box)
            assert not use_gpu or merge._device is not None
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


@pytest.fixture
def gpu():
    from fusion_methods._openfocus_scales_gpu import BlendGpuError, DeviceSums
    try:
        DeviceSums([(120, 160), (60, 80), (30, 40), (15, 20)], (4,)).close()
    except BlendGpuError as exc:
        pytest.skip(f'no OpenCL GPU for blending: {exc}')


@pytest.mark.parametrize('channels', [(), (1,), (3,), (4,)])
def test_the_gpu_gives_the_same_picture(gpu, channels):
    photos, codes = _photos(4, channels), _seam()
    photos = [np.clip(photo.astype(int) + np.random.default_rng(index).integers(-20, 20, photo.shape), 0, 255).astype(np.uint8)
              for index, photo in enumerate(photos)]
    codes[200:260, 100:180], codes[40:70, 500:560] = 2 * STEP, 3 * STEP - 900
    codes[300:, 200:420] = np.linspace(0, 3 * STEP, 220).astype(np.uint16)
    found = _merge(photos, codes, use_gpu=True)
    np.testing.assert_allclose(found, _merge(photos, codes), atol=.01)
    np.testing.assert_array_equal(_merge(photos, codes, order=[2, 0, 3, 1], use_gpu=True), found)


@pytest.mark.parametrize('grid', [(2, 2), (2, 40), (10, 14), (66, 6)])
def test_the_gpu_treats_the_borders_of_small_pictures_alike(gpu, grid):
    codes = np.random.default_rng(7).choice([0, STEP // 3, STEP], (grid[0] // 2, grid[1] // 2)).astype(np.uint16)
    codes = np.repeat(np.repeat(codes, 2 * CELL, axis=0), 2 * CELL, axis=1)
    photos = [np.random.default_rng(index).integers(0, 256, (*codes.shape, 3), np.uint8) for index in range(2)]
    np.testing.assert_allclose(_merge(photos, codes, use_gpu=True), _merge(photos, codes), atol=.01)


@pytest.mark.parametrize('broken', ('_device', '_free_vram', 'probe_memory'))
def test_a_device_that_fails_at_the_start_leaves_the_merge_to_the_processor(monkeypatch, broken):
    pytest.importorskip('pyopencl')
    from core import resource_policy
    from fusion_methods import _openfocus_gpu as merge_gpu

    def fail(*_arguments):
        raise RuntimeError('the driver gave up')

    found = SimpleNamespace(host_unified_memory=broken == 'probe_memory', max_mem_alloc_size=1 << 40)
    monkeypatch.setattr(merge_gpu, '_device', lambda _cl: found)
    monkeypatch.setattr(resource_policy if broken == 'probe_memory' else merge_gpu, broken, fail)
    merge = scales.ScaleMerge((120, 160), CELL, _seam(), STEP)
    merge.reset(use_gpu=True)
    merge._prepare((3,))
    assert merge._device is None and merge._sums is not None


def test_the_reserve_of_a_separate_graphics_card_stays_free(monkeypatch):
    from fusion_methods import _openfocus_gpu as merge_gpu
    from fusion_methods._openfocus_scales_gpu import BlendGpuError, DeviceSums
    card, free = SimpleNamespace(host_unified_memory=False, max_mem_alloc_size=1 << 40), [0]
    monkeypatch.setattr(merge_gpu, '_free_vram', lambda _device: (free[0] << 20, 8 << 30))
    sums = DeviceSums.__new__(DeviceSums)
    sums.shapes, sums.channels, sums.count = [(1200, 1600), (600, 800), (300, 400), (150, 200)], (3,), 3
    free[0] = 6000
    sums._check_room(card)
    free[0] = 1300              # more than four times the need, but little above the reserve
    with pytest.raises(BlendGpuError):
        sums._check_room(card)


def test_closing_waits_for_the_gpu_and_refuses_more_photos(gpu):
    from fusion_methods._openfocus_scales_gpu import BlendGpuError
    box = slice(0, 120), slice(0, 160)
    merge = scales.ScaleMerge((120, 160), CELL, _seam(), STEP)
    merge.reset(use_gpu=True)
    cells = blending.cell_means(_photos()[0], 256, CELL, box)
    merge.add(0, cells, [box], box)
    waiting = [event for events in merge._device._waiting for event in events]
    merge.close()
    assert waiting and all(event.command_execution_status == 0 for event in waiting) and merge._device._held is None
    with pytest.raises(BlendGpuError):
        merge.add(1, cells, [box], box)
    merge.reset()
    merge.add(1, cells, [box], box)
    assert np.isfinite(merge.result()).all()


def test_without_room_on_the_gpu_the_processor_merges(monkeypatch):
    from fusion_methods import _openfocus_scales_gpu as device
    monkeypatch.setattr(device, '_SHARE', 1 << 40)
    photos, codes = _photos(), _seam()
    merge = scales.ScaleMerge((120, 160), CELL, codes, STEP)
    merge.reset(use_gpu=True)
    box = slice(0, 120), slice(0, 160)
    for index, photo in enumerate(photos):
        merge.add(index, blending.cell_means(photo, 256, CELL, box), [(slice(0, 120), slice(80 * index, 80 * index + 80))], box)
    assert merge._device is None
    assert np.isfinite(merge.result()).all()


def test_a_buffer_that_cannot_be_released_hides_no_other_error(gpu):
    from fusion_methods._openfocus_scales_gpu import DeviceSums
    sums, released = DeviceSums([(120, 160), (60, 80), (30, 40), (15, 20)], (3,)), []

    class Buffer:
        def __init__(self, held, fails):
            self.held, self.fails, self.size = held, fails, held.size

        def release(self):
            released.append(self)
            self.held.release()
            if self.fails:
                raise RuntimeError('the driver gave up')

    sums._held = {name: Buffer(held, index == 0) for index, (name, held) in enumerate(sums._held.items())}
    count = len(sums._held)
    sums.close()
    assert len(released) == count


def test_sums_from_the_gpu_go_to_scratch_storage_when_memory_is_short(gpu, monkeypatch):
    made, create, results = [], scales.create_transient_frame, []

    def transient(shape, kind):
        made.append(shape)
        return create(shape, kind)

    monkeypatch.setattr(scales, 'create_transient_frame', transient)
    box = slice(0, 120), slice(0, 160)
    for spill in (False, True):
        merge = scales.ScaleMerge((120, 160), CELL, _seam(), STEP)
        merge.spill = spill
        merge.reset(use_gpu=True)
        for index, photo in enumerate(_photos()):
            merge.add(index, blending.cell_means(photo, 256, CELL, box), [(slice(0, 120), slice(80 * index, 80 * index + 80))], box)
        assert merge._device is not None and not made
        results.append(merge.result())
    assert len(made) == 8 + len(merge.shapes)
    np.testing.assert_array_equal(*results)


def test_the_gpu_makes_room_for_a_whole_photo_at_once(gpu, monkeypatch):
    from fusion_methods._openfocus_scales_gpu import DeviceSums
    sums = DeviceSums([(120, 160), (60, 80), (30, 40), (15, 20)], (3,))
    before = {name: held for name, held in sums._held.items()}
    for rows in (40, 80, 120):
        box = slice(0, rows), slice(0, 160)
        sums.add(np.ones((rows, 160, 3), np.uint16), np.ones((rows, 160), np.float32), box, box)
    assert sums._held == before
    sums.close()


def test_a_gray_photo_gives_the_same_with_and_without_a_color_axis():
    photos, codes = _photos(4, ()), _seam()
    codes[200:260, 100:180], codes[40:70, 500:560] = 2 * STEP, 3 * STEP - 900
    np.testing.assert_array_equal(_merge(photos, codes), _merge([photo[..., None] for photo in photos], codes)[..., 0])
