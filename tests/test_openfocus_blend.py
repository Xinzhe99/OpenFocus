"""OpenFocus B blends the photos of blurry areas over a wider distance."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import tracemalloc
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fusion_methods import _openfocus_background as background
from fusion_methods import _openfocus_blend as blending
from fusion_methods import openfocus_bc

COUNT, HEIGHT, WIDTH = 8, 720, 960
STEP = 65535 // (COUNT - 1)
SUBJECT = np.s_[80:300, 60:300]
SEAM = 640                                # two far-apart photos meet at this column of the empty background
LEFT, RIGHT = 2, 6


@pytest.fixture(scope='module')
def frames():
    """A sharp subject on an empty background whose brightness drifts from photo to photo."""
    rng = np.random.default_rng(11)
    texture = rng.uniform(40, 200, (HEIGHT, WIDTH, 3)).astype(np.float32)
    down, across = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    backdrop = 70 + 30 * np.sin(across / 170) + 20 * np.cos(down / 140)
    result = []
    for index in range(COUNT):
        image = np.repeat((backdrop + 1.5 * index)[..., None], 3, 2) + rng.normal(0, .8, (HEIGHT, WIDTH, 3))
        image[SUBJECT] = cv2.GaussianBlur(texture, (0, 0), .4 + 2 * abs(index - LEFT))[SUBJECT]
        result.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return result


def _codes():
    codes = np.full((HEIGHT, WIDTH), LEFT * STEP, np.uint16)
    codes[:, SEAM:] = RIGHT * STEP
    return codes


def _grids(frames):
    height, width = frames[0].shape[:2]
    pick = background.BackgroundPick.for_stack(len(frames), (height // 2, width // 2))
    pick.blend = blending.WideBlend.for_stack(len(frames), (height // 2, width // 2))
    pick.begin()
    for index, frame in enumerate(frames):
        gray = frame.reshape(height, width, -1).mean(axis=2, dtype=np.float32) * (257 if frame.dtype == np.uint8 else 1)
        pick.measure(index, cv2.resize(gray, (width // 2, height // 2), interpolation=cv2.INTER_AREA))
    return pick.blend


def _merged(frames, codes, **options):
    return np.array(openfocus_bc.openfocus_b_impl(frames, depth_override=codes, _depth_override_is_codes=True,
                                                  use_gpu=False, **options))


def _blended(frames, codes, order=None, scale=256):
    plan = _grids(frames).plan(codes, STEP)
    output = _merged(frames, plan.codes)
    for index in order or range(len(frames)):
        plan.add(index, frames[index], scale)
    return plan, plan.apply(output, 256 if output.dtype == np.uint8 else 257)


def _step(picture, frames):
    """Brightness step across the seam, in levels, over what a single photo shows there."""
    lines = (picture[400:].astype(np.float32) - frames[LEFT][400:]).mean(axis=(0, 2))
    return lines[SEAM + 2:SEAM + 8].mean() - lines[SEAM - 8:SEAM - 2].mean()


def test_a_seam_in_the_blurry_background_disappears_and_the_subject_stays(frames):
    before = _merged(frames, _codes())
    plan, after = _blended(frames, _codes())
    assert _step(before, frames) > 5 and _step(after, frames) < 2
    np.testing.assert_array_equal(after[SUBJECT], before[SUBJECT])
    np.testing.assert_array_equal(plan.codes[SUBJECT], _codes()[SUBJECT])


def test_grain_comes_from_one_photo_where_blending_is_complete(frames):
    codes = _codes()
    codes[:, SEAM - 10:SEAM + 10] = np.uint16(np.linspace(LEFT * STEP, RIGHT * STEP, 20))
    plan = _grids(frames).plan(codes, STEP)
    complete = cv2.resize(plan._alpha, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST) > .99
    mixed = codes % STEP > 0
    assert (complete & mixed).any() and not (plan.codes[complete] % STEP).any()


def test_the_order_of_the_photos_does_not_matter(frames):
    _, expected = _blended(frames, _codes())
    _, other = _blended(frames, _codes(), order=[5, 2, 7, 0, 6, 1, 4, 3])
    np.testing.assert_array_equal(other, expected)


def test_a_plan_can_start_over_after_a_failed_merge(frames):
    plan, expected = _blended(frames, _codes())
    for index in (2, 6, 1):
        plan.add(index, frames[index], 256)
    plan.reset()
    for index, frame in enumerate(frames):
        plan.add(index, frame, 256)
    np.testing.assert_array_equal(plan.apply(_merged(frames, plan.codes), 256), expected)


def test_nothing_is_blended_when_one_photo_or_detail_fills_the_picture(frames):
    assert _grids(frames).plan(np.full((HEIGHT, WIDTH), 3 * STEP, np.uint16), STEP) is None
    noise = np.random.default_rng(2)
    sharp = [noise.integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8) for _ in range(COUNT)]
    assert _grids(sharp).plan(_codes(), STEP) is None


def test_a_change_of_photo_across_focused_detail_leaves_no_line(frames):
    """Both photos are sharp here and differ in brightness only, as when one of them catches stray light."""
    texture = np.random.default_rng(3).uniform(60, 180, (HEIGHT, WIDTH, 1)).astype(np.float32)
    lit = [np.rint(np.repeat(texture + 5 * index, 3, 2)).astype(np.uint8) for index in range(COUNT)]
    for photo, blurry in zip(lit, frames):
        photo[560:] = blurry[560:]
    before = _merged(lit, _codes())
    plan, after = _blended(lit, _codes())
    assert not plan._alpha[:400 // plan.cell].any()
    changes = [np.abs(np.diff((picture.astype(np.float32) - texture)[:400].mean(axis=(0, 2)))).max() for picture in (before, after)]
    assert changes[0] > 15 and changes[1] < 5
    np.testing.assert_array_equal(after[:400, :SEAM - 200], lit[LEFT][:400, :SEAM - 200])


def test_a_photo_that_shows_only_in_the_last_pixels_is_counted(frames):
    """The last pixels of a picture may lie beyond the last whole block; missing a photo there left a bright spot."""
    frames = [frame[:HEIGHT - 2, :WIDTH - 2] for frame in frames]
    codes = _codes()[:HEIGHT - 2, :WIDTH - 2].copy()
    codes[400:, -1], codes[-1, 400:] = 4 * STEP, 5 * STEP
    plan = _grids(frames).plan(codes, STEP)
    # Blending is partial here, so the picks at the edge stay as they are.
    plan._alpha = np.minimum(plan._alpha, .9)
    plan.codes = codes
    output = _merged(frames, codes).astype(np.float32)
    for index, frame in enumerate(frames):
        plan.add(index, frame, 256)
    after = plan.apply(output.copy(), 256)
    for edge in np.s_[400:, -1], np.s_[-1, 400:]:
        assert np.abs(after[edge] - output[edge]).max() < 8


def test_the_noise_estimate_is_the_low_percentile_of_the_measured_contrast(frames):
    grids = _grids(frames)
    steps, fine = np.asarray(grids._gray) >> 11, np.asarray(grids._fine, np.float32)
    level = grids._noise()
    for step in np.unique(steps):
        values = fine[steps == step]
        if len(values) > 500:
            assert level[step] == pytest.approx(max(np.percentile(values, 15) ** 2, blending._NOISE_FLOOR), rel=1e-4)


def test_stacks_too_small_to_judge_are_left_alone():
    make = blending.WideBlend.for_stack
    assert make(2, (360, 480)) is None and make(COUNT, (90, 480)) is None and make(COUNT, (360, 480)) is not None


def test_sixteen_bit_white_does_not_wrap(frames):
    frames = [np.uint16(frame) * 257 for frame in frames]
    white = [frame.copy() for frame in frames]
    for frame in white:
        frame[400:] = 65535
    codes = _codes()
    codes[:, SEAM:] += STEP // 2
    _, after = _blended(white, codes, scale=1)
    assert after.dtype == np.float32 and after[420:].min() > 254.9 and after.max() <= 255


@pytest.mark.parametrize('cell', [2, 4, 6])
@pytest.mark.parametrize('first_row', [0, 13])
def test_cell_means_of_a_band_match_the_whole_photo(frames, cell, first_row):
    box = slice(8, 40), slice(3, 50)
    whole = blending.cell_means(frames[0], 256, cell, box)
    np.testing.assert_array_equal(blending.cell_means(frames[0][first_row:], 256, cell, box, first_row), whole)
    y, x = 8 * cell, 3 * cell
    assert whole[0, 0, 0] == pytest.approx(frames[0][y:y + cell, x:x + cell, 0].mean() * 256, abs=1)
    # Whole-number and floating-point averages agree.
    np.testing.assert_allclose(blending.cell_means(frames[0].astype(np.float32), 256, cell, box).astype(int), whole, atol=1)


@pytest.mark.parametrize('replicate', [False, True])
@pytest.mark.parametrize('cell, gain', [(2, None), (4, 1.1), (4, (.9, 1., 1.2)), (6, None)])
def test_photos_the_gpu_aligns_give_the_same_cells(frames, replicate, cell, gain):
    matrix = np.array([[1.01, .012, 14.3], [-.011, 1.01, -9.6], [1e-6, 0, 1]])
    ingest = SimpleNamespace(matrix=lambda index: matrix, gain=lambda index: gain, border_replicate=replicate)
    raw = cv2.GaussianBlur(frames[0], (0, 0), 3)
    aligned = cv2.warpPerspective(raw, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT)
    aligned = np.clip(aligned * np.float32(1 if gain is None else gain), 0, 255)
    box = slice(0, HEIGHT // cell), slice(0, WIDTH // cell)
    expected = blending.cell_means(aligned, 256, cell, box).astype(np.float32) / 256
    found = blending.raw_cells(ingest, 0, raw.shape[:2])(raw, 256, cell, box) / 256
    # Within reach of the photo's edge the exact resampling mixes in some of the black around it.
    covered = cv2.warpPerspective(np.ones_like(raw), matrix, (WIDTH, HEIGHT), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    inside = blending.cell_means(cv2.erode(covered, np.ones((11, 11), np.uint8)), 1, cell, box) == 1
    if replicate:
        inside[:] = True
    else:
        assert not found[blending.cell_means(cv2.dilate(covered, np.ones((5, 5), np.uint8)), 1, cell, box) == 0].any()
    assert np.abs(found - expected)[inside].max() < 3 and np.abs(found - expected)[inside].mean() < .35
    band = slice(100, 620)
    part = slice(150 // cell, 500 // cell), box[1]
    np.testing.assert_allclose(blending.raw_cells(ingest, 0, raw.shape[:2])(raw[band], 256, cell, part, band.start) / 256,
                               found[part[0]], atol=.8)


@pytest.mark.parametrize('gain', [1.2, (1.2, 1., .8)])
def test_photos_with_transparency_that_the_gpu_aligns_keep_it(frames, gain):
    raw = np.dstack([frames[0], np.full(frames[0].shape[:2], 200, np.uint8)])
    ingest = SimpleNamespace(matrix=lambda index: None, gain=lambda index: gain, border_replicate=True)
    box = slice(0, 40), slice(0, 40)
    found = blending.raw_cells(ingest, 0, raw.shape[:2])(raw, 256, 4, box) / 256
    color = blending.raw_cells(ingest, 0, raw.shape[:2])(frames[0], 256, 4, box) / 256
    np.testing.assert_array_equal(found[..., :3], color)
    np.testing.assert_array_equal(found[..., 3], 200)


def test_the_merge_reads_every_photo_the_blend_needs(frames):
    plan = _grids(frames).plan(_codes(), STEP)
    active, spans = np.zeros(COUNT, bool), [(0, HEIGHT)] + [(HEIGHT, 0)] * (COUNT - 1)
    tiles = np.zeros((-(-HEIGHT // 128), -(-WIDTH // 128), COUNT), bool)
    plan.widen(active, spans, tiles, 128)
    assert active[LEFT] and active[RIGHT] and not active[0]
    for index in np.flatnonzero(active):
        for run, _, _ in plan._parts[index]:
            rows, columns = (slice(side.start * plan.cell, side.stop * plan.cell) for side in run)
            assert spans[index][0] <= rows.start and spans[index][1] >= min(HEIGHT, rows.stop)
            assert tiles[rows.start // 128:-(-rows.stop // 128), columns.start // 128:-(-columns.stop // 128), index].all()


def _depth(monkeypatch, codes):
    """Make Method B arrive at these codes with the blend's grids filled as in a real render."""
    real = openfocus_bc._depth

    def depth(frames, *args, **kwargs):
        real(frames, *args, **kwargs)
        return codes.copy()

    monkeypatch.setattr(openfocus_bc, '_depth', depth)


@pytest.mark.parametrize('kind', ['color', 'gray', 'sixteen'])
def test_a_render_applies_it_and_reports_the_unchanged_depth(frames, monkeypatch, kind):
    if kind == 'gray':
        frames = [frame[..., 0].copy() for frame in frames]
    elif kind == 'sixteen':
        frames = [np.uint16(frame) * 257 for frame in frames]
    codes, seen = _codes(), []
    _, expected = _blended(frames, codes, scale=1 if kind == 'sixteen' else 256)
    _depth(monkeypatch, codes)
    result = openfocus_bc.openfocus_b_impl(frames, use_gpu=False, focus_callback=lambda depth, scale: seen.append(np.array(depth)))
    np.testing.assert_allclose(np.asarray(result, np.float32), np.asarray(expected, np.float32), atol=1)
    np.testing.assert_array_equal(seen[0], codes)
    monkeypatch.setattr(blending.WideBlend, 'for_stack', classmethod(lambda *_args: None))
    plain = openfocus_bc.openfocus_b_impl(frames, use_gpu=False)
    np.testing.assert_array_equal(plain, _merged(frames, codes))


def test_gpu_render_matches_the_cpu(frames, monkeypatch):
    from fusion_methods._openfocus_gpu import GpuError, Merge
    try:
        Merge(WIDTH, 3)
    except GpuError:
        pytest.skip('no OpenCL GPU')
    _depth(monkeypatch, _codes())
    expected = openfocus_bc.openfocus_b_impl(frames, use_gpu=False)
    np.testing.assert_allclose(np.asarray(openfocus_bc.openfocus_b_impl(frames, use_gpu=True), int),
                               np.asarray(expected, int), atol=1)


@pytest.fixture
def blending_gpu(frames, monkeypatch):
    """Skip unless the device has room for this merge and its blending."""
    from fusion_methods import _openfocus_scales_gpu as device
    from fusion_methods._openfocus_gpu import GpuError, Merge
    try:
        merge = Merge(WIDTH, 3)
        resident = merge.begin_merge(_codes(), frames[0].shape, None)
        merge.end_merge()
        shapes = [(HEIGHT // 2 >> scale, WIDTH // 2 >> scale) for scale in range(4)]       # no cell is smaller than this
        device.DeviceSums(shapes, (3,)).close()
    except GpuError as exc:
        pytest.skip(f'no OpenCL GPU with room for blending: {exc}')
    if not resident:
        pytest.skip('no room for the merge on the GPU')
    return device


@pytest.mark.parametrize('stage', ('add', 'collect'))
@pytest.mark.parametrize('edges', (False, True))
def test_a_merge_whose_gpu_fails_while_blending_starts_over(frames, blending_gpu, monkeypatch, stage, edges):
    device = blending_gpu
    _depth(monkeypatch, _codes())
    options = dict(edge_detail=edges)
    expected = np.asarray(openfocus_bc.openfocus_b_impl(frames, use_gpu=False, **options), int)
    calls, real = [], getattr(device.DeviceSums, stage)

    def fail(self, *arguments):
        calls.append(stage)
        if stage == 'add' and len(calls) < 2:
            return real(self, *arguments)
        raise device.BlendGpuError('the device is gone')

    monkeypatch.setattr(device.DeviceSums, stage, fail)
    result = np.asarray(openfocus_bc.openfocus_b_impl(frames, use_gpu=True, **options), int)
    assert len(calls) >= (2 if stage == 'add' else 1)
    np.testing.assert_allclose(result, expected, atol=1)


def test_cancelling_a_merge_stops_the_blending_on_the_gpu(frames, blending_gpu, monkeypatch):
    from core.registration import RegistrationCancelled
    _depth(monkeypatch, _codes())
    made, real = [], blending_gpu.DeviceSums.add

    def add(self, *arguments):
        real(self, *arguments)
        made.append(self)

    monkeypatch.setattr(blending_gpu.DeviceSums, 'add', add)
    with pytest.raises(RegistrationCancelled):
        openfocus_bc.openfocus_b_impl(frames, use_gpu=True, should_cancel=lambda: bool(made))
    assert made and all(sums._held is None and not sums._waiting for sums in made)


def test_tiles_give_the_same_picture(frames, monkeypatch):
    from core import multi_focus_fusion as mff
    from fusion_methods import openfocus_depth
    codes, real = _codes(), openfocus_depth.depth_map
    monkeypatch.setattr(openfocus_depth, 'depth_map', lambda *args, **kwargs: real(*args, **kwargs) is None or codes.copy())
    _, expected = _blended(frames, codes)
    seen = []
    tiled = mff.MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=True, tile_block_size=512, tile_threshold=600,
                                exposure_match=False)
    tiled.align_images = lambda *args, **kwargs: None
    result = tiled.fuse(frames, focus_callback=lambda depth, scale: seen.append(np.array(depth)))
    np.testing.assert_allclose(np.asarray(result, int), expected.astype(int), atol=1)
    np.testing.assert_array_equal(seen[0], codes)


def test_cancelling_while_the_focus_positions_are_read_is_a_cancelled_render(frames, monkeypatch):
    from core import focus_order
    from core.registration import RegistrationCancelled

    def cancelled(*_args, **_kwargs):
        raise focus_order.FocusProbeCancelled

    monkeypatch.setattr(focus_order, 'frames_near_last', cancelled)
    with pytest.raises(RegistrationCancelled):
        openfocus_bc.openfocus_b_impl(list(frames), use_gpu=False)


def test_gray_photos_with_a_color_axis_can_be_merged_in_tiles():
    from core.multi_focus_fusion import MultiFocusFusion
    photos = [np.full((256, 320, 1), 100 + index, np.uint8) for index in range(5)]
    photos[0][:110, 1:160:2] += 40
    photos[4][:110, 161::2] += 40
    merge = lambda **tiles: np.asarray(MultiFocusFusion('openfocus_b', use_gpu=False, exposure_match=False, **tiles)  # noqa: E731
                                       .fuse(photos)).astype(int).squeeze()
    tiled = merge(tile_enabled=True, tile_block_size=192, tile_overlap=16, tile_threshold=200)
    assert tiled.shape == (256, 320) and np.abs(tiled - merge(tile_enabled=False)).max() <= 1


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('gain, expected', [(1., .4), (2., .5), ((1., 2., 2.), (.4, .5, .5))])
def test_highlights_end_at_white_before_the_gpu_aligned_photos_are_averaged(dtype, gain, expected):
    white = np.iinfo(dtype).max
    raw = np.zeros((64, 64, 3), dtype)
    raw[:, ::2] = round(.8 * white)
    ingest = SimpleNamespace(matrix=lambda index: None, gain=lambda index: gain, border_replicate=True)
    scale = 257 if dtype == np.uint8 else 1
    found = blending.raw_cells(ingest, 0, raw.shape[:2])(raw, scale, 4, (slice(0, 16), slice(0, 16))) / 65535
    np.testing.assert_allclose(found, np.broadcast_to(expected, found.shape), atol=1e-4)


@pytest.mark.parametrize('cell', [2, 4, 6])
@pytest.mark.parametrize('gain', [1.6, (1.3, 1.6, 2.)])
def test_highlights_of_moved_photos_match_gain_and_clipping_per_pixel(cell, gain):
    noise = cv2.GaussianBlur(np.random.default_rng(4).random((HEIGHT, WIDTH, 3)).astype(np.float32), (0, 0), 1.2)
    raw = (np.clip((noise - .5) * 3 + .5, 0, 1) * 65535).astype(np.uint16)       # bright and dark within one cell
    matrix = np.array([[1.01, .012, 14.3], [-.011, 1.01, -9.6], [1e-6, 0, 1]])
    ingest = SimpleNamespace(matrix=lambda index: matrix, gain=lambda index: gain, border_replicate=True)
    aligned = cv2.warpPerspective(raw, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
    aligned = np.clip(aligned * np.float32(gain), 0, 65535)
    assert (aligned == 65535).mean() > .1
    box = slice(0, HEIGHT // cell), slice(0, WIDTH // cell)
    difference = (blending.raw_cells(ingest, 0, raw.shape[:2])(raw, 1, cell, box).astype(np.float32)
                  - blending.cell_means(aligned, 1, cell, box)) / 257
    assert abs(difference.mean()) < .2          # of 255; averaging first brightens by 1.3 to 9


def _traced(function):
    """Result of ``function`` and the most bytes it held beside what was there before."""
    tracemalloc.start()
    try:
        return function(), tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('moved', [False, True])
@pytest.mark.parametrize('size', [1, 2])
@pytest.mark.parametrize('kind', ['gray', 'color', 'gray sixteen', 'color sixteen'])
def test_the_memory_estimate_covers_what_the_blend_uses(frames, kind, size, moved):
    frames = [np.repeat(np.repeat(frame, size, axis=0), size, axis=1) for frame in frames]
    if 'gray' in kind:
        frames = [frame[..., 0].copy() for frame in frames]
    scale = 1 if 'sixteen' in kind else 256
    if scale == 1:
        frames = [np.uint16(frame) * 257 for frame in frames]
    codes = (np.add.outer(np.arange(HEIGHT * size) // 90, np.arange(WIDTH * size) // 120) % COUNT * STEP).astype(np.uint16)
    plan = _grids(frames).plan(codes, STEP)
    cells, channels = plan.grid_shape[0] * plan.grid_shape[1], frames[0].shape[2:]
    matrix = np.array([[1.001, .001, 3.3], [-.001, 1.001, -2.6], [0, 0, 1]])
    ingest = SimpleNamespace(matrix=lambda index: matrix, gain=lambda index: 1.1, border_replicate=False)
    _, sums = _traced(lambda: (plan._prepare(channels), plan._scales._prepare(channels)))
    assert sums - plan._shown.nbytes <= blending.sums_bytes(cells, *channels or (1,))
    for index, frame in enumerate(frames):
        rows, columns = plan._areas[index][2]
        warp = blending.raw_cells(ingest, index, frame.shape[:2]) if moved else None
        _, used = _traced(lambda: plan.add(index, frame, scale, warp=warp))  # noqa: B023
        assert used <= blending.photo_bytes((rows.stop - rows.start) * (columns.stop - columns.start), *channels or (1,))
    output = np.zeros(frames[0].shape, np.uint8)
    assert _traced(lambda: plan.apply(output, 256))[1] <= blending.photo_bytes(cells, *channels or (1,))


def test_the_render_estimate_counts_the_blend_once():
    from core.algorithm_adapters import openfocus_b_resources
    for height, width in (720, 960), (2160, 3840):
        cells = blending.WideBlend.for_stack(COUNT, (height // 2, width // 2)).cells
        rest = openfocus_b_resources(height, width, {}, 2)
        fixed, other = openfocus_b_resources(height, width, {}, COUNT)
        assert fixed - rest[0] >= blending.photo_bytes(cells) == blending.least_bytes((height, width))
        assert blending.least_bytes((height, width), 2) == 0       # two photos are not blended
        assert other >= 18 * height * width + blending.sums_bytes(cells)
        # A tile gets its depth and its blend from the whole picture.
        assert openfocus_b_resources(height, width, {'depth_override': True}, COUNT) == rest


def test_short_memory_means_fewer_photos_at_once_and_then_scratch_storage(frames, monkeypatch):
    plan = _grids(frames).plan(_codes(), STEP)
    output = _merged(frames, plan.codes)
    photo = max(blending.photo_bytes((rows.stop - rows.start) * (columns.stop - columns.start)) for _, _, (rows, columns) in plan._areas.values())
    held = blending.sums_bytes(plan.grid_shape[0] * plan.grid_shape[1]) + 2 * HEIGHT * WIDTH * 3
    each, pictures, spilled = 10 ** 7, [], []
    from core.frame_storage import create_frame
    from fusion_methods import _openfocus_scales as scales
    monkeypatch.setattr(scales, 'create_transient_frame', lambda *args: spilled.append(args) or create_frame(*args))
    for room, turns, ahead in ((held + 4 * photo + 9 * each, 4, 9), (held + 2 * photo + 2 * each, 2, 2), (held + photo, 1, 0), (held, 1, 0), (0, 1, 0)):
        plan.reset()
        assert plan.admit(room, (3,), lambda used: max(0, room - used) // each) == ahead  # noqa: B023
        assert plan._turns._value == turns and plan._scales.spill == (room < held + photo)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda index: plan.add(index, frames[index], 256), range(COUNT)))
        assert bool(spilled) == (room < held + photo)
        pictures.append(plan.apply(output.copy(), 256))
    for picture in pictures[1:]:
        np.testing.assert_array_equal(picture, pictures[0])


@pytest.mark.parametrize('tiled', [False, True])
def test_a_render_stays_within_the_memory_it_may_use(frames, monkeypatch, tiled):
    """The blend reaches over the whole picture here, and the limit follows what the render has allocated so far."""
    from core import multi_focus_fusion as mff, resource_policy
    from fusion_methods import openfocus_depth
    codes = (np.add.outer(np.arange(HEIGHT) // 90, np.arange(WIDTH) // 120) % COUNT * STEP).astype(np.uint16)
    real = openfocus_depth.depth_map
    for module in openfocus_bc, openfocus_depth:
        monkeypatch.setattr(module, 'depth_map', lambda *args, **kwargs: real(*args, **kwargs) is None or codes.copy())
    snapshot = resource_policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30, physical_cores=8, logical_cpus=16, device_kind='CPU')
    monkeypatch.setattr('os.cpu_count', lambda: 16)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: snapshot)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_args: snapshot)
    tiles = dict(tile_enabled=True, tile_block_size=512, tile_threshold=600) if tiled else dict(tile_enabled=False)
    render = lambda: np.array(mff.MultiFocusFusion('openfocus_b', use_gpu=False, exposure_match=False, **tiles).fuse(frames, edge_detail=False))  # noqa: E731
    expected = render()
    # In tiles the photos are added one after the other, which needs less than the merge of the tiles may use.
    for limit, most in ((110, 55), (80, 55)) if tiled else ((110, 110), (70, 70)):
        limit *= 10 ** 6
        monkeypatch.setattr(resource_policy, '_detected_ram_ceiling', lambda _snapshot: max(0, limit - tracemalloc.get_traced_memory()[0]))  # noqa: B023
        picture, used = _traced(render)
        np.testing.assert_array_equal(picture, expected)
        assert used < most * 10 ** 6


@pytest.mark.parametrize('limit', [1, 2])
def test_a_render_never_uses_more_threads_than_it_was_given(frames, monkeypatch, limit):
    from core import focus_order
    from fusion_methods import _openfocus_surfaces as surfaces
    running, most, repaired, lock = {}, {}, [], threading.Lock()

    def counted(name, function):
        def run(*args, **kwargs):
            with lock:
                running[name] = running.get(name, 0) + 1
                most[name] = max(most.get(name, 0), running[name])
            try:
                time.sleep(.001)
                return function(*args, **kwargs)
            finally:
                with lock:
                    running[name] -= 1
        return run

    submit, add, repair = ThreadPoolExecutor.submit, blending.BlendPlan._add, surfaces.FrontSurfaces.repair

    def submitted(pool, function, *args, **kwargs):
        if getattr(function, '__module__', None) in (blending.__name__, surfaces.__name__):
            function = counted('steps', function)
        return submit(pool, function, *args, **kwargs)

    monkeypatch.setattr('os.cpu_count', lambda: 16)
    monkeypatch.setattr(ThreadPoolExecutor, 'submit', submitted)
    monkeypatch.setattr(blending.BlendPlan, '_add', counted('photos', add))
    monkeypatch.setattr(surfaces.FrontSurfaces, 'repair', lambda self, *args: repaired.append(1) or repair(self, *args))
    monkeypatch.setattr(focus_order, 'frames_near_last', lambda given, cancelled=None: False)
    _depth(monkeypatch, _codes())
    picture = openfocus_bc.openfocus_b_impl(frames, use_gpu=False, thread_count=limit)
    assert repaired and 1 <= most['photos'] <= limit
    assert most.get('steps', 0) == 0 if limit == 1 else 1 <= most['steps'] <= limit
    monkeypatch.undo()
    _depth(monkeypatch, _codes())
    np.testing.assert_array_equal(openfocus_bc.openfocus_b_impl(frames, use_gpu=False), picture)
