"""Hot pixels that the camera has already smeared into small soft marks."""
from functools import partial

import cv2
import numpy as np
import pytest

from utils import fixed_marks
from utils.fixed_marks import find_fixed_marks, is_sensor_repair
from utils.sensor_cleanup import repair_persistent_defects

HEIGHT, WIDTH = 260, 300
SPOTS = ((60, 70), (130, 120), (200, 90))
SOFT = np.outer((.12, .45, 1, .45, .12), (.12, .45, 1, .45, .12))


def _scene(seed=3):
    """Soft on the left, where the marks are, with sharp detail strewn over the right."""
    noise = np.random.default_rng(seed).normal(size=(HEIGHT + 200, WIDTH + 200, 3)).astype(np.float32)
    coarse = cv2.GaussianBlur(noise, (0, 0), 25)
    fine = cv2.GaussianBlur(noise, (0, 0), 1.2)
    fine /= fine.std()
    specks = np.sign(fine[..., :1]) * np.maximum(np.abs(fine[..., :1]) - 1.8, 0) * 60
    specks[:, :270] = 0
    return 90 + 15 * coarse / coarse.std() + 2 * fine + specks


def _stamp(image, spots, height, shape=SOFT, channels=(0, 1, 2)):
    reach = shape.shape[0] // 2
    for row, col in spots:
        for channel in channels:
            image[row - reach:row + reach + 1, col - reach:col + reach + 1, channel] += height * shape


def _stack(count=9, step=9, spots=SPOTS, height=40, *, wander=(), absent=(), **stamp):
    """Photos of a scene that moves by ``step`` pixels each, with marks that keep their place on the sensor.

    They lie four pixels lower in the photos of ``wander`` and are missing from those of ``absent``.
    """
    scene, photos = _scene(), []
    for index in range(count):
        top, left = 10 + step * index, 20 + step * index // 2
        photo = scene[top:top + HEIGHT, left:left + WIDTH].copy()
        if index not in absent:
            _stamp(photo, [(r + 4 * (index in wander), c) for r, c in spots], height, **stamp)
        photos.append(np.clip(np.rint(photo), 0, 255).astype(np.uint8))
    return photos


def _covers(sites, spot):
    return sites is not None and spot[0] * WIDTH + spot[1] in set(sites.tolist())


def _strangers(sites, spots=SPOTS, reach=9):
    rows, cols = np.divmod(sites, WIDTH)
    return sum(all(max(abs(r - y), abs(c - x)) > reach for y, x in spots) for r, c in zip(rows, cols))


def test_soft_marks_are_found_and_filled():
    photos = _stack()
    sites = find_fixed_marks(photos)
    assert all(_covers(sites, spot) for spot in SPOTS)
    assert _strangers(sites) == 0
    clean = _stack(spots=())
    repaired, report = repair_persistent_defects(photos, return_report=True)
    assert report.count == sites.size
    for before, after, true in zip(photos, repaired, clean):
        after = after.full_resolution()
        for row, col in SPOTS:
            area = np.s_[row - 1:row + 2, col - 1:col + 2]
            assert np.abs(after[area].astype(int) - true[area]).mean() < .5 * np.abs(before[area].astype(int) - true[area]).mean()
        untouched = np.ones(HEIGHT * WIDTH, bool)
        untouched[sites] = False
        assert np.array_equal(after.reshape(-1, 3)[untouched], before.reshape(-1, 3)[untouched])


def test_mark_in_one_channel_and_dark_mark():
    photos = _stack(spots=SPOTS[:1], height=40, channels=(2,))
    for photo in photos:
        extra = photo.astype(np.float32)
        _stamp(extra, SPOTS[1:2], -40)
        photo[...] = np.clip(extra, 0, 255)
    sites = find_fixed_marks(photos)
    assert _covers(sites, SPOTS[0]) and _covers(sites, SPOTS[1])


def test_wide_mark_of_a_saturated_pixel():
    """A clipped mark is wider above half its height than a faint one."""
    wide = np.clip(1.9 * np.exp(-(np.add.outer(np.arange(-4, 5) ** 2, np.arange(-4, 5) ** 2)) / 3.2), 0, 1)
    assert 12 < (wide >= .5).sum() <= fixed_marks._WIDEST
    sites = find_fixed_marks(_stack(height=140, shape=wide))
    assert all(_covers(sites, spot) for spot in SPOTS)


def test_large_steady_spot_is_kept():
    disc = cv2.GaussianBlur(cv2.circle(np.zeros((17, 17), np.float32), (8, 8), 3, 1, -1), (0, 0), .6)
    assert find_fixed_marks(_stack(height=60, shape=disc)) is None


def test_marks_are_covered_where_lens_correction_moved_them():
    sites = find_fixed_marks(_stack(wander=(3, 4), height=60))
    assert all(_covers(sites, spot) and _covers(sites, (spot[0] + 4, spot[1])) for spot in SPOTS)


def test_speck_that_shows_in_too_few_photos_is_kept():
    assert find_fixed_marks(_stack(absent=(0, 3, 6), height=70)) is None


def test_real_specks_in_a_picture_that_stays_still_are_kept():
    """Where nothing moves, a small bright speck cannot be told from a mark."""
    specks = [(r, c) for r in range(30, 240, 35) for c in range(30, 280, 35)]
    photos = _stack(step=0, spots=specks, height=70)
    assert find_fixed_marks(photos) is None


def test_real_specks_that_move_with_the_picture_are_kept():
    photos = []
    for index in range(9):
        photo = _scene()[10 + 4 * index:10 + 4 * index + HEIGHT, 20:20 + WIDTH].copy()
        _stamp(photo, [(r - 4 * index, c) for r, c in SPOTS], 70)
        photos.append(np.clip(photo, 0, 255).astype(np.uint8))
    assert find_fixed_marks(photos) is None


def test_mark_at_the_edge_is_left_alone():
    assert find_fixed_marks(_stack(spots=((4, 100), (100, 3), (HEIGHT - 4, 60)), height=60)) is None


@pytest.mark.parametrize('photos', [
    pytest.param(lambda: _stack(count=4), id='too few photos'),
    pytest.param(lambda: [p[:60] for p in _stack()], id='too small'),
    pytest.param(lambda: _stack(spots=()), id='no marks'),
    pytest.param(lambda: [np.full((HEIGHT, WIDTH, 3), 80, np.uint8)] * 9, id='flat'),
])
def test_nothing_to_repair_returns_the_same_photos(photos):
    photos = photos()
    assert find_fixed_marks(photos) is None
    repaired, report = repair_persistent_defects(photos, return_report=True)
    assert repaired is photos and report.count == 0


@pytest.mark.parametrize('kind', ['uint16', 'gray', 'alpha'])
def test_other_pixel_layouts(kind):
    photos = _stack(height=40)
    if kind == 'uint16':
        photos = [p.astype(np.uint16) * 257 for p in photos]
    elif kind == 'gray':
        photos = [p[..., 1].copy() for p in photos]
    else:
        alpha = np.random.default_rng(1).integers(0, 255, (HEIGHT, WIDTH, 1), np.uint8)
        photos = [np.dstack((p, alpha)) for p in photos]
    sites = find_fixed_marks(photos)
    assert all(_covers(sites, spot) for spot in SPOTS)
    result = repair_persistent_defects(photos)[4].full_resolution()
    assert result.shape == photos[4].shape and result.dtype == photos[4].dtype
    row, col = SPOTS[0]
    assert np.any(result[row, col] != photos[4][row, col])
    if kind == 'alpha':
        assert np.array_equal(result[..., 3], photos[4][..., 3])


@pytest.mark.parametrize('dense', [False, True])
def test_marks_join_the_sites_found_by_the_other_detector(dense, monkeypatch):
    """Sharp single defects and soft marks end in one repair and one report."""
    photos = _stack()
    for photo in photos:
        photo[30, 40] = 255
    if dense:
        from utils import sensor_cleanup
        found = sensor_cleanup._find_persistent_defects

        def as_mask(frames, should_cancel=None):
            (every, _isolated, _clusters), count = found(frames, should_cancel)
            mask = np.zeros(HEIGHT * WIDTH, np.uint8)
            mask[every] = 1
            return sensor_cleanup.SensorDefectMask(WIDTH, HEIGHT, 0., mask.reshape(HEIGHT, WIDTH)), None, count

        monkeypatch.setattr(sensor_cleanup, '_find_persistent_defects', as_mask)
    repaired, report = repair_persistent_defects(photos, return_report=True)
    marks = find_fixed_marks(photos)
    assert report.count == np.union1d(marks, [30 * WIDTH + 40]).size
    after = repaired[2].full_resolution()
    assert after[30, 40].max() < 200
    assert np.abs(after[SPOTS[0]].astype(int) - photos[2][SPOTS[0]]).max() > 8


def test_cancel_stops_the_search():
    from core.registration import RegistrationCancelled
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(RegistrationCancelled):
        find_fixed_marks(_stack(), cancel)


def test_repaired_photos_keep_the_thumbnail_exposure_path(tmp_path, monkeypatch):
    """The repaired spots are too small to show in the mean of a thumbnail."""
    from core import raw_proxy
    from core.exposure_proxy import is_fast_exposure_proxy, raw_proxy_exposure_mean
    from core.registration import PerspectiveWarp
    from core.source_frames import process_frame, scan_source
    frames = []
    for index, photo in enumerate(_stack()):
        path = tmp_path / f'{index}.jpg'
        assert cv2.imwrite(str(path), cv2.resize(photo, None, fx=4, fy=4), [cv2.IMWRITE_JPEG_QUALITY, 98])
        frames.append(scan_source(str(path))[0])
    repair = partial(fixed_marks._repair_and_fill, repair=None, marks=np.array([5000]),
                     bad=np.zeros(frames[0].shape[:2], np.uint8), should_cancel=None)
    fixed = process_frame(frames[0], repair)
    matrix = np.array([[1, 0, 3.5], [0, 1, -2], [0, 0, 1]], np.float64)
    warped = process_frame(fixed, PerspectiveWarp(None, tuple(matrix.flat), 'float64', (fixed.shape[1], fixed.shape[0])))
    assert is_fast_exposure_proxy(warped)
    # Anything that takes its pixels from the file itself must still refuse a repaired photo.
    monkeypatch.setattr(raw_proxy, 'unwrap_raw_proxy_source', lambda frame: frame if frame is frames[0] else None)
    decoded = []
    monkeypatch.setattr(raw_proxy, 'decode_raw_rgb_proxy', lambda source, *_a, **_k: decoded.append(source))
    assert raw_proxy.unwrap_raw_geometry_chain(warped) is None
    assert raw_proxy_exposure_mean(warped, None, normalize_uint16=True, match_rgb=False) is None and decoded == [frames[0]]
    assert not is_sensor_repair(partial(np.clip, a_min=0, a_max=1)) and not is_sensor_repair(None)


@pytest.mark.parametrize('budget, reads', [(1 << 40, 1), (0, 2)])
def test_sampled_photos_are_decoded_once_where_memory_allows(budget, reads, monkeypatch):
    from core import resource_policy, source_frames
    photos, counts = _stack(), {}
    resolve = source_frames.resolve_frame

    def counted(frame, **kwargs):
        counts[id(frame)] = counts.get(id(frame), 0) + 1
        return resolve(frame, **kwargs)

    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snapshot: budget)
    monkeypatch.setattr(source_frames, 'resolve_frame', counted)
    sites = find_fixed_marks(photos)
    assert all(_covers(sites, spot) for spot in SPOTS)
    assert [counts[id(photo)] for photo in photos] == [reads] * len(photos)


@pytest.mark.parametrize('kind', ['uint8', 'uint16', 'gray'])
def test_many_candidates_are_judged_in_parts_where_memory_is_short(kind, monkeypatch):
    """Rich detail gives very many candidates; the photos are read more often instead of failing."""
    from core import resource_policy
    photos = [p.astype(np.uint16) * 257 if kind == 'uint16' else p[..., 1].copy() if kind == 'gray' else p for p in _stack()]
    expected, asked, judged, judge = find_fixed_marks(photos), [], [], fixed_marks._judge
    assert all(_covers(expected, spot) for spot in SPOTS)
    monkeypatch.setattr(fixed_marks, '_BATCH', 2)
    monkeypatch.setattr(fixed_marks, '_FEW', 2)
    monkeypatch.setattr(fixed_marks, '_PART', 5)
    monkeypatch.setattr(fixed_marks, '_judge', lambda patches, need: judged.append(patches.shape[1]) or judge(patches, need))
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snapshot: 0)
    monkeypatch.setattr(resource_policy, 'require_memory', lambda size, *_a, **_k: asked.append(size))
    assert np.array_equal(find_fixed_marks(photos), expected)
    channels = 1 if kind == 'gray' else 3
    assert judged[:3] == [2, 2, 1] and len(asked) > 2
    assert max(asked[1:]) == 9 * 17 ** 2 * (5 * channels + 2 * (27 + 4 * channels))


def test_judging_stays_within_the_memory_it_asks_for():
    import tracemalloc
    for channels in (1, 3):
        patches = np.random.default_rng(1).integers(0, 255, (9, 256, 17 ** 2, channels)).astype(np.uint8)
        tracemalloc.start()
        fixed_marks._judge(patches, 7)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 1.1 * 256 * 9 * 17 ** 2 * (27 + 4 * channels)


def test_help_shows_the_warning_as_a_tip_of_its_own(qapp):
    from ui.context_help import _topic_title_and_diagram
    assert len(_topic_title_and_diagram('opt_auto_defect_repair', None)[3]) == 3


def test_a_spot_in_photos_that_show_nothing_else_is_left_alone():
    """Nothing there tells a mark on the sensor from a small light spot in a scene that keeps still."""
    across = np.float32([.12, .45, 1, .45, .12])
    photo = np.full((96, 96, 3), 90, np.uint8)
    photo[46:51, 46:51] += np.rint(40 * np.outer(across, across)).astype(np.uint8)[..., None]
    assert find_fixed_marks([photo] * 5) is None


def test_repaired_tiff_photos_are_measured_after_the_repair(tmp_path):
    """The shortcut for TIFF files picks single pixels, where one defect counts for many."""
    import tifffile
    from core.exposure_proxy import fast_proxy_exposure_mean, is_fast_exposure_proxy
    from core.source_frames import process_frame, scan_source
    path = tmp_path / 'photo.tif'
    photo = np.full((1024, 1024, 3), 1000, np.uint16)
    photo[::64, ::64] = 65535
    tifffile.imwrite(path, photo, photometric='rgb')
    frame = scan_source(str(path))[0]
    marks = np.flatnonzero(photo[..., 0].ravel() == 65535)
    bad = np.zeros(photo.shape[:2], np.uint8)
    bad.ravel()[marks] = 1
    fixed = process_frame(frame, partial(fixed_marks._repair_and_fill, repair=None, marks=marks, bad=bad, should_cancel=None))
    assert is_fast_exposure_proxy(frame) and fast_proxy_exposure_mean(frame, None) > 1500
    assert not is_fast_exposure_proxy(fixed) and fast_proxy_exposure_mean(fixed, None) is None
    assert np.asarray(fixed.full_resolution() if hasattr(fixed, 'full_resolution') else fixed).mean() == 1000


def test_native_fill_marks_matches_numpy_fallback(monkeypatch):
    from core import _native
    native = getattr(_native.load_native(), 'sensor_fill_marks_cpp', None)
    if native is None:
        import pytest
        pytest.skip('native fill_marks kernel unavailable')
    rng = np.random.default_rng(11)
    rad = fixed_marks._FILL
    height, width = 24, 32
    sites = np.array([0, width - 1, (height - 1) * width, height * width - 1,
                      4 * width + 4, 10 * width + 10], np.int64)
    cases = []
    for dtype in (np.uint8, np.uint16):
        for ch_count in (1, 3):
            high = 65535 if dtype is np.uint16 else 255
            source = rng.integers(0, high + 1, size=(height, width, ch_count), dtype=dtype)
            bad = (rng.random((height, width)) < 0.25).astype(np.uint8)
            bad[10 - rad:10 + rad + 1, 10 - rad:10 + rad + 1] = 1
            native_out = source.copy()
            fixed_marks.fill_marks(source, native_out, sites, bad)
            cases.append((source, bad, native_out))
    original = _native.load_native

    class _FallbackOnly:
        def __getattr__(self, name):
            if name == 'sensor_fill_marks_cpp':
                raise AttributeError(name)
            return getattr(original(), name)

    monkeypatch.setattr(_native, 'load_native', lambda: _FallbackOnly())
    for source, bad, native_out in cases:
        fallback_out = source.copy()
        fixed_marks.fill_marks(source, fallback_out, sites, bad)
        np.testing.assert_array_equal(native_out, fallback_out)


def _shifted_files(tmp_path, kind, count=4, height=1920, width=2560):
    """Photos of a scene that moves, large enough to be aligned from a reduced copy."""
    from core.source_frames import scan_source
    noise = np.random.default_rng(8).normal(size=(height + 96, width + 96)).astype(np.float32)
    scene = sum(blurred / blurred.std() for blurred in (cv2.GaussianBlur(noise, (0, 0), s) for s in (2, 6, 20)))
    scene = np.repeat(np.clip(110 + 25 * scene, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    frames = []
    for index in range(count):
        top, left = 20 + 5 * index, 20 + 7 * index
        photo = scene[top:top + height, left:left + width]
        path = tmp_path / f'{index}.{kind}'
        if kind == 'jpg':
            assert cv2.imwrite(str(path), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        else:
            import tifffile
            tifffile.imwrite(path, photo, photometric='rgb')
        frames.extend(scan_source(str(path)))
    return frames


def _repair_all(frames, marks=(5000,)):
    from core.source_frames import process_frame
    marks, bad = np.array(marks), np.zeros(frames[0].shape[:2], np.uint8)
    bad.ravel()[marks] = 1
    repair = partial(fixed_marks._repair_and_fill, repair=None, marks=marks, bad=bad, should_cancel=None)
    return [process_frame(frame, repair, store_source=False) for frame in frames]


@pytest.mark.parametrize('kind', ['jpg', 'tif'])
def test_repair_does_not_change_the_alignment(kind, tmp_path, monkeypatch):
    from core import openfocus_alignment as alignment
    from core.registration import apply_alignment_plan
    from core.source_frames import ProcessedFrame, resolve_frame
    frames = _shifted_files(tmp_path, kind)
    fixed = _repair_all(frames)
    plain = alignment.estimate_alignment_plan(frames)
    with monkeypatch.context() as patch:
        patch.setattr(ProcessedFrame, 'full_resolution', lambda *_a, **_k: pytest.fail('decoded a whole photo'))
        plan = alignment.estimate_alignment_plan(fixed)
    assert [t.f8 for t in plan.transforms] == [t.f8 for t in plain.transforms]
    assert any(not t.is_identity for t in plan.transforms)

    # It is a plan for the repaired photos, and it warps their pixels.
    plan.validate_sources(fixed)
    with pytest.raises(ValueError):
        plan.validate_sources(frames)
    plan = alignment.AlignmentPlan.from_dict(plan.to_dict())
    lazy = [resolve_frame(f) for f in apply_alignment_plan(fixed, plan, defer_warps=True)]
    ready = [resolve_frame(f) for f in apply_alignment_plan(fixed, plan)]
    usual = [resolve_frame(f) for f in apply_alignment_plan(frames, plain)]
    for first, second, third in zip(lazy, ready, usual):
        np.testing.assert_array_equal(first, second)
        assert first.shape == third.shape and np.count_nonzero((first != third).any(axis=2)) < 200


def test_alignment_of_repaired_photos_refuses_other_processing(tmp_path):
    from core import openfocus_alignment as alignment
    from core.registration import apply_alignment_plan
    from core.source_frames import process_frame
    frames = _shifted_files(tmp_path, 'jpg', count=2)
    plan = alignment.estimate_alignment_plan(_repair_all(frames))
    apply_alignment_plan(_repair_all(frames), plan)        # the same repair, made again
    flipped = [process_frame(frame, np.flipud, store_source=False) for frame in frames]
    for other in (flipped, _repair_all(frames, marks=(7000,)), _repair_all(flipped)):
        with pytest.raises(ValueError):
            apply_alignment_plan(other, plan)


def test_cached_raw_photos_are_aligned_like_uncached_ones(tmp_path, monkeypatch):
    """Neither the repair nor photos already in memory may change what is measured."""
    from core import openfocus_alignment as alignment
    from core import raw_proxy
    from core.source_frames import SOURCE_CACHE
    frames = _shifted_files(tmp_path, 'jpg', count=3, height=600, width=800)
    reduced = []

    def decode(frame, *_a, **_k):
        reduced.append(frame.path)
        return cv2.resize(cv2.imread(frame.path, cv2.IMREAD_GRAYSCALE), None, fx=.5, fy=.5,
                          interpolation=cv2.INTER_AREA).astype(np.uint16) * 256

    monkeypatch.setattr(raw_proxy, 'is_raw_proxy_candidate', lambda frame: frame in frames)
    monkeypatch.setattr(raw_proxy, 'estimate_raw_proxy_decode_bytes', lambda *_a, **_k: 1 << 20)
    monkeypatch.setattr(raw_proxy, 'decode_raw_luma_proxy', decode)
    SOURCE_CACHE.clear()
    plans = [alignment.estimate_alignment_plan(frames)]
    for frame in frames:
        SOURCE_CACHE.put(frame._source_cache_key(), cv2.imread(frame.path))
    try:
        assert all(frame.cached_pixels() is not None for frame in frames)
        plans += [alignment.estimate_alignment_plan(frames), alignment.estimate_alignment_plan(_repair_all(frames))]
    finally:
        SOURCE_CACHE.clear()
    assert len(reduced) == 9
    assert [t.f8 for t in plans[0].transforms] == [t.f8 for t in plans[1].transforms] == [t.f8 for t in plans[2].transforms]


def test_repair_does_not_change_homography_alignment(tmp_path, monkeypatch):
    from core import registration
    from core.source_frames import ProcessedFrame, resolve_frame
    frames = _shifted_files(tmp_path, 'jpg')
    fixed, stages = _repair_all(frames), []
    usual = registration._align_homography_impl(frames, defer_warps=True, plan_callback=stages.append)
    with monkeypatch.context() as patch:
        patch.setattr(ProcessedFrame, 'full_resolution', lambda *_a, **_k: pytest.fail('decoded a whole photo'))
        lazy = registration._align_homography_impl(fixed, defer_warps=True, plan_callback=stages.append)
    assert stages[0].matrices == stages[1].matrices and len(set(stages[0].matrices)) == len(frames)
    for first, second in zip(usual, lazy):
        assert np.count_nonzero((resolve_frame(first) != resolve_frame(second)).any(axis=2)) < 200


def test_alignment_of_repaired_photos_notices_a_changed_file(tmp_path):
    from core import openfocus_alignment as alignment
    from core.registration import apply_alignment_plan
    fixed = _repair_all(_shifted_files(tmp_path, 'jpg', count=2))
    plan = alignment.estimate_alignment_plan(fixed)
    with open(tmp_path / '1.jpg', 'ab') as stream:
        stream.write(b'x')
    with pytest.raises(OSError):
        apply_alignment_plan(fixed, plan)


def test_small_repaired_photos_are_aligned_after_the_repair(tmp_path, monkeypatch):
    """No reduced copy is used for them, so the marks would hold the alignment back."""
    from core import openfocus_alignment as alignment
    fixed = _repair_all(_shifted_files(tmp_path, 'jpg', count=2, height=600, width=800))
    seen, resolve = [], alignment.resolve_frame
    monkeypatch.setattr(alignment, 'resolve_frame', lambda frame, **k: seen.append(frame) or resolve(frame, **k))
    alignment.estimate_alignment_plan(fixed)
    assert {id(frame) for frame in seen} == {id(frame) for frame in fixed}


@pytest.mark.parametrize('count', [7, 8])
@pytest.mark.parametrize('channels', [1, 3])
def test_native_judge_matches_numpy_on_synthetic_marks(count, channels, monkeypatch):
    """The fused C++ judge agrees exactly with the NumPy fallback for marks of both polarities."""
    import core._native
    if getattr(core._native.load_native(), 'of_fixed_marks_judge_u8', None) is None:
        pytest.skip('native fixed marks judge is unavailable')
    marks = 5
    pixels = fixed_marks._GRID.shape[1]
    need = -(-3 * count // 4)
    grid = fixed_marks._GRID.astype(np.float32)
    bump = np.exp(-(grid[0] ** 2 + grid[1] ** 2) / 3.0) * 60.0
    base = np.full((count, marks, pixels, channels), 80.0, np.float32)

    def stamp(mark, photos, height, channel):
        base[photos, mark, :, channel] += height * bump

    everything = np.arange(count)
    stamp(0, everything, 1.0, 0)
    stamp(1, everything, 0.7, channels - 1)
    stamp(2, everything[:2], 1.0, min(1, channels - 1))
    stamp(3, everything, -0.8, 0)
    patches = np.clip(np.rint(base), 0, 255).astype(np.uint8)

    with monkeypatch.context() as patch:
        patch.setattr(core._native, 'load_native', lambda: None)
        good_numpy, cover_numpy = fixed_marks._judge(patches, need)
    good_native, cover_native = fixed_marks._judge(patches, need)
    assert good_numpy.any()
    assert cover_numpy.any()
    assert good_native.dtype == np.bool_ and cover_native.dtype == np.bool_
    assert np.array_equal(good_native, good_numpy)
    assert np.array_equal(cover_native[good_native], cover_numpy[good_numpy])


def _ecc(frames, stages, **options):
    from core import registration
    return registration._align_ecc_impl(frames, defer_warps=True, plan_callback=stages.append, **options)


@pytest.mark.parametrize('kind', ['jpg', 'raw'])
def test_repair_does_not_change_ecc_alignment(kind, tmp_path, monkeypatch):
    from core import raw_proxy
    from core.source_frames import ProcessedFrame, resolve_frame
    frames = _shifted_files(tmp_path, 'jpg')
    fixed, stages, reduced = _repair_all(frames), [], []
    if kind == 'raw':
        def decode(frame, width, *_a, **_k):
            reduced.append(frame.path)
            photo = cv2.imread(frame.path, cv2.IMREAD_GRAYSCALE)
            return cv2.resize(photo, (width, photo.shape[0] * width // photo.shape[1]), interpolation=cv2.INTER_AREA).astype(np.uint16) * 257

        from core import registration
        monkeypatch.setattr(registration, '_plan_jpeg_ecc', lambda *_a, **_k: None)
        monkeypatch.setattr(raw_proxy, 'decode_raw_luma_proxy', decode)
    usual = _ecc(frames, stages)
    with monkeypatch.context() as patch:
        patch.setattr(ProcessedFrame, 'full_resolution', lambda *_a, **_k: pytest.fail('decoded a whole photo'))
        lazy = _ecc(fixed, stages)
    assert stages[0].matrices == stages[1].matrices and len(set(stages[0].matrices)) == len(frames)
    assert len(reduced) == (2 * len(frames) if kind == 'raw' else 0)
    for first, second in zip(usual, lazy):
        assert np.count_nonzero((resolve_frame(first) != resolve_frame(second)).any(axis=2)) < 200


def test_ecc_alignment_of_repaired_photos_notices_a_changed_file(tmp_path):
    from core.source_frames import resolve_frame
    lazy = _ecc(_repair_all(_shifted_files(tmp_path, 'jpg', count=2)), [])
    with open(tmp_path / '1.jpg', 'ab') as stream:
        stream.write(b'x')
    with pytest.raises(OSError):
        resolve_frame(lazy[1])


@pytest.mark.parametrize('kind', ['jpg', 'raw'])
@pytest.mark.parametrize('compute_digest', [True, False])
def test_ecc_warp_of_repaired_photos_checks_the_file_where_a_digest_is_asked_for(kind, compute_digest, tmp_path, monkeypatch):
    """A file of the same size and time holds other pixels, which only its content shows."""
    import hashlib
    import os
    from core import openfocus_alignment, raw_proxy, registration
    from core.source_frames import SOURCE_CACHE, ProcessedFrame, resolve_frame
    frames, stages = _shifted_files(tmp_path, 'jpg', count=2), []
    fixed = _repair_all(frames)
    with monkeypatch.context() as patch:
        patch.setattr(ProcessedFrame, 'full_resolution', lambda *_a, **_k: pytest.fail('decoded a whole photo'))
        if kind == 'raw':
            patch.setattr(registration, '_plan_jpeg_ecc', lambda *_a, **_k: None)
            patch.setattr(raw_proxy, 'decode_raw_luma_proxy', lambda frame, width, **_k: cv2.resize(
                cv2.imread(frame.path, cv2.IMREAD_GRAYSCALE), (width, width * 3 // 4), interpolation=cv2.INTER_AREA).astype(np.uint16) * 257)
        if not compute_digest:
            patch.setattr(openfocus_alignment, '_file_digest', lambda *_a, **_k: pytest.fail('read a whole file'))
        lazy = _ecc(fixed, stages, compute_digest=compute_digest)
    source, path = stages[0].sources[1], frames[1].path
    with open(path, 'rb') as stream:
        encoded = stream.read()
    assert (source.digest_kind, source.sha256) == (
        ('file', hashlib.sha256(encoded).hexdigest()) if compute_digest else ('descriptor', '0' * 64))
    photo = resolve_frame(stages[0].apply(fixed, defer_warps=True)[1])
    with pytest.raises(ValueError):         # the repair counts as well as the file
        source.validate_pixels(resolve_frame(fixed[1]), source=_repair_all(frames, marks=(7000,))[1])

    stamp = os.stat(path)
    other = cv2.imencode('.jpg', 255 - cv2.imread(path), [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()
    assert len(other) < len(encoded)
    with open(path, 'wb') as stream:
        stream.write(other.ljust(len(encoded), b'\0'))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    SOURCE_CACHE.clear()
    if compute_digest:
        with pytest.raises(ValueError, match='pixels changed'):
            resolve_frame(lazy[1])
    else:
        assert not np.array_equal(resolve_frame(lazy[1]), photo)


def test_ecc_region_of_repaired_jpeg_photos_is_measured_after_the_repair(tmp_path, monkeypatch):
    """Photos with an alignment region are decoded in full, so the repaired pixels are the ones to measure."""
    from core.source_frames import ProcessedFrame
    frames = _shifted_files(tmp_path, 'jpg', count=3, height=600, width=800)
    stages, decoded, decode = [], [], ProcessedFrame.full_resolution
    region = {'alignment_roi': (100, 50, 600, 450), 'downscale_width': 400, 'auto_crop': False}
    _ecc(frames, stages, **region)
    fixed = _repair_all(frames)
    monkeypatch.setattr(ProcessedFrame, 'full_resolution', lambda self, **k: decoded.append(id(self)) or decode(self, **k))
    _ecc(fixed, stages, **region)
    assert sorted(decoded) == sorted(map(id, fixed))
    corners = np.array([[0, 800, 0, 800], [0, 0, 600, 600], [1, 1, 1, 1]])
    for first, second in zip(*(stage.matrices for stage in stages)):
        ends = [np.reshape(matrix, (3, 3)) @ corners for matrix in (first, second)]
        assert np.abs(ends[0][:2] / ends[0][2] - ends[1][:2] / ends[1][2]).max() < .5


@pytest.mark.parametrize('cores, count, expected', [(4, 8, 4), (4, 4, 3), (32, 8, None)])
def test_repair_does_not_raise_the_number_of_raw_photos_read_at_once(cores, count, expected, tmp_path, monkeypatch):
    """Four processor cores allow four RAW photos, unless there are fewer pairs. More cores may allow more."""
    import os
    from dataclasses import replace
    from core import resource_policy
    from core._registration_ecc import _plan_deferred_ecc
    monkeypatch.setattr(os, 'cpu_count', lambda: cores)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *_a: resource_policy.ResourceSnapshot(
        available_ram=32 << 30, total_ram=64 << 30, physical_cores=32, logical_cpus=32))
    frames = [replace(frame, raw_sensor_shape=frame.shape[:2])
              for frame in _shifted_files(tmp_path, 'tif', count=count, height=600, width=800)]
    plain, repaired = (_plan_deferred_ecc(photos, 400, False, 'maximum', 8, None).workers
                       for photos in (frames, _repair_all(frames)))
    assert repaired == plain <= count - 1
    assert expected is None or plain == expected


@pytest.mark.parametrize('room', [40, 20, 12])
@pytest.mark.parametrize('kind', ['jpg', 'resident'])
def test_more_processor_cores_do_not_make_the_repair_run_out_of_memory(kind, room, tmp_path, monkeypatch):
    """Each worker needs memory of its own, so there are only as many as fit, and they find the same."""
    import os
    from core import resource_policy
    from core.source_frames import frame_resolution_bytes, resolve_frame, scan_source
    from utils import sensor_cleanup
    frames, limit, pools = _stack(), room << 20, []
    if kind == 'jpg':
        for index, photo in enumerate(frames):
            assert cv2.imwrite(str(tmp_path / f'{index}.jpg'), photo, [cv2.IMWRITE_JPEG_QUALITY, 100])
        frames = [scan_source(str(tmp_path / f'{index}.jpg'))[0] for index in range(len(frames))]

    class Pool(sensor_cleanup.ThreadPoolExecutor):
        def __init__(self, max_workers, thread_name_prefix):
            if thread_name_prefix == 'openfocus-marks':
                pools.append(max_workers)
            super().__init__(max_workers=max_workers, thread_name_prefix=thread_name_prefix)

    def repair(cores, limit):
        pools.clear()
        monkeypatch.setattr(os, 'cpu_count', lambda: cores)
        with resource_policy.process_budget(resource_policy.ProcessBudget(limit, limit, 0)):
            fixed, report = repair_persistent_defects(frames, return_report=True)
        return report.site_indices, [resolve_frame(frame) for frame in fixed], max(pools, default=1)

    monkeypatch.setattr(sensor_cleanup, 'ThreadPoolExecutor', Pool)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: resource_policy.ResourceSnapshot(
        available_ram=16 << 30, total_ram=32 << 30))
    sites, photos, alone = repair(1, 1 << 30)
    assert sites and alone == 1
    assert repair(32, 1 << 30)[2] == len(frames)
    found, repaired, workers = repair(32, limit)
    assert found == sites and all(map(np.array_equal, repaired, photos))
    survey, band = HEIGHT * WIDTH * 7, 16 * 3 * fixed_marks._BAND * WIDTH
    each = band + max(map(frame_resolution_bytes, frames))
    assert workers == max(1, (limit - survey) // each) < len(frames)


@pytest.mark.parametrize('budget, reads', [(1 << 40, 1), (0, 3)])
def test_both_searches_share_the_photos_they_look_at(budget, reads, tmp_path, monkeypatch):
    """Where memory is short, each search reads the photos for itself, and the second one twice."""
    from core import resource_policy
    from core.source_frames import SOURCE_CACHE, SourceFrame, scan_source
    paths = [str(tmp_path / f'{index}.png') for index in range(9)]
    for path, photo in zip(paths, _stack()):
        assert cv2.imwrite(path, photo)
    decoded, decode = [], SourceFrame._decode
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _snapshot: budget)
    monkeypatch.setattr(SourceFrame, '_decode', lambda self, *a, **k: decoded.append(self.path) or decode(self, None, *a[1:], **k))
    SOURCE_CACHE.clear()
    frames = [scan_source(path)[0] for path in paths]
    decoded.clear()
    fixed, report = repair_persistent_defects(frames, return_report=True)
    assert all(map(is_sensor_repair, (frame.processor for frame in fixed))) and report.count >= len(SPOTS)
    assert sorted(decoded) == sorted(paths * reads)


def test_canceling_while_the_photos_for_both_searches_are_read(monkeypatch):
    from core.registration import RegistrationCancelled
    from core.source_frames import process_frame
    from utils import sensor_cleanup
    read = []
    monkeypatch.setattr(sensor_cleanup, '_find_persistent_defects', lambda *_a, **_k: pytest.fail('searched after the cancel'))
    frames = [process_frame(photo, lambda image: read.append(True) or image, store_source=False) for photo in _stack()]
    with pytest.raises(RegistrationCancelled):
        repair_persistent_defects(frames, lambda: bool(read))
    assert read
