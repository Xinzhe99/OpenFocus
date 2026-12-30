"""OpenFocus B can bring back background detail that a near object's blur hides."""
from threading import Event, Lock
from time import sleep
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from core.algorithms import depth_parameters, get_fusion, resolve_fusion_parameters
from fusion_methods import _openfocus_recover as recovery
from fusion_methods import openfocus_bc

COUNT, HEIGHT, WIDTH = 12, 640, 800
STEP = 65535 // (COUNT - 1)
NEAR, FAR = 1, 10
STEM = np.s_[:, 360:440]
BAND = np.s_[60:-60, 442:454]             # beside the stem, where the merged picture shows the near photo


def _fine(picture):
    picture = np.asarray(picture, np.float32)
    return cv2.GaussianBlur(picture, (0, 0), .7) - cv2.GaussianBlur(picture, (0, 0), 1.5)


@pytest.fixture(scope='module')
def scene():
    """A green stem in front of a detailed background, and the background alone."""
    rng = np.random.default_rng(5)
    texture = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 1.)
    background = np.repeat((80 + 22 * texture / texture.std())[..., None], 3, 2)
    stem = np.zeros((HEIGHT, WIDTH), np.float32)
    stem[STEM] = 1
    color = np.float32([40, 220, 90])
    frames = []
    for index in range(COUNT):
        cover = cv2.GaussianBlur(stem, (0, 0), .5 + 2.2 * abs(index - NEAR))[..., None]
        behind = cv2.GaussianBlur(background, (0, 0), .3 + .5 * abs(index - FAR))
        image = cover * color + (1 - cover) * behind + rng.normal(0, .4, (HEIGHT, WIDTH, 3))
        frames.append(np.clip(np.rint(image), 0, 255).astype(np.uint8))
    return frames, background


@pytest.fixture(scope='module')
def codes():
    codes = np.full((HEIGHT, WIDTH), FAR * STEP, np.uint16)
    codes[:, 344:456] = NEAR * STEP
    return codes


def _merged(frames, codes, **options):
    return np.array(openfocus_bc.openfocus_b_impl(list(frames), depth_override=codes, _depth_override_is_codes=True,
                                                  use_gpu=False, **options))


def _rendered(frames, codes, **options):
    """As ``_merged``, through a render's own depth pass."""
    real = openfocus_bc._depth

    def depth(photos, *args, **kwargs):
        real(photos, *args, **kwargs)
        return codes.copy()

    with patch.object(openfocus_bc, '_depth', depth):
        return np.array(openfocus_bc.openfocus_b_impl(list(frames), use_gpu=False, **options))


def _match(picture, background):
    """How much of the background's fine detail the picture shows in the band."""
    shown, wanted = _fine(picture)[BAND], _fine(background)[BAND]
    return float((shown * wanted).sum() / (wanted * wanted).sum())


def test_hidden_detail_comes_back_and_the_rest_stays(scene, codes):
    frames, background = scene
    plain, recovered = _merged(frames, codes), _merged(frames, codes, recover_detail=True)
    assert _match(plain, background) < .15
    assert _match(recovered, background) > .4
    change = np.abs(recovered.astype(int) - plain)
    assert change[:, 370:430].max() <= 1          # the stem
    assert change[:, :250].max() == 0 and change[:, 550:].max() == 0
    # color and brightness hardly change: only fine detail is added
    wide = [cv2.GaussianBlur(np.asarray(picture, np.float32), (0, 0), 12)[BAND] for picture in (plain, recovered)]
    assert np.abs(wide[1] - wide[0]).max() < 2.5


def test_the_setting_is_off_by_default(scene, codes, monkeypatch):
    assert resolve_fusion_parameters('openfocus_b')['recover_detail'] is False
    monkeypatch.setattr(recovery, 'recover_detail', lambda *_args, **_options: pytest.fail('recovery ran'))
    _merged(scene[0], codes)


def test_depth_export_does_not_depend_on_the_setting():
    values = resolve_fusion_parameters('openfocus_b', {'radius': 5, 'recover_detail': True})
    assert depth_parameters('openfocus_b', values) == {'radius': 5, 'smoothing': 4.0, 'feather': 3}
    assert 'recover_detail' not in {spec.key for spec in get_fusion('openfocus_b').depth.parameters}


def test_the_near_end_may_come_last(scene, codes):
    frames, background = scene
    plain = _merged(frames, codes)
    reverse = ((COUNT - 1) * STEP - codes.astype(np.int64)).astype(np.uint16)
    results = []
    for near_last in (True, False):
        step = recovery.DetailRecovery.for_stack(reverse, STEP, COUNT, near_last)
        results.append(step.apply(plain.copy(), lambda index: (frames[COUNT - 1 - index], 256)))
    np.testing.assert_allclose(results[0].astype(int), _merged(frames, codes, recover_detail=True), atol=1)
    # taken the wrong way round, the step finds next to nothing to add
    assert abs(_match(results[1], background) - _match(plain, background)) < .05 < _match(results[0], background)


def test_the_files_tell_which_end_is_near(scene, codes, monkeypatch, caplog):
    frames, _ = scene
    asked = []
    monkeypatch.setattr('core.focus_order.frames_near_last', lambda frames, **_: asked.append(len(frames)))
    with caplog.at_level('INFO'):
        _merged(frames, codes, recover_detail=True)
    assert asked == [COUNT] and 'first photo is taken to be the nearest' in caplog.text


@pytest.mark.parametrize('kind', ['uint16', 'gray', 'odd', 'transparent'])
def test_other_pictures(scene, codes, kind):
    frames, background = scene
    if kind == 'uint16':
        frames = [frame.astype(np.uint16) * 257 for frame in frames]
    elif kind == 'gray':
        frames, background = [frame[..., 1] for frame in frames], background[..., 0]
    elif kind == 'odd':
        frames, codes = [frame[:-1, :-3] for frame in frames], codes[:-1, :-3]
        background = background[:-1, :-3]
    else:
        frames = [np.dstack([frame, np.full(frame.shape[:2], 200, np.uint8)]) for frame in frames]
    plain, recovered = _merged(frames, codes), _merged(frames, codes, recover_detail=True)
    assert recovered.shape == plain.shape and recovered.dtype == plain.dtype
    if kind == 'transparent':
        np.testing.assert_array_equal(recovered[..., 3], plain[..., 3])
        plain, recovered = plain[..., :3], recovered[..., :3]
    assert _match(plain, background) < .15 and _match(recovered, background) > .4


def test_camera_linear_photos_are_judged_as_they_look(scene, codes, monkeypatch):
    """Dark places have small values there, so the same detail once looked too faint to count."""
    from types import SimpleNamespace
    from core.source_frames import PreparedFrame
    from fusion_methods._openfocus_recover import recover_detail
    from utils._linear_tones import LinearTones
    from utils.linear_dng import LinearDNGMetadata
    metadata = LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)),
                                 as_shot_neutral=(0.5, 1., 0.7))
    tones, (frames, _background) = LinearTones(metadata), scene
    monkeypatch.setattr('core.focus_order.frames_near_last', lambda *_args, **_options: False)
    seen = [np.rint(frame * np.float32(.45) * 257).astype(np.uint16) for frame in frames]
    linear = [np.rint(tones.stored(frame / np.float32(257)) * 257).astype(np.uint16) for frame in seen]

    def recovered(photos, metadata=None):
        merged = _merged(photos, codes)
        assert merged.dtype == np.float32 and abs(merged.mean() - photos[0].mean() / 257) < 3      # 8-bit levels
        marked = [PreparedFrame(photo, None, photo.shape, photo.dtype, original=SimpleNamespace(linear_metadata=metadata))
                  for photo in photos]         # as a render hands them over
        return merged, recover_detail(merged.copy(), codes, marked, lambda index: (photos[index], 1))
    (plain, as_seen), (stored, result), (_same, missed) = recovered(seen), recovered(linear, metadata), recovered(linear)
    look = tones.shown(np.rint(result * 257).astype(np.uint16))
    before = tones.shown(np.rint(stored * 257).astype(np.uint16))
    gained, wanted = (look - before)[BAND], (as_seen - plain)[BAND]
    assert wanted.std() > .5 and np.corrcoef(gained.ravel(), wanted.ravel())[0, 1] > .9
    assert .8 < gained.std() / wanted.std() < 1.25
    assert (missed != stored).mean() < .5 * (result != stored).mean()
    np.testing.assert_array_equal(result[:, :250], stored[:, :250])
    assert result.min() >= 0 and result.max() <= 255


def test_a_strong_piece_that_stands_alone_is_dropped(scene, codes):
    step = recovery.DetailRecovery.for_stack(codes, STEP, COUNT)
    share, subject = np.zeros((HEIGHT, WIDTH), np.uint8), np.zeros((HEIGHT, WIDTH), np.uint8)
    correction = np.zeros((HEIGHT, WIDTH, 3), np.int16)
    alone, weak, filled = np.s_[100:112, 100:104], np.s_[100:112, 400:404], np.s_[350:600, 300:500]
    for place, level in ((alone, 80), (weak, 40), (filled, 80)):
        share[place], correction[place] = 255, level * recovery._UNIT
    before = correction.copy()
    step._drop_lone(correction, share, {'band': np.ones(step.grid_shape, np.float32), 'subject': subject})
    assert np.abs(correction[alone]).max() < .1 * np.abs(before[alone]).max()
    np.testing.assert_array_equal(correction[weak], before[weak])
    np.testing.assert_array_equal(correction[filled], before[filled])


def test_canceling_stops_the_step(scene, codes):
    from core.registration import RegistrationCancelled

    frames, _ = scene
    calls = []

    def photo(index):
        calls.append(index)
        return frames[index], 256

    def cancel():
        if len(calls) > 3:
            raise RegistrationCancelled()

    with pytest.raises(RegistrationCancelled):
        recovery.DetailRecovery.for_stack(codes, STEP, COUNT).apply(_merged(frames, codes), photo, cancel)
    assert len(calls) < COUNT


@pytest.mark.parametrize('side, count', [(180, COUNT), (800, 2)])
def test_small_pictures_and_short_stacks_are_left_alone(side, count):
    assert recovery.DetailRecovery.for_stack(np.zeros((side, side), np.uint16), 1, count) is None


def test_streaming_is_refused(scene, codes):
    from types import SimpleNamespace

    from core.stream_align_fuse import check_streaming_eligibility

    frames = [SimpleNamespace(shape=(1200, 1200, 3), dtype=np.dtype(np.uint8))] * 2
    asked = dict(steps=('openfocus',), algorithm='openfocus_b', use_gpu=True, frames=frames)
    assert check_streaming_eligibility(**asked, fusion_parameters={'recover_detail': True}).reason == 'recover_detail'
    assert check_streaming_eligibility(**asked, fusion_parameters={'recover_detail': False}).reason != 'recover_detail'


def test_progress_and_tiles(scene, codes):
    frames, background = scene
    steps = []
    whole = _merged(frames, codes, recover_detail=True, progress_callback=lambda done, total: steps.append((done, total)))
    assert steps[-1][0] <= steps[-1][1] and [done for done, _ in steps] == sorted(done for done, _ in steps)
    plain = _merged(frames, codes)
    tiled = recovery.recover_tiled(plain.copy(), codes, frames, frames.__getitem__, None)
    np.testing.assert_array_equal(tiled, whole)


def test_a_render_in_tiles_has_the_step_too(scene, codes, monkeypatch):
    from core.multi_focus_fusion import MultiFocusFusion
    from fusion_methods import openfocus_depth

    frames, background = scene
    real, results, limits, step = openfocus_depth.depth_map, [], [], recovery.recover_tiled
    monkeypatch.setattr(openfocus_depth, 'depth_map', lambda *args, **kwargs: real(*args, **kwargs) is None or codes.copy())
    monkeypatch.setattr(recovery, 'recover_tiled', lambda *args: limits.extend(args[5:]) or step(*args))
    for recover in (True, False):
        fusion = MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=True, tile_block_size=512, tile_threshold=600,
                                  exposure_match=False, fusion_parameters={'recover_detail': recover})
        fusion.align_images = lambda *args, **kwargs: None
        results.append(np.asarray(fusion.fuse(list(frames), thread_count=2), np.float32))
    (tiles, plain), [limit] = results, limits
    assert limit == 2
    assert _match(plain, background) < .15 and _match(tiles, background) > .4
    whole = recovery.recover_tiled(plain.astype(np.uint8), codes, frames, frames.__getitem__, None)
    np.testing.assert_array_equal(tiles, whole)


@pytest.mark.parametrize('kind', ['float', 'smaller', 'positions'])
def test_photos_and_depth_that_come_as_other_numbers(scene, codes, kind):
    frames, background = scene
    if kind == 'float':
        plain, recovered = (_merged([frame.astype(np.float32) for frame in frames], codes, recover_detail=on) for on in (False, True))
        assert np.abs(recovered - _merged(frames, codes, recover_detail=True)).mean() < .75     # 8-bit results are rounded
    elif kind == 'smaller':
        size = WIDTH * 4 // 5, HEIGHT * 4 // 5
        small = cv2.resize(codes, size, interpolation=cv2.INTER_NEAREST)
        plain, recovered = (_merged(frames, small, img_resize=size, recover_detail=on) for on in (False, True))
        assert recovered.shape == (size[1], size[0], 3) and (recovered != plain).any()
        return
    else:
        plain, recovered = (np.asarray(openfocus_bc.openfocus_b_impl(
            list(frames), depth_override=codes / np.float32(STEP), use_gpu=False, recover_detail=on)) for on in (False, True))
    assert _match(plain, background) < .15 and _match(recovered, background) > .4


def test_the_result_does_not_depend_on_what_was_in_memory_before(scene, codes, monkeypatch):
    """An odd last row and column, and places that no photo is read for, once held whatever was there."""
    frames, codes = [frame[:-1, :-3] for frame in scene[0]], codes[:-1, :-3]
    plain, results, create = _merged(frames, codes), [], recovery.create_transient_frame
    for value in (0, 255):
        def filled(shape, dtype, value=value):
            image = create(shape, dtype)
            image[...] = value
            return image
        monkeypatch.setattr(recovery, 'create_transient_frame', filled)
        step = recovery.DetailRecovery.for_stack(codes, STEP, COUNT)
        results.append(step.apply(plain.copy(), lambda index: (frames[index], 256)))
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize('kept', [0, 4, COUNT])
def test_photos_are_read_once_while_there_is_room(scene, codes, kept):
    """The result does not depend on how many photos fit in memory, or on how many are searched together."""
    frames, reads = scene[0], []
    plain, lock = _merged(frames, codes), Lock()

    def photo(index):
        with lock:
            reads.append(index)
        return frames[index].copy(), 256

    def recovered(room):
        reads.clear()
        step = recovery.DetailRecovery.for_stack(codes, STEP, COUNT)
        step.room = room
        return step.apply(plain.copy(), photo)

    expected, twice = recovered(0), len(reads)
    np.testing.assert_array_equal(recovered(kept * frames[0].nbytes), expected)
    assert (expected != plain).any()
    assert len(set(reads)) == COUNT and twice > COUNT and len(reads) == max(COUNT, twice - kept)


def test_no_photo_is_still_being_read_after_an_error():
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    reading, started = [], Event()

    def read(index):
        reading.append(index)
        if index:
            started.set()
            sleep(.2)
        reading.remove(index)
        return np.zeros((2, 2, 3), np.uint8), 256

    def use(*_):
        assert started.wait(10)
        raise RuntimeError('canceled')

    with pytest.raises(RuntimeError, match='canceled') as error:
        PhotosTwice(read, 9, 4).in_turn(range(9), lambda: None, use)
    assert error.tb is not None and not reading      # the traceback keeps the step's variables alive


def test_no_other_photo_is_started_after_one_that_cannot_be_read():
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    started = []

    def read(index):
        started.append(index)
        sleep(.05)
        raise OSError('damaged')

    with pytest.raises(OSError, match='damaged'):
        PhotosTwice(read, 9, 1).in_turn(range(9), lambda: None, lambda *_: None)
    assert started == [0]


def test_small_blocks_fill_what_whole_tiles_fill(scene, codes, monkeypatch):
    """Blurs reach a little beyond the wanted places, which only a result in floating point shows."""
    frames, wanted, covers, results = scene[0], [], [], []
    # An L on its head, so that the lower left block of the first tile holds no wanted place.
    corner = np.full_like(codes, FAR * STEP)
    corner[:24, :512] = corner[:, 448:512] = NEAR * STEP
    plain, real = _merged(frames, corner).astype(np.float32), recovery.DetailRecovery._covering

    def covering(self, near, near_by, *args):
        wanted.append(self._enlarge(near_by.astype(np.float32), np.s_[0:512, 0:512]) > 0)
        covers.append(real(self, near, near_by, *args))
        return covers[-1]

    monkeypatch.setattr(recovery.DetailRecovery, '_covering', covering)
    for block in (recovery._TILE, recovery._BLOCK):
        monkeypatch.setattr(recovery, '_BLOCK', block)
        results.append(recovery.DetailRecovery.for_stack(corner, STEP, COUNT).apply(plain.copy(), lambda index: (frames[index], 256)))
    np.testing.assert_array_equal(*covers)
    np.testing.assert_array_equal(*results)
    assert wanted[0][:128, :128].any() and wanted[0][384:, 384:].any() and not wanted[0][384:, :128].any()


def test_blocks_are_filled_alike_where_cells_do_not_divide_them(scene, codes, monkeypatch):
    """Cells are 6 pixels wide in pictures of 45 megapixels, for example."""
    monkeypatch.setattr(recovery, '_WORKING_EXTENT', WIDTH / 6)
    # Depth that rises slowly, so that every pixel mixes two photos.
    slope, covers = np.linspace(0, 4, 340)[None, :], []
    ramp = codes.copy()
    ramp[:, :340] = np.rint(slope * STEP)
    for block in (recovery._TILE, 128):
        monkeypatch.setattr(recovery, '_BLOCK', block)
        step = recovery.DetailRecovery.for_stack(ramp, STEP, COUNT)
        assert step.cell == 6
        step._channels = 3
        near = step._cells(ramp).astype(np.float32) / STEP
        covers.append(step._covering(near, np.ones(step.grid_shape, bool), step.photos(lambda index: (scene[0][index], 256)), lambda: None).copy())
    np.testing.assert_array_equal(*covers)


def test_a_kept_part_of_a_larger_photo_does_not_keep_all_of_it():
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    whole = np.arange(64 * 64 * 3, dtype=np.uint16).reshape(64, 64, 3)
    photos = PhotosTwice(lambda index: (whole[8:16, 8:16], 1), 2, 1, room=1 << 20)
    photos.first(1)
    kept, _scale = photos.again(1)
    assert kept.base is None and kept.nbytes == 8 * 8 * 6
    np.testing.assert_array_equal(kept, whole[8:16, 8:16])


def test_only_photos_that_are_needed_again_are_kept():
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    reads = []

    def read(index):
        reads.append(index)
        return np.zeros((8, 8, 3), np.uint8), 256

    photos = PhotosTwice(read, 12, 1, room=4 * 8 * 8 * 3, start=5)
    photos.in_turn(range(12), lambda: None, lambda *_: None)
    assert sorted(photos.kept) == [5, 6, 7, 8]
    reads.clear()
    groups = photos.groups(7, 1)
    next(groups)
    assert not photos.kept and reads == [9, 10, 11]


def test_photos_of_one_group_are_gone_before_the_next_is_read():
    from weakref import WeakSet
    from fusion_methods._openfocus_recover_photos import AT_ONCE, PhotosTwice

    class Photo(np.ndarray):
        __hash__ = object.__hash__

    alive, most = WeakSet(), []

    def read(index):
        photo = np.zeros((4, 4, 3), np.uint8).view(Photo)
        alive.add(photo)
        most.append(len(alive))
        return photo, 256

    for _group, held in PhotosTwice(read, 5 * AT_ONCE, 1).groups(0, 1):
        assert held
    assert len(most) == 5 * AT_ONCE and max(most) <= AT_ONCE + 2


def test_a_render_reads_no_more_photos_at_once_than_its_limits_allow(scene, codes, monkeypatch):
    from types import SimpleNamespace
    from core import resource_policy
    from fusion_methods import _openfocus_execution, _openfocus_recover_photos as photos
    frames, busy, most, lock = scene[0], [0], [0], Lock()
    monkeypatch.setattr(photos.os, 'cpu_count', lambda: 24)
    each = 2 * frames[0].nbytes
    assert [photos.readers_for(frames, frames[0], free) for free in (-1, 4 * each, 12 * each, 1 << 40)] == [1, 1, 3, photos.AHEAD]
    token = _openfocus_execution._current.set(SimpleNamespace(thread_count=1))
    try:
        assert photos.readers_for(frames, frames[0], 1 << 40) == 1
    finally:
        _openfocus_execution._current.reset(token)
    assert photos.readers_for(frames, frames[0], 1 << 40, 2) == 2
    for processors, readers, at_first in ((None, 1, 1), (1, 1, 1), (2, 1, 1), (4, 2, 2), (8, 3, 3), (20, 5, 3), (64, photos.AHEAD, 3)):
        monkeypatch.setattr(photos.os, 'cpu_count', lambda count=processors: count)
        assert photos.readers_for(frames, frames[0], 1 << 40) == readers
        assert recovery.DetailRecovery(codes, STEP, len(frames)).readers == at_first
    monkeypatch.setattr(photos.os, 'cpu_count', lambda: 24)

    def photo(index):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        sleep(.01)
        with lock:
            busy[0] -= 1
        return frames[index], 256

    # The limit on threads also holds after a merge in tiles, which has no thread setting of its own at that point.
    recovery.recover_tiled(_merged(frames, codes), codes, frames, lambda index: photo(index)[0], None, 1)
    assert most == [1]
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 0)
    recovery.recover_detail(_merged(frames, codes), codes, frames, photo)
    assert most == [1]


def test_photos_read_at_once_unpack_with_few_threads_each():
    from core.source_frames import _tiff_workers, source_tiff_workers
    from fusion_methods._openfocus_recover_photos import reading_scope
    with source_tiff_workers(7):
        assert reading_scope(1).run(_tiff_workers.get) == 7 and reading_scope(4).run(_tiff_workers.get) in (1, 2)
        assert _tiff_workers.get() == 7


def test_the_visible_copy_of_a_camera_linear_picture_counts(scene, codes, monkeypatch):
    from core import resource_policy
    from utils import _linear_tones
    from utils.linear_dng import LinearDNGMetadata
    metadata = LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)), as_shot_neutral=(0.5, 1., 0.7))
    frames, free, output = scene[0], [], _merged(scene[0], codes).astype(np.float32)
    monkeypatch.setattr(resource_policy, 'ram_budget', lambda _snapshot: 1 << 40)
    monkeypatch.setattr(recovery.DetailRecovery, 'keep_photos', lambda self, left, *_: free.append(left))
    monkeypatch.setattr(recovery.DetailRecovery, 'apply', lambda self, picture, *_: picture)
    recovery.recover_detail(output.copy(), codes, frames, None)
    monkeypatch.setattr(_linear_tones, 'linear_metadata', lambda _frame: metadata)
    recovery.recover_detail(output.copy(), codes, frames, None)
    assert free == [1 << 40, (1 << 40) - output.nbytes]


def test_photos_in_temporary_files_are_kept_in_memory(tmp_path):
    """Aligned photos go to temporary files when the memory that frames share is full; a source file is mapped as it is."""
    from core.frame_storage import create_frame, is_mapped_frame
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    aligned = create_frame((8, 8, 3), np.uint8)
    aligned[...] = 7
    np.full((8, 8, 3), 9, np.uint8).tofile(tmp_path / 'photo')
    source, reads = np.memmap(tmp_path / 'photo', np.uint8, 'r', shape=(8, 8, 3)), []
    photos = PhotosTwice(lambda index: (reads.append(index), ((aligned, source)[index], 256))[1], 2, 1, room=1 << 20)
    assert [int(photos.first(index)[0].max()) for index in range(2)] == [7, 9] and list(photos.kept) == [0]
    assert not is_mapped_frame(photos.again(0)[0]) and photos.again(1)[0] is source and reads == [0, 1, 1]


def test_kept_photos_leave_the_shared_frame_memory_free():
    from core import frame_storage
    from fusion_methods._openfocus_recover_photos import PhotosTwice
    before = frame_storage._ram_live_bytes
    photos = PhotosTwice(lambda index: (frame_storage.create_transient_frame((64, 64, 3), np.uint8), 256), 4, 1, room=1 << 20)
    photos.in_turn(range(4), lambda: None, lambda *_: None)
    assert len(photos.kept) == 4 and frame_storage._ram_live_bytes == before


def test_kept_photos_leave_memory_for_the_rest():
    codes = np.zeros((3888, 5184), np.uint16)
    step = recovery.DetailRecovery(codes, STEP, 50)
    picture = np.broadcast_to(np.uint8(0), (3888, 5184, 3))
    for dtype, held in ((np.uint8, 10 * picture.size), (np.uint16, 1 << 30)):
        photos, rooms = [picture.astype(dtype)] * 2, []
        needed = step.estimate(3888, 5184, photos[0].itemsize)
        assert needed - step.estimate(3888, 5184, 0) == held
        for free in (0, needed, needed + (2 << 30), 1 << 40):
            step.keep_photos(free, photos, picture)
            rooms.append(step.room)
        assert rooms == [0, 0, 1 << 30, recovery.KEPT_BYTES]
    # Three photos are always held, also when they are larger than the limit.
    assert step.estimate(9000, 12000, 2) - step.estimate(9000, 12000, 0) == 3 * 9000 * 12000 * 6


def test_looking_up_the_near_end_can_be_canceled(scene, codes, monkeypatch):
    from core.registration import RegistrationCancelled
    asked = []

    def look(_frames, cancelled):
        asked.append(cancelled())

    def cancel():
        raise RegistrationCancelled()

    monkeypatch.setattr('core.focus_order.frames_near_last', look)
    with pytest.raises(RegistrationCancelled):
        recovery.recover_detail(_merged(scene[0], codes), codes, scene[0], lambda index: (scene[0][index], 256), cancel)
    assert not asked


def test_a_render_in_tiles_does_not_fill_the_photo_cache(scene, codes):
    from core import source_frames
    kept = []

    def photo(index):
        kept.append(source_frames._retain_decoded_sources.get())
        return scene[0][index]

    recovery.recover_tiled(_merged(scene[0], codes), codes, scene[0], photo, None)
    assert kept and not any(kept)


def test_an_area_is_rendered_from_the_whole_picture():
    from core.algorithms import resolve_runner
    margins = [resolve_runner(get_fusion('openfocus_b').roi)(resolve_fusion_parameters('openfocus_b', {'recover_detail': on}), 5000, 4000)[0]
               for on in (False, True)]
    assert margins[0] < 500 and margins[1] >= 5000      # without it, an area stays quick
