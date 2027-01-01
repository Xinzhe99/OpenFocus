"""Detail Brush with the photos chosen automatically: first what the setting adds, then what more the photos show."""
import dataclasses

import numpy as np
import pytest

from core.render_context import FusionDetails, build_render_context
from tests.test_openfocus_recover import BAND, COUNT, HEIGHT, STEP, WIDTH, _match, _rendered, codes, scene  # noqa: F401
from utils import _retouch_hidden as hidden
from utils.retouch import RetouchDocument

WAY = (448, 100), (448, 300), (449, 560)        # down the blurry band beside the stem, over two blocks
PAINTED = np.s_[100:560, 442:456]


@pytest.fixture(scope='module')
def results(scene, codes):  # noqa: F811
    return _rendered(scene[0], codes), _rendered(scene[0], codes, recover_detail=True)


def _document(result, photos, depth, *, algorithm='openfocus_b', reverse=False, options=None):
    """``reverse``: the photos were taken from far to near, and merged the other way round."""
    share = depth.astype(np.float32) / (STEP * (COUNT - 1))
    details = None if options is None else FusionDetails(algorithm, (WIDTH, HEIGHT), (), tuple(options.items()))
    photos = list(photos)[::-1] if reverse else list(photos)
    doc = RetouchDocument(result, build_render_context(photos, result, algorithm=algorithm, fusion_details=details, rendered_depth={
        'index': share, 'valid_rect': (0, 0, WIDTH, HEIGHT), 'frame_count': COUNT,
        'reverse_order': reverse, 'parameters': {}, 'method': algorithm, 'roi_rect': None}))
    doc.set_tool('detail')
    doc.set_brush(40, 1., 1.)
    return doc


def _paint(doc, *points):
    """One stroke with automatic choice; returns the step it used."""
    found = doc.find_detail(*points[0])
    if found is None:
        return None
    doc.set_frame(found[0])
    doc.detail_step = found[1]
    assert doc.begin_stroke(*points[0])
    for point in points[1:]:
        doc.stroke_to(*point)
    doc.end_stroke()
    return found[1]


@pytest.mark.parametrize('reverse', [False, True])
def test_the_first_stroke_adds_what_the_setting_adds(scene, codes, results, reverse):  # noqa: F811
    plain, recovered = results
    doc = _document(plain, scene[0], codes, reverse=reverse)
    assert _paint(doc, *WAY) == hidden.RECOVERED and (doc.frame_index < COUNT / 2) == reverse
    painted, wanted = (np.asarray(picture, int)[PAINTED] for picture in (doc.working, recovered))
    assert np.abs(painted - wanted).mean() < .25 and np.abs(wanted - plain.astype(int)[PAINTED]).mean() > 2
    np.testing.assert_array_equal(doc.working[:, :300], plain[:, :300])


def test_painting_again_adds_more_but_nothing_twice(scene, codes, results):  # noqa: F811
    plain, _recovered = results
    doc, background = _document(plain, scene[0], codes), scene[1]
    _paint(doc, *WAY)
    once = _match(doc.working, background)
    assert _paint(doc, *WAY) == hidden.CLEAREST
    more = _match(doc.working, background)
    for _ in range(3):
        _paint(doc, *WAY)
    assert once <= more < 1.1 and _match(doc.working, background) < more + .12


def test_a_stroke_may_start_beside_the_blurry_place(scene, codes, results):  # noqa: F811
    plain, _recovered = results
    doc = _document(plain, scene[0], codes)
    assert doc.find_detail(402, 300)[1] == hidden.RECOVERED         # on the stem
    assert doc.find_detail(700, 300) is None                        # nothing is missing around there
    assert doc.find_detail(448, 300, lambda: True) is None


def test_strokes_do_not_depend_on_each_other(scene, codes, results):  # noqa: F811
    plain, _recovered = results
    whole, parts = (_document(plain, scene[0], codes) for _ in range(2))
    _paint(whole, *WAY)
    _paint(parts, (448, 540))
    assert parts.undo()
    parts.hidden_detail._blocks.clear()
    _paint(parts, *WAY)
    np.testing.assert_array_equal(whole.working, parts.working)


def test_other_methods_use_the_clearest_photos(scene, codes, results):  # noqa: F811
    plain, _recovered = results
    doc = _document(plain, scene[0], codes, algorithm='openfocus_c')
    assert not hidden.HiddenDetail.has_recovery(doc)
    before = _match(plain, scene[1])
    assert _paint(doc, *WAY) == hidden.CLEAREST and _match(doc.working, scene[1]) > before + .2


def test_photos_do_not_count_where_they_end(scene, codes, results):  # noqa: F811
    """The empty border of an aligned photo has an edge that is not detail."""
    plain, _recovered = results
    photos = [photo.copy() for photo in scene[0]]
    for photo in photos[8:]:
        photo[:, 520:] = 0

    class Coverage:
        steps = ()

        @staticmethod
        def area(rows, columns):
            return np.broadcast_to(np.arange(columns.start, columns.stop) < 520, (rows.stop - rows.start, columns.stop - columns.start))

    doc = _document(plain, photos, codes, algorithm='openfocus_c')
    doc.frames = [dataclasses.replace(frame, coverage=Coverage() if index >= 8 else None) for index, frame in enumerate(doc.frames)]
    doc.hidden_detail.prepare(doc, hidden.CLEAREST, [(0, 0), (0, 1)])
    added = hidden.HiddenSource(doc, hidden.CLEAREST, 100)[100:500, 500:540] - plain[100:500, 500:540]
    assert np.abs(added.mean(0)).max() < 1.5


def test_photos_are_read_once_for_all_blocks_of_a_stroke(scene, codes, results, monkeypatch):  # noqa: F811
    """Reading an area can mean decoding a whole photo, which takes most of the time with large RAW stacks."""
    import core.source_frames as source_frames
    doc, areas, borrow = _document(results[0], scene[0], codes), [], source_frames.borrow_frame_region

    def counted(frame, area, **options):
        areas.append(area)
        return borrow(frame, area, **options)

    monkeypatch.setattr(source_frames, 'borrow_frame_region', counted)
    doc.photo_areas._side = 800                                  # just enough for the four blocks, but not from any of them
    doc.hidden_detail.prepare(doc, 2, [(0, 0)], soon=[(0, 0), (0, 1), (1, 0), (1, 1)])
    doc.hidden_detail.prepare(doc, 2, [(0, 0), (0, 1), (1, 0), (1, 1)])
    assert len(areas) == COUNT
    # nor again when nothing is found and the second step is tried
    areas.clear()
    doc = _document(results[0], scene[0], codes)
    doc.photo_areas._side = 800
    monkeypatch.setattr(hidden, '_VISIBLE', 1e9)
    monkeypatch.setattr(hidden, '_LEAST', 1e9)
    assert doc.find_detail(448, 500) is None and len(areas) == COUNT
    # what is too far apart is read in parts
    doc = _document(results[0], scene[0], codes)
    doc.photo_areas._side = 600
    doc.hidden_detail.prepare(doc, 1, [(0, 0), (0, 1)])
    assert doc.hidden_detail.ready(1, [(0, 0), (0, 1)])


def test_a_stroke_that_adds_nothing_says_so(window, monkeypatch):
    from locales import trans
    monkeypatch.setattr(window.doc, 'find_detail', lambda *_: (10, hidden.RECOVERED))
    assert window.begin_stroke(700, 100)
    window.end_stroke()
    _idle(window)
    assert window.doc.undo_usage()[0] == 0
    assert window._notice == trans.t('retouch_detail_none') + ' ' + trans.t('retouch_detail_none_hint')


def test_only_some_blocks_are_kept(scene, codes, results, monkeypatch):  # noqa: F811
    doc = _document(results[0], scene[0], codes)
    monkeypatch.setattr(hidden, '_KEPT_BLOCKS', 2)
    for block in ((0, 0), (0, 1), (1, 0)):
        doc.hidden_detail.prepare(doc, 1, [block])
    assert list(doc.hidden_detail._blocks) == [(0, 1), (1, 0)]
    assert not doc.hidden_detail.ready(2, [(1, 0)]) and doc.hidden_detail.ready(1, [(1, 0)])


def test_the_whole_picture_keeps_to_the_memory_that_is_left(scene, codes, results, monkeypatch):  # noqa: F811
    from fusion_methods._openfocus_recover import DetailRecovery
    from fusion_methods._openfocus_recover_photos import needs
    from utils import _retouch_hidden
    limits = []
    monkeypatch.setattr(DetailRecovery, 'apply', lambda self, *_: limits.append((self._workers, self.readers, self.room)))
    monkeypatch.setattr('os.cpu_count', lambda: 24)
    needed = _retouch_hidden._working_bytes(_document(results[0], scene[0], codes))
    spare = 7 * needs((HEIGHT, WIDTH))[1] + 7 * (scene[0][0].nbytes + needs((HEIGHT, WIDTH))[2])
    for free in (0, needed, needed + spare + 2 * scene[0][0].nbytes, 1 << 40):
        monkeypatch.setattr(_retouch_hidden, '_free_memory', lambda left=free: left)
        assert _document(results[0], scene[0], codes).recover_everywhere() == 'empty'
    assert limits == [(1, 0, 0), (1, 0, 0), (8, 0, scene[0][0].nbytes), (8, 6, 8 << 30)]


@pytest.mark.parametrize('reverse', [False, True])
def test_the_whole_picture_gets_what_the_setting_adds(scene, codes, results, reverse):  # noqa: F811
    plain, recovered = results
    doc = _document(plain, scene[0], codes, reverse=reverse)
    shares = []
    assert doc.recover_everywhere(None, shares.append) == 'committed'
    assert shares == sorted(shares) and shares[-1] == 1
    assert shares[0] < .1 and max(np.diff(shares)) < .16            # it moves with every photo that is read
    difference = np.abs(doc.working.astype(int) - recovered)
    assert difference.mean() < .05 and np.percentile(difference, 99.9) <= 2
    assert doc.undo_usage()[0] == 1
    painted = doc.working.copy()
    if doc.recover_everywhere() == 'committed':                     # next to nothing is left to add
        assert np.abs(doc.working.astype(int) - painted).mean() < .02 and doc.undo()
    assert doc.undo_usage()[0] == 1
    np.testing.assert_array_equal(doc.working, painted)
    doc.set_tool('restore')                                         # what looks wrong can be taken out again
    assert doc.begin_stroke(448, 300)
    doc.end_stroke()
    np.testing.assert_array_equal(doc.working[295:305, 443:453], plain[295:305, 443:453])
    np.testing.assert_array_equal(doc.working[400:], painted[400:])
    while doc.undo():
        pass
    np.testing.assert_array_equal(doc.working, plain)


def test_the_whole_picture_after_a_stroke_adds_nothing_twice(scene, codes, results):  # noqa: F811
    plain, recovered = results
    doc = _document(plain, scene[0], codes)
    _paint(doc, *WAY)
    assert doc.recover_everywhere() == 'committed'
    assert np.abs(doc.working.astype(int) - recovered)[PAINTED].mean() < .5


def test_the_whole_picture_with_camera_linear_and_smaller_photos(scene, codes, results):  # noqa: F811
    from utils._linear_tones import LinearTones
    from utils.linear_dng import LinearDNGMetadata
    metadata = LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)), as_shot_neutral=(0.5, 1., 0.7))
    tones, seen = LinearTones(metadata), _document(results[0], scene[0], codes)

    def stored(picture):
        return np.rint(tones.stored(picture.astype(np.float32)) * 257).astype(np.uint16)

    linear = _document(stored(results[0]), [stored(photo) for photo in scene[0]], codes)
    object.__setattr__(linear.context, 'linear_dng_metadata', metadata)
    small = _document(results[0], scene[0], codes)
    small.frames = [dataclasses.replace(frame, image=frame.image[20:, 30:], offset_x=30, offset_y=20) for frame in small.frames]
    depth = small.context.rendered_depth                            # it belongs to the photos
    object.__setattr__(small.context, 'rendered_depth', dataclasses.replace(
        depth, index=np.asarray(depth.index)[20:, 30:], valid_rect=(0, 0, WIDTH - 30, HEIGHT - 20)))
    for doc in (seen, linear, small):
        assert doc.recover_everywhere() == 'committed'
    band = np.s_[80:560, 330:470]
    assert np.abs(tones.shown(linear.working)[band] - seen.working[band]).mean() < 1
    np.testing.assert_allclose(small.working[band].astype(int), seen.working[band], atol=4)


def test_canceling_the_whole_picture_changes_nothing(scene, codes, results):  # noqa: F811
    doc, asked = _document(results[0], scene[0], codes), []

    def cancelled():
        asked.append(1)
        return len(asked) > 20

    assert doc.recover_everywhere(cancelled) == 'cancelled' and doc.recover_everywhere(lambda: True) == 'cancelled'
    np.testing.assert_array_equal(doc.working, results[0])
    assert not doc.undo_usage()[0]
    other = _document(results[0], scene[0], codes, algorithm='openfocus_c')
    assert other.recover_everywhere() == 'unsupported'


def test_a_saved_session_keeps_the_whole_picture_step(scene, codes, results, tmp_path):  # noqa: F811
    first, second = (_document(results[0], scene[0], codes) for _ in range(2))
    for doc in (first, second):
        doc.initialize_checkpoint()
    assert first.recover_everywhere() == 'committed'
    first.save_checkpoint(tmp_path / 'whole.ofretouch')
    second.load_checkpoint(tmp_path / 'whole.ofretouch')
    np.testing.assert_array_equal(first.working, second.working)
    assert second._operations == [{'type': 'recover_detail', 'strength': 100}]


@pytest.mark.parametrize('how', ['whole', 'stroke', 'one photo'])
def test_a_session_is_restored_without_the_depth(scene, codes, results, tmp_path, how):  # noqa: F811
    """The command line has only the photos and the result, so it cannot work the detail out again."""
    doc = _document(results[0], scene[0], codes)
    bare = RetouchDocument(results[0], build_render_context(list(scene[0]), results[0], algorithm='replay'))
    for document in (doc, bare):
        document.initialize_checkpoint()
    if how == 'whole':
        assert doc.recover_everywhere() == 'committed'
    elif how == 'stroke':
        assert _paint(doc, *WAY) == hidden.RECOVERED
    else:
        doc.set_frame(10)
        assert doc.begin_stroke(448, 300)
        assert doc.end_stroke() == 'committed'
    doc.save_checkpoint(tmp_path / 'session.ofretouch')
    bare.load_checkpoint(tmp_path / 'session.ofretouch')
    assert (doc.working != results[0]).any()
    np.testing.assert_array_equal(bare.working, doc.working)


def test_the_near_end_is_found_after_the_photos_were_read(scene, codes, results, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr('core.focus_order.frames_near_last', lambda frames, cancelled=None: asked.append(list(frames)))
    for reverse in (False, True):
        doc = _document(results[0], scene[0], codes, reverse=reverse)
        doc.frames = [dataclasses.replace(frame, image=frame.image.copy()) for frame in doc.frames]     # as saving a session does
        assert doc.hidden_detail.near_last(doc) is reverse and doc.hidden_detail.near_last(doc) is reverse
        assert all(one is frame.image for one, frame in zip(asked[-1], doc.context.frames))
    assert len(asked) == 2


@pytest.mark.parametrize('by_color', [False, True])
def test_photos_of_uneven_brightness(scene, codes, by_color):  # noqa: F811
    """The merge matches the brightness of the photos, so their detail has to be matched the same way."""
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.image_utils import apply_exposure_gain
    change = np.float32([.5, .6, .8]) if by_color else np.float32(.6)
    photos = [photo if index < 6 else np.rint(photo * change).astype(np.uint8) for index, photo in enumerate(scene[0])]
    fusion = MultiFocusFusion('openfocus_b', use_gpu=False, exposure_match=True, exposure_match_rgb=by_color)
    gains = fusion._exposure_gains_for_source(photos, reference_index=0, normalize_uint16=True)
    even = [apply_exposure_gain(photo, gain) for photo, gain in zip(photos, gains)]
    plain, recovered = _rendered(even, codes), _rendered(even, codes, recover_detail=True)
    options = {'exposure_match': True, 'exposure_reference_index': 0, 'exposure_match_rgb': by_color}
    doc = _document(plain, photos, codes, options=options)
    assert doc.recover_everywhere() == 'committed'
    assert np.abs(doc.working.astype(int) - recovered).mean() < .05
    assert np.abs(recovered.astype(int) - plain)[BAND].mean() > 1
    stroke = _document(plain, photos, codes, options=options)
    assert _paint(stroke, *WAY) == hidden.RECOVERED
    assert np.abs(stroke.working.astype(int) - recovered)[PAINTED].mean() < .5
    unmatched = _document(plain, photos, codes, options={'exposure_match': False})
    assert unmatched.photo_gains.matching is None and unmatched.photo_areas.matched(unmatched, 9, photos[9]) is photos[9]


@pytest.mark.parametrize('automatic', [True, False])
def test_a_smaller_photo_has_no_detail_at_its_edge(automatic):
    """Its edge is not detail, and nothing is known beyond it."""
    result = np.full((200, 260, 3), 80, np.uint8)
    doc = RetouchDocument(result, build_render_context([np.full_like(result, 220) for _ in range(5)], result, algorithm='openfocus_c'))
    doc.frames = [dataclasses.replace(frame, image=frame.image[:160, :120], offset_x=30, offset_y=20) for frame in doc.frames]
    doc.set_tool('detail')
    doc.set_brush(60, 1., 1.)
    doc.detail_step = hidden.CLEAREST if automatic else 0
    assert doc.begin_stroke(145, 100)
    doc.end_stroke()
    np.testing.assert_array_equal(doc.working, result)


def test_kept_areas_stay_within_their_memory(scene, codes, results):  # noqa: F811
    much, little = (_document(results[0], scene[0], codes) for _ in range(2))
    area, most = 640 * 700 * 3, []
    little.photo_areas._most, read_wide = 4 * area, little.photo_areas.read_wide

    def watched(*args, **options):
        part = read_wide(*args, **options)
        most.append(sum(kept[2].nbytes for kept in tuple(little.photo_areas._kept.values())))
        return part

    little.photo_areas.read_wide = watched
    for step in hidden.STEPS:
        for doc in (much, little):
            doc.hidden_detail.prepare(doc, step, [(0, 0), (0, 1)])
    assert 0 < max(most) <= 4 * area + 640 * 800 * 3 < sum(kept[2].nbytes for kept in much.photo_areas._kept.values())
    assert little.photo_areas._bytes == most[-1] <= 4 * area
    for block in ((0, 0), (0, 1)):
        for one, other in zip(much.hidden_detail._blocks[block].added, little.hidden_detail._blocks[block].added):
            np.testing.assert_array_equal(one, other)


def test_a_search_that_was_given_up_leaves_nothing_behind(scene, codes, results, monkeypatch):  # noqa: F811
    doc, given_up = _document(results[0], scene[0], codes), []
    work = doc.hidden_detail._worked_out

    def finished_late(*args):
        block = work(*args)
        given_up.append(1)
        return block

    monkeypatch.setattr(doc.hidden_detail, '_worked_out', finished_late)
    with pytest.raises(InterruptedError):
        doc.hidden_detail.prepare(doc, 1, [(0, 0)], lambda: bool(given_up))
    assert given_up and not doc.hidden_detail._blocks


@pytest.mark.parametrize('kind', ['float', 'opaque'])
def test_results_in_other_formats(scene, codes, results, kind):  # noqa: F811
    plain, recovered = results
    if kind == 'float':
        plain, photos = plain.astype(np.float32), [photo.astype(np.float32) for photo in scene[0]]
    else:
        plain, *photos = (np.dstack([picture, np.full(picture.shape[:2], 255, np.uint8)]) for picture in (plain, *scene[0]))
    doc = _document(plain, photos, codes)
    assert doc.recover_everywhere() == 'committed' and doc.working.dtype == plain.dtype
    assert np.abs(doc.working[..., :3].astype(np.float32) - recovered).mean() < .1
    assert doc.undo()
    doc.set_frame(10)
    assert doc.begin_stroke(448, 300)
    assert doc.end_stroke() == 'committed'
    if kind == 'opaque':
        assert (doc.working[..., 3] == 255).all()


def test_the_whole_picture_stops_at_the_record_limit(scene, codes, results):  # noqa: F811
    doc = _document(results[0], scene[0], codes)
    doc._cursor = 100000
    assert doc.recover_everywhere() == 'record_limit' == doc.last_status
    np.testing.assert_array_equal(doc.working, results[0])


def test_a_reopened_project_can_still_recover_detail(scene, codes, results, tmp_path):  # noqa: F811
    from controllers.output_manager import OutputRecord
    from utils import project_file, retouch_project
    options = {'exposure_match': True, 'exposure_reference_index': COUNT - 1, 'exposure_match_rgb': False}
    doc = _document(results[0], scene[0], codes, reverse=True, options=options)
    path = tmp_path / 'detail.ofproj'
    for _ in range(2):                  # the second time, the files of the first are taken away
        retouch_project.save_retouch_project(doc, OutputRecord.create(results[0], 'stack.png', context=doc.context), path)
    ok, error, state = project_file.validate_project(path, allow_retouch=True)
    assert ok, error
    assert len(state['optional_sidecars']) == 1 and not set(state['optional_sidecars']) & set(state['owned_sidecars'])
    names = [file.relative_to(f'{path}.sources').as_posix() for file in (tmp_path / 'detail.ofproj.sources').rglob('*.bin')]
    assert sorted(name for name in names if 'depth' in name) == state['optional_sidecars']
    reopened, context, _label = retouch_project.load_retouch_project(path, state)
    assert context.rendered_depth.reverse_order and reopened.hidden_detail.near_last(reopened)
    assert reopened.photo_gains.matching == doc.photo_gains.matching == (COUNT - 1, False)
    for document in (doc, reopened):
        assert document.recover_everywhere() == 'committed'
    np.testing.assert_array_equal(reopened.working, doc.working)
    # a version that does not know the depth leaves it out
    older = {key: value for key, value in state.items() if key != 'optional_sidecars'}
    older['retouch_session'] = {key: value for key, value in state['retouch_session'].items() if key not in ('depth', 'brightness_match')}
    retouch_project.validate_retouch_project_state(path, older)
    state['retouch_session']['depth']['valid_rect'][2] += 1
    with pytest.raises(ValueError, match='depth'):
        retouch_project.validate_retouch_project_state(path, state)


@pytest.fixture
def window(qapp, scene, codes, results):  # noqa: F811
    from controllers.output_manager import OutputRecord
    from PyQt6 import sip
    from tests.test_retouch import _close_dlg, _dialog
    context = _document(results[0], scene[0], codes).context
    dialog, _published = _dialog(qapp, record=OutputRecord.create(results[0], 'demo.png', context=context))
    dialog._set_tool('detail')
    dialog.num_diameter.setValue(40)
    dialog._on_brush_changed()
    yield dialog
    if not sip.isdeleted(dialog):
        _close_dlg(dialog)
    qapp.processEvents()


def _idle(window):
    from tests.test_retouch import _wait_until
    _wait_until(lambda: window._waiting_stroke is None and window._detail_worker is None, 'The stroke still waits')


def test_a_stroke_waits_where_its_detail_is_not_ready(window, scene, codes, results):  # noqa: F811
    from locales import trans
    assert window.begin_stroke(*WAY[0])
    _idle(window)
    assert window.doc.stroke_active and window._notice.startswith(trans.t('retouch_detail_found').split('{')[0])
    for point in WAY[1:]:
        window.stroke_to(*point)
    assert window._waiting_stroke is not None and window._waiting_stroke.begun
    window.end_stroke()
    assert window.doc.stroke_active                                 # until the rest is painted
    _idle(window)
    assert not window.doc.stroke_active and window.doc.undo_usage()[0] == 1
    assert window._notice.startswith(trans.t('retouch_detail_found').split('{')[0])
    direct = _document(results[0], scene[0], codes)
    direct.set_brush(40, window.doc.hardness, 1.)
    _paint(direct, *WAY)
    np.testing.assert_array_equal(window.doc.working, direct.working)


@pytest.mark.parametrize('how, kept', [('escape', False), ('undo', False), ('tool', True), ('close', None)])
def test_dropping_a_stroke_that_waits_for_its_next_part(window, results, monkeypatch, how, kept):
    from tests.test_retouch import _close_dlg
    assert window.begin_stroke(*WAY[0])
    _idle(window)
    window.stroke_to(*WAY[1])
    painted = window.doc.working.copy()
    monkeypatch.setattr(window.doc.hidden_detail, 'prepare', lambda *_: pytest.importorskip('time').sleep(.3))
    window.stroke_to(*WAY[2])
    assert window._waiting_stroke is not None
    doc = window.doc
    {'escape': window._cancel_stroke, 'undo': window._undo, 'tool': lambda: window._set_tool('restore'),
     'close': lambda: _close_dlg(window)}[how]()
    assert window._waiting_stroke is None and window._detail_worker is None
    if kept is not None:
        assert not doc.stroke_active and doc.undo_usage()[0] == int(kept)
        np.testing.assert_array_equal(doc.working, painted if kept else results[0])


def test_closing_keeps_what_was_painted_of_a_waiting_stroke(window, results, monkeypatch):
    """It was dropped without a question when nothing else had been changed."""
    asked = []
    assert window.begin_stroke(*WAY[0])
    _idle(window)
    window.stroke_to(*WAY[1])
    painted = window.doc.working.copy()
    monkeypatch.setattr(window.doc.hidden_detail, 'prepare', lambda *_: pytest.importorskip('time').sleep(.3))
    window.stroke_to(*WAY[2])
    assert window._waiting_stroke is not None and not window.doc.is_dirty
    with monkeypatch.context() as patch:
        patch.setattr(window, '_ask_to_close', lambda: asked.append(window.doc.undo_usage()[0]))
        window.close()
    assert asked == [1] and not window._closing and window._waiting_stroke is None
    np.testing.assert_array_equal(window.doc.working, painted)


def test_the_selected_photo_alone_after_an_automatic_stroke(window):
    assert window.begin_stroke(*WAY[0])
    window.end_stroke()
    _idle(window)
    assert window.doc.detail_step == hidden.RECOVERED
    window.chk_detail_auto.setChecked(False)
    window._select_frame(10)
    assert window.begin_stroke(448, 400)
    window.end_stroke()
    _idle(window)
    assert window.doc.detail_step == 0 and window.doc.frame_index == 10


def test_the_detail_brush_has_a_hardness_of_its_own(window):
    assert window.num_hardness.value() == 85 == round(100 * window.doc.hardness)
    window.num_hardness.setValue(70)
    window._on_brush_changed()
    window._set_tool('restore')
    assert window.num_hardness.value() == 40 == round(100 * window.doc.hardness)
    window._set_tool('source')
    assert window.num_hardness.value() == 40
    window._set_tool('detail')
    assert window.num_hardness.value() == 70 == round(100 * window.doc.hardness)


def test_the_button_recovers_the_whole_picture(window, results):
    from locales import trans
    assert window.btn_detail_all.isEnabled()
    window.btn_detail_all.click()
    assert np.abs(window.doc.working.astype(int) - results[1]).mean() < .05
    share = window.doc.hidden_detail.changed_share
    changed = (np.abs(results[1].astype(int) - results[0]).max(2) > 2).mean()
    assert changed / 3 < share < 3 * changed
    assert window._notice == trans.t('retouch_detail_all_done').format(share=f'{100 * share:.2g}') and window.btn_undo.isEnabled()
    assert window._checkpoint_dialog is None
    window._undo()
    np.testing.assert_array_equal(window.doc.working, results[0])


@pytest.mark.parametrize('status', ['empty', 'oversize', 'error'])
def test_the_button_says_why_nothing_was_added(window, monkeypatch, status):
    from dialogs import _retouch_detail
    from locales import trans
    shown = []
    for name in ('critical', 'warning'):
        monkeypatch.setattr(_retouch_detail.QMessageBox, name, lambda *args: shown.append(args[-1]))

    def result(*_):
        if status == 'error':
            raise ValueError('photo is gone')
        return status

    monkeypatch.setattr(window.doc, 'recover_everywhere', result)
    window.btn_detail_all.click()
    expected = {'empty': [], 'oversize': [trans.t('retouch_stroke_too_large')], 'error': ['photo is gone']}
    assert shown == expected[status] and window.btn_detail_all.isEnabled()
    if status == 'empty':
        assert window._notice.startswith(trans.t('retouch_detail_none'))


def test_the_button_needs_a_result_of_openfocus_b(qapp, scene, codes, results):  # noqa: F811
    from controllers.output_manager import OutputRecord
    from tests.test_retouch import _close_dlg, _dialog
    context = _document(results[0], scene[0], codes, algorithm='openfocus_c').context
    dialog, _published = _dialog(qapp, record=OutputRecord.create(results[0], 'demo.png', context=context))
    dialog._set_tool('detail')
    assert not dialog.btn_detail_all.isEnabled()
    _close_dlg(dialog)


def test_changes_are_tinted_where_retouching_changed_the_result(window, results):
    plain = window._result_display.copy()
    window.chk_changes.setChecked(True)
    np.testing.assert_array_equal(window._result_display, plain)        # nothing changed yet
    window.btn_detail_all.click()
    tinted, working = window._result_display.astype(int), window.doc.working
    assert not np.shares_memory(window._result_display, working)
    moved = np.abs(tinted - working).max(2)
    assert (moved[BAND] > 20).mean() > .5 and moved[:, 370:430].max() == 0 and moved[:, :250].max() == 0
    window._undo()
    np.testing.assert_array_equal(window._result_display, plain)
    window._redo()
    np.testing.assert_array_equal(window._result_display, tinted)
    window.chk_changes.setChecked(False)
    np.testing.assert_array_equal(window._result_display, working)
    np.testing.assert_array_equal(working, window.doc.working)


def test_the_tint_follows_a_stroke(window, results):
    window.chk_changes.setChecked(True)
    assert window.begin_stroke(*WAY[0])
    _idle(window)
    window.stroke_to(448, 200)
    during = window._result_display.copy()
    window.end_stroke()
    window._refresh_result_display()
    assert (np.abs(during.astype(int) - window.doc.working).max(2)[100:200, 444:452] > 20).mean() > .5
    np.testing.assert_allclose(during.astype(int), window._result_display, atol=1)


def test_the_progress_bar_moves_before_the_first_photo_is_read(window, monkeypatch):
    from dialogs import _retouch_detail
    bars, dialog = [], _retouch_detail._RetouchProgressDialog

    class Dialog(dialog):
        def start(self):
            bars.append((self.progress_bar.minimum(), self.progress_bar.maximum()))
            result = super().start()
            bars.append((self.progress_bar.maximum(), self.progress_bar.value()))
            return result

    monkeypatch.setattr(_retouch_detail, '_RetouchProgressDialog', Dialog)
    monkeypatch.setattr('dialogs.retouch._RetouchProgressDialog', Dialog)
    window.btn_detail_all.click()
    assert bars == [(0, 0), (100, 100)]


@pytest.mark.parametrize('whole', [False, True])
def test_places_that_alignment_left_empty_add_nothing(scene, codes, results, whole):  # noqa: F811
    photos = [photo.copy() for photo in scene[0]]
    for photo in photos[8:]:
        photo[:, 442:] = 0

    class Coverage:
        steps = ()

        @staticmethod
        def area(rows, columns):
            return np.broadcast_to(np.arange(columns.start, columns.stop) < 442, (rows.stop - rows.start, columns.stop - columns.start))

    doc = _document(results[0], photos, codes)
    doc.frames = [dataclasses.replace(frame, coverage=Coverage() if index >= 8 else None) for index, frame in enumerate(doc.frames)]
    if whole:
        doc.recover_everywhere()
        shown = doc.working
    else:
        doc.hidden_detail.prepare(doc, hidden.RECOVERED, [(0, 0), (0, 1)])
        shown = results[0].copy()
        shown[100:500, 400:500] = np.rint(hidden.HiddenSource(doc, hidden.RECOVERED, 100)[100:500, 400:500])
    assert np.abs(shown.astype(int) - results[0])[:, 442:].max() <= 1
