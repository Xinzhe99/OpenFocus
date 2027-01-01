"""The Detail Brush and the Recover Whole Picture button keep out the photos that masks kept out of a render."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from core.fusion_masks import MaskRegion, mask_regions, source_exclusions
from core.render_context import build_render_context
from tests.test_openfocus_recover import COUNT, FAR, HEIGHT, NEAR, WIDTH, scene  # noqa: F401
from utils import _retouch_hidden as hidden
from utils.retouch import RetouchDocument

WAY = (448, 100), (448, 300), (449, 560)        # down the blurry band beside the stem, over two blocks
ALONE, NEAR_HALF = tuple(index for index in range(COUNT) if index != 1), tuple(range(6, COUNT))


def _context(worker, photos, result, **options):
    """What a finished render hands to the retouch window."""
    from controllers._render_completion import _RenderCompletionMixin
    window = SimpleNamespace(image_filenames=[], current_fusion_method=lambda: worker.algorithm)
    context = {'algorithm': worker.algorithm, 'parameters': {}, **options}
    return build_render_context(photos, result, **_RenderCompletionMixin._render_context_kwargs(
        SimpleNamespace(worker=worker, window=window), context, False, False))


def _rendered(photos, excluded, *, recover=False, points=((.5, .0625), (.5, .9375)), algorithm='openfocus_b', **options):
    """A render in which a stroke down the picture leaves the photos ``excluded`` out. The depth is the same every time."""
    from fusion_methods import openfocus_bc
    from ui.workers import RenderWorker
    real = openfocus_bc._depth

    def depth(images, *args, **kwargs):
        last = len(images) - 1
        real(images, *args, **kwargs)
        photo = np.full((HEIGHT, WIDTH), min(FAR, last), np.uint16)
        photo[:, 344:456] = min(NEAR, last)
        return photo * np.uint16(65535 // last)

    radius = 58 if len(excluded) == COUNT - 1 else 90
    masks = {index: ((False, radius / WIDTH, radius / HEIGHT, points),) for index in excluded}
    parameters = {'recover_detail': True} if recover else {}
    worker = RenderWorker(photos, algorithm=algorithm, thread_count=2, use_gpu=False, exposure_match=False,
                          fusion_masks=masks, fusion_parameters=parameters, **options)
    finished, errors = [], []
    worker.finished_signal.connect(lambda *args: finished.append(args))
    worker.error_signal.connect(errors.append)
    with patch.object(openfocus_bc, '_depth', depth):
        worker.run()
    assert not errors and len(finished) == 1
    masked = np.zeros((HEIGHT, WIDTH), bool)
    for region in mask_regions(photos, masks):
        x, y, width, height = region.rect
        masked[y:y + height, x:x + width] |= region.pixels
    return worker, np.array(finished[0][1]), masked


@pytest.fixture(scope='module')
def renders(scene):  # noqa: F811
    return {excluded: _rendered(scene[0], excluded) for excluded in ((), ALONE, NEAR_HALF)}


def _document(renders, photos, excluded):
    worker, result, masked = renders[excluded]
    doc = RetouchDocument(result.copy(), _context(worker, list(photos), result))
    doc.set_tool('detail')
    doc.set_brush(40, 1., 1.)
    return doc, result, masked


def _paint(doc, *points):
    found = doc.find_detail(*points[0])
    if found is not None:
        doc.set_frame(found[0])
        doc.detail_step = found[1]
        assert doc.begin_stroke(*points[0])
        for point in points[1:]:
            doc.stroke_to(*point)
        doc.end_stroke()
    return found


def _levels(one, other):
    return np.abs(np.asarray(one, int) - np.asarray(other, int)).max(axis=2)


def test_the_whole_picture_keeps_to_the_photos_of_each_place(scene, renders):  # noqa: F811
    plain, result, _masked = _document(renders, scene[0], ())
    assert plain.recover_everywhere() == 'committed'
    doc, before, masked = _document(renders, scene[0], ALONE)
    assert doc.recover_everywhere() in ('committed', 'empty')
    assert masked.sum() > 60_000 and _levels(plain.working, result)[masked].max() > 20
    np.testing.assert_array_equal(doc.working[masked], before[masked])      # one photo is left there, and it is shown


def test_the_whole_picture_adds_what_the_render_setting_adds_under_masks(scene, renders):  # noqa: F811
    doc, before, masked = _document(renders, scene[0], NEAR_HALF)
    assert doc.recover_everywhere() == 'committed'
    _worker, wanted, _masked = _rendered(scene[0], NEAR_HALF, recover=True)
    near = masked[:, 442:456]
    assert _levels(wanted, before)[:, 442:456][near].mean() > .5
    assert _levels(doc.working, wanted)[:, 442:456][near].mean() < .25 * _levels(wanted, before)[:, 442:456][near].mean()


@pytest.mark.parametrize('how', ['whole', 'stroke', 'again'])
def test_photos_that_were_left_out_have_no_part_in_it(scene, renders, how):  # noqa: F811
    """Detail of other photos under the mask, whatever they show, changes nothing there."""
    rng, pictures = np.random.default_rng(3), []
    for other in (False, True):
        doc, before, masked = _document(renders, [
            rng.integers(0, 255, photo.shape, np.uint8) if other and index in NEAR_HALF else photo
            for index, photo in enumerate(scene[0])], NEAR_HALF)
        if how == 'whole':
            doc.recover_everywhere()
        for _ in range(('whole', 'stroke', 'again').index(how)):
            found = _paint(doc, *WAY)
            assert found is None or found[0] not in NEAR_HALF
        pictures.append(doc.working[masked])
    np.testing.assert_array_equal(*pictures)
    assert (pictures[0] != before[masked]).any()


def test_a_cancelled_second_step_leaves_the_first_one_usable(scene, renders, monkeypatch):  # noqa: F811
    from dataclasses import replace
    from core.fusion_masks import SourceExclusions
    labels, pictures, block = np.ones((HEIGHT, WIDTH), np.uint8), [], (0, 0)
    labels[:, 448:] = 2         # two groups of photos are left out of the same block
    for stopped in (False, True):
        doc, _before, _masked = _document(renders, scene[0], ())
        doc.context = replace(doc.context, source_exclusions=SourceExclusions(labels, (NEAR_HALF, (COUNT - 1,))))
        detail = doc.hidden_detail
        detail.prepare(doc, hidden.RECOVERED, [block])
        if stopped:
            work, calls = detail._worked_out, []

            def stop_at_the_last(*args):
                calls.append(args)
                if len(calls) == 3:
                    raise InterruptedError
                return work(*args)

            with monkeypatch.context() as patched:
                patched.setattr(detail, '_worked_out', stop_at_the_last)
                with pytest.raises(InterruptedError):
                    detail.prepare(doc, hidden.CLEAREST, [block])
        detail.prepare(doc, hidden.CLEAREST, [block])
        pictures.append(detail._blocks[block].added[-1])
    np.testing.assert_array_equal(*pictures)


def _strips(renders, photos):
    """Masks as of aligned photos: beside the stroke lie narrow strips from which fewer photos were left out."""
    from dataclasses import replace
    from core.fusion_masks import SourceExclusions
    labels = np.zeros((HEIGHT, WIDTH), np.uint8)
    labels[:, 440:500] = 1
    labels[:, 436:440], labels[100:300, 500:503] = 2, 3
    doc, _result, _masked = _document(renders, photos, ())
    doc.context = replace(doc.context, source_exclusions=SourceExclusions(labels, (NEAR_HALF, NEAR_HALF[1:], NEAR_HALF[:-1])))
    return doc, labels


def test_only_the_places_of_a_mask_are_worked_out_again(scene, renders, monkeypatch):  # noqa: F811
    """A narrow strip takes little work, and gets what working out its whole block gives it."""
    found, sizes = [], []
    for whole in (False, True):
        doc, labels = _strips(renders, scene[0])
        detail, work = doc.hidden_detail, doc.hidden_detail._worked_out

        def worked_out(document, step, row, column, cancelled, progress, together, block=None, allowed=None, only=None):
            if only is None:
                return work(document, step, row, column, cancelled, progress, together, block, allowed)
            if not whole:
                made = work(document, step, row, column, cancelled, progress, together, block, allowed, only)
                sizes.append(made.added[0].shape[:2])
                return made
            made = work(document, step, row, column, cancelled, progress, together, None, allowed)
            inside = hidden._moved(only, -made.top, -made.left)
            return hidden._Block(only[0].start, only[1].start, [part[inside] for part in made.added])

        monkeypatch.setattr(detail, '_worked_out', worked_out)
        detail.prepare(doc, hidden.CLEAREST, [(0, 0)])
        block = detail._blocks[(0, 0)]
        found.append([part[labels[block.top:, block.left:][:part.shape[0], :part.shape[1]] > 0] for part in block.added])
    assert sorted(size[1] for size in sizes) == [3, 4, 60]
    for narrow, wide in zip(*found):
        assert np.abs(wide).max() > 1 and np.abs(narrow - wide).max() < .1


def test_little_is_kept_for_masks_and_its_loss_changes_nothing(scene, renders, monkeypatch):  # noqa: F811
    pictures = []
    for most in (1 << 30, 0):
        monkeypatch.setattr(hidden, '_KEPT_MASKED', most)
        doc, _labels = _strips(renders, scene[0])
        detail, block = doc.hidden_detail, (0, 0)
        detail.prepare(doc, hidden.RECOVERED, [block])
        assert (detail._blocks[block].masked_bytes() > 0) == bool(most)
        detail.prepare(doc, hidden.CLEAREST, [block])
        assert not detail._blocks[block].masked
        pictures.append(detail._blocks[block].added)
    for kept, again in zip(*pictures):
        np.testing.assert_array_equal(kept, again)


@pytest.mark.parametrize('algorithm', ['openfocus_b', 'openfocus_c'])
def test_a_stroke_finds_nothing_where_one_photo_is_left(scene, algorithm):  # noqa: F811
    worker, result, masked = _rendered(scene[0], ALONE, algorithm=algorithm)
    doc = RetouchDocument(result.copy(), _context(worker, scene[0], result))
    doc.set_tool('detail')
    doc.set_brush(30, 1., 1.)
    for step in hidden.STEPS:
        doc.hidden_detail.prepare(doc, step, [(0, 0), (1, 0)])
        for block in doc.hidden_detail._blocks.values():
            area = masked[block.top:, block.left:][:block.added[-1].shape[0], :block.added[-1].shape[1]]
            assert area.any() and not block.added[-1][area].any()
    _paint(doc, *WAY)
    np.testing.assert_array_equal(doc.working[masked], result[masked])


def test_a_picture_without_masks_is_recovered_as_before(scene, renders, monkeypatch):  # noqa: F811
    from core.fusion_masks import SourceExclusions
    doc, _result, _masked = _document(renders, scene[0], ())
    assert doc.context.source_exclusions is None
    empty, _result, _masked = _document(renders, scene[0], ())
    object.__setattr__(empty.context, 'source_exclusions', SourceExclusions(np.zeros((HEIGHT, WIDTH), np.uint8), (ALONE,)))
    for each in (doc, empty):
        assert each.recover_everywhere() == 'committed'
    np.testing.assert_array_equal(doc.working, empty.working)


@pytest.mark.parametrize('excluded', [ALONE, NEAR_HALF])
def test_a_reopened_project_still_knows_the_masks(scene, renders, tmp_path, excluded):  # noqa: F811
    from controllers.output_manager import OutputRecord
    from utils import project_file, retouch_project
    doc, before, masked = _document(renders, scene[0], excluded)
    path = tmp_path / 'masks.ofproj'
    retouch_project.save_retouch_project(doc, OutputRecord.create(before, 'stack.png', context=doc.context), path)
    ok, error, state = project_file.validate_project(path, allow_retouch=True)
    assert ok, error
    assert sorted(name.split('/')[1] for name in state['optional_sidecars']) == ['depth.bin', 'exclusions.bin']
    reopened, _context_, _label = retouch_project.load_retouch_project(path, state)
    for document in (doc, reopened):
        document.recover_everywhere()
    np.testing.assert_array_equal(reopened.working, doc.working)
    if excluded == ALONE:
        np.testing.assert_array_equal(reopened.working[masked], before[masked])
    for sets in ([], [[]], [[COUNT]], [[2, 1]], [['1']], None):
        state['retouch_session']['exclusions']['sets'] = sets
        with pytest.raises(ValueError, match='exclusions'):
            retouch_project.validate_retouch_project_state(path, state)


@pytest.mark.parametrize('excluded', [ALONE, NEAR_HALF])
def test_the_window_keeps_to_the_masks(qapp, scene, renders, excluded):  # noqa: F811
    from controllers.output_manager import OutputRecord
    from tests.test_retouch import _close_dlg, _dialog, _wait_until
    worker, result, masked = renders[excluded]
    record = OutputRecord.create(result, 'demo.png', context=_context(worker, scene[0], result))
    window, _published = _dialog(qapp, record=record)
    try:
        window._set_tool('detail')
        window.num_diameter.setValue(40)
        window._on_brush_changed()
        assert window.btn_detail_all.isEnabled()
        window.btn_detail_all.click()
        changed = (window.doc.working != result).any(axis=2) & masked
        assert changed.any() == (excluded == NEAR_HALF)
        window._undo()
        np.testing.assert_array_equal(window.doc.working, result)
        assert window.begin_stroke(*WAY[0])
        for point in WAY[1:]:
            window.stroke_to(*point)
        window.end_stroke()
        _wait_until(lambda: window._waiting_stroke is None and window._detail_worker is None, 'The stroke still waits')
        changed = (window.doc.working != result).any(axis=2) & masked
        assert changed.any() == (excluded == NEAR_HALF)
        assert excluded == ALONE or window.doc.frame_index not in excluded
    finally:
        _close_dlg(window)


def test_exclusions_follow_the_part_of_the_picture_that_is_kept():
    pixels = np.ones((4, 6), bool)
    pixels[0, 0] = False
    regions = (MaskRegion((2, 3, 6, 4), (0, 2), pixels), MaskRegion((10, 0, 2, 2), (1,), np.ones((2, 2), bool)))
    whole = source_exclusions(regions, (12, 14))
    wanted = np.zeros((12, 14), int)
    wanted[3:7, 2:8] = pixels
    wanted[:2, 10:12] = 2
    np.testing.assert_array_equal(whole.labels, wanted)
    for left, top, width, height in ((4, 2, 5, 3), (0, 0, 3, 4), (11, 1, 3, 11)):
        part = source_exclusions(regions, (height, width), left, top)
        np.testing.assert_array_equal(part.labels, wanted[top:top + height, left:left + width])
    beside = source_exclusions(regions, (16, 20), -3, -2)                   # with transparent borders around it
    np.testing.assert_array_equal(beside.labels[2:14, 3:17], wanted)
    assert beside.labels.sum() == wanted.sum()
    (photos, where), = whole.within(slice(-2, 6), slice(-1, 5))             # an area may reach past the edges
    assert photos == (0, 2) and where.shape == (8, 6)
    np.testing.assert_array_equal(where[2:, 1:], wanted[:6, :5] == 1)
    assert whole.within(slice(20, 30), slice(0, 5)) == [] and source_exclusions((), (4, 4)) is None


def test_a_render_in_a_process_and_a_comparison_tell_the_exclusions(qapp, scene):  # noqa: F811
    from tests.test_render_process import _start, _wait
    from ui.compare_worker import PreviewWorker
    from ui.workers.render_process import RenderProcessWorker
    photos = [photo[:160, 320:520] for photo in scene[0][:4]]
    masks = {2: ((False, .2, .2, ((.5, .5),)),)}
    worker = RenderProcessWorker(photos, algorithm='openfocus_b', use_gpu=False, thread_count=1, exposure_match=False, fusion_masks=masks)
    finished, errors = _start(worker)
    _wait(worker, qapp)
    assert len(finished) == 1 and not errors
    compared = PreviewWorker(photos, ['openfocus_b'], {}, {'use_gpu': False, 'thread_count': 1, 'exposure_match': False,
                                                            'fusion_masks': masks}, None, roi_only=False)
    compared.run()
    expected = source_exclusions(mask_regions(photos, masks), (160, 200))
    for found in (worker.source_exclusions, compared.source_exclusions['openfocus_b']):
        assert found.sets == ((2,),)
        np.testing.assert_array_equal(found.labels, expected.labels)
