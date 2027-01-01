"""Copies of aligned photos with the hot pixels repaired before the alignment, for OpenFocus B's edge detail."""
from dataclasses import replace

import cv2
import numpy as np
import pytest
import tifffile

from core import frame_resolution_cache
from core._registration_perspective import _DescriptorSource
from core.frame_transport import FrameDecoder, FrameEncoder
from core.multi_focus_fusion import MultiFocusFusion
from core.openfocus_alignment import apply_alignment_region
from core.raw_develop import RawDevelopSettings, override_raw_develop_settings
from core.registration import ImageRegistration
from core.source_frames import (
    PreparedFrame, crop_frame, materialize_for_repeated_access, process_frame, resolve_frame, scan_source, transform_frame,
)
from core.stack_align_crop import align_and_crop_stack
from fusion_methods import openfocus_bc
from tests.test_fixed_marks import HEIGHT, SPOTS, WIDTH, _stack
from utils import sensor_cleanup
from utils._repaired_photos import repaired_photos
from utils.fixed_marks import find_fixed_marks, is_sensor_repair
from utils.sensor_cleanup import repair_persistent_defects

COUNT = 7


@pytest.fixture(params=['png', 'tif'])
def photos(request, tmp_path):
    """Photos on disk of a scene that moves, with three marks that keep their place on the sensor."""
    frames = []
    for index, photo in enumerate(_stack(COUNT, step=4)):
        path = str(tmp_path / f'{index}.{request.param}')
        if request.param == 'png':
            assert cv2.imwrite(path, photo)
        else:
            tifffile.imwrite(path, photo[..., ::-1], photometric='rgb')
        frames.append(scan_source(path)[0])
    return frames


def _aligned(photos, method):
    return ImageRegistration(method, defer_warps=True).process(list(photos), thread_count=1)


def _pixels(frames):
    return [np.array(resolve_frame(frame)) for frame in frames]


@pytest.mark.parametrize('method', ['openfocus', 'homography'])
def test_the_repair_comes_before_the_same_alignment(photos, method):
    aligned = _aligned(photos, method)
    before, result = _pixels(aligned), _pixels(repaired_photos(aligned))
    sites = find_fixed_marks(photos)
    marked = np.zeros((HEIGHT, WIDTH), np.uint8)
    marked.ravel()[sites] = 1
    for frame, old, new, photo in zip(aligned, before, result, photos):
        assert new.shape == old.shape
        changed = np.abs(new.astype(int) - old).max(axis=2)
        assert (changed > 20).sum() >= 2 * len(SPOTS)               # the marks are gone, wherever they were moved to
        assert (changed > 0).mean() < 3 * marked.mean()             # and nothing else has changed
    np.testing.assert_array_equal(_pixels(aligned)[3], before[3])   # the photos themselves stay as they are


def test_copies_in_scratch_files_lead_back_to_their_photos(photos):
    aligned = _aligned(photos, 'openfocus')
    stored = materialize_for_repeated_access(aligned)
    for old, new in zip(_pixels(repaired_photos(aligned)), _pixels(repaired_photos(stored))):
        np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize('method', ['openfocus', 'homography'])
def test_a_second_render_from_prepared_photos_is_the_same(photos, method):
    """The render process hands the prepared photos back, and the next render uses them."""
    aligned = _aligned(photos, method)

    def render(prepared=None):
        fusion = MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=True, tile_threshold=100, tile_block_size=128,
                                  tile_overlap=16)
        fusion.retain_preparation, fusion.prepared_cache = True, prepared
        with frame_resolution_cache.render_scope(aligned):
            return np.array(fusion.fuse(list(aligned), thread_count=1)), fusion.prepared_cache
    first, prepared = render()
    with FrameEncoder() as encoder:
        prepared = FrameDecoder().decode(encoder.encode(prepared))
        assert all(isinstance(frame, PreparedFrame) for frame in prepared.frames)
        assert repaired_photos(prepared.frames) is not prepared.frames
        np.testing.assert_array_equal(render(prepared)[0], first)


def test_photos_are_returned_as_they_are_without_a_reason_to_repair(photos, monkeypatch):
    aligned = _aligned(photos, 'openfocus')
    arrays = _pixels(aligned)
    assert repaired_photos(arrays) is arrays                                    # nothing says where a mark was
    done = _aligned(repair_persistent_defects(photos), 'openfocus')
    assert repaired_photos(done) is done
    from core import resource_policy
    from utils import sensor_cleanup

    def refuse(*_args, **_options):
        raise resource_policy.ResourceLimitError('full')
    monkeypatch.setattr(sensor_cleanup, 'repair_persistent_defects', refuse)
    assert repaired_photos(aligned) is aligned
    monkeypatch.setattr(sensor_cleanup, 'repair_persistent_defects', lambda frames, _cancel: frames)
    assert repaired_photos(aligned) is aligned


def test_a_changed_file_is_still_noticed(photos):
    result = repaired_photos(_aligned(photos, 'openfocus'))
    with open(photos[2].path, 'ab') as stream:
        stream.write(b'more')
    with pytest.raises((OSError, ValueError)):
        resolve_frame(result[2])


@pytest.mark.parametrize('turned', [False, True])
def test_align_and_crop_takes_repaired_photos(photos, turned):
    photos = [transform_frame(photo, 'flip', code=1) for photo in photos] if turned else photos
    aligned = align_and_crop_stack(photos, defer_warps=True)
    assert {frame.processor.func for frame in aligned} == {apply_alignment_region}
    result = repaired_photos(aligned)
    assert result is not aligned
    for frame, fixed, clean in zip(aligned, result, repair_persistent_defects(photos)):
        left, top = (frame.processor.keywords[key] for key in ('x', 'y'))
        wanted = apply_alignment_region(resolve_frame(clean), replace(frame.processor.keywords['transform'], source=_DescriptorSource(clean)),
                                        left, top, frame.shape[1], frame.shape[0], interpolation=frame.processor.keywords['interpolation'],
                                        canvas_shape=frame.processor.keywords['canvas_shape'])
        np.testing.assert_array_equal(resolve_frame(fixed), wanted)
        np.testing.assert_array_equal(resolve_frame(crop_frame(fixed, 5, 3, 40, 30)), wanted[3:33, 5:45])
        assert (resolve_frame(frame) != wanted).any()
    assert MultiFocusFusion('openfocus_b', use_gpu=False, fusion_parameters={'edge_detail': True}).fuse(aligned).shape == aligned[0].shape


def test_edge_detail_draws_no_rows_of_hot_pixels(photos):
    aligned = _aligned(photos, 'openfocus')
    first = np.zeros(aligned[0].shape[:2], np.uint16)       # B shows one photo everywhere, as in a smooth background
    plain, result = (np.array(openfocus_bc.openfocus_b_impl(list(aligned), use_gpu=False, edge_detail=on, depth_override=first,
                                                            _depth_override_is_codes=True)).astype(int) for on in (False, True))
    moved = [np.abs(old.astype(int) - new).max(axis=2) for old, new in zip(_pixels(aligned), _pixels(repaired_photos(aligned)))]
    trail = np.max(moved, axis=0) > 12
    assert trail.any() and (result - plain).max(axis=2)[trail].max() < 8


def _is_repaired(frame):
    while hasattr(frame, 'processor'):
        if is_sensor_repair(frame.processor):
            return True
        frame = frame.source
    return False


@pytest.mark.parametrize('tiled', [False, True])
def test_only_the_second_merge_gets_repaired_photos(photos, tiled, monkeypatch):
    given = []
    merge = openfocus_bc.openfocus_c_impl

    def watched(frames, *args, **options):
        given.append(frames)
        return merge(frames, *args, **options)
    monkeypatch.setattr(openfocus_bc, 'openfocus_c_impl', watched)
    aligned = _aligned(photos, 'openfocus')
    output = np.zeros(aligned[0].shape, np.uint8)
    if tiled:
        openfocus_bc.finish_tiled(output, aligned, lambda _index, frame: process_frame(frame, np.copy), None, False)
    else:
        openfocus_bc._add_edge_detail(output, aligned, None, None, use_gpu=False)
    frames, = given
    assert all(map(_is_repaired, frames)) and not any(map(_is_repaired, aligned))


def test_the_gpu_warps_repaired_pixels_and_no_shortcut_reads_the_file(photos):
    from core._device_ingest_handoff import extract_frame_geometry_safe, raw_source_pixels
    from core.raw_proxy import unwrap_raw_proxy_source
    from fusion_methods._cpp_tiff_ring import _parse_frame_chain
    aligned = _aligned(photos, 'openfocus')
    for photo, frame, fixed, wanted in zip(photos, aligned, repaired_photos(aligned), repair_persistent_defects(photos)):
        before, after = extract_frame_geometry_safe(frame), extract_frame_geometry_safe(fixed)
        np.testing.assert_array_equal(after[1], before[1])
        assert after[2:] == before[2:]
        np.testing.assert_array_equal(raw_source_pixels(fixed), resolve_frame(wanted))
        assert (raw_source_pixels(fixed) != resolve_frame(photo)).any()
        assert _parse_frame_chain(fixed) is None and unwrap_raw_proxy_source(fixed) is None


@pytest.fixture
def searches(monkeypatch):
    """The number of photos in every search for defects."""
    counts, search = [], sensor_cleanup._find_persistent_defects

    def watched(frames, should_cancel):
        counts.append(len(frames))
        return search(frames, should_cancel)
    monkeypatch.setattr(sensor_cleanup, '_find_persistent_defects', watched)
    return counts


def _files(folder, spots=SPOTS):
    folder.mkdir()
    for index, photo in enumerate(_stack(COUNT, step=4, spots=spots)):
        assert cv2.imwrite(str(folder / f'{index}.png'), photo)
    return sorted(map(str, folder.iterdir()))


def _render(folder, paths, out, route, repair):
    """A render with OpenFocus B through one of the ways into the program."""
    tiles = {'tile_enabled': route == 'tiles', 'tile_threshold': 100, 'tile_block_size': 128, 'tile_overlap': 16}
    if route == 'command line':
        from core.cli import run_cli
        assert run_cli(['-i', *paths, '-m', 'openfocus_b', '-a', 'openfocus', '--cpu', '-o', str(out / 'result.png'),
                        *(['--auto-defect-repair'] if repair else [])]) == 0
    elif route == 'batch':
        from ui.workers import BatchWorker
        worker = BatchWorker([str(folder)], 'custom', str(out), {
            'format': 'png', 'fusion_method': 'openfocus_b', 'fusion_params': {}, 'alignment': 'openfocus',
            'auto_defect_repair': repair, 'runtime_settings': {'auto_defect_repair': repair}}, use_gpu=False)
        worker.run()
        assert len(worker.written_paths) == 1
    elif route == 'watch folder':
        from core.watch_folder import StackCandidate, WatchFolderConfig, _default_render_stack
        config = WatchFolderConfig(watch_dir=str(folder), output_dir=str(out), alignment_method='openfocus', use_gpu=False,
                                   fusion_method='openfocus_b', auto_defect_repair=repair)
        assert _default_render_stack(StackCandidate('one', 'one', str(folder), tuple(paths), 'one'), config, lambda: False)
    else:
        from ui.workers import RenderWorker
        worker = RenderWorker([scan_source(path)[0] for path in paths], algorithm='openfocus_b', alignment='openfocus',
                              auto_defect_repair=repair, use_gpu=False, **tiles)
        results, errors = [], []
        worker.finished_signal.connect(lambda *values: results.append(values))
        worker.error_signal.connect(errors.append)
        worker.run()
        assert not errors and len(results) == 1


@pytest.mark.parametrize('spots', [SPOTS, ()], ids=['hot pixels', 'clean'])
@pytest.mark.parametrize('route', ['whole', 'tiles', 'command line', 'batch', 'watch folder'])
def test_a_render_looks_for_defects_once(qapp, tmp_path, searches, route, spots):
    paths, out = _files(tmp_path / 'stack', spots), tmp_path / 'out'
    out.mkdir()
    for repair in (True, False):
        searches.clear()
        _render(tmp_path / 'stack', paths, out, route, repair)
        assert searches == [COUNT]


def test_a_search_that_found_nothing_goes_along_to_other_processes(tmp_path, searches):
    photos = [scan_source(path)[0] for path in _files(tmp_path / 'stack', ())]
    assert repair_persistent_defects(photos) is photos
    with FrameEncoder() as encoder:
        aligned = FrameDecoder().decode(encoder.encode(_aligned(photos, 'openfocus')))
        assert repaired_photos(aligned) is aligned
        assert repaired_photos(aligned[::-1]) == aligned[::-1]
    assert searches == [COUNT]


@pytest.mark.parametrize('count, again', [(9, False), (12, True), (17, False)])
def test_a_reversed_stack_is_searched_again_when_the_samples_differ(tmp_path, searches, count, again):
    photos = []
    for index, photo in enumerate(_stack(count, step=4, spots=())):
        path = tmp_path / f'{index:02}.png'
        assert cv2.imwrite(str(path), photo)
        photos.append(scan_source(str(path))[0])
    assert repair_persistent_defects(photos) is photos
    searches.clear()
    repaired_photos(photos[::-1])
    assert searches == ([count] if again else [])


def test_other_photos_are_searched_again(tmp_path, searches):
    paths = _files(tmp_path / 'stack', ())
    photos = [scan_source(path)[0] for path in paths]
    repair_persistent_defects(photos)

    def looks_again(frames):
        searches.clear()
        repaired_photos(frames)
        return searches == [len(frames)]
    others = [scan_source(path)[0] for path in _files(tmp_path / 'others')]
    repair_persistent_defects(others)
    assert looks_again(photos[:-1]) and looks_again([*photos[:-1], others[-1]]) and looks_again(others)
    assert looks_again([transform_frame(photo, 'flip', code=1) for photo in photos])
    repair_persistent_defects(photos)
    assert not looks_again(photos)
    with override_raw_develop_settings(RawDevelopSettings(exposure_ev=1.)):
        assert looks_again(photos)
    for path, photo in zip(paths, _stack(COUNT, step=4)):       # now with hot pixels
        assert cv2.imwrite(path, photo)
    changed = [scan_source(path)[0] for path in paths]
    assert looks_again(changed) and repaired_photos(changed) is not changed


def test_a_search_of_aligned_photos_says_nothing_about_the_files(photos):
    """Aligned photos opened as a stack of their own show a hot pixel in another place each."""
    aligned = _aligned(photos, 'openfocus')
    assert repair_persistent_defects(aligned[:4]) is not None
    assert repaired_photos(aligned) is not aligned
