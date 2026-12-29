"""Folder input ordered near to far by EXIF focus steps."""
import os
import struct
from types import SimpleNamespace

import cv2
import numpy as np

import pytest

from core.focus_order import (
    FocusPosition, _order, misplaced_focus_order, order_by_focus, order_items_by_focus, read_om_system_focus)


def test_focus_order_follows_focus_steps_only_when_direction_is_known():
    # OM SYSTEM bracketing: shot 1 at the start (mid-depth), then near -> far;
    # larger step counts are nearer (near_step > infinity_step).
    steps = {"s01": 17121, "s02": 18216, "s03": 17997, "s04": 17778, "s05": 16902}
    known = [FocusPosition(path, step, near_step=20000, infinity_step=0)
             for path, step in steps.items()]
    assert _order(known)[0] == ["s02", "s03", "s04", "s01", "s05"]
    unknown = [FocusPosition(path, step) for path, step in steps.items()]
    assert _order(unknown)[0] is None
    partial = known[:-1] + [FocusPosition("s05")]
    assert _order(partial)[0] is None


def test_focus_order_leaves_frames_without_metadata_alone(tmp_path):
    paths = []
    for i in range(3):
        path = tmp_path / f"frame_{i}.png"
        assert cv2.imwrite(str(path), np.full((16, 16, 3), 40 * i, np.uint8))
        paths.append(str(path))
    assert order_by_focus(paths) == (paths, None)


def _focus_note(step):
    note = (b'OM SYSTEM\0\0\0II\x04\0' + struct.pack('<H', 1)
            + struct.pack('<HHII', 0x2050, 4, 1, 34)
            + struct.pack('<I', 0) + struct.pack('<H', 3))
    for tag, value in ((0x0301, step), (0x0303, 0), (0x0304, 20000)):
        note += struct.pack('<HHIHH', tag, 3, 1, value, 0)
    return note + struct.pack('<I', 0)


def _focus_jpeg(path, step):
    # Standard Exif IFD -> MakerNote -> OM FocusInfo IFD. All offsets
    # in the maker note are relative to its own header.
    note = _focus_note(step)
    tiff = (b'II*\0' + struct.pack('<I', 8) + struct.pack('<H', 1)
            + struct.pack('<HHII', 0x8769, 4, 1, 26)
            + struct.pack('<I', 0) + struct.pack('<H', 1)
            + struct.pack('<HHII', 0x927C, 7, len(note), 44)
            + struct.pack('<I', 0) + note)
    exif = b'Exif\0\0' + tiff
    ok, encoded = cv2.imencode('.jpg', np.full((32, 32, 3), 96, np.uint8))
    assert ok
    raw = encoded.tobytes()
    app1 = b'\xff\xe1' + struct.pack('>H', len(exif) + 2) + exif
    path.write_bytes(raw[:2] + app1 + raw[2:])


def test_folder_frame_order_skips_calibration_references(tmp_path):
    """Read real maker notes while leaving calibration files out of ordering."""
    import core.cli as cli
    from core.image_loader import ImageStackLoader
    from utils.image_utils import imwrite_auto

    _focus_jpeg(tmp_path / 'frame_1.jpg', 17121)
    _focus_jpeg(tmp_path / 'frame_2.jpg', 18216)
    for name in ('flat.jpg', 'mask.png'):
        assert imwrite_auto(str(tmp_path / name), np.zeros((8, 8, 3), np.uint8))
    args = SimpleNamespace(frame_order='auto', dust_map=str(tmp_path / 'flat.jpg'),
                           defect_mask_path=str(tmp_path / 'mask.png'))
    paths = cli._folder_stack_paths(str(tmp_path), ImageStackLoader(), args)
    assert [os.path.basename(path) for path in paths] == ['frame_2.jpg', 'frame_1.jpg']
    args.frame_order = 'name'
    paths = cli._folder_stack_paths(str(tmp_path), ImageStackLoader(), args)
    assert [os.path.basename(path) for path in paths] == ['frame_1.jpg', 'frame_2.jpg']


def test_read_om_system_focus_spans_windows(tmp_path):
    path = tmp_path / 'split.orf'
    note = _focus_note(17121)
    for offset in (256 * 1024 - 5, 256 * 1024 - 16, 1024 * 1024 - len(note)):
        path.write_bytes(b'\0' * offset + note)
        assert read_om_system_focus(str(path)) == FocusPosition(
            str(path), 17121, near_step=20000, infinity_step=0)
    path.write_bytes(b'\0' * (1024 * 1024 - 16) + note)
    assert read_om_system_focus(str(path)) is None


@pytest.fixture
def bracket(tmp_path):
    """Four frames named in capture order; the first was taken mid-sweep."""
    folder = tmp_path / 'stack'
    folder.mkdir()
    for number, step in enumerate((17121, 18216, 17997, 16902), 1):
        _focus_jpeg(folder / f'f{number}.jpg', step)
    return folder


CAPTURED, SORTED = ['f1.jpg', 'f2.jpg', 'f3.jpg', 'f4.jpg'], ['f2.jpg', 'f3.jpg', 'f1.jpg', 'f4.jpg']


def _names(paths):
    return [os.path.basename(str(path)) for path in paths]


@pytest.mark.parametrize('frame_range,expected', [(None, SORTED), ({'mode': 'range', 'start': 1, 'end': 3}, SORTED[:3])])
def test_batch_sorts_one_stack_but_not_a_folder_that_will_be_split(bracket, tmp_path, monkeypatch, frame_range, expected):
    from core.image_loader import ImageStackLoader
    from ui.workers._batch_workers import BatchWorker

    assert ImageStackLoader().load_images_with_timestamps(str(bracket))[3] == CAPTURED
    worker = BatchWorker([str(bracket)], 'custom', str(tmp_path / 'out'), {'frame_range': frame_range}, use_gpu=False)
    rendered = []
    monkeypatch.setattr(worker, '_process_single_stack', lambda entries, *_args: rendered.extend(item[3] for item in entries))
    worker.process_single_folder(str(bracket))
    assert rendered == expected


def test_desktop_load_sorts_new_files_and_keeps_replayed_order(bracket):
    from core.image_loader import ImageStackLoader
    from ui.workers import StackLoadWorker

    paths = [str(bracket / name) for name in CAPTURED]
    for options, expected in (({'folder': str(bracket)}, SORTED), ({'filepaths': paths, 'focus_order': True}, SORTED),
                              ({'filepaths': paths}, CAPTURED)):
        loader, results = ImageStackLoader(), []
        worker = StackLoadWorker(loader, **options)
        worker.finished_load.connect(lambda *result: results.append(result))
        worker.run()
        assert results[0][0] and results[0][3] == expected
        assert worker.focus_sorted == (expected == SORTED)


def test_batch_range_preview_and_worker_agree_on_focus_order(bracket):
    from core.batch_frame_range import PreviewStackDescriptor, list_preview_frames
    from core.image_loader import ImageStackLoader
    from ui.workers._batch_workers import BatchWorker

    entries = [(str(bracket / name), None, None, name) for name in CAPTURED]
    worker = SimpleNamespace(image_loader=ImageStackLoader(), _excluded_frame_paths=(), is_cancelled=False)
    worker._focus_ordered = lambda items, path_of: BatchWorker._focus_ordered(worker, items, path_of)
    assert _names(BatchWorker._collect_folder_image_paths(worker, str(bracket))) == SORTED
    assert [item[3] for item in worker._focus_ordered(entries, lambda item: item[0])] == SORTED
    for descriptor in (PreviewStackDescriptor('folder', 'stack', str(bracket)),
                       PreviewStackDescriptor('split_stack', 'stack', entries)):
        assert [name for name, _handle in list_preview_frames(descriptor)] == SORTED


def test_watch_folder_renders_in_focus_order(bracket, tmp_path, monkeypatch):
    from core import watch_folder
    from core.image_loader import ImageStackLoader

    loaded = []

    def load(self, paths, *args, **kwargs):
        loaded.extend(_names(paths))
        return False, 'stop here', [], []

    monkeypatch.setattr(ImageStackLoader, 'load_from_filepaths', load)
    candidate = SimpleNamespace(name='stack', file_paths=tuple(str(bracket / name) for name in CAPTURED))
    config = SimpleNamespace(output_dir=str(tmp_path / 'out'), output_format='png', defect_mask_path='',
                             thread_count=1, resource_preference='balanced')
    with pytest.raises(ValueError, match='stop here'):
        watch_folder._render_stack_body(candidate, config, lambda: False)
    assert loaded == SORTED


def test_items_from_one_file_or_without_steps_keep_their_order(bracket):
    page = str(bracket / 'f1.jpg')
    assert order_items_by_focus([(page, 2), (page, 1)], lambda item: item[0]) == [(page, 2), (page, 1)]
    assert order_items_by_focus([('', 1), (page, 2)], lambda item: item[0]) == [('', 1), (page, 2)]


def test_listed_files_out_of_focus_order_warn_and_keep_their_order(bracket, tmp_path, capsys):
    import core.cli as cli

    def resolve(names, frame_order='auto'):
        args = SimpleNamespace(input=[str(bracket / name) for name in names], frame_order=frame_order,
                               dust_map=None, output='out.png')
        assert _names(cli._resolve_stack(args, str(tmp_path))[1]) == list(names)
        return capsys.readouterr().err

    assert 'f2.jpg, f3.jpg, f1.jpg, f4.jpg' in resolve(CAPTURED)
    assert resolve(SORTED) == resolve(SORTED[::-1]) == resolve(CAPTURED, 'name') == ''
    assert misplaced_focus_order([str(bracket / name) for name in CAPTURED[:2]]) is None


def test_many_long_names_are_read_in_several_calls(monkeypatch):
    from core import focus_order
    calls = []

    def read(paths, *, cancelled=None):
        calls.append(list(paths))
        return [FocusPosition(path, len(path)) for path in paths]

    monkeypatch.setattr(focus_order, "_exiftool_positions", read)
    paths = [f"{'folder' * 20}/{index:04d}.jpg" for index in range(600)]
    assert [position.path for position in focus_order._read_with_exiftool(paths)] == paths
    assert len(calls) > 1 and all(sum(len(path) + 3 for path in call) <= 24000 for call in calls)
    # Windows counts an emoji as two characters.
    calls.clear()
    focus_order._read_with_exiftool([f"{chr(0x1F344) * 80}/{index:04d}.jpg" for index in range(200)])
    assert len(calls) > 1 and all(sum(len(path) + 80 + 3 for path in call) <= 24000 for call in calls)
    monkeypatch.setattr(focus_order, "_exiftool_positions", lambda paths, *, cancelled=None: [] if paths[0] != "a" else read(paths))
    assert focus_order._read_with_exiftool(["a", "b" * 24000]) == [] == focus_order._read_with_exiftool([])


@pytest.mark.parametrize("exif_steps, probed, found", [
    ([5, None, None], ["a", "b", "c"], [5, 3, 4]),        # exiftool does not know the steps of b and c
    ([None, 3, 4], ["a"], [None, 3, 4]),                    # nobody knows a, so nothing more is read
    ([5, None, 4], ["a", "b", "c"], [5, 3, 4]),
])
def test_files_that_exiftool_cannot_read_still_give_their_own_steps(monkeypatch, exif_steps, probed, found):
    from core import focus_order
    native, read = {"b": 3, "c": 4}, []

    def own_reader(path):
        read.append(path)
        return FocusPosition(path, native[path], near_step=9, infinity_step=0) if path in native else None

    monkeypatch.setattr(focus_order, "read_om_system_focus", own_reader)
    monkeypatch.setattr(focus_order, "_read_with_exiftool", lambda paths, *, cancelled=None: [
        FocusPosition(path, step) for path, step in zip(paths, exif_steps)])
    positions, _how = focus_order._positions(["a", "b", "c"])
    assert [position.step for position in positions] == found and read == probed
    if None not in found:
        assert order_by_focus(["a", "b", "c"])[0] == ["a", "c", "b"]


def test_recent_file_selections_are_saved_sorted_and_reopen_as_saved(tmp_path, monkeypatch):
    from controllers.source_manager import SourceManager
    from utils import settings_store
    paths = [str(tmp_path / name) for name in CAPTURED]
    for path in paths:
        open(path, "wb").close()
    ordered, started, saved = [str(tmp_path / name) for name in SORTED], [], []
    monkeypatch.setattr(settings_store, "add_recent_frame_set", lambda _window, files, *, linear_raw: saved.append(list(files)))
    manager = SimpleNamespace(window=SimpleNamespace(image_source_paths=ordered), _offer_ome_import=lambda _paths: False,
                              _choose_raw_import_mode=lambda _paths, append: False, _ask_load_scale=lambda **_kwargs: 1.0,
                              _start_load_worker=lambda **options: started.append(options))
    SourceManager.load_frame_files(manager, paths)
    SourceManager.load_frame_files(manager, paths, linear_raw=False)
    assert [options["focus_order"] for options in started] == [True, False]
    for options in started:
        options["on_success"]()
    assert saved == [ordered, paths]


@pytest.mark.parametrize("linear", [False, True])
def test_added_folder_is_sorted_without_the_photos_already_loaded(bracket, monkeypatch, linear):
    """A photo that is there already, and records no focus steps, must not keep the new ones unsorted."""
    from core import image_loader
    from core.image_loader import ImageStackLoader
    from ui.workers import StackLoadWorker

    known = str(bracket / "f0.jpg")
    assert cv2.imwrite(known, np.zeros((32, 32, 3), np.uint8))
    loader, loaded = ImageStackLoader(), []
    if linear:
        monkeypatch.setattr(image_loader, "is_raw_source", lambda path: path.endswith(".jpg"))
        monkeypatch.setattr(loader, "load_linear_raw_stack", lambda paths, **_kwargs: loaded.extend(_names(paths)) or (False, "stop here", [], []))
    worker = StackLoadWorker(loader, folder=str(bracket), linear_raw=linear,
                             filter_append_paths=lambda paths: ([path for path in paths if path != known], 1))
    worker.finished_load.connect(lambda _ok, _message, _images, names: linear or loaded.extend(names))
    worker.run()
    assert loaded == SORTED and worker.focus_sorted and worker.duplicate_sources == 1
