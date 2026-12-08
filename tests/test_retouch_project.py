"""Resumable retouch projects through the desktop and storage entry points."""
import json
from dataclasses import replace
from pathlib import Path
import threading

import cv2
import numpy as np
import pytest

from controllers.output_manager import OutputRecord
from core.render_context import RenderContext, SourceFrame, new_context_id
from core.source_frames import scan_source, transform_frame
from utils import project_file, retouch_project
from utils.retouch import RetouchDocument


def _png(path, image):
    ok, encoded = cv2.imencode('.png', image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _session(tmp_path):
    base = np.full((96, 120, 3), 30000, np.uint16)
    direct = np.arange(base.size, dtype=base.dtype).reshape(base.shape) + 1000
    source = tmp_path / 'direct.png'
    _png(source, direct)
    descriptor, = scan_source(source)
    descriptor = transform_frame(descriptor, 'flip', code=1)
    processed = np.full((54, 42, 3), 46500, base.dtype)
    processed[0] = 0
    frames = (SourceFrame('input:0', 'direct.png', descriptor, page=0),
              SourceFrame('input:1', 'processed.png', processed, 36, 24, True, 2))
    context = RenderContext(new_context_id(), 'openfocus_a', ('multiscale',),
                            base.shape[1], base.shape[0], base.dtype, frames,
                            roi_rect=(36, 24, 42, 54), roi_mode='paste',
                            pixel_size_um=1.25, source_paths=(str(source),))
    record = OutputRecord.create(base, 'stack.png', context=context)
    return RetouchDocument(base, context), record, direct[:, ::-1], processed


def _state(path):
    ok, error, state = project_file.validate_project(path, allow_retouch=True)
    assert ok, error
    return state


@pytest.fixture
def saved_project(tmp_path):
    doc, record, direct, _ = _session(tmp_path)
    path = tmp_path / 'repair.ofproj'
    retouch_project.save_retouch_project(doc, record, path)
    return path, _state(path), direct


def _asset(path, relative):
    return Path(str(path) + '.sources') / relative


def _stroke(doc, x, y):
    doc.diameter = 12
    assert doc.begin_stroke(x, y)
    doc.end_stroke()


def test_project_preserves_reusable_references_and_processed_source_geometry(tmp_path):
    doc, record, direct, processed = _session(tmp_path)
    doc.stacked_image = np.full_like(doc.base, 21000)
    _stroke(doc, 30, 32)
    doc.frame_index = 1
    _stroke(doc, 55, 50)
    assert doc.undo()
    path = tmp_path / 'repair.ofproj'
    retouch_project.save_retouch_project(doc, record, path)
    state = _state(path)
    assert state['sources'] == ['direct.png']
    first, second = state['frame_order']
    assert first['source'] == 0 and first['transforms'] == [{'operation': 'flip', 'code': 1}]
    assert 'asset' not in first and 'asset' in second

    reopened, context, label = retouch_project.load_retouch_project(path, state)
    assert label == record.label
    assert context.roi_rect == record.context.roi_rect
    assert context.pixel_size_um == 1.25
    assert [(frame.frame_id, frame.name, frame.offset_x, frame.offset_y, frame.aligned, frame.page)
            for frame in reopened.frames] == [
                ('input:0', 'direct.png', 0, 0, False, 0),
                ('input:1', 'processed.png', 36, 24, True, 2),
            ]
    assert reopened.frame_index == 1 and reopened.can_undo and reopened.can_redo
    np.testing.assert_array_equal(reopened.base, doc.base)
    np.testing.assert_array_equal(reopened.stacked_image, doc.stacked_image)
    np.testing.assert_array_equal(reopened.result(), doc.result())
    np.testing.assert_array_equal(reopened.source_pixels(0), direct)
    np.testing.assert_array_equal(reopened.source_pixels(1), processed)
    assert not reopened.mask_for(1)[0, 0] and reopened.mask_for(1)[1, 1]

    _png(tmp_path / 'direct.png', np.full_like(direct, 512))
    with pytest.raises(ValueError, match='source pixels do not match'):
        retouch_project.load_retouch_project(path, state)
    retouch_project.save_retouch_project(doc, record, path)
    assert _state(path)['sources'] == []
    restored, _, _ = retouch_project.load_retouch_project(path, _state(path))
    np.testing.assert_array_equal(restored.source_pixels(0), direct)


def test_project_keeps_registered_source_coverage_after_materialization(tmp_path):
    from core import registration
    from core.render_context import build_render_context
    from core.source_frames import process_frame

    pixels = np.zeros((24, 32, 3), np.uint8)
    pixels[8:16, 16:24] = 90
    base = np.full_like(pixels, 190)
    fingerprint = registration._perspective_source(pixels, pixels, None)
    matrix = (1., 0., 4., 0., 1., 0., 0., 0., 1.)
    frame = process_frame(pixels, registration.PerspectiveWarp(fingerprint, matrix, '<f8', (32, 24)))
    context = build_render_context([frame], base, aligned=True)
    doc = RetouchDocument(base, context)
    _stroke(doc, 8, 10)
    path = tmp_path / 'registered.ofproj'
    retouch_project.save_retouch_project(doc, OutputRecord.create(base, 'stack.png', context=context), path)
    state = _state(path)
    assert 'asset' in state['frame_order'][0]

    reopened, _, _ = retouch_project.load_retouch_project(path, state)
    np.testing.assert_array_equal(reopened.result(), doc.result())
    mask = reopened.mask_for(0)
    assert not mask[:, :4].any() and mask[:, 4:].all()
    assert not reopened.begin_stroke(3, 20)
    _stroke(reopened, 8, 20)
    assert tuple(reopened.result()[20, 8]) == (0, 0, 0)


def test_retouch_project_round_trips_provenance_and_reuses_restored_source(tmp_path):
    from utils.standalone_retouch import load_standalone_retouch

    pixels = np.full((20, 24, 3), 91, np.uint8)
    base_path = tmp_path / 'base.png'
    first_path = tmp_path / 'first.png'
    second_path = tmp_path / 'second.png'
    for path in (base_path, first_path, second_path):
        _png(path, pixels)
    base, context = load_standalone_retouch(base_path, (first_path, second_path))
    parameters = {**context.parameters, 'registration_parameters': {'strength': 0.5}}
    context = replace(context, source_indices=(2, 5), source_revision=7,
                      source_content_revision=9, parent_output_id='original', created_at=1234.5,
                      parameters={**parameters, 'fusion_masks': {0: pixels}})
    record = OutputRecord.create(base, 'standalone.png', context=context)
    path = tmp_path / 'repair.ofproj'
    _png(second_path, np.zeros_like(pixels))
    retouch_project.save_retouch_project(RetouchDocument(base, context), record, path)
    state = _state(path)
    assert state['sources'] == ['first.png']
    assert 'asset' in state['frame_order'][1]

    reopened, restored, label = retouch_project.load_retouch_project(path, state)
    assert restored.parameters == reopened.context.parameters == parameters
    assert restored.source_indices == reopened.context.source_indices == (2, 5)
    assert (restored.source_revision, restored.source_content_revision,
            restored.parent_output_id, restored.created_at) == (7, 9, 'original', 1234.5)
    assert restored.context_id != context.context_id
    _png(second_path, pixels)
    retouch_project.save_retouch_project(reopened, OutputRecord.create(base, label, context=restored), path)
    saved = _state(path)
    assert saved['sources'] == ['first.png', 'second.png']
    assert all('asset' not in frame for frame in saved['frame_order'])
    assert saved['retouch_session']['context'] == state['retouch_session']['context']


def test_retouch_project_accepts_legacy_context_without_provenance(saved_project):
    path, state, direct = saved_project
    metadata = state['retouch_session']['context']
    for key in ('parameters', 'source_indices', 'source_revision', 'source_content_revision',
                'parent_output_id', 'created_at'):
        del metadata[key]
    project_file.atomic_json_write(path, state)
    restored, context, _ = retouch_project.load_retouch_project(path, _state(path))
    assert context.parameters == {} and context.source_indices == ()
    assert context.source_revision == 0 and context.parent_output_id is None
    np.testing.assert_array_equal(restored.source_pixels(0), direct)


@pytest.mark.parametrize(('key', 'value'), [
    ('source_indices', [1]), ('source_indices', [0, True]), ('source_revision', -1),
    ('source_content_revision', '9'), ('parent_output_id', []), ('created_at', float('inf')),
    ('parameters', {'selected_retouch_sources': 'yes'}), ('parameters', {'strength': [float('nan')]}),
])
def test_retouch_project_rejects_invalid_provenance(saved_project, key, value):
    path, state, _ = saved_project
    state['retouch_session']['context'][key] = value
    with pytest.raises(ValueError, match='Invalid retouch project context'):
        retouch_project.validate_retouch_project_state(path, state)


@pytest.mark.parametrize('part', ['base', 'frame', 'checkpoint'])
def test_reopen_rejects_same_length_asset_corruption(saved_project, part):
    path, state, _ = saved_project
    payload = (state['frame_order'][1] if part == 'frame' else state['retouch_session'][part])
    asset = _asset(path, payload['asset'])
    with asset.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    with pytest.raises(ValueError, match='checksum does not match'):
        retouch_project.load_retouch_project(path, state)


@pytest.mark.parametrize('cancel', [False, True])
def test_interrupted_publish_preserves_previous_generation(tmp_path, monkeypatch, cancel):
    doc, record, _, _ = _session(tmp_path)
    path = tmp_path / 'repair.ofproj'
    _stroke(doc, 22, 28)
    retouch_project.save_retouch_project(doc, record, path)
    expected = doc.result().copy()
    manifest = path.read_bytes()
    owned = set(_state(path)['owned_sidecars'])
    _stroke(doc, 85, 65)
    atomic_write = retouch_project.atomic_json_write
    stopped = threading.Event()

    def stop_at_publish(destination, state, *, should_cancel):
        assert owned.isdisjoint(state['owned_sidecars'])
        assert all(_asset(path, relative).is_file() for relative in state['owned_sidecars'])
        if cancel:
            stopped.set()
            return atomic_write(destination, state, should_cancel=should_cancel)
        raise OSError('publication failed')

    from core.registration import RegistrationCancelled
    with monkeypatch.context() as patch:
        patch.setattr(retouch_project, 'atomic_json_write', stop_at_publish)
        with pytest.raises(RegistrationCancelled if cancel else OSError):
            retouch_project.save_retouch_project(doc, record, path, cancelled=stopped.is_set)
    assert path.read_bytes() == manifest
    root = Path(str(path) + '.sources')
    assert {file.relative_to(root).as_posix() for file in root.glob('*/*')} == owned
    reopened, _, _ = retouch_project.load_retouch_project(path, _state(path))
    np.testing.assert_array_equal(reopened.result(), expected)

    retouch_project.save_retouch_project(doc, record, path)
    new_owned = set(json.loads(path.read_bytes())['owned_sidecars'])
    assert owned.isdisjoint(new_owned)
    assert {file.relative_to(root).as_posix() for file in root.glob('*/*')} == new_owned


def _drive_workspace(qapp, window, enter, actions):
    from PyQt6 import sip
    from PyQt6.QtCore import QTimer
    from dialogs.retouch import RetouchDialog
    from tests.test_retouch import _wait_for_source

    errors = []
    visited = False
    timer = QTimer(window)

    def visit():
        nonlocal visited
        dialog = qapp.activeModalWidget()
        if not isinstance(dialog, RetouchDialog):
            return
        timer.stop()
        visited = True
        try:
            _wait_for_source(qapp, dialog)
            actions(dialog)
        except BaseException as error:
            errors.append(error)
        finally:
            if not sip.isdeleted(dialog) and dialog.isVisible():
                dialog._allow_close = True
                dialog.close()

    timer.timeout.connect(visit)
    timer.start(5)
    try:
        enter()
    finally:
        timer.stop()
        timer.deleteLater()
    if errors:
        raise errors[0]
    assert visited, 'The retouch workspace did not open'


@pytest.mark.parametrize('entry, display_name', [('file_menu', 'Repaired stack'), ('external_file', '')])
def test_desktop_save_close_open_and_continue_brushing(qapp, tmp_path, monkeypatch, entry, display_name):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox
    from core.app import dispatch_project_open
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until
    from utils.file_dialogs import FileDialog
    import main

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        doc, record, _, _ = _session(tmp_path)
        del doc
        record.display_name = display_name
        window.output_manager._publish_output_transaction(record)
        path = tmp_path / 'repair.ofproj'
        saved = {}
        errors = []
        calls = []
        save = retouch_project.save_retouch_project
        load = retouch_project.load_retouch_project

        def observe(action, callback):
            def execute(*args, **kwargs):
                calls.append((action, threading.get_ident()))
                return callback(*args, **kwargs)
            return execute

        def click(widget):
            assert widget.isEnabled()
            QTest.mouseClick(widget, Qt.MouseButton.LeftButton)

        def paint(dialog, x, y):
            dialog.num_diameter.spin.setValue(12)
            canvas = dialog.result_canvas
            QTest.mouseClick(canvas, Qt.MouseButton.LeftButton,
                             pos=canvas.image_to_widget(x, y).toPoint())

        monkeypatch.setattr(retouch_project, 'save_retouch_project', observe('save', save))
        monkeypatch.setattr(retouch_project, 'load_retouch_project', observe('load', load))
        monkeypatch.setattr(FileDialog, 'getSaveFileName', lambda *_: (str(path.with_suffix('')), ''))
        monkeypatch.setattr(FileDialog, 'getOpenFileName', lambda *_: (str(path), ''))
        monkeypatch.setattr(QMessageBox, 'critical', lambda *args: errors.append(args[2]))
        monkeypatch.setattr(main, 'show_message_box', lambda *args: errors.append(args[2:4]))

        def save_workspace(dialog):
            paint(dialog, 27, 28)
            assert dialog.doc.can_undo
            saved['current'] = dialog.doc.result().copy()
            assert not np.array_equal(saved['current'], record.image)
            paint(dialog, 86, 65)
            saved['redo'] = dialog.doc.result().copy()
            assert not np.array_equal(saved['current'], saved['redo'])
            click(dialog.btn_undo)
            click(dialog.btn_save_project)
            assert not errors and path.is_file()
            assert dialog.doc.can_undo and dialog.doc.can_redo
            assert dialog.close()

        _drive_workspace(qapp, window,
                         lambda: window.show_retouch_dialog(window.output_list.item(0)), save_workspace)
        assert str(path) in window.recent_projects
        session = _state(path)['retouch_session']
        assert session['label'] == record.label
        if display_name:
            assert session['display_name'] == display_name
        else:
            assert 'display_name' not in session

        def restore_workspace(dialog):
            assert dialog.lbl_unsaved.text() == ''
            assert dialog.btn_apply.isEnabled()
            assert dialog.lbl_result_header.toolTip() == (display_name or record.label)
            assert dialog.record.label == record.label
            np.testing.assert_array_equal(dialog.doc.base, record.image)
            np.testing.assert_array_equal(dialog.doc.result(), saved['current'])
            click(dialog.btn_redo)
            np.testing.assert_array_equal(dialog.doc.result(), saved['redo'])
            click(dialog.btn_undo)
            np.testing.assert_array_equal(dialog.doc.result(), saved['current'])
            click(dialog.btn_undo)
            np.testing.assert_array_equal(dialog.doc.result(), record.image)
            click(dialog.btn_redo)
            np.testing.assert_array_equal(dialog.doc.result(), saved['current'])
            paint(dialog, 62, 21)
            assert dialog.doc.can_undo and not dialog.doc.can_redo
            assert not np.array_equal(dialog.doc.result(), saved['current'])
            assert dialog.lbl_unsaved.text()

        enter = (window.open_project_dialog if entry == 'file_menu' else
                 lambda: dispatch_project_open(window, [str(path)]))
        _drive_workspace(qapp, window, enter, restore_workspace)
        assert not errors
        assert [action for action, _ in calls] == ['save', 'load']
        assert all(thread != threading.get_ident() for _, thread in calls)
        assert window.output_list.count() == 1

        # Opening a conventional project still installs the stack and settings
        # through the same project command, with no retouch window.
        from tests.test_project_file import _window
        ordinary = tmp_path / 'ordinary.ofproj'
        source = str(tmp_path / 'direct.png')
        assert project_file.save_project(_window([source], str(tmp_path)), ordinary)[0]
        monkeypatch.setattr(FileDialog, 'getOpenFileName', lambda *_: (str(ordinary), ''))
        window.open_project_dialog()
        assert wait_until(lambda: getattr(window, 'project_path', None) == str(ordinary), timeout=15)
        assert window.image_filenames == ['direct.png']
        assert not errors
    finally:
        _destroy_main_window(qapp, window)
