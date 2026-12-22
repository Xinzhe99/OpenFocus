"""External import requests retain their selection and wait for active work."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QUrl
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication
from ui.app import OpenFocusApplication, PlatformFileHandler


class Timer:
    def __init__(self):
        self.delays = []

    def isActive(self):
        return bool(self.delays)

    def start(self, delay):
        self.delays.append(delay)


def _write_pngs(paths):
    pixels = QImage(1, 1, QImage.Format.Format_RGB32)
    pixels.fill(0)
    for path in paths:
        assert pixels.save(str(path))


def test_running_instance_keeps_reply_readable_until_client_disconnects(qapp):
    from uuid import uuid4

    from PyQt6 import sip
    from PyQt6.QtNetwork import QLocalServer, QLocalSocket

    from ui.app import _serve_instance_request
    from tests._support import wait_until

    name = f'of-startup-{uuid4().hex}'
    server = QLocalServer()
    assert server.listen(f'/tmp/{name}' if os.name == 'posix' else name)
    client = QLocalSocket()
    requests = []
    connections = []

    def accept():
        connection = server.nextPendingConnection()
        connections.append(connection)

        def handle(request):
            requests.append(request)
            return True

        _serve_instance_request(connection, handle)

    server.newConnection.connect(accept)
    try:
        client.connectToServer(server.fullServerName())
        assert client.waitForConnected(1000)
        client.write(b'["frame.png"]\n')
        assert wait_until(client.canReadLine, qapp=qapp)
        assert requests == ['["frame.png"]\n']
        assert client.state() == QLocalSocket.LocalSocketState.ConnectedState
        assert bytes(client.readLine()) == b'OK\n'
        client.disconnectFromServer()
        assert wait_until(lambda: sip.isdeleted(connections[0]), qapp=qapp)
    finally:
        client.abort()
        server.close()


def test_serve_instance_request_survives_gc_before_client_writes(qapp):
    import gc
    from uuid import uuid4

    from PyQt6.QtNetwork import QLocalServer, QLocalSocket

    from ui.app import _ACTIVE_INSTANCE_CONNECTIONS, _serve_instance_request
    from tests._support import wait_until

    name = f'of-startup-gc-{uuid4().hex}'
    server = QLocalServer()
    assert server.listen(f'/tmp/{name}' if os.name == 'posix' else name)
    client = QLocalSocket()
    requests = []
    accepted = []

    def accept():
        # Deliberately do NOT keep any external reference to connection.
        _serve_instance_request(server.nextPendingConnection(), lambda req: (requests.append(req), True)[1])
        accepted.append(True)

    before = len(_ACTIVE_INSTANCE_CONNECTIONS)
    server.newConnection.connect(accept)
    try:
        client.connectToServer(server.fullServerName())
        assert client.waitForConnected(1000)
        assert wait_until(lambda: bool(accepted), qapp=qapp)
        gc.collect()
        assert len(_ACTIVE_INSTANCE_CONNECTIONS) == before + 1
        client.write(b'["gc-frame.png"]\n')
        client.flush()
        assert wait_until(client.canReadLine, qapp=qapp, timeout=3.0)
        assert requests == ['["gc-frame.png"]\n']
        assert bytes(client.readLine()) == b'OK\n'
        client.disconnectFromServer()
        assert wait_until(lambda: len(_ACTIVE_INSTANCE_CONNECTIONS) == before, qapp=qapp, timeout=3.0)
    finally:
        client.abort()
        server.close()


def test_explorer_combines_folders_and_images_in_selection_order(tmp_path, monkeypatch):
    folder = tmp_path / "folder"
    folder.mkdir()
    first = folder / "frame2.png"
    second = folder / "frame10.png"
    image = tmp_path / "separate.png"
    _write_pngs((first, second, image))
    selected = []
    source = SimpleNamespace(
        _folder_import_paths=lambda path, *, strict: [str(second), str(first)],
        load_image_files_from_icon=lambda paths: selected.extend(paths),
    )
    app = SimpleNamespace(main_window=SimpleNamespace(source_manager=source),
                          _import_queue=[], _import_processing=False, _import_timer=Timer())
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: None)

    OpenFocusApplication.queue_import(app, [str(folder), str(image)], explorer=True)
    OpenFocusApplication._drain_import_queue(app)

    assert selected == [str(first), str(second), str(image)]


def test_external_import_waits_for_worker_and_preserves_request(tmp_path, monkeypatch):
    state = {"busy": True}
    images = [tmp_path / "frame 1.png", tmp_path / "frame 2.png"]
    _write_pngs(images)
    paths = [str(image) for image in images]
    received = []
    source = SimpleNamespace(_reset_busy=lambda: state["busy"], load_image_files_from_icon=received.append)
    request = tmp_path / "openfocus-shell-request.json"
    request.write_text(json.dumps(paths), encoding="utf-8")
    timer = Timer()
    app = SimpleNamespace(
        main_window=SimpleNamespace(source_manager=source),
        _import_queue=[],
        _import_processing=False,
        _import_timer=timer,
    )
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: None)
    OpenFocusApplication.queue_import(app, paths, explorer=True, request_path=str(request))

    OpenFocusApplication._drain_import_queue(app)
    assert not received
    assert len(app._import_queue) == 1
    assert timer.delays == [100, 250]
    assert request.exists()

    state["busy"] = False
    OpenFocusApplication._drain_import_queue(app)
    assert received == [paths]
    assert not app._import_queue

    assert not request.exists()


def test_external_import_waits_for_modal_dialog(monkeypatch):
    source = SimpleNamespace(_reset_busy=lambda: False)
    timer = Timer()
    app = SimpleNamespace(
        main_window=SimpleNamespace(source_manager=source),
        _import_queue=[(["frame.png"], True, None)],
        _import_processing=False,
        _import_timer=timer,
    )
    monkeypatch.setattr(QApplication, "activeModalWidget", lambda: object())

    OpenFocusApplication._drain_import_queue(app)
    assert len(app._import_queue) == 1
    assert timer.delays == [250]


def test_shell_request_file_must_be_private_temp_file(tmp_path, monkeypatch):
    from core import windows_shell

    monkeypatch.setattr(windows_shell.tempfile, "gettempdir", lambda: str(tmp_path))
    request = tmp_path / "openfocus-shell-栈.json"
    request.write_text('["栈/帧.png"]', encoding="utf-8")
    assert windows_shell.is_request_file(str(request))
    unrelated = tmp_path / "notes.json"
    unrelated.write_text("[]", encoding="utf-8")
    assert not windows_shell.is_request_file(str(unrelated))
    assert not windows_shell.is_request_file(str(tmp_path / "openfocus-shell-missing.json"))


@pytest.fixture
def external_import(tmp_path, monkeypatch):
    from ui import app as app_module, ui_utils

    folder = tmp_path / 'folder'
    folder.mkdir()
    folder2 = tmp_path / 'folder2'
    folder2.mkdir()
    paths = {name: tmp_path / name for name in
             ('frame2.png', 'frame10.png', 'separate.png', 'other.png',
              'clip.mp4', 'clip2.mp4', 'notes.txt', '会话 100%.OFPROJ')}
    for path in paths.values():
        path.touch()
    paths.update(folder=folder, folder2=folder2)
    calls = []
    warnings = []
    source = SimpleNamespace(
        _folder_import_paths=lambda path, *, strict: [str(paths['frame10.png']), str(paths['frame2.png'])],
        load_image_stack_from_icon=lambda value: calls.append(('folder', value)),
        load_multiple_folders_from_icon=lambda value: calls.append(('folders', value)),
        load_image_files_from_icon=lambda value: calls.append(('images', value)),
        load_video_stack_from_icon=lambda value: calls.append(('video', value)),
    )
    window = SimpleNamespace(source_manager=source,
                             open_project_path=lambda path: calls.append(('project', path)))
    monkeypatch.setattr(PlatformFileHandler, 'is_image', lambda path: path.endswith('.png'))
    monkeypatch.setattr(PlatformFileHandler, 'is_video', lambda path: path.endswith('.mp4'))
    monkeypatch.setattr(ui_utils, 'show_warning_box', lambda *args: warnings.append(args))
    monkeypatch.setattr(app_module.QApplication, 'instance', lambda: None)
    monkeypatch.setattr(app_module.QTimer, 'singleShot', lambda delay, callback: callback())

    def dispatch(entry, names):
        selected = [str(paths[name]) for name in names]
        if entry == 'application':
            app = SimpleNamespace(_ready=True, main_window=window)
            OpenFocusApplication._process(app, selected)
        elif entry == 'file-event':
            class FileOpen(QEvent):
                def __init__(self, path):
                    super().__init__(QEvent.Type.FileOpen)
                    self.path = path

                def file(self):
                    return ''

                def url(self):
                    return QUrl.fromLocalFile(self.path)

            callbacks = []
            monkeypatch.setattr(app_module.QTimer, 'singleShot', lambda delay, callback: callbacks.append(callback))
            app = SimpleNamespace(_ready=True, main_window=window, _pending=[])
            app._queue_file_open_paths = lambda: OpenFocusApplication._queue_file_open_paths(app)
            app.queue_import = lambda paths: OpenFocusApplication._process(app, paths)
            for path in selected:
                OpenFocusApplication.event(app, FileOpen(path))
            for callback in callbacks:
                callback()
        elif entry == 'drop':
            from controllers.source_manager import SourceManager
            event = SimpleNamespace(
                mimeData=lambda: SimpleNamespace(urls=lambda: list(map(QUrl.fromLocalFile, selected))),
                acceptProposedAction=lambda: None)
            SourceManager.handle_drop_event(SimpleNamespace(window=window), event)
        else:
            app_module.process_command_line_args(window, selected)

    return paths, source, window, calls, warnings, dispatch


@pytest.mark.parametrize('entry', ['application', 'fallback', 'file-event', 'drop'])
def test_external_project_is_opened(external_import, entry):
    paths, _, _, calls, warnings, dispatch = external_import
    dispatch(entry, ['会话 100%.OFPROJ'])
    (kind, path), = calls
    assert kind == 'project'
    assert Path(path) == paths['会话 100%.OFPROJ']
    assert not warnings


def test_file_open_batch_keeps_one_stack(external_import):
    paths, _, _, calls, warnings, dispatch = external_import
    dispatch('file-event', ['separate.png', 'other.png'])
    (kind, frames), = calls
    assert kind == 'images'
    assert list(map(Path, frames)) == [paths['separate.png'], paths['other.png']]
    assert not warnings


@pytest.mark.parametrize('entry', ['application', 'fallback', 'drop'])
def test_project_and_image_selection_is_rejected_without_import(external_import, entry):
    _, _, _, calls, warnings, dispatch = external_import
    dispatch(entry, ['会话 100%.OFPROJ', 'separate.png'])
    assert not calls
    assert len(warnings) == 1


@pytest.mark.parametrize('entry', ['application', 'fallback'])
@pytest.mark.parametrize('names', [
    ['folder', 'separate.png'], ['separate.png', 'folder'],
])
def test_mixed_folder_images_preserve_selection_order(external_import, entry, names):
    paths, _, _, calls, warnings, dispatch = external_import
    dispatch(entry, names)
    group = [str(paths['frame2.png']), str(paths['frame10.png'])]
    separate = [str(paths['separate.png'])]
    expected = group + separate if names[0] == 'folder' else separate + group
    assert calls == [('images', expected)]
    assert not warnings


@pytest.mark.parametrize('entry', ['application', 'fallback'])
@pytest.mark.parametrize(('names', 'method'), [
    (['folder', 'folder2'], 'folders'),
    (['separate.png', 'other.png'], 'images'),
    (['clip.mp4'], 'video'),
])
def test_existing_external_import_dispatch(external_import, entry, names, method):
    paths, _, _, calls, warnings, dispatch = external_import
    dispatch(entry, names)
    selected = [str(paths[name]) for name in names]
    assert calls == [(method, selected[0] if method == 'video' else selected)]
    assert not warnings


@pytest.mark.parametrize('entry', ['application', 'fallback'])
@pytest.mark.parametrize('names', [
    ['clip.mp4', 'separate.png'], ['folder', 'clip.mp4'],
    ['clip.mp4', 'clip2.mp4'], ['clip.mp4', 'notes.txt'],
])
def test_incompatible_video_selection_is_rejected(external_import, entry, names):
    paths, _, _, calls, warnings, dispatch = external_import
    dispatch(entry, names)
    assert not calls
    assert len(warnings) == 1
    for name in names:
        assert str(paths[name]) in warnings[0][2]


@pytest.mark.parametrize('blocked_by', ['busy', 'modal'])
def test_mixed_queue_waits_and_imports_once(external_import, monkeypatch, blocked_by):
    paths, source, window, calls, warnings, _ = external_import
    state = {'blocked': True}
    source._reset_busy = lambda: state['blocked'] and blocked_by == 'busy'
    monkeypatch.setattr(QApplication, 'activeModalWidget',
                        lambda: object() if state['blocked'] and blocked_by == 'modal' else None)
    timer = Timer()
    request = paths['folder'].parent / 'openfocus-shell-queue.json'
    request.write_text('[]', encoding='utf-8')
    selected = [str(paths['folder']), str(paths['separate.png'])]
    app = SimpleNamespace(main_window=window, _ready=True,
                          _import_queue=[(selected, False, str(request))],
                          _import_processing=False, _import_timer=timer)
    app._process = lambda selection: OpenFocusApplication._process(app, selection)
    OpenFocusApplication._drain_import_queue(app)
    assert app._import_queue and request.exists() and not calls
    state['blocked'] = False
    OpenFocusApplication._drain_import_queue(app)
    assert calls == [('images', [str(paths['frame2.png']), str(paths['frame10.png']),
                                  str(paths['separate.png'])])]
    assert not app._import_queue and not request.exists() and not warnings


@pytest.mark.parametrize('outcome', ['failure', 'cancel'])
def test_mixed_queue_advances_after_failure_or_cancel(external_import, monkeypatch, outcome):
    paths, source, window, calls, warnings, _ = external_import
    source._reset_busy = lambda: False
    if outcome == 'failure':
        def fail(path, *, strict):
            raise OSError('folder unavailable')
        source._folder_import_paths = fail
    else:
        source.load_image_files_from_icon = lambda value: calls.append(('cancelled', value))
    monkeypatch.setattr(QApplication, 'activeModalWidget', lambda: None)
    request = paths['folder'].parent / 'openfocus-shell-finished.json'
    request.write_text('[]', encoding='utf-8')
    app = SimpleNamespace(main_window=window, _ready=True,
                          _import_queue=[([str(paths['folder']), str(paths['separate.png'])],
                                          False, str(request)),
                                         ([str(paths['clip.mp4'])], False, None)],
                          _import_processing=False, _import_timer=Timer())
    app._process = lambda selection: OpenFocusApplication._process(app, selection)
    OpenFocusApplication._drain_import_queue(app)
    assert not request.exists() and len(app._import_queue) == 1
    assert len(warnings) == (1 if outcome == 'failure' else 0)
    assert len(calls) == (0 if outcome == 'failure' else 1)
    OpenFocusApplication._drain_import_queue(app)
    assert calls[-1] == ('video', str(paths['clip.mp4']))
    assert not app._import_queue
