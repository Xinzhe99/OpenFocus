import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image
import pytest

from core import demo_stack
from utils.updater import DownloadCancelled


def _zip(frames):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, jpeg in frames.items():
            archive.writestr(name, jpeg)
    return buffer.getvalue()


def _pin_archive(monkeypatch, payload):
    monkeypatch.setattr(demo_stack, "_ARCHIVE_BYTES", len(payload))
    monkeypatch.setattr(demo_stack, "_ARCHIVE_DIGEST", "sha256:" + hashlib.sha256(payload).hexdigest())


@pytest.fixture
def demo_server(tmp_path, monkeypatch):
    frames = {}
    digest = hashlib.sha256()
    for index, color in enumerate(((22, 60, 90), (80, 60, 5))):
        with BytesIO() as buffer:
            Image.new("RGB", (64, 48), color).save(buffer, "JPEG")
            jpeg = buffer.getvalue()
        frames[f"frame-{index}.jpg"] = jpeg
        digest.update(len(jpeg).to_bytes(8, "big"))
        digest.update(jpeg)

    profile = tmp_path / "demo-profile"
    state = SimpleNamespace(frames=frames, payload=_zip(frames), requests=0,
                            status=200, started=Event(), send_body=Event(),
                            cache=profile / "demo-stacks" / demo_stack._VERSION)
    state.send_body.set()
    _pin_archive(monkeypatch, state.payload)
    monkeypatch.setattr(demo_stack, "_FRAME_NAMES", tuple(frames))
    monkeypatch.setattr(demo_stack, "_FRAME_BYTES", sum(map(len, frames.values())))
    monkeypatch.setattr(demo_stack, "_FRAMES_DIGEST", digest.hexdigest())
    monkeypatch.setattr(demo_stack, "user_data_dir", lambda: profile)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests += 1
            self.send_response(state.status)
            self.send_header("Content-Length", str(len(state.payload)))
            self.end_headers()
            state.started.set()
            if state.send_body.wait(5):
                try:
                    self.wfile.write(state.payload)
                except (BrokenPipeError, ConnectionResetError):
                    return

        def log_message(self, *_args):
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setattr(demo_stack, "_URL", f"http://127.0.0.1:{server.server_port}/demo.zip")
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.025})
        thread.start()
        try:
            yield state
        finally:
            state.send_body.set()
            server.shutdown()
            thread.join()


def test_download_cache_and_same_size_corruption(demo_server):
    paths = tuple(map(Path, demo_stack.prepare_demo_stack()))
    assert paths == tuple(demo_server.cache / name for name in demo_server.frames)
    assert [path.read_bytes() for path in paths] == list(demo_server.frames.values())
    assert list(demo_server.cache.parent.iterdir()) == [demo_server.cache]

    demo_server.status = 503
    assert demo_stack.prepare_demo_stack() == tuple(map(str, paths))
    assert demo_server.requests == 1

    intact_frame_mtime = paths[1].stat().st_mtime_ns
    original = paths[0].read_bytes()
    paths[0].write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    demo_server.status = 200
    assert demo_stack.prepare_demo_stack() == tuple(map(str, paths))
    assert demo_server.requests == 2
    assert paths[0].read_bytes() == original
    assert paths[1].stat().st_mtime_ns == intact_frame_mtime


@pytest.mark.parametrize("failure", ["http", "checksum", "unexpected member"])
def test_failed_download_leaves_no_partial_stack(demo_server, tmp_path, monkeypatch, failure):
    if failure == "http":
        demo_server.status = 503
    elif failure == "checksum":
        demo_server.payload = b"!" + demo_server.payload[1:]
    else:
        frames = dict(demo_server.frames)
        frames["../../outside.jpg"] = frames.pop(next(iter(frames)))
        demo_server.payload = _zip(frames)
        _pin_archive(monkeypatch, demo_server.payload)
    with pytest.raises(demo_stack.DemoStackUnavailable):
        demo_stack.prepare_demo_stack()
    assert demo_server.requests == 1
    assert list(demo_server.cache.parent.iterdir()) == []
    assert not (tmp_path / "outside.jpg").exists()


def test_cancellation_after_response_discards_staging(demo_server):
    cancelled = Event()

    def report_progress(done, total):
        if done:
            assert total == len(demo_server.payload)
            cancelled.set()

    with pytest.raises(DownloadCancelled):
        demo_stack.prepare_demo_stack(on_progress=report_progress, should_cancel=cancelled.is_set)
    assert cancelled.is_set() and demo_server.requests == 1
    assert list(demo_server.cache.parent.iterdir()) == []


def test_welcome_download_and_offline_reopen(qapp, tmp_path, monkeypatch, demo_server):
    from dialogs.welcome import WelcomeDialog
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        dialog = WelcomeDialog(window, main_window=window)
        dialog.show()
        dialog.btn_load_demo.click()
        names = list(demo_server.frames)
        assert wait_until(lambda: window.image_filenames == names
                          and window.source_manager._load_worker is None)
        assert [frame.shape for frame in window.raw_images] == [(48, 64, 3)] * 2
        assert window.image_source_paths == [str(demo_server.cache / name) for name in names]
        assert demo_server.requests == 1

        demo_server.status = 503
        completed = []
        window.load_demo_stack(on_loaded=lambda: completed.append(True))
        assert wait_until(lambda: completed and window.source_manager._load_worker is None)
        assert window.image_filenames == names and demo_server.requests == 1
    finally:
        _destroy_main_window(qapp, window, shutdown_timeout=8)


@pytest.mark.parametrize("outcome", ["cancel", "failure", "keep changes"])
def test_demo_does_not_replace_an_existing_stack(qapp, tmp_path, monkeypatch, demo_server, outcome):
    from controllers import source_manager
    from locales import trans
    from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until

    folder = tmp_path / "existing-stack"
    folder.mkdir()
    for index, data in enumerate(demo_server.frames.values()):
        (folder / f"user-{index}.jpg").write_bytes(data)
    warnings = []
    monkeypatch.setattr(source_manager, "show_warning_box", lambda *args: warnings.append(args[1:]))
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    source = window.source_manager
    try:
        source._start_load_worker(folder=str(folder))
        assert wait_until(lambda: source._load_worker is None and len(window.raw_images) == 2)
        previous = window.raw_images
        if outcome == "failure":
            demo_server.status = 503
        elif outcome == "cancel":
            demo_server.send_body.clear()
        else:
            window._mark_project_dirty()
            prompts = []
            monkeypatch.setattr(window, "_confirm_discard_project_changes",
                                lambda key: prompts.append(key) or False)
        window.load_demo_stack()
        if outcome == "cancel":
            assert wait_until(lambda: demo_server.started.is_set() and
                              source._load_status_label.text() == trans.t("msg_demo_downloading"))
            source._load_cancel_button.click()
            demo_server.send_body.set()
        assert wait_until(lambda: source._load_worker is None)
        assert window.raw_images is previous
        assert demo_server.requests == 1
        if outcome == "failure":
            assert warnings[0][-1] == trans.t("msg_demo_download_failed")
        else:
            assert not warnings
        if outcome == "keep changes":
            assert prompts == ["msg_discard_unsaved_project_demo"]
            assert window._project_dirty
        else:
            assert not demo_server.cache.exists()
    finally:
        demo_server.send_body.set()
        _destroy_main_window(qapp, window, shutdown_timeout=8)
