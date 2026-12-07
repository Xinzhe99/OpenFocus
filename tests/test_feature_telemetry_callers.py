"""Control command instrumentation through synchronous and deferred replies."""
from types import SimpleNamespace

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtNetwork import QLocalSocket

from core.control.protocol import ControlError, decode, encode
from core.control.server import ControlServer
from tests._support import wait_until
from tests.test_control_channel import control_window as control_window, server as server
from utils import feature_telemetry


@pytest.fixture
def recorded(monkeypatch):
    events = []
    monkeypatch.setattr(feature_telemetry, "record_feature_event", lambda **event: events.append(event))
    return events


def test_control_telemetry_records_terminal_action_outcomes_only(recorded):
    def reject_export(args):
        raise ControlError("insufficient_storage", "private-error")

    host = SimpleNamespace(
        window=SimpleNamespace(),
        _cmd_project_save=lambda args: {"saved": True},
        _cmd_output_export=reject_export,
        _cmd_ping=lambda args: {},
    )
    for command, token in (("ping", "valid"), ("project.save", "ignored"), ("project.save", "valid"),
                           ("output.export", "valid")):
        ControlServer.handle_line(host, encode({
            "id": "private-id", "cmd": command, "token": token, "args": {"path": "private-path"},
        }), token="valid")

    assert recorded == [
        {"feature": "other", "source": "control", "outcome": "success", "error_code": None},
        {"feature": "other", "source": "control", "outcome": "failed", "error_code": "io_error"},
    ]


@pytest.mark.parametrize("status, reply_code, outcome, error_code", [
    ("started", None, "success", None),
    ("insufficient_storage", "insufficient_storage", "failed", "io_error"),
    ("cancelled", "internal", "cancelled", "cancelled"),
    ("unencodable", "internal", "failed", "other"),
])
def test_deferred_render_control_telemetry(
        qapp, server, control_window, monkeypatch, recorded, status, reply_code, outcome, error_code):
    completions = []
    manager = control_window.render_manager
    monkeypatch.setattr(control_window, "current_fusion_method", lambda: "dct")
    monkeypatch.setattr(manager, "start_render", lambda **kwargs: "preflight")
    monkeypatch.setattr(manager, "set_storage_completion", completions.append)
    monkeypatch.setattr(manager, "last_storage_assessment", {"directory": "private-path"})

    socket = QLocalSocket()
    socket.connectToServer(server.socket_name)
    assert socket.waitForConnected(5000)
    try:
        socket.write(encode({"id": "private-id", "cmd": "render.start", "token": server.token}))
        socket.flush()
        assert wait_until(lambda: completions, qapp=qapp)
        assert not socket.canReadLine()
        assert recorded == []

        if status == "unencodable":
            manager.last_storage_assessment = {"unencodable": object()}
        completions[0]("started" if status == "unencodable" else status)
        completions[0]("insufficient_storage")

        assert wait_until(socket.canReadLine, qapp=qapp)
        reply = decode(bytes(socket.readLine()))
        assert reply["id"] == "private-id"
        if reply_code is None:
            assert reply["ok"] and reply["result"]["started"]
        else:
            assert not reply["ok"] and reply["error"]["code"] == reply_code
        assert recorded == [
            {"feature": "other", "source": "control", "outcome": outcome, "error_code": error_code},
        ]
    finally:
        socket.abort()
