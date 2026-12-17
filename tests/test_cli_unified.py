"""The headless unified CLI must run with zero account login or token configured."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import cli


def _make_stack(directory: Path, count: int = 3, shape: tuple[int, int] = (48, 64)) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    h, w = shape
    for idx in range(count):
        img = np.full((h, w, 3), 30 + idx * 15, dtype=np.uint8)
        x0 = (w // count) * idx
        x1 = min(w, x0 + w // count)
        for row in range(0, h, 2):
            img[row, x0:x1] = 220
        assert cv2.imwrite(str(directory / f"frame_{idx:02d}.png"), img)
    return directory


@pytest.fixture
def login_free_env(tmp_path, monkeypatch):
    """Fresh data directory (no session or token file) plus an account tripwire."""
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "data"))
    from utils import account_client

    def _forbidden(*args, **kwargs):
        raise AssertionError("headless CLI must not touch the account system")

    monkeypatch.setattr(account_client, "AccountClient", _forbidden)
    monkeypatch.setattr(account_client, "TokenStore", _forbidden)
    return tmp_path


def test_fuse_inspect_doctor_run_without_login(login_free_env, capsys):
    stack = _make_stack(login_free_env / "stack")

    rc = cli.run_cli(["inspect", str(stack), "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openfocus/inspect/1"
    assert payload["ok"] is True

    rc = cli.run_cli(["doctor", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openfocus/doctor/1"
    assert payload["ok"] is True

    out = login_free_env / "out.png"
    rc = cli.run_cli(["fuse", str(stack), "-o", str(out), "-m", "openfocus_a",
                      "-r", "1", "-s", "1", "--json"])
    assert rc == cli.EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert Path(payload["output"]).is_file()