"""Shared helpers for OpenFocus developer, release, and verification scripts."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any, *, indent: int = 2, sort_keys: bool = False, ensure_ascii: bool = True) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii) + "\n", encoding="utf-8")


def zip_dir(source: Path, output: Path, *, prefix: str = "OpenFocus/", compresslevel: int = 6) -> Path:
    src, out = Path(source), Path(output)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel, allowZip64=True) as zf:
        for path in sorted(src.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=prefix + path.relative_to(src).as_posix())
    return out


def git_head_info(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def all_translations(key: str, *fallbacks: str) -> list[str]:
    from locales import trans

    values = [trans.t(key)]
    for table in getattr(trans, "translations", {}).values():
        if (value := table.get(key)):
            values.append(value)
    values.extend(fallbacks)
    return list(dict.fromkeys(values))


class AgentToolBase:
    """Shared live-GUI control helpers for agent smoke/sweep tools."""

    timeout: float
    session: Any

    def call(self, command: str, **args: Any) -> dict[str, Any]:
        return self.session.call(command, args, timeout=self.timeout)

    def windows(self) -> list[dict[str, Any]]:
        return self.call("dialog.list")["dialogs"]

    def click_text(self, root: str, *labels: str) -> str | None:
        buttons = self.call("ui.find", window=root, **{"class": "QPushButton"})["matches"]
        for label in labels:
            target = label.casefold()
            for btn in buttons:
                if (btn["text"] or "").strip().replace("&", "").casefold() == target and btn["enabled"]:
                    self.call("ui.click", path=btn["path"])
                    return btn["text"]
        return None

    def dismiss_window(self, window: dict[str, Any], *, startup: bool = False) -> None:
        from core.control.client import ControlError

        klass, root, idx = window["class"], window["root"], window["index"]
        if klass == "QFileDialog":
            self.call("dialog.file", index=idx, cancel=True)
        elif klass == "QColorDialog":
            self.call("dialog.color", index=idx, color="#336699")
        elif klass == "QMenu":
            self.call("dialog.close", index=idx)
        elif klass == "QMessageBox":
            labels = (
                *all_translations("btn_start_fresh", "Start Fresh"),
                *all_translations("btn_discard_changes", "Discard changes"),
                "No", "否", "Discard", "OK", "Close", "Cancel",
            )
            if startup:
                labels = (all_translations("btn_start_fresh", "Start Fresh")[0], *labels)
            if not self.click_text(root, *labels):
                if startup:
                    self.call("dialog.accept", index=idx)
                else:
                    raise RuntimeError(f"unrecognized message dialog: {window}")
        else:
            try:
                self.call("dialog.reject", index=idx)
            except ControlError:
                self.call("dialog.close", index=idx)

    def close_all(self, *, startup: bool = False, raise_on_remaining: bool = False) -> None:
        from core.control.client import ControlError

        for _ in range(12):
            if not (open_windows := self.windows()):
                return
            targets = open_windows if startup else [min(open_windows, key=lambda i: (not i["active"], i["index"]))]
            for w in targets:
                try:
                    self.dismiss_window(w, startup=startup)
                except (RuntimeError, ControlError):
                    if not startup:
                        self.call("dialog.reject", index=w["index"])
            time.sleep(0.1)
        if raise_on_remaining and (remaining := self.windows()):
            raise RuntimeError("dialogs would not close: " + ", ".join(sorted({w["class"] for w in remaining})))


def run_agent_cli(description: str, default_timeout: float, label: str, runner: Any) -> int:
    from core.control.client import ControlError, tool_session

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--launch", action="store_true", help="start a private isolated GUI session")
    parser.add_argument("--account-profile", type=Path, metavar="DIRECTORY", help="saved desktop sign-in for --launch")
    parser.add_argument("--allow-existing", action="store_true", help="attach to an already-running session (destructive)")
    parser.add_argument("--quit", action="store_true", help="quit the GUI when the run finishes")
    parser.add_argument("--timeout", type=float, default=default_timeout, help="per-command timeout in seconds")
    opts = parser.parse_args()
    session = None
    try:
        session = tool_session(timeout=opts.timeout, launch=opts.launch,
                               allow_existing=opts.allow_existing, account_profile=opts.account_profile)
        ok, payload = runner(opts.timeout, session)
    except Exception as error:
        print(f"{label} FAILED: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    finally:
        if opts.quit and session is not None:
            try:
                session.call("app.quit", {"force": True}, timeout=10)
            except (ControlError, OSError):
                pass
        if session is not None:
            session.close()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1
