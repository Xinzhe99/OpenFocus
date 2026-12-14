"""Desktop launch: `openfocus gui` and its detached process spawn."""
import json
import os
import subprocess
import sys
from typing import List

from core._cli.common import EXIT_ERROR, EXIT_OK, EXIT_USAGE, facade


def _spawn_detached(command: list, cwd: str) -> subprocess.Popen:
    creation = (0x00000008 | 0x00000200) if sys.platform == "win32" else 0
    return subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creation, start_new_session=sys.platform != "win32")


def _run_gui(argv: List[str]) -> int:
    """Launch the desktop app; its control channel starts automatically."""
    control = "--control" in argv
    socket_name = None
    paths = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--control":
            control = True
        elif token in ("--socket", "--control-socket"):
            if index + 1 >= len(argv):
                facade()._say("error: --socket requires a name", file=sys.stderr)
                return EXIT_USAGE
            socket_name = argv[index + 1]
            index += 1
        elif token.startswith("-"):
            facade()._say(f"error: unknown gui option: {token}", file=sys.stderr)
            return EXIT_USAGE
        else:
            paths.append(os.path.abspath(os.path.expanduser(token)))
        index += 1
    # The desktop entry (main.py) lives at the repository root, above core/.
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if control or socket_name:
        from core.control.client import launch_gui
        from core.control.protocol import ControlError, discovery_path
        try:
            payload = launch_gui(socket_name, paths=paths)
        except ControlError as exc:
            facade()._say(f"error: {exc.message}", file=sys.stderr)
            if exc.hint:
                facade()._say(exc.hint, file=sys.stderr)
            return EXIT_ERROR
        except Exception as exc:
            facade()._say(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        facade()._say(json.dumps({"ready": True, "socket": payload["socket"], "pid": payload["pid"],
                          "version": payload["version"], "discovery": str(discovery_path())}, ensure_ascii=False))
        return EXIT_OK
    if getattr(sys, "frozen", False):
        command, spawn_cwd = [sys.executable, *paths], os.path.dirname(os.path.abspath(sys.executable))
    else:
        entry = os.path.join(root, "main.py")
        if not os.path.isfile(entry):
            facade()._say("error: this install does not ship the desktop app (no main.py); "
                  "use the desktop build or a source checkout", file=sys.stderr)
            return EXIT_ERROR
        command, spawn_cwd = [sys.executable, entry, *paths], root
    process = facade()._spawn_detached(command, spawn_cwd)
    facade()._say(json.dumps({"launched": True, "pid": process.pid}, ensure_ascii=False))
    return EXIT_OK
