"""`openfocus ctl` and `openfocus gui`: desktop GUI launch and local IPC control client."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import List

from core._cli.runtime import EXIT_ERROR, EXIT_OK, EXIT_USAGE, facade

_CTL_BOOL = {"append", "linear_raw", "preview", "include", "cancel", "submit", "async", "force", "confirm"}
_CTL_INT = {"index", "depth", "steps", "x", "y", "to_x", "to_y", "delta", "roi_base_index"}
_CTL_FLOAT = {"scale"}
_CTL_JSON = {"value"}
_CTL_ARRAY = {"indices", "folders", "files", "modifiers"}

_CTL_HELP = """usage: openfocus ctl <command> [--key value ...] [--args-json OBJECT]
                     [--pretty] [--launch] [--wait] [--timeout N]
       openfocus ctl commands [--pretty]
       openfocus ctl raw '{"cmd": "...", "args": {...}}'

Drive a running OpenFocus desktop GUI over its local control socket.

built-in subcommands:
  commands            List all GUI control commands grouped by namespace (no GUI needed)
  raw <json>          Send a raw protocol JSON object directly

flags:
  --pretty            Pretty-print JSON response
  --launch            Start the desktop GUI automatically if not running
  --wait              Wait for async stack.load / project.open / render.start to finish
  --timeout N         Socket / completion wait timeout in seconds (default: 60)
  --args-json OBJECT  Pass structured JSON arguments object
  --param KEY=VALUE   Pass fusion/registration parameter entry

examples:
  openfocus ctl ping
  openfocus ctl commands --pretty
  openfocus ctl stack.load --folder ./stack --launch --wait
  openfocus ctl render.start --method openfocus_a --param radius=1 --param smoothing=1 --wait
  openfocus ctl ui.tree --depth 2 --pretty
"""


def build_ctl_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openfocus ctl",
        description="Send one command to a running OpenFocus desktop GUI over local IPC.",
        add_help=False,
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON response")
    parser.add_argument("--launch", action="store_true", help="Launch GUI automatically if not running")
    parser.add_argument("--wait", action="store_true", help="Wait for async load/render completion")
    parser.add_argument("--timeout", type=float, default=60.0, metavar="SEC", help="Wait timeout in seconds")
    parser.add_argument("--json", action="store_true", help="JSON output (always on for ctl)")
    return parser


def build_gui_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openfocus gui",
        description="Launch the OpenFocus desktop application (detached or with --control).",
    )
    parser.add_argument("--control", action="store_true",
                        help="Wait until the local control socket is ready and print JSON connection info")
    parser.add_argument("--socket", "--control-socket", dest="socket", default=None, metavar="NAME",
                        help="Explicit control socket name (implies --control)")
    parser.add_argument("--native-gui", action="store_true",
                        help="Launch the native Qt6 C++ frontend when available (control subset with --control/--socket)")
    parser.add_argument("paths", nargs="*", metavar="PATH", help="Optional files or folders to open")
    return parser


def _coerce_json(raw: str):
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _extract_ctl_flags(argv: List[str]):
    flags = {"pretty": False, "launch": False, "wait": False, "timeout": 60.0}
    tokens = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token in ("--pretty", "--launch", "--wait"):
            flags[token[2:]] = True
        elif token == "--json":
            pass
        elif token == "--timeout":
            if index + 1 >= len(argv):
                raise ValueError("--timeout requires seconds")
            flags["timeout"] = float(argv[index + 1])
            index += 1
        else:
            tokens.append(token)
        index += 1
    return flags, tokens


def _parse_json_array(raw: str, token: str):
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"{token} requires a JSON array") from exc
    if not isinstance(value, list):
        raise ValueError(f"{token} requires a JSON array")
    return value


def _parse_ctl_args(tokens: List[str]) -> dict:
    args, files, parameters = {}, [], {}
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--args-json":
            if index + 1 >= len(tokens):
                raise ValueError("--args-json requires a JSON object")
            payload = json.loads(tokens[index + 1])
            if not isinstance(payload, dict):
                raise ValueError("--args-json must be a JSON object")
            args.update(payload)
        elif token == "--param":
            if index + 1 >= len(tokens) or "=" not in tokens[index + 1]:
                raise ValueError("--param expects KEY=VALUE")
            key, _, raw = tokens[index + 1].partition("=")
            parameters[key] = _coerce_json(raw)
        elif not token.startswith("--"):
            raise ValueError(f"Unexpected argument: {token}")
        else:
            name = token[2:].replace("-", "_")
            if name in _CTL_BOOL:
                args[name] = True
                index += 1
                continue
            if index + 1 >= len(tokens):
                raise ValueError(f"{token} requires a value")
            raw = tokens[index + 1]
            if name in _CTL_INT:
                args[name] = int(raw)
            elif name in _CTL_FLOAT:
                args[name] = float(raw)
            elif name in _CTL_JSON:
                args[name] = _coerce_json(raw)
            elif name in _CTL_ARRAY:
                args[name] = _parse_json_array(raw, token)
            elif name == "file":
                files.append(raw)
            else:
                args[name] = raw
        index += 2
    if files:
        args["files"] = files
    if parameters:
        args["parameters"] = parameters
    return args


def _wait_ctl_completion(command: str, response: dict, timeout: float) -> dict:
    from core.control.client import wait_for
    from core.control.protocol import ControlError

    result = response.get("result") or {}
    if command == "render.start":
        render_id = result.get("render_id")
        if not result.get("started") or render_id is None:
            raise ControlError("internal", "Render did not start with a render_id")

        def finished(value):
            if value.get("render_id") != render_id:
                return True
            return not value.get("busy") and value.get("state") in ("done", "error", "cancelled", "discarded", "idle")

        state = wait_for("render.state", finished, timeout=timeout)
        superseded = state.get("render_id") != render_id
        ok = not superseded and state.get("state") == "done"
        err_msg = ("Render was superseded by a newer render" if superseded
                   else state.get("error") or "The render did not finish (cancelled?)")
        payload_result = state
    elif command in ("stack.load", "project.open"):
        load_id = result.get("load_id")
        if load_id is None:
            raise ControlError("internal", "Load did not return a load_id")

        def loaded(value):
            load = value.get("load") or {}
            return load.get("id") == load_id and bool(load.get("finished"))

        frames = wait_for("stack.frames", loaded, timeout=timeout)
        error = (frames.get("load") or {}).get("error")
        ok = error is None and frames.get("count", 0) > 0
        err_msg = error or "The stack did not load"
        payload_result = frames
    else:
        return response
    reply = {"id": response.get("id", "0"), "ok": ok, "result": payload_result,
             "elapsed_ms": response.get("elapsed_ms", 0)}
    if not ok:
        reply["error"] = {"code": "internal", "message": err_msg}
    return reply


def _ctl_commands_payload() -> dict:
    from core.control.protocol import COMMANDS, SCHEMA

    grouped: dict[str, list[str]] = {}
    for cmd in COMMANDS:
        ns = cmd.split(".", 1)[0] if "." in cmd else "core"
        grouped.setdefault(ns, []).append(cmd)
    return {
        "schema": SCHEMA,
        "ok": True,
        "count": len(COMMANDS),
        "namespaces": grouped,
        "commands": list(COMMANDS),
    }


def _run_ctl(argv: List[str]) -> int:
    """Send one command to the running GUI and print its JSON response."""
    from core.control.client import launch_gui, request
    from core.control.protocol import ControlError, error_response

    if argv and argv[0] in ("-h", "--help", "help"):
        facade()._say(_CTL_HELP.rstrip())
        return EXIT_OK
    try:
        flags, tokens = _extract_ctl_flags(argv)
    except (TypeError, ValueError) as exc:
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if not tokens:
        facade()._say("usage: openfocus ctl <command> [--key value ...] [--args-json OBJECT] "
              "[--pretty] [--launch] [--wait] [--timeout N] (use `openfocus ctl --help` for details)", file=sys.stderr)
        return EXIT_USAGE
    command, rest = tokens[0], tokens[1:]
    if command == "commands":
        facade()._say(json.dumps(_ctl_commands_payload(), ensure_ascii=False, indent=2 if flags["pretty"] else None))
        return EXIT_OK
    try:
        if command == "raw":
            if len(rest) != 1:
                raise ValueError("raw expects one JSON request")
            payload = json.loads(rest[0])
            if not isinstance(payload, dict) or not isinstance(payload.get("cmd"), str):
                raise ValueError("raw JSON needs a cmd string")
            command, args = payload["cmd"], payload.get("args") or {}
            if not isinstance(args, dict):
                raise ValueError("raw args must be an object")
        else:
            args = _parse_ctl_args(rest)
    except (TypeError, ValueError) as exc:
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    def send():
        return request(command, args, timeout=flags["timeout"])

    try:
        response = send()
    except ControlError as error:
        if flags["launch"] and error.code == "not_running":
            try:
                launch_gui(timeout=45)
                response = send()
            except ControlError as launch_error:
                response = error_response("0", launch_error)
        else:
            response = error_response("0", error)
    if flags["wait"] and response.get("ok"):
        try:
            response = _wait_ctl_completion(command, response, flags["timeout"])
        except ControlError as error:
            response = error_response("0", error)
    facade()._say(json.dumps(response, ensure_ascii=False, indent=2 if flags["pretty"] else None))
    return EXIT_OK if response.get("ok") else EXIT_ERROR


def _spawn_detached(command: list, cwd: str, env: dict | None = None) -> subprocess.Popen:
    creation = (0x00000008 | 0x00000200) if sys.platform == "win32" else 0
    return subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=creation, start_new_session=sys.platform != "win32",
    )


def _run_gui(argv: List[str]) -> int:
    """Launch the desktop app; its control channel starts automatically."""
    parser = build_gui_parser()
    try:
        parsed = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    paths = [os.path.abspath(os.path.expanduser(p)) for p in parsed.paths]
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if parsed.native_gui:
        from core.native_gui import (
            find_native_gui_executable,
            native_gui_environment,
            wait_native_control,
        )
        try:
            executable = find_native_gui_executable()
        except FileNotFoundError as exc:
            facade()._say("error: " + str(exc), file=sys.stderr)
            return EXIT_ERROR
        native_dir = os.path.dirname(os.path.abspath(str(executable)))
        native_env = native_gui_environment()
        if parsed.control or parsed.socket:
            from core.control.protocol import ControlError, discovery_path
            command = [str(executable)]
            if parsed.control:
                command.append("--control")
            if parsed.socket:
                command.extend(["--socket", parsed.socket])
            command.extend(paths)
            try:
                before = discovery_path().stat().st_mtime_ns
            except OSError:
                before = None
            process = (facade()._spawn_detached(command, native_dir)
                       if native_env is None
                       else facade()._spawn_detached(command, native_dir, env=native_env))
            try:
                payload = wait_native_control(process, parsed.socket, timeout=45.0, before_mtime_ns=before)
            except Exception as exc:
                if hasattr(process, "kill"):
                    try:
                        process.kill()
                    except OSError:
                        pass
                facade()._say("error: " + (exc.message if isinstance(exc, ControlError) else str(exc)), file=sys.stderr)
                hint = getattr(exc, "hint", None)
                if hint:
                    facade()._say(hint, file=sys.stderr)
                return EXIT_ERROR
            facade()._say(json.dumps({
                "ready": True, "backend": "native", "socket": payload["socket"],
                "pid": payload["pid"], "version": payload["version"],
                "discovery": str(discovery_path()),
            }, ensure_ascii=False))
            return EXIT_OK
        process = (facade()._spawn_detached([str(executable), *paths], native_dir)
                   if native_env is None
                   else facade()._spawn_detached([str(executable), *paths], native_dir, env=native_env))
        facade()._say(json.dumps({"launched": True, "pid": process.pid, "backend": "native"}))
        return EXIT_OK
    if parsed.control or parsed.socket:
        from core.control.client import launch_gui
        from core.control.protocol import ControlError, discovery_path
        try:
            payload = launch_gui(parsed.socket, paths=paths)
        except ControlError as exc:
            facade()._say(f"error: {exc.message}", file=sys.stderr)
            if exc.hint:
                facade()._say(exc.hint, file=sys.stderr)
            return EXIT_ERROR
        except Exception as exc:
            facade()._say(f"error: {exc}", file=sys.stderr)
            return EXIT_ERROR
        facade()._say(json.dumps({
            "ready": True, "socket": payload["socket"], "pid": payload["pid"],
            "version": payload["version"], "discovery": str(discovery_path()),
        }, ensure_ascii=False))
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
